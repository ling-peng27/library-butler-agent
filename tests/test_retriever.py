"""检索层测试：RRF 融合、双向图扩散、时间衰减、降级行为。"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import FakeVectorStore  # noqa: E402

from src import db as db_module  # noqa: E402
from src.retriever import (  # noqa: E402
    GRAPH_MIN_BOOST,
    RetrievalHit,
    Retriever,
    approx_tokens,
    fit_budget,
    graph_propagate,
    normalize,
    rrf_fuse,
)


# ---------------------------------------------------------------- 纯函数

def test_rrf_fuse_prefers_consensus() -> None:
    scores = rrf_fuse({"bm25": [1, 2], "vector": [2, 3]}, k=60)
    assert scores[2] > scores[1]
    assert scores[2] > scores[3]
    assert scores[3] == pytest.approx(1 / 62)


def test_rrf_fuse_dedupes_within_list() -> None:
    scores = rrf_fuse({"a": [1, 1, 1]}, k=10)
    assert scores[1] == pytest.approx(1 / 11)


def test_normalize() -> None:
    assert normalize({1: 2.0, 2: 1.0}) == {1: 1.0, 2: 0.5}
    assert normalize({}) == {}
    assert normalize({1: 0.0}) == {1: 0.0}


# ---------------------------------------------------------------- 图扩散

@pytest.fixture
def linked_books(db: db_module.LibraryDB) -> tuple[int, int]:
    src = db.create_book("睡眠科学", topic="健康")
    dst = db.create_book("跑步习惯", topic="运动")
    db.upsert_link(src, dst, weight=0.8, half_life_days=30.0)
    return src, dst


def test_graph_forward_propagation(linked_books, db) -> None:
    src, dst = linked_books
    boost = graph_propagate(db, {src: 1.0})
    assert boost[dst] == pytest.approx(0.8, abs=0.01)
    assert src not in boost


def test_graph_backward_direction_is_weaker(linked_books, db) -> None:
    src, dst = linked_books
    # 反向：种子是 dst，边方向为 in，需要乘 backward_factor
    boost = graph_propagate(db, {dst: 1.0}, backward_factor=0.6)
    assert boost[src] == pytest.approx(0.8 * 0.6, abs=0.01)


def test_graph_decays_with_age(linked_books, db) -> None:
    src, dst = linked_books
    later = db_module.utc_now() + timedelta(days=30)
    boost = graph_propagate(db, {src: 1.0}, now=later)
    assert boost[dst] == pytest.approx(0.4, abs=0.02)


def test_graph_empty_seed(db) -> None:
    assert graph_propagate(db, {}) == {}


def test_damping_comes_from_settings(settings, db) -> None:
    """damping 统一由 Settings.graph_damping 管理，且真实影响多跳扩散强度。"""
    from dataclasses import replace

    first = db.create_book("第一层")
    second = db.create_book("第二层")
    third = db.create_book("第三层")
    db.upsert_link(first, second, weight=0.8)
    db.upsert_link(second, third, weight=0.8)

    generous = replace(settings, graph_hop_limit=2, graph_damping=0.5)
    stingy = replace(settings, graph_hop_limit=2, graph_damping=0.25)

    boost_generous = graph_propagate(
        db, {first: 1.0}, hop_limit=2, damping=generous.graph_damping
    )
    boost_stingy = graph_propagate(
        db, {first: 1.0}, hop_limit=2, damping=stingy.graph_damping
    )

    # 两跳：0.8（第一跳） * 0.8（边权） * damping（第二跳）
    assert boost_generous[third] == pytest.approx(0.64 * 0.5, abs=0.01)
    assert boost_stingy[third] == pytest.approx(0.64 * 0.25, abs=0.01)
    assert boost_generous[third] > boost_stingy[third]


def test_damping_default_matches_settings(settings, db) -> None:
    """不显式传 damping 时回落到 Settings.graph_damping。"""
    src = db.create_book("A")
    dst = db.create_book("B")
    db.upsert_link(src, dst, weight=0.8)
    assert settings.graph_damping == pytest.approx(0.5)
    assert graph_propagate(db, {src: 1.0})[dst] == pytest.approx(0.8, abs=0.01)


def test_graph_no_edges(db) -> None:
    lonely = db.create_book("孤本")
    assert graph_propagate(db, {lonely: 1.0}) == {}


# ---------------------------------------------------------------- 断链过滤

def test_severed_edge_blocks_propagation(linked_books, db) -> None:
    src, dst = linked_books
    db.sever_link(src, dst)
    assert graph_propagate(db, {src: 1.0}) == {}


def test_severed_edge_visible_when_requested(linked_books, db) -> None:
    src, dst = linked_books
    db.sever_link(src, dst)
    boost = graph_propagate(db, {src: 1.0}, include_severed=True)
    assert boost[dst] == pytest.approx(0.8, abs=0.01)


def test_unsevered_edge_propagates_again(linked_books, db) -> None:
    src, dst = linked_books
    db.sever_link(src, dst)
    db.unsever_link(src, dst)
    assert graph_propagate(db, {src: 1.0})[dst] == pytest.approx(0.8, abs=0.01)


def test_search_ignores_severed_edges(library, db, settings) -> None:
    third = db.create_book("失眠记录", summary="连续两周入睡困难。")
    db.upsert_link(library["sleep_book"], third, weight=0.9)

    retriever = Retriever(db, vector_store=None, settings=settings)
    assert any(hit.book_id == third for hit in retriever.search("睡眠", top_k=5))

    db.sever_link(library["sleep_book"], third)
    hits = retriever.search("睡眠", top_k=5)
    assert all(hit.book_id != third for hit in hits)


# ---------------------------------------------------------------- 召回预算

def test_approx_tokens_counts_cjk_and_words() -> None:
    assert approx_tokens("") == 0
    assert approx_tokens("睡眠") == 2
    assert approx_tokens("hello world") == int(2 * 1.3)


def _hit(chapter_id: int | None, summary: str, score: float) -> RetrievalHit:
    return RetrievalHit(
        book_id=chapter_id or 999,
        book_title=f"书{chapter_id}",
        score=score,
        chapter_id=chapter_id,
        chapter_summary=summary,
        sources=("bm25",),
    )


def test_fit_budget_drops_low_scores_first() -> None:
    hits = [_hit(1, "甲" * 100, 0.9), _hit(2, "乙" * 100, 0.5), _hit(3, "丙" * 100, 0.1)]
    kept = fit_budget(hits, budget=150)
    assert [hit.chapter_id for hit in kept] == [1]


def test_fit_budget_prefers_dropping_graph_only_hits() -> None:
    """书级命中（chapter_id is None）即使分数不低也应优先被丢。"""
    hits = [
        _hit(1, "甲" * 100, 0.9),
        _hit(None, "摘要" * 50, 0.8),
    ]
    kept = fit_budget(hits, budget=150)
    assert [hit.chapter_id for hit in kept] == [1]


def test_fit_budget_noop_when_within_budget() -> None:
    hits = [_hit(1, "短", 0.9)]
    assert fit_budget(hits, budget=2000) == hits


def test_fit_budget_empty() -> None:
    assert fit_budget([], budget=10) == []


# ---------------------------------------------------------------- 混合检索

@pytest.fixture
def library(db: db_module.LibraryDB) -> dict[str, int]:
    sleep_book = db.create_book("睡眠科学", topic="健康")
    sleep_chapter = db.add_chapter(
        sleep_book, 1, "睡眠质量", "如何提高深度睡眠的质量，减少夜间觉醒。"
    )
    sport_book = db.create_book("跑步习惯", topic="运动")
    sport_chapter = db.add_chapter(sport_book, 1, "训练计划", "每周三次有氧跑步，配速控制在六分。")
    return {
        "sleep_book": sleep_book,
        "sleep_chapter": sleep_chapter,
        "sport_book": sport_book,
        "sport_chapter": sport_chapter,
    }


def test_hybrid_merges_two_sources(library, db, settings) -> None:
    vector = FakeVectorStore({library["sport_chapter"]: 0.9})
    retriever = Retriever(db, vector_store=vector, settings=settings)

    hits = retriever.search("睡眠", top_k=5)
    book_ids = {hit.book_id for hit in hits}
    assert library["sleep_book"] in book_ids  # BM25 命中
    assert library["sport_book"] in book_ids  # 向量命中
    assert retriever.last_degraded is False


def test_hit_sources_are_labelled(library, db, settings) -> None:
    vector = FakeVectorStore({library["sleep_chapter"]: 0.9})
    retriever = Retriever(db, vector_store=vector, settings=settings)
    hits = retriever.search("睡眠", top_k=5)
    top = hits[0]
    assert "bm25" in top.sources and "vector" in top.sources
    assert "vector" in top.source


def test_graph_brings_in_related_book(library, db, settings) -> None:
    third = db.create_book("失眠记录", topic="健康")
    db.update_book(third, summary="连续两周入睡困难。")
    db.upsert_link(library["sleep_book"], third, weight=0.9)

    retriever = Retriever(db, vector_store=None, settings=settings)
    hits = retriever.search("睡眠", top_k=5)

    graph_hits = [hit for hit in hits if hit.book_id == third]
    assert graph_hits, "图扩散应把关联书作为书级命中带出"
    assert graph_hits[0].chapter_id is None
    assert graph_hits[0].source == "graph"
    assert graph_hits[0].score > 0


def test_graph_can_be_disabled(library, db, settings) -> None:
    third = db.create_book("失眠记录")
    db.upsert_link(library["sleep_book"], third, weight=0.9)
    retriever = Retriever(db, vector_store=None, settings=settings)

    hits = retriever.search("睡眠", top_k=5, use_graph=False)
    assert all(hit.book_id != third for hit in hits)
    assert all("graph" not in hit.sources for hit in hits)


def test_graph_boost_threshold(library, db, settings) -> None:
    """极弱的边不应把无关书顶上榜。"""
    weak = db.create_book("边缘书")
    db.upsert_link(library["sleep_book"], weak, weight=0.01)
    retriever = Retriever(db, vector_store=None, settings=settings)
    hits = retriever.search("睡眠", top_k=5)
    assert all(hit.book_id != weak for hit in hits)
    assert 0.01 < GRAPH_MIN_BOOST


def test_degraded_without_vector_store(library, db, settings) -> None:
    retriever = Retriever(db, vector_store=None, settings=settings)
    hits = retriever.search("睡眠", top_k=5)
    assert hits
    assert retriever.last_degraded is True


def test_degraded_when_vector_not_ready(library, db, settings) -> None:
    vector = FakeVectorStore()
    vector.is_ready = False
    retriever = Retriever(db, vector_store=vector, settings=settings)
    hits = retriever.search("睡眠", top_k=5)
    assert hits
    assert retriever.last_degraded is True


def test_empty_query_returns_empty(db, settings) -> None:
    retriever = Retriever(db, vector_store=None, settings=settings)
    assert retriever.search("   ") == []


def test_top_k_limits_results(library, db, settings) -> None:
    retriever = Retriever(db, vector_store=None, settings=settings)
    assert len(retriever.search("睡眠", top_k=1)) == 1


def test_hits_sorted_descending(library, db, settings) -> None:
    vector = FakeVectorStore({library["sleep_chapter"]: 0.95, library["sport_chapter"]: 0.5})
    retriever = Retriever(db, vector_store=vector, settings=settings)
    scores = [hit.score for hit in retriever.search("睡眠", top_k=5)]
    assert scores == sorted(scores, reverse=True)


def test_hit_as_dict(library, db, settings) -> None:
    retriever = Retriever(db, vector_store=None, settings=settings)
    payload = retriever.search("睡眠", top_k=1)[0].as_dict()
    assert set(payload) == {
        "book_id",
        "book_title",
        "chapter_id",
        "chapter_summary",
        "score",
        "source",
    }


def test_real_vector_store_degrades_when_model_unavailable(settings, monkeypatch) -> None:
    """向量模型不可用时必须返回空并标记 error，绝不抛异常（保持离线、确定性）。"""
    import sys
    import types

    stub = types.ModuleType("sentence_transformers")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("模拟模型未下载")

    stub.SentenceTransformer = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)

    from src.vector_store import VectorStore

    store = VectorStore(
        persist_dir=settings.chroma_dir,
        model_name="definitely-not-a-real-model",
        settings=settings,
    )
    assert store.search("睡眠", top_k=3) == []
    assert store.available is False
    assert store.error
    assert store.count() == 0