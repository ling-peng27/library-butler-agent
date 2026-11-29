"""Phase 5 Web 辅助函数测试：图谱构建、透视面板、CBR 卡片。

这些是 web_app.py 里的纯函数，不启动 Streamlit 运行时即可测试。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.butler import Butler  # noqa: E402
from src.db import LibraryDB  # noqa: E402


# ---------------------------------------------------------------- 夹具

def make_book(db: LibraryDB, title: str, summary: str = "", cbr: dict | None = None) -> int:
    book_id = db.create_book(title, topic="测试", summary=summary or f"{title}摘要")
    db.add_chapter(book_id, 1, f"{title}章摘要", f"{title}原文", title="第一章")
    if cbr:
        db.update_book(book_id, cbr_json=json.dumps(cbr, ensure_ascii=False))
    db.seal_book(book_id, summary=summary or f"{title}摘要")
    return book_id


def make_result(recalled=(), tools=(), action="same_topic", reason="", reply="好的"):
    """构造一个最小 TurnResult 替身。"""
    return SimpleNamespace(
        reply=reply,
        action=action,
        reason=reason,
        recalled=list(recalled),
        tools=list(tools),
        book_id=1,
        chapter_id=1,
        book_title="书",
        chapter_seq=1,
        sealed_book_id=None,
        degraded=False,
        usage={},
    )


# ---------------------------------------------------------------- 图谱

def test_build_graph_figure_basic(db) -> None:
    from web_app import build_graph_figure

    first = make_book(db, "甲", "关于睡眠")
    second = make_book(db, "乙", "关于失眠")
    db.upsert_link(first, second, weight=0.8, created_by="import")
    nodes, edges = db.graph_view()

    figure = build_graph_figure(nodes, edges, show_severed=False)

    assert figure is not None
    # 至少一条边 trace + 一个节点 trace
    assert len(figure.data) >= 2
    node_trace = figure.data[-1]
    assert len(node_trace.x) == 2
    assert node_trace.mode == "markers+text"


def test_build_graph_figure_groups_edges_by_source(db) -> None:
    from web_app import build_graph_figure

    a = make_book(db, "甲")
    b = make_book(db, "乙")
    c = make_book(db, "丙")
    db.upsert_link(a, b, weight=0.8, created_by="import")
    db.upsert_link(b, c, weight=0.7, created_by="user")
    db.upsert_link(a, c, weight=0.6, created_by="model")
    nodes, edges = db.graph_view()

    figure = build_graph_figure(nodes, edges, show_severed=False)

    names = {trace.name for trace in figure.data}
    assert {"导入关联", "人工关联", "模型关联"} <= names


def test_build_graph_figure_single_node(db) -> None:
    """孤立节点不能崩（networkx 单点布局）。"""
    from web_app import build_graph_figure

    make_book(db, "孤单的一本")
    nodes, edges = db.graph_view()

    figure = build_graph_figure(nodes, edges, show_severed=False)
    assert figure is not None
    assert len(figure.data[-1].x) == 1


def test_build_graph_figure_marks_cbr(db) -> None:
    from web_app import build_graph_figure

    make_book(db, "有判例", cbr={"cbr_domain": "工作", "trigger_symptoms": ["a"], "core_axiom": "b"})
    make_book(db, "没判例")
    nodes, edges = db.graph_view()

    figure = build_graph_figure(nodes, edges, show_severed=False)
    node_trace = figure.data[-1]

    assert "star" in list(node_trace.marker.symbol)
    assert "circle" in list(node_trace.marker.symbol)


def test_build_graph_figure_hides_severed(db) -> None:
    from web_app import build_graph_figure

    a = make_book(db, "甲")
    b = make_book(db, "乙")
    db.upsert_link(a, b, weight=0.8)
    db.sever_link(a, b)

    nodes, edges = db.graph_view(include_severed=False)
    figure_hidden = build_graph_figure(nodes, edges, show_severed=False)

    nodes_all, edges_all = db.graph_view(include_severed=True)
    figure_shown = build_graph_figure(nodes_all, edges_all, show_severed=True)

    assert len(edges) == 0 and len(edges_all) == 1
    assert figure_hidden is not None and figure_shown is not None


def test_build_graph_figure_empty() -> None:
    from web_app import build_graph_figure

    figure = build_graph_figure([], [], show_severed=False)
    assert figure is not None


# ---------------------------------------------------------------- 透视面板

def test_build_perspective_recall_and_tools(db) -> None:
    from src.retriever import RetrievalHit
    from web_app import build_perspective

    hit = RetrievalHit(
        book_id=7,
        book_title="睡眠科学",
        score=0.83,
        chapter_id=3,
        chapter_summary="关于入睡",
        sources=("bm25", "vector"),
    )
    tool = SimpleNamespace(name="open_book", arguments={"book_id": 7}, result="第一章正文")
    result = make_result(recalled=[hit], tools=[tool], action="new_chapter", reason="联想跃迁")

    perspective = build_perspective(db, result)

    assert perspective["recall_count"] == 1
    assert perspective["recalled"][0]["title"] == "睡眠科学"
    assert perspective["recalled"][0]["score"] == pytest.approx(0.83)
    assert perspective["tool_count"] == 1
    assert perspective["tools"][0]["name"] == "open_book"
    assert perspective["action_label"] == "新开一章"
    assert perspective["reason"] == "联想跃迁"


def test_build_perspective_detects_cbr(db) -> None:
    from src.retriever import RetrievalHit
    from web_app import build_perspective

    book_id = make_book(
        db,
        "汇报复盘",
        cbr={
            "cbr_domain": "工作推进",
            "trigger_symptoms": ["怕被问住", "手心出汗"],
            "core_axiom": "先接住，不硬扛。",
            "confidence": 0.9,
        },
    )
    hit = RetrievalHit(book_id=book_id, book_title="汇报复盘", score=0.7, chapter_id=1)

    perspective = build_perspective(db, make_result(recalled=[hit]))

    assert len(perspective["cbr"]) == 1
    assert perspective["cbr"][0]["domain"] == "工作推进"
    assert "怕被问住" in perspective["cbr"][0]["symptoms"]


def test_build_perspective_ignores_incomplete_cbr(db) -> None:
    from src.retriever import RetrievalHit
    from web_app import build_perspective

    book_id = make_book(db, "残缺判例", cbr={"cbr_domain": "x", "trigger_symptoms": [], "core_axiom": ""})
    hit = RetrievalHit(book_id=book_id, book_title="残缺判例", score=0.5, chapter_id=1)

    perspective = build_perspective(db, make_result(recalled=[hit]))

    assert perspective["cbr"] == []


def test_build_perspective_dedupes_cbr_books(db) -> None:
    from src.retriever import RetrievalHit
    from web_app import build_perspective

    book_id = make_book(
        db,
        "同一本书",
        cbr={"cbr_domain": "工作", "trigger_symptoms": ["a"], "core_axiom": "b"},
    )
    hits = [
        RetrievalHit(book_id=book_id, book_title="同一本书", score=0.7, chapter_id=1),
        RetrievalHit(book_id=book_id, book_title="同一本书", score=0.6, chapter_id=2),
    ]

    perspective = build_perspective(db, make_result(recalled=hits))

    assert len(perspective["cbr"]) == 1


def test_build_perspective_empty(db) -> None:
    from web_app import build_perspective

    perspective = build_perspective(db, make_result())

    assert perspective["recall_count"] == 0
    assert perspective["tool_count"] == 0
    assert perspective["cbr"] == []


# ---------------------------------------------------------------- 小工具

def test_truncate() -> None:
    from web_app import truncate

    assert truncate("abc", 10) == "abc"
    assert len(truncate("字" * 30, 10)) == 10
    assert truncate("", 5) == ""


def test_book_title_fallback(db) -> None:
    from web_app import book_title

    book_id = make_book(db, "有名书")
    assert book_title(db, book_id) == "有名书"
    assert book_title(db, 99999) == "#99999"


# ---------------------------------------------------------------- Butler 的可视化接口

def test_butler_current_context(settings, db) -> None:
    from src.llm_client import LLMClient

    butler = Butler(db=db, llm=LLMClient(settings=settings, client=object()), settings=settings)
    assert butler.current_context() is None

    book_id = butler.start_book("聊聊睡眠")
    context = butler.current_context()

    assert context is not None
    assert context["book_id"] == book_id
    assert context["chapter_seq"] == 1
    assert context["chapter_count"] == 1


def test_butler_recent_dialogue(settings, db) -> None:
    from src.llm_client import LLMClient

    butler = Butler(db=db, llm=LLMClient(settings=settings, client=object()), settings=settings)
    book_id = butler.start_book("对话")
    chapter_id = butler.current_chapter_id
    db.add_message(book_id, "user", "你好", chapter_id=chapter_id)
    db.add_message(book_id, "assistant", "你好呀", chapter_id=chapter_id)
    db.add_message(book_id, "system", "{}", chapter_id=chapter_id, tool_name="topic_router")

    dialogue = butler.recent_dialogue()

    assert [item["role"] for item in dialogue] == ["user", "assistant"]


def test_butler_cbr_cards(settings, db) -> None:
    from src.llm_client import LLMClient

    make_book(
        db,
        "判例书",
        cbr={
            "cbr_domain": "学习",
            "trigger_symptoms": ["学不进去"],
            "core_axiom": "先做五分钟。",
            "confidence": 0.88,
        },
    )
    make_book(db, "普通书")
    butler = Butler(db=db, llm=LLMClient(settings=settings, client=object()), settings=settings)

    cards = butler.cbr_cards()

    assert len(cards) == 1
    assert cards[0]["domain"] == "学习"
    assert cards[0]["confidence"] == pytest.approx(0.88)


def test_butler_detach_current_book(settings, db) -> None:
    from src.llm_client import LLMClient

    butler = Butler(db=db, llm=LLMClient(settings=settings, client=object()), settings=settings)
    butler.start_book("一本书")
    butler.detach_current_book()

    assert butler.current_book_id is None
    assert butler.current_context() is None