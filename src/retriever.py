"""混合检索层：BM25 + 向量（RRF 融合）+ 双向加权图扩散。

检索流程
--------
1. 双路召回：SQLite FTS5(BM25) 与 ChromaDB(向量) 各取 `top_k * 2`；
2. RRF 融合：`score = Σ 1/(rrf_k + rank)`；
3. 图扩散：以命中的书为种子，沿双向加权边传播（反向乘以 `graph_backward_factor`），
   边权按半衰期做时间衰减；
4. 输出 `RetrievalHit`，向量库不可用时自动降级为纯 BM25。
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

from .config import Settings, get_settings
from .db import LibraryDB
from .vector_store import VectorStore

#: 低于该扩散得分的书不单独作为命中返回
GRAPH_MIN_BOOST = 0.05


@dataclass(frozen=True)
class RetrievalHit:
    """一条检索命中：章节级命中，或图扩散带出的书级命中。"""

    book_id: int
    book_title: str
    score: float
    chapter_id: int | None = None
    chapter_summary: str = ""
    sources: tuple[str, ...] = ()

    @property
    def source(self) -> str:
        return "+".join(self.sources) if self.sources else "unknown"

    def as_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "book_title": self.book_title,
            "chapter_id": self.chapter_id,
            "chapter_summary": self.chapter_summary,
            "score": round(self.score, 6),
            "source": self.source,
        }


# ---------------------------------------------------------------- 纯函数

def rrf_fuse(ranked: Mapping[str, Sequence[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion：把多路有序 id 列表融合为 id -> 分数。"""
    scores: dict[int, float] = {}
    for ids in ranked.values():
        seen: set[int] = set()
        for rank, item in enumerate(ids, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def normalize(scores: Mapping[int, float]) -> dict[int, float]:
    """按最大值归一到 [0,1]。"""
    if not scores:
        return {}
    top = max(scores.values())
    if top <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / top for key, value in scores.items()}


def approx_tokens(text: str) -> int:
    """粗估 token 数：中文按字，英文/数字按词 ×1.3。用于召回预算控制。"""
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    return int(cjk + words * 1.3)


def fit_budget(hits: Sequence["RetrievalHit"], budget: int) -> list["RetrievalHit"]:
    """按 score 从低到高丢弃，直到摘要总 token 落进预算内。

    只图扩散带出的书级命中（`chapter_id is None`）优先被丢弃——它们的摘要最泛。
    """
    kept = list(hits)
    total = sum(approx_tokens(hit.chapter_summary) for hit in kept)
    while kept and total > budget:
        candidates = [hit for hit in kept if hit.chapter_id is None] or kept
        victim = min(candidates, key=lambda hit: hit.score)
        kept.remove(victim)
        total -= approx_tokens(victim.chapter_summary)
    return kept


def graph_propagate(
    db: LibraryDB,
    seed_scores: Mapping[int, float],
    *,
    backward_factor: float = 0.6,
    hop_limit: int = 1,
    damping: float | None = None,
    now: datetime | None = None,
    include_severed: bool = False,
) -> dict[int, float]:
    """在书维度上做双向加权扩散，返回 `{book_id: 扩散得分}`（不含种子自身）。

    `include_severed=False`（默认）时不沿 `is_severed = 1` 的断链扩散。
    `damping=None` 时取 `Settings.graph_damping`，保持统一配置来源。
    """
    if damping is None:
        damping = get_settings().graph_damping
    seeds = normalize(seed_scores)
    if not seeds:
        return {}

    boost: dict[int, float] = defaultdict(float)
    frontier: dict[int, float] = dict(seeds)
    for hop in range(max(1, int(hop_limit))):
        next_frontier: dict[int, float] = defaultdict(float)
        for book_id, score in frontier.items():
            for edge in db.neighbors(book_id, now=now, include_severed=include_severed):
                other = int(edge["other_book_id"])
                if other in seeds:  # 种子书已有基础分，不再叠加
                    continue
                direction_factor = 1.0 if edge["direction"] == "out" else float(backward_factor)
                contribution = (
                    score * float(edge["effective_weight"]) * direction_factor * (damping**hop)
                )
                if contribution <= 0:
                    continue
                boost[other] += contribution
                next_frontier[other] += contribution
        frontier = dict(next_frontier)
        if not frontier:
            break
    return {book_id: min(1.0, value) for book_id, value in boost.items()}


# ---------------------------------------------------------------- 检索器

class Retriever:
    """面向管家的统一检索入口。"""

    def __init__(
        self,
        db: LibraryDB,
        vector_store: VectorStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.vector_store = vector_store
        #: 上一轮是否因向量库不可用而降级为纯 BM25
        self.last_degraded = False

    def search(
        self,
        query: str,
        top_k: int | None = None,
        use_graph: bool = True,
        now: datetime | None = None,
    ) -> list[RetrievalHit]:
        text = (query or "").strip()
        if not text:
            return []
        k = int(top_k or self.settings.default_top_k)
        pool = max(k * 2, k)

        bm25_rows = self.db.search_bm25(text, limit=pool)
        bm25_ids = [int(row["chapter_id"]) for row in bm25_rows]

        vec_ids: list[int] = []
        if self.vector_store is not None:
            vector_hits = self.vector_store.search(text, top_k=pool)
            vec_ids = [int(cid) for cid, _ in vector_hits]
            self.last_degraded = not self.vector_store.is_ready
        else:
            self.last_degraded = True

        fused = rrf_fuse({"bm25": bm25_ids, "vector": vec_ids}, k=self.settings.rrf_k)
        if not fused:
            return []

        rows = self.db.get_chapters_with_books(list(fused))
        sources: dict[int, set[str]] = defaultdict(set)
        for chapter_id in bm25_ids:
            sources[chapter_id].add("bm25")
        for chapter_id in vec_ids:
            sources[chapter_id].add("vector")

        # 书维度种子分
        book_scores: dict[int, float] = defaultdict(float)
        for chapter_id, score in fused.items():
            row = rows.get(chapter_id)
            if row is not None:
                book_scores[int(row["book_id"])] += score

        boost: dict[int, float] = {}
        if use_graph:
            boost = graph_propagate(
                self.db,
                book_scores,
                backward_factor=self.settings.graph_backward_factor,
                hop_limit=self.settings.graph_hop_limit,
                damping=self.settings.graph_damping,
                now=now,
            )

        hits: list[RetrievalHit] = []
        for chapter_id, base_score in fused.items():
            row = rows.get(chapter_id)
            if row is None:
                continue
            book_id = int(row["book_id"])
            factor = 1.0 + self.settings.graph_alpha * boost.get(book_id, 0.0)
            tags = sorted(sources.get(chapter_id, ()))
            if use_graph and book_id in boost:
                tags.append("graph")
            hits.append(
                RetrievalHit(
                    book_id=book_id,
                    book_title=row["book_title"],
                    score=base_score * factor,
                    chapter_id=chapter_id,
                    chapter_summary=row["summary"],
                    sources=tuple(tags),
                )
            )

        # 图扩散带出、但未直接命中的书，作为书级命中补充
        if use_graph and boost:
            fused_top = max(fused.values())
            for book_id, value in boost.items():
                if book_id in book_scores or value < GRAPH_MIN_BOOST:
                    continue
                book = self.db.get_book(book_id)
                if book is None:
                    continue
                hits.append(
                    RetrievalHit(
                        book_id=book_id,
                        book_title=book["title"],
                        score=fused_top * self.settings.graph_alpha * value,
                        chapter_id=None,
                        chapter_summary=book.get("summary") or "",
                        sources=("graph",),
                    )
                )

        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]