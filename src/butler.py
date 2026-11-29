"""Phase 2 管家对话层：L1 核心记忆、动态召回、按需翻书、动态成书。

职责边界（DESIGN.md §9.1）
--------------------------
* **L1 三区**：不可变基因 / 客观事实档案 / 动态默契策略，每轮注入。
* **动态召回**：每轮调 `Retriever` 做 BM25+向量+图扩散，用 `fit_budget` 卡住
  `RECALL_TOKEN_BUDGET`（默认 2000 tokens）。
* **两个工具**：`open_book`（翻原文）与 `search_library`（二次搜库），OpenAI 格式。
* **逐轮落盘**：user / tool / assistant 全部写 `messages`，并记录本轮的
  `referenced_book_ids`，同时刷新对应 `links.last_touched_at`。
* **动态成书**：超 `BOOK_TIMEOUT_HOURS` 强制换书；否则用 LITE_MODEL 三分类
  （same_topic / new_chapter / new_book），失败降级为 same_topic。

Phase 2 不实现复盘：封存时只做"原文快照汇总到 chapters.raw_text"这一步，
把摘要整理、CBR 提炼、L1 微调留给 Phase 3 的 `sleep_cycle.py`。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Sequence

from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .db import LibraryDB, parse_iso, to_iso, utc_now
from .llm_client import LLMClient, LLMError, LLMToolError, LLMResult, make_tool
from .persona import INITIAL_PROFILE_CARD, IMMUTABLE_PERSONA, ensure_core_memory
from .retriever import RetrievalHit, Retriever, approx_tokens, fit_budget

# ---------------------------------------------------------------- 常量

#: 历史对话注入上限（条），避免上下文无限膨胀
HISTORY_MESSAGE_LIMIT = 12

#: 话题判定的三种结果（含旧命名兼容）
_SAME_TOPIC = "same_topic"
_NEW_CHAPTER = "new_chapter"
_NEW_BOOK = "new_book"
_TOPIC_ALIASES = {
    "same_topic": _SAME_TOPIC,
    "same": _SAME_TOPIC,
    "continue": _SAME_TOPIC,
    "new_chapter": _NEW_CHAPTER,
    "associative": _NEW_CHAPTER,
    "new_book": _NEW_BOOK,
    "unrelated": _NEW_BOOK,
    "different": _NEW_BOOK,
}

TOPIC_ROUTER_PROMPT = """你是话题切分器。判断用户这句新话与"当前这本书"的关系，只输出 JSON。

三种结果：
- same_topic：仍是同一话题的延续、追问、补充细节。
- new_chapter：话题有联想跃迁，但仍在同一个心里主题/同一个人生议题下推进（例如从"入睡困难"聊到"白天焦虑"）。
- new_book：完全无关的新话题（例如从"睡眠"跳到"工作汇报怎么写"）。

判定原则：宁可判 same_topic，也不要过度切分；只有明显换主题才用 new_book。"""


class TopicDecision(BaseModel):
    """LITE_MODEL 的话题判定输出。"""

    relation: str = Field(default=_SAME_TOPIC, description="same_topic / new_chapter / new_book")
    reason: str = Field(default="", description="不超过 20 字的理由")


# ---------------------------------------------------------------- 结果对象

@dataclass
class ToolInvocation:
    """一次工具调用的可观测记录（用于 CLI 提示与落盘）。"""

    name: str
    arguments: dict[str, Any]
    result: str
    call_id: str = ""

    def brief(self) -> str:
        args = ", ".join(f"{key}={value!r}" for key, value in self.arguments.items())
        return f"{self.name}({args})"


@dataclass
class TurnResult:
    """一轮对话的完整结果，供 CLI 打印轻量提示。"""

    reply: str
    book_id: int
    chapter_id: int
    book_title: str
    chapter_seq: int
    action: str = _SAME_TOPIC
    reason: str = ""
    sealed_book_id: int | None = None
    recalled: list[RetrievalHit] = field(default_factory=list)
    tools: list[ToolInvocation] = field(default_factory=list)
    degraded: bool = False
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class CloseResult:
    """封存结果。"""

    book_id: int
    title: str
    chapter_count: int
    char_count: int
    summary: str


# ---------------------------------------------------------------- 工具定义

OPEN_BOOK_TOOL = make_tool(
    "open_book",
    "翻开一本历史书，读取指定章节的原文（逐字稿）。当需要具体细节、原话或时间线时使用。",
    {
        "properties": {
            "book_id": {"type": "integer", "description": "要翻开的书的 id"},
            "chapter_range": {
                "type": "string",
                "description": "章节范围，如 '1-3'、'2'、'all'；省略表示整本",
            },
        }
    },
    ["book_id"],
)

SEARCH_LIBRARY_TOOL = make_tool(
    "search_library",
    "在整座图书馆里再做一次检索。当用户提到新的实体（人名/项目/地点/概念）而你手上没有对应记忆时使用。",
    {
        "properties": {
            "query": {"type": "string", "description": "检索词，尽量用具体名词"},
            "top_k": {"type": "integer", "description": "返回条数，默认 5"},
        }
    },
    ["query"],
)

BUTLER_TOOLS = [OPEN_BOOK_TOOL, SEARCH_LIBRARY_TOOL]


# ---------------------------------------------------------------- 小工具

def _one_line(text: str, limit: int) -> str:
    """压成单行并截断，用于标题/摘要。"""
    flattened = re.sub(r"\s+", " ", (text or "").strip())
    if len(flattened) <= limit:
        return flattened
    return flattened[: limit - 1] + "…"


def _parse_chapter_range(
    chapter_range: str | None, chapters: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """把 '1-3' / '2' / 'all' / None 解析成章节列表。"""
    if not chapters:
        return []
    raw = (chapter_range or "").strip().lower()
    if raw in ("", "all", "*", "全部"):
        return list(chapters)

    wanted: set[int] = set()
    for chunk in raw.split(","):
        chunk = chunk.strip()
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", chunk)
        if match:
            low, high = int(match.group(1)), int(match.group(2))
            wanted.update(range(min(low, high), max(low, high) + 1))
            continue
        single = re.fullmatch(r"\d+", chunk)
        if single:
            wanted.add(int(chunk))
    if not wanted:
        return list(chapters)
    return [chapter for chapter in chapters if int(chapter["seq"]) in wanted]


# ---------------------------------------------------------------- 管家

class Butler:
    """管家。一个有状态的对话对象，持有一条正在写的书/章。"""

    def __init__(
        self,
        db: LibraryDB,
        llm: LLMClient | None = None,
        retriever: Retriever | None = None,
        settings: Settings | None = None,
        vector_store: Any | None = None,
        auto_review: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db
        self.llm = llm if llm is not None else LLMClient(settings=self.settings)
        self.retriever = retriever or Retriever(db, vector_store=vector_store, settings=self.settings)
        self.vector_store = vector_store
        #: 封存后是否自动把书排进睡眠复盘队列（CLI 打开，单元测试默认关闭）
        self.auto_review = bool(auto_review)

        self.current_book_id: int | None = None
        self.current_chapter_id: int | None = None
        self.pending_reviews: list[int] = []
        self._turn_refs: set[int] = set()
        self._tool_log: list[ToolInvocation] = []
        self._last_usage: dict[str, int] = {}

    # ------------------------------------------------------------ L1

    def ensure_l1(self) -> dict[str, Any]:
        """启动时若还没有任何版本，写入第 1 版初始人设。"""
        return ensure_core_memory(self.db, self.settings.strategy_max_chars)

    def l1_system_message(self) -> dict[str, str]:
        """组装 L1 三区，固定顺序：基因 → 档案卡 → 策略。"""
        memory = self.ensure_l1()
        card = memory.get("user_profile_card") or {}
        try:
            card_text = json.dumps(card, ensure_ascii=False, indent=2)
        except (TypeError, ValueError):  # pragma: no cover - 兜底
            card_text = str(card)
        strategies = (memory.get("evolving_strategies") or "").strip()

        parts = [
            memory.get("immutable_persona") or IMMUTABLE_PERSONA,
            "\n【用户档案卡 · 客观事实】\n" + card_text,
            "\n【动态默契策略】\n" + (strategies or "（暂无，会随每次复盘逐步沉淀）"),
            "\n【工具使用】\n"
            "- 需要具体细节、原话、时间线时，调用 open_book 翻原文。\n"
            "- 用户提到你记忆里没有的实体（人名/项目/地点）时，调用 search_library 再搜一次。\n"
            "- 不需要时就正常回答，不要为了显得有记忆而强行翻书。",
        ]
        return {"role": "system", "content": "\n".join(parts)}

    # ------------------------------------------------------------ 书籍生命周期

    def _last_activity(self, book_id: int) -> datetime | None:
        rows = self.db.list_messages(book_id)
        stamps = [parse_iso(row["created_at"]) for row in rows if row["created_at"]]
        if stamps:
            return max(stamps)
        book = self.db.get_book(book_id)
        if book and book.get("updated_at"):
            return parse_iso(book["updated_at"])
        return None

    def _is_timed_out(self, book_id: int, now: datetime | None = None) -> bool:
        last = self._last_activity(book_id)
        if last is None:
            return False
        moment = now or utc_now()
        return (moment - last) > timedelta(hours=float(self.settings.book_timeout_hours))

    def start_book(self, first_text: str, topic: str | None = None) -> int:
        """新建一本书，并立刻开出第 1 章。"""
        book_id = self.db.create_book(
            title=_one_line(first_text, 24) or "未命名对话",
            topic=topic or _one_line(first_text, 12),
        )
        self.current_book_id = book_id
        self.current_chapter_id = self.start_chapter(book_id)
        return book_id

    def start_chapter(self, book_id: int) -> int:
        """在同一本书下开新的一章（联想跃迁）。"""
        if self.current_chapter_id is not None and book_id == self.current_book_id:
            # 离开旧章前先固化它的原文快照
            self._finalize_chapter(self.current_chapter_id)
        seq = self.db.next_chapter_seq(book_id)
        chapter_id = self.db.add_chapter(book_id, seq, summary="", raw_text="", title="")
        self.current_chapter_id = chapter_id
        return chapter_id

    def _latest_open_book(self) -> dict[str, Any] | None:
        books = self.db.list_books(status="open", limit=1)
        return books[0] if books else None

    def _resume_or_start(self, text: str) -> tuple[str, int | None]:
        """决定本轮使用哪本书。返回 `(action, 被自动封存的书 id)`。"""
        open_book = self._latest_open_book()
        if open_book is None:
            self.start_book(text)
            return _NEW_BOOK, None

        book_id = int(open_book["id"])
        if self._is_timed_out(book_id):
            self._finalize_and_seal(book_id)
            self.start_book(text)
            return "timeout_new_book", book_id

        # 未超时：恢复这本书与它最后一章
        self.current_book_id = book_id
        chapters = self.db.list_chapters(book_id)
        self.current_chapter_id = int(chapters[-1]["id"]) if chapters else self.start_chapter(book_id)
        return _SAME_TOPIC, None

    # ------------------------------------------------------------ 话题判定

    def decide_topic(self, text: str) -> tuple[str, str, bool]:
        """用 LITE_MODEL 判定三分类。返回 `(action, reason, degraded)`。"""
        messages = [
            {"role": "system", "content": TOPIC_ROUTER_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            decision = self.llm.chat_json(messages, TopicDecision, role="lite", temperature=0.0)
            relation = _TOPIC_ALIASES.get((decision.relation or "").strip().lower(), _SAME_TOPIC)
            return relation, _one_line(decision.reason, 40), False
        except (LLMError, ValueError, TypeError) as exc:
            # 判定失败一律保守不切分，绝不阻塞对话（DESIGN.md §9.1.4）
            return _SAME_TOPIC, f"判定失败，保守沿用当前章节：{type(exc).__name__}", True

    def _route_turn(self, text: str) -> tuple[str, str, bool, int | None]:
        """完整的分书/分章决策，返回 `(action, reason, degraded, sealed_book_id)`。"""
        action, sealed = self._resume_or_start(text)
        if action == "timeout_new_book":
            return (
                action,
                f"距上次对话超过 {self.settings.book_timeout_hours:g} 小时，强制封存后开新书",
                False,
                sealed,
            )
        if action == _NEW_BOOK:
            return action, "开新书", False, sealed

        assert self.current_book_id is not None
        relation, reason, degraded = self.decide_topic(text)

        if relation == _NEW_BOOK:
            sealed_id = self.current_book_id
            self._finalize_and_seal(sealed_id)
            self.start_book(text)
            return _NEW_BOOK, reason, degraded, sealed_id

        if relation == _NEW_CHAPTER:
            assert self.current_book_id is not None
            self.start_chapter(self.current_book_id)
            return _NEW_CHAPTER, reason, degraded, sealed

        # same_topic：确保有当前章
        if self.current_chapter_id is None:
            assert self.current_book_id is not None
            self.current_chapter_id = self.start_chapter(self.current_book_id)
        return _SAME_TOPIC, reason, degraded, sealed

    # ------------------------------------------------------------ 召回

    def recall(self, query: str) -> tuple[str, list[RetrievalHit]]:
        """检索 + 预算裁剪，返回可直接注入的文本与命中列表。"""
        hits = self.retriever.search(query, top_k=self.settings.default_top_k)
        # 当前这本书自己的内容不必再"召回"进来，它就在上下文里
        filtered = [hit for hit in hits if hit.book_id != self.current_book_id]
        budget = int(self.settings.recall_token_budget)
        kept = fit_budget(filtered, budget=budget)

        if not kept:
            # 明确告知"没有记忆"，配合人格设定抑制模型编造回忆
            return (
                "【本轮召回】没有检索到相关的历史记录。\n"
                "（这意味着你对这件事还没有任何记忆，请当作第一次听说，"
                "不要声称记得对方的职业、公司、家人或任何具体经历。）",
                [],
            )

        lines = ["【本轮召回 · 可按需参考，不要生硬套用】"]
        for hit in kept:
            summary = _one_line(hit.chapter_summary, 80) or "（该章暂无摘要）"
            where = f"《{hit.book_title}》"
            if hit.chapter_id is not None:
                where += f" 第{hit.chapter_id}章片段"
            lines.append(f"- {where}（相关度 {hit.score:.4f}）：{summary}")
        text = "\n".join(lines)

        cbr_block = self.cbr_alerts(kept)
        if cbr_block:
            text = f"{text}\n\n{cbr_block}"
        return text, kept

    def cbr_alerts(self, hits: Sequence[RetrievalHit]) -> str:
        """把召回书里命中的 CBR 判例整理成醒目的提示块（DESIGN.md §9.3）。"""
        lines: list[str] = []
        seen: set[int] = set()
        for hit in hits:
            book_id = int(hit.book_id)
            if book_id in seen:
                continue
            seen.add(book_id)
            book = self.db.get_book(book_id)
            if not book:
                continue
            cbr = book.get("cbr") or {}
            symptoms = [str(item).strip() for item in (cbr.get("trigger_symptoms") or []) if str(item).strip()]
            axiom = str(cbr.get("core_axiom") or "").strip()
            if not symptoms or not axiom:
                continue
            domain = str(cbr.get("cbr_domain") or "").strip() or "未标注"
            lines.append(f"- 《{book.get('title', '')}》｜领域：{domain}")
            lines.append(f"  当时出现的症状：{'、'.join(symptoms)}")
            lines.append(f"  归纳出的公理：{axiom}")

        if not lines:
            return ""

        return "\n".join(
            [
                "【⚡ 判例命中 · 你过去踩过同类的坑】",
                "以下是你自己沉淀的复盘。只有当用户此刻的处境真的对上号时才用：",
                "- 要用他**眼前的具体事**去点醒，不要照本宣科背诵公理；",
                "- 不要说「根据过往判例」「系统提示」这类机械话术；",
                "- 如果对不上，就当没看见，别硬套。",
                "",
                *lines,
            ]
        )

    def _history(self, book_id: int, limit: int = HISTORY_MESSAGE_LIMIT) -> list[dict[str, Any]]:
        """最近的对白，用于还原多轮上下文（不含工具消息与切分元数据）。"""
        rows = self.db.list_messages(book_id)
        kept = [
            row
            for row in rows
            if row["role"] in ("user", "assistant")
            and not row["tool_name"]
            and (row["content"] or "").strip()
        ]
        return [{"role": row["role"], "content": row["content"]} for row in kept[-limit:]]

    # ------------------------------------------------------------ 工具

    def _chapter_text(self, chapter: dict[str, Any]) -> str:
        """优先用归档原文，没有就用 messages 现场重建逐字稿。"""
        raw = (chapter.get("raw_text") or "").strip()
        if raw:
            return raw
        book_id = int(chapter["book_id"])
        rows = self.db.list_messages(book_id)
        lines: list[str] = []
        for row in rows:
            if row.get("chapter_id") != chapter["id"]:
                continue
            if row["role"] not in ("user", "assistant") or row["tool_name"]:
                continue
            speaker = "我" if row["role"] == "user" else "管家"
            lines.append(f"{speaker}：{row['content']}")
        return "\n".join(lines)

    def _tool_open_book(self, book_id: int, chapter_range: str | None = None) -> str:
        book = self.db.get_book(int(book_id))
        if book is None:
            return f"没有 id={book_id} 的书，可能记错了编号。"
        chapters = self.db.list_chapters(int(book_id))
        if not chapters:
            return f"《{book['title']}》还没有任何章节内容。"

        selected = _parse_chapter_range(chapter_range, chapters)
        if not selected:
            return f"《{book['title']}》没有匹配 {chapter_range!r} 的章节。"

        self._turn_refs.add(int(book_id))
        blocks: list[str] = []
        for chapter in selected:
            body = self._chapter_text(chapter)
            limit = int(self.settings.max_chapter_chars)
            truncated = len(body) > limit
            if truncated:
                body = body[:limit] + "\n……（本章过长，已截断）"
            header = f"【第{chapter['seq']}章 {chapter['title'] or '未命名'}】"
            blocks.append(f"{header}\n{body or '（本章暂无内容）'}")
        return "\n\n".join(blocks)

    def _tool_search_library(self, query: str, top_k: int = 5) -> str:
        if not (query or "").strip():
            return "检索词为空，无法检索。"
        hits = self.retriever.search(query, top_k=int(top_k or 5))
        if not hits:
            return f"没有检索到与「{query}」相关的记忆。"

        lines = [f"检索「{query}」的结果："]
        for hit in hits:
            self._turn_refs.add(int(hit.book_id))
            summary = _one_line(hit.chapter_summary, 60) or "（无摘要）"
            lines.append(f"- [id={hit.book_id}] 《{hit.book_title}》：{summary}")
        lines.append("（需要细节可再调用 open_book 翻阅 [id=...] 对应的书）")
        return "\n".join(lines)

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "open_book":
            return self._tool_open_book(
                arguments.get("book_id", 0), arguments.get("chapter_range")
            )
        if name == "search_library":
            return self._tool_search_library(
                arguments.get("query", ""), arguments.get("top_k", 5)
            )
        return f"未知工具 {name}，可用工具：open_book、search_library。"

    @property
    def tools(self) -> list[dict[str, Any]]:
        return BUTLER_TOOLS

    # ------------------------------------------------------------ 一轮对话

    def respond(self, user_text: str) -> TurnResult:
        """处理一轮用户输入：路由 → 召回 → 调模型 → 落盘。"""
        text = (user_text or "").strip()
        if not text:
            raise ValueError("用户输入为空")

        self.ensure_l1()
        self._turn_refs = set()
        self._tool_log = []

        # 1) 分书 / 分章
        action, reason, degraded, sealed_book_id = self._route_turn(text)
        assert self.current_book_id is not None and self.current_chapter_id is not None
        book_id = self.current_book_id
        chapter_id = self.current_chapter_id

        # 2) 检索 + 预算（在写入本条 user 消息之前，避免召回自己）
        recall_text, recalled = self.recall(text)
        self._turn_refs = {hit.book_id for hit in recalled if hit.book_id != book_id}

        # 3) 历史上下文（同样在落盘本条 user 前取）
        history = self._history(book_id)

        # 4) 落盘 user 消息
        user_message_id = self.db.add_message(
            book_id,
            "user",
            text,
            chapter_id=chapter_id,
            referenced_book_ids=sorted(self._turn_refs),
        )

        # 5) 组装并调用
        messages: list[dict[str, Any]] = [
            self.l1_system_message(),
            {"role": "system", "content": recall_text},
            *history,
            {"role": "user", "content": text},
        ]

        def router(name: str, arguments: dict[str, Any]) -> str:
            result = self._dispatch_tool(name, arguments)
            self._tool_log.append(
                ToolInvocation(name=name, arguments=dict(arguments), result=str(result))
            )
            return result

        try:
            result = self.llm.chat_with_tools(
                messages, self.tools, router, role="chat"
            )
        except LLMToolError:
            # 工具循环失控：退化为无工具的普通补全，保证这一轮有答复
            result = self.llm.chat(messages, role="chat")
        except LLMError:
            # 本轮失败：把刚写入的 user 消息撤回，保持记忆干净
            self.db.delete_message(user_message_id)
            raise
        self._last_usage = dict(result.usage or {})

        reply = (result.text or "").strip() or "（这一轮我没有生成有效回答，要不要再说一次？）"
        refs = sorted(self._turn_refs)

        # 6) 落盘工具链路
        trace_by_name = list(result.tool_trace)
        for index, invocation in enumerate(self._tool_log):
            call_id = ""
            if index < len(trace_by_name):
                call_id = trace_by_name[index].id
            self.db.add_message(
                book_id,
                "tool",
                invocation.result,
                chapter_id=chapter_id,
                referenced_book_ids=refs,
                tool_name=invocation.name,
                tool_call_id=call_id or None,
            )

        # 7) 落盘 assistant 回复
        self.db.add_message(
            book_id,
            "assistant",
            reply,
            chapter_id=chapter_id,
            referenced_book_ids=refs,
        )

        # 8) 切分判定留痕（tool_name 标记，不进入历史上下文）
        self.db.add_message(
            book_id,
            "system",
            json.dumps({"action": action, "reason": reason, "degraded": degraded}, ensure_ascii=False),
            chapter_id=chapter_id,
            tool_name="topic_router",
        )

        # 9) 刷新被引用书的联想边
        self._touch_links(book_id, refs)

        book = self.db.get_book(book_id) or {}
        chapter = self.db.get_chapter(chapter_id) or {}
        return TurnResult(
            reply=reply,
            book_id=book_id,
            chapter_id=chapter_id,
            book_title=book.get("title", ""),
            chapter_seq=int(chapter.get("seq", 0)),
            action=action,
            reason=reason,
            sealed_book_id=sealed_book_id,
            recalled=recalled,
            tools=list(self._tool_log),
            degraded=degraded,
            usage=self._last_usage,
        )

    # ------------------------------------------------------------ 图边维护

    def _touch_links(self, book_id: int, referenced: Iterable[int]) -> None:
        """本轮实际用到的书 → 刷新/建立联想边（DESIGN.md §9.1.4）。"""
        for ref in referenced:
            ref_id = int(ref)
            if ref_id == book_id:
                continue
            if self.db.get_book(ref_id) is None:
                continue
            touched = self.db.touch_link_between(book_id, ref_id, delta=0.02)
            if touched is None:
                self.db.upsert_link(
                    book_id,
                    ref_id,
                    weight=0.3,
                    half_life_days=float(self.settings.link_half_life_days),
                    created_by="model",
                )

    # ------------------------------------------------------------ 封存

    def _chapter_transcript(self, chapter_id: int) -> str:
        chapter = self.db.get_chapter(chapter_id)
        if chapter is None:
            return ""
        rows = self.db.list_messages(int(chapter["book_id"]))
        lines: list[str] = []
        for row in rows:
            if row.get("chapter_id") != chapter_id:
                continue
            if row["role"] not in ("user", "assistant") or row["tool_name"]:
                continue
            content = (row["content"] or "").strip()
            if not content:
                continue
            speaker = "我" if row["role"] == "user" else "管家"
            lines.append(f"{speaker}：{content}")
        return "\n".join(lines)

    def _finalize_chapter(self, chapter_id: int) -> dict[str, Any] | None:
        """把该章的原文快照汇总进 chapters.raw_text，并刷新 FTS / 向量。"""
        chapter = self.db.get_chapter(chapter_id)
        if chapter is None:
            return None
        transcript = self._chapter_transcript(chapter_id)
        if not transcript:
            return chapter

        first_user = transcript.split("\n")[0]
        first_user = first_user[2:] if first_user.startswith("我：") else first_user
        self.db.update_chapter(
            chapter_id,
            title=_one_line(first_user, 20) or f"第{chapter['seq']}章",
            summary=_one_line(transcript, 80),
            raw_text=transcript,
        )
        updated = self.db.get_chapter(chapter_id) or chapter

        if self.vector_store is not None:
            try:
                text = f"{updated.get('title', '')}。{transcript}"
                self.vector_store.upsert_chapters(
                    [(chapter_id, text)], [{"chapter_id": chapter_id}]
                )
            except Exception:  # noqa: BLE001 - 向量失败不能影响封存
                pass
        return updated

    def _finalize_and_seal(self, book_id: int) -> str:
        """封存整本书：逐章固化原文，再标记 sealed 并写全书摘要。"""
        chapters = self.db.list_chapters(book_id)
        summaries: list[str] = []
        for chapter in chapters:
            updated = self._finalize_chapter(int(chapter["id"]))
            if updated and updated.get("summary"):
                summaries.append(updated["summary"])
        book_summary = _one_line("；".join(summaries), 500)
        self.db.seal_book(book_id, summary=book_summary)
        if self.current_book_id == book_id:
            self.current_book_id = None
            self.current_chapter_id = None
        # 交给 Phase 3 复盘（CLI 驱动，见 run_pending_reviews）
        if self.auto_review and book_id not in self.pending_reviews:
            self.pending_reviews.append(book_id)
        return book_summary

    def close_current_book(self) -> CloseResult | None:
        """`/close`：手动封存当前书（Phase 3 的复盘入口留给 sleep_cycle）。"""
        if self.current_book_id is None:
            return None
        book_id = self.current_book_id
        book = self.db.get_book(book_id) or {}
        summary = self._finalize_and_seal(book_id)
        chapters = self.db.list_chapters(book_id)
        total_chars = sum(int(chapter.get("char_count") or 0) for chapter in chapters)
        return CloseResult(
            book_id=book_id,
            title=book.get("title", ""),
            chapter_count=len(chapters),
            char_count=total_chars,
            summary=summary,
        )

    # ------------------------------------------------------------ 只读视图

    def shelf(self, limit: int = 50) -> list[dict[str, Any]]:
        """书架：书 + 章节数。"""
        books = self.db.list_books(limit=limit)
        for book in books:
            book["chapter_count"] = len(self.db.list_chapters(int(book["id"])))
        return books

    def memory_view(self) -> dict[str, Any]:
        """当前 L1 视图（给 /memory 用）。"""
        memory = self.ensure_l1()
        return {
            "version_id": memory.get("version_id"),
            "immutable_persona": memory.get("immutable_persona", ""),
            "user_profile_card": memory.get("user_profile_card", {}),
            "evolving_strategies": memory.get("evolving_strategies", ""),
            "strategy_chars": len(memory.get("evolving_strategies") or ""),
            "strategy_limit": int(self.settings.strategy_max_chars),
            "created_at": memory.get("created_at"),
            "total_versions": self.db.count("core_memory_versions"),
        }

    def rollback_memory(self, version_id: int) -> int:
        """`/rollback <version_id>`，返回新产生的版本号。"""
        return self.db.rollback_core_memory(int(version_id))

    # ------------------------------------------------------------ Phase 3 复盘

    def run_pending_reviews(self, force: bool = False) -> list[Any]:
        """对本次会话中封存的书执行睡眠复盘，返回 `SleepReport` 列表。"""
        from .sleep_cycle import ReviewFailure, SleepCycle, SleepError

        cycle = SleepCycle(
            db=self.db,
            llm=self.llm,
            settings=self.settings,
            vector_store=self.vector_store,
        )
        reports: list[Any] = []
        while self.pending_reviews:
            book_id = self.pending_reviews.pop(0)
            try:
                reports.append(cycle.run(book_id, force=force))
            except SleepError as exc:
                book = self.db.get_book(book_id) or {}
                reports.append(
                    ReviewFailure(
                        book_id=book_id,
                        title=book.get("title", f"#{book_id}"),
                        error=str(exc),
                    )
                )
        return reports

    def run_sleep_for(self, book_id: int, force: bool = False) -> Any:
        """对指定书执行复盘（`/sleep <id>`）。"""
        from .sleep_cycle import SleepCycle

        cycle = SleepCycle(
            db=self.db,
            llm=self.llm,
            settings=self.settings,
            vector_store=self.vector_store,
        )
        if book_id in self.pending_reviews:
            self.pending_reviews.remove(book_id)
        return cycle.run(int(book_id), force=force)

    def sleep_backlog(self, force: bool = False) -> list[Any]:
        """复盘所有尚未复盘（或 `force` 时全部）的已封存书籍。"""
        from .sleep_cycle import ReviewFailure, SleepCycle, SleepError

        cycle = SleepCycle(
            db=self.db,
            llm=self.llm,
            settings=self.settings,
            vector_store=self.vector_store,
        )
        targets = self.db.list_sealed(limit=20) if force else self.db.list_unreviewed_sealed(limit=20)
        reports: list[Any] = []
        for book in targets:
            book_id = int(book["id"])
            if book_id in self.pending_reviews:
                self.pending_reviews.remove(book_id)
            try:
                reports.append(cycle.run(book_id, force=force))
            except SleepError as exc:
                reports.append(
                    ReviewFailure(
                        book_id=book_id,
                        title=book.get("title", f"#{book_id}"),
                        error=str(exc),
                    )
                )
        return reports

    def recall_token_estimate(self, hits: Sequence[RetrievalHit]) -> int:
        """召回摘要的 token 粗估（供调试/测试使用）。"""
        return sum(approx_tokens(hit.chapter_summary) for hit in hits)

    # ------------------------------------------------------------ Phase 5 可视化支持

    def detach_current_book(self) -> None:
        """放开当前书（不封存），用于 Web 会话重置或切换。"""
        self.current_book_id = None
        self.current_chapter_id = None

    def current_context(self) -> dict[str, Any] | None:
        """当前正在写的书 + 章，供右侧"大脑透视"展示。"""
        if self.current_book_id is None:
            return None
        book = self.db.get_book(self.current_book_id)
        if book is None:
            return None
        chapters = self.db.list_chapters(self.current_book_id)
        seq = 0
        title = ""
        if self.current_chapter_id is not None:
            for chapter in chapters:
                if int(chapter["id"]) == int(self.current_chapter_id):
                    seq = int(chapter["seq"])
                    title = chapter.get("title") or ""
                    break
        return {
            "book_id": int(book["id"]),
            "title": book.get("title", ""),
            "chapter_id": self.current_chapter_id,
            "chapter_seq": seq,
            "chapter_title": title,
            "chapter_count": len(chapters),
            "message_count": len(self.db.list_messages(int(book["id"]))),
        }

    def recent_dialogue(self, limit: int = 40) -> list[dict[str, Any]]:
        """当前书的对白（仅 user/assistant，供 Web 聊天区回显）。"""
        if self.current_book_id is None:
            return []
        rows = self.db.list_messages(self.current_book_id)
        return [
            {
                "role": row["role"],
                "content": row["content"],
                "created_at": row.get("created_at", ""),
            }
            for row in rows
            if row["role"] in ("user", "assistant") and not row["tool_name"]
        ][-limit:]

    def cbr_cards(self, limit: int = 200) -> list[dict[str, Any]]:
        """CBR 判例墙数据：所有带 cbr_json 的书。"""
        cards: list[dict[str, Any]] = []
        for book in self.db.list_books(limit=limit):
            cbr = book.get("cbr")
            if not cbr:
                continue
            symptoms = [str(item) for item in (cbr.get("trigger_symptoms") or []) if str(item).strip()]
            axiom = str(cbr.get("core_axiom") or "").strip()
            if not symptoms or not axiom:
                continue
            cards.append(
                {
                    "book_id": int(book["id"]),
                    "title": book.get("title", ""),
                    "domain": str(cbr.get("cbr_domain") or "未标注"),
                    "symptoms": symptoms,
                    "axiom": axiom,
                    "confidence": float(cbr.get("confidence") or 0.0),
                    "summary": book.get("summary", ""),
                }
            )
        cards.sort(key=lambda card: card["confidence"], reverse=True)
        return cards


# ---------------------------------------------------------------- 工厂

def build_butler(db: LibraryDB | None = None, settings: Settings | None = None) -> Butler:
    """按 .env 配置组装一个可直接对话的管家（含向量库）。"""
    resolved = settings or get_settings()
    resolved.ensure_data_dirs()
    database = db or LibraryDB(resolved.db_path)

    store = None
    try:
        from .vector_store import build_vector_store

        store = build_vector_store(resolved)
    except Exception:  # noqa: BLE001 - 向量不可用时自动降级为纯 BM25
        store = None

    return Butler(db=database, settings=resolved, vector_store=store)