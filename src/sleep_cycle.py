"""Phase 3 睡眠复盘：合书后台演化（DESIGN.md §9.2）。

四步流水线（全部使用 `SLEEP_MODEL`）：

1. **章节梳理与双层摘要**：为每一章产出高质量 title/summary，重算原文快照，
   一次性批量重建 `chapters_fts` / `books_fts` 并同步 ChromaDB 向量。
2. **CBR 判例提炼**：仅当本书确有值得沉淀的困境应对时，写入
   `cbr_json = {cbr_domain, trigger_symptoms, core_axiom, confidence}`。
3. **关联边重算打分**：按 `messages.referenced_book_ids` 评估被引书的实际帮助度，
   提升或大幅降低 `links.weight`；连续无效达阈值则断链（`is_severed=1`）。
   `created_by='user'` 的边享受更高容错。
4. **L1 增量微调**：合并客观事实、微调策略；`evolving_strategies` 合并同类项后
   严格 ≤ `STRATEGY_MAX_CHARS`；每次变动新增一条 `core_memory_versions` 快照，
   保证 `/rollback` 可用。`immutable_persona` 严禁变动。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .db import LibraryDB, to_iso
from .llm_client import LLMClient, LLMError
from .persona import ensure_core_memory

#: 单章送进模型的原文上限（控制 token）
CHAPTER_EXCERPT_CHARS = 1200

#: 每本书最多送给模型的章节数（超出只送后段，保护上下文）
MAX_CHAPTERS_PER_REVIEW = 12

#: CBR 只在置信度达到该值时入库（DESIGN.md §9.2②）
CBR_MIN_CONFIDENCE = 0.5

#: 帮助度低于该值记为"无效引用"
INEFFECTIVE_BELOW = 0.3

#: 帮助度达到该值视为"确有帮助"
HELPFUL_ABOVE = 0.6

#: 边权调整幅度系数
WEIGHT_STEP = 0.4

#: 用户确认的边需要达到多少倍阈值才允许自动切断（更高容错）
USER_EDGE_TOLERANCE = 2


class SleepError(RuntimeError):
    """复盘失败（模型异常/数据缺失），调用方可提示后重试。"""


# ---------------------------------------------------------------- 结构化输出

class ChapterDigest(BaseModel):
    """单章的摘要层。"""

    seq: int = Field(description="章节序号，必须与原章节一致")
    title: str = Field(default="", description="不超过 20 字的小标题")
    summary: str = Field(default="", description="120~200 字的章节摘要")


class BookDigest(BaseModel):
    """整书双层摘要。"""

    book_title: str = Field(default="", description="不超过 20 字的书名")
    book_summary: str = Field(default="", description="150~300 字的整书摘要")
    chapters: list[ChapterDigest] = Field(default_factory=list)


class CBRDigest(BaseModel):
    """融合判例索引。"""

    is_worth_recording: bool = Field(default=False, description="是否值得沉淀为判例")
    cbr_domain: str = Field(default="", description="困境领域，如 工作/亲密关系/健康")
    trigger_symptoms: list[str] = Field(default_factory=list, description="同类困境的触发症状")
    core_axiom: str = Field(default="", description="一句话核心公理")
    confidence: float = Field(default=0.0, description="0.0~1.0 置信度")


class LinkJudgement(BaseModel):
    book_id: int
    helpfulness: float = Field(default=0.0, description="0.0~1.0 实际帮助度")
    reason: str = Field(default="", description="不超过 30 字")


class LinkReview(BaseModel):
    judgements: list[LinkJudgement] = Field(default_factory=list)


class ProfilePatch(BaseModel):
    """L1 增量更新（只增改，不整体重写）。"""

    fact_updates: dict[str, str] = Field(default_factory=dict, description="客观事实键值增量")
    goal_additions: list[str] = Field(default_factory=list)
    taboo_additions: list[str] = Field(default_factory=list)
    strategy_additions: list[str] = Field(default_factory=list, description="新增引导策略，每条一句话")
    strategy_removals: list[str] = Field(default_factory=list, description="要淘汰的旧策略原文片段")


# ---------------------------------------------------------------- 结果对象

@dataclass
class LinkChange:
    """一条关联边的评分结果。"""

    book_id: int
    book_title: str
    helpfulness: float
    before: float
    after: float
    severed: bool = False
    created: bool = False
    created_by: str = "model"
    ineffective_count: int = 0

    def describe(self) -> str:
        arrow = f"{self.before:.2f} → {self.after:.2f}"
        if self.created:
            arrow = f"新建 {self.after:.2f}"
        tail = "（已断链）" if self.severed else ""
        return f"《{self.book_title}》 帮助度 {self.helpfulness:.2f} · 权重 {arrow}{tail}"


@dataclass
class SleepReport:
    """一次复盘的完整结果，供 CLI 打印。"""

    book_id: int
    title: str
    book_summary: str = ""
    chapter_updates: int = 0
    cbr: dict[str, Any] | None = None
    cbr_skipped_reason: str = ""
    link_changes: list[LinkChange] = field(default_factory=list)
    memory_version: int | None = None
    memory_changed: bool = False
    memory_notes: list[str] = field(default_factory=list)
    skipped: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def has_cbr(self) -> bool:
        return bool(self.cbr)


@dataclass
class ReviewFailure:
    """复盘失败记录（CLI 用它提示"可重试"，书保持未复盘状态）。"""

    book_id: int
    title: str
    error: str
    failed: bool = True
    skipped: bool = False
    memory_changed: bool = False


# ---------------------------------------------------------------- 提示词

REVIEW_SYSTEM = """你是长期记忆图书馆的「整理员」，负责把一段已经结束的对话整理成可检索的记忆。

要求：
- 忠实于对话原文，不虚构未出现的信息。
- 章节 summary 要写"这一段在讨论什么、用户的状态/结论如何"，便于未来检索命中。
- 书名要具体、能一眼认出主题，不超过 20 字。
- 只输出 JSON。"""

CBR_SYSTEM = """你负责判断一段对话是否值得沉淀为「融合判例索引（CBR）」。

只有当对话里存在**可复用的困境应对经验**（踩过的坑、奏效/失效的做法、处事复盘）时才值得记录。
日常闲聊、单纯的情绪倾诉但没有结论、没有可复用经验时，一律 is_worth_recording=false。

- cbr_domain：困境领域，如 工作推进 / 亲密关系 / 健康作息 / 决策犹豫。
- trigger_symptoms：将来出现同类困境时可以先验命中的"症状"，2~5 条，每条不超过 15 字。
- core_axiom：一句话核心公理，不超过 50 字。
- confidence：你对"这条公理真的可复用"的把握，0.0~1.0。
只输出 JSON。"""

LINK_SYSTEM = """你负责评估"引用历史书是否真的帮上了忙"。

给你本书上下文和若干本在这段对话里被召回/翻阅过的历史书摘要。请为每一本打分：
- 1.0 = 直接推动了对话进展（提供了具体事实、可复用的做法或被采纳的结论）
- 0.5 = 沾边但没真正起作用
- 0.0 = 完全无关、明显误召回，甚至把话题带偏
宁可给低分，也不要为了显得有记忆而给高分。只输出 JSON。"""

MEMORY_SYSTEM = """你负责维护"管家对用户的长期认知"，只做**增量更新**。

规则：
- fact_updates：只写对话中**用户明确陈述过**的客观事实（养猫、居住地、职业、家人、健康诊断等），键用简短名词。
- goal_additions / taboo_additions：用户明确的目标与禁忌。
- strategy_additions：从这次对话里总结出的、将来能用的引导策略，一句话一条，必须具体可执行。
- strategy_removals：如果你认为某条旧策略已被证伪或过时，把它的原文片段放进来。
- 不要臆测心理，不要写没有依据的内容。没有可更新的就都留空。只输出 JSON。"""


# ---------------------------------------------------------------- 工具函数

def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _one_line(text: str, limit: int) -> str:
    return _clip(re.sub(r"\s+", " ", (text or "").strip()), limit)


def _normalized(line: str) -> str:
    """用于合并同类项的归一化：去空白、标点、大小写。"""
    return re.sub(r"[\s，。、,.;；:：!！?？\-—…\"'“”‘’（）()【】\[\]]", "", (line or "").lower())


def merge_strategies(
    existing: Sequence[str],
    additions: Sequence[str],
    removals: Sequence[str],
    max_chars: int,
) -> tuple[str, list[str]]:
    """合并同类项并把策略压到 `max_chars` 以内。

    规则：先去重（归一化后相同视为同一条），再按 removals 淘汰，
    然后追加新条目；仍超限则从**最旧**的条目开始丢弃。
    返回 `(策略文本, 警告列表)`。
    """
    warnings: list[str] = []
    drop_marks = [_normalized(item) for item in removals if _normalized(item)]

    kept: list[str] = []
    seen: set[str] = set()
    for raw in list(existing) + list(additions):
        line = _one_line(raw, max_chars)
        if not line:
            continue
        key = _normalized(line)
        if not key or key in seen:
            continue
        if any(mark and (mark in key or key in mark) for mark in drop_marks):
            continue
        seen.add(key)
        kept.append(line)

    def joined(lines: Sequence[str]) -> str:
        return "\n".join(f"- {line}" for line in lines)

    text = joined(kept)
    while kept and len(text) > max_chars:
        if len(kept) == 1:
            # 只剩一条仍超限：截断保留，而不是把唯一策略也丢掉
            text = text[:max_chars]
            warnings.append("单条策略超限，已硬截断")
            break
        removed = kept.pop(0)
        warnings.append(f"策略超限，淘汰最早的一条：{_clip(removed, 20)}")
        text = joined(kept)

    if len(text) > max_chars:  # 兜底
        text = text[:max_chars]
        warnings.append("策略仍超限，已硬截断")
    return text, warnings


def _apply_patch_to_card(card: dict[str, Any], patch: ProfilePatch) -> tuple[dict[str, Any], bool]:
    """把增量补丁合进档案卡，返回 `(新卡, 是否有变化)`。"""
    merged = json.loads(json.dumps(card or {}, ensure_ascii=False))  # 深拷贝
    merged.setdefault("facts", {})
    merged.setdefault("goals", [])
    merged.setdefault("taboos", [])
    changed = False

    for key, value in (patch.fact_updates or {}).items():
        cleaned_key = _one_line(str(key), 40)
        cleaned_value = _one_line(str(value), 200)
        if not cleaned_key or not cleaned_value:
            continue
        if merged["facts"].get(cleaned_key) != cleaned_value:
            merged["facts"][cleaned_key] = cleaned_value
            changed = True

    for list_name, additions in (
        ("goals", patch.goal_additions),
        ("taboos", patch.taboo_additions),
    ):
        existing_keys = {_normalized(item) for item in merged[list_name]}
        for item in additions or []:
            cleaned = _one_line(item, 100)
            key = _normalized(cleaned)
            if not key or key in existing_keys:
                continue
            merged[list_name].append(cleaned)
            existing_keys.add(key)
            changed = True

    return merged, changed


def _transcript_by_chapter(db: LibraryDB, book_id: int) -> dict[int, str]:
    """按章节聚合逐字稿（以 messages 为事实源）。"""
    buckets: dict[int, list[str]] = {}
    for row in db.list_messages(book_id):
        if row["role"] not in ("user", "assistant") or row["tool_name"]:
            continue
        content = (row["content"] or "").strip()
        if not content:
            continue
        chapter_id = row.get("chapter_id")
        if chapter_id is None:
            continue
        speaker = "我" if row["role"] == "user" else "管家"
        buckets.setdefault(int(chapter_id), []).append(f"{speaker}：{content}")
    return {chapter_id: "\n".join(lines) for chapter_id, lines in buckets.items()}


# ---------------------------------------------------------------- 复盘器

class SleepCycle:
    """一本书的复盘流水线。"""

    def __init__(
        self,
        db: LibraryDB,
        llm: LLMClient,
        settings: Settings | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self.db = db
        self.llm = llm
        self.settings = settings or get_settings()
        self.vector_store = vector_store

    # ------------------------------------------------------------ 入口

    def run(self, book_id: int, force: bool = False) -> SleepReport:
        book = self.db.get_book(int(book_id))
        if book is None:
            raise SleepError(f"没有 id={book_id} 的书")

        report = SleepReport(book_id=int(book_id), title=book.get("title", ""))

        if book.get("reviewed_at") and not force:
            report.skipped = True
            report.book_summary = book.get("summary", "")
            report.cbr = book.get("cbr")
            return report

        # 未封存的书先平滑封存，保证"合书→复盘"时序一致
        if book.get("status") != "sealed":
            self.db.seal_book(int(book_id))

        chapters = self.db.list_chapters(int(book_id))
        if not chapters:
            report.warnings.append("这本书没有章节内容，跳过复盘")
            self.db.mark_book_reviewed(int(book_id))
            return report

        transcripts = _transcript_by_chapter(self.db, int(book_id))

        # ① 章节梳理 + 双层摘要
        digest = self._digest(book, chapters, transcripts)
        report.book_summary = digest.book_summary
        report.chapter_updates = self._apply_digest(int(book_id), book, chapters, digest, transcripts)

        # ② CBR 判例提炼
        report.cbr, report.cbr_skipped_reason = self._extract_cbr(book, digest, transcripts)

        # ③ 关联边重算
        report.link_changes = self._score_links(int(book_id), book, digest)

        # ④ L1 增量微调
        version, changed, notes, warnings = self._tune_memory(int(book_id), book, digest)
        report.memory_version = version
        report.memory_changed = changed
        report.memory_notes = notes
        report.warnings.extend(warnings)

        self.db.mark_book_reviewed(int(book_id))
        return report

    # ------------------------------------------------------------ ① 双层摘要

    def _digest(
        self,
        book: dict[str, Any],
        chapters: Sequence[dict[str, Any]],
        transcripts: dict[int, str],
    ) -> BookDigest:
        selected = list(chapters)[-MAX_CHAPTERS_PER_REVIEW:]
        payload = {
            "当前书名": book.get("title", ""),
            "章节": [
                {
                    "seq": chapter["seq"],
                    "原标题": chapter.get("title", ""),
                    "原文节选": _clip(transcripts.get(int(chapter["id"]), chapter.get("raw_text", "")), CHAPTER_EXCERPT_CHARS),
                }
                for chapter in selected
            ],
        }
        messages = [
            {"role": "system", "content": REVIEW_SYSTEM},
            {
                "role": "user",
                "content": "请为这段对话产出整书摘要与逐章摘要，严格按 JSON 输出：\n"
                + json.dumps(payload, ensure_ascii=False),
            },
        ]
        try:
            return self.llm.chat_json(messages, BookDigest, role="sleep", temperature=0.3)
        except LLMError as exc:
            raise SleepError(f"章节摘要生成失败：{exc}") from exc

    def _apply_digest(
        self,
        book_id: int,
        book: dict[str, Any],
        chapters: Sequence[dict[str, Any]],
        digest: BookDigest,
        transcripts: dict[int, str],
    ) -> int:
        """把摘要写回库，并在**单个事务**内重建 FTS + 同步向量。"""
        by_seq = {chapter["seq"]: chapter for chapter in chapters}
        updates: list[tuple[str, str, str, int, int]] = []  # title, summary, raw_text, chars, id

        for item in digest.chapters:
            chapter = by_seq.get(int(item.seq))
            if chapter is None:
                continue
            transcript = transcripts.get(int(chapter["id"]), chapter.get("raw_text") or "")
            title = _one_line(item.title, 24) or chapter.get("title") or f"第{item.seq}章"
            summary = _one_line(item.summary, 300) or (chapter.get("summary") or "")
            updates.append((title, summary, transcript, len(transcript), int(chapter["id"])))

        if not updates:
            return 0

        with self.db.batch():
            self.db.conn.executemany(
                "UPDATE chapters SET title = ?, summary = ?, raw_text = ?, char_count = ?"
                " WHERE id = ?",
                updates,
            )
            if digest.book_title:
                self.db.conn.execute(
                    "UPDATE books SET title = ? WHERE id = ?",
                    (_one_line(digest.book_title, 24), int(book_id)),
                )
            if digest.book_summary:
                self.db.conn.execute(
                    "UPDATE books SET summary = ? WHERE id = ?",
                    (_one_line(digest.book_summary, 600), int(book_id)),
                )
            self.db.conn.execute(
                "UPDATE books SET updated_at = ? WHERE id = ?", (to_iso(), int(book_id))
            )
            self.db.reindex_chapters([row[4] for row in updates])
            self.db.reindex_books([int(book_id)])

        self._sync_vectors(updates)
        return len(updates)

    def _sync_vectors(self, updates: Sequence[tuple[str, str, str, int, int]]) -> None:
        if self.vector_store is None:
            return
        try:
            items = [
                (chapter_id, f"{title}。{summary}。{raw_text}")
                for title, summary, raw_text, _chars, chapter_id in updates
            ]
            self.vector_store.upsert_chapters(
                items, [{"chapter_id": chapter_id} for chapter_id, _ in items]
            )
        except Exception:  # noqa: BLE001 - 向量失败不应影响复盘主流程
            pass

    # ------------------------------------------------------------ ② CBR

    def _extract_cbr(
        self,
        book: dict[str, Any],
        digest: BookDigest,
        transcripts: dict[int, str],
    ) -> tuple[dict[str, Any] | None, str]:
        excerpts = "\n\n".join(
            _clip(text, CHAPTER_EXCERPT_CHARS) for text in list(transcripts.values())[-3:]
        )
        if not excerpts.strip():
            return None, "无对话内容"

        messages = [
            {"role": "system", "content": CBR_SYSTEM},
            {
                "role": "user",
                "content": f"书名：{book.get('title', '')}\n整书摘要：{digest.book_summary}\n\n"
                f"对话节选：\n{excerpts}",
            },
        ]
        try:
            cbr = self.llm.chat_json(messages, CBRDigest, role="sleep", temperature=0.1)
        except LLMError as exc:
            return None, f"提炼失败：{exc}"

        if not cbr.is_worth_recording:
            return None, "本书不含可复用的困境应对经验"
        if cbr.confidence < CBR_MIN_CONFIDENCE:
            return None, f"置信度不足（{cbr.confidence:.2f} < {CBR_MIN_CONFIDENCE}）"

        payload = {
            "cbr_domain": _one_line(cbr.cbr_domain, 30),
            "trigger_symptoms": [_one_line(item, 20) for item in cbr.trigger_symptoms if item.strip()][:5],
            "core_axiom": _one_line(cbr.core_axiom, 60),
            "confidence": round(float(cbr.confidence), 2),
        }
        if not payload["core_axiom"]:
            return None, "核心公理为空，放弃入库"
        self.db.update_book(int(book["id"]), cbr_json=json.dumps(payload, ensure_ascii=False))
        return payload, ""

    # ------------------------------------------------------------ ③ 关联边

    def _score_links(
        self, book_id: int, book: dict[str, Any], digest: BookDigest
    ) -> list[LinkChange]:
        referenced = self.db.referenced_books(book_id)
        # 排除自己
        referenced.pop(book_id, None)
        if not referenced:
            return []

        candidates: list[dict[str, Any]] = []
        for ref_id, count in sorted(referenced.items(), key=lambda item: item[1], reverse=True):
            ref_book = self.db.get_book(int(ref_id))
            if ref_book is None:
                continue
            candidates.append(
                {
                    "book_id": int(ref_id),
                    "title": ref_book.get("title", ""),
                    "summary": _clip(ref_book.get("summary", ""), 200),
                    "引用次数": count,
                }
            )
        if not candidates:
            return []

        messages = [
            {"role": "system", "content": LINK_SYSTEM},
            {
                "role": "user",
                "content": "本书摘要：" + (digest.book_summary or book.get("summary", ""))
                + "\n\n被引用的历史书：\n"
                + json.dumps(candidates, ensure_ascii=False),
            },
        ]
        try:
            review = self.llm.chat_json(messages, LinkReview, role="sleep", temperature=0.1)
        except LLMError as exc:
            raise SleepError(f"关联边打分失败：{exc}") from exc

        valid_ids = {item["book_id"] for item in candidates}
        changes: list[LinkChange] = []
        for judgement in review.judgements:
            if int(judgement.book_id) not in valid_ids:
                continue
            change = self._apply_link_score(book_id, int(judgement.book_id), float(judgement.helpfulness))
            if change is not None:
                changes.append(change)
        return changes

    def _apply_link_score(self, book_id: int, ref_id: int, helpfulness: float) -> LinkChange | None:
        helpfulness = max(0.0, min(1.0, helpfulness))
        ref_book = self.db.get_book(ref_id) or {}
        title = ref_book.get("title", f"#{ref_id}")
        link = self.db.get_link_between(book_id, ref_id)

        if link is None:
            # 没有边：只有确实帮上忙时才建，避免噪声关联
            if helpfulness < HELPFUL_ABOVE:
                return None
            weight = round(0.3 + 0.4 * helpfulness, 3)
            self.db.upsert_link(
                book_id,
                ref_id,
                weight=weight,
                half_life_days=float(self.settings.link_half_life_days),
                created_by="model",
            )
            return LinkChange(
                book_id=ref_id,
                book_title=title,
                helpfulness=helpfulness,
                before=0.0,
                after=weight,
                created=True,
                created_by="model",
                ineffective_count=0,
            )

        before = float(link["weight"])
        created_by = link.get("created_by", "model")
        ineffective = int(link.get("ineffective_count") or 0)
        alpha = WEIGHT_STEP * (1.0 if created_by != "user" else 0.5)

        after = max(0.0, min(1.0, before + (helpfulness - 0.5) * alpha * 2))
        if helpfulness < INEFFECTIVE_BELOW:
            ineffective += 1
        else:
            ineffective = 0

        threshold = int(self.settings.sever_threshold)
        if created_by == "user":
            threshold *= USER_EDGE_TOLERANCE
        severed = bool(link.get("is_severed"))
        if not severed and ineffective >= threshold:
            severed = True

        self.db.set_link_metrics(
            int(link["id"]),
            weight=after,
            ineffective_count=ineffective,
            is_severed=severed,
        )
        if severed and not link.get("is_severed"):
            after = max(after, 0.0)

        return LinkChange(
            book_id=ref_id,
            book_title=title,
            helpfulness=helpfulness,
            before=before,
            after=after,
            severed=severed and not bool(link.get("is_severed")),
            created_by=created_by,
            ineffective_count=ineffective,
        )

    # ------------------------------------------------------------ ④ L1 微调

    def _tune_memory(
        self, book_id: int, book: dict[str, Any], digest: BookDigest
    ) -> tuple[int | None, bool, list[str], list[str]]:
        # 保证 L1 存在：绝不把空人设写成快照
        current = ensure_core_memory(self.db, self.settings.strategy_max_chars)
        persona = current.get("immutable_persona") or ""
        card = current.get("user_profile_card") or {}
        strategies = current.get("evolving_strategies") or ""
        existing_lines = [
            line[2:].strip() if line.startswith("- ") else line.strip()
            for line in strategies.splitlines()
            if line.strip()
        ]

        messages = [
            {"role": "system", "content": MEMORY_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"当前档案卡：{json.dumps(card, ensure_ascii=False)}\n"
                    f"当前策略：\n{strategies or '（空）'}\n\n"
                    f"本次对话摘要：{digest.book_summary}\n"
                    f"书名：{book.get('title', '')}"
                ),
            },
        ]
        try:
            patch = self.llm.chat_json(messages, ProfilePatch, role="sleep", temperature=0.2)
        except LLMError as exc:
            return None, False, [], [f"L1 微调失败：{exc}"]

        new_card, card_changed = _apply_patch_to_card(card, patch)

        max_chars = int(self.settings.strategy_max_chars)
        new_strategies, warnings = merge_strategies(
            existing_lines,
            patch.strategy_additions or [],
            patch.strategy_removals or [],
            max_chars,
        )
        strategies_changed = new_strategies != strategies

        notes: list[str] = []
        if card_changed:
            notes.append(f"档案卡更新 {len(patch.fact_updates or {})} 项事实")
        if patch.strategy_additions:
            notes.append(f"新增策略 {len(patch.strategy_additions)} 条")
        if patch.strategy_removals:
            notes.append(f"淘汰策略 {len(patch.strategy_removals)} 条")
        if warnings:
            notes.extend(warnings)

        if not card_changed and not strategies_changed:
            return current.get("version_id"), False, notes, warnings

        try:
            version = self.db.snapshot_core_memory(
                immutable_persona=persona,  # 恒定，绝不改写
                user_profile_card=new_card,
                evolving_strategies=new_strategies,
                change_reason=f"复盘《{book.get('title', '')}》",
                source_book_id=book_id,
                max_strategy_chars=max_chars,
            )
        except ValueError as exc:
            return current.get("version_id"), False, notes, warnings + [f"未提交 L1 变更：{exc}"]
        return version, True, notes, warnings


# ---------------------------------------------------------------- 便捷入口

def run_sleep_cycle(
    db: LibraryDB,
    llm: LLMClient,
    settings: Settings | None = None,
    vector_store: Any | None = None,
    book_id: int | None = None,
    force: bool = False,
) -> list[SleepReport]:
    """对一个或全部待复盘的书执行复盘。

    `book_id` 为空时，复盘所有 `status='sealed'` 且 `reviewed_at IS NULL` 的书。
    """
    resolved = settings or get_settings()
    cycle = SleepCycle(db=db, llm=llm, settings=resolved, vector_store=vector_store)

    if book_id is not None:
        return [cycle.run(int(book_id), force=force)]

    targets = db.list_unreviewed_sealed(limit=20)
    if force:
        targets = db.list_sealed(limit=20)
    return [cycle.run(int(book["id"]), force=force) for book in targets]