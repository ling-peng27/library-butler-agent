"""Phase 4 冷启动导入：把百万 Token 的 Markdown 历史对话灌进图书馆。

设计要点（DESIGN.md §9.3）
--------------------------
* **零成本初切**：先靠 Markdown 结构（`#`/`##` 标题、`---` 分隔线、角色前缀）
  切会话与轮次；缺少边界时用本地 bge 计算相邻语义相似度断崖兜底。
* **防烧钱**：切章、双层摘要、CBR 提炼一律 `CHAT_MODEL`；串行执行 + 429 退避。
* **断点续传**：逐块（session）落盘，`import_progress` 记录 `source_path + block_hash`，
  重启后按哈希跳过，绝不重复消耗 Token。
* **零成本建网**：用 bge 算书摘要余弦相似度，Top-3 邻居写 `links(created_by='import')`。
* **防漂移**：导入期间**绝不**逐本微调 L1；全部结束后只做一次宏观扫描（`SLEEP_MODEL`）。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .db import LibraryDB, utc_now
from .llm_client import LLMClient, LLMError
from .persona import IMMUTABLE_PERSONA, ensure_core_memory
from .sleep_cycle import merge_strategies

# ---------------------------------------------------------------- 可调常量

#: 单本会话送进模型的原文上限（超出则拆成多本）
MAX_SESSION_CHARS_FOR_LLM = 12000

#: 单章节目标字数（决定把一次会话切成几章）
CHAPTER_TARGET_CHARS = 3500

#: 少于该字数的会话视为寒暄噪声，直接跳过
MIN_SESSION_CHARS = 150

#: 少于该字数不做 CBR 提炼（省 Token；500 字以下通常还没形成完整复盘）
CBR_MIN_SESSION_CHARS = 500

#: 语义断崖阈值：相邻用户发言余弦相似度低于它即切分会话
SEMANTIC_CUT_THRESHOLD = 0.35

#: 单本会话最多保留的消息条数（防止超长）
MAX_SESSION_MESSAGES = 40

#: 初始建网：每本书连多少个最近邻
TOP_NEIGHBORS = 3

#: 初始建网：相似度低于该值不建边
MIN_LINK_SIMILARITY = 0.45

#: L1 宏观扫描最多读取多少本最近导入的书
MACRO_SCAN_BOOK_LIMIT = 30

#: 两次模型调用之间的礼貌间隔（秒），减轻 429
DEFAULT_REQUEST_DELAY = 0.4

#: 429/连接类错误的重试次数（在 llm_client 内部重试之外的额外一层）
IMPORT_MAX_RETRIES = 3


# ---------------------------------------------------------------- 角色识别

#: 显式角色标记（按优先级）。都要求出现在行首附近。
ROLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("user", re.compile(r"^\s*\*{0,2}\s*[\[【(（]?\s*(?:USER|HUMAN|用户|你|我|提问者|Q)\s*[\]】)）]?\s*\*{0,2}\s*[:：]?\s*$", re.I)),
    ("assistant", re.compile(r"^\s*\*{0,2}\s*[\[【(（]?\s*(?:ASSISTANT|AI|BOT|GPT|助手|人工智能|答|A)\s*[\]】)）]?\s*\*{0,2}\s*[:：]?\s*$", re.I)),
    ("user", re.compile(r"^\s*\*{0,2}\s*(?:USER|HUMAN|用户|你|我|提问者|Q)\s*\*{0,2}\s*[:：]\s*", re.I)),
    ("assistant", re.compile(r"^\s*\*{0,2}\s*(?:ASSISTANT|AI|BOT|GPT|助手|人工智能|答|A)\s*\*{0,2}\s*[:：]\s*", re.I)),
]

#: 标题/分隔线（`###` 及更深不算会话边界，因为示例里正文会用 `###` 分小节）
HEADING_RE = re.compile(r"^\s{0,3}(#{1,2})\s+(.*\S)\s*$")
DEEP_HEADING_RE = re.compile(r"^\s{0,3}#{3,6}\s+")
HR_RE = re.compile(r"^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$")
TIMESTAMP_RE = re.compile(
    r"^\s*[*_]{0,2}\s*(?:\d{4}[-/年]\d{1,2}[-/月]\d{1,2}|\d{1,2}:\d{2}(?::\d{2})?)"
)


@dataclass
class Message:
    role: str  # user | assistant
    content: str

    def __len__(self) -> int:
        return len(self.content)


@dataclass
class Session:
    """切出来的一个会话（将来的一本书）。"""

    source_path: str
    index: int
    messages: list[Message]
    title: str = ""
    char_count: int = 0

    @property
    def text(self) -> str:
        return transcript(self.messages)

    @property
    def block_hash(self) -> str:
        """内容哈希：文件路径 + 规范化正文，用于断点续传。"""
        payload = f"{self.source_path}\n{normalize_for_hash(self.text)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def preview(self, limit: int = 60) -> str:
        flat = re.sub(r"\s+", " ", self.text).strip()
        return flat[:limit] + ("…" if len(flat) > limit else "")


def normalize_for_hash(text: str) -> str:
    """哈希前做轻量归一化，避免空白差异导致重复导入。"""
    return re.sub(r"[ \t]+", " ", (text or "").strip())


def transcript(messages: Sequence[Message]) -> str:
    lines: list[str] = []
    for message in messages:
        speaker = "我" if message.role == "user" else "管家"
        lines.append(f"{speaker}：{message.content.strip()}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------- Markdown 解析

def _detect_role(line: str) -> tuple[str | None, str]:
    """识别行首角色标记，返回 `(role, 去掉标记后的剩余文本)`。"""
    stripped = line.strip()
    if not stripped:
        return None, ""
    for role, pattern in ROLE_PATTERNS:
        match = pattern.match(line)
        if match:
            remainder = line[match.end():].strip()
            return role, remainder
    return None, line


def split_into_sections(text: str) -> list[tuple[str, list[str]]]:
    """按 1~2 级标题切成若干 section，每个 section 是若干正文块。

    正文块之间由分隔线（`---`/`***`/`___`）断开——**块边界在这一步就固定下来**，
    避免拼回字符串后再切一次而丢失分隔信息。
    返回 `[(section_title, [block, ...]), ...]`。
    """
    sections: list[tuple[str, list[str]]] = []
    current_title = ""
    current_blocks: list[str] = []
    buffer: list[str] = []

    def flush_block() -> None:
        nonlocal buffer
        chunk = "\n".join(buffer).strip()
        buffer = []
        if chunk:
            current_blocks.append(chunk)

    def flush_section() -> None:
        nonlocal current_blocks
        if current_blocks:
            sections.append((current_title, current_blocks))
        current_blocks = []

    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        heading = HEADING_RE.match(line)
        if heading:
            flush_block()
            flush_section()
            current_title = heading.group(2).strip("# ").strip()
            continue
        if HR_RE.match(line):
            flush_block()
            continue
        buffer.append(line)

    flush_block()
    flush_section()
    if not sections and text.strip():
        sections = [("", [text.strip()])]
    return sections


def parse_blocks(blocks: Sequence[str]) -> list[Message]:
    """把一组正文块解析成消息序列。"""
    messages: list[Message] = []

    for payload in blocks:
        first_line, _, rest = payload.partition("\n")
        role, remainder = _detect_role(first_line)
        body = "\n".join(part for part in (remainder, rest) if part is not None).strip()

        if role is None:
            # 没有角色标记：按"轮次交替"猜测，保证内容不被吞掉
            guessed = "user" if not messages or messages[-1].role == "assistant" else "assistant"
            if not body:
                continue
            messages.append(Message(role=guessed, content=body))
            continue

        if not body:
            continue
        if messages and messages[-1].role == role:
            messages[-1].content = f"{messages[-1].content}\n\n{body}".strip()
        else:
            messages.append(Message(role=role, content=body))

    return [message for message in messages if message.content.strip()]


def parse_messages(text: str) -> list[Message]:
    """整段文本 → 消息序列（跨 section 平铺）。"""
    messages: list[Message] = []
    for _title, blocks in split_into_sections(text):
        messages.extend(parse_blocks(blocks))
    return messages


# ---------------------------------------------------------------- 语义断崖

def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SemanticCutter:
    """用本地 bge 计算相邻用户发言的语义相似度，断崖处切分。

    `embedder` 可注入（`Callable[[list[str]], list[list[float]]]`），
    以便在测试里完全离线；为 None 时不做语义切分。
    """

    def __init__(
        self,
        embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
        threshold: float = SEMANTIC_CUT_THRESHOLD,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold

    def is_cut(self, previous: str, current: str) -> bool:
        if self.embedder is None:
            return False
        if not previous.strip() or not current.strip():
            return False
        try:
            vectors = self.embedder([previous, current])
        except Exception:  # noqa: BLE001 - 语义切分失败就退化到结构化切分
            return False
        if len(vectors) != 2:
            return False
        return _cosine(vectors[0], vectors[1]) < self.threshold


# ---------------------------------------------------------------- 会话切分

@dataclass
class ParseStats:
    sections: int = 0
    messages: int = 0
    sessions: int = 0
    skipped_noise: int = 0
    semantic_cuts: int = 0


def build_sessions(
    text: str,
    source_path: str,
    cutter: SemanticCutter | None = None,
    stats: ParseStats | None = None,
) -> list[Session]:
    """把一个 Markdown 文件切成若干 Session。"""
    stats = stats or ParseStats()
    sessions: list[Session] = []
    index = 0

    sections = split_into_sections(text)
    stats.sections = len(sections)

    for section_title, blocks in sections:
        messages = parse_blocks(blocks)
        stats.messages += len(messages)
        if not messages:
            continue

        current: list[Message] = []
        chars = 0
        last_user_text = ""

        def flush_current(title: str) -> None:
            nonlocal current, chars, index
            if not current:
                return
            total = sum(len(message) for message in current)
            index += 1
            session = Session(
                source_path=source_path,
                index=index,
                messages=list(current),
                title=title,
                char_count=total,
            )
            if total < MIN_SESSION_CHARS:
                stats.skipped_noise += 1
            else:
                sessions.append(session)
            current = []
            chars = 0

        for message in messages:
            new_chars = chars + len(message)
            too_big = new_chars > MAX_SESSION_CHARS_FOR_LLM
            too_many = len(current) >= MAX_SESSION_MESSAGES
            semantic_break = False

            if (
                message.role == "user"
                and current
                and cutter is not None
                and last_user_text
            ):
                if cutter.is_cut(last_user_text, message.content):
                    semantic_break = True
                    stats.semantic_cuts += 1

            if current and (too_big or too_many or semantic_break):
                flush_current(section_title)

            current.append(message)
            chars += len(message)
            if message.role == "user":
                last_user_text = message.content

        flush_current(section_title)

    stats.sessions = len(sessions)
    return sessions


# ---------------------------------------------------------------- 模型输出结构

class ImportChapter(BaseModel):
    index: int = Field(description="章节序号，从 1 开始，与输入的分段一一对应")
    title: str = Field(default="", description="不超过 20 字")
    summary: str = Field(default="", description="80~150 字")


class ImportDigest(BaseModel):
    """一次会话（一本书）的摘要产物。"""

    book_title: str = Field(default="", description="不超过 20 字，一眼能认出主题")
    book_summary: str = Field(default="", description="120~250 字")
    topic: str = Field(default="", description="不超过 8 字，如 哲学阅读/职场沟通")
    chapters: list[ImportChapter] = Field(default_factory=list)


class ImportCBR(BaseModel):
    is_worth_recording: bool = False
    cbr_domain: str = ""
    trigger_symptoms: list[str] = Field(default_factory=list)
    core_axiom: str = ""
    confidence: float = 0.0


class MacroMemory(BaseModel):
    """导入完成后的唯一一次宏观人格初始化。"""

    fact_updates: dict[str, str] = Field(default_factory=dict)
    goal_additions: list[str] = Field(default_factory=list)
    taboo_additions: list[str] = Field(default_factory=list)
    strategy_additions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- 提示词

IMPORT_DIGEST_SYSTEM = """你是长期记忆图书馆的「归档员」，要把一段历史对话整理成一本可检索的书。

要求：
- 忠实原文，不虚构；用户没说过的事实不要写进摘要。
- book_title 不超过 20 字，具体到主题（例如「背单词该怎么记」），不要写成"用户咨询"这种空泛标题。
- book_summary 说清：这段对话在讨论什么、用户的关注点、最后的结论或落点。
- chapters 必须与输入给到的分段一一对应（index 从 1 开始），每段给一个小标题和 80~150 字摘要。
只输出 JSON。"""

IMPORT_CBR_SYSTEM = """你负责判断这段历史对话是否值得沉淀为「融合判例索引（CBR）」。

只有当对话里存在**可复用的困境应对经验**（踩过的坑、奏效/失效的做法、处事复盘）时才值得记录。
读书笔记式的知识讲解、纯闲聊、没有具体困境时，一律 is_worth_recording=false。

- cbr_domain：困境领域，如 工作推进 / 亲密关系 / 健康作息 / 学习决策。
- trigger_symptoms：将来出现同类困境时可先验命中的症状，2~5 条，每条不超过 15 字。
- core_axiom：一句话核心公理，不超过 50 字。
- confidence：0.0~1.0。
只输出 JSON。"""

MACRO_MEMORY_SYSTEM = """你负责根据大量历史对话摘要，初始化"管家对用户的长期认知"。

只做一次宏观归纳，输出：
- fact_updates：用户身上稳定、明确、可复用的客观事实（职业方向、长期关注的问题、生活状态等）。
- goal_additions：反复出现的目标。
- taboo_additions：明确表达过的禁忌或雷区。
- strategy_additions：从历史里总结出的、将来有用的沟通与引导策略，一句一条，具体可执行。

要求：只写有依据的内容；宁可少写也不要编造。只输出 JSON。"""


# ---------------------------------------------------------------- 导入结果

@dataclass
class ImportPlanItem:
    """一个待导入会话的元信息（dry-run 也能产出）。"""

    source_path: str
    index: int
    title: str
    char_count: int
    block_hash: str
    preview: str


@dataclass
class ImportResult:
    book_id: int
    source_path: str
    block_hash: str
    title: str
    char_count: int
    chapters: int
    has_cbr: bool = False


@dataclass
class ImportFailure:
    source_path: str
    index: int
    error: str
    block_hash: str = ""


@dataclass
class ImportReport:
    """一次导入的完整结果。"""

    dry_run: bool = False
    files: list[str] = field(default_factory=list)
    sessions_total: int = 0
    sessions_skipped_noise: int = 0
    sessions_already_done: int = 0
    sessions_failed: int = 0
    chars_total: int = 0
    results: list[ImportResult] = field(default_factory=list)
    failures: list[ImportFailure] = field(default_factory=list)
    links_created: int = 0
    memory_version: int | None = None
    memory_changed: bool = False
    macro_scanned: int = 0
    warnings: list[str] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def books_created(self) -> int:
        return len(self.results)


# ---------------------------------------------------------------- 解析入口

def collect_markdown_files(target: str | Path) -> list[Path]:
    """支持单个 .md 文件或文件夹（递归）。"""
    path = Path(target).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"路径不存在：{path}")
    if path.is_file():
        if path.suffix.lower() not in (".md", ".markdown", ".txt"):
            raise ValueError(f"不支持的文件类型：{path.suffix}（只接受 .md/.markdown/.txt）")
        return [path]
    files = sorted(
        item for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in (".md", ".markdown", ".txt")
    )
    return files


def plan_sessions(
    files: Sequence[Path],
    cutter: SemanticCutter | None = None,
) -> tuple[list[ImportPlanItem], ParseStats]:
    """只做切分，不调用任何模型（dry-run 用）。"""
    items: list[ImportPlanItem] = []
    totals = ParseStats()

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            continue
        stats = ParseStats()
        sessions = build_sessions(text, str(file_path), cutter=cutter, stats=stats)
        totals.sections += stats.sections
        totals.messages += stats.messages
        totals.sessions += stats.sessions
        totals.skipped_noise += stats.skipped_noise
        totals.semantic_cuts += stats.semantic_cuts
        for session in sessions:
            items.append(
                ImportPlanItem(
                    source_path=session.source_path,
                    index=session.index,
                    title=session.title,
                    char_count=session.char_count,
                    block_hash=session.block_hash,
                    preview=session.preview(),
                )
            )
    return items, totals


# ---------------------------------------------------------------- 导入器

class Importer:
    """冷启动导入器。"""

    def __init__(
        self,
        db: LibraryDB,
        llm: LLMClient,
        settings: Settings | None = None,
        vector_store: Any | None = None,
        embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
        delay: float = DEFAULT_REQUEST_DELAY,
    ) -> None:
        self.db = db
        self.llm = llm
        self.settings = settings or get_settings()
        self.vector_store = vector_store
        self.embedder = embedder or self._default_embedder()
        self.delay = max(0.0, float(delay))

    # ------------------------------------------------------------ 内部

    def _default_embedder(self) -> Callable[[Sequence[str]], Sequence[Sequence[float]]] | None:
        """复用向量库的本地 bge；不可用时返回 None（跳过语义切分）。"""
        if self.vector_store is None:
            return None
        try:
            if not self.vector_store.available:
                return None
            return lambda texts: [self.vector_store.embed([text])[0] for text in texts]
        except Exception:  # noqa: BLE001
            return None

    def _sleep(self) -> None:
        if self.delay:
            time.sleep(self.delay)

    def _chat_json(self, messages: list[dict[str, Any]], schema: type, temperature: float) -> Any:
        """统一走 CHAT_MODEL（qwen-plus），并对 429 做额外退避。"""
        last: Exception | None = None
        for attempt in range(IMPORT_MAX_RETRIES):
            try:
                return self.llm.chat_json(
                    messages, schema, role="chat", temperature=temperature
                )
            except LLMError as exc:
                last = exc
                if "429" in str(exc) or "rate" in str(exc).lower():
                    time.sleep(min(30.0, 2.0 * (2**attempt)))
                    continue
                raise
        raise LLMError(f"重试 {IMPORT_MAX_RETRIES} 次仍失败：{last}")

    # ------------------------------------------------------------ 章节切分

    @staticmethod
    def chunk_messages(messages: Sequence[Message]) -> list[list[Message]]:
        """按目标字数把消息切成若干章（保证每章非空且不超限）。"""
        chunks: list[list[Message]] = []
        current: list[Message] = []
        size = 0
        for message in messages:
            if current and size + len(message) > CHAPTER_TARGET_CHARS:
                chunks.append(current)
                current = []
                size = 0
            current.append(message)
            size += len(message)
        if current:
            chunks.append(current)
        return chunks or [list(messages)]

    # ------------------------------------------------------------ 单本导入

    def import_session(self, session: Session) -> ImportResult:
        """把一个会话写成一本书：切章 + 双层摘要 + CBR + 落盘 + 向量。"""
        chunks = self.chunk_messages(session.messages)
        payload = [
            {
                "index": index,
                "原文": _clip(transcript(chunk), 2000),
            }
            for index, chunk in enumerate(chunks, start=1)
        ]

        digest = self._chat_json(
            [
                {"role": "system", "content": IMPORT_DIGEST_SYSTEM},
                {
                    "role": "user",
                    "content": "请为这段历史对话产出书名、整书摘要与逐章摘要：\n"
                    + json.dumps(payload, ensure_ascii=False),
                },
            ],
            ImportDigest,
            0.3,
        )
        self._sleep()

        by_index = {int(item.index): item for item in digest.chapters}
        title = _clip(digest.book_title or session.preview(20), 24) or "未命名对话"
        char_total = sum(len(chunk_text) for chunk_text in (transcript(c) for c in chunks))

        book_id = 0
        with self.db.batch():
            book_id = self.db.create_book(
                title,
                topic=_clip(digest.topic, 12) or None,
                summary=_clip(digest.book_summary, 600),
            )
            for index, chunk in enumerate(chunks, start=1):
                item = by_index.get(index)
                body = transcript(chunk)
                self.db.add_chapters(
                    book_id,
                    [
                        {
                            "seq": index,
                            "title": _clip(item.title, 24) if item else f"第{index}章",
                            "summary": _clip(item.summary, 300) if item else "",
                            "raw_text": body,
                        }
                    ],
                )
            self.db.seal_book(book_id, summary=_clip(digest.book_summary, 600))
            # 与书创建同一事务落进度，避免"书建了但进度没记"导致重复导入
            self.db.mark_imported(
                session.source_path,
                session.block_hash,
                book_id=book_id,
                char_count=char_total,
                status="done",
            )

        self._sync_vectors(book_id)
        has_cbr = self._extract_cbr(book_id, session, digest)
        return ImportResult(
            book_id=book_id,
            source_path=session.source_path,
            block_hash=session.block_hash,
            title=title,
            char_count=char_total,
            chapters=len(chunks),
            has_cbr=has_cbr,
        )

    def _sync_vectors(self, book_id: int) -> None:
        if self.vector_store is None:
            return
        try:
            chapters = self.db.list_chapters(book_id)
            items = [
                (int(chapter["id"]), f"{chapter.get('title', '')}。{chapter.get('summary', '')}。{chapter.get('raw_text', '')}")
                for chapter in chapters
            ]
            if items:
                self.vector_store.upsert_chapters(
                    items, [{"chapter_id": chapter_id} for chapter_id, _ in items]
                )
        except Exception:  # noqa: BLE001 - 向量失败不影响导入
            pass

    def _extract_cbr(self, book_id: int, session: Session, digest: ImportDigest) -> bool:
        """只为够长的会话提炼 CBR（控制成本）。"""
        if session.char_count < CBR_MIN_SESSION_CHARS:
            return False
        excerpt = _clip(session.text, 3000)
        try:
            cbr = self._chat_json(
                [
                    {"role": "system", "content": IMPORT_CBR_SYSTEM},
                    {
                        "role": "user",
                        "content": f"书名：{digest.book_title}\n摘要：{digest.book_summary}\n\n对话节选：\n{excerpt}",
                    },
                ],
                ImportCBR,
                0.1,
            )
        except LLMError:
            return False
        self._sleep()

        if not cbr.is_worth_recording or cbr.confidence < 0.5 or not cbr.core_axiom.strip():
            return False
        payload = {
            "cbr_domain": _clip(cbr.cbr_domain, 30),
            "trigger_symptoms": [
                _clip(item, 20) for item in cbr.trigger_symptoms if item.strip()
            ][:5],
            "core_axiom": _clip(cbr.core_axiom, 60),
            "confidence": round(float(cbr.confidence), 2),
        }
        self.db.update_book(book_id, cbr_json=json.dumps(payload, ensure_ascii=False))
        return True

    # ------------------------------------------------------------ 批量导入

    def run(
        self,
        target: str | Path,
        dry_run: bool = False,
        limit: int | None = None,
        connect_links: bool = True,
        macro_memory: bool = True,
        progress: Callable[[int, int, ImportPlanItem], None] | None = None,
    ) -> ImportReport:
        """导入一个文件或文件夹。`progress(done, total, item)` 用于 CLI 进度条。"""
        started = time.perf_counter()
        report = ImportReport(dry_run=dry_run)

        files = collect_markdown_files(target)
        report.files = [str(path) for path in files]
        if not files:
            report.warnings.append("没有找到任何 .md/.markdown/.txt 文件")
            report.elapsed = time.perf_counter() - started
            return report

        cutter = SemanticCutter(embedder=self.embedder)
        items, stats = plan_sessions(files, cutter=cutter)
        report.sessions_total = len(items)
        report.sessions_skipped_noise = stats.skipped_noise
        report.chars_total = sum(item.char_count for item in items)

        if dry_run:
            report.elapsed = time.perf_counter() - started
            return report

        # 过滤已完成的块（断点续传）
        pending: list[ImportPlanItem] = []
        for item in items:
            if self.db.is_imported(item.source_path, item.block_hash):
                report.sessions_already_done += 1
                continue
            pending.append(item)

        if limit is not None and limit > 0:
            pending = pending[:limit]

        # 重建 plan item → session 的映射（session 需要原始消息）
        session_map: dict[tuple[str, str], Session] = {}
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for session in build_sessions(text, str(file_path), cutter=cutter):
                session_map[(session.source_path, session.block_hash)] = session

        total = len(pending)
        for done, item in enumerate(pending, start=1):
            session = session_map.get((item.source_path, item.block_hash))
            if session is None:
                report.sessions_failed += 1
                report.failures.append(
                    ImportFailure(item.source_path, item.index, "切分结果与计划不一致")
                )
                continue
            try:
                result = self.import_session(session)
                report.results.append(result)
                if result.has_cbr:
                    report.warnings.append(f"《{result.title}》提炼了 CBR 判例")
            except (LLMError, ValueError) as exc:
                report.sessions_failed += 1
                report.failures.append(
                    ImportFailure(item.source_path, item.index, str(exc), item.block_hash)
                )
                try:
                    self.db.mark_imported(
                        item.source_path,
                        item.block_hash,
                        status="failed",
                        char_count=item.char_count,
                        message=str(exc)[:200],
                    )
                except Exception:  # noqa: BLE001
                    pass
            if progress is not None:
                progress(done, total, item)

        # 零成本建网
        if connect_links and report.results:
            report.links_created = self.connect_imported_links(
                [result.book_id for result in report.results]
            )

        # 唯一的宏观人格初始化：只有真的导入了新书才值得再花一次 SLEEP_MODEL
        if macro_memory and report.results:
            version, changed, scanned, warnings = self.init_macro_memory()
            report.memory_version = version
            report.memory_changed = changed
            report.macro_scanned = scanned
            report.warnings.extend(warnings)

        report.elapsed = time.perf_counter() - started
        return report

    # ------------------------------------------------------------ 零成本建网

    def connect_imported_links(self, book_ids: Sequence[int]) -> int:
        """用本地 bge 算书摘要相似度，Top-3 邻居写 links(created_by='import')。"""
        if self.embedder is None:
            return 0
        vectors: dict[int, list[float]] = {}
        for book_id in book_ids:
            book = self.db.get_book(int(book_id))
            if not book:
                continue
            text = f"{book.get('title', '')}。{book.get('summary', '')}".strip()
            if len(text) < 4:
                continue
            try:
                vectors[int(book_id)] = list(self.embedder([text])[0])
            except Exception:  # noqa: BLE001
                continue
        if len(vectors) < 2:
            return 0

        created = 0
        for book_id, vector in vectors.items():
            scored: list[tuple[float, int]] = []
            for other_id, other_vector in vectors.items():
                if other_id == book_id:
                    continue
                similarity = _cosine(vector, other_vector)
                if similarity >= MIN_LINK_SIMILARITY:
                    scored.append((similarity, other_id))
            scored.sort(reverse=True)
            for similarity, other_id in scored[:TOP_NEIGHBORS]:
                if self.db.get_link_between(book_id, other_id) is not None:
                    continue
                self.db.upsert_link(
                    book_id,
                    other_id,
                    weight=round(min(0.95, similarity), 3),
                    half_life_days=float(self.settings.link_half_life_days) * 3,
                    created_by="import",
                )
                created += 1
        return created

    # ------------------------------------------------------------ 宏观人格初始化

    def init_macro_memory(self) -> tuple[int | None, bool, int, list[str]]:
        """只做一次：取最近导入的书摘要，用 SLEEP_MODEL 生成初始档案卡与策略。"""
        books = self.db.recent_imported_books(MACRO_SCAN_BOOK_LIMIT)
        if not books:
            return None, False, 0, []

        summaries = "\n".join(
            f"- 《{book.get('title', '')}》：{_clip(book.get('summary', ''), 160)}"
            for book in books
        )
        current = ensure_core_memory(self.db, self.settings.strategy_max_chars)

        try:
            macro = self.llm.chat_json(
                [
                    {"role": "system", "content": MACRO_MEMORY_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"当前档案卡：{json.dumps(current.get('user_profile_card') or {}, ensure_ascii=False)}\n\n"
                            f"最近导入的 {len(books)} 本书摘要：\n{summaries}"
                        ),
                    },
                ],
                MacroMemory,
                role="sleep",
                temperature=0.2,
            )
        except LLMError as exc:
            return None, False, len(books), [f"L1 宏观扫描失败：{exc}"]

        card = json.loads(json.dumps(current.get("user_profile_card") or {}, ensure_ascii=False))
        card.setdefault("facts", {})
        card.setdefault("goals", [])
        card.setdefault("taboos", [])
        changed = False

        for key, value in (macro.fact_updates or {}).items():
            cleaned_key = _clip(str(key), 40)
            cleaned_value = _clip(str(value), 200)
            if cleaned_key and cleaned_value and card["facts"].get(cleaned_key) != cleaned_value:
                card["facts"][cleaned_key] = cleaned_value
                changed = True

        for name, additions in (("goals", macro.goal_additions), ("taboos", macro.taboo_additions)):
            existing = {_normalize_line(item) for item in card[name]}
            for item in additions or []:
                cleaned = _clip(item, 100)
                key = _normalize_line(cleaned)
                if key and key not in existing:
                    card[name].append(cleaned)
                    existing.add(key)
                    changed = True

        strategies, warnings = merge_strategies(
            _strategy_lines(current.get("evolving_strategies") or ""),
            macro.strategy_additions or [],
            [],
            int(self.settings.strategy_max_chars),
        )
        if strategies != (current.get("evolving_strategies") or ""):
            changed = True

        if not changed:
            return current.get("version_id"), False, len(books), warnings

        try:
            version = self.db.snapshot_core_memory(
                immutable_persona=current.get("immutable_persona") or IMMUTABLE_PERSONA,
                user_profile_card=card,
                evolving_strategies=strategies,
                change_reason=f"冷启动导入宏观扫描（{len(books)} 本书）",
                source_book_id=None,
                max_strategy_chars=int(self.settings.strategy_max_chars),
            )
        except ValueError as exc:
            return current.get("version_id"), False, len(books), warnings + [str(exc)]
        return version, True, len(books), warnings


# ---------------------------------------------------------------- 小工具

def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _one_line(text: str, limit: int) -> str:
    return _clip(re.sub(r"\s+", " ", (text or "").strip()), limit)


def _normalize_line(line: str) -> str:
    return re.sub(r"[\s，。、,.;；:：!！?？\-—…\"'“”‘’（）()【】\[\]]", "", (line or "").lower())


def _strategy_lines(text: str) -> list[str]:
    return [
        line[2:].strip() if line.startswith("- ") else line.strip()
        for line in (text or "").splitlines()
        if line.strip()
    ]


def run_import(
    db: LibraryDB,
    llm: LLMClient,
    target: str | Path,
    settings: Settings | None = None,
    vector_store: Any | None = None,
    dry_run: bool = False,
    limit: int | None = None,
    progress: Callable[[int, int, ImportPlanItem], None] | None = None,
) -> ImportReport:
    """便捷入口：按配置装配 Importer 并执行。"""
    importer = Importer(
        db=db,
        llm=llm,
        settings=settings or get_settings(),
        vector_store=vector_store,
    )
    return importer.run(target, dry_run=dry_run, limit=limit, progress=progress)