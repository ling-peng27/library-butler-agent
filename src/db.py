"""SQLite 存储层：建表、FTS5 全文索引（jieba 应用层分词）与基础 CRUD。

设计要点
--------
* FTS5 使用内置分词器，中文靠**写入前 jieba 分词 + 空格拼接**解决，
  不依赖自定义 tokenizer，可直接在标准 Python 发行版上运行。
* FTS 表的 `rowid` 与业务主键对齐（`chapters.id` / `books.id`），便于回连元数据。
* 时间字段统一为 UTC ISO-8601 字符串，可直接用字符串比较排序。
* `batch()` 上下文把批量写盘的 N 次 commit 压成 1 次（含 FTS 重建）。
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

# ---------------------------------------------------------------- 分词工具

try:  # pragma: no cover - 纯依赖探测
    import jieba

    jieba.setLogLevel(60)  # 关闭 "Building prefix dict" 等日志
    _HAS_JIEBA = True
except Exception:  # pragma: no cover
    jieba = None
    _HAS_JIEBA = False

_CJK = r"[\u4e00-\u9fff]"
_TOKEN_RE = re.compile(rf"[A-Za-z0-9_]+|{_CJK}+|\S")


def has_jieba() -> bool:
    """是否可用 jieba（缺失时降级为单字切分）。"""
    return _HAS_JIEBA


def segment(text: str) -> str:
    """把文本切成空格分隔的词串，供 FTS5 建索引用。"""
    if not text:
        return ""
    if jieba is not None:
        return " ".join(token for token in jieba.lcut(text) if token.strip())
    # 降级：CJK 按单字切分，其余按整词保留（召回略糙但不会失效）
    out: list[str] = []
    for run in _TOKEN_RE.findall(text):
        if re.fullmatch(rf"{_CJK}+", run):
            out.extend(run)
        else:
            out.append(run)
    return " ".join(out)


def build_match_query(query: str) -> str:
    """把自然语言查询转成 FTS5 MATCH 表达式（逐词加引号 + OR 宽松召回）。"""
    tokens: list[str] = []
    for token in segment(query).split():
        token = token.strip().replace('"', "")
        if token and token not in tokens:
            tokens.append(token)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


# ---------------------------------------------------------------- 时间工具

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(moment: datetime | None = None) -> str:
    return (moment or utc_now()).isoformat()


def parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def time_decay(
    last_touched_at: str, half_life_days: float, now: datetime | None = None
) -> float:
    """指数衰减系数，范围 (0, 1]；半衰期越短衰减越快。"""
    if half_life_days <= 0:
        return 1.0
    age_days = max(
        0.0, ((now or utc_now()) - parse_iso(last_touched_at)).total_seconds() / 86400.0
    )
    return 0.5 ** (age_days / half_life_days)


# ---------------------------------------------------------------- 建表 SQL

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    topic       TEXT,
    status      TEXT NOT NULL DEFAULT 'open',
    summary     TEXT NOT NULL DEFAULT '',
    cbr_json    TEXT,
    importance  REAL NOT NULL DEFAULT 0.5,
    reviewed_at TEXT,
    created_at  TEXT NOT NULL,
    sealed_at   TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chapters (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id    INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    title      TEXT NOT NULL DEFAULT '',
    summary    TEXT NOT NULL DEFAULT '',
    raw_text   TEXT NOT NULL DEFAULT '',
    char_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (book_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_chapters_book ON chapters(book_id, seq);

CREATE TABLE IF NOT EXISTS links (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    src_book_id    INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    dst_book_id    INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    relation       TEXT NOT NULL DEFAULT 'related',
    weight         REAL NOT NULL DEFAULT 0.5,
    half_life_days REAL NOT NULL DEFAULT 30.0,
    created_by     TEXT NOT NULL DEFAULT 'model',
    is_severed     INTEGER NOT NULL DEFAULT 0,
    severed_at     TEXT,
    ineffective_count INTEGER NOT NULL DEFAULT 0,
    last_touched_at TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    UNIQUE (src_book_id, dst_book_id, relation),
    CHECK (src_book_id <> dst_book_id),
    CHECK (created_by IN ('user', 'model', 'import'))
);

CREATE INDEX IF NOT EXISTS idx_links_src ON links(src_book_id);
CREATE INDEX IF NOT EXISTS idx_links_dst ON links(dst_book_id);

CREATE TABLE IF NOT EXISTS messages (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id             INTEGER REFERENCES books(id) ON DELETE CASCADE,
    chapter_id          INTEGER REFERENCES chapters(id) ON DELETE SET NULL,
    role                TEXT NOT NULL,
    content             TEXT NOT NULL DEFAULT '',
    referenced_book_ids TEXT NOT NULL DEFAULT '[]',
    tool_name           TEXT,
    tool_call_id        TEXT,
    seq                 INTEGER,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_book ON messages(book_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_chapter ON messages(chapter_id);

CREATE TABLE IF NOT EXISTS core_memory_versions (
    version_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    immutable_persona   TEXT NOT NULL,
    user_profile_card   TEXT NOT NULL DEFAULT '{}',
    evolving_strategies TEXT NOT NULL DEFAULT '',
    change_reason       TEXT NOT NULL DEFAULT '',
    source_book_id      INTEGER REFERENCES books(id) ON DELETE SET NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS import_progress (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    block_hash  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'done',
    book_id     INTEGER REFERENCES books(id) ON DELETE SET NULL,
    char_count  INTEGER NOT NULL DEFAULT 0,
    message     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (source_path, block_hash),
    CHECK (status IN ('done', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_import_source ON import_progress(source_path, block_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS chapters_fts USING fts5(seg_text);
CREATE VIRTUAL TABLE IF NOT EXISTS books_fts    USING fts5(seg_text);
"""

#: 旧库需要补的列（CREATE TABLE IF NOT EXISTS 不会修改已存在的表结构）
MIGRATIONS: dict[str, dict[str, str]] = {
    "links": {
        "created_by": "TEXT NOT NULL DEFAULT 'model'",
        "is_severed": "INTEGER NOT NULL DEFAULT 0",
        "severed_at": "TEXT",
        "ineffective_count": "INTEGER NOT NULL DEFAULT 0",
    },
    "messages": {"tool_name": "TEXT", "tool_call_id": "TEXT", "seq": "INTEGER"},
    "books": {"reviewed_at": "TEXT"},
}

_BOOK_WRITABLE = {
    "title",
    "topic",
    "status",
    "summary",
    "cbr_json",
    "importance",
    "sealed_at",
}

#: 允许的关联来源（DESIGN.md §6）
LINK_CREATORS = ("user", "model", "import")


class LibraryDB:
    """图书馆的 SQLite 门面。单进程单写者，跨线程使用需自行加锁。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if str(self.db_path) != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
        #: >0 表示处于批量事务中，此时的 commit 推迟到最外层统一执行
        self._defer_depth = 0
        self.init_schema()

    # ------------------------------------------------------------ 基础

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "LibraryDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _commit(self) -> None:
        """批量事务中不提交，交由最外层统一提交。"""
        if self._defer_depth == 0:
            self.conn.commit()

    @contextmanager
    def batch(self) -> Iterator["LibraryDB"]:
        """批量事务上下文：块内所有 commit 推迟到退出时执行一次。

        批量写章节 / 重建 FTS 时把 N 次 commit 压成 1 次；块内抛异常则整体回滚。
        支持嵌套，只有最外层真正提交。
        """
        self._defer_depth += 1
        try:
            yield self
        except BaseException:
            self._defer_depth -= 1
            if self._defer_depth == 0:
                self.conn.rollback()
            raise
        else:
            self._defer_depth -= 1
            if self._defer_depth == 0:
                self.conn.commit()

    def init_schema(self) -> None:
        # 先补齐旧库缺失的列，再跑建表脚本——否则引用新列的索引/约束会建不出来
        self._migrate()
        try:
            self.conn.executescript(SCHEMA)
        except sqlite3.OperationalError as exc:  # pragma: no cover - 环境缺 FTS5 时
            raise RuntimeError(
                "当前 SQLite 未启用 FTS5 扩展，无法建立全文索引。"
                "请使用带 FTS5 的官方 Python 发行版（3.10+ 默认已启用）。"
            ) from exc
        self._commit()

    def _migrate(self) -> None:
        """轻量迁移：给已存在的旧库补齐后加的列。"""
        for table, columns in MIGRATIONS.items():
            existing = {
                row["name"]
                for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if not existing:  # 表还不存在（全新库），交给 SCHEMA 建
                continue
            for column, ddl in columns.items():
                if column not in existing:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        self.conn.commit()

    # ------------------------------------------------------------ 书籍

    def create_book(
        self,
        title: str,
        topic: str | None = None,
        summary: str = "",
        importance: float = 0.5,
    ) -> int:
        now = to_iso()
        cur = self.conn.execute(
            "INSERT INTO books (title, topic, status, summary, importance, created_at, updated_at)"
            " VALUES (?, ?, 'open', ?, ?, ?, ?)",
            (title, topic, summary, float(importance), now, now),
        )
        self._commit()
        book_id = int(cur.lastrowid)
        self._reindex_book(book_id)
        return book_id

    def get_book(self, book_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
        return self._book_dict(row)

    def list_books(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM books WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM books ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._book_dict(row) for row in rows]  # type: ignore[misc]

    def update_book(self, book_id: int, **fields: Any) -> None:
        unknown = set(fields) - _BOOK_WRITABLE
        if unknown:
            raise ValueError(f"不可更新的书籍字段：{sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{name} = ?" for name in fields)
        values = list(fields.values()) + [to_iso(), book_id]
        self.conn.execute(
            f"UPDATE books SET {assignments}, updated_at = ? WHERE id = ?", values
        )
        self._commit()
        self._reindex_book(book_id)

    def seal_book(self, book_id: int, summary: str | None = None) -> None:
        fields: dict[str, Any] = {"status": "sealed", "sealed_at": to_iso()}
        if summary is not None:
            fields["summary"] = summary
        self.update_book(book_id, **fields)

    # ------------------------------------------------------------ 删除（Phase 5）

    def describe_book_deletion(self, book_id: int) -> dict[str, Any]:
        """删除前的影响面审计（CLI/Web 二次确认用）。"""
        book = self.get_book(int(book_id))
        if book is None:
            return {"exists": False, "book_id": int(book_id)}
        chapters = self.conn.execute(
            "SELECT id FROM chapters WHERE book_id = ?", (int(book_id),)
        ).fetchall()
        chapter_ids = [int(row["id"]) for row in chapters]
        links = self.conn.execute(
            "SELECT id FROM links WHERE src_book_id = ? OR dst_book_id = ?",
            (int(book_id), int(book_id)),
        ).fetchall()
        messages = self.conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE book_id = ?", (int(book_id),)
        ).fetchone()["n"]
        return {
            "exists": True,
            "book_id": int(book_id),
            "title": book.get("title", ""),
            "status": book.get("status", ""),
            "has_cbr": bool(book.get("cbr")),
            "chapters": len(chapter_ids),
            "chapter_ids": chapter_ids,
            "links": len(links),
            "messages": int(messages),
            "imported": bool(
                self.conn.execute(
                    "SELECT 1 FROM import_progress WHERE book_id = ? LIMIT 1",
                    (int(book_id),),
                ).fetchone()
            ),
        }

    def delete_book(self, book_id: int, keep_import_progress: bool = True) -> dict[str, Any]:
        """**彻底删除**一本书及其全部衍生数据。

        清理范围（DESIGN.md §9.4.1）：messages → links → chapters → FTS →
        import_progress 指针 → books。ChromaDB 向量不在事务内，
        由调用方用返回的 `chapter_ids` 清理（见 `delete_book_vectors`）。

        返回影响面 dict，含 `chapter_ids` 供向量清理使用。
        """
        report = self.describe_book_deletion(book_id)
        if not report.get("exists"):
            return report

        book_id = int(book_id)
        with self.batch():
            self.conn.execute("DELETE FROM messages WHERE book_id = ?", (book_id,))
            self.conn.execute(
                "DELETE FROM links WHERE src_book_id = ? OR dst_book_id = ?",
                (book_id, book_id),
            )
            for chapter_id in report["chapter_ids"]:
                self.conn.execute("DELETE FROM chapters_fts WHERE rowid = ?", (chapter_id,))
            self.conn.execute("DELETE FROM chapters WHERE book_id = ?", (book_id,))
            self.conn.execute("DELETE FROM books_fts WHERE rowid = ?", (book_id,))
            if keep_import_progress:
                # 保留导入历史（book_id 置空），这样重跑 /import 不会重复导入同一文件
                self.conn.execute(
                    "UPDATE import_progress SET book_id = NULL WHERE book_id = ?", (book_id,)
                )
            else:
                self.conn.execute("DELETE FROM import_progress WHERE book_id = ?", (book_id,))
            self.conn.execute("DELETE FROM books WHERE id = ?", (book_id,))

        report["deleted"] = True
        return report

    def delete_book_vectors(self, vector_store: Any, chapter_ids: Iterable[int]) -> int:
        """从 ChromaDB 删除对应章节向量。失败只返回 0，不抛异常。"""
        ids = [int(cid) for cid in chapter_ids]
        if not ids or vector_store is None:
            return 0
        try:
            vector_store.delete(ids)
            return len(ids)
        except Exception:  # noqa: BLE001 - 向量清理失败不应让删书失败
            return 0

    def count_orphan_vectors(self, vector_store: Any) -> list[int]:
        """找出 ChromaDB 里已经没有对应章节的孤儿向量 id。"""
        if vector_store is None:
            return []
        try:
            if not getattr(vector_store, "available", False):
                return []
            ids = [int(item) for item in vector_store._collection.get(include=[])["ids"]]
        except Exception:  # noqa: BLE001
            return []
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT id FROM chapters WHERE id IN ({placeholders})", ids
        ).fetchall()
        alive = {int(row["id"]) for row in rows}
        return [item for item in ids if item not in alive]

    def mark_book_reviewed(self, book_id: int, when: str | None = None) -> None:
        """标记该书已完成睡眠复盘（Phase 3），用于 /sleep 跳过与重跑判断。"""
        self.conn.execute(
            "UPDATE books SET reviewed_at = ?, updated_at = ? WHERE id = ?",
            (when or to_iso(), to_iso(), int(book_id)),
        )
        self._commit()

    def list_unreviewed_sealed(self, limit: int = 50) -> list[dict[str, Any]]:
        """已封存但还没复盘的书，按封存时间升序（先封先复盘）。"""
        rows = self.conn.execute(
            "SELECT * FROM books WHERE status = 'sealed' AND reviewed_at IS NULL"
            " ORDER BY sealed_at IS NULL, sealed_at, id LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [self._book_dict(row) for row in rows]  # type: ignore[misc]

    def list_sealed(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM books WHERE status = 'sealed' ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [self._book_dict(row) for row in rows]  # type: ignore[misc]

    # ------------------------------------------------------------ 章节

    def add_chapter(
        self,
        book_id: int,
        seq: int,
        summary: str,
        raw_text: str,
        title: str = "",
    ) -> int:
        now = to_iso()
        cur = self.conn.execute(
            "INSERT INTO chapters (book_id, seq, title, summary, raw_text, char_count, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (book_id, seq, title, summary, raw_text, len(raw_text), now),
        )
        self.conn.execute("UPDATE books SET updated_at = ? WHERE id = ?", (now, book_id))
        self._commit()
        chapter_id = int(cur.lastrowid)
        self._reindex_chapter(chapter_id)
        return chapter_id

    def add_chapters(
        self, book_id: int, chapters: Iterable[Mapping[str, Any]]
    ) -> list[int]:
        """批量写入章节，并在**单个事务**内一次性重建 FTS（避免 N 次 commit）。

        每个元素是 dict：`seq`(必填) / `title` / `summary` / `raw_text`。
        返回新章节 id 列表（与入参顺序一致）。
        """
        items = list(chapters)
        if not items:
            return []
        now = to_iso()
        ids: list[int] = []
        with self.batch():
            for item in items:
                cur = self.conn.execute(
                    "INSERT INTO chapters"
                    " (book_id, seq, title, summary, raw_text, char_count, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        book_id,
                        int(item["seq"]),
                        item.get("title", "") or "",
                        item.get("summary", "") or "",
                        item.get("raw_text", "") or "",
                        len(item.get("raw_text", "") or ""),
                        now,
                    ),
                )
                ids.append(int(cur.lastrowid))
            self.conn.execute(
                "UPDATE books SET updated_at = ? WHERE id = ?", (now, book_id)
            )
            self.reindex_chapters(ids)
        return ids

    def get_chapter(self, chapter_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM chapters WHERE id = ?", (chapter_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_chapter(
        self,
        chapter_id: int,
        *,
        title: str | None = None,
        summary: str | None = None,
        raw_text: str | None = None,
    ) -> None:
        """更新章节内容并重建其 FTS 索引（Phase 2 封存时汇总原文用）。"""
        fields: dict[str, Any] = {}
        if title is not None:
            fields["title"] = title
        if summary is not None:
            fields["summary"] = summary
        if raw_text is not None:
            fields["raw_text"] = raw_text
            fields["char_count"] = len(raw_text)
        if not fields:
            return
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self.conn.execute(
            f"UPDATE chapters SET {assignments} WHERE id = ?",
            list(fields.values()) + [chapter_id],
        )
        self._commit()
        self.reindex_chapters([chapter_id])

    def list_chapters(self, book_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM chapters WHERE book_id = ? ORDER BY seq", (book_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def get_chapters_with_books(
        self, chapter_ids: Sequence[int]
    ) -> dict[int, dict[str, Any]]:
        """批量取章节及其所属书名，供检索层回填元数据。"""
        ids = [int(cid) for cid in chapter_ids]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            "SELECT c.*, b.title AS book_title FROM chapters c"
            " JOIN books b ON b.id = c.book_id"
            f" WHERE c.id IN ({placeholders})",
            ids,
        ).fetchall()
        return {int(row["id"]): dict(row) for row in rows}

    def next_chapter_seq(self, book_id: int) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS nxt FROM chapters WHERE book_id = ?", (book_id,)
        ).fetchone()
        return int(row["nxt"])

    # ------------------------------------------------------------ FTS 维护

    def _reindex_chapter(self, chapter_id: int) -> None:
        self.reindex_chapters([chapter_id])

    def _reindex_book(self, book_id: int) -> None:
        row = self.conn.execute(
            "SELECT title, topic, summary FROM books WHERE id = ?", (book_id,)
        ).fetchone()
        self.conn.execute("DELETE FROM books_fts WHERE rowid = ?", (book_id,))
        if row is not None:
            text = " ".join((row["title"] or "", row["topic"] or "", row["summary"] or ""))
            self.conn.execute(
                "INSERT INTO books_fts (rowid, seg_text) VALUES (?, ?)",
                (book_id, segment(text)),
            )
        self._commit()

    def reindex_chapters(self, chapter_ids: Iterable[int]) -> int:
        """批量重建章节 FTS 索引：两次 executemany + 一次提交。

        供 Phase 3 批量整理章节时使用，避免逐章节 commit。
        """
        ids = [int(cid) for cid in chapter_ids]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            "SELECT id, title, summary, raw_text FROM chapters"
            f" WHERE id IN ({placeholders})",
            ids,
        ).fetchall()

        self.conn.executemany(
            "DELETE FROM chapters_fts WHERE rowid = ?", [(int(row["id"]),) for row in rows]
        )
        payload = [
            (
                int(row["id"]),
                segment(
                    " ".join(
                        (row["title"] or "", row["summary"] or "", row["raw_text"] or "")
                    )
                ),
            )
            for row in rows
        ]
        if payload:
            self.conn.executemany(
                "INSERT INTO chapters_fts (rowid, seg_text) VALUES (?, ?)", payload
            )
        self._commit()
        return len(payload)

    def reindex_books(self, book_ids: Iterable[int]) -> int:
        """批量重建书籍 FTS 索引（单次提交）。"""
        ids = [int(book_id) for book_id in book_ids]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT id, title, topic, summary FROM books WHERE id IN ({placeholders})",
            ids,
        ).fetchall()

        self.conn.executemany(
            "DELETE FROM books_fts WHERE rowid = ?", [(int(row["id"]),) for row in rows]
        )
        payload = [
            (
                int(row["id"]),
                segment(
                    " ".join((row["title"] or "", row["topic"] or "", row["summary"] or ""))
                ),
            )
            for row in rows
        ]
        if payload:
            self.conn.executemany(
                "INSERT INTO books_fts (rowid, seg_text) VALUES (?, ?)", payload
            )
        self._commit()
        return len(payload)

    # ------------------------------------------------------------ BM25 检索

    def search_bm25(
        self,
        query: str,
        limit: int = 10,
        book_ids: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """章节级 BM25 检索，返回按相关度降序的命中列表（score 越大越相关）。"""
        match = build_match_query(query)
        if not match:
            return []
        sql = [
            "SELECT c.id AS chapter_id, c.book_id, c.title AS chapter_title,",
            "       c.summary AS chapter_summary, b.title AS book_title,",
            "       bm25(chapters_fts) AS raw_score",
            "FROM chapters_fts",
            "JOIN chapters c ON c.id = chapters_fts.rowid",
            "JOIN books b ON b.id = c.book_id",
            "WHERE chapters_fts MATCH ?",
        ]
        params: list[Any] = [match]
        if book_ids:
            placeholders = ",".join("?" for _ in book_ids)
            sql.append(f"AND c.book_id IN ({placeholders})")
            params.extend(int(item) for item in book_ids)
        sql.append("ORDER BY raw_score LIMIT ?")
        params.append(int(limit))

        try:
            rows = self.conn.execute(" ".join(sql), params).fetchall()
        except sqlite3.OperationalError:
            # 查询词仅含 FTS 运算符等异常输入时，按无命中处理
            return []
        return [dict(row) | {"score": -float(row["raw_score"])} for row in rows]

    def search_books_bm25(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        match = build_match_query(query)
        if not match:
            return []
        try:
            rows = self.conn.execute(
                "SELECT b.id AS book_id, b.title, bm25(books_fts) AS raw_score FROM books_fts"
                " JOIN books b ON b.id = books_fts.rowid"
                " WHERE books_fts MATCH ? ORDER BY raw_score LIMIT ?",
                (match, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(row) | {"score": -float(row["raw_score"])} for row in rows]

    # ------------------------------------------------------------ 双向加权图谱

    def upsert_link(
        self,
        src_book_id: int,
        dst_book_id: int,
        weight: float = 0.5,
        relation: str = "related",
        half_life_days: float = 30.0,
        created_by: str = "model",
    ) -> None:
        """建立/更新联想边。

        `created_by` 记录**关联来源**（`user` / `model` / `import`）。冲突更新的来源规则：
        用户显式确认永远优先（`user` 可覆盖 `model`/`import`），而模型再次触碰
        不会把用户或导入建立的边降级——即 "user 向上覆盖，model 向下不覆盖"。
        """
        if src_book_id == dst_book_id:
            raise ValueError("不允许建立指向自身的联想边")
        if created_by not in LINK_CREATORS:
            raise ValueError(f"created_by 必须是 {LINK_CREATORS} 之一，收到 {created_by!r}")
        now = to_iso()
        self.conn.execute(
            "INSERT INTO links (src_book_id, dst_book_id, relation, weight, half_life_days,"
            " created_by, last_touched_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(src_book_id, dst_book_id, relation) DO UPDATE SET"
            "   weight = excluded.weight,"
            "   half_life_days = excluded.half_life_days,"
            "   last_touched_at = excluded.last_touched_at,"
            "   created_by = CASE"
            "     WHEN links.created_by = 'user' THEN 'user'"
            "     WHEN excluded.created_by = 'user' THEN 'user'"
            "     ELSE links.created_by END",
            (
                src_book_id,
                dst_book_id,
                relation,
                float(weight),
                float(half_life_days),
                created_by,
                now,
                now,
            ),
        )
        self._commit()

    def neighbors(
        self,
        book_id: int,
        now: datetime | None = None,
        include_severed: bool = False,
    ) -> list[dict[str, Any]]:
        """返回与 book_id 相连的边，含方向、衰减后的有效权重，便于双向扩散。

        `include_severed=False`（默认）时过滤掉 `is_severed = 1` 的断链，
        这正是检索图扩散所依赖的语义。
        """
        sql = "SELECT * FROM links WHERE (src_book_id = ? OR dst_book_id = ?)"
        params: list[Any] = [book_id, book_id]
        if not include_severed:
            sql += " AND is_severed = 0"
        rows = self.conn.execute(sql, params).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            link = dict(row)
            is_out = link["src_book_id"] == book_id
            link["direction"] = "out" if is_out else "in"
            link["other_book_id"] = link["dst_book_id"] if is_out else link["src_book_id"]
            link["decay"] = time_decay(link["last_touched_at"], link["half_life_days"], now)
            link["effective_weight"] = link["weight"] * link["decay"]
            result.append(link)
        result.sort(key=lambda item: item["effective_weight"], reverse=True)
        return result

    def sever_link(
        self,
        src_book_id: int,
        dst_book_id: int,
        relation: str = "related",
    ) -> bool:
        """把边标记为断链（不删除，保留证据）。返回是否命中已有边。"""
        row = self.conn.execute(
            "SELECT id FROM links WHERE src_book_id = ? AND dst_book_id = ? AND relation = ?",
            (src_book_id, dst_book_id, relation),
        ).fetchone()
        if row is None:
            return False
        self.conn.execute(
            "UPDATE links SET is_severed = 1, severed_at = ? WHERE id = ?",
            (to_iso(), row["id"]),
        )
        self._commit()
        return True

    def unsever_link(
        self, src_book_id: int, dst_book_id: int, relation: str = "related"
    ) -> bool:
        """复活一条断链（再次被验证有效时使用，不新建边）。"""
        cur = self.conn.execute(
            "UPDATE links SET is_severed = 0, severed_at = NULL"
            " WHERE src_book_id = ? AND dst_book_id = ? AND relation = ? AND is_severed = 1",
            (src_book_id, dst_book_id, relation),
        )
        self._commit()
        return cur.rowcount > 0

    def list_links(
        self, book_id: int | None = None, include_severed: bool = True
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM links"
        conditions: list[str] = []
        params: list[Any] = []
        if book_id is not None:
            conditions.append("(src_book_id = ? OR dst_book_id = ?)")
            params.extend([book_id, book_id])
        if not include_severed:
            conditions.append("is_severed = 0")
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY weight DESC"
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def touch_link(
        self,
        src_book_id: int,
        dst_book_id: int,
        delta: float = 0.05,
        relation: str = "related",
    ) -> None:
        """被再次召回时给边加权（上限 1.0）并刷新触达时间。"""
        self.adjust_link_weight(src_book_id, dst_book_id, delta, relation=relation)

    def adjust_link_weight(
        self,
        src_book_id: int,
        dst_book_id: int,
        delta: float,
        relation: str = "related",
        min_weight: float = 0.0,
        max_weight: float = 1.0,
    ) -> float | None:
        """按 delta 增减边权（clamp 到 [min, max]）并刷新触达时间，返回新权重。"""
        row = self.conn.execute(
            "SELECT id, weight FROM links WHERE src_book_id = ? AND dst_book_id = ?"
            " AND relation = ?",
            (src_book_id, dst_book_id, relation),
        ).fetchone()
        if row is None:
            return None
        new_weight = max(min_weight, min(max_weight, float(row["weight"]) + float(delta)))
        self.conn.execute(
            "UPDATE links SET weight = ?, last_touched_at = ? WHERE id = ?",
            (new_weight, to_iso(), row["id"]),
        )
        self._commit()
        return new_weight

    # ------------------------------------------------------------ 人工调控（Phase 5）

    def link_books(
        self,
        src_book_id: int,
        dst_book_id: int,
        weight: float = 0.8,
        relation: str = "related",
    ) -> dict[str, Any]:
        """人工建立/更新两本书的关联边，来源标记为 `user`。

        人工建边会**复活**已断链的边（用户说它有关，就有关）。
        """
        self.upsert_link(
            int(src_book_id),
            int(dst_book_id),
            weight=float(weight),
            relation=relation,
            half_life_days=90.0,
            created_by="user",
        )
        link = self.get_link_between(int(src_book_id), int(dst_book_id), relation=relation)
        if link is not None:
            self.set_link_metrics(int(link["id"]), is_severed=False, ineffective_count=0)
            link = self.get_link_between(int(src_book_id), int(dst_book_id), relation=relation)
        return link or {}

    def sever_link_by_id(self, link_id: int) -> bool:
        """按边 id 手动断链。"""
        row = self.conn.execute(
            "SELECT id FROM links WHERE id = ?", (int(link_id),)
        ).fetchone()
        if row is None:
            return False
        self.set_link_metrics(int(link_id), is_severed=True)
        return True

    def unsever_link_by_id(self, link_id: int) -> bool:
        """按边 id 手动恢复（复活）断链。"""
        row = self.conn.execute(
            "SELECT id, is_severed FROM links WHERE id = ?", (int(link_id),)
        ).fetchone()
        if row is None:
            return False
        self.set_link_metrics(int(link_id), is_severed=False, ineffective_count=0)
        return True

    def set_link_weight_by_id(self, link_id: int, weight: float) -> dict[str, Any] | None:
        """按边 id 直接设定权重（人工微调）。"""
        return self.set_link_metrics(int(link_id), weight=float(weight))

    def delete_link(self, link_id: int) -> bool:
        """物理删除一条边（彻底移除，非断链）。"""
        cur = self.conn.execute("DELETE FROM links WHERE id = ?", (int(link_id),))
        self._commit()
        return cur.rowcount > 0

    def graph_view(
        self, include_severed: bool = False, min_weight: float = 0.0
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """给可视化用的图数据：返回 `(nodes, edges)`。

        节点只含一次查询所需的字段，边带来源与断链状态。
        """
        books = self.conn.execute(
            "SELECT id, title, topic, summary, status, importance, cbr_json,"
            " created_at, sealed_at FROM books ORDER BY id"
        ).fetchall()
        nodes: list[dict[str, Any]] = []
        valid_ids: set[int] = set()
        for row in books:
            book = dict(row)
            valid_ids.add(int(book["id"]))
            cbr = None
            if book.get("cbr_json"):
                try:
                    cbr = json.loads(book["cbr_json"])
                except (json.JSONDecodeError, TypeError):
                    cbr = None
            nodes.append(
                {
                    "id": int(book["id"]),
                    "title": book.get("title") or f"#{book['id']}",
                    "topic": book.get("topic") or "",
                    "summary": book.get("summary") or "",
                    "status": book.get("status") or "",
                    "importance": float(book.get("importance") or 0.5),
                    "has_cbr": bool(cbr),
                    "cbr_domain": (cbr or {}).get("cbr_domain", ""),
                }
            )

        sql = "SELECT * FROM links WHERE weight >= ?"
        params: list[Any] = [float(min_weight)]
        if not include_severed:
            sql += " AND is_severed = 0"
        sql += " ORDER BY weight DESC"

        edges: list[dict[str, Any]] = []
        for row in self.conn.execute(sql, params).fetchall():
            link = dict(row)
            src, dst = int(link["src_book_id"]), int(link["dst_book_id"])
            if src not in valid_ids or dst not in valid_ids:
                continue
            edges.append(
                {
                    "id": int(link["id"]),
                    "source": src,
                    "target": dst,
                    "weight": float(link["weight"]),
                    "created_by": link.get("created_by") or "model",
                    "is_severed": bool(link.get("is_severed")),
                    "relation": link.get("relation") or "related",
                    "last_touched_at": link.get("last_touched_at") or "",
                }
            )
        return nodes, edges

    def touch_link_between(
        self,
        book_a: int,
        book_b: int,
        delta: float = 0.02,
        relation: str = "related",
    ) -> float | None:
        """刷新两本书之间**任意方向**的边的触达时间并微量加权。

        关联边是有向的，但"又被用到了"这件事与方向无关，因此这里不区分 src/dst。
        返回新权重；两书之间尚无该 relation 的边时返回 None。
        """
        link = self.get_link_between(book_a, book_b, relation=relation)
        if link is None:
            return None
        new_weight = max(0.0, min(1.0, float(link["weight"]) + float(delta)))
        self.set_link_metrics(int(link["id"]), weight=new_weight)
        return new_weight

    def get_link_between(
        self, book_a: int, book_b: int, relation: str = "related"
    ) -> dict[str, Any] | None:
        """取两书之间**任意方向**的边。"""
        row = self.conn.execute(
            "SELECT * FROM links WHERE relation = ? AND"
            " ((src_book_id = ? AND dst_book_id = ?) OR (src_book_id = ? AND dst_book_id = ?))",
            (relation, book_a, book_b, book_b, book_a),
        ).fetchone()
        return dict(row) if row else None

    def set_link_metrics(
        self,
        link_id: int,
        *,
        weight: float | None = None,
        ineffective_count: int | None = None,
        is_severed: bool | None = None,
        touch: bool = True,
    ) -> dict[str, Any] | None:
        """按需更新边权 / 无效计数 / 断链标记，返回更新后的整行。"""
        fields: dict[str, Any] = {}
        if weight is not None:
            fields["weight"] = max(0.0, min(1.0, float(weight)))
        if ineffective_count is not None:
            fields["ineffective_count"] = max(0, int(ineffective_count))
        if is_severed is not None:
            fields["is_severed"] = 1 if is_severed else 0
            fields["severed_at"] = to_iso() if is_severed else None
        if touch:
            fields["last_touched_at"] = to_iso()
        if not fields:
            return self.conn.execute(
                "SELECT * FROM links WHERE id = ?", (int(link_id),)
            ).fetchone() and dict(
                self.conn.execute("SELECT * FROM links WHERE id = ?", (int(link_id),)).fetchone()
            )
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self.conn.execute(
            f"UPDATE links SET {assignments} WHERE id = ?",
            list(fields.values()) + [int(link_id)],
        )
        self._commit()
        row = self.conn.execute("SELECT * FROM links WHERE id = ?", (int(link_id),)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ 逐轮消息

    def add_message(
        self,
        book_id: int | None,
        role: str,
        content: str,
        *,
        chapter_id: int | None = None,
        referenced_book_ids: Sequence[int] | None = None,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        seq: int | None = None,
    ) -> int:
        """落库一轮消息。`referenced_book_ids` 去重后以 JSON 数组存储。"""
        refs = sorted({int(item) for item in (referenced_book_ids or [])})
        if seq is None:
            seq = self.next_message_seq(book_id)
        cur = self.conn.execute(
            "INSERT INTO messages (book_id, chapter_id, role, content, referenced_book_ids,"
            " tool_name, tool_call_id, seq, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                book_id,
                chapter_id,
                role,
                content or "",
                json.dumps(refs),
                tool_name,
                tool_call_id,
                seq,
                to_iso(),
            ),
        )
        self._commit()
        return int(cur.lastrowid)

    def next_message_seq(self, book_id: int | None) -> int:
        if book_id is None:
            return 1
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS nxt FROM messages WHERE book_id = ?",
            (book_id,),
        ).fetchone()
        return int(row["nxt"])

    def delete_message(self, message_id: int) -> None:
        """删除单条消息（用于模型调用失败时回滚未完成的用户输入）。"""
        self.conn.execute("DELETE FROM messages WHERE id = ?", (int(message_id),))
        self._commit()

    def list_messages(
        self, book_id: int, limit: int | None = None, after_id: int = 0
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM messages WHERE book_id = ? AND id > ? ORDER BY seq, id"
        params: list[Any] = [book_id, int(after_id)]
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [self._message_dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def to_chat_messages(
        self,
        book_id: int,
        limit: int | None = None,
        roles: Sequence[str] = ("system", "user", "assistant"),
        include_tool: bool = False,
    ) -> list[dict[str, Any]]:
        """还原成 OpenAI `messages` 列表，用于精准重建多轮上下文。"""
        rows = self.list_messages(book_id, limit=limit)
        allowed = set(roles) | ({"tool"} if include_tool else set())
        payload: list[dict[str, Any]] = []
        for row in rows:
            if row["role"] not in allowed:
                continue
            message: dict[str, Any] = {"role": row["role"], "content": row["content"]}
            if row["role"] == "tool" and row["tool_call_id"]:
                message["tool_call_id"] = row["tool_call_id"]
            payload.append(message)
        return payload

    def referenced_books(self, book_id: int) -> dict[int, int]:
        """统计本书内每本书被引用的轮次数，供 Phase 3 复盘打分。"""
        counts: dict[int, int] = {}
        rows = self.conn.execute(
            "SELECT referenced_book_ids FROM messages WHERE book_id = ?", (book_id,)
        ).fetchall()
        for row in rows:
            try:
                refs = json.loads(row["referenced_book_ids"] or "[]")
            except (json.JSONDecodeError, TypeError):
                continue
            for ref in refs if isinstance(refs, list) else []:
                try:
                    book_ref = int(ref)
                except (TypeError, ValueError):
                    continue
                counts[book_ref] = counts.get(book_ref, 0) + 1
        return counts

    # ------------------------------------------------------------ L1 版本快照

    def snapshot_core_memory(
        self,
        immutable_persona: str,
        user_profile_card: Mapping[str, Any] | str,
        evolving_strategies: str,
        change_reason: str = "",
        source_book_id: int | None = None,
        max_strategy_chars: int = 800,
    ) -> int:
        """新增一行 L1 快照，并把 profile 的“当前指针”指向该版本。"""
        if len(evolving_strategies) > max_strategy_chars:
            raise ValueError(
                f"evolving_strategies 超限：{len(evolving_strategies)} 字 > "
                f"{max_strategy_chars} 字，请先合并同类项再提交。"
            )
        if isinstance(user_profile_card, Mapping):
            card_json = json.dumps(dict(user_profile_card), ensure_ascii=False)
        else:
            card_json = str(user_profile_card)
        cur = self.conn.execute(
            "INSERT INTO core_memory_versions (immutable_persona, user_profile_card,"
            " evolving_strategies, change_reason, source_book_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                immutable_persona,
                card_json,
                evolving_strategies,
                change_reason,
                source_book_id,
                to_iso(),
            ),
        )
        self._commit()
        version_id = int(cur.lastrowid)
        self.set_profile("current_version_id", version_id)
        return version_id

    def get_core_version(self, version_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM core_memory_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        return self._core_version_dict(row)

    def list_core_versions(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM core_memory_versions ORDER BY version_id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._core_version_dict(row) for row in rows]  # type: ignore[misc]

    def latest_core_version(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM core_memory_versions ORDER BY version_id DESC LIMIT 1"
        ).fetchone()
        return self._core_version_dict(row)

    def current_core_memory(self) -> dict[str, Any]:
        """当前生效的 L1（优先读版本快照，缺失时回落到 profile 键值）。"""
        version_id = self.get_profile("current_version_id")
        if version_id is not None:
            version = self.get_core_version(int(version_id))
            if version is not None:
                return version
        return {
            "version_id": None,
            "immutable_persona": self.get_profile("immutable_persona", ""),
            "user_profile_card": self.get_profile("user_profile_card", {}),
            "evolving_strategies": self.get_profile("evolving_strategies", ""),
            "change_reason": "",
            "source_book_id": None,
            "created_at": None,
        }

    def rollback_core_memory(self, version_id: int) -> int:
        """回滚 L1 到指定版本：写回三字段，并**再追加**一行记录回滚动作。

        返回新产生的版本号。目标版本不存在时抛 `ValueError`。
        """
        target = self.get_core_version(version_id)
        if target is None:
            raise ValueError(f"版本 {version_id} 不存在，无法回滚")
        self.set_profile("immutable_persona", target["immutable_persona"])
        self.set_profile("user_profile_card", target["user_profile_card"])
        self.set_profile("evolving_strategies", target["evolving_strategies"])
        return self.snapshot_core_memory(
            immutable_persona=target["immutable_persona"],
            user_profile_card=target["user_profile_card"],
            evolving_strategies=target["evolving_strategies"],
            change_reason=f"rollback to v{version_id}",
            source_book_id=target["source_book_id"],
        )

    def update_profile_card(
        self, card: Mapping[str, Any] | str, reason: str = "manual: 编辑档案卡"
    ) -> int:
        """人工编辑客观事实档案卡，**追加新版本**（不覆盖历史）。

        `immutable_persona` 与现有策略保持不变。
        """
        current = self.current_core_memory()
        return self.snapshot_core_memory(
            immutable_persona=current.get("immutable_persona") or "",
            user_profile_card=card,
            evolving_strategies=current.get("evolving_strategies") or "",
            change_reason=reason,
            source_book_id=None,
        )

    def update_strategies(
        self, strategies: str, reason: str = "manual: 编辑策略"
    ) -> int:
        """人工编辑 `evolving_strategies`，**追加新版本**并受 800 字硬约束。

        超限时抛 `ValueError`（由 `snapshot_core_memory` 拦截），历史版本不动。
        """
        current = self.current_core_memory()
        return self.snapshot_core_memory(
            immutable_persona=current.get("immutable_persona") or "",
            user_profile_card=current.get("user_profile_card") or {},
            evolving_strategies=strategies,
            change_reason=reason,
            source_book_id=None,
        )

    # ------------------------------------------------------------ 档案卡

    def set_profile(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO profile (key, value, updated_at) VALUES (?, ?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value,"
            " updated_at = excluded.updated_at",
            (key, json.dumps(value, ensure_ascii=False), to_iso()),
        )
        self._commit()

    def get_profile(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM profile WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except (json.JSONDecodeError, TypeError):
            return row["value"]

    def all_profile(self) -> dict[str, Any]:
        rows = self.conn.execute("SELECT key, value FROM profile").fetchall()
        return {row["key"]: self.get_profile(row["key"]) for row in rows}

    # ------------------------------------------------------------ 导入进度（Phase 4）

    def is_imported(self, source_path: str, block_hash: str) -> bool:
        """该文件里的这个块是否已成功导入过（断点续传的核心判断）。"""
        row = self.conn.execute(
            "SELECT status FROM import_progress WHERE source_path = ? AND block_hash = ?",
            (str(source_path), str(block_hash)),
        ).fetchone()
        return bool(row and row["status"] == "done")

    def get_import_row(self, source_path: str, block_hash: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM import_progress WHERE source_path = ? AND block_hash = ?",
            (str(source_path), str(block_hash)),
        ).fetchone()
        return dict(row) if row else None

    def mark_imported(
        self,
        source_path: str,
        block_hash: str,
        book_id: int | None = None,
        char_count: int = 0,
        status: str = "done",
        message: str = "",
    ) -> None:
        """记录一个块的导入结果。`done` 会被续传跳过，`failed` 允许下次重试。"""
        if status not in ("done", "failed"):
            raise ValueError(f"非法导入状态：{status}")
        now = to_iso()
        self.conn.execute(
            "INSERT INTO import_progress (source_path, block_hash, status, book_id,"
            " char_count, message, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(source_path, block_hash) DO UPDATE SET"
            "   status = excluded.status,"
            "   book_id = COALESCE(excluded.book_id, import_progress.book_id),"
            "   char_count = excluded.char_count,"
            "   message = excluded.message,"
            "   updated_at = excluded.updated_at",
            (
                str(source_path),
                str(block_hash),
                status,
                int(book_id) if book_id is not None else None,
                int(char_count),
                message,
                now,
                now,
            ),
        )
        self._commit()

    def import_stats(self) -> dict[str, int]:
        """导入统计：成功/失败/涉及文件数/总字符。"""
        rows = self.conn.execute(
            "SELECT status, COUNT(*) AS n, COALESCE(SUM(char_count), 0) AS chars"
            " FROM import_progress GROUP BY status"
        ).fetchall()
        stats = {"done": 0, "failed": 0, "chars": 0, "files": 0, "books": 0}
        for row in rows:
            stats[row["status"]] = int(row["n"])
            stats["chars"] += int(row["chars"])
        stats["files"] = int(
            self.conn.execute(
                "SELECT COUNT(DISTINCT source_path) AS n FROM import_progress"
            ).fetchone()["n"]
        )
        stats["books"] = int(
            self.conn.execute(
                "SELECT COUNT(*) AS n FROM import_progress WHERE book_id IS NOT NULL"
            ).fetchone()["n"]
        )
        return stats

    def imported_book_ids(self, limit: int = 200) -> list[int]:
        rows = self.conn.execute(
            "SELECT book_id FROM import_progress WHERE book_id IS NOT NULL"
            " ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [int(row["book_id"]) for row in rows]

    def recent_imported_books(self, limit: int = 30) -> list[dict[str, Any]]:
        """最近导入的书（按书的创建时间倒序），供 L1 宏观扫描使用。"""
        rows = self.conn.execute(
            "SELECT b.* FROM import_progress p JOIN books b ON b.id = p.book_id"
            " WHERE p.book_id IS NOT NULL ORDER BY b.id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        seen: set[int] = set()
        books: list[dict[str, Any]] = []
        for row in rows:
            book_id = int(row["id"])
            if book_id in seen:
                continue
            seen.add(book_id)
            book = self._book_dict(row)
            if book is not None:
                books.append(book)
        return books

    # ------------------------------------------------------------ 工具

    def count(self, table: str) -> int:
        if table not in {
            "books",
            "chapters",
            "links",
            "profile",
            "messages",
            "core_memory_versions",
            "import_progress",
        }:
            raise ValueError(f"不支持统计的表：{table}")
        row = self.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])

    @staticmethod
    def _book_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        book = dict(row)
        raw = book.get("cbr_json")
        if raw:
            try:
                book["cbr"] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                book["cbr"] = None
        else:
            book["cbr"] = None
        return book

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> dict[str, Any]:
        message = dict(row)
        raw = message.get("referenced_book_ids")
        try:
            parsed = json.loads(raw or "[]")
            message["referenced_book_ids"] = (
                [int(item) for item in parsed] if isinstance(parsed, list) else []
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            message["referenced_book_ids"] = []
        return message

    @staticmethod
    def _core_version_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        version = dict(row)
        raw_card = version.get("user_profile_card")
        try:
            version["user_profile_card"] = json.loads(raw_card or "{}")
        except (json.JSONDecodeError, TypeError):
            version["user_profile_card"] = raw_card
        version["strategy_chars"] = len(version.get("evolving_strategies") or "")
        return version


def open_db(db_path: str | Path = ":memory:") -> LibraryDB:
    """便捷构造器。"""
    return LibraryDB(db_path)