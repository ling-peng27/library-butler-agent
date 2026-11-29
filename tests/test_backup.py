"""Phase 5 备份测试：SQLite Online Backup API、滚动清理、还原。

全部在 tmp_path 建库，绝不触碰 data/library.db。
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import backup as backup_mod  # noqa: E402
from src.db import LibraryDB  # noqa: E402


def make_db(path: Path, books: int = 3) -> Path:
    """造一个真实的小库（含 WAL 与 FTS），用于备份测试。"""
    db = LibraryDB(path)
    for index in range(books):
        book_id = db.create_book(f"书{index}", topic="测试")
        db.add_chapter(book_id, 1, f"摘要{index}", f"正文内容{index}" * 20, title="章")
        db.seal_book(book_id)
    db.close()
    return path


# ---------------------------------------------------------------- 基础

def test_backup_creates_file(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")

    result = backup_mod.create_backup(db_path, now=datetime(2026, 1, 2, 3, 4, 5))

    assert result.ok is True
    assert result.path.exists()
    assert result.path.name == "library_20260102_030405.db"
    assert result.path.parent == tmp_path / "backups"
    assert result.size_bytes > 0


def test_backup_content_matches_source(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db", books=5)
    result = backup_mod.create_backup(db_path)

    with closing(sqlite3.connect(str(result.path))) as conn:
        books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        chapters = conn.execute("SELECT COUNT(*) FROM chapters").fetchone()[0]
        fts = conn.execute("SELECT COUNT(*) FROM chapters_fts").fetchone()[0]

    assert books == 5
    assert chapters == 5
    assert fts == 5


def test_backup_includes_wal_writes(tmp_path) -> None:
    """WAL 模式下刚写入的数据也必须进备份（这正是不能用文件拷贝的原因）。"""
    db_path = make_db(tmp_path / "library.db", books=1)
    db = LibraryDB(db_path)
    db.create_book("WAL 未落盘的书")
    db.conn.execute("PRAGMA wal_checkpoint(PASSIVE)")  # 不强制 checkpoint
    # 不 close，模拟"程序正在运行时有新事务"
    result = backup_mod.create_backup(db_path)
    db.close()

    with closing(sqlite3.connect(str(result.path))) as conn:
        titles = [row[0] for row in conn.execute("SELECT title FROM books").fetchall()]
    assert "WAL 未落盘的书" in titles


def test_backup_missing_db_is_skipped(tmp_path) -> None:
    result = backup_mod.create_backup(tmp_path / "nope.db")
    assert result.ok is False
    assert "不存在" in result.skipped_reason


def test_backup_empty_file_is_skipped(tmp_path) -> None:
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    result = backup_mod.create_backup(empty)
    assert result.ok is False
    assert "空文件" in result.skipped_reason


def test_backup_never_overwrites(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")
    moment = datetime(2026, 1, 2, 3, 4, 5)

    first = backup_mod.create_backup(db_path, now=moment)
    second = backup_mod.create_backup(db_path, now=moment)

    assert first.path != second.path
    assert second.path.exists()
    assert len(backup_mod.list_backups(db_path)) == 2


def test_backup_tagged(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")
    result = backup_mod.create_backup(db_path, tag="web")
    assert "_web" in result.path.name


# ---------------------------------------------------------------- 滚动清理

def test_prune_keeps_latest(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")
    base = datetime(2026, 1, 1, 0, 0, 0)
    for index in range(8):
        backup_mod.create_backup(db_path, keep=999, now=base + timedelta(minutes=index))

    removed = backup_mod.prune_backups(db_path, keep=3)
    remaining = backup_mod.list_backups(db_path)

    assert len(remaining) == 3
    assert len(removed) == 5
    # 保留的应该是最新的三份（时间戳 HHMMSS：000500/000600/000700）
    assert remaining[0].name == "library_20260101_000700.db"
    assert remaining[-1].name == "library_20260101_000500.db"


def test_create_backup_applies_keep(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")
    base = datetime(2026, 1, 1, 0, 0, 0)
    for index in range(7):
        result = backup_mod.create_backup(
            db_path, keep=5, now=base + timedelta(minutes=index)
        )

    assert len(backup_mod.list_backups(db_path)) == 5
    assert len(result.removed) >= 0


def test_list_backups_newest_first(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")
    base = datetime(2026, 1, 1, 0, 0, 0)
    for index in range(3):
        backup_mod.create_backup(db_path, keep=99, now=base + timedelta(hours=index))

    names = [path.name for path in backup_mod.list_backups(db_path)]
    assert names == sorted(names, reverse=True)


# ---------------------------------------------------------------- 还原

def test_restore_backup(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db", books=2)
    snapshot = backup_mod.create_backup(db_path).path

    # 破坏当前库
    db = LibraryDB(db_path)
    db.conn.execute("DELETE FROM books")
    db.conn.commit()
    db.close()
    assert LibraryDB(db_path).count("books") == 0

    safety = backup_mod.restore_backup(snapshot, db_path)

    restored = LibraryDB(db_path)
    assert restored.count("books") == 2
    restored.close()
    # 还原前会自动备份当前（被破坏的）库
    assert safety.exists()


def test_restore_missing_backup_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        backup_mod.restore_backup(tmp_path / "nope.db", tmp_path / "library.db")


# ---------------------------------------------------------------- 启动集成

def test_backup_on_startup_swallows_errors(tmp_path) -> None:
    result = backup_mod.backup_on_startup(tmp_path / "nope.db")
    assert result.ok is False  # 不抛异常


def test_backup_dir_location(tmp_path) -> None:
    db_path = tmp_path / "custom" / "mydb.db"
    assert backup_mod.backup_dir_for(db_path) == tmp_path / "custom" / "backups"


def test_ensure_dir_ignored(tmp_path) -> None:
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("data/\nnode_modules/\n", encoding="utf-8")
    assert backup_mod.ensure_dir_ignored(gitignore) is True

    other = tmp_path / "other.gitignore"
    other.write_text("node_modules/\n", encoding="utf-8")
    assert backup_mod.ensure_dir_ignored(other) is False

    assert backup_mod.ensure_dir_ignored(tmp_path / "missing") is False


def test_describe_output(tmp_path) -> None:
    db_path = make_db(tmp_path / "library.db")
    result = backup_mod.create_backup(db_path)
    assert "已备份" in result.describe()
    skipped = backup_mod.create_backup(tmp_path / "nope.db")
    assert "跳过" in skipped.describe()