"""SQLite 安全滚动备份（Phase 5）。

为什么不用 `shutil.copy`：数据库处于 **WAL 模式**时，`.db` 文件本身可能不包含
最新事务（数据还在 `-wal` 里），直接拷贝会拿到一个"看起来正常但少了最近记录"的库。

`sqlite3.Connection.backup()` 走的是 SQLite 官方 Online Backup API：
它会拿到一个**一致性快照**，且不会阻塞正在读写的主连接。
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

#: 默认保留的备份份数
DEFAULT_KEEP = 5

#: 备份文件名前缀
PREFIX = "library_"


@dataclass
class BackupResult:
    """一次备份的结果。"""

    path: Path
    size_bytes: int
    removed: list[Path]
    skipped_reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.skipped_reason

    def describe(self) -> str:
        if not self.ok:
            return f"跳过备份：{self.skipped_reason}"
        text = f"已备份 → {self.path.name}（{self.size_bytes / 1024:.1f} KB）"
        if self.removed:
            text += f"，清理旧备份 {len(self.removed)} 份"
        return text


def backup_dir_for(db_path: str | Path) -> Path:
    """备份目录固定为 `<db 所在目录>/backups`。"""
    return Path(db_path).expanduser().resolve().parent / "backups"


def list_backups(db_path: str | Path) -> list[Path]:
    """按**从新到旧**列出已有备份。"""
    directory = backup_dir_for(db_path)
    if not directory.is_dir():
        return []
    files = [item for item in directory.glob(f"{PREFIX}*.db") if item.is_file()]
    files.sort(key=lambda item: (item.stat().st_mtime, item.name), reverse=True)
    return files


def prune_backups(db_path: str | Path, keep: int = DEFAULT_KEEP) -> list[Path]:
    """只保留最近 `keep` 份，返回被删除的列表。"""
    if keep < 0:
        keep = 0
    backups = list_backups(db_path)
    stale = backups[keep:]
    removed: list[Path] = []
    for path in stale:
        try:
            path.unlink()
            removed.append(path)
        except OSError:
            continue
    return removed


def create_backup(
    db_path: str | Path,
    keep: int = DEFAULT_KEEP,
    tag: str = "",
    now: datetime | None = None,
) -> BackupResult:
    """用 SQLite Online Backup API 生成一致性快照，并滚动清理旧备份。

    * 源库不存在或为空 → 返回 `skipped_reason`，不抛异常（避免阻断启动）。
    * 目标文件重名 → 追加序号，绝不覆盖已有备份。
    """
    source = Path(db_path).expanduser()
    if not source.exists():
        return BackupResult(path=source, size_bytes=0, removed=[], skipped_reason="数据库不存在")

    if source.stat().st_size == 0:
        return BackupResult(path=source, size_bytes=0, removed=[], skipped_reason="数据库是空文件")

    moment = now or datetime.now()
    stamp = moment.strftime("%Y%m%d_%H%M%S")
    suffix = f"_{tag}" if tag else ""
    directory = backup_dir_for(source)
    directory.mkdir(parents=True, exist_ok=True)

    target = directory / f"{PREFIX}{stamp}{suffix}.db"
    counter = 1
    while target.exists():
        target = directory / f"{PREFIX}{stamp}{suffix}_{counter}.db"
        counter += 1

    tmp_target = target.with_suffix(".db.part")
    try:
        # 关键：backup() 读取的是一致性快照，WAL 里的未落盘事务也会被包含。
        # 注意 `with sqlite3.connect(...)` 只提交事务、**不关闭连接**，
        # 必须用 closing() 显式关闭，否则 Windows 上文件句柄未释放会改名失败。
        with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(str(tmp_target))) as dst:
                src.backup(dst)
                dst.commit()
        os.replace(tmp_target, target)
    except Exception as exc:  # noqa: BLE001 - 备份失败不应让程序起不来
        try:
            if tmp_target.exists():
                tmp_target.unlink()
        except OSError:
            pass
        return BackupResult(path=target, size_bytes=0, removed=[], skipped_reason=f"备份失败：{exc}")

    removed = prune_backups(source, keep=keep)
    size = target.stat().st_size if target.exists() else 0
    return BackupResult(path=target, size_bytes=size, removed=removed)


def ensure_dir_ignored(gitignore: str | Path = ".gitignore", entry: str = "data/backups/") -> bool:
    """确认备份目录已被 .gitignore 覆盖（返回是否已存在该条目）。"""
    path = Path(gitignore)
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned in (entry, entry.rstrip("/"), "data/", "data"):
            return True
    return False


def restore_backup(backup_path: str | Path, db_path: str | Path) -> Path:
    """把备份还原回主库（先备份当前库，避免还原本身造成不可逆损失）。"""
    source = Path(backup_path).expanduser()
    target = Path(db_path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"备份不存在：{source}")

    safety = create_backup(target, tag="pre_restore")
    target.parent.mkdir(parents=True, exist_ok=True)

    # 还原时清掉残留的 -wal/-shm，避免旧日志覆盖还原结果
    for suffix in ("-wal", "-shm"):
        leftover = target.with_name(target.name + suffix)
        if leftover.exists():
            try:
                leftover.unlink()
            except OSError:
                pass

    shutil.copyfile(source, target)
    return safety.path if safety.ok else target


def backup_on_startup(db_path: str | Path, keep: int = DEFAULT_KEEP, tag: str = "startup") -> BackupResult:
    """启动入口调用：安全备份 + 滚动清理，任何异常都吞掉并如实返回原因。"""
    try:
        return create_backup(db_path, keep=keep, tag=tag)
    except Exception as exc:  # noqa: BLE001
        return BackupResult(path=Path(db_path), size_bytes=0, removed=[], skipped_reason=str(exc))