"""Library-Butler Agent CLI 主入口（Phase 2）。

启动：
    python main.py
    python main.py --no-vector    # 只用 BM25，跳过向量模型加载

斜杠命令：
    /close              手动封存当前书（Phase 3 复盘接口预留）
    /books              查看书架
    /memory             查看当前 L1 人设与档案卡
    /rollback <id>      回滚 L1 到指定版本
    /sleep              触发睡眠复盘（Phase 3 未实现，仅提示）
    /help               命令列表
    /exit               退出（自动封存未完成的书）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # pragma: no cover
        pass

from rich.console import Console, Group  # noqa: E402
from rich.markdown import Markdown  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.progress import (  # noqa: E402
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402

from src.butler import Butler, CloseResult, TurnResult, build_butler  # noqa: E402
from src.config import ConfigError, get_settings  # noqa: E402
from src.db import LibraryDB  # noqa: E402
from src.llm_client import LLMError  # noqa: E402

console = Console()

HELP_TEXT = """[bold]可用命令[/bold]
  [cyan]/close[/cyan]            手动封存当前这本书
  [cyan]/books[/cyan]            查看书架
  [cyan]/memory[/cyan]           查看当前 L1 人设与档案卡
  [cyan]/rollback <版本号>[/cyan] 回滚 L1 到指定版本
  [cyan]/sleep[/cyan]            睡眠复盘（默认只跑未复盘的）
  [cyan]/sleep <id> --force[/cyan] 重跑指定书的复盘
  [cyan]/import <路径>[/cyan]     导入 .md 历史对话（文件或文件夹）
  [cyan]/import <路径> --dry-run[/cyan] 只预估会切出多少本书
  [cyan]/links [书id][/cyan]      查看关联边（含边 ID）
  [cyan]/link <a> <b> [权重][/cyan] 人工关联两本书
  [cyan]/sever <边ID> [--undo][/cyan] 手动断链 / 恢复关联
  [cyan]/delete-book <id> --yes[/cyan] 彻底删除一本书（含向量）
  [cyan]/help[/cyan]             显示本帮助
  [cyan]/exit[/cyan]             退出（自动封存未完成的书）

直接输入文字即可与管家对话；Ctrl+C 或 Ctrl+D 也能安全退出。"""

ACTION_STYLE = {
    "same_topic": ("同章继续", "dim"),
    "new_chapter": ("新开一章（联想跃迁）", "yellow"),
    "new_book": ("封存旧书 · 开新书", "magenta"),
    "timeout_new_book": ("超时强制封存 · 开新书", "red"),
}


# ---------------------------------------------------------------- 渲染

def print_sleep_report(report: Any) -> None:
    """打印一次睡眠复盘的结果。"""
    if getattr(report, "failed", False):
        console.print(
            f"[red]💤 复盘失败[/red]《{report.title}》：{report.error}\n"
            f"  [dim]这本书保持「未复盘」状态，可用 /sleep 重试。[/dim]"
        )
        return

    if getattr(report, "skipped", False):
        console.print(f"[dim]💤 《{report.title}》已复盘过，跳过（/sleep {report.book_id} --force 可重跑）[/dim]")
        return

    lines: list[str] = []
    lines.append(f"[bold]《{report.title}》[/bold] 复盘完成")
    if report.book_summary:
        lines.append(f"[dim]整书摘要：{report.book_summary}[/dim]")
    lines.append(f"章节摘要已更新 [bold]{report.chapter_updates}[/bold] 章，FTS 与向量已同步")

    if report.cbr:
        symptoms = "、".join(report.cbr.get("trigger_symptoms") or [])
        lines.append(
            f"[magenta]📌 提炼出 CBR 判例[/magenta] 领域={report.cbr.get('cbr_domain')} "
            f"置信度={report.cbr.get('confidence')}\n"
            f"  症状：{symptoms}\n"
            f"  公理：{report.cbr.get('core_axiom')}"
        )
    else:
        lines.append(f"[dim]📌 未提炼 CBR：{report.cbr_skipped_reason or '不适用'}[/dim]")

    if report.link_changes:
        lines.append("[cyan]🔗 关联边变化[/cyan]")
        for change in report.link_changes:
            lines.append(f"  - {change.describe()}")
    else:
        lines.append("[dim]🔗 本轮没有被引用的历史书，边权未变动[/dim]")

    if report.memory_changed:
        lines.append(
            f"[green]🧠 L1 已更新 → 新版本 v{report.memory_version}[/green]"
            f"（可用 /rollback 回退）"
        )
        for note in report.memory_notes:
            lines.append(f"  [dim]· {note}[/dim]")
    else:
        note = "；".join(report.memory_notes) if report.memory_notes else "无变化"
        lines.append(f"[dim]🧠 L1 未变动（{note}）[/dim]")

    if report.warnings:
        for warning in report.warnings:
            lines.append(f"[yellow]  ! {warning}[/yellow]")

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold]💤 睡眠复盘[/bold]",
            border_style="blue",
        )
    )


def run_reviews(butler: Butler, reports_getter, label: str) -> list[Any]:
    """在"正在进行睡眠复盘…"提示下执行复盘并打印结果。"""
    with console.status(f"[dim]{label}[/dim]", spinner="dots"):
        reports = reports_getter()
    for report in reports:
        print_sleep_report(report)
    if not reports:
        console.print("[dim]没有需要复盘的书。[/dim]")
    return reports


def flush_pending(butler: Butler) -> None:
    """把本次会话封存的书排队复盘。"""
    if not butler.pending_reviews:
        return
    run_reviews(butler, butler.run_pending_reviews, "正在进行睡眠复盘…")


def print_import_report(report: Any) -> None:
    """打印导入结果（或 dry-run 预估）。"""
    if getattr(report, "dry_run", False):
        table = Table(title="🧮 导入预估（dry-run，未调用任何模型）", header_style="bold cyan")
        table.add_column("项目", style="dim")
        table.add_column("数值", justify="right")
        table.add_row("扫描文件", str(len(report.files)))
        table.add_row("识别 section", str(report.sessions_total + report.sessions_skipped_noise))
        table.add_row("可导入会话", str(report.sessions_total))
        table.add_row("噪声已跳过", str(report.sessions_skipped_noise))
        table.add_row("总字符数", f"{report.chars_total:,}")
        approx_books = report.sessions_total
        table.add_row("预计成书", f"{approx_books} 本")
        table.add_row("预计模型调用", f"约 {approx_books * 2} 次（CHAT_MODEL）")
        console.print(table)
        console.print(
            "[dim]去掉 --dry-run 即可真正导入；已导入过的块会自动跳过。[/dim]"
        )
        return

    lines = [
        f"[bold]导入完成[/bold] 用时 {report.elapsed:.1f}s",
        f"新增书籍 [bold green]{report.books_created}[/bold green] 本"
        f"（{report.chars_total:,} 字符）",
    ]
    if report.sessions_already_done:
        lines.append(f"[dim]断点续传：跳过已导入 {report.sessions_already_done} 块[/dim]")
    if report.sessions_skipped_noise:
        lines.append(f"[dim]跳过寒暄噪声 {report.sessions_skipped_noise} 块[/dim]")
    if report.sessions_failed:
        lines.append(f"[red]失败 {report.sessions_failed} 块（可重跑续传）[/red]")
    if report.links_created:
        lines.append(f"[cyan]🔗 初始建网：写入 {report.links_created} 条 import 关联边[/cyan]")

    cbr_books = [result.title for result in report.results if result.has_cbr]
    if cbr_books:
        lines.append(f"[magenta]📌 提炼 CBR 判例 {len(cbr_books)} 本：[/magenta]")
        for title in cbr_books[:8]:
            lines.append(f"  · {title}")
        if len(cbr_books) > 8:
            lines.append(f"  · …… 还有 {len(cbr_books) - 8} 本")

    if report.memory_changed:
        lines.append(
            f"[green]🧠 L1 宏观初始化 → 新版本 v{report.memory_version}[/green]"
            f"（扫描 {report.macro_scanned} 本书，唯一一次）"
        )
    elif report.macro_scanned:
        lines.append(f"[dim]🧠 L1 宏观扫描 {report.macro_scanned} 本，无明显新增认知[/dim]")

    for failure in report.failures[:5]:
        lines.append(f"[yellow]  ! {Path(failure.source_path).name} #{failure.index}：{failure.error[:80]}[/yellow]")

    console.print(Panel("\n".join(lines), title="[bold]📥 冷启动导入[/bold]", border_style="cyan"))


def handle_import(butler: Butler, argument: str) -> None:
    """`/import <路径> [--dry-run] [--limit N]`。"""
    from src.importer import Importer, collect_markdown_files

    tokens = [item for item in (argument or "").split() if item]
    flags = {token for token in tokens if token.startswith("-")}
    paths = [token for token in tokens if not token.startswith("-")]

    if not paths:
        console.print("[yellow]用法：/import <文件或文件夹> [--dry-run] [--limit N][/yellow]")
        return

    target = Path(paths[0].strip('"').strip("'"))
    dry_run = "--dry-run" in flags or "-n" in flags

    limit: int | None = None
    for index, token in enumerate(tokens):
        if token in ("--limit", "-l") and index + 1 < len(tokens) and tokens[index + 1].isdigit():
            limit = int(tokens[index + 1])

    try:
        files = collect_markdown_files(target)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        return
    if not files:
        console.print("[yellow]该路径下没有 .md/.markdown/.txt 文件。[/yellow]")
        return

    importer = Importer(
        db=butler.db,
        llm=butler.llm,
        settings=butler.settings,
        vector_store=butler.vector_store,
    )

    if dry_run:
        with console.status("[dim]正在切分（本地，不调用模型）…[/dim]", spinner="dots"):
            report = importer.run(target, dry_run=True)
        print_import_report(report)
        return

    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("正在导入", total=None)

        def on_progress(done: int, total: int, item: Any) -> None:
            progress.update(
                task,
                total=total,
                completed=done,
                description=f"正在导入 《{item.preview[:18]}》"
                if done < total
                else "正在收尾",
            )

        report = importer.run(target, dry_run=False, limit=limit, progress=on_progress)

    print_import_report(report)
    if report.books_created:
        console.print("[dim]提示：导入的书默认已封存；可用 /books 查看，用 /sleep 单独复盘某本。[/dim]")


def handle_link(butler: Butler, argument: str) -> None:
    """`/link <a> <b> [权重]` 人工关联两本书。"""
    parts = (argument or "").split()
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        console.print("[yellow]用法：/link <书A id> <书B id> [权重 0~1][/yellow]")
        return
    first, second = int(parts[0]), int(parts[1])
    weight = 0.8
    if len(parts) >= 3:
        try:
            weight = max(0.0, min(1.0, float(parts[2])))
        except ValueError:
            console.print("[yellow]权重必须是 0~1 的数字。[/yellow]")
            return

    for book_id in (first, second):
        book = butler.db.get_book(book_id)
        if book is None:
            console.print(f"[yellow]没有 id={book_id} 的书。[/yellow]")
            return

    link = butler.db.link_books(first, second, weight=weight)
    title_a = (butler.db.get_book(first) or {}).get("title", "")
    title_b = (butler.db.get_book(second) or {}).get("title", "")
    console.print(
        f"[green]已建立关联（来源=user）[/green]：《{title_a}》 ↔ 《{title_b}》"
        f"  权重 {float(link.get('weight', weight)):.2f} · link_id={link.get('id')}"
    )


def handle_sever(butler: Butler, argument: str) -> None:
    """`/sever <link_id> [--undo]` 手动断链或恢复。"""
    parts = (argument or "").split()
    if not parts or not parts[0].isdigit():
        console.print("[yellow]用法：/sever <link_id>（加 --undo 表示恢复）[/yellow]")
        console.print("[dim]边 id 可用 /links 查看。[/dim]")
        return
    link_id = int(parts[0])
    undo = "--undo" in parts or "-u" in parts

    if undo:
        ok = butler.db.unsever_link_by_id(link_id)
        console.print(
            f"[green]已恢复关联边 {link_id}[/green]" if ok else f"[yellow]没有 id={link_id} 的边。[/yellow]"
        )
        return
    ok = butler.db.sever_link_by_id(link_id)
    console.print(
        f"[green]已切断关联边 {link_id}[/green]（可用 /sever {link_id} --undo 恢复）"
        if ok
        else f"[yellow]没有 id={link_id} 的边。[/yellow]"
    )


def handle_links(butler: Butler, argument: str) -> None:
    """`/links [书id]` 列出关联边。"""
    parts = (argument or "").split()
    book_id = int(parts[0]) if parts and parts[0].isdigit() else None
    edges = butler.db.list_links(book_id, include_severed=True)
    if not edges:
        console.print("[yellow]没有关联边。[/yellow]")
        return

    table = Table(title="🕸️ 关联边", header_style="bold cyan")
    for column in ("边ID", "来源书", "目标书", "权重", "来源", "状态"):
        table.add_column(column)
    for edge in edges[:40]:
        src = butler.db.get_book(int(edge["src_book_id"])) or {}
        dst = butler.db.get_book(int(edge["dst_book_id"])) or {}
        table.add_row(
            str(edge["id"]),
            f"[{edge['src_book_id']}] {src.get('title', '')[:16]}",
            f"[{edge['dst_book_id']}] {dst.get('title', '')[:16]}",
            f"{float(edge['weight']):.2f}",
            str(edge.get("created_by") or "model"),
            "[red]已断链[/red]" if edge.get("is_severed") else "[green]正常[/green]",
        )
    console.print(table)


def handle_delete_book(butler: Butler, argument: str) -> None:
    """`/delete-book <id> [--yes]` 彻底删除一本书。"""
    parts = (argument or "").split()
    if not parts or not parts[0].isdigit():
        console.print("[yellow]用法：/delete-book <book_id> --yes[/yellow]")
        return
    book_id = int(parts[0])
    impact = butler.db.describe_book_deletion(book_id)
    if not impact.get("exists"):
        console.print(f"[yellow]没有 id={book_id} 的书。[/yellow]")
        return

    console.print(
        Panel(
            f"[bold]《{impact['title']}》[/bold]（id={book_id}, {impact['status']}）\n"
            f"将永久删除：{impact['chapters']} 个章节 · {impact['messages']} 条消息 · "
            f"{impact['links']} 条关联边"
            + ("（含 CBR 判例）" if impact["has_cbr"] else "")
            + ("\n[dim]该书有导入记录，删除后 import_progress 会保留，避免重复导入。[/dim]"
               if impact["imported"] else ""),
            title="[bold red]⚠ 彻底删除确认[/bold red]",
            border_style="red",
        )
    )
    if "--yes" not in parts and "-y" not in parts:
        console.print("[yellow]未执行。确认无误请追加 --yes 重试。[/yellow]")
        return

    result = butler.db.delete_book(book_id)
    removed_vectors = butler.db.delete_book_vectors(
        butler.vector_store, result.get("chapter_ids", [])
    )
    console.print(
        f"[green]已彻底删除[/green]《{impact['title']}》："
        f"{result.get('chapters', 0)} 章 / {result.get('links', 0)} 条边 / {removed_vectors} 个向量"
    )


def print_banner(butler: Butler, vector_ready: bool) -> None:
    settings = butler.settings
    subtitle = (
        f"CHAT=[cyan]{settings.chat_model}[/cyan]  "
        f"LITE=[cyan]{settings.lite_model}[/cyan]  "
        f"SLEEP=[cyan]{settings.sleep_model}[/cyan]\n"
        f"向量检索={'[green]已启用[/green]' if vector_ready else '[yellow]降级为纯 BM25[/yellow]'}  "
        f"召回预算={settings.recall_token_budget} tokens  "
        f"换书阈值={settings.book_timeout_hours:g}h"
    )
    console.print(
        Panel(
            subtitle,
            title="[bold]📚 图书馆管家[/bold]",
            subtitle="输入内容开始对话，/help 查看命令",
            border_style="cyan",
        )
    )


def print_turn(result: TurnResult) -> None:
    """打印一轮的轻量观察日志 + 管家回复。"""
    label, style = ACTION_STYLE.get(result.action, (result.action, "dim"))
    bits = [f"[{style}]▸ {label}[/{style}]", f"[dim]《{result.book_title}》第{result.chapter_seq}章[/dim]"]

    if result.sealed_book_id is not None:
        bits.append(f"[dim]已封存 book_id={result.sealed_book_id}[/dim]")
    if result.degraded:
        bits.append("[yellow]（话题判定降级，保守沿用当前章）[/yellow]")
    console.print("  ".join(bits))
    if result.reason:
        console.print(f"  [dim]↳ {result.reason}[/dim]")

    if result.recalled:
        names = "、".join(dict.fromkeys(f"《{hit.book_title}》" for hit in result.recalled))
        console.print(f"  [blue]🔍 参考了：[/blue]{names}")
    else:
        console.print("  [dim]🔍 本轮没有检索到相关历史[/dim]")

    if result.tools:
        called = "; ".join(tool.brief() for tool in result.tools)
        console.print(f"  [green]🛠 工具：[/green]{called}")
    if result.usage:
        console.print(
            f"  [dim]tokens: {result.usage.get('total_tokens', 0)}[/dim]"
        )

    console.print(
        Panel(
            Markdown(result.reply),
            title="[bold green]管家[/bold green]",
            border_style="green",
            padding=(0, 1),
        )
    )


def print_close(result: CloseResult | None) -> None:
    if result is None:
        console.print("[yellow]当前没有正在写的书。[/yellow]")
        return
    console.print(
        Panel(
            f"[bold]《{result.title}》[/bold] 已封存\n"
            f"章节 {result.chapter_count} 个 · 原文 {result.char_count} 字\n"
            f"[dim]摘要：{result.summary or '（暂无）'}[/dim]\n\n"
            f"[dim]Phase 3 将在此基础上做章节整理、CBR 提炼与图谱复盘。[/dim]",
            title="[bold]📕 合书封存[/bold]",
            border_style="magenta",
        )
    )


def print_shelf(books: list[dict]) -> None:
    if not books:
        console.print("[yellow]书架还是空的。[/yellow]")
        return
    table = Table(title="📚 书架", show_lines=False, header_style="bold cyan")
    table.add_column("ID", justify="right", style="dim")
    table.add_column("书名", overflow="fold")
    table.add_column("状态", justify="center")
    table.add_column("章数", justify="right")
    table.add_column("重要度", justify="right")
    table.add_column("更新时间", style="dim")
    for book in books:
        status = book.get("status", "")
        status_text = "[green]open[/green]" if status == "open" else "[dim]sealed[/dim]"
        table.add_row(
            str(book["id"]),
            book.get("title", ""),
            status_text,
            str(book.get("chapter_count", 0)),
            f"{float(book.get('importance', 0)):.2f}",
            (book.get("updated_at") or "")[:19].replace("T", " "),
        )
    console.print(table)


def print_memory(view: dict) -> None:
    persona = view["immutable_persona"]
    strategies = view["evolving_strategies"] or "（暂无，随复盘逐步沉淀）"

    body = Group(
        Text.assemble(
            ("当前版本 ", "bold"),
            (f"v{view['version_id']}", "bold cyan"),
            (f"   共 {view['total_versions']} 个版本", "dim"),
        ),
        Text(""),
        Text("① 不可变基因（任何流程都不得改写）", style="bold cyan"),
        Markdown(persona),
        Text(""),
        Text("② 客观事实档案", style="bold cyan"),
        Text(_json_pretty(view["user_profile_card"]), style="dim"),
        Text(""),
        Text.assemble(
            ("③ 动态默契策略  ", "bold cyan"),
            (f"{view['strategy_chars']}/{view['strategy_limit']} 字", "dim"),
        ),
        Markdown(strategies),
    )
    console.print(Panel(body, title="[bold]🧠 L1 核心记忆[/bold]", border_style="blue"))


def _json_pretty(value: object) -> str:
    import json

    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):  # pragma: no cover
        return str(value)


# ---------------------------------------------------------------- 命令

def handle_sleep(butler: Butler, argument: str) -> None:
    """`/sleep` 复盘：默认处理所有未复盘的封存书，`--force` 全部重跑。"""
    raw = (argument or "").strip()
    force = "--force" in raw or "-f" in raw
    tokens = [item for item in raw.split() if not item.startswith("-")]

    if tokens:
        target = tokens[0]
        if not target.isdigit():
            console.print("[yellow]用法：/sleep [书 id] [--force][/yellow]")
            return
        book_id = int(target)
        book = butler.db.get_book(book_id)
        if book is None:
            console.print(f"[yellow]没有 id={book_id} 的书。[/yellow]")
            return
        if book.get("status") != "sealed":
            console.print(f"[yellow]《{book['title']}》还没封存，先 /close 再来复盘。[/yellow]")
            return
        run_reviews(
            butler,
            lambda: [butler.run_sleep_for(book_id, force=force)],
            f"正在复盘《{book['title']}》…",
        )
        return

    run_reviews(
        butler,
        lambda: butler.sleep_backlog(force=force),
        "正在进行睡眠复盘…",
    )


def handle_rollback(butler: Butler, argument: str) -> None:
    raw = (argument or "").strip()
    if not raw.isdigit():
        console.print("[yellow]用法：/rollback <version_id>（例如 /rollback 1）[/yellow]")
        return
    version_id = int(raw)
    try:
        new_version = butler.rollback_memory(version_id)
    except ValueError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        return
    view = butler.memory_view()
    console.print(
        f"[green]已回滚到 v{version_id}[/green]，并生成新版本 [bold]v{new_version}[/bold]。"
        f"当前生效版本：v{view['version_id']}"
    )


def dispatch(butler: Butler, line: str) -> bool:
    """处理斜杠命令。返回 False 表示要退出。"""
    command, _, argument = line[1:].partition(" ")
    command = command.strip().lower()

    if command in ("exit", "quit", "q"):
        return False
    if command in ("help", "h", "?"):
        console.print(HELP_TEXT)
    elif command == "close":
        print_close(butler.close_current_book())
        flush_pending(butler)
    elif command == "books":
        print_shelf(butler.shelf())
    elif command == "memory":
        print_memory(butler.memory_view())
    elif command == "rollback":
        handle_rollback(butler, argument)
    elif command == "sleep":
        handle_sleep(butler, argument)
    elif command == "import":
        handle_import(butler, argument)
    elif command == "link":
        handle_link(butler, argument)
    elif command == "sever":
        handle_sever(butler, argument)
    elif command == "links":
        handle_links(butler, argument)
    elif command in ("delete-book", "delete_book"):
        handle_delete_book(butler, argument)
    else:
        console.print(f"[yellow]未知命令 /{command}[/yellow]，输入 /help 查看可用命令。")
    return True


# ---------------------------------------------------------------- 主循环

def main() -> int:
    parser = argparse.ArgumentParser(description="Library-Butler Agent")
    parser.add_argument("--no-vector", action="store_true", help="跳过向量库，只用 BM25")
    parser.add_argument("--no-review", action="store_true", help="封存后不自动复盘（仍可 /sleep 手动触发）")
    parser.add_argument("--no-backup", action="store_true", help="启动时不自动备份")
    parser.add_argument("--db", default=None, help="覆盖数据库路径（调试用）")
    args = parser.parse_args()

    console.print()
    try:
        settings = get_settings()
    except ConfigError as exc:
        console.print(f"[red]配置错误：[/red]{exc}")
        return 2

    settings.ensure_data_dirs()
    db = LibraryDB(args.db or settings.db_path)

    # 启动前安全滚动备份（WAL 一致性快照，失败不阻断启动）
    if not args.no_backup:
        from src.backup import backup_on_startup

        result = backup_on_startup(args.db or settings.db_path, keep=5)
        if result.ok:
            console.print(f"[dim]🛡 {result.describe()}[/dim]")
        elif "不存在" not in result.skipped_reason:
            console.print(f"[yellow]🛡 {result.describe()}[/yellow]")

    # 用 --db 指定别的库时，向量目录必须跟着走。
    # 否则不同库共用同一个 Chroma 集合，chapter_id 会互相覆盖。
    if args.db:
        from dataclasses import replace

        settings = replace(settings, chroma_dir=Path(args.db).with_suffix(".chroma"))
        settings.ensure_data_dirs()

    store = None
    vector_ready = False
    if not args.no_vector:
        try:
            from src.vector_store import build_vector_store

            with console.status("[dim]正在加载向量模型…[/dim]", spinner="dots"):
                store = build_vector_store(settings)
                # `available` 会真正触发模型加载；`is_ready` 在加载前恒为 False
                vector_ready = bool(store.available)
            if not vector_ready:
                console.print(f"[yellow]向量库不可用，已降级为纯 BM25：{store.error}[/yellow]")
                store = None
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]向量库初始化失败，已降级为纯 BM25：{exc}[/yellow]")
            store = None
            vector_ready = False

    if args.no_vector:
        butler = Butler(db=db, settings=settings, vector_store=None, auto_review=not args.no_review)
    else:
        butler = Butler(
            db=db, settings=settings, vector_store=store, auto_review=not args.no_review
        )

    butler.ensure_l1()
    view = butler.memory_view()
    print_banner(butler, vector_ready=vector_ready)
    console.print(
        f"[dim]L1 版本 v{view['version_id']}（共 {view['total_versions']} 个）· "
        f"数据目录 {settings.data_dir}[/dim]\n"
    )

    try:
        while True:
            try:
                line = console.input("[bold cyan]你 ›[/bold cyan]").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break

            # 管道/文件输入可能带 UTF-8 BOM，先剥掉再判断命令
            line = line.lstrip("\ufeff").strip()
            if not line:
                continue
            if line.startswith("/"):
                if not dispatch(butler, line):
                    break
                continue

            try:
                with console.status("[dim]管家在想…[/dim]", spinner="dots"):
                    result = butler.respond(line)
            except LLMError as exc:
                console.print(f"[red]模型调用失败：[/red]{exc}")
                console.print("[dim]这一轮已回滚，没有污染记忆。可以重试或先 /exit。[/dim]")
                continue
            except KeyboardInterrupt:
                console.print("\n[yellow]已中断本轮。[/yellow]")
                continue

            print_turn(result)
            console.print()
            # 话题切换/超时封存后，把被合上的书送去复盘
            flush_pending(butler)

    finally:
        flush_pending(butler)
        pending = butler.current_book_id
        if pending is not None:
            closed = butler.close_current_book()
            if closed is not None:
                console.print(
                    f"[dim]退出前自动封存《{closed.title}》"
                    f"（{closed.chapter_count} 章 / {closed.char_count} 字）[/dim]"
                )
                flush_pending(butler)
        db.close()
        console.print("[dim]再见。[/dim]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())