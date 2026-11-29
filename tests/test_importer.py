"""Phase 4 测试：Markdown 导入、断点续传、零成本建网、宏观人格、CBR 提醒。

全部 mock LLM，不联网；语义切分与建网用假 embedder 驱动。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import FakeOpenAI, make_response  # noqa: E402

from src import db as db_module  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.persona import IMMUTABLE_PERSONA, ensure_core_memory  # noqa: E402

from src.importer import (  # noqa: E402
    CHAPTER_TARGET_CHARS,
    MIN_LINK_SIMILARITY,
    MIN_SESSION_CHARS,
    Importer,
    Message,
    SemanticCutter,
    Session,
    build_sessions,
    collect_markdown_files,
    parse_blocks,
    parse_messages,
    plan_sessions,
    split_into_sections,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "history_sample.md"


# ---------------------------------------------------------------- 假响应

def digest_response(
    title: str = "单词该怎么记",
    summary: str = "用户问背单词要不要每天一百个，管家建议控制单次量并重视间隔复习。",
    chapters: list | None = None,
    topic: str = "学习效率",
) -> object:
    payload = {
        "book_title": title,
        "book_summary": summary,
        "topic": topic,
        "chapters": chapters
        if chapters is not None
        else [{"index": 1, "title": "数量与复习间隔", "summary": "建议分组推进并做间隔复习。"}],
    }
    return make_response(json.dumps(payload, ensure_ascii=False))


def cbr_response(worth: bool = False, confidence: float = 0.0) -> object:
    payload = {
        "is_worth_recording": worth,
        "cbr_domain": "学习效率" if worth else "",
        "trigger_symptoms": ["输入过量但记不住"] if worth else [],
        "core_axiom": "记忆的瓶颈不在输入量，而在提取次数。" if worth else "",
        "confidence": confidence,
    }
    return make_response(json.dumps(payload, ensure_ascii=False))


def macro_response(
    facts: dict | None = None,
    strategies: list | None = None,
) -> object:
    payload = {
        "fact_updates": facts if facts is not None else {"兴趣": "东方哲学"},
        "goal_additions": [],
        "taboo_additions": [],
        "strategy_additions": strategies if strategies is not None else ["先问清楚再给建议"],
    }
    return make_response(json.dumps(payload, ensure_ascii=False))


class FakeEmbedder:
    """可控 embedder：按文本关键字返回固定向量。"""

    def __init__(self, table: dict[str, list[float]] | None = None, default: list[float] | None = None):
        self.table = table or {}
        self.default = default or [1.0, 0.0, 0.0]

    def __call__(self, texts):
        vectors = []
        for text in texts:
            for key, vector in self.table.items():
                if key in text:
                    vectors.append(vector)
                    break
            else:
                vectors.append(self.default)
        return vectors


def build(settings, db, script, embedder=None, vector_store=None, delay=0.0) -> tuple[Importer, FakeOpenAI]:
    fake = FakeOpenAI(script)
    llm = LLMClient(settings=settings, client=fake)
    importer = Importer(
        db=db,
        llm=llm,
        settings=settings,
        vector_store=vector_store,
        embedder=embedder,
        delay=delay,
    )
    return importer, fake


def make_long_session(source: str = "long.md", index: int = 1) -> Session:
    """造一个足够长（≥ CBR 阈值 600 字）的会话，用于验证两次模型调用。"""
    messages = [
        Message("user", "我最近总是不敢开始读古文，" + "担心读不懂" * 60),
        Message("assistant", "可以先挑一本注本，" + "每天读一章就够" * 60),
    ]
    return Session(
        source_path=source,
        index=index,
        messages=messages,
        char_count=sum(len(message) for message in messages),
    )


# ---------------------------------------------------------------- Markdown 解析

def test_split_sections_by_heading() -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    sections = split_into_sections(text)

    assert [title for title, _ in sections] == [
        "关于背单词的几个疑问",
        "跑完步膝盖不太舒服",
    ]
    # 每个 section 内的块数 = 轮次数
    assert [len(blocks) for _, blocks in sections] == [4, 5]


def test_deep_heading_does_not_split() -> None:
    """`###` 是正文小标题，不能当成会话边界。"""
    text = FIXTURE.read_text(encoding="utf-8")
    first_section = split_into_sections(text)[0]
    assistant_block = first_section[1][1]

    assert "### 1. 关于数量" in assistant_block
    assert "### 2. 关于复习" in assistant_block


def test_parse_bold_bracket_roles() -> None:
    text = "**[USER]**\n\n你好\n\n---\n\n**[ASSISTANT]**\n\n你好呀\n"
    messages = parse_messages(text)

    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "你好"
    assert messages[1].content == "你好呀"


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        ("**User**", "user"),
        ("User:", "user"),
        ("用户：", "user"),
        ("你：", "user"),
        ("**Assistant**", "assistant"),
        ("Assistant:", "assistant"),
        ("AI：", "assistant"),
        ("助手：", "assistant"),
        ("**[HUMAN]**", "user"),
        ("**[AI]**", "assistant"),
    ],
)
def test_role_marker_variants(marker: str, expected: str) -> None:
    text = f"{marker}\n\n内容内容\n"
    messages = parse_messages(text)
    assert messages and messages[0].role == expected


def test_roleless_blocks_alternate() -> None:
    text = "第一段没有角色标记\n\n---\n\n第二段也没有\n\n---\n\n第三段\n"
    messages = parse_blocks(["第一段没有角色标记", "第二段也没有", "第三段"])

    assert [message.role for message in messages] == ["user", "assistant", "user"]
    assert messages[0].content == "第一段没有角色标记"


def test_parser_handles_crlf() -> None:
    text = "**[USER]**\r\n\r\n甲\r\n\r\n---\r\n\r\n**[ASSISTANT]**\r\n\r\n乙\r\n"
    messages = parse_messages(text)
    assert [message.content for message in messages] == ["甲", "乙"]


def test_build_sessions_from_fixture() -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    sessions = build_sessions(text, "sample.md")

    assert len(sessions) == 2
    assert all(session.char_count > MIN_SESSION_CHARS for session in sessions)
    assert sessions[0].messages[0].role == "user"
    assert "背单词" in sessions[0].text
    assert "膝盖" in sessions[1].text


def test_noise_sessions_skipped() -> None:
    text = "**[USER]**\n\n在吗\n\n---\n\n**[ASSISTANT]**\n\n在的\n"
    sessions = build_sessions(text, "noise.md")
    assert sessions == []


def test_sessions_are_stable_and_hashed() -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    first = build_sessions(text, "sample.md")
    second = build_sessions(text, "sample.md")

    assert [session.block_hash for session in first] == [
        session.block_hash for session in second
    ]
    assert len({session.block_hash for session in first}) == 2


def test_block_hash_changes_with_content() -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    changed = text.replace("上下楼梯", "上下楼和搬重物")
    assert build_sessions(text, "s.md")[1].block_hash != build_sessions(changed, "s.md")[1].block_hash


def test_long_section_is_split_by_size() -> None:
    body = "长" * 50
    blocks = [f"**[USER]**\n\n{body}", f"**[ASSISTANT]**\n\n{body}"] * 200
    text = "\n\n---\n\n".join(blocks)

    sessions = build_sessions(text, "long.md")
    assert len(sessions) > 1, "超长会话应被拆成多本"
    assert all(session.char_count <= 12000 for session in sessions)


# ---------------------------------------------------------------- 语义断崖

def test_semantic_cutter_detects_cliff() -> None:
    embedder = FakeEmbedder(
        table={"背单词": [1.0, 0.0, 0.0], "膝盖": [-1.0, 0.0, 0.0]},
    )
    cutter = SemanticCutter(embedder=embedder)
    assert cutter.is_cut("背单词有什么技巧", "膝盖疼怎么处理") is True
    assert cutter.is_cut("背单词第一组", "背单词第二组") is False


def test_semantic_cutter_without_embedder_never_cuts() -> None:
    cutter = SemanticCutter(embedder=None)
    assert cutter.is_cut("A", "B") is False


def test_semantic_cutter_survives_embedder_error() -> None:
    def boom(_texts):
        raise RuntimeError("模型挂了")

    cutter = SemanticCutter(embedder=boom)
    assert cutter.is_cut("甲", "乙") is False


def test_semantic_cliff_splits_one_section_into_two() -> None:
    """没有标题、话题突变时，靠语义断崖切成两本。"""
    long_a = "我们聊聊背单词该怎么安排吧，" + "甲" * 200
    long_b = "今天跑步之后膝盖有点疼，" + "乙" * 200
    text = (
        f"**[USER]**\n\n{long_a}\n\n---\n\n**[ASSISTANT]**\n\n好的，我们一组一组来。\n\n---\n\n"
        f"**[USER]**\n\n{long_b}\n\n---\n\n**[ASSISTANT]**\n\n嗯，先说清楚怎么疼的。\n"
    )
    embedder = FakeEmbedder(
        table={"背单词": [1.0, 0.0, 0.0], "膝盖": [-1.0, 0.0, 0.0]},
    )
    sessions = build_sessions(text, "mixed.md", cutter=SemanticCutter(embedder=embedder))

    assert len(sessions) == 2
    assert "背单词" in sessions[0].text
    assert "膝盖" in sessions[1].text


def test_semantic_cutter_not_used_when_headings_exist() -> None:
    """有明确标题时不需要语义切分，避免误切。"""
    text = FIXTURE.read_text(encoding="utf-8")
    stats_semantic: list[int] = []
    embedder = FakeEmbedder(default=[1.0, 0.0, 0.0])  # 永远相似
    sessions = build_sessions(text, "s.md", cutter=SemanticCutter(embedder=embedder))
    assert len(sessions) == 2
    stats_semantic.append(len(sessions))


# ---------------------------------------------------------------- 文件收集

def test_collect_single_file() -> None:
    files = collect_markdown_files(FIXTURE)
    assert files == [FIXTURE]


def test_collect_directory_recursive(tmp_path) -> None:
    nested = tmp_path / "sub"
    nested.mkdir()
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (nested / "b.md").write_text("y", encoding="utf-8")
    (nested / "c.txt").write_text("z", encoding="utf-8")
    (nested / "skip.pdf").write_text("w", encoding="utf-8")

    files = collect_markdown_files(tmp_path)
    assert [path.name for path in files] == ["a.md", "b.md", "c.txt"]


def test_collect_missing_path(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        collect_markdown_files(tmp_path / "nope")


def test_collect_rejects_unsupported_file(tmp_path) -> None:
    bad = tmp_path / "a.pdf"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        collect_markdown_files(bad)


# ---------------------------------------------------------------- dry-run

def test_dry_run_makes_no_llm_calls(settings, db) -> None:
    importer, fake = build(settings, db, [])

    report = importer.run(FIXTURE, dry_run=True)

    assert report.dry_run is True
    assert report.sessions_total == 2
    assert report.books_created == 0
    assert fake.calls == []
    assert db.count("books") == 0


def test_plan_sessions_counts() -> None:
    items, stats = plan_sessions([FIXTURE])

    assert len(items) == 2
    assert all(item.char_count > 0 for item in items)
    assert stats.sessions == 2
    assert stats.messages == 9


# ---------------------------------------------------------------- 单本导入

def test_import_one_session(settings, db) -> None:
    session = build_sessions(FIXTURE.read_text(encoding="utf-8"), "s.md")[0]
    importer, fake = build(settings, db, [digest_response()], delay=0.0)

    result = importer.import_session(session)

    assert result.book_id > 0
    assert result.chapters == len(importer.chunk_messages(session.messages))
    book = db.get_book(result.book_id)
    assert book["title"] == "单词该怎么记"
    assert book["status"] == "sealed"
    assert "间隔复习" in book["summary"]
    # 章节原文已落盘
    chapters = db.list_chapters(result.book_id)
    assert chapters and "背单词" in chapters[0]["raw_text"]
    # 该会话短于 CBR 阈值，只调用一次；且必须是 CHAT_MODEL，绝不碰 SLEEP_MODEL
    assert len(fake.calls) == 1
    assert fake.calls[0]["model"] == settings.chat_model


def test_import_never_uses_sleep_model(settings, db) -> None:
    """防烧钱铁律：摘要与 CBR 一律 CHAT_MODEL。"""
    session = make_long_session()
    importer, fake = build(settings, db, [digest_response(), cbr_response(worth=True, confidence=0.9)])

    importer.import_session(session)

    assert len(fake.calls) == 2
    assert all(call["model"] == settings.chat_model for call in fake.calls)
    assert settings.chat_model != settings.sleep_model


def test_import_writes_progress_in_same_transaction(settings, db) -> None:
    session = build_sessions(FIXTURE.read_text(encoding="utf-8"), "s.md")[0]
    importer, _ = build(settings, db, [digest_response(), cbr_response()])

    result = importer.import_session(session)

    assert db.is_imported(session.source_path, session.block_hash) is True
    row = db.get_import_row(session.source_path, session.block_hash)
    assert row["book_id"] == result.book_id
    assert row["char_count"] > 0


def test_import_chunks_long_session(settings, db) -> None:
    messages = [Message(role="user" if index % 2 == 0 else "assistant", content="内容" * 400) for index in range(6)]
    session = Session(source_path="big.md", index=1, messages=messages, char_count=sum(len(m) for m in messages))

    chapters = [{"index": index + 1, "title": f"章{index + 1}", "summary": "摘要"} for index in range(4)]
    importer, _ = build(settings, db, [digest_response(chapters=chapters), cbr_response()])

    result = importer.import_session(session)

    expected = len(Importer.chunk_messages(messages))
    assert result.chapters == expected
    assert expected > 1
    assert len(db.list_chapters(result.book_id)) == expected


def test_cbr_extracted_when_valuable(settings, db) -> None:
    session = make_long_session()
    importer, _ = build(settings, db, [digest_response(), cbr_response(worth=True, confidence=0.8)])

    result = importer.import_session(session)

    assert result.has_cbr is True
    cbr = db.get_book(result.book_id)["cbr"]
    assert cbr["cbr_domain"] == "学习效率"
    assert cbr["trigger_symptoms"]
    assert "提取次数" in cbr["core_axiom"]


def test_cbr_skipped_for_short_session(settings, db) -> None:
    session = Session(
        source_path="short.md",
        index=1,
        messages=[Message("user", "短对话" * 10)],
        char_count=50,
    )
    importer, fake = build(settings, db, [digest_response()])

    result = importer.import_session(session)

    assert result.has_cbr is False
    assert len(fake.calls) == 1, "短会话不应触发 CBR 调用"


def test_import_does_not_touch_l1(settings, db) -> None:
    """防漂移铁律：逐本导入期间绝不微调 L1。"""
    session = build_sessions(FIXTURE.read_text(encoding="utf-8"), "s.md")[0]
    importer, _ = build(settings, db, [digest_response(), cbr_response()])
    before = db.count("core_memory_versions")

    importer.import_session(session)

    assert db.count("core_memory_versions") == before


# ---------------------------------------------------------------- 批量 + 续传

def test_batch_import_creates_books(settings, db) -> None:
    script = [digest_response(), cbr_response(), digest_response(title="膝盖不适复盘"), cbr_response()]
    importer, _ = build(settings, db, script + [macro_response()])

    report = importer.run(FIXTURE, macro_memory=False)

    assert report.books_created == 2
    assert report.sessions_failed == 0
    assert db.count("books") == 2


def test_resume_skips_imported_blocks(settings, db) -> None:
    script = [digest_response(), cbr_response(), digest_response(title="膝盖不适复盘"), cbr_response()]
    importer, _ = build(settings, db, script + [macro_response()])
    first = importer.run(FIXTURE)
    assert first.books_created == 2

    # 第二次运行：脚本为空，一旦调用模型就会报错 → 证明没有重复消耗
    importer2, fake2 = build(settings, db, [])
    second = importer2.run(FIXTURE)

    assert second.books_created == 0
    assert second.sessions_already_done == 2
    assert fake2.calls == [], "续传不应再调用任何模型（含 L1 宏观扫描）"
    assert db.count("books") == 2


def test_failed_session_is_retried(settings, db) -> None:
    # 注意：block_hash 含 source_path，必须用真实文件路径构造
    session = build_sessions(FIXTURE.read_text(encoding="utf-8"), str(FIXTURE))[0]

    # 第一次：只跑 1 块，模型挂掉
    importer, _ = build(settings, db, [ValueError("模型挂了")])
    report = importer.run(FIXTURE, macro_memory=False, limit=1)
    assert report.sessions_failed == 1
    assert db.get_import_row(session.source_path, session.block_hash)["status"] == "failed"
    assert db.count("books") == 0

    # 第二次：应当重试失败块，并把另一块也导入
    importer2, _ = build(
        settings,
        db,
        [digest_response(), cbr_response(), digest_response(title="膝盖不适复盘"), cbr_response()],
    )
    second = importer2.run(FIXTURE, macro_memory=False)
    assert second.sessions_failed == 0
    assert second.books_created == 2
    assert db.count("books") == 2


def test_limit_caps_books(settings, db) -> None:
    importer, _ = build(settings, db, [digest_response(), cbr_response()])

    report = importer.run(FIXTURE, macro_memory=False, limit=1)

    assert report.books_created == 1
    assert db.count("books") == 1


def test_progress_callback_invoked(settings, db) -> None:
    calls: list[tuple[int, int]] = []
    importer, _ = build(settings, db, [digest_response(), cbr_response()])

    importer.run(
        FIXTURE,
        macro_memory=False,
        limit=1,
        progress=lambda done, total, item: calls.append((done, total)),
    )

    assert calls == [(1, 1)]


# ---------------------------------------------------------------- 零成本建网

def test_connect_links_uses_similarity(settings, db) -> None:
    first = db.create_book("背单词方法", summary="关于背单词的数量与复习节奏")
    second = db.create_book("记忆曲线", summary="间隔重复对长期留存的影响")
    third = db.create_book("膝盖康复", summary="跑后外侧酸胀的处理")

    embedder = FakeEmbedder(
        table={
            "背单词方法": [1.0, 0.0, 0.0],
            "记忆曲线": [0.98, 0.02, 0.0],
            "膝盖康复": [0.0, 1.0, 0.0],
        }
    )
    importer, _ = build(settings, db, [], embedder=embedder)

    created = importer.connect_imported_links([first, second, third])

    assert created >= 1
    link = db.get_link_between(first, second)
    assert link is not None
    assert link["created_by"] == "import"
    assert link["weight"] >= MIN_LINK_SIMILARITY
    # 不相关的书不应被连起来
    assert db.get_link_between(first, third) is None


def test_connect_links_respects_top_n(settings, db) -> None:
    base = db.create_book("中心书", summary="中心主题")
    others = [db.create_book(f"邻居{i}", summary=f"相似内容{i}") for i in range(6)]
    table = {"中心书": [1.0, 0.0], **{f"邻居{i}": [0.9, 0.1] for i in range(6)}}
    importer, _ = build(settings, db, [], embedder=FakeEmbedder(table=table))

    importer.connect_imported_links([base] + others)

    neighbors = [edge for edge in db.list_links(base) ]
    assert len(neighbors) <= 3


def test_connect_links_skips_without_embedder(settings, db) -> None:
    first = db.create_book("A", summary="aaaa")
    second = db.create_book("B", summary="bbbb")
    fake = FakeOpenAI([])
    llm = LLMClient(settings=settings, client=fake)
    importer = Importer(db=db, llm=llm, settings=settings, vector_store=None, embedder=None, delay=0)

    assert importer.connect_imported_links([first, second]) == 0


def test_connect_links_does_not_duplicate(settings, db) -> None:
    first = db.create_book("甲书", summary="同一个主题")
    second = db.create_book("乙书", summary="同一个主题")
    embedder = FakeEmbedder(default=[1.0, 0.0])
    importer, _ = build(settings, db, [], embedder=embedder)

    importer.connect_imported_links([first, second])
    created_again = importer.connect_imported_links([first, second])

    assert created_again == 0
    assert len(db.list_links(first)) == 1


# ---------------------------------------------------------------- 宏观人格

def test_macro_memory_creates_version(settings, db) -> None:
    ensure_core_memory(db)
    book = db.create_book("导入的书", summary="用户长期关注东方哲学")
    db.seal_book(book)
    db.mark_imported("x.md", "hash1", book_id=book, char_count=100)

    importer, fake = build(settings, db, [macro_response(facts={"兴趣": "东方哲学"}, strategies=["先问再建议"])])

    version, changed, scanned, warnings = importer.init_macro_memory()

    assert changed is True
    assert scanned == 1
    assert version is not None
    memory = db.current_core_memory()
    assert memory["user_profile_card"]["facts"]["兴趣"] == "东方哲学"
    assert "先问再建议" in memory["evolving_strategies"]
    # 用的是 SLEEP_MODEL（宏观扫描是唯一一次）
    assert fake.calls[0]["model"] == settings.sleep_model


def test_macro_memory_keeps_persona(settings, db) -> None:
    ensure_core_memory(db)
    book = db.create_book("书", summary="摘要")
    db.seal_book(book)
    db.mark_imported("x.md", "h", book_id=book, char_count=10)
    importer, _ = build(settings, db, [macro_response()])

    importer.init_macro_memory()

    assert db.current_core_memory()["immutable_persona"] == IMMUTABLE_PERSONA


def test_macro_memory_no_books(settings, db) -> None:
    importer, fake = build(settings, db, [])
    version, changed, scanned, warnings = importer.init_macro_memory()

    assert version is None
    assert changed is False
    assert scanned == 0
    assert fake.calls == []


def test_macro_memory_failure_is_soft(settings, db) -> None:
    book = db.create_book("书", summary="摘要")
    db.seal_book(book)
    db.mark_imported("x.md", "h", book_id=book, char_count=10)
    importer, _ = build(settings, db, [ValueError("sleep 挂了")])

    version, changed, scanned, warnings = importer.init_macro_memory()

    assert changed is False
    assert scanned == 1
    assert warnings


# ---------------------------------------------------------------- 统计

def test_import_stats(settings, db) -> None:
    db.mark_imported("a.md", "h1", book_id=None, char_count=100)
    db.mark_imported("b.md", "h2", status="failed", char_count=50, message="boom")

    stats = db.import_stats()

    assert stats["done"] == 1
    assert stats["failed"] == 1
    assert stats["files"] == 2
    assert stats["chars"] == 150