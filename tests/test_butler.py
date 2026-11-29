"""Phase 2 管家对话层测试（mock LLM，不联网）。

覆盖：L1 初始化与组装、动态召回与预算、OpenAI 工具调用、逐轮落盘与引用追踪、
动态成书/分章/超时封存、LITE 失败降级、手动封存、版本回滚。
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import FakeOpenAI, make_response, make_tool_call  # noqa: E402

from src import db as db_module  # noqa: E402
from src.butler import (  # noqa: E402
    IMMUTABLE_PERSONA,
    Butler,
    _parse_chapter_range,
    _one_line,
)
from src.llm_client import LLMClient, LLMError  # noqa: E402


# ---------------------------------------------------------------- 夹具

def topic(relation: str, reason: str = "测试") -> object:
    """话题判定的假响应（LITE_MODEL 走 chat_json）。"""
    return make_response(json.dumps({"relation": relation, "reason": reason}, ensure_ascii=False))


def reply(text: str) -> object:
    return make_response(text)


def build(settings, db, script, vector_store=None) -> tuple[Butler, FakeOpenAI]:
    fake = FakeOpenAI(script)
    llm = LLMClient(settings=settings, client=fake)
    butler = Butler(db=db, llm=llm, settings=settings, vector_store=vector_store)
    return butler, fake


def seed_old_book(db: db_module.LibraryDB, title: str = "旧书", text: str = "焦虑到失眠") -> int:
    """造一本**已封存**的历史书（open 状态的会被 butler 当作当前书恢复）。"""
    book_id = db.create_book(title, topic="心理")
    db.add_chapter(book_id, 1, text[:20], text, title="第一章")
    db.seal_book(book_id, summary=text[:20])
    return book_id


# ---------------------------------------------------------------- L1

def test_ensure_l1_writes_first_version(settings, db) -> None:
    butler, _ = build(settings, db, [])
    memory = butler.ensure_l1()

    assert memory["version_id"] == 1
    assert db.count("core_memory_versions") == 1
    persona = memory["immutable_persona"]
    # 四条底层人格必须都在
    assert "第二视角" in persona
    assert "第一优先级" in persona or "答好当前问题" in persona
    assert "成长洞察" in persona
    assert "情绪同化" in persona or "负面情绪" in persona


def test_ensure_l1_is_idempotent(settings, db) -> None:
    butler, _ = build(settings, db, [])
    first = butler.ensure_l1()
    second = butler.ensure_l1()
    assert first["version_id"] == second["version_id"]
    assert db.count("core_memory_versions") == 1


def test_l1_message_has_three_zones(settings, db) -> None:
    butler, _ = build(settings, db, [])
    message = butler.l1_system_message()

    assert message["role"] == "system"
    content = message["content"]
    assert "不可违背的底层人格" in content
    assert "用户档案卡" in content
    assert "动态默契策略" in content
    # 顺序：基因 → 档案卡 → 策略
    assert content.index("不可违背的底层人格") < content.index("用户档案卡")
    assert content.index("用户档案卡") < content.index("动态默契策略")
    assert "open_book" in content and "search_library" in content


def test_persona_is_not_mutated_by_conversation(settings, db) -> None:
    butler, _ = build(settings, db, [reply("好")])
    butler.respond("你好")
    memory = butler.ensure_l1()
    assert memory["immutable_persona"] == IMMUTABLE_PERSONA
    assert db.count("core_memory_versions") == 1


# ---------------------------------------------------------------- 首轮建书

def test_first_turn_creates_book_and_chapter(settings, db) -> None:
    butler, _ = build(settings, db, [reply("我在听。")])
    result = butler.respond("最近总是睡不着")

    assert result.action == "new_book"
    assert db.count("books") == 1
    assert db.count("chapters") == 1
    assert result.book_id == db.list_books()[0]["id"]
    assert result.book_title
    assert result.reply == "我在听。"
    assert result.chapter_seq == 1


def test_first_turn_persists_messages(settings, db) -> None:
    butler, _ = build(settings, db, [reply("说说看。")])
    result = butler.respond("最近总是睡不着")

    rows = db.list_messages(result.book_id)
    roles = [row["role"] for row in rows]
    assert roles == ["user", "assistant", "system"]  # 最后一条是切分元数据
    assert rows[0]["content"] == "最近总是睡不着"
    assert rows[1]["content"] == "说说看。"
    assert rows[2]["tool_name"] == "topic_router"
    meta = json.loads(rows[2]["content"])
    assert meta["action"] == "new_book"
    # 元数据行不进入历史上下文
    assert [message["role"] for message in butler._history(result.book_id)] == [
        "user",
        "assistant",
    ]


def test_empty_input_rejected(settings, db) -> None:
    butler, _ = build(settings, db, [])
    with pytest.raises(ValueError):
        butler.respond("   ")


# ---------------------------------------------------------------- 分章 / 分书

def test_same_topic_continues_same_chapter(settings, db) -> None:
    butler, _ = build(
        settings,
        db,
        [reply("第一轮"), topic("same_topic"), reply("第二轮")],
    )
    first = butler.respond("我想聊聊睡眠")
    second = butler.respond("具体是入睡困难")

    assert second.action == "same_topic"
    assert second.book_id == first.book_id
    assert second.chapter_id == first.chapter_id
    assert db.count("chapters") == 1


def test_new_chapter_opens_second_chapter(settings, db) -> None:
    butler, _ = build(
        settings,
        db,
        [reply("第一轮"), topic("new_chapter", "联想到白天焦虑"), reply("第二轮")],
    )
    first = butler.respond("我想聊聊睡眠")
    second = butler.respond("其实白天也一直很紧张")

    assert second.action == "new_chapter"
    assert second.book_id == first.book_id
    assert second.chapter_id != first.chapter_id
    assert db.count("books") == 1
    assert db.count("chapters") == 2
    assert second.chapter_seq == 2


def test_new_book_seals_previous(settings, db) -> None:
    butler, _ = build(
        settings,
        db,
        [reply("第一轮"), topic("new_book", "完全换话题"), reply("第二轮")],
    )
    first = butler.respond("我想聊聊睡眠")
    second = butler.respond("帮我看看工作汇报怎么写")

    assert second.action == "new_book"
    assert second.book_id != first.book_id
    assert second.sealed_book_id == first.book_id
    assert db.count("books") == 2
    old = db.get_book(first.book_id)
    assert old["status"] == "sealed"
    assert old["sealed_at"]


def test_relation_alias_is_accepted(settings, db) -> None:
    """旧命名 associative / unrelated 仍应被识别。"""
    butler, _ = build(
        settings,
        db,
        [reply("第一轮"), topic("associative"), reply("第二轮")],
    )
    first = butler.respond("我想聊聊睡眠")
    second = butler.respond("白天也很紧张")
    assert second.book_id == first.book_id
    assert db.count("chapters") == 2


def test_timeout_forces_new_book_without_topic_call(settings, db) -> None:
    butler, fake = build(settings, db, [reply("第一轮"), reply("第二轮")])
    first = butler.respond("我想聊聊睡眠")

    # 把最后一次活动时间推到很久以前
    butler._last_activity = lambda book_id: db_module.utc_now() - timedelta(hours=5)  # type: ignore[assignment]

    second = butler.respond("我又回来了")

    assert second.action == "timeout_new_book"
    assert second.sealed_book_id == first.book_id
    assert db.count("books") == 2
    assert db.get_book(first.book_id)["status"] == "sealed"
    # 超时分支不应再调用 LITE 判定：两次请求都是 chat 补全
    assert len(fake.calls) == 2


def test_lite_failure_degrades_to_same_topic(settings, db) -> None:
    butler, _ = build(
        settings,
        db,
        [reply("第一轮"), RuntimeError("lite 挂了"), reply("第二轮")],
    )
    first = butler.respond("我想聊聊睡眠")
    second = butler.respond("继续说说")

    assert second.action == "same_topic"
    assert second.degraded is True
    assert second.book_id == first.book_id
    assert db.count("chapters") == 1
    assert "判定失败" in second.reason


# ---------------------------------------------------------------- 工具调用

def test_open_book_tool_is_invoked_and_persisted(settings, db) -> None:
    old_book = seed_old_book(db, "旧书", "去年我焦虑到失眠，后来靠拆解任务缓解。")
    script = [
        make_response(tool_calls=[make_tool_call("call_1", "open_book", json.dumps({"book_id": old_book}))]),
        reply("我记得你提过那次失眠。"),
    ]
    butler, _ = build(settings, db, script)

    result = butler.respond("我又焦虑了")

    assert len(result.tools) == 1
    assert result.tools[0].name == "open_book"
    assert "去年我焦虑到失眠" in result.tools[0].result

    rows = db.list_messages(result.book_id)
    tool_rows = [row for row in rows if row["role"] == "tool"]
    assert len(tool_rows) == 1
    assert tool_rows[0]["tool_name"] == "open_book"
    assert old_book in tool_rows[0]["referenced_book_ids"]

    assistant = [row for row in rows if row["role"] == "assistant"][0]
    assert old_book in assistant["referenced_book_ids"]


def test_open_book_tool_handles_missing_book(settings, db) -> None:
    script = [
        make_response(tool_calls=[make_tool_call("call_1", "open_book", '{"book_id": 999}')]),
        reply("我记错了编号。"),
    ]
    butler, _ = build(settings, db, script)
    result = butler.respond("翻一下第九本")
    assert "没有 id=999" in result.tools[0].result


def test_search_library_tool(settings, db) -> None:
    old_book = seed_old_book(db, "焦虑复盘", "考试焦虑时用呼吸练习平复。")
    script = [
        make_response(
            tool_calls=[make_tool_call("call_1", "search_library", '{"query": "焦虑"}')]
        ),
        reply("找到了。"),
    ]
    butler, _ = build(settings, db, script)
    result = butler.respond("我之前是不是记过什么")

    assert result.tools[0].name == "search_library"
    assert f"[id={old_book}]" in result.tools[0].result


def test_unknown_tool_returns_hint(settings, db) -> None:
    script = [
        make_response(tool_calls=[make_tool_call("call_1", "delete_everything", "{}")]),
        reply("没法这么做。"),
    ]
    butler, _ = build(settings, db, script)
    result = butler.respond("删库")
    assert "未知工具" in result.tools[0].result


def test_tool_loop_falls_back_to_plain_chat(settings, db) -> None:
    """工具循环失控时应退化为普通补全，而不是让这一轮失败。"""
    loop = lambda: make_response(  # noqa: E731
        tool_calls=[make_tool_call("call_1", "open_book", '{"book_id": 1}')]
    )
    # chat_with_tools 默认 max_rounds=6：6 次工具请求全部打回，第 7 次是退化后的普通补全
    script = [loop() for _ in range(6)] + [reply("我先把书放下，直接回答你。")]
    butler, fake = build(settings, db, script)

    result = butler.respond("一直翻书")

    assert result.reply == "我先把书放下，直接回答你。"
    assert len(result.tools) == 6
    assert len(fake.calls) == 7


# ---------------------------------------------------------------- 召回与引用

def test_recall_records_refs_and_creates_links(settings, db) -> None:
    old_book = seed_old_book(db, "失眠记录", "去年焦虑到失眠，靠拆解任务缓解。")
    butler, _ = build(settings, db, [reply("我记得那次。")])

    result = butler.respond("我最近焦虑又失眠了")

    recalled_ids = {hit.book_id for hit in result.recalled}
    assert old_book in recalled_ids

    rows = db.list_messages(result.book_id)
    assistant = [row for row in rows if row["role"] == "assistant"][0]
    assert old_book in assistant["referenced_book_ids"]

    links = db.list_links(result.book_id)
    assert len(links) == 1
    assert links[0]["created_by"] == "model"
    assert {links[0]["src_book_id"], links[0]["dst_book_id"]} == {result.book_id, old_book}


def test_recall_reuses_existing_edge(settings, db) -> None:
    """已有边应被复用（刷新触达时间+微量加权），而不是重复建边。"""
    old_book = seed_old_book(db, "旧书", "焦虑到失眠")
    butler, _ = build(settings, db, [reply("一"), topic("same_topic"), reply("二")])

    first = butler.respond("焦虑")
    # 清掉首轮自动建的边，改成用户显式确认的边
    db.conn.execute("DELETE FROM links")
    db.conn.commit()
    db.upsert_link(first.book_id, old_book, weight=0.5, created_by="user")

    butler.respond("还是很焦虑")

    links = db.list_links(first.book_id)
    assert len(links) == 1, "不应重复建边"
    assert links[0]["created_by"] == "user"
    assert links[0]["weight"] > 0.5, "被触达后应加权"


def test_recall_excludes_current_book(settings, db) -> None:
    butler, _ = build(settings, db, [reply("一"), topic("same_topic"), reply("二")])
    first = butler.respond("我想聊聊睡眠")
    second = butler.respond("还是睡眠的事")

    assert all(hit.book_id != second.book_id for hit in second.recalled)
    assert first.book_id == second.book_id


def test_recall_respects_token_budget(settings, db) -> None:
    for index in range(12):
        book_id = db.create_book(f"旧书{index}")
        db.add_chapter(book_id, 1, "焦虑" * 50, "焦虑" * 200, title="长章")
        db.seal_book(book_id)
    tight = replace(settings, recall_token_budget=250, default_top_k=12)
    butler, _ = build(tight, db, [reply("好")])

    _, kept = butler.recall("焦虑")
    assert kept, "至少应保留一条"
    assert butler.recall_token_estimate(kept) <= 250
    assert len(kept) < 12, "应当被预算裁掉一部分"


def test_recall_empty_library_text(settings, db) -> None:
    butler, _ = build(settings, db, [])
    text, hits = butler.recall("任意")
    assert hits == []
    assert "没有检索到相关" in text


# ---------------------------------------------------------------- 封存

def test_close_current_book_aggregates_raw_text(settings, db) -> None:
    butler, _ = build(settings, db, [reply("我在听。")])
    result = butler.respond("最近总是睡不着")

    closed = butler.close_current_book()
    assert closed is not None
    assert closed.book_id == result.book_id
    assert closed.chapter_count == 1
    assert closed.char_count > 0
    assert closed.summary

    chapter = db.list_chapters(result.book_id)[0]
    assert "我：最近总是睡不着" in chapter["raw_text"]
    assert "管家：我在听。" in chapter["raw_text"]
    assert chapter["title"]
    assert chapter["summary"]

    book = db.get_book(result.book_id)
    assert book["status"] == "sealed"


def test_close_book_updates_fts(settings, db) -> None:
    butler, _ = build(settings, db, [reply("试试渐进式肌肉放松。")])
    butler.respond("怎么放松")
    butler.close_current_book()

    hits = db.search_bm25("渐进式肌肉放松", limit=5)
    assert hits, "封存后原文应可被 BM25 检索到"


def test_close_without_open_book(settings, db) -> None:
    butler, _ = build(settings, db, [])
    assert butler.close_current_book() is None


def test_vector_store_receives_chapter_on_close(settings, db) -> None:
    class FakeStore:
        def __init__(self) -> None:
            self.upserts: list[list[int]] = []
            self.is_ready = True

        def search(self, query: str, top_k: int = 10):  # noqa: ANN001, ANN201
            return []

        def upsert_chapters(self, items, metadatas=None) -> int:  # noqa: ANN001
            self.upserts.append([chapter_id for chapter_id, _ in items])
            return len(items)

    store = FakeStore()
    butler, _ = build(settings, db, [reply("好")], vector_store=store)
    result = butler.respond("聊聊睡眠")
    butler.close_current_book()

    assert store.upserts
    assert result.chapter_id in store.upserts[0]


# ---------------------------------------------------------------- 记忆视图与回滚

def test_memory_view(settings, db) -> None:
    butler, _ = build(settings, db, [])
    view = butler.memory_view()
    assert view["version_id"] == 1
    assert view["total_versions"] == 1
    assert view["strategy_limit"] == settings.strategy_max_chars
    assert view["evolving_strategies"] == ""


def test_rollback_memory(settings, db) -> None:
    butler, _ = build(settings, db, [])
    base = butler.ensure_l1()["version_id"]
    db.snapshot_core_memory(IMMUTABLE_PERSONA, {"facts": {"name": "小林"}}, "策略A", "微调")

    new_version = butler.rollback_memory(base)

    view = butler.memory_view()
    assert view["version_id"] == new_version
    assert view["total_versions"] == 3
    assert view["user_profile_card"] == {"facts": {}, "goals": [], "taboos": []}


def test_shelf_lists_chapters(settings, db) -> None:
    butler, _ = build(settings, db, [reply("好")])
    butler.respond("聊聊睡眠")
    shelf = butler.shelf()
    assert len(shelf) == 1
    assert shelf[0]["chapter_count"] == 1


# ---------------------------------------------------------------- 失败回滚

def test_llm_failure_rolls_back_user_message(settings, db) -> None:
    butler, _ = build(settings, db, [RuntimeError("模型炸了")])
    with pytest.raises(LLMError):
        butler.respond("这条不该留下")

    rows = db.list_messages(butler.current_book_id) if butler.current_book_id else []
    assert all("这条不该留下" not in row["content"] for row in rows)


# ---------------------------------------------------------------- 小工具

def test_one_line_truncates() -> None:
    assert _one_line("a\nb", 10) == "a b"
    assert _one_line("字" * 30, 10).endswith("…")
    assert len(_one_line("字" * 30, 10)) == 10


def test_parse_chapter_range() -> None:
    chapters = [{"seq": 1}, {"seq": 2}, {"seq": 3}, {"seq": 4}]
    assert [c["seq"] for c in _parse_chapter_range(None, chapters)] == [1, 2, 3, 4]
    assert [c["seq"] for c in _parse_chapter_range("all", chapters)] == [1, 2, 3, 4]
    assert [c["seq"] for c in _parse_chapter_range("2", chapters)] == [2]
    assert [c["seq"] for c in _parse_chapter_range("2-3", chapters)] == [2, 3]
    assert [c["seq"] for c in _parse_chapter_range("3-2", chapters)] == [2, 3]
    assert [c["seq"] for c in _parse_chapter_range("1,4", chapters)] == [1, 4]
    assert [c["seq"] for c in _parse_chapter_range("乱写", chapters)] == [1, 2, 3, 4]
    assert _parse_chapter_range("1", []) == []


# ---------------------------------------------------------------- Phase 3 接入

def _sleep_script() -> list:
    """复盘流水线需要的三条假响应：digest / cbr / memory。"""
    digest = json.dumps(
        {
            "book_title": "睡眠调整",
            "book_summary": "用户尝试睡前把担忧写下来。",
            "chapters": [{"seq": 1, "title": "入睡困难", "summary": "躺下就胡思乱想。"}],
        },
        ensure_ascii=False,
    )
    cbr = json.dumps(
        {
            "is_worth_recording": False,
            "cbr_domain": "",
            "trigger_symptoms": [],
            "core_axiom": "",
            "confidence": 0.0,
        },
        ensure_ascii=False,
    )
    memory = json.dumps(
        {
            "fact_updates": {},
            "goal_additions": [],
            "taboo_additions": [],
            "strategy_additions": [],
            "strategy_removals": [],
        },
        ensure_ascii=False,
    )
    return [make_response(digest), make_response(cbr), make_response(memory)]


def test_auto_review_disabled_by_default(settings, db) -> None:
    butler, _ = build(settings, db, [reply("好")])
    assert butler.auto_review is False

    butler.respond("聊聊睡眠")
    closed = butler.close_current_book()

    assert closed is not None
    assert butler.pending_reviews == []


def test_auto_review_queues_sealed_book(settings, db) -> None:
    fake = FakeOpenAI([reply("好")])
    llm = LLMClient(settings=settings, client=fake)
    butler = Butler(db=db, llm=llm, settings=settings, auto_review=True)

    result = butler.respond("聊聊睡眠")
    butler.close_current_book()

    assert butler.pending_reviews == [result.book_id]


def test_new_book_seal_enqueues_review(settings, db) -> None:
    fake = FakeOpenAI(
        [reply("一"), topic("new_book"), reply("二")]
    )
    llm = LLMClient(settings=settings, client=fake)
    butler = Butler(db=db, llm=llm, settings=settings, auto_review=True)

    first = butler.respond("聊聊睡眠")
    second = butler.respond("换个话题：工作汇报")

    assert first.book_id in butler.pending_reviews
    assert second.book_id not in butler.pending_reviews


def test_run_pending_reviews_executes_and_clears(settings, db) -> None:
    script = [reply("好")] + _sleep_script()
    fake = FakeOpenAI(script)
    llm = LLMClient(settings=settings, client=fake)
    butler = Butler(db=db, llm=llm, settings=settings, auto_review=True)

    result = butler.respond("聊聊睡眠")
    butler.close_current_book()

    reports = butler.run_pending_reviews()

    assert len(reports) == 1
    assert reports[0].book_id == result.book_id
    assert reports[0].memory_changed is False
    assert butler.pending_reviews == []
    assert db.get_book(result.book_id)["reviewed_at"]


def test_run_pending_reviews_reports_failure(settings, db) -> None:
    """复盘失败要返回失败对象，且书保持未复盘以便重试。"""
    script = [reply("好"), RuntimeError("sleep 模型挂了")]
    fake = FakeOpenAI(script)
    llm = LLMClient(settings=settings, client=fake)
    butler = Butler(db=db, llm=llm, settings=settings, auto_review=True)

    result = butler.respond("聊聊睡眠")
    butler.close_current_book()
    reports = butler.run_pending_reviews()

    assert len(reports) == 1
    assert getattr(reports[0], "failed", False) is True
    assert db.get_book(result.book_id)["reviewed_at"] is None


def test_sleep_backlog_only_unreviewed(settings, db) -> None:
    script = [reply("一"), reply("二")] + _sleep_script() + _sleep_script()
    fake = FakeOpenAI(script)
    llm = LLMClient(settings=settings, client=fake)
    butler = Butler(db=db, llm=llm, settings=settings, auto_review=False)

    butler.respond("聊聊睡眠")
    first = butler.close_current_book()
    butler.respond("换个话题")
    second = butler.close_current_book()

    reports = butler.sleep_backlog()

    assert {report.book_id for report in reports} == {first.book_id, second.book_id}
    assert butler.sleep_backlog() == []  # 都已复盘


# ---------------------------------------------------------------- Phase 4 CBR 提醒

def seed_cbr_book(
    db: db_module.LibraryDB,
    title: str = "汇报翻车复盘",
    text: str = "那天汇报被领导当众问住，我整个人都僵住了。",
    symptoms: list | None = None,
    axiom: str = "把注意力从「表现好」转移到「说清楚」，并提前准备问答清单。",
    domain: str = "工作推进",
) -> int:
    book_id = db.create_book(title, topic="工作")
    db.add_chapter(book_id, 1, text[:20], text, title="汇报现场")
    db.update_book(
        book_id,
        cbr_json=json.dumps(
            {
                "cbr_domain": domain,
                "trigger_symptoms": symptoms
                if symptoms is not None
                else ["汇报前手心出汗", "怕被问住"],
                "core_axiom": axiom,
                "confidence": 0.85,
            },
            ensure_ascii=False,
        ),
    )
    db.seal_book(book_id, summary=text[:20])
    return book_id


def test_cbr_alert_in_recall(settings, db) -> None:
    book_id = seed_cbr_book(db)
    butler, _ = build(settings, db, [])

    text, hits = butler.recall("汇报被问住")

    assert any(hit.book_id == book_id for hit in hits)
    assert "判例命中" in text
    assert "汇报前手心出汗" in text
    assert "提前准备问答清单" in text
    assert "不要照本宣科" in text or "不要照本宣科背诵公理" in text


def test_cbr_alert_absent_without_cbr(settings, db) -> None:
    seed_old_book(db, "普通书", "那天汇报被问住了")
    butler, _ = build(settings, db, [])

    text, _ = butler.recall("汇报被问住")

    assert "判例命中" not in text


def test_cbr_alert_requires_symptoms_and_axiom(settings, db) -> None:
    no_symptoms = seed_cbr_book(db, "缺症状", "汇报被问住的那次", symptoms=[])
    butler, _ = build(settings, db, [])

    text, _ = butler.recall("汇报被问住")
    assert "判例命中" not in text
    assert no_symptoms > 0


def test_cbr_alert_requires_axiom(settings, db) -> None:
    seed_cbr_book(db, "缺公理", "汇报被问住的那次", axiom="")
    butler, _ = build(settings, db, [])

    text, _ = butler.recall("汇报被问住")
    assert "判例命中" not in text


def test_cbr_alert_dedupes_by_book(settings, db) -> None:
    book_id = seed_cbr_book(db)
    db.add_chapter(book_id, 2, "第二次汇报", "又一次汇报被问住了", title="第二次")
    butler, _ = build(settings, db, [])

    _text, hits = butler.recall("汇报被问住")
    assert len(hits) >= 2, "两个章节都应命中"

    block = butler.cbr_alerts(hits)
    assert block.count("汇报翻车复盘") == 1, "同一本书只应出现一次判例条目"


def test_cbr_alert_injected_into_system_prompt(settings, db) -> None:
    seed_cbr_book(db)
    butler, fake = build(settings, db, [reply("我记得那次。")])

    butler.respond("又要汇报了，我怕被问住")

    system_messages = [
        message["content"]
        for message in fake.calls[0]["messages"]
        if message["role"] == "system"
    ]
    joined = "\n".join(system_messages)
    assert "判例命中" in joined
    assert "提前准备问答清单" in joined


def test_cbr_alerts_empty_when_no_hits(settings, db) -> None:
    butler, _ = build(settings, db, [])
    assert butler.cbr_alerts([]) == ""