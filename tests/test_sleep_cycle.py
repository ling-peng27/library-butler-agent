"""Phase 3 睡眠复盘测试（mock SLEEP_MODEL，不联网）。

覆盖：双层摘要 + 索引同步、CBR 提炼与阈值、边权增减与断链（含 user 容错）、
800 字硬上限与版本快照、/rollback 线性回滚、幂等与失败重试。
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import FakeOpenAI, make_response  # noqa: E402

from src import db as db_module  # noqa: E402
from src.llm_client import LLMClient, LLMError  # noqa: E402
from src.sleep_cycle import (  # noqa: E402
    CBR_MIN_CONFIDENCE,
    ReviewFailure,
    SleepCycle,
    SleepError,
    merge_strategies,
    run_sleep_cycle,
)


# ---------------------------------------------------------------- 构造假响应

def digest_response(
    book_title: str = "睡眠调整",
    book_summary: str = "用户长期入睡困难，本次尝试把脑子里的担忧写下来，反馈有效。",
    chapters: list | None = None,
) -> object:
    payload = {
        "book_title": book_title,
        "book_summary": book_summary,
        "chapters": chapters
        if chapters is not None
        else [
            {"seq": 1, "title": "入睡困难", "summary": "用户描述一躺下脑子就停不下来。"},
            {"seq": 2, "title": "写下来", "summary": "尝试睡前把担忧写到纸上，反馈焦虑下降。"},
        ],
    }
    return make_response(json.dumps(payload, ensure_ascii=False))


def cbr_response(
    worth: bool = True,
    domain: str = "健康作息",
    symptoms: list | None = None,
    axiom: str = "睡前把担忧外化到纸上，比强迫自己入睡更有效。",
    confidence: float = 0.8,
) -> object:
    payload = {
        "is_worth_recording": worth,
        "cbr_domain": domain,
        "trigger_symptoms": symptoms or ["躺下就胡思乱想", "越努力睡越清醒"],
        "core_axiom": axiom,
        "confidence": confidence,
    }
    return make_response(json.dumps(payload, ensure_ascii=False))


def link_response(judgements: list) -> object:
    return make_response(json.dumps({"judgements": judgements}, ensure_ascii=False))


def memory_response(
    facts: dict | None = None,
    goals: list | None = None,
    taboos: list | None = None,
    additions: list | None = None,
    removals: list | None = None,
) -> object:
    payload = {
        "fact_updates": facts or {},
        "goal_additions": goals or [],
        "taboo_additions": taboos or [],
        "strategy_additions": additions or [],
        "strategy_removals": removals or [],
    }
    return make_response(json.dumps(payload, ensure_ascii=False))


def build(settings, db, script, vector_store=None) -> tuple[SleepCycle, FakeOpenAI]:
    fake = FakeOpenAI(script)
    llm = LLMClient(settings=settings, client=fake)
    return SleepCycle(db=db, llm=llm, settings=settings, vector_store=vector_store), fake


def make_book(db: db_module.LibraryDB, chapters: int = 2) -> int:
    """造一本已封存、带两章对话的书。"""
    book_id = db.create_book("失眠困扰", topic="健康")
    for seq in range(1, chapters + 1):
        chapter_id = db.add_chapter(book_id, seq, f"第{seq}章摘要", f"第{seq}章原文", title=f"第{seq}章")
        db.add_message(book_id, "user", f"第{seq}轮：我睡不着", chapter_id=chapter_id)
        db.add_message(book_id, "assistant", f"第{seq}轮：要不要写下来", chapter_id=chapter_id)
    db.seal_book(book_id, summary="占位摘要")
    return book_id


def seed_l1(db: db_module.LibraryDB) -> dict:
    """模拟 CLI 启动时的 L1 初始化（butler.ensure_l1）。"""
    from src.persona import ensure_core_memory

    return ensure_core_memory(db)


def link_book(db: db_module.LibraryDB, book_id: int, ref_id: int, weight: float = 0.5,
              created_by: str = "model") -> None:
    db.upsert_link(book_id, ref_id, weight=weight, created_by=created_by)


def reference(db: db_module.LibraryDB, book_id: int, ref_id: int) -> None:
    """在本书里留下"引用过某本历史书"的痕迹。"""
    db.add_message(book_id, "assistant", "参考了旧书", referenced_book_ids=[ref_id])


# ---------------------------------------------------------------- ① 双层摘要

def test_digest_updates_chapters_and_book(settings, db) -> None:
    book_id = make_book(db)
    cycle, fake = build(settings, db, [digest_response()])

    report = cycle.run(book_id)

    assert report.chapter_updates == 2
    chapters = db.list_chapters(book_id)
    assert chapters[0]["title"] == "入睡困难"
    assert "一躺下脑子就停不下来" in chapters[0]["summary"]
    assert db.get_book(book_id)["summary"].startswith("用户长期入睡困难")
    # digest + cbr + memory 三次调用，且都走 SLEEP_MODEL
    assert len(fake.calls) == 3
    assert all(call["model"] == settings.sleep_model for call in fake.calls)


def test_digest_syncs_fts(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(settings, db, [digest_response(), cbr_response(worth=False)])

    cycle.run(book_id)

    hits = db.search_bm25("一躺下脑子就停不下来", limit=5)
    assert hits, "复盘后章节摘要应可被 BM25 检索"
    assert hits[0]["book_id"] == book_id

    book_hits = db.search_books_bm25("睡眠调整", limit=5)
    assert book_hits and book_hits[0]["book_id"] == book_id


def test_digest_syncs_vectors(settings, db) -> None:
    class FakeStore:
        def __init__(self) -> None:
            self.items: list[tuple[int, str]] = []

        def upsert_chapters(self, items, metadatas=None) -> int:  # noqa: ANN001
            self.items.extend([(int(cid), text) for cid, text in items])
            return len(self.items)

    store = FakeStore()
    book_id = make_book(db)
    cycle, _ = build(settings, db, [digest_response(), cbr_response(worth=False)], vector_store=store)

    cycle.run(book_id)

    chapter_ids = {int(chapter["id"]) for chapter in db.list_chapters(book_id)}
    assert {cid for cid, _ in store.items} == chapter_ids
    assert any("入睡困难" in text for _, text in store.items)


def test_digest_ignores_unknown_seq(settings, db) -> None:
    book_id = make_book(db, chapters=1)
    chapters = [{"seq": 99, "title": "不存在", "summary": "不应写入"}]
    cycle, _ = build(settings, db, [digest_response(chapters=chapters), cbr_response(worth=False)])

    report = cycle.run(book_id)
    assert report.chapter_updates == 0
    assert db.list_chapters(book_id)[0]["title"] == "第1章"


# ---------------------------------------------------------------- ② CBR

def test_cbr_written_when_confident(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(settings, db, [digest_response(), cbr_response()])

    report = cycle.run(book_id)

    assert report.cbr is not None
    book = db.get_book(book_id)
    assert book["cbr"]["cbr_domain"] == "健康作息"
    assert book["cbr"]["confidence"] == pytest.approx(0.8)
    assert "躺下就胡思乱想" in book["cbr"]["trigger_symptoms"]
    assert "外化" in book["cbr"]["core_axiom"]


def test_cbr_skipped_when_not_worth(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(settings, db, [digest_response(), cbr_response(worth=False)])

    report = cycle.run(book_id)

    assert report.cbr is None
    assert "不含可复用" in report.cbr_skipped_reason
    assert db.get_book(book_id)["cbr"] is None


def test_cbr_skipped_when_low_confidence(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(
        settings, db, [digest_response(), cbr_response(confidence=CBR_MIN_CONFIDENCE - 0.1)]
    )

    report = cycle.run(book_id)

    assert report.cbr is None
    assert "置信度不足" in report.cbr_skipped_reason
    assert db.get_book(book_id)["cbr"] is None


def test_cbr_skipped_when_axiom_empty(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(settings, db, [digest_response(), cbr_response(axiom="")])

    report = cycle.run(book_id)
    assert report.cbr is None
    assert db.get_book(book_id)["cbr"] is None


# ---------------------------------------------------------------- ③ 关联边

def test_link_helpful_raises_weight(settings, db) -> None:
    book_id = make_book(db)
    ref_id = db.create_book("旧书")
    link_book(db, book_id, ref_id, weight=0.5)
    reference(db, book_id, ref_id)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response([{"book_id": ref_id, "helpfulness": 1.0, "reason": "直接推进"}]),
        ],
    )
    report = cycle.run(book_id)

    assert len(report.link_changes) == 1
    change = report.link_changes[0]
    assert change.after > change.before
    link = db.get_link_between(book_id, ref_id)
    assert link["weight"] == pytest.approx(change.after)
    assert link["ineffective_count"] == 0


def test_link_useless_lowers_weight(settings, db) -> None:
    book_id = make_book(db)
    ref_id = db.create_book("无关书")
    link_book(db, book_id, ref_id, weight=0.8)
    reference(db, book_id, ref_id)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response([{"book_id": ref_id, "helpfulness": 0.0}]),
        ],
    )
    report = cycle.run(book_id)

    link = db.get_link_between(book_id, ref_id)
    assert link["weight"] < 0.8
    assert link["ineffective_count"] == 1
    assert link["is_severed"] == 0
    assert report.link_changes[0].severed is False


def test_link_severed_after_threshold(settings, db) -> None:
    book_id = make_book(db)
    ref_id = db.create_book("误判书")
    link_book(db, book_id, ref_id, weight=0.5)
    reference(db, book_id, ref_id)
    # 已经连续无效 threshold-1 次
    link = db.get_link_between(book_id, ref_id)
    db.set_link_metrics(int(link["id"]), ineffective_count=settings.sever_threshold - 1)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response([{"book_id": ref_id, "helpfulness": 0.0}]),
        ],
    )
    report = cycle.run(book_id)

    link = db.get_link_between(book_id, ref_id)
    assert link["is_severed"] == 1
    assert link["severed_at"]
    assert report.link_changes[0].severed is True
    # 断链后不再参与图扩散
    assert db.neighbors(book_id) == []


def test_user_edge_has_higher_tolerance(settings, db) -> None:
    """created_by='user' 的边需要达到 2 倍阈值才切断。"""
    book_id = make_book(db)
    ref_id = db.create_book("用户认定的旧书")
    link_book(db, book_id, ref_id, weight=0.6, created_by="user")
    reference(db, book_id, ref_id)
    link = db.get_link_between(book_id, ref_id)
    db.set_link_metrics(int(link["id"]), ineffective_count=settings.sever_threshold - 1)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response([{"book_id": ref_id, "helpfulness": 0.0}]),
        ],
    )
    report = cycle.run(book_id)

    link = db.get_link_between(book_id, ref_id)
    assert link["is_severed"] == 0, "用户边不应在普通阈值处被切断"
    assert link["ineffective_count"] == settings.sever_threshold
    assert report.link_changes[0].created_by == "user"


def test_helpful_reference_creates_edge_when_missing(settings, db) -> None:
    book_id = make_book(db)
    ref_id = db.create_book("新发现的书")
    reference(db, book_id, ref_id)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response([{"book_id": ref_id, "helpfulness": 0.9}]),
        ],
    )
    report = cycle.run(book_id)

    assert db.get_link_between(book_id, ref_id) is not None
    assert report.link_changes[0].created is True
    assert report.link_changes[0].created_by == "model"


def test_useless_reference_without_edge_creates_nothing(settings, db) -> None:
    book_id = make_book(db)
    ref_id = db.create_book("路过的书")
    reference(db, book_id, ref_id)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response([{"book_id": ref_id, "helpfulness": 0.1}]),
        ],
    )
    report = cycle.run(book_id)

    assert db.get_link_between(book_id, ref_id) is None
    assert report.link_changes == []


def test_link_judgement_for_unknown_book_ignored(settings, db) -> None:
    book_id = make_book(db)
    ref_id = db.create_book("旧书")
    reference(db, book_id, ref_id)

    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            link_response(
                [
                    {"book_id": ref_id, "helpfulness": 0.9},
                    {"book_id": 9999, "helpfulness": 1.0},  # 未在候选里
                ]
            ),
        ],
    )
    report = cycle.run(book_id)
    assert len(report.link_changes) == 1


def test_no_reference_skips_link_call(settings, db) -> None:
    book_id = make_book(db)
    cycle, fake = build(settings, db, [digest_response(), cbr_response(worth=False), memory_response()])

    report = cycle.run(book_id)

    assert report.link_changes == []
    assert len(fake.calls) == 3  # digest + cbr + memory，没有第四次（link）


# ---------------------------------------------------------------- ④ L1 微调

def test_memory_creates_new_version(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            memory_response(
                facts={"pet": "养了一只橘猫", "city": "杭州"},
                goals=["早睡"],
                additions=["先共情再给建议"],
            ),
        ],
    )

    report = cycle.run(book_id)

    assert report.memory_changed is True
    current = db.current_core_memory()
    assert current["version_id"] == report.memory_version
    assert current["user_profile_card"]["facts"]["pet"] == "养了一只橘猫"
    assert "早睡" in current["user_profile_card"]["goals"]
    assert "先共情再给建议" in current["evolving_strategies"]


def test_memory_keeps_immutable_persona(settings, db) -> None:
    book_id = make_book(db)
    seed_l1(db)
    cycle, _ = build(
        settings,
        db,
        [digest_response(), cbr_response(worth=False), memory_response(additions=["新策略"])],
    )
    before = db.current_core_memory()["immutable_persona"]

    cycle.run(book_id)

    after = db.current_core_memory()["immutable_persona"]
    assert after == before
    assert "第二视角" in after


def test_memory_no_change_no_snapshot(settings, db) -> None:
    book_id = make_book(db)
    seed_l1(db)
    cycle, _ = build(
        settings, db, [digest_response(), cbr_response(worth=False), memory_response()]
    )
    before_versions = db.count("core_memory_versions")

    report = cycle.run(book_id)

    assert report.memory_changed is False
    assert db.count("core_memory_versions") == before_versions


def test_memory_bootstraps_l1_when_missing(settings, db) -> None:
    """即使调用方忘了初始化，也不允许把空人设写成快照。"""
    book_id = make_book(db)
    assert db.count("core_memory_versions") == 0
    cycle, _ = build(
        settings, db, [digest_response(), cbr_response(worth=False), memory_response()]
    )

    cycle.run(book_id)

    assert db.count("core_memory_versions") == 1
    persona = db.current_core_memory()["immutable_persona"]
    assert "第二视角" in persona


def test_memory_dedupes_repeated_strategy(settings, db) -> None:
    book_id = make_book(db)
    # 第一次复盘写入策略
    cycle1, _ = build(
        settings,
        db,
        [digest_response(), cbr_response(worth=False), memory_response(additions=["睡前写纸"])],
    )
    cycle1.run(book_id)

    # 重跑并再次给出同样策略（换个写法）
    cycle2, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            memory_response(additions=["睡前 写纸。"]),
        ],
    )
    cycle2.run(book_id, force=True)

    strategies = db.current_core_memory()["evolving_strategies"]
    assert strategies.count("睡前") == 1, f"同类项应合并：{strategies!r}"


def test_memory_removes_strategy(settings, db) -> None:
    book_id = make_book(db)
    seed_l1(db)
    from src.persona import IMMUTABLE_PERSONA

    db.snapshot_core_memory(
        immutable_persona=IMMUTABLE_PERSONA,
        user_profile_card={},
        evolving_strategies="- 旧策略：强行早睡\n- 保留策略：散步",
        change_reason="预置",
    )
    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            memory_response(removals=["旧策略：强行早睡"]),
        ],
    )

    cycle.run(book_id)

    strategies = db.current_core_memory()["evolving_strategies"]
    assert "强行早睡" not in strategies
    assert "散步" in strategies


# ---------------------------------------------------------------- merge_strategies

def test_merge_strategies_dedupes() -> None:
    text, warnings = merge_strategies(["A 策略", "B 策略"], ["a 策略", "C 策略"], [], 800)
    assert text.count("策略") == 3
    assert "A 策略" in text
    assert "C 策略" in text
    assert warnings == []


def test_merge_strategies_enforces_limit() -> None:
    existing = [f"第{index}条策略内容比较长需要占位置" for index in range(40)]
    text, warnings = merge_strategies(existing, [], [], 200)

    assert len(text) <= 200
    assert warnings
    assert "淘汰最早" in warnings[0]
    # 保留的是较新的条目
    assert "第39条" in text


def test_merge_strategies_handles_single_oversized() -> None:
    text, warnings = merge_strategies(["字" * 500], [], [], 100)
    assert len(text) <= 100
    assert any("硬截断" in warning for warning in warnings)


def test_merge_strategies_empty() -> None:
    text, warnings = merge_strategies([], [], [], 800)
    assert text == ""
    assert warnings == []


def test_strategy_hard_limit_blocks_snapshot(settings, db) -> None:
    """即使模型给了超长策略，也不允许写入超过 STRATEGY_MAX_CHARS 的版本。"""
    book_id = make_book(db)
    tiny = replace(settings, strategy_max_chars=120)
    huge = [f"策略编号{index}：" + "内容" * 20 for index in range(10)]
    cycle, _ = build(
        tiny,
        db,
        [digest_response(), cbr_response(worth=False), memory_response(additions=huge)],
    )

    report = cycle.run(book_id)

    strategies = db.current_core_memory()["evolving_strategies"]
    assert len(strategies) <= 120
    assert report.memory_changed is True
    assert report.memory_notes


# ---------------------------------------------------------------- 回滚

def test_rollback_after_review(settings, db) -> None:
    book_id = make_book(db)
    v1 = seed_l1(db)["version_id"]
    cycle, _ = build(
        settings,
        db,
        [
            digest_response(),
            cbr_response(worth=False),
            memory_response(facts={"city": "杭州"}, additions=["先共情"]),
        ],
    )
    report = cycle.run(book_id)
    v2 = report.memory_version

    assert v2 != v1
    assert db.current_core_memory()["user_profile_card"]["facts"]["city"] == "杭州"

    v3 = db.rollback_core_memory(v1)

    current = db.current_core_memory()
    assert current["version_id"] == v3
    assert current["user_profile_card"]["facts"] == {}
    assert current["evolving_strategies"] == ""
    # 线性追加，不删除历史
    assert db.count("core_memory_versions") == 3
    assert db.get_core_version(v3)["change_reason"] == f"rollback to v{v1}"


def test_rollback_preserves_source_book(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(
        settings,
        db,
        [digest_response(), cbr_response(worth=False), memory_response(additions=["策略X"])],
    )
    report = cycle.run(book_id)
    version = db.get_core_version(report.memory_version)
    assert version["source_book_id"] == book_id


# ---------------------------------------------------------------- 幂等与失败

def test_review_marks_reviewed_at(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(settings, db, [digest_response(), cbr_response(worth=False)])

    cycle.run(book_id)

    assert db.get_book(book_id)["reviewed_at"]


def test_rerun_without_force_is_skipped(settings, db) -> None:
    book_id = make_book(db)
    cycle1, _ = build(settings, db, [digest_response(), cbr_response(worth=False)])
    cycle1.run(book_id)

    cycle2, fake2 = build(settings, db, [])
    report = cycle2.run(book_id)

    assert report.skipped is True
    assert fake2.calls == []


def test_rerun_with_force_calls_model_again(settings, db) -> None:
    book_id = make_book(db)
    cycle1, _ = build(settings, db, [digest_response(), cbr_response(worth=False), memory_response()])
    cycle1.run(book_id)

    cycle2, fake2 = build(
        settings, db, [digest_response(), cbr_response(worth=False), memory_response()]
    )
    report = cycle2.run(book_id, force=True)

    assert report.skipped is False
    assert len(fake2.calls) == 3


def test_llm_failure_raises_and_keeps_unreviewed(settings, db) -> None:
    book_id = make_book(db)
    cycle, _ = build(settings, db, [ValueError("模型挂了")])

    with pytest.raises(SleepError):
        cycle.run(book_id)

    assert db.get_book(book_id)["reviewed_at"] is None


def test_missing_book_raises(settings, db) -> None:
    cycle, _ = build(settings, db, [])
    with pytest.raises(SleepError):
        cycle.run(9999)


def test_book_without_chapters(settings, db) -> None:
    book_id = db.create_book("空书")
    db.seal_book(book_id)
    cycle, fake = build(settings, db, [])

    report = cycle.run(book_id)

    assert report.warnings
    assert db.get_book(book_id)["reviewed_at"]
    assert fake.calls == []


def test_unsealed_book_gets_sealed(settings, db) -> None:
    book_id = db.create_book("未封存的书")
    chapter = db.add_chapter(book_id, 1, "摘要", "原文", title="第一章")
    db.add_message(book_id, "user", "聊聊", chapter_id=chapter)
    cycle, _ = build(settings, db, [digest_response(), cbr_response(worth=False)])

    cycle.run(book_id)

    assert db.get_book(book_id)["status"] == "sealed"


# ---------------------------------------------------------------- 批量入口

def test_run_sleep_cycle_batch(settings, db) -> None:
    first = make_book(db)
    second = make_book(db)
    fake = FakeOpenAI(
        [
            digest_response(),
            cbr_response(worth=False),
            digest_response(),
            cbr_response(worth=False),
        ]
    )
    llm = LLMClient(settings=settings, client=fake)

    reports = run_sleep_cycle(db, llm, settings)

    assert len(reports) == 2
    assert {report.book_id for report in reports} == {first, second}
    assert all(db.get_book(bid)["reviewed_at"] for bid in (first, second))


def test_run_sleep_cycle_single(settings, db) -> None:
    book_id = make_book(db)
    fake = FakeOpenAI([digest_response(), cbr_response(worth=False)])
    llm = LLMClient(settings=settings, client=fake)

    reports = run_sleep_cycle(db, llm, settings, book_id=book_id)

    assert len(reports) == 1
    assert reports[0].book_id == book_id


def test_review_failure_dataclass() -> None:
    failure = ReviewFailure(book_id=1, title="书", error="炸了")
    assert failure.failed is True
    assert failure.skipped is False