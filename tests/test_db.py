"""存储层测试：建表、CRUD、FTS5 中文检索、双向图边、档案卡。"""

from __future__ import annotations

from datetime import timedelta

import pytest

from src import db as db_module


def test_create_and_get_book(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("睡眠科学", topic="健康", summary="睡眠相关内容")
    book = db.get_book(book_id)
    assert book is not None
    assert book["title"] == "睡眠科学"
    assert book["status"] == "open"
    assert book["cbr"] is None


def test_seal_book(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("跑步", topic="运动")
    db.seal_book(book_id, summary="封存摘要")
    book = db.get_book(book_id)
    assert book["status"] == "sealed"
    assert book["summary"] == "封存摘要"
    assert book["sealed_at"]


def test_update_book_rejects_unknown_field(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("A")
    with pytest.raises(ValueError):
        db.update_book(book_id, hacked="x")


def test_chapter_crud_and_seq(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("项目复盘", topic="工作")
    first = db.add_chapter(book_id, 1, "起因", "这次项目延期了三个月，根因是排期过乐观。")
    second = db.add_chapter(book_id, 2, "对策", "引入双周评审。")
    chapters = db.list_chapters(book_id)
    assert [chapter["id"] for chapter in chapters] == [first, second]
    assert chapters[0]["char_count"] == len("这次项目延期了三个月，根因是排期过乐观。")
    assert db.next_chapter_seq(book_id) == 3


def test_bm25_chinese_hit(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("睡眠科学", topic="健康")
    target = db.add_chapter(book_id, 1, "改善睡眠", "如何提高深度睡眠的质量，减少夜间觉醒。")
    db.add_chapter(book_id, 2, "跑步", "每周三次有氧训练计划。")

    hits = db.search_bm25("睡眠质量", limit=5)
    assert hits, "中文 BM25 应该能命中"
    assert hits[0]["chapter_id"] == target
    assert hits[0]["book_title"] == "睡眠科学"
    assert hits[0]["score"] > 0


def test_bm25_book_filter(db: db_module.LibraryDB) -> None:
    first = db.create_book("书一")
    second = db.create_book("书二")
    chapter_a = db.add_chapter(first, 1, "睡眠", "睡眠与情绪的关系")
    db.add_chapter(second, 1, "睡眠", "睡眠与饮食的关系")

    hits = db.search_bm25("睡眠", limit=5, book_ids=[first])
    assert [hit["chapter_id"] for hit in hits] == [chapter_a]


def test_bm25_survives_operator_garbage(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("X")
    db.add_chapter(book_id, 1, "t", "content")
    assert db.search_bm25('"unbalanced AND OR (', limit=5) == []


def test_empty_query_returns_empty(db: db_module.LibraryDB) -> None:
    assert db.search_bm25("   ", limit=5) == []


def test_get_chapters_with_books(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("联合查询")
    chapter_id = db.add_chapter(book_id, 1, "s", "raw")
    rows = db.get_chapters_with_books([chapter_id, 9999])
    assert list(rows) == [chapter_id]
    assert rows[chapter_id]["book_title"] == "联合查询"


def test_links_direction_and_decay(db: db_module.LibraryDB) -> None:
    src = db.create_book("源书")
    dst = db.create_book("目标书")
    db.upsert_link(src, dst, weight=0.8, half_life_days=30.0)

    now = db_module.utc_now()
    out_edges = db.neighbors(src, now=now)
    assert out_edges[0]["direction"] == "out"
    assert out_edges[0]["other_book_id"] == dst
    assert out_edges[0]["decay"] == pytest.approx(1.0, abs=0.01)
    assert out_edges[0]["effective_weight"] == pytest.approx(0.8, abs=0.01)

    in_edges = db.neighbors(dst, now=now)
    assert in_edges[0]["direction"] == "in"

    later = now + timedelta(days=30)
    assert db.neighbors(src, now=later)[0]["decay"] == pytest.approx(0.5, abs=0.01)


def test_upsert_link_is_idempotent(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, weight=0.3)
    db.upsert_link(first, second, weight=0.9)
    assert db.count("links") == 1
    assert db.neighbors(first)[0]["weight"] == pytest.approx(0.9)


def test_self_link_rejected(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("自环")
    with pytest.raises(ValueError):
        db.upsert_link(book_id, book_id)


def test_touch_link_caps_weight(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, weight=0.98)
    db.touch_link(first, second, delta=0.5)
    assert db.neighbors(first)[0]["weight"] == pytest.approx(1.0)


def test_time_decay_half_life() -> None:
    now = db_module.utc_now()
    assert db_module.time_decay(now.isoformat(), 30.0, now) == pytest.approx(1.0, abs=1e-6)
    assert db_module.time_decay(
        (now - timedelta(days=30)).isoformat(), 30.0, now
    ) == pytest.approx(0.5, abs=1e-3)
    assert db_module.time_decay(now.isoformat(), 0, now) == 1.0


def test_profile_json_roundtrip(db: db_module.LibraryDB) -> None:
    db.set_profile("user_card", {"name": "小林", "tags": ["拖延"]})
    assert db.get_profile("user_card")["tags"] == ["拖延"]
    assert db.get_profile("missing", default="fallback") == "fallback"
    assert "user_card" in db.all_profile()


def test_segment_and_match_query() -> None:
    segmented = db_module.segment("深度睡眠质量")
    assert segmented.strip()
    match = db_module.build_match_query("深度 睡眠")
    assert match.count('"') == 4
    assert "OR" in match
    assert db_module.build_match_query("   ") == ""


def test_persistence_across_connections(tmp_path) -> None:
    path = tmp_path / "persist.db"
    with db_module.LibraryDB(path) as first:
        book_id = first.create_book("持久化")
    with db_module.LibraryDB(path) as second:
        assert second.get_book(book_id)["title"] == "持久化"


# ---------------------------------------------------------------- 断链（is_severed）

def test_new_link_is_not_severed(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second)
    assert db.neighbors(first)[0]["is_severed"] == 0


def test_severed_link_filtered_by_default(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, weight=0.9)

    assert db.sever_link(first, second) is True
    assert db.neighbors(first) == []
    assert db.neighbors(second) == []


def test_severed_link_visible_with_flag(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, weight=0.9)
    db.sever_link(first, second)

    edges = db.neighbors(first, include_severed=True)
    assert len(edges) == 1
    assert edges[0]["is_severed"] == 1
    assert edges[0]["severed_at"]


def test_sever_missing_link_returns_false(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    assert db.sever_link(first, second) is False


def test_sever_keeps_row(db: db_module.LibraryDB) -> None:
    """断链是标记，不是删除——证据要保留。"""
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second)
    db.sever_link(first, second)
    assert db.count("links") == 1


def test_unsever_revives_without_new_row(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second)
    db.sever_link(first, second)

    assert db.unsever_link(first, second) is True
    assert db.count("links") == 1
    assert len(db.neighbors(first)) == 1
    assert db.neighbors(first)[0]["is_severed"] == 0


def test_unsever_non_severed_returns_false(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second)
    assert db.unsever_link(first, second) is False


def test_list_links_filters_severed(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    third = db.create_book("C")
    db.upsert_link(first, second)
    db.upsert_link(first, third)
    db.sever_link(first, third)

    assert len(db.list_links(first)) == 2
    assert len(db.list_links(first, include_severed=False)) == 1


def test_adjust_link_weight_clamped(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, weight=0.5)

    assert db.adjust_link_weight(first, second, 0.2) == pytest.approx(0.7)
    assert db.adjust_link_weight(first, second, -2.0) == pytest.approx(0.0)
    assert db.adjust_link_weight(first, second, 5.0) == pytest.approx(1.0)
    assert db.adjust_link_weight(first, 999, 0.1) is None


# ---------------------------------------------------------------- messages 表

def test_add_and_list_messages(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    first = db.add_message(book_id, "user", "我最近睡不好")
    second = db.add_message(book_id, "assistant", "具体是入睡难还是易醒？")

    rows = db.list_messages(book_id)
    assert [row["id"] for row in rows] == [first, second]
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert [row["seq"] for row in rows] == [1, 2]


def test_referenced_book_ids_deduped_and_parsed(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    ref = db.create_book("被引书")
    message_id = db.add_message(
        book_id, "user", "上次聊的那本", referenced_book_ids=[ref, ref, ref]
    )
    row = db.list_messages(book_id)[0]
    assert row["id"] == message_id
    assert row["referenced_book_ids"] == [ref]


def test_referenced_book_ids_defaults_empty(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    db.add_message(book_id, "user", "无引用")
    assert db.list_messages(book_id)[0]["referenced_book_ids"] == []


def test_tool_message_fields(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    db.add_message(
        book_id,
        "tool",
        "第一章内容",
        tool_name="open_book",
        tool_call_id="call_1",
    )
    row = db.list_messages(book_id)[0]
    assert row["tool_name"] == "open_book"
    assert row["tool_call_id"] == "call_1"


def test_to_chat_messages_restores_context(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    db.add_message(book_id, "system", "你是管家")
    db.add_message(book_id, "user", "你好")
    db.add_message(book_id, "assistant", "你好，我是管家")
    db.add_message(book_id, "tool", "原文", tool_name="open_book", tool_call_id="call_1")

    payload = db.to_chat_messages(book_id)
    assert [message["role"] for message in payload] == ["system", "user", "assistant"]
    assert all(set(message) == {"role", "content"} for message in payload)

    with_tool = db.to_chat_messages(book_id, include_tool=True)
    assert with_tool[-1] == {"role": "tool", "content": "原文", "tool_call_id": "call_1"}


def test_to_chat_messages_limit(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    for index in range(5):
        db.add_message(book_id, "user", f"第{index}句")
    assert len(db.to_chat_messages(book_id, limit=2)) == 2


def test_referenced_books_aggregation(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    ref_a = db.create_book("A")
    ref_b = db.create_book("B")
    db.add_message(book_id, "user", "1", referenced_book_ids=[ref_a])
    db.add_message(book_id, "assistant", "2", referenced_book_ids=[ref_a, ref_b])
    db.add_message(book_id, "user", "3", referenced_book_ids=[ref_b])

    assert db.referenced_books(book_id) == {ref_a: 2, ref_b: 2}


def test_message_cascade_on_book_delete(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("待删")
    db.add_message(book_id, "user", "hi")
    db.conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
    db.conn.commit()
    assert db.count("messages") == 0


def test_next_message_seq(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("对话")
    assert db.next_message_seq(book_id) == 1
    db.add_message(book_id, "user", "a")
    assert db.next_message_seq(book_id) == 2
    assert db.next_message_seq(None) == 1


# ---------------------------------------------------------------- core_memory_versions

def test_snapshot_creates_version_and_pointer(db: db_module.LibraryDB) -> None:
    version_id = db.snapshot_core_memory(
        immutable_persona="第二视角倾听者",
        user_profile_card={"name": "小林"},
        evolving_strategies="先共情再提问",
        change_reason="首次初始化",
    )
    version = db.get_core_version(version_id)
    assert version["immutable_persona"] == "第二视角倾听者"
    assert version["user_profile_card"] == {"name": "小林"}
    assert version["strategy_chars"] == len("先共情再提问")
    assert db.get_profile("current_version_id") == version_id


def test_current_core_memory_reads_latest_pointer(db: db_module.LibraryDB) -> None:
    db.snapshot_core_memory("p", {"n": 1}, "策略A", "v1")
    second = db.snapshot_core_memory("p", {"n": 1}, "策略B", "v2")
    current = db.current_core_memory()
    assert current["version_id"] == second
    assert current["evolving_strategies"] == "策略B"


def test_strategy_max_chars_enforced(db: db_module.LibraryDB) -> None:
    with pytest.raises(ValueError) as excinfo:
        db.snapshot_core_memory("p", {}, "字" * 801)
    assert "800" in str(excinfo.value)
    assert db.count("core_memory_versions") == 0


def test_strategy_at_limit_allowed(db: db_module.LibraryDB) -> None:
    version_id = db.snapshot_core_memory("p", {}, "字" * 800)
    assert db.get_core_version(version_id)["strategy_chars"] == 800


def test_rollback_restores_and_appends_version(db: db_module.LibraryDB) -> None:
    base = db.snapshot_core_memory("p", {"n": 1}, "策略A", "v1")
    db.snapshot_core_memory("p", {"n": 2}, "策略A+策略B", "v2")

    new_version = db.rollback_core_memory(base)

    current = db.current_core_memory()
    assert current["evolving_strategies"] == "策略A"
    assert current["user_profile_card"] == {"n": 1}
    assert current["version_id"] == new_version
    # 回滚本身也留痕，历史线性可追溯
    assert db.count("core_memory_versions") == 3
    assert db.get_core_version(new_version)["change_reason"] == f"rollback to v{base}"


def test_rollback_missing_version_raises(db: db_module.LibraryDB) -> None:
    with pytest.raises(ValueError):
        db.rollback_core_memory(9999)


def test_rollback_does_not_mutate_persona_silently(db: db_module.LibraryDB) -> None:
    """不可变基因：回滚只写回快照值，不产生新的 persona 变体。"""
    base = db.snapshot_core_memory("第二视角倾听者", {}, "", "init")
    db.snapshot_core_memory("第二视角倾听者", {}, "策略X", "tune")
    db.rollback_core_memory(base)
    assert db.current_core_memory()["immutable_persona"] == "第二视角倾听者"


def test_list_core_versions_newest_first(db: db_module.LibraryDB) -> None:
    first = db.snapshot_core_memory("p", {}, "A", "v1")
    second = db.snapshot_core_memory("p", {}, "B", "v2")
    versions = db.list_core_versions()
    assert [version["version_id"] for version in versions] == [second, first]


# ---------------------------------------------------------------- 迁移

def test_migration_adds_is_severed_to_old_db(tmp_path) -> None:
    """旧库（没有 created_by / is_severed 列）应被自动补齐。"""
    import sqlite3

    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE books (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
            topic TEXT, status TEXT NOT NULL DEFAULT 'open', summary TEXT NOT NULL DEFAULT '',
            cbr_json TEXT, importance REAL NOT NULL DEFAULT 0.5, created_at TEXT NOT NULL,
            sealed_at TEXT, updated_at TEXT NOT NULL);
        CREATE TABLE links (id INTEGER PRIMARY KEY AUTOINCREMENT, src_book_id INTEGER NOT NULL,
            dst_book_id INTEGER NOT NULL, relation TEXT NOT NULL DEFAULT 'related',
            weight REAL NOT NULL DEFAULT 0.5, half_life_days REAL NOT NULL DEFAULT 30.0,
            last_touched_at TEXT NOT NULL, created_at TEXT NOT NULL,
            UNIQUE (src_book_id, dst_book_id, relation));
        """
    )
    conn.commit()
    conn.close()

    with db_module.LibraryDB(path) as migrated:
        columns = {
            row["name"]
            for row in migrated.conn.execute("PRAGMA table_info(links)").fetchall()
        }
        assert {"created_by", "is_severed", "severed_at"} <= columns
        # 老数据默认不被判为断链，来源默认按 model 处理
        first = migrated.create_book("旧书A")
        second = migrated.create_book("旧书B")
        migrated.upsert_link(first, second)
        assert len(migrated.neighbors(first)) == 1
        assert migrated.neighbors(first)[0]["created_by"] == "model"


# ---------------------------------------------------------------- created_by（关联来源）

def test_upsert_link_default_creator_is_model(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second)
    assert db.neighbors(first)[0]["created_by"] == "model"


@pytest.mark.parametrize("creator", ["user", "model", "import"])
def test_upsert_link_accepts_known_creators(db: db_module.LibraryDB, creator: str) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, created_by=creator)
    assert db.neighbors(first)[0]["created_by"] == creator


def test_upsert_link_rejects_unknown_creator(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    with pytest.raises(ValueError) as excinfo:
        db.upsert_link(first, second, created_by="robot")
    assert "created_by" in str(excinfo.value)


def test_upsert_link_preserves_original_creator(db: db_module.LibraryDB) -> None:
    """模型不得把用户手工建的边降级为 model。"""
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, weight=0.4, created_by="user")
    db.upsert_link(first, second, weight=0.9, created_by="model")

    edge = db.neighbors(first)[0]
    assert edge["created_by"] == "user"
    assert edge["weight"] == pytest.approx(0.9)


def test_upsert_link_user_confirmation_promotes(db: db_module.LibraryDB) -> None:
    """用户显式确认应能把 model 推测的边升级为 user。"""
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, created_by="model")
    db.upsert_link(first, second, created_by="user")
    assert db.neighbors(first)[0]["created_by"] == "user"


def test_upsert_link_model_does_not_downgrade_import(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, created_by="import")
    db.upsert_link(first, second, created_by="model")
    assert db.neighbors(first)[0]["created_by"] == "import"


def test_list_links_exposes_creator(db: db_module.LibraryDB) -> None:
    first = db.create_book("A")
    second = db.create_book("B")
    db.upsert_link(first, second, created_by="import")
    assert db.list_links(first)[0]["created_by"] == "import"


# ---------------------------------------------------------------- 批量事务（batch / FTS）

def test_batch_defers_commit_until_exit(tmp_path) -> None:
    """块内写入对其它连接不可见，说明 commit 被推迟到了退出时。"""
    import sqlite3

    path = tmp_path / "batch.db"
    db = db_module.LibraryDB(path)
    observer = sqlite3.connect(str(path))

    try:
        with db.batch():
            db.create_book("事务内的书")
            visible_inside = observer.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        visible_after = observer.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    finally:
        observer.close()
        db.close()

    assert visible_inside == 0, "块内不应已提交"
    assert visible_after == 1, "退出 batch 应统一提交"


def test_batch_rolls_back_on_exception(db: db_module.LibraryDB) -> None:
    with pytest.raises(RuntimeError):
        with db.batch():
            book_id = db.create_book("会被回滚")
            db.add_chapter(book_id, 1, "摘要", "正文")
            raise RuntimeError("boom")

    assert db.count("books") == 0
    assert db.count("chapters") == 0


def test_batch_nested_commits_once(tmp_path) -> None:
    import sqlite3

    path = tmp_path / "nested.db"
    db = db_module.LibraryDB(path)
    observer = sqlite3.connect(str(path))
    try:
        with db.batch():
            db.create_book("外层")
            with db.batch():
                db.create_book("内层")
            still_pending = observer.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        after = observer.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    finally:
        observer.close()
        db.close()

    assert still_pending == 0, "内层退出不应提交"
    assert after == 2


def test_add_chapters_bulk(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("批量章")
    ids = db.add_chapters(
        book_id,
        [
            {"seq": 1, "title": "第一个", "summary": "深度睡眠", "raw_text": "深度睡眠与记忆巩固"},
            {"seq": 2, "title": "第二个", "summary": "跑步", "raw_text": "每周三次有氧跑步"},
        ],
    )

    assert len(ids) == 2
    assert [chapter["seq"] for chapter in db.list_chapters(book_id)] == [1, 2]
    assert db.list_chapters(book_id)[0]["char_count"] == len("深度睡眠与记忆巩固")
    # 批量写入的章节也要能被 FTS 检索到
    assert db.search_bm25("深度睡眠", limit=5)[0]["chapter_id"] == ids[0]


def test_add_chapters_empty(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("空批量")
    assert db.add_chapters(book_id, []) == []
    assert db.count("chapters") == 0


def test_reindex_chapters_bulk_updates_fts(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("重新索引")
    first = db.add_chapter(book_id, 1, "旧摘要", "旧正文")
    second = db.add_chapter(book_id, 2, "旧摘要", "旧正文")

    # 模拟 Phase 3 批量整理：直接改库里的正文，再一次性重建索引
    db.conn.executemany(
        "UPDATE chapters SET summary = ?, raw_text = ? WHERE id = ?",
        [("认知重构", "把负面念头写下来再逐条质证", first), ("呼吸练习", "四拍吸气六拍呼气", second)],
    )
    db.conn.commit()

    assert db.reindex_chapters([first, second]) == 2
    assert db.search_bm25("认知重构", limit=5)[0]["chapter_id"] == first
    assert db.search_bm25("呼吸练习", limit=5)[0]["chapter_id"] == second
    assert db.search_bm25("旧正文", limit=5) == []


def test_reindex_chapters_ignores_missing_ids(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("部分缺失")
    chapter_id = db.add_chapter(book_id, 1, "摘要", "正文")
    assert db.reindex_chapters([chapter_id, 99999]) == 1
    assert db.reindex_chapters([]) == 0


def test_reindex_books_bulk(db: db_module.LibraryDB) -> None:
    book_id = db.create_book("旧标题", topic="旧主题")
    db.conn.execute("UPDATE books SET title = ?, topic = ? WHERE id = ?", ("睡眠科学", "健康", book_id))
    db.conn.commit()

    assert db.reindex_books([book_id]) == 1
    hits = db.search_books_bm25("睡眠科学", limit=5)
    assert hits and hits[0]["book_id"] == book_id