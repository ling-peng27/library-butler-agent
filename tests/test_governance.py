"""Phase 5 数据治理测试：彻底删书、人工建边/断链、手动编辑档案快照。

全部使用 tmp_path 隔离库，绝不触碰真实 data/library.db。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.persona import IMMUTABLE_PERSONA, ensure_core_memory  # noqa: E402


# ---------------------------------------------------------------- 夹具

def make_book(db, title: str = "测试书", chapters: int = 2, messages: bool = True) -> int:
    book_id = db.create_book(title, topic="测试", summary=f"{title}的摘要")
    for seq in range(1, chapters + 1):
        chapter_id = db.add_chapter(
            book_id, seq, f"{title}第{seq}章摘要", f"{title}第{seq}章原文内容", title=f"第{seq}章"
        )
        if messages:
            db.add_message(book_id, "user", f"{title}第{seq}轮提问", chapter_id=chapter_id)
            db.add_message(book_id, "assistant", f"{title}第{seq}轮回答", chapter_id=chapter_id)
    db.seal_book(book_id, summary=f"{title}全书摘要")
    return book_id


class FakeVectorStore:
    """记录被删除的 chapter_id。"""

    def __init__(self) -> None:
        self.deleted: list[int] = []
        self.available = True
        self.fail = False

    def delete(self, ids) -> None:  # noqa: ANN001
        if self.fail:
            raise RuntimeError("向量库挂了")
        self.deleted.extend(int(item) for item in ids)


# ---------------------------------------------------------------- 删书影响面

def test_describe_deletion(db) -> None:
    book_id = make_book(db, "待删书", chapters=3)
    other = make_book(db, "另一本")
    db.upsert_link(book_id, other, weight=0.7)

    impact = db.describe_book_deletion(book_id)

    assert impact["exists"] is True
    assert impact["title"] == "待删书"
    assert impact["chapters"] == 3
    assert impact["messages"] == 6
    assert impact["links"] == 1
    assert len(impact["chapter_ids"]) == 3


def test_describe_deletion_missing(db) -> None:
    impact = db.describe_book_deletion(9999)
    assert impact["exists"] is False


# ---------------------------------------------------------------- 彻底删除

def test_delete_book_cascades(db) -> None:
    victim = make_book(db, "要删的书", chapters=2)
    keeper = make_book(db, "保留的书", chapters=1)
    db.upsert_link(victim, keeper, weight=0.8)
    db.upsert_link(keeper, victim, weight=0.6)
    chapter_ids = [int(c["id"]) for c in db.list_chapters(victim)]

    result = db.delete_book(victim)

    assert result["deleted"] is True
    # 书 / 章 / 消息 都没了
    assert db.get_book(victim) is None
    assert db.list_chapters(victim) == []
    assert db.conn.execute(
        "SELECT COUNT(*) FROM messages WHERE book_id = ?", (victim,)
    ).fetchone()[0] == 0
    # 两个方向的边都清掉
    assert db.list_links(victim) == []
    assert db.count("links") == 0
    # 保留书完好
    assert db.get_book(keeper) is not None
    assert len(db.list_chapters(keeper)) == 1
    # FTS 里不留残渣
    hits = db.search_bm25("要删的书第1章原文内容", limit=5)
    assert all(hit["book_id"] != victim for hit in hits)
    assert db.conn.execute(
        "SELECT COUNT(*) FROM chapters_fts WHERE rowid IN ({})".format(
            ",".join("?" for _ in chapter_ids)
        ),
        chapter_ids,
    ).fetchone()[0] == 0


def test_delete_book_clears_books_fts(db) -> None:
    book_id = make_book(db, "独特标题XYZ")
    assert db.search_books_bm25("独特标题XYZ", limit=5)

    db.delete_book(book_id)

    assert db.search_books_bm25("独特标题XYZ", limit=5) == []


def test_delete_book_keeps_import_progress(db) -> None:
    """删书后导入进度应保留（book_id 置空），避免重跑 /import 重复导入。"""
    book_id = make_book(db, "导入的书")
    db.mark_imported("a.md", "hash-a", book_id=book_id, char_count=100)

    db.delete_book(book_id)

    row = db.get_import_row("a.md", "hash-a")
    assert row is not None
    assert row["book_id"] is None
    assert row["status"] == "done"


def test_delete_book_can_drop_import_progress(db) -> None:
    book_id = make_book(db, "导入的书")
    db.mark_imported("a.md", "hash-a", book_id=book_id, char_count=100)

    db.delete_book(book_id, keep_import_progress=False)

    assert db.get_import_row("a.md", "hash-a") is None


def test_delete_book_vectors(db) -> None:
    book_id = make_book(db, "带向量的书", chapters=2)
    chapter_ids = [int(c["id"]) for c in db.list_chapters(book_id)]
    store = FakeVectorStore()

    result = db.delete_book(book_id)
    removed = db.delete_book_vectors(store, result["chapter_ids"])

    assert removed == 2
    assert store.deleted == chapter_ids


def test_delete_book_vectors_tolerates_failure(db) -> None:
    store = FakeVectorStore()
    store.fail = True
    assert db.delete_book_vectors(store, [1, 2]) == 0


def test_delete_book_vectors_no_store(db) -> None:
    assert db.delete_book_vectors(None, [1, 2]) == 0


def test_count_orphan_vectors(db) -> None:
    book_id = make_book(db, "书", chapters=1)
    chapter_id = int(db.list_chapters(book_id)[0]["id"])

    class Store:
        available = True

        class _Collection:
            @staticmethod
            def get(include):  # noqa: ANN001, ANN205
                return {"ids": [str(chapter_id), "999999"]}

        _collection = _Collection()

    assert db.count_orphan_vectors(Store()) == [999999]


def test_delete_missing_book_is_noop(db) -> None:
    result = db.delete_book(12345)
    assert result["exists"] is False


# ---------------------------------------------------------------- 人工建边

def test_link_books_marks_user(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")

    link = db.link_books(first, second, weight=0.9)

    assert link["created_by"] == "user"
    assert float(link["weight"]) == pytest.approx(0.9)
    assert link["is_severed"] == 0


def test_link_books_revives_severed(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    db.upsert_link(first, second, weight=0.4, created_by="model")
    db.sever_link(first, second)
    assert db.neighbors(first) == []

    db.link_books(first, second, weight=0.85)

    edges = db.neighbors(first)
    assert len(edges) == 1
    assert edges[0]["is_severed"] == 0
    assert edges[0]["created_by"] == "user"


def test_link_books_promotes_model_edge(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    db.upsert_link(first, second, weight=0.3, created_by="model")

    db.link_books(first, second, weight=0.9)

    assert db.get_link_between(first, second)["created_by"] == "user"


def test_link_books_rejects_self(db) -> None:
    book_id = make_book(db, "自己")
    with pytest.raises(ValueError):
        db.link_books(book_id, book_id)


# ---------------------------------------------------------------- 手动断链

def test_sever_and_unsever_by_id(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    link = db.link_books(first, second)
    link_id = int(link["id"])

    assert db.sever_link_by_id(link_id) is True
    assert db.neighbors(first) == []
    assert db.get_link_between(first, second)["is_severed"] == 1
    assert db.get_link_between(first, second)["severed_at"]

    assert db.unsever_link_by_id(link_id) is True
    assert len(db.neighbors(first)) == 1
    assert db.get_link_between(first, second)["is_severed"] == 0


def test_sever_missing_link(db) -> None:
    assert db.sever_link_by_id(9999) is False
    assert db.unsever_link_by_id(9999) is False


def test_set_link_weight_by_id(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    link_id = int(db.link_books(first, second, weight=0.2)["id"])

    updated = db.set_link_weight_by_id(link_id, 0.95)

    assert updated is not None
    assert float(updated["weight"]) == pytest.approx(0.95)


def test_set_link_weight_clamped(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    link_id = int(db.link_books(first, second, weight=0.5)["id"])

    assert float(db.set_link_weight_by_id(link_id, 5.0)["weight"]) == 1.0
    assert float(db.set_link_weight_by_id(link_id, -1.0)["weight"]) == 0.0


def test_delete_link_physically(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    link_id = int(db.link_books(first, second)["id"])

    assert db.delete_link(link_id) is True
    assert db.count("links") == 0
    assert db.delete_link(link_id) is False


# ---------------------------------------------------------------- 图数据

def test_graph_view_nodes_and_edges(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    third = make_book(db, "丙")
    db.upsert_link(first, second, weight=0.8, created_by="import")
    db.upsert_link(second, third, weight=0.5, created_by="model")
    db.sever_link(second, third)
    db.update_book(first, cbr_json=json.dumps({"cbr_domain": "工作"}, ensure_ascii=False))

    nodes, edges = db.graph_view(include_severed=False)

    assert len(nodes) == 3
    assert len(edges) == 1
    assert edges[0]["created_by"] == "import"
    first_node = next(node for node in nodes if node["id"] == first)
    assert first_node["has_cbr"] is True
    assert first_node["cbr_domain"] == "工作"

    nodes_all, edges_all = db.graph_view(include_severed=True)
    assert len(edges_all) == 2


def test_graph_view_min_weight(db) -> None:
    first = make_book(db, "甲")
    second = make_book(db, "乙")
    db.upsert_link(first, second, weight=0.2)

    _, edges = db.graph_view(min_weight=0.5)
    assert edges == []


# ---------------------------------------------------------------- 手动编辑档案

def test_update_profile_card_creates_version(db) -> None:
    ensure_core_memory(db)
    before = db.count("core_memory_versions")

    version = db.update_profile_card({"facts": {"city": "杭州"}}, reason="manual: 测试")

    assert db.count("core_memory_versions") == before + 1
    current = db.current_core_memory()
    assert current["version_id"] == version
    assert current["user_profile_card"]["facts"]["city"] == "杭州"
    assert current["immutable_persona"] == IMMUTABLE_PERSONA


def test_update_profile_card_keeps_strategies(db) -> None:
    ensure_core_memory(db)
    db.update_strategies("原有策略", reason="manual: 预置")

    db.update_profile_card({"facts": {"pet": "猫"}}, reason="manual: 只改档案")

    assert db.current_core_memory()["evolving_strategies"] == "原有策略"


def test_update_strategies_creates_version(db) -> None:
    ensure_core_memory(db)
    version = db.update_strategies("新策略一\n新策略二", reason="manual: 测试")

    current = db.current_core_memory()
    assert current["version_id"] == version
    assert "新策略一" in current["evolving_strategies"]


def test_update_strategies_enforces_limit(db) -> None:
    ensure_core_memory(db)
    before = db.count("core_memory_versions")

    with pytest.raises(ValueError):
        db.update_strategies("字" * 801, reason="manual: 超限")

    assert db.count("core_memory_versions") == before


def test_update_strategies_keeps_card(db) -> None:
    ensure_core_memory(db)
    db.update_profile_card({"facts": {"city": "杭州"}}, reason="manual: 预置")

    db.update_strategies("新策略", reason="manual: 只改策略")

    assert db.current_core_memory()["user_profile_card"]["facts"]["city"] == "杭州"


def test_manual_edit_is_rollbackable(db) -> None:
    base = ensure_core_memory(db)["version_id"]
    changed = db.update_strategies("手写策略", reason="manual: 编辑")

    new_version = db.rollback_core_memory(base)

    current = db.current_core_memory()
    assert current["version_id"] == new_version
    assert current["evolving_strategies"] == ""
    # 历史只增不删：v1 / 手动编辑 / 回滚
    assert db.count("core_memory_versions") == 3
    assert db.get_core_version(changed)["change_reason"] == "manual: 编辑"


def test_manual_edit_records_reason(db) -> None:
    version = db.update_profile_card({}, reason="manual: Web 编辑档案卡")
    assert db.get_core_version(version)["change_reason"] == "manual: Web 编辑档案卡"


# ---------------------------------------------------------------- CLI 命令辅助

def test_link_and_sever_roundtrip_via_cli_helpers(db) -> None:
    """CLI 的 /link 与 /sever 用的是同一套 db 接口。"""
    first = make_book(db, "甲")
    second = make_book(db, "乙")

    link = db.link_books(first, second, weight=0.75)
    assert link["created_by"] == "user"

    assert db.sever_link_by_id(int(link["id"])) is True
    assert db.list_links(first, include_severed=False) == []

    assert db.unsever_link_by_id(int(link["id"])) is True
    assert len(db.list_links(first, include_severed=False)) == 1