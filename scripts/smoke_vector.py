"""Phase 1 真机闭环：向量检索 + 硬盘落盘冒烟。

真实执行：
  1. 把测试书 / 章节写入 `data/library.db`（不是内存库）
  2. 真实加载 `BAAI/bge-small-zh-v1.5`，把章节向量写入 `data/chroma_db/`
  3. 校验向量维度（512）与 cosine 距离计算
  4. 校验 `retriever.py` 的 BM25 + 向量 RRF 融合召回
  5. 清理本次写入的测试数据（默认；`--keep` 保留），保持库干净

用法：
    python scripts/smoke_vector.py            # 跑完清理
    python scripts/smoke_vector.py --keep     # 保留测试数据
    python scripts/smoke_vector.py --offline  # 只用本地已缓存模型，不联网

首次运行会下载约 95MB 的 bge 模型；若卡住，可在 .env 里打开
HF_ENDPOINT=https://hf-mirror.com 后重试。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # pragma: no cover
        pass

from src.config import Settings, get_settings  # noqa: E402
from src.db import LibraryDB  # noqa: E402
from src.retriever import Retriever, approx_tokens, fit_budget, graph_propagate  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

OK = "[OK]"
FAIL = "[FAIL]"
INFO = "[..]"

#: 冒烟数据统一前缀，便于兜底清理
MARKER = "__SMOKE__"

#: 测试语料：故意让关键词查询与语义查询命中不同章节
CORPUS = [
    (
        "睡眠科学",
        "健康",
        [
            ("入睡困难", "入睡困难往往与睡前的认知反刍有关，把念头写下来能降低唤醒水平。"),
            ("睡眠环境", "卧室温度保持在十八到二十度，遮光窗帘能显著减少夜间觉醒。"),
        ],
    ),
    (
        "跑步习惯",
        "运动",
        [
            ("配速控制", "有氧慢跑时心率维持在最大心率的六成到七成，可以边跑边说话。"),
            ("跑后恢复", "跑完做十分钟静态拉伸，重点放松腘绳肌和小腿三头肌。"),
        ],
    ),
    (
        "情绪管理",
        "心理",
        [
            ("认知重构", "情绪上头时先把自动化念头写下来，再逐条质证它是否成立。"),
            ("呼吸练习", "四拍吸气、六拍呼气，重复两分钟能快速把交感神经压下来。"),
        ],
    ),
]


class Checker:
    """收集断言结果，最后统一汇报。"""

    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, condition: bool, label: str, detail: str = "") -> bool:
        if condition:
            self.passed += 1
            print(f"{OK} {label}" + (f" — {detail}" if detail else ""))
            return True
        self.failed.append(label)
        print(f"{FAIL} {label}" + (f" — {detail}" if detail else ""))
        return False


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def banner(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def main() -> int:
    parser = argparse.ArgumentParser(description="向量检索真机冒烟")
    parser.add_argument("--keep", action="store_true", help="保留测试数据（默认清理）")
    parser.add_argument("--offline", action="store_true", help="禁用联网下载模型")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--model-dir",
        default=str(PROJECT_ROOT / "data" / "models" / "bge-small-zh-v1.5"),
        help="本地 bge 模型目录（存在则优先使用，避免联网）",
    )
    args = parser.parse_args()

    if args.offline:
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    settings: Settings = get_settings()
    settings.ensure_data_dirs()

    local_model = Path(args.model_dir)
    model_name = str(local_model) if (local_model / "config.json").exists() else settings.embedding_model

    print("=" * 74)
    print("Phase 1 真机冒烟：向量检索 + 硬盘落盘")
    print("=" * 74)
    print(f"db_path      = {settings.db_path}")
    print(f"chroma_dir   = {settings.chroma_dir}")
    print(f"embedding    = {model_name}" + ("（本地目录）" if model_name != settings.embedding_model else "（HuggingFace）"))

    started_all = time.perf_counter()
    checker = Checker()
    created_book_ids: list[int] = []
    created_chapter_ids: list[int] = []

    db = LibraryDB(settings.db_path)
    store = VectorStore(model_name=model_name, settings=settings)
    baseline_books = db.count("books")
    baseline_chapters = db.count("chapters")
    baseline_vectors = 0  # 模型就绪后再读，避免提前触发加载

    try:
        # ---------------------------------------------------------- 1. 依赖与模型
        banner("1. 依赖与模型加载")
        t0 = time.perf_counter()
        ready = store.available
        checker.check(ready, "chromadb + sentence-transformers 就绪", store.error or "")
        if not ready:
            print("\n模型/依赖不可用，后续步骤跳过。")
            return 1
        print(f"{INFO} 模型加载耗时 {time.perf_counter() - t0:.2f}s")
        baseline_vectors = store.count()

        # ---------------------------------------------------------- 2. 向量维度
        banner("2. 向量维度与归一化")
        probe_vector = store.embed(["深度睡眠能巩固记忆"])[0]
        checker.check(len(probe_vector) == 512, "向量维度 = 512", f"实际 {len(probe_vector)}")
        norm = math.sqrt(sum(value * value for value in probe_vector))
        checker.check(abs(norm - 1.0) < 1e-3, "向量已 L2 归一化", f"模长 {norm:.4f}")

        # ---------------------------------------------------------- 3. 落盘写库
        banner("3. 真实落盘（library.db + chroma_db）")
        chapter_texts: dict[int, str] = {}
        for title, topic, chapters in CORPUS:
            book_id = db.create_book(f"{MARKER}{title}", topic=topic)
            created_book_ids.append(book_id)
            for index, (chapter_title, raw_text) in enumerate(chapters, start=1):
                summary = raw_text[:18]
                chapter_id = db.add_chapter(book_id, index, summary, raw_text, title=chapter_title)
                created_chapter_ids.append(chapter_id)
                chapter_texts[chapter_id] = f"{chapter_title}。{raw_text}"

        checker.check(db.count("books") >= baseline_books + 3, "书籍已写入 library.db",
                      f"books: {baseline_books} -> {db.count('books')}")
        checker.check(Path(settings.db_path).exists(), "library.db 文件真实存在",
                      str(settings.db_path))

        items = [(cid, chapter_texts[cid]) for cid in created_chapter_ids]
        metadatas = [{"chapter_id": cid} for cid in created_chapter_ids]
        written = store.upsert_chapters(items, metadatas)
        checker.check(written == len(created_chapter_ids), "章节向量已写入 chroma_db",
                      f"写入 {written} 条")
        checker.check(Path(settings.chroma_dir).exists(), "chroma_db 目录真实存在",
                      str(settings.chroma_dir))
        checker.check(store.count() >= len(created_chapter_ids), "collection 计数正确",
                      f"count={store.count()}")

        # ---------------------------------------------------------- 4. cosine 正确性
        banner("4. cosine 距离正确性")
        query_text = "晚上躺下脑子停不下来怎么办"
        hits = store.search(query_text, top_k=args.top_k)
        checker.check(bool(hits), "向量检索有返回", f"{len(hits)} 条")

        query_vector = store.embed([query_text])[0]
        stored = store._collection.get(  # noqa: SLF001 - 冒烟脚本需要核对原始向量
            ids=[str(cid) for cid in created_chapter_ids], include=["embeddings"]
        )
        vector_by_id = {
            int(raw_id): [float(x) for x in vector]
            for raw_id, vector in zip(stored["ids"], stored["embeddings"])
        }
        manual = sorted(
            ((cid, cosine(query_vector, vec)) for cid, vec in vector_by_id.items()),
            key=lambda item: item[1],
            reverse=True,
        )

        checker.check(
            [cid for cid, _ in hits] == [cid for cid, _ in manual[: len(hits)]],
            "ChromaDB 排序与手工 cosine 排序一致",
            f"chroma={[cid for cid, _ in hits][:3]} manual={[cid for cid, _ in manual][:3]}",
        )

        top_chroma_sim = hits[0][1]
        top_manual_sim = manual[0][1]
        checker.check(
            abs(top_chroma_sim - top_manual_sim) < 1e-3,
            "相似度数值与 1 - cosine距离 对齐",
            f"chroma={top_chroma_sim:.4f} manual={top_manual_sim:.4f}",
        )

        best_id = manual[0][0]
        best_book = db.get_chapter(best_id)
        related = db.get_book(best_book["book_id"])
        checker.check(
            related is not None and "睡眠" in related["title"],
            "语义最相近的章节来自《睡眠科学》",
            f"命中《{related['title'] if related else '?'}》",
        )

        # ---------------------------------------------------------- 5. 检索融合
        banner("5. BM25 + 向量 RRF 融合召回")
        retriever = Retriever(db, vector_store=store, settings=settings)
        checker.check(retriever.last_degraded in (False, True), "retriever 构建成功")

        vector_only = retriever.search("脑子停不下来睡不着", top_k=5)
        checker.check(bool(vector_only), "语义查询能召回", f"{len(vector_only)} 条")
        sources = {source for hit in vector_only for source in hit.sources}
        checker.check("vector" in sources, "命中了向量通道", f"sources={sorted(sources)}")

        keyword_hits = retriever.search("认知反刍", top_k=5)
        keyword_sources = {source for hit in keyword_hits for source in hit.sources}
        checker.check("bm25" in keyword_sources, "关键词查询命中 BM25 通道",
                      f"sources={sorted(keyword_sources)}")
        checker.check(not retriever.last_degraded, "向量可用时未降级")

        both = [hit for hit in keyword_hits if len(hit.sources) >= 2]
        print(f"{INFO} 双通道同时命中的条目：{len(both)} 条"
              + (f"（{both[0].book_title}）" if both else "（本次无重叠，属正常）"))

        # 断链后不应再被图扩散带出。
        #
        # 注意：图扩散只给**非种子书**加成（种子书本身已有 base 分），而小语料下
        # `top_k*2` 的召回池很容易把所有书都变成种子。因此这里专门造一本与查询
        # 无关的「关联书」，并临时放大 graph_alpha 让书级命中排得进 top_k，
        # 从而能真实观测到「有边 -> 出现」「断链 -> 消失」。
        from dataclasses import replace

        sleep_book = next(bid for bid in created_book_ids
                          if "睡眠" in (db.get_book(bid) or {}).get("title", ""))
        related_book = db.create_book(f"{MARKER}绿植笔记", topic="生活")
        created_book_ids.append(related_book)
        related_chapter = db.add_chapter(
            related_book, 1, "浇水", "室内绿植需要散射光，浇水见干见湿，避免积水烂根。"
        )
        created_chapter_ids.append(related_chapter)
        store.upsert_chapters(
            [(related_chapter, "绿植笔记。室内绿植需要散射光，浇水见干见湿，避免积水烂根。")],
            [{"chapter_id": related_chapter}],
        )

        graph_settings = replace(settings, graph_alpha=5.0)
        graph_retriever = Retriever(db, vector_store=store, settings=graph_settings)
        probe = "入睡困难念头停不下来"

        db.upsert_link(sleep_book, related_book, weight=0.9, created_by="model")
        checker.check(
            db.neighbors(sleep_book)[0]["created_by"] == "model",
            "联想边记录了来源 created_by",
            db.neighbors(sleep_book)[0]["created_by"],
        )

        boost_before = graph_propagate(db, {sleep_book: 1.0}, damping=settings.graph_damping)
        checker.check(related_book in boost_before, "图扩散能把关联书带进候选",
                      f"boost={boost_before.get(related_book, 0):.3f}")

        hits_before = graph_retriever.search(probe, top_k=3)
        graph_hit = next((hit for hit in hits_before if hit.book_id == related_book), None)
        checker.check(
            graph_hit is not None and graph_hit.chapter_id is None
            and "graph" in graph_hit.sources,
            "关联书作为书级命中出现（graph 通道）",
            f"score={graph_hit.score:.5f}" if graph_hit else "未出现",
        )

        db.sever_link(sleep_book, related_book)
        boost_after = graph_propagate(db, {sleep_book: 1.0}, damping=settings.graph_damping)
        checker.check(related_book not in boost_after, "断链（is_severed=1）后不再扩散",
                      f"boost={boost_after.get(related_book, 0):.3f}")

        hits_after = graph_retriever.search(probe, top_k=3)
        checker.check(all(hit.book_id != related_book for hit in hits_after),
                      "断链后该关联书从结果中消失",
                      f"余下 {len(hits_after)} 条")

        # ---------------------------------------------------------- 6. 召回预算
        banner("6. 召回预算裁剪")
        budget = 60
        trimmed = fit_budget(keyword_hits, budget=budget)
        total_tokens = sum(approx_tokens(hit.chapter_summary) for hit in trimmed)
        checker.check(total_tokens <= budget or len(trimmed) <= 1,
                      f"fit_budget 把摘要压到 {budget} tokens 内",
                      f"剩余 {len(trimmed)} 条 / {total_tokens} tokens")

    finally:
        # ---------------------------------------------------------- 7. 清理
        banner("7. 清理测试数据")
        if args.keep:
            print(f"{INFO} --keep 已指定，保留测试数据（书 id={created_book_ids}）")
        else:
            try:
                if created_chapter_ids:
                    store.delete(created_chapter_ids)
            except Exception as exc:  # noqa: BLE001
                print(f"{FAIL} 清理向量失败：{exc}")
            for book_id in created_book_ids:
                db.conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
            db.conn.commit()

            books_now = db.count("books")
            checker.check(books_now == baseline_books, "书籍数已恢复基线",
                          f"{baseline_books} -> {books_now}")
            checker.check(db.count("chapters") == baseline_chapters, "章节数已恢复基线",
                          f"{baseline_chapters} -> {db.count('chapters')}")
            vectors_now = store.count()
            checker.check(vectors_now == baseline_vectors, "向量库计数已恢复基线",
                          f"{baseline_vectors} -> {vectors_now}")
        db.close()

    elapsed = time.perf_counter() - started_all
    print()
    print("=" * 74)
    print(f"通过 {checker.passed} 项，失败 {len(checker.failed)} 项，总耗时 {elapsed:.2f}s")
    if checker.failed:
        for label in checker.failed:
            print(f"  - {label}")
        return 1
    print("真机闭环通过：落盘、512 维向量、cosine 距离、BM25+向量 RRF 均正常。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())