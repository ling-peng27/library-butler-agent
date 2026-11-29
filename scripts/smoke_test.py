"""Phase 1 联调脚本：验证 `.env` 配置能把真实请求打到阿里云百炼。

用法：
    python scripts/smoke_test.py          # 只做本地自检（不联网）
    python scripts/smoke_test.py --live   # 额外发起 3 次真实 LLM 调用

不做 --live 时不会消耗任何 token。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Windows 控制台默认 GBK，强制 UTF-8 以免中文输出乱码
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # pragma: no cover
        pass

from pydantic import BaseModel  # noqa: E402

from src.config import ConfigError, get_settings  # noqa: E402
from src.db import LibraryDB  # noqa: E402
from src.llm_client import LLMClient, LLMError, LLMToolError, make_tool  # noqa: E402
from src.retriever import Retriever  # noqa: E402

OK = "[OK]"
FAIL = "[FAIL]"


def check_local() -> bool:
    """离线自检：配置、存储、检索全部用本地实现。"""
    passed = True

    try:
        settings = get_settings()
        print(f"{OK} 配置读取：{settings.chat_model} / {settings.sleep_model} / {settings.lite_model}")
        print(f"      base_url = {settings.llm_base_url}")
        print(f"      api_key  = {settings.llm_api_key[:7]}...{settings.llm_api_key[-4:]}")
    except ConfigError as exc:
        print(f"{FAIL} 配置读取失败：{exc}")
        return False

    try:
        db = LibraryDB(":memory:")
        book_id = db.create_book("睡眠科学", topic="健康", summary="睡眠相关")
        db.add_chapter(book_id, 1, "睡眠质量", "如何提高深度睡眠的质量，减少夜间觉醒。")
        other = db.create_book("跑步习惯", topic="运动")
        db.add_chapter(other, 1, "训练计划", "每周三次有氧跑步。")
        db.upsert_link(book_id, other, weight=0.8)

        hits = db.search_bm25("睡眠质量", limit=3)
        assert hits, "BM25 未命中"
        print(f"{OK} SQLite FTS5 + jieba：命中 {len(hits)} 条，首条 = {hits[0]['book_title']}")

        retriever = Retriever(db, vector_store=None, settings=settings)
        merged = retriever.search("睡眠", top_k=5)
        print(f"{OK} 混合检索（无向量库，已降级）：{len(merged)} 条")
        for hit in merged:
            print(f"      {hit.score:.4f}  [{hit.source}] {hit.book_title}")
        db.close()
    except Exception as exc:  # noqa: BLE001
        print(f"{FAIL} 存储/检索自检失败：{exc}")
        passed = False

    try:
        import chromadb  # noqa: F401

        print(f"{OK} chromadb 已安装")
    except Exception:
        print("[SKIP] chromadb 未安装（检索会降级为纯 BM25，不影响 Phase 1）")

    try:
        import sentence_transformers  # noqa: F401

        print(f"{OK} sentence-transformers 已安装")
    except Exception:
        print("[SKIP] sentence-transformers 未安装（同上）")

    return passed


class BookDigest(BaseModel):
    title: str
    keywords: list[str] = []


def check_live() -> bool:
    """真实调用百炼（消耗少量 token）。返回是否三项全绿。"""
    settings = get_settings()
    failures: list[str] = []
    try:
        client = LLMClient(settings=settings)
    except LLMError as exc:
        print(f"{FAIL} 客户端构建失败：{exc}")
        return False

    # 1) 基础对话
    try:
        result = client.chat(
            [{"role": "user", "content": "只回复两个字：收到"}],
            role="chat",
            max_tokens=16,
            temperature=0.0,
        )
        print(f"{OK} chat 调用成功（{result.model}）：{result.text.strip()!r}")
        print(f"      usage = {result.usage}")
    except LLMError as exc:
        failures.append("chat")
        print(f"{FAIL} chat 调用失败：{exc}")
        print("      请检查 .env 中的 LLM_API_KEY 是否有效、是否已开通百炼。")
        return False

    # 2) JSON 结构化输出
    try:
        digest = client.chat_json(
            [{"role": "user", "content": "为《深度睡眠指南》提取标题和 3 个关键词"}],
            BookDigest,
            role="lite",
        )
        print(f"{OK} chat_json 调用成功：{json.dumps(digest.model_dump(), ensure_ascii=False)}")
    except LLMError as exc:
        failures.append("chat_json")
        print(f"{FAIL} chat_json 调用失败：{exc}")
        if "429" in str(exc):
            print("      429 是账号侧限流（RPM/QPS），不是代码问题。稍后重跑或换 CHAT_MODEL 即可。")

    # 3) 工具调用
    def router(name: str, args: dict) -> str:
        print(f"      -> 工具被调用：{name}({args})")
        return "第一章：入睡困难的三个成因。"

    tools = [
        make_tool(
            "open_book",
            "按书 id 翻书并读取章节原文",
            {"properties": {"book_id": {"type": "integer", "description": "书 id"}}},
            ["book_id"],
        )
    ]
    try:
        result = client.chat_with_tools(
            [{"role": "user", "content": "帮我翻一下第 1 本书，看看第一章讲了什么"}],
            tools,
            router,
            role="chat",
            max_rounds=4,
        )
        print(f"{OK} chat_with_tools 调用成功：{result.text.strip()[:80]!r}")
    except LLMToolError as exc:
        failures.append("chat_with_tools")
        print(f"{FAIL} 工具调用未收敛：{exc}")
    except LLMError as exc:
        failures.append("chat_with_tools")
        print(f"{FAIL} 工具调用失败：{exc}")

    return not failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 自检")
    parser.add_argument("--live", action="store_true", help="发起真实 LLM 调用（消耗 token）")
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 1 本地自检")
    print("=" * 60)
    ok = check_local()

    if args.live:
        print()
        print("=" * 60)
        print("百炼联调（真实请求）")
        print("=" * 60)
        ok = check_live() and ok

    print()
    print("结果：" + ("全部通过" if ok else "存在失败项，请查看上面的 [FAIL]"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())