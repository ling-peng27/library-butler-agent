"""临时冒烟脚本：验证 `.env` 真实配置能否打通阿里云百炼。

逐个角色（CHAT_MODEL / LITE_MODEL / SLEEP_MODEL）各打两类请求：
  1. 普通 chat 补全
  2. JSON 结构化输出（response_format=json_object + pydantic 校验）

用法：
    python scripts/smoke_models.py
    python scripts/smoke_models.py --json-only
    python scripts/smoke_models.py --roles chat,sleep

会真实消耗少量 token（每次 max_tokens 上限 32）。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # pragma: no cover
        pass

from pydantic import BaseModel, Field  # noqa: E402

from src.config import ConfigError, Settings, get_settings  # noqa: E402
from src.llm_client import LLMClient, LLMError  # noqa: E402


class TopicProbe(BaseModel):
    """模拟 Phase 2 话题判定的小 schema。"""

    relation: str = Field(description="same_topic / associative / unrelated")
    reason: str = Field(default="", description="不超过 20 字")


@dataclass
class Attempt:
    role: str
    model: str
    kind: str  # "chat" | "json"
    ok: bool
    elapsed: float
    detail: str
    tokens: int = 0


@dataclass
class Report:
    attempts: list[Attempt] = field(default_factory=list)

    def add(self, attempt: Attempt) -> None:
        self.attempts.append(attempt)

    @property
    def failed(self) -> list[Attempt]:
        return [item for item in self.attempts if not item.ok]

    def render(self) -> str:
        lines = [
            "",
            "=" * 78,
            f"{'角色':<6}{'模型':<14}{'类型':<7}{'结果':<8}{'耗时':>7}{'tokens':>8}  详情",
            "-" * 78,
        ]
        for item in self.attempts:
            status = "OK" if item.ok else "FAIL"
            detail = item.detail.replace("\n", " ")[:40]
            lines.append(
                f"{item.role:<6}{item.model:<14}{item.kind:<7}{status:<8}"
                f"{item.elapsed:>6.2f}s{item.tokens:>8}  {detail}"
            )
        lines.append("-" * 78)
        total = len(self.attempts)
        bad = len(self.failed)
        lines.append(f"合计 {total} 次请求：{total - bad} 成功 / {bad} 失败")
        return "\n".join(lines)


def probe_chat(client: LLMClient, role: str, model: str, report: Report) -> None:
    started = time.perf_counter()
    try:
        result = client.chat(
            [{"role": "user", "content": "回复四个字：冒烟通过"}],
            role=role,
            temperature=0.0,
            max_tokens=32,
        )
        report.add(
            Attempt(
                role=role,
                model=result.model or model,
                kind="chat",
                ok=True,
                elapsed=time.perf_counter() - started,
                detail=result.text.strip()[:40],
                tokens=result.total_tokens,
            )
        )
    except LLMError as exc:
        report.add(
            Attempt(
                role=role,
                model=model,
                kind="chat",
                ok=False,
                elapsed=time.perf_counter() - started,
                detail=_short_error(exc),
            )
        )


def probe_json(client: LLMClient, role: str, model: str, report: Report) -> None:
    started = time.perf_counter()
    try:
        probe = client.chat_json(
            [
                {
                    "role": "user",
                    "content": (
                        "用户在问睡眠问题，上一轮在聊健身饮食。"
                        "判断本轮与此前话题的关系，返回 relation 与 reason。"
                    ),
                }
            ],
            TopicProbe,
            role=role,
            temperature=0.0,
            max_tokens=64,
        )
        report.add(
            Attempt(
                role=role,
                model=model,
                kind="json",
                ok=True,
                elapsed=time.perf_counter() - started,
                detail=f"relation={probe.relation}",
                tokens=client.last_usage.get("total_tokens", 0),
            )
        )
    except LLMError as exc:
        report.add(
            Attempt(
                role=role,
                model=model,
                kind="json",
                ok=False,
                elapsed=time.perf_counter() - started,
                detail=_short_error(exc),
            )
        )


def _short_error(exc: BaseException) -> str:
    text = str(exc)
    if "429" in text:
        return "429 限流（账号配额）"
    if "401" in text or "invalid_api_key" in text:
        return "401 密钥无效"
    if "404" in text:
        return "404 模型名不存在"
    return text.split("\n")[0][:60]


def main() -> int:
    parser = argparse.ArgumentParser(description="百炼真实配置冒烟")
    parser.add_argument(
        "--roles",
        default="chat,lite,sleep",
        help="要探测的角色，逗号分隔（默认全部）",
    )
    parser.add_argument("--json-only", action="store_true", help="只测 JSON 输出")
    args = parser.parse_args()

    try:
        settings: Settings = get_settings()
    except ConfigError as exc:
        print(f"[FAIL] 配置读取失败：{exc}")
        return 2

    print("=" * 78)
    print("百炼真实配置冒烟")
    print("=" * 78)
    print(f"base_url = {settings.llm_base_url}")
    print(f"api_key  = {settings.llm_api_key[:7]}...{settings.llm_api_key[-4:]}")
    print(f"timeout  = {settings.llm_timeout}s, max_retries = {settings.llm_max_retries}")

    try:
        client = LLMClient(settings=settings)
    except LLMError as exc:
        print(f"[FAIL] 客户端构建失败：{exc}")
        return 2

    roles = [item.strip() for item in args.roles.split(",") if item.strip()]
    report = Report()

    for role in roles:
        try:
            model = settings.model_for(role)
        except ConfigError as exc:
            print(f"[SKIP] {exc}")
            continue
        print(f"\n>>> 探测 {role} → {model}")
        if not args.json_only:
            probe_chat(client, role, model, report)
            print(f"    chat: {'OK' if report.attempts[-1].ok else 'FAIL'}")
            time.sleep(1.0)
        probe_json(client, role, model, report)
        print(f"    json: {'OK' if report.attempts[-1].ok else 'FAIL'}")
        time.sleep(1.0)

    print(report.render())

    failed = report.failed
    if failed:
        print("\n诊断建议：")
        if any("429" in item.detail for item in failed):
            bad_models = sorted({item.model for item in failed if "429" in item.detail})
            print(f"  · {', '.join(bad_models)} 被限流，多为账号配额/未开通，换模型或稍后重试")
            print("  · 可把 .env 里对应的 *_MODEL 换成已验证可用的 qwen-plus / qwen-max")
        if any("401" in item.detail for item in failed):
            print("  · 检查 LLM_API_KEY 是否正确、是否复制了多余空格")
        if any("404" in item.detail for item in failed):
            print("  · 模型名在该账号不可用，请核对百炼控制台的模型列表")
        return 1

    print("\n全部通过：.env 密钥与 OpenAI 兼容格式真实可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())