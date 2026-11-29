"""LLM 接入层：阿里云百炼（OpenAI 兼容接口）统一封装。

* 客户端：`OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)`
* 模型分层：`role` 取 `chat` / `sleep` / `lite`，实际模型名由 `Settings` 解析
* 工具调用：OpenAI Function Calling 格式（`tools=[{"type":"function",...}]`）
* 结构化输出：`response_format={"type": "json_object"}` + pydantic 校验

本模块**没有**任何 google-genai 依赖；缺少 `openai` 包时仅在实例化时报错，
方便单元测试注入假客户端。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence, TypeVar

from pydantic import BaseModel, ValidationError

from .config import ConfigError, Settings, get_settings

try:  # pragma: no cover - 依赖探测
    from openai import OpenAI  # type: ignore[import-not-found]

    HAS_OPENAI = True
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]
    HAS_OPENAI = False

ModelT = TypeVar("ModelT", bound=BaseModel)

#: 需要退避重试的 SDK 异常类名（按名字匹配，兼容不同 SDK 版本）
_RETRYABLE_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "RateLimitError",
    "InternalServerError",
    "ServiceUnavailableError",
    "TryAgain",
}


# ---------------------------------------------------------------- 数据结构

class LLMError(RuntimeError):
    """LLM 调用失败的统一基类。"""


class LLMJSONError(LLMError):
    """JSON 输出无法通过 schema 校验。"""

    def __init__(self, message: str, *, schema: str = "", text: str = "") -> None:
        super().__init__(message)
        self.schema = schema
        self.text = text


class LLMToolError(LLMError):
    """工具调用流程异常（超过轮次上限等）。"""


@dataclass
class ToolCall:
    """模型请求的一次工具调用。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class LLMResult:
    """一次（或一轮）对话的归一化结果。"""

    text: str
    model: str
    role: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    messages: list[dict[str, Any]] | None = None
    raw: Any = None
    #: 本轮全部的工具调用（跨多轮累计，`tool_calls` 只保留最后一轮）
    tool_trace: list[ToolCall] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.text) or bool(self.tool_calls)

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_tokens", 0))


# ---------------------------------------------------------------- 工具定义

def make_tool(
    name: str,
    description: str,
    parameters: Mapping[str, Any] | None = None,
    required: Sequence[str] | None = None,
) -> dict[str, Any]:
    """构造 OpenAI Function Calling 的工具声明。"""
    schema: dict[str, Any] = dict(parameters or {})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    if required:
        schema["required"] = list(required)
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


def _strip_fences(text: str) -> str:
    """去掉模型偶尔包裹的 ```json ... ``` 围栏。"""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped[3:]
        if stripped[:4].lower() == "json":
            stripped = stripped[4:]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
    return stripped.strip()


def _json_instruction(schema: type[BaseModel]) -> str:
    try:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    except Exception:  # pragma: no cover - 极端自定义 schema
        schema_json = "{}"
    return (
        "你必须只输出一个合法的 JSON 对象，不要输出任何解释文字，"
        "不要使用 markdown 代码块围栏。\n"
        f"JSON 必须满足以下 JSON Schema：{schema_json}"
    )


def _is_retryable(exc: BaseException) -> bool:
    return any(cls.__name__ in _RETRYABLE_NAMES for cls in type(exc).__mro__)


def _usage_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return {}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, int):
            out[key] = value
    if not out and isinstance(usage, Mapping):  # pragma: no cover - 假客户端
        out = {str(k): int(v) for k, v in usage.items() if isinstance(v, int)}
    return out


# ---------------------------------------------------------------- 客户端

class LLMClient:
    """百炼 OpenAI 兼容接口的轻量封装。

    Parameters
    ----------
    settings:
        配置对象，缺省走 `get_settings()`。
    client:
        可注入的 OpenAI 客户端（单元测试用假实现），注入时不再要求安装 `openai`。
    """

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            if OpenAI is None:  # pragma: no cover - 依赖缺失路径
                raise LLMError(
                    "未安装 openai SDK。请执行 `pip install -r requirements.txt` 后再运行。"
                )
            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout,
                max_retries=self.settings.llm_max_retries,
            )
        self.last_usage: dict[str, int] = {}

    # ------------------------------------------------------------ 内部

    def resolve_model(self, role: str) -> str:
        try:
            return self.settings.model_for(role)
        except ConfigError as exc:
            raise LLMError(str(exc)) from exc

    def _create(self, model: str, messages: list[dict[str, Any]], **params: Any) -> Any:
        """带退避重试的底层调用。"""
        attempts = max(0, int(self.settings.llm_max_retries)) + 1
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                return self._client.chat.completions.create(
                    model=model, messages=messages, **params
                )
            except Exception as exc:  # noqa: BLE001 - 统一转 LLMError
                last_exc = exc
                if not _is_retryable(exc) or attempt == attempts - 1:
                    break
                time.sleep(min(8.0, 0.5 * (2**attempt)))
        raise LLMError(f"调用模型 {model} 失败：{last_exc}") from last_exc

    @staticmethod
    def _parse_tool_calls(message: Any) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for raw in getattr(message, "tool_calls", None) or []:
            function = getattr(raw, "function", None)
            name = getattr(function, "name", "") or ""
            raw_args = getattr(function, "arguments", "") or ""
            arguments: dict[str, Any] = {}
            parse_error: str | None = None
            if raw_args:
                try:
                    decoded = json.loads(raw_args)
                    if isinstance(decoded, dict):
                        arguments = decoded
                    else:
                        parse_error = f"工具参数不是 JSON 对象：{type(decoded).__name__}"
                except json.JSONDecodeError as exc:
                    parse_error = f"工具参数 JSON 解析失败：{exc}"
            calls.append(
                ToolCall(
                    id=getattr(raw, "id", "") or "",
                    name=name,
                    arguments=arguments,
                    raw_arguments=raw_args,
                    parse_error=parse_error,
                )
            )
        return calls

    def _to_result(self, response: Any, *, role: str, model: str) -> LLMResult:
        choice = response.choices[0]
        message = choice.message
        text = getattr(message, "content", None) or ""
        usage = _usage_dict(getattr(response, "usage", None))
        self.last_usage = usage
        return LLMResult(
            text=text,
            model=getattr(response, "model", model) or model,
            role=role,
            tool_calls=self._parse_tool_calls(message),
            finish_reason=getattr(choice, "finish_reason", None),
            usage=usage,
            raw=response,
        )

    # ------------------------------------------------------------ 公开 API

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        role: str = "chat",
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> LLMResult:
        """单轮补全。"""
        model = self.resolve_model(role)
        payload = [dict(message) for message in messages]
        params: dict[str, Any] = {"temperature": temperature}
        if max_tokens:
            params["max_tokens"] = int(max_tokens)
        if tools:
            params["tools"] = list(tools)
            params["tool_choice"] = tool_choice or "auto"
        if response_format:
            params["response_format"] = dict(response_format)
        params.update(extra)

        response = self._create(model, payload, **params)
        return self._to_result(response, role=role, model=model)

    def chat_json(
        self,
        messages: Sequence[Mapping[str, Any]],
        schema: type[ModelT],
        *,
        role: str = "chat",
        temperature: float = 0.2,
        max_tokens: int | None = None,
        max_attempts: int = 2,
    ) -> ModelT:
        """要求模型输出 JSON 并用 pydantic schema 校验（失败自动修复重试一次）。"""
        model = self.resolve_model(role)
        payload = [dict(message) for message in messages]
        instruction = _json_instruction(schema)
        if payload and payload[0].get("role") == "system":
            payload[0]["content"] = f"{payload[0].get('content', '')}\n\n{instruction}".strip()
        else:
            payload.insert(0, {"role": "system", "content": instruction})

        last_error: Exception | None = None
        last_text = ""
        for attempt in range(max(1, int(max_attempts))):
            response = self._create(
                model,
                payload,
                temperature=temperature,
                **({"max_tokens": int(max_tokens)} if max_tokens else {}),
                **{"response_format": {"type": "json_object"}},
            )
            result = self._to_result(response, role=role, model=model)
            last_text = result.text
            candidate = _strip_fences(result.text)
            try:
                return schema.model_validate_json(candidate)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                if attempt + 1 >= max_attempts:
                    break
                payload.append({"role": "assistant", "content": result.text})
                payload.append(
                    {
                        "role": "user",
                        "content": (
                            "上面的输出未通过 JSON Schema 校验，错误如下：\n"
                            f"{exc}\n请重新只输出修正后的 JSON 对象。"
                        ),
                    }
                )
        raise LLMJSONError(
            f"模型输出无法解析为 {schema.__name__}：{last_error}",
            schema=schema.__name__,
            text=last_text,
        )

    def chat_with_tools(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        tool_router: Callable[[str, dict[str, Any]], Any],
        *,
        role: str = "chat",
        temperature: float = 0.7,
        max_tokens: int | None = None,
        max_rounds: int = 6,
    ) -> LLMResult:
        """标准 Function Calling 循环，直到模型不再请求工具。

        `tool_router(name, arguments)` 的返回值会被 `str()` 后作为 tool 消息内容回填。
        """
        model = self.resolve_model(role)
        payload = [dict(message) for message in messages]
        usage_total: dict[str, int] = {}
        trace: list[ToolCall] = []

        for _ in range(max(1, int(max_rounds))):
            response = self._create(
                model,
                payload,
                temperature=temperature,
                tools=list(tools),
                tool_choice="auto",
                **({"max_tokens": int(max_tokens)} if max_tokens else {}),
            )
            result = self._to_result(response, role=role, model=model)
            for key, value in result.usage.items():
                usage_total[key] = usage_total.get(key, 0) + value

            if not result.tool_calls:
                result.usage = usage_total
                result.messages = payload
                result.tool_trace = trace
                return result

            trace.extend(result.tool_calls)

            # assistant 消息必须原样回填（含 tool_calls），否则下一轮会 400
            payload.append(
                {
                    "role": "assistant",
                    "content": result.text or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.raw_arguments},
                        }
                        for call in result.tool_calls
                    ],
                }
            )

            for call in result.tool_calls:
                if call.parse_error:
                    content = f"工具参数无效：{call.parse_error}"
                else:
                    try:
                        content = str(tool_router(call.name, call.arguments))
                    except Exception as exc:  # noqa: BLE001 - 工具异常要回填给模型
                        content = f"工具 `{call.name}` 执行失败：{exc}"
                payload.append({"role": "tool", "tool_call_id": call.id, "content": content})

        raise LLMToolError(f"工具调用超过 {max_rounds} 轮仍未收敛，已中止以避免死循环。")