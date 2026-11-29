"""LLM 接入层测试：模型分层、工具调用（OpenAI 格式）、JSON 输出、重试。

全部使用假客户端，不联网、不需要安装 openai 包。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import FakeOpenAI, make_response, make_tool_call  # noqa: E402

from src import llm_client as llm  # noqa: E402


class BookMeta(BaseModel):
    title: str
    topics: list[str] = []


def build(settings, script):
    fake = FakeOpenAI(script)
    return llm.LLMClient(settings=settings, client=fake), fake


# ---------------------------------------------------------------- 基础补全

def test_chat_basic(settings) -> None:
    client, fake = build(settings, [make_response("你好，我是管家。")])
    result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "你好，我是管家。"
    assert result.model == "qwen-plus"
    assert result.total_tokens == 15
    assert fake.calls[0]["model"] == "qwen-plus"
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert "response_format" not in fake.calls[0]


@pytest.mark.parametrize(
    ("role", "expected"),
    [("chat", "qwen-plus"), ("sleep", "qwen-max"), ("lite", "qwen-turbo")],
)
def test_model_role_routing(settings, role: str, expected: str) -> None:
    client, fake = build(settings, [make_response("ok")])
    client.chat([{"role": "user", "content": "x"}], role=role)
    assert fake.calls[0]["model"] == expected


def test_unknown_role_raises_llm_error(settings) -> None:
    client, _ = build(settings, [make_response("ok")])
    with pytest.raises(llm.LLMError):
        client.chat([{"role": "user", "content": "x"}], role="nope")


def test_tools_are_forwarded_in_openai_format(settings) -> None:
    tool = llm.make_tool(
        "open_book", "翻书", {"properties": {"book_id": {"type": "integer"}}}, ["book_id"]
    )
    client, fake = build(settings, [make_response("ok")])
    client.chat([{"role": "user", "content": "x"}], tools=[tool])

    sent = fake.calls[0]
    assert sent["tools"][0]["type"] == "function"
    assert sent["tools"][0]["function"]["name"] == "open_book"
    assert sent["tools"][0]["function"]["parameters"]["required"] == ["book_id"]
    assert sent["tool_choice"] == "auto"


# ---------------------------------------------------------------- 工具调用解析

def test_tool_call_arguments_parsed(settings) -> None:
    script = [make_response(tool_calls=[make_tool_call("call_1", "open_book", '{"book_id": 3}')])]
    client, _ = build(settings, script)
    result = client.chat([{"role": "user", "content": "翻第三本"}])

    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.name == "open_book"
    assert call.arguments == {"book_id": 3}
    assert call.parse_error is None


def test_invalid_tool_arguments_marked(settings) -> None:
    script = [make_response(tool_calls=[make_tool_call("call_1", "open_book", "not-json")])]
    client, _ = build(settings, script)
    result = client.chat([{"role": "user", "content": "x"}])

    assert result.tool_calls[0].arguments == {}
    assert result.tool_calls[0].parse_error


# ---------------------------------------------------------------- JSON 输出

def test_chat_json_strips_fences_and_validates(settings) -> None:
    payload = '```json\n{"title": "睡眠", "topics": ["健康"]}\n```'
    client, fake = build(settings, [make_response(payload)])
    meta = client.chat_json([{"role": "user", "content": "总结这本书"}], BookMeta)

    assert meta.title == "睡眠"
    assert meta.topics == ["健康"]
    sent = fake.calls[0]
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["messages"][0]["role"] == "system"
    assert "JSON Schema" in sent["messages"][0]["content"]


def test_chat_json_keeps_existing_system_message(settings) -> None:
    client, fake = build(settings, [make_response('{"title": "x"}')])
    client.chat_json(
        [{"role": "system", "content": "你是管家"}, {"role": "user", "content": "总结"}], BookMeta
    )
    messages = fake.calls[0]["messages"]
    assert len(messages) == 2
    assert messages[0]["content"].startswith("你是管家")
    assert "JSON Schema" in messages[0]["content"]


def test_chat_json_repair_retry(settings) -> None:
    script = [make_response("这不是 JSON"), make_response('{"title": "修复后"}')]
    client, fake = build(settings, script)
    meta = client.chat_json([{"role": "user", "content": "总结"}], BookMeta)

    assert meta.title == "修复后"
    assert len(fake.calls) == 2
    repair_messages = fake.calls[1]["messages"]
    assert repair_messages[-1]["role"] == "user"
    assert "未通过" in repair_messages[-1]["content"]


def test_chat_json_failure_raises(settings) -> None:
    script = [make_response("bad"), make_response("still bad")]
    client, _ = build(settings, script)
    with pytest.raises(llm.LLMJSONError) as excinfo:
        client.chat_json([{"role": "user", "content": "总结"}], BookMeta)
    assert excinfo.value.schema == "BookMeta"
    assert excinfo.value.text == "still bad"


# ---------------------------------------------------------------- 工具循环

def test_chat_with_tools_full_loop(settings) -> None:
    script = [
        make_response(tool_calls=[make_tool_call("call_1", "open_book", '{"book_id": 1}')]),
        make_response("读完了，你想聊哪一段？"),
    ]
    client, fake = build(settings, script)
    seen: list[tuple[str, dict]] = []

    def router(name: str, args: dict) -> str:
        seen.append((name, args))
        return "第一章：睡眠与情绪"

    result = client.chat_with_tools(
        [{"role": "user", "content": "翻翻讲睡眠的那本"}],
        [llm.make_tool("open_book", "翻书")],
        router,
    )

    assert seen == [("open_book", {"book_id": 1})]
    assert result.text == "读完了，你想聊哪一段？"
    assert len(fake.calls) == 2

    second_round = fake.calls[1]["messages"]
    assistant = [m for m in second_round if m["role"] == "assistant"][0]
    assert assistant["tool_calls"][0]["function"]["name"] == "open_book"
    tool_message = [m for m in second_round if m["role"] == "tool"][0]
    assert tool_message["tool_call_id"] == "call_1"
    assert tool_message["content"] == "第一章：睡眠与情绪"
    assert result.messages == second_round


def test_chat_with_tools_router_error_is_fed_back(settings) -> None:
    script = [
        make_response(tool_calls=[make_tool_call("call_1", "open_book", '{"book_id": 9}')]),
        make_response("抱歉，没找到这本书。"),
    ]
    client, fake = build(settings, script)

    def router(name: str, args: dict) -> str:
        raise KeyError("no such book")

    result = client.chat_with_tools(
        [{"role": "user", "content": "x"}], [llm.make_tool("open_book", "翻书")], router
    )
    assert result.text.startswith("抱歉")
    tool_message = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "执行失败" in tool_message["content"]


def test_chat_with_tools_bad_arguments_skip_router(settings) -> None:
    script = [
        make_response(tool_calls=[make_tool_call("call_1", "open_book", "{oops")]),
        make_response("我重新组织一下。"),
    ]
    client, fake = build(settings, script)
    called: list[str] = []

    def router(name: str, args: dict) -> str:
        called.append(name)
        return "should not happen"

    client.chat_with_tools(
        [{"role": "user", "content": "x"}], [llm.make_tool("open_book", "翻书")], router
    )
    assert called == []
    tool_message = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "工具参数无效" in tool_message["content"]


def test_chat_with_tools_max_rounds(settings) -> None:
    loop_response = lambda: make_response(  # noqa: E731
        tool_calls=[make_tool_call("call_1", "open_book", "{}")]
    )
    client, _ = build(settings, [loop_response(), loop_response()])
    with pytest.raises(llm.LLMToolError):
        client.chat_with_tools(
            [{"role": "user", "content": "x"}],
            [llm.make_tool("open_book", "翻书")],
            lambda name, args: "again",
            max_rounds=2,
        )


# ---------------------------------------------------------------- 健壮性

class RateLimitError(Exception):
    """名字与 SDK 的 RateLimitError 一致，用于触发退避重试。"""


def test_retryable_error_is_retried(settings, monkeypatch) -> None:
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    client, fake = build(settings, [RateLimitError("429"), make_response("终于好了")])
    client.settings = replace(settings, llm_max_retries=1)

    result = client.chat([{"role": "user", "content": "x"}])
    assert result.text == "终于好了"
    assert len(fake.calls) == 2


def test_retry_exhausted_raises_llm_error(settings, monkeypatch) -> None:
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    client, _ = build(settings, [RateLimitError("429"), RateLimitError("429")])
    client.settings = replace(settings, llm_max_retries=1)

    with pytest.raises(llm.LLMError, match="失败"):
        client.chat([{"role": "user", "content": "x"}])


def test_non_retryable_error_wrapped(settings) -> None:
    client, fake = build(settings, [ValueError("bad request")])
    with pytest.raises(llm.LLMError):
        client.chat([{"role": "user", "content": "x"}])
    assert len(fake.calls) == 1


def test_injected_client_does_not_need_openai(settings, monkeypatch) -> None:
    monkeypatch.setattr(llm, "OpenAI", None)
    client, fake = build(settings, [make_response("ok")])
    assert client.chat([{"role": "user", "content": "x"}]).text == "ok"


def test_make_tool_shape() -> None:
    tool = llm.make_tool("t", "desc")
    assert tool["type"] == "function"
    assert tool["function"]["parameters"] == {"type": "object", "properties": {}}


def test_no_google_genai_imports() -> None:
    """蓝图约束：LLM 接入层不得出现 google-genai 依赖。"""
    source = Path(llm.__file__).read_text(encoding="utf-8")
    for banned in ("google.genai", "google_genai", "genai.Client", "response_schema"):
        assert banned not in source