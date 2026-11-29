"""pytest 公共夹具：隔离环境变量、临时数据库、假向量库。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import pytest

# 保证 `import src.*` 可用（pytest.ini 里也有 pythonpath = .）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config, db as db_module  # noqa: E402

BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _set_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-dashscope")
    monkeypatch.setenv("LLM_BASE_URL", BASE_URL)
    monkeypatch.setenv("CHAT_MODEL", "qwen-plus")
    monkeypatch.setenv("SLEEP_MODEL", "qwen-max")
    monkeypatch.setenv("LITE_MODEL", "qwen-turbo")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "data" / "library.db"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "data" / "chroma_db"))


@pytest.fixture
def settings(tmp_path, monkeypatch) -> config.Settings:
    _set_env(monkeypatch, tmp_path)
    config.reset_settings()
    yield config.load_settings()
    config.reset_settings()


@pytest.fixture
def db(tmp_path) -> db_module.LibraryDB:
    instance = db_module.LibraryDB(tmp_path / "library.db")
    yield instance
    instance.close()


# ---------------------------------------------------------------- 假向量库

class FakeVectorStore:
    """可控制的向量库替身：预先给定 `{chapter_id: 相似度}`。"""

    def __init__(self, scores: dict[int, float] | None = None) -> None:
        self.scores = dict(scores or {})
        self.is_ready = True
        self.calls: list[tuple[str, int]] = []

    @property
    def available(self) -> bool:
        return self.is_ready

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        self.calls.append((query, top_k))
        ranked = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]


@pytest.fixture
def fake_vector_store() -> FakeVectorStore:
    return FakeVectorStore()


# ---------------------------------------------------------------- 假 OpenAI 客户端

def make_response(
    text: str | None = None,
    tool_calls: Iterable[Any] | None = None,
    model: str = "qwen-plus",
    usage: dict[str, int] | None = None,
) -> SimpleNamespace:
    """构造与 OpenAI SDK 响应结构一致的最小对象。"""
    message = SimpleNamespace(content=text, tool_calls=list(tool_calls or []))
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")
    usage_obj = SimpleNamespace(
        prompt_tokens=(usage or {}).get("prompt_tokens", 10),
        completion_tokens=(usage or {}).get("completion_tokens", 5),
        total_tokens=(usage or {}).get("total_tokens", 15),
    )
    return SimpleNamespace(choices=[choice], model=model, usage=usage_obj)


def make_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


class FakeCompletions:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("假客户端脚本已耗尽，用例应提供更多响应")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeOpenAI:
    """只实现 `chat.completions.create` 的假客户端。"""

    def __init__(self, script: list[Any]) -> None:
        self.completions = FakeCompletions(script)
        self.chat = SimpleNamespace(completions=self.completions)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.completions.calls