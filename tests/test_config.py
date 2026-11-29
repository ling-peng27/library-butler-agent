"""配置层测试：`.env` 契约、模型分层、异常提示。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src import config


def test_reads_required_values(settings: config.Settings) -> None:
    assert settings.llm_api_key == "sk-test-dashscope"
    assert settings.llm_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert settings.chat_model == "qwen-plus"
    assert settings.sleep_model == "qwen-max"
    assert settings.lite_model == "qwen-turbo"


def test_model_role_mapping(settings: config.Settings) -> None:
    assert settings.model_for("chat") == "qwen-plus"
    assert settings.model_for("sleep") == "qwen-max"
    assert settings.model_for("lite") == "qwen-turbo"


def test_unknown_role_raises(settings: config.Settings) -> None:
    with pytest.raises(config.ConfigError) as excinfo:
        settings.model_for("gpt-4")
    assert "chat" in str(excinfo.value)


def test_missing_api_key_raises(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setenv("CHAT_MODEL", "qwen-plus")
    monkeypatch.setenv("SLEEP_MODEL", "qwen-max")
    monkeypatch.setenv("LITE_MODEL", "qwen-turbo")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(config.ConfigError) as excinfo:
        config.load_settings(env_file=tmp_path / "absent.env")
    assert "LLM_API_KEY" in str(excinfo.value)


def test_missing_model_raises(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-x")
    monkeypatch.setenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setenv("CHAT_MODEL", "qwen-plus")
    monkeypatch.setenv("SLEEP_MODEL", "qwen-max")
    monkeypatch.delenv("LITE_MODEL", raising=False)
    with pytest.raises(config.ConfigError) as excinfo:
        config.load_settings(env_file=tmp_path / "absent.env")
    assert "LITE_MODEL" in str(excinfo.value)


def test_rejects_openai_official_endpoint(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-x")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("CHAT_MODEL", "qwen-plus")
    monkeypatch.setenv("SLEEP_MODEL", "qwen-max")
    monkeypatch.setenv("LITE_MODEL", "qwen-turbo")
    with pytest.raises(config.ConfigError) as excinfo:
        config.load_settings(env_file=tmp_path / "absent.env")
    assert "百炼" in str(excinfo.value)


def test_graph_defaults(settings: config.Settings) -> None:
    assert settings.graph_hop_limit == 1
    assert 0.0 < settings.graph_backward_factor <= 1.0
    assert 0.0 <= settings.graph_alpha <= 1.0
    assert 0.0 < settings.graph_damping <= 1.0
    assert settings.rrf_k > 0


def test_phase2_phase3_defaults(settings: config.Settings) -> None:
    """Phase 2/3 业务参数默认值（DESIGN.md §9）。"""
    assert settings.book_timeout_hours == 2.0
    assert settings.recall_token_budget == 2000
    assert settings.strategy_max_chars == 800
    assert settings.sever_threshold == 3


def test_singleton_cache_and_reset(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-dashscope")
    monkeypatch.setenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setenv("CHAT_MODEL", "qwen-plus")
    monkeypatch.setenv("SLEEP_MODEL", "qwen-max")
    monkeypatch.setenv("LITE_MODEL", "qwen-turbo")
    config.reset_settings()
    first = config.get_settings()
    assert config.get_settings() is first
    config.reset_settings()
    assert config.get_settings() is not first
    config.reset_settings()


def test_project_env_file_contract() -> None:
    """仓库内 .env（若存在）必须包含 DESIGN.md 第 3 节约定的键。"""
    env_path = Path(config.PROJECT_ROOT) / ".env"
    if not env_path.exists():
        pytest.skip(".env 不存在（可能尚未配置密钥）")
    text = env_path.read_text(encoding="utf-8")
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "CHAT_MODEL", "SLEEP_MODEL", "LITE_MODEL"):
        assert f"{key}=" in text, f".env 缺少 {key}"
    assert "dashscope.aliyuncs.com" in text