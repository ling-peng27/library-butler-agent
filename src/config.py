"""配置层。

统一从 `.env` / 环境变量读取所有运行参数。**其它模块禁止直接访问 os.environ**，
一律通过 `get_settings()` 拿到的 `Settings` 对象取值，保证模型名与密钥只有一处来源。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

#: 阿里云百炼 OpenAI 兼容端点
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

#: 代码内部使用的模型角色名
MODEL_ROLES = ("chat", "sleep", "lite")


class ConfigError(RuntimeError):
    """缺少必需环境变量，或取值非法。"""


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"缺少必需环境变量 `{name}`。请在 {ENV_FILE} 中配置，"
            f"参考 DESIGN.md 第 3 节的变量契约。"
        )
    return value


def _optional(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _number(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:  # pragma: no cover - 仅在用户手改 .env 出错时触发
        raise ConfigError(f"环境变量 `{name}` 必须是数字，当前值：{raw!r}") from exc


def _integer(name: str, default: int) -> int:
    return int(_number(name, default))


@dataclass(frozen=True)
class Settings:
    """全局只读配置。字段全部来自环境变量，可安全在模块间传递。"""

    # ---- LLM（阿里云百炼 OpenAI 兼容接口）----
    llm_api_key: str
    llm_base_url: str
    chat_model: str
    sleep_model: str
    lite_model: str
    llm_timeout: float = 60.0
    llm_max_retries: int = 2

    # ---- 向量检索 ----
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    # ---- 路径 ----
    data_dir: Path = PROJECT_ROOT / "data"
    db_path: Path = PROJECT_ROOT / "data" / "library.db"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma_db"

    # ---- 检索 / 图谱参数 ----
    rrf_k: int = 60
    default_top_k: int = 8
    graph_alpha: float = 0.35
    graph_backward_factor: float = 0.6
    graph_hop_limit: int = 1
    graph_damping: float = 0.5
    link_half_life_days: float = 30.0

    # ---- 内容约束 ----
    max_chapter_chars: int = 4000

    # ---- Phase 2/3 业务参数（DESIGN.md §9）----
    book_timeout_hours: float = 2.0
    recall_token_budget: int = 2000
    strategy_max_chars: int = 800
    sever_threshold: int = 3

    def model_for(self, role: str) -> str:
        """把角色名映射为真实模型名。"""
        mapping = {
            "chat": self.chat_model,
            "sleep": self.sleep_model,
            "lite": self.lite_model,
        }
        try:
            return mapping[role]
        except KeyError:
            raise ConfigError(
                f"未知模型角色 {role!r}，可选：{', '.join(MODEL_ROLES)}"
            ) from None

    def ensure_data_dirs(self) -> None:
        """确保 data/ 与 chroma 目录存在。"""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


def load_settings(env_file: Path | str | None = None) -> Settings:
    """从 `.env` + 环境变量构建 `Settings`（每次调用重新读取，便于测试）。"""
    load_dotenv(dotenv_path=env_file or ENV_FILE, override=False)

    base_url = _require("LLM_BASE_URL")
    if "api.openai.com" in base_url:
        # 蓝图第 2 节：严禁直连 OpenAI 官方端点，密钥只对百炼有效。
        raise ConfigError(
            "`LLM_BASE_URL` 指向 api.openai.com，但本项目密钥仅对阿里云百炼有效。"
            f"请改为 {DEFAULT_BASE_URL}"
        )

    data_dir = Path(_optional("DATA_DIR", str(PROJECT_ROOT / "data")))

    return Settings(
        llm_api_key=_require("LLM_API_KEY"),
        llm_base_url=base_url,
        chat_model=_require("CHAT_MODEL"),
        sleep_model=_require("SLEEP_MODEL"),
        lite_model=_require("LITE_MODEL"),
        llm_timeout=_number("LLM_TIMEOUT", 60.0),
        llm_max_retries=_integer("LLM_MAX_RETRIES", 2),
        embedding_model=_optional("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        data_dir=data_dir,
        db_path=Path(_optional("DB_PATH", str(data_dir / "library.db"))),
        chroma_dir=Path(_optional("CHROMA_DIR", str(data_dir / "chroma_db"))),
        rrf_k=_integer("RRF_K", 60),
        default_top_k=_integer("DEFAULT_TOP_K", 8),
        graph_alpha=_number("GRAPH_ALPHA", 0.35),
        graph_backward_factor=_number("GRAPH_BACKWARD_FACTOR", 0.6),
        graph_hop_limit=_integer("GRAPH_HOP_LIMIT", 1),
        graph_damping=_number("GRAPH_DAMPING", 0.5),
        link_half_life_days=_number("LINK_HALF_LIFE_DAYS", 30.0),
        max_chapter_chars=_integer("MAX_CHAPTER_CHARS", 4000),
        book_timeout_hours=_number("BOOK_TIMEOUT_HOURS", 2.0),
        recall_token_budget=_integer("RECALL_TOKEN_BUDGET", 2000),
        strategy_max_chars=_integer("STRATEGY_MAX_CHARS", 800),
        sever_threshold=_integer("SEVER_THRESHOLD", 3),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程内单例。"""
    return load_settings()


def reset_settings() -> None:
    """清空单例缓存（测试或运行期改配置后调用）。"""
    get_settings.cache_clear()