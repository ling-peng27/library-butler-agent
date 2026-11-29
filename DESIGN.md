# 项目开发蓝图：类图书馆记忆架构个人认知伴生 Agent（Library-Butler Agent）

> 蓝图版本：v2.0（LLM 接入改为阿里云百炼 OpenAI 兼容接口）
> 变更摘要：全面弃用 Google `google-genai`，统一改用官方 `openai` Python SDK，
> `base_url` 指向百炼兼容端点；模型名与密钥全部由 `.env` 注入。

## 1. 项目愿景与核心隐喻
本项目旨在解决大模型长期对话中的上下文长度限制与记忆断层问题。
- **图书馆（外部长时记忆）**：每一段围绕核心主题的对话被归档为“一本书（Book）”，内部按思维联想的推进划分为“章节（Chapter）”，采用“摘要 + 原文”双层结构存储。
- **双向加权图谱（联想网络）**：书籍之间因相互引用而建立带有方向性、强度系数与时间衰减的关联网络。
- **管家（大模型本身 + L1 核心记忆）**：拥有不可变的底层人格（第二视角倾听者，抗负面情绪污染）、动态用户档案卡以及可“润物细无声”微调的交互策略。在对话封存后，通过后台“睡眠复盘”更新书籍关联权重并微调自身策略。
- **融合判例索引（CBR）**：当某本书包含高价值的处事复盘或踩坑总结时，自动提炼“触发症状（trigger_symptoms）”与“核心公理（core_axiom）”，实现精准破局提醒。

---

## 2. 技术栈约束（严禁擅自更换核心库）

- **语言与环境**：Python 3.10+
- **大模型 SDK**：**必须使用官方 `openai` Python SDK**（`pip install openai>=1.55`），以 **OpenAI 兼容模式**接入阿里云百炼（DashScope）。
  - 客户端构造：`OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)`
  - 默认端点：`https://dashscope.aliyuncs.com/compatible-mode/v1`
  - ❌ **严禁使用 `google-genai` / `google-generativeai`**（已弃用）。
  - ❌ **严禁出现 `genai.Client(...)`、`types.GenerateContentConfig`、`types.FunctionDeclaration`、`response_schema=` 等 Gemini 专有写法**。
  - ❌ 严禁直连 `https://api.openai.com/v1`（本项目密钥只对百炼有效）。
- **模型分层配置（全部来自 `.env`，代码内不得硬编码模型名）**：

  | 角色（代码内枚举 `ModelRole`） | `.env` 变量 | 用途 | 当前值 |
  | --- | --- | --- | --- |
  | `chat` | `CHAT_MODEL` | 主对话管家（日常高频 + Tool Calling） | `qwen-plus` |
  | `sleep` | `SLEEP_MODEL` | 睡眠复盘 / 深度心理洞察（低频后台） | `qwen-max` |
  | `lite` | `LITE_MODEL` | 轻量实时判断（话题切分检测 / 分类） | `qwen-plus`（`qwen-turbo` 本账号 429，见 README 已知问题） |

- **结构化数据库**：Python 内置 `sqlite3`（启用 FTS5 全文检索扩展实现 BM25）。
- **中文分词**：`jieba`（写入 SQLite FTS5 前在**应用层**分词，用空格拼接后入库，确保中文 BM25 命中；不使用自定义 FTS5 tokenizer）。
- **本地向量数据库**：`chromadb`（本地持久化 `PersistentClient`）。
- **本地 Embedding 模型**：`sentence-transformers` 加载 `BAAI/bge-small-zh-v1.5`（本地 CPU 离线运行，输出 **512 维**归一化向量）。
- **交互界面**：Phase 1-4 使用 Python CLI（`rich` 美化终端输出）；Phase 5 可选扩展 Streamlit/FastAPI Web UI。
- **数据校验**：`pydantic` v2（用于 LLM JSON 输出的 schema 校验与解析）。
- **测试**：`pytest`（单元测试不依赖外网、不依赖真实 LLM、不依赖向量模型下载）。

---

## 3. 环境变量契约（`.env`）

`.env` 必须加入 `.gitignore`。应用启动时由 `python-dotenv` 加载，统一经 `src/config.py` 读取，**其它模块禁止直接读 `os.environ`**。

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | ✅ | 百炼 API Key（`sk-...`） |
| `LLM_BASE_URL` | ✅ | OpenAI 兼容端点，`https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `CHAT_MODEL` | ✅ | 主对话模型，默认 `qwen-plus` |
| `SLEEP_MODEL` | ✅ | 睡眠复盘模型，默认 `qwen-max` |
| `LITE_MODEL` | ✅ | 轻量判断模型，默认 `qwen-turbo` |
| `EMBEDDING_MODEL` | ⬜ | 默认 `BAAI/bge-small-zh-v1.5`；也可指向**本地目录**（如 `data/models/bge-small-zh-v1.5`）以完全离线 |
| `HF_ENDPOINT` | ⬜ | 国内镜像，如 `https://hf-mirror.com`（下载慢时开启） |
| `BOOK_TIMEOUT_HOURS` | ⬜ | 默认 `2`；超过则强制封存旧书开新书（§9.1.4） |
| `RECALL_TOKEN_BUDGET` | ⬜ | 默认 `2000`；每轮注入的召回摘要预算（§9.1.2） |
| `STRATEGY_MAX_CHARS` | ⬜ | 默认 `800`；`evolving_strategies` 硬上限（§9.2④） |
| `SEVER_THRESHOLD` | ⬜ | 默认 `3`；连续无效被引达到该次数即断链（§9.2③） |
| `GRAPH_DAMPING` | ⬜ | 默认 `0.5`；图扩散多跳衰减系数（§7） |

```dotenv
LLM_API_KEY=sk-xxxxxxxx
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

CHAT_MODEL=qwen-plus
SLEEP_MODEL=qwen-max
LITE_MODEL=qwen-turbo

# HF_ENDPOINT=https://hf-mirror.com
```

`config.py` 的 `Settings` 缺少任一必填项时必须**启动即抛错并给出可读提示**，不允许静默降级为默认模型。

---

## 4. 目录结构规范

```text
library_butler/
├── DESIGN.md                 # 本开发蓝图
├── .env                      # LLM_API_KEY / LLM_BASE_URL / *_MODEL（加入 .gitignore）
├── .gitignore
├── requirements.txt          # 依赖列表
├── data/                     # 本地数据目录（SQLite 与 ChromaDB，加入 .gitignore）
│   ├── library.db
│   └── chroma_db/
├── src/
│   ├── __init__.py
│   ├── config.py             # Settings：模型分层、超时、图扩散参数、字数上限、路径
│   ├── db.py                 # SQLite 建表、FTS5 初始化（jieba 分词写入）与基础 CRUD
│   ├── vector_store.py       # bge-small-zh-v1.5 + ChromaDB 封装（惰性导入，可降级）
│   ├── llm_client.py         # openai SDK 统一封装（工具调用 / JSON 输出 / 模型分层 / 重试）
│   ├── retriever.py          # 混合检索（BM25 + 向量 RRF）+ 双向加权图扩散引擎
│   ├── butler.py             # 核心管家对话逻辑、L1 组装与按需翻书 Tools
│   ├── sleep_cycle.py        # 合书封存、章节整理、权重复盘打分与固有记忆微调
│   └── importer.py           # 冷启动：历史对话批量导入切分与初始档案建立
├── tests/
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_db.py
│   ├── test_llm_client.py
│   └── test_retriever.py
└── main.py                   # CLI 主入口（含超时自动封存、/close、/sleep、/rollback 指令）
```

---

## 5. LLM 接入层规范（`src/llm_client.py`）

### 5.1 构造与模型分层

```python
from openai import OpenAI

class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or get_settings()
        self._client = OpenAI(
            api_key=s.llm_api_key,
            base_url=s.llm_base_url,
            timeout=s.llm_timeout,
            max_retries=s.llm_max_retries,
        )
        self._models = {"chat": s.chat_model, "sleep": s.sleep_model, "lite": s.lite_model}
```

- 对外统一入口（`role` 取 `chat` / `sleep` / `lite`）：
  - `chat(messages, role="chat", tools=None, tool_choice=None, temperature=..., max_tokens=...) -> LLMResult`
  - `chat_json(messages, schema: type[BaseModel], role="chat", ...) -> BaseModel`
  - `chat_with_tools(messages, tools, tool_router, role="chat", max_rounds=...) -> LLMResult`
- `LLMResult` 至少包含：`text`、`model`、`tool_calls`（已解析为 `ToolCall(name, arguments: dict, id)`）、`raw`、`usage`。
- 模型名只在 `_models` 里解析，业务代码不得出现字面量模型名。

### 5.2 工具调用（OpenAI Function Calling 格式）

工具定义使用 OpenAI 的 `tools` 数组（**不是** Gemini 的 `FunctionDeclaration`）：

```python
tools = [{
    "type": "function",
    "function": {
        "name": "open_book",
        "description": "按书 id 翻书，读取指定章节原文",
        "parameters": {          # 标准 JSON Schema
            "type": "object",
            "properties": {
                "book_id": {"type": "integer"},
                "chapter_range": {"type": "string", "description": "如 '1-3'"},
            },
            "required": ["book_id"],
        },
    },
}]
```

调用与回填流程（`chat_with_tools` 的标准循环）：

1. `client.chat.completions.create(model=..., messages=messages, tools=tools, tool_choice="auto")`
2. 若 `choice.message.tool_calls` 为空 → 返回文本结果。
3. 逐个解析 `tc.function.name` 与 `tc.function.arguments`（JSON 字符串 → `json.loads`，解析失败要捕获并回填错误内容而非崩溃）。
4. 执行本地 `tool_router(name, args) -> str`。
5. **必须**把 assistant 消息原样追加，再逐条追加工具结果：
   ```python
   messages.append(choice.message)                      # 含 tool_calls，不可省略
   messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
   ```
6. 回到第 1 步，直到无工具调用或达到 `max_rounds`（防止死循环）。

### 5.3 JSON 结构化输出

- 请求侧：`response_format={"type": "json_object"}`，并在 system/user 消息中**明确要求“只输出 JSON 对象，不要 markdown 代码块”**（百炼兼容模式依赖提示词配合）。
- 响应侧：先剥掉可能出现的 ```` ```json ```` 围栏，再 `schema.model_validate_json(text)`。
- 校验失败时允许一次“修复重试”：把 pydantic 的报错拼进消息再请求一遍；仍失败则抛 `LLMJSONError(schema=..., text=...)`。
- 禁止使用 Gemini 的 `response_schema=` / `response_mime_type=` 参数。

### 5.4 健壮性

- 超时与重试由 SDK 的 `timeout` / `max_retries` 承担；对 `RateLimitError`、`APITimeoutError`、`APIConnectionError` 额外做一次指数退避。
- 所有异常统一包装为 `LLMError` 子类（`LLMJSONError`、`LLMToolError`），避免上层捕获到 SDK 私有类型。
- 单次调用记录 `usage.total_tokens`，供 Phase 3 的成本/上下文预算控制使用。

---

## 6. 数据层规范（`src/db.py`）

SQLite 文件默认 `data/library.db`，连接开启 `PRAGMA foreign_keys=ON`、`journal_mode=WAL`。

```sql
-- 书：一段围绕核心主题的对话
CREATE TABLE books (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    topic       TEXT,
    status      TEXT NOT NULL DEFAULT 'open',   -- open | sealed
    summary     TEXT DEFAULT '',
    cbr_json    TEXT,                           -- {cbr_domain, trigger_symptoms, core_axiom, confidence}
    importance  REAL NOT NULL DEFAULT 0.5,
    reviewed_at TEXT,                           -- Phase 3 复盘完成时间（NULL=待复盘）
    created_at  TEXT NOT NULL,
    sealed_at   TEXT,
    updated_at  TEXT NOT NULL
);

-- 章节：书中按思维推进切分的“摘要 + 原文”双层
CREATE TABLE chapters (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id    INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    title      TEXT DEFAULT '',
    summary    TEXT NOT NULL DEFAULT '',
    raw_text   TEXT NOT NULL DEFAULT '',
    char_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (book_id, seq)
);

-- 双向加权图谱：一条有向边，双向检索时按 src/dst 两个方向分别加权
CREATE TABLE links (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    src_book_id    INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    dst_book_id    INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    relation       TEXT NOT NULL DEFAULT 'related',
    weight         REAL NOT NULL DEFAULT 0.5,   -- 0~1 语义强度
    half_life_days REAL NOT NULL DEFAULT 30.0,  -- 时间衰减半衰期
    created_by     TEXT NOT NULL DEFAULT 'model', -- user | model | import（关联来源）
    is_severed     INTEGER NOT NULL DEFAULT 0,  -- 1=已被判为无效关联，检索时过滤
    severed_at     TEXT,                        -- 切断时间（可解释性/复盘用）
    ineffective_count INTEGER NOT NULL DEFAULT 0, -- 连续被判"无效引用"的次数
    last_touched_at TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    UNIQUE (src_book_id, dst_book_id, relation),
    CHECK (src_book_id <> dst_book_id),
    CHECK (created_by IN ('user', 'model', 'import'))
);

CREATE INDEX IF NOT EXISTS idx_links_active
    ON links(src_book_id, dst_book_id) WHERE is_severed = 0;

-- 逐轮消息：精准还原 OpenAI 多轮上下文 + 追踪每轮引用过的历史书
CREATE TABLE messages (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id             INTEGER REFERENCES books(id) ON DELETE CASCADE,
    chapter_id          INTEGER REFERENCES chapters(id) ON DELETE SET NULL,
    role                TEXT NOT NULL,        -- system | user | assistant | tool
    content             TEXT NOT NULL DEFAULT '',
    referenced_book_ids TEXT NOT NULL DEFAULT '[]',  -- JSON 数组，本轮召回/翻书命中的书
    tool_name           TEXT,                 -- role='tool' 时记录工具名
    tool_call_id        TEXT,                 -- role='tool' 时对应 call id
    seq                 INTEGER,              -- 书内轮次序号，便于稳定排序
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_book ON messages(book_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_chapter ON messages(chapter_id);

-- L1 核心记忆版本快照：支撑 /rollback 人设回滚
CREATE TABLE core_memory_versions (
    version_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    immutable_persona   TEXT NOT NULL,
    user_profile_card   TEXT NOT NULL DEFAULT '{}',  -- JSON
    evolving_strategies TEXT NOT NULL DEFAULT '',    -- 纯文本，硬上限 800 字
    change_reason       TEXT NOT NULL DEFAULT '',
    source_book_id      INTEGER REFERENCES books(id) ON DELETE SET NULL,
    created_at          TEXT NOT NULL
);

-- L1 档案卡 / 固有策略（key-value）：作为「当前生效指针 + 结构化事实」的辅助表
CREATE TABLE profile (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 冷启动导入进度（Phase 4）：断点续传的事实源
CREATE TABLE import_progress (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,                  -- 源文件路径
    block_hash  TEXT NOT NULL,                  -- session 内容哈希（含路径），续传键
    status      TEXT NOT NULL DEFAULT 'done',   -- done | failed（failed 允许重试）
    book_id     INTEGER REFERENCES books(id) ON DELETE SET NULL,
    char_count  INTEGER NOT NULL DEFAULT 0,
    message     TEXT NOT NULL DEFAULT '',       -- 失败原因
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (source_path, block_hash),
    CHECK (status IN ('done', 'failed'))
);

-- FTS5：应用层 jieba 分词后的文本，rowid 对齐业务主键
CREATE VIRTUAL TABLE chapters_fts USING fts5(seg_text);
CREATE VIRTUAL TABLE books_fts    USING fts5(seg_text);
```

- 写入/更新涉及 `chapters`、`books` 正文时，**同一事务内**同步维护对应 `*_fts`（`DELETE` + `INSERT` 或 `INSERT OR REPLACE`，rowid = 主键）。
- `search_bm25(query, limit)`：`jieba.lcut` 后用空格拼接；多词用 `OR` 连接（宽松召回），再交给 `bm25()` 排序。
- 时间统一 `datetime.now(timezone.utc).isoformat()` 字符串（可排序、可解析）。
- Phase 1 只提供 CRUD 与检索原语，不写业务编排逻辑。

### 6.1 `messages` 表：上下文还原与引用追踪

设计意图一句话：**`chapters.raw_text` 是归档快照，`messages` 是逐轮事实源。**

| 字段 | 作用 |
| --- | --- |
| `role` / `content` | 直接映射 OpenAI `messages` 的 `{role, content}`，按 `book_id, id` 升序即可原样重放多轮上下文 |
| `referenced_book_ids` | JSON 数组，记录**本轮**召回或 `open_book` 翻到的书 id；Phase 3 复盘据此算“这本书到底有没有帮上忙” |
| `tool_name` / `tool_call_id` | `role='tool'` 时必须写，用于还原本轮 Function Calling 的完整链路 |
| `chapter_id` | 该轮归属的章节（尚未切章时为 NULL），供章节级溯源 |

规则：

- 每轮落库顺序固定为 `user → assistant(tool_calls) → tool... → assistant(final)`，`seq` 自增。
- `referenced_book_ids` 由管家在组装 L1 与工具返回时累积，**去重后**写入该轮 user/assistant 行。
- `raw_text` 仍保留为章节归档快照（Phase 3 整理后的最终形态），**两者不做同步覆盖**，避免早期上下文被摘要污染。

### 6.2 `core_memory_versions` 表：人设版本与回滚

- 每次 L1 微调**必须**先 `INSERT` 一行快照，再更新 `profile` 表中的“当前版本指针”。
- `immutable_persona` 理论上恒定；rollback 时若与当前不一致，视为**污染证据**并拒绝回滚（保留 `change_reason` 审计）。
- `evolving_strategies` 硬上限 **800 字**（中文按字符计），写入前由 `sleep_cycle` 做合并同类项压缩，超限直接拒绝提交。
- `/rollback <version_id>`：取该 `version_id` 的三个字段写回 `profile`，并**再新增一行**快照（记录 rollback 动作本身，保证历史线性可追溯，不做删除）。

### 6.3 `links.is_severed`：断链而非删链

- `is_severed = 1` 的边**保留在库中**，仅在图扩散时被过滤——保留可解释性与“曾经关联过”的证据。
- 检索路径上**所有**取邻居的入口默认 `include_severed=False`。
- 复盘判定连续无效后置 `is_severed = 1` 并写 `severed_at`；若后续再次被验证有效，可 `is_severed = 0` 复活（不新建边）。

### 6.4 `links.created_by`：关联来源溯源

| 取值 | 含义 | 典型场景 |
| --- | --- | --- |
| `user` | 用户显式建立 | Phase 2 用户说“这两本有关”，或手工指定 |
| `model` | 模型推测建立（默认） | Phase 3 复盘自动识别出的弱关联 |
| `import` | 冷启动导入时批量生成 | Phase 4 `importer.py` |

规则：`upsert_link` 冲突更新时按**用户确认优先**合并来源：`user` 可覆盖 `model`/`import`；
`model` 不会把 `user` 或 `import` 的边降级。即"user 向上覆盖，model 向下不覆盖"。

### 6.5 批量写入与 FTS 事务

- `LibraryDB.batch()` 提供**延迟提交**上下文：块内所有 `_commit()` 被抑制，退出时统一提交一次；异常则整体回滚，支持嵌套（仅最外层提交）。
- 批量入库请用 `add_chapters(book_id, chapters)`，它在**单个事务**内插入全部章节并调用 `reindex_chapters()` 一次性重建 FTS（两次 `executemany` + 一次提交），避免 N 次 commit。
- Phase 3 批量整理章节后，用 `reindex_chapters(ids)` / `reindex_books(ids)` 增量重建索引，不要循环单条重建。

---

## 7. 检索层规范（`src/retriever.py`）

1. **双路召回**：`search_bm25`（SQLite FTS5）与 `vector_store.search`（ChromaDB）各取 `top_k * 2`。
2. **融合**：Reciprocal Rank Fusion，`score = Σ 1/(RRF_K + rank)`，`RRF_K=60`；同一条目按 `chapter_id` 去重累加。
3. **图扩散**（在书维度上做，再回落到章节）：
   - 种子书 = 融合结果命中的书，初始 `seed_score` 归一化到 0~1。
   - 一跳邻居得分：`prop = Σ seed_score[src] * weight * decay`，`decay = 0.5 ** (days_since_touch / half_life_days)`。
   - 边是**双向**的：从 `dst` 出发时用同一 `weight`，但扩散系数乘 `settings.graph_backward_factor`（默认 0.6，体现“引用方向”的强弱差）。
   - 最终书得分：`final = base + graph_alpha * prop`（`graph_alpha` 默认 0.35），超过 `hop_limit`（默认 1）不再扩散。
   - **多跳衰减**：第 `hop` 跳的贡献再乘 `graph_damping ** hop`（`GRAPH_DAMPING` 默认 0.5，统一由 `Settings` 管理，不在函数内写死）。
   - **断链过滤**：`is_severed = 1` 的边不参与扩散（`db.neighbors(..., include_severed=False)` 为默认行为）。
4. **输出**：`RetrievalHit(book_id, chapter_id, book_title, chapter_summary, score, source)`，按 `score` 降序截断到 `top_k`。
5. 向量库不可用（模型未下载/依赖缺失）时**降级为纯 BM25**并记录 `degraded=True`，不得抛异常中断对话。
6. **召回预算**：`search` 返回的 `chapter_summary` 汇总后受 `RECALL_TOKEN_BUDGET`（默认 2000 tokens）约束，超预算按 score 从低到高截断（Phase 2 由 butler 执行，retriever 提供 `approx_tokens` 辅助）。

---

## 8. 分阶段路线图

| 阶段 | 范围 | 交付物 | 验收 |
| --- | --- | --- | --- |
| **Phase 1** | 基础设施层：配置、存储、向量、LLM 接入、检索 | `config.py` `db.py` `vector_store.py` `llm_client.py` `retriever.py` + `tests/` | `pytest` 全绿；**真机已验证**落盘 + 512 维向量 + cosine + 混合召回 ✅ **已完成（122 项测试通过）** |
| **Phase 2** | 管家对话层 + CLI | `butler.py` `main.py`（`/close` `/books` `/memory` `/rollback` `/sleep` `/exit`） | 多轮对话、按需翻书、超时自动封存 ✅ **已完成（157 项测试通过）** → 规范见 §9.1 |
| Phase 3 | 睡眠复盘与图谱演化 | `sleep_cycle.py`、书内章节整理、权重复盘、L1 微调 | 封存后台作业产出章节摘要与边权更新 ✅ **已完成（202 项测试通过）** → 规范见 §9.2 |
| Phase 4 | 冷启动导入与 CBR 判例索引 | `importer.py`、判例提炼与触发提醒 | 历史对话批量入库，症状命中能主动提醒 ✅ **已完成（261 项测试通过）** → 规范见 §9.3 |
| Phase 5 | 可视化与人工调控 | `web_app.py` `backup.py` 启动脚本 | 4 个页面可用、可删书/建边/改档案、启动自动备份 ✅ **已完成** → 规范见 §9.4 |

### Phase 1 验收标准（本次交付）
1. `src/config.py`：从 `.env` 读取 `LLM_API_KEY`、`LLM_BASE_URL`、`CHAT_MODEL`、`SLEEP_MODEL`、`LITE_MODEL`；缺项报错；单例可重置（便于测试）。
2. `src/db.py`：建表幂等、FTS5 可建、书籍/章节 CRUD、`search_bm25` 中文可命中、`links` 双向查询；含 `messages` / `core_memory_versions` / `links.is_severed` / `links.created_by`（§6.1～6.4），旧库自动补列迁移，`batch()` 延迟提交 + `reindex_chapters()` 批量重建 FTS（§6.5）。
3. `src/llm_client.py`：基于 `openai.OpenAI`；提供 `chat` / `chat_json` / `chat_with_tools`；工具调用按 OpenAI 格式组装与回填；JSON 围栏剥离与 schema 校验。
4. `src/vector_store.py`：`chromadb.PersistentClient` + bge 封装；`chromadb`/`sentence-transformers` **惰性导入**，缺失时 `available=False` 且检索降级。
5. `src/retriever.py`：RRF 融合 + 双向加权图扩散 + 时间衰减；**过滤 `is_severed=1` 的断链**；`graph_damping` 由 `Settings` 统一管理；向量缺失自动降级；提供 `approx_tokens` / `fit_budget` 支撑召回预算。
6. `tests/`：`pytest -q` 全绿；用 fake/monkeypatch 替代真实 LLM 与真实向量库。
7. 冒烟脚本：
   - `scripts/smoke_models.py`：实测三个模型角色的 chat 与 JSON 输出。
   - `scripts/smoke_vector.py`：真实落盘 `data/library.db` + `data/chroma_db/`，校验 512 维、cosine 距离、RRF 融合与断链过滤，跑完自动清理。
   - `scripts/fetch_bge_model.py`：从魔搭拉取 bge 权重到 `data/models/`（HF 拉不动时的备选路径）。

---

## 9. Phase 2～4 详细业务规范

### 9.1 Phase 2：管家对话层（`butler.py`）与 CLI（`main.py`）

#### 9.1.1 L1 核心记忆的三区结构

L1 是**每轮都注入**的常驻上下文，必须严格分区，禁止混装：

| 分区 | 变量 | 内容 | 可变性 |
| --- | --- | --- | --- |
| **不可变基因** | `immutable_persona` | ①第二视角倾听者；②优先答好当前问题，不强行套用历史；③把新旧观念冲突转化为成长洞察；④面对用户长期负面情绪只优化引导策略，不被情绪同化 | **恒定**，Phase 2～4 均不得改写 |
| **客观事实档案** | `user_profile_card` | 用户明确陈述的事实：身份、关系、健康、偏好、目标、禁忌（JSON） | 由 Phase 3 微调，只增改事实，不做心理推测 |
| **动态默契策略** | `evolving_strategies` | 从复盘中沉淀的交互打法规矩（纯文本，**硬上限 800 字**） | Phase 3 增量微调 |

组装顺序固定为 `immutable_persona → user_profile_card → evolving_strategies → 本轮召回摘要 → 近期对话 messages`。
`immutable_persona` 常量化在 `butler.py` 的模块级常量中，**任何**工具或复盘流程都不提供写入通道。

#### 9.1.2 召回预算与动态检索

- 每轮都调用 `retriever.search()` 做**动态召回**，不做一次性缓存；当前这本书自身的内容不参与召回（它已在上下文里）。
- 注入的召回摘要总预算 **`RECALL_TOKEN_BUDGET = 2000` tokens**（`approx_tokens = 中文字符数 + 英文词数×1.3` 粗估即可）。
- 超预算时按 `score` **从低到高**丢弃，且优先丢「仅图扩散带出的书级命中」（`chapter_id is None`），保留原文命中。
- 召回结果同时写入当轮 `messages.referenced_book_ids`，并刷新对应 `links.last_touched_at`（两书之间已有边则复用并微量加权，没有则以 `weight=0.3`、`created_by='model'` 建边）。
- 历史对白注入上限 **`HISTORY_MESSAGE_LIMIT = 12`** 条（仅 `user`/`assistant`，不含 `tool` 与 `topic_router` 元数据行）。
- **空召回抑制编造**：召回为空时注入明确提示"你还没有任何相关记忆"，并在人格中加入硬约束——不得声称"我记得你提过"，不得虚构对方的职业、公司、家人或经历。

#### 9.1.3 工具注册（OpenAI 格式，绑定 `CHAT_MODEL`）

只注册两个工具，用 `llm_client.make_tool` 构造：

| 工具 | 用途 | 参数 |
| --- | --- | --- |
| `open_book` | 读取指定书/章的**原文**（不是摘要），用于管家需要细节时翻书 | `book_id`(必填), `chapter_range`(可选，如 `"1-3"`、`"all"`) |
| `search_library` | 对话中途用户提及**新实体**（人名/项目/地点/概念）时主动二次搜库 | `query`(必填), `top_k`(可选，默认 5) |

约束：

- `open_book` 单次返回原文受 `MAX_CHAPTER_CHARS` 约束，超长按章节截断并在内容尾部标注“已截断”。
- `search_library` 的命中**也要**累加进 `referenced_book_ids`，供 Phase 3 打分。
- 工具执行失败（书不存在、参数非法）必须回填为 `role="tool"` 的可读错误，**不得抛出中断对话**。

#### 9.1.4 话题切分与封存策略（`LITE_MODEL` / `qwen-turbo`）

每轮用户消息后，用 `LITE_MODEL` 做一次**轻量判断**（`chat_json` + 小 schema），输出：

```json
{"relation": "same_topic | new_chapter | new_book", "reason": "不超过 20 字"}
```

决策矩阵：

| 判定 | 语义 | 动作 |
| --- | --- | --- |
| `same_topic` | 同一话题的延续、追问、补充细节 | 继续当前 chapter |
| `new_chapter` | 联想跃迁，但仍属同一心理主题/人生议题 | 同书下**新开 chapter** |
| `new_book` | 完全无关的新话题 | **封存**当前书 → 新建书 |

兼容别名：`associative → new_chapter`、`unrelated → new_book`、`same/continue → same_topic`；无法识别时按 `same_topic` 处理。

补充规则：

- **绝对时间**：距上次活跃超过 `BOOK_TIMEOUT_HOURS`（默认 **2 小时**）→ 无论判定如何，一律封存旧书、开新书（长时间跨度即使同主题也必须是新书，避免时间线混淆）。该分支**不调用** LITE_MODEL，省一次请求。
- `LITE_MODEL` 调用失败/超时/429/JSON 不合法：**降级为 `same_topic`**（保守不切分），仅在 CLI 上提示"判定降级"，不得阻塞对话。
- 启动恢复：若存在 `status='open'` 的书，未超时则恢复该书及其最后一章；已超时则先封存再新建。
- 封存动作：`books.status='sealed'`、写入 `books.sealed_at` 与全书摘要，并把每章原文快照固化进 `chapters.raw_text`（同时刷新 FTS 与 ChromaDB），投递 Phase 3 复盘任务。
- 切分判定与理由写入该轮 `messages`（`role='system'`、`tool_name='topic_router'` 的元数据行），且**不进入**后续历史上下文。

#### 9.1.5 CLI 指令（`main.py`）

| 指令 | 行为 |
| --- | --- |
| `/close` | 手工封存当前书并触发复盘 |
| `/sleep` | 立即执行一次睡眠复盘（Phase 3 就绪后） |
| `/rollback <version_id>` | 回滚 L1 到指定版本（Phase 3 就绪后） |
| `/books` `/book <id>` | 浏览书架 / 翻书 |
| `/quit` | 退出（退出前自动封存未完成的书） |

---

### 9.2 Phase 3：睡眠复盘（`sleep_cycle.py`）

封存后在**后台**执行，主对话线程不阻塞。四步流水线：

#### ① 章节双层摘要整理

- 用 `SLEEP_MODEL` 把本书的 `messages` 按语义推进重新划章，生成每章 `title` + `summary`（摘要层）与 `raw_text`（原文层快照）。
- 同步更新 `chapters_fts`（jieba 分词重建）、`books_fts`（书名 + 主题 + 全书摘要）、以及 ChromaDB 的章节向量（`upsert_chapters`）。
- 幂等：同一本书重复复盘结果应一致，不得产生重复章节（按 `(book_id, seq)` 复用）。

#### ② CBR 判例提炼（按需）

- 仅当本书含**高价值处事复盘/踩坑总结**时才提炼，否则 `cbr_json` 留空（不硬造）。
- 输出结构：`{"cbr_domain": "...", "trigger_symptoms": [...], "core_axiom": "...", "confidence": 0~1}`。
  - `cbr_domain`：困境领域（工作推进 / 亲密关系 / 健康作息 / 决策犹豫 …）。
  - `trigger_symptoms`：将来同类困境的先验命中症状，2~5 条。
  - `core_axiom`：一句话核心公理。
- `confidence < 0.5` 或 `core_axiom` 为空 → 不入索引。

#### ③ 引用有效性打分与图谱演化

- 依据本书所有 `messages.referenced_book_ids` 统计被引书，交给 `SLEEP_MODEL` 打 0.0~1.0 的**实际帮助度**。
- 边权更新：`new = clamp(old + (helpfulness - 0.5) * α, 0, 1)`，模型边 `α=0.8`、用户边 `α=0.4`（对用户判断更谨慎）。
- 帮助度 `< 0.3` 记一次"无效"：`ineffective_count += 1`；否则清零。
- 连续无效达到 `SEVER_THRESHOLD`（默认 3）→ `is_severed = 1` + `severed_at`；
  **`created_by='user'` 的边需要 2 倍阈值**（默认 6）才会被自动切断。
- 本书与某被引书之间原本没有边时：帮助度 ≥ 0.6 才建边（`weight = 0.3 + 0.4×helpfulness`，`created_by='model'`），避免噪声关联。
- 已断链的边不重复断链；后续再验证有效可 `unsever_link` 复活。

#### ④ L1 增量微调

- 仅微调 `evolving_strategies` 与 `user_profile_card`，**绝不触碰** `immutable_persona`。
- 模型只输出**增量补丁**（`fact_updates` / `goal_additions` / `taboo_additions` / `strategy_additions` / `strategy_removals`），由代码合并，避免整体重写导致漂移。
- 策略合并规则（`merge_strategies`）：归一化去重 → 按 removals 淘汰 → 追加新条目 → 仍超限则**从最旧开始丢弃** → 单条仍超限则硬截断。
- `evolving_strategies` 严格 ≤ **`STRATEGY_MAX_CHARS`（800 字）**；`snapshot_core_memory` 在写入处再做一次硬校验，超限直接拒绝提交。
- 每次变动前在 `core_memory_versions` **新增一行快照**（含 `change_reason`、`source_book_id`），再更新当前指针。
- `/rollback <version_id>`：写回该版本三字段，并**再追加**一行记录回滚动作（历史线性可追溯，不删除）。

#### ⑤ 触发时机与幂等

- 自动触发：`/close`、话题切换封存、超时封存、`/exit` 前封存（CLI 用 `--no-review` 可关闭）。
- 手动触发：`/sleep`（所有未复盘的 sealed 书）、`/sleep <id>`（指定书）、`/sleep <id> --force`（重跑）。
- `books.reviewed_at` 记录复盘时间，未复盘的书才会被批量处理；失败不写 `reviewed_at`，可直接重试。

---

### 9.3 Phase 4：冷启动导入（`importer.py`）

面向**百万 Token 级** Markdown 历史记录。核心矛盾是"要花的钱"与"要保的真"，
因此整条流水线按"能本地算的绝不调模型"来设计。

#### ① Markdown 解析与零成本初切

- **入口**：单个 `.md/.markdown/.txt`，或文件夹（`rglob` 递归）。
- **两层切分**：
  1. **结构层**：1~2 级标题（`#` / `##`）切 section；分隔线（`---` / `***` / `___`）切正文块。
     `###` 及更深**不算**边界（正文里常用它分小节）。
  2. **角色层**：块首识别角色标记，支持 `**[USER]**`、`**User**`、`User:`、`你：`、
     `用户：`、`**[ASSISTANT]**`、`AI：`、`助手：`、`**[HUMAN]**` 等；同角色连续块合并。
- **无角色标记时**：按"轮次交替"猜测（user → assistant → user…），保证内容不被吞掉。
- **语义断崖兜底**：本地 bge 计算相邻两条用户发言的余弦相似度，
  低于 `SEMANTIC_CUT_THRESHOLD`（0.35）即切分会话；embedder 不可用或报错时静默退化为结构化切分。
- **噪声过滤**：会话总字数 < `MIN_SESSION_CHARS`（150）直接跳过（寒暄/单句）。
- **体积上限**：单本 ≤ `MAX_SESSION_CHARS_FOR_LLM`（12000 字）、≤ 40 条消息，超出继续切。

#### ② 防烧钱与防限流

- 切章、双层摘要、CBR 提炼**一律 `CHAT_MODEL`**（qwen-plus）；全流程禁止用 `SLEEP_MODEL` 扫原文。
- **串行执行**（默认 `delay=0.4s`），429 额外指数退避（2s/4s/8s，最多 3 次）。
- 单本最多 2 次模型调用：1 次摘要（书名 + 整书摘要 + 逐章摘要）+ 1 次 CBR（仅当 ≥ 500 字）。
- 章节由代码按 `CHAPTER_TARGET_CHARS`（3500 字）切好再让模型逐段写摘要，
  保证"章 ↔ 原文"映射确定，不依赖模型自行划界。

#### ③ 断点续传

- 续传键：`sha256(source_path + 规范化正文)[:32]` → `import_progress.block_hash`。
- **书与进度同事务落盘**（`db.batch()` 内 `create_book` + `add_chapters` + `seal_book` + `mark_imported`），
  避免"书建了但进度没记"导致重跑重复建书。
- `status='failed'` 的块下次自动重试；`status='done'` 的块直接跳过，**零 Token 消耗**。
- 只在**本次真的导入了新书**时才跑宏观扫描，纯续传不触发任何模型调用。

#### ④ 零成本初始建网

- 导入完成后，用本地 bge 算各书 `title + summary` 的向量，两两余弦相似度。
- 每本书取 Top-3 邻居，`similarity ≥ MIN_LINK_SIMILARITY`（0.45）才建边，
  `weight = similarity`、`half_life_days = 3×` 默认值、`created_by='import'`。
- 两书之间已存在边（任意方向）则不重复建。

#### ⑤ 严禁逐本微调性格（防漂移铁律）

- 逐本导入期间**绝不**调用 L1 微调（`core_memory_versions` 数量保持不变）。
- 全部结束后只做**一次**宏观扫描：取最近 `MACRO_SCAN_BOOK_LIMIT`（30）本导入书的摘要，
  用 `SLEEP_MODEL` 产出 `fact_updates / goal_additions / taboo_additions / strategy_additions`，
  合并进 `user_profile_card` 与 `evolving_strategies`（仍受 800 字硬约束），新增 1 个版本快照。
- `immutable_persona` 不动。

#### ⑥ CBR 症状命中提醒（`butler.py`）

- 每轮召回的命中书里，若有 `cbr_json` 且 `trigger_symptoms` 与 `core_axiom` 都非空，
  在召回区追加 **`【⚡ 判例命中 · 你过去踩过同类的坑】`** 区块（按书去重）。
- 区块内显式约束：结合用户**眼前的具体事**点醒、不照本宣科背公理、
  不说「根据过往判例」这类机械话术、对不上就当没看见。

#### ⑦ CLI

- `/import <文件或文件夹> [--dry-run] [--limit N]`：`--dry-run` 只做本地切分并预估书数/字符数，
  不调用任何模型；`--limit` 便于先小批量试跑。
- 用 `rich` 进度条展示"第 N/M 本"，结束后报告新增书数、续传跳过数、失败数、
  import 边数、CBR 提炼清单、L1 版本变化。
- 注意：`--db` 指定别的库时，向量目录会切到 `<db>.chroma`，
  避免不同库的 `chapter_id` 在同一个 Chroma 集合里互相覆盖。

---

### 9.4 Phase 5：可视化与人工调控

Phase 5 的目标是把已经跑通的四个阶段**变成可以看、可以改、可以放心交出去**的成品。
一条贯穿全阶段的原则：**真实数据只读优先，任何写操作都要可回滚、可审计**。

#### 9.4.1 数据治理接口（`db.py`）

| 接口 | 语义 |
| --- | --- |
| `delete_book(book_id)` | **彻底删除**一本书及其全部衍生数据，不留孤儿 |
| `link_books(a, b, weight, created_by='user')` | 人工建立/更新关联边 |
| `sever_link_by_id(link_id)` / `unsever_link_by_id(link_id)` | 按边 id 手动断链 / 恢复 |
| `update_profile_card(card, reason)` | 人工编辑客观事实档案（走快照） |
| `update_strategies(text, reason)` | 人工编辑策略（走快照 + 800 字硬校验） |

**`delete_book` 的清理范围**（必须全部完成，顺序固定）：

1. `messages`（`ON DELETE CASCADE`，但显式删除更可控）
2. `links`（任何方向的边：`src` 或 `dst` 命中都要删）
3. `chapters` 行 → 收集 `chapter_id` 列表
4. `chapters_fts` / `books_fts` 中对应 rowid
5. `import_progress.book_id` 置空（保留导入历史，避免重跑时重复导入同一文件）
6. `books` 行
7. **ChromaDB** 中这些 `chapter_id` 的向量（这一步在事务外，失败要单独记录）

删除前必须**先算清影响面**（`describe_book_deletion`），CLI/Web 都要二次确认。

#### 9.4.2 人工编辑的版本语义

- 人工编辑与自动复盘**共用同一套快照机制**：改完立即 `snapshot_core_memory`，`change_reason` 标注 `manual:` 前缀。
- 历史版本**只增不删**，`/rollback` 对人工编辑同样有效——这就是"敢让人改"的底气。
- `evolving_strategies` 仍然受 `STRATEGY_MAX_CHARS`（800）硬约束，超限在写入处拒绝。

#### 9.4.3 Web 界面（`web_app.py`，Streamlit）

| 页面 | 职责 |
| --- | --- |
| 💬 伴生对话室 | 左栏对话（显示当前书名/章号、手动封存+复盘按钮）；右栏实时透视：本轮召回书籍与得分、Tool 调用、是否命中 CBR |
| 🕸️ 认知关联星图 | `plotly` 力导向图 + `networkx` 布局；按边权/来源筛选、隐藏断链、悬停看摘要、点选看详情 |
| 📚 书架 & ⚡ CBR 墙 | 搜索/筛选 91 本藏书；整书摘要 → 各章摘要 → 原文逐层下钻；单本重跑复盘 / 彻底删除 |
| 🧠 管家大脑 | `immutable_persona` 只读；档案卡与策略可编辑（实时 `xxx/800`）；版本历史 + 一键回滚；手动建边/断链面板 |

工程约束：

- `@st.cache_resource` 缓存 `Settings` / `LibraryDB` / `VectorStore` / `Retriever` / `Butler`，
  避免每次点击重新加载 96MB 的 bge 模型。
- 图谱**纯离线渲染**：`plotly` 输出 HTML/JS，不依赖 CDN；`networkx` 只做布局计算。
- 所有写操作后调用 `st.rerun()` 刷新，并用 `st.toast` / `st.success` 给出明确反馈。
- 危险操作（删书）必须勾选确认，且先展示影响面。

#### 9.4.4 安全滚动备份

- 用 `sqlite3.Connection.backup()`（Online Backup API）而非文件拷贝——
  WAL 模式下直接 copy `.db` 可能丢掉还在 `-wal` 里的最新事务。
- 落盘：`data/backups/library_YYYYMMDD_HHMMSS_<tag>.db`；重名自动加序号，**绝不覆盖**。
- 滚动保留最近 `KEEP=5` 份，更旧的自动清理。
- `data/backups/` 必须在 `.gitignore` 中（`data/` 整目录已被忽略）。
- 备份失败**不得阻断启动**，只打印原因。

#### 9.4.5 一键启动

| 脚本 | 行为 |
| --- | --- |
| `start_web.bat` | 切到脚本所在目录 → 自动备份 → 启动 Streamlit 并自动开浏览器 |
| `start_cli.bat` | 切到脚本所在目录 → 自动备份 → 启动 `main.py` |

两个脚本都要处理**项目路径含空格**（本项目就是 `<项目目录>`）：
统一用 `cd /d "%~dp0"` + 变量加引号，Python 用 `python`（回退 `py -3`）。

#### 9.4.6 测试隔离铁律

真实库（91 本 / 333 章 / 246 边 / 71 CBR）**只读**。所有测试：

- 一律 `tmp_path` 或 `:memory:` 建库；
- 向量库测试用假 store 或临时目录；
- 涉及真实路径的用例必须显式 `pytest.skip` 而非执行；
- 备份测试在 `tmp_path` 造库再备份，绝不指向 `data/library.db`。