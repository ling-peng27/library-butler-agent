# Library-Butler Agent（类图书馆记忆架构）

一个把长期对话当作「书籍」来管理的个人认知伴生 Agent。
完整设计见 [DESIGN.md](DESIGN.md)。

- LLM：**阿里云百炼**，通过官方 `openai` SDK + OpenAI 兼容端点调用（不再使用 google-genai）
- 存储：SQLite（FTS5 / BM25）+ ChromaDB（本地 bge 向量）
- 当前进度：**Phase 1 已完成**（配置 / 存储 / 向量 / LLM 接入 / 混合检索 + 单元测试）

## 1. 环境准备

```powershell
# 建议使用虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装依赖（`chromadb` / `sentence-transformers` 体积较大，见下方「最小可行集」）：

```powershell
pip install -r requirements.txt
```

如果没有外网或镜像不可用，可显式指定官方源：

```powershell
pip install --index-url https://pypi.org/simple -r requirements.txt
```

> 最小可行集（跑单元测试只需要这些）：`pip install pytest python-dotenv pydantic`
> 加上 `openai`（真实调用）与 `jieba`（更准的中文分词）。
> `chromadb` / `sentence-transformers` 缺席时，检索会自动降级为纯 BM25。

## 2. 配置 `.env`

在项目根目录创建 `.env`（已被 `.gitignore` 忽略）：

```dotenv
LLM_API_KEY=sk-xxxxxxxx
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

CHAT_MODEL=qwen-plus
SLEEP_MODEL=qwen-max
LITE_MODEL=qwen-turbo

# 向量模型下载慢时打开镜像
# HF_ENDPOINT=https://hf-mirror.com
```

## 3. 运行测试

```powershell
# 全部测试（不联网、不调用真实 LLM、不下载向量模型）
pytest

# 分模块
pytest tests/test_config.py -v
pytest tests/test_db.py -v
pytest tests/test_llm_client.py -v
pytest tests/test_retriever.py -v

# 只看某个用例
pytest -k "graph" -v
```

若 `pytest` 不在 PATH：

```powershell
python -m pytest
```

## 4. 联调自检

```powershell
# 离线自检（不联网、不花 token）：配置、FTS5 检索、图扩散
python scripts/smoke_test.py

# 真实调用百炼：chat / chat_json / chat_with_tools 三条链路各打一发
python scripts/smoke_test.py --live

# 逐角色冒烟：CHAT / LITE / SLEEP 各打 chat + JSON 输出模式
python scripts/smoke_models.py
python scripts/smoke_models.py --json-only
python scripts/smoke_models.py --roles chat,sleep

# 向量真机闭环：真实落盘 + 512 维向量 + cosine + BM25/向量 RRF（跑完自动清理）
python scripts/smoke_vector.py
python scripts/smoke_vector.py --keep     # 保留测试数据便于手工查看
```

若控制台中文乱码，先执行：

```powershell
$env:PYTHONIOENCODING="utf-8"
[Console]::OutputEncoding=[Text.Encoding]::UTF8
```

### bge 向量模型怎么准备

首次加载 `BAAI/bge-small-zh-v1.5` 需要约 96MB 权重。实测 **HuggingFace/hf-mirror 的大文件传输会卡在 0 MB**，
推荐直接用魔搭（ModelScope）拉取到本地（实测 25.9 MB/s，3.7 秒完成）：

```powershell
python scripts/fetch_bge_model.py          # 下载到 data/models/bge-small-zh-v1.5
python scripts/fetch_bge_model.py --check  # 校验文件是否齐备
```

`scripts/smoke_vector.py` 会自动优先使用该本地目录；也可在 `.env` 里把
`EMBEDDING_MODEL` 指向本地路径实现完全离线：

```dotenv
EMBEDDING_MODEL=data/models/bge-small-zh-v1.5
```

### 已知账号侧问题

实测本账号 `qwen-turbo` 会稳定返回 **429 rate limit**（`qwen-plus` / `qwen-max` 正常）。
这是百炼侧的模型配额问题，不是代码问题，因此 `.env` 里 `LITE_MODEL` 已改用 `qwen-plus`
（实测 0.35s，够快）：

```dotenv
LITE_MODEL=qwen-plus   # qwen-turbo 在本账号 429
```

`scripts/smoke_models.py` 会自动识别 429 并给出诊断提示。

## 5. 开始对话（Phase 2）

```powershell
python main.py              # 完整模式（加载本地 bge 向量模型）
python main.py --no-vector   # 只用 BM25，启动更快
python main.py --db data/other.db   # 指定数据库（调试/多档案）
```

启动后会看到模型与检索状态。每轮对话下方会打印轻量观察日志：

```
▸ 新开一章（联想跃迁）  《你好，我最近老是睡不着…》第2章
  ↳ 从睡眠延伸到白天焦虑
  🔍 参考了：《失眠记录》
  🛠 工具：open_book(book_id=3)
  tokens: 1523
```

### 斜杠命令

| 命令 | 作用 |
| --- | --- |
| `/close` | 手动封存当前书（原文快照固化进 `chapters.raw_text`，并刷新 FTS/向量） |
| `/books` | 查看书架（ID / 书名 / 状态 / 章数 / 重要度） |
| `/memory` | 查看当前 L1 三区：不可变基因、客观事实档案、动态默契策略 |
| `/rollback <id>` | 回滚 L1 到指定版本（回滚本身也会新增一条版本快照） |
| `/sleep` | 睡眠复盘（Phase 3 未实现，只给提示，不报错） |
| `/help` | 命令列表 |
| `/exit` | 退出（退出前自动封存未完成的书） |

### 对话行为说明

- **动态成书**：超过 `BOOK_TIMEOUT_HOURS`（默认 2h）自动封存换书；否则由 `LITE_MODEL` 判三分支
  `same_topic / new_chapter / new_book`，判定失败自动降级为 `same_topic`。
- **记忆只能来自召回或翻书**：召回为空时人格会强制它"当作第一次听说"，避免编造回忆。
- **工具自主触发**：`open_book`（翻原文）、`search_library`（二次搜库），不需要时不会调用。

## 6. 目录结构

```text
main.py                # CLI 主入口（Phase 2）
src/
├── config.py        # Settings：.env → 模型分层、检索参数、路径
├── db.py            # SQLite + FTS5（jieba 分词），books/chapters/links/messages/core_memory_versions
├── vector_store.py  # ChromaDB + bge-small-zh-v1.5（惰性导入，可降级）
├── llm_client.py    # openai SDK 封装：chat / chat_json / chat_with_tools
├── retriever.py     # BM25 + 向量 RRF 融合 + 双向加权图扩散
└── butler.py        # Phase 2：L1 三区 / 动态召回 / 工具调用 / 动态成书
scripts/
├── smoke_test.py      # Phase 1 离线/联调自检
├── smoke_models.py    # 逐角色真实调用百炼（chat + JSON）
├── smoke_vector.py    # 向量真机闭环（落盘 / 512 维 / cosine / RRF）
└── fetch_bge_model.py # 从魔搭拉取 bge 权重
tests/                 # pytest 用例（假客户端 / 假向量库）
data/                  # 运行期数据（已 gitignore）
├── library.db
├── chroma_db/
└── models/bge-small-zh-v1.5/
```

## 7. 快速自检

```powershell
python -c "from src.config import get_settings; s=get_settings(); print(s.chat_model, s.llm_base_url)"

python -c "
from src.db import LibraryDB
db = LibraryDB('data/library.db')
bid = db.create_book('睡眠科学', topic='健康')
db.add_chapter(bid, 1, '睡眠质量', '如何提高深度睡眠的质量。')
print(db.search_bm25('睡眠', limit=3))
"
```