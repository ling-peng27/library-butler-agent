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
| `/close` | 手动封存当前书（原文快照固化进 `chapters.raw_text`，并刷新 FTS/向量），随后自动触发睡眠复盘 |
| `/books` | 查看书架（ID / 书名 / 状态 / 章数 / 重要度） |
| `/memory` | 查看当前 L1 三区：不可变基因、客观事实档案、动态默契策略 |
| `/rollback <id>` | 回滚 L1 到指定版本（回滚本身也会新增一条版本快照） |
| `/sleep` | 复盘所有**尚未复盘**的已封存书籍 |
| `/sleep <id>` | 只复盘指定书 |
| `/sleep <id> --force` | 重跑复盘（已复盘的书也会重新整理） |
| `/import <路径>` | 导入 `.md` 历史对话（单个文件或文件夹递归） |
| `/import <路径> --dry-run` | 只做本地切分，预估会切出多少本书（不调模型） |
| `/import <路径> --limit 5` | 先小批量试跑 5 本 |
| `/help` | 命令列表 |
| `/exit` | 退出（退出前自动封存并复盘未完成的书） |

### 对话行为说明

- **动态成书**：超过 `BOOK_TIMEOUT_HOURS`（默认 2h）自动封存换书；否则由 `LITE_MODEL` 判三分支
  `same_topic / new_chapter / new_book`，判定失败自动降级为 `same_topic`。
- **记忆只能来自召回或翻书**：召回为空时人格会强制它"当作第一次听说"，避免编造回忆。
- **工具自主触发**：`open_book`（翻原文）、`search_library`（二次搜库），不需要时不会调用。

### 睡眠复盘（Phase 3）

封存后会自动跑一次复盘（`--no-review` 可关闭），面板会打印：

```
💤 睡眠复盘
《汇报焦虑》 复盘完成
整书摘要：……
章节摘要已更新 2 章，FTS 与向量已同步
📌 提炼出 CBR 判例 领域=工作推进 置信度=0.9
  症状：领导汇报前感到焦虑、担心专业形象受损
  公理：把注意力从"表现好"转移到"清楚传达信息"，并提前准备问题清单
🔗 关联边变化
  - 《失眠记录》 帮助度 1.00 · 权重 0.30 → 0.70
🧠 L1 已更新 → 新版本 v2（可用 /rollback 回退）
  · 档案卡更新 1 项事实
  · 新增策略 3 条
```

四步流水线：章节双层摘要（同步 FTS + 向量）→ CBR 判例 → 关联边打分/断链 → L1 增量微调。
`evolving_strategies` 严格 ≤ 800 字，`immutable_persona` 永不变动。

### 版本回滚怎么验证

```powershell
# 对话几轮 → /close 触发复盘 → /memory 看到 v2
/memory
/sleep --force        # 再复盘一次，通常生成 v3
/rollback 1           # 回到最初的空档案
/memory               # 版本号变成 v4，facts 为空、策略 0 字
```

每次变动（含回滚本身）都追加一行快照，`core_memory_versions` 只增不删。

### 冷启动导入（Phase 4）

把你过去所有的 `.md` 对话记录灌进图书馆。

```text
/import D:\历史对话 --dry-run      # 先看会切出多少本书、多少字符（不花 Token）
/import D:\历史对话 --limit 3      # 先试跑 3 本，检查摘要质量
/import D:\历史对话                # 正式导入（已导入的块会自动跳过）
```

支持的 Markdown 格式（越结构化越准）：

```markdown
# 会话标题

**[USER]**

问题……

---

**[ASSISTANT]**

回答……
```

也识别 `#`/`##` 标题、`---` 分隔线、`User:`/`你：`/`AI：`/`助手：` 等角色前缀；
没有角色标记或会话边界时，会用本地 bge 计算相邻发言的语义断崖来切分。

**成本与安全**：

- 全程用 `CHAT_MODEL`（qwen-plus）串行处理，**绝不**用 qwen-max 扫原文；429 自动指数退避。
- 每本书最多 2 次调用（摘要 + CBR，且 CBR 只对 ≥500 字的会话做）。
- 逐本落盘 + `import_progress` 记录哈希，**中断后重跑自动续传**，不重复花 Token。
- 导入期间**绝不**逐本改人设；全部结束后只做一次宏观扫描（qwen-max）初始化档案卡。

### CBR 症状命中提醒

当召回到的书带有判例（`cbr_json`），系统提示里会出现：

```
【⚡ 判例命中 · 你过去踩过同类的坑】
以下是你自己沉淀的复盘。只有当用户此刻的处境真的对上号时才用：
- 要用他眼前的具体事去点醒，不要照本宣科背诵公理；
...
- 《职场汇报中的数据与尊严》｜领域：工作推进
  当时出现的症状：当众被突然打断质疑、被问住时脑子空白几秒……
  归纳出的公理：被问住时的缓冲话术不是退让，而是主动掌控节奏……
```

管家会被明确要求"结合眼前处境自然点醒"，而不是背诵抽象法条。

## 6. 目录结构

```text
main.py                # CLI 主入口（Phase 2）
src/
├── config.py        # Settings：.env → 模型分层、检索参数、路径
├── db.py            # SQLite + FTS5（jieba 分词），books/chapters/links/messages/core_memory_versions
├── vector_store.py  # ChromaDB + bge-small-zh-v1.5（惰性导入，可降级）
├── llm_client.py    # openai SDK 封装：chat / chat_json / chat_with_tools
├── retriever.py     # BM25 + 向量 RRF 融合 + 双向加权图扩散
├── persona.py       # L1 不可变基因与初始化引导（butler / sleep_cycle 共用）
├── butler.py        # Phase 2：L1 三区 / 动态召回 / 工具调用 / 动态成书 / CBR 提醒
├── sleep_cycle.py   # Phase 3：双层摘要 / CBR / 边权复盘 / L1 微调
└── importer.py      # Phase 4：Markdown 批量导入 / 断点续传 / 零成本建网
scripts/
├── smoke_test.py      # Phase 1 离线/联调自检
├── smoke_models.py    # 逐角色真实调用百炼（chat + JSON）
├── smoke_vector.py    # 向量真机闭环（落盘 / 512 维 / cosine / RRF）
└── fetch_bge_model.py # 从魔搭拉取 bge 权重
tests/                 # pytest 用例（假客户端 / 假向量库）
├── fixtures/history_sample.md  # 导入解析用的样例历史记录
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