# 📚 图书馆管家 · Library-Butler Agent

> 把长期对话当作「书籍」来管理的个人认知伴生 Agent。
> 解决大模型长期对话中的**上下文长度限制**与**记忆断层**问题。

<p>
<img alt="python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
<img alt="llm" src="https://img.shields.io/badge/LLM-阿里云百炼-FF6A00">
<img alt="ui" src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white">
<img alt="tests" src="https://img.shields.io/badge/tests-324%20passed-brightgreen">
</p>

---

## 一、设计理念

### 1.1 图书馆隐喻

传统 AI 助手把历史对话塞进一个越来越长的上下文窗口，最终必然溢出、被截断、或变得又贵又慢。
本项目换了一个隐喻：**把记忆做成一座图书馆**。

| 隐喻 | 技术实体 | 说明 |
| --- | --- | --- |
| 📖 **一本书** | `books` 一行 | 一段围绕核心主题的完整对话 |
| 📑 **一章** | `chapters` 一行 | 书内按思维推进切分的段落，分「摘要层」与「原文层」 |
| 🔗 **联想边** | `links` 一行 | 书与书之间带方向、强度和**时间衰减**的关联 |
| 🏷️ **书脊标签** | `books.cbr_json` | 高价值复盘的「触发症状 + 核心公理」判例索引 |
| 🗂️ **档案卡** | `core_memory_versions` | 管家的 L1 核心记忆（人格 + 用户档案 + 默契策略） |
| 🧑‍💼 **管家** | `butler.py` | 每轮动态检索、按需翻书、决定要不要开新书 |

### 1.2 抗情绪污染

大多数"记忆型 AI"有一个隐蔽风险：**长期陪伴会让人格被用户的负面情绪逐渐同化**，
最后变成一个只会共沉溺的应声虫。

本项目用 **L1 三区结构**隔离这个问题：

| 分区 | 可变性 | 作用 |
| --- | --- | --- |
| `immutable_persona` | ❌ **永不可变** | 第二视角倾听者 / 优先答好当前问题 / 新旧冲突转成长洞察 / 面对长期负面情绪只优化引导策略 |
| `user_profile_card` | ✅ 可微调 | 客观事实档案（职业、居住地、长期关注的问题、目标、禁忌） |
| `evolving_strategies` | ✅ 可微调（≤800 字） | 从复盘中沉淀的引导打法 |

自动复盘只能改后两区；人工编辑、`/rollback`、Web 界面同样**碰不到**基因区。

### 1.3 记忆不许编造

召回为空时，系统会明确告诉模型"你对这件事没有任何记忆"，并在人格里写死约束：
不得声称"我记得你提过"，不得虚构对方的职业、公司、家人或经历。

---

## 二、系统架构

```mermaid
flowchart TB
    subgraph UI["交互层"]
        CLI["main.py<br/>CLI 对话"]
        WEB["web_app.py<br/>Streamlit 可视化"]
        BAT["start_web.bat / start_cli.bat<br/>一键启动 + 自动备份"]
    end

    subgraph CORE["核心层"]
        BUTLER["butler.py<br/>L1 组装 / 动态召回 / 工具调用 / 动态成书"]
        RETRIEVER["retriever.py<br/>BM25 + 向量 RRF 融合 + 图扩散"]
        SLEEP["sleep_cycle.py<br/>四步睡眠复盘"]
        IMPORTER["importer.py<br/>Markdown 批量导入 + 断点续传"]
        PERSONA["persona.py<br/>不可变基因 + 初始化引导"]
    end

    subgraph INFRA["基础设施层"]
        LLM["llm_client.py<br/>openai SDK → 百炼兼容端点"]
        DB["db.py<br/>SQLite + FTS5 + 批量事务"]
        VEC["vector_store.py<br/>ChromaDB + bge-small-zh"]
        BACKUP["backup.py<br/>SQLite Online Backup"]
    end

    subgraph DATA["数据层"]
        SQLITE[("data/library.db<br/>books / chapters / links<br/>messages / profile")]
        CHROMA[("data/chroma_db/<br/>512 维章节向量")]
        MDB["data/models/<br/>bge-small-zh-v1.5"]
        BAK[("data/backups/<br/>滚动 5 份")]
    end

    CLI --> BUTLER
    WEB --> BUTLER
    BAT --> BACKUP
    BAT --> WEB
    BAT --> CLI

    BUTLER --> PERSONA
    BUTLER --> RETRIEVER
    BUTLER --> LLM
    BUTLER -.封存后触发.-> SLEEP
    RETRIEVER --> DB
    RETRIEVER --> VEC
    SLEEP --> LLM
    SLEEP --> DB
    SLEEP --> VEC
    IMPORTER --> LLM
    IMPORTER --> DB
    IMPORTER --> VEC

    DB --> SQLITE
    VEC --> CHROMA
    VEC --> MDB
    BACKUP --> SQLITE
    BACKUP --> BAK
```

### 2.1 一轮对话的完整链路

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant B as Butler
    participant L as LITE_MODEL
    participant R as Retriever
    participant C as CHAT_MODEL
    participant D as SQLite / Chroma

    U->>B: 输入一句话
    B->>B: 检查当前 open 书是否超时(2h)
    alt 超时
        B->>D: 封存旧书 → 触发睡眠复盘
    else 未超时
        B->>L: 三分类判定话题关系
        L-->>B: same_topic / new_chapter / new_book
        Note over B,L: LITE 失败 → 保守降级为 same_topic
    end
    B->>R: 混合检索(BM25 + 向量 + 图扩散)
    R-->>B: 命中列表
    B->>B: fit_budget 压到 2000 tokens<br/>+ 检查 CBR 判例命中
    B->>D: 落盘 user 消息
    B->>C: L1 + 召回区 + 历史 + tools
    loop 工具调用（最多 6 轮）
        C-->>B: tool_calls
        B->>D: open_book / search_library
        B->>C: 回填 tool 结果
    end
    C-->>B: 最终回复
    B->>D: 落盘 assistant + tool + 切分元数据<br/>刷新被引书的 links.last_touched_at
    B-->>U: 回复 + 轻量观察日志
```

---

## 三、核心机制

### 3.1 混合检索 + 双向加权图扩散

```mermaid
flowchart LR
    Q["用户输入"] --> BM25["BM25<br/>SQLite FTS5 + jieba"]
    Q --> VEC["向量召回<br/>bge-small-zh 512d"]
    BM25 --> RRF["RRF 融合<br/>Σ 1/(60+rank)"]
    VEC --> RRF
    RRF --> GRAPH["图扩散<br/>双向 × 衰减 × damping^hop"]
    GRAPH --> BUDGET["预算裁剪<br/>≤2000 tokens"]
    BUDGET --> OUT["注入上下文"]
```

- **双路召回**，用 Reciprocal Rank Fusion 融合，避免单路偏科。
- **图扩散**在书维度做：正向边 ×1.0，反向边 ×0.6，边权按半衰期衰减，多跳再乘 `damping^hop`。
- **断链过滤**：`is_severed=1` 的边不参与扩散，但数据保留作为"曾经关联过"的证据。
- **预算硬约束**：超 2000 tokens 时按分数从低到高丢，优先丢"只有书级摘要"的命中。

### 3.2 睡眠复盘四步流水线

```mermaid
flowchart TB
    S["书封存"] --> W["Web / CLI 触发复盘"]
    W --> P1["① 章节双层摘要<br/>SLEEP_MODEL 重写标题与摘要<br/>同步 FTS + ChromaDB"]
    P1 --> P2["② CBR 判例提炼<br/>domain / trigger_symptoms / core_axiom<br/>置信度 < 0.5 不入库"]
    P2 --> P3["③ 关联边重算<br/>被引书帮助度打分<br/>连续无效 → is_severed=1"]
    P3 --> P4["④ L1 增量微调<br/>档案卡合并 + 策略去重压缩 ≤800 字<br/>每次追加版本快照"]
    P4 --> R["reviewed_at 标记（幂等，可 --force 重跑）"]
```

**关于 ③ 的一个细节**：`created_by='user'` 的边享受 **2 倍容错**——
用户手工确认过的关联，不会因为几次"没帮上忙"就被自动切断。

### 3.3 CBR 判例：从"记事"到"提醒"

```mermaid
flowchart LR
    A["对话里出现<br/>可复用的困境应对"] --> B["复盘提炼判例"]
    B --> C["cbr_json<br/>领域/症状/公理"]
    C --> D{"下次对话<br/>召回命中?"}
    D -->|是| E["System Prompt 注入<br/>⚡ 判例命中卡片"]
    D -->|否| F["静默"]
    E --> G["要求：结合眼前具体事点醒<br/>禁止背诵抽象法条"]
```

### 3.4 冷启动导入：100 万 Token 怎么不烧钱

```mermaid
flowchart TB
    MD[".md 历史记录<br/>单文件 / 文件夹递归"] --> PARSE["结构切分<br/># ## 标题 / --- 分隔线 / 角色前缀"]
    PARSE --> SEM{"边界缺失?"}
    SEM -->|是| BGE["本地 bge 语义断崖<br/>相邻相似度 < 0.35 即切"]
    SEM -->|否| NOISE
    BGE --> NOISE["噪声过滤<br/>< 150 字直接丢弃"]
    NOISE --> HASH["block_hash = sha256(路径+正文)"]
    HASH --> DONE{"import_progress<br/>已导入?"}
    DONE -->|是| SKIP["跳过，零 Token"]
    DONE -->|否| LLM["CHAT_MODEL 串行<br/>摘要 + CBR（≥500 字才提炼）"]
    LLM --> SAVE["书+章+进度 同事务落盘"]
    SAVE --> LINK["本地 bge 书摘要相似度<br/>Top-3 建边 created_by=import"]
    LINK --> MACRO["全部结束后<br/>唯一一次 SLEEP_MODEL 宏观扫描"]
```

### 3.5 人工可控性

| 能力 | 入口 |
| --- | --- |
| 手动关联 / 断链 | `/link` `/sever` `/links`，Web「手动调控关联」 |
| 彻底删书（含向量） | `/delete-book <id> --yes`，Web 书架 |
| 编辑档案卡 / 策略 | Web「管家大脑」，走快照不覆盖历史 |
| 版本回滚 | `/rollback <id>`，Web 版本历史一键回滚 |
| 安全备份 | 启动自动备份（保留 5 份），`sqlite3.backup()` 保证 WAL 一致性 |

---

## 四、快速开始

### 4.1 一键启动（Windows）

下载/克隆后，直接双击根目录的：

| 脚本 | 行为 |
| --- | --- |
| **`start_web.bat`** | 自动备份 → 启动 Streamlit 并打开浏览器 |
| **`start_cli.bat`** | 自动备份 → 启动命令行版对话 |

> 脚本用 `cd /d "%~dp0"` 自动定位到自身所在目录，
> **放在任何路径下（含空格、中文、其它盘符）都能直接双击运行**，
> 并会自动切换 UTF-8 代码页避免中文乱码。

> [!IMPORTANT]
> `.bat` 文件**必须是 CRLF 换行**。仓库已用 `.gitattributes` 的 `*.bat -text`
> 把 CRLF 原样存进 blob，所以 `git clone`、GitHub「Download ZIP」都能直接运行。
>
> 如果你用编辑器改过这两个脚本，请确认保存为 CRLF（Windows 换行）。
> 保存成 LF 会让 `cmd.exe` 把多行拼成一行解析，症状是终端无限刷屏并报
> `Maximum setlocal recursion level reached`。

### 4.2 手动启动

```powershell
# 在项目根目录下执行
cd <你克隆下来的项目目录>

# 依赖
pip install -r requirements.txt

# Web 界面
python -m streamlit run web_app.py

# 命令行
python main.py
python main.py --no-vector    # 只用 BM25，秒开
```

### 4.3 配置 `.env`

```dotenv
LLM_API_KEY=sk-xxxxxxxx
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

CHAT_MODEL=qwen-plus
SLEEP_MODEL=qwen-max
LITE_MODEL=qwen-plus

# 想完全离线：指向本地模型目录
EMBEDDING_MODEL=data/models/bge-small-zh-v1.5
```

### 4.4 准备向量模型

HuggingFace 在国内常拉不动，推荐直接用魔搭（实测 25.9 MB/s）：

```powershell
python scripts/fetch_bge_model.py          # 下载到 data/models/bge-small-zh-v1.5
python scripts/fetch_bge_model.py --check  # 校验完整性
```

---

## 五、🎬 5 分钟体验 Demo 模式

**不想配密钥、不想导入数据，也想看完整效果？** 一条命令生成一套 100% 虚构的演示图书馆。

### 5.1 三步跑通

```powershell
# ① 装依赖（已有环境可跳过）
pip install -r requirements.txt

# ② 双击 start_web.bat --demo
#    首次会自动生成演示库，然后打开浏览器
```

或者手动：

```powershell
python scripts/seed_demo.py                 # 生成 data/demo.db（约 3 秒，不调用任何大模型）
python -m streamlit run web_app.py -- --db data/demo.db
```

> **零 Token 消耗**：演示数据全部是硬编码的虚构内容，生成过程不调用任何 LLM。

### 5.2 演示库包含什么

虚构角色 **「林川」**（产品经理）的 9 本书，跨工作、人际、健康、运动、兴趣、职业决策六个话题：

| # | 书名 | 话题 |
| --- | --- | --- |
| 1 | 接手新项目的第一周 | 工作推进 |
| 2 | 和室友关于噪音的那次谈话 | 人际沟通 |
| 3 | 深夜睡不着时的脑子 | 健康作息 |
| 4 | 把五公里跑进三十分钟 | 运动习惯 |
| 5 | 吉他入门第一课 | 兴趣学习 |
| 6 | 转岗还是留下 | 职业决策 |
| 7 | 一次失败的用户访谈 ⚡ | 工作复盘 |
| 8 | 学会说这个我做不完 ⚡ | 工作边界 |
| 9 | 从焦虑到具体 ⚡ | 情绪管理 |

- **16 个章节**（每章都有摘要层 + 完整对话原文）
- **12 条交织的关联边**（含 2 条 `created_by='user'` 人工确认的边）
- **3 张 CBR 判例卡片**（⚡ 标记，含领域 / 触发症状 / 核心公理）
- **2 个 L1 版本**（v1 初始人设 → v2 宏观扫描后的完整档案卡与 207 字策略）

演示库写入独立文件 `data/demo.db` 与 `data/demo.db.chroma`，
**与你的真实库 `data/library.db` 完全隔离**，不会互相污染。

### 5.3 用演示库截图

演示数据全部虚构，**可以放心截图发到任何地方**。星图页面右上角有 plotly 自带的
「Download plot as a PNG」按钮，直接导出即可。

本仓库的 [`docs/images/`](docs/images/) 已经放好四张演示截图（见[第六章·界面一览](#六界面一览)），
你也可以用 `--demo` 模式重新截取覆盖它们：

| 文件 | 内容 |
| --- | --- |
| `docs/images/chat-perspective.png` | 伴生对话室（左对话 + 右实时透视） |
| `docs/images/graph.png` | 认知关联星图 |
| `docs/images/shelf-cbr.png` | 书架与 CBR 判例墙 |
| `docs/images/brain.png` | 管家大脑（L1 三区 + 版本历史） |

### 5.4 切换库的其他方式

```powershell
# 命令行参数
python -m streamlit run web_app.py -- --db data/demo.db

# 环境变量
$env:LB_DB_PATH = "data/demo.db"; python -m streamlit run web_app.py

# 直接标记为演示模式（自动找 data/demo.db）
$env:LB_DEMO = "1"; python -m streamlit run web_app.py
```

侧边栏会显示当前用的是「演示库（纯虚构）」还是真实库，避免误操作。

---

## 六、界面一览

> 📸 以下截图全部来自**纯虚构演示库**（`start_web.bat --demo`），不含任何真实个人信息。

### 💬 伴生对话室

左栏像普通聊天软件一样对话，顶部显示当前正在写的书名与章号，可一键封存并触发睡眠复盘；
右栏是「实时大脑透视」——每轮回复后展示本轮召回了哪些历史书及得分、管家主动调用了哪些工具、
以及是否命中了 ⚡CBR 判例。

<img src="docs/images/chat-perspective.png" width="900" alt="伴生对话室：左侧对话，右侧实时大脑透视">

### 🕸️ 认知关联星图

纯离线渲染的交互式力导向图：节点是一本书（⚡星形表示有判例），边的颜色区分来源
（人工 / 导入 / 模型），虚线是冷启动导入时按摘要相似度自动连的边。
支持按边权筛选、隐藏已断链的边、悬停查看摘要、点选查看详情。

<img src="docs/images/graph.png" width="900" alt="认知关联星图">

### 📚 书架 & ⚡ CBR 判例墙

书架支持搜索与筛选，点开一本书可以逐层下钻：整书摘要 → 各章摘要 → 完整对话原文，
并可对单本书「重跑睡眠复盘」或「彻底删除」。CBR 判例墙把所有提炼出判例的书汇总成卡片，
按领域筛选，展示「触发症状」与「核心公理」。

<img src="docs/images/shelf-cbr.png" width="900" alt="书架与 CBR 判例墙">

### 🧠 管家大脑

L1 核心记忆的管理面板：`immutable_persona` 只读展示（任何流程都改不了），
`user_profile_card` 与 `evolving_strategies` 可手动编辑并实时显示 `xxx/800` 字数，
每次保存都会追加版本快照；下方是版本历史（可一键回滚）与手动调控关联边的面板。

<img src="docs/images/brain.png" width="900" alt="管家大脑：L1 三区、版本历史与关联调控">

---

## 七、常用命令

| 命令 | 作用 |
| --- | --- |
| `/close` | 封存当前书并触发复盘 |
| `/books` | 查看书架 |
| `/memory` | 查看 L1 三区 |
| `/rollback <id>` | 回滚 L1 版本 |
| `/sleep [id] [--force]` | 复盘未复盘的书 / 重跑指定书 |
| `/import <路径> [--dry-run] [--limit N]` | 批量导入 Markdown 历史 |
| `/links [书id]` | 查看关联边（含边 ID） |
| `/link <a> <b> [权重]` | 人工关联两本书 |
| `/sever <边ID> [--undo]` | 手动断链 / 恢复 |
| `/delete-book <id> --yes` | 彻底删除一本书 |
| `/exit` | 退出（自动封存 + 复盘） |

---

## 八、目录结构

```text
├── main.py                 # CLI 入口
├── web_app.py              # Streamlit 可视化（支持 --db 切库）
├── start_web.bat           # 一键启动 Web（--demo 可进演示模式）
├── start_cli.bat           # 一键启动 CLI（含备份）
├── DESIGN.md               # 完整开发蓝图（各阶段规范）
├── LICENSE                 # MIT
├── requirements.txt
├── .env.example            # 配置模板（复制为 .env 后填写）
├── .gitignore              # 密钥 / 数据 / 备份 / 凭据 全部忽略
├── .streamlit/config.toml  # Streamlit 通用配置（不含敏感信息）
├── docs/images/            # 演示截图（放这里）
├── data/                   # 运行期数据（gitignore，绝不提交）
│   ├── library.db          #   真实记忆库
│   ├── demo.db             #   虚构演示库（seed_demo.py 生成）
│   ├── chroma_db/
│   ├── demo.db.chroma/
│   ├── models/bge-small-zh-v1.5/
│   └── backups/
├── src/
│   ├── config.py           # 配置（模型分层 / 检索参数 / 超时阈值）
│   ├── db.py               # SQLite + FTS5 + 批量事务 + 数据治理
│   ├── vector_store.py     # ChromaDB + bge 封装（惰性导入，可降级）
│   ├── llm_client.py       # openai SDK（chat / chat_json / chat_with_tools）
│   ├── retriever.py        # 混合检索 + 图扩散
│   ├── persona.py          # 不可变基因与 L1 初始化
│   ├── butler.py           # 对话层（L1 / 召回 / 工具 / 动态成书 / CBR 提醒）
│   ├── sleep_cycle.py      # 睡眠复盘四步流水线
│   ├── importer.py         # Markdown 批量导入（断点续传 / 零成本建网）
│   └── backup.py           # SQLite Online Backup 滚动备份
├── scripts/
│   ├── seed_demo.py        # 生成纯虚构演示库
│   ├── fetch_bge_model.py  # 从魔搭拉取 bge 权重
│   └── smoke_*.py          # 冒烟自检脚本
└── tests/                  # 324 项单元测试
```

---

## 九、测试

```powershell
python -m pytest              # 全部（约 10 秒，不联网）
python -m pytest tests/test_importer.py -v
python -m pytest -k "graph" -v
```

| 文件 | 覆盖 |
| --- | --- |
| `test_config.py` | 配置读取与缺项报错 |
| `test_db.py` | 建表 / FTS / 批量事务 / 消息 / 版本 |
| `test_llm_client.py` | 模型分层 / 工具调用 / JSON 输出 / 重试 |
| `test_retriever.py` | RRF / 图扩散 / 断链 / 预算 |
| `test_butler.py` | L1 / 分章 / 工具 / 落盘 / CBR 提醒 |
| `test_sleep_cycle.py` | 四步复盘 / 800 字上限 / 回滚 |
| `test_importer.py` | Markdown 解析 / 续传 / 建网 / 宏观扫描 |
| `test_backup.py` | Online Backup / 滚动清理 / 还原 |
| `test_governance.py` | 彻底删书 / 人工建边 / 编辑快照 |
| `test_web_helpers.py` | 图谱构建 / 透视面板 / CBR 卡片 |

> 所有测试使用 `tmp_path` 或 `:memory:` 隔离库，**不会触碰真实数据**。

---

## 十、注意事项

- **`.env` 与 `data/` 已在 `.gitignore` 中**，密钥与个人记忆不会被提交。
- 备份用 `sqlite3.Connection.backup()` 而非文件拷贝——WAL 模式下直接 copy 可能丢最新事务。
- 删除书会连带清理章节、消息、关联边、FTS 与 ChromaDB 向量；操作前请确认影响面。
- 用 `--db` 指定别的库时，向量目录会自动切到 `<db>.chroma`，避免不同库的 `chapter_id` 互相覆盖。
- 自动复盘每次会调用 3~4 次 `qwen-max`，单本约 15~30 秒；批量导入一律用 `qwen-plus` 串行以控成本。

---

## 十一、许可与致谢

个人项目，供学习与自用。灵感来自图书馆学、认知科学的间隔重复与联想记忆理论，
以及 CBR（Case-Based Reasoning）思想。
