"""Library-Butler Agent · 可视化界面（Phase 5，Streamlit）。

启动：
    streamlit run web_app.py
    # 或双击 start_web.bat（会先自动备份）

四个页面：
    💬 伴生对话室   —— 左栏对话 + 右栏实时大脑透视
    🕸️ 认知关联星图 —— plotly 力导向图，纯离线渲染
    📚 书架 & CBR 墙 —— 藏书浏览下钻 + 判例卡片墙
    🧠 管家大脑     —— L1 核心记忆编辑、版本回滚、手动调控关联

数据安全：本应用直接读写 `data/library.db`。所有危险操作都有二次确认，
任何写操作前可用 `start_web.bat` 的自动备份兜底。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.butler import Butler  # noqa: E402
from src.config import Settings, get_settings  # noqa: E402
from src.db import LibraryDB  # noqa: E402

# ---------------------------------------------------------------- 常量

SOURCE_COLORS = {
    "user": "#2E86DE",     # 人工确认
    "import": "#8E44AD",   # 冷启动导入
    "model": "#16A085",    # 复盘推测
}
SOURCE_LABELS = {"user": "人工", "import": "导入", "model": "模型"}
STATUS_LABELS = {"open": "进行中", "sealed": "已封存"}


# ---------------------------------------------------------------- 库路径覆盖

#: 环境变量名（与 CLI 参数等价，便于脚本/容器指定）
ENV_DB = "LB_DB_PATH"
ENV_CHROMA = "LB_CHROMA_DIR"
ENV_DEMO = "LB_DEMO"


def _parse_cli_override() -> dict[str, str]:
    """解析 `streamlit run web_app.py -- --db data/demo.db` 里的 `--` 之后参数。"""
    overrides: dict[str, str] = {}
    args = sys.argv[1:]
    if "--" in args:
        args = args[args.index("--") + 1:]
    index = 0
    while index < len(args):
        token = args[index]
        if token in ("--db", "--chroma") and index + 1 < len(args):
            overrides[token.lstrip("-")] = args[index + 1]
            index += 2
            continue
        if token.startswith("--db="):
            overrides["db"] = token.split("=", 1)[1]
        elif token.startswith("--chroma="):
            overrides["chroma"] = token.split("=", 1)[1]
        elif token == "--demo":
            overrides["demo"] = "1"
        index += 1
    return overrides


def resolve_paths() -> tuple[str, str, str]:
    """决定本次会话使用哪个库，返回 `(db_path, chroma_dir, 来源说明)`。

    优先级：命令行参数 > 环境变量 > `.env` 默认值。
    选择演示库时，向量目录默认切到 `<db>.chroma`，与真实库完全隔离。
    """
    import os

    overrides = _parse_cli_override()
    settings = get_settings()

    db_value = overrides.get("db") or os.getenv(ENV_DB, "")
    is_demo = bool(overrides.get("demo")) or os.getenv(ENV_DEMO, "").lower() in ("1", "true", "yes")

    if not db_value and is_demo:
        db_value = str(PROJECT_ROOT / "data" / "demo.db")

    if not db_value:
        return str(settings.db_path), str(settings.chroma_dir), "默认库"

    db_path = Path(db_value).expanduser()
    if not db_path.is_absolute():
        db_path = (PROJECT_ROOT / db_path).resolve()

    chroma_value = overrides.get("chroma") or os.getenv(ENV_CHROMA, "")
    if chroma_value:
        chroma = Path(chroma_value).expanduser()
        if not chroma.is_absolute():
            chroma = (PROJECT_ROOT / chroma).resolve()
    else:
        # 关键：非默认库必须用独立向量目录，避免 chapter_id 互相覆盖
        chroma = db_path.with_name(db_path.name + ".chroma")

    label = "演示库（纯虚构）" if "demo" in db_path.name else "自定义库"
    return str(db_path), str(chroma), label


# ---------------------------------------------------------------- 资源缓存

@st.cache_resource(show_spinner="正在加载配置与数据库…")
def load_settings() -> Settings:
    return get_settings()


@st.cache_resource(show_spinner="正在加载向量模型（约 96MB，仅首次）…")
def load_vector_store(chroma_dir: str, embedding_model: str, collection: str = "chapters"):
    """缓存向量库实例：避免每次点击都重新加载 bge 模型。"""
    from src.vector_store import VectorStore

    settings = load_settings()
    store = VectorStore(
        persist_dir=chroma_dir,
        model_name=embedding_model,
        collection=collection,
        settings=settings,
    )
    # 触发一次初始化；注意必须赋值，裸表达式会被 Streamlit magic 渲染到页面上
    _ready = store.available
    return store


@st.cache_resource(show_spinner="正在初始化管家…")
def load_butler(
    db_path: str, chroma_dir: str, embedding_model: str, with_vector: bool, collection: str
):
    """缓存管家实例（含 DB / Retriever / LLMClient）。

    注意：settings 也要跟着切库，否则 butler.settings.db_path 会指向另一个库。
    """
    from dataclasses import replace

    settings = replace(
        load_settings(),
        db_path=Path(db_path),
        chroma_dir=Path(chroma_dir),
    )
    db = LibraryDB(str(settings.db_path))
    store = load_vector_store(chroma_dir, embedding_model, collection) if with_vector else None
    butler = Butler(db=db, settings=settings, vector_store=store, auto_review=True)
    butler.ensure_l1()
    return butler, db


def get_butler():
    settings = load_settings()
    with_vector = st.session_state.get("use_vector", True)
    db_path, chroma_dir, _label = resolve_paths()
    collection = "demo_chapters" if "demo" in Path(db_path).name else "chapters"
    return load_butler(
        db_path,
        chroma_dir,
        settings.embedding_model,
        with_vector,
        collection,
    )


def clear_caches() -> None:
    load_butler.clear()
    load_vector_store.clear()


# ---------------------------------------------------------------- 小工具

def book_title(db: LibraryDB, book_id: int) -> str:
    book = db.get_book(int(book_id))
    return book.get("title", f"#{book_id}") if book else f"#{book_id}"


def truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------- 页面：对话室

def render_chat() -> None:
    butler, db = get_butler()

    left, right = st.columns([3, 2], gap="large")

    # ---------------- 左栏：对话
    with left:
        context = butler.current_context()
        if context:
            st.markdown(
                f"**当前书**：《{context['title']}》 "
                f"第 {context['chapter_seq']} 章 / 共 {context['chapter_count']} 章"
                f"  ·  {context['message_count']} 条消息"
            )
        else:
            st.caption("还没有正在进行的书 —— 发第一句话就会自动开一本。")

        actions = st.columns([1, 1, 3])
        with actions[0]:
            if st.button("📕 封存并复盘", use_container_width=True,
                         disabled=context is None):
                with st.spinner("正在封存并触发睡眠复盘…"):
                    closed = butler.close_current_book()
                    reports = butler.run_pending_reviews()
                if closed:
                    st.success(f"已封存《{closed.title}》（{closed.chapter_count} 章）")
                for report in reports:
                    render_sleep_report(report)
                st.rerun()
        with actions[1]:
            if st.button("🔄 重置会话", use_container_width=True,
                         help="放开当前书（不封存），下一句话会开新书或接续未封存的书"):
                butler.detach_current_book()
                st.rerun()

        st.divider()

        dialogue = butler.recent_dialogue(limit=60)
        if not dialogue:
            st.info(f"开始和管家说点什么吧。它会自动检索你过去 {db.count('books')} 本书里的记忆。")

        for message in dialogue:
            avatar = "🧑" if message["role"] == "user" else "📚"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

        prompt = st.chat_input("和管家说点什么…")
        if prompt:
            st.session_state["last_perspective"] = None
            with st.chat_message("user", avatar="🧑"):
                st.markdown(prompt)

            try:
                with st.spinner("管家在想…"):
                    result = butler.respond(prompt)
            except Exception as exc:  # noqa: BLE001 - 页面不能因单轮失败白屏
                st.error(f"这一轮失败了：{exc}")
                st.caption("该轮已回滚，没有污染记忆。可以重试。")
                return

            st.session_state["last_perspective"] = build_perspective(db, result)
            with st.chat_message("assistant", avatar="📚"):
                st.markdown(result.reply)
            st.rerun()

    # ---------------- 右栏：实时透视
    with right:
        st.markdown("### 🧠 实时大脑透视")
        perspective = st.session_state.get("last_perspective")
        if not perspective:
            st.caption("每轮回复后，这里会显示本轮召回了什么、调用了什么工具、是否踩中判例。")
            return

        st.caption(f"本轮动作：{perspective['action_label']}")
        if perspective["reason"]:
            st.caption(f"↳ {perspective['reason']}")

        st.markdown(f"**🔍 召回 {perspective['recall_count']} 本**")
        if perspective["recalled"]:
            for hit in perspective["recalled"]:
                st.markdown(
                    f"- 《{hit['title']}》 · `{hit['score']:.4f}` · {hit['sources']}"
                )
        else:
            st.caption("本轮没有检索到相关历史")

        st.markdown(f"**🛠 工具调用 {perspective['tool_count']} 次**")
        if perspective["tools"]:
            for tool in perspective["tools"]:
                with st.expander(f"{tool['name']}（点开看返回）", expanded=False):
                    st.code(tool["result"] or "（空）", language="text")
        else:
            st.caption("本轮没调用工具")

        if perspective["cbr"]:
            st.markdown("### ⚡ CBR 判例命中")
            for card in perspective["cbr"]:
                st.warning(
                    f"**《{card['title']}》** · {card['domain']}\n\n"
                    f"**症状**：{'、'.join(card['symptoms'])}\n\n"
                    f"**公理**：{card['axiom']}"
                )
        else:
            st.caption("本轮未命中 CBR 判例")


def build_perspective(db: LibraryDB, result) -> dict:
    action_labels = {
        "same_topic": "同章继续",
        "new_chapter": "新开一章",
        "new_book": "封存旧书 · 开新书",
        "timeout_new_book": "超时强制换书",
    }
    recalled = [
        {
            "title": hit.book_title,
            "score": hit.score,
            "sources": hit.source,
            "book_id": hit.book_id,
        }
        for hit in result.recalled
    ]

    # 复用 butler 的判例逻辑，保证与真实注入内容一致
    cbr_cards: list[dict] = []
    seen: set[int] = set()
    for hit in result.recalled:
        book_id = int(hit.book_id)
        if book_id in seen:
            continue
        seen.add(book_id)
        book = db.get_book(book_id)
        if not book:
            continue
        cbr = book.get("cbr") or {}
        symptoms = [str(item) for item in (cbr.get("trigger_symptoms") or []) if str(item).strip()]
        axiom = str(cbr.get("core_axiom") or "").strip()
        if symptoms and axiom:
            cbr_cards.append(
                {
                    "title": book.get("title", ""),
                    "domain": cbr.get("cbr_domain") or "未标注",
                    "symptoms": symptoms,
                    "axiom": axiom,
                }
            )

    return {
        "action_label": action_labels.get(result.action, result.action),
        "reason": result.reason,
        "recalled": recalled,
        "recall_count": len(recalled),
        "tools": [
            {"name": tool.name, "args": tool.arguments, "result": tool.result}
            for tool in result.tools
        ],
        "tool_count": len(result.tools),
        "cbr": cbr_cards,
    }


def render_sleep_report(report) -> None:
    if getattr(report, "failed", False):
        st.error(f"复盘失败《{report.title}》：{report.error}")
        return
    if getattr(report, "skipped", False):
        st.caption(f"《{report.title}》已复盘过，跳过")
        return
    lines = [f"《{report.title}》复盘完成 · 更新 {report.chapter_updates} 章"]
    if report.cbr:
        lines.append(f"⚡ 提炼 CBR：{report.cbr.get('cbr_domain')}（{report.cbr.get('confidence')}）")
    if report.link_changes:
        lines.append("🔗 " + "；".join(change.describe() for change in report.link_changes[:4]))
    if report.memory_changed:
        lines.append(f"🧠 L1 → v{report.memory_version}")
    st.info("\n\n".join(lines))


# ---------------------------------------------------------------- 页面：星图

def build_graph_figure(nodes: list[dict], edges: list[dict], show_severed: bool) -> go.Figure:
    """用 networkx 算力导向布局，plotly 画交互图（纯离线）。"""
    graph = nx.Graph()
    for node in nodes:
        graph.add_node(node["id"])
    for edge in edges:
        graph.add_edge(edge["source"], edge["target"])

    # 断开的孤立节点也要有位置：按连通分量分别布局
    positions: dict[int, tuple[float, float]] = {}
    components = list(nx.connected_components(graph))
    grid = max(1, int(len(components) ** 0.5) + 1)
    for index, component in enumerate(components):
        subgraph = graph.subgraph(component)
        if len(component) == 1:
            only = next(iter(component))
            positions[only] = (0.0, 0.0)
            continue
        layout = nx.spring_layout(
            subgraph, seed=42, k=1.6 / max(1.0, len(component) ** 0.45), iterations=120
        )
        offset_x = (index % grid) * 14.0
        offset_y = (index // grid) * 14.0
        for node_id, (x, y) in layout.items():
            positions[node_id] = (float(x) * 10 + offset_x, float(y) * 10 + offset_y)

    by_id = {node["id"]: node for node in nodes}

    # 边：按来源分组，便于图例筛选
    edge_traces: list[go.BaseTraceType] = []
    styles = {
        "user": {"width": 2.4, "dash": "solid"},
        "import": {"width": 1.2, "dash": "dot"},
        "model": {"width": 1.6, "dash": "dash"},
    }
    for source in ("user", "import", "model"):
        subset = [
            edge for edge in edges
            if edge["created_by"] == source and (show_severed or not edge["is_severed"])
        ]
        if not subset:
            continue
        xs, ys = [], []
        for edge in subset:
            if edge["source"] not in positions or edge["target"] not in positions:
                continue
            x0, y0 = positions[edge["source"]]
            x1, y1 = positions[edge["target"]]
            xs.extend([x0, x1, None])
            ys.extend([y0, y1, None])
        if not xs:
            continue
        edge_traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(
                    width=styles[source]["width"],
                    color=SOURCE_COLORS[source],
                    dash=styles[source]["dash"],
                ),
                opacity=0.45,
                hoverinfo="none",
                name=f"{SOURCE_LABELS[source]}关联",
                legendgroup=source,
            )
        )

    # 节点：CBR 书用星形，其余用圆点
    node_x, node_y, texts, colors, sizes, symbols = [], [], [], [], [], []
    for node in nodes:
        if node["id"] not in positions:
            continue
        x, y = positions[node["id"]]
        node_x.append(x)
        node_y.append(y)
        texts.append(
            f"<b>《{node['title']}》</b><br>"
            f"主题：{node['topic'] or '—'}<br>"
            f"状态：{STATUS_LABELS.get(node['status'], node['status'])}<br>"
            f"{'⚡ CBR：' + node['cbr_domain'] if node['has_cbr'] else '无判例'}<br>"
            f"<i>{truncate(node['summary'], 90)}</i>"
        )
        colors.append("#E67E22" if node["has_cbr"] else "#5D6D7E")
        sizes.append(11 + min(9, len(node["summary"]) / 60))
        symbols.append("star" if node["has_cbr"] else "circle")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        marker=dict(size=sizes, color=colors, symbol=symbols, line=dict(width=1, color="#FFFFFF")),
        text=[
            truncate(by_id[node_id]["title"], 10)
            for node_id in [n["id"] for n in nodes if n["id"] in positions]
        ],
        textposition="bottom center",
        textfont=dict(size=9),
        hovertemplate="%{text}<extra></extra>",
        hovertext=texts,
        customdata=[n["id"] for n in nodes if n["id"] in positions],
        name="书籍",
        showlegend=False,
    )

    figure = go.Figure(data=[*edge_traces, node_trace])
    figure.update_layout(
        height=680,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="#0E1117",
        paper_bgcolor="#0E1117",
        font=dict(color="#E6E6E6"),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        hovermode="closest",
        dragmode="pan",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    return figure


def render_graph() -> None:
    _butler, db = get_butler()

    st.markdown("### 🕸️ 认知关联星图")
    st.caption("节点=一本书（⚡星形=有 CBR 判例）；边颜色=关联来源；点虚线=冷启动导入的相似度连边")

    controls = st.columns([2, 2, 2, 2])
    with controls[0]:
        min_weight = st.slider("最小边权", 0.0, 1.0, 0.0, 0.05)
    with controls[1]:
        show_severed = st.checkbox("显示已断链的边", value=False)
    with controls[2]:
        only_cbr = st.checkbox("只看有判例的书", value=False)
    with controls[3]:
        max_nodes = st.number_input("最多显示节点", min_value=10, max_value=400, value=120, step=10)

    nodes, edges = db.graph_view(include_severed=show_severed, min_weight=min_weight)

    if only_cbr:
        keep = {node["id"] for node in nodes if node["has_cbr"]}
        nodes = [node for node in nodes if node["id"] in keep]
        edges = [edge for edge in edges if edge["source"] in keep and edge["target"] in keep]

    if len(nodes) > max_nodes:
        degree: dict[int, int] = {}
        for edge in edges:
            degree[edge["source"]] = degree.get(edge["source"], 0) + 1
            degree[edge["target"]] = degree.get(edge["target"], 0) + 1
        ranked = sorted(
            nodes,
            key=lambda node: (degree.get(node["id"], 0), node["importance"]),
            reverse=True,
        )
        nodes = ranked[: int(max_nodes)]
        keep = {node["id"] for node in nodes}
        edges = [edge for edge in edges if edge["source"] in keep and edge["target"] in keep]
        st.caption(f"节点过多，已按连接度显示前 {len(nodes)} 本")

    if not nodes:
        st.warning("当前筛选条件下没有书。")
        return

    st.plotly_chart(
        build_graph_figure(nodes, edges, show_severed),
        use_container_width=True,
        key="library_graph",
    )

    stats = st.columns(4)
    stats[0].metric("书籍", len(nodes))
    stats[1].metric("关联边", len(edges))
    stats[2].metric("有判例", sum(1 for node in nodes if node["has_cbr"]))
    severed_total = sum(1 for edge in db.list_links(include_severed=True) if edge.get("is_severed"))
    stats[3].metric("已断链", severed_total)

    st.divider()
    st.markdown("#### 查看某本书")
    options = {f"[{node['id']}] {node['title']}": node["id"] for node in nodes}
    picked = st.selectbox("选择书籍", list(options), key="graph_pick")
    if picked:
        render_book_detail(db, options[picked])


# ---------------------------------------------------------------- 页面：书架 & CBR

def render_shelf() -> None:
    _butler, db = get_butler()

    tab_shelf, tab_cbr = st.tabs(["📚 书架", "⚡ CBR 判例墙"])

    with tab_shelf:
        st.markdown("### 📚 图书馆书架")
        controls = st.columns([3, 1, 1])
        with controls[0]:
            keyword = st.text_input("搜索书名 / 主题 / 摘要", placeholder="例如：背单词、汇报、失眠")
        with controls[1]:
            status_filter = st.selectbox("状态", ["全部", "open", "sealed"])
        with controls[2]:
            only_cbr = st.checkbox("只看有判例", value=False)

        books = db.list_books(status=None if status_filter == "全部" else status_filter, limit=500)
        if keyword.strip():
            needle = keyword.strip().lower()
            books = [
                book for book in books
                if needle in (book.get("title") or "").lower()
                or needle in (book.get("topic") or "").lower()
                or needle in (book.get("summary") or "").lower()
            ]
        if only_cbr:
            books = [book for book in books if book.get("cbr")]

        st.caption(f"共 {len(books)} 本")

        for book in books[:200]:
            chapters = db.list_chapters(int(book["id"]))
            badge = " ⚡" if book.get("cbr") else ""
            with st.expander(
                f"[{book['id']}] 《{book['title']}》{badge} · "
                f"{STATUS_LABELS.get(book['status'], book['status'])} · {len(chapters)} 章"
            ):
                render_book_detail(db, int(book["id"]), show_actions=True)

    with tab_cbr:
        st.markdown("### ⚡ CBR 判例墙")
        butler, _ = get_butler()
        cards = butler.cbr_cards(limit=500)
        st.caption(f"共 {len(cards)} 条判例")

        domains = sorted({card["domain"] for card in cards})
        picked_domains = st.multiselect("按领域筛选", domains, default=[])
        if picked_domains:
            cards = [card for card in cards if card["domain"] in picked_domains]

        columns = st.columns(2)
        for index, card in enumerate(cards):
            with columns[index % 2]:
                st.markdown(
                    f"#### ⚡ 《{card['title']}》\n"
                    f"**领域**：`{card['domain']}` · 置信度 `{card['confidence']:.2f}`"
                )
                st.markdown("**触发症状**")
                st.markdown("\n".join(f"- {item}" for item in card["symptoms"]))
                st.success(f"**核心公理**：{card['axiom']}")
                st.caption(truncate(card["summary"], 160))
                st.divider()


def render_book_detail(db: LibraryDB, book_id: int, show_actions: bool = False) -> None:
    """整书摘要 → 各章摘要 → 完整原文，逐层下钻。"""
    book = db.get_book(int(book_id))
    if not book:
        st.warning(f"没有 id={book_id} 的书。")
        return

    st.markdown(f"#### 《{book['title']}》")
    meta = st.columns(4)
    meta[0].caption(f"状态 {STATUS_LABELS.get(book['status'], book['status'])}")
    meta[1].caption(f"主题 {book.get('topic') or '—'}")
    meta[2].caption(f"重要度 {float(book.get('importance') or 0.5):.2f}")
    meta[3].caption(f"已复盘 {'是' if book.get('reviewed_at') else '否'}")

    st.markdown("**整书摘要**")
    st.info(book.get("summary") or "（暂无摘要）")

    if book.get("cbr"):
        cbr = book["cbr"]
        st.warning(
            f"⚡ CBR · {cbr.get('cbr_domain')}\n\n"
            f"症状：{'、'.join(cbr.get('trigger_symptoms') or [])}\n\n"
            f"公理：{cbr.get('core_axiom')}"
        )

    chapters = db.list_chapters(int(book_id))
    st.markdown(f"**章节（{len(chapters)}）**")
    for chapter in chapters:
        with st.expander(f"第 {chapter['seq']} 章 · {chapter.get('title') or '未命名'} · {chapter['char_count']} 字"):
            st.markdown(f"*摘要*：{chapter.get('summary') or '（无）'}")
            body = chapter.get("raw_text") or "（本章暂无原文）"
            st.text_area(
                "完整原文",
                body,
                height=260,
                key=f"raw_{book_id}_{chapter['id']}",
                label_visibility="collapsed",
            )

    if show_actions:
        st.divider()
        actions = st.columns([1, 1, 2])
        with actions[0]:
            if st.button("🔄 重跑复盘", key=f"review_{book_id}"):
                butler, _ = get_butler()
                with st.spinner("正在复盘…"):
                    report = butler.run_sleep_for(int(book_id), force=True)
                render_sleep_report(report)
                st.rerun()
        with actions[1]:
            confirm = st.checkbox("确认删除", key=f"del_ok_{book_id}")
            if st.button("🗑 彻底删除", key=f"del_{book_id}", disabled=not confirm):
                impact = db.delete_book(int(book_id))
                butler, _ = get_butler()
                db.delete_book_vectors(butler.vector_store, impact.get("chapter_ids", []))
                st.success(f"已彻底删除《{impact.get('title', '')}》")
                clear_caches()
                st.rerun()


# ---------------------------------------------------------------- 页面：大脑

def render_brain() -> None:
    butler, db = get_butler()

    memory = butler.memory_view()

    st.markdown("### 🧠 管家大脑 · L1 核心记忆")

    st.markdown("#### ① 不可变基因（只读）")
    st.caption("这是管家的人格底线，任何流程（含自动复盘）都不得改写。")
    st.text_area(
        "immutable_persona",
        memory["immutable_persona"],
        height=220,
        disabled=True,
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("#### ② 客观事实档案卡")
    st.caption("人工修改会立即生成新版本快照，可随时回滚；历史版本不会被覆盖。")
    card_text = st.text_area(
        "user_profile_card",
        json.dumps(memory["user_profile_card"], ensure_ascii=False, indent=2),
        height=220,
    )
    if st.button("💾 保存档案卡", key="save_card"):
        try:
            parsed = json.loads(card_text)
            if not isinstance(parsed, dict):
                raise ValueError("档案卡必须是一个 JSON 对象")
            version = db.update_profile_card(parsed, reason="manual: Web 编辑档案卡")
            st.success(f"已保存，生成新版本 v{version}")
            st.rerun()
        except json.JSONDecodeError as exc:
            st.error(f"JSON 格式错误：{exc}")

    st.divider()
    st.markdown("#### ③ 动态默契策略")
    limit = int(memory["strategy_limit"])
    strategies = st.text_area(
        "evolving_strategies",
        memory["evolving_strategies"],
        height=220,
        help=f"硬上限 {limit} 字，超限会被拒绝保存",
    )
    used = len(strategies)
    ratio = used / limit if limit else 0
    progress = st.progress(min(1.0, ratio), text=f"{used}/{limit} 字")
    if used > limit:
        st.error(f"已超出 {used - limit} 字，请精简后再保存（超限会被数据库拒绝）。")
    if st.button("💾 保存策略", key="save_strategy", disabled=used > limit):
        try:
            version = db.update_strategies(strategies, reason="manual: Web 编辑策略")
            st.success(f"已保存，生成新版本 v{version}")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    st.divider()
    st.markdown("#### ④ 版本历史")
    versions = db.list_core_versions(limit=50)
    for version in versions:
        tag = "🟢 当前" if version["version_id"] == memory["version_id"] else ""
        with st.expander(
            f"v{version['version_id']} · {version.get('change_reason') or '—'} "
            f"· {version.get('strategy_chars', 0)} 字 {tag}",
            expanded=False,
        ):
            st.caption(f"创建时间：{version.get('created_at')} · 来源书：{version.get('source_book_id')}")
            st.markdown("**档案卡**")
            st.json(version.get("user_profile_card") or {})
            st.markdown("**策略**")
            st.text(version.get("evolving_strategies") or "（空）")
            if version["version_id"] != memory["version_id"]:
                if st.button(f"↩ 回滚到 v{version['version_id']}", key=f"rb_{version['version_id']}"):
                    new_version = butler.rollback_memory(int(version["version_id"]))
                    st.success(f"已回滚，生成新版本 v{new_version}")
                    st.rerun()

    st.divider()
    st.markdown("#### ⑤ 手动调控关联")
    books = db.list_books(limit=500)
    options = {f"[{book['id']}] {book['title']}": int(book["id"]) for book in books}

    if len(options) >= 2:
        cols = st.columns([2, 2, 1, 1])
        with cols[0]:
            left_title = st.selectbox("书 A", list(options), key="link_a")
        with cols[1]:
            right_title = st.selectbox("书 B", list(options), key="link_b", index=1)
        with cols[2]:
            weight = st.slider("权重", 0.0, 1.0, 0.8, 0.05, key="link_w")
        with cols[3]:
            st.write("")
            if st.button("🔗 建立关联", use_container_width=True):
                if options[left_title] == options[right_title]:
                    st.error("不能关联同一本书。")
                else:
                    db.link_books(options[left_title], options[right_title], weight=weight)
                    st.success("已建立人工关联（created_by=user）")
                    st.rerun()

    st.markdown("**现有边**")
    edges = db.list_links(include_severed=True)
    st.caption(f"共 {len(edges)} 条")
    for edge in edges[:300]:
        src = book_title(db, int(edge["src_book_id"]))
        dst = book_title(db, int(edge["dst_book_id"]))
        severed = bool(edge.get("is_severed"))
        cols = st.columns([5, 2, 2, 1])
        cols[0].caption(f"`#{edge['id']}` 《{truncate(src, 16)}》 ↔ 《{truncate(dst, 16)}》")
        cols[1].caption(f"{float(edge['weight']):.2f} · {SOURCE_LABELS.get(edge.get('created_by'), '?')}")
        cols[2].caption("🔴 已断链" if severed else "🟢 正常")
        with cols[3]:
            if severed:
                if st.button("恢复", key=f"unsev_{edge['id']}"):
                    db.unsever_link_by_id(int(edge["id"]))
                    st.rerun()
            else:
                if st.button("断链", key=f"sev_{edge['id']}"):
                    db.sever_link_by_id(int(edge["id"]))
                    st.rerun()

    st.divider()
    st.markdown("#### ⑥ 数据卫生")
    orphans = db.count_orphan_vectors(butler.vector_store)
    cols = st.columns([2, 2, 2, 2])
    cols[0].metric("书籍", db.count("books"))
    cols[1].metric("章节", db.count("chapters"))
    cols[2].metric("关联边", db.count("links"))
    cols[3].metric("孤儿向量", len(orphans))
    if orphans:
        if st.button(f"🧹 清理 {len(orphans)} 个孤儿向量"):
            butler.vector_store.delete(orphans)
            st.success("已清理")
            st.rerun()
    _db_path, _chroma_dir, _label = resolve_paths()
    st.caption(f"数据库：{_db_path} · 向量库：{_chroma_dir}")


# ---------------------------------------------------------------- 入口

def main() -> None:
    st.set_page_config(
        page_title="图书馆管家 · Library-Butler",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    settings = load_settings()
    db_path, chroma_dir, lib_label = resolve_paths()
    is_demo = "demo" in Path(db_path).name

    with st.sidebar:
        st.title("📚 图书馆管家")
        st.caption("类图书馆记忆架构 · 个人认知伴生 Agent")

        if is_demo:
            st.success(f"🧪 {lib_label}\n\n`{Path(db_path).name}`")
        else:
            st.info(f"📚 {lib_label}：`{Path(db_path).name}`")

        st.divider()

        page = st.radio(
            "导航",
            ["💬 伴生对话室", "🕸️ 认知关联星图", "📚 书架 & 判例墙", "🧠 管家大脑"],
            label_visibility="collapsed",
        )

        st.divider()
        st.checkbox("启用向量检索", value=True, key="use_vector",
                    help="关闭后只用 BM25，检索更快但语义召回变弱")
        if st.button("♻️ 重载模型与数据"):
            clear_caches()
            st.rerun()

        st.divider()
        st.caption("模型")
        st.code(
            f"CHAT  {settings.chat_model}\n"
            f"LITE  {settings.lite_model}\n"
            f"SLEEP {settings.sleep_model}",
            language="text",
        )

        db = LibraryDB(str(Path(db_path)))
        stats = st.columns(2)
        stats[0].metric("藏书", db.count("books"))
        stats[1].metric("边", db.count("links"))
        db.close()

        if not is_demo:
            st.caption("💡 想看无隐私的演示数据？\n双击 `start_web.bat --demo`")

    try:
        if page.startswith("💬"):
            render_chat()
        elif page.startswith("🕸️"):
            render_graph()
        elif page.startswith("📚"):
            render_shelf()
        else:
            render_brain()
    except Exception as exc:  # noqa: BLE001 - 页面级兜底，避免整站白屏
        st.error(f"页面渲染出错：{exc}")
        st.exception(exc)


if __name__ == "__main__":
    main()