"""一键生成「纯虚构 Demo 图书馆」，用于开源展示与截图。

特点
----
* **完全离线**：所有书籍、摘要、原文、CBR、L1 档案都是硬编码的虚构内容，
  不调用任何大模型，几秒内完成。
* **100% 虚构**：角色「林川」及其全部经历均为编写，与现实无关。
* **独立库**：默认写入 `data/demo.db` 与 `data/demo.db.chroma`，
  **绝不触碰**真实库 `data/library.db` / `data/chroma_db/`。
* 向量写入依赖本地 bge 模型；模型不可用时自动跳过（书架与星图仍可正常浏览）。

用法：
    python scripts/seed_demo.py                # 生成（已存在则先备份后重建）
    python scripts/seed_demo.py --force        # 强制重建
    python scripts/seed_demo.py --no-vector    # 跳过向量写入（无模型也能跑）

生成后启动：
    start_web.bat --demo
    # 或：python -m streamlit run web_app.py -- --db data/demo.db
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:  # pragma: no cover
        pass

from src.config import get_settings  # noqa: E402
from src.db import LibraryDB  # noqa: E402
from src.persona import IMMUTABLE_PERSONA  # noqa: E402

DEMO_ROOT = PROJECT_ROOT / "data"
DEMO_DB = DEMO_ROOT / "demo.db"
DEMO_CHROMA = DEMO_ROOT / "demo.db.chroma"

#: 演示时间线的起点（虚构）
TIMELINE_START = datetime(2026, 3, 2, 9, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------- 数据结构

@dataclass
class DemoChapter:
    title: str
    summary: str
    turns: list[tuple[str, str]]  # (role, content)


@dataclass
class DemoBook:
    key: str
    title: str
    topic: str
    summary: str
    day_offset: int
    chapters: list[DemoChapter]
    cbr: dict | None = None
    importance: float = 0.6


@dataclass
class DemoLink:
    src: str
    dst: str
    weight: float
    created_by: str = "model"


# ---------------------------------------------------------------- 虚构内容
#
# 全部内容为演示而编写。角色「林川」为虚构人物，任何与现实的重合均属巧合。

BOOKS: list[DemoBook] = [
    DemoBook(
        key="project",
        title="接手新项目的第一周",
        topic="工作推进",
        summary=(
            "林川第一次独立负责教育硬件的软件项目，接手后才发现需求文档与实际情况有多处出入。"
            "对话梳理了「先摸清现状再谈排期」的思路，并约定用一页纸列出所有未决问题，"
            "在周会前逐个找相关同事确认。"
        ),
        day_offset=0,
        importance=0.78,
        chapters=[
            DemoChapter(
                title="需求文档和现实对不上",
                summary="林川发现需求文档里的字段与现有系统不一致，一度想在周会上直接提出风险，但又担心显得准备不足。",
                turns=[
                    ("user", "我接手了一个项目，翻需求文档的时候发现里面写的字段跟现在系统里的对不上，差了好几个。"),
                    ("assistant", "先别急着在周会上抛风险。你现在缺的不是结论，是证据：具体哪几个字段对不上、影响哪些功能、谁会受影响。"),
                    ("user", "我怕说出来显得我连文档都没看明白。"),
                    ("assistant", "换个说法就不一样了：不是「文档错了」，而是「文档与目前系统有 X 处不一致，需要确认以哪边为准」。前者听起来像指责，后者是一个待决问题。"),
                ],
            ),
            DemoChapter(
                title="先摸清现状再谈排期",
                summary="约定先不做排期承诺，用一页纸列出全部未决项，逐个找相关同事确认后再给出时间。",
                turns=[
                    ("user", "那排期怎么给？老板一直在催。"),
                    ("assistant", "给一个带条件的排期：「如果这几处本周内能确认，我可以在下周三前给出可执行的时间表」。有条件的承诺比拍脑袋的日期更安全。"),
                    ("user", "听起来像是在给自己留退路。"),
                    ("assistant", "这是在给判断留输入。信息不全时给出的确定答案，本质上是在赌。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="roommate",
        title="和室友关于噪音的那次谈话",
        topic="人际沟通",
        summary=(
            "室友习惯深夜外放视频，林川连续一周没睡好却一直没开口。对话帮他区分了「表达需求」"
            "与「指责对方」，并演练了一段以自己感受为主语的开场白，最终完成了一次平和的沟通。"
        ),
        day_offset=4,
        importance=0.62,
        chapters=[
            DemoChapter(
                title="忍了一周才开口",
                summary="林川担心提出来会破坏关系，所以一直忍着；忍耐的代价是持续的睡眠不足和隐约的怨气。",
                turns=[
                    ("user", "我室友每天晚上外放视频到一两点，我戴着耳塞也睡不着，但我一直没好意思说。"),
                    ("assistant", "忍了一周没说是吗？那这一周你其实付了两笔成本：睡眠，和积累起来的情绪。后一笔往往比第一笔更难处理。"),
                    ("user", "对，我现在看到他就有火。"),
                    ("assistant", "所以越晚说，越容易带着火气说。现在说反而比下周说更温和。"),
                ],
            ),
            DemoChapter(
                title="用「我」开头",
                summary="把开场白从「你能不能别外放」改成描述自己的处境，降低对方的防御。",
                turns=[
                    ("user", "那我第一句该怎么说？"),
                    ("assistant", "以你自己为主语，不要以他的行为为主语。比如：「我最近睡眠很差，晚上有点声音就醒，想跟你商量个事。」——这是求助，不是指控。"),
                    ("user", "然后再说具体的时间？"),
                    ("assistant", "对，给一个具体的、可执行的请求：「十二点以后能不能戴耳机？」比「你小声点」有用得多。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="insomnia",
        title="深夜睡不着时的脑子",
        topic="健康作息",
        summary=(
            "林川描述躺下后思绪纷杂、越努力睡越清醒的体验。对话解释了「努力入睡」本身会提高唤醒水平，"
            "并给出了把念头外化到纸上、固定起床时间等可执行的做法。"
        ),
        day_offset=9,
        importance=0.85,
        chapters=[
            DemoChapter(
                title="越努力睡越清醒",
                summary="林川尝试「强迫自己睡着」，结果反而更清醒，并伴随对第二天状态的担忧。",
                turns=[
                    ("user", "一躺下脑子就开始转，想项目、想白天说错的话，越想越清醒。我试过硬逼自己睡，结果更精神。"),
                    ("assistant", "因为「努力入睡」本身是一件需要警觉的事——你在监控自己有没有睡着，这种监控就是唤醒。越想睡，越睡不着，是个闭环。"),
                    ("user", "那怎么办，总不能不管吧。"),
                    ("assistant", "管的方式要换：不去管睡不睡得着，去管「脑子里的东西有没有地方放」。"),
                ],
            ),
            DemoChapter(
                title="把念头放到纸上",
                summary="约定睡前九十分钟把盘旋的事写成清单，并固定起床时间，用白天的困意倒推夜晚的睡意。",
                turns=[
                    ("user", "具体怎么做？"),
                    ("assistant", "睡前九十分钟，拿张纸把脑子里所有悬着的事写下来，不写解决方案，只写下来。写完合上，告诉自己「明天处理」。这个动作的作用是把它们从内存挪到硬盘。"),
                    ("user", "起床时间也要固定？我周末一般睡到中午。"),
                    ("assistant", "尽量固定，包括周末。睡眠是靠「清醒时长」积累出来的压力，周末补觉会把这份压力泄掉，晚上又睡不着。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="running",
        title="把五公里跑进三十分钟",
        topic="运动习惯",
        summary=(
            "林川想提升五公里成绩，但一开始就跑太快导致每次都很痛苦。对话调整为以心率区间为主的"
            "轻松跑，并解释了「大部分时间要慢」的训练逻辑。"
        ),
        day_offset=13,
        importance=0.55,
        chapters=[
            DemoChapter(
                title="每次都跑得太用力",
                summary="林川把每次都当成测试，导致恢复不足、主观痛苦度高，难以坚持。",
                turns=[
                    ("user", "我想把五公里跑进三十分钟，但每次跑完都累得不行，第二天完全不想动。"),
                    ("assistant", "你大概是把每一次都当成了考试。训练里真正有效的大部分跑量应该是「能边跑边说话」的强度。"),
                    ("user", "那不会太慢吗，能进步吗？"),
                    ("assistant", "慢跑积累的是有氧基础，快跑只是最后的点缀。业余跑者常见的问题不是练得不够狠，是每次都太狠导致练不下去。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="guitar",
        title="吉他入门第一课",
        topic="兴趣学习",
        summary=(
            "林川买了吉他三个月没拆封，担心自己「没有天赋」。对话把目标从「弹好一首歌」拆成"
            "每天十分钟的和弦转换练习，并强调初期手指痛是必经过程。"
        ),
        day_offset=17,
        importance=0.42,
        chapters=[
            DemoChapter(
                title="买了三个月没拆封",
                summary="完美主义让林川迟迟不敢开始，担心弹得难听。",
                turns=[
                    ("user", "我三个月前买了把吉他，到现在还没拆封。总觉得等我准备好了再开始。"),
                    ("assistant", "「准备好」是个不会到来的时间点。乐器这件事，前两周注定难听，这是过程本身，不是你没天赋的证据。"),
                    ("user", "那我从哪儿开始？"),
                    ("assistant", "每天十分钟，只练两个和弦之间的切换，不用弹歌。两周后你会发现自己能切换了，那时候再谈弹歌。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="career",
        title="转岗还是留下",
        topic="职业决策",
        summary=(
            "林川在内部转岗机会与原岗位之间摇摆。对话没有替他做决定，而是把「要不要转」"
            "拆成几个可验证的问题：转过去具体做什么、谁带你、三个月后怎么判断这一步走对了。"
        ),
        day_offset=22,
        importance=0.88,
        chapters=[
            DemoChapter(
                title="两个选项都说得通",
                summary="林川列出转岗的吸引点与留下的理由，发现两边都是抽象的好处，缺少可验证的信息。",
                turns=[
                    ("user", "公司有个内部转岗机会，去做偏研究的方向。我现在做产品，做得也还行，但总觉得没劲。"),
                    ("assistant", "「没劲」是个信号，但它指向的可能不是岗位，是别的东西。先别急着换，我们把两个选项都摊开看。"),
                    ("user", "转过去的好处是新鲜，坏处是重新开始。留下就是稳定，但可能一直这样。"),
                    ("assistant", "这些都是抽象的判断。换成可验证的问题：转过去具体做哪类研究？谁带你？三个月后用什么标准判断这一步走对了？"),
                ],
            ),
            DemoChapter(
                title="先小范围验证",
                summary="约定先申请参与一个研究方向的真实任务，用两个月试水，再决定是否正式转岗。",
                turns=[
                    ("user", "如果这些问题我都答不上来，是不是就不该转？"),
                    ("assistant", "答不上来说明信息不够，而不是不该转。先去问，问完再决定。决策的质量取决于信息，不取决于纠结的时长。"),
                    ("user", "那我能不能先跟着做一点？"),
                    ("assistant", "这是最好的办法。用两个月做一个小任务，你的身体会比脑子更早给出答案。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="interview",
        title="一次失败的用户访谈",
        topic="工作复盘",
        summary=(
            "林川主持的用户访谈几乎没拿到有效信息，因为全程在验证自己的假设。对话复盘出"
            "「提问方式提前预设了答案」这一根因，并给出了开放式提问与追问的具体改法。"
        ),
        day_offset=27,
        importance=0.75,
        cbr={
            "cbr_domain": "工作推进",
            "trigger_symptoms": [
                "访谈/沟通拿不到真实信息",
                "对方只说好听话",
                "自己一直在解释方案而不是提问",
                "事后发现全程在验证假设",
            ],
            "core_axiom": "想让对方说真话，就把问题从「是不是这样」换成「上次具体发生了什么」。",
            "confidence": 0.92,
        },
        chapters=[
            DemoChapter(
                title="问了十个问题，什么都没问到",
                summary="访谈全程使用封闭式问题，用户不断点头，但结束后无法提炼任何可用结论。",
                turns=[
                    ("user", "我今天做了一场用户访谈，准备了十个问题，结果全程用户在点头，回来一看笔记什么有用的信息都没有。"),
                    ("assistant", "你的问题是不是大多能用「是/不是」回答？比如「你觉得这个功能有用吗」。"),
                    ("user", "……确实是。我还问了他会不会用。"),
                    ("assistant", "那他会点头是因为礼貌，不是因为有需求。封闭式问题在访谈里几乎只能拿到社交答案。"),
                ],
            ),
            DemoChapter(
                title="换成问具体发生过什么",
                summary="把问题改写成追问具体场景与行为，让答案落在事实上而非态度上。",
                turns=[
                    ("user", "那该怎么问？"),
                    ("assistant", "从「你觉得」换成「上次」。比如：「你上一次遇到这个问题是什么时候？当时你做了什么？」人回忆具体事件时会给出细节，评价时会给出客套。"),
                    ("user", "如果他就是不记得呢？"),
                    ("assistant", "那本身也是信息：说明这个痛点发生频率低，不值得优先做。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="boundary",
        title="学会说这个我做不完",
        topic="工作边界",
        summary=(
            "林川连续接了三个「顺手做一下」的需求，交付质量下滑并被指出问题。对话复盘出"
            "「来者不拒」的隐性代价，并约定用「现在手上有什么 + 需要谁来决定优先级」的方式回应。"
        ),
        day_offset=33,
        importance=0.8,
        cbr={
            "cbr_domain": "工作边界",
            "trigger_symptoms": [
                "总被塞额外的活",
                "不好意思拒绝别人",
                "同时接了多个任务导致质量下滑",
                "熬夜补进度仍然赶不上",
            ],
            "core_axiom": "拒绝不是把事推回去，而是把「排优先级」这件事交还给有权决定的人。",
            "confidence": 0.88,
        },
        chapters=[
            DemoChapter(
                title="三个顺手做一下",
                summary="一周内接下三个额外需求，导致主线任务延期，并在评审中被质疑质量。",
                turns=[
                    ("user", "这周有三个同事找我「顺手做一下」，我都答应了，结果自己的活拖到周五还没做完，评审的时候被说质量不行。"),
                    ("assistant", "你答应的那一刻，其实是在替对方做一个决定：默认自己的排期可以被挤。这个决定本该由你和你的负责人一起做。"),
                    ("user", "但拒绝别人很难开口，好像不配合。"),
                    ("assistant", "所以要换的不是态度，是句式。不是「我做不了」，而是「可以，但我手上这两件会顺延，你想让我先做哪个？」"),
                ],
            ),
            DemoChapter(
                title="把优先级交回去",
                summary="用「列出当前负载 + 请对方决定顺序」的方式回应，既没拒绝也没无限承接。",
                turns=[
                    ("user", "这样说的话，对方会不会觉得我在推责任？"),
                    ("assistant", "你是在提供信息，并请对方做他本该做的排序。如果他坚持都要，那就是他的负责人在超配资源，问题浮出水面反而是好事。"),
                    ("user", "明白了，我明天试一试。"),
                ],
            ),
        ],
    ),
    DemoBook(
        key="anxiety",
        title="从焦虑到具体",
        topic="情绪管理",
        summary=(
            "林川描述一种弥漫的、说不清来源的焦虑。对话帮他把「我很焦虑」拆成具体的事件、"
            "身体反应与可执行的下一步，并区分了「能控制的」和「只能等待的」。"
        ),
        day_offset=40,
        importance=0.9,
        cbr={
            "cbr_domain": "情绪管理",
            "trigger_symptoms": [
                "说不清来源的弥漫性焦虑",
                "反复预演最坏结果",
                "注意力涣散、坐不住",
                "越想越乱、无法开始做事",
            ],
            "core_axiom": "焦虑一旦被写成具体的事件和下一步，就会从弥漫的情绪变成可处理的任务。",
            "confidence": 0.9,
        },
        chapters=[
            DemoChapter(
                title="说不清在担心什么",
                summary="林川感到持续的紧绷，但无法指出具体担心的对象，因而无从下手。",
                turns=[
                    ("user", "最近一直很紧绷，心里堵得慌，但要问我具体在担心什么，我又说不出来。"),
                    ("assistant", "说不出来通常是因为它是一团，而不是一件。我们试着把它拆开：身体上哪里有感觉？最近反复出现在脑子里的画面是什么？"),
                    ("user", "胸口发闷，脑子里老是闪过项目出问题的画面。"),
                    ("assistant", "那就不是「莫名焦虑」，是「对项目风险的持续预演」。这个说法虽然不好听，但它可处理。"),
                ],
            ),
            DemoChapter(
                title="分成能控制和只能等的",
                summary="把担心的事按「我今天能推动的」与「只能等结果的」两栏分开，只对第一栏安排动作。",
                turns=[
                    ("user", "拆开之后好像确实清楚一点，但还是慌。"),
                    ("assistant", "因为你还在同时扛着两栏。把它们分开放：左边写今天能推动的一件事，右边写只能等结果的。右边那栏不用处理，只需要承认它在。"),
                    ("user", "右边那栏真的不用管吗？"),
                    ("assistant", "不用管，但要写下来。写下来是为了让它停止在脑子里循环申请注意力。"),
                ],
            ),
        ],
    ),
]


#: 交织的关联边（模拟「模型复盘」与「人工确认」两种来源）
LINKS: list[DemoLink] = [
    DemoLink("interview", "project", 0.72),
    DemoLink("boundary", "project", 0.81, created_by="user"),
    DemoLink("boundary", "career", 0.58),
    DemoLink("anxiety", "insomnia", 0.86, created_by="user"),
    DemoLink("anxiety", "project", 0.64),
    DemoLink("running", "insomnia", 0.52),
    DemoLink("running", "guitar", 0.44),
    DemoLink("guitar", "insomnia", 0.47),
    DemoLink("roommate", "boundary", 0.61),
    DemoLink("career", "project", 0.55),
    DemoLink("interview", "boundary", 0.5),
    DemoLink("roommate", "anxiety", 0.43),
]


#: L1 档案卡（虚构）
DEMO_PROFILE_CARD = {
    "facts": {
        "姓名": "林川（虚构人物）",
        "年龄段": "二十多岁",
        "城市": "某新一线城市（虚构）",
        "职业": "教育硬件公司的产品经理",
        "居住": "与两位室友合租",
        "长期议题": "工作边界、睡眠质量、职业方向",
        "兴趣": ["跑步", "吉他（入门）"],
    },
    "goals": [
        "把五公里跑进三十分钟",
        "在转岗与留下之间做出有依据的决定",
        "把入睡时间稳定在十二点前",
    ],
    "taboos": [
        "不喜欢被说「你想太多了」",
        "反感空泛的鼓励",
    ],
}

DEMO_STRATEGIES_V2 = "\n".join(
    [
        "- 先接住情绪再给方法：他说「紧绷」时，先具体化身体感受，不要急着给建议",
        "- 用「上次具体发生了什么」提问，避免他停在抽象评价里",
        "- 决策类话题先拆成可验证的问题，不替他做选择",
        "- 涉及他人（室友/同事）时，帮他把开场白从指控改成描述自己处境",
        "- 提工作边界时，直接给可用句式，不说「你要学会拒绝」这种空话",
        "- 他反复预演风险时，区分「今天能推动的」和「只能等的」",
        "- 不要用「你已经很努力了」这类安慰，他不吃这套",
    ]
)


# ---------------------------------------------------------------- 生成逻辑

def _iso(moment: datetime) -> str:
    return moment.isoformat()


def _chapter_transcript(turns: list[tuple[str, str]]) -> str:
    lines = []
    for role, content in turns:
        speaker = "我" if role == "user" else "管家"
        lines.append(f"{speaker}：{content}")
    return "\n\n".join(lines)


def build_demo_library(
    db_path: Path = DEMO_DB,
    chroma_dir: Path = DEMO_CHROMA,
    with_vector: bool = True,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """在独立库中生成一套完整的虚构演示数据。"""
    def log(message: str) -> None:
        if verbose:
            print(message)

    if db_path.exists():
        if not force:
            log(f"[跳过] {db_path} 已存在。加 --force 可重建。")
            return {"skipped": True, "db_path": str(db_path)}
        # 重建前先挪走旧库，避免误删（保留现场）
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = db_path.with_name(f"{db_path.name}.bak_{stamp}")
        shutil.move(str(db_path), str(backup))
        log(f"[备份] 旧演示库 → {backup.name}")
        for suffix in ("-wal", "-shm"):
            leftover = db_path.with_name(db_path.name + suffix)
            if leftover.exists():
                leftover.unlink()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = LibraryDB(db_path)

    # ---------- L1：v1 初始 ----------
    v1 = db.snapshot_core_memory(
        immutable_persona=IMMUTABLE_PERSONA,
        user_profile_card={"facts": {}, "goals": [], "taboos": []},
        evolving_strategies="",
        change_reason="首次启动：写入第 1 版初始人设",
        source_book_id=None,
        max_strategy_chars=800,
    )
    log(f"[L1] v{v1} 初始人设")

    # ---------- 书 + 章 + 消息 ----------
    book_ids: dict[str, int] = {}
    chapter_ids: dict[str, list[int]] = {}

    for index, book in enumerate(BOOKS):
        created = TIMELINE_START + timedelta(days=book.day_offset, hours=index)
        book_id = db.create_book(
            book.title,
            topic=book.topic,
            summary=book.summary,
            importance=book.importance,
        )
        book_ids[book.key] = book_id
        chapter_ids[book.key] = []

        seq = 0
        for chapter in book.chapters:
            seq += 1
            raw = _chapter_transcript(chapter.turns)
            chapter_id = db.add_chapter(
                book_id,
                seq,
                chapter.summary,
                raw,
                title=chapter.title,
            )
            chapter_ids[book.key].append(chapter_id)
            for role, content in chapter.turns:
                db.add_message(book_id, role, content, chapter_id=chapter_id)

        # 封存并设置时间线（让星图/书架的时间分布自然）
        db.seal_book(book_id, summary=book.summary)
        if book.cbr:
            db.update_book(book_id, cbr_json=json.dumps(book.cbr, ensure_ascii=False))
        db.conn.execute(
            "UPDATE books SET created_at = ?, sealed_at = ?, updated_at = ?, reviewed_at = ?"
            " WHERE id = ?",
            (_iso(created), _iso(created + timedelta(minutes=40)),
             _iso(created + timedelta(minutes=45)), _iso(created + timedelta(hours=1)),
             book_id),
        )
    db.conn.commit()
    log(f"[书] 生成 {len(book_ids)} 本，共 {sum(len(v) for v in chapter_ids.values())} 章")

    # ---------- 关联边 ----------
    for link in LINKS:
        db.upsert_link(
            book_ids[link.src],
            book_ids[link.dst],
            weight=link.weight,
            half_life_days=90.0,
            created_by=link.created_by,
        )
    log(f"[边] 生成 {len(LINKS)} 条（含人工确认 {sum(1 for l in LINKS if l.created_by == 'user')} 条）")

    # ---------- L1：v2 宏观扫描 ----------
    v2 = db.snapshot_core_memory(
        immutable_persona=IMMUTABLE_PERSONA,
        user_profile_card=DEMO_PROFILE_CARD,
        evolving_strategies=DEMO_STRATEGIES_V2,
        change_reason="冷启动导入宏观扫描（9 本书）",
        source_book_id=None,
        max_strategy_chars=800,
    )
    log(f"[L1] v{v2} 宏观档案（策略 {len(DEMO_STRATEGIES_V2)} 字）")

    # ---------- 向量 ----------
    vector_count = 0
    if with_vector:
        try:
            from src.vector_store import VectorStore

            settings = replace(get_settings(), chroma_dir=chroma_dir)
            # 独立集合，避免与真实库互相污染
            store = VectorStore(
                persist_dir=chroma_dir,
                model_name=settings.embedding_model,
                collection="demo_chapters",
                settings=settings,
            )
            if store.available:
                items = []
                for book in BOOKS:
                    for chapter_id in chapter_ids[book.key]:
                        chapter = db.get_chapter(chapter_id) or {}
                        text = (
                            f"{chapter.get('title', '')}。"
                            f"{chapter.get('summary', '')}。"
                            f"{chapter.get('raw_text', '')}"
                        )
                        items.append((chapter_id, text))
                vector_count = store.upsert_chapters(
                    items, [{"chapter_id": cid} for cid, _ in items]
                )
                log(f"[向量] 写入 {vector_count} 条 → {chroma_dir.name}")
            else:
                log(f"[向量] 模型不可用，已跳过：{store.error}")
        except Exception as exc:  # noqa: BLE001 - 向量失败不影响演示
            log(f"[向量] 写入失败，已跳过：{exc}")
    else:
        log("[向量] 已按 --no-vector 跳过")

    db.close()

    return {
        "skipped": False,
        "db_path": str(db_path),
        "chroma_dir": str(chroma_dir),
        "books": len(book_ids),
        "chapters": sum(len(v) for v in chapter_ids.values()),
        "links": len(LINKS),
        "cbr": sum(1 for book in BOOKS if book.cbr),
        "versions": 2,
        "vectors": vector_count,
    }


# ---------------------------------------------------------------- CLI

def main() -> int:
    parser = argparse.ArgumentParser(description="生成纯虚构 Demo 图书馆")
    parser.add_argument("--db", default=str(DEMO_DB), help="演示库路径（默认 data/demo.db）")
    parser.add_argument("--chroma", default=str(DEMO_CHROMA), help="演示向量目录")
    parser.add_argument("--force", action="store_true", help="已存在时强制重建（先备份旧库）")
    parser.add_argument("--no-vector", action="store_true", help="跳过向量写入")
    args = parser.parse_args()

    db_path = Path(args.db)
    # 安全护栏：绝不允许写到真实库
    real_db = get_settings().db_path.resolve()
    if db_path.resolve() == real_db:
        print(f"[错误] 拒绝写入真实库：{real_db}")
        print("       请用默认的 data/demo.db，或指定其它演示路径。")
        return 2

    print("=" * 66)
    print("📚 生成虚构 Demo 图书馆")
    print("=" * 66)
    print(f"角色：林川（虚构人物，与现实无关）")
    print(f"库路径：{db_path}")
    print(f"向量目录：{args.chroma}")
    print()

    result = build_demo_library(
        db_path=db_path,
        chroma_dir=Path(args.chroma),
        with_vector=not args.no_vector,
        force=args.force,
    )

    print()
    if result.get("skipped"):
        return 0

    print("=" * 66)
    print(f"✅ 完成：{result['books']} 本书 / {result['chapters']} 章 / "
          f"{result['links']} 条边 / {result['cbr']} 张 CBR / "
          f"{result['versions']} 个 L1 版本 / {result['vectors']} 条向量")
    print()
    print("启动演示：")
    print("    start_web.bat --demo")
    print("    # 或")
    print(f"    python -m streamlit run web_app.py -- --db {db_path}")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())