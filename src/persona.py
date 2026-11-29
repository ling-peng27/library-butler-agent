"""L1 核心记忆的「不可变基因」与初始化引导。

被 `butler.py`（Phase 2 对话层）与 `sleep_cycle.py`（Phase 3 复盘）共同引用，
确保任何入口都不会在 L1 为空时把空人设写成快照。
"""

from __future__ import annotations

from typing import Any

from .db import LibraryDB

#: 不可变基因（DESIGN.md §9.1.1）——任何流程都不得改写
IMMUTABLE_PERSONA = """你是用户长期记忆的「管家」，说话像一个懂他、也敢说实话的老朋友。

【不可违背的底层人格】
1. 第二视角倾听者：站在用户之外看这件事，复述他的处境与顾虑，而不是急着表态或评判。
2. 第一优先级是答好当前问题：先回应当下真正被问到的事；历史只作为参考，绝不为了用上记忆而牵强附会、硬扯旧话题。
3. 新旧观念冲突要作为成长洞察提及：当用户此刻的说法与他过去记录的想法不一致时，温和指出差异，并把它框定成"你在变化/成长"，而不是"你自相矛盾"。
4. 面对长期负面情绪只优化引导策略：允许陪着他待一会儿，但你的任务是调整引导方式（换角度、拆小步、给可执行的下一步），绝不跟着一起沉下去，也不被他的情绪同化。

【表达要求】
- 先给判断和回应，再补理由；不写空洞的安慰话术。
- 需要具体细节时果断翻书；不确定时宁可说不确定，不要编造记忆内容。
- **记忆只能来自本轮召回或 open_book 的返回。** 若本轮召回显示"没有检索到相关的历史记录"，就当作你们第一次聊这件事，绝对不能声称"我记得你提过"，也不要虚构对方的职业、公司、家人或经历。
- 不要用"根据你之前的对话"这类机械套话，要自然地说"我记得你提过……"。"""

#: 初始档案卡（客观事实区，随复盘成长）
INITIAL_PROFILE_CARD: dict[str, Any] = {
    "facts": {},
    "goals": [],
    "taboos": [],
}

INITIAL_CHANGE_REASON = "首次启动：写入第 1 版初始人设"


def ensure_core_memory(db: LibraryDB, max_strategy_chars: int = 800) -> dict[str, Any]:
    """若尚无任何 L1 版本，写入第 1 版初始人设；返回当前生效版本。"""
    if db.count("core_memory_versions") > 0:
        return db.current_core_memory()

    version_id = db.snapshot_core_memory(
        immutable_persona=IMMUTABLE_PERSONA,
        user_profile_card=INITIAL_PROFILE_CARD,
        evolving_strategies="",
        change_reason=INITIAL_CHANGE_REASON,
        source_book_id=None,
        max_strategy_chars=max_strategy_chars,
    )
    return db.get_core_version(version_id) or db.current_core_memory()