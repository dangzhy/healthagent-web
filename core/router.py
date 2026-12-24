"""意图路由（core/router.py）。

契约（ARCHITECTURE.md 4.5）：

```python
@dataclass
class RouteDecision:
    mode: str            # "full" | "single" | "chat"
    agents: list[str]    # single 模式下的专项名单（diet/exercise/sleep/lifestyle/preconsult）
    reason: str          # 决策理由（进思考链展示）
def route(query: str, session: ChatSession) -> RouteDecision
```

双模式：mock 用关键词规则；LLM 用 deepseek-chat json_mode。快捷按钮发送的预设指令
带 ``[task:xxx]`` 前缀，路由直接解析前缀跳过判断。``reason`` 要写得具体——它会进入
思考链展示给用户。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.llm import MockModeActive, chat, parse_json

if TYPE_CHECKING:
    from core.session import ChatSession

SPECIALISTS = ["diet", "exercise", "sleep", "lifestyle", "preconsult"]
_CN_NAME = {
    "diet": "饮食规划",
    "exercise": "运动指导",
    "sleep": "睡眠恢复",
    "lifestyle": "生活习惯",
    "preconsult": "医疗预问诊",
}

# 专项关键词表（mock 规则）：命中即纳入 single 名单。
_AGENT_KEYWORDS: dict[str, list[str]] = {
    "diet": ["饮食", "吃", "奶茶", "外卖", "减脂", "营养", "三餐", "夜宵", "喝", "食物", "零食"],
    "exercise": ["运动", "锻炼", "健身", "跑步", "步数", "训练", "拉伸", "深蹲", "有氧", "力量"],
    "sleep": ["睡", "失眠", "熬夜", "作息", "困", "深睡", "睡眠", "入睡"],
    "lifestyle": ["久坐", "压力", "习惯", "屏幕", "喝水", "饮水", "焦虑", "作息紊乱", "生活方式"],
    "preconsult": ["症状", "胸", "头晕", "就医", "看病", "预问诊", "血压", "不适", "心悸", "头痛", "医生", "挂号"],
}

# 全面报告的强触发词。
_FULL_KEYWORDS = ["全面", "整体", "综合", "完整", "全部", "通盘", "所有维度", "完整报告", "一份报告", "健康报告"]
# 报告/分析类词：作为"意图=生成任务"的弱信号。
_REPORT_KEYWORDS = ["报告", "分析", "评估", "生成"]
# 追问式短问标记：已有报告时优先走轻量 chat。
_FOLLOWUP_MARKS = ["吗", "呢", "那", "还能", "还可以", "怎么办", "为什么", "能不能", "可以吗", "是不是", "要不要", "该不该", "呀", "咋", "行不行"]


@dataclass
class RouteDecision:
    mode: str
    agents: list[str] = field(default_factory=list)
    reason: str = ""


def route(query: str, session: "ChatSession") -> RouteDecision:
    q = (query or "").strip()

    # 1) 快捷按钮预设指令 [task:xxx] —— 直通，跳过意图判断
    m = re.match(r"^\[task:([a-z_]+)\]", q)
    if m:
        return _route_prefix(m.group(1))

    # 2) LLM 优先，mock/异常降级规则
    try:
        return _route_llm(q, session)
    except MockModeActive:
        return _route_rule(q, session)
    except Exception:  # noqa: BLE001 - 路由异常不得中断对话，降级规则
        logging.warning("路由 LLM 判断失败，降级关键词规则", exc_info=True)
        return _route_rule(q, session)


# --- 前缀直通 ---------------------------------------------------------------
def _route_prefix(task: str) -> RouteDecision:
    if task in ("full", "report", "all"):
        return RouteDecision(
            mode="full", agents=[],
            reason="收到快捷指令 [task:full]，直接触发完整健康报告流水线（8 Agent 协作），跳过意图判断。",
        )
    if task in SPECIALISTS:
        return RouteDecision(
            mode="single", agents=[task],
            reason=f"收到快捷指令 [task:{task}]，直接定向到「{_CN_NAME[task]} Agent」单独作答，跳过意图判断。",
        )
    # 未知前缀：当作普通全面请求兜底
    return RouteDecision(
        mode="full", agents=[],
        reason=f"收到未知快捷指令 [task:{task}]，无法映射到专项，回退为完整报告。",
    )


# --- LLM 路由 ---------------------------------------------------------------
def _route_llm(q: str, session: "ChatSession") -> RouteDecision:
    has_report = session is not None and session.last_report is not None
    messages = [
        {
            "role": "system",
            "content": (
                "你是健康助手的意图路由器。判断用户这句话应走哪种处理模式，只输出 JSON："
                '{"mode": "full|single|chat", "agents": ["diet|exercise|sleep|lifestyle|preconsult", ...], "reason": "中文理由"}。\n'
                "规则：请求全面/整体/完整报告→full；针对某一维度（饮食/运动/睡眠/生活习惯/就医）"
                "的定向请求→single 并给出 agents；已有报告时的追问式短问→chat（agents 留空）。"
                "reason 要具体说明依据。"
            ),
        },
        {"role": "user", "content": f"是否已有历史报告：{'是' if has_report else '否'}\n用户输入：{q}"},
    ]
    data = parse_json(chat(messages, model="deepseek-chat", json_mode=True))
    mode = data.get("mode")
    if mode not in ("full", "single", "chat"):
        raise ValueError(f"LLM 返回非法 mode：{mode!r}")
    agents = [a for a in data.get("agents", []) if a in SPECIALISTS]
    if mode == "single" and not agents:
        raise ValueError("single 模式但 agents 为空")
    reason = (data.get("reason") or "").strip() or "（LLM 未给出理由）"
    return RouteDecision(mode=mode, agents=agents, reason=f"[LLM 路由] {reason}")


# --- 规则路由（mock） -------------------------------------------------------
def _route_rule(q: str, session: "ChatSession") -> RouteDecision:
    has_report = session is not None and session.last_report is not None

    # a) 强全面词 → full
    hit_full = [k for k in _FULL_KEYWORDS if k in q]
    if hit_full:
        return RouteDecision(
            mode="full", agents=[],
            reason=f"识别到全面报告意图（命中『{'、'.join(hit_full)}』），触发完整流水线：数据解析→总控画像→"
                   "全部相关专项→安全审核，产出十段式健康报告。",
        )

    matched = _matched_agents(q)

    # b) 追问式短问 + 已有报告 → chat（先于专项，避免"那我还能喝奶茶吗"被判成 diet 任务）
    hit_follow = [k for k in _FOLLOWUP_MARKS if k in q]
    if has_report and hit_follow and len(q) <= 25:
        topic = "、".join(_CN_NAME[a] for a, _ in matched) if matched else "已有报告"
        return RouteDecision(
            mode="chat", agents=[],
            reason=f"已存在一份完整报告，且本轮为追问式短问（命中『{'、'.join(hit_follow)}』，长度 {len(q)} 字）。"
                   f"走轻量对话，从{('「' + topic + '」相关小节') if matched else '已生成报告'}检索作答，不重复跑流水线。",
        )

    # c) 命中专项关键词 → single
    if matched:
        agents = [a for a, _ in matched]
        detail = "；".join(f"{_CN_NAME[a]}（关键词『{'、'.join(kws)}』）" for a, kws in matched)
        return RouteDecision(
            mode="single", agents=agents,
            reason=f"识别到定向专项请求：{detail}。仅调度对应专项 Agent 单独作答，并做安全审核。",
        )

    # d) 报告/分析类弱信号 → full
    hit_report = [k for k in _REPORT_KEYWORDS if k in q]
    if hit_report:
        return RouteDecision(
            mode="full", agents=[],
            reason=f"识别到生成类意图（命中『{'、'.join(hit_report)}』）但未指定具体维度，按全面报告处理。",
        )

    # e) 兜底：有报告走 chat，无报告走 full
    if has_report:
        return RouteDecision(
            mode="chat", agents=[],
            reason="未命中明确的专项或报告意图，但已有历史报告，按追问处理，基于既有报告与对话上下文轻量回答。",
        )
    return RouteDecision(
        mode="full", agents=[],
        reason="首轮对话且未命中明确意图，默认生成一份全面健康报告，帮助用户建立整体认识。",
    )


def _matched_agents(q: str) -> list[tuple[str, list[str]]]:
    """返回 [(agent, 命中关键词列表)]，按 SPECIALISTS 固定顺序。"""
    out: list[tuple[str, list[str]]] = []
    for agent in SPECIALISTS:
        kws = [k for k in _AGENT_KEYWORDS[agent] if k in q]
        if kws:
            out.append((agent, kws))
    return out
