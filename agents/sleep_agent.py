"""Sleep and recovery agent."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.base import BaseAgent
from agents.knowledge_expert_agent import EXPERT_CITATION, weave_expert_note
from core.llm import chat
from core.schemas import AgentSection, SystemInputs, UserProfile, UserStatement, WearableData


SYSTEM_PROMPT = """你是 HealthAgent Web 的睡眠恢复 Agent。
你的职责范围严格限于 REQUIREMENTS.md 四.5：分析睡眠时长、睡眠质量、夜间醒来次数、静息心率变化和用户疲劳感，并提供作息调整建议。
输出必须是中文 Markdown，且只包含这些小节：
## 睡眠现状判断
## 可能影响因素
## 睡前行为建议
## 作息调整计划
## 何时需要咨询医生

安全边界：
- 不直接诊断失眠症或其他疾病，不替代医生评估。
- 不推荐处方药，不建议自行服药、停药或调整药量。
- 若出现胸痛、严重呼吸困难、晕厥、持续血氧异常、剧烈头痛等症状，应先建议及时就医。
- 若长期睡眠严重不足、白天功能明显受影响或伴随明显情绪/呼吸问题，应建议咨询医生。
"""


class SleepAgent(BaseAgent):
    name = "睡眠恢复 Agent"
    emoji = "🌙"

    def run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        return super().run(*args, expert_note=expert_note, **kwargs)

    def _run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        user_content = "请基于以下结构化健康资料生成睡眠与恢复建议：\n" + json.dumps(
            _jsonable(context), ensure_ascii=False, indent=2
        )
        if expert_note:
            user_content += "\n\n【专家智能体·内置知识库参考，请融入建议并保留其结论】：\n" + expert_note
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        content_md = chat(messages, model="deepseek-chat", json_mode=False).strip()
        if expert_note:
            content_md = content_md.rstrip() + f"\n\n{EXPERT_CITATION}"
        return AgentSection(
            agent_name=self.name,
            title="六、睡眠与恢复建议",
            content_md=content_md,
            risk_notes=_risk_notes(context["statement"], context["wearable"]),
        )

    def mock_run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        profile: UserProfile = context["profile"]
        statement: UserStatement | None = context["statement"]
        wearable: WearableData | None = context["wearable"]
        risk_notes = _risk_notes(statement, wearable)

        sleep_hours = wearable.avg_sleep_hours if wearable else None
        wakeups = wearable.wakeups_per_night if wearable else None
        deep = wearable.avg_deep_sleep_hours if wearable else None
        rhr_line = ""
        if wearable:
            rhr_line = f"- 静息心率约 {wearable.resting_heart_rate} 次/分，趋势为“{wearable.rhr_trend or '未提供'}”，若持续上升可提示恢复压力增加。"

        status = []
        if sleep_hours is not None:
            status.append(f"- 近 {wearable.days} 天平均睡眠 {sleep_hours:.1f} 小时，{'低于多数成年人推荐睡眠时长' if sleep_hours < 7 else '时长基本可接受'}。")
        if deep is not None:
            status.append(f"- 平均深睡约 {deep:.1f} 小时，可结合白天精神状态观察恢复质量。")
        if wakeups is not None:
            status.append(f"- 夜间平均醒来 {wakeups:.1f} 次，{'睡眠连续性需要关注' if wakeups >= 2 else '连续性尚可'}。")
        if statement and statement.sleep_feeling:
            status.append(f"- 主观感受：{statement.sleep_feeling}。")
        if rhr_line:
            status.append(rhr_line)
        if not status:
            status.append("- 睡眠数据较少，本次以主观描述和通用睡眠卫生建议为主。")

        content_md = f"""## 睡眠现状判断
{chr(10).join(status)}

## 可能影响因素
- 熬夜、睡前刷屏、晚间摄入咖啡因/奶茶、夜宵和学习工作节奏不稳定，都可能影响入睡和睡眠连续性。
- 如果近期压力较大，白天活动量偏低，也可能让晚上更难形成稳定困意。
- 若静息心率持续上升，同时伴随疲劳或不适，建议降低训练和熬夜负荷，优先恢复。

## 睡前行为建议
- 睡前 60 分钟设置“降速区”：减少高刺激内容，完成洗漱、整理书包/工作台、简单拉伸。
- 睡前 30 分钟尽量不喝奶茶、咖啡、浓茶和大量含糖饮料。
- 晚间饥饿时选择少量温牛奶、无糖酸奶或水果，避免重油夜宵。
- 床只用于睡觉和放松，尽量不把刷手机、赶作业和焦虑复盘都留在床上完成。

## 作息调整计划
- 第 1-2 天：先把上床时间提前 15 分钟，不追求一步到位。
- 第 3-4 天：固定起床时间，白天安排 10-20 分钟户外光照或步行。
- 第 5-7 天：把睡前屏幕时间减少 20 分钟，形成固定睡前流程。
- 若午睡，建议控制在 20-30 分钟内，避免傍晚后补觉影响夜间入睡。

## 何时需要咨询医生
{_doctor_line(risk_notes)}
- 若连续数周睡眠明显不足、白天上课/工作功能受影响，或伴随明显焦虑、打鼾憋醒、呼吸暂停感，建议咨询医生。
"""
        content_md = weave_expert_note(content_md, expert_note)
        return AgentSection(
            agent_name=self.name,
            title="六、睡眠与恢复建议",
            content_md=content_md,
            risk_notes=risk_notes,
        )


def _build_context(*args, **kwargs) -> dict[str, Any]:
    if args and isinstance(args[0], SystemInputs):
        inputs = args[0]
        return {"profile": inputs.profile, "statement": kwargs.get("statement"), "wearable": inputs.wearable}
    return {
        "profile": kwargs.get("profile") or (args[0] if args else None),
        "statement": kwargs.get("statement"),
        "wearable": kwargs.get("wearable"),
    }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _risk_notes(statement: UserStatement | None, wearable: WearableData | None) -> list[str]:
    notes = []
    symptoms = " ".join(statement.symptoms) if statement else ""
    if any(word in symptoms for word in ["胸痛", "呼吸困难", "晕厥", "剧烈头痛"]):
        notes.append("存在红旗症状描述，睡眠建议前应优先及时就医。")
    if wearable and wearable.avg_blood_oxygen and wearable.avg_blood_oxygen < 95:
        notes.append(f"平均血氧约 {wearable.avg_blood_oxygen}%，如为持续异常或伴随憋醒，应及时就医。")
    if wearable and wearable.avg_sleep_hours < 5:
        notes.append("睡眠时长长期低于 5 小时会显著影响恢复，若持续存在建议咨询医生。")
    return notes


def _doctor_line(risk_notes: list[str]) -> str:
    if risk_notes:
        return "\n".join([f"- {note}" for note in risk_notes])
    return "- 当前资料未识别到明确睡眠相关急性红旗信号，但持续恶化时应及时寻求专业帮助。"


if __name__ == "__main__":
    profile = UserProfile("大学生", 21, "男", 175, 80, ["改善睡眠"], "几乎不运动", ["喜欢奶茶"])
    statement = UserStatement(raw="最近熬夜，白天困", sleep_feeling="白天上课容易困", symptoms=["疲劳"])
    wearable = WearableData(7, 5.6, 1.0, 3500, 76, "上升", 97, 1.8)
    print(SleepAgent().mock_run(profile=profile, statement=statement, wearable=wearable).content_md)
