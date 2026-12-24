"""Lifestyle habit guidance agent."""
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


SYSTEM_PROMPT = """你是 HealthAgent Web 的生活习惯指导 Agent。
你的职责范围严格限于 REQUIREMENTS.md 四.6：分析久坐、饮水、压力、熬夜、屏幕使用、学习工作节奏等生活方式因素，并给出小步可执行的习惯调整建议。
输出必须是中文 Markdown，且只包含这些小节：
## 当前生活习惯风险点
## 每日可执行微习惯
## 一周改善目标
## 压力管理建议

安全边界：
- 不直接诊断疾病，不替代医生或心理咨询师。
- 不推荐处方药，不建议自行服药、停药或调整药量。
- 若出现胸痛、严重呼吸困难、晕厥、持续血氧异常、剧烈头痛等症状，应先建议及时就医。
- 建议必须现实、温和、可执行，不作“一定改善”等过度承诺。
"""


class LifestyleAgent(BaseAgent):
    name = "生活习惯指导 Agent"
    emoji = "🌿"

    def run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        return super().run(*args, expert_note=expert_note, **kwargs)

    def _run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        user_content = "请基于以下结构化健康资料生成生活习惯调整建议：\n" + json.dumps(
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
            title="七、生活习惯调整建议",
            content_md=content_md,
            risk_notes=_risk_notes(context["statement"], context["wearable"]),
        )

    def mock_run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        profile: UserProfile = context["profile"]
        statement: UserStatement | None = context["statement"]
        wearable: WearableData | None = context["wearable"]
        risk_notes = _risk_notes(statement, wearable)

        raw = _statement_text(statement)
        risks = _risk_points(raw, statement, wearable)
        micro = _micro_habits(raw, wearable)
        weekly = _weekly_goals(profile, raw, wearable)
        stress = statement.stress if statement and statement.stress else ("压力较大" if "压力" in raw else "未明确提供")

        content_md = f"""## 当前生活习惯风险点
{chr(10).join(risks)}
- 当前压力描述：{stress}。

## 每日可执行微习惯
{chr(10).join(micro)}

## 一周改善目标
{chr(10).join(weekly)}

## 压力管理建议
- 每天安排一次 3-5 分钟“暂停”：离开屏幕，做缓慢呼吸或短距离走动。
- 把学习/工作任务拆成 25-40 分钟一段，段间起身活动 2-3 分钟。
- 晚上把第二天最重要的 1-3 件事写下来，减少躺下后反复想任务。
- 如果压力长期明显影响睡眠、食欲、学习工作或情绪，建议向校医、心理咨询或专业医生求助。
"""
        content_md = weave_expert_note(content_md, expert_note)
        return AgentSection(
            agent_name=self.name,
            title="七、生活习惯调整建议",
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


def _statement_text(statement: UserStatement | None) -> str:
    if not statement:
        return ""
    return " ".join(
        [
            statement.raw,
            statement.sleep_feeling,
            " ".join(statement.symptoms),
            statement.exercise_habit,
            " ".join(statement.diet_habits),
            statement.stress,
            statement.goal,
            " ".join(statement.constraints),
        ]
    )


def _risk_points(raw: str, statement: UserStatement | None, wearable: WearableData | None) -> list[str]:
    points = []
    if "熬夜" in raw or (statement and "熬夜" in statement.sleep_feeling):
        points.append("- 熬夜可能同时影响睡眠、食欲控制和白天专注度。")
    if "久坐" in raw or (wearable and wearable.avg_steps < 5000):
        points.append("- 久坐或日均步数偏低，容易让活动量不足成为体重和疲劳管理的阻力。")
    if "屏幕" in raw or "手机" in raw or "刷" in raw:
        points.append("- 晚间屏幕使用可能推迟入睡时间，并增加睡前兴奋度。")
    if "压力" in raw or (statement and statement.stress):
        points.append("- 压力较高时，容易出现报复性熬夜、饮食不规律或运动中断。")
    if not points:
        points.append("- 生活习惯风险信息较少，可先从作息、活动间断和饮水三个基础点建立节奏。")
    return points


def _micro_habits(raw: str, wearable: WearableData | None) -> list[str]:
    habits = [
        "- 起床后或第一节课/工作前喝一杯水，先建立补水触发点。",
        "- 每坐 45-60 分钟起身 2 分钟，做肩颈活动或短距离走动。",
        "- 每天固定一个“最低运动量”：哪怕只走 10 分钟，也先不断档。",
    ]
    if "熬夜" in raw:
        habits.append("- 睡前给手机设置固定放下时间，从提前 15 分钟开始。")
    if wearable and wearable.avg_steps < 5000:
        habits.append("- 在午饭后或晚饭后加一次 10 分钟步行，把步数先提高到 5000 左右。")
    return habits


def _weekly_goals(profile: UserProfile, raw: str, wearable: WearableData | None) -> list[str]:
    goals = [
        "- 本周至少 4 天完成一次 10-20 分钟轻活动。",
        "- 本周至少 5 天记录入睡时间和起床时间，只记录不评判。",
        "- 本周选择 2 次外卖做“少酱 + 加蔬菜”的替换。",
    ]
    if wearable and wearable.avg_steps < 5000:
        goals.append("- 日均步数先从当前水平增加 1000-1500 步，不追求一步到位。")
    if any("减脂" in goal for goal in profile.goals):
        goals.append("- 减脂目标先绑定一个可持续行为：少一杯含糖饮料或多一次饭后散步。")
    return goals


def _risk_notes(statement: UserStatement | None, wearable: WearableData | None) -> list[str]:
    notes = []
    raw = _statement_text(statement)
    if any(word in raw for word in ["胸痛", "严重呼吸困难", "晕厥", "剧烈头痛"]):
        notes.append("存在红旗症状描述，应及时就医，不建议仅靠生活习惯调整处理。")
    if wearable and wearable.avg_blood_oxygen and wearable.avg_blood_oxygen < 95:
        notes.append(f"平均血氧约 {wearable.avg_blood_oxygen}%，如为持续异常应及时就医。")
    return notes


if __name__ == "__main__":
    profile = UserProfile("大学生", 21, "男", 175, 80, ["减脂", "改善睡眠"], "几乎不运动", ["奶茶", "外卖"])
    statement = UserStatement(raw="最近经常熬夜，久坐，白天困，压力有点大", stress="压力较大", goal="减脂")
    wearable = WearableData(7, 5.6, 1.0, 3500, 76, "上升", 97, 1.8)
    print(LifestyleAgent().mock_run(profile=profile, statement=statement, wearable=wearable).content_md)
