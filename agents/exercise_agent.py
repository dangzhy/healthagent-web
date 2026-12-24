"""Exercise guidance agent."""
from __future__ import annotations

import json
import re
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
from core.schemas import AgentSection, ExamData, SystemInputs, UserProfile, UserStatement, VideoAnalysis, WearableData


SYSTEM_PROMPT = """你是 HealthAgent Web 的运动指导 Agent。
你的职责范围严格限于 REQUIREMENTS.md 四.4：根据步数、运动时长、心率、运动基础和动作视频分析结果生成运动计划；对初学者提供低强度、循序渐进的建议。
输出必须是中文 Markdown，且只包含这些小节：
## 当前运动状态分析
## 运动风险提示
## 一周运动计划
## 热身和拉伸建议
## 动作视频反馈

安全边界：
- 不直接诊断疾病，不做治疗承诺。
- 不建议用户自行服药、停药或调整药量。
- 有胸痛、明显胸闷、头晕、晕厥、严重呼吸困难、血压明显异常、持续血氧异常等情况时，必须先建议就医或咨询医生确认运动安全。
- 所有运动建议都应为健康管理建议，强度必须循序渐进，可因不适立即停止。
"""


class ExerciseAgent(BaseAgent):
    name = "运动指导 Agent"
    emoji = "🏃"

    def run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        return super().run(*args, expert_note=expert_note, **kwargs)

    def _run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        user_content = "请基于以下结构化健康资料生成运动指导建议：\n" + json.dumps(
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
            title="五、运动指导建议",
            content_md=content_md,
            risk_notes=_risk_notes(context["statement"], context["wearable"], context["exam"]),
        )

    def mock_run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        profile: UserProfile = context["profile"]
        statement: UserStatement | None = context["statement"]
        wearable: WearableData | None = context["wearable"]
        exam: ExamData | None = context["exam"]
        video: VideoAnalysis | None = context["video"]

        risk_notes = _risk_notes(statement, wearable, exam)
        intensity = _intensity_level(profile, statement, wearable, exam, risk_notes)
        steps = wearable.avg_steps if wearable else None
        rhr = wearable.resting_heart_rate if wearable else None
        trend = wearable.rhr_trend if wearable else ""

        plan = _weekly_plan(intensity)
        video_lines = _video_feedback(video)

        status_lines = []
        if steps is not None:
            status_lines.append(f"- 近 {wearable.days} 天日均步数约 {steps} 步，当前日常活动量{'偏低' if steps < 5000 else '中等' if steps < 8000 else '较好'}。")
        if rhr is not None:
            status_lines.append(f"- 静息心率约 {rhr} 次/分，趋势为“{trend or '未提供'}”，可作为恢复状态的辅助观察。")
        status_lines.append(f"- 运动基础：{profile.exercise_level or '未提供'}；本次建议强度档位：{intensity}。")

        content_md = f"""## 当前运动状态分析
{chr(10).join(status_lines)}
- 目标：{_join(profile.goals, "未提供")}。建议先把规律性建立起来，再追求训练量。

## 运动风险提示
{_risk_md(risk_notes, intensity)}
- 运动中若出现胸痛、明显胸闷、头晕、气短加重、心悸明显或接近晕厥，应立即停止并及时就医。

## 一周运动计划
{chr(10).join(plan)}

## 热身和拉伸建议
- 每次训练前 5-8 分钟：原地踏步、肩髋活动、动态腿摆、徒手深蹲到舒适幅度。
- 主训练保持能完整说短句的强度，不追求憋气和冲刺。
- 结束后 5 分钟：小腿、股四头肌、臀部、胸背轻柔拉伸，每个动作 20-30 秒。
- 初期优先“做完后第二天还能正常学习/工作”的负荷。

## 动作视频反馈
{chr(10).join(video_lines)}
"""
        content_md = weave_expert_note(content_md, expert_note)
        return AgentSection(
            agent_name=self.name,
            title="五、运动指导建议",
            content_md=content_md,
            risk_notes=risk_notes,
        )


def _build_context(*args, **kwargs) -> dict[str, Any]:
    if args and isinstance(args[0], SystemInputs):
        inputs = args[0]
        return {
            "profile": inputs.profile,
            "statement": kwargs.get("statement"),
            "wearable": inputs.wearable,
            "exam": inputs.exam,
            "video": inputs.video,
        }
    return {
        "profile": kwargs.get("profile") or (args[0] if args else None),
        "statement": kwargs.get("statement"),
        "wearable": kwargs.get("wearable"),
        "exam": kwargs.get("exam"),
        "video": kwargs.get("video"),
    }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _risk_notes(statement: UserStatement | None, wearable: WearableData | None, exam: ExamData | None) -> list[str]:
    notes = []
    symptoms = " ".join(statement.symptoms) if statement else ""
    if any(word in symptoms for word in ["胸痛", "胸闷", "头晕", "气短", "晕厥", "呼吸困难"]):
        notes.append("存在胸闷、胸痛、头晕、气短或晕厥相关描述，建议先确认运动安全。")
    if wearable and wearable.avg_blood_oxygen and wearable.avg_blood_oxygen < 95:
        notes.append(f"平均血氧约 {wearable.avg_blood_oxygen}%，如为持续异常应及时就医。")
    if exam and _bp_high(exam.blood_pressure):
        notes.append(f"血压记录为 {exam.blood_pressure}，运动前建议咨询医生确认强度。")
    if exam:
        for name, status in exam.flags.items():
            if "血压" in str(name) and any(mark in str(status) for mark in ["偏高", "异常", "关注"]):
                notes.append(f"{name}：{status}，建议避免突然高强度运动。")
    return notes


def _intensity_level(
    profile: UserProfile,
    statement: UserStatement | None,
    wearable: WearableData | None,
    exam: ExamData | None,
    risk_notes: list[str],
) -> str:
    if risk_notes:
        return "安全确认优先：低强度"
    symptoms = " ".join(statement.symptoms) if statement else ""
    if any(word in symptoms for word in ["运动后不适", "心悸", "胸闷"]):
        return "低强度"
    if wearable and (wearable.avg_steps < 5000 or (wearable.rhr_trend == "上升" and wearable.resting_heart_rate >= 75)):
        return "低强度"
    if profile.exercise_level in ["几乎不运动", "运动较少", "新手"]:
        return "低强度"
    if profile.exercise_level in ["规律运动", "经常运动"] and wearable and wearable.avg_steps >= 8000:
        return "中等强度"
    return "低到中等强度"


def _weekly_plan(intensity: str) -> list[str]:
    if "安全确认" in intensity:
        return [
            "- 周一/三/五：10-15 分钟轻松步行，观察胸闷、头晕、气短等反应。",
            "- 周二/四：5-8 分钟关节活动 + 轻柔拉伸，不做憋气和冲刺。",
            "- 周末：若无不适，可安排一次 20 分钟舒适步行；若不适反复，优先就医沟通。",
        ]
    if "低强度" in intensity:
        return [
            "- 周一：快走 20 分钟 + 徒手深蹲 2 组，每组 8 次。",
            "- 周二：休息或拉伸 10 分钟。",
            "- 周三：快走 20-25 分钟 + 臀桥 2 组，每组 10 次。",
            "- 周四：轻松步行 15 分钟，保持活动不断档。",
            "- 周五：快走 25 分钟 + 平板支撑 2 组，每组 15-20 秒。",
            "- 周末：选择一天 30 分钟轻松户外步行，另一天休息恢复。",
        ]
    return [
        "- 周一：快走/慢跑交替 30 分钟。",
        "- 周二：自重力量训练 20 分钟，以下肢、核心、推拉动作为主。",
        "- 周三：轻松步行或拉伸恢复 20 分钟。",
        "- 周四：有氧 30 分钟，保持可交谈强度。",
        "- 周五：自重力量训练 20-25 分钟。",
        "- 周末：一次较长步行或骑行 40 分钟，另一天休息。",
    ]


def _video_feedback(video: VideoAnalysis | None) -> list[str]:
    if not video:
        return ["- 未提供动作视频资料，本次先给通用动作安全建议：放慢速度、避免憋气、保持膝盖与脚尖方向一致。"]
    lines = []
    if video.action_type:
        lines.append(f"- 动作类型：{video.action_type}。")
    for finding in video.findings:
        lines.append(f"- 观察：{finding}。")
    if video.stability:
        lines.append(f"- 稳定性：{video.stability}。")
    for suggestion in video.suggestions:
        lines.append(f"- 建议：{suggestion}。")
    if video.simulated:
        lines.append("- 该视频反馈为模拟分析结果，仅用于课程演示和动作自查参考。")
    return lines or ["- 视频信息较少，建议补充正侧面或完整动作过程。"]


def _bp_high(bp: str) -> bool:
    numbers = [int(x) for x in re.findall(r"\d+", bp or "")]
    return len(numbers) >= 2 and (numbers[0] >= 140 or numbers[1] >= 90)


def _risk_md(risk_notes: list[str], intensity: str) -> str:
    if risk_notes:
        return "\n".join([f"- {note}" for note in risk_notes])
    return f"- 未识别到明确运动红旗信息，但仍建议按“{intensity}”循序渐进。"


def _join(items: list[str], fallback: str) -> str:
    return "、".join([item for item in items if item]) or fallback


if __name__ == "__main__":
    profile = UserProfile("大学生", 21, "男", 175, 80, ["减脂", "提升体能"], "几乎不运动", ["外卖较多"])
    statement = UserStatement(raw="偶尔胸闷，运动少", symptoms=["偶尔胸闷"], exercise_habit="运动较少")
    wearable = WearableData(7, 5.6, 1.0, 3500, 76, "上升", 97, 1.8)
    exam = ExamData(blood_pressure="132/86", flags={"血压": "临界偏高"})
    video = VideoAnalysis("深蹲", ["膝盖略有内扣", "躯干前倾较明显"], "一般", ["降低负重", "加强髋部控制"])
    print(ExerciseAgent().mock_run(profile=profile, statement=statement, wearable=wearable, exam=exam, video=video).content_md)
