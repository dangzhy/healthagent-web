"""Pre-consultation and medical communication agent."""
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
from core.schemas import AgentSection, DoctorNote, ExamData, SystemInputs, UserProfile, UserStatement, WearableData


SYSTEM_PROMPT = """你是 HealthAgent Web 的医疗预问诊 Agent。
你的职责范围严格限于 REQUIREMENTS.md 四.7：根据用户不适症状、异常指标和医生文本生成预问诊问题，帮助用户整理就医前需要描述的信息，并识别红旗信号。
输出必须是中文 Markdown，且只包含这些小节：
## 需要进一步询问的问题
## 建议记录的症状信息
## 就医沟通清单
## 风险提示

安全边界：
- 不直接诊断疾病，不输出“你患有某病”等确诊结论。
- 不推荐处方药，不建议自行服药、停药或调整药量。
- 不替代医生问诊、检查、诊断或治疗。
- 若出现胸痛、严重呼吸困难、晕厥、持续血氧异常、剧烈头痛、血压明显异常等红旗信号，必须建议及时前往正规医疗机构就诊。
- 医生已有医嘱只能作为记录和沟通材料，不得自行更改。
"""


class PreconsultAgent(BaseAgent):
    name = "医疗预问诊 Agent"
    emoji = "🩺"

    # 契约别名：pipeline 按 ARCHITECTURE.md 以 PreConsultAgent 名称导入（见文件末尾赋值）

    def run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        return super().run(*args, expert_note=expert_note, **kwargs)

    def _run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        red_flags = detect_red_flags(
            context["statement"],
            context["wearable"],
            context["exam"],
            context["doctor"],
        )
        user_content = (
            "请基于以下结构化健康资料生成医疗预问诊与就医沟通辅助内容：\n"
            + json.dumps(_jsonable(context), ensure_ascii=False, indent=2)
            + "\n已识别风险提示："
            + json.dumps(red_flags, ensure_ascii=False)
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
            title="八、医疗预问诊与就医沟通辅助",
            content_md=content_md,
            risk_notes=red_flags,
        )

    def mock_run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        profile: UserProfile = context["profile"]
        statement: UserStatement | None = context["statement"]
        wearable: WearableData | None = context["wearable"]
        exam: ExamData | None = context["exam"]
        doctor: DoctorNote | None = context["doctor"]

        risk_notes = detect_red_flags(statement, wearable, exam, doctor)
        symptoms = statement.symptoms if statement else []
        abnormal = _abnormal_indicators(exam)
        doctor_items = _doctor_items(doctor)

        content_md = f"""## 需要进一步询问的问题
- 不适是什么时候开始的？每次持续多久？和熬夜、运动、进食、情绪压力是否有关？
- 症状程度如何变化：是偶发、加重、缓解，还是持续存在？
- 是否伴随胸痛、呼吸困难、明显心悸、头晕、晕厥、剧烈头痛、出冷汗等表现？
- 近期是否有新用药、停药、饮酒、感染、过度运动或连续熬夜？
- 既往病史和家族史中是否有心血管、代谢或呼吸系统相关问题？

## 建议记录的症状信息
- 当前已记录症状：{_join(symptoms, "暂无结构化症状记录")}。
- 建议记录发作时间、持续时长、诱因、缓解方式、严重程度 0-10 分、当时心率/血氧/血压。
- 若有胸闷或胸痛，记录位置、性质、是否放射到肩背/左臂、是否伴随呼吸困难或出汗。
- 若有睡眠和疲劳问题，记录连续几天、白天功能受影响程度，以及是否打鼾憋醒。

## 就医沟通清单
- 基本信息：{profile.age} 岁，{profile.gender}，目标为 {_join(profile.goals, "未提供")}。
- 近期生活背景：运动基础为“{profile.exercise_level}”，饮食偏好为 {_join(profile.diet_preference, "未提供")}。
- 体检/监测关注项：{_join(abnormal, "暂无明确异常指标记录")}。
- 医生文本或既往医嘱记录：{_join(doctor_items, "暂无医生文本记录")}。
- 当前用药记录：{profile.medication or "未提供"}。如正在服药，请带药盒或处方给医生查看，不自行调整。

## 风险提示
{_risk_md(risk_notes)}
- 本节只帮助整理问诊信息，不给出确诊结论，也不推荐处方药。
"""
        content_md = weave_expert_note(content_md, expert_note)
        return AgentSection(
            agent_name=self.name,
            title="八、医疗预问诊与就医沟通辅助",
            content_md=content_md,
            risk_notes=risk_notes,
        )


PreConsultAgent = PreconsultAgent


def detect_red_flags(
    statement: UserStatement | None,
    wearable: WearableData | None,
    exam: ExamData | None,
    doctor: DoctorNote | None,
) -> list[str]:
    """Identify urgent red flags and return notes for AgentSection.risk_notes."""
    notes = []
    text = _all_text(statement, doctor)
    if any(word in text for word in ["胸痛", "胸口剧痛", "胸口痛", "剧痛", "压榨性胸痛", "持续胸痛"]):
        notes.append("红旗信号：出现胸痛或持续胸痛描述，建议及时前往正规医疗机构就诊。")
    if any(word in text for word in ["严重呼吸困难", "呼吸困难", "喘不过气", "气短加重"]):
        notes.append("红旗信号：出现呼吸困难相关描述，若明显或持续应及时就医。")
    if any(word in text for word in ["晕厥", "昏厥", "意识丧失"]):
        notes.append("红旗信号：出现晕厥/意识丧失描述，应及时就医评估。")
    if any(word in text for word in ["剧烈头痛", "突发头痛", "最严重头痛"]):
        notes.append("红旗信号：出现剧烈或突发头痛描述，应及时就医。")
    if wearable and wearable.avg_blood_oxygen and wearable.avg_blood_oxygen < 95:
        notes.append(f"红旗信号：平均血氧约 {wearable.avg_blood_oxygen}%，如为持续异常或伴随不适，应及时就医。")
    if exam and _bp_very_high(exam.blood_pressure):
        notes.append(f"红旗信号：血压记录 {exam.blood_pressure} 明显偏高，建议及时就医确认。")
    if exam:
        for name, status in exam.flags.items():
            label = f"{name}{status}"
            if "血氧" in label and any(mark in str(status) for mark in ["偏低", "异常", "关注"]):
                notes.append(f"红旗信号：{name} 为 {status}，如持续异常应及时就医。")
    return _dedupe(notes)


def _build_context(*args, **kwargs) -> dict[str, Any]:
    if args and isinstance(args[0], SystemInputs):
        inputs = args[0]
        return {
            "profile": inputs.profile,
            "statement": kwargs.get("statement"),
            "wearable": inputs.wearable,
            "exam": inputs.exam,
            "doctor": inputs.doctor,
        }
    return {
        "profile": kwargs.get("profile") or (args[0] if args else None),
        "statement": kwargs.get("statement"),
        "wearable": kwargs.get("wearable"),
        "exam": kwargs.get("exam"),
        "doctor": kwargs.get("doctor"),
    }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _all_text(statement: UserStatement | None, doctor: DoctorNote | None) -> str:
    chunks = []
    if statement:
        chunks.extend(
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
    if doctor:
        chunks.extend(
            [
                doctor.raw,
                " ".join(doctor.diagnoses),
                " ".join(doctor.recheck),
                " ".join(doctor.medication_notes),
                " ".join(doctor.avoid),
                " ".join(doctor.lifestyle_advice),
            ]
        )
    return " ".join(chunks)


def _abnormal_indicators(exam: ExamData | None) -> list[str]:
    if not exam:
        return []
    items = []
    if exam.bmi:
        items.append(f"BMI {exam.bmi}")
    if exam.blood_pressure:
        items.append(f"血压 {exam.blood_pressure}")
    for name, status in exam.flags.items():
        if any(mark in str(status) for mark in ["偏高", "偏低", "异常", "关注", "临界"]):
            items.append(f"{name}：{status}")
    return items


def _doctor_items(doctor: DoctorNote | None) -> list[str]:
    if not doctor:
        return []
    items = []
    items.extend([f"医生提示：{item}" for item in doctor.diagnoses])
    items.extend([f"建议复查：{item}" for item in doctor.recheck])
    items.extend([f"用药记录：{item}" for item in doctor.medication_notes])
    items.extend([f"避免事项：{item}" for item in doctor.avoid])
    items.extend([f"生活建议：{item}" for item in doctor.lifestyle_advice])
    if doctor.raw and not items:
        items.append(doctor.raw)
    return items


def _bp_very_high(bp: str) -> bool:
    numbers = [int(x) for x in re.findall(r"\d+", bp or "")]
    return len(numbers) >= 2 and (numbers[0] >= 180 or numbers[1] >= 120)


def _risk_md(risk_notes: list[str]) -> str:
    if risk_notes:
        return "\n".join([f"- {note}" for note in risk_notes])
    return "- 当前资料未识别到必须立即处理的红旗信号；若症状加重、持续或影响日常活动，仍建议及时就医。"


def _join(items: list[str], fallback: str) -> str:
    return "、".join([item for item in items if item]) or fallback


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


if __name__ == "__main__":
    profile = UserProfile("大学生", 21, "男", 175, 80, ["减脂", "改善睡眠"], "几乎不运动", ["奶茶", "外卖"])
    statement = UserStatement(raw="偶尔胸闷但不严重，白天困", symptoms=["偶尔胸闷", "疲劳"])
    wearable = WearableData(7, 5.6, 1.0, 3500, 76, "上升", 97, 1.8)
    exam = ExamData(bmi=26.1, blood_pressure="132/86", flags={"BMI": "偏高", "血脂": "略高"})
    doctor = DoctorNote(raw="建议复查血脂", recheck=["血脂"])
    section = PreconsultAgent().mock_run(profile=profile, statement=statement, wearable=wearable, exam=exam, doctor=doctor)
    print(section.content_md)
    print("risk_notes:", section.risk_notes)
