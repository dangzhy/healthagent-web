"""数据解析 Agent（agents/data_parser_agent.py）。

职责（REQUIREMENTS.md 四.2）：把用户自述解析为结构化 :class:`UserStatement`；
另附体检文本 / 医生文本的规则解析辅助（当上游只给到纯文本时）。

双模式：
- ``_run``：调用 LLM 抽取结构化字段（JSON 模式）。
- ``mock_run``：基于正则 / 关键词从自述里抽症状、睡眠感受、饮食习惯等。
"""
from __future__ import annotations

import re

from agents.base import BaseAgent
from core.llm import chat, parse_json
from core.schemas import DoctorNote, ExamData, UserStatement

# --- mock 用关键词词典 -------------------------------------------------------
# 症状：命中即收录（注意 "胸痛" 与 "胸闷" 区分，红旗信号由 safety_agent 处理）。
_SYMPTOM_KEYWORDS = [
    "胸痛", "胸口剧痛", "胸口痛", "剧痛", "胸闷", "心悸", "气短", "喘不过气",
    "呼吸困难", "头晕", "晕厥", "头痛", "失眠", "疲劳", "乏力", "恶心", "腹痛", "咳嗽",
]
_DIET_KEYWORDS = ["奶茶", "外卖", "夜宵", "重口", "清淡", "素食", "油炸", "烧烤"]
_GOAL_KEYWORDS = {
    "减脂": "减脂", "减肥": "减脂", "增肌": "增肌", "改善睡眠": "改善睡眠",
    "提升体能": "提升体能", "控制血脂": "控制血脂", "控制血糖": "控制血糖",
    "控制血压": "控制血压",
}


class DataParserAgent(BaseAgent):
    name = "数据解析Agent"
    emoji = "🧩"

    # ------------------------------------------------------------------ run
    def _run(self, statement_raw: str) -> UserStatement:
        if not statement_raw or not statement_raw.strip():
            return UserStatement(raw=statement_raw or "")
        messages = [
            {
                "role": "system",
                "content": (
                    "你是健康数据解析助手。请把用户的自然语言自述解析为 JSON，"
                    "字段：sleep_feeling(str)、symptoms(list)、exercise_habit(str)、"
                    "diet_habits(list)、stress(str)、goal(str)、constraints(list)。"
                    "只输出 JSON，不要诊断，不要编造未提及的信息。"
                ),
            },
            {"role": "user", "content": statement_raw},
        ]
        data = parse_json(chat(messages, json_mode=True))
        return UserStatement(
            raw=statement_raw,
            sleep_feeling=str(data.get("sleep_feeling", "")),
            symptoms=list(data.get("symptoms", []) or []),
            exercise_habit=str(data.get("exercise_habit", "")),
            diet_habits=list(data.get("diet_habits", []) or []),
            stress=str(data.get("stress", "")),
            goal=str(data.get("goal", "")),
            constraints=list(data.get("constraints", []) or []),
        )

    # --------------------------------------------------------------- mock
    def mock_run(self, statement_raw: str) -> UserStatement:
        return self._rule_parse(statement_raw or "")

    # --------------------------------------------------------------- rule
    def _rule_parse(self, text: str) -> UserStatement:
        st = UserStatement(raw=text)
        if not text.strip():
            return st

        # 症状
        st.symptoms = [kw for kw in _SYMPTOM_KEYWORDS if kw in text]

        # 睡眠感受
        sleep_bits = []
        if "熬夜" in text:
            sleep_bits.append("近期熬夜")
        if "困" in text or "犯困" in text:
            sleep_bits.append("白天困倦")
        if "失眠" in text:
            sleep_bits.append("失眠")
        if "睡不好" in text or "睡眠差" in text:
            sleep_bits.append("睡眠质量差")
        st.sleep_feeling = "，".join(sleep_bits)

        # 运动习惯
        if re.search(r"(不运动|很少运动|运动少|运动较少|几乎不动)", text):
            st.exercise_habit = "运动较少"
        elif "规律运动" in text or "经常运动" in text:
            st.exercise_habit = "规律运动"
        if "久坐" in text:
            st.exercise_habit = (st.exercise_habit + "，久坐").lstrip("，")

        # 饮食习惯
        st.diet_habits = [kw for kw in _DIET_KEYWORDS if kw in text]

        # 压力
        if re.search(r"(压力|焦虑|紧张)", text):
            st.stress = "近期压力较大"

        # 目标
        goals = [v for k, v in _GOAL_KEYWORDS.items() if k in text]
        st.goal = "、".join(dict.fromkeys(goals))

        # 约束
        constraints = []
        if re.search(r"(怕|不想|不希望).{0,6}(累|强度|太高)", text) or "运动太累" in text:
            constraints.append("不希望运动强度太高")
        st.constraints = constraints
        return st

    # ---------------------------------------------- 体检 / 医生文本辅助解析
    def parse_exam_text(self, text: str) -> ExamData:
        """从体检报告纯文本里正则抽取常见指标（解析失败时降级为空 ExamData）。"""
        exam = ExamData()
        if not text:
            return exam

        def _num(pattern: str):
            m = re.search(pattern, text)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    return None
            return None

        exam.bmi = _num(r"BMI[:：\s]*([\d.]+)")
        exam.fasting_glucose = _num(r"空腹血糖[:：\s]*([\d.]+)")
        exam.total_cholesterol = _num(r"总胆固醇[:：\s]*([\d.]+)")
        exam.triglycerides = _num(r"甘油三酯[:：\s]*([\d.]+)")
        exam.ldl = _num(r"(?:低密度脂蛋白|LDL)[^\d]*([\d.]+)")
        exam.hdl = _num(r"(?:高密度脂蛋白|HDL)[^\d]*([\d.]+)")
        exam.uric_acid = _num(r"尿酸[:：\s]*([\d.]+)")
        bp = re.search(r"血压[:：\s]*(\d{2,3}\s*/\s*\d{2,3})", text)
        if bp:
            exam.blood_pressure = bp.group(1).replace(" ", "")
        exam.flags = self._flag_exam(exam)
        return exam

    @staticmethod
    def _flag_exam(exam: ExamData) -> dict:
        """给出各指标的关注层级（正常/偏高/偏低/建议关注）。"""
        flags: dict = {}
        if exam.bmi is not None:
            flags["BMI"] = "偏高" if exam.bmi >= 24 else ("偏低" if exam.bmi < 18.5 else "正常")
        if exam.fasting_glucose is not None:
            flags["空腹血糖"] = "偏高" if exam.fasting_glucose >= 6.1 else "正常"
        if exam.triglycerides is not None:
            flags["甘油三酯"] = "偏高" if exam.triglycerides >= 1.7 else "正常"
        if exam.ldl is not None:
            flags["低密度脂蛋白胆固醇"] = "偏高" if exam.ldl >= 3.4 else "正常"
        if exam.uric_acid is not None:
            flags["尿酸"] = "偏高" if exam.uric_acid >= 420 else "正常"
        if exam.blood_pressure:
            m = re.match(r"(\d+)/(\d+)", exam.blood_pressure)
            if m:
                sys_bp, dia_bp = int(m.group(1)), int(m.group(2))
                if sys_bp >= 140 or dia_bp >= 90:
                    flags["血压"] = "偏高"
                elif sys_bp >= 130 or dia_bp >= 85:
                    flags["血压"] = "建议关注"
                else:
                    flags["血压"] = "正常"
        return flags

    def parse_doctor_text(self, text: str) -> DoctorNote:
        """把医生文本切成行，做最粗的分类（仅记录，不改动用药）。"""
        note = DoctorNote(raw=text or "")
        if not text:
            return note
        for line in re.split(r"[\n；;。]", text):
            line = line.strip()
            if not line:
                continue
            if re.search(r"(复查|复诊|随访)", line):
                note.recheck.append(line)
            elif re.search(r"(服用|用药|药|片|mg)", line):
                note.medication_notes.append(line)
            elif re.search(r"(避免|忌|勿|不要)", line):
                note.avoid.append(line)
            elif re.search(r"(建议|注意|保持|规律|多喝水|少)", line):
                note.lifestyle_advice.append(line)
            else:
                note.diagnoses.append(line)
        return note
