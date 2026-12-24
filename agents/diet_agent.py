"""Diet planning agent."""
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
from core.schemas import AgentSection, ExamData, SystemInputs, UserProfile, UserStatement


SYSTEM_PROMPT = """你是 HealthAgent Web 的饮食规划 Agent。
你的职责范围严格限于 REQUIREMENTS.md 四.3：根据 BMI、血糖、血脂、尿酸、饮食偏好和健康目标，生成可执行的饮食生活方式建议。
输出必须是中文 Markdown，且只包含这些小节：
## 饮食问题分析
## 主要调整方向
## 一日饮食示例
## 高频场景替代建议
## 需要谨慎的食物类型

安全边界：
- 不直接诊断疾病，不输出“你患有某病”等确诊结论。
- 不给出疾病治疗饮食处方，不替代医生或营养师。
- 不建议自行服药、停药或调整药量。
- 若存在血糖、血脂、尿酸、血压等异常指标，只能做风险提示，并建议遵医嘱或咨询医生/营养师。
- 若用户描述胸痛、严重呼吸困难、晕厥、持续血氧异常、剧烈头痛等异常症状，应先提醒及时就医。
"""


class DietAgent(BaseAgent):
    name = "饮食规划 Agent"
    emoji = "🥗"

    def run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        return super().run(*args, expert_note=expert_note, **kwargs)

    def _run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        user_content = "请基于以下结构化健康资料生成饮食规划建议：\n" + json.dumps(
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
            title="四、饮食规划建议",
            content_md=content_md,
            risk_notes=_risk_notes(context["exam"]),
        )

    def mock_run(self, *args, expert_note: str = "", **kwargs) -> AgentSection:
        context = _build_context(*args, **kwargs)
        profile: UserProfile = context["profile"]
        statement: UserStatement | None = context["statement"]
        exam: ExamData | None = context["exam"]

        bmi = _bmi(profile, exam)
        flags = exam.flags if exam else {}
        preferences = list(profile.diet_preference)
        if statement:
            preferences.extend(statement.diet_habits)

        problem_lines = []
        if bmi and bmi >= 24:
            problem_lines.append(f"- 当前 BMI 约为 {bmi:.1f}，体重管理可作为近期重点。")
        if _has_flag(flags, ["血脂", "胆固醇", "甘油三酯", "ldl", "LDL"]):
            problem_lines.append("- 体检中存在血脂相关关注项，饮食上建议减少油炸、高糖饮品和高饱和脂肪摄入。")
        if _has_flag(flags, ["血糖", "空腹血糖"]):
            problem_lines.append("- 血糖指标需要关注，建议优先稳定三餐节奏，减少含糖饮料和精制甜点。")
        if _has_flag(flags, ["尿酸"]):
            problem_lines.append("- 尿酸指标需要关注时，应谨慎频繁摄入酒精、浓汤和高嘌呤食物。")
        if not problem_lines:
            problem_lines.append("- 当前资料未显示明确饮食风险项，可围绕目标做温和、可持续调整。")

        scene_lines = _scene_suggestions(preferences)
        cautious = _cautious_foods(flags, preferences)
        allergies = "、".join(profile.allergies) if profile.allergies else "暂无特别记录"

        content_md = f"""## 饮食问题分析
{chr(10).join(problem_lines)}
- 饮食偏好/习惯：{_join(preferences, "未提供明显偏好")}。
- 过敏或忌口记录：{allergies}，建议所有替代方案都避开相关食物。

## 主要调整方向
- 每餐先保证蛋白质和蔬菜，再安排主食，避免只靠少吃硬扛。
- 主食从精制米面逐步替换为燕麦、杂粮饭、全麦面、薯类等更有饱腹感的来源。
- 饮品优先选择无糖茶、白水、气泡水或少糖选项，把含糖饮料从“每天”降到“每周 1-2 次”。
- 外卖优先选蒸、煮、炖、清炒类，酱料分开放，少选炸鸡、肥牛饭、重油拌面。
- 若体检指标持续异常，请带着报告咨询医生或营养师，本建议只作健康管理参考。

## 一日饮食示例
- 早餐：鸡蛋或无糖酸奶 + 燕麦/全麦面包 + 一份水果。
- 午餐：半盘蔬菜 + 一掌心瘦肉/鱼/豆制品 + 一拳杂粮饭，酱汁减半。
- 加餐：无糖酸奶、坚果一小把或水果，避免用奶茶顶替正餐。
- 晚餐：清淡蛋白质 + 蔬菜 + 少量主食，尽量不把夜宵变成第二顿晚餐。

## 高频场景替代建议
{chr(10).join(scene_lines)}

## 需要谨慎的食物类型
{chr(10).join(cautious)}
"""
        content_md = weave_expert_note(content_md, expert_note)
        return AgentSection(
            agent_name=self.name,
            title="四、饮食规划建议",
            content_md=content_md,
            risk_notes=_risk_notes(exam),
        )


def _build_context(*args, **kwargs) -> dict[str, Any]:
    if args and isinstance(args[0], SystemInputs):
        inputs = args[0]
        return {
            "profile": inputs.profile,
            "statement": kwargs.get("statement"),
            "exam": inputs.exam,
        }
    return {
        "profile": kwargs.get("profile") or (args[0] if args else None),
        "statement": kwargs.get("statement"),
        "exam": kwargs.get("exam"),
    }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _bmi(profile: UserProfile, exam: ExamData | None) -> float | None:
    if exam and exam.bmi:
        return exam.bmi
    if profile and profile.height_cm and profile.weight_kg:
        return profile.weight_kg / ((profile.height_cm / 100) ** 2)
    return None


def _has_flag(flags: dict, keys: list[str]) -> bool:
    for name, status in flags.items():
        text = f"{name}{status}"
        if any(key in text for key in keys) and any(mark in str(status) for mark in ["偏高", "偏低", "关注", "异常"]):
            return True
    return False


def _scene_suggestions(preferences: list[str]) -> list[str]:
    text = " ".join(preferences)
    lines = []
    if "奶茶" in text or "甜" in text:
        lines.append("- 奶茶：优先无糖/三分糖、小杯、少奶盖少珍珠；把它当加餐而不是日常补水。")
    else:
        lines.append("- 饮品：日常以白水、无糖茶为主，含糖饮料放在可控频率内。")
    if "外卖" in text:
        lines.append("- 外卖：选择轻食饭、盖饭少酱、汤粉少汤底油；额外加一份蔬菜比单纯少吃更稳。")
    else:
        lines.append("- 正餐：在食堂或家常饭里先固定“蔬菜 + 蛋白质 + 主食”的组合。")
    if "夜宵" in text or "熬夜" in text:
        lines.append("- 夜宵：若确实饥饿，选择牛奶/无糖酸奶/鸡蛋/水果，避免烧烤、炸物和高糖饮品。")
    else:
        lines.append("- 晚间：睡前 2-3 小时尽量结束大量进食，减少影响睡眠的重口味食物。")
    return lines


def _cautious_foods(flags: dict, preferences: list[str]) -> list[str]:
    lines = ["- 高糖饮料、甜点、油炸食品和重油酱料建议控制频率。"]
    if _has_flag(flags, ["血脂", "胆固醇", "甘油三酯", "ldl", "LDL"]):
        lines.append("- 血脂相关指标需关注时，肥肉、动物油、奶油点心、炸物不宜频繁。")
    if _has_flag(flags, ["血糖", "空腹血糖"]):
        lines.append("- 血糖需关注时，避免空腹大量甜饮和连续多餐精制主食叠加。")
    if _has_flag(flags, ["尿酸"]):
        lines.append("- 尿酸需关注时，酒精、浓肉汤、动物内脏、部分海鲜应谨慎。")
    if any("素" in item for item in preferences):
        lines.append("- 素食人群注意补足豆制品、蛋奶或其他优质蛋白来源。")
    return lines


def _risk_notes(exam: ExamData | None) -> list[str]:
    if not exam:
        return []
    notes = []
    for name, status in exam.flags.items():
        if any(mark in str(status) for mark in ["偏高", "偏低", "关注", "异常"]):
            notes.append(f"{name}：{status}，建议结合医生或营养师意见解读。")
    return notes


def _join(items: list[str], fallback: str) -> str:
    return "、".join([item for item in items if item]) or fallback


if __name__ == "__main__":
    profile = UserProfile(
        nickname="大学生",
        age=21,
        gender="男",
        height_cm=175,
        weight_kg=80,
        goals=["减脂", "改善睡眠", "提升体能"],
        exercise_level="几乎不运动",
        diet_preference=["喜欢奶茶", "外卖较多"],
    )
    statement = UserStatement(raw="最近熬夜，喜欢奶茶和外卖，想减脂。", diet_habits=["夜宵偶尔"])
    exam = ExamData(bmi=26.1, flags={"BMI": "偏高", "甘油三酯": "偏高", "血压": "临界偏高"})
    print(DietAgent().mock_run(profile=profile, statement=statement, exam=exam).content_md)
