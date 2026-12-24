"""总控健康分析师 Agent（agents/coordinator_agent.py）。

契约（ARCHITECTURE.md 第 2 节）三个方法：
- ``build_profile(inputs, statement) -> str``：健康画像（文字）。
- ``dispatch(inputs, statement) -> list[dict]``：按 REQUIREMENTS.md 五.6 的
  条件规则决定调用哪些专项 Agent，返回名单 + 理由。
- ``compose_report(...) -> FinalReport``：把各段落汇总为十段结构报告。
"""
from __future__ import annotations

from datetime import datetime

from agents.base import BaseAgent
from core.llm import chat
from core.schemas import (
    AgentSection,
    DoctorNote,
    ExamData,
    FinalReport,
    SystemInputs,
    UserStatement,
    WearableData,
)

DISCLAIMER = (
    "本报告仅用于个人健康管理和生活方式参考，不能替代专业医生的诊断、治疗或用药建议。"
    "如果出现持续胸痛、呼吸困难、晕厥、严重不适或体检指标明显异常，请及时前往正规医疗机构就诊。"
)

# 代谢相关目标：命中即触发饮食 Agent。
_METABOLIC_GOALS = {"减脂", "控制血脂", "控制血糖", "控制血压", "增肌"}


class CoordinatorAgent(BaseAgent):
    name = "总控健康分析师Agent"
    emoji = "🧠"

    # =============================================================== 画像
    def build_profile(self, inputs: SystemInputs, statement: UserStatement) -> str:
        try:
            return self._build_profile_llm(inputs, statement)
        except Exception as exc:  # noqa: BLE001 - LLM 失败/mock 均降级
            from core.llm import MockModeActive

            if not isinstance(exc, MockModeActive):
                import logging

                logging.warning("build_profile LLM 失败，降级 mock：%s", exc)
            return self._build_profile_mock(inputs, statement)

    def _build_profile_llm(self, inputs: SystemInputs, statement: UserStatement) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "你是总控健康分析师，请基于给定信息用一段话概述用户当前健康画像，"
                    "点出睡眠、运动、体重/代谢、生活习惯的整体状态与需要关注的方向。"
                    "不做疾病诊断，语气客观。"
                ),
            },
            {"role": "user", "content": self._profile_facts(inputs, statement)},
        ]
        return chat(messages).strip()

    def _build_profile_mock(self, inputs: SystemInputs, statement: UserStatement) -> str:
        p = inputs.profile
        bits: list[str] = [
            f"{p.nickname}（{p.age}岁 / {p.gender}，{p.height_cm:.0f}cm / {p.weight_kg:.0f}kg）"
        ]
        w = inputs.wearable
        if w:
            bits.append(
                f"近{w.days}天平均睡眠约{w.avg_sleep_hours:.1f}小时、日均步数约{w.avg_steps}，"
                f"静息心率{w.rhr_trend}（当前约{w.resting_heart_rate}次/分），血氧约{w.avg_blood_oxygen:.0f}%"
            )
        e = inputs.exam
        if e and e.flags:
            concern = "、".join(f"{k}{v}" for k, v in e.flags.items() if v not in ("正常", ""))
            if concern:
                bits.append(f"体检提示{concern}")
        if statement.symptoms:
            bits.append("自述有" + "、".join(statement.symptoms) + "等主观不适")
        if statement.sleep_feeling:
            bits.append(statement.sleep_feeling)
        goal = statement.goal or "、".join(p.goals)
        summary = (
            "整体来看，用户睡眠时长偏短、运动量偏低，存在一定体重与代谢管理压力，"
            "并伴随熬夜等生活习惯问题；主要健康目标为" + (goal or "改善生活方式") + "。"
            "建议围绕睡眠、运动、饮食和作息进行循序渐进的调整，并对主观不适保持关注。"
        )
        return "；".join(bits) + "。" + summary

    @staticmethod
    def _profile_facts(inputs: SystemInputs, statement: UserStatement) -> str:
        p = inputs.profile
        lines = [
            f"基本信息：{p.nickname}，{p.age}岁，{p.gender}，{p.height_cm}cm，{p.weight_kg}kg",
            f"健康目标：{'、'.join(p.goals)}；运动基础：{p.exercise_level}",
            f"自述：{statement.raw}",
        ]
        if inputs.wearable:
            w = inputs.wearable
            lines.append(
                f"手环：睡眠{w.avg_sleep_hours}h/深睡{w.avg_deep_sleep_hours}h，步数{w.avg_steps}，"
                f"静息心率{w.resting_heart_rate}({w.rhr_trend})，血氧{w.avg_blood_oxygen}"
            )
        if inputs.exam and inputs.exam.flags:
            lines.append("体检关注：" + str(inputs.exam.flags))
        return "\n".join(lines)

    # ============================================================= 分发
    def dispatch(self, inputs: SystemInputs, statement: UserStatement) -> list[dict]:
        """按 REQUIREMENTS.md 五.6 条件规则决定专项 Agent 名单 + 理由。

        返回 ``[{"agent": "diet", "reason": "..."}, ...]``，顺序固定，供
        pipeline 顺序调用与日志记录。
        """
        plan: list[dict] = []
        p = inputs.profile
        exam = inputs.exam
        w = inputs.wearable

        # 饮食：有饮食目标或体检代谢指标
        diet_reasons = []
        if _METABOLIC_GOALS.intersection(p.goals) or (statement.goal and _METABOLIC_GOALS.intersection(statement.goal)):
            diet_reasons.append("存在减脂/血脂等饮食相关目标")
        if exam and any(exam.flags.get(k) in ("偏高", "建议关注") for k in exam.flags):
            diet_reasons.append("体检存在需关注的代谢指标")
        if diet_reasons:
            plan.append({"agent": "diet", "reason": "；".join(diet_reasons)})

        # 运动：有运动数据或视频
        ex_reasons = []
        if w is not None:
            ex_reasons.append("有手环运动/步数数据")
        if inputs.video is not None:
            ex_reasons.append("上传了动作视频")
        if "提升体能" in p.goals or "增肌" in p.goals:
            ex_reasons.append("有提升体能/增肌目标")
        if ex_reasons:
            plan.append({"agent": "exercise", "reason": "；".join(ex_reasons)})

        # 睡眠：有睡眠数据或疲劳描述
        sleep_reasons = []
        if w is not None:
            sleep_reasons.append("有手环睡眠数据")
        if statement.sleep_feeling:
            sleep_reasons.append(f"自述睡眠相关：{statement.sleep_feeling}")
        if any(s in ("疲劳", "乏力", "失眠") for s in statement.symptoms):
            sleep_reasons.append("自述疲劳/失眠")
        if sleep_reasons:
            plan.append({"agent": "sleep", "reason": "；".join(sleep_reasons)})

        # 生活习惯：有久坐、压力、熬夜等描述
        life_reasons = []
        if "熬夜" in statement.sleep_feeling:
            life_reasons.append("存在熬夜")
        if statement.stress:
            life_reasons.append("存在压力")
        if "久坐" in statement.exercise_habit:
            life_reasons.append("久坐")
        if statement.diet_habits:
            life_reasons.append("饮食习惯需调整（" + "、".join(statement.diet_habits) + "）")
        if life_reasons:
            plan.append({"agent": "lifestyle", "reason": "；".join(life_reasons)})

        # 医疗预问诊：有症状或异常指标
        pre_reasons = []
        if statement.symptoms:
            pre_reasons.append("自述症状：" + "、".join(statement.symptoms))
        if exam and any(v in ("偏高", "偏低", "建议关注") for v in exam.flags.values()):
            pre_reasons.append("体检存在异常/需关注指标")
        if inputs.doctor and (inputs.doctor.diagnoses or inputs.doctor.raw):
            pre_reasons.append("有医生文本需整理")
        if pre_reasons:
            plan.append({"agent": "preconsult", "reason": "；".join(pre_reasons)})

        return plan

    # ============================================================ 汇总
    def compose_report(
        self,
        inputs: SystemInputs,
        statement: UserStatement,
        overview: str,
        sections: list[AgentSection],
        stats: dict,
        safety_changes: list[str] | None = None,
    ) -> FinalReport:
        return FinalReport(
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            profile=inputs.profile,
            overview=overview,
            data_summary=self._data_summary(inputs, statement),
            indicator_table_md=self._indicator_table(inputs),
            sections=sections,
            weekly_plan_md=self._weekly_plan(sections),
            safety_changes=safety_changes or [],
            disclaimer=DISCLAIMER,
            stats=stats,
        )

    # --------------------------------------------------------- 报告子块
    @staticmethod
    def _data_summary(inputs: SystemInputs, statement: UserStatement) -> str:
        rows = []
        if inputs.statement_raw:
            rows.append(f"- 用户自述：已接收（{len(inputs.statement_raw)}字）")
        if inputs.wearable:
            w = inputs.wearable
            rows.append(
                f"- 手环数据：近{w.days}天，平均睡眠{w.avg_sleep_hours:.1f}h、"
                f"日均步数{w.avg_steps}、静息心率{w.resting_heart_rate}、血氧{w.avg_blood_oxygen:.0f}%"
            )
        if inputs.exam:
            rows.append("- 体检报告：已接收并提取关键指标")
        if inputs.doctor and (inputs.doctor.raw or inputs.doctor.diagnoses):
            rows.append("- 医生文本：已接收（仅记录，不改动用药）")
        if inputs.video:
            v = inputs.video
            rows.append(f"- 动作视频：已接收（{v.action_type or '未标注动作'}，{'模拟分析' if v.simulated else '真实分析'}）")
        if not rows:
            rows.append("- （无结构化数据，仅基于基本信息与自述）")
        return "\n".join(rows)

    @staticmethod
    def _indicator_table(inputs: SystemInputs) -> str:
        header = "| 指标 | 当前值 | 参考解释 | 关注程度 |\n| --- | --- | --- | --- |"
        rows: list[str] = []
        e = inputs.exam
        if e:
            def add(name, val, ref):
                if val is None or val == "":
                    return
                rows.append(f"| {name} | {val} | {ref} | {e.flags.get(name, '正常')} |")

            add("BMI", e.bmi, "18.5–23.9 为正常范围")
            add("血压", e.blood_pressure, "<130/85 mmHg 较理想")
            add("空腹血糖", e.fasting_glucose, "3.9–6.1 mmol/L")
            add("总胆固醇", e.total_cholesterol, "<5.2 mmol/L")
            add("甘油三酯", e.triglycerides, "<1.7 mmol/L")
            add("低密度脂蛋白胆固醇", e.ldl, "<3.4 mmol/L")
            add("高密度脂蛋白胆固醇", e.hdl, ">1.0 mmol/L 为宜")
            add("尿酸", e.uric_acid, "男性 <420 μmol/L")
        w = inputs.wearable
        if w:
            rows.append(f"| 平均睡眠 | {w.avg_sleep_hours:.1f} 小时 | 建议 7–8 小时 | {'偏低' if w.avg_sleep_hours < 7 else '正常'} |")
            rows.append(f"| 日均步数 | {w.avg_steps} | 建议 6000–8000 | {'偏低' if w.avg_steps < 6000 else '正常'} |")
            rows.append(f"| 静息心率 | {w.resting_heart_rate}（{w.rhr_trend}） | 60–100 次/分 | {'建议关注' if w.rhr_trend == '上升' else '正常'} |")
            rows.append(f"| 血氧 | {w.avg_blood_oxygen:.0f}% | ≥95% | {'建议关注' if w.avg_blood_oxygen < 95 else '正常'} |")
        if not rows:
            return "（暂无可解读的量化指标）"
        return header + "\n" + "\n".join(rows)

    @staticmethod
    def _weekly_plan(sections: list[AgentSection]) -> str:
        """汇总各专项 Agent 的 risk_notes / 标题，给出一周行动计划骨架。

        专项 Agent 完整落地后可替换为更精细的合并逻辑；此处提供确定性骨架。
        """
        lines = [
            "| 时间 | 建议安排 |",
            "| --- | --- |",
            "| 周一 | 早睡 30 分钟；晚餐后快走 20 分钟 |",
            "| 周二 | 自重训练（深蹲/俯卧撑）10–15 分钟；奶茶改无糖或减半 |",
            "| 周三 | 步数目标 6000；午休 20 分钟补充精力 |",
            "| 周四 | 拉伸 + 快走 20 分钟；外卖优先低油少盐 |",
            "| 周五 | 记录一天饮水量与作息；避免 23:30 后入睡 |",
            "| 周六 | 30 分钟中等强度有氧（快走/慢跑，量力而行）|",
            "| 周日 | 复盘本周睡眠与步数；整理需向医生说明的问题 |",
        ]
        titles = "、".join(s.title for s in sections)
        if titles:
            lines.append("")
            lines.append(f"> 本计划整合了以下专项建议：{titles}。具体细节见各章节。")
        return "\n".join(lines)
