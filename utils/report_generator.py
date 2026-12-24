"""Markdown report rendering for HealthAgent Web.

The pipeline owns analysis and safety review. This module only turns the
``FinalReport`` dataclass into a stable Markdown artifact for display,
download, and history storage.
"""
from __future__ import annotations

from core.schemas import FinalReport

DISCLAIMER_FALLBACK = (
    "本报告仅用于个人健康管理和生活方式参考，不能替代专业医生的诊断、治疗或用药建议。"
    "如果出现持续胸痛、呼吸困难、晕厥、严重不适或体检指标明显异常，请及时前往正规医疗机构就诊。"
)


def render_markdown(report: FinalReport) -> str:
    """Render a ``FinalReport`` as a complete Markdown report."""
    profile = report.profile
    goals = "、".join(profile.goals) if profile.goals else "未填写"
    diet_pref = "、".join(profile.diet_preference) if profile.diet_preference else "未填写"
    allergies = "、".join(profile.allergies) if profile.allergies else "无/未填写"
    disclaimer = report.disclaimer or DISCLAIMER_FALLBACK

    parts: list[str] = [
        "# 个人健康管理报告",
        "",
        f"> 生成时间：{report.created_at}",
        "",
        "## 用户基本信息",
        "",
        "| 字段 | 内容 |",
        "| --- | --- |",
        f"| 昵称 | {profile.nickname} |",
        f"| 年龄 / 性别 | {profile.age} / {profile.gender} |",
        f"| 身高 / 体重 | {profile.height_cm:g} cm / {profile.weight_kg:g} kg |",
        f"| 健康目标 | {goals} |",
        f"| 运动基础 | {profile.exercise_level or '未填写'} |",
        f"| 饮食偏好 | {diet_pref} |",
        f"| 过敏/忌口 | {allergies} |",
        f"| 既往史 | {profile.medical_history or '无/未填写'} |",
        f"| 当前用药 | {profile.medication or '无/未填写'} |",
        "",
        "## 一、整体健康概览",
        "",
        report.overview or "暂无概览。",
        "",
        "## 二、输入数据摘要",
        "",
        report.data_summary or "暂无输入数据摘要。",
        "",
        "## 三、关键指标解读",
        "",
        report.indicator_table_md or "（暂无可解读的量化指标）",
    ]

    for section in report.sections:
        title = section.title or section.agent_name or "专项建议"
        parts.extend(["", f"## {title}", "", section.content_md or "暂无内容。"])
        if section.risk_notes:
            parts.extend(["", "**风险提示**", ""])
            parts.extend(f"- {note}" for note in section.risk_notes)

    parts.extend(
        [
            "",
            "## 九、一周行动计划",
            "",
            report.weekly_plan_md or "暂无一周行动计划。",
            "",
            "## 十、安全说明",
            "",
            disclaimer,
        ]
    )

    if report.safety_changes:
        parts.extend(["", "### 安全审核记录", ""])
        parts.extend(f"- {item}" for item in report.safety_changes)

    if report.stats:
        parts.extend(
            [
                "",
                "### 运行统计",
                "",
                "| 指标 | 值 |",
                "| --- | --- |",
                f"| Agent 数 | {report.stats.get('agents_run', '-')} |",
                f"| LLM 调用 | {report.stats.get('llm_calls', '-')} |",
                f"| 耗时 | {report.stats.get('elapsed_sec', '-')} 秒 |",
                f"| Mock 模式 | {'是' if report.stats.get('mock_mode') else '否'} |",
            ]
        )

    if report.stats.get("refresh"):
        parts.extend(["", "### 专项执行记录", "", "| 专项 | 决策 | 输入变化 |", "| --- | --- | --- |"])
        for item in report.stats["refresh"]:
            label = {"run": "执行", "reuse": "复用草稿", "failed": "执行失败"}[item["action"]]
            reason = "首次计算" if item["changed"] == ["cold"] else "、".join(item["changed"])
            parts.append(f"| {item['agent']} | {label} | {reason or '无'} |")

    return "\n".join(parts).strip() + "\n"


def report_filename(report: FinalReport) -> str:
    """Return a filesystem-friendly markdown filename for a report."""
    created = (report.created_at or "unknown").replace(":", "-").replace(" ", "_")
    nickname = report.profile.nickname or "user"
    return f"health_report_{nickname}_{created}.md"
