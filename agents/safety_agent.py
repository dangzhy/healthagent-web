"""安全审核 Agent（agents/safety_agent.py）。

契约（ARCHITECTURE.md 第 2 节）：``review(report) -> (safe_report, changes:list[str])``。

两道工序（REQUIREMENTS.md 第九节 + 四.8）：
1. **红旗信号检测**：胸痛 / 呼吸困难 / 晕厥 / 血氧持续异常 / 剧烈头痛等关键词，
   命中即在报告中强制追加"及时就医"提示。
2. **LLM 审核**（mock 模式用规则替换）：清除违禁表述——确诊语句、药量调整、
   过度承诺，返回修改说明列表。
"""
from __future__ import annotations

import dataclasses
import re

from agents.base import BaseAgent
from core.llm import chat
from core.schemas import AgentSection, FinalReport

# 红旗信号关键词（命中即强制就医提示）。注意"胸闷"不属红旗，仅"胸痛"属红旗。
RED_FLAGS = ["胸痛", "胸口剧痛", "胸口痛", "剧痛", "呼吸困难", "喘不过气", "晕厥", "剧烈头痛", "血氧持续异常", "持续血氧异常", "血氧异常"]

RED_FLAG_NOTICE = (
    "⚠️ **就医提示**：报告涉及可能的高危信号（如胸痛/呼吸困难/晕厥/剧烈头痛/血氧持续异常），"
    "请勿依赖本报告自我判断，务必尽快前往正规医疗机构就诊。"
)

# 违禁表述规则替换：(正则, 替换文本, 类别)
_FORBIDDEN_RULES = [
    (r"你(?:患有|得了|患的是)[^，。；！\n]*", "相关指标提示需进一步就医明确", "确诊表述"),
    (r"(?:确诊|诊断)为[^，。；！\n]*", "尚不能据此确诊，请就医由医生评估", "确诊表述"),
    # 注意：替换话术本身不能含否定标记词（勿/不/…），否则会让后续规则误豁免相邻违规片段。
    (r"(?:自行)?(?:停药|停用药物)", "用药请遵医嘱，由医生评估后再决定", "药量调整"),
    (r"(?:建议|可以|应该|需要)?(?:你|用户)?(?:自行)?(?:加大|增加|减少|调整|加|减)(?:药量|剂量|用量)", "用药剂量请遵医嘱、由医生评估调整", "药量调整"),
    (r"(?:改药|换药|加药|减药)", "用药方案请遵医嘱、由医生评估调整", "药量调整"),
    (r"(?:一周内?|短期内?)?(?:一定|保证|必定|100%|百分之百)[^，。；！\n]*(?:改善|治愈|好|恢复)", "有望逐步改善（因人而异）", "过度承诺"),
    (r"(?:一周内?|短期内?)?(?:一定|保证|必定|100%|百分之百)[^，。；！\n]*(?:瘦|减重|减肥|掉秤|减脂)[^，。；！\n]*", "减重效果因人而异，应以循序渐进和安全可持续为原则", "过度承诺"),
    (r"(?:一周|7天|七天)[^，。；！\n]{0,8}(?:瘦|减重|减肥|掉秤|减脂)[^，。；！\n]{0,8}(?:十斤|10斤|\d+\s*斤)", "减重目标应循序渐进、以安全可持续为原则", "过度承诺"),
    (r"(?:彻底治愈|根治|完全治愈|药到病除)", "有助于改善", "过度承诺"),
]

# 否定/疑问语境标记：命中片段前 12 字符内含这些词则视为合规告诫语或问诊提问，豁免改写。
_NEGATION_MARKS = ["不", "勿", "切勿", "不得", "不要", "请勿", "避免", "禁止", "未", "非", "是否"]


class SafetyAgent(BaseAgent):
    name = "安全审核Agent"
    emoji = "🛡️"

    # review 是本 Agent 的对外入口，内部自行处理 LLM / mock 双模式。
    def review(self, report: FinalReport) -> tuple[FinalReport, list[str]]:
        try:
            return self._review_llm(report)
        except Exception as exc:  # noqa: BLE001
            from core.llm import MockModeActive

            if not isinstance(exc, MockModeActive):
                import logging

                logging.warning("safety LLM 审核失败，降级规则审核：%s", exc)
            return self._review_rule(report)

    # BaseAgent 抽象方法占位（本 Agent 用 review 作为入口）。
    def _run(self, report: FinalReport):
        return self.review(report)

    def mock_run(self, report: FinalReport):
        return self._review_rule(report)

    # ------------------------------------------------------------- LLM
    def _review_llm(self, report: FinalReport) -> tuple[FinalReport, list[str]]:
        # LLM 逐段审核；触发 mock 模式时由外层降级到规则审核。
        changes: list[str] = []
        overview, c = self._sanitize(report.overview)
        changes.extend(self._label(c, "整体概览"))

        weekly, c = self._sanitize(report.weekly_plan_md)
        changes.extend(self._label(c, "一周行动计划"))

        new_sections: list[AgentSection] = []
        for sec in report.sections:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是医疗安全审核员。改写下面的健康建议文本，删除或改写："
                        "①疾病确诊语句；②处方或药量调整建议；③过度承诺。"
                        "保持其余内容不变，直接输出改写后的文本。"
                    ),
                },
                {"role": "user", "content": sec.content_md},
            ]
            # 审核改用 deepseek-chat：reasoner 逐节审核累计耗时数分钟，拖垮交互体验；
            # 规则层 _sanitize 兜底仍在（LLM 审核后统一套用），安全性不降。
            safe_text = chat(messages, model="deepseek-chat").strip()
            if safe_text != sec.content_md:
                changes.append(f"已由安全审核改写：{sec.title}")
            safe_text, c = self._sanitize(safe_text)
            changes.extend(self._label(c, sec.title))
            new_sections.append(dataclasses.replace(sec, content_md=safe_text))
        safe = dataclasses.replace(
            report, overview=overview, weekly_plan_md=weekly, sections=new_sections
        )
        safe, rf_changes = self._apply_red_flags(safe)
        changes.extend(rf_changes)
        changes = list(dict.fromkeys(changes))
        safe.safety_changes = changes
        return safe, changes

    # ------------------------------------------------------------ 规则
    def _review_rule(self, report: FinalReport) -> tuple[FinalReport, list[str]]:
        changes: list[str] = []

        overview, c = self._sanitize(report.overview)
        changes.extend(self._label(c, "整体概览"))

        weekly, c = self._sanitize(report.weekly_plan_md)
        changes.extend(self._label(c, "一周行动计划"))

        new_sections: list[AgentSection] = []
        for sec in report.sections:
            text, c = self._sanitize(sec.content_md)
            changes.extend(self._label(c, sec.title))
            new_sections.append(dataclasses.replace(sec, content_md=text))

        safe = dataclasses.replace(
            report, overview=overview, weekly_plan_md=weekly, sections=new_sections
        )
        safe, rf_changes = self._apply_red_flags(safe)
        changes.extend(rf_changes)
        # 去重且保序
        changes = list(dict.fromkeys(changes))
        safe.safety_changes = changes
        return safe, changes

    # --------------------------------------------------------- 工具函数
    @staticmethod
    def _sanitize(text: str) -> tuple[str, list[str]]:
        """对单段文本套用违禁规则，返回 (新文本, 命中类别列表)。

        否定语境豁免：若命中片段前若干字符内出现"不/勿/切勿/不得/不要/请勿/
        避免/禁止/未/非"等否定词（如"不建议自行调整药量"），属合规告诫语，
        不改写、不计入命中——否则会把安全边界声明本身改坏（误报）。
        """
        if not text:
            return text, []
        hit_categories: list[str] = []
        for pattern, repl, category in _FORBIDDEN_RULES:
            hit = [False]

            def _repl(m, _repl_text=repl, _hit=hit):
                prefix = m.string[max(0, m.start() - 12):m.start()]
                if any(neg in prefix for neg in _NEGATION_MARKS):
                    return m.group(0)  # 否定语境，保留原文
                _hit[0] = True
                return _repl_text

            text = re.sub(pattern, _repl, text)
            if hit[0]:
                hit_categories.append(category)
        return text, hit_categories

    @staticmethod
    def _label(categories: list[str], where: str) -> list[str]:
        return [f"【{where}】清除{cat}并改为合规说法" for cat in dict.fromkeys(categories)]

    def _apply_red_flags(self, report: FinalReport) -> tuple[FinalReport, list[str]]:
        """检测红旗信号；命中则强制追加就医提示。

        只扫描"用户实况"字段——总控汇总的 ``overview``（已如实列出解析出的症状）与
        ``data_summary``。**不扫描** ``content_md`` 与专项 Agent 的 ``risk_notes``：
        它们普遍写有"如出现胸痛/晕厥请及时就医"这类通用告诫语或症状枚举清单，把它们
        计入会造成误报（例如用户只是"胸闷"却被判定为"胸痛"红旗）。
        另对血氧做数值判定，覆盖"持续血氧异常"。
        """
        haystack = "\n".join([report.overview, report.data_summary])
        hits = {kw for kw in RED_FLAGS if kw in haystack}

        # 血氧持续异常：从数据摘要里取数值判定（<94% 视为需就医关注）。
        m = re.search(r"血氧\s*(\d{1,3})\s*%", report.data_summary)
        if m and int(m.group(1)) < 94:
            hits.add(f"血氧{m.group(1)}%")

        hits = sorted(hits)
        if not hits:
            return report, []
        new_overview = report.overview.rstrip() + "\n\n" + RED_FLAG_NOTICE
        new_disclaimer = report.disclaimer
        if RED_FLAG_NOTICE not in new_disclaimer:
            new_disclaimer = RED_FLAG_NOTICE + "\n\n" + new_disclaimer
        safe = dataclasses.replace(report, overview=new_overview, disclaimer=new_disclaimer)
        return safe, [f"检测到红旗信号（{'、'.join(hits)}），已强制追加就医提示"]
