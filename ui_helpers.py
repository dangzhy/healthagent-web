from __future__ import annotations

import random
import re
import time
from copy import deepcopy
from typing import Any, Callable

from core.llm import is_mock_mode
from core.session import ChatSession

TASK_OPTIONS: list[tuple[str, str | None]] = [
    ("饮食", "diet"),
    ("运动", "exercise"),
    ("睡眠", "sleep"),
    ("生活习惯", "lifestyle"),
    ("预问诊", "preconsult"),
    ("全面报告", "full"),
]

TASK_LABEL_BY_AGENT = {
    "diet": "饮食",
    "exercise": "运动",
    "sleep": "睡眠",
    "lifestyle": "生活习惯",
    "preconsult": "预问诊",
    "full": "全面报告",
}

TASK_EMOJI = {
    "diet": "🥗",
    "exercise": "🏃",
    "sleep": "😴",
    "lifestyle": "☀️",
    "preconsult": "🩺",
    "full": "📋",
}

AGENT_EMOJI = {
    "意图路由": "🧭",
    "数据解析Agent": "🧩",
    "总控健康分析师Agent": "🧠",
    "知识专家Agent": "📚",
    "饮食规划Agent": "🥗",
    "饮食规划 Agent": "🥗",
    "运动指导Agent": "🏃",
    "运动指导 Agent": "🏃",
    "睡眠恢复Agent": "😴",
    "睡眠恢复 Agent": "😴",
    "生活习惯指导Agent": "☀️",
    "生活习惯指导 Agent": "☀️",
    "医疗预问诊Agent": "🩺",
    "医疗预问诊 Agent": "🩺",
    "安全审核Agent": "🛡️",
    "对话": "💬",
    "storage": "💾",
}

ROLE_COLOR = {
    "解析": "blue",
    "总控": "violet",
    "专家": "orange",
    "专项": "green",
    "安全": "red",
    "对话": "gray",
    "存储": "gray",
}

SPECIALIST_BY_AGENT_NAME = {
    "饮食规划Agent": "diet",
    "饮食规划 Agent": "diet",
    "运动指导Agent": "exercise",
    "运动指导 Agent": "exercise",
    "睡眠恢复Agent": "sleep",
    "睡眠恢复 Agent": "sleep",
    "生活习惯指导Agent": "lifestyle",
    "生活习惯指导 Agent": "lifestyle",
    "医疗预问诊Agent": "preconsult",
    "医疗预问诊 Agent": "preconsult",
}

AGENT_NAME_BY_SPECIALIST = {v: k for k, v in SPECIALIST_BY_AGENT_NAME.items()}

TOPIC_TO_AGENT = {
    "饮食营养": "diet",
    "运动强度": "exercise",
    "睡眠卫生": "sleep",
    "生活习惯": "lifestyle",
    "预问诊要点": "preconsult",
}

TOPIC_LABEL = {
    "diet": "高血脂饮食原则",
    "exercise": "心率与运动强度",
    "sleep": "睡眠卫生",
    "lifestyle": "久坐与生活方式",
    "preconsult": "预问诊要点",
}


class ChainNarrator:
    """Build structured handoff stages from pipeline callback events."""

    def __init__(
        self,
        session: ChatSession,
        decision_agents: list[str] | None = None,
        current_query: str = "",
    ) -> None:
        self.session = session
        self.decision_agents = list(decision_agents or [])
        self.current_query = current_query.strip()
        self.started_at = time.perf_counter()
        self.raw_events: list[dict[str, str]] = []
        self._nodes: dict[str, dict[str, Any]] = {}
        self._specialist_order: list[str] = []
        self._dispatch_reason = ""
        self._final_elapsed = 0.0

    def callback(self, on_update: Callable[["ChainNarrator"], None] | None = None) -> Callable[[str, str, str], None]:
        def _wrapped(agent: str, status: str, message: str) -> None:
            self.ingest(agent, status, message)
            if on_update:
                on_update(self)

        return _wrapped

    def ingest(self, agent: str, status: str, message: str = "") -> None:
        self._mock_delay(agent, status)
        msg = compact(message)
        self.raw_events.append({"agent": agent, "status": status, "message": msg})

        if agent == "意图路由":
            self._dispatch_reason = msg or self._dispatch_reason
            self._upsert_node(
                key="coordinator",
                agent="总控健康分析师Agent",
                emoji="🧠",
                role="总控",
                status="running",
                summary=f"正在判断任务意图：{msg or '读取用户请求'}",
                detail=self._coordinator_detail(msg),
            )
            return

        if agent == "数据解析Agent":
            self._handle_parser(status, msg)
            return

        if agent == "总控健康分析师Agent":
            self._handle_coordinator(status, msg)
            return

        # single 模式没有总控 done 事件：下游（专家/专项/安全）一旦开始，
        # 说明意图判断与分发已完成，把总控节点从"分析中"翻成完成，避免状态卡死。
        self._finish_coordinator_if_running()

        if status == "think":
            self._handle_expert_think(msg)
            return

        if agent in ("知识专家Agent", "专家智能体"):
            self._handle_expert_done(msg)
            return

        if agent in SPECIALIST_BY_AGENT_NAME:
            self._handle_specialist(agent, status, msg)
            return

        if agent == "安全审核Agent":
            self._handle_safety(status, msg)
            return

        if agent == "对话":
            self._upsert_node(
                key="chat",
                agent="对话模块",
                emoji="💬",
                role="对话",
                status="done" if status == "done" else "running",
                summary="基于历史报告与本轮追问进行轻量回答",
                detail={
                    "输入": "历史报告、最近对话与本轮追问",
                    "分析": msg or "检索相关报告段落。",
                    "调用": "对话检索/LLM 或 mock 检索",
                    "传递": "将相关上下文传递给回复生成器",
                    "输出": "生成追问回答。",
                },
            )

    def stages(self) -> list[dict[str, Any]]:
        stage1 = {
            "stage_name": "① 数据解析",
            "layout": "single",
            "nodes": [self._nodes["parser"]] if "parser" in self._nodes else [],
        }
        stage2 = {
            "stage_name": "② 总控整合分发",
            "layout": "single",
            "nodes": [self._nodes["coordinator"]] if "coordinator" in self._nodes else [],
        }
        specialists = [
            self._nodes[f"specialist:{name}"]
            for name in self._specialist_order
            if f"specialist:{name}" in self._nodes
        ]
        if "chat" in self._nodes and not specialists:
            specialists = [self._nodes["chat"]]
        stage3 = {
            "stage_name": "③ 专家咨询 + 专项分析",
            "layout": "parallel" if len(specialists) > 1 else "single",
            "nodes": specialists,
        }
        stage4_nodes = [self._nodes["safety"]] if "safety" in self._nodes else []
        stage4 = {"stage_name": "④ 安全审核", "layout": "single", "nodes": stage4_nodes}
        return [stage for stage in [stage1, stage2, stage3, stage4] if stage["nodes"]]

    def payload(self) -> dict[str, Any]:
        self._final_elapsed = self.elapsed()
        stages = self.stages()
        return {
            "kind": "handoff_stages",
            "stages": deepcopy(stages),
            "events": list(self.raw_events),
            "agent_count": self.agent_count(stages),
            "parallel_count": self.parallel_count(stages),
            "elapsed_sec": self._final_elapsed,
            "title": self.summary_title(stages),
            "chain": self.chain_diagram(stages),
        }

    def summary_title(self, stages: list[dict[str, Any]] | None = None) -> str:
        stages = stages or self.stages()
        return (
            f"🧠 本次分析：{self.agent_count(stages)} 个 Agent 协作 · "
            f"{self.parallel_count(stages)} 个并行分支 · 耗时 {self.elapsed():g} 秒"
        )

    def chain_diagram(self, stages: list[dict[str, Any]] | None = None) -> str:
        stages = stages or self.stages()
        branch_icons = []
        for stage in stages:
            if stage["stage_name"].startswith("③"):
                branch_icons = [node["emoji"] for node in stage["nodes"]]
        middle = "[" + "∥".join(branch_icons) + "]" if branch_icons else "[]"
        return f"🧩 → 🧠 → {middle} → 🛡️"

    def elapsed(self) -> float:
        if self._final_elapsed:
            return self._final_elapsed
        return round(time.perf_counter() - self.started_at, 3)

    def agent_count(self, stages: list[dict[str, Any]] | None = None) -> int:
        names = set()
        for stage in stages or self.stages():
            for node in stage["nodes"]:
                names.add(node["agent"])
                if node.get("expert"):
                    names.add("知识专家Agent")
        return len(names)

    def parallel_count(self, stages: list[dict[str, Any]] | None = None) -> int:
        for stage in stages or self.stages():
            if stage["stage_name"].startswith("③"):
                return len(stage["nodes"])
        return 0

    def _finish_coordinator_if_running(self) -> None:
        node = self._nodes.get("coordinator")
        if node and node.get("status") == "running":
            node["status"] = "done"
            node["summary"] = "已完成意图判断与任务分发"

    def _handle_parser(self, status: str, msg: str) -> None:
        done = status == "done"
        self._upsert_node(
            key="parser",
            agent="数据解析Agent",
            emoji="🧩",
            role="解析",
            status="done" if done else "running",
            summary=("已抽取症状、习惯与目标线索" if done else f"收到本轮输入 {self._statement_len()} 字"),
            detail={
                "输入": f"{self._statement_label()} {self._statement_len()} 字；{self._input_sources()}。",
                "分析": self._parser_process() if not done else f"抽取结果：{msg or '已完成结构化抽取'}。",
                "调用": "DataParserAgent.run(statement_raw)",
                "传递": "将症状、睡眠感受、饮食习惯、压力与目标传递给总控。",
                "输出": msg or "结构化 UserStatement。",
            },
        )

    def _handle_coordinator(self, status: str, msg: str) -> None:
        if status == "info" and msg:
            self._dispatch_reason = (self._dispatch_reason + "；" + msg).strip("；")
        existing_done = self._nodes.get("coordinator", {}).get("status") == "done"
        done = status == "done" or (status == "info" and existing_done)
        summary = "已整合画像并完成分发" if done else "正在整合画像与调度下游 Agent"
        if "调用" in msg or "→" in msg:
            summary = f"决定调度：{msg}"
        self._upsert_node(
            key="coordinator",
            agent="总控健康分析师Agent",
            emoji="🧠",
            role="总控",
            status="done" if done else "running",
            summary=summary,
            detail=self._coordinator_detail(msg),
        )

    def _handle_expert_think(self, msg: str) -> None:
        specialist = self._agent_from_topic(msg) or self._next_specialist()
        if not specialist:
            return
        self._ensure_specialist_node(specialist)
        expert = {
            "agent": "知识专家Agent",
            "emoji": "📚",
            "role": "专家",
            "status": "running",
            "summary": "接收结构化数据，整合医学知识，handoff 给下游。",
            "detail": {
                "输入": f"结构化健康数据；咨询主题：{msg or TOPIC_LABEL.get(specialist, '健康知识')}。",
                "分析": self._expert_process(specialist),
                "调用": "KnowledgeExpertAgent.consult(topic, question)",
                "传递": f"将知识条目 handoff 给{TASK_LABEL_BY_AGENT.get(specialist, specialist)}专项 Agent。",
                "输出": f"知识条目《{TOPIC_LABEL.get(specialist, '健康管理原则')}》（来源见完成态标注）。",
            },
        }
        self._nodes[f"specialist:{specialist}"]["expert"] = expert
        self._nodes[f"specialist:{specialist}"]["status"] = "running"

    def _handle_expert_done(self, msg: str) -> None:
        for specialist in reversed(self._specialist_order):
            node = self._nodes.get(f"specialist:{specialist}")
            if node and node.get("expert") and node["expert"]["status"] != "done":
                node["expert"]["status"] = "done"
                node["expert"]["summary"] = f"已获得知识条目并 handoff：{msg or '专家结论已就绪'}"
                node["expert"]["detail"]["输出"] = msg or node["expert"]["detail"]["输出"]
                return

    def _handle_specialist(self, agent: str, status: str, msg: str) -> None:
        specialist = SPECIALIST_BY_AGENT_NAME[agent]
        self._ensure_specialist_node(specialist)
        if not self._nodes[f"specialist:{specialist}"].get("expert"):
            self._nodes[f"specialist:{specialist}"]["expert"] = self._fallback_expert_node(specialist, "running")
        done = status == "done"
        node = self._nodes[f"specialist:{specialist}"]
        if done and node.get("expert") and node["expert"].get("status") != "done":
            node["expert"]["status"] = "done"
            node["expert"]["summary"] = "已整合知识边界并 handoff 给下游专项 Agent。"
        node.update(
            {
                "agent": agent,
                "emoji": AGENT_EMOJI.get(agent, "🤖"),
                "role": "专项",
                "status": "done" if done else "running",
                "summary": self._specialist_summary(specialist, msg, done),
                "detail": self._specialist_detail(specialist, msg, done),
            }
        )

    def _handle_safety(self, status: str, msg: str) -> None:
        done = status == "done"
        changed = self._changed_count(msg)
        self._upsert_node(
            key="safety",
            agent="安全审核Agent",
            emoji="🛡️",
            role="安全",
            status="done" if done else "running",
            summary=(f"完成红旗检测与违禁审核，修改 {changed} 处" if done else "正在接收全部小节并做安全审核"),
            detail={
                "输入": "专项小节、整体报告草稿与用户风险线索。",
                "分析": "逐条检查红旗症状、绝对化医疗表述、诊断/处方边界和就医提醒。",
                "调用": "SafetyAgent.review(report)",
                "传递": "将安全修订后的内容传递给最终回复。",
                "输出": f"修改 {changed} 处；{msg or '审核完成'}。",
            },
        )

    def _ensure_specialist_node(self, specialist: str) -> None:
        key = f"specialist:{specialist}"
        if specialist not in self._specialist_order:
            self._specialist_order.append(specialist)
        if key not in self._nodes:
            agent = AGENT_NAME_BY_SPECIALIST.get(specialist, specialist)
            self._nodes[key] = {
                "agent": agent,
                "emoji": AGENT_EMOJI.get(agent, TASK_EMOJI.get(specialist, "🤖")),
                "role": "专项",
                "status": "pending",
                "summary": f"等待接收总控 handoff 的{TASK_LABEL_BY_AGENT.get(specialist, specialist)}任务",
                "detail": self._specialist_detail(specialist, "", False),
                "expert": None,
            }

    def _fallback_expert_node(self, specialist: str, status: str) -> dict[str, Any]:
        return {
            "agent": "知识专家Agent",
            "emoji": "📚",
            "role": "专家",
            "status": status,
            "summary": "接收结构化数据，整合医学知识边界，handoff 给下游。",
            "detail": {
                "输入": f"结构化健康数据；专项主题：{TASK_LABEL_BY_AGENT.get(specialist, specialist)}。",
                "分析": self._expert_process(specialist),
                "调用": "前端 ChainNarrator 根据专项事件生成知识中转说明",
                "传递": f"将知识边界 handoff 给{TASK_LABEL_BY_AGENT.get(specialist, specialist)}专项 Agent。",
                "输出": f"参考知识条目《{TOPIC_LABEL.get(specialist, '健康管理原则')}》。",
            },
        }

    def _upsert_node(self, key: str, **node: Any) -> None:
        existing = self._nodes.get(key, {})
        existing.update(node)
        self._nodes[key] = existing

    def _coordinator_detail(self, msg: str) -> dict[str, str]:
        agents = self.decision_agents or self._specialist_order
        selected = "、".join(TASK_LABEL_BY_AGENT.get(a, a) for a in agents) if agents else "由路由/总控判断"
        return {
            "输入": f"结构化数据与任务选择：{selected}。",
            "分析": msg or self._dispatch_reason or "整合基础信息、体检、手环与用户目标，判断任务模式。",
            "调用": "route()/CoordinatorAgent.dispatch",
            "传递": f"将画像、体检摘要、手环摘要 handoff 给：{selected}。",
            "输出": self._dispatch_reason or msg or "调度计划与健康画像。",
        }

    def _specialist_detail(self, specialist: str, msg: str, done: bool) -> dict[str, str]:
        label = TASK_LABEL_BY_AGENT.get(specialist, specialist)
        return {
            "输入": f"总控画像、{self._input_sources()}、结构化自述" + ("、专家知识" if self._has_expert(specialist) else "") + "。",
            "分析": self._specialist_process(specialist),
            "调用": f"{AGENT_NAME_BY_SPECIALIST.get(specialist, label)}.run(inputs, statement, expert_note)",
            "传递": "将专项小节 handoff 给安全审核 Agent。",
            "输出": (f"输出「{msg}」。" if done and msg else f"生成{label}建议草稿。"),
        }

    def _specialist_summary(self, specialist: str, msg: str, done: bool) -> str:
        label = TASK_LABEL_BY_AGENT.get(specialist, specialist)
        if done:
            return f"已接收{self._short_sources()}，输出{label}建议"
        return f"正在分析{self._short_sources()}，生成{label}建议"

    def _parser_process(self) -> str:
        parts = ["识别近期自述中的睡眠、饮食、运动和症状线索。"]
        if self._statement_text():
            parts.append(f"正在从 {self._statement_len()} 字文本中抽取可调度字段。")
        return " ".join(parts)

    def _statement_text(self) -> str:
        return self.current_query or (self.session.inputs.statement_raw or "")

    def _statement_len(self) -> int:
        return len(self._statement_text())

    def _statement_label(self) -> str:
        return "本轮输入" if self.current_query else "会话自述"

    def _expert_process(self, specialist: str) -> str:
        label = TOPIC_LABEL.get(specialist, "健康管理原则")
        data_note = self._numeric_note()
        return f"围绕《{label}》主题整合专业知识（RAG→LLM→内置库三级降级，实际来源见完成态标注）。{data_note}"

    def _specialist_process(self, specialist: str) -> str:
        data_note = self._numeric_note()
        if specialist == "diet":
            return f"对照饮食偏好、BMI/血脂风险与目标，拆解可执行饮食调整。{data_note}"
        if specialist == "exercise":
            return f"结合运动基础、步数、静息心率与安全边界，生成循序渐进计划。{data_note}"
        if specialist == "sleep":
            return f"结合睡眠时长、夜醒与自述困倦，定位作息和睡眠卫生切入点。{data_note}"
        if specialist == "lifestyle":
            return f"整合压力、久坐、饮水与屏幕习惯，生成生活方式微调方案。{data_note}"
        if specialist == "preconsult":
            return f"整理症状、异常指标与医生文本，形成就医前信息清单。{data_note}"
        return f"整合现有健康数据生成专项建议。{data_note}"

    def _input_sources(self) -> str:
        inputs = self.session.inputs
        sources = []
        if inputs.profile and (inputs.profile.nickname or inputs.profile.age):
            sources.append("基础信息")
        if inputs.exam:
            sources.append("体检数据")
        if inputs.wearable:
            sources.append("手环数据")
        if inputs.video:
            sources.append("动作视频")
        if inputs.doctor:
            sources.append("医生文本")
        return "、".join(sources) if sources else "当前会话数据"

    def _short_sources(self) -> str:
        parts = []
        if self.session.inputs.exam:
            parts.append("BMI与体检数据")
        if self.session.inputs.wearable:
            parts.append("手环数据")
        if self.session.inputs.doctor:
            parts.append("医生文本")
        return "、".join(parts) if parts else "当前数据"

    def _numeric_note(self) -> str:
        notes = []
        exam = self.session.inputs.exam
        wearable = self.session.inputs.wearable
        if exam and exam.bmi is not None:
            notes.append(f"正在比对 BMI {exam.bmi:g} 与目标区间。")
        if exam and exam.flags:
            notes.append(f"已纳入关注项：{'、'.join(list(exam.flags.keys())[:3])}。")
        if wearable:
            notes.append(f"已纳入近 {wearable.days} 天平均睡眠 {wearable.avg_sleep_hours:g}h、日均 {wearable.avg_steps} 步。")
        return " ".join(notes)

    def _agent_from_topic(self, message: str) -> str | None:
        for topic, agent in TOPIC_TO_AGENT.items():
            if topic in message:
                return agent
        return None

    def _next_specialist(self) -> str | None:
        for specialist in self.decision_agents:
            if f"specialist:{specialist}" not in self._nodes or not self._nodes[f"specialist:{specialist}"].get("expert"):
                return specialist
        return self.decision_agents[0] if self.decision_agents else None

    def _has_expert(self, specialist: str) -> bool:
        node = self._nodes.get(f"specialist:{specialist}")
        return bool(node and node.get("expert"))

    def _changed_count(self, message: str) -> str:
        match = re.search(r"(\d+)", message or "")
        if match:
            return match.group(1)
        if "无需" in (message or "") or "无" in (message or ""):
            return "0"
        return "若干"

    def _mock_delay(self, agent: str, status: str) -> None:
        if is_mock_mode() and self._should_delay(agent, status):
            time.sleep(random.uniform(0.5, 1.2))

    def _should_delay(self, agent: str, status: str) -> bool:
        if status not in {"start", "think", "done"}:
            return False
        return agent not in {"storage"}


def compact(message: str, limit: int = 160) -> str:
    clean = str(message or "").replace("\n", " ").strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "..."
