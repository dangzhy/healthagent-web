"""流水线（core/pipeline.py）。

``run_pipeline(inputs: SystemInputs, ui_callback=None) -> FinalReport``

顺序（ARCHITECTURE.md 第 4 节）：
1. data_parser：自述 → UserStatement。
2. coordinator.build_profile → 健康画像（文字）。
3. coordinator.dispatch → 决定调用哪些专项 Agent（名单 + 理由，记入日志）。
4. 对当前计划的各专项依次比较输入，重新执行或复用草稿。
5. coordinator.compose_report 生成草稿 → safety_agent.review 审核全部内容
   （红旗信号检测 + 违禁表述清除）。
6. storage.save_record（utils 由他人开发，缺失时降级跳过）。

``ui_callback(agent_name, status, message)``，status ∈ {start, done, info, reuse, failed}；
全过程同时写 ``outputs/run_log.md``（报告截图素材）。
"""
from __future__ import annotations

import logging
import os
import time
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from core import llm
from core.refresh import Draft, DraftCache
from core.schemas import AgentSection, FinalReport, SystemInputs, UserStatement

from agents.coordinator_agent import DISCLAIMER, CoordinatorAgent
from agents.data_parser_agent import DataParserAgent
from agents.knowledge_expert_agent import KnowledgeExpertAgent
from agents.safety_agent import SafetyAgent

if TYPE_CHECKING:
    from core.router import RouteDecision
    from core.session import ChatSession

# --- 专项 Agent 注册表：优先正式实现，缺失回退 stub（import 兜底透明） ---------
try:
    from agents.diet_agent import DietAgent  # type: ignore
except ImportError:
    from agents.diet_agent_stub import DietAgent

try:
    from agents.exercise_agent import ExerciseAgent  # type: ignore
except ImportError:
    from agents.exercise_agent_stub import ExerciseAgent

try:
    from agents.sleep_agent import SleepAgent  # type: ignore
except ImportError:
    from agents.sleep_agent_stub import SleepAgent

try:
    from agents.lifestyle_agent import LifestyleAgent  # type: ignore
except ImportError:
    from agents.lifestyle_agent_stub import LifestyleAgent

try:
    from agents.preconsult_agent import PreConsultAgent  # type: ignore
except ImportError:
    from agents.preconsult_agent_stub import PreConsultAgent

SPECIALIST_REGISTRY = {
    "diet": DietAgent,
    "exercise": ExerciseAgent,
    "sleep": SleepAgent,
    "lifestyle": LifestyleAgent,
    "preconsult": PreConsultAgent,
}

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # healthagent-web/
_RUN_LOG = os.path.join(_HERE, "outputs", "run_log.md")


def run_pipeline(inputs: SystemInputs, ui_callback=None, *, cache: DraftCache | None = None) -> FinalReport:
    start = time.time()
    llm.reset_call_count()
    _reset_log()

    def emit(agent_name: str, status: str, message: str = "") -> None:
        _write_log(f"- `{status}` **{agent_name}** {message}".rstrip())
        if ui_callback:
            try:
                ui_callback(agent_name, status, message)
            except Exception:  # noqa: BLE001 - UI 回调失败不得中断流水线
                logging.warning("ui_callback 抛异常，已忽略", exc_info=True)

    _write_log(f"# HealthAgent 运行日志 {datetime.now():%Y-%m-%d %H:%M:%S}")
    _write_log(f"mock_mode = {llm.is_mock_mode()}\n")

    # 1) 数据解析
    parser = DataParserAgent()
    emit(parser.name, "start", "解析用户自述")
    statement = parser.run(inputs.statement_raw)
    emit(parser.name, "done", f"识别症状 {statement.symptoms or '无'}")

    coordinator = CoordinatorAgent()

    # 2) 健康画像
    emit(coordinator.name, "start", "构建健康画像")
    overview = coordinator.build_profile(inputs, statement)
    emit(coordinator.name, "done", "画像已生成")

    # 3) 分发
    emit(coordinator.name, "info", "决定专项 Agent 名单")
    plan = coordinator.dispatch(inputs, statement)
    for item in plan:
        emit(coordinator.name, "info", f"→ 纳入计划 {item['agent']}：{item['reason']}")

    # 4) Re-plan every time. Reuse only raw drafts for the active specialists.
    sections = []
    next_entries: dict[str, Draft] = {}
    trace = []
    mock = llm.is_mock_mode()
    for item in plan:
        key = item["agent"]
        agent_cls = SPECIALIST_REGISTRY.get(key)
        if agent_cls is None:
            logging.warning("未知专项 Agent：%s，跳过", item["agent"])
            continue
        agent = agent_cls()
        context = agent.context(inputs, statement=statement) if hasattr(agent, "context") else None
        section, changed = None, ["cold"]
        if cache is not None and context is not None:
            section, changed = cache.lookup(key, context, mock, agent_cls)
        event = {"agent": key, "action": "reuse" if section else "run", "changed": changed}
        trace.append(event)
        if section is not None:
            next_entries[key] = cache.entries[key]
            sections.append(section)
            emit(agent.name, "reuse", "输入未变，复用上次综合报告的专项草稿，重新审核")
            continue
        emit(agent.name, "start", "、".join(changed))
        try:
            section = agent.run(**context) if context is not None else agent.run(inputs, statement=statement)
        except Exception:  # noqa: BLE001 - 单个 Agent 失败不得拖垮全流程
            logging.warning("专项 Agent %s 执行失败，跳过", agent.name, exc_info=True)
            event["action"] = "failed"
            emit(agent.name, "failed", "执行失败，未使用旧草稿")
            continue
        if cache is not None and context is not None:
            next_entries[key] = Draft(deepcopy(context), deepcopy(section), mock, agent_cls)
        sections.append(section)
        emit(agent.name, "done", section.title)

    # 5) 组装草稿 + 安全审核
    safety = SafetyAgent()
    stats = {
        "agents_run": sum(t["action"] != "reuse" for t in trace) + 3,
        "refresh": trace,
        "llm_calls": llm.CALL_COUNT,
        "elapsed_sec": 0.0,  # 收尾填充
        "mock_mode": llm.is_mock_mode(),
    }
    draft = coordinator.compose_report(inputs, statement, overview, sections, stats)

    emit(safety.name, "start", "红旗信号检测 + 违禁表述审核")
    safe_report, changes = safety.review(draft)
    if cache is not None:
        cache.entries = next_entries
    emit(safety.name, "done", f"修改 {len(changes)} 处" if changes else "无需修改")

    # 6) 收尾统计与保存
    safe_report.stats["llm_calls"] = llm.CALL_COUNT
    safe_report.stats["elapsed_sec"] = round(time.time() - start, 3)

    try:
        from utils.storage import save_record  # type: ignore

        save_record(safe_report)
        emit("storage", "done", "已保存本次分析记录")
    except Exception:  # noqa: BLE001 - storage 由他人开发，缺失/失败降级跳过
        logging.info("storage 不可用，跳过保存")

    _write_log(f"\n完成：agents_run={safe_report.stats['agents_run']}，"
               f"llm_calls={safe_report.stats['llm_calls']}，"
               f"elapsed={safe_report.stats['elapsed_sec']}s")
    return safe_report


# --- run_log 辅助 -----------------------------------------------------------
def _reset_log() -> None:
    try:
        os.makedirs(os.path.dirname(_RUN_LOG), exist_ok=True)
        with open(_RUN_LOG, "w", encoding="utf-8") as f:
            f.write("")
    except OSError:
        logging.warning("无法初始化 run_log", exc_info=True)


def _write_log(line: str) -> None:
    try:
        with open(_RUN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


# ===========================================================================
# 对话式交互：run_task
# ===========================================================================
@dataclass
class TaskResult:
    mode: str                                    # full | single | chat
    content_md: str = ""                         # 对话气泡正文
    report: FinalReport | None = None            # full 模式复用 run_pipeline 的产物
    thinking: list[dict] = field(default_factory=list)  # [{agent, status, message}]


# 专项领域 -> (专家咨询主题, 报告小节序号提示)
_DOMAIN_TOPIC = {
    "diet": "饮食营养",
    "exercise": "运动强度",
    "sleep": "睡眠卫生",
    "lifestyle": "生活习惯",
    "preconsult": "预问诊要点",
}


def run_task(
    session: "ChatSession",
    query: str,
    decision: "RouteDecision",
    ui_callback=None,
) -> TaskResult:
    """按路由决策执行一次任务，返回对话气泡正文 + 思考链。

    - full   → 带会话级草稿的 run_pipeline，产出完整 FinalReport；
    - single → data_parser + 名单内专项（先咨询专家智能体）+ safety 只审该小节；
    - chat   → 必要时刷新报告，仅用当前版本的历史回答。

    ``ui_callback(agent, status, message)`` 新增 ``status="think"``（决策理由、
    专家咨询等元认知事件）。
    """
    thinking: list[dict] = []

    def emit(agent: str, status: str, message: str = "") -> None:
        thinking.append({"agent": agent, "status": status, "message": message})
        if ui_callback:
            try:
                ui_callback(agent, status, message)
            except Exception:  # noqa: BLE001 - UI 回调失败不得中断任务
                logging.warning("ui_callback 抛异常，已忽略", exc_info=True)

    # 决策理由进思考链（status=think）
    emit("意图路由", "think", decision.reason)

    if decision.mode == "full":
        content_md, report = _task_full(session, emit)
        return TaskResult(mode="full", content_md=content_md, report=report, thinking=thinking)

    if decision.mode == "single":
        content_md = _task_single(session, query, decision, emit)
        return TaskResult(mode="single", content_md=content_md, report=None, thinking=thinking)

    # chat
    if session.refresh_pending:
        emit("总控健康分析师Agent", "info", "资料已修改，先更新报告再回答追问")
        _task_full(session, emit)
    content_md = _task_chat(session, query, emit)
    return TaskResult(mode="chat", content_md=content_md, report=None, thinking=thinking)


# --- full ------------------------------------------------------------------
def _task_full(session: "ChatSession", emit) -> tuple[str, FinalReport]:
    report = run_pipeline(session.inputs, emit, cache=session.drafts)
    session.last_report = report
    session.refresh_pending = False
    n = len(report.sections)
    content_md = (
        report.overview.rstrip()
        + f"\n\n已为你生成完整健康报告，包含 **{n} 个专项小节**、关键指标解读与一周行动计划，详见下方报告卡片。"
    )
    return content_md, report


# --- single ----------------------------------------------------------------
def _task_single(session: "ChatSession", query: str, decision: "RouteDecision", emit) -> str:
    inputs = session.inputs
    parser = DataParserAgent()
    emit(parser.name, "start", "解析用户自述")
    statement = parser.run(inputs.statement_raw)
    emit(parser.name, "done", f"识别症状 {statement.symptoms or '无'}")

    expert = KnowledgeExpertAgent()
    sections: list[AgentSection] = []
    for name in decision.agents:
        agent_cls = SPECIALIST_REGISTRY.get(name)
        if agent_cls is None:
            logging.warning("未知专项 Agent：%s，跳过", name)
            continue
        # 6) 调专项前先咨询专家智能体（事件进思考链，status=think）
        topic, question = _consult_spec(name, inputs, statement, query)
        emit(expert.name, "think", f"咨询专家智能体：{topic} · {question[:24]}")
        note = expert.consult(topic, question)
        emit(expert.name, "done", f"专家结论已就绪（来源：{note.source}）")

        agent = agent_cls()
        emit(agent.name, "start", "")
        try:
            section = agent.run(inputs, statement=statement, expert_note=note.content_md)
        except Exception:  # noqa: BLE001 - 单个 Agent 失败不拖垮任务
            logging.warning("专项 Agent %s 执行失败，跳过", agent.name, exc_info=True)
            emit(agent.name, "info", "执行失败，已跳过")
            continue
        sections.append(section)
        emit(agent.name, "done", section.title)

    # safety 只审本次小节
    safety = SafetyAgent()
    emit(safety.name, "start", "审核本次小节")
    safe_sections, changes = _review_sections(safety, inputs, statement, sections)
    emit(safety.name, "done", f"修改 {len(changes)} 处" if changes else "无需修改")

    body = "\n\n---\n\n".join(s.content_md for s in safe_sections) or "（本次未生成有效内容）"
    if changes:
        body += "\n\n> 🛡️ 安全审核：" + "；".join(changes)

    # 关键：single 结果并入 last_report，否则后续追问会被路由误判为"无历史报告"
    # 而重复触发专项任务（bug：问"还能喝奶茶吗"又生成一份饮食报告）。
    _merge_into_last_report(session, statement, safe_sections)
    if safe_sections:
        session.refresh_pending = False
    return body


def _merge_into_last_report(
    session: "ChatSession", statement: UserStatement, sections: list[AgentSection]
) -> None:
    """把 single 模式产出的小节并入 session.last_report（同标题覆盖，其余追加），
    使 chat 追问模式有内容可检索、路由器能感知"已有报告"。"""
    if not sections:
        return
    report = session.last_report
    if report is None:
        session.last_report = FinalReport(
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            profile=session.inputs.profile,
            overview=("自述有" + "、".join(statement.symptoms) + "等主观不适。") if statement.symptoms else "已生成定向专项建议。",
            data_summary="",
            indicator_table_md="",
            sections=list(sections),
            weekly_plan_md="",
            safety_changes=[],
            disclaimer=DISCLAIMER,
            stats={},
        )
        return
    by_title = {s.title: s for s in report.sections}
    for s in sections:
        by_title[s.title] = s
    report.sections = list(by_title.values())


def _consult_spec(name: str, inputs: SystemInputs, statement: UserStatement, query: str) -> tuple[str, str]:
    """构造给专家智能体的 (主题, 问题摘要)，注入用户关键实况以便内置库精准命中。"""
    profile = inputs.profile
    exam = inputs.exam
    flags = exam.flags if exam else {}
    concern = "、".join(f"{k}{v}" for k, v in flags.items() if v not in ("正常", "")) or "无明显异常指标"
    goals = "、".join(profile.goals) or "未设定目标"
    symptoms = "、".join(statement.symptoms) or "无明确症状"
    diet = "、".join(list(profile.diet_preference) + (statement.diet_habits if statement else [])) or "未提供"
    tail = f" 用户追问：{query.strip()}" if query and not query.startswith("[task:") else ""
    topic = _DOMAIN_TOPIC.get(name, name)

    if name == "diet":
        q = f"用户{concern}，饮食偏好{diet}，健康目标{goals}，日常饮食如何调整。{tail}"
    elif name == "exercise":
        bp = flags.get("血压", "未知")
        q = f"用户血压{bp}、运动基础{profile.exercise_level or '未知'}，症状{symptoms}，如何安全循序渐进运动。{tail}"
    elif name == "sleep":
        q = f"用户睡眠情况：{statement.sleep_feeling or '存在睡眠困扰'}，如何改善睡眠卫生与作息。{tail}"
    elif name == "lifestyle":
        q = f"用户压力：{statement.stress or '未知'}，可能久坐熬夜，如何调整生活习惯。{tail}"
    elif name == "preconsult":
        q = f"用户症状{symptoms}、异常指标{concern}，就医前需要准备哪些问诊信息与红旗识别。{tail}"
    else:
        q = tail.strip() or goals
    return topic, q


def _review_sections(
    safety: SafetyAgent,
    inputs: SystemInputs,
    statement: UserStatement,
    sections: list[AgentSection],
) -> tuple[list[AgentSection], list[str]]:
    """用 safety.review 只审这几段小节。

    构造一个最小 FinalReport 包裹小节，并把用户真实症状/血氧填入 overview /
    data_summary，使红旗信号检测与整链一致；返回净化后的小节与修改说明。
    """
    overview = ("自述有" + "、".join(statement.symptoms) + "等主观不适。") if statement.symptoms else ""
    data_summary = ""
    if inputs.wearable:
        data_summary = f"手环数据：血氧{inputs.wearable.avg_blood_oxygen:.0f}%"
    draft = FinalReport(
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        profile=inputs.profile,
        overview=overview,
        data_summary=data_summary,
        indicator_table_md="",
        sections=sections,
        weekly_plan_md="",
        safety_changes=[],
        disclaimer=DISCLAIMER,
        stats={},
    )
    safe, changes = safety.review(draft)
    return safe.sections, changes


# --- chat ------------------------------------------------------------------
def _task_chat(session: "ChatSession", query: str, emit) -> str:
    emit("对话", "start", "仅检索当前资料版本的报告和对话。")
    try:
        return _chat_answer_llm(session, query)
    except llm.MockModeActive:
        return _chat_answer_mock(session, query)
    except Exception:  # noqa: BLE001 - 对话异常降级 mock 检索
        logging.warning("chat LLM 回答失败，降级检索拼装", exc_info=True)
        return _chat_answer_mock(session, query)
    finally:
        emit("对话", "done", "本轮追问完成")


def _chat_answer_llm(session: "ChatSession", query: str) -> str:
    report = session.last_report
    context = report.overview if report else "（暂无历史报告）"
    if report:
        context += "\n\n各专项小节要点：\n" + "\n".join(
            f"- {s.title}：{s.content_md[:80]}…" for s in report.sections
        )
    history = "\n".join(
        f"{m['role']}: {m['content'][:60]}" for m in session.messages[session.history_start:][-6:]
    )
    messages = [
        {
            "role": "system",
            "content": (
                "你是健康管理助手。基于用户已有的健康报告与对话历史，简洁回答其追问，"
                "口径与报告一致；不诊断、不开处方，涉及异常或红旗症状提醒就医。中文，150 字内。"
            ),
        },
        {"role": "user", "content": f"已有报告摘要：\n{context}\n\n近期对话：\n{history}\n\n用户追问：{query}"},
    ]
    return chat_wrapper(messages)


def chat_wrapper(messages) -> str:
    """薄封装 core.llm.chat，便于 chat 分支统一走 deepseek-chat。"""
    return llm.chat(messages, model="deepseek-chat").strip()


def _chat_answer_mock(session: "ChatSession", query: str) -> str:
    """mock 轻量回答：一句上下文承接 + 从已有报告小节按关键词检索相关句拼装。"""
    lead = _context_lead(query)
    report = session.last_report
    if report is None:
        return (
            f"{lead}目前还没有生成过完整报告。你可以点击「全面报告」，或先补充基础信息与近期困扰，"
            "我就能给出针对性建议。"
        )
    hits = _retrieve(report, query)
    if hits:
        body = "\n".join(f"- {h}" for h in hits[:5])
        return (
            f"{lead}结合你上一份报告里的相关内容：\n{body}\n\n"
            "如果想要更完整的方案，可以让我针对这个维度重新生成专项建议。"
        )
    return (
        f"{lead}这个问题在已有报告里没有直接对应的段落。你可以说得更具体些，"
        "或让我针对某个维度（饮食/运动/睡眠/生活习惯/就医）单独分析。"
    )


def _context_lead(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return "关于你的问题——"
    short = q if len(q) <= 18 else q[:18] + "…"
    return f"关于你问的「{short}」——"


def _retrieve(report: FinalReport, query: str) -> list[str]:
    terms = _query_terms(query)
    lines: list[str] = []
    for sec in report.sections:
        for raw in sec.content_md.splitlines():
            ln = raw.strip().lstrip("-").strip()
            if not ln or ln.startswith("#") or ln.startswith(">") or ln.startswith("|"):
                continue
            if any(t in ln for t in terms):
                lines.append(ln)
    return list(dict.fromkeys(lines))


def _query_terms(query: str) -> list[str]:
    from core.router import _AGENT_KEYWORDS

    vocab: set[str] = set()
    for kws in _AGENT_KEYWORDS.values():
        vocab.update(kws)
    vocab.update(["奶茶", "外卖", "血压", "血脂", "尿酸", "血糖", "体重", "BMI", "深蹲", "步数", "心率", "咖啡", "糖", "夜宵"])
    terms = [w for w in vocab if w in query]
    return terms or [query.strip()]
