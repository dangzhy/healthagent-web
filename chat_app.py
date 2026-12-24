from __future__ import annotations

import json
import random
import re
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from agents.data_parser_agent import DataParserAgent
from core.llm import is_mock_mode
from core.pipeline import run_task
from core.router import RouteDecision, route
from core.schemas import DoctorNote, ExamData, UserProfile, VideoAnalysis, WearableData
from core.session import ChatSession, load_session, load_sessions, new_session, save_session
from utils.file_parser import parse_exam_pdf, parse_video, parse_wearable_csv
from utils.report_generator import render_markdown, report_filename
from ui_helpers import (
    AGENT_EMOJI,
    ROLE_COLOR,
    TASK_EMOJI,
    TASK_LABEL_BY_AGENT,
    TASK_OPTIONS,
    ChainNarrator,
    compact,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ISSUES_PATH = ROOT / "outputs" / "INTEGRATION_ISSUES.md"

WELCOME_MD = """# HealthAgent Chat

我是你的多智能体健康管理助手，可以基于基础信息、体检报告、手环数据、动作视频和医生文本，生成饮食、运动、睡眠、生活习惯、医疗预问诊与综合健康报告。

免责声明：本系统仅用于个人健康管理和生活方式参考，不能替代专业医生的诊断、治疗或用药建议。如出现持续胸痛、呼吸困难、晕厥、严重不适或指标明显异常，请及时就医。"""

FULL_TASK = "full"


def main() -> None:
    st.set_page_config(page_title="HealthAgent Chat", page_icon="🩺", layout="wide")
    _inject_layout_css()
    session = _get_current_session()
    _render_sidebar(session)

    st.title("HealthAgent Chat")
    st.caption("多模态健康数据 + 多智能体协作分析")

    _render_messages(session)
    st.markdown('<div class="chat-bottom-spacer"></div>', unsafe_allow_html=True)
    typed_query, selected_tasks = _render_fixed_input_bar(session)

    if typed_query is not None:
        _handle_query(session, typed_query.strip(), selected_tasks)


def _inject_layout_css() -> None:
    st.markdown(
        """
        <style>
        .chat-bottom-spacer { height: 168px; }
        div[data-testid="stVerticalBlock"].st-key-bottom_input_bar {
            position: sticky;
            bottom: 0;
            z-index: 999;
            padding: 0.75rem 0 0.65rem 0;
            background: color-mix(in srgb, var(--background-color) 94%, transparent);
            backdrop-filter: blur(10px);
            border-top: 1px solid rgba(128, 128, 128, 0.22);
        }
        .handoff-divider {
            text-align: center;
            color: #8a8f98;
            font-weight: 700;
            margin: 0.25rem 0 0.55rem;
        }
        .node-summary {
            font-weight: 650;
            line-height: 1.35;
            margin-bottom: 0.35rem;
        }
        .node-subtle {
            color: #6b7280;
            font-size: 0.88rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _get_current_session() -> ChatSession:
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = _fresh_session()
    session: ChatSession = st.session_state.chat_session
    _ensure_welcome(session)
    return session


def _fresh_session() -> ChatSession:
    session = new_session()
    _ensure_welcome(session)
    save_session(session)
    return session


def _ensure_welcome(session: ChatSession) -> None:
    if not session.messages:
        session.add_message("assistant", WELCOME_MD, meta={"kind": "welcome"})


def _render_sidebar(session: ChatSession) -> None:
    with st.sidebar:
        st.title("HealthAgent")
        mode = "Mock 模式" if is_mock_mode() else "LLM 模式"
        st.badge(mode, color="orange" if is_mock_mode() else "green")
        if is_mock_mode():
            st.caption("当前可离线完整演示。")
        else:
            st.caption("检测到 API Key，将优先调用 DeepSeek。")

        if st.button("新建会话", type="primary", use_container_width=True):
            st.session_state.chat_session = _fresh_session()
            st.rerun()

        if st.button("载入示例数据", use_container_width=True):
            _load_sample_data(session)
            st.rerun()

        _render_current_data_status(session)

        st.divider()
        st.subheader("历史会话")
        summaries = load_sessions()
        if not summaries:
            st.caption("暂无历史会话。")
        for item in summaries:
            label = _history_label(item)
            if st.button(label, key=f"session_{item['session_id']}", use_container_width=True):
                restored = load_session(item["session_id"])
                if restored is None:
                    st.warning("会话记录不存在或已损坏。")
                    continue
                _ensure_welcome(restored)
                st.session_state.chat_session = restored
                st.rerun()

        st.divider()
        st.caption("会话保存在本机，未做用户隔离。仅使用虚构或脱敏数据。")


def _history_label(item: dict[str, Any]) -> str:
    nickname = item.get("nickname") or "未命名用户"
    created_at = item.get("created_at") or ""
    messages = item.get("messages", 0)
    marker = " · 有报告" if item.get("has_report") else ""
    return f"{nickname}｜{created_at}｜{messages}条{marker}"


def _render_messages(session: ChatSession) -> None:
    for idx, msg in enumerate(session.messages):
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        meta = msg.get("meta") or {}
        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        elif role == "card":
            with st.chat_message("assistant", avatar="📎"):
                st.info(content)
        elif role == "thinking":
            with st.chat_message("assistant", avatar="🧠"):
                title = meta.get("title") or "🧠 本次分析调用链"
                with st.expander(title, expanded=False):
                    try:
                        _render_thinking_content(content, meta, idx)
                    except Exception:  # noqa: BLE001 - 单条思考链渲染失败不得拖垮整页（防白屏兜底）
                        stages = meta.get("stages") or []
                        if stages:
                            _render_handoff_graph_live(stages)
                        else:
                            st.markdown(content or "（思考链渲染失败，已降级）")
        else:
            with st.chat_message("assistant"):
                st.markdown(content)
                if meta.get("mode") == "full":
                    _render_download_button(content, meta, f"history_report_{idx}")


def _render_thinking_content(content: str, meta: dict[str, Any], message_idx: int) -> None:
    stages = meta.get("stages") or []
    if stages:
        st.markdown(f"**{meta.get('chain') or _chain_diagram(stages)}**")
        _render_handoff_graph(stages, message_idx)
    elif meta.get("records"):
        records = meta.get("records") or []
        st.markdown("\n".join(record.get("line", "") for record in records if record.get("line")))
    elif meta.get("events"):
        for event in meta.get("events") or []:
            st.write(_format_event(event.get("agent", ""), event.get("status", ""), event.get("message", "")))
    else:
        st.markdown(content or "暂无思考链记录。")


def _render_current_data_status(session: ChatSession) -> None:
    st.subheader("当前会话已有数据")
    inputs = session.inputs
    items = [
        ("基础信息", bool(inputs.profile and (inputs.profile.nickname or inputs.profile.age))),
        ("近期自述", bool(inputs.statement_raw.strip())),
        ("体检报告", inputs.exam is not None),
        ("手环数据", inputs.wearable is not None),
        ("动作视频", inputs.video is not None),
        ("医生文本", inputs.doctor is not None),
    ]
    for label, ok in items:
        st.caption(f"{'✅' if ok else '☐'} {label}")


def _render_fixed_input_bar(session: ChatSession) -> tuple[str | None, list[str]]:
    with st.container(key="bottom_input_bar"):
        selected_tasks = _render_task_pills()
        left, right = st.columns([0.08, 0.92], vertical_alignment="bottom")
        with left:
            _render_data_popover(session)
        with right:
            typed_query = st.chat_input("输入你的健康问题；也可以勾选上方任务 chip 后一起发送")
    return typed_query, selected_tasks


def _render_data_popover(session: ChatSession) -> None:
    with st.popover("添加健康数据", icon="➕", use_container_width=True):
        choice = st.radio(
            "数据类型",
            ["基础信息表单", "体检报告上传", "手环CSV", "动作视频", "医生文本"],
            horizontal=False,
            label_visibility="collapsed",
            key="data_popover_choice",
        )
        st.divider()
        if choice == "基础信息表单":
            _render_profile_form(session)
        elif choice == "体检报告上传":
            _render_exam_upload(session)
        elif choice == "手环CSV":
            _render_wearable_upload(session)
        elif choice == "动作视频":
            _render_video_upload(session)
        else:
            _render_doctor_form(session)


def _render_handoff_graph_live(stages: list[dict[str, Any]]) -> None:
    """st.status 内的安全渲染：只用 markdown/caption，无 popover/expander/嵌套列。"""
    status_icon = {"pending": "⏳", "running": "🔄", "done": "✅"}
    for idx, stage in enumerate(stages):
        st.markdown(f"**{stage.get('stage_name', '阶段')}**")
        for node in stage.get("nodes") or []:
            icon = status_icon.get(node.get("status", "pending"), "⏳")
            st.markdown(
                f"{icon} {node.get('emoji', '🤖')} **{node.get('agent', 'Agent')}** — {node.get('summary', '')}"
            )
            expert = node.get("expert")
            if expert:
                e_icon = "✅" if expert.get("status") == "done" else "🔄"
                st.caption(f"　└ 📚 专家智能体中转 {e_icon}：{expert.get('summary', '')}")
        if idx < len(stages) - 1:
            st.caption("⬇ handoff")


def _render_handoff_graph(stages: list[dict[str, Any]], message_idx: int) -> None:
    for idx, stage in enumerate(stages):
        st.markdown(f"**{stage.get('stage_name', '阶段')}**")
        nodes = list(stage.get("nodes") or [])
        if stage.get("layout") == "parallel" and len(nodes) > 1:
            cols = st.columns(len(nodes))
            for node_idx, (col, node) in enumerate(zip(cols, nodes)):
                with col:
                    _render_node_card(node, f"{message_idx}_{idx}_{node_idx}")
        else:
            for node_idx, node in enumerate(nodes):
                _render_node_card(node, f"{message_idx}_{idx}_{node_idx}")
        if idx < len(stages) - 1:
            st.markdown('<div class="handoff-divider">⬇ handoff</div>', unsafe_allow_html=True)


def _render_node_card(node: dict[str, Any], key_seed: str) -> None:
    role = node.get("role", "专项")
    color = ROLE_COLOR.get(role, "gray")
    status = node.get("status", "pending")
    status_text = {"pending": "⏳等待中", "running": "⏳分析中…", "done": "✅完成"}.get(status, status)
    with st.container(border=True):
        st.markdown(f'{node.get("emoji", "🤖")} **{node.get("agent", "Agent")}**')
        st.badge(role, color=color)
        st.caption(status_text)
        st.markdown(f'<div class="node-summary">{node.get("summary", "")}</div>', unsafe_allow_html=True)

        expert = node.get("expert")
        if expert:
            _render_expert_strip(expert, f"{key_seed}_expert")

        if st.toggle("🔍 详情", key=f"nd_{key_seed}"):
            _render_node_detail(node.get("detail") or {})


def _render_expert_strip(expert: dict[str, Any], key_seed: str) -> None:
    status = "✅完成" if expert.get("status") == "done" else "⏳分析中…"
    st.markdown(
        f"📚 **专家智能体中转** · {status}  \n"
        f"{expert.get('summary', '接收结构化数据 → 整合医学知识 → handoff 给下游')}"
    )
    if st.toggle("🔍 专家详情", key=f"nd_{key_seed}"):
        _render_node_detail(expert.get("detail") or {})


def _render_node_detail(detail: dict[str, str]) -> None:
    for key in ["输入", "分析", "调用", "传递", "输出"]:
        st.markdown(f"**{key}**：{detail.get(key, '暂无')}")


def _chain_diagram(stages: list[dict[str, Any]]) -> str:
    branch_icons = []
    for stage in stages:
        if str(stage.get("stage_name", "")).startswith("③"):
            branch_icons = [node.get("emoji", "🤖") for node in stage.get("nodes") or []]
    return f"🧩 → 🧠 → [{'∥'.join(branch_icons)}] → 🛡️"


def _render_profile_form(session: ChatSession) -> None:
    profile = session.inputs.profile
    goal_options = _merge_options(
        ["减脂", "增肌", "改善睡眠", "提升体能", "控制血脂", "控制血糖", "控制血压"],
        profile.goals,
    )
    diet_options = _merge_options(
        ["清淡", "重口", "素食", "奶茶", "外卖较多", "夜宵", "油炸", "烧烤"],
        profile.diet_preference,
    )
    with st.form("profile_form", clear_on_submit=False):
        c1, c2, c3 = st.columns(3)
        nickname = c1.text_input("昵称", value=profile.nickname or "访客")
        age = c2.number_input("年龄", min_value=1, max_value=120, value=max(int(profile.age or 21), 1), step=1)
        gender_options = _merge_options(["男", "女", "其他"], [profile.gender])
        gender = c3.selectbox("性别", gender_options, index=_option_index(gender_options, profile.gender))
        c4, c5 = st.columns(2)
        height_cm = c4.number_input("身高（cm）", min_value=80.0, max_value=230.0, value=float(profile.height_cm or 175.0), step=0.5)
        weight_kg = c5.number_input("体重（kg）", min_value=20.0, max_value=250.0, value=float(profile.weight_kg or 70.0), step=0.5)
        goals = st.multiselect("健康目标", goal_options, default=profile.goals)
        exercise_options = _merge_options(["几乎不运动", "偶尔运动", "规律运动"], [profile.exercise_level])
        exercise_level = st.selectbox("运动基础", exercise_options, index=_option_index(exercise_options, profile.exercise_level))
        diet_preference = st.multiselect("饮食偏好", diet_options, default=profile.diet_preference)
        allergies_text = st.text_input("忌口或过敏（逗号/顿号分隔）", value="、".join(profile.allergies))
        medical_history = st.text_area("既往病史（可选）", value=profile.medical_history, height=70)
        medication = st.text_area("当前用药（可选，仅记录）", value=profile.medication, height=70)
        statement_raw = st.text_area("近期状态自述", value=session.inputs.statement_raw, height=100)
        submitted = st.form_submit_button("保存基础数据", type="primary", use_container_width=True)

    if submitted:
        updated = UserProfile(
            nickname=nickname.strip() or "访客",
            age=int(age),
            gender=gender,
            height_cm=float(height_cm),
            weight_kg=float(weight_kg),
            goals=list(goals),
            exercise_level=exercise_level,
            diet_preference=list(diet_preference),
            allergies=_split_tags(allergies_text),
            medical_history=medical_history.strip(),
            medication=medication.strip(),
        )
        session.update_inputs(profile=updated, statement_raw=statement_raw.strip())
        _append_card(session, _profile_summary(updated))
        st.toast("基础数据已保存。")
        st.rerun()


def _render_exam_upload(session: ChatSession) -> None:
    with st.form("exam_upload_form", clear_on_submit=True):
        uploaded = st.file_uploader("上传体检 PDF / JSON / TXT", type=["pdf", "json", "txt"])
        submitted = st.form_submit_button("解析体检报告", type="primary", use_container_width=True)

    if not submitted:
        return
    if uploaded is None:
        st.warning("请先选择体检报告文件。")
        return
    try:
        with st.spinner("正在解析体检报告…"):
            exam = _parse_exam_upload(uploaded)
        if exam == ExamData():
            st.warning("未提取到体检指标，原数据未变。请检查文件内容或改用 JSON。")
            return
        session.update_inputs(exam=exam)
        _append_card(session, _exam_summary(exam))
        st.toast("体检报告已解析。")
        st.rerun()
    except Exception as exc:  # noqa: BLE001
        record_integration_issue(f"体检报告上传解析失败：{type(exc).__name__}: {exc}")
        st.error("体检报告解析失败，已记录到 INTEGRATION_ISSUES.md。")


def _render_wearable_upload(session: ChatSession) -> None:
    with st.form("wearable_upload_form", clear_on_submit=True):
        uploaded = st.file_uploader("上传手环 CSV", type=["csv"])
        submitted = st.form_submit_button("解析手环数据", type="primary", use_container_width=True)

    if not submitted:
        return
    if uploaded is None:
        st.warning("请先选择 CSV 文件。")
        return
    with st.spinner("正在读取手环数据…"):
        wearable = parse_wearable_csv(uploaded)
    if not wearable.days:
        st.warning("未读取到手环记录，原数据未变。请检查 CSV。")
        return
    session.update_inputs(wearable=wearable)
    _append_card(session, _wearable_summary(wearable))
    st.toast("手环数据已解析。")
    st.rerun()


def _render_video_upload(session: ChatSession) -> None:
    with st.form("video_upload_form", clear_on_submit=True):
        uploaded = st.file_uploader("上传动作视频", type=["mp4", "mov", "avi", "mkv", "webm"])
        submitted = st.form_submit_button("解析动作视频", type="primary", use_container_width=True)

    if not submitted:
        return
    if uploaded is None:
        st.warning("请先选择动作视频。")
        return
    with st.spinner("正在抽取视频关键帧…"):
        video = parse_video(uploaded)
    if video.simulated:
        st.warning("未能提取真实姿态，新视频未加入会话。可通过“载入示例数据”体验模拟分析。")
        return
    session.update_inputs(video=video)
    _append_card(session, _video_summary(video))
    st.toast("动作视频已解析。")
    st.rerun()


def _render_doctor_form(session: ChatSession) -> None:
    with st.form("doctor_form", clear_on_submit=False):
        raw = st.text_area("医生诊断 / 医嘱文本", value=session.inputs.doctor.raw if session.inputs.doctor else "", height=150)
        submitted = st.form_submit_button("保存医生文本", type="primary", use_container_width=True)

    if not submitted:
        return
    if not raw.strip():
        st.warning("请先输入医生诊断或医嘱文本。")
        return
    doctor = DataParserAgent().parse_doctor_text(raw.strip())
    session.update_inputs(doctor=doctor)
    _append_card(session, _doctor_summary(doctor))
    st.toast("医生文本已保存。")
    st.rerun()


def _render_task_pills() -> list[str]:
    key = _task_pills_key()
    task_ids = [agent for _, agent in TASK_OPTIONS if agent]
    selected = st.pills(
        "任务",
        task_ids,
        selection_mode="multi",
        key=key,
        format_func=_format_task_chip,
        on_change=_normalize_task_pills,
        args=(key,),
        help="可多选专项任务；全面报告与其他任务互斥。发送后会清空选择，已完成任务会显示 ✅。",
    )
    selected = list(selected or [])
    if FULL_TASK in selected and len(selected) > 1:
        selected = [FULL_TASK]
    return selected


def _task_pills_key() -> str:
    st.session_state.setdefault("task_pills_version", 0)
    return f"task_pills_{st.session_state.task_pills_version}"


def _normalize_task_pills(key: str) -> None:
    selected = list(st.session_state.get(key) or [])
    if FULL_TASK in selected and len(selected) > 1:
        st.session_state[key] = [FULL_TASK]


def _format_task_chip(task_id: str) -> str:
    done = st.session_state.get("task_done_at", {})
    label = TASK_LABEL_BY_AGENT.get(task_id, task_id)
    return f"{label} ✅" if task_id in done else label


def _handle_query(session: ChatSession, query: str, selected_tasks: list[str] | None = None) -> None:
    selected_tasks = list(selected_tasks or [])
    query = query or _default_query_from_selection(selected_tasks)
    if not query:
        st.warning("请输入问题，或勾选一个任务 chip 后发送。")
        return
    decision = _decision_from_selection(selected_tasks)
    display_query = _display_query(query, selected_tasks)
    session.add_message("user", display_query, meta={"raw_query": query, "selected_tasks": selected_tasks})
    with st.chat_message("user"):
        st.markdown(display_query)

    narrator = ChainNarrator(session, decision.agents if decision else [], current_query=query)
    success = False
    try:
        with st.status("多智能体分析中…", expanded=True) as status_box:
            chain_placeholder = st.empty()

            if decision is None:
                decision = route(query, session)
                narrator.decision_agents = decision.agents

            def render_live_chain(current: ChainNarrator) -> None:
                # 注意：此处位于 st.status（expander）内部，禁止渲染 popover/expander/
                # 多层嵌套 columns —— 否则触发 "Expanders may not be nested" 整页崩溃
                # （曾表现为多 chip 后白屏）。实时视图用纯文本行，交互卡片留给历史消息。
                with chain_placeholder.container():
                    stages = current.stages()
                    if stages:
                        st.markdown(f"**{current.chain_diagram(stages)}**")
                        _render_handoff_graph_live(stages)

            result = run_task(session, query, decision, ui_callback=narrator.callback(render_live_chain))
            render_live_chain(narrator)
            status_box.update(label=narrator.summary_title(), state="complete", expanded=False)

        _mark_tasks_done(result.mode, decision.agents, selected_tasks)
        chain_meta = narrator.payload()
        session.add_message("thinking", chain_meta.get("chain", ""), meta=chain_meta)
        answer_md = render_markdown(result.report) if result.report else result.content_md
        meta: dict[str, Any] = {"mode": result.mode}
        if result.report:
            meta["download_filename"] = report_filename(result.report)
        session.add_message("assistant", answer_md, meta=meta)
        save_session(session)

        with st.chat_message("assistant"):
            if is_mock_mode():
                st.write_stream(_stream_markdown(answer_md))
            else:
                st.markdown(answer_md)
            if result.report:
                _render_download_button(answer_md, meta, f"latest_{session.session_id}_{len(session.messages)}")
        _clear_task_pills()
        success = True
    except Exception as exc:  # noqa: BLE001
        # Streamlit 控制流异常（RerunException/StopException）必须放行，
        # 否则 rerun 被吞、页面状态错乱（曾表现为多任务后白屏）。
        if type(exc).__name__ in ("RerunException", "StopException"):
            raise
        message = f"本次分析没有成功完成：{exc}"
        record_integration_issue(f"chat_app.py 调用 route/run_task 失败：{type(exc).__name__}: {exc}")
        session.add_message("assistant", message, meta={"mode": "error"})
        save_session(session)
        with st.chat_message("assistant"):
            st.error(message)
    if success:
        st.rerun()  # 刷新 pills 选中态与历史渲染；必须在 try 之外，避免 RerunException 被误捕


def _render_download_button(markdown: str, meta: dict[str, Any], key: str) -> None:
    filename = meta.get("download_filename") or f"health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    st.download_button(
        "下载 Markdown 报告",
        data=markdown.encode("utf-8"),
        file_name=filename,
        mime="text/markdown",
        key=key,
        use_container_width=True,
    )


def _stream_markdown(markdown: str):
    chunks = _split_stream_chunks(markdown)
    for chunk in chunks:
        time.sleep(random.uniform(0.1, 0.3))
        yield chunk


def _split_stream_chunks(markdown: str) -> list[str]:
    text = markdown or ""
    if len(text) <= 120:
        return [text]
    pieces = re.split(r"(?<=[。！？.!?])(\s+)", text)
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        buf += piece
        if len(buf) >= 45 or piece.endswith(("\n", "\n\n")):
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks or [text]


def _parse_exam_upload(uploaded) -> ExamData:
    suffix = Path(uploaded.name).suffix.lower()
    parser = DataParserAgent()
    if suffix == ".json":
        data = json.loads(uploaded.getvalue().decode("utf-8"))
        return _dataclass_from_dict(ExamData, data)
    if suffix == ".txt":
        text = uploaded.getvalue().decode("utf-8", errors="ignore")
        return parser.parse_exam_text(text)
    if suffix == ".pdf":
        text = parse_exam_pdf(uploaded)
        return parser.parse_exam_text(text)
    return ExamData()


def _load_sample_data(session: ChatSession) -> None:
    profile_data = json.loads((DATA_DIR / "sample_user_profile.json").read_text(encoding="utf-8"))
    exam_data = json.loads((DATA_DIR / "sample_exam.json").read_text(encoding="utf-8"))
    profile = _dataclass_from_dict(UserProfile, profile_data)
    wearable = parse_wearable_csv(DATA_DIR / "sample_wearable.csv")
    exam = _dataclass_from_dict(ExamData, exam_data)
    doctor = DataParserAgent().parse_doctor_text("建议规律作息，控制体重和血脂，3个月后复查血脂、血压。")
    video = parse_video("sample_squat.mp4")
    session.update_inputs(
        profile=profile,
        statement_raw=profile_data.get("statement_raw", ""),
        wearable=wearable,
        exam=exam,
        doctor=doctor,
        video=video,
    )
    _append_card(session, "📎 已载入示例数据：基础信息、体检指标、近7天手环数据、医生文本与模拟动作视频。")


def _append_card(session: ChatSession, content: str) -> None:
    session.add_message("card", content)
    save_session(session)


def _profile_summary(profile: UserProfile) -> str:
    goals = "、".join(profile.goals) if profile.goals else "未填写目标"
    return (
        f"📎 已更新基础数据：{profile.nickname}，{profile.age}岁{profile.gender}，"
        f"{profile.height_cm:g}cm/{profile.weight_kg:g}kg，目标：{goals}。"
    )


def _wearable_summary(wearable: WearableData) -> str:
    return (
        f"📎 已添加手环数据：近{wearable.days}天均睡{wearable.avg_sleep_hours:g}h，"
        f"日均{wearable.avg_steps}步，静息心率{wearable.resting_heart_rate}次/分（{wearable.rhr_trend}）。"
    )


def _exam_summary(exam: ExamData) -> str:
    flags = "、".join(f"{k}{v}" for k, v in exam.flags.items()) if exam.flags else "暂无明显异常标记"
    bmi = f"BMI {exam.bmi:g}" if exam.bmi is not None else "BMI 未提供"
    bp = exam.blood_pressure or "血压未提供"
    return f"📎 已添加体检数据：{bmi}，血压 {bp}，关注项：{flags}。"


def _video_summary(video: VideoAnalysis) -> str:
    findings = "、".join(video.findings[:2]) if video.findings else "暂无明显发现"
    return f"📎 已添加动作视频：{video.action_type or '动作视频'}，稳定性{video.stability or '未评估'}，{findings}。"


def _doctor_summary(doctor: DoctorNote) -> str:
    diagnoses = "、".join(doctor.diagnoses[:3]) if doctor.diagnoses else "未抽取明确诊断"
    recheck = "、".join(doctor.recheck[:2]) if doctor.recheck else "暂无复查项"
    return f"📎 已添加医生文本：{diagnoses}；复查建议：{recheck}。"


def _decision_from_selection(selected_tasks: list[str]) -> RouteDecision | None:
    if not selected_tasks:
        return None
    if FULL_TASK in selected_tasks:
        return RouteDecision(mode="full", agents=[], reason="用户勾选：全面报告。")
    agents = [task for task in selected_tasks if task in TASK_LABEL_BY_AGENT and task != FULL_TASK]
    labels = "、".join(TASK_LABEL_BY_AGENT[a] for a in agents)
    return RouteDecision(mode="single", agents=agents, reason=f"用户勾选：{labels}。")


def _default_query_from_selection(selected_tasks: list[str]) -> str:
    if not selected_tasks:
        return ""
    if FULL_TASK in selected_tasks:
        return "请基于当前会话数据生成全面健康报告。"
    return f"请基于当前会话数据生成{'、'.join(TASK_LABEL_BY_AGENT[t] for t in selected_tasks)}建议。"


def _display_query(query: str, selected_tasks: list[str] | None = None) -> str:
    selected_tasks = list(selected_tasks or [])
    if selected_tasks:
        labels = [TASK_LABEL_BY_AGENT.get(task, task) for task in selected_tasks]
        return f"{query}\n\n任务：{'、'.join(labels)}"
    return query


def _mark_tasks_done(mode: str, agents: list[str], selected_tasks: list[str]) -> None:
    done = dict(st.session_state.get("task_done_at", {}))
    now = datetime.now().strftime("%H:%M:%S")
    if mode == "full" or FULL_TASK in selected_tasks:
        done[FULL_TASK] = now
    for agent in agents:
        done[agent] = now
    st.session_state.task_done_at = done


def _clear_task_pills() -> None:
    st.session_state.task_pills_version = st.session_state.get("task_pills_version", 0) + 1


def _format_event(agent: str, status: str, message: str) -> str:
    if status == "think":
        return f"💭 **{agent}**：{compact(message) or '思考中'}"
    emoji = AGENT_EMOJI.get(agent, "🤖")
    status_text = {"start": "开始", "done": "完成", "info": "信息"}.get(status, status or "更新")
    suffix = f"：{compact(message)}" if message else ""
    return f"{emoji} **{agent}** `{status_text}`{suffix}"


def _split_tags(text: str) -> list[str]:
    normalized = text.replace("，", ",").replace("、", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _merge_options(base: list[str], selected: list[str] | tuple[str, ...]) -> list[str]:
    options = list(base)
    for item in selected:
        if item and item not in options:
            options.append(item)
    return options


def _option_index(options: list[str], value: str) -> int:
    try:
        return options.index(value)
    except ValueError:
        return 0


def _dataclass_from_dict(cls, data: dict[str, Any]):
    valid = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in valid})


def record_integration_issue(message: str) -> None:
    ISSUES_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ISSUES_PATH.exists():
        ISSUES_PATH.write_text("# Integration Issues\n\n", encoding="utf-8")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with ISSUES_PATH.open("a", encoding="utf-8") as f:
        f.write(f"- [{timestamp}] {message}\n")


if __name__ == "__main__":
    main()
