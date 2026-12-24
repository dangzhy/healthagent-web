from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agents.data_parser_agent import DataParserAgent
from core.llm import is_mock_mode
from core.pipeline import run_pipeline
from core.schemas import DoctorNote, ExamData, SystemInputs, UserProfile, VideoAnalysis, WearableData
from utils.report_generator import render_markdown, report_filename
from utils.storage import load_history

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

AGENT_EMOJI = {
    "数据解析Agent": "🧩",
    "总控健康分析师Agent": "🧠",
    "饮食规划Agent": "🥗",
    "运动指导Agent": "🏃",
    "睡眠恢复Agent": "🌙",
    "生活习惯指导Agent": "☀️",
    "医疗预问诊Agent": "🩺",
    "安全审核Agent": "🛡️",
    "storage": "💾",
}

DEFAULT_STATEMENT = "最近一周经常熬夜，白天上课容易困。平时运动少，想改善睡眠和体能。"


def main() -> None:
    st.set_page_config(page_title="HealthAgent Web", page_icon="🩺", layout="wide")
    _init_state()
    _render_sidebar()

    tabs = st.tabs(["项目介绍", "数据输入", "分析过程", "报告与历史"])
    with tabs[0]:
        render_intro_tab()
    with tabs[1]:
        render_input_tab()
    with tabs[2]:
        render_analysis_tab()
    with tabs[3]:
        render_report_tab()


def _init_state() -> None:
    defaults = {
        "nickname": "访客",
        "age": 21,
        "gender": "男",
        "height_cm": 175.0,
        "weight_kg": 70.0,
        "goals": ["改善睡眠"],
        "exercise_level": "偶尔运动",
        "diet_preference": ["清淡"],
        "allergies_text": "",
        "medical_history": "",
        "medication": "",
        "statement_raw": DEFAULT_STATEMENT,
        "doctor_text": "",
        "sample_loaded": False,
        "wearable_data": None,
        "exam_data": None,
        "video_analysis": None,
        "current_report": None,
        "current_report_md": "",
        "workflow_events": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _render_sidebar() -> None:
    st.sidebar.title("HealthAgent Web")
    mode = "Mock 模式" if is_mock_mode() else "LLM 模式"
    st.sidebar.caption(f"当前运行：{mode}")
    if is_mock_mode():
        st.sidebar.info("未检测到 DEEPSEEK_API_KEY 或已设置 MOCK_MODE=1，可完整离线演示。")
    else:
        st.sidebar.success("已检测到 API Key，将优先使用 DeepSeek。")


def render_intro_tab() -> None:
    st.title("HealthAgent Web")
    st.subheader("基于多模态数据融合的个人健康管理多智能体系统")
    st.write(
        "系统融合用户自述、手环数据、体检指标、医生文本和动作视频，由数据解析、总控调度、"
        "饮食、运动、睡眠、生活习惯、医疗预问诊和安全审核等 Agent 协作生成健康管理建议。"
        "后续计划接入基于默沙东诊疗手册（MSD Manual）知识的专家智能体，"
        "为医疗预问诊与风险识别模块提供权威医学知识基座，提升健康建议的专业边界。"
    )
    st.warning(
        "免责声明：本系统仅用于个人健康管理和生活方式参考，不能替代专业医生的诊断、治疗或用药建议。"
        "如出现持续胸痛、呼吸困难、晕厥、严重不适或指标明显异常，请及时就医。"
    )

    st.graphviz_chart(
        """
        digraph {
          rankdir=LR;
          node [shape=box, style="rounded,filled", fillcolor="#F7FAFC", color="#CBD5E1"];
          input [label="多模态输入\\n表单 / CSV / PDF / 医生文本 / 视频"];
          parser [label="数据解析 Agent"];
          coordinator [label="总控健康分析师 Agent"];
          specialists [label="专项 Agent\\n饮食 / 运动 / 睡眠 / 生活习惯 / 预问诊"];
          safety [label="安全审核 Agent"];
          report [label="报告与历史"];
          input -> parser -> coordinator -> specialists -> safety -> report;
          coordinator -> safety [label="汇总草稿"];
        }
        """
    )


def render_input_tab() -> None:
    st.header("数据输入")
    left, right = st.columns([0.55, 0.45], gap="large")

    with left:
        st.subheader("基本信息")
        c1, c2, c3 = st.columns(3)
        c1.text_input("昵称", key="nickname")
        c2.number_input("年龄", min_value=1, max_value=120, step=1, key="age")
        c3.selectbox("性别", ["男", "女", "其他"], key="gender")

        c4, c5 = st.columns(2)
        c4.number_input("身高（cm）", min_value=80.0, max_value=230.0, step=0.5, key="height_cm")
        c5.number_input("体重（kg）", min_value=20.0, max_value=250.0, step=0.5, key="weight_kg")

        st.multiselect(
            "健康目标",
            ["减脂", "增肌", "改善睡眠", "提升体能", "控制血脂", "控制血糖", "控制血压"],
            key="goals",
        )
        st.selectbox("运动基础", ["几乎不运动", "偶尔运动", "规律运动"], key="exercise_level")
        st.multiselect(
            "饮食偏好",
            ["清淡", "重口", "素食", "奶茶", "外卖较多", "夜宵", "油炸", "烧烤"],
            key="diet_preference",
        )
        st.text_input("忌口或过敏（逗号分隔）", key="allergies_text")
        st.text_area("既往病史（可选）", height=80, key="medical_history")
        st.text_area("当前用药（可选，仅记录）", height=80, key="medication")

    with right:
        st.subheader("主观自述与文件")
        st.text_area("近期状态自述", height=150, key="statement_raw")
        st.text_area("医生诊断或医嘱文本", height=110, key="doctor_text")

        wearable_file = st.file_uploader("上传手环 CSV", type=["csv"], key="wearable_file")
        exam_file = st.file_uploader("上传体检 PDF / JSON / TXT", type=["pdf", "json", "txt"], key="exam_file")
        video_file = st.file_uploader("上传动作视频", type=["mp4", "mov", "avi", "mkv"], key="video_file")

        c1, c2 = st.columns(2)
        c1.button("载入示例数据", on_click=load_sample_data, use_container_width=True)
        if c2.button("解析上传文件", use_container_width=True):
            parse_uploaded_files(wearable_file, exam_file, video_file)

        _show_input_status()


def render_analysis_tab() -> None:
    st.header("分析过程")
    st.write("点击后将调用 `run_pipeline(inputs, ui_callback=...)`，并实时渲染各 Agent 的状态。")

    c1, c2 = st.columns([0.25, 0.75])
    start = c1.button("开始分析", type="primary", use_container_width=True)
    c2.caption("建议先在“数据输入”页载入示例数据；无 API Key 时会自动走 mock 模式。")

    workflow_container = st.container()
    if st.session_state.workflow_events and not start:
        render_event_log(st.session_state.workflow_events)

    if start:
        inputs = build_system_inputs()
        st.session_state.workflow_events = []
        status_boxes: dict[str, Any] = {}

        def ui_callback(agent_name: str, status: str, message: str) -> None:
            emoji = AGENT_EMOJI.get(agent_name, "🤖")
            summary = _compact_message(message)
            label = f"{emoji} {agent_name}"
            event = {"agent": agent_name, "status": status, "message": summary}
            st.session_state.workflow_events.append(event)

            if status == "start":
                status_boxes[agent_name] = workflow_container.status(label, expanded=True)
                status_boxes[agent_name].write(summary or "开始执行")
            elif status == "done":
                box = status_boxes.get(agent_name) or workflow_container.status(label, expanded=True)
                box.write(summary or "已完成")
                box.update(label=f"{label} - 已完成", state="complete", expanded=False)
                status_boxes[agent_name] = box
            else:
                box = status_boxes.get(agent_name) or workflow_container.status(label, expanded=True)
                box.write(summary or "更新状态")
                status_boxes[agent_name] = box

        try:
            with st.spinner("多 Agent 正在协作分析..."):
                report = run_pipeline(inputs, ui_callback=ui_callback)
            st.session_state.current_report = report
            st.session_state.current_report_md = render_markdown(report)
            st.success("分析完成，已生成报告并保存历史记录。")
            st.markdown(st.session_state.current_report_md)
        except Exception as exc:  # noqa: BLE001 - UI 需要给出演示可读错误
            st.error(f"分析失败：{exc}")
            record_integration_issue(f"Streamlit 分析入口调用 run_pipeline 失败：{exc}")


def render_report_tab() -> None:
    st.header("报告与历史")
    report = st.session_state.current_report
    report_md = st.session_state.current_report_md

    if report and report_md:
        st.subheader("本次报告")
        st.markdown(report_md)
        st.download_button(
            "下载 Markdown 报告",
            data=report_md.encode("utf-8"),
            file_name=report_filename(report),
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.info("还没有本次报告。请先在“分析过程”页点击开始分析。")

    st.divider()
    st.subheader("历史记录")
    history = load_history()
    if not history:
        st.caption("暂无历史记录。")
        return

    for idx, item in enumerate(history):
        created_at = item.get("created_at", "未知时间")
        nickname = item.get("nickname", "未知用户")
        goals = "、".join(item.get("goals", []) or [])
        title = f"{created_at} | {nickname} | {goals or '未填写目标'}"
        with st.expander(title, expanded=idx == 0):
            st.caption(f"Mock 模式：{'是' if item.get('stats', {}).get('mock_mode') else '否'}")
            st.markdown(item.get("markdown") or item.get("overview") or "无报告内容")


def load_sample_data() -> None:
    profile_data = json.loads((DATA_DIR / "sample_user_profile.json").read_text(encoding="utf-8"))
    exam_data = json.loads((DATA_DIR / "sample_exam.json").read_text(encoding="utf-8"))

    for key in [
        "nickname",
        "age",
        "gender",
        "height_cm",
        "weight_kg",
        "goals",
        "exercise_level",
        "diet_preference",
        "medical_history",
        "medication",
        "statement_raw",
    ]:
        if key in profile_data:
            st.session_state[key] = profile_data[key]

    st.session_state.allergies_text = "、".join(profile_data.get("allergies", []))
    st.session_state.doctor_text = "建议规律作息，控制体重和血脂，3个月后复查血脂、血压。"
    st.session_state.wearable_data = parse_wearable_csv(DATA_DIR / "sample_wearable.csv")
    st.session_state.exam_data = ExamData(**exam_data)
    st.session_state.video_analysis = simulated_video_analysis("示例深蹲视频")
    st.session_state.sample_loaded = True
    st.toast("已载入 data/ 示例数据。")


def parse_uploaded_files(wearable_file, exam_file, video_file) -> None:
    if wearable_file is not None:
        st.session_state.wearable_data = parse_wearable_csv(wearable_file)
        st.success("手环 CSV 已解析。")
    if exam_file is not None:
        st.session_state.exam_data = parse_exam_upload(exam_file)
        st.success("体检文件已解析。")
    if video_file is not None:
        st.session_state.video_analysis = simulated_video_analysis(video_file.name)
        st.success("动作视频已接收，将使用模拟姿态分析。")


def parse_wearable_csv(file_or_path) -> WearableData:
    df = pd.read_csv(file_or_path)
    daily = df.to_dict(orient="records")
    first_rhr = int(df["resting_heart_rate"].iloc[0]) if not df.empty else 0
    last_rhr = int(df["resting_heart_rate"].iloc[-1]) if not df.empty else first_rhr
    if last_rhr > first_rhr:
        trend = "上升"
    elif last_rhr < first_rhr:
        trend = "下降"
    else:
        trend = "平稳"
    return WearableData(
        days=int(len(df)),
        avg_sleep_hours=round(float(df["sleep_hours"].mean()), 2),
        avg_deep_sleep_hours=round(float(df["deep_sleep_hours"].mean()), 2),
        avg_steps=int(round(float(df["steps"].mean()))),
        resting_heart_rate=last_rhr,
        rhr_trend=trend,
        avg_blood_oxygen=round(float(df["blood_oxygen"].mean()), 2),
        wakeups_per_night=round(float(df["wakeups"].mean()), 2),
        daily=daily,
    )


def parse_exam_upload(uploaded_file) -> ExamData:
    suffix = Path(uploaded_file.name).suffix.lower()
    parser = DataParserAgent()
    if suffix == ".json":
        data = json.loads(uploaded_file.getvalue().decode("utf-8"))
        return ExamData(**data)
    if suffix == ".txt":
        text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        return parser.parse_exam_text(text)
    if suffix == ".pdf":
        text = extract_pdf_text(uploaded_file.getvalue())
        return parser.parse_exam_text(text)
    return ExamData()


def extract_pdf_text(content: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        record_integration_issue("pdfplumber 未安装，体检 PDF 无法解析；请改用 JSON/TXT 或安装可选依赖。")
        return ""
    try:
        with pdfplumber.open(BytesIO(content)) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as exc:  # noqa: BLE001
        record_integration_issue(f"体检 PDF 解析失败：{exc}")
        return ""


def simulated_video_analysis(name: str) -> VideoAnalysis:
    return VideoAnalysis(
        action_type="深蹲" if "深蹲" in name or "squat" in name.lower() else "动作视频",
        findings=["膝盖略有内扣", "躯干前倾较明显", "下蹲阶段稳定性一般"],
        stability="一般",
        suggestions=["降低负重", "加强髋部稳定训练", "先用慢速徒手动作练习"],
        simulated=True,
    )


def build_system_inputs() -> SystemInputs:
    allergies = [
        item.strip()
        for item in st.session_state.allergies_text.replace("，", ",").replace("、", ",").split(",")
        if item.strip()
    ]
    profile = UserProfile(
        nickname=st.session_state.nickname,
        age=int(st.session_state.age),
        gender=st.session_state.gender,
        height_cm=float(st.session_state.height_cm),
        weight_kg=float(st.session_state.weight_kg),
        goals=list(st.session_state.goals),
        exercise_level=st.session_state.exercise_level,
        diet_preference=list(st.session_state.diet_preference),
        allergies=allergies,
        medical_history=st.session_state.medical_history,
        medication=st.session_state.medication,
    )
    doctor = None
    if st.session_state.doctor_text.strip():
        doctor = DataParserAgent().parse_doctor_text(st.session_state.doctor_text.strip())
    return SystemInputs(
        profile=profile,
        statement_raw=st.session_state.statement_raw,
        wearable=st.session_state.wearable_data,
        exam=st.session_state.exam_data,
        doctor=doctor,
        video=st.session_state.video_analysis,
    )


def _show_input_status() -> None:
    items = [
        ("手环数据", st.session_state.wearable_data is not None),
        ("体检数据", st.session_state.exam_data is not None),
        ("医生文本", bool(st.session_state.doctor_text.strip())),
        ("动作视频", st.session_state.video_analysis is not None),
    ]
    st.caption("当前已准备：" + " / ".join(f"{name}{'✓' if ok else '·'}" for name, ok in items))


def render_event_log(events: list[dict[str, str]]) -> None:
    for event in events:
        emoji = AGENT_EMOJI.get(event["agent"], "🤖")
        status = {"start": "开始", "done": "完成", "info": "信息"}.get(event["status"], event["status"])
        st.write(f"{emoji} **{event['agent']}** `{status}` {event.get('message', '')}")


def _compact_message(message: str, limit: int = 120) -> str:
    clean = str(message or "").replace("\n", " ").strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def record_integration_issue(message: str) -> None:
    path = ROOT / "outputs" / "INTEGRATION_ISSUES.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("# Integration Issues\n\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"- {message}\n")


if __name__ == "__main__":
    main()
