"""对话式交互端到端冒烟测试（MOCK_MODE=1）。

依次验证：
  1. [task:diet] 前缀直通 → single 单专项
  2. "给我全面报告" → full（复用 run_pipeline，出完整 FinalReport）
  3. 追问"那我还能喝奶茶吗" → chat（从已有报告检索 + 上下文承接）
  4. 专家咨询出现在思考链（status=think，"咨询专家智能体…"）
  5. 会话保存与恢复（sessions.json 往返 + 损坏自动重建）

运行：MOCK_MODE=1 python scripts/test_chat_flow.py
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["MOCK_MODE"] = "1"

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # healthagent-web/
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from core import pipeline, session as session_store
from core.pipeline import run_task
from utils import storage
from core.router import route
from core.schemas import ExamData, UserProfile, WearableData
from core.session import (
    load_session,
    load_sessions,
    new_session,
    save_session,
)


def _sample_session():
    s = new_session()
    profile = UserProfile(
        nickname="小林", age=21, gender="男", height_cm=175, weight_kg=80,
        goals=["减脂", "改善睡眠", "提升体能"], exercise_level="几乎不运动",
        diet_preference=["奶茶", "外卖较多"],
    )
    wearable = WearableData(
        days=7, avg_sleep_hours=5.6, avg_deep_sleep_hours=1.04, avg_steps=3500,
        resting_heart_rate=76, rhr_trend="上升", avg_blood_oxygen=97.1, wakeups_per_night=2.0,
    )
    exam = ExamData(
        bmi=26.1, blood_pressure="132/86", fasting_glucose=5.6, total_cholesterol=5.4,
        triglycerides=1.9, ldl=3.5, hdl=1.1, uric_acid=430, liver="正常", kidney="正常",
        flags={"BMI": "偏高", "血压": "建议关注", "甘油三酯": "偏高", "低密度脂蛋白胆固醇": "偏高", "尿酸": "偏高"},
    )
    s.update_inputs(
        profile=profile,
        statement_raw="最近一周经常熬夜，白天上课容易困，偶尔胸闷但不严重。平时运动少，喜欢喝奶茶和外卖，想减脂但怕运动太累。",
        wearable=wearable,
        exam=exam,
    )
    return s


def _run(session, query):
    events = []
    decision = route(query, session)
    session.add_message("user", query)
    result = run_task(session, query, decision, ui_callback=lambda a, s, m: events.append((s, a, m)))
    session.add_message("assistant", result.content_md, meta={"mode": result.mode})
    return decision, result, events


def _has_expert_think(thinking):
    return any(t["status"] == "think" and "咨询专家智能体" in t["message"] for t in thinking)


def main():
    # The recovery check deliberately corrupts JSON. Never use live session files.
    with TemporaryDirectory() as root:
        out = Path(root)
        with (
            patch.object(session_store, "SESSIONS_PATH", str(out / "sessions.json")),
            patch.object(pipeline, "_RUN_LOG", str(out / "run_log.md")),
            patch.multiple(storage, OUTPUTS_DIR=out, REPORTS_DIR=out / "reports", HISTORY_PATH=out / "history.json"),
        ):
            _check_flow()


def _check_flow():
    ok = 0
    session = _sample_session()

    # --- 1. [task:diet] 单专项 --------------------------------------------
    decision, result, events = _run(session, "[task:diet]")
    print("① [task:diet]")
    print("   route:", decision.mode, decision.agents, "| reason:", decision.reason[:50], "…")
    assert decision.mode == "single" and decision.agents == ["diet"], "前缀应直通 single diet"
    assert result.mode == "single"
    assert "饮食" in result.content_md, "应包含饮食小节"
    assert "（参考专家智能体·内置知识库）" in result.content_md, "single 输出应标注专家来源"
    assert _has_expert_think(result.thinking), "思考链应含专家咨询(think)"
    print("   专家咨询 think 事件：", [t["message"] for t in result.thinking if t["status"] == "think" and "专家" in t["message"]])
    ok += 1

    # --- 2. 给我全面报告 → full -------------------------------------------
    decision, result, events = _run(session, "给我全面报告")
    print("② 给我全面报告")
    print("   route:", decision.mode, "| reason:", decision.reason[:50], "…")
    assert decision.mode == "full", "应路由到 full"
    assert result.report is not None, "full 应产出 FinalReport"
    assert len(result.report.sections) == 5, f"应有 5 个专项小节，实际 {len(result.report.sections)}"
    assert session.last_report is not None, "full 后 session.last_report 应被设置"
    print("   report sections:", [s.title for s in result.report.sections])
    print("   stats:", result.report.stats)
    ok += 1

    # --- 3. 追问 那我还能喝奶茶吗 → chat -----------------------------------
    decision, result, events = _run(session, "那我还能喝奶茶吗")
    print("③ 那我还能喝奶茶吗")
    print("   route:", decision.mode, "| reason:", decision.reason[:50], "…")
    assert decision.mode == "chat", "已有报告的追问式短问应路由到 chat"
    assert result.mode == "chat"
    assert "关于你问的" in result.content_md, "chat 应有一句上下文承接"
    assert "奶茶" in result.content_md, "chat 应从已有报告检索到奶茶相关内容"
    print("   chat 回答：\n     " + result.content_md.replace("\n", "\n     ")[:300])
    ok += 1

    # --- 4. 专家咨询出现在思考链（已在①校验，这里汇总打印）----------------
    print("④ 专家咨询进思考链：已在①验证 ✓")
    ok += 1

    # --- 5. 会话保存与恢复 -------------------------------------------------
    save_session(session)
    restored = load_session(session.session_id)
    print("⑤ 会话保存与恢复")
    assert restored is not None, "应能按 id 恢复会话"
    assert restored.inputs.profile.nickname == "小林", "恢复的画像应一致"
    assert restored.inputs.exam is not None and restored.inputs.exam.bmi == 26.1, "恢复的体检数据应一致"
    assert restored.last_report is not None and len(restored.last_report.sections) == 5, "恢复的报告应完整"
    assert len(restored.messages) == len(session.messages), "对话历史应完整保留"
    summaries = load_sessions()
    assert any(x["session_id"] == session.session_id for x in summaries), "列表应含本会话"
    print("   恢复：", restored.summary())

    # 损坏自动重建
    with open(session_store.SESSIONS_PATH, "w", encoding="utf-8") as f:
        f.write("{ 这不是合法 JSON ][")
    rebuilt = load_sessions()
    assert rebuilt == [], "损坏文件应自动重建为空列表且不崩溃"
    print("   损坏文件自动重建 ✓")
    ok += 1

    print("=" * 60)
    print(f"全部 {ok}/5 项通过 ✅")


if __name__ == "__main__":
    main()
