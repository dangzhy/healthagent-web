from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core import pipeline, session
from core.router import route
from core.schemas import DoctorNote
from scripts.evaluate_refresh import evaluate, seeds, summarize
from ui_helpers import ChainNarrator
from utils import storage


class RefreshTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, {"MOCK_MODE": "1"}))
        self.enterContext(patch.object(pipeline, "_RUN_LOG", str(Path(tmp.name) / "log.md")))
        self.enterContext(patch.object(storage, "save_record", return_value={}))
        self.s = session.new_session()
        self.s.inputs = seeds()["mixed"]

    def ask(self, query="全面报告"):
        self.trace = ChainNarrator(self.s)
        return pipeline.run_task(self.s, query, route(query, self.s), self.trace.callback())

    def test_changed_fact_reaches_followup_after_reload(self):
        self.ask()
        self.s.add_message("assistant", "旧版睡眠数据 5.6 小时")
        self.s.update_inputs(wearable=replace(self.s.inputs.wearable, avg_sleep_hours=7.4))
        self.assertIsNone(self.s.last_report)
        self.s = session._session_from_dict(session._session_to_dict(self.s))
        self.assertFalse(self.s.drafts.entries)
        reply = self.ask("那平均睡眠呢？")
        self.assertEqual(reply.mode, "chat")
        self.assertIn("7.4 小时", reply.content_md)
        self.assertNotIn("5.6 小时", reply.content_md)
        with patch.object(pipeline, "chat_wrapper", return_value="ok") as chat:
            self.ask("那平均睡眠呢？")
            self.assertNotIn("旧版睡眠数据", str(chat.call_args))
            self.assertIn("7.4", str(chat.call_args))

    def test_local_update_reuses_four_and_reviews_all(self):
        self.ask()
        self.s.update_inputs(doctor=DoctorNote(raw="记录 C"))
        result = self.ask()
        self.assertEqual([r["agent"] for r in result.report.stats["refresh"] if r["action"] == "run"],
                         ["preconsult"])
        self.assertIn("记录 C", result.report.sections[-1].content_md)
        self.assertTrue(any(e["agent"] == "安全审核Agent" and e["status"] == "done" for e in result.thinking))
        view = self.trace.payload()
        self.assertEqual((view["specialist_reuse"], view["specialist_runs"]), (4, 1))
        self.assertFalse(any(n.get("expert") for stage in view["stages"] for n in stage["nodes"]))

    def test_noop_reuses_drafts_not_reviewed_answers(self):
        initial = self.ask().report
        initial.sections[0].content_md = "not a raw draft"
        self.s.update_inputs(profile=replace(self.s.inputs.profile))
        self.assertIs(self.s.last_report, initial)
        refreshed = self.ask().report
        self.assertTrue(all(r["action"] == "reuse" for r in refreshed.stats["refresh"]))
        self.assertNotEqual(refreshed.sections[0].content_md, "not a raw draft")
        self.assertEqual(refreshed.stats["agents_run"], 3)

    def test_failed_specialist_cannot_restore_old_result(self):
        self.ask()
        self.s.update_inputs(wearable=replace(self.s.inputs.wearable, avg_sleep_hours=7.4))
        with self.assertLogs(level="WARNING"), patch.object(pipeline.SleepAgent, "run", side_effect=RuntimeError):
            report = self.ask().report
        self.assertNotIn("sleep", self.s.drafts.entries)
        self.assertNotIn(pipeline.SleepAgent.name, [s.agent_name for s in report.sections])
        self.assertIn("sleep", [r["agent"] for r in self.ask().report.stats["refresh"] if r["action"] == "run"])

    def test_single_task_does_not_overwrite_full_drafts(self):
        original = self.ask().report.sections[0].content_md
        self.ask("[task:diet]")
        self.assertNotEqual(self.s.last_report.sections[0].content_md, original)
        self.assertEqual(self.ask().report.sections[0].content_md, original)

    def test_replan_drops_inactive_specialists_and_rejects_mode_changes(self):
        self.ask()
        self.s.update_inputs(statement_raw="")
        self.assertNotIn(pipeline.LifestyleAgent.name, [s.agent_name for s in self.ask().report.sections])
        self.assertNotIn("lifestyle", self.s.drafts.entries)
        self.s.drafts.entries["diet"].mock = False
        self.assertEqual([r["agent"] for r in self.ask().report.stats["refresh"] if r["action"] == "run"], ["diet"])

    def test_legacy_transcript_is_readable_but_not_current_context(self):
        self.ask()
        d = session._session_to_dict(self.s)
        del d["history_start"], d["refresh_pending"]
        restored = session._session_from_dict(d)
        self.assertTrue(restored.refresh_pending)
        self.assertIsNone(restored.last_report)


class ReplayTest(unittest.TestCase):
    def test_reproducible_results(self):
        rows = evaluate()
        selected = [r for r in rows if r["policy"] == "projected"]
        self.assertEqual(len(selected), 72)
        self.assertTrue(all(r["match"] for r in selected))
        saved = Path(__file__).resolve().parents[1] / "research" / "RESULTS.md"
        self.assertEqual(summarize(rows).strip(), saved.read_text(encoding="utf-8").strip())
