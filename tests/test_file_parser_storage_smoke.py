from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = WEB_ROOT / "data"
sys.path.insert(0, str(WEB_ROOT))

from core.schemas import FinalReport, UserProfile  # noqa: E402
from utils.file_parser import parse_exam_pdf, parse_video, parse_wearable_csv  # noqa: E402
from utils import storage  # noqa: E402


class FileParserSmokeTest(unittest.TestCase):
    def test_parse_wearable_csv_sample(self) -> None:
        data = parse_wearable_csv(DATA_DIR / "sample_wearable.csv")

        self.assertEqual(data.days, 7)
        self.assertEqual(data.avg_steps, 3500)
        self.assertEqual(data.resting_heart_rate, 76)
        self.assertEqual(data.rhr_trend, "上升")
        self.assertEqual(len(data.daily), 7)

    def test_parse_wearable_csv_accepts_chinese_aliases(self) -> None:
        csv = StringIO(
            "日期,静息心率,血氧,步数,睡眠时长,深睡时长,夜间醒来次数\n"
            "2026-07-01,70,98,3000,6.0,1.2,1\n"
            "2026-07-02,69,97,4000,7.0,1.4,2\n"
        )

        data = parse_wearable_csv(csv)

        self.assertEqual(data.days, 2)
        self.assertEqual(data.avg_steps, 3500)
        self.assertEqual(data.rhr_trend, "平稳")

    def test_parse_exam_pdf_failure_returns_empty_string(self) -> None:
        text = parse_exam_pdf(DATA_DIR / "sample_exam.json")

        self.assertEqual(text, "")

    def test_parse_video_sample_file_uses_simulation(self) -> None:
        result = parse_video(DATA_DIR / "sample_wearable.csv")

        self.assertTrue(result.simulated)
        self.assertTrue(result.findings)
        self.assertTrue(result.suggestions)


class StorageSmokeTest(unittest.TestCase):
    def test_save_record_and_load_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._redirect_storage(Path(tmp))
            report = self._sample_report()

            record = storage.save_record(report)
            history = storage.load_history()

            self.assertEqual(record["nickname"], "测试用户")
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["overview"], "睡眠和运动需要关注。")

    def test_load_history_rebuilds_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._redirect_storage(root)
            storage.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            storage.HISTORY_PATH.write_text("{bad json", encoding="utf-8")

            history = storage.load_history()

            self.assertEqual(history, [])
            self.assertEqual(json.loads(storage.HISTORY_PATH.read_text(encoding="utf-8")), [])

    def _redirect_storage(self, root: Path) -> None:
        storage.OUTPUTS_DIR = root
        storage.REPORTS_DIR = root / "reports"
        storage.HISTORY_PATH = root / "history.json"

    def _sample_report(self) -> FinalReport:
        profile = UserProfile(
            nickname="测试用户",
            age=21,
            gender="女",
            height_cm=165.0,
            weight_kg=58.0,
            goals=["改善睡眠"],
            exercise_level="偶尔运动",
            diet_preference=["清淡"],
        )
        return FinalReport(
            created_at="2026-07-09 12:00:00",
            profile=profile,
            overview="睡眠和运动需要关注。",
            data_summary="使用 data/ 示例数据完成烟测。",
            indicator_table_md="| 指标 | 值 |\n| --- | --- |\n| 睡眠 | 5.57 |",
            sections=[],
            weekly_plan_md="保持规律作息。",
            safety_changes=[],
            disclaimer="仅供健康管理参考。",
            stats={"agents_run": 1, "llm_calls": 0, "elapsed_sec": 0.1, "mock_mode": True},
        )


if __name__ == "__main__":
    unittest.main()
