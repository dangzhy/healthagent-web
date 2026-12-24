"""Paired replay of synthetic input edits. No network, real records or persistent reports."""
from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import pipeline
from core.refresh import DraftCache
from core.schemas import DoctorNote, ExamData, SystemInputs, UserProfile, VideoAnalysis, WearableData
from utils import storage


def wearable(hours: float, steps: int) -> WearableData:
    return WearableData(7, hours, 1.3, steps, 68, "平稳", 98, 1)


def seeds() -> dict[str, SystemInputs]:
    profile = UserProfile("Demo", 25, "女", 165, 62, ["改善睡眠"], "偶尔运动", ["清淡"])
    return {
        "sparse": SystemInputs(profile, "最近经常熬夜。"),
        "activity": SystemInputs(
            replace(profile, goals=["提升体能"], exercise_level="规律运动"),
            "白天久坐，晚上有时很困。", wearable(6.2, 8900),
            video=VideoAnalysis("深蹲", ["模拟片段 A"]),
        ),
        "mixed": SystemInputs(
            replace(profile, goals=["减脂", "提升体能"], diet_preference=["外卖"]),
            "最近熬夜、压力较大，常吃外卖。", wearable(5.6, 3500),
            exam=ExamData(bmi=25.1, flags={"BMI": "偏高"}),
            doctor=DoctorNote(raw="旧记录 A"), video=VideoAnalysis("深蹲", ["模拟片段 B"]),
        ),
    }


def edits(x: SystemInputs) -> dict[str, tuple[str, dict]]:
    """Label a primary owner for the topic-only comparator, not the proposed policy."""
    w = x.wearable or wearable(6.5, 6100)
    return {
        "sleep": ("sleep", dict(wearable=replace(w, avg_sleep_hours=7.4))),
        "steps": ("exercise", dict(wearable=replace(w, avg_steps=4600 if w.avg_steps > 5000 else 8400))),
        "pulse": ("exercise", dict(wearable=replace(w, resting_heart_rate=73, rhr_trend="上升"))),
        "exam": ("diet", dict(exam=ExamData(bmi=26.4, flags={"BMI": "偏高"}))),
        "doctor": ("preconsult", dict(doctor=DoctorNote(raw="新记录 B"))),
        "video": ("exercise", dict(video=VideoAnalysis("平板支撑", ["模拟片段 C"]))),
        "preference": ("diet", dict(profile=replace(x.profile, diet_preference=["素食"]))),
        "goals": ("exercise", dict(profile=replace(x.profile, goals=["增肌"]))),
        "narrative": ("lifestyle", dict(statement_raw="最近久坐、睡不好，喜欢喝奶茶。")),
        "symptoms": ("preconsult", dict(statement_raw="最近头晕、乏力，工作压力大。")),
        "clear_text": ("lifestyle", dict(statement_raw="")),
        "combined": ("sleep", dict(statement_raw="最近白天很困，夜宵多。", wearable=wearable(5.2, 2600))),
    }


class Comparator(DraftCache):
    """Deliberately incomplete policies live only in this offline harness."""

    def __init__(self, policy: str):
        super().__init__()
        self.policy = policy
        self.owner = ""

    def lookup(self, name, context, mock, producer):
        if self.policy == "owner" and name == self.owner:
            return None, ["owner"]
        if name in self.entries:
            return deepcopy(self.entries[name].section), []
        return None, ["cold"]


def content(report):
    result = asdict(report)
    del result["created_at"], result["stats"]
    return result


def execute(inputs, cache):
    started = []

    def observe(agent, status, message):
        if status == "start" and agent in names:
            started.append(names[agent])

    names = {cls.name: key for key, cls in pipeline.SPECIALIST_REGISTRY.items()}
    if any(cls.__module__.endswith("_stub") for cls in pipeline.SPECIALIST_REGISTRY.values()):
        raise RuntimeError("This evaluation requires all five specialist implementations")
    report = pipeline.run_pipeline(inputs, observe, cache=cache)
    trace = report.stats["refresh"]
    if report.stats["llm_calls"] or any(t["action"] == "failed" for t in trace):
        raise RuntimeError("Online call or failed specialist; discard this run")
    if started != [t["agent"] for t in trace if t["action"] == "run"]:
        raise RuntimeError("Execution trace disagrees with observed calls")
    return report, started


def trajectory(seed, initial, sequence, design):
    caches = {"full": None, "reuse": Comparator("reuse"), "owner": Comparator("owner"), "projected": DraftCache()}
    for cache in caches.values():
        execute(initial, cache)  # Same cold start; exclude this from the update cost.
    current = initial
    for edit in sequence:
        owner, delta = edits(current)[edit]
        current = replace(current, **delta)
        reference = None
        for policy, cache in caches.items():
            if isinstance(cache, Comparator):
                cache.owner = owner
            report, calls = execute(current, cache)
            if policy == "full":
                reference = report
            expected = {s.agent_name: s for s in reference.sections}
            actual = {s.agent_name: s for s in report.sections}
            different = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
            yield dict(design=design, seed=seed, edit=edit, policy=policy, calls=calls,
                       match=content(report) == content(reference), different=different,
                       sections=len(expected), trace=report.stats["refresh"])


def evaluate():
    rows = []
    with (
        TemporaryDirectory() as tmp,
        patch.dict(os.environ, {"MOCK_MODE": "1", "DEEPSEEK_API_KEY": ""}),
        patch.object(pipeline, "_RUN_LOG", str(Path(tmp) / "trace.md")),
        patch.object(storage, "save_record", return_value={}),
    ):
        for label, seed in seeds().items():
            for edit in edits(seed):
                rows.extend(trajectory(label, seed, [edit], "isolated"))
            rows.extend(trajectory(label, seed, list(edits(seed)), "sequential"))
    return rows


def summarize(rows):
    lines = ["# Paired replay results", "",
             "Offline rules only. Cold starts excluded. Each row is compared with a fresh run on the same updated inputs.",
             "", "| Design | Policy | Matched reports | Different sections | Specialist runs | Fewer runs vs full |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for design in ("isolated", "sequential", "pooled"):
        subset = [r for r in rows if r["design"] == design or design == "pooled"]
        total = sum(len(r["calls"]) for r in subset if r["policy"] == "full")
        for policy in ("full", "reuse", "owner", "projected"):
            part = [r for r in subset if r["policy"] == policy]
            calls = sum(len(r["calls"]) for r in part)
            matched = sum(r["match"] for r in part)
            diff = sum(len(r["different"]) for r in part)
            n = sum(r["sections"] for r in part)
            lines.append(f"| {design} | {policy} | {matched}/{len(part)} | {diff}/{n} | {calls} | {1-calls/total:.1%} |")
    lines += ["", "## Audit by edit", "",
              "Each cell reports matching updates / specialist runs, pooled across the two designs and three seeds.",
              "", "| Edit | Full | Reuse | Owner | Projected |", "| --- | ---: | ---: | ---: | ---: |"]
    for edit in dict.fromkeys(r["edit"] for r in rows):
        cells = []
        for policy in ("full", "reuse", "owner", "projected"):
            part = [r for r in rows if r["edit"] == edit and r["policy"] == policy]
            cells.append(f"{sum(r['match'] for r in part)} / {sum(len(r['calls']) for r in part)}")
        lines.append("| " + " | ".join([edit, *cells]) + " |")
    lines += ["", "Regenerate: `python scripts/evaluate_refresh.py`. See [protocol](PROTOCOL.md) for definitions and limits."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="store_true", help="Write per-edit traces to outputs/refresh.json")
    args = parser.parse_args()
    results = evaluate()
    print(summarize(results), end="")
    if args.trace:
        target = ROOT / "outputs" / "refresh.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
