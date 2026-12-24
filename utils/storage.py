"""JSON history storage for HealthAgent Web.

Storage failures should never interrupt the analysis pipeline. Corrupt history
files are rebuilt as an empty list and new records are appended on best effort.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from core.schemas import FinalReport

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
HISTORY_PATH = OUTPUTS_DIR / "history.json"


def save_record(report: FinalReport) -> dict[str, Any]:
    """Persist a report summary into ``outputs/history.json``.

    A Markdown copy is also written under ``outputs/reports`` when possible.
    Returns the record that was attempted, or a fallback record if saving fails.
    """
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        logging.warning("Failed to create output directories.", exc_info=True)

    markdown = _render_markdown_safe(report)
    report_path = _write_markdown_report(report, markdown)
    record = _build_record(report, markdown, report_path)

    try:
        history = load_history()
        history.insert(0, record)
        _write_history(history[:50])
    except Exception:  # noqa: BLE001
        logging.warning("Failed to save history record.", exc_info=True)
    return record


def load_history() -> list[dict[str, Any]]:
    """Load report history; rebuild missing or corrupt storage as ``[]``."""
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        if not HISTORY_PATH.exists():
            _write_history([])
            return []

        try:
            data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logging.warning("history.json is corrupt; rebuilding it.")
            _write_history([])
            return []

        if isinstance(data, list):
            return data

        logging.warning("history.json is not a list; rebuilding it.")
        _write_history([])
        return []
    except Exception:  # noqa: BLE001 - damaged storage must self-heal
        logging.warning("Failed to load history.json; rebuilding it.", exc_info=True)
        _write_history([])
        return []


def _write_history(history: list[dict[str, Any]]) -> None:
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        HISTORY_PATH.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        logging.warning("Failed to write history.json.", exc_info=True)


def _render_markdown_safe(report: FinalReport) -> str:
    try:
        from utils.report_generator import render_markdown

        return render_markdown(report)
    except Exception:  # noqa: BLE001
        logging.warning("Failed to render report markdown; using fallback.", exc_info=True)
        profile = getattr(report, "profile", None)
        nickname = getattr(profile, "nickname", "user")
        overview = getattr(report, "overview", "") or "No overview."
        created_at = getattr(report, "created_at", "") or datetime.now().isoformat()
        return f"# HealthAgent Report\n\n- User: {nickname}\n- Created: {created_at}\n\n{overview}\n"


def _write_markdown_report(report: FinalReport, markdown: str) -> str:
    try:
        from utils.report_generator import report_filename

        filename = report_filename(report)
    except Exception:  # noqa: BLE001
        profile = getattr(report, "profile", None)
        nickname = getattr(profile, "nickname", "user") or "user"
        created_at = getattr(report, "created_at", "") or datetime.now().isoformat()
        safe_created = created_at.replace(":", "-").replace(" ", "_")
        filename = f"health_report_{nickname}_{safe_created}.md"

    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / filename
        report_path.write_text(markdown, encoding="utf-8")
        return str(report_path)
    except Exception:  # noqa: BLE001
        logging.warning("Failed to write markdown report.", exc_info=True)
        return ""


def _build_record(report: FinalReport, markdown: str, report_path: str) -> dict[str, Any]:
    profile = getattr(report, "profile", None)
    try:
        raw = asdict(report)
    except Exception:  # noqa: BLE001
        raw = {}
    return {
        "created_at": getattr(report, "created_at", "") or datetime.now().isoformat(),
        "nickname": getattr(profile, "nickname", "user"),
        "goals": list(getattr(profile, "goals", []) or []),
        "overview": getattr(report, "overview", ""),
        "indicator_table_md": getattr(report, "indicator_table_md", ""),
        "stats": dict(getattr(report, "stats", {}) or {}),
        "report_path": report_path,
        "markdown": markdown,
        "raw": raw,
    }
