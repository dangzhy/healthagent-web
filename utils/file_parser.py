"""File parsing helpers for HealthAgent Web.

The Streamlit UI may pass filesystem paths, uploaded-file objects, or bytes.
Every public function in this module catches its own failures and returns a
safe fallback so a bad upload cannot interrupt the analysis pipeline.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from core.schemas import VideoAnalysis, WearableData


_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "day", "record_date", "日期", "时间", "记录日期"),
    "resting_heart_rate": (
        "resting_heart_rate",
        "resting heart rate",
        "resting_hr",
        "rhr",
        "静息心率",
        "安静心率",
        "静态心率",
    ),
    "blood_oxygen": (
        "blood_oxygen",
        "blood oxygen",
        "spo2",
        "oxygen",
        "血氧",
        "血氧饱和度",
    ),
    "steps": ("steps", "step_count", "step count", "步数", "行走步数", "运动步数"),
    "sleep_hours": (
        "sleep_hours",
        "sleep duration",
        "sleep",
        "total_sleep",
        "睡眠时长",
        "睡眠小时",
        "总睡眠",
    ),
    "deep_sleep_hours": (
        "deep_sleep_hours",
        "deep sleep",
        "deep_sleep",
        "深睡",
        "深睡眠",
        "深睡眠时长",
        "深睡时长",
    ),
    "wakeups": (
        "wakeups",
        "wakeups_per_night",
        "awake_count",
        "night_wakeups",
        "夜间醒来次数",
        "醒来次数",
        "夜醒次数",
    ),
}

_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_wearable_csv(file) -> WearableData:
    """Parse wearable CSV data into aggregate ``WearableData``.

    Column names are matched against common English and Chinese variants.
    Missing columns are treated as zero-valued metrics instead of errors.
    """
    try:
        df = pd.read_csv(file)
        if df.empty:
            return _empty_wearable()

        df = df.copy()
        df.columns = [str(col).strip() for col in df.columns]
        columns = _resolve_columns(df.columns)

        date_col = columns.get("date")
        if date_col:
            sorted_df = df.assign(
                __parsed_date=pd.to_datetime(df[date_col], errors="coerce")
            ).sort_values("__parsed_date", na_position="last")
            df = sorted_df.drop(columns=["__parsed_date"])

        rhr_values = _numeric_series(df, columns.get("resting_heart_rate"))
        rhr_trend = _trend_from_series(rhr_values)
        resting_heart_rate = (
            int(round(float(rhr_values.dropna().iloc[-1])))
            if not rhr_values.dropna().empty
            else 0
        )

        return WearableData(
            days=int(len(df)),
            avg_sleep_hours=_rounded_mean(df, columns.get("sleep_hours")),
            avg_deep_sleep_hours=_rounded_mean(df, columns.get("deep_sleep_hours")),
            avg_steps=int(round(_mean(df, columns.get("steps")))),
            resting_heart_rate=resting_heart_rate,
            rhr_trend=rhr_trend,
            avg_blood_oxygen=_rounded_mean(df, columns.get("blood_oxygen")),
            wakeups_per_night=_rounded_mean(df, columns.get("wakeups")),
            daily=_safe_records(df),
        )
    except pd.errors.EmptyDataError:
        logging.info("Wearable CSV is empty; using empty data.")
        return _empty_wearable()
    except Exception:  # noqa: BLE001 - uploads must never break the app
        logging.warning("Failed to parse wearable CSV; using empty data.", exc_info=True)
        return _empty_wearable()


def parse_exam_pdf(file) -> str:
    """Extract text from a PDF with pdfplumber; return ``""`` on failure."""
    try:
        import pdfplumber
    except Exception:  # noqa: BLE001 - optional dependency
        logging.warning("pdfplumber is unavailable; PDF text extraction skipped.")
        return ""

    try:
        source: Any
        if isinstance(file, (str, os.PathLike, Path)):
            source = str(file)
        else:
            source = BytesIO(_read_bytes(file))

        with pdfplumber.open(source) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    except Exception as exc:  # noqa: BLE001 - bad PDFs should degrade quietly
        if exc.__class__.__name__ in {"PdfminerException", "PDFSyntaxError"}:
            logging.info("Invalid exam PDF; returning empty text: %s", exc)
        else:
            logging.warning("Failed to extract exam PDF text.", exc_info=True)
        return ""


def parse_video(file) -> VideoAnalysis:
    """Analyze an exercise video or posture image.

    The default path is deterministic simulated feedback based on the file
    name. If both MediaPipe and OpenCV are installed and the input looks like a
    supported media file, a lightweight pose-angle pass is attempted first.
    """
    name = _file_name(file)
    simulated = _simulated_video_analysis(name)
    suffix = Path(name).suffix.lower()
    if suffix not in (_VIDEO_SUFFIXES | _IMAGE_SUFFIXES):
        return simulated

    try:
        import cv2
        import mediapipe as mp
    except Exception:  # noqa: BLE001 - optional dependencies
        return simulated

    temp_path: str | None = None
    try:
        media_path = file if isinstance(file, (str, os.PathLike, Path)) else None
        if media_path is None:
            content = _read_bytes(file)
            if not content:
                return simulated
            fd, temp_path = tempfile.mkstemp(suffix=suffix or ".mp4")
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            media_path = temp_path

        if suffix in _IMAGE_SUFFIXES:
            frames = [cv2.imread(str(media_path))]
        else:
            frames = _sample_video_frames(cv2, str(media_path))
        frames = [frame for frame in frames if frame is not None]
        if not frames:
            return simulated

        mp_pose = mp.solutions.pose
        knee_angles: list[float] = []
        hip_angles: list[float] = []
        detected_frames = 0
        with mp_pose.Pose(static_image_mode=suffix in _IMAGE_SUFFIXES) as pose:
            for frame in frames:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                if not result.pose_landmarks:
                    continue
                detected_frames += 1
                landmarks = result.pose_landmarks.landmark
                left_knee = _angle(landmarks, 23, 25, 27)
                right_knee = _angle(landmarks, 24, 26, 28)
                left_hip = _angle(landmarks, 11, 23, 25)
                right_hip = _angle(landmarks, 12, 24, 26)
                knee_angles.extend(a for a in (left_knee, right_knee) if a is not None)
                hip_angles.extend(a for a in (left_hip, right_hip) if a is not None)

        if not detected_frames:
            return simulated

        return _real_pose_summary(
            simulated.action_type,
            detected_frames,
            knee_angles,
            hip_angles,
        )
    except Exception:  # noqa: BLE001 - always fall back to demo-safe feedback
        logging.warning("MediaPipe video analysis failed; using simulation.", exc_info=True)
        return simulated
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _empty_wearable() -> WearableData:
    return WearableData(
        days=0,
        avg_sleep_hours=0.0,
        avg_deep_sleep_hours=0.0,
        avg_steps=0,
        resting_heart_rate=0,
        rhr_trend="平稳",
        avg_blood_oxygen=0.0,
        wakeups_per_night=0.0,
        daily=[],
    )


def _resolve_columns(columns) -> dict[str, str]:
    normalized = {_normalize_name(col): col for col in columns}
    resolved: dict[str, str] = {}
    for target, aliases in _COLUMN_ALIASES.items():
        alias_keys = [_normalize_name(alias) for alias in aliases]
        for alias in alias_keys:
            if alias in normalized:
                resolved[target] = normalized[alias]
                break
        if target in resolved:
            continue
        for norm_col, raw_col in normalized.items():
            if any(alias and (alias in norm_col or norm_col in alias) for alias in alias_keys):
                resolved[target] = raw_col
                break
    return resolved


def _normalize_name(value: Any) -> str:
    return re.sub(r"[\s_\-:/\\()\[\]{}（）【】]+", "", str(value).strip().lower())


def _numeric_series(df: pd.DataFrame, column: str | None) -> pd.Series:
    if not column or column not in df:
        return pd.Series(dtype="float64")
    raw = df[column]
    if pd.api.types.is_numeric_dtype(raw):
        return pd.to_numeric(raw, errors="coerce")
    extracted = (
        raw.astype(str)
        .str.replace(",", "", regex=False)
        .str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    )
    return pd.to_numeric(extracted, errors="coerce")


def _mean(df: pd.DataFrame, column: str | None) -> float:
    values = _numeric_series(df, column).dropna()
    return float(values.mean()) if not values.empty else 0.0


def _rounded_mean(df: pd.DataFrame, column: str | None) -> float:
    return round(_mean(df, column), 2)


def _trend_from_series(values: pd.Series) -> str:
    clean = values.dropna()
    if len(clean) < 2:
        return "平稳"
    delta = float(clean.iloc[-1]) - float(clean.iloc[0])
    if delta > 1:
        return "上升"
    if delta < -1:
        return "下降"
    return "平稳"


def _safe_records(df: pd.DataFrame) -> list[dict]:
    try:
        clean_df = df.astype(object).where(pd.notna(df), None)
        return json.loads(clean_df.to_json(orient="records", force_ascii=False))
    except Exception:  # noqa: BLE001
        return []


def _read_bytes(file) -> bytes:
    if isinstance(file, bytes):
        return file
    if isinstance(file, bytearray):
        return bytes(file)
    if isinstance(file, (str, os.PathLike, Path)):
        return Path(file).read_bytes()
    if hasattr(file, "getvalue"):
        value = file.getvalue()
        return value if isinstance(value, bytes) else bytes(value)
    if hasattr(file, "read"):
        try:
            pos = file.tell()
        except Exception:  # noqa: BLE001
            pos = None
        content = file.read()
        if pos is not None:
            try:
                file.seek(pos)
            except Exception:  # noqa: BLE001
                pass
        return content if isinstance(content, bytes) else str(content).encode("utf-8")
    return b""


def _file_name(file) -> str:
    try:
        if isinstance(file, (str, os.PathLike, Path)):
            return Path(file).name
        return str(getattr(file, "name", "uploaded_video"))
    except Exception:  # noqa: BLE001
        return "uploaded_video"


def _simulated_video_analysis(name: str) -> VideoAnalysis:
    lower = name.lower()
    if any(key in lower for key in ("squat", "deep squat", "深蹲")):
        action = "深蹲"
        findings = ["膝盖略有内扣", "躯干前倾较明显", "下蹲阶段稳定性一般"]
        suggestions = ["降低负重", "加强髋部稳定训练", "先用慢速徒手动作练习"]
    elif any(key in lower for key in ("pushup", "push-up", "俯卧撑")):
        action = "俯卧撑"
        findings = ["核心支撑略不足", "下降阶段肩部控制一般", "动作节奏不够稳定"]
        suggestions = ["先从跪姿俯卧撑开始", "保持头颈和躯干成一直线", "减少单组次数保证质量"]
    elif any(key in lower for key in ("plank", "平板")):
        action = "平板支撑"
        findings = ["骨盆位置可能下沉", "肩胛稳定性一般", "核心耐力仍可提升"]
        suggestions = ["缩短单次支撑时间", "保持腹部轻收紧", "优先保证腰背中立"]
    elif any(key in lower for key in ("jump", "开合跳")):
        action = "开合跳"
        findings = ["落地缓冲略不足", "膝踝对线需要关注", "动作稳定性一般"]
        suggestions = ["降低跳跃频率", "注意前脚掌轻落地", "运动前充分热身"]
    elif any(key in lower for key in ("run", "running", "跑步")):
        action = "跑步姿态"
        findings = ["躯干姿态可继续保持稳定", "步频和落地缓冲需要观察", "整体稳定性一般"]
        suggestions = ["先采用低强度慢跑", "关注跑后膝踝不适", "逐步增加时长而非突然加量"]
    elif any(key in lower for key in ("posture", "photo", "pose", "体态", "正侧")):
        action = "体态照片"
        findings = ["肩颈位置需要进一步观察", "骨盆和躯干对线可作为关注点", "静态体态仅供初筛"]
        suggestions = ["结合正面和侧面照片复核", "减少久坐连续时长", "加入轻量拉伸和力量练习"]
    else:
        action = "动作视频"
        findings = ["已接收动作视频", "动作稳定性一般", "需要结合更多角度进一步判断"]
        suggestions = ["降低动作难度", "保持稳定节奏", "如出现疼痛或明显不适应停止并咨询专业人士"]

    return VideoAnalysis(
        action_type=action,
        findings=findings,
        stability="一般",
        suggestions=suggestions,
        simulated=True,
    )


def _sample_video_frames(cv2, path: str, limit: int = 18) -> list[Any]:
    frames: list[Any] = []
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            return []
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            positions = [int(total * i / max(limit - 1, 1)) for i in range(limit)]
            for position in positions:
                capture.set(cv2.CAP_PROP_POS_FRAMES, position)
                ok, frame = capture.read()
                if ok:
                    frames.append(frame)
        else:
            idx = 0
            while len(frames) < limit:
                ok, frame = capture.read()
                if not ok:
                    break
                if idx % 5 == 0:
                    frames.append(frame)
                idx += 1
        return frames
    finally:
        capture.release()


def _angle(landmarks, a: int, b: int, c: int) -> float | None:
    try:
        p1, p2, p3 = landmarks[a], landmarks[b], landmarks[c]
        v1 = (p1.x - p2.x, p1.y - p2.y)
        v2 = (p3.x - p2.x, p3.y - p2.y)
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.hypot(*v1)
        mag2 = math.hypot(*v2)
        if not mag1 or not mag2:
            return None
        cosine = max(-1.0, min(1.0, dot / (mag1 * mag2)))
        return math.degrees(math.acos(cosine))
    except Exception:  # noqa: BLE001
        return None


def _real_pose_summary(
    action_type: str,
    detected_frames: int,
    knee_angles: list[float],
    hip_angles: list[float],
) -> VideoAnalysis:
    findings = [f"MediaPipe 检测到 {detected_frames} 帧人体关键点"]
    suggestions = ["保持动作节奏稳定", "如出现疼痛或明显不适应停止并咨询专业人士"]

    if knee_angles:
        min_knee = min(knee_angles)
        max_knee = max(knee_angles)
        findings.append(f"膝关节角度范围约 {min_knee:.0f}-{max_knee:.0f} 度")
        if min_knee < 75:
            findings.append("下蹲或屈膝幅度较大，需关注膝盖对线")
            suggestions.append("先降低负重，优先保持膝盖与脚尖方向一致")
    if hip_angles:
        min_hip = min(hip_angles)
        max_hip = max(hip_angles)
        findings.append(f"髋部角度范围约 {min_hip:.0f}-{max_hip:.0f} 度")

    stability = "较稳定" if len(knee_angles) >= 6 and (max(knee_angles) - min(knee_angles) < 70) else "一般"
    return VideoAnalysis(
        action_type=action_type,
        findings=findings,
        stability=stability,
        suggestions=suggestions,
        simulated=False,
    )
