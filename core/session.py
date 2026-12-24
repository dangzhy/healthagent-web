"""会话状态与持久化（core/session.py）。

契约（ARCHITECTURE.md 4.5）：

```python
@dataclass
class ChatSession:
    session_id: str; created_at: str
    messages: list[dict]        # {role: user|assistant|card|thinking, content, meta}
    inputs: SystemInputs        # 多轮累积：表单/上传逐步填充，None 字段=未提供
    last_report: FinalReport | None
def new_session()->ChatSession; def save_session(s); def load_sessions()->list[dict]
```

持久化到 ``outputs/sessions.json``（JSON 列表，一会话一条）。文件损坏时自动重建
（不抛错、不丢其它功能）。``inputs`` 多轮累积合并——新上传覆盖同类旧数据。
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from core.refresh import DraftCache
from core.schemas import (
    AgentSection,
    DoctorNote,
    ExamData,
    FinalReport,
    SystemInputs,
    UserProfile,
    VideoAnalysis,
    WearableData,
)

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # healthagent-web/
SESSIONS_PATH = os.path.join(_HERE, "outputs", "sessions.json")

# 未提供数据时的占位画像：所有字段可后续被表单覆盖。
_SENTINEL = object()


def _empty_profile() -> UserProfile:
    return UserProfile(
        nickname="", age=0, gender="", height_cm=0.0, weight_kg=0.0,
        goals=[], exercise_level="", diet_preference=[],
    )


@dataclass
class ChatSession:
    session_id: str
    created_at: str
    messages: list[dict] = field(default_factory=list)
    inputs: SystemInputs = field(default_factory=lambda: SystemInputs(profile=_empty_profile()))
    last_report: FinalReport | None = None
    drafts: DraftCache = field(default_factory=DraftCache, repr=False)
    history_start: int = 0
    refresh_pending: bool = False

    # ------------------------------------------------------------ 消息
    def add_message(self, role: str, content: str, meta: dict | None = None) -> dict:
        """role ∈ {user, assistant, card, thinking}。返回追加的消息。"""
        msg = {"role": role, "content": content, "meta": meta or {}}
        self.messages.append(msg)
        return msg

    # ------------------------------------------------------------ 输入累积
    def update_inputs(
        self,
        *,
        profile: UserProfile | None = None,
        statement_raw: object = _SENTINEL,
        wearable: WearableData | None = None,
        exam: ExamData | None = None,
        doctor: DoctorNote | None = None,
        video: VideoAnalysis | None = None,
    ) -> None:
        """多轮累积合并：仅覆盖本次提供的同类字段，其余保持不变。

        统计口径：``None`` 表示"本次未提供"，不清空旧值；``statement_raw`` 用
        哨兵区分"未提供"与"显式设为空串"。
        """
        changes = dict(profile=profile, wearable=wearable, exam=exam, doctor=doctor, video=video)
        if statement_raw is not _SENTINEL:
            changes["statement_raw"] = str(statement_raw)
        updated = dataclasses.replace(self.inputs, **{k: v for k, v in changes.items() if v is not None})
        if updated != self.inputs:
            # Keep the transcript visible but never feed a previous revision to chat.
            self.history_start = len(self.messages)
            self.refresh_pending = self.refresh_pending or self.last_report is not None
            self.last_report = None
            self.inputs = updated

    def summary(self) -> dict:
        """侧边栏列表用的轻量摘要。"""
        goal = "、".join(self.inputs.profile.goals) if self.inputs.profile.goals else "未设定目标"
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "nickname": self.inputs.profile.nickname or "未命名用户",
            "goal": goal,
            "messages": len(self.messages),
            "has_report": self.last_report is not None,
        }


# --- 工厂 -------------------------------------------------------------------
def new_session() -> ChatSession:
    return ChatSession(
        session_id=uuid.uuid4().hex[:12],
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


# --- 持久化 -----------------------------------------------------------------
def save_session(session: ChatSession) -> None:
    """upsert 到 sessions.json（按 session_id 覆盖同一会话）。失败仅告警不抛。"""
    records = _load_raw()
    record = _session_to_dict(session)
    for i, r in enumerate(records):
        if r.get("session_id") == session.session_id:
            records[i] = record
            break
    else:
        records.append(record)
    _write_raw(records)


def load_sessions() -> list[dict]:
    """返回全部会话的轻量摘要（供侧边栏列表）。损坏文件自动重建为空列表。"""
    records = _load_raw()
    summaries = []
    for r in records:
        try:
            summaries.append(load_session(r["session_id"]).summary())  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - 单条损坏不影响整体列表
            logging.warning("会话记录损坏，跳过：%s", r.get("session_id"), exc_info=True)
    # 最近创建的排前面
    summaries.sort(key=lambda s: s["created_at"], reverse=True)
    return summaries


def load_session(session_id: str) -> ChatSession | None:
    """按 id 还原完整 ChatSession；找不到返回 None。"""
    for r in _load_raw():
        if r.get("session_id") == session_id:
            return _session_from_dict(r)
    return None


# --- 序列化辅助 -------------------------------------------------------------
def _session_to_dict(s: ChatSession) -> dict:
    return {
        "session_id": s.session_id,
        "created_at": s.created_at,
        "messages": s.messages,
        "inputs": dataclasses.asdict(s.inputs),
        "last_report": dataclasses.asdict(s.last_report) if s.last_report else None,
        "history_start": s.history_start,
        "refresh_pending": s.refresh_pending,
    }


def _session_from_dict(d: dict) -> ChatSession:
    # Pre-versioning sessions cannot establish whether the last report was current.
    legacy = "history_start" not in d
    messages = list(d.get("messages", []))
    return ChatSession(
        session_id=d.get("session_id", uuid.uuid4().hex[:12]),
        created_at=d.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        messages=messages,
        inputs=_inputs_from_dict(d.get("inputs")),
        last_report=None if legacy else _report_from_dict(d.get("last_report")),
        history_start=d.get("history_start", len(messages)),
        refresh_pending=d.get("refresh_pending", legacy and bool(d.get("last_report"))),
    )


def _build(cls, d: dict | None):
    """按 cls 的字段过滤 dict 后构造 dataclass；d 为 None 返回 None。"""
    if not d:
        return None
    valid = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in valid})


def _inputs_from_dict(d: dict | None) -> SystemInputs:
    d = d or {}
    return SystemInputs(
        profile=_build(UserProfile, d.get("profile")) or _empty_profile(),
        statement_raw=d.get("statement_raw", ""),
        wearable=_build(WearableData, d.get("wearable")),
        exam=_build(ExamData, d.get("exam")),
        doctor=_build(DoctorNote, d.get("doctor")),
        video=_build(VideoAnalysis, d.get("video")),
    )


def _report_from_dict(d: dict | None) -> FinalReport | None:
    if not d:
        return None
    return FinalReport(
        created_at=d.get("created_at", ""),
        profile=_build(UserProfile, d.get("profile")) or _empty_profile(),
        overview=d.get("overview", ""),
        data_summary=d.get("data_summary", ""),
        indicator_table_md=d.get("indicator_table_md", ""),
        sections=[s for s in (_build(AgentSection, x) for x in d.get("sections", [])) if s],
        weekly_plan_md=d.get("weekly_plan_md", ""),
        safety_changes=list(d.get("safety_changes", [])),
        disclaimer=d.get("disclaimer", ""),
        stats=dict(d.get("stats", {})),
    )


# --- 文件读写（损坏自动重建） -----------------------------------------------
def _load_raw() -> list[dict]:
    if not os.path.exists(SESSIONS_PATH):
        return []
    try:
        with open(SESSIONS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("sessions.json 顶层应为列表")
        return data
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        logging.warning("sessions.json 损坏，自动重建为空列表：%s", exc)
        _write_raw([])
        return []


def _write_raw(records: list[dict]) -> None:
    try:
        os.makedirs(os.path.dirname(SESSIONS_PATH), exist_ok=True)
        with open(SESSIONS_PATH, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    except OSError:
        logging.warning("写入 sessions.json 失败", exc_info=True)
