"""数据契约（core/schemas.py）。

字段名严格对齐 ARCHITECTURE.md 第 3 节，**不得更改**。所有 Agent / pipeline
只依赖这里定义的 dataclass。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UserProfile:        # 表单字段见 REQUIREMENTS.md 三.1
    nickname: str
    age: int
    gender: str
    height_cm: float
    weight_kg: float
    goals: list[str]
    exercise_level: str
    diet_preference: list[str]
    allergies: list[str] = field(default_factory=list)
    medical_history: str = ""
    medication: str = ""


@dataclass
class UserStatement:      # 自述结构化结果（data_parser 产出）
    raw: str
    sleep_feeling: str = ""
    symptoms: list[str] = field(default_factory=list)
    exercise_habit: str = ""
    diet_habits: list[str] = field(default_factory=list)
    stress: str = ""
    goal: str = ""
    constraints: list[str] = field(default_factory=list)


@dataclass
class WearableData:       # 近7天聚合
    days: int
    avg_sleep_hours: float
    avg_deep_sleep_hours: float
    avg_steps: int
    resting_heart_rate: int
    rhr_trend: str
    avg_blood_oxygen: float
    wakeups_per_night: float
    daily: list[dict] = field(default_factory=list)   # 逐日原始行


@dataclass
class ExamData:
    bmi: float | None = None
    blood_pressure: str = ""
    fasting_glucose: float | None = None
    total_cholesterol: float | None = None
    triglycerides: float | None = None
    ldl: float | None = None
    hdl: float | None = None
    uric_acid: float | None = None
    liver: str = ""
    kidney: str = ""
    flags: dict = field(default_factory=dict)  # 指标名->"正常/偏高/偏低/建议关注"


@dataclass
class DoctorNote:
    raw: str = ""
    diagnoses: list[str] = field(default_factory=list)
    recheck: list[str] = field(default_factory=list)
    medication_notes: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    lifestyle_advice: list[str] = field(default_factory=list)


@dataclass
class VideoAnalysis:
    action_type: str = ""
    findings: list[str] = field(default_factory=list)
    stability: str = ""
    suggestions: list[str] = field(default_factory=list)
    simulated: bool = True


@dataclass
class SystemInputs:       # pipeline 唯一入参
    profile: UserProfile
    statement_raw: str = ""
    wearable: WearableData | None = None
    exam: ExamData | None = None
    doctor: DoctorNote | None = None
    video: VideoAnalysis | None = None


@dataclass
class AgentSection:       # 每个专项 Agent 的统一输出
    agent_name: str
    title: str
    content_md: str
    risk_notes: list[str] = field(default_factory=list)


@dataclass
class FinalReport:        # 十段结构见 REQUIREMENTS.md 第七节
    created_at: str
    profile: UserProfile
    overview: str
    data_summary: str
    indicator_table_md: str
    sections: list[AgentSection]
    weekly_plan_md: str
    safety_changes: list[str]
    disclaimer: str
    stats: dict  # {"agents_run":int,"llm_calls":int,"elapsed_sec":float,"mock_mode":bool}
