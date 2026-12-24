"""生活习惯指导 Agent —— 最小占位实现（stub）。见 diet_agent_stub 的约定说明。"""
from __future__ import annotations

from agents.base import BaseAgent
from core.schemas import AgentSection


class LifestyleAgent(BaseAgent):
    name = "生活习惯指导Agent"
    emoji = "🌱"

    def _run(self, *args, **kwargs) -> AgentSection:
        return self.mock_run(*args, **kwargs)

    def mock_run(self, *args, **kwargs) -> AgentSection:
        return AgentSection(
            agent_name=self.name,
            title="生活习惯调整建议",
            content_md="（占位）生活习惯指导 Agent 尚未接入，此处为最小占位输出。",
            risk_notes=[],
        )
