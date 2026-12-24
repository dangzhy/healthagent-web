"""饮食规划 Agent —— 最小占位实现（stub）。

由他人并行开发正式的 ``agents/diet_agent.py``；pipeline 通过 try/except 优先
导入正式实现，缺失时回退到本 stub。类名与正式实现保持一致（``DietAgent``），
使 import 兜底透明。

集成契约：专项 Agent 统一入口 ``run(inputs: SystemInputs, statement=UserStatement)
-> AgentSection``，Agent 自行从 inputs 取所需模态。stub 忽略输入返回固定段落。
"""
from __future__ import annotations

from agents.base import BaseAgent
from core.schemas import AgentSection


class DietAgent(BaseAgent):
    name = "饮食规划Agent"
    emoji = "🥗"

    def _run(self, *args, **kwargs) -> AgentSection:
        return self.mock_run(*args, **kwargs)

    def mock_run(self, *args, **kwargs) -> AgentSection:
        return AgentSection(
            agent_name=self.name,
            title="饮食规划建议",
            content_md="（占位）饮食规划 Agent 尚未接入，此处为最小占位输出。",
            risk_notes=[],
        )
