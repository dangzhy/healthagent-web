"""BaseAgent（agents/base.py）。

契约（ARCHITECTURE.md 第 2 节）：每个 Agent 具备 ``name`` / ``emoji`` /
``run()`` / ``mock_run()``。

双模式核心：子类在 ``_run()`` 里正常走 LLM（调用 ``core.llm.chat``）。当
``core.llm.chat`` 因 mock 模式抛出 :class:`~core.llm.MockModeActive` 时，
``run()`` 捕获并自动改调 ``mock_run()`` —— 子类只需把基于规则/模板的降级实现
写进 ``mock_run()`` 即可，无需在每个方法里重复 try/except。
"""
from __future__ import annotations

import logging

from core.llm import MockModeActive
from core.schemas import SystemInputs


class BaseAgent:
    name: str = "BaseAgent"
    emoji: str = "🤖"

    def run(self, *args, **kwargs):
        """统一入口：LLM 优先，mock 模式自动降级到 ``mock_run``。"""
        try:
            return self._run(*args, **kwargs)
        except MockModeActive:
            logging.info("[%s] 进入 mock 模式 -> mock_run()", self.name)
            return self.mock_run(*args, **kwargs)

    # --- 子类实现 -----------------------------------------------------------
    def _run(self, *args, **kwargs):
        """LLM 路径。子类覆写；内部调用 ``core.llm.chat``。"""
        raise NotImplementedError

    def mock_run(self, *args, **kwargs):
        """规则/模板降级路径。子类覆写。"""
        raise NotImplementedError

    # --- 便捷 --------------------------------------------------------------
    @property
    def label(self) -> str:
        return f"{self.emoji} {self.name}"


class SpecialistAgent(BaseAgent):
    """The same projection feeds the model, offline rules and draft reuse."""

    sources: tuple[str, ...] = ()

    @classmethod
    def context(cls, *args, **kwargs) -> dict:
        inputs = args[0] if args and isinstance(args[0], SystemInputs) else None
        if inputs is not None:
            return {
                "profile": inputs.profile,
                "statement": kwargs.get("statement"),
                **{key: getattr(inputs, key) for key in cls.sources},
            }
        return {
            "profile": kwargs.get("profile") or (args[0] if args else None),
            "statement": kwargs.get("statement"),
            **{key: kwargs.get(key) for key in cls.sources},
        }
