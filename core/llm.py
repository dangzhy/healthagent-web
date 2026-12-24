"""LLM 访问层（core/llm.py）。

契约（ARCHITECTURE.md 第 2 / 3 节）：

- ``chat(messages, model="deepseek-chat", json_mode=False) -> str``
- **双模式**：当 ``MOCK_MODE=1`` 或环境变量 ``DEEPSEEK_API_KEY`` 缺失时，
  ``chat`` 抛出 :class:`MockModeActive`；由 :class:`agents.base.BaseAgent.run`
  捕获后自动走 ``mock_run``，保证断网可完整演示。
- 全局 ``CALL_COUNT`` 统计真实 LLM 调用次数（mock 模式下不自增）。
"""
from __future__ import annotations

import json
import logging
import os

# 真实 LLM 调用计数（供 pipeline 写入 FinalReport.stats["llm_calls"]）。
CALL_COUNT = 0

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class MockModeActive(Exception):
    """无真实 LLM 后端时由 ``chat`` 抛出，交给 Agent 走 mock 分支。"""


def is_mock_mode() -> bool:
    """MOCK_MODE=1 或缺少 DEEPSEEK_API_KEY 时进入 mock 模式。"""
    if os.environ.get("MOCK_MODE") == "1":
        return True
    if not os.environ.get("DEEPSEEK_API_KEY"):
        return True
    return False


def reset_call_count() -> None:
    global CALL_COUNT
    CALL_COUNT = 0


def chat(messages: list[dict], model: str = "deepseek-chat", json_mode: bool = False) -> str:
    """调用 DeepSeek chat completions；mock 模式下抛 :class:`MockModeActive`。

    参数
    ----
    messages : list[dict]
        OpenAI 风格的消息列表 ``[{"role": ..., "content": ...}]``。
    model : str
        ``deepseek-chat``（默认）或 ``deepseek-reasoner``（安全审核可用）。
    json_mode : bool
        True 时请求 JSON 输出（``response_format={"type":"json_object"}``）。
    """
    global CALL_COUNT
    if is_mock_mode():
        raise MockModeActive("MOCK_MODE 或 DEEPSEEK_API_KEY 缺失，走 mock 分支")

    # 惰性导入，避免 mock 模式下强依赖 openai。
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=DEEPSEEK_BASE_URL)
    kwargs: dict = {"model": model, "messages": messages}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    CALL_COUNT += 1
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def parse_json(text: str) -> dict:
    """容错解析 LLM 的 JSON 输出（支持 ```json 代码块兜底）。"""
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 从 ```json ... ``` 或第一个 { 到最后一个 } 兜底提取。
    import re

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        candidate = m.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        candidate = text[start : end + 1] if start != -1 and end != -1 else ""
    if candidate:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            logging.warning("parse_json 兜底解析失败，返回空 dict")
    return {}
