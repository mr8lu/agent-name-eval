"""Lazy optional Google Agent Development Kit (ADK) + A2A SDK adapter.

Keeps core `agent-name-eval` lightweight (`httpx` + `pyyaml` only) when `google-adk`
and `a2a-sdk` are not installed.
"""

from __future__ import annotations

import importlib
import re
from typing import Any

from agent_name_eval.a2a import (
    A2AMessage,
    InProcessA2AAgent,
    InProcessA2ATransport,
    TextPart,
)


ADK_INSTALL_HINT = (
    "Google ADK + A2A SDK integration requires optional dependencies that are not installed. "
    "Install them with: pip install 'agent-name-eval[a2a]'"
)


def require_adk_dependencies() -> tuple[Any, Any]:
    """Lazily import `google.adk` and `a2a` packages, raising a clear ImportError if absent."""
    try:
        google_adk = importlib.import_module("google.adk")
    except ImportError as exc:
        raise ImportError(ADK_INSTALL_HINT) from exc

    try:
        a2a_sdk = importlib.import_module("a2a")
    except ImportError:
        a2a_sdk = None

    return google_adk, a2a_sdk


def _sanitize_adk_agent_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw_name.strip())
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"agent_{cleaned}"
    return cleaned


class AdkInProcessAgentAdapter:
    """Adapter exposing an `InProcessA2AAgent` as a Google ADK compatible agent."""

    def __init__(
        self,
        inprocess_agent: InProcessA2AAgent,
        *,
        adk_agent: Any,
        a2a_sdk_module: Any = None,
    ) -> None:
        self.inprocess_agent = inprocess_agent
        self.adk_agent = adk_agent
        self.a2a_sdk_module = a2a_sdk_module
        self.transport = InProcessA2ATransport(inprocess_agent)

    @property
    def name(self) -> str:
        return str(getattr(self.adk_agent, "name", _sanitize_adk_agent_name(self.inprocess_agent.card.name)))

    @property
    def description(self) -> str:
        return self.inprocess_agent.card.description

    @property
    def instruction(self) -> str:
        return self.inprocess_agent.system_prompt

    async def get_agent_card(self):
        return await self.transport.get_agent_card()

    async def invoke_text(self, prompt: str, *, message_id: str = "adk-msg-1") -> str:
        msg = A2AMessage(
            role="user",
            parts=[TextPart(text=prompt)],
            messageId=message_id,
        )
        resp = await self.transport.send_message(msg, request_id=f"rpc-{message_id}")
        task = resp.unwrap_task()
        return task.latest_agent_text()


def expose_as_adk_agent(inprocess_agent: InProcessA2AAgent) -> AdkInProcessAgentAdapter:
    """Wrap an `InProcessA2AAgent` into a Google ADK compatible agent when `google-adk` is installed.

    Raises:
        ImportError: With explicit `pip install 'agent-name-eval[a2a]'` instructions if `google-adk`
            is not installed in the current environment.
    """
    google_adk, a2a_sdk = require_adk_dependencies()
    adk_name = _sanitize_adk_agent_name(inprocess_agent.card.name)

    agent_cls = getattr(google_adk, "Agent", None)
    if agent_cls is None:
        agents_mod = importlib.import_module("google.adk.agents")
        agent_cls = getattr(agents_mod, "BaseAgent", None) or getattr(agents_mod, "Agent", None)

    if agent_cls is not None:
        try:
            adk_instance = agent_cls(
                name=adk_name,
                description=inprocess_agent.card.description,
                instruction=inprocess_agent.system_prompt,
            )
        except TypeError:
            adk_instance = agent_cls(
                name=adk_name,
                description=inprocess_agent.card.description,
            )
    else:
        raise ImportError(ADK_INSTALL_HINT)

    return AdkInProcessAgentAdapter(
        inprocess_agent,
        adk_agent=adk_instance,
        a2a_sdk_module=a2a_sdk,
    )
