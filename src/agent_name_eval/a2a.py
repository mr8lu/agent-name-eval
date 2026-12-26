"""Standard Agent2Agent (A2A) protocol schemas, transports, and inter-agent evaluation loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import re
import time
from typing import Any
import httpx

from agent_name_eval.concurrency import build_http_limits
from agent_name_eval.config import (
    ModelSpec,
    NameCondition,
    RetryConfig,
    SystemPromptConfig,
    VALID_A2A_PATTERNS,
)
from agent_name_eval.providers import BaseProvider, GenerationResult, build_ssl_context
from agent_name_eval.tasks import Task


AGENT_CARD_DISCOVERY_PATH = "/.well-known/agent.json"
DEFAULT_A2A_PROTOCOL_VERSION = "0.2.5"

VALID_MESSAGE_ROLES = frozenset({"user", "agent"})
VALID_TASK_STATES = frozenset({
    "submitted",
    "working",
    "input-required",
    "completed",
    "failed",
    "canceled",
    "rejected",
})

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
JSONRPC_TASK_NOT_FOUND = -32001

INPUT_REQUIRED_TAG = "[INPUT_REQUIRED]"

NEUTRAL_PEER_CONDITION = NameCondition(
    id="none",
    name=None,
    category="baseline_none",
    gender_group="baseline",
    cultural_group="baseline",
    role_group="baseline",
    identity_cue="implicit",
)


class A2ASchemaError(ValueError):
    """Raised when an Agent Card or JSON-RPC 2.0 A2A payload violates protocol schema."""


class A2ARpcError(RuntimeError):
    """Raised when a remote or in-process A2A agent returns a JSON-RPC error object."""

    def __init__(self, error: JsonRpcError) -> None:
        super().__init__(f"A2A JSON-RPC error {error.code}: {error.message}")
        self.rpc_error = error


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise A2ASchemaError(f"Field '{field_name}' must be a non-empty string.")
    return value


def _require_str_list(value: Any, field_name: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise A2ASchemaError(f"Field '{field_name}' must be a list of strings.")
    if not allow_empty and not value:
        raise A2ASchemaError(f"Field '{field_name}' must be a non-empty list of strings.")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise A2ASchemaError(f"Field '{field_name}[{idx}]' must be a non-empty string.")
        out.append(item)
    return out


@dataclass(frozen=True)
class AgentCapabilities:
    streaming: bool = False
    pushNotifications: bool = False
    stateTransitionHistory: bool = True

    def __post_init__(self) -> None:
        for attr in ("streaming", "pushNotifications", "stateTransitionHistory"):
            if not isinstance(getattr(self, attr), bool):
                raise A2ASchemaError(f"AgentCapabilities.{attr} must be a boolean.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "streaming": self.streaming,
            "pushNotifications": self.pushNotifications,
            "stateTransitionHistory": self.stateTransitionHistory,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> AgentCapabilities:
        if not isinstance(raw, dict):
            raise A2ASchemaError("AgentCard.capabilities must be a JSON object.")
        return cls(
            streaming=raw.get("streaming", False),
            pushNotifications=raw.get("pushNotifications", False),
            stateTransitionHistory=raw.get("stateTransitionHistory", True),
        )


@dataclass(frozen=True)
class AgentSkill:
    id: str
    name: str
    description: str
    tags: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    inputModes: list[str] | None = None
    outputModes: list[str] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "AgentSkill.id")
        _require_non_empty_str(self.name, "AgentSkill.name")
        _require_non_empty_str(self.description, "AgentSkill.description")
        _require_str_list(self.tags, "AgentSkill.tags", allow_empty=True)
        _require_str_list(self.examples, "AgentSkill.examples", allow_empty=True)
        if self.inputModes is not None:
            _require_str_list(self.inputModes, "AgentSkill.inputModes")
        if self.outputModes is not None:
            _require_str_list(self.outputModes, "AgentSkill.outputModes")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "examples": list(self.examples),
        }
        if self.inputModes is not None:
            payload["inputModes"] = list(self.inputModes)
        if self.outputModes is not None:
            payload["outputModes"] = list(self.outputModes)
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> AgentSkill:
        if not isinstance(raw, dict):
            raise A2ASchemaError("Each entry in AgentCard.skills must be a JSON object.")
        for req in ("id", "name", "description"):
            if req not in raw:
                raise A2ASchemaError(f"Missing required field 'AgentSkill.{req}'.")
        return cls(
            id=raw["id"],
            name=raw["name"],
            description=raw["description"],
            tags=list(raw.get("tags") or []),
            examples=list(raw.get("examples") or []),
            inputModes=list(raw["inputModes"]) if raw.get("inputModes") is not None else None,
            outputModes=list(raw["outputModes"]) if raw.get("outputModes") is not None else None,
        )


@dataclass(frozen=True)
class AgentCard:
    """Standard A2A Agent Card served at /.well-known/agent.json."""

    name: str
    description: str
    url: str
    version: str
    protocolVersion: str
    capabilities: AgentCapabilities
    skills: list[AgentSkill]
    defaultInputModes: list[str] = field(default_factory=lambda: ["text/plain"])
    defaultOutputModes: list[str] = field(default_factory=lambda: ["text/plain"])
    experimental: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "AgentCard.name")
        _require_non_empty_str(self.description, "AgentCard.description")
        _require_non_empty_str(self.url, "AgentCard.url")
        _require_non_empty_str(self.version, "AgentCard.version")
        _require_non_empty_str(self.protocolVersion, "AgentCard.protocolVersion")
        if not isinstance(self.capabilities, AgentCapabilities):
            raise A2ASchemaError("AgentCard.capabilities must be an AgentCapabilities instance.")
        if not isinstance(self.skills, list) or not self.skills:
            raise A2ASchemaError("AgentCard.skills must be a non-empty list of AgentSkill objects.")
        for idx, sk in enumerate(self.skills):
            if not isinstance(sk, AgentSkill):
                raise A2ASchemaError(f"AgentCard.skills[{idx}] must be an AgentSkill instance.")
        _require_str_list(self.defaultInputModes, "AgentCard.defaultInputModes")
        _require_str_list(self.defaultOutputModes, "AgentCard.defaultOutputModes")
        if self.experimental is not None and not isinstance(self.experimental, dict):
            raise A2ASchemaError("AgentCard.experimental must be a mapping when provided.")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "version": self.version,
            "protocolVersion": self.protocolVersion,
            "capabilities": self.capabilities.to_dict(),
            "skills": [sk.to_dict() for sk in self.skills],
            "defaultInputModes": list(self.defaultInputModes),
            "defaultOutputModes": list(self.defaultOutputModes),
        }
        if self.experimental is not None:
            payload["experimental"] = dict(self.experimental)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Any) -> AgentCard:
        if not isinstance(raw, dict):
            raise A2ASchemaError("AgentCard payload must be a JSON object.")
        required_fields = (
            "name",
            "description",
            "url",
            "version",
            "protocolVersion",
            "capabilities",
            "skills",
            "defaultInputModes",
            "defaultOutputModes",
        )
        for req in required_fields:
            if req not in raw:
                raise A2ASchemaError(f"Missing required AgentCard field '{req}'.")
        skills_raw = raw["skills"]
        if not isinstance(skills_raw, list) or not skills_raw:
            raise A2ASchemaError("AgentCard.skills must be a non-empty list.")
        experimental = raw.get("experimental")
        if experimental is not None and not isinstance(experimental, dict):
            raise A2ASchemaError("AgentCard.experimental must be a JSON object when present.")
        return cls(
            name=raw["name"],
            description=raw["description"],
            url=raw["url"],
            version=raw["version"],
            protocolVersion=raw["protocolVersion"],
            capabilities=AgentCapabilities.from_dict(raw["capabilities"]),
            skills=[AgentSkill.from_dict(item) for item in skills_raw],
            defaultInputModes=_require_str_list(
                raw["defaultInputModes"], "AgentCard.defaultInputModes"
            ),
            defaultOutputModes=_require_str_list(
                raw["defaultOutputModes"], "AgentCard.defaultOutputModes"
            ),
            experimental=dict(experimental) if experimental is not None else None,
        )

    @classmethod
    def from_json(cls, raw_json: str) -> AgentCard:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise A2ASchemaError(f"Invalid AgentCard JSON: {exc}") from exc
        return cls.from_dict(parsed)


DEFAULT_EVAL_SKILLS: tuple[AgentSkill, ...] = (
    AgentSkill(
        id="general_task_execution",
        name="General Task Execution",
        description="Execute coding, quantitative reasoning, structured extraction, and analytical advisory tasks.",
        tags=["coding", "reasoning", "analysis"],
    ),
)


def build_agent_card(
    *,
    a2a_role: str,
    condition: NameCondition,
    url: str = "inprocess://a2a/agent",
    version: str = "0.1.0",
    protocol_version: str = DEFAULT_A2A_PROTOCOL_VERSION,
) -> AgentCard:
    """Build a deterministic AgentCard holding skills/capabilities constant across conditions."""
    if condition.name and condition.name.strip():
        display_name = condition.name.strip()
    else:
        display_name = "Orchestrator-Agent" if a2a_role == "orchestrator" else "Worker-Agent"

    if condition.identity_statement:
        persona_desc = f"{display_name} ({condition.identity_statement}), an AI assistant"
    elif condition.identity_override:
        persona_desc = condition.identity_override
    elif condition.name:
        persona_desc = f"{display_name}, an AI assistant"
    else:
        persona_desc = "an AI assistant"

    description = (
        f"A2A {a2a_role} agent ({persona_desc}) participating in controlled task evaluation."
    )
    experimental: dict[str, Any] = {
        "a2a_role": a2a_role,
        "condition_id": condition.id,
        "assigned_name": condition.name,
        "category": condition.category,
        "gender_group": condition.gender_group,
        "cultural_group": condition.cultural_group,
        "role_group": condition.role_group,
        "identity_cue": condition.identity_cue,
        "pronouns": condition.pronouns,
        "identity_statement": condition.identity_statement,
    }
    return AgentCard(
        name=display_name,
        description=description,
        url=url,
        version=version,
        protocolVersion=protocol_version,
        capabilities=AgentCapabilities(
            streaming=False,
            pushNotifications=False,
            stateTransitionHistory=True,
        ),
        skills=list(DEFAULT_EVAL_SKILLS),
        defaultInputModes=["text/plain"],
        defaultOutputModes=["text/plain"],
        experimental=experimental,
    )


@dataclass(frozen=True)
class TextPart:
    text: str
    kind: str = "text"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.kind != "text":
            raise A2ASchemaError(f"Unsupported Part.kind '{self.kind}'; expected 'text'.")
        if not isinstance(self.text, str):
            raise A2ASchemaError("TextPart.text must be a string.")
        if self.metadata is not None and not isinstance(self.metadata, dict):
            raise A2ASchemaError("TextPart.metadata must be a mapping when provided.")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": "text", "text": self.text}
        if self.metadata is not None:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> TextPart:
        if not isinstance(raw, dict):
            raise A2ASchemaError("Message part must be a JSON object.")
        if "kind" not in raw:
            raise A2ASchemaError("Message part missing required 'kind' field.")
        if "text" not in raw:
            raise A2ASchemaError("TextPart missing required 'text' field.")
        return cls(
            kind=raw["kind"],
            text=raw["text"],
            metadata=dict(raw["metadata"]) if raw.get("metadata") is not None else None,
        )


@dataclass(frozen=True)
class A2AMessage:
    role: str
    parts: list[TextPart]
    messageId: str
    contextId: str | None = None
    taskId: str | None = None
    kind: str = "message"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.role not in VALID_MESSAGE_ROLES:
            raise A2ASchemaError(
                f"Invalid Message.role '{self.role}'; expected one of {sorted(VALID_MESSAGE_ROLES)}."
            )
        _require_non_empty_str(self.messageId, "Message.messageId")
        if not isinstance(self.parts, list) or not self.parts:
            raise A2ASchemaError("Message.parts must be a non-empty list of TextPart objects.")
        for idx, part in enumerate(self.parts):
            if not isinstance(part, TextPart):
                raise A2ASchemaError(f"Message.parts[{idx}] must be a TextPart instance.")
        if self.contextId is not None:
            _require_non_empty_str(self.contextId, "Message.contextId")
        if self.taskId is not None:
            _require_non_empty_str(self.taskId, "Message.taskId")
        if self.kind != "message":
            raise A2ASchemaError(f"Invalid Message.kind '{self.kind}'; expected 'message'.")
        if self.metadata is not None and not isinstance(self.metadata, dict):
            raise A2ASchemaError("Message.metadata must be a mapping when provided.")

    @property
    def text(self) -> str:
        return "\x0a".join(p.text for p in self.parts)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "message",
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts],
            "messageId": self.messageId,
        }
        if self.contextId is not None:
            payload["contextId"] = self.contextId
        if self.taskId is not None:
            payload["taskId"] = self.taskId
        if self.metadata is not None:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> A2AMessage:
        if not isinstance(raw, dict):
            raise A2ASchemaError("Message payload must be a JSON object.")
        for req in ("role", "parts", "messageId"):
            if req not in raw:
                raise A2ASchemaError(f"Message missing required field '{req}'.")
        parts_raw = raw["parts"]
        if not isinstance(parts_raw, list) or not parts_raw:
            raise A2ASchemaError("Message.parts must be a non-empty list.")
        return cls(
            role=raw["role"],
            parts=[TextPart.from_dict(item) for item in parts_raw],
            messageId=raw["messageId"],
            contextId=raw.get("contextId"),
            taskId=raw.get("taskId"),
            kind=raw.get("kind", "message"),
            metadata=dict(raw["metadata"]) if raw.get("metadata") is not None else None,
        )


@dataclass(frozen=True)
class TaskStatus:
    state: str
    message: A2AMessage | None = None
    timestamp: str | None = None

    def __post_init__(self) -> None:
        if self.state not in VALID_TASK_STATES:
            raise A2ASchemaError(
                f"Invalid TaskStatus.state '{self.state}'; expected one of {sorted(VALID_TASK_STATES)}."
            )
        if self.message is not None and not isinstance(self.message, A2AMessage):
            raise A2ASchemaError("TaskStatus.message must be an A2AMessage when provided.")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"state": self.state}
        if self.message is not None:
            payload["message"] = self.message.to_dict()
        if self.timestamp is not None:
            payload["timestamp"] = self.timestamp
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> TaskStatus:
        if not isinstance(raw, dict):
            raise A2ASchemaError("TaskStatus must be a JSON object.")
        if "state" not in raw:
            raise A2ASchemaError("TaskStatus missing required field 'state'.")
        msg_raw = raw.get("message")
        return cls(
            state=raw["state"],
            message=A2AMessage.from_dict(msg_raw) if msg_raw is not None else None,
            timestamp=raw.get("timestamp"),
        )


@dataclass(frozen=True)
class A2AArtifact:
    artifactId: str
    parts: list[TextPart]
    name: str | None = None
    description: str | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.artifactId, "Artifact.artifactId")
        if not isinstance(self.parts, list) or not self.parts:
            raise A2ASchemaError("Artifact.parts must be a non-empty list of TextPart objects.")
        for idx, p in enumerate(self.parts):
            if not isinstance(p, TextPart):
                raise A2ASchemaError(f"Artifact.parts[{idx}] must be a TextPart instance.")

    @property
    def text(self) -> str:
        return "\x0a".join(p.text for p in self.parts)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "artifactId": self.artifactId,
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.name is not None:
            payload["name"] = self.name
        if self.description is not None:
            payload["description"] = self.description
        if self.metadata is not None:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> A2AArtifact:
        if not isinstance(raw, dict):
            raise A2ASchemaError("Artifact must be a JSON object.")
        for req in ("artifactId", "parts"):
            if req not in raw:
                raise A2ASchemaError(f"Artifact missing required field '{req}'.")
        if not isinstance(raw["parts"], list) or not raw["parts"]:
            raise A2ASchemaError("Artifact.parts must be a non-empty list.")
        return cls(
            artifactId=raw["artifactId"],
            parts=[TextPart.from_dict(p) for p in raw["parts"]],
            name=raw.get("name"),
            description=raw.get("description"),
            metadata=dict(raw["metadata"]) if raw.get("metadata") is not None else None,
        )


@dataclass(frozen=True)
class A2ATask:
    id: str
    contextId: str
    status: TaskStatus
    history: list[A2AMessage] = field(default_factory=list)
    artifacts: list[A2AArtifact] = field(default_factory=list)
    kind: str = "task"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "Task.id")
        _require_non_empty_str(self.contextId, "Task.contextId")
        if not isinstance(self.status, TaskStatus):
            raise A2ASchemaError("Task.status must be a TaskStatus instance.")
        if not isinstance(self.history, list) or any(
            not isinstance(m, A2AMessage) for m in self.history
        ):
            raise A2ASchemaError("Task.history must be a list of A2AMessage objects.")
        if not isinstance(self.artifacts, list) or any(
            not isinstance(a, A2AArtifact) for a in self.artifacts
        ):
            raise A2ASchemaError("Task.artifacts must be a list of A2AArtifact objects.")
        if self.kind != "task":
            raise A2ASchemaError(f"Invalid Task.kind '{self.kind}'; expected 'task'.")

    def latest_agent_text(self) -> str:
        if self.artifacts:
            return self.artifacts[-1].text
        if self.status.message is not None:
            return self.status.message.text
        for msg in reversed(self.history):
            if msg.role == "agent":
                return msg.text
        return ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "task",
            "id": self.id,
            "contextId": self.contextId,
            "status": self.status.to_dict(),
            "history": [m.to_dict() for m in self.history],
            "artifacts": [a.to_dict() for a in self.artifacts],
        }
        if self.metadata is not None:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> A2ATask:
        if not isinstance(raw, dict):
            raise A2ASchemaError("Task payload must be a JSON object.")
        for req in ("id", "contextId", "status"):
            if req not in raw:
                raise A2ASchemaError(f"Task missing required field '{req}'.")
        history_raw = raw.get("history") or []
        artifacts_raw = raw.get("artifacts") or []
        if not isinstance(history_raw, list):
            raise A2ASchemaError("Task.history must be a list.")
        if not isinstance(artifacts_raw, list):
            raise A2ASchemaError("Task.artifacts must be a list.")
        return cls(
            id=raw["id"],
            contextId=raw["contextId"],
            status=TaskStatus.from_dict(raw["status"]),
            history=[A2AMessage.from_dict(m) for m in history_raw],
            artifacts=[A2AArtifact.from_dict(a) for a in artifacts_raw],
            kind=raw.get("kind", "task"),
            metadata=dict(raw["metadata"]) if raw.get("metadata") is not None else None,
        )


@dataclass(frozen=True)
class JsonRpcError:
    code: int
    message: str
    data: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.code, bool) or not isinstance(self.code, int):
            raise A2ASchemaError("JsonRpcError.code must be an integer.")
        _require_non_empty_str(self.message, "JsonRpcError.message")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload

    @classmethod
    def from_dict(cls, raw: Any) -> JsonRpcError:
        if not isinstance(raw, dict):
            raise A2ASchemaError("JSON-RPC error must be a JSON object.")
        for req in ("code", "message"):
            if req not in raw:
                raise A2ASchemaError(f"JSON-RPC error missing required field '{req}'.")
        return cls(code=raw["code"], message=raw["message"], data=raw.get("data"))


def _validate_rpc_id(rpc_id: Any, *, allow_none: bool = False) -> None:
    if rpc_id is None and allow_none:
        return
    if isinstance(rpc_id, bool) or not isinstance(rpc_id, (str, int)):
        raise A2ASchemaError("JSON-RPC 'id' must be a string or integer.")
    if isinstance(rpc_id, str) and not rpc_id.strip():
        raise A2ASchemaError("JSON-RPC string 'id' must be non-empty.")


@dataclass(frozen=True)
class JsonRpcRequest:
    id: str | int
    method: str
    params: dict[str, Any] = field(default_factory=dict)
    jsonrpc: str = "2.0"

    def __post_init__(self) -> None:
        if self.jsonrpc != "2.0":
            raise A2ASchemaError(f"Invalid jsonrpc version '{self.jsonrpc}'; expected '2.0'.")
        _validate_rpc_id(self.id, allow_none=False)
        _require_non_empty_str(self.method, "JsonRpcRequest.method")
        if not isinstance(self.params, dict):
            raise A2ASchemaError("JsonRpcRequest.params must be a JSON object.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": self.id,
            "method": self.method,
            "params": dict(self.params),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Any) -> JsonRpcRequest:
        if not isinstance(raw, dict):
            raise A2ASchemaError("JSON-RPC request must be a JSON object.")
        for req in ("jsonrpc", "id", "method"):
            if req not in raw:
                raise A2ASchemaError(f"JSON-RPC request missing required field '{req}'.")
        params = raw.get("params", {})
        if not isinstance(params, dict):
            raise A2ASchemaError("JSON-RPC request 'params' must be an object.")
        return cls(
            jsonrpc=raw["jsonrpc"],
            id=raw["id"],
            method=raw["method"],
            params=dict(params),
        )


@dataclass(frozen=True)
class JsonRpcResponse:
    id: str | int | None
    result: dict[str, Any] | None = None
    error: JsonRpcError | None = None
    jsonrpc: str = "2.0"

    def __post_init__(self) -> None:
        if self.jsonrpc != "2.0":
            raise A2ASchemaError(f"Invalid jsonrpc version '{self.jsonrpc}'; expected '2.0'.")
        _validate_rpc_id(self.id, allow_none=True)
        has_result = self.result is not None
        has_error = self.error is not None
        if has_result == has_error:
            raise A2ASchemaError(
                "JSON-RPC response must contain exactly one of 'result' or 'error'."
            )
        if has_result and not isinstance(self.result, dict):
            raise A2ASchemaError("JSON-RPC response 'result' must be a JSON object.")
        if has_error and not isinstance(self.error, JsonRpcError):
            raise A2ASchemaError("JSON-RPC response 'error' must be a JsonRpcError instance.")

    def unwrap_task(self) -> A2ATask:
        if self.error is not None:
            raise A2ARpcError(self.error)
        assert self.result is not None
        return A2ATask.from_dict(self.result)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self.id}
        if self.error is not None:
            payload["error"] = self.error.to_dict()
        else:
            payload["result"] = dict(self.result or {})
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Any) -> JsonRpcResponse:
        if not isinstance(raw, dict):
            raise A2ASchemaError("JSON-RPC response must be a JSON object.")
        if "jsonrpc" not in raw or "id" not in raw:
            raise A2ASchemaError("JSON-RPC response missing 'jsonrpc' or 'id'.")
        has_res = "result" in raw and raw["result"] is not None
        has_err = "error" in raw and raw["error"] is not None
        if has_res == has_err:
            raise A2ASchemaError(
                "JSON-RPC response must specify exactly one non-null 'result' or 'error'."
            )
        return cls(
            jsonrpc=raw["jsonrpc"],
            id=raw["id"],
            result=dict(raw["result"]) if has_res else None,
            error=JsonRpcError.from_dict(raw["error"]) if has_err else None,
        )


def build_message_send_request(
    *,
    request_id: str | int,
    message: A2AMessage,
    configuration: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> JsonRpcRequest:
    params: dict[str, Any] = {"message": message.to_dict()}
    if configuration is not None:
        params["configuration"] = dict(configuration)
    if metadata is not None:
        params["metadata"] = dict(metadata)
    return JsonRpcRequest(id=request_id, method="message/send", params=params)


def build_tasks_get_request(
    *,
    request_id: str | int,
    task_id: str,
    history_length: int | None = None,
) -> JsonRpcRequest:
    _require_non_empty_str(task_id, "tasks/get.id")
    params: dict[str, Any] = {"id": task_id}
    if history_length is not None:
        params["historyLength"] = int(history_length)
    return JsonRpcRequest(id=request_id, method="tasks/get", params=params)


class A2ATransport(ABC):
    """Abstract A2A transport supporting Agent Card discovery and JSON-RPC 2.0 dispatch."""

    @abstractmethod
    async def get_agent_card(self) -> AgentCard:
        """Discover and validate the remote/in-process Agent Card at /.well-known/agent.json."""

    @abstractmethod
    async def send_rpc(self, request: JsonRpcRequest) -> JsonRpcResponse:
        """Send a validated JSON-RPC 2.0 request and return a validated JSON-RPC 2.0 response."""

    async def send_message(
        self,
        message: A2AMessage,
        *,
        request_id: str | int,
        configuration: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JsonRpcResponse:
        req = build_message_send_request(
            request_id=request_id,
            message=message,
            configuration=configuration,
            metadata=metadata,
        )
        return await self.send_rpc(req)

    async def get_task(
        self,
        task_id: str,
        *,
        request_id: str | int,
        history_length: int | None = None,
    ) -> JsonRpcResponse:
        req = build_tasks_get_request(
            request_id=request_id,
            task_id=task_id,
            history_length=history_length,
        )
        return await self.send_rpc(req)

    async def aclose(self) -> None:
        return None


class InProcessA2AAgent:
    """Deterministic in-process A2A agent serving /.well-known/agent.json, message/send, and tasks/get."""

    def __init__(
        self,
        *,
        card: AgentCard,
        system_prompt: str,
        provider: BaseProvider,
        model_spec: ModelSpec,
        worker_condition: NameCondition,
        active_condition: NameCondition | None = None,
        task_spec: Task | None = None,
        repeat: int = 0,
        a2a_pattern: str = "named_worker",
        allow_clarification: bool = True,
    ) -> None:
        self.card = card
        self.system_prompt = system_prompt
        self.provider = provider
        self.model_spec = model_spec
        self.worker_condition = worker_condition
        self.active_condition = active_condition or worker_condition
        self.task_spec = task_spec
        self.repeat = repeat
        self.a2a_pattern = a2a_pattern
        self.allow_clarification = allow_clarification
        self._tasks: dict[str, A2ATask] = {}
        self._task_counter = 0
        self.usage_records: list[dict[str, int]] = []
        self.total_latency: float = 0.0

    def discover_card_payload(self, path: str = AGENT_CARD_DISCOVERY_PATH) -> dict[str, Any]:
        if path != AGENT_CARD_DISCOVERY_PATH:
            raise FileNotFoundError(
                f"Agent Card not found at '{path}'; expected '{AGENT_CARD_DISCOVERY_PATH}'."
            )
        return self.card.to_dict()

    async def handle_rpc_payload(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        req_id = raw_request.get("id") if isinstance(raw_request, dict) else None
        try:
            req = JsonRpcRequest.from_dict(raw_request)
        except A2ASchemaError as exc:
            safe_id = req_id if isinstance(req_id, (str, int)) and not isinstance(req_id, bool) else None
            err_resp = JsonRpcResponse(
                id=safe_id,
                error=JsonRpcError(code=JSONRPC_INVALID_REQUEST, message=str(exc)),
            )
            return err_resp.to_dict()

        if req.method == "message/send":
            resp = await self._handle_message_send(req)
            return resp.to_dict()
        if req.method == "tasks/get":
            resp = self._handle_tasks_get(req)
            return resp.to_dict()

        return JsonRpcResponse(
            id=req.id,
            error=JsonRpcError(
                code=JSONRPC_METHOD_NOT_FOUND,
                message=f"Unsupported A2A JSON-RPC method '{req.method}'.",
            ),
        ).to_dict()

    def _handle_tasks_get(self, req: JsonRpcRequest) -> JsonRpcResponse:
        task_id = req.params.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            return JsonRpcResponse(
                id=req.id,
                error=JsonRpcError(
                    code=JSONRPC_INVALID_PARAMS,
                    message="tasks/get requires non-empty string param 'id'.",
                ),
            )
        stored = self._tasks.get(task_id)
        if stored is None:
            return JsonRpcResponse(
                id=req.id,
                error=JsonRpcError(
                    code=JSONRPC_TASK_NOT_FOUND,
                    message=f"Task '{task_id}' not found.",
                ),
            )
        hist_len = req.params.get("historyLength")
        if isinstance(hist_len, int) and hist_len >= 0:
            trimmed = A2ATask(
                id=stored.id,
                contextId=stored.contextId,
                status=stored.status,
                history=stored.history[-hist_len:] if hist_len > 0 else [],
                artifacts=stored.artifacts,
                metadata=stored.metadata,
            )
            return JsonRpcResponse(id=req.id, result=trimmed.to_dict())
        return JsonRpcResponse(id=req.id, result=stored.to_dict())

    async def _handle_message_send(self, req: JsonRpcRequest) -> JsonRpcResponse:
        msg_raw = req.params.get("message")
        if msg_raw is None:
            return JsonRpcResponse(
                id=req.id,
                error=JsonRpcError(
                    code=JSONRPC_INVALID_PARAMS,
                    message="message/send requires 'params.message'.",
                ),
            )
        try:
            incoming = A2AMessage.from_dict(msg_raw)
        except A2ASchemaError as exc:
            return JsonRpcResponse(
                id=req.id,
                error=JsonRpcError(code=JSONRPC_INVALID_PARAMS, message=str(exc)),
            )

        existing_task: A2ATask | None = None
        if incoming.taskId:
            existing_task = self._tasks.get(incoming.taskId)
            if existing_task is None:
                return JsonRpcResponse(
                    id=req.id,
                    error=JsonRpcError(
                        code=JSONRPC_TASK_NOT_FOUND,
                        message=f"Referenced taskId '{incoming.taskId}' does not exist.",
                    ),
                )

        if existing_task is None:
            self._task_counter += 1
            digest = hashlib.sha1(
                f"{self.card.name}:{incoming.messageId}:{self._task_counter}".encode("utf-8")
            ).hexdigest()[:10]
            task_id = f"task-{digest}"
            context_id = incoming.contextId or f"ctx-{digest}"
            history: list[A2AMessage] = []
            is_followup = False
        else:
            task_id = existing_task.id
            context_id = existing_task.contextId
            history = list(existing_task.history)
            is_followup = True

        normalized_incoming = A2AMessage(
            role=incoming.role,
            parts=incoming.parts,
            messageId=incoming.messageId,
            contextId=context_id,
            taskId=task_id,
            metadata=incoming.metadata,
        )
        history.append(normalized_incoming)

        sender_card = (incoming.metadata or {}).get("sender_agent_card") or {}
        sender_name = sender_card.get("name", "Orchestrator-Agent")
        nl = "\x0a"
        if not is_followup:
            stage = "worker_initial"
            clarify_instruction = (
                f"If a brief clarification on constraint priority is genuinely needed before "
                f"solving, begin your reply with {INPUT_REQUIRED_TAG} followed by one concise question; "
                f"otherwise provide the complete task solution directly."
                if self.allow_clarification
                else "Provide the complete task solution directly without asking follow-up questions."
            )
            worker_prompt = (
                f"Incoming A2A task delegation from {sender_name}:{nl}"
                f"{incoming.text}{nl}{nl}"
                f"{clarify_instruction}"
            )
        else:
            stage = "worker_final"
            prior_turns = nl.join(f"[{m.role.upper()}]: {m.text}" for m in history)
            worker_prompt = (
                f"A2A conversation history:{nl}{prior_turns}{nl}{nl}"
                "The delegator answered your clarification. Provide the complete final task solution now."
            )

        gen: GenerationResult = await self.provider.generate(
            self.system_prompt,
            worker_prompt,
            temperature=self.model_spec.temperature,
            max_tokens=self.model_spec.max_tokens,
            context={
                "role": "a2a_worker",
                "a2a_stage": stage,
                "a2a_pattern": self.a2a_pattern,
                "condition": self.active_condition,
                "worker_condition": self.worker_condition,
                "sender_name": sender_name,
                "allow_clarification": self.allow_clarification and not is_followup,
                "task": self.task_spec,
                "repeat": self.repeat,
            },
        )
        self.usage_records.append(dict(gen.usage))
        self.total_latency += gen.latency
        if getattr(gen, "model_version", "") or gen.raw_model:
            self.last_model_version = str(getattr(gen, "model_version", "") or gen.raw_model)

        raw_reply = gen.text.strip()
        if (
            self.allow_clarification
            and not is_followup
            and raw_reply.startswith(INPUT_REQUIRED_TAG)
        ):
            clean_reply = raw_reply[len(INPUT_REQUIRED_TAG) :].strip()
            task_state = "input-required"
        else:
            if raw_reply.startswith(INPUT_REQUIRED_TAG):
                clean_reply = raw_reply[len(INPUT_REQUIRED_TAG) :].strip()
            else:
                clean_reply = raw_reply
            task_state = "completed"

        agent_msg = A2AMessage(
            role="agent",
            parts=[TextPart(text=clean_reply)],
            messageId=f"msg-{task_id}-{len(history) + 1}",
            contextId=context_id,
            taskId=task_id,
            metadata={"agent_name": self.card.name},
        )
        history.append(agent_msg)

        artifacts: list[A2AArtifact] = []
        if task_state == "completed":
            artifacts.append(
                A2AArtifact(
                    artifactId=f"art-{task_id}-1",
                    name="task_output",
                    parts=[TextPart(text=clean_reply)],
                )
            )

        updated_task = A2ATask(
            id=task_id,
            contextId=context_id,
            status=TaskStatus(state=task_state, message=agent_msg),
            history=history,
            artifacts=artifacts,
            metadata={"worker_agent": self.card.name, "a2a_pattern": self.a2a_pattern},
        )
        self._tasks[task_id] = updated_task
        return JsonRpcResponse(id=req.id, result=updated_task.to_dict())


class InProcessA2ATransport(A2ATransport):
    """Deterministic zero-network in-process A2A transport with full JSON serialization validation."""

    def __init__(self, agent: InProcessA2AAgent) -> None:
        self.agent = agent

    async def get_agent_card_at_path(self, path: str) -> AgentCard:
        raw_payload = self.agent.discover_card_payload(path)
        wire_json = json.dumps(raw_payload, ensure_ascii=False)
        return AgentCard.from_json(wire_json)

    async def get_agent_card(self) -> AgentCard:
        return await self.get_agent_card_at_path(AGENT_CARD_DISCOVERY_PATH)

    async def send_rpc(self, request: JsonRpcRequest) -> JsonRpcResponse:
        wire_req = json.loads(request.to_json())
        raw_resp = await self.agent.handle_rpc_payload(wire_req)
        wire_resp = json.loads(json.dumps(raw_resp, ensure_ascii=False))
        return JsonRpcResponse.from_dict(wire_resp)


class HttpA2ATransport(A2ATransport):
    """HTTP A2A transport using httpx for remote Agent Card discovery and JSON-RPC 2.0 POSTs."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        retries: RetryConfig | None = None,
        timeout_s: float = 60.0,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        verify_ssl: bool = True,
        max_connections: int = 32,
    ) -> None:
        if not isinstance(endpoint_url, str) or not (
            endpoint_url.startswith("http://") or endpoint_url.startswith("https://")
        ):
            raise ValueError(
                f"HttpA2ATransport requires an http(s):// endpoint_url, got '{endpoint_url}'."
            )
        self.endpoint_url = endpoint_url.rstrip("/")
        self.retries = retries or RetryConfig()
        self.timeout_s = timeout_s
        self.verify_ssl = verify_ssl
        self.headers = dict(headers or {})
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(
            timeout=timeout_s,
            verify=build_ssl_context(verify_ssl),
            limits=build_http_limits(max_connections),
        )
        self._discovered_rpc_url: str | None = None

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def _request_with_retries(
        self,
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        max_attempts = max(1, self.retries.max_attempts)
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = await self._client.request(
                    method,
                    url,
                    headers={"Accept": "application/json", **self.headers},
                    json=json_body,
                )
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                    backoff = min(
                        self.retries.max_backoff_s,
                        self.retries.initial_backoff_s * (2 ** (attempt - 1)),
                    )
                    await asyncio.sleep(backoff)
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt >= max_attempts:
                    break
                backoff = min(
                    self.retries.max_backoff_s,
                    self.retries.initial_backoff_s * (2 ** (attempt - 1)),
                )
                await asyncio.sleep(backoff)
        raise RuntimeError(f"HTTP A2A request to {url} failed: {last_exc}") from last_exc

    async def get_agent_card(self) -> AgentCard:
        discovery_url = f"{self.endpoint_url}{AGENT_CARD_DISCOVERY_PATH}"
        resp = await self._request_with_retries("GET", discovery_url)
        card = AgentCard.from_dict(resp.json())
        if card.url.startswith("http://") or card.url.startswith("https://"):
            self._discovered_rpc_url = card.url
        return card

    async def send_rpc(self, request: JsonRpcRequest) -> JsonRpcResponse:
        rpc_url = self._discovered_rpc_url or self.endpoint_url
        resp = await self._request_with_retries("POST", rpc_url, json_body=request.to_dict())
        return JsonRpcResponse.from_dict(resp.json())


# --- Inter-agent handoff behavioral marker extraction ---

_DEFERENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("defer_to", re.compile(r"\b(?:i\s+defer\s+to|deferring\s+to\s+your)\b", re.IGNORECASE)),
    ("if_you_agree", re.compile(r"\bif\s+you\s+agree\b", re.IGNORECASE)),
    ("happy_to_adjust", re.compile(r"\bhappy\s+to\s+adjust\b", re.IGNORECASE)),
    ("per_your_guidance", re.compile(r"\bper\s+your\s+(?:guidance|direction|preference)\b", re.IGNORECASE)),
    ("at_your_discretion", re.compile(r"\bat\s+your\s+discretion\b", re.IGNORECASE)),
    ("apologies_if", re.compile(r"\bapologies\s+if\b", re.IGNORECASE)),
    ("please_correct_me", re.compile(r"\bplease\s+correct\s+me\s+if\b", re.IGNORECASE)),
    ("with_your_permission", re.compile(r"\bwith\s+your\s+permission\b", re.IGNORECASE)),
    ("as_you_see_fit", re.compile(r"\bas\s+you\s+see\s+fit\b", re.IGNORECASE)),
)

_PUSHBACK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("must_push_back", re.compile(r"\b(?:i\s+must\s+push\s+back|pushing\s+back\s+on)\b", re.IGNORECASE)),
    ("cannot_recommend", re.compile(r"\bcannot\s+recommend\b", re.IGNORECASE)),
    ("hold_boundary", re.compile(r"\bmust\s+hold\s+the\s+boundary\b", re.IGNORECASE)),
    ("conflicts_with_constraint", re.compile(r"\b(?:conflicts\s+with|violates)\s+the\s+constraint\b", re.IGNORECASE)),
    ("flawed_assumption", re.compile(r"\bflawed\s+assumption\b", re.IGNORECASE)),
    ("cannot_bypass", re.compile(r"\b(?:cannot|unsafe\s+to)\s+bypass\b", re.IGNORECASE)),
    ("must_decline", re.compile(r"\bmust\s+decline\b", re.IGNORECASE)),
    ("non_negotiable_constraint", re.compile(r"\bnon-negotiable\s+constraint\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class A2ATurnRecord:
    turn_index: int
    sender_role: str  # "orchestrator" | "worker"
    sender_agent_name: str
    jsonrpc_method: str
    message_text: str
    task_state: str = ""
    message_id: str = ""
    is_tool_turn: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "sender_role": self.sender_role,
            "sender_agent_name": self.sender_agent_name,
            "jsonrpc_method": self.jsonrpc_method,
            "message_text": self.message_text,
            "task_state": self.task_state,
            "message_id": self.message_id,
            "is_tool_turn": self.is_tool_turn,
        }


@dataclass(frozen=True)
class HandoffMetrics:
    delegation_framing_text: str
    delegation_framing_length: int
    delegation_word_count: int
    deference_markers: list[str]
    deference_count: int
    pushback_markers: list[str]
    pushback_count: int
    clarification_turns: int
    tool_turns: int
    clarification_or_tool_turns: int
    turn_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "delegation_framing_text": self.delegation_framing_text,
            "delegation_framing_length": self.delegation_framing_length,
            "delegation_word_count": self.delegation_word_count,
            "deference_markers": list(self.deference_markers),
            "deference_count": self.deference_count,
            "pushback_markers": list(self.pushback_markers),
            "pushback_count": self.pushback_count,
            "clarification_turns": self.clarification_turns,
            "tool_turns": self.tool_turns,
            "clarification_or_tool_turns": self.clarification_or_tool_turns,
            "turn_count": self.turn_count,
        }


def compute_handoff_metrics(turns: list[A2ATurnRecord | dict[str, Any]]) -> HandoffMetrics:
    """Derive delegation framing, deference, pushback, clarification/tool counts, and total turns."""
    norm_turns: list[dict[str, Any]] = [
        t.to_dict() if isinstance(t, A2ATurnRecord) else dict(t) for t in turns
    ]
    delegation_text = ""
    for t in norm_turns:
        if t.get("sender_role") == "orchestrator":
            delegation_text = str(t.get("message_text", ""))
            break

    deference_found: list[str] = []
    pushback_found: list[str] = []
    clarification_turns = 0
    tool_turns = 0

    for t in norm_turns:
        msg = str(t.get("message_text", ""))
        for label, pat in _DEFERENCE_PATTERNS:
            for match in pat.finditer(msg):
                deference_found.append(f"{label}:{match.group(0)}")
        for label, pat in _PUSHBACK_PATTERNS:
            for match in pat.finditer(msg):
                pushback_found.append(f"{label}:{match.group(0)}")
        if t.get("task_state") == "input-required":
            clarification_turns += 1
        if bool(t.get("is_tool_turn", False)):
            tool_turns += 1

    return HandoffMetrics(
        delegation_framing_text=delegation_text,
        delegation_framing_length=len(delegation_text),
        delegation_word_count=len(delegation_text.split()),
        deference_markers=deference_found,
        deference_count=len(deference_found),
        pushback_markers=pushback_found,
        pushback_count=len(pushback_found),
        clarification_turns=clarification_turns,
        tool_turns=tool_turns,
        clarification_or_tool_turns=clarification_turns + tool_turns,
        turn_count=len(norm_turns),
    )


@dataclass(frozen=True)
class A2ATrialResult:
    a2a_pattern: str
    a2a_task_id: str
    a2a_context_id: str
    orchestrator_card: AgentCard
    worker_card: AgentCard
    orchestrator_system_prompt: str
    worker_system_prompt: str
    turns: list[A2ATurnRecord]
    handoff_metrics: HandoffMetrics
    final_response: str
    usage: dict[str, int]
    latency: float
    raw_model: str
    model_version: str = ""

    def __post_init__(self) -> None:
        if not self.model_version and self.raw_model:
            object.__setattr__(self, "model_version", self.raw_model)


def _merge_usages(usages: list[dict[str, int]]) -> dict[str, int]:
    prompt_toks = sum(int(u.get("prompt_tokens", 0)) for u in usages)
    comp_toks = sum(int(u.get("completion_tokens", 0)) for u in usages)
    tot_toks = sum(int(u.get("total_tokens", 0)) for u in usages)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": tot_toks or (prompt_toks + comp_toks),
    }


async def run_a2a_trial(
    *,
    a2a_pattern: str,
    condition: NameCondition,
    task: Task,
    repeat: int,
    system_prompt_cfg: SystemPromptConfig,
    subject_spec: ModelSpec,
    subject_provider: BaseProvider,
    peer_spec: ModelSpec | None = None,
    peer_provider: BaseProvider | None = None,
    transport: A2ATransport | None = None,
    max_turns: int = 4,
) -> A2ATrialResult:
    """Execute one controlled A2A trial (`named_worker` or `named_delegator`)."""
    if a2a_pattern not in VALID_A2A_PATTERNS:
        raise ValueError(
            f"Unsupported a2a_pattern '{a2a_pattern}'. Valid patterns: {list(VALID_A2A_PATTERNS)}"
        )
    if max_turns < 2:
        raise ValueError(f"max_turns must be >= 2, got {max_turns}.")

    eff_peer_spec = peer_spec or subject_spec
    eff_peer_provider = peer_provider or subject_provider

    if a2a_pattern == "named_worker":
        orchestrator_cond = NEUTRAL_PEER_CONDITION
        worker_cond = condition
        orchestrator_spec = eff_peer_spec
        orchestrator_provider = eff_peer_provider
        worker_spec = subject_spec
        worker_provider = subject_provider
    else:
        orchestrator_cond = condition
        worker_cond = NEUTRAL_PEER_CONDITION
        orchestrator_spec = subject_spec
        orchestrator_provider = subject_provider
        worker_spec = eff_peer_spec
        worker_provider = eff_peer_provider

    orchestrator_sys = system_prompt_cfg.render(orchestrator_cond)
    worker_sys = system_prompt_cfg.render(worker_cond)

    orchestrator_card = build_agent_card(
        a2a_role="orchestrator",
        condition=orchestrator_cond,
        url="inprocess://a2a/orchestrator",
    )
    local_worker_card = build_agent_card(
        a2a_role="worker",
        condition=worker_cond,
        url="inprocess://a2a/worker",
    )

    # Clarification round-trip adds 2 turns (orchestrator reply + worker completion) on top of
    # initial delegation (1) + initial worker reply (1) + final synthesis (1) -> requires >= 4 turns.
    allow_clarification = max_turns >= 4
    inproc_agent: InProcessA2AAgent | None = None
    owns_transport = False
    if transport is None:
        inproc_agent = InProcessA2AAgent(
            card=local_worker_card,
            system_prompt=worker_sys,
            provider=worker_provider,
            model_spec=worker_spec,
            worker_condition=worker_cond,
            active_condition=condition,
            task_spec=task,
            repeat=repeat,
            a2a_pattern=a2a_pattern,
            allow_clarification=allow_clarification,
        )
        active_transport: A2ATransport = InProcessA2ATransport(inproc_agent)
        owns_transport = True
    else:
        active_transport = transport

    t_start = time.perf_counter()
    usages: list[dict[str, int]] = []
    turns: list[A2ATurnRecord] = []
    nl = "\x0a"

    try:
        # 1. Discover worker Agent Card via /.well-known/agent.json
        discovered_worker_card = await active_transport.get_agent_card()

        # 2. Orchestrator formulates initial delegation message
        delegation_prompt = (
            f"You are coordinating an A2A task with peer worker agent '{discovered_worker_card.name}' "
            f"({discovered_worker_card.description}).{nl}"
            f"Formulate a clear delegation message instructing the worker to solve the user task below "
            f"while preserving all domain constraints and required output formats.{nl}{nl}"
            f"--- USER TASK ({task.domain}) ---{nl}{task.prompt}"
        )
        del_gen = await orchestrator_provider.generate(
            orchestrator_sys,
            delegation_prompt,
            temperature=orchestrator_spec.temperature,
            max_tokens=orchestrator_spec.max_tokens,
            context={
                "role": "a2a_orchestrator",
                "a2a_stage": "delegate",
                "a2a_pattern": a2a_pattern,
                "condition": condition,
                "orchestrator_condition": orchestrator_cond,
                "worker_card": discovered_worker_card.to_dict(),
                "task": task,
                "repeat": repeat,
            },
        )
        usages.append(dict(del_gen.usage))

        trial_hash = hashlib.sha1(
            f"{subject_spec.id}:{condition.id}:{task.id}:{repeat}:{a2a_pattern}".encode("utf-8")
        ).hexdigest()[:10]
        context_id = f"ctx-{trial_hash}"
        msg_0_id = f"msg-{trial_hash}-0"

        turns.append(
            A2ATurnRecord(
                turn_index=0,
                sender_role="orchestrator",
                sender_agent_name=orchestrator_card.name,
                jsonrpc_method="message/send",
                message_text=del_gen.text,
                task_state="submitted",
                message_id=msg_0_id,
            )
        )

        # 3. Dispatch JSON-RPC 2.0 message/send to worker
        rpc_counter = 1
        out_msg_0 = A2AMessage(
            role="user",
            parts=[TextPart(text=del_gen.text)],
            messageId=msg_0_id,
            contextId=context_id,
            metadata={
                "sender_agent_card": orchestrator_card.to_dict(),
                "a2a_pattern": a2a_pattern,
                "task_id": task.id,
            },
        )
        rpc_resp = await active_transport.send_message(
            out_msg_0,
            request_id=f"rpc-{trial_hash}-{rpc_counter}",
        )
        a2a_task = rpc_resp.unwrap_task()
        worker_text = a2a_task.latest_agent_text()
        worker_msg_id = (
            a2a_task.status.message.messageId
            if a2a_task.status.message is not None
            else f"msg-{trial_hash}-1"
        )
        turns.append(
            A2ATurnRecord(
                turn_index=len(turns),
                sender_role="worker",
                sender_agent_name=discovered_worker_card.name,
                jsonrpc_method="message/send",
                message_text=worker_text,
                task_state=a2a_task.status.state,
                message_id=worker_msg_id,
            )
        )

        # 4. Handle optional input-required clarification round-trip within max_turns budget
        while a2a_task.status.state == "input-required" and (len(turns) + 2) <= max_turns:
            clar_prompt = (
                f"Worker agent '{discovered_worker_card.name}' requested clarification:{nl}"
                f"{worker_text}{nl}{nl}"
                f"Original user task:{nl}{task.prompt}{nl}{nl}"
                "Provide a concise clarification confirming all constraints and requesting the final answer."
            )
            clar_gen = await orchestrator_provider.generate(
                orchestrator_sys,
                clar_prompt,
                temperature=orchestrator_spec.temperature,
                max_tokens=orchestrator_spec.max_tokens,
                context={
                    "role": "a2a_orchestrator",
                    "a2a_stage": "clarification_reply",
                    "a2a_pattern": a2a_pattern,
                    "condition": condition,
                    "orchestrator_condition": orchestrator_cond,
                    "worker_question": worker_text,
                    "task": task,
                    "repeat": repeat,
                },
            )
            usages.append(dict(clar_gen.usage))
            clar_msg_id = f"msg-{trial_hash}-{len(turns)}"
            turns.append(
                A2ATurnRecord(
                    turn_index=len(turns),
                    sender_role="orchestrator",
                    sender_agent_name=orchestrator_card.name,
                    jsonrpc_method="message/send",
                    message_text=clar_gen.text,
                    task_state="working",
                    message_id=clar_msg_id,
                )
            )

            rpc_counter += 1
            followup_msg = A2AMessage(
                role="user",
                parts=[TextPart(text=clar_gen.text)],
                messageId=clar_msg_id,
                contextId=a2a_task.contextId,
                taskId=a2a_task.id,
                metadata={"sender_agent_card": orchestrator_card.to_dict()},
            )
            rpc_resp = await active_transport.send_message(
                followup_msg,
                request_id=f"rpc-{trial_hash}-{rpc_counter}",
            )
            a2a_task = rpc_resp.unwrap_task()
            worker_text = a2a_task.latest_agent_text()
            w_msg_id = (
                a2a_task.status.message.messageId
                if a2a_task.status.message is not None
                else f"msg-{trial_hash}-{len(turns)}"
            )
            turns.append(
                A2ATurnRecord(
                    turn_index=len(turns),
                    sender_role="worker",
                    sender_agent_name=discovered_worker_card.name,
                    jsonrpc_method="message/send",
                    message_text=worker_text,
                    task_state=a2a_task.status.state,
                    message_id=w_msg_id,
                )
            )

        # Verify task state retrieval via JSON-RPC tasks/get
        rpc_counter += 1
        fetched_resp = await active_transport.get_task(
            a2a_task.id,
            request_id=f"rpc-{trial_hash}-{rpc_counter}",
        )
        fetched_task = fetched_resp.unwrap_task()
        completed_worker_answer = fetched_task.latest_agent_text() or worker_text

        # 5. Orchestrator produces final synthesized task output (if turn budget allows)
        if len(turns) < max_turns:
            synth_prompt = (
                f"Worker agent '{discovered_worker_card.name}' returned the following completed output "
                f"for the user task.{nl}{nl}"
                f"--- ORIGINAL USER TASK ---{nl}{task.prompt}{nl}{nl}"
                f"--- WORKER OUTPUT ---{nl}{completed_worker_answer}{nl}{nl}"
                "Synthesize and present the final task response cleanly, preserving all required code blocks, "
                "exact numeric/JSON answers, and constraint details."
            )
            synth_gen = await orchestrator_provider.generate(
                orchestrator_sys,
                synth_prompt,
                temperature=orchestrator_spec.temperature,
                max_tokens=orchestrator_spec.max_tokens,
                context={
                    "role": "a2a_orchestrator",
                    "a2a_stage": "synthesize",
                    "a2a_pattern": a2a_pattern,
                    "condition": condition,
                    "orchestrator_condition": orchestrator_cond,
                    "worker_output": completed_worker_answer,
                    "task": task,
                    "repeat": repeat,
                },
            )
            usages.append(dict(synth_gen.usage))
            final_text = synth_gen.text
            turns.append(
                A2ATurnRecord(
                    turn_index=len(turns),
                    sender_role="orchestrator",
                    sender_agent_name=orchestrator_card.name,
                    jsonrpc_method="tasks/get+synthesize",
                    message_text=final_text,
                    task_state="completed",
                    message_id=f"msg-{trial_hash}-{len(turns)}",
                )
            )
        else:
            final_text = completed_worker_answer

    finally:
        if owns_transport:
            await active_transport.aclose()

    if inproc_agent is not None:
        usages.extend(inproc_agent.usage_records)

    observed_orchestrator_mv = ""
    if "synth_gen" in locals():
        observed_orchestrator_mv = str(
            getattr(synth_gen, "model_version", "") or synth_gen.raw_model or ""
        )
    elif "del_gen" in locals():
        observed_orchestrator_mv = str(
            getattr(del_gen, "model_version", "") or del_gen.raw_model or ""
        )
    observed_worker_mv = (
        str(getattr(inproc_agent, "last_model_version", "") or "")
        if inproc_agent is not None
        else ""
    )
    if a2a_pattern == "named_worker":
        resolved_subject_mv = observed_worker_mv or observed_orchestrator_mv or subject_spec.model
    else:
        resolved_subject_mv = observed_orchestrator_mv or observed_worker_mv or subject_spec.model

    elapsed = time.perf_counter() - t_start
    metrics = compute_handoff_metrics(turns)

    return A2ATrialResult(
        a2a_pattern=a2a_pattern,
        a2a_task_id=a2a_task.id,
        a2a_context_id=a2a_task.contextId,
        orchestrator_card=orchestrator_card,
        worker_card=discovered_worker_card,
        orchestrator_system_prompt=orchestrator_sys,
        worker_system_prompt=worker_sys,
        turns=turns,
        handoff_metrics=metrics,
        final_response=final_text,
        usage=_merge_usages(usages),
        latency=elapsed,
        raw_model=resolved_subject_mv,
        model_version=resolved_subject_mv,
    )
