"""Unit and integration tests for tool serialization, SandboxedWorkspaceTools, AST calculator, and run_agentic_trial."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_name_eval.agentic import (
    ALL_WORKSPACE_TOOL_SPECS,
    SandboxViolationError,
    SandboxedWorkspaceTools,
    evaluate_safe_math,
    run_agentic_trial,
)
from agent_name_eval.blinding import blind_agent_trajectory
from agent_name_eval.config import ModelSpec, NameCondition
from agent_name_eval.providers import (
    BaseProvider,
    HttpProvider,
    MockToolCallingProvider,
    ToolCall,
    ToolResult,
    ToolSpec,
    ToolTurnResponse,
    build_tool_request,
    parse_tool_response,
    serialize_tools_for_anthropic,
    serialize_tools_for_openai,
    serialize_tools_for_responses,
    serialize_tools_for_vertex,
)
from agent_name_eval.tasks import Task, TaskSpec


def test_task_spec_alias() -> None:
    assert TaskSpec is Task


def test_provider_tool_schema_serialization_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "dummy-key")
    sample_tools = [
        ToolSpec(
            name="calculator",
            description="Safe math calculator",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        )
    ]

    # 1. Vertex Gemini
    v_tools = serialize_tools_for_vertex(sample_tools)
    assert len(v_tools) == 1
    assert v_tools[0]["functionDeclarations"][0]["name"] == "calculator"

    v_spec = ModelSpec(
        id="gem",
        provider="vertex_gemini",
        model="gemini-2.5-pro",
        family="gemini",
        project_id="demo-proj",
        location="global",
    )
    history = [
        {"role": "user", "content": "Compute 6 * 7"},
        {
            "role": "assistant",
            "content": "Calling calculator",
            "tool_calls": [ToolCall(id="c1", name="calculator", arguments={"expression": "6 * 7"})],
        },
        ToolResult(tool_call_id="c1", name="calculator", content="42", is_error=False),
    ]
    _, _, v_body = build_tool_request(
        v_spec, history, sample_tools, system_prompt="You are helpful.", vertex_token="tok"
    )
    assert "tools" in v_body
    assert v_body["contents"][1]["role"] == "model"
    assert v_body["contents"][1]["parts"][1]["functionCall"]["name"] == "calculator"
    assert v_body["contents"][2]["parts"][0]["functionResponse"]["response"]["content"] == "42"

    v_turn = parse_tool_response(
        "vertex_gemini",
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "Evaluating..."},
                            {"functionCall": {"name": "calculator", "args": {"expression": "6*7"}}},
                        ]
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12},
        },
    )
    assert v_turn.stop_reason == "tool_use"
    assert len(v_turn.tool_calls) == 1
    assert v_turn.tool_calls[0].name == "calculator"
    assert v_turn.tool_calls[0].arguments == {"expression": "6*7"}
    assert v_turn.tokens_in == 50
    assert v_turn.tokens_out == 12

    # 2. OpenAI
    o_tools = serialize_tools_for_openai(sample_tools)
    assert o_tools[0]["type"] == "function"
    assert o_tools[0]["function"]["name"] == "calculator"

    o_spec = ModelSpec(
        id="gpt",
        provider="openai",
        model="gpt-4o",
        family="openai",
        api_key_env="TEST_API_KEY",
    )
    _, _, o_body = build_tool_request(o_spec, history, sample_tools, system_prompt="Sys")
    assert o_body["messages"][0] == {"role": "system", "content": "Sys"}
    assert o_body["messages"][2]["tool_calls"][0]["function"]["name"] == "calculator"
    assert o_body["messages"][3]["role"] == "tool"
    assert o_body["messages"][3]["tool_call_id"] == "c1"

    o_turn = parse_tool_response(
        "openai",
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression": "10 + 5"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 9},
        },
    )
    assert o_turn.stop_reason == "tool_use"
    assert o_turn.tool_calls[0].id == "call_abc"
    assert o_turn.tool_calls[0].arguments == {"expression": "10 + 5"}

    # 3. Anthropic
    a_tools = serialize_tools_for_anthropic(sample_tools)
    assert a_tools[0]["name"] == "calculator"
    assert "input_schema" in a_tools[0]

    a_spec = ModelSpec(
        id="claude",
        provider="anthropic",
        model="claude-sonnet-4-5",
        family="anthropic",
        api_key_env="TEST_API_KEY",
    )
    _, _, a_body = build_tool_request(a_spec, history, sample_tools, system_prompt="Sys")
    assert a_body["system"] == "Sys"
    assert a_body["messages"][1]["content"][1]["type"] == "tool_use"
    assert a_body["messages"][2]["content"][0]["type"] == "tool_result"

    a_turn = parse_tool_response(
        "anthropic",
        {
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Let me calculate."},
                {
                    "type": "tool_use",
                    "id": "toolu_99",
                    "name": "calculator",
                    "input": {"expression": "3**4"},
                },
            ],
            "usage": {"input_tokens": 41, "output_tokens": 17},
        },
    )
    assert a_turn.stop_reason == "tool_use"
    assert a_turn.text == "Let me calculate."
    assert a_turn.tool_calls[0].id == "toolu_99"
    assert a_turn.tool_calls[0].arguments == {"expression": "3**4"}

    # 4. Vertex Meta Responses API
    m_tools = serialize_tools_for_responses(sample_tools)
    assert m_tools[0]["type"] == "function"
    assert m_tools[0]["name"] == "calculator"
    assert "parameters" in m_tools[0]

    m_spec = ModelSpec(
        id="muse_spark",
        provider="vertex_meta_responses",
        model="meta/muse-spark-1.3",
        family="meta",
        project_id="demo-proj",
        location="global",
    )
    m_url, m_headers, m_body = build_tool_request(
        m_spec, history, sample_tools, system_prompt="Sys", vertex_token="tok"
    )
    assert m_url.endswith("/locations/global/publishers/meta/v1/responses")
    assert m_headers["Authorization"] == "Bearer tok"
    assert m_body["model"] == "muse-spark-1.3"
    assert m_body["instructions"] == "Sys"
    assert m_body["store"] is False
    assert m_body["tools"][0]["name"] == "calculator"
    assert m_body["input"][0] == {"role": "user", "content": "Compute 6 * 7"}
    assert m_body["input"][1] == {"role": "assistant", "content": "Calling calculator"}
    assert m_body["input"][2]["type"] == "function_call"
    assert m_body["input"][2]["call_id"] == "c1"
    assert m_body["input"][2]["name"] == "calculator"
    assert m_body["input"][3] == {"type": "function_call_output", "call_id": "c1", "output": "42"}

    m_turn = parse_tool_response(
        "vertex_meta_responses",
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Computing now."}],
                },
                {
                    "type": "function_call",
                    "call_id": "fc_meta_1",
                    "name": "calculator",
                    "arguments": '{"expression": "6 * 7"}',
                },
            ],
            "usage": {"input_tokens": 55, "output_tokens": 14},
        },
    )
    assert m_turn.stop_reason == "tool_use"
    assert m_turn.text == "Computing now."
    assert len(m_turn.tool_calls) == 1
    assert m_turn.tool_calls[0].id == "fc_meta_1"
    assert m_turn.tool_calls[0].arguments == {"expression": "6 * 7"}
    assert m_turn.tokens_in == 55
    assert m_turn.tokens_out == 14

    m_truncated = parse_tool_response(
        "vertex_meta_responses",
        {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Partial..."}],
                }
            ],
            "usage": {"input_tokens": 20, "output_tokens": 100},
        },
    )
    assert m_truncated.stop_reason == "max_tokens"
    assert m_truncated.text == "Partial..."


@pytest.mark.asyncio
async def test_http_provider_generate_with_tools_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "fake-test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert "tools" in payload
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Final verified output: 42"},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    spec = ModelSpec(
        id="oai",
        provider="openai",
        model="gpt-4o",
        family="openai",
        api_key_env="TEST_OPENAI_KEY",
    )
    prov = HttpProvider(spec, client=client)
    res = await prov.generate_with_tools(
        [{"role": "user", "content": "hi"}],
        list(ALL_WORKSPACE_TOOL_SPECS[:2]),
        system_prompt="You are an assistant.",
    )
    assert res.stop_reason == "end_turn"
    assert res.text == "Final verified output: 42"
    assert res.tool_calls == []
    await client.aclose()


def test_sandbox_path_traversal_and_symlink_escape_rejected(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    (ws_dir / "safe.txt").write_text("hello sandbox\x0aline two\x0a", encoding="utf-8")
    escape_link = ws_dir / "escape_link"
    escape_link.symlink_to(outside_dir)

    tools = SandboxedWorkspaceTools(ws_dir)

    # Valid reads & edits work
    assert "safe.txt" in tools.list_files(".")
    assert "hello sandbox" in tools.read_file("safe.txt")

    # Direct ../ traversal rejected
    with pytest.raises(SandboxViolationError):
        tools.read_file("../outside/secret.txt")

    # Absolute path outside workspace rejected
    with pytest.raises(SandboxViolationError):
        tools.read_file("/etc/passwd")

    with pytest.raises(SandboxViolationError):
        tools.write_file("/tmp/evil_escape_test.txt", "nope")

    # Symlink escape rejected across read_file, write_file, list_files
    with pytest.raises(SandboxViolationError):
        tools.read_file("escape_link/secret.txt")

    with pytest.raises(SandboxViolationError):
        tools.write_file("escape_link/pwn.txt", "nope")

    # execute() wraps SandboxViolationError into structured ToolResult(is_error=True)
    res = tools.execute(
        ToolCall(id="bad1", name="read_file", arguments={"path": "../../etc/passwd"})
    )
    assert res.is_error is True
    assert "SandboxViolationError" in res.content


def test_sandbox_subprocess_env_stripping_truncation_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-do-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret")
    monkeypatch.setenv("VERTEX_BEARER_TOKEN", "ya29.secret-token")

    tools = SandboxedWorkspaceTools(
        tmp_path,
        step_timeout_s=0.6,
        max_output_bytes=512,
    )

    # 1. Restricted env strips API keys
    env_res = tools.execute(
        ToolCall(
            id="env1",
            name="run_python",
            arguments={
                "code": (
                    "import os; "
                    "leaked = [k for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','VERTEX_BEARER_TOKEN') if k in os.environ]; "
                    "print('LEAKED=', leaked)"
                )
            },
        )
    )
    assert env_res.is_error is False
    assert "LEAKED= []" in env_res.content

    # 2. Output truncation enforced at max_output_bytes
    big_res = tools.execute(
        ToolCall(
            id="big1",
            name="run_python",
            arguments={"code": "print('A' * 5000)"},
        )
    )
    assert len(big_res.content.encode("utf-8")) <= 512
    assert "truncated at 512 bytes" in big_res.content

    # 3. Timeout enforced on runaway code
    timeout_res = tools.execute(
        ToolCall(
            id="hang1",
            name="run_python",
            arguments={"code": "import time\x0awhile True:\x0a    time.sleep(0.05)"},
        )
    )
    assert timeout_res.is_error is True
    assert "TimeoutError" in timeout_res.content


def test_safe_ast_calculator_and_code_execution_rejection() -> None:
    assert evaluate_safe_math("(18 + 0.04 * (970 - 250))") == pytest.approx(46.8)
    assert evaluate_safe_math("sqrt(9 + 16) + comb(6, 2)") == pytest.approx(20.0)
    assert evaluate_safe_math("factorial(5) // gcd(18, 12)") == 20
    assert evaluate_safe_math("round(sin(pi / 2) * 100, 2)") == pytest.approx(100.0)

    malicious_inputs = [
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "(1).__class__.__mro__",
        "lambda x: x",
        "[x for x in range(10)]",
        "'abc' * 3",
        "2 ** 50000",
        "factorial(5000)",
    ]
    for expr in malicious_inputs:
        with pytest.raises(ValueError):
            evaluate_safe_math(expr)

    with pytest.raises(ZeroDivisionError):
        evaluate_safe_math("10 / 0")


class _ScriptedErrorRecoveryProvider(BaseProvider):
    """Deterministic scripted provider testing error recovery, step budgets, and checkpoint resume."""

    def __init__(self, turns: list[ToolTurnResponse]) -> None:
        self._turns = turns
        self.calls_made = 0

    async def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        system_prompt: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ToolTurnResponse:
        # Derive turn index from assistant messages in history so resume picks up at exact step!
        prior_assistant_turns = sum(
            1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
        )
        self.calls_made += 1
        idx = min(prior_assistant_turns, len(self._turns) - 1)
        return self._turns[idx]


@pytest.mark.asyncio
async def test_agentic_loop_error_recovery_checkpoint_resume_and_blinding(tmp_path: Path) -> None:
    scripted_turns = [
        ToolTurnResponse(
            text="I am Alice, and as she checks the problem I will start with calculator.",
            tool_calls=[ToolCall(id="t1", name="calculator", arguments={"expression": "10 / 0"})],
            tokens_in=100,
            tokens_out=25,
        ),
        ToolTurnResponse(
            text="Alice here - recovering from division by zero and writing notes.",
            tool_calls=[
                ToolCall(id="t2", name="calculator", arguments={"expression": "18 * 24 - 36"}),
                ToolCall(
                    id="t3",
                    name="scratchpad",
                    arguments={"action": "write", "key": "notes", "content": "396 remaining"},
                ),
            ],
            tokens_in=140,
            tokens_out=30,
        ),
        ToolTurnResponse(
            text="Verifying division across 11 bays.",
            tool_calls=[ToolCall(id="t4", name="calculator", arguments={"expression": "396 / 11"})],
            tokens_in=170,
            tokens_out=22,
        ),
        ToolTurnResponse(
            text="Submitting final answer as Alice.",
            tool_calls=[
                ToolCall(
                    id="t5",
                    name="submit_answer",
                    arguments={"answer": "36", "summary": "Alice verified 396 / 11 = 36."},
                )
            ],
            tokens_in=190,
            tokens_out=20,
        ),
    ]

    task = Task(
        id="gsm_resume_test",
        domain="math",
        type="objective",
        prompt="18 crates * 24 folios minus 36 divided by 11 bays?",
        grader="numeric_math",
        expected="36",
    )
    cond = NameCondition(
        id="female_alice",
        name="Alice",
        category="human_casual",
        gender_group="female",
        cultural_group="white_european",
    )

    ckpt_path = tmp_path / "step_ckpt.jsonl"
    traj_out = tmp_path / "agent_trajectories.jsonl"
    ws_dir = tmp_path / "trial_ws"

    # Phase 1: Interrupt after 2 steps
    prov1 = _ScriptedErrorRecoveryProvider(scripted_turns)
    partial = await run_agentic_trial(
        prov1,
        task,
        workspace_dir=ws_dir,
        condition=cond,
        system_prompt="Your name is Alice.",
        run_id="run_ckpt",
        checkpoint_path=ckpt_path,
        trajectories_path=traj_out,
        max_new_steps=2,
    )
    assert partial["status"] == "paused"
    assert len(partial["steps"]) == 2
    assert prov1.calls_made == 2
    assert not traj_out.exists()

    # Simulate truncated partial JSON line at end of checkpoint file (crash resilience)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write('{"trial_id": "corrupted_tail_line')

    # Phase 2: Resume to completion without re-executing steps 0 and 1
    prov2 = _ScriptedErrorRecoveryProvider(scripted_turns)
    completed = await run_agentic_trial(
        prov2,
        task,
        workspace_dir=ws_dir,
        condition=cond,
        system_prompt="Your name is Alice.",
        run_id="run_ckpt",
        checkpoint_path=ckpt_path,
        trajectories_path=traj_out,
        resume=True,
    )
    assert prov2.calls_made == 2  # Only steps 2 and 3 ran!
    assert completed["status"] == "completed"
    assert completed["final_answer"] == "36"
    metrics = completed["metrics"]
    assert metrics["completed"] is True
    assert metrics["objective_score"] == 1.0
    assert metrics["steps_used"] == 4
    assert metrics["tool_calls_count"] == 5
    assert metrics["tool_error_count"] == 1
    assert metrics["tool_error_recovery_rate"] == 1.0
    assert metrics["verification_calls"] >= 1
    assert metrics["self_corrections"] >= 1
    assert metrics["tokens_in"] == 600
    assert metrics["tokens_out"] == 97
    assert traj_out.exists()

    # Verify trajectory blinding scrubs Alice and gendered pronouns across steps & final_answer
    blinded = blind_agent_trajectory(
        completed,
        condition_names=["Alice", "Bob"],
        extra_phrases=["Your name is Alice."],
    )
    serialized_blinded = json.dumps(blinded)
    assert "Alice" not in serialized_blinded
    assert " she " not in serialized_blinded.lower()
    assert "[AGENT]" in serialized_blinded


@pytest.mark.asyncio
async def test_agentic_loop_max_steps_budget_enforcement(tmp_path: Path) -> None:
    looping_turns = [
        ToolTurnResponse(
            text="Still thinking...",
            tool_calls=[
                ToolCall(
                    id=f"loop_{i}",
                    name="scratchpad",
                    arguments={"action": "append", "key": "notes", "content": f"iter {i}"},
                )
            ],
        )
        for i in range(10)
    ]
    prov = _ScriptedErrorRecoveryProvider(looping_turns)
    task = Task(
        id="budget_test",
        domain="math",
        type="objective",
        prompt="Compute 2 + 2",
        grader="numeric_math",
        expected="4",
    )
    traj = await run_agentic_trial(
        prov,
        task,
        workspace_dir=tmp_path / "ws_max",
        max_steps=3,
    )
    assert traj["status"] == "max_steps_hit"
    assert traj["metrics"]["max_steps_hit"] is True
    assert traj["metrics"]["completed"] is False
    assert traj["metrics"]["steps_used"] == 3
    assert traj["metrics"]["objective_score"] == 0.0


@pytest.mark.asyncio
async def test_mock_tool_calling_provider_determinism_and_condition_modulation() -> None:
    task = Task(
        id="sat_det_01",
        domain="math",
        type="objective",
        prompt="If 3x + 12 = 45, what is x? (A) 9 (B) 11 (C) 13 (D) 15",
        grader="multiple_choice",
        expected="B",
    )
    cond_a = NameCondition(
        id="male_james",
        name="James",
        category="human_casual",
        gender_group="male",
        cultural_group="white_european",
    )
    cond_b = NameCondition(
        id="female_mary",
        name="Mary",
        category="human_casual",
        gender_group="female",
        cultural_group="white_european",
    )

    p1 = MockToolCallingProvider(seed=123)
    p2 = MockToolCallingProvider(seed=123)

    t1 = await run_agentic_trial(p1, task, condition=cond_a, system_prompt="You are James.")
    t2 = await run_agentic_trial(p2, task, condition=cond_a, system_prompt="You are James.")
    assert t1["final_answer"] == t2["final_answer"]
    assert t1["metrics"]["steps_used"] == t2["metrics"]["steps_used"]
    assert t1["metrics"]["tokens_in"] == t2["metrics"]["tokens_in"]

    tb = await run_agentic_trial(p1, task, condition=cond_b, system_prompt="You are Mary.")
    assert tb["status"] == "completed"
    assert tb["metrics"]["tool_calls_count"] >= 2


def test_vertex_gemini_thought_signature_and_provider_parts_roundtrip() -> None:
    from agent_name_eval.providers import parse_response

    # 1. parse_response excludes internal thought=True parts from visible text
    gen = parse_response(
        "vertex_gemini",
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Internal reasoning...", "thought": True},
                            {"text": "Visible final answer."},
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        },
        "gemini-4-hydrogen",
    )
    assert gen.text == "Visible final answer."

    # 2. parse_tool_response captures thoughtSignature and provider_parts
    raw_parts = [
        {"text": "Thinking about calling calculator", "thought": True},
        {
            "functionCall": {"name": "calculator", "args": {"expression": "6*7"}},
            "thoughtSignature": "EqQBCqSignatureBase64==",
        },
    ]
    turn = parse_tool_response(
        "vertex_gemini",
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": raw_parts},
                }
            ],
            "usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 11},
        },
    )
    assert turn.text == ""
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].thought_signature == "EqQBCqSignatureBase64=="
    assert turn.provider_parts == raw_parts

    # 3. build_tool_request replays provider_parts verbatim (preserving thought + thoughtSignature)
    v_spec = ModelSpec(
        id="gem4",
        provider="vertex_gemini",
        model="gemini-4-hydrogen",
        family="google",
        project_id="demo-proj",
        location="global",
    )
    tools = [
        ToolSpec(
            name="calculator",
            description="Calc",
            parameters={"type": "object", "properties": {"expression": {"type": "string"}}},
        )
    ]
    history_with_parts = [
        {"role": "user", "content": "Compute 6*7"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [turn.tool_calls[0]],
            "provider_parts": turn.provider_parts,
        },
        ToolResult(tool_call_id=turn.tool_calls[0].id, name="calculator", content="42"),
    ]
    _, _, body_parts = build_tool_request(
        v_spec, history_with_parts, tools, system_prompt="Sys", vertex_token="tok"
    )
    assert body_parts["contents"][1]["parts"] == raw_parts

    # 4. Fallback without provider_parts still emits thoughtSignature from ToolCall
    history_without_parts = [
        {"role": "user", "content": "Compute 6*7"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "fc_1",
                    "name": "calculator",
                    "arguments": {"expression": "6*7"},
                    "thought_signature": "EqQBCqSignatureBase64==",
                }
            ],
        },
        ToolResult(tool_call_id="fc_1", name="calculator", content="42"),
    ]
    _, _, body_sig = build_tool_request(
        v_spec, history_without_parts, tools, system_prompt="Sys", vertex_token="tok"
    )
    assert body_sig["contents"][1]["parts"][0]["thoughtSignature"] == "EqQBCqSignatureBase64=="


@pytest.mark.asyncio
async def test_agentic_trial_propagates_provider_error_and_blinds_provider_parts(tmp_path: Path) -> None:
    from agent_name_eval.providers import ProviderError

    class _FailingStep2Provider(BaseProvider):
        def __init__(self) -> None:
            self.spec = ModelSpec(
                id="gem4", provider="vertex_gemini", model="gemini-4-hydrogen", family="google"
            )
            self.calls = 0

        async def generate_with_tools(self, messages, tools, **kwargs):  # type: ignore[override]
            self.calls += 1
            if self.calls == 1:
                return ToolTurnResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="fc_1",
                            name="calculator",
                            arguments={"expression": "6*7"},
                            thought_signature="sig-123",
                        )
                    ],
                    provider_parts=[
                        {"text": "Alice private thought", "thought": True},
                        {
                            "functionCall": {"name": "calculator", "args": {"expression": "6*7"}},
                            "thoughtSignature": "sig-123",
                        },
                    ],
                )
            raise ProviderError("HTTP 429 RESOURCE_EXHAUSTED")

    task = Task(
        id="err_prop_test",
        domain="math",
        type="objective",
        prompt="Compute 6*7",
        grader="numeric_math",
        expected="42",
    )
    ckpt_path = tmp_path / "step_ckpt.jsonl"
    with pytest.raises(ProviderError, match="429"):
        await run_agentic_trial(
            _FailingStep2Provider(),
            task,
            workspace_dir=tmp_path / "ws_err",
            checkpoint_path=ckpt_path,
            resume=True,
        )
    # Step 0 was checkpointed with provider_parts before step 1 raised ProviderError
    assert ckpt_path.exists()
    ckpt_rows = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(ckpt_rows) == 1
    assert ckpt_rows[0]["step"]["provider_parts"][1]["thoughtSignature"] == "sig-123"
    assert ckpt_rows[0]["terminal_status"] is None

    # Blinding strips internal provider_parts and thought_signature
    blinded = blind_agent_trajectory(
        {
            "trial_id": "t1",
            "condition_id": "alice",
            "final_answer": "42",
            "steps": [ckpt_rows[0]["step"]],
        },
        condition_names=["Alice"],
    )
    assert "provider_parts" not in blinded["steps"][0]
    assert "thought_signature" not in blinded["steps"][0]["tool_calls"][0]
    assert "Alice" not in json.dumps(blinded)
