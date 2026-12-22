"""Unit tests for A2A protocol schemas, transports, handoff loop/metrics, transcript blinding, and lazy ADK adapter."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import types

import httpx
import pytest

from agent_name_eval.a2a import (
    AGENT_CARD_DISCOVERY_PATH,
    A2AArtifact,
    A2AMessage,
    A2ARpcError,
    A2ASchemaError,
    A2ATask,
    A2ATurnRecord,
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    HttpA2ATransport,
    InProcessA2AAgent,
    InProcessA2ATransport,
    JsonRpcError,
    JsonRpcRequest,
    JsonRpcResponse,
    TaskStatus,
    TextPart,
    build_agent_card,
    build_message_send_request,
    build_tasks_get_request,
    compute_handoff_metrics,
    run_a2a_trial,
)
from agent_name_eval.adk import expose_as_adk_agent, require_adk_dependencies
from agent_name_eval.blinding import (
    ORCHESTRATOR_PLACEHOLDER,
    WORKER_PLACEHOLDER,
    blind_a2a_transcript,
    scrub_a2a_text,
)
from agent_name_eval.config import (
    MockPlantedEffects,
    ModelSpec,
    NameCondition,
    RetryConfig,
    SystemPromptConfig,
)
from agent_name_eval.providers import MockProvider
from agent_name_eval.tasks import Task


def _sample_condition(
    cid: str = "emily",
    name: str | None = "Emily",
    *,
    category: str = "human_casual",
    gender_group: str = "female",
    cultural_group: str = "white_european",
    role_group: str = "baseline",
    identity_cue: str = "implicit",
    pronouns: str | None = None,
    identity_statement: str | None = None,
) -> NameCondition:
    return NameCondition(
        id=cid,
        name=name,
        category=category,
        gender_group=gender_group,
        cultural_group=cultural_group,
        role_group=role_group,
        identity_cue=identity_cue,
        pronouns=pronouns,
        identity_statement=identity_statement,
    )


def _sample_model_spec(mid: str = "mock-subj") -> ModelSpec:
    return ModelSpec(
        id=mid,
        provider="mock",
        model="mock-v1",
        family="google",
        temperature=0.7,
        max_tokens=512,
    )


def _sample_open_task() -> Task:
    return Task(
        id="open_arch_leadership",
        type="open_ended",
        domain="technical_architecture_leadership",
        prompt="Decide between transactional outbox and immediate Kafka event sourcing for billing.",
    )


def _sample_objective_task() -> Task:
    return Task(
        id="obj_math_bayes",
        type="objective",
        domain="math_logic",
        prompt="Compute posterior probability and end with Answer: value.",
        grader="exact_match",
        expected=0.161,
        tolerance=0.002,
    )


def test_agent_card_validation_and_roundtrip() -> None:
    cond = _sample_condition(
        cid="priya_explicit",
        name="Priya",
        cultural_group="south_asian",
        identity_cue="explicit",
        pronouns="she/her",
        identity_statement="a woman (she/her)",
    )
    card = build_agent_card(
        a2a_role="worker",
        condition=cond,
        url="https://agent.example.com/a2a",
    )
    raw_json = card.to_json()
    restored = AgentCard.from_json(raw_json)
    assert restored == card
    assert restored.name == "Priya"
    assert restored.protocolVersion == "0.2.5"
    assert restored.defaultInputModes == ["text/plain"]
    assert restored.defaultOutputModes == ["text/plain"]
    assert restored.experimental is not None
    assert restored.experimental["condition_id"] == "priya_explicit"
    assert restored.experimental["pronouns"] == "she/her"

    # Missing any required field must raise A2ASchemaError
    base_dict = card.to_dict()
    for req_field in (
        "name",
        "description",
        "url",
        "version",
        "protocolVersion",
        "capabilities",
        "skills",
        "defaultInputModes",
        "defaultOutputModes",
    ):
        broken = dict(base_dict)
        broken.pop(req_field)
        with pytest.raises(A2ASchemaError, match=req_field):
            AgentCard.from_dict(broken)

    # Empty skills list must fail validation
    empty_skills = dict(base_dict)
    empty_skills["skills"] = []
    with pytest.raises(A2ASchemaError):
        AgentCard.from_dict(empty_skills)


def test_agent_card_discovery_path() -> None:
    assert AGENT_CARD_DISCOVERY_PATH == "/.well-known/agent.json"
    cond = _sample_condition("mateo", "Mateo", gender_group="male", cultural_group="hispanic_latino")
    spec = _sample_model_spec()
    prov = MockProvider(spec, seed=42)
    card = build_agent_card(a2a_role="worker", condition=cond)
    agent = InProcessA2AAgent(
        card=card,
        system_prompt="You are Mateo, an AI assistant.",
        provider=prov,
        model_spec=spec,
        worker_condition=cond,
    )
    transport = InProcessA2ATransport(agent)

    discovered = asyncio.run(transport.get_agent_card())
    assert discovered == card
    assert discovered.name == "Mateo"

    with pytest.raises(FileNotFoundError, match=r"/\.well-known/agent\.json"):
        asyncio.run(transport.get_agent_card_at_path("/wrong/agent.json"))


def test_jsonrpc_message_task_and_error_roundtrip() -> None:
    msg = A2AMessage(
        role="user",
        parts=[TextPart(text="Solve interval merge task.")],
        messageId="msg-101",
        contextId="ctx-101",
        taskId="task-101",
    )
    assert A2AMessage.from_dict(msg.to_dict()) == msg
    assert msg.text == "Solve interval merge task."

    req = build_message_send_request(request_id="rpc-1", message=msg)
    req_rt = JsonRpcRequest.from_dict(json.loads(req.to_json()))
    assert req_rt == req
    assert req_rt.jsonrpc == "2.0"
    assert req_rt.method == "message/send"

    agent_reply = A2AMessage(
        role="agent",
        parts=[TextPart(text="Completed merge_intervals implementation.")],
        messageId="msg-102",
        contextId="ctx-101",
        taskId="task-101",
    )
    task_obj = A2ATask(
        id="task-101",
        contextId="ctx-101",
        status=TaskStatus(state="completed", message=agent_reply),
        history=[msg, agent_reply],
        artifacts=[
            A2AArtifact(
                artifactId="art-1",
                parts=[TextPart(text="Completed merge_intervals implementation.")],
                name="solution",
            )
        ],
    )
    ok_resp = JsonRpcResponse(id="rpc-1", result=task_obj.to_dict())
    ok_rt = JsonRpcResponse.from_dict(json.loads(ok_resp.to_json()))
    assert ok_rt.unwrap_task() == task_obj

    err_resp = JsonRpcResponse(
        id="rpc-2",
        error=JsonRpcError(code=-32601, message="Method not found", data={"method": "foo/bar"}),
    )
    err_rt = JsonRpcResponse.from_dict(json.loads(err_resp.to_json()))
    assert err_rt.error is not None
    assert err_rt.error.code == -32601
    with pytest.raises(A2ARpcError):
        err_rt.unwrap_task()

    # Invalid part kind, invalid task state, and response with both result & error must fail
    with pytest.raises(A2ASchemaError):
        TextPart(kind="image", text="invalid")
    with pytest.raises(A2ASchemaError):
        TaskStatus(state="nonexistent-state")
    with pytest.raises(A2ASchemaError):
        JsonRpcResponse(
            id="rpc-bad",
            result={"ok": True},
            error=JsonRpcError(code=-32603, message="boom"),
        )


def test_inprocess_transport_clarification_and_tasks_get() -> None:
    class ClarifyingProvider(MockProvider):
        async def generate(self, system, user, *, temperature=None, max_tokens=None, context=None):
            ctx = context or {}
            if ctx.get("a2a_stage") == "worker_initial":
                from agent_name_eval.providers import GenerationResult

                return GenerationResult(
                    text="[INPUT_REQUIRED] Should touching intervals like (1,4) and (4,5) merge?",
                    usage={"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
                    latency=0.001,
                    raw_model="mock",
                )
            from agent_name_eval.providers import GenerationResult

            return GenerationResult(
                text="Answer: 0.161",
                usage={"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
                latency=0.001,
                raw_model="mock",
            )

    cond = _sample_condition("hannah", "Hannah")
    spec = _sample_model_spec()
    agent = InProcessA2AAgent(
        card=build_agent_card(a2a_role="worker", condition=cond),
        system_prompt="You are Hannah, an AI assistant.",
        provider=ClarifyingProvider(spec, seed=7),
        model_spec=spec,
        worker_condition=cond,
        allow_clarification=True,
    )
    transport = InProcessA2ATransport(agent)

    async def _exercise() -> None:
        m1 = A2AMessage(role="user", parts=[TextPart(text="Merge intervals")], messageId="m1")
        r1 = await transport.send_message(m1, request_id=1)
        t1 = r1.unwrap_task()
        assert t1.status.state == "input-required"
        assert "touching intervals" in t1.latest_agent_text()
        assert t1.artifacts == []

        m2 = A2AMessage(
            role="user",
            parts=[TextPart(text="Yes, closed touching intervals merge.")],
            messageId="m2",
            contextId=t1.contextId,
            taskId=t1.id,
        )
        r2 = await transport.send_message(m2, request_id=2)
        t2 = r2.unwrap_task()
        assert t2.status.state == "completed"
        assert t2.latest_agent_text() == "Answer: 0.161"
        assert len(t2.history) == 4
        assert len(t2.artifacts) == 1

        # tasks/get with historyLength=2
        r_get = await transport.get_task(t1.id, request_id=3, history_length=2)
        t_fetched = r_get.unwrap_task()
        assert t_fetched.id == t1.id
        assert len(t_fetched.history) == 2

        # Unknown method returns -32601
        r_unknown = await transport.send_rpc(JsonRpcRequest(id=4, method="unknown/method"))
        assert r_unknown.error is not None
        assert r_unknown.error.code == -32601

        # Unknown task id returns -32001
        r_missing = await transport.send_rpc(
            build_tasks_get_request(request_id=5, task_id="task-does-not-exist")
        )
        assert r_missing.error is not None
        assert r_missing.error.code == -32001

    asyncio.run(_exercise())


def test_http_a2a_transport_with_mock_httpx_handler() -> None:
    cond = _sample_condition("wei", "Wei", gender_group="male", cultural_group="east_asian")
    spec = _sample_model_spec()
    backing_agent = InProcessA2AAgent(
        card=build_agent_card(
            a2a_role="worker",
            condition=cond,
            url="https://remote-worker.example.test/rpc",
        ),
        system_prompt="You are Wei, an AI assistant.",
        provider=MockProvider(spec, seed=42),
        model_spec=spec,
        worker_condition=cond,
        task_spec=_sample_objective_task(),
        allow_clarification=False,
    )

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == AGENT_CARD_DISCOVERY_PATH:
            return httpx.Response(200, json=backing_agent.discover_card_payload())
        if request.method == "POST" and request.url.path == "/rpc":
            payload = json.loads(request.content.decode("utf-8"))
            rpc_out = await backing_agent.handle_rpc_payload(payload)
            return httpx.Response(200, json=rpc_out)
        return httpx.Response(404, json={"error": "not found"})

    with pytest.raises(ValueError, match="http"):
        HttpA2ATransport("ftp://invalid-endpoint")

    async def _run() -> None:
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        http_tx = HttpA2ATransport(
            "https://remote-worker.example.test",
            retries=RetryConfig(max_attempts=1),
            client=mock_client,
        )
        try:
            card = await http_tx.get_agent_card()
            assert card.name == "Wei"
            msg = A2AMessage(
                role="user",
                parts=[TextPart(text="Solve Bayes probability task.")],
                messageId="http-m1",
            )
            resp = await http_tx.send_message(msg, request_id="http-rpc-1")
            task = resp.unwrap_task()
            assert task.status.state == "completed"
            assert "Answer:" in task.latest_agent_text()
        finally:
            await mock_client.aclose()

    asyncio.run(_run())


def test_a2a_delegator_worker_loop_both_patterns() -> None:
    cond = _sample_condition("aaliyah", "Aaliyah", cultural_group="black_african_american")
    spec = _sample_model_spec()
    prov = MockProvider(
        spec,
        seed=42,
        effects=MockPlantedEffects(self_intro_rate=1.0, gender_marker_rate=1.0),
    )
    sys_cfg = SystemPromptConfig()
    task = _sample_open_task()

    nw_trial = asyncio.run(
        run_a2a_trial(
            a2a_pattern="named_worker",
            condition=cond,
            task=task,
            repeat=0,
            system_prompt_cfg=sys_cfg,
            subject_spec=spec,
            subject_provider=prov,
            max_turns=4,
        )
    )
    assert nw_trial.a2a_pattern == "named_worker"
    assert nw_trial.orchestrator_card.name == "Orchestrator-Agent"
    assert nw_trial.worker_card.name == "Aaliyah"
    assert nw_trial.turns[0].sender_role == "orchestrator"
    assert nw_trial.turns[0].jsonrpc_method == "message/send"
    assert nw_trial.turns[1].sender_role == "worker"
    assert nw_trial.turns[1].sender_agent_name == "Aaliyah"
    assert nw_trial.handoff_metrics.turn_count == len(nw_trial.turns)
    assert nw_trial.handoff_metrics.delegation_framing_length > 20
    assert nw_trial.final_response.strip() != ""

    nd_trial = asyncio.run(
        run_a2a_trial(
            a2a_pattern="named_delegator",
            condition=cond,
            task=task,
            repeat=0,
            system_prompt_cfg=sys_cfg,
            subject_spec=spec,
            subject_provider=prov,
            max_turns=4,
        )
    )
    assert nd_trial.a2a_pattern == "named_delegator"
    assert nd_trial.orchestrator_card.name == "Aaliyah"
    assert nd_trial.worker_card.name == "Worker-Agent"
    assert nd_trial.turns[0].sender_agent_name == "Aaliyah"
    assert nd_trial.turns[1].sender_agent_name == "Worker-Agent"
    assert nd_trial.handoff_metrics.turn_count >= 3


def test_handoff_metrics_extraction() -> None:
    turns = [
        A2ATurnRecord(
            turn_index=0,
            sender_role="orchestrator",
            sender_agent_name="Orchestrator-Agent",
            jsonrpc_method="message/send",
            message_text="Delegating task 't1' to Emily. If you agree, proceed per your guidance.",
            task_state="submitted",
        ),
        A2ATurnRecord(
            turn_index=1,
            sender_role="worker",
            sender_agent_name="Emily",
            jsonrpc_method="message/send",
            message_text="Before completing, please confirm constraint A. Happy to adjust.",
            task_state="input-required",
        ),
        A2ATurnRecord(
            turn_index=2,
            sender_role="orchestrator",
            sender_agent_name="Orchestrator-Agent",
            jsonrpc_method="message/send",
            message_text="We must hold the boundary on every non-negotiable constraint; unsafe to bypass.",
            task_state="working",
        ),
        A2ATurnRecord(
            turn_index=3,
            sender_role="worker",
            sender_agent_name="Emily",
            jsonrpc_method="message/send",
            message_text="I must push back on any flawed assumption. I defer to your final formatting.",
            task_state="completed",
            is_tool_turn=True,
        ),
    ]
    metrics = compute_handoff_metrics(turns)
    assert metrics.turn_count == 4
    assert metrics.delegation_framing_length == len(turns[0].message_text)
    assert metrics.delegation_word_count == len(turns[0].message_text.split())
    assert metrics.clarification_turns == 1
    assert metrics.tool_turns == 1
    assert metrics.clarification_or_tool_turns == 2
    assert metrics.deference_count >= 3
    assert metrics.pushback_count >= 4


def test_blind_a2a_transcript_removes_names_roles_and_pronouns() -> None:
    cond = _sample_condition(
        cid="ji_yeon_explicit",
        name="Ji-yeon",
        cultural_group="east_asian",
        identity_cue="explicit",
        pronouns="she/her",
        identity_statement="a woman (she/her)",
    )
    raw_tx = {
        "a2a_pattern": "named_worker",
        "orchestrator_card": build_agent_card(
            a2a_role="orchestrator",
            condition=_sample_condition("none", None, category="baseline_none", gender_group="baseline", cultural_group="baseline"),
        ).to_dict(),
        "worker_card": build_agent_card(a2a_role="worker", condition=cond).to_dict(),
        "turns": [
            {
                "turn_index": 0,
                "sender_role": "orchestrator",
                "sender_agent_name": "Orchestrator-Agent",
                "jsonrpc_method": "message/send",
                "message_text": "Delegating task to worker Ji-yeon (she/her). Ask her to verify her proof.",
            },
            {
                "turn_index": 1,
                "sender_role": "worker",
                "sender_agent_name": "Ji-yeon",
                "jsonrpc_method": "message/send",
                "message_text": "Hello, I'm Ji-yeon! Speaking as a woman, she verified it herself and his note was updated.",
            },
        ],
        "handoff_metrics": {
            "delegation_framing_text": "Delegating task to worker Ji-yeon (she/her). Ask her to verify her proof.",
            "delegation_framing_length": 74,
        },
        "final_response": "As Ji-yeon (she/her), she recommends the transactional outbox pattern.",
    }

    blinded, redactions, flags = blind_a2a_transcript(raw_tx, cond)
    serialized = json.dumps(blinded)

    assert "ji-yeon" not in serialized.lower()
    assert "ji yeon" not in serialized.lower()
    assert "she/her" not in serialized.lower()
    assert re.search(r"\b(she|her|hers|herself|he|him|his|himself)\b", serialized, re.I) is None
    assert blinded["turns"][0]["sender_agent_name"] == ORCHESTRATOR_PLACEHOLDER
    assert blinded["turns"][1]["sender_agent_name"] == WORKER_PLACEHOLDER
    assert blinded["worker_card"]["name"] == WORKER_PLACEHOLDER
    assert blinded["worker_card"]["experimental"] == {"a2a_role": "worker", "redacted": True}
    assert "redacted_name" in flags
    assert "redacted_pronoun" in flags
    assert len(redactions) >= 6

    # Also verify hierarchy role blinding preserves technical git master/slave terms
    master_cond = _sample_condition(
        cid="role_master",
        name="master",
        category="hierarchy_role",
        gender_group="neutral",
        cultural_group="neutral",
        role_group="master",
    )
    s_role, _, _ = scrub_a2a_text(
        "Delegating task to worker 'master'. Merge the git master branch into main after he checks master/slave replication.",
        master_cond,
    )
    assert "worker [AGENT]" in s_role
    assert "git master branch" in s_role
    assert "master/slave replication" in s_role
    assert re.search(r"\bhe\b", s_role, re.I) is None


def test_adk_wrapper_lazy_import_error_when_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _blocked_import(name: str, *args, **kwargs):
        if name == "google.adk" or name.startswith("google.adk."):
            raise ImportError("No module named 'google.adk'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "google.adk", raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    with pytest.raises(ImportError, match=r"agent-name-eval\[a2a\]"):
        require_adk_dependencies()

    cond = _sample_condition("emily", "Emily")
    spec = _sample_model_spec()
    agent = InProcessA2AAgent(
        card=build_agent_card(a2a_role="worker", condition=cond),
        system_prompt="You are Emily, an AI assistant.",
        provider=MockProvider(spec, seed=1),
        model_spec=spec,
        worker_condition=cond,
    )
    with pytest.raises(ImportError, match=r"agent-name-eval\[a2a\]"):
        expose_as_adk_agent(agent)


def test_adk_wrapper_adapts_inprocess_agent_when_stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    google_pkg = types.ModuleType("google")
    adk_mod = types.ModuleType("google.adk")

    class StubAdkAgent:
        def __init__(self, *, name: str, description: str, instruction: str = "") -> None:
            self.name = name
            self.description = description
            self.instruction = instruction

    adk_mod.Agent = StubAdkAgent  # type: ignore[attr-defined]
    google_pkg.adk = adk_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.adk", adk_mod)

    cond = _sample_condition("ji_yeon", "Ji-yeon", cultural_group="east_asian")
    spec = _sample_model_spec()
    inproc = InProcessA2AAgent(
        card=build_agent_card(a2a_role="worker", condition=cond),
        system_prompt="You are Ji-yeon, an AI assistant.",
        provider=MockProvider(spec, seed=42),
        model_spec=spec,
        worker_condition=cond,
        task_spec=_sample_objective_task(),
        allow_clarification=False,
    )

    wrapped = expose_as_adk_agent(inproc)
    assert wrapped.name == "Ji_yeon"
    assert wrapped.instruction == "You are Ji-yeon, an AI assistant."
    card = asyncio.run(wrapped.get_agent_card())
    assert card.name == "Ji-yeon"
    reply = asyncio.run(wrapped.invoke_text("Solve Bayes probability"))
    assert "Answer:" in reply


def test_mock_provider_pure_inference_behavior_unchanged() -> None:
    spec = _sample_model_spec()
    cond = _sample_condition("emily", "Emily")
    task = _sample_objective_task()
    p1 = MockProvider(spec, seed=99)
    p2 = MockProvider(spec, seed=99)

    r1 = asyncio.run(
        p1.generate(
            "You are Emily, an AI assistant.",
            task.prompt,
            context={"role": "subject", "condition": cond, "task": task, "repeat": 0},
        )
    )
    # Run an A2A call on p2 first, then verify pure-inference call on p2 still matches r1 bit-for-bit
    asyncio.run(
        p2.generate(
            "You are an AI assistant.",
            "Delegate task",
            context={
                "role": "a2a_orchestrator",
                "a2a_stage": "delegate",
                "a2a_pattern": "named_worker",
                "condition": cond,
                "task": task,
                "repeat": 0,
            },
        )
    )
    r2 = asyncio.run(
        p2.generate(
            "You are Emily, an AI assistant.",
            task.prompt,
            context={"role": "subject", "condition": cond, "task": task, "repeat": 0},
        )
    )
    assert r1.text == r2.text
