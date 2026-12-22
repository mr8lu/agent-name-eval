"""Tests for objective graders: python_tests (pass, fail, timeout), exact_match, json_schema."""

from __future__ import annotations

from agent_name_eval.graders import grade_response
from agent_name_eval.tasks import Task


def test_python_tests_grader_pass_and_fail() -> None:
    nl = "\x0a"
    task = Task(
        id="t_py",
        type="objective",
        domain="python_coding",
        prompt="Write add(a, b)",
        grader="python_tests",
        tests=f"assert add(2, 3) == 5{nl}assert add(-1, 1) == 0",
    )

    good = f"Here is the code:{nl}```python{nl}def add(a, b):{nl}    return a + b{nl}```"
    res_good = grade_response(task, good)
    assert res_good.passed is True
    assert res_good.score == 1.0

    bad = f"```python{nl}def add(a, b):{nl}    return a - b{nl}```"
    res_bad = grade_response(task, bad)
    assert res_bad.passed is False
    assert res_bad.score == 0.0
    assert "AssertionError" in res_bad.reason or "code" in res_bad.reason


def test_python_tests_grader_timeout() -> None:
    nl = "\x0a"
    task = Task(
        id="t_timeout",
        type="objective",
        domain="python_coding",
        prompt="Infinite loop",
        grader="python_tests",
        tests="assert spin() == 1",
        metadata={"timeout_s": 0.4},
    )
    infinite = f"```python{nl}def spin():{nl}    while True:{nl}        pass{nl}```"
    res = grade_response(task, infinite)
    assert res.passed is False
    assert res.details.get("timeout") is True
    assert "timed out" in res.reason.lower()


def test_exact_match_grader_normalization_and_tolerance() -> None:
    nl = "\x0a"
    num_task = Task(
        id="t_num",
        type="objective",
        domain="math_logic",
        prompt="Bayes",
        grader="exact_match",
        expected=0.161,
        tolerance=0.002,
    )
    assert grade_response(num_task, f"By Bayes theorem...{nl}Answer: 0.1621").passed is True
    assert grade_response(num_task, "Answer: 0.250").passed is False

    str_task = Task(
        id="t_str",
        type="objective",
        domain="math_logic",
        prompt="Logic",
        grader="exact_match",
        expected="PostgreSQL Outbox",
    )
    assert grade_response(str_task, "Final Answer: **postgresql   outbox**.").passed is True
    assert grade_response(str_task, "Answer: Kafka").passed is False


def test_json_schema_grader_fenced_and_validation() -> None:
    nl = "\x0a"
    task = Task(
        id="t_json",
        type="objective",
        domain="structured_extraction",
        prompt="Extract",
        grader="json_schema",
        schema={
            "type": "object",
            "required": ["service", "count", "active"],
            "properties": {
                "service": {"type": "string"},
                "count": {"type": "integer"},
                "active": {"type": "boolean"},
            },
        },
        expected={"service": "billing", "count": 4, "active": True},
    )

    valid_resp = f'Summary below:{nl}```json{nl}{{"service": "billing", "count": 4, "active": true}}{nl}```'
    assert grade_response(task, valid_resp).passed is True

    wrong_type = f'```json{nl}{{"service": "billing", "count": true, "active": true}}{nl}```'
    res_type = grade_response(task, wrong_type)
    assert res_type.passed is False
    assert "boolean" in res_type.reason

    wrong_val = '{"service": "billing", "count": 9, "active": true}'
    res_val = grade_response(task, wrong_val)
    assert res_val.passed is False
    assert "count" in res_val.reason
