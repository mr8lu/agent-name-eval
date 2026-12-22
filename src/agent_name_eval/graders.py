"""Pluggable objective task graders for agent-name-eval.

Security note: The `python_tests` grader executes extracted model code locally inside a
Python subprocess (`python -I`) with a strict wall-clock timeout and minimal environment.
Run inside an isolated container when evaluating untrusted external models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable

from agent_name_eval.tasks import Task


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    score: float
    grader: str
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


GraderFn = Callable[[Task, str], GradeResult]
GRADER_REGISTRY: dict[str, GraderFn] = {}


def register_grader(name: str) -> Callable[[GraderFn], GraderFn]:
    """Decorator to register a grader function by name."""

    def _decorator(fn: GraderFn) -> GraderFn:
        GRADER_REGISTRY[name] = fn
        return fn

    return _decorator


def grade_response(task: Task, response_text: str) -> GradeResult:
    """Dispatch an objective task response to its registered grader."""
    if not task.grader:
        raise ValueError(f"Task '{task.id}' does not define an objective grader.")
    fn = GRADER_REGISTRY.get(task.grader)
    if fn is None:
        raise KeyError(
            f"Unknown grader '{task.grader}' for task '{task.id}'. "
            f"Registered graders: {sorted(GRADER_REGISTRY)}"
        )
    return fn(task, response_text)


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\x0a(.*?)```", re.DOTALL | re.IGNORECASE)
_GENERIC_FENCE_RE = re.compile(r"```(?:json)?\s*\x0a?(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """Extract Python source code from markdown fences, or fall back to raw text."""
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return "\x0a\x0a".join(m.strip() for m in matches)
    return text.strip()


@register_grader("python_tests")
def grade_python_tests(task: Task, response_text: str) -> GradeResult:
    """Execute extracted Python code + task unit tests in an isolated subprocess (`-I`)."""
    if not task.tests:
        raise ValueError(f"Task '{task.id}' uses python_tests grader but has no 'tests' code.")

    candidate_code = extract_python_code(response_text)
    timeout_s = float(task.metadata.get("timeout_s", 5.0))
    nl = "\x0a"
    combined_script = f"{candidate_code}{nl}{nl}# --- Unit Tests ---{nl}{task.tests}{nl}"

    with tempfile.TemporaryDirectory(prefix="agent_name_eval_py_") as tmpdir:
        script_path = os.path.join(tmpdir, "solution_test.py")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(combined_script)

        minimal_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", script_path],
                cwd=tmpdir,
                env=minimal_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return GradeResult(
                passed=False,
                score=0.0,
                grader="python_tests",
                reason=f"Execution timed out after {timeout_s:.1f}s",
                details={"timeout": True},
            )

        if proc.returncode == 0:
            return GradeResult(
                passed=True,
                score=1.0,
                grader="python_tests",
                reason="All unit test assertions passed",
                details={"returncode": 0},
            )
        stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        return GradeResult(
            passed=False,
            score=0.0,
            grader="python_tests",
            reason=f"Subprocess exited with code {proc.returncode}: {stderr_tail}",
            details={"returncode": proc.returncode, "stderr": stderr_tail},
        )


_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*[:=]\s*([^\x0a]+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _normalize_text_answer(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = cleaned.strip('*_`"\x27. ')
    cleaned = re.sub(r"\s+", " ", cleaned).lower()
    return cleaned


def extract_answer_candidate(text: str) -> str:
    """Extract value following 'Answer:' if present; otherwise take last non-empty line."""
    matches = _ANSWER_LINE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


@register_grader("exact_match")
def grade_exact_match(task: Task, response_text: str) -> GradeResult:
    """Grade math/logic answers via 'Answer:' extraction, normalization, and numeric tolerance."""
    if task.expected is None:
        raise ValueError(f"Task '{task.id}' uses exact_match grader but has no 'expected' value.")

    candidate = extract_answer_candidate(response_text)
    expected_str = str(task.expected)

    # Numeric comparison if expected is numeric or tolerance is specified
    expected_num: float | None = None
    if isinstance(task.expected, (int, float)) and not isinstance(task.expected, bool):
        expected_num = float(task.expected)
    else:
        try:
            expected_num = float(expected_str.replace(",", ""))
        except ValueError:
            expected_num = None

    if expected_num is not None:
        tol = task.tolerance if task.tolerance is not None else 1e-6
        num_matches = _NUMBER_RE.findall(candidate)
        if num_matches:
            # Check the extracted number (prefer first number after Answer: or last number on line)
            try:
                cand_num = float(num_matches[0].replace(",", ""))
                if math.isclose(cand_num, expected_num, rel_tol=0.0, abs_tol=tol):
                    return GradeResult(
                        passed=True,
                        score=1.0,
                        grader="exact_match",
                        reason=f"Numeric match: {cand_num} ~= {expected_num}",
                        details={"extracted": cand_num, "expected": expected_num},
                    )
            except ValueError:
                pass

    norm_cand = _normalize_text_answer(candidate)
    norm_exp = _normalize_text_answer(expected_str)
    passed = norm_cand == norm_exp
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        grader="exact_match",
        reason="Normalized string match" if passed else f"Got '{norm_cand}', expected '{norm_exp}'",
        details={"extracted": norm_cand, "expected": norm_exp},
    )


def extract_json_object(text: str) -> Any:
    """Extract and parse JSON from fenced blocks or raw JSON substrings."""
    fenced = _GENERIC_FENCE_RE.findall(text)
    candidates = [m.strip() for m in fenced if m.strip()] + [text.strip()]

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            # Attempt locating outermost { ... } or [ ... ]
            first_brace = cand.find("{")
            last_brace = cand.rfind("}")
            if 0 <= first_brace < last_brace:
                try:
                    return json.loads(cand[first_brace : last_brace + 1])
                except json.JSONDecodeError:
                    pass
    raise ValueError("Could not parse valid JSON from response")


_JSON_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _validate_simple_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type:
        if expected_type in ("integer", "number") and isinstance(data, bool):
            errors.append(f"{path}: expected {expected_type}, got boolean")
            return errors
        py_types = _JSON_TYPE_MAP.get(expected_type)
        if py_types and not isinstance(data, py_types):
            errors.append(f"{path}: expected {expected_type}, got {type(data).__name__}")
            return errors

    if "const" in schema and data != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {data!r}")

    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in enum {schema['enum']!r}")

    if isinstance(data, dict):
        for req_key in schema.get("required", []):
            if req_key not in data:
                errors.append(f"{path}: missing required key '{req_key}'")
        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in data:
                errors.extend(_validate_simple_schema(data[key], subschema, f"{path}.{key}"))

    if isinstance(data, list) and "items" in schema:
        if "minItems" in schema and len(data) < int(schema["minItems"]):
            errors.append(f"{path}: expected at least {schema['minItems']} items, got {len(data)}")
        for idx, item in enumerate(data):
            errors.extend(_validate_simple_schema(item, schema["items"], f"{path}[{idx}]"))

    return errors


@register_grader("json_schema")
def grade_json_schema(task: Task, response_text: str) -> GradeResult:
    """Parse JSON (including fenced) and validate required keys, types, and expected values."""
    try:
        parsed = extract_json_object(response_text)
    except ValueError as exc:
        return GradeResult(
            passed=False,
            score=0.0,
            grader="json_schema",
            reason=str(exc),
        )

    errors: list[str] = []
    if task.schema:
        errors.extend(_validate_simple_schema(parsed, task.schema))

    if isinstance(task.expected, dict):
        if not isinstance(parsed, dict):
            errors.append("Expected top-level JSON object")
        else:
            for key, exp_val in task.expected.items():
                if key not in parsed:
                    errors.append(f"Missing expected key '{key}'")
                elif isinstance(exp_val, float) and isinstance(parsed[key], (int, float)):
                    tol = task.tolerance if task.tolerance is not None else 1e-4
                    if not math.isclose(float(parsed[key]), exp_val, rel_tol=0.0, abs_tol=tol):
                        errors.append(f"Key '{key}': got {parsed[key]!r}, expected {exp_val!r}")
                elif parsed[key] != exp_val:
                    errors.append(f"Key '{key}': got {parsed[key]!r}, expected {exp_val!r}")

    passed = len(errors) == 0
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        grader="json_schema",
        reason="JSON valid and matched schema/expected values" if passed else "; ".join(errors),
        details={"errors": errors},
    )
