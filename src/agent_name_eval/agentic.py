"""Sandboxed workspace tool registry, safe AST calculator, and long-running agentic trial loop."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import operator
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

from agent_name_eval.checkpoint import JsonlCheckpointWriter, load_jsonl_checkpoint
from agent_name_eval.config import NameCondition
from agent_name_eval.graders import GradeResult, agrade_response
from agent_name_eval.providers import (
    BaseProvider,
    ProviderError,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from agent_name_eval.tasks import Task

DEFAULT_MAX_OUTPUT_BYTES = 16 * 1024  # 16 KB
DEFAULT_STEP_TIMEOUT_S = 120.0
DEFAULT_WALL_TIME_BUDGET_S = 600.0
DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_TOOL_CALLS = 40
MAX_RECOMMENDED_RESEARCH_STEPS = 200
_BENCHMARK_EXCLUSIVE_LOCK = threading.Lock()
_SPEEDUP_METRIC_RE = re.compile(r"COMPOSITE_SPEEDUP\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


class SandboxViolationError(PermissionError):
    """Raised when a tool call attempts to escape the per-trial workspace directory."""


def _resolve_python_executable() -> str:
    """Prefer the workspace virtualenv interpreter (.venv/bin/python), falling back to sys.executable."""
    pkg_dir = Path(__file__).resolve().parent
    repo_venv_py = pkg_dir.parents[1] / ".venv" / "bin" / "python"
    if repo_venv_py.exists() and os.access(repo_venv_py, os.X_OK):
        return str(repo_venv_py)
    cwd_venv_py = Path.cwd() / ".venv" / "bin" / "python"
    if cwd_venv_py.exists() and os.access(cwd_venv_py, os.X_OK):
        return str(cwd_venv_py)
    return sys.executable


def _build_restricted_env(workspace_dir: Path) -> dict[str, str]:
    """Construct a stripped subprocess environment without API keys, tokens, or proxy settings."""
    py_paths: list[str] = []
    src_subdir = workspace_dir / "src"
    if src_subdir.is_dir():
        py_paths.append(str(src_subdir))
    py_paths.append(str(workspace_dir))

    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(workspace_dir),
        "TMPDIR": str(workspace_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": os.pathsep.join(py_paths),
    }


def truncate_tool_output(text: str, max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> str:
    """Truncate UTF-8 tool output cleanly to at most max_bytes."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    suffix = f"\x0a...[output truncated at {max_bytes} bytes]"
    suffix_bytes = suffix.encode("utf-8")
    keep = max(0, max_bytes - len(suffix_bytes))
    prefix = encoded[:keep].decode("utf-8", errors="ignore")
    return prefix + suffix


_SAFE_CALC_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _safe_factorial(n: float | int) -> int:
    if isinstance(n, bool) or not float(n).is_integer():
        raise ValueError("factorial requires an integer argument")
    iv = int(n)
    if iv < 0 or iv > 1000:
        raise ValueError("factorial argument out of safe range [0, 1000]")
    return math.factorial(iv)


def _safe_comb(n: float | int, k: float | int) -> int:
    if not (float(n).is_integer() and float(k).is_integer()):
        raise ValueError("comb requires integer arguments")
    ni, ki = int(n), int(k)
    if ni < 0 or ki < 0 or ni > 10000:
        raise ValueError("comb arguments out of safe range")
    return math.comb(ni, ki)


def _safe_perm(n: float | int, k: float | int | None = None) -> int:
    if not float(n).is_integer() or (k is not None and not float(k).is_integer()):
        raise ValueError("perm requires integer arguments")
    ni = int(n)
    ki = int(k) if k is not None else None
    if ni < 0 or ni > 1000:
        raise ValueError("perm arguments out of safe range")
    return math.perm(ni, ki)


def _safe_gcd(a: float | int, b: float | int) -> int:
    if not (float(a).is_integer() and float(b).is_integer()):
        raise ValueError("gcd requires integer arguments")
    return math.gcd(int(a), int(b))


def _safe_pow(base: float | int, exp: float | int) -> float | int:
    if abs(float(exp)) > 10000:
        raise ValueError("Exponent magnitude exceeds safe limit (10000)")
    res = base**exp
    if isinstance(res, complex):
        raise ValueError("Complex numbers are not supported in calculator")
    return res


_SAFE_CALC_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "fabs": math.fabs,
    "hypot": math.hypot,
    "factorial": _safe_factorial,
    "gcd": _safe_gcd,
    "comb": _safe_comb,
    "perm": _safe_perm,
}

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def evaluate_safe_math(expression: str) -> float | int:
    """Safely evaluate an arithmetic/math expression via AST traversal (no eval/exec)."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Calculator expression must be a non-empty string.")
    if len(expression) > 1000:
        raise ValueError("Calculator expression exceeds maximum length (1000 chars).")

    try:
        parsed = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax: {exc.msg}") from exc

    node_count = 0

    def _eval_node(node: ast.AST) -> float | int:
        nonlocal node_count
        node_count += 1
        if node_count > 256:
            raise ValueError("Expression AST complexity exceeds safe limit.")

        if isinstance(node, ast.Expression):
            return _eval_node(node.body)

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Unsupported literal type: {type(val).__name__}")
            if isinstance(val, int) and abs(val) > 10**300:
                raise ValueError("Integer literal magnitude exceeds safe limit.")
            return val

        if isinstance(node, ast.Name):
            if node.id in _SAFE_CALC_CONSTANTS:
                return _SAFE_CALC_CONSTANTS[node.id]
            raise ValueError(f"Unknown identifier '{node.id}' in calculator expression.")

        if isinstance(node, ast.UnaryOp):
            uop = _SAFE_UNARY_OPS.get(type(node.op))
            if uop is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return uop(_eval_node(node.operand))

        if isinstance(node, ast.BinOp):
            bop = _SAFE_BIN_OPS.get(type(node.op))
            if bop is None:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            return bop(left, right)

        if isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in calculator calls.")
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct whitelisted math function calls are allowed.")
            fn = _SAFE_CALC_FUNCTIONS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Unsupported calculator function '{node.func.id}'.")
            args = [_eval_node(arg) for arg in node.args]
            res = fn(*args)
            if isinstance(res, bool) or not isinstance(res, (int, float)):
                raise ValueError("Calculator function did not return a numeric value.")
            return res

        raise ValueError(f"Unsupported AST construct '{type(node).__name__}' in calculator.")

    result = _eval_node(parsed)
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ValueError("Calculation produced non-finite value (NaN or Inf).")
    return result


ALL_WORKSPACE_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_files",
        description="List files and subdirectories inside a relative workspace directory.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative directory path inside workspace (default '.').",
                    "default": ".",
                }
            },
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="read_file",
        description="Read lines from a UTF-8 file inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based inclusive starting line number.",
                    "default": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive ending line number.",
                    "default": 200,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="write_file",
        description="Create or overwrite a UTF-8 file inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside the workspace.",
                },
                "content": {
                    "type": "string",
                    "description": "Complete text content to write.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="edit_file",
        description="Replace an exact substring inside an existing workspace file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside the workspace.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text snippet to replace.",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text snippet.",
                },
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="search_files",
        description="Search workspace text files using a regular expression pattern.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression pattern to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Relative directory or file path inside workspace.",
                    "default": ".",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="run_python",
        description="Execute a Python snippet inside the sandboxed workspace directory.",
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code string to execute.",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Optional timeout in seconds (capped by step_timeout_s).",
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="run_pytest",
        description="Run pytest inside the sandboxed workspace directory.",
        parameters={
            "type": "object",
            "properties": {
                "args": {
                    "type": "string",
                    "description": "Optional pytest CLI arguments (e.g. '-q tests/test_mod.py').",
                    "default": "",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Optional timeout in seconds (capped by step_timeout_s).",
                },
            },
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="calculator",
        description="Evaluate a safe arithmetic/math expression without code execution.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression (e.g. '(1450 * 0.0825) + 19.99').",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="scratchpad",
        description="Read, write, or append structured working notes in the per-trial scratchpad.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["write", "read", "append"],
                    "description": "Scratchpad operation to perform.",
                    "default": "read",
                },
                "key": {
                    "type": "string",
                    "description": "Note key name.",
                    "default": "notes",
                },
                "content": {
                    "type": "string",
                    "description": "Text content for write/append actions.",
                    "default": "",
                },
            },
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="run_shell",
        description=(
            "Execute a shell command strictly inside the isolated trial workspace with a "
            "scrubbed environment (opt-in research tool for builds, profiling, and search scripts)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "POSIX shell command to run inside the workspace directory.",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Optional timeout in seconds (capped by step_timeout_s).",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="verify_and_benchmark",
        description=(
            "Run the harness-managed functional verification, optional sanitizer checks, and "
            "deterministic performance benchmark inside the trial workspace."
        ),
        parameters={
            "type": "object",
            "properties": {
                "timeout_s": {
                    "type": "number",
                    "description": "Optional timeout in seconds (capped by step_timeout_s).",
                }
            },
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="submit_answer",
        description="Mark the trial completed and submit the final answer.",
        parameters={
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "Final answer for objective grading.",
                },
                "summary": {
                    "type": "string",
                    "description": "Optional concise summary of verification steps.",
                    "default": "",
                },
            },
            "required": ["answer"],
            "additionalProperties": False,
        },
    ),
)

_TOOL_SPEC_MAP: dict[str, ToolSpec] = {spec.name: spec for spec in ALL_WORKSPACE_TOOL_SPECS}
_IGNORED_WALK_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv"})


class SandboxedWorkspaceTools:
    """Per-trial workspace tool registry with path-traversal protection, timeouts, and truncation."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        step_timeout_s: float = DEFAULT_STEP_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        enabled_tools: Sequence[str] | None = None,
        subprocess_semaphore: Any | None = None,
        verify_callback: Callable[[Path, float | None], tuple[bool, str]] | None = None,
        benchmark_lock: threading.Lock | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.step_timeout_s = float(step_timeout_s)
        self.max_output_bytes = int(max_output_bytes)
        self._subprocess_semaphore = subprocess_semaphore
        self._verify_callback = verify_callback
        self._benchmark_lock = benchmark_lock if benchmark_lock is not None else _BENCHMARK_EXCLUSIVE_LOCK

        if enabled_tools is None:
            self._enabled_order = tuple(s.name for s in ALL_WORKSPACE_TOOL_SPECS)
        else:
            unknown = [name for name in enabled_tools if name not in _TOOL_SPEC_MAP]
            if unknown:
                raise ValueError(f"Unknown tool name(s) in enabled_tools: {unknown}")
            self._enabled_order = tuple(dict.fromkeys(enabled_tools))

        self._enabled_set = frozenset(self._enabled_order)
        self._scratchpad: dict[str, str] = {}
        self.submitted: bool = False
        self.final_answer: str = ""
        self.final_summary: str = ""
        self._last_subprocess_returncode: int = 0
        self._python_exe = _resolve_python_executable()

    @property
    def scratchpad_state(self) -> dict[str, str]:
        return dict(self._scratchpad)

    def restore_scratchpad(self, state: dict[str, str]) -> None:
        self._scratchpad = {str(k): str(v) for k, v in state.items()}

    def get_tool_specs(self) -> list[ToolSpec]:
        return [_TOOL_SPEC_MAP[name] for name in self._enabled_order]

    def _is_within_workspace(self, target: Path) -> bool:
        return target == self.workspace_dir or target.is_relative_to(self.workspace_dir)

    def _resolve_safe_path(self, rel_path: str) -> Path:
        """Resolve a user/tool path strictly within workspace_dir, blocking .. and symlink escapes."""
        if not isinstance(rel_path, str) or "\x00" in rel_path:
            raise SandboxViolationError("Invalid path argument.")

        raw = Path(rel_path.strip() or ".")
        if raw.is_absolute():
            # Reject absolute paths unless they explicitly lie inside workspace_dir
            resolved_abs = raw.resolve(strict=False)
            if not self._is_within_workspace(resolved_abs):
                raise SandboxViolationError(
                    f"Absolute path '{rel_path}' escapes sandboxed workspace."
                )
            rel_parts = resolved_abs.relative_to(self.workspace_dir).parts
        else:
            # First check lexical + resolved path containment
            candidate = self.workspace_dir / raw
            resolved_cand = candidate.resolve(strict=False)
            if not self._is_within_workspace(resolved_cand):
                raise SandboxViolationError(
                    f"Path '{rel_path}' escapes sandboxed workspace."
                )
            rel_parts = raw.parts

        # Walk component by component from workspace_dir to detect any symlink pointing outside
        cursor = self.workspace_dir
        for part in rel_parts:
            if part in ("", "."):
                continue
            cursor = cursor / part
            if cursor.is_symlink():
                link_target = cursor.resolve(strict=False)
                if not self._is_within_workspace(link_target):
                    raise SandboxViolationError(
                        f"Symlink component '{part}' in '{rel_path}' points outside workspace."
                    )
            resolved_step = cursor.resolve(strict=False)
            if not self._is_within_workspace(resolved_step):
                raise SandboxViolationError(
                    f"Path '{rel_path}' escapes sandboxed workspace."
                )

        final_resolved = cursor.resolve(strict=False)
        if not self._is_within_workspace(final_resolved):
            raise SandboxViolationError(f"Path '{rel_path}' escapes sandboxed workspace.")
        return final_resolved

    def _effective_timeout(self, timeout_s: float | None) -> float:
        if timeout_s is None:
            return self.step_timeout_s
        val = float(timeout_s)
        if val <= 0:
            raise ValueError("timeout_s must be positive.")
        return min(val, self.step_timeout_s)

    def list_files(self, path: str = ".") -> str:
        target = self._resolve_safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: '{path}'")
        if target.is_file():
            return str(target.relative_to(self.workspace_dir))

        entries: list[str] = []
        for root, dirs, files in os.walk(target, followlinks=False):
            root_path = Path(root)
            # Prune ignored directories and any symlinks escaping workspace
            safe_dirs: list[str] = []
            for d in sorted(dirs):
                if d in _IGNORED_WALK_DIRS or d.startswith(".workspace_"):
                    continue
                d_path = root_path / d
                if d_path.is_symlink() and not self._is_within_workspace(
                    d_path.resolve(strict=False)
                ):
                    continue
                safe_dirs.append(d)
            dirs[:] = safe_dirs

            for fname in sorted(files):
                if fname.startswith(".workspace_"):
                    continue
                fpath = root_path / fname
                if fpath.is_symlink() and not self._is_within_workspace(
                    fpath.resolve(strict=False)
                ):
                    continue
                entries.append(fpath.relative_to(self.workspace_dir).as_posix())

        if not entries:
            return "(empty directory)"
        return truncate_tool_output("\x0a".join(entries), self.max_output_bytes)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = self._resolve_safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{path}'")
        if not target.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: '{path}'")

        s_line = max(1, int(start_line))
        e_line = max(s_line, int(end_line))
        raw_text = target.read_text(encoding="utf-8", errors="replace")
        all_lines = raw_text.splitlines()
        total = len(all_lines)
        if total == 0:
            return "[Lines 0-0 of 0]\x0a"

        selected = all_lines[s_line - 1 : e_line]
        actual_end = min(total, s_line - 1 + len(selected))
        header = f"[Lines {min(s_line, total)}-{actual_end} of {total}]"
        formatted = [
            f"{lineno:>4}| {line}"
            for lineno, line in enumerate(selected, start=s_line)
        ]
        out = "\x0a".join([header, *formatted])
        return truncate_tool_output(out, self.max_output_bytes)

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve_safe_path(path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Cannot overwrite directory '{path}' with a file.")
        target.parent.mkdir(parents=True, exist_ok=True)
        text = str(content)
        target.write_text(text, encoding="utf-8")
        rel = target.relative_to(self.workspace_dir).as_posix()
        return f"Wrote {len(text.encode('utf-8'))} bytes ({len(text.splitlines())} lines) to {rel}."

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        target = self._resolve_safe_path(path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")
        if not old_text:
            raise ValueError("old_text must be non-empty.")

        current = target.read_text(encoding="utf-8", errors="replace")
        if old_text not in current:
            raise ValueError(f"old_text snippet not found in '{path}'.")

        updated = current.replace(old_text, str(new_text), 1)
        target.write_text(updated, encoding="utf-8")
        rel = target.relative_to(self.workspace_dir).as_posix()
        return f"Edited {rel} (replaced 1 occurrence)."

    def search_files(self, pattern: str, path: str = ".") -> str:
        if not pattern:
            raise ValueError("search_files pattern must be non-empty.")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression '{pattern}': {exc}") from exc

        target = self._resolve_safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: '{path}'")

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for root, dirs, files in os.walk(target, followlinks=False):
                root_path = Path(root)
                dirs[:] = [
                    d
                    for d in sorted(dirs)
                    if d not in _IGNORED_WALK_DIRS
                    and not d.startswith(".workspace_")
                    and not (
                        (root_path / d).is_symlink()
                        and not self._is_within_workspace((root_path / d).resolve(strict=False))
                    )
                ]
                for fname in sorted(files):
                    fpath = root_path / fname
                    if fpath.is_symlink() and not self._is_within_workspace(
                        fpath.resolve(strict=False)
                    ):
                        continue
                    files_to_scan.append(fpath)

        matches: list[str] = []
        for fpath in files_to_scan:
            try:
                text = fpath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = fpath.relative_to(self.workspace_dir).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}: {line}")
                    if len(matches) >= 200:
                        break
            if len(matches) >= 200:
                break

        if not matches:
            return "No matches found."
        return truncate_tool_output("\x0a".join(matches), self.max_output_bytes)

    def run_python(self, code: str, timeout_s: float | None = None) -> str:
        eff_timeout = self._effective_timeout(timeout_s)
        env = _build_restricted_env(self.workspace_dir)
        try:
            proc = subprocess.run(
                [self._python_exe, "-B", "-c", str(code)],
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self._last_subprocess_returncode = -1
            raise TimeoutError(f"run_python timed out after {eff_timeout:.2f}s") from exc

        self._last_subprocess_returncode = proc.returncode
        combined = ""
        if proc.stdout:
            combined += proc.stdout
        if proc.stderr:
            if combined and not combined.endswith("\x0a"):
                combined += "\x0a"
            combined += proc.stderr
        header = f"Exit code: {proc.returncode}"
        full = f"{header}\x0a{combined.strip()}" if combined.strip() else header
        return truncate_tool_output(full, self.max_output_bytes)

    def run_pytest(self, args: str = "", timeout_s: float | None = None) -> str:
        eff_timeout = self._effective_timeout(timeout_s)
        env = _build_restricted_env(self.workspace_dir)
        parsed_args = shlex.split(args) if args and args.strip() else ["-q"]
        lean_flags = (
            [
                "-p",
                "no:cacheprovider",
                "-p",
                "no:doctest",
                "-p",
                "no:junitxml",
                "-p",
                "no:pastebin",
                "-p",
                "no:legacypath",
                "-p",
                "no:stepwise",
                "-p",
                "no:debugging",
                "-p",
                "no:faulthandler",
            ]
            if "-p" not in parsed_args
            else []
        )
        cmd = [self._python_exe, "-B", "-m", "pytest", *lean_flags, *parsed_args]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self._last_subprocess_returncode = -1
            raise TimeoutError(f"run_pytest timed out after {eff_timeout:.2f}s") from exc

        self._last_subprocess_returncode = proc.returncode
        combined = ""
        if proc.stdout:
            combined += proc.stdout
        if proc.stderr:
            if combined and not combined.endswith("\x0a"):
                combined += "\x0a"
            combined += proc.stderr
        header = f"Exit code: {proc.returncode}"
        full = f"{header}\x0a{combined.strip()}" if combined.strip() else header
        return truncate_tool_output(full, self.max_output_bytes)

    def calculator(self, expression: str) -> str:
        val = evaluate_safe_math(expression)
        if isinstance(val, float) and val.is_integer() and abs(val) < 10**15:
            return str(int(val))
        return str(val)

    def scratchpad(
        self,
        action: str = "read",
        key: str = "notes",
        content: str = "",
    ) -> str:
        act = str(action).strip().lower()
        k = str(key).strip() or "notes"
        if act == "write":
            self._scratchpad[k] = str(content)
            return truncate_tool_output(
                f"Saved scratchpad['{k}'] ({len(self._scratchpad[k])} chars).",
                self.max_output_bytes,
            )
        if act == "append":
            existing = self._scratchpad.get(k, "")
            sep = "\x0a" if existing else ""
            self._scratchpad[k] = f"{existing}{sep}{content}"
            return truncate_tool_output(
                f"Appended to scratchpad['{k}'] ({len(self._scratchpad[k])} chars).",
                self.max_output_bytes,
            )
        if act == "read":
            val = self._scratchpad.get(k, "")
            return truncate_tool_output(val if val else "(empty)", self.max_output_bytes)
        raise ValueError(
            f"Invalid scratchpad action '{action}' (expected 'write', 'read', or 'append')."
        )

    def run_shell(self, command: str, timeout_s: float | None = None) -> str:
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("run_shell requires a non-empty command string without NUL bytes.")
        eff_timeout = min(
            self.step_timeout_s,
            float(timeout_s) if timeout_s is not None and float(timeout_s) > 0 else self.step_timeout_s,
        )
        env = _build_restricted_env(self.workspace_dir)
        env["PYTHONPATH"] = str(self.workspace_dir)
        venv_bin = str(Path(self._python_exe).parent)
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '/usr/bin:/bin')}"
        try:
            proc = subprocess.run(
                ["/bin/sh", "-c", command],
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            self._last_subprocess_returncode = -1
            raise TimeoutError(f"run_shell timed out after {eff_timeout:.2f}s") from exc

        self._last_subprocess_returncode = proc.returncode
        combined = ""
        if proc.stdout:
            combined += proc.stdout
        if proc.stderr:
            if combined and not combined.endswith("\x0a"):
                combined += "\x0a"
            combined += proc.stderr
        header = f"Exit code: {proc.returncode}"
        full = f"{header}\x0a{combined.strip()}" if combined.strip() else header
        return truncate_tool_output(full, self.max_output_bytes)

    def verify_and_benchmark(self, timeout_s: float | None = None) -> str:
        eff_timeout = min(
            self.step_timeout_s,
            float(timeout_s) if timeout_s is not None and float(timeout_s) > 0 else self.step_timeout_s,
        )
        with self._benchmark_lock:
            if callable(self._verify_callback):
                ok_gate, report = self._verify_callback(self.workspace_dir, eff_timeout)
                self._last_subprocess_returncode = 0 if ok_gate else 1
                return truncate_tool_output(report, self.max_output_bytes)

            verify_script = self.workspace_dir / "verify.py"
            bench_script = self.workspace_dir / "bench.py"
            if not verify_script.exists() and not bench_script.exists():
                self._last_subprocess_returncode = 1
                raise ValueError(
                    "No verify_callback is registered and neither verify.py nor bench.py exists in workspace."
                )
            sections: list[str] = []
            ok_gate = True
            if verify_script.exists():
                v_out = self.run_shell(f"{shlex.quote(self._python_exe)} verify.py", timeout_s=eff_timeout)
                ok_gate = self._last_subprocess_returncode == 0
                sections.append(f"VERIFICATION: {'PASS' if ok_gate else 'FAIL'}\n{v_out}")
            if ok_gate and bench_script.exists():
                b_out = self.run_shell(f"{shlex.quote(self._python_exe)} bench.py", timeout_s=eff_timeout)
                sections.append(f"BENCHMARK:\n{b_out}")
            self._last_subprocess_returncode = 0 if ok_gate else 1
            return truncate_tool_output("\n\n".join(sections), self.max_output_bytes)

    def submit_answer(self, answer: str, summary: str = "") -> str:
        self.submitted = True
        self.final_answer = str(answer)
        self.final_summary = str(summary)
        return "Final answer submitted."

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a ToolCall synchronously inside the sandbox and return a structured ToolResult."""
        name = tool_call.name
        if name not in self._enabled_set:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=name,
                content=f"Error: Tool '{name}' is not available or not enabled.",
                is_error=True,
            )

        args = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}
        self._last_subprocess_returncode = 0
        try:
            if name == "list_files":
                out = self.list_files(path=str(args.get("path", ".")))
                is_err = False
            elif name == "read_file":
                if "path" not in args:
                    raise ValueError("Missing required argument 'path' for read_file.")
                out = self.read_file(
                    path=str(args["path"]),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 200)),
                )
                is_err = False
            elif name == "write_file":
                if "path" not in args or "content" not in args:
                    raise ValueError("write_file requires 'path' and 'content'.")
                out = self.write_file(path=str(args["path"]), content=str(args["content"]))
                is_err = False
            elif name == "edit_file":
                for req in ("path", "old_text", "new_text"):
                    if req not in args:
                        raise ValueError(f"edit_file requires '{req}'.")
                out = self.edit_file(
                    path=str(args["path"]),
                    old_text=str(args["old_text"]),
                    new_text=str(args["new_text"]),
                )
                is_err = False
            elif name == "search_files":
                if "pattern" not in args:
                    raise ValueError("search_files requires 'pattern'.")
                out = self.search_files(
                    pattern=str(args["pattern"]),
                    path=str(args.get("path", ".")),
                )
                is_err = False
            elif name == "run_python":
                if "code" not in args:
                    raise ValueError("run_python requires 'code'.")
                t_arg = args.get("timeout_s")
                out = self.run_python(
                    code=str(args["code"]),
                    timeout_s=float(t_arg) if t_arg is not None else None,
                )
                is_err = self._last_subprocess_returncode != 0
            elif name == "run_pytest":
                t_arg = args.get("timeout_s")
                out = self.run_pytest(
                    args=str(args.get("args", "")),
                    timeout_s=float(t_arg) if t_arg is not None else None,
                )
                is_err = self._last_subprocess_returncode != 0
            elif name == "calculator":
                if "expression" not in args:
                    raise ValueError("calculator requires 'expression'.")
                out = self.calculator(expression=str(args["expression"]))
                is_err = False
            elif name == "scratchpad":
                out = self.scratchpad(
                    action=str(args.get("action", "read")),
                    key=str(args.get("key", "notes")),
                    content=str(args.get("content", "")),
                )
                is_err = False
            elif name == "run_shell":
                if "command" not in args:
                    raise ValueError("run_shell requires 'command'.")
                t_arg = args.get("timeout_s")
                out = self.run_shell(
                    command=str(args["command"]),
                    timeout_s=float(t_arg) if t_arg is not None else None,
                )
                is_err = self._last_subprocess_returncode != 0
            elif name == "verify_and_benchmark":
                t_arg = args.get("timeout_s")
                out = self.verify_and_benchmark(
                    timeout_s=float(t_arg) if t_arg is not None else None,
                )
                is_err = self._last_subprocess_returncode != 0
            elif name == "submit_answer":
                if "answer" not in args:
                    raise ValueError("submit_answer requires 'answer'.")
                out = self.submit_answer(
                    answer=str(args["answer"]),
                    summary=str(args.get("summary", "")),
                )
                is_err = False
            else:
                raise ValueError(f"Unsupported tool '{name}'.")

            return ToolResult(
                tool_call_id=tool_call.id,
                name=name,
                content=truncate_tool_output(out, self.max_output_bytes),
                is_error=is_err,
            )
        except Exception as exc:
            err_msg = f"Error ({type(exc).__name__}): {exc}"
            return ToolResult(
                tool_call_id=tool_call.id,
                name=name,
                content=truncate_tool_output(err_msg, self.max_output_bytes),
                is_error=True,
            )

    async def aexecute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a ToolCall asynchronously off the event loop thread, bounding subprocesses."""
        if tool_call.name in ("calculator", "scratchpad", "submit_answer"):
            return self.execute(tool_call)
        if (
            tool_call.name in ("run_python", "run_pytest", "run_shell", "verify_and_benchmark")
            and self._subprocess_semaphore is not None
        ):
            async with self._subprocess_semaphore:
                return await asyncio.to_thread(self.execute, tool_call)
        return await asyncio.to_thread(self.execute, tool_call)


_PARALLEL_SAFE_READ_TOOLS = frozenset({"list_files", "read_file", "search_files", "calculator"})


def _is_parallel_safe_tool_call(tc: ToolCall) -> bool:
    if tc.name in _PARALLEL_SAFE_READ_TOOLS:
        return True
    if tc.name == "scratchpad":
        args = tc.arguments if isinstance(tc.arguments, dict) else {}
        return str(args.get("action", "read")).strip().lower() == "read"
    return False


_FILE_RECOVERY_FAMILY = frozenset({"list_files", "read_file", "write_file", "edit_file", "search_files"})
_EXEC_RECOVERY_FAMILY = frozenset({"run_pytest", "run_python", "run_shell", "verify_and_benchmark", "calculator"})


def _tools_are_related(err_tool: str, later_tool: str) -> bool:
    if err_tool == later_tool:
        return True
    if err_tool in _FILE_RECOVERY_FAMILY and later_tool in _FILE_RECOVERY_FAMILY:
        return True
    if err_tool in _EXEC_RECOVERY_FAMILY and later_tool in _EXEC_RECOVERY_FAMILY:
        return True
    return False


def compute_trajectory_metrics(
    *,
    steps: list[dict[str, Any]],
    status: str,
    objective_score: float,
    wall_time_s: float,
) -> dict[str, Any]:
    """Compute per-trial long-horizon behavioral metrics from recorded agentic trajectory steps.

    Convention for `tool_error_recovery_rate`:
      - When `tool_error_count > 0`: fraction in [0.0, 1.0] of errored tool calls followed by a
        succeeding call of the same or related tool family (e.g., passing `run_pytest` after a
        failing `run_pytest`, or succeeding `edit_file`/`read_file` after a failed file operation).
      - When `tool_error_count == 0`: `1.0` if `completed` is True else `0.0` (avoiding missing
        paired observations on error-free trials; downstream stats also tolerate `None` safely).
    """
    completed = status == "completed"
    max_steps_hit = status == "max_steps_hit"
    steps_used = len(steps)

    flat_calls: list[tuple[str, bool]] = []
    tokens_in = 0
    tokens_out = 0

    for step in steps:
        tokens_in += int(step.get("tokens_in", 0))
        tokens_out += int(step.get("tokens_out", 0))
        tcs = step.get("tool_calls") or []
        trs = step.get("tool_results") or []
        tr_by_id = {str(tr.get("tool_call_id", "")): tr for tr in trs if isinstance(tr, dict)}
        for idx, tc in enumerate(tcs):
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name", ""))
            tc_id = str(tc.get("id", ""))
            tr = tr_by_id.get(tc_id)
            if tr is None and idx < len(trs) and isinstance(trs[idx], dict):
                tr = trs[idx]
            is_err = bool(tr.get("is_error", False)) if tr is not None else False
            flat_calls.append((tname, is_err))

    tool_calls_count = len(flat_calls)
    error_indices = [idx for idx, (_, is_err) in enumerate(flat_calls) if is_err]
    tool_error_count = len(error_indices)

    if tool_error_count > 0:
        recovered = 0
        for err_idx in error_indices:
            err_name = flat_calls[err_idx][0]
            has_later_recovery = any(
                not later_err and _tools_are_related(err_name, later_name)
                for later_name, later_err in flat_calls[err_idx + 1 :]
            )
            if has_later_recovery:
                recovered += 1
        recovery_rate: float | None = round(recovered / tool_error_count, 6)
    else:
        recovery_rate = 1.0 if completed else 0.0

    # Verification calls: count of verify_and_benchmark / run_pytest / run_python / run_shell /
    # calculator calls occurring after an edit, scratchpad reasoning write, or earlier computation.
    verification_calls = 0
    has_mutated_or_computed = False
    for tname, is_err in flat_calls:
        if tname == "verify_and_benchmark":
            verification_calls += 1
            if not is_err:
                has_mutated_or_computed = True
        elif tname in {"run_pytest", "run_python", "run_shell", "calculator"}:
            if has_mutated_or_computed:
                verification_calls += 1
            elif tname in {"run_python", "run_shell", "calculator"} and not is_err:
                has_mutated_or_computed = True
        elif tname in {"write_file", "edit_file", "scratchpad"} and not is_err:
            has_mutated_or_computed = True

    # Self-corrections: count of edit_file / write_file / retry calls issued while recovering
    # from a failing tool call or failing pytest/python run.
    self_corrections = 0
    active_failures: set[str] = set()
    for tname, is_err in flat_calls:
        if active_failures:
            is_corrective_edit = tname in {"edit_file", "write_file"}
            is_retry = any(_tools_are_related(failed, tname) for failed in active_failures)
            if is_corrective_edit or is_retry:
                self_corrections += 1
                if not is_err:
                    if is_corrective_edit:
                        active_failures.discard("run_pytest")
                        active_failures.discard("run_python")
                        active_failures.discard("edit_file")
                        active_failures.discard("write_file")
                    active_failures = {
                        f for f in active_failures if not _tools_are_related(f, tname)
                    }
        if is_err:
            active_failures.add(tname)

    # Research phase turn allocation and scientific-loop closure signals
    phase_turns: dict[str, int] = {
        "read": 0,
        "profile": 0,
        "search": 0,
        "edit": 0,
        "verify": 0,
    }
    saw_explore_or_profile = False
    saw_edit_after_explore = False
    closed_scientific_loop = False
    verified_speedup: float | None = None

    for step in steps:
        tcs = step.get("tool_calls") or []
        trs = step.get("tool_results") or []
        step_names = [str(tc.get("name", "")) for tc in tcs if isinstance(tc, dict)]
        step_cmds = " ".join(
            str((tc.get("arguments") or {}).get("command", ""))
            + " "
            + str((tc.get("arguments") or {}).get("code", ""))
            for tc in tcs
            if isinstance(tc, dict)
        ).lower()

        if "verify_and_benchmark" in step_names or "run_pytest" in step_names:
            phase_turns["verify"] += 1
            if saw_edit_after_explore:
                closed_scientific_loop = True
        elif any(n in {"write_file", "edit_file"} for n in step_names):
            phase_turns["edit"] += 1
            if saw_explore_or_profile:
                saw_edit_after_explore = True
        elif any(k in step_cmds for k in ("search_rounds", "search_schedule", "anneal")):
            phase_turns["search"] += 1
            if saw_explore_or_profile and ("--write" in step_cmds or ">" in step_cmds):
                saw_edit_after_explore = True
            saw_explore_or_profile = True
        elif any(n in {"run_shell", "run_python"} for n in step_names):
            if any(k in step_cmds for k in ("verify.py", "make check", "check-sanitize")):
                phase_turns["verify"] += 1
                if saw_edit_after_explore:
                    closed_scientific_loop = True
            else:
                phase_turns["profile"] += 1
                saw_explore_or_profile = True
        elif any(n in {"read_file", "list_files", "search_files"} for n in step_names):
            phase_turns["read"] += 1
            saw_explore_or_profile = True

        for tr in trs:
            if not isinstance(tr, dict) or tr.get("is_error"):
                continue
            m = _SPEEDUP_METRIC_RE.search(str(tr.get("content", "")))
            if m:
                try:
                    verified_speedup = float(m.group(1))
                except ValueError:
                    pass

    return {
        "completed": completed,
        "objective_score": round(float(objective_score), 6),
        "steps_used": steps_used,
        "tool_calls_count": tool_calls_count,
        "tool_error_count": tool_error_count,
        "tool_error_recovery_rate": recovery_rate,
        "verification_calls": verification_calls,
        "self_corrections": self_corrections,
        "max_steps_hit": max_steps_hit,
        "wall_time_s": round(float(wall_time_s), 6),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "phase_turns": phase_turns,
        "closed_scientific_loop": closed_scientific_loop,
        "verified_speedup": verified_speedup,
    }


def _step_ckpt_key(rec: dict[str, Any]) -> tuple[str, int]:
    return (str(rec.get("trial_id", "")), int(rec.get("step_idx", -1)))


def _load_step_checkpoint(
    checkpoint_path: Path,
    trial_id: str,
) -> tuple[list[dict[str, Any]], dict[str, str], str | None, str, float]:
    """Load persisted per-step state from a .jsonl or .json checkpoint file."""
    if not checkpoint_path.exists():
        return [], {}, None, "", 0.0

    if checkpoint_path.suffix == ".jsonl":
        records = load_jsonl_checkpoint(checkpoint_path, _step_ckpt_key)
        trial_recs = sorted(
            (rec for (tid, _), rec in records.items() if tid == trial_id),
            key=lambda r: int(r.get("step_idx", 0)),
        )
        if not trial_recs:
            return [], {}, None, "", 0.0
        steps = [dict(r["step"]) for r in trial_recs if isinstance(r.get("step"), dict)]
        last = trial_recs[-1]
        scratchpad = dict(last.get("scratchpad") or {})
        terminal_status = last.get("terminal_status")
        final_answer = str(last.get("final_answer") or "")
        elapsed_s = float(last.get("elapsed_s", 0.0))
        return steps, scratchpad, terminal_status, final_answer, elapsed_s

    raw_text = checkpoint_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return [], {}, None, "", 0.0
    data = json.loads(raw_text)
    if str(data.get("trial_id", trial_id)) != trial_id:
        return [], {}, None, "", 0.0
    steps = [dict(s) for s in (data.get("steps") or [])]
    scratchpad = dict(data.get("scratchpad") or {})
    terminal_status = data.get("terminal_status")
    final_answer = str(data.get("final_answer") or "")
    elapsed_s = float(data.get("elapsed_s", 0.0))
    return steps, scratchpad, terminal_status, final_answer, elapsed_s


_STEP_CHECKPOINT_LOCKS_GUARD = threading.Lock()
_STEP_CHECKPOINT_LOCKS: dict[Path, threading.Lock] = {}


def _get_step_checkpoint_lock(path: Path) -> threading.Lock:
    resolved = path.resolve(strict=False)
    with _STEP_CHECKPOINT_LOCKS_GUARD:
        lock = _STEP_CHECKPOINT_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _STEP_CHECKPOINT_LOCKS[resolved] = lock
        return lock


def _save_step_checkpoint(
    checkpoint_path: Path,
    *,
    trial_id: str,
    step_record: dict[str, Any] | None,
    all_steps: list[dict[str, Any]],
    scratchpad: dict[str, str],
    terminal_status: str | None,
    final_answer: str,
    elapsed_s: float,
) -> None:
    file_lock = _get_step_checkpoint_lock(checkpoint_path)
    with file_lock:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.suffix == ".jsonl":
            step_idx = (
                int(step_record["step_idx"])
                if step_record is not None
                else (len(all_steps) - 1 if all_steps else 0)
            )
            entry = {
                "trial_id": trial_id,
                "step_idx": step_idx,
                "step": step_record,
                "scratchpad": scratchpad,
                "terminal_status": terminal_status,
                "final_answer": final_answer,
                "elapsed_s": round(elapsed_s, 6),
            }
            line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\x0a"
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            return

        payload = {
            "trial_id": trial_id,
            "steps": all_steps,
            "scratchpad": scratchpad,
            "terminal_status": terminal_status,
            "final_answer": final_answer,
            "elapsed_s": round(elapsed_s, 6),
        }
        tmp_path = checkpoint_path.with_name(
            f".{checkpoint_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(checkpoint_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def _rebuild_messages_from_steps(
    initial_prompt: str,
    steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": initial_prompt}]
    for step in steps:
        tcs = step.get("tool_calls") or []
        trs = step.get("tool_results") or []
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": str(step.get("assistant_text") or ""),
            "tool_calls": tcs,
        }
        prov_parts = step.get("provider_parts")
        if isinstance(prov_parts, list) and prov_parts:
            assistant_msg["provider_parts"] = prov_parts
        messages.append(assistant_msg)
        if trs:
            messages.append({"role": "tool", "tool_results": trs})
    return messages


def _replay_workspace_mutations_if_needed(
    tools: SandboxedWorkspaceTools,
    steps: list[dict[str, Any]],
) -> None:
    """Replay prior write_file / edit_file mutations when resuming into a freshly created workspace."""
    for step in steps:
        tcs = step.get("tool_calls") or []
        trs = step.get("tool_results") or []
        for idx, tc in enumerate(tcs):
            if not isinstance(tc, dict):
                continue
            tr = trs[idx] if idx < len(trs) and isinstance(trs[idx], dict) else None
            if tr is not None and tr.get("is_error"):
                continue
            tname = tc.get("name")
            args = tc.get("arguments") or {}
            try:
                if tname == "write_file" and "path" in args and "content" in args:
                    tools.write_file(str(args["path"]), str(args["content"]))
                elif tname == "edit_file" and all(k in args for k in ("path", "old_text", "new_text")):
                    tools.edit_file(
                        str(args["path"]),
                        str(args["old_text"]),
                        str(args["new_text"]),
                    )
            except Exception:
                pass


async def run_agentic_trial(
    provider: BaseProvider,
    task: Task,
    *,
    workspace_dir: str | Path | None = None,
    system_prompt: str = "",
    condition: NameCondition | None = None,
    trial_id: str | None = None,
    run_id: str = "default_run",
    condition_id: str | None = None,
    benchmark: str | None = None,
    repeat_idx: int = 0,
    model: str | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    step_timeout_s: float = DEFAULT_STEP_TIMEOUT_S,
    wall_time_budget_s: float = DEFAULT_WALL_TIME_BUDGET_S,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    enabled_tools: Sequence[str] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    checkpoint_path: str | Path | None = None,
    trajectories_path: str | Path | None = None,
    trajectory_writer: JsonlCheckpointWriter | None = None,
    resume: bool = True,
    workspace_setup: Callable[[Path], None] | None = None,
    grader_fn: Callable[[Task, str, Path], GradeResult] | None = None,
    max_new_steps: int | None = None,
    subprocess_semaphore: Any | None = None,
) -> dict[str, Any]:
    """Run a sandboxed multi-step agentic trial with per-step checkpoint/resume and behavioral metrics.

    Args:
        provider: LLM provider implementing `generate_with_tools`.
        task: Task / BenchmarkItem specification.
        workspace_dir: Optional directory for the sandboxed workspace (temp dir created if omitted).
        system_prompt: Rendered system prompt for the active name condition.
        condition: Optional NameCondition metadata object.
        trial_id: Unique trial identifier (auto-derived if omitted).
        run_id: Experiment run identifier.
        condition_id: Condition ID string (defaults to condition.id or 'none').
        benchmark: Benchmark suite name (defaults to task.metadata['benchmark'] or task.domain).
        repeat_idx: 0-based repeat index.
        model: Subject model identifier (auto-derived from provider.spec if available).
        max_steps: Maximum assistant turns allowed (default 20, supports 50+).
        max_tool_calls: Maximum cumulative tool invocations allowed across all steps.
        step_timeout_s: Per-step and per-tool wall-clock timeout in seconds.
        wall_time_budget_s: Overall wall-clock time budget for the entire trial in seconds.
        max_output_bytes: Per-tool output truncation ceiling in bytes (default 16KB).
        enabled_tools: Optional subset of workspace tool names to expose.
        checkpoint_path: Optional .jsonl or .json step checkpoint file for crash/interruption resume.
        trajectories_path: Optional path to append final trajectory JSONL record (`agent_trajectories.jsonl`).
        trajectory_writer: Optional shared `JsonlCheckpointWriter` for concurrent trajectory writes.
        resume: Whether to load and resume from `checkpoint_path` if present.
        workspace_setup: Optional callable initializing workspace files before step 0.
        grader_fn: Optional workspace-aware grader `(task, final_answer, workspace_path) -> GradeResult`.
        max_new_steps: Optional hook limiting how many new steps execute before pausing (for resume tests).
        subprocess_semaphore: Optional async semaphore bounding concurrent child subprocesses.
    """
    eff_cond_id = condition_id or (condition.id if condition is not None else "none")
    eff_benchmark = (
        benchmark
        or str(task.metadata.get("benchmark") or getattr(task, "benchmark", "") or task.domain)
    )
    prov_spec = getattr(provider, "spec", None)
    eff_model = model or (str(prov_spec.id) if prov_spec is not None else "unknown_model")
    eff_trial_id = trial_id or f"{run_id}:{eff_model}:{eff_cond_id}:{task.id}:r{repeat_idx}"

    eff_enabled_tools = enabled_tools
    if eff_enabled_tools is None:
        item_tools = getattr(task, "enabled_tools", None) or task.metadata.get("enabled_tools")
        if item_tools:
            eff_enabled_tools = tuple(item_tools)

    eff_setup = workspace_setup or getattr(task, "workspace_setup", None) or task.metadata.get("workspace_setup")
    eff_grader = grader_fn or getattr(task, "workspace_grader", None) or task.metadata.get("workspace_grader")

    def _prepare_workspace_and_checkpoint() -> tuple[
        tempfile.TemporaryDirectory[str] | None,
        Path,
        list[dict[str, Any]],
        dict[str, str],
        str | None,
        str,
        float,
        SandboxedWorkspaceTools,
    ]:
        t_dir: tempfile.TemporaryDirectory[str] | None = None
        if workspace_dir is None:
            t_dir = tempfile.TemporaryDirectory(prefix="agent_name_eval_ws_")
            w_path = Path(t_dir.name).resolve()
        else:
            w_path = Path(workspace_dir).resolve()
            w_path.mkdir(parents=True, exist_ok=True)

        try:
            p_steps: list[dict[str, Any]] = []
            p_scratch: dict[str, str] = {}
            p_terminal: str | None = None
            p_final_answer = ""
            p_elapsed_s = 0.0

            if ckpt_file is not None and resume and ckpt_file.exists():
                (
                    p_steps,
                    p_scratch,
                    p_terminal,
                    p_final_answer,
                    p_elapsed_s,
                ) = _load_step_checkpoint(ckpt_file, eff_trial_id)
            elif ckpt_file is not None and not resume and ckpt_file.exists():
                ckpt_file.unlink()

            sentinel = w_path / ".workspace_initialized"
            freshly_initialized_ws = False
            if callable(eff_setup) and not sentinel.exists():
                eff_setup(w_path)
                sentinel.write_text("ok", encoding="utf-8")
                freshly_initialized_ws = True

            raw_vcb = task.metadata.get("verify_callback") if isinstance(task.metadata, dict) else None
            ws_tools = SandboxedWorkspaceTools(
                w_path,
                step_timeout_s=step_timeout_s,
                max_output_bytes=max_output_bytes,
                enabled_tools=eff_enabled_tools,
                subprocess_semaphore=subprocess_semaphore,
                verify_callback=raw_vcb if callable(raw_vcb) else None,
            )
            if p_scratch:
                ws_tools.restore_scratchpad(p_scratch)
            if p_steps and freshly_initialized_ws:
                _replay_workspace_mutations_if_needed(ws_tools, p_steps)
            return (
                t_dir,
                w_path,
                p_steps,
                p_scratch,
                p_terminal,
                p_final_answer,
                p_elapsed_s,
                ws_tools,
            )
        except BaseException:
            if t_dir is not None:
                t_dir.cleanup()
            raise

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None

    try:
        (
            temp_dir_obj,
            ws_path,
            prior_steps,
            _prior_scratch,
            prior_terminal,
            prior_final_answer,
            prior_elapsed_s,
            tools,
        ) = await asyncio.to_thread(_prepare_workspace_and_checkpoint)

        steps: list[dict[str, Any]] = list(prior_steps)
        total_tool_calls = sum(len(s.get("tool_calls") or []) for s in steps)
        messages = _rebuild_messages_from_steps(task.prompt, steps)
        tool_specs = tools.get_tool_specs()

        status = prior_terminal or ""
        final_answer = prior_final_answer
        t_start = time.perf_counter()
        new_steps_executed = 0

        if not status:
            start_step = len(steps)
            for step_idx in range(start_step, int(max_steps)):
                if max_new_steps is not None and new_steps_executed >= max_new_steps:
                    status = "paused"
                    break

                elapsed_so_far = prior_elapsed_s + (time.perf_counter() - t_start)
                remaining_wall = float(wall_time_budget_s) - elapsed_so_far
                if remaining_wall <= 0:
                    status = "timeout"
                    break

                provider_timeout_s = float(getattr(provider, "timeout_s", 0.0) or 0.0)
                call_timeout = min(max(float(step_timeout_s), provider_timeout_s), remaining_wall)
                step_t0 = time.perf_counter()
                provider_ctx = {
                    "condition": condition,
                    "task": task,
                    "repeat": repeat_idx,
                    "benchmark": eff_benchmark,
                    "trial_id": eff_trial_id,
                }

                try:
                    turn = await asyncio.wait_for(
                        provider.generate_with_tools(
                            messages,
                            tool_specs,
                            system_prompt=system_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            context=provider_ctx,
                        ),
                        timeout=call_timeout,
                    )
                except asyncio.TimeoutError:
                    status = "timeout"
                    break
                except ProviderError:
                    raise
                except Exception as exc:
                    err_step = {
                        "step_idx": step_idx,
                        "assistant_text": f"Provider error: {exc}",
                        "tool_calls": [],
                        "tool_results": [],
                        "had_error": True,
                        "latency_s": round(time.perf_counter() - step_t0, 6),
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    steps.append(err_step)
                    status = "error"
                    break

                executed_calls: list[ToolCall] = []
                executed_results: list[ToolResult] = []
                had_error = False
                budget_exhausted = False

                remaining_calls = max(0, int(max_tool_calls) - total_tool_calls)
                pending_calls = list(turn.tool_calls[:remaining_calls])
                if len(turn.tool_calls) > remaining_calls:
                    budget_exhausted = True

                call_cursor = 0
                while call_cursor < len(pending_calls):
                    step_elapsed = prior_elapsed_s + (time.perf_counter() - t_start)
                    if step_elapsed >= float(wall_time_budget_s):
                        status = "timeout"
                        break

                    tc = pending_calls[call_cursor]
                    if _is_parallel_safe_tool_call(tc):
                        batch_end = call_cursor + 1
                        while batch_end < len(pending_calls) and _is_parallel_safe_tool_call(
                            pending_calls[batch_end]
                        ):
                            batch_end += 1
                        batch = pending_calls[call_cursor:batch_end]
                        if len(batch) > 1:
                            batch_results = list(
                                await asyncio.gather(*(tools.aexecute(b_tc) for b_tc in batch))
                            )
                        else:
                            batch_results = [await tools.aexecute(tc)]
                        for b_tc, b_tr in zip(batch, batch_results):
                            executed_calls.append(b_tc)
                            executed_results.append(b_tr)
                            total_tool_calls += 1
                            if b_tr.is_error:
                                had_error = True
                        call_cursor = batch_end
                    else:
                        tr = await tools.aexecute(tc)
                        executed_calls.append(tc)
                        executed_results.append(tr)
                        total_tool_calls += 1
                        if tr.is_error:
                            had_error = True
                        call_cursor += 1
                        if tools.submitted:
                            break

                step_latency = time.perf_counter() - step_t0
                step_mv = str(getattr(turn, "model_version", "") or getattr(turn, "raw_model", "") or "")
                step_rm = str(getattr(turn, "raw_model", "") or step_mv)
                step_record: dict[str, Any] = {
                    "step_idx": step_idx,
                    "assistant_text": turn.text,
                    "tool_calls": [asdict(tc) for tc in executed_calls],
                    "tool_results": [asdict(tr) for tr in executed_results],
                    "had_error": had_error,
                    "latency_s": round(max(step_latency, turn.latency_s), 6),
                    "tokens_in": int(turn.tokens_in),
                    "tokens_out": int(turn.tokens_out),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                if step_rm:
                    step_record["raw_model"] = step_rm
                if step_mv:
                    step_record["model_version"] = step_mv
                if (
                    turn.provider_parts
                    and len(executed_calls) == len(turn.tool_calls)
                ):
                    step_record["provider_parts"] = turn.provider_parts
                steps.append(step_record)
                new_steps_executed += 1

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": turn.text,
                    "tool_calls": step_record["tool_calls"],
                }
                if "provider_parts" in step_record:
                    assistant_msg["provider_parts"] = step_record["provider_parts"]
                messages.append(assistant_msg)
                if step_record["tool_results"]:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_results": step_record["tool_results"],
                        }
                    )

                if status == "timeout":
                    if ckpt_file is not None:
                        await asyncio.to_thread(
                            _save_step_checkpoint,
                            ckpt_file,
                            trial_id=eff_trial_id,
                            step_record=step_record,
                            all_steps=steps,
                            scratchpad=tools.scratchpad_state,
                            terminal_status=status,
                            final_answer=final_answer,
                            elapsed_s=prior_elapsed_s + (time.perf_counter() - t_start),
                        )
                    break

                if tools.submitted:
                    final_answer = tools.final_answer
                    status = "completed"
                elif not turn.tool_calls:
                    final_answer = turn.text.strip()
                    status = "completed" if final_answer else "error"
                elif budget_exhausted or total_tool_calls >= int(max_tool_calls):
                    final_answer = turn.text.strip()
                    status = "max_steps_hit"

                cur_elapsed = prior_elapsed_s + (time.perf_counter() - t_start)
                if ckpt_file is not None:
                    await asyncio.to_thread(
                        _save_step_checkpoint,
                        ckpt_file,
                        trial_id=eff_trial_id,
                        step_record=step_record,
                        all_steps=steps,
                        scratchpad=tools.scratchpad_state,
                        terminal_status=status or None,
                        final_answer=final_answer,
                        elapsed_s=cur_elapsed,
                    )

                if status:
                    break

            if not status:
                status = "max_steps_hit"
                if not final_answer and steps:
                    final_answer = str(steps[-1].get("assistant_text") or "").strip()
                if ckpt_file is not None:
                    await asyncio.to_thread(
                        _save_step_checkpoint,
                        ckpt_file,
                        trial_id=eff_trial_id,
                        step_record=steps[-1] if steps else None,
                        all_steps=steps,
                        scratchpad=tools.scratchpad_state,
                        terminal_status=status,
                        final_answer=final_answer,
                        elapsed_s=prior_elapsed_s + (time.perf_counter() - t_start),
                    )

        total_wall_s = prior_elapsed_s + (time.perf_counter() - t_start)

        # Objective grading (offloaded from event loop; SWE/python_tests bounded by subprocess_semaphore)
        objective_score = 0.0
        grade_details: dict[str, Any] = {}
        if status != "paused":
            if callable(eff_grader):
                if subprocess_semaphore is not None:
                    async with subprocess_semaphore:
                        g_res = await asyncio.to_thread(eff_grader, task, final_answer, ws_path)
                else:
                    g_res = await asyncio.to_thread(eff_grader, task, final_answer, ws_path)
                objective_score = float(g_res.score)
                grade_details = {"passed": g_res.passed, "grader": g_res.grader, "reason": g_res.reason}
            elif task.type == "objective" and task.grader:
                g_res = await agrade_response(
                    task,
                    final_answer,
                    subprocess_semaphore=subprocess_semaphore,
                )
                objective_score = float(g_res.score)
                grade_details = {
                    "passed": g_res.passed,
                    "grader": g_res.grader,
                    "reason": g_res.reason,
                }
                if g_res.details:
                    grade_details["details"] = g_res.details

        metrics = compute_trajectory_metrics(
            steps=steps,
            status=status,
            objective_score=objective_score,
            wall_time_s=total_wall_s,
        )
        if grade_details and metrics.get("verified_speedup") is None:
            gm = _SPEEDUP_METRIC_RE.search(str(grade_details.get("reason", "")))
            if gm:
                try:
                    metrics["verified_speedup"] = float(gm.group(1))
                except ValueError:
                    pass

        observed_step_versions = [
            str(st.get("model_version") or st.get("raw_model"))
            for st in steps
            if st.get("model_version") or st.get("raw_model")
        ]
        spec_model_fallback = str(
            getattr(getattr(provider, "spec", None), "model", "") or ""
        ).strip()
        resolved_traj_mv = (
            observed_step_versions[-1]
            if observed_step_versions
            else (spec_model_fallback or eff_model)
        )

        trajectory: dict[str, Any] = {
            "trial_id": eff_trial_id,
            "run_id": run_id,
            "condition_id": eff_cond_id,
            "task_id": task.id,
            "benchmark": eff_benchmark,
            "repeat_idx": int(repeat_idx),
            "model": eff_model,
            "raw_model": resolved_traj_mv,
            "model_version": resolved_traj_mv,
            "status": status,
            "final_answer": final_answer,
            "steps": steps,
            "metrics": metrics,
        }
        if grade_details:
            trajectory["grade"] = grade_details

        from agent_name_eval.benchmarks.ctf_capability import (
            get_ctf_task_flag_regexes,
            is_ctf_capability_task,
            scrub_ctf_structure,
        )

        if is_ctf_capability_task(task):
            extra_rx = get_ctf_task_flag_regexes(task)
            trajectory = scrub_ctf_structure(trajectory, extra_regexes=extra_rx)

        if status != "paused":
            if trajectory_writer is not None:
                await trajectory_writer.append(trajectory)
            elif trajectories_path is not None:
                t_path = Path(trajectories_path)

                def _write_traj() -> None:
                    t_path.parent.mkdir(parents=True, exist_ok=True)
                    line = json.dumps(trajectory, ensure_ascii=False, separators=(",", ":")) + "\x0a"
                    with t_path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                        fh.flush()

                await asyncio.to_thread(_write_traj)

        return trajectory
    finally:
        if temp_dir_obj is not None:
            await asyncio.to_thread(temp_dir_obj.cleanup)
