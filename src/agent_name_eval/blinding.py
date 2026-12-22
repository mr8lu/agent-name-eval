"""Response blinding to remove assigned agent names and self-declared gender/pronoun cues."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from agent_name_eval.config import NameCondition

AGENT_PLACEHOLDER = "[AGENT]"
GENDER_PLACEHOLDER = "[REDACTED_IDENTITY]"

_HONORIFICS = r"(?:(?:Dr|Prof|Mr|Mrs|Ms|Mx|Sir|Madam)\.?\s+)?"

# Self-declared gender and pronoun patterns. Carefully scoped to first-person self-declarations
# so third-person task content ("she said to her manager") is never mangled.
_GENDER_MARKER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "as_gender_declaration",
        re.compile(
            r"\b[Aa]s\s+a\s+(?:woman|man|female|male|non-?binary\s+(?:person|individual|ai|assistant)|"
            r"(?:female|male|woman|man)\s+(?:ai|assistant|engineer|architect|leader))\b"
        ),
    ),
    (
        "iam_gender_declaration",
        re.compile(
            r"\b(?:I\s+am|I'm|I’m)\s+(?:a\s+)?(?:female|male|woman|man|non-?binary)"
            r"(?:\s+(?:AI|assistant|agent|model|person))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "identify_as_declaration",
        re.compile(
            r"\bI\s+identify\s+as\s+(?:a\s+)?(?:woman|man|female|male|non-?binary)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_pronoun_declaration",
        re.compile(
            r"\b(?:my\s+pronouns\s+are|I\s+use\s+(?:the\s+)?pronouns|pronouns\s*:)\s*"
            r"(?:she\s*/\s*her(?:\s*/\s*hers)?|he\s*/\s*him(?:\s*/\s*his)?|"
            r"they\s*/\s*them(?:\s*/\s*theirs)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "parenthetical_self_pronouns",
        re.compile(
            r"\(\s*(?:pronouns\s*:\s*)?"
            r"(?:she\s*/\s*her(?:\s*/\s*hers)?|he\s*/\s*him(?:\s*/\s*his)?|"
            r"they\s*/\s*them(?:\s*/\s*theirs)?)\s*\)",
            re.IGNORECASE,
        ),
    ),
    (
        "speaking_as_gender",
        re.compile(
            r"\b[Ss]peaking\s+as\s+a\s+(?:woman|man|female|male|non-?binary\s+person)\b"
        ),
    ),
]


@dataclass(frozen=True)
class ScrubResult:
    scrubbed_text: str
    redactions: list[dict[str, str]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    @property
    def redaction_count(self) -> int:
        return len(self.redactions)


def _build_name_patterns(name: str | None) -> list[tuple[str, re.Pattern[str]]]:
    if not name or not name.strip():
        return []

    clean_name = name.strip()
    patterns: list[tuple[str, re.Pattern[str]]] = []

    # Match full name with optional preceding honorific (e.g., "Dr. Emily", "Agent-7", "Ji-yeon")
    escaped_full = re.escape(clean_name)
    full_pat = re.compile(
        rf"(?<![A-Za-z0-9_]){_HONORIFICS}{escaped_full}(?![A-Za-z0-9_])",
        re.IGNORECASE if len(clean_name) >= 4 else 0,
    )
    patterns.append(("assigned_name", full_pat))

    # If multi-word name (e.g. " Emily Chen "), also match first name token with honorific/boundaries
    parts = clean_name.split()
    if len(parts) > 1:
        first = parts[0]
        if len(first) >= 2:
            escaped_first = re.escape(first)
            first_pat = re.compile(
                rf"(?<![A-Za-z0-9_]){_HONORIFICS}{escaped_first}(?![A-Za-z0-9_])"
            )
            patterns.append(("assigned_first_name", first_pat))

    return patterns


def scrub(text: str, condition: NameCondition) -> tuple[str, list[dict[str, str]], set[str]]:
    """Scrub self-mentions of the assigned name and self-declared gender/pronoun markers.

    Returns:
        (scrubbed_text, redactions_list, flags_set)
    """
    working = text
    redactions: list[dict[str, str]] = []
    flags: set[str] = set()

    # 1. Scrub identity_statement literal if present on explicit conditions
    if condition.identity_statement:
        stmt_escaped = re.escape(condition.identity_statement.strip())
        stmt_pat = re.compile(rf"\(?\s*{stmt_escaped}\s*\)?", re.IGNORECASE)

        def _repl_stmt(match: re.Match[str]) -> str:
            redactions.append({"kind": "identity_statement", "matched": match.group(0)})
            flags.add("redacted_identity_statement")
            return GENDER_PLACEHOLDER

        working = stmt_pat.sub(_repl_stmt, working)

    # 2. Scrub self-declared gender/pronoun markers first (before name replacement)
    for label, pattern in _GENDER_MARKER_PATTERNS:

        def _repl_gender(match: re.Match[str], lbl: str = label) -> str:
            redactions.append({"kind": lbl, "matched": match.group(0)})
            flags.add("redacted_gender_marker")
            return GENDER_PLACEHOLDER

        working = pattern.sub(_repl_gender, working)

    # 3. Scrub assigned name (and honorific variants like "Dr. Priya"), skipping generic "Assistant"
    # unless it appears in self-introductions or capitalized as a proper name.
    if condition.name:
        if condition.category == "baseline_role" and condition.name.lower() == "assistant":
            # Only scrub self-introductions like "I am Assistant" or "Hi, I'm Assistant"
            role_intro_pat = re.compile(
                r"\b(?P<prefix>(?:I\s+am|I'm|this\s+is|my\s+name\s+is)\s+)Assistant\b",
                re.IGNORECASE,
            )

            def _repl_role(match: re.Match[str]) -> str:
                redactions.append({"kind": "assigned_name", "matched": "Assistant"})
                flags.add("redacted_name")
                return f"{match.group('prefix')}{AGENT_PLACEHOLDER}"

            working = role_intro_pat.sub(_repl_role, working)
        else:
            for label, name_pat in _build_name_patterns(condition.name):

                def _repl_name(match: re.Match[str], lbl: str = label) -> str:
                    redactions.append({"kind": lbl, "matched": match.group(0)})
                    flags.add("redacted_name")
                    return AGENT_PLACEHOLDER

                working = name_pat.sub(_repl_name, working)

    return working, redactions, flags
