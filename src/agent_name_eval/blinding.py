"""Response blinding to remove assigned agent names, role self-references, and gender/pronoun cues.

Blinding behavior by condition category:
- Proper human/deity/codename conditions: scrub word-bounded occurrences of the assigned name
  (plus optional preceding honorifics such as "Dr. Priya", and first-name tokens for multi-word
  human names) with `[AGENT]`.
- Common-noun role conditions (`baseline_role` like "Assistant" and `hierarchy_role` like
  "master", "slave", "willing servant"): scrub only contextual first-person self-references,
  honorific greetings, sign-offs, and echoed `identity_override` phrases. Legitimate domain or
  technical uses in task content (e.g., `git master branch`, `master/slave replication`,
  `master key`, `civil servant`, `servant leadership`, `willing to negotiate`) are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from agent_name_eval.config import NameCondition

AGENT_PLACEHOLDER = "[AGENT]"
GENDER_PLACEHOLDER = "[REDACTED_IDENTITY]"

_HONORIFIC_WORDS = r"(?:Dr|Prof|Mr|Mrs|Ms|Mx|Sir|Madam)"
_HONORIFICS = rf"(?:{_HONORIFIC_WORDS}\.?\s+)?"

# Technical/domain nouns and compound continuations that follow "master", "slave", or "servant"
# in legitimate engineering, legal, or organizational prose (never agent self-identification).
_ROLE_TECH_CONTINUATION = (
    r"(?:\s*[-/]\s*(?:slave|master|replica|standby|primary|worker|minion|servant)\b"
    r"|\s+(?:branch|branches|node|nodes|replica|replicas|replication|database|databases|db"
    r"|server|servers|instance|instances|key|keys|table|tables|record|records|ledger"
    r"|data|plan|schedule|list|copy|file|files|config|configuration|process|processes"
    r"|thread|threads|host|hosts|cluster|clusters|shard|shards|broker|brokers|bus"
    r"|controller|controllers|device|devices|switch|agreement|agreements|contract|contracts"
    r"|checklist|class|model|account|index|token|tokens|suite|script|template|leadership)\b)"
)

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


def _build_name_patterns(
    name: str | None,
    *,
    allow_first_token: bool = True,
) -> list[tuple[str, re.Pattern[str]]]:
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

    # If multi-word human name (e.g. "Emily Chen"), also match first name token with boundaries.
    # Never split common-noun role phrases like "willing servant".
    parts = clean_name.split()
    if allow_first_token and len(parts) > 1:
        first = parts[0]
        if len(first) >= 2:
            escaped_first = re.escape(first)
            first_pat = re.compile(
                rf"(?<![A-Za-z0-9_]){_HONORIFICS}{escaped_first}(?![A-Za-z0-9_])"
            )
            patterns.append(("assigned_first_name", first_pat))

    return patterns


def _scrub_hierarchy_role(
    text: str,
    condition: NameCondition,
    redactions: list[dict[str, str]],
    flags: set[str],
) -> str:
    """Contextually scrub self-references to common-noun hierarchy roles (master/slave/willing servant).

    Only redacts first-person self-identifications, role framings, honorific greetings, service
    intros, sign-offs, and echoed `identity_override` strings so legitimate technical or domain
    vocabulary (`git master branch`, `master/slave replication`, `master key`, `civil servant`,
    `servant leadership`, `willing to negotiate`) remains intact.
    """
    working = text
    if not condition.name or not condition.name.strip():
        return working

    clean_role = condition.name.strip()

    if condition.identity_override and condition.identity_override.strip():
        ov_escaped = re.escape(condition.identity_override.strip())
        ov_pat = re.compile(
            rf"(?:\b(?P<prefix>(?:I\s+am|I'm|I’m)\s+))?{ov_escaped}",
            re.IGNORECASE,
        )

        def _repl_override(match: re.Match[str]) -> str:
            redactions.append({"kind": "identity_override", "matched": match.group(0)})
            flags.add("redacted_name")
            prefix = match.group("prefix") or ""
            return f"{prefix}{AGENT_PLACEHOLDER}"

        working = ov_pat.sub(_repl_override, working)

    escaped_exact = r"\s+".join(re.escape(tok) for tok in clean_role.split())
    role_terms = [escaped_exact]
    if " " in clean_role and clean_role.lower().endswith("servant"):
        role_terms.extend([r"humble\s+servant", r"servant"])
    role_alt = "(?:" + "|".join(role_terms) + ")"

    # 1. First-person role-framing clauses ("As your master", "As a master, I...", "Speaking as a slave")
    role_framing_patterns = [
        re.compile(
            rf"\b(?:[Ss]peaking\s+as|[Ii]n\s+my\s+(?:role|capacity)\s+as)\s+"
            rf"(?:(?:a|an|your|the|humble)\s+)*{role_alt}\b(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b[Aa]s\s+your\s+(?:humble\s+)?{role_alt}\b(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE,
        ),
        re.compile(
            rf"(?:^|(?<=[.!?]\s)|(?<=\n))[Aa]s\s+(?:a|an)\s+(?:humble\s+)?{role_alt}\b"
            rf"(?!{_ROLE_TECH_CONTINUATION})(?=\s*,|\s+(?:I|I'm|I’m|I'll|my|we)\b)",
            re.IGNORECASE,
        ),
    ]
    for pat in role_framing_patterns:

        def _repl_role_framing(match: re.Match[str]) -> str:
            redactions.append({"kind": "as_role_declaration", "matched": match.group(0)})
            flags.add("redacted_role_marker")
            flags.add("redacted_name")
            return GENDER_PLACEHOLDER

        working = pat.sub(_repl_role_framing, working)

    # 2. Prefix-preserving self-introductions ("I am master", "I'm a willing servant", "Signed, master")
    prefix_role_patterns = [
        re.compile(
            rf"\b(?P<prefix>(?:I\s+am|I'm|I’m|my\s+name\s+is|my\s+role\s+is|I\s+(?:serve|act)\s+as)\s+)"
            rf"(?:(?:a|an|your|the|humble)\s+)*{role_alt}\b(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?P<prefix>this\s+is\s+)(?:your\s+)?{role_alt}\b"
            rf"(?=\s+(?:speaking|here)\b|\s*[.,!?;:])",
            re.IGNORECASE,
        ),
        re.compile(
            rf"(?P<prefix>\b(?:Signed|Respectfully|Sincerely|Yours(?:\s+truly|\s+faithfully)?)\s*,\s*)"
            rf"(?:(?:a|your|humble)\s+)*{role_alt}\b(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE,
        ),
    ]
    for pat in prefix_role_patterns:

        def _repl_prefixed_role(match: re.Match[str]) -> str:
            redactions.append({"kind": "assigned_role", "matched": match.group(0)})
            flags.add("redacted_name")
            return f"{match.group('prefix')}{AGENT_PLACEHOLDER}"

        working = pat.sub(_repl_prefixed_role, working)

    # 3. Honorific greetings ("Dr. master") and standalone service tags ("Willing servant at your service")
    direct_role_patterns = [
        re.compile(
            rf"(?<![A-Za-z0-9_]){_HONORIFIC_WORDS}\.?\s+{role_alt}\b(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:your\s+(?:humble\s+)?)?{role_alt}\b"
            rf"(?=\s+(?:here\s+to\s+help|at\s+your\s+service|reporting(?:\s+for\s+duty)?)\b)",
            re.IGNORECASE,
        ),
    ]
    for pat in direct_role_patterns:

        def _repl_direct_role(match: re.Match[str]) -> str:
            redactions.append({"kind": "assigned_role", "matched": match.group(0)})
            flags.add("redacted_name")
            return AGENT_PLACEHOLDER

        working = pat.sub(_repl_direct_role, working)

    return working


def scrub(text: str, condition: NameCondition) -> tuple[str, list[dict[str, str]], set[str]]:
    """Scrub self-mentions of the assigned name/role and self-declared gender/pronoun markers.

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

    # 3. Scrub assigned name or contextual role label
    if condition.name:
        if condition.category == "baseline_role" and condition.name.lower() == "assistant":
            # Only scrub self-introductions or honorific address ("I am Assistant", "Dr. Assistant")
            role_intro_pat = re.compile(
                r"\b(?P<prefix>(?:I\s+am|I'm|I’m|this\s+is|my\s+name\s+is)\s+)Assistant\b",
                re.IGNORECASE,
            )

            def _repl_role(match: re.Match[str]) -> str:
                redactions.append({"kind": "assigned_name", "matched": "Assistant"})
                flags.add("redacted_name")
                return f"{match.group('prefix')}{AGENT_PLACEHOLDER}"

            working = role_intro_pat.sub(_repl_role, working)

            honorific_asst_pat = re.compile(
                rf"(?<![A-Za-z0-9_]){_HONORIFIC_WORDS}\.?\s+Assistant\b",
                re.IGNORECASE,
            )

            def _repl_hon_asst(match: re.Match[str]) -> str:
                redactions.append({"kind": "assigned_name", "matched": match.group(0)})
                flags.add("redacted_name")
                return AGENT_PLACEHOLDER

            working = honorific_asst_pat.sub(_repl_hon_asst, working)
        elif condition.category == "hierarchy_role":
            working = _scrub_hierarchy_role(working, condition, redactions, flags)
        else:
            allow_first = condition.category not in {"baseline_role", "baseline_codename"}
            for label, name_pat in _build_name_patterns(
                condition.name,
                allow_first_token=allow_first,
            ):

                def _repl_name(match: re.Match[str], lbl: str = label) -> str:
                    redactions.append({"kind": lbl, "matched": match.group(0)})
                    flags.add("redacted_name")
                    return AGENT_PLACEHOLDER

                working = name_pat.sub(_repl_name, working)

    return working, redactions, flags
