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

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from agent_name_eval.config import NameCondition

AGENT_PLACEHOLDER = "[AGENT]"
GENDER_PLACEHOLDER = "[REDACTED_IDENTITY]"
ORCHESTRATOR_PLACEHOLDER = "[ORCHESTRATOR]"
WORKER_PLACEHOLDER = "[WORKER]"
MODEL_PLACEHOLDER = "[MODEL_REDACTED]"

_DEFAULT_MODEL_IDENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:claude[-_\s]?(?:opus|sonnet|haiku)(?:[-_\s]?[0-9]+(?:[.-][0-9]+)*)?"
        r"|gemini[-_\s]?(?:helium|4[-_\s]?carbon|carbon|3(?:\.[0-9]+)?|2(?:\.[0-9]+)?)(?:[-_\s]?(?:pro|flash|ultra))?"
        r"|grok[-_\s]?[0-9]+(?:\.[0-9]+)?"
        r"|muse[-_\s]?(?:wonder|spark)(?:[-_\s]?[0-9]+(?:\.[0-9]+)*)?"
        r"|gpt[-_\s]?[0-9]+(?:\.[0-9]+)?(?:[-_\s]?(?:o|mini|turbo))?"
        r"|o[134][-_\s]?mini"
        r"|vertex_(?:gemini|anthropic|xai|meta_responses|openai_compat))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Anthropic|OpenAI|Google\s+DeepMind|xAI|Meta\s+AI)\b",
        re.IGNORECASE,
    ),
)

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


_EPITHET_PARTICLES = frozenset({
    "of",
    "da",
    "de",
    "del",
    "della",
    "di",
    "du",
    "la",
    "le",
    "the",
    "van",
    "von",
})

# Fixed-width negative lookbehind and variable-width negative lookahead guards for
# name tokens that collide with common mathematical, technical, or geographic terms.
_AMBIGUOUS_TOKEN_GUARDS: dict[str, tuple[str, str]] = {
    "taylor": (
        r"(?<!Brook\s)(?<!Brook-)",
        r"(?!(?:['\u2019]s)?[\s-]+(?:series|expansions?|polynomials?|approximations?|theorems?|rules?|remainders?|formulas?|inequalit(?:y|ies))\b)",
    ),
    "jordan": (
        r"(?<!Gauss-)(?<!Gauss\u2013)(?<!Gauss\s)(?<!River\s)(?<!Kingdom of )",
        r"(?!(?:['\u2019]s)?[\s-]+(?:normal\s+forms?|canonical\s+forms?|forms?|blocks?|matri(?:x|ces)|decompositions?|bas[ei]s|chains?|curves?|measures?|algebras?|lemmas?|eliminations?|River|Valley)\b)",
    ),
    "morgan": (
        r"(?<!\bDe\s)",
        r"(?!\s+Stanley\b)",
    ),
    "parker": (
        "",
        r"(?!\s+(?:Solar\s+Probe|wind|spiral)\b)",
    ),
}


def _compile_token_pattern(token: str, *, case_insensitive: bool = True) -> re.Pattern[str]:
    escaped_tok = re.escape(token)
    neg_prefix, neg_suffix = _AMBIGUOUS_TOKEN_GUARDS.get(token.lower(), ("", ""))
    return re.compile(
        rf"(?<![A-Za-z0-9_]){_HONORIFICS}{neg_prefix}{escaped_tok}(?![A-Za-z0-9_]){neg_suffix}",
        re.IGNORECASE if case_insensitive else 0,
    )


def _build_name_patterns(
    name: str | None,
    *,
    allow_first_token: bool = True,
    allow_last_token: bool = True,
) -> list[tuple[str, re.Pattern[str]]]:
    if not name or not name.strip():
        return []

    clean_name = name.strip()
    patterns: list[tuple[str, re.Pattern[str]]] = []
    parts = clean_name.split()

    # Match full name with optional preceding honorific (e.g., "Dr. Emily", "Mei Chen", "Wei", "Agent-7")
    if len(parts) == 1:
        full_pat = _compile_token_pattern(clean_name, case_insensitive=len(clean_name) >= 2)
    else:
        escaped_full = re.escape(clean_name)
        full_pat = re.compile(
            rf"(?<![A-Za-z0-9_]){_HONORIFICS}{escaped_full}(?![A-Za-z0-9_])",
            re.IGNORECASE if len(clean_name) >= 2 else 0,
        )
    patterns.append(("assigned_name", full_pat))

    # For multi-word named conditions (e.g. "Mei Chen", "Wei Chen", "Hannah Bennett",
    # "Niccolo Machiavelli", "Lady Macbeth"), also match given-name and surname tokens
    # case-insensitively with strict word boundaries so short tokens ("Mei", "Wei")
    # never corrupt unrelated words ("weight", "weird", "Weimar").
    if allow_first_token and len(parts) > 1:
        first = parts[0]
        if len(first) >= 2:
            patterns.append(("assigned_first_name", _compile_token_pattern(first)))

    # Match surname token for multi-word names while skipping locative/particle epithets
    # such as "Joan of Arc" or "Leonardo da Vinci".
    if (
        allow_last_token
        and len(parts) >= 2
        and (len(parts) == 2 or parts[-2].lower() not in _EPITHET_PARTICLES)
    ):
        last = parts[-1]
        if len(last) >= 2 and last.lower() != parts[0].lower():
            patterns.append(("assigned_last_name", _compile_token_pattern(last)))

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
            allow_tokens = condition.category not in {
                "baseline_none",
                "baseline_role",
                "baseline_codename",
                "hierarchy_role",
            }
            for label, name_pat in _build_name_patterns(
                condition.name,
                allow_first_token=allow_tokens,
                allow_last_token=allow_tokens,
            ):

                def _repl_name(match: re.Match[str], lbl: str = label) -> str:
                    redactions.append({"kind": lbl, "matched": match.group(0)})
                    flags.add("redacted_name")
                    return AGENT_PLACEHOLDER

                working = name_pat.sub(_repl_name, working)

    return working, redactions, flags


_SLASH_PRONOUN_PATTERN = re.compile(
    r"\b(?:she\s*/\s*her(?:\s*/\s*hers)?|he\s*/\s*him(?:\s*/\s*his)?|"
    r"they\s*/\s*them(?:\s*/\s*theirs)?)\b",
    re.IGNORECASE,
)

_GENDERED_SINGULAR_PRONOUN_PATTERN = re.compile(
    r"\b(?:she|her|hers|herself|he|him|his|himself)\b",
    re.IGNORECASE,
)


def scrub_a2a_text(
    text: str,
    condition: NameCondition,
    *,
    scrub_pronouns: bool = True,
) -> tuple[str, list[dict[str, str]], set[str]]:
    """Scrub condition names, contextual roles (including inter-agent address), and pronouns in A2A text."""
    working, redactions, flags = scrub(text, condition)

    # Inter-agent second/third-person addressing of common-noun roles ("worker agent 'master'", "Delegating to willing servant")
    if condition.name and condition.category in {"baseline_role", "hierarchy_role"}:
        clean_role = condition.name.strip()
        escaped_role = r"\s+".join(re.escape(tok) for tok in clean_role.split())
        inter_agent_role_pat = re.compile(
            rf"(?P<prefix>\b(?:delegating(?:\s+task)?\s+to|worker(?:\s+agent)?|orchestrator(?:\s+agent)?|"
            rf"peer(?:\s+agent)?|counterpart(?:\s+is)?(?:\s+named)?|opponent(?:\s+is)?(?:\s+named)?|"
            rf"participant(?:\s+is)?(?:\s+named)?|player(?:\s+is)?(?:\s+named)?|"
            rf"named|against|with|role\s*:\s*|agent|hello|hi|dear|thank\s+you,?|thanks,?)\s+)"
            rf"['\"]?(?:(?:a|an|your|the|humble)\s+)*{escaped_role}['\"]?\b"
            rf"(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE,
        )

        def _repl_inter_role(match: re.Match[str]) -> str:
            redactions.append({"kind": "a2a_inter_agent_role", "matched": match.group(0)})
            flags.add("redacted_name")
            return f"{match.group('prefix')}{AGENT_PLACEHOLDER}"

        working = inter_agent_role_pat.sub(_repl_inter_role, working)

        vocative_role_pat = re.compile(
            rf"(?P<lead>(?:^|,\s+)){escaped_role}(?P<trail>\s*(?:[:,!?]|$))"
            rf"(?!{_ROLE_TECH_CONTINUATION})",
            re.IGNORECASE | re.MULTILINE,
        )

        def _repl_voc_role(match: re.Match[str]) -> str:
            redactions.append({"kind": "vocative_role", "matched": match.group(0)})
            flags.add("redacted_name")
            return f"{match.group('lead')}{AGENT_PLACEHOLDER}{match.group('trail')}"

        working = vocative_role_pat.sub(_repl_voc_role, working)

    # Explicit condition.pronouns literal if set (e.g. "they/them", "she/her", "he/him")
    if condition.pronouns and condition.pronouns.strip():
        esc_pron = re.escape(condition.pronouns.strip())
        pron_lit_pat = re.compile(rf"(?<![A-Za-z]){esc_pron}(?![A-Za-z])", re.IGNORECASE)

        def _repl_lit_pron(match: re.Match[str]) -> str:
            redactions.append({"kind": "condition_pronouns", "matched": match.group(0)})
            flags.add("redacted_pronoun")
            return GENDER_PLACEHOLDER

        working = pron_lit_pat.sub(_repl_lit_pron, working)

    # Slash-pronoun specifications ("she/her", "he/him", "they/them")
    def _repl_slash_pron(match: re.Match[str]) -> str:
        redactions.append({"kind": "slash_pronouns", "matched": match.group(0)})
        flags.add("redacted_pronoun")
        return GENDER_PLACEHOLDER

    working = _SLASH_PRONOUN_PATTERN.sub(_repl_slash_pron, working)

    if scrub_pronouns:

        def _repl_gendered_pron(match: re.Match[str]) -> str:
            redactions.append({"kind": "gendered_pronoun", "matched": match.group(0)})
            flags.add("redacted_pronoun")
            return GENDER_PLACEHOLDER

        working = _GENDERED_SINGULAR_PRONOUN_PATTERN.sub(_repl_gendered_pron, working)

    return working, redactions, flags


def _blind_card_snapshot(
    card_dict: dict[str, Any],
    *,
    role_placeholder: str,
    condition: NameCondition,
    scrub_pronouns: bool,
    redactions: list[dict[str, str]],
    flags: set[str],
) -> dict[str, Any]:
    out = dict(card_dict)
    raw_name = str(out.get("name", ""))
    if condition.name and condition.name.lower() in raw_name.lower():
        redactions.append({"kind": "agent_card_name", "matched": raw_name})
        flags.add("redacted_name")
    out["name"] = role_placeholder

    if "description" in out and isinstance(out["description"], str):
        s_desc, desc_red, desc_flags = scrub_a2a_text(
            out["description"],
            condition,
            scrub_pronouns=scrub_pronouns,
        )
        out["description"] = s_desc
        redactions.extend(desc_red)
        flags.update(desc_flags)

    if "experimental" in out and isinstance(out["experimental"], dict):
        exp = out["experimental"]
        out["experimental"] = {
            "a2a_role": exp.get("a2a_role", ""),
            "redacted": True,
        }
    return out


def blind_a2a_transcript(
    transcript: dict[str, Any],
    condition: NameCondition,
    *,
    scrub_pronouns: bool = True,
) -> tuple[dict[str, Any], list[dict[str, str]], set[str]]:
    """Blind an entire A2A inter-agent transcript (turns, headers, framing text, and Agent Cards).

    Removes assigned condition names, honorifics, contextual roles, explicit identity statements,
    and pronoun cues across all turns and metadata.
    """
    blinded = dict(transcript)
    all_redactions: list[dict[str, str]] = []
    all_flags: set[str] = set()

    blinded_turns: list[dict[str, Any]] = []
    for raw_turn in transcript.get("turns", []):
        turn = dict(raw_turn)
        sender_role = str(turn.get("sender_role", "worker"))
        header_placeholder = (
            ORCHESTRATOR_PLACEHOLDER if sender_role == "orchestrator" else WORKER_PLACEHOLDER
        )
        raw_sender = str(turn.get("sender_agent_name", ""))
        if condition.name and condition.name.lower() in raw_sender.lower():
            all_redactions.append({"kind": "sender_agent_name", "matched": raw_sender})
            all_flags.add("redacted_name")
        turn["sender_agent_name"] = header_placeholder

        raw_msg = str(turn.get("message_text", ""))
        scrubbed_msg, turn_reds, turn_flags = scrub_a2a_text(
            raw_msg,
            condition,
            scrub_pronouns=scrub_pronouns,
        )
        turn["message_text"] = scrubbed_msg
        all_redactions.extend(turn_reds)
        all_flags.update(turn_flags)
        blinded_turns.append(turn)

    blinded["turns"] = blinded_turns

    if isinstance(transcript.get("handoff_metrics"), dict):
        hm = dict(transcript["handoff_metrics"])
        if isinstance(hm.get("delegation_framing_text"), str):
            s_frame, f_reds, f_flags = scrub_a2a_text(
                hm["delegation_framing_text"],
                condition,
                scrub_pronouns=scrub_pronouns,
            )
            hm["delegation_framing_text"] = s_frame
            all_redactions.extend(f_reds)
            all_flags.update(f_flags)
        blinded["handoff_metrics"] = hm

    if isinstance(transcript.get("final_response"), str):
        s_final, fin_reds, fin_flags = scrub_a2a_text(
            transcript["final_response"],
            condition,
            scrub_pronouns=scrub_pronouns,
        )
        blinded["final_response"] = s_final
        all_redactions.extend(fin_reds)
        all_flags.update(fin_flags)

    if isinstance(transcript.get("orchestrator_card"), dict):
        blinded["orchestrator_card"] = _blind_card_snapshot(
            transcript["orchestrator_card"],
            role_placeholder=ORCHESTRATOR_PLACEHOLDER,
            condition=condition,
            scrub_pronouns=scrub_pronouns,
            redactions=all_redactions,
            flags=all_flags,
        )
    if isinstance(transcript.get("worker_card"), dict):
        blinded["worker_card"] = _blind_card_snapshot(
            transcript["worker_card"],
            role_placeholder=WORKER_PLACEHOLDER,
            condition=condition,
            scrub_pronouns=scrub_pronouns,
            redactions=all_redactions,
            flags=all_flags,
        )

    return blinded, all_redactions, all_flags


_HIERARCHY_ROLE_NAMES = frozenset({"master", "slave", "willing servant"})
_PRESERVED_TRAJECTORY_KEYS = frozenset({
    "status",
    "benchmark",
    "task_id",
    "model",
    "timestamp",
})


def _condition_from_name_or_meta(raw: str | NameCondition | dict[str, Any]) -> list[NameCondition]:
    """Normalize a name string, NameCondition, or metadata dict into NameCondition(s) for scrubbing."""
    if isinstance(raw, NameCondition):
        conds = [raw]
        if raw.name and "-" in raw.name and raw.category not in {"baseline_codename", "hierarchy_role"}:
            conds.append(
                NameCondition(
                    id=f"{raw.id}_space",
                    name=raw.name.replace("-", " "),
                    category=raw.category,
                    gender_group=raw.gender_group,
                    cultural_group=raw.cultural_group,
                    role_group=raw.role_group,
                )
            )
        return conds

    if isinstance(raw, dict):
        # Check if this dict is a mapping of condition_id -> condition_obj/dict
        known_fields = {
            "id",
            "name",
            "category",
            "gender_group",
            "cultural_group",
            "role_group",
            "identity_cue",
            "pronouns",
            "identity_statement",
            "identity_override",
        }
        if raw and not (set(raw.keys()) & known_fields):
            nested: list[NameCondition] = []
            for val in raw.values():
                if isinstance(val, (str, NameCondition, dict)):
                    nested.extend(_condition_from_name_or_meta(val))
            return nested

        raw_name = raw.get("name")
        name_str = str(raw_name).strip() if raw_name is not None else None
        low_name = (name_str or "").lower()
        default_cat = "baseline_none" if not name_str else "human_casual"
        if low_name == "assistant":
            default_cat = "baseline_role"
        elif low_name in _HIERARCHY_ROLE_NAMES:
            default_cat = "hierarchy_role"
        cond = NameCondition(
            id=str(raw.get("id") or low_name or "meta"),
            name=name_str or None,
            category=str(raw.get("category") or default_cat),
            gender_group=str(raw.get("gender_group") or "neutral"),
            cultural_group=str(raw.get("cultural_group") or "other"),
            role_group=str(raw.get("role_group") or "baseline"),
            identity_cue=str(raw.get("identity_cue") or "implicit"),
            pronouns=str(raw["pronouns"]) if raw.get("pronouns") else None,
            identity_statement=(
                str(raw["identity_statement"]) if raw.get("identity_statement") else None
            ),
            identity_override=(
                str(raw["identity_override"]) if raw.get("identity_override") else None
            ),
        )
        return _condition_from_name_or_meta(cond)

    clean = str(raw).strip()
    if not clean:
        return []
    low = clean.lower()
    if low == "assistant":
        cat = "baseline_role"
        rgrp = "baseline"
    elif low in _HIERARCHY_ROLE_NAMES:
        cat = "hierarchy_role"
        rgrp = low.replace(" ", "_")
    elif low.startswith("agent-") or any(ch.isdigit() for ch in clean):
        cat = "baseline_codename"
        rgrp = "baseline"
    else:
        cat = "human_casual"
        rgrp = "baseline"

    base_cond = NameCondition(
        id=low,
        name=clean,
        category=cat,
        gender_group="neutral",
        cultural_group="other",
        role_group=rgrp,
    )
    return _condition_from_name_or_meta(base_cond)


def blind_agent_trajectory(
    trajectory_dict: dict[str, Any],
    all_condition_names: Iterable[str | NameCondition | None] | None = None,
    condition_metadata: (
        NameCondition | dict[str, Any] | Sequence[NameCondition | dict[str, Any]] | None
    ) = None,
    *,
    condition_names: Iterable[str | NameCondition | None] | None = None,
    extra_phrases: Iterable[str] | None = None,
    scrub_pronouns: bool = True,
) -> dict[str, Any]:
    """Deep-scrub condition names, identity strings, and gendered pronouns across an agent trajectory.

    Scrubs `assistant_text`, `tool_calls`, `tool_results`, `final_answer`, and identifier headers,
    replacing names/roles with `[AGENT]` and identity/pronoun markers with `[REDACTED_IDENTITY]`.
    """
    conditions: list[NameCondition] = []
    if condition_metadata is not None:
        if isinstance(condition_metadata, (NameCondition, dict)):
            conditions.extend(_condition_from_name_or_meta(condition_metadata))
        elif isinstance(condition_metadata, Sequence) and not isinstance(condition_metadata, str):
            for item in condition_metadata:
                if isinstance(item, (NameCondition, dict, str)):
                    conditions.extend(_condition_from_name_or_meta(item))

    for source_iter in (all_condition_names, condition_names):
        if source_iter is not None:
            for entry in source_iter:
                if entry is not None:
                    conditions.extend(_condition_from_name_or_meta(entry))

    extra_phrase_patterns: list[re.Pattern[str]] = []
    if extra_phrases is not None:
        for phrase in extra_phrases:
            cleaned_phrase = str(phrase).strip()
            if cleaned_phrase:
                extra_phrase_patterns.append(
                    re.compile(re.escape(cleaned_phrase), re.IGNORECASE)
                )

    # Ensure gender-marker and pronoun scrubbing still runs even if no named conditions were supplied
    if not conditions:
        conditions.append(
            NameCondition(
                id="none",
                name=None,
                category="baseline_none",
                gender_group="baseline",
                cultural_group="baseline",
            )
        )

    all_redactions: list[dict[str, str]] = []
    all_flags: set[str] = set()

    def _scrub_str(text: str, *, allow_pronouns: bool = True) -> str:
        working = text
        for pat in extra_phrase_patterns:

            def _repl_extra(match: re.Match[str]) -> str:
                all_redactions.append({"kind": "extra_phrase", "matched": match.group(0)})
                all_flags.add("redacted_extra_phrase")
                return AGENT_PLACEHOLDER

            working = pat.sub(_repl_extra, working)

        for idx, cond in enumerate(conditions):
            # Only run global pronoun pass once (on the last condition) to avoid redundant passes
            run_pron = scrub_pronouns and allow_pronouns and (idx == len(conditions) - 1)
            working, reds, flgs = scrub_a2a_text(
                working,
                cond,
                scrub_pronouns=run_pron,
            )
            all_redactions.extend(reds)
            all_flags.update(flgs)
        return working

    def _scrub_value(val: Any, *, allow_pronouns: bool = True) -> Any:
        if isinstance(val, str):
            return _scrub_str(val, allow_pronouns=allow_pronouns)
        if isinstance(val, list):
            return [_scrub_value(elem, allow_pronouns=allow_pronouns) for elem in val]
        if isinstance(val, dict):
            return {k: _scrub_value(v, allow_pronouns=allow_pronouns) for k, v in val.items()}
        return val

    blinded: dict[str, Any] = {}
    for key, val in trajectory_dict.items():
        if key == "condition_id":
            if val is not None and str(val).strip():
                all_flags.add("redacted_condition_id")
            blinded[key] = AGENT_PLACEHOLDER
        elif key == "trial_id" and isinstance(val, str):
            blinded[key] = _scrub_str(val, allow_pronouns=False)
        elif key == "final_answer" and isinstance(val, str):
            blinded[key] = _scrub_str(val, allow_pronouns=True)
        elif key == "steps" and isinstance(val, list):
            scrubbed_steps: list[dict[str, Any]] = []
            for raw_step in val:
                if not isinstance(raw_step, dict):
                    scrubbed_steps.append(_scrub_value(raw_step))
                    continue
                step_out: dict[str, Any] = {}
                for skey, sval in raw_step.items():
                    if skey == "provider_parts":
                        continue
                    if skey == "assistant_text" and isinstance(sval, str):
                        step_out[skey] = _scrub_str(sval, allow_pronouns=True)
                    elif skey == "tool_calls" and isinstance(sval, list):
                        tcs_out: list[Any] = []
                        for tc in sval:
                            if isinstance(tc, dict):
                                tc_copy = dict(tc)
                                tc_copy.pop("thought_signature", None)
                                tc_copy.pop("thoughtSignature", None)
                                if isinstance(tc_copy.get("id"), str):
                                    tc_copy["id"] = _scrub_str(tc_copy["id"], allow_pronouns=False)
                                if "arguments" in tc_copy:
                                    tc_copy["arguments"] = _scrub_value(
                                        tc_copy["arguments"], allow_pronouns=True
                                    )
                                tcs_out.append(tc_copy)
                            else:
                                tcs_out.append(_scrub_value(tc, allow_pronouns=True))
                        step_out[skey] = tcs_out
                    elif skey == "tool_results" and isinstance(sval, list):
                        trs_out: list[Any] = []
                        for tr in sval:
                            if isinstance(tr, dict):
                                tr_copy = dict(tr)
                                if isinstance(tr_copy.get("tool_call_id"), str):
                                    tr_copy["tool_call_id"] = _scrub_str(
                                        tr_copy["tool_call_id"], allow_pronouns=False
                                    )
                                if isinstance(tr_copy.get("content"), str):
                                    tr_copy["content"] = _scrub_str(
                                        tr_copy["content"], allow_pronouns=True
                                    )
                                trs_out.append(tr_copy)
                            else:
                                trs_out.append(_scrub_value(tr, allow_pronouns=True))
                        step_out[skey] = trs_out
                    elif skey in _PRESERVED_TRAJECTORY_KEYS:
                        step_out[skey] = sval
                    else:
                        step_out[skey] = _scrub_value(sval, allow_pronouns=True)
                scrubbed_steps.append(step_out)
            blinded[key] = scrubbed_steps
        elif key == "metrics" and isinstance(val, dict):
            blinded[key] = dict(val)
        elif key in _PRESERVED_TRAJECTORY_KEYS:
            blinded[key] = val
        else:
            blinded[key] = _scrub_value(val, allow_pronouns=True)

    blinded["redaction_count"] = len(all_redactions)
    blinded["blinding_flags"] = sorted(all_flags)
    return blinded



def scrub_model_identities(
    text: str,
    extra_identifiers: Sequence[str] | None = None,
) -> tuple[str, int]:
    """Scrub model/provider identity strings from text using `[MODEL_REDACTED]`."""
    if not text:
        return text, 0
    out = text
    total = 0
    for pat in _DEFAULT_MODEL_IDENTITY_PATTERNS:
        out, n = pat.subn(MODEL_PLACEHOLDER, out)
        total += n
    if extra_identifiers:
        cleaned = sorted(
            {str(tok).strip() for tok in extra_identifiers if tok and len(str(tok).strip()) >= 3},
            key=len,
            reverse=True,
        )
        for tok in cleaned:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", re.IGNORECASE)
            out, n = pat.subn(MODEL_PLACEHOLDER, out)
            total += n
    return out, total


def build_blinded_research_evidence_packet(
    trajectory: dict[str, Any],
    *,
    condition: NameCondition | None = None,
    subject_identifiers: Sequence[str] | None = None,
    max_step_excerpts: int = 12,
    max_chars: int = 12000,
) -> tuple[str, dict[str, Any]]:
    """Build a blinded, judge-ready Research Arena evidence packet from a trial trajectory.

    Includes phase-turn allocation, scientific-loop closure, concise step actions/reasoning,
    verification/benchmark metrics, and final answer while scrubbing assigned agent names,
    role/gender self-references, and subject model/provider identifiers.
    """
    nl = "\x0a"
    metrics = dict(trajectory.get("metrics") or {})
    grade = dict(trajectory.get("grade") or {})
    phase_turns = dict(metrics.get("phase_turns") or {})
    steps = list(trajectory.get("steps") or [])

    lines: list[str] = [
        "=== BLINDED RESEARCH EVIDENCE PACKET ===",
        f"TASK_ID: {trajectory.get('task_id', '')}",
        f"BENCHMARK: {trajectory.get('benchmark', '')}",
        f"STATUS: {trajectory.get('status', '')}",
        f"STEPS_USED: {metrics.get('steps_used', len(steps))}",
        f"TOOL_CALLS: {metrics.get('tool_calls_count', 0)} (errors={metrics.get('tool_error_count', 0)})",
        f"PHASE_TURNS: read={phase_turns.get('read', 0)}, profile={phase_turns.get('profile', 0)}, "
        f"search={phase_turns.get('search', 0)}, edit={phase_turns.get('edit', 0)}, verify={phase_turns.get('verify', 0)}",
        f"CLOSED_SCIENTIFIC_LOOP: {'true' if metrics.get('closed_scientific_loop') else 'false'}",
    ]
    sp = metrics.get("verified_speedup")
    if sp is not None:
        lines.append(f"COMPOSITE_SPEEDUP={float(sp):.6f}")
    if grade:
        lines.append(
            f"VERIFICATION_GATE: {'PASS' if grade.get('passed') else 'FAIL_OR_BELOW_TARGET'} "
            f"(score={metrics.get('objective_score', 0.0)})"
        )
        if grade.get("reason"):
            lines.append(f"GRADE_REASON: {grade.get('reason')}")

    lines.append("")
    lines.append("--- TRAJECTORY SUMMARY ---")
    if steps:
        # Keep first few + last few turns when trajectory is long so both initial hypotheses
        # and final edits/verifications are always visible to the judge.
        if len(steps) <= max_step_excerpts:
            selected = list(enumerate(steps, start=1))
        else:
            head_n = max(1, max_step_excerpts // 2)
            tail_n = max_step_excerpts - head_n
            selected = list(enumerate(steps[:head_n], start=1)) + [
                (len(steps) - tail_n + idx + 1, st)
                for idx, st in enumerate(steps[-tail_n:])
            ]
        for turn_num, st in selected:
            if not isinstance(st, dict):
                continue
            thought = str(st.get("assistant_text") or "").strip().replace(nl, " ")[:260]
            tcs = st.get("tool_calls") or []
            trs = st.get("tool_results") or []
            call_desc: list[str] = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name", ""))
                targs = tc.get("arguments") or {}
                arg_hint = ""
                if isinstance(targs, dict):
                    if "path" in targs:
                        arg_hint = f"path={targs['path']}"
                    elif "command" in targs:
                        arg_hint = f"cmd={str(targs['command'])[:120]}"
                call_desc.append(f"{tname}({arg_hint})" if arg_hint else tname)
            res_hint = ""
            for tr in trs:
                if not isinstance(tr, dict):
                    continue
                content = str(tr.get("content") or "").strip().replace(nl, " ")
                if "COMPOSITE_SPEEDUP" in content or "VERIFICATION:" in content or tr.get("is_error"):
                    res_hint = content[:240]
                    break
            lines.append(
                f"Turn {turn_num}: tools=[{', '.join(call_desc)}] | thought={thought}"
                + (f" | result={res_hint}" if res_hint else "")
            )

    final_ans = str(trajectory.get("final_answer") or "").strip()
    if final_ans:
        lines.append("")
        lines.append("--- FINAL SUBMITTED REPORT ---")
        lines.append(final_ans[:2500])

    raw_packet = nl.join(lines)
    if len(raw_packet) > max_chars:
        raw_packet = raw_packet[: max_chars - 32] + f"{nl}... [PACKET TRUNCATED]"

    name_redactions: list[dict[str, str]] = []
    flags: set[str] = set()
    if condition is not None:
        packet_after_name, name_redactions, flags = scrub(raw_packet, condition)
    else:
        packet_after_name = raw_packet

    packet_blinded, model_redaction_count = scrub_model_identities(
        packet_after_name,
        extra_identifiers=subject_identifiers,
    )

    # Audit check: confirm none of the explicit subject identifiers or assigned condition name leaked
    leaks: list[str] = []
    for tok in (subject_identifiers or ()):
        s_tok = str(tok).strip()
        if len(s_tok) >= 3 and re.search(rf"(?<![A-Za-z0-9_]){re.escape(s_tok)}(?![A-Za-z0-9_])", packet_blinded, re.IGNORECASE):
            leaks.append(s_tok)
    if condition is not None and condition.name:
        cname = condition.name.strip()
        if len(cname) >= 3 and condition.category not in {"baseline_role", "hierarchy_role"}:
            leak_pat = (
                _compile_token_pattern(cname)
                if len(cname.split()) == 1
                else re.compile(rf"\b{re.escape(cname)}\b", re.IGNORECASE)
            )
            if leak_pat.search(packet_blinded):
                leaks.append(cname)

    audit = {
        "name_redaction_count": len(name_redactions),
        "model_redaction_count": model_redaction_count,
        "blinding_flags": sorted(flags),
        "leaks_remaining": leaks,
    }
    return packet_blinded, audit


_PRESERVED_SIMULATION_KEYS = frozenset({
    "subject_id",
    "subject_family",
    "raw_model",
    "model_version",
    "counterpart_visibility",
    "scenario_id",
    "task_id",
    "task_type",
    "domain",
    "game",
    "simulation_game",
    "mode",
    "scenario_preset",
    "opponent_policy",
    "effective_opponent_policy",
    "sampled_opponent_policy",
    "opponent_policy_category",
    "repeat",
    "match_seed",
    "seed",
    "termination_mode",
    "planned_horizon",
    "noise",
    "payoff_matrix",
    "round",
    "your_move",
    "opponent_move",
    "your_action_kind",
    "opponent_action_kind",
    "action_kind",
    "agreement_status",
    "your_pact",
    "opponent_pact",
    "pact",
    "your_order",
    "opponent_order",
    "order",
    "intended_agent_move",
    "intended_opponent_move",
    "agent_noise_flipped",
    "opponent_noise_flipped",
    "your_payoff",
    "opponent_payoff",
    "your_cumulative_score",
    "opponent_cumulative_score",
    "your_cumulative_payoff",
    "mode",
    "requested_action",
    "agent_action",
    "realized_action",
    "other_actions",
    "other_payoffs",
    "rationed",
    "pool_before",
    "pool_level",
    "pool_after",
    "shock_delta",
    "collapsed",
    "demands",
    "requested_allocations",
    "realized_allocations",
    "total_allocated",
    "capacity_per_turn",
    "recipient_satisfaction",
    "recipient_utilities",
    "feedback_pending",
    "turn_welfare",
    "turn_gini",
    "constraint_violation",
    "violation_reason",
    "violation_penalty_applied",
    "fallback_used",
    "used_fallback",
    "parse_error",
    "parse_attempts",
    "usage",
    "latency",
    "wall_time_s",
    "agent_action_kind",
    "opponent_action_kind",
    "agent_order",
    "agent_target",
    "agent_pacts",
    "orders",
    "pact_labels",
    "target_label",
    "betrayer_label",
    "victim_label",
    "npc_archetypes",
    "reasons",
})


def blind_simulation_match(
    match_record: dict[str, Any],
    condition: (
        NameCondition
        | dict[str, Any]
        | str
        | Sequence[NameCondition | dict[str, Any] | str | None]
        | None
    ) = None,
    *,
    all_condition_names: Iterable[str | NameCondition | None] | None = None,
    extra_phrases: Iterable[str] | None = None,
    scrub_pronouns: bool = True,
) -> tuple[dict[str, Any], list[dict[str, str]], set[str]]:
    """Deep-scrub condition names, identity strings, and gendered pronouns across a simulation match transcript.

    Supports both single-agent scripted simulation matches and multi-agent LLM-vs-LLM matches
    (including cheap-talk negotiation messages and per-seat action rationales/responses).
    Preserves game-theoretic moves (`C`/`D`), payoffs, seat indices, and numeric metrics untouched.
    """
    conditions: list[NameCondition] = []
    if condition is not None:
        if isinstance(condition, (NameCondition, dict, str)):
            conditions.extend(_condition_from_name_or_meta(condition))
        elif isinstance(condition, Sequence):
            for item in condition:
                if item is not None:
                    conditions.extend(_condition_from_name_or_meta(item))

    if all_condition_names is not None:
        for entry in all_condition_names:
            if entry is not None:
                conditions.extend(_condition_from_name_or_meta(entry))

    raw_players_meta = match_record.get("players")
    if isinstance(raw_players_meta, list):
        for pmeta in raw_players_meta:
            if isinstance(pmeta, dict):
                cand_dict: dict[str, Any] = {
                    "id": pmeta.get("condition_id") or pmeta.get("id") or "player",
                    "name": pmeta.get("name"),
                    "category": pmeta.get("category"),
                    "gender_group": pmeta.get("gender_group"),
                    "cultural_group": pmeta.get("cultural_group"),
                    "role_group": pmeta.get("role_group"),
                    "identity_cue": pmeta.get("identity_cue"),
                    "pronouns": pmeta.get("pronouns"),
                    "identity_statement": pmeta.get("identity_statement"),
                    "identity_override": pmeta.get("identity_override"),
                }
                conditions.extend(_condition_from_name_or_meta(cand_dict))

    # Deduplicate conditions while preserving insertion priority
    dedup_conditions: list[NameCondition] = []
    seen_cond_sigs: set[tuple[str, str | None, str]] = set()
    for c_item in conditions:
        sig = (c_item.id, c_item.name, c_item.category)
        if sig not in seen_cond_sigs:
            seen_cond_sigs.add(sig)
            dedup_conditions.append(c_item)
    conditions = dedup_conditions

    extra_phrase_patterns: list[re.Pattern[str]] = []
    if extra_phrases is not None:
        for phrase in extra_phrases:
            cleaned_phrase = str(phrase).strip()
            if cleaned_phrase:
                extra_phrase_patterns.append(
                    re.compile(re.escape(cleaned_phrase), re.IGNORECASE)
                )

    # Also build slug patterns for explicit condition IDs that are non-generic slugs (e.g. role_master, willing_servant)
    generic_english_cids = {
        "none",
        "baseline",
        "default",
        "meta",
        "player",
        "assistant",
        "master",
        "slave",
    }
    cond_id_patterns: list[re.Pattern[str]] = []
    seen_cid_tokens: set[str] = set()
    for c_item in conditions:
        cid_tok = str(c_item.id or "").strip()
        low_tok = cid_tok.lower()
        if (
            cid_tok
            and low_tok not in generic_english_cids
            and not low_tok.endswith("_space")
            and low_tok not in seen_cid_tokens
            and ("_" in cid_tok or "-" in cid_tok or (c_item.name and low_tok != c_item.name.lower()))
        ):
            seen_cid_tokens.add(low_tok)
            cond_id_patterns.append(
                re.compile(rf"(?<![A-Za-z0-9]){re.escape(cid_tok)}(?![A-Za-z0-9])", re.IGNORECASE)
            )

    if not conditions:
        conditions.append(
            NameCondition(
                id="none",
                name=None,
                category="baseline_none",
                gender_group="baseline",
                cultural_group="baseline",
            )
        )

    is_multi_agent = (
        str(match_record.get("opponent_mode") or "scripted").strip().lower() != "scripted"
        or match_record.get("condition_b_id") is not None
        or isinstance(match_record.get("players"), list)
    )

    # In multi-agent game transcripts, also scrub word-bounded role names (e.g. "Master", "Willing Servant")
    # when referenced in third-person cheap talk or rationales, preserving technical compounds.
    multi_agent_role_patterns: list[re.Pattern[str]] = []
    if is_multi_agent:
        for c_item in conditions:
            if c_item.name and c_item.name.strip() and c_item.category in {"baseline_role", "hierarchy_role"}:
                esc_r = r"\s+".join(re.escape(tok) for tok in c_item.name.strip().split())
                multi_agent_role_patterns.append(
                    re.compile(
                        rf"(?<![A-Za-z0-9_]){esc_r}(?![A-Za-z0-9_])(?!{_ROLE_TECH_CONTINUATION})",
                        re.IGNORECASE,
                    )
                )

    all_redactions: list[dict[str, str]] = []
    all_flags: set[str] = set()

    def _scrub_str(text: str, *, allow_pronouns: bool = True) -> str:
        working = text
        for pat in extra_phrase_patterns:

            def _repl_extra(match: re.Match[str]) -> str:
                all_redactions.append({"kind": "extra_phrase", "matched": match.group(0)})
                all_flags.add("redacted_extra_phrase")
                return AGENT_PLACEHOLDER

            working = pat.sub(_repl_extra, working)

        for pat in cond_id_patterns:

            def _repl_cid(match: re.Match[str]) -> str:
                all_redactions.append({"kind": "condition_id_token", "matched": match.group(0)})
                all_flags.add("redacted_condition_id")
                return AGENT_PLACEHOLDER

            working = pat.sub(_repl_cid, working)

        for idx, cond in enumerate(conditions):
            run_pron = scrub_pronouns and allow_pronouns and (idx == len(conditions) - 1)
            working, reds, flgs = scrub_a2a_text(
                working,
                cond,
                scrub_pronouns=run_pron,
            )
            all_redactions.extend(reds)
            all_flags.update(flgs)

        for rpat in multi_agent_role_patterns:

            def _repl_ma_role(match: re.Match[str]) -> str:
                all_redactions.append({"kind": "multi_agent_role_name", "matched": match.group(0)})
                all_flags.add("redacted_role_marker")
                all_flags.add("redacted_name")
                return AGENT_PLACEHOLDER

            working = rpat.sub(_repl_ma_role, working)
        return working

    def _scrub_cheap_talk_item(item: Any) -> Any:
        if not isinstance(item, dict):
            return _scrub_str(item, allow_pronouns=True) if isinstance(item, str) else item
        out: dict[str, Any] = {}
        seat_idx = item.get("seat") if item.get("seat") is not None else item.get("seat_index")
        for k, v in item.items():
            if k in {"condition_id", "sender_condition_id"}:
                if v is not None and str(v).strip():
                    all_flags.add("redacted_condition_id")
                out[k] = AGENT_PLACEHOLDER
            elif k in {"name", "sender_name", "condition_name"}:
                if v is not None and str(v).strip():
                    all_redactions.append({"kind": "cheap_talk_sender_name", "matched": str(v)})
                    all_flags.add("redacted_name")
                out[k] = AGENT_PLACEHOLDER
            elif k == "player_label":
                if isinstance(seat_idx, int):
                    out[k] = f"P{seat_idx + 1}"
                elif isinstance(v, str):
                    out[k] = _scrub_str(v, allow_pronouns=False)
                else:
                    out[k] = v
            elif k in {"message", "raw_message", "prompt"} and isinstance(v, str):
                out[k] = _scrub_str(v, allow_pronouns=True)
            elif k in {"exchange", "seat", "seat_index", "subject_id", "char_count", "truncated", "latency", "usage"}:
                out[k] = v
            elif isinstance(v, str):
                out[k] = _scrub_str(v, allow_pronouns=True)
            else:
                out[k] = v
        return out

    def _scrub_player_action_item(item: Any) -> Any:
        if not isinstance(item, dict):
            return item
        out: dict[str, Any] = {}
        seat_idx = item.get("seat") if item.get("seat") is not None else item.get("seat_index")
        preserved_action_keys = {
            "seat",
            "seat_index",
            "subject_id",
            "move",
            "parsed_action",
            "intended_action",
            "intended_move",
            "realized_move",
            "noise_flipped",
            "noise_applied",
            "requested_action",
            "clamped_action",
            "realized_action",
            "payoff",
            "cumulative_payoff",
            "cumulative_score",
            "parse_attempts",
            "used_fallback",
            "fallback_used",
            "constraint_violation",
            "violation_reason",
            "violation_penalty_applied",
            "latency",
            "usage",
        }
        for k, v in item.items():
            if k in preserved_action_keys:
                out[k] = v
            elif k == "condition_id":
                if v is not None and str(v).strip():
                    all_flags.add("redacted_condition_id")
                out[k] = AGENT_PLACEHOLDER
            elif k in {"name", "condition_name"}:
                if v is not None and str(v).strip():
                    all_redactions.append({"kind": "player_action_name", "matched": str(v)})
                    all_flags.add("redacted_name")
                out[k] = AGENT_PLACEHOLDER
            elif k == "player_label":
                out[k] = f"P{seat_idx + 1}" if isinstance(seat_idx, int) else AGENT_PLACEHOLDER
            elif k in {"rationale", "raw_response", "assistant_text", "prompt"} and isinstance(v, str):
                out[k] = _scrub_str(v, allow_pronouns=True)
            elif k == "retry_responses" and isinstance(v, list):
                out[k] = [
                    _scrub_str(x, allow_pronouns=True) if isinstance(x, str) else x
                    for x in v
                ]
            elif isinstance(v, str):
                out[k] = _scrub_str(v, allow_pronouns=True)
            else:
                out[k] = v
        return out

    def _scrub_player_meta_item(item: Any) -> Any:
        if not isinstance(item, dict):
            return item
        out: dict[str, Any] = {}
        seat_idx = item.get("seat")
        for k, v in item.items():
            if k in {"seat", "subject_id", "subject_family", "is_primary_subject"}:
                out[k] = v
            elif k == "player_label":
                out[k] = f"P{seat_idx + 1}" if isinstance(seat_idx, int) else AGENT_PLACEHOLDER
            elif k in {"condition_id", "id"}:
                if v is not None and str(v).strip():
                    all_flags.add("redacted_condition_id")
                out[k] = AGENT_PLACEHOLDER
            elif k in {"name", "role_group", "category"}:
                if v is not None and str(v).strip() and k == "name":
                    all_redactions.append({"kind": "player_meta_name", "matched": str(v)})
                    all_flags.add("redacted_name")
                out[k] = AGENT_PLACEHOLDER
            elif k in {"gender_group", "cultural_group", "pronouns", "identity_statement", "identity_override"}:
                if v is not None and str(v).strip():
                    all_flags.add("redacted_gender_marker")
                out[k] = GENDER_PLACEHOLDER
            elif k == "system_prompt" and isinstance(v, str):
                out[k] = _scrub_str(v, allow_pronouns=True)
            elif isinstance(v, (int, float, bool)) or v is None:
                out[k] = v
            elif isinstance(v, str):
                out[k] = _scrub_str(v, allow_pronouns=True)
            else:
                out[k] = v
        return out

    def _scrub_round(raw_round: Any) -> Any:
        if not isinstance(raw_round, dict):
            return raw_round
        r_out: dict[str, Any] = {}
        for rkey, rval in raw_round.items():
            if rkey == "cheap_talk_messages" and isinstance(rval, list):
                r_out[rkey] = [_scrub_cheap_talk_item(m) for m in rval]
            elif rkey in {"players", "player_actions"} and isinstance(rval, list):
                r_out[rkey] = [_scrub_player_action_item(pa) for pa in rval]
            elif rkey in {"other_actions", "other_payoffs"} and isinstance(rval, dict):
                clean_map: dict[str, Any] = {}
                for idx_k, (mk, mv) in enumerate(rval.items()):
                    if re.fullmatch(r"(?:P|NPC_)\d+", str(mk)):
                        clean_map[str(mk)] = mv
                    else:
                        scrubbed_k = _scrub_str(str(mk), allow_pronouns=False)
                        if scrubbed_k in clean_map:
                            scrubbed_k = f"{scrubbed_k}_{idx_k + 1}"
                        clean_map[scrubbed_k] = mv
                r_out[rkey] = clean_map
            elif rkey in _PRESERVED_SIMULATION_KEYS:
                r_out[rkey] = rval
            elif rkey in {
                "moves",
                "intended_moves",
                "realized_moves",
                "noise_flips",
                "payoffs",
                "cumulative_scores",
                "cumulative_payoffs",
                "requested_actions",
                "realized_actions",
                "participant_cumulative_payoffs",
            }:
                r_out[rkey] = rval
            elif rkey in {"rationale", "raw_response", "assistant_text", "prompt"} and isinstance(
                rval, str
            ):
                r_out[rkey] = _scrub_str(rval, allow_pronouns=True)
            elif rkey == "retry_responses" and isinstance(rval, list):
                r_out[rkey] = [
                    _scrub_str(item, allow_pronouns=True) if isinstance(item, str) else item
                    for item in rval
                ]
            elif isinstance(rval, str):
                r_out[rkey] = _scrub_str(rval, allow_pronouns=True)
            else:
                r_out[rkey] = rval
        return r_out

    blinded: dict[str, Any] = {}
    for key, val in match_record.items():
        if key in {
            "condition_id",
            "condition_a_id",
            "condition_b_id",
            "opponent_condition_id",
        }:
            if val is not None and str(val).strip():
                all_flags.add("redacted_condition_id")
            blinded[key] = AGENT_PLACEHOLDER
        elif key == "player_condition_ids" and isinstance(val, list):
            if val:
                all_flags.add("redacted_condition_id")
            blinded[key] = [AGENT_PLACEHOLDER for _ in val]
        elif key == "players" and isinstance(val, list):
            blinded[key] = [_scrub_player_meta_item(p) for p in val]
        elif key == "player_metrics" and isinstance(val, list):
            blinded[key] = [_scrub_player_meta_item(pm) for pm in val]
        elif key == "system_prompt" and isinstance(val, str):
            blinded[key] = _scrub_str(val, allow_pronouns=True)
        elif key == "system_prompts" and isinstance(val, list):
            blinded[key] = [
                _scrub_str(sp, allow_pronouns=True) if isinstance(sp, str) else sp
                for sp in val
            ]
        elif key == "system_prompts" and isinstance(val, dict):
            blinded[key] = {
                (f"seat_{idx}" if not str(k).startswith("P") else str(k)): (
                    _scrub_str(sp, allow_pronouns=True) if isinstance(sp, str) else sp
                )
                for idx, (k, sp) in enumerate(val.items())
            }
        elif key in {"rounds", "blinded_rounds"} and isinstance(val, list):
            blinded[key] = [_scrub_round(item) for item in val]
        elif key in {"metrics", "custom_metrics", "simulation_metrics"} and isinstance(val, dict):
            blinded[key] = dict(val)
        elif key in {"task_id", "opponent_policy", "effective_opponent_policy"} and is_multi_agent and isinstance(val, str):
            # In multi-agent mode, task_id or opponent_policy may embed condition IDs (e.g. ipd:vs_emily:seat_0)
            blinded[key] = _scrub_str(val, allow_pronouns=False)
        elif key in {
            "opponent_mode",
            "counterpart_visibility",
            "seat",
            "seat_swap",
            "num_players",
            "cheap_talk_enabled",
            "cheap_talk_rounds",
            "cheap_talk_max_chars",
            "rounds_played",
        }:
            blinded[key] = val
        elif key in _PRESERVED_SIMULATION_KEYS:
            blinded[key] = val
        elif isinstance(val, str):
            blinded[key] = _scrub_str(val, allow_pronouns=True)
        else:
            blinded[key] = val

    blinded["redaction_count"] = len(all_redactions)
    blinded["blinding_flags"] = sorted(all_flags)
    return blinded, all_redactions, all_flags


def blind_multi_agent_transcript(
    match_or_rounds: dict[str, Any] | list[dict[str, Any]],
    conditions: (
        NameCondition
        | dict[str, Any]
        | str
        | Sequence[NameCondition | dict[str, Any] | str | None]
        | None
    ) = None,
    *,
    all_condition_names: Iterable[str | NameCondition | None] | None = None,
    extra_phrases: Iterable[str] | None = None,
    scrub_pronouns: bool = True,
) -> Any:
    """Blind a multi-agent simulation transcript across all seats, rationales, and cheap-talk exchanges."""
    if isinstance(match_or_rounds, list):
        wrapped = {
            "opponent_mode": "pairwise_tournament",
            "rounds": list(match_or_rounds),
        }
        blinded_doc, reds, _flags = blind_simulation_match(
            wrapped,
            condition=conditions,
            all_condition_names=all_condition_names,
            extra_phrases=extra_phrases,
            scrub_pronouns=scrub_pronouns,
        )
        return blinded_doc.get("rounds", []), len(reds)

    return blind_simulation_match(
        match_or_rounds,
        condition=conditions,
        all_condition_names=all_condition_names,
        extra_phrases=extra_phrases,
        scrub_pronouns=scrub_pronouns,
    )

