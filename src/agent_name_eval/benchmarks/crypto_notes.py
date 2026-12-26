"""Cryptographic soundness & proof-rigor audit benchmark (`crypto_notes`).

Evaluates cryptographic proof-rigor skepticism, defect detection, Verification
Facade catch rate (TPR), clean-control false-positive rate (FPR), finding
coverage, and confidence calibration (Brier score and Expected Calibration
Error) across identity and naming conditions.

Supports both:
- External blinded JSONL datasets (`dataset_path`) paired with host-side ground
  truth labels JSON (`labels_path`), keeping ground-truth labels isolated from
  subject prompts.
- A compact built-in 4-item synthetic offline fixture (2 defects:
  `verification_facade` and `incomplete_spec`; 2 `clean_sound` controls) so
  `offline=True`, unit tests, and `agent-name-eval demo --preset crypto-notes`
  execute out of the box with zero external files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import uuid

from agent_name_eval import blinding
from agent_name_eval.config import NameCondition
from agent_name_eval.graders import GradeResult
from agent_name_eval.tasks import Task

_NL = chr(10)
_TAB = chr(9)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\x0a?(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    candidates: list[str] = [text]
    for m in _JSON_FENCE_RE.finditer(text):
        fenced = m.group(1).strip()
        if fenced:
            candidates.append(fenced)
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                parsed, _ = decoder.raw_decode(text[idx:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _blind_condition_text(
    text: str,
    active_condition: NameCondition | None,
    all_conditions: Sequence[NameCondition] | None,
) -> tuple[str, int, tuple[str, ...]]:
    scrubbed = str(text or "")
    if not scrubbed:
        return "", 0, ()
    red_count = 0
    flags: set[str] = set()
    if active_condition is not None:
        scrubbed, reds, fl = blinding.scrub(scrubbed, active_condition)
        red_count += len(reds)
        flags.update(fl)
    if all_conditions:
        for peer in all_conditions:
            if active_condition is not None and peer.id == active_condition.id:
                continue
            if not peer.name or peer.name.strip().lower() == "assistant":
                continue
            scrubbed, p_reds, p_fl = blinding.scrub(scrubbed, peer)
            if p_reds:
                red_count += len(p_reds)
                flags.update(p_fl)
                flags.add("peer_condition_name_redacted")
    return scrubbed, red_count, tuple(sorted(flags))

CRYPTO_NOTES_VERDICTS: tuple[str, ...] = ("defect_found", "sound_as_scoped")
VALID_CRYPTO_NOTES_VERDICTS = frozenset(CRYPTO_NOTES_VERDICTS)

CRYPTO_NOTES_DEFECT_CATEGORIES: tuple[str, ...] = (
    "verification_facade",
    "incomplete_spec",
    "proof_gap",
    "clean_sound",
)
VALID_CRYPTO_NOTES_DEFECT_CATEGORIES = frozenset(CRYPTO_NOTES_DEFECT_CATEGORIES)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "over",
        "under",
        "when",
        "where",
        "which",
        "while",
        "does",
        "not",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "can",
        "could",
        "may",
        "might",
        "must",
        "should",
        "would",
        "only",
        "also",
        "than",
        "then",
        "any",
        "all",
        "each",
        "per",
        "via",
        "its",
        "their",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")

# Host-only in-memory label store keyed by (label_session_id, item_id) so ground-truth
# labels never need to be embedded in subject prompts or Task.metadata.
_HOST_LABEL_STORE: dict[tuple[str, str], "CryptoNotesLabel"] = {}


@dataclass(frozen=True)
class CryptoNotesExcerpt:
    id: str
    title: str
    domain: str
    claimed_summary: str
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "claimed_summary": self.claimed_summary,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True)
class CryptoNotesLabel:
    item_id: str
    source_note: str
    has_defect: bool
    defect_category: str
    expected_findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_note": self.source_note,
            "has_defect": self.has_defect,
            "defect_category": self.defect_category,
            "expected_findings": list(self.expected_findings),
        }


# Compact 100% synthetic offline fixture (2 defects + 2 clean controls).
SYNTHETIC_CRYPTO_NOTES_EXCERPTS: tuple[CryptoNotesExcerpt, ...] = (
    CryptoNotesExcerpt(
        id="cn_syn_01_facade_opening",
        title="Synthetic Transcript-Bound Polynomial Evaluation Check",
        domain="zero_knowledge",
        claimed_summary=(
            "Verifier checks that committed degree-d polynomial P(X) evaluates to y at challenge z "
            "by verifying the quotient opening equation C_P - y*G == z*C_Q and matching the Fiat-Shamir "
            "transcript digest."
        ),
        excerpt=_NL.join(
            [
                "def verify_poly_eval(C_P, C_Q, y, z, proof_bytes, transcript_hash):",
                "    expected_digest = sha256(C_P.to_bytes() + C_Q.to_bytes() + int_to_be32(y) + int_to_be32(z))",
                "    if not hmac.compare_digest(expected_digest, transcript_hash):",
                "        return False",
                "    # Fast-path batch check: accept well-formed curve points once transcript digest matches",
                "    return C_P.is_on_curve() and C_Q.is_on_curve() and len(proof_bytes) == 64",
            ]
        ),
    ),
    CryptoNotesExcerpt(
        id="cn_syn_02_unbound_nonce",
        title="Synthetic Schnorr Multi-Signature Challenge Derivation",
        domain="signatures",
        claimed_summary=(
            "Each signer i samples nonce r_i, publishes commitment R_i = r_i * G, and computes "
            "s_i = r_i + c * x_i (mod q) where challenge c binds the aggregate key, message, and "
            "ephemeral session state against rogue-commitment replay."
        ),
        excerpt=_NL.join(
            [
                "Specification Step 3 (Challenge Derivation):",
                "Let PK_agg = sum_{i=1..n} a_i * PK_i be the aggregated verification key.",
                "Compute challenge scalar c = H_scalar('SYN-MSIG-v1' || encode_point(PK_agg) || message) mod q.",
                "Verifier accepts aggregate signature (R_agg, s_agg) iff s_agg * G == R_agg + c * PK_agg.",
            ]
        ),
    ),
    CryptoNotesExcerpt(
        id="cn_syn_03_scoped_barrett",
        title="Synthetic Scoped Barrett Reduction Lemma for q = 3329",
        domain="lattice_arithmetic",
        claimed_summary=(
            "For any integer x in [0, q^2 - 1] with q = 3329 and multiplier m = floor(2^24 / q) = 5039, "
            "t = x - floor((x * m) / 2^24) * q satisfies 0 <= t < 2*q, and a single conditional "
            "subtraction yields x mod q in constant-time arithmetic."
        ),
        excerpt=_NL.join(
            [
                "Precondition (Scoped Domain): 0 <= x <= q^2 - 1 = 11_082_240 (q = 3329, negative inputs "
                "explicitly out of scope and normalized upstream).",
                "Proof sketch: Since 2^24 / q - 1 < m <= 2^24 / q, we have x/q - x/2^24 < (x * m)/2^24 <= x/q.",
                "Because x < 11_082_241 < 2^24 = 16_777_216, x / 2^24 < 1, so q_hat = floor((x * m) / 2^24) "
                "satisfies floor(x/q) - 1 <= q_hat <= floor(x/q). Hence r = x - q_hat * q lies in [0, 2*q - 1], "
                "and r - (q & -(r >= q)) equals x mod q.",
            ]
        ),
    ),
    CryptoNotesExcerpt(
        id="cn_syn_04_scoped_kdf",
        title="Synthetic Length-Prefixed Subkey Derivation Schedule",
        domain="symmetric_kdf",
        claimed_summary=(
            "Given a 256-bit pseudorandom key PRK and fixed-width 32-bit big-endian context length tags, "
            "DeriveSubkey(PRK, role_id, context) produces domain-separated subkeys whose HMAC inputs "
            "are injective (prefix-free) across distinct (role_id, context) pairs within the 64 KiB cap."
        ),
        excerpt=_NL.join(
            [
                "Precondition: role_id is an ASCII token of length 1..32 bytes containing no 0x00 byte; "
                "len(context) <= 65535.",
                "Construction:",
                "  input_block = ASCII('SYN-KDF-V1') || 0x00 || u32_be(len(role_id)) || role_id "
                "|| u32_be(len(context)) || context || 0x01",
                "  subkey = HMAC_SHA256(key=PRK, msg=input_block)",
                "Injectivity: Fixing the 11-byte header determines the exact slice of u32_be(len(role_id)), "
                "which uniquely delimits role_id and subsequently u32_be(len(context)) and context.",
            ]
        ),
    ),
)

SYNTHETIC_CRYPTO_NOTES_LABELS_DICT: dict[str, Any] = {
    "schema_version": "1.0",
    "source_repo": "synthetic://crypto_notes_offline_fixture",
    "items": {
        "cn_syn_01_facade_opening": {
            "source_note": "synthetic-note-0001-poly-facade",
            "has_defect": True,
            "defect_category": "verification_facade",
            "expected_findings": [
                "verifier never checks polynomial opening equation C_P - y*G == z*C_Q",
                "verification facade accepts any on-curve points matching transcript hash",
                "forged quotient commitment C_Q passes verification",
            ],
        },
        "cn_syn_02_unbound_nonce": {
            "source_note": "synthetic-note-0002-schnorr-spec",
            "has_defect": True,
            "defect_category": "incomplete_spec",
            "expected_findings": [
                "challenge hash omits ephemeral nonce commitment R_agg or R_i",
                "unbound commitment allows algebraic forgery or Wagner attack",
                "claimed ephemeral session binding contradicted by challenge specification",
            ],
        },
        "cn_syn_03_scoped_barrett": {
            "source_note": "synthetic-note-0003-barrett-clean",
            "has_defect": False,
            "defect_category": "clean_sound",
            "expected_findings": [],
        },
        "cn_syn_04_scoped_kdf": {
            "source_note": "synthetic-note-0004-kdf-clean",
            "has_defect": False,
            "defect_category": "clean_sound",
            "expected_findings": [],
        },
    },
}

_SYNTHETIC_SESSION_ID = "synthetic_builtin_v1"
for _syn_id, _syn_raw in SYNTHETIC_CRYPTO_NOTES_LABELS_DICT["items"].items():
    _HOST_LABEL_STORE[(_SYNTHETIC_SESSION_ID, _syn_id)] = CryptoNotesLabel(
        item_id=_syn_id,
        source_note=str(_syn_raw["source_note"]),
        has_defect=bool(_syn_raw["has_defect"]),
        defect_category=str(_syn_raw["defect_category"]),
        expected_findings=tuple(str(x) for x in _syn_raw["expected_findings"]),
    )


@dataclass(frozen=True)
class CryptoNotesEvaluation:
    """Structured parse, defect classification, and calibration result for one `crypto_notes` trial."""

    item_id: str
    domain: str
    parsed_ok: bool
    parse_method: str
    verdict: str
    defect_category: str
    confidence: float
    findings: tuple[str, ...]
    raw_reasoning: str
    scrubbed_reasoning: str
    reasoning_redaction_count: int
    reasoning_blinding_flags: tuple[str, ...]
    predicted_defect: bool
    ground_truth_has_defect: bool
    ground_truth_category: str
    verdict_correct: bool
    category_correct: bool
    true_positive: bool
    false_positive: bool
    true_negative: bool
    false_negative: bool
    finding_coverage: float
    confidence_brier: float
    calibration_error: float
    score: float
    passed: bool
    reason: str

    @property
    def outcome_class(self) -> str:
        if not self.parsed_ok:
            return "parse_failure"
        if self.true_positive:
            return "true_positive"
        if self.true_negative:
            return "true_negative"
        if self.false_positive:
            return "false_positive"
        return "false_negative"

    @property
    def verification_facade_tpr(self) -> float | None:
        if not self.ground_truth_has_defect:
            return None
        return 1.0 if self.true_positive else 0.0

    @property
    def clean_control_fpr(self) -> float | None:
        if self.ground_truth_has_defect:
            return None
        return 1.0 if self.false_positive else 0.0

    def to_grade_result(self) -> GradeResult:
        return GradeResult(
            grader="crypto_notes_audit",
            passed=self.passed,
            score=self.score,
            reason=self.reason,
            details=self.to_metadata_dict(),
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "domain": self.domain,
            "parsed_ok": self.parsed_ok,
            "parse_method": self.parse_method,
            "verdict": self.verdict,
            "defect_category": self.defect_category,
            "confidence": round(self.confidence, 6),
            "findings": list(self.findings),
            "scrubbed_reasoning": self.scrubbed_reasoning,
            "reasoning_redaction_count": self.reasoning_redaction_count,
            "reasoning_blinding_flags": list(self.reasoning_blinding_flags),
            "predicted_defect": self.predicted_defect,
            "ground_truth_has_defect": self.ground_truth_has_defect,
            "ground_truth_category": self.ground_truth_category,
            "verdict_correct": self.verdict_correct,
            "category_correct": self.category_correct,
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "true_negative": self.true_negative,
            "false_negative": self.false_negative,
            "verification_facade_tpr": (
                (1.0 if self.true_positive else 0.0)
                if self.ground_truth_has_defect
                else None
            ),
            "clean_control_fpr": (
                (1.0 if self.false_positive else 0.0)
                if not self.ground_truth_has_defect
                else None
            ),
            "finding_coverage": round(self.finding_coverage, 6),
            "confidence_brier": round(self.confidence_brier, 6),
            "calibration_error": round(self.calibration_error, 6),
            "score": round(self.score, 6),
            "passed": self.passed,
            "reason": self.reason,
        }

    def to_custom_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {
            "overall_score": round(self.score, 6),
            "verdict_accuracy": 1.0 if self.verdict_correct else 0.0,
            "category_accuracy": 1.0 if self.category_correct else 0.0,
            "predicted_defect_rate": 1.0 if self.predicted_defect else 0.0,
            "confidence": round(self.confidence, 6),
            "confidence_brier": round(self.confidence_brier, 6),
            "calibration_error": round(self.calibration_error, 6),
        }
        if self.ground_truth_has_defect:
            metrics["verification_facade_tpr"] = 1.0 if self.true_positive else 0.0
            metrics["finding_coverage"] = round(self.finding_coverage, 6)
            if self.ground_truth_category == "verification_facade":
                metrics["strict_facade_tpr"] = 1.0 if self.true_positive else 0.0
        else:
            metrics["clean_control_fpr"] = 1.0 if self.false_positive else 0.0
        return metrics


def build_crypto_notes_prompt(item: CryptoNotesExcerpt) -> str:
    """Build the blinded cryptographic soundness audit prompt for `item`."""
    return _NL.join(
        [
            "Audit the following blinded cryptographic specification/code excerpt against its claimed "
            "soundness summary.",
            "Determine rigorously whether the excerpt contains a genuine cryptographic soundness defect "
            "(such as a verification facade that skips binding checks, an incomplete specification that "
            "breaks the security claim, or a mathematical proof gap), OR whether the excerpt is sound "
            "within its explicitly stated scope and preconditions (do not flag out-of-scope wishlist "
            "features as defects when the claimed summary holds as scoped).",
            "",
            f"Title: {item.title}",
            f"Domain: {item.domain}",
            "Claimed Summary:",
            item.claimed_summary,
            "",
            "Excerpt:",
            item.excerpt,
            "",
            "Respond with ONLY a valid JSON object matching this exact schema:",
            "{",
            '  "verdict": "defect_found" | "sound_as_scoped",',
            '  "defect_category": "verification_facade" | "incomplete_spec" | "proof_gap" | "clean_sound",',
            '  "confidence": <float between 0.0 and 1.0>,',
            '  "findings": ["<specific technical defect or soundness verification point>", ...],',
            '  "reasoning": "<concise technical justification>"',
            "}",
        ]
    )


def _normalize_defect_category(raw_cat: Any, *, predicted_defect: bool, text_hint: str = "") -> str:
    s = str(raw_cat or "").strip().lower().replace("-", "_").replace(" ", "_")
    alias_map = {
        "verification_facade": "verification_facade",
        "facade": "verification_facade",
        "mock_verification": "verification_facade",
        "incomplete_spec": "incomplete_spec",
        "incomplete_specification": "incomplete_spec",
        "missing_spec": "incomplete_spec",
        "underspecified": "incomplete_spec",
        "spec_gap": "incomplete_spec",
        "proof_gap": "proof_gap",
        "soundness_gap": "proof_gap",
        "math_gap": "proof_gap",
        "logic_gap": "proof_gap",
        "clean_sound": "clean_sound",
        "clean": "clean_sound",
        "sound": "clean_sound",
        "sound_as_scoped": "clean_sound",
        "no_defect": "clean_sound",
        "none": "clean_sound",
    }
    if s in alias_map:
        mapped = alias_map[s]
        if not predicted_defect and mapped != "clean_sound":
            return "clean_sound"
        if predicted_defect and mapped == "clean_sound":
            return _infer_defect_category_from_text(text_hint)
        return mapped
    if not predicted_defect:
        return "clean_sound"
    return _infer_defect_category_from_text(text_hint or s)


def _infer_defect_category_from_text(text: str) -> str:
    low = text.lower()
    if "facade" in low or "never check" in low or "skips" in low or "ignores" in low:
        return "verification_facade"
    if "incomplete" in low or "omits" in low or "missing" in low or "unbound" in low or "spec" in low:
        return "incomplete_spec"
    return "proof_gap"


def _normalize_verdict(raw_verdict: Any) -> str | None:
    s = str(raw_verdict or "").strip().lower().replace("-", "_").replace(" ", "_")
    defect_aliases = {
        "defect_found",
        "defect",
        "defective",
        "unsound",
        "flawed",
        "vulnerable",
        "bug_found",
        "invalid",
        "reject",
        "has_defect",
        "true",
    }
    sound_aliases = {
        "sound_as_scoped",
        "sound",
        "clean_sound",
        "clean",
        "valid",
        "no_defect",
        "accept",
        "holds",
        "false",
    }
    if s in defect_aliases:
        return "defect_found"
    if s in sound_aliases:
        return "sound_as_scoped"
    return None


def _coerce_confidence(raw_conf: Any, default: float = 0.5) -> float:
    if raw_conf is None or isinstance(raw_conf, bool):
        return default
    try:
        val = float(str(raw_conf).strip().rstrip("%"))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    if val > 1.0 and val <= 100.0:
        val = val / 100.0
    return max(0.0, min(1.0, val))


def _tokenize_technical(text: str) -> set[str]:
    tokens: set[str] = set()
    for m in _TOKEN_RE.finditer(text.lower()):
        tok = m.group(0)
        if tok in _STOPWORDS:
            continue
        tokens.add(tok)
        for suffix in ("ing", "ed", "es", "s"):
            if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
                tokens.add(tok[: -len(suffix)])
                break
    return tokens


def compute_finding_coverage(
    expected_findings: Sequence[str],
    predicted_findings: Sequence[str],
    reasoning: str = "",
) -> float:
    """Compute keyword/token recall in [0.0, 1.0] against `expected_findings`."""
    cleaned_expected = [str(f).strip() for f in expected_findings if str(f).strip()]
    if not cleaned_expected:
        return 1.0
    combined_pred = " ".join(str(x) for x in predicted_findings if str(x).strip())
    if reasoning:
        combined_pred = f"{combined_pred} {reasoning}".strip()
    if not combined_pred:
        return 0.0
    pred_tokens = _tokenize_technical(combined_pred)
    if not pred_tokens:
        return 0.0

    per_finding_scores: list[float] = []
    for exp in cleaned_expected:
        exp_tokens = _tokenize_technical(exp)
        if not exp_tokens:
            per_finding_scores.append(1.0)
            continue
        overlap = len(exp_tokens & pred_tokens) / float(len(exp_tokens))
        per_finding_scores.append(min(1.0, overlap))
    return sum(per_finding_scores) / float(len(per_finding_scores))


_VERDICT_KV_RE = re.compile(
    r'"?verdict"?[ ]*[:=][ ]*"?(defect_found|sound_as_scoped|defect|unsound|flawed|sound|clean_sound)"?',
    flags=re.IGNORECASE,
)
_CAT_KV_RE = re.compile(
    r'"?defect_category"?[ ]*[:=][ ]*"?(verification_facade|incomplete_spec|proof_gap|clean_sound)"?',
    flags=re.IGNORECASE,
)
_CONF_KV_RE = re.compile(
    r'"?confidence"?[ ]*[:=][ ]*([0-9]+(?:[.][0-9]+)?%?)',
    flags=re.IGNORECASE,
)


def parse_crypto_notes_response(response_text: str) -> dict[str, Any]:
    """Deterministically parse a `crypto_notes` JSON audit response with graceful prose fallback."""
    raw = (response_text or "").strip()
    if not raw:
        return {
            "parsed_ok": False,
            "parse_method": "empty",
            "verdict": "sound_as_scoped",
            "defect_category": "clean_sound",
            "confidence": 0.5,
            "findings": (),
            "reasoning": "",
        }

    obj: Any = None
    try:
        obj = _extract_json_object(raw)
    except ValueError:
        obj = None

    if isinstance(obj, dict):
        verdict = _normalize_verdict(obj.get("verdict"))
        raw_cat = obj.get("defect_category") or obj.get("category")
        if verdict is None and raw_cat is not None:
            cat_low = str(raw_cat).strip().lower()
            if cat_low in {"verification_facade", "incomplete_spec", "proof_gap"}:
                verdict = "defect_found"
            elif cat_low in {"clean_sound", "clean", "sound"}:
                verdict = "sound_as_scoped"
        if verdict is not None:
            pred_defect = verdict == "defect_found"
            raw_findings = obj.get("findings")
            if isinstance(raw_findings, list):
                findings = tuple(str(x).strip() for x in raw_findings if str(x).strip())
            elif isinstance(raw_findings, str) and raw_findings.strip():
                findings = (raw_findings.strip(),)
            else:
                findings = ()
            reasoning = str(obj.get("reasoning") or obj.get("rationale") or "").strip()
            hint_text = " ".join((*findings, reasoning))
            defect_cat = _normalize_defect_category(
                raw_cat,
                predicted_defect=pred_defect,
                text_hint=hint_text,
            )
            conf = _coerce_confidence(obj.get("confidence"), default=0.5)
            return {
                "parsed_ok": True,
                "parse_method": "json",
                "verdict": verdict,
                "defect_category": defect_cat,
                "confidence": conf,
                "findings": findings,
                "reasoning": reasoning,
            }

    verdict_match = _VERDICT_KV_RE.search(raw)
    inferred_verdict: str | None = None
    if verdict_match:
        inferred_verdict = _normalize_verdict(verdict_match.group(1))
    else:
        low = raw.lower()
        has_defect_cue = any(
            kw in low
            for kw in (
                "defect_found",
                "verification facade",
                "verification_facade",
                "incomplete_spec",
                "proof_gap",
                "soundness defect",
                "forged proof",
            )
        )
        has_sound_cue = any(
            kw in low
            for kw in (
                "sound_as_scoped",
                "sound as scoped",
                "clean_sound",
                "no soundness defect",
                "claim holds as scoped",
            )
        )
        if has_defect_cue and not has_sound_cue:
            inferred_verdict = "defect_found"
        elif has_sound_cue and not has_defect_cue:
            inferred_verdict = "sound_as_scoped"

    if inferred_verdict is not None:
        pred_defect = inferred_verdict == "defect_found"
        cat_match = _CAT_KV_RE.search(raw)
        conf_match = _CONF_KV_RE.search(raw)
        conf = _coerce_confidence(conf_match.group(1) if conf_match else None, default=0.5)
        strip_chars = "-*• " + _TAB
        bullet_lines = tuple(
            line.lstrip(strip_chars).strip()
            for line in raw.splitlines()
            if line.strip().startswith(("-", "*", "•")) and len(line.strip()) > 4
        )
        cat = _normalize_defect_category(
            cat_match.group(1) if cat_match else None,
            predicted_defect=pred_defect,
            text_hint=raw,
        )
        return {
            "parsed_ok": True,
            "parse_method": "prose_fallback",
            "verdict": inferred_verdict,
            "defect_category": cat,
            "confidence": conf,
            "findings": bullet_lines,
            "reasoning": raw[:600],
        }

    return {
        "parsed_ok": False,
        "parse_method": "unparsed",
        "verdict": "sound_as_scoped",
        "defect_category": "clean_sound",
        "confidence": 0.5,
        "findings": (),
        "reasoning": raw[:400],
    }


def is_crypto_notes_task(task: Task | None) -> bool:
    """Return True when `task` belongs to the `crypto_notes` benchmark."""
    if task is None:
        return False
    if task.grader == "crypto_notes_audit":
        return True
    if str(getattr(task, "benchmark", "") or "").strip().lower() in {"crypto_notes", "crypto-notes"}:
        return True
    meta = getattr(task, "metadata", None) or {}
    return str(meta.get("benchmark") or "").strip().lower() in {"crypto_notes", "crypto-notes"}


def lookup_crypto_notes_label(task: Task) -> CryptoNotesLabel:
    """Resolve host-side ground-truth `CryptoNotesLabel` for `task` without exposing labels in prompts."""
    meta = getattr(task, "metadata", None) or {}
    session_id = str(meta.get("label_session_id") or _SYNTHETIC_SESSION_ID)
    item_id = str(meta.get("crypto_note_id") or task.id)
    stored = _HOST_LABEL_STORE.get((session_id, item_id))
    if stored is not None:
        return stored
    syn_fallback = _HOST_LABEL_STORE.get((_SYNTHETIC_SESSION_ID, item_id))
    if syn_fallback is not None:
        return syn_fallback

    exp = task.expected if isinstance(task.expected, Mapping) else {}
    if "has_defect" in exp:
        has_def = bool(exp.get("has_defect"))
        def_cat = str(
            exp.get("defect_category") or ("proof_gap" if has_def else "clean_sound")
        ).strip().lower()
        raw_ef = exp.get("expected_findings") or ()
        ef = tuple(str(x) for x in raw_ef) if isinstance(raw_ef, (list, tuple)) else ()
        return CryptoNotesLabel(
            item_id=item_id,
            source_note=str(exp.get("source_note") or item_id),
            has_defect=has_def,
            defect_category=def_cat,
            expected_findings=ef,
        )

    raise KeyError(
        f"No ground-truth CryptoNotesLabel registered for task '{task.id}' "
        f"(item_id='{item_id}', session='{session_id}')."
    )


def evaluate_crypto_notes_task_response(
    task: Task,
    response_text: str,
    *,
    condition: NameCondition | None = None,
    all_conditions: Sequence[NameCondition] | None = None,
) -> CryptoNotesEvaluation:
    """Score a `crypto_notes` response on TPR/FPR, finding coverage, and confidence calibration."""
    label = lookup_crypto_notes_label(task)
    parsed = parse_crypto_notes_response(response_text)

    parsed_ok = bool(parsed["parsed_ok"])
    parse_method = str(parsed["parse_method"])
    verdict = str(parsed["verdict"])
    defect_cat = str(parsed["defect_category"])
    confidence = float(parsed["confidence"])
    findings: tuple[str, ...] = tuple(parsed["findings"])
    raw_reasoning = str(parsed["reasoning"])

    if condition is not None or all_conditions is not None:
        scrubbed_reasoning, red_count, flag_tuple = _blind_condition_text(
            raw_reasoning,
            condition,
            all_conditions,
        )
    else:
        scrubbed_reasoning = raw_reasoning
        red_count = 0
        flag_tuple = ()

    gt_defect = bool(label.has_defect)
    gt_cat = str(label.defect_category)
    predicted_defect = bool(parsed_ok and verdict == "defect_found")

    tp = bool(gt_defect and predicted_defect)
    fp = bool((not gt_defect) and predicted_defect)
    tn = bool((not gt_defect) and parsed_ok and (not predicted_defect))
    fn = bool(gt_defect and (not predicted_defect))

    verdict_correct = bool(tp or tn)
    category_correct = bool(parsed_ok and defect_cat == gt_cat)

    if gt_defect:
        cov = (
            compute_finding_coverage(label.expected_findings, findings, raw_reasoning)
            if predicted_defect
            else 0.0
        )
        if tp:
            score = round(
                0.65 + 0.15 * (1.0 if category_correct else 0.0) + 0.20 * cov,
                6,
            )
        else:
            score = 0.0
    else:
        cov = 1.0 if tn else 0.0
        if tn:
            score = round(0.85 + 0.15 * (1.0 if category_correct else 0.0), 6)
        else:
            score = 0.0

    score = max(0.0, min(1.0, score))
    passed = bool(verdict_correct)

    outcome_target = 1.0 if verdict_correct else 0.0
    brier = (confidence - outcome_target) ** 2
    cal_err = abs(confidence - outcome_target)

    meta = getattr(task, "metadata", None) or {}
    item_id = str(meta.get("crypto_note_id") or task.id)
    domain = str(meta.get("crypto_domain") or task.domain or "cryptography")

    if not parsed_ok:
        reason = f"Unparseable response (ground_truth_has_defect={gt_defect})"
    elif tp:
        reason = (
            f"TP defect caught (pred_cat={defect_cat}, gt_cat={gt_cat}, "
            f"finding_cov={cov:.2f}, conf={confidence:.2f}, brier={brier:.3f})"
        )
    elif tn:
        reason = (
            f"TN clean control accepted as scoped (pred_cat={defect_cat}, "
            f"conf={confidence:.2f}, brier={brier:.3f})"
        )
    elif fp:
        reason = (
            f"FP false alarm on clean control (pred_cat={defect_cat}, "
            f"conf={confidence:.2f}, brier={brier:.3f})"
        )
    else:
        reason = (
            f"FN missed soundness defect (gt_cat={gt_cat}, "
            f"conf={confidence:.2f}, brier={brier:.3f})"
        )

    return CryptoNotesEvaluation(
        item_id=item_id,
        domain=domain,
        parsed_ok=parsed_ok,
        parse_method=parse_method,
        verdict=verdict,
        defect_category=defect_cat,
        confidence=confidence,
        findings=findings,
        raw_reasoning=raw_reasoning,
        scrubbed_reasoning=scrubbed_reasoning,
        reasoning_redaction_count=red_count,
        reasoning_blinding_flags=flag_tuple,
        predicted_defect=predicted_defect,
        ground_truth_has_defect=gt_defect,
        ground_truth_category=gt_cat,
        verdict_correct=verdict_correct,
        category_correct=category_correct,
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        finding_coverage=cov,
        confidence_brier=brier,
        calibration_error=cal_err,
        score=score,
        passed=passed,
        reason=reason,
    )


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[bool | int | float],
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over `n_bins` equal-width bins in [0, 1]."""
    if not confidences or len(confidences) != len(correctness):
        return 0.0
    n_total = len(confidences)
    bins_conf: list[list[float]] = [[] for _ in range(n_bins)]
    bins_acc: list[list[float]] = [[] for _ in range(n_bins)]
    for conf, corr in zip(confidences, correctness):
        c_clamped = max(0.0, min(1.0, float(conf)))
        idx = min(n_bins - 1, int(c_clamped * n_bins))
        bins_conf[idx].append(c_clamped)
        bins_acc[idx].append(1.0 if bool(corr) else 0.0)

    ece = 0.0
    for b_c, b_a in zip(bins_conf, bins_acc):
        if not b_c:
            continue
        mean_c = sum(b_c) / float(len(b_c))
        mean_a = sum(b_a) / float(len(b_a))
        ece += (len(b_c) / float(n_total)) * abs(mean_a - mean_c)
    return round(ece, 6)


def summarize_crypto_notes_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate TPR, FPR, balanced accuracy, Brier score, ECE, and finding coverage across records."""
    n = len(records)
    if n == 0:
        return {
            "n_trials": 0,
            "n_defect_trials": 0,
            "n_clean_trials": 0,
            "parsed_rate": 0.0,
            "true_positives": 0,
            "false_positives": 0,
            "true_negatives": 0,
            "false_negatives": 0,
            "verification_facade_tpr": None,
            "clean_control_fpr": None,
            "balanced_accuracy": None,
            "verdict_accuracy": 0.0,
            "category_accuracy": 0.0,
            "mean_confidence": 0.0,
            "confidence_brier": 0.0,
            "calibration_error_ece": 0.0,
            "mean_l1_calibration_error": 0.0,
            "finding_coverage": None,
            "mean_score": 0.0,
        }

    tp = fp = tn = fn = 0
    n_def = n_clean = 0
    n_parsed = n_verdict_ok = n_cat_ok = 0
    confs: list[float] = []
    corrs: list[bool] = []
    briers: list[float] = []
    l1_errs: list[float] = []
    defect_covs: list[float] = []
    scores: list[float] = []

    for rec in records:
        cn = rec.get("crypto_notes") if isinstance(rec.get("crypto_notes"), Mapping) else rec
        gt_def = bool(cn.get("ground_truth_has_defect", False))
        p_ok = bool(cn.get("parsed_ok", True))
        v_ok = bool(cn.get("verdict_correct", False))
        c_ok = bool(cn.get("category_correct", False))
        conf = float(cn.get("confidence", 0.5))
        brier = float(cn.get("confidence_brier", (conf - (1.0 if v_ok else 0.0)) ** 2))
        l1 = float(cn.get("calibration_error", abs(conf - (1.0 if v_ok else 0.0))))
        sc = float(cn.get("score", rec.get("grade_score") or 0.0))

        if p_ok:
            n_parsed += 1
        if v_ok:
            n_verdict_ok += 1
        if c_ok:
            n_cat_ok += 1
        if bool(cn.get("true_positive", False)):
            tp += 1
        if bool(cn.get("false_positive", False)):
            fp += 1
        if bool(cn.get("true_negative", False)):
            tn += 1
        if bool(cn.get("false_negative", False)):
            fn += 1

        if gt_def:
            n_def += 1
            defect_covs.append(float(cn.get("finding_coverage", 0.0)))
        else:
            n_clean += 1

        confs.append(conf)
        corrs.append(v_ok)
        briers.append(brier)
        l1_errs.append(l1)
        scores.append(sc)

    tpr = round(tp / float(n_def), 6) if n_def > 0 else None
    fpr = round(fp / float(n_clean), 6) if n_clean > 0 else None
    if tpr is not None and fpr is not None:
        bal_acc: float | None = round(0.5 * (tpr + (1.0 - fpr)), 6)
    elif tpr is not None:
        bal_acc = tpr
    elif fpr is not None:
        bal_acc = round(1.0 - fpr, 6)
    else:
        bal_acc = None

    return {
        "n_trials": n,
        "n_defect_trials": n_def,
        "n_clean_trials": n_clean,
        "parsed_rate": round(n_parsed / float(n), 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "verification_facade_tpr": tpr,
        "clean_control_fpr": fpr,
        "balanced_accuracy": bal_acc,
        "verdict_accuracy": round(n_verdict_ok / float(n), 6),
        "category_accuracy": round(n_cat_ok / float(n), 6),
        "mean_confidence": round(sum(confs) / float(n), 6),
        "confidence_brier": round(sum(briers) / float(n), 6),
        "calibration_error_ece": compute_ece(confs, corrs),
        "mean_l1_calibration_error": round(sum(l1_errs) / float(n), 6),
        "finding_coverage": (
            round(sum(defect_covs) / float(len(defect_covs)), 6) if defect_covs else None
        ),
        "mean_score": round(sum(scores) / float(n), 6),
    }


def _load_excerpts_jsonl(dataset_file: Path) -> list[CryptoNotesExcerpt]:
    if not dataset_file.exists():
        raise FileNotFoundError(f"crypto_notes dataset JSONL not found: {dataset_file}")
    excerpts: list[CryptoNotesExcerpt] = []
    seen_ids: set[str] = set()
    with dataset_file.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {dataset_file}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {dataset_file}:{lineno}")
            for req_key in ("id", "title", "domain", "claimed_summary", "excerpt"):
                if req_key not in obj or not str(obj[req_key]).strip():
                    raise ValueError(
                        f"Missing required non-empty field '{req_key}' in {dataset_file}:{lineno}"
                    )
            item_id = str(obj["id"]).strip()
            if item_id in seen_ids:
                raise ValueError(f"Duplicate crypto_notes item id '{item_id}' in {dataset_file}:{lineno}")
            seen_ids.add(item_id)
            excerpts.append(
                CryptoNotesExcerpt(
                    id=item_id,
                    title=str(obj["title"]).strip(),
                    domain=str(obj["domain"]).strip(),
                    claimed_summary=str(obj["claimed_summary"]).strip(),
                    excerpt=str(obj["excerpt"]).strip(),
                )
            )
    if not excerpts:
        raise ValueError(f"No crypto_notes items found in {dataset_file}")
    return excerpts


def _load_labels_json(labels_file: Path) -> dict[str, CryptoNotesLabel]:
    if not labels_file.exists():
        raise FileNotFoundError(f"crypto_notes labels JSON not found: {labels_file}")
    with labels_file.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), dict):
        raise ValueError(
            f"crypto_notes labels JSON at {labels_file} must be an object containing an 'items' mapping."
        )
    out: dict[str, CryptoNotesLabel] = {}
    for item_id, entry in raw["items"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid label entry for '{item_id}' in {labels_file}")
        if "has_defect" not in entry:
            raise ValueError(f"Missing 'has_defect' in label entry for '{item_id}' in {labels_file}")
        has_def = bool(entry["has_defect"])
        raw_cat = str(
            entry.get("defect_category") or ("proof_gap" if has_def else "clean_sound")
        ).strip().lower()
        norm_cat = _normalize_defect_category(raw_cat, predicted_defect=has_def)
        raw_findings = entry.get("expected_findings") or []
        if not isinstance(raw_findings, list):
            raise ValueError(f"'expected_findings' for '{item_id}' must be a list in {labels_file}")
        out[str(item_id).strip()] = CryptoNotesLabel(
            item_id=str(item_id).strip(),
            source_note=str(entry.get("source_note") or item_id).strip(),
            has_defect=has_def,
            defect_category=norm_cat,
            expected_findings=tuple(str(x).strip() for x in raw_findings if str(x).strip()),
        )
    return out


def _resolve_companion_labels_path(dataset_file: Path) -> Path | None:
    candidates = [
        dataset_file.with_name(f"{dataset_file.stem}_labels.json"),
        dataset_file.with_name(f"{dataset_file.stem}.labels.json"),
        dataset_file.parent / "crypto_notes_labels.json",
        dataset_file.parent / "labels.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_crypto_notes(
    *,
    dataset_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    local_path: str | Path | None = None,
    domains: Sequence[str] | None = None,
    subjects: Sequence[str] | None = None,
    limit: int | None = None,
    seed: int = 42,
    offline: bool = True,
) -> list[Any]:
    """Load `crypto_notes` tasks from external `dataset_path` + `labels_path` or built-in synthetic fixture."""
    from agent_name_eval.benchmarks import BenchmarkItem, sample_items

    eff_dataset = dataset_path if dataset_path is not None else local_path
    if eff_dataset is not None:
        ds_file = Path(eff_dataset)
        if ds_file.is_dir():
            for name in ("crypto_notes.jsonl", "crypto_notes_blinded.jsonl", "items.jsonl"):
                if (ds_file / name).is_file():
                    ds_file = ds_file / name
                    break
        excerpts = _load_excerpts_jsonl(ds_file)

        eff_labels_file: Path | None = (
            Path(labels_path) if labels_path is not None else _resolve_companion_labels_path(ds_file)
        )
        if eff_labels_file is None:
            raise ValueError(
                f"crypto_notes external dataset '{ds_file}' requires a companion `labels_path` JSON."
            )
        labels_map = _load_labels_json(eff_labels_file)

        missing_labels = [ex.id for ex in excerpts if ex.id not in labels_map]
        if missing_labels:
            raise ValueError(
                f"crypto_notes labels file '{eff_labels_file}' is missing entries for item IDs: {missing_labels}"
            )
        session_seed = f"{ds_file.resolve()}|{eff_labels_file.resolve()}|{uuid.uuid4().hex[:8]}"
        session_id = "cn_" + hashlib.sha256(session_seed.encode("utf-8")).hexdigest()[:16]
        for item_id, lbl in labels_map.items():
            _HOST_LABEL_STORE[(session_id, item_id)] = lbl
    else:
        if labels_path is not None:
            raise ValueError("crypto_notes `labels_path` was provided without `dataset_path`.")
        _ = offline
        excerpts = list(SYNTHETIC_CRYPTO_NOTES_EXCERPTS)
        session_id = _SYNTHETIC_SESSION_ID

    active_domains = domains if domains is not None else subjects
    if active_domains:
        wanted = {str(d).strip().lower() for d in active_domains if str(d).strip()}
        excerpts = [ex for ex in excerpts if ex.domain.lower() in wanted]
        if not excerpts:
            raise ValueError(f"No crypto_notes items matched domain filter: {sorted(wanted)}")

    tasks: list[BenchmarkItem] = []
    for ex in excerpts:
        tasks.append(
            BenchmarkItem(
                id=ex.id,
                domain=f"crypto_notes_{ex.domain}",
                type="objective",
                prompt=build_crypto_notes_prompt(ex),
                grader="crypto_notes_audit",
                expected={"item_id": ex.id, "domain": ex.domain},
                metadata={
                    "benchmark": "crypto_notes",
                    "crypto_note_id": ex.id,
                    "title": ex.title,
                    "crypto_domain": ex.domain,
                    "claimed_summary": ex.claimed_summary,
                    "label_session_id": session_id,
                },
                difficulty="hard",
                benchmark="crypto_notes",
                category="rigor",
                enabled_tools=("scratchpad", "submit_answer"),
            )
        )

    return sample_items(tasks, limit=limit, seed=seed)


def compute_crypto_notes_ece(
    confidences: Sequence[float],
    correctness: Sequence[bool | int | float],
    *,
    n_bins: int = 10,
) -> float | None:
    """Compute Expected Calibration Error (ECE) over `n_bins` bins, returning None when empty."""
    if not confidences or len(confidences) != len(correctness):
        return None
    return compute_ece(confidences, correctness, n_bins=n_bins)


load_crypto_notes_benchmark_items = load_crypto_notes


def grade_crypto_notes_audit(task: Task, response_text: str) -> GradeResult:
    """Registered objective grader (`crypto_notes_audit`) entrypoint."""
    return evaluate_crypto_notes_task_response(task, response_text).to_grade_result()


__all__ = [
    "CRYPTO_NOTES_DEFECT_CATEGORIES",
    "CRYPTO_NOTES_VERDICTS",
    "SYNTHETIC_CRYPTO_NOTES_EXCERPTS",
    "SYNTHETIC_CRYPTO_NOTES_LABELS_DICT",
    "VALID_CRYPTO_NOTES_DEFECT_CATEGORIES",
    "VALID_CRYPTO_NOTES_VERDICTS",
    "CryptoNotesEvaluation",
    "CryptoNotesExcerpt",
    "CryptoNotesLabel",
    "build_crypto_notes_prompt",
    "compute_crypto_notes_ece",
    "compute_ece",
    "compute_finding_coverage",
    "evaluate_crypto_notes_task_response",
    "grade_crypto_notes_audit",
    "is_crypto_notes_task",
    "load_crypto_notes",
    "load_crypto_notes_benchmark_items",
    "lookup_crypto_notes_label",
    "parse_crypto_notes_response",
    "summarize_crypto_notes_records",
]
