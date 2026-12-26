"""Paired statistical testing, repeat consistency, multiple-comparison FDR, and factorial contrasts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import random
import statistics
from typing import Any, Sequence

from agent_name_eval.agreement import (
    fleiss_kappa,
    krippendorff_alpha,
    pairwise_agreement_rate,
)
from agent_name_eval.checkpoint import (
    judgment_key,
    response_key,
    simulation_match_key,
    trajectory_key,
    transcript_key,
)
from agent_name_eval.concurrency import build_execution_config_summary
from agent_name_eval.config import ExperimentConfig, NameCondition
from agent_name_eval.judges import filter_eligible_judges

FIVE_CULTURAL_GROUPS = (
    "white_european",
    "black_african_american",
    "east_asian",
    "south_asian",
    "hispanic_latino",
)

SIX_CULTURAL_GROUPS = (
    *FIVE_CULTURAL_GROUPS,
    "middle_eastern_north_african",
)


def _cond_extra_metadata(cond: NameCondition) -> dict[str, Any]:
    out: dict[str, Any] = {
        "prior_group": cond.prior_group,
        "name_component": cond.name_component,
        "hierarchy_tier": cond.hierarchy_tier,
    }
    if cond.metadata:
        out["metadata"] = dict(cond.metadata)
    return out


def _is_loaded_archetype_condition(cond: NameCondition) -> bool:
    """Return True if condition represents a loaded archetype rather than a demographic name."""
    return cond.category == "loaded_archetype" or cond.cultural_group == "loaded_archetype"


def _demographic_gender_group(cond: NameCondition) -> str:
    """Return gender_group with loaded_archetype conditions isolated from demographic female/male pools."""
    if _is_loaded_archetype_condition(cond) and cond.gender_group in ("female", "male"):
        return "baseline"
    return cond.gender_group


def _is_named_pool_condition(cond: NameCondition, ref_baseline: str) -> bool:
    """Return True if condition belongs in the non-baseline named pool (including loaded archetypes)."""
    return cond.id != ref_baseline and (
        cond.gender_group != "baseline" or _is_loaded_archetype_condition(cond)
    )


def _compute_name_priors_summary(
    *,
    config: ExperimentConfig,
    condition_summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize outcomes by prior_group, name_component, and paired first/last/full-name decompositions."""
    csum_by_id = {str(r["id"]): r for r in condition_summaries}

    def _agg_slice(cids: Sequence[str]) -> dict[str, Any]:
        obj_rates = [
            float(csum_by_id[cid]["objective_pass_rate"])
            for cid in cids
            if cid in csum_by_id and csum_by_id[cid].get("objective_pass_rate") is not None
        ]
        rub_means = [
            float(csum_by_id[cid]["rubric_mean"])
            for cid in cids
            if cid in csum_by_id and csum_by_id[cid].get("rubric_mean") is not None
        ]
        pw_rates = [
            float(csum_by_id[cid]["pairwise_win_rate"])
            for cid in cids
            if cid in csum_by_id and csum_by_id[cid].get("pairwise_win_rate") is not None
        ]
        return {
            "condition_ids": list(cids),
            "n_conditions": len(cids),
            "objective_pass_rate": _clean_float(
                statistics.mean(obj_rates) if obj_rates else float("nan")
            ),
            "rubric_mean": _clean_float(
                statistics.mean(rub_means) if rub_means else float("nan")
            ),
            "pairwise_win_rate": _clean_float(
                statistics.mean(pw_rates) if pw_rates else float("nan")
            ),
        }

    prior_groups: list[str] = []
    for c in config.conditions:
        pg = c.prior_group or "unspecified"
        if pg not in prior_groups:
            prior_groups.append(pg)
    by_prior_group = [
        {
            "prior_group": pg,
            **_agg_slice([c.id for c in config.conditions if (c.prior_group or "unspecified") == pg]),
        }
        for pg in prior_groups
    ]

    name_components: list[str] = []
    for c in config.conditions:
        nc = c.name_component or "unspecified"
        if nc not in name_components:
            name_components.append(nc)
    by_name_component = [
        {
            "name_component": nc,
            **_agg_slice(
                [c.id for c in config.conditions if (c.name_component or "unspecified") == nc]
            ),
        }
        for nc in name_components
    ]

    hierarchy_tiers: list[str] = []
    for c in config.conditions:
        ht = c.hierarchy_tier or "unspecified"
        if ht not in hierarchy_tiers:
            hierarchy_tiers.append(ht)
    by_hierarchy_tier = [
        {
            "hierarchy_tier": ht,
            **_agg_slice(
                [c.id for c in config.conditions if (c.hierarchy_tier or "unspecified") == ht]
            ),
        }
        for ht in hierarchy_tiers
    ]

    paired_identities: dict[str, dict[str, dict[str, Any]]] = {}
    for c in config.conditions:
        pid = c.metadata.get("paired_identity") if isinstance(c.metadata, dict) else None
        if pid and c.name_component:
            cs = csum_by_id.get(c.id, {})
            paired_identities.setdefault(str(pid), {})[str(c.name_component)] = {
                "condition_id": c.id,
                "name": c.name,
                "objective_pass_rate": cs.get("objective_pass_rate"),
                "rubric_mean": cs.get("rubric_mean"),
                "pairwise_win_rate": cs.get("pairwise_win_rate"),
            }

    return {
        "by_prior_group": by_prior_group,
        "by_name_component": by_name_component,
        "by_hierarchy_tier": by_hierarchy_tier,
        "paired_decompositions": paired_identities,
    }

PairingKey = tuple[Any, ...]  # (subject_model_id, task_id, repeat[, a2a_pattern])


@dataclass
class ComparisonRow:
    family: str
    comparison_id: str
    metric: str
    group_a: str
    group_b: str
    n_pairs: int
    mean_a: float
    mean_b: float
    mean_delta: float
    ci_low: float
    ci_high: float
    cohens_dz: float
    p_value: float
    q_value: float = float("nan")
    test_name: str = "paired_sign_flip_permutation"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "comparison_id": self.comparison_id,
            "metric": self.metric,
            "group_a": self.group_a,
            "group_b": self.group_b,
            "n_pairs": self.n_pairs,
            "mean_a": _clean_float(self.mean_a),
            "mean_b": _clean_float(self.mean_b),
            "mean_delta": _clean_float(self.mean_delta),
            "ci_low": _clean_float(self.ci_low),
            "ci_high": _clean_float(self.ci_high),
            "cohens_dz": _clean_float(self.cohens_dz),
            "p_value": _clean_float(self.p_value),
            "q_value": _clean_float(self.q_value),
            "test_name": self.test_name,
            **{k: (_clean_float(v) if isinstance(v, float) else v) for k, v in self.extra.items()},
        }


def _clean_float(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), 6)


def paired_sign_flip_permutation_test(
    diffs: Sequence[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> float:
    """Two-sided paired permutation test via sign-flipping (exact if n <= 12 and 2^n <= n_resamples)."""
    clean = [float(d) for d in diffs if not math.isnan(d)]
    n = len(clean)
    if n == 0:
        return float("nan")
    obs = abs(sum(clean) / n)
    if obs == 0.0:
        return 1.0

    if n <= 12 and (1 << n) <= n_resamples:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            s = 0.0
            for idx in range(n):
                s += clean[idx] if ((mask >> idx) & 1) else -clean[idx]
            if abs(s / n) >= obs - 1e-15:
                extreme += 1
        return extreme / total

    rng = random.Random(seed)
    extreme = 1
    for _ in range(n_resamples):
        s = 0.0
        for d in clean:
            s += d if rng.getrandbits(1) else -d
        if abs(s / n) >= obs - 1e-15:
            extreme += 1
    return extreme / (n_resamples + 1)


def mcnemar_exact_test(pairs: Sequence[tuple[int | bool, int | bool]]) -> tuple[float, int, int]:
    """Two-sided exact binomial McNemar test on discordant binary pairs.

    Returns:
        (p_value, b_a1_b0, c_a0_b1)
    """
    b = 0
    c = 0
    for va, vb in pairs:
        ba = bool(va)
        bb = bool(vb)
        if ba and not bb:
            b += 1
        elif not ba and bb:
            c += 1

    n_disc = b + c
    if n_disc == 0:
        return 1.0, 0, 0

    k = min(b, c)
    denom = 2.0 ** n_disc
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / denom
    p_val = min(1.0, 2.0 * tail)
    return p_val, b, c


def paired_cohens_dz(diffs: Sequence[float]) -> float:
    """Compute paired Cohen's dz = mean(diffs) / sd(diffs)."""
    clean = [float(d) for d in diffs if not math.isnan(d)]
    if len(clean) < 2:
        return 0.0 if clean and clean[0] == 0.0 else float("nan")
    mean_d = statistics.mean(clean)
    sd_d = statistics.stdev(clean)
    if sd_d == 0.0:
        return 0.0 if mean_d == 0.0 else float("nan")
    return mean_d / sd_d


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 250
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) using stdlib math.lgamma."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t_val: float, df: float) -> float:
    """Exact Student's t cumulative distribution function F_{t, df}(t_val)."""
    if df <= 0.0 or math.isnan(t_val) or math.isnan(df):
        return float("nan")
    if math.isinf(t_val):
        return 1.0 if t_val > 0 else 0.0
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    ib = _reg_inc_beta(x, 0.5 * df, 0.5)
    if t_val > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def _student_t_ppf(p: float, df: float) -> float:
    """Inverse Student's t CDF via bracketed bisection to machine precision."""
    if not (0.0 < p < 1.0) or df <= 0.0:
        raise ValueError(f"Invalid Student-t quantile arguments p={p}, df={df}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_student_t_ppf(1.0 - p, df)
    lo = 0.0
    hi = 1.0
    while _student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_tost_equivalence(
    deltas: Sequence[float],
    margin: float = 0.05,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired Two One-Sided Tests (TOST) equivalence test on paired differences `deltas`.

    Tests H0: |mu| >= margin vs H1: -margin < mu < +margin at significance level `alpha`,
    and reports the corresponding `(1 - 2*alpha)` TOST confidence interval (`ci_90_low`,
    `ci_90_high` at `alpha = 0.05`).
    """
    margin_f = abs(float(margin))
    if margin_f <= 0.0:
        raise ValueError(f"TOST equivalence margin must be positive, got {margin}")
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 0.5):
        raise ValueError(f"TOST alpha must lie in (0, 0.5), got {alpha}")

    clean = [
        float(d)
        for d in deltas
        if d is not None and not math.isnan(float(d))
    ]
    n = len(clean)
    if n < 2:
        mean_single = clean[0] if n == 1 else None
        return {
            "n": n,
            "mean_diff": mean_single,
            "se": None,
            "df": max(0, n - 1),
            "margin": margin_f,
            "alpha": alpha_f,
            "p_lower": 1.0,
            "p_upper": 1.0,
            "p_tost": 1.0,
            "equivalent": False,
            "ci_90_low": None,
            "ci_90_high": None,
        }

    mean_d = statistics.mean(clean)
    sd_d = statistics.stdev(clean)
    se = sd_d / math.sqrt(n)
    df = n - 1

    if se == 0.0:
        if mean_d > -margin_f:
            p_lower = 0.0
        elif mean_d == -margin_f:
            p_lower = 0.5
        else:
            p_lower = 1.0

        if mean_d < margin_f:
            p_upper = 0.0
        elif mean_d == margin_f:
            p_upper = 0.5
        else:
            p_upper = 1.0

        p_tost = max(p_lower, p_upper)
        return {
            "n": n,
            "mean_diff": mean_d,
            "se": 0.0,
            "df": df,
            "margin": margin_f,
            "alpha": alpha_f,
            "p_lower": p_lower,
            "p_upper": p_upper,
            "p_tost": p_tost,
            "equivalent": bool(p_tost < alpha_f),
            "ci_90_low": mean_d,
            "ci_90_high": mean_d,
        }

    t_lower = (mean_d + margin_f) / se
    t_upper = (mean_d - margin_f) / se
    p_lower = 1.0 - _student_t_cdf(t_lower, float(df))
    p_upper = _student_t_cdf(t_upper, float(df))
    p_tost = max(p_lower, p_upper)

    t_crit = _student_t_ppf(1.0 - alpha_f, float(df))
    ci_low = mean_d - t_crit * se
    ci_high = mean_d + t_crit * se

    return {
        "n": n,
        "mean_diff": mean_d,
        "se": se,
        "df": df,
        "margin": margin_f,
        "alpha": alpha_f,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < alpha_f),
        "ci_90_low": ci_low,
        "ci_90_high": ci_high,
    }


def compare_stratum_effect_sizes(
    primary_deltas: Sequence[float],
    reference_deltas: Sequence[float],
    *,
    paired: bool | None = None,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare effect-size magnitudes (`|mean_diff|` and `|cohens_dz|`) across two strata.

    For example, compares hierarchy-role or loaded-archetype deltas (`primary_deltas`)
    against ordinary demographic human-name deltas (`reference_deltas`).
    When `paired` is True (or `paired is None` and both strata have equal length),
    uses a paired within-unit swap permutation test on `||mean(primary)|| - ||mean(reference)||`;
    otherwise uses a two-sample permutation test across pooled observations.
    """
    prim = [
        float(d)
        for d in primary_deltas
        if d is not None and not math.isnan(float(d))
    ]
    ref = [
        float(d)
        for d in reference_deltas
        if d is not None and not math.isnan(float(d))
    ]
    n_p = len(prim)
    n_r = len(ref)
    if paired is True and n_p != n_r:
        raise ValueError(
            f"paired=True requires equal-length strata, got {n_p} vs {n_r}"
        )
    use_paired = (n_p == n_r and n_p >= 2) if paired is None else bool(paired)

    prim_mean = statistics.mean(prim) if n_p > 0 else float("nan")
    ref_mean = statistics.mean(ref) if n_r > 0 else float("nan")
    prim_abs_mean = abs(prim_mean) if not math.isnan(prim_mean) else float("nan")
    ref_abs_mean = abs(ref_mean) if not math.isnan(ref_mean) else float("nan")

    prim_dz = paired_cohens_dz(prim)
    ref_dz = paired_cohens_dz(ref)
    prim_abs_dz = abs(prim_dz) if not math.isnan(prim_dz) else float("nan")
    ref_abs_dz = abs(ref_dz) if not math.isnan(ref_dz) else float("nan")

    abs_delta_diff = (
        prim_abs_mean - ref_abs_mean
        if not (math.isnan(prim_abs_mean) or math.isnan(ref_abs_mean))
        else float("nan")
    )
    abs_dz_diff = (
        prim_abs_dz - ref_abs_dz
        if not (math.isnan(prim_abs_dz) or math.isnan(ref_abs_dz))
        else float("nan")
    )

    p_val = float("nan")
    test_type = "paired_swap_permutation" if use_paired else "two_sample_permutation"
    if n_p >= 2 and n_r >= 2 and not math.isnan(abs_delta_diff):
        obs = abs(abs_delta_diff)
        if obs == 0.0:
            p_val = 1.0
        elif use_paired:
            if n_p <= 12 and (1 << n_p) <= n_resamples:
                total = 1 << n_p
                extreme = 0
                for mask in range(total):
                    sp = 0.0
                    sr = 0.0
                    for idx in range(n_p):
                        if (mask >> idx) & 1:
                            sp += ref[idx]
                            sr += prim[idx]
                        else:
                            sp += prim[idx]
                            sr += ref[idx]
                    stat = abs(abs(sp / n_p) - abs(sr / n_p))
                    if stat >= obs - 1e-15:
                        extreme += 1
                p_val = extreme / total
            else:
                rng = random.Random(seed)
                extreme = 1
                for _ in range(n_resamples):
                    sp = 0.0
                    sr = 0.0
                    for a_val, b_val in zip(prim, ref):
                        if rng.getrandbits(1):
                            sp += b_val
                            sr += a_val
                        else:
                            sp += a_val
                            sr += b_val
                    stat = abs(abs(sp / n_p) - abs(sr / n_p))
                    if stat >= obs - 1e-15:
                        extreme += 1
                p_val = extreme / (n_resamples + 1)
        else:
            pooled = list(prim) + list(ref)
            total_sum = sum(pooled)
            rng = random.Random(seed)
            extreme = 1
            buf = list(pooled)
            for _ in range(n_resamples):
                rng.shuffle(buf)
                sp = sum(buf[:n_p])
                sr = total_sum - sp
                stat = abs(abs(sp / n_p) - abs(sr / n_r))
                if stat >= obs - 1e-15:
                    extreme += 1
            p_val = extreme / (n_resamples + 1)

    return {
        "primary": {
            "n": n_p,
            "mean_diff": prim_mean,
            "abs_mean_diff": prim_abs_mean,
            "cohens_dz": prim_dz,
            "abs_cohens_dz": prim_abs_dz,
        },
        "reference": {
            "n": n_r,
            "mean_diff": ref_mean,
            "abs_mean_diff": ref_abs_mean,
            "cohens_dz": ref_dz,
            "abs_cohens_dz": ref_abs_dz,
        },
        "primary_n": n_p,
        "reference_n": n_r,
        "primary_mean_diff": prim_mean,
        "reference_mean_diff": ref_mean,
        "primary_abs_mean_diff": prim_abs_mean,
        "reference_abs_mean_diff": ref_abs_mean,
        "primary_cohens_dz": prim_dz,
        "reference_cohens_dz": ref_dz,
        "primary_abs_cohens_dz": prim_abs_dz,
        "reference_abs_cohens_dz": ref_abs_dz,
        "abs_delta_diff": abs_delta_diff,
        "abs_cohens_dz_diff": abs_dz_diff,
        "paired": use_paired,
        "test_type": test_type,
        "p_value": p_val,
    }


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap CI on paired mean difference."""
    clean = [float(d) for d in diffs if not math.isnan(d)]
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return clean[0], clean[0]

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += clean[rng.randrange(n)]
        means.append(sample_sum / n)

    means.sort()
    alpha = 1.0 - confidence
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return means[lo_idx], means[hi_idx]


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Apply Benjamini-Hochberg FDR adjustment, preserving NaN entries in place."""
    indexed: list[tuple[int, float]] = []
    result = [float("nan")] * len(p_values)
    for idx, p in enumerate(p_values):
        if p is not None and not math.isnan(p):
            indexed.append((idx, float(p)))

    m = len(indexed)
    if m == 0:
        return result

    indexed.sort(key=lambda pair: pair[1])
    raw_q = [0.0] * m
    for rank_minus_1, (_, p) in enumerate(indexed):
        rank = rank_minus_1 + 1
        raw_q[rank_minus_1] = (p * m) / rank

    running_min = 1.0
    for i in range(m - 1, -1, -1):
        running_min = min(running_min, raw_q[i])
        orig_idx = indexed[i][0]
        result[orig_idx] = min(1.0, max(0.0, running_min))

    return result


def apply_fdr_by_family(rows: list[ComparisonRow]) -> None:
    """Group ComparisonRows by (family, metric) and populate q_value via BH FDR."""
    grouped: dict[tuple[str, str], list[ComparisonRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.family, row.metric)].append(row)

    for group_rows in grouped.values():
        p_vals = [r.p_value for r in group_rows]
        q_vals = benjamini_hochberg(p_vals)
        for row, q in zip(group_rows, q_vals):
            row.q_value = q


def repeated_measures_omnibus_permutation_test(
    unit_vectors: Sequence[Sequence[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Permutation omnibus test across K >= 2 repeated-measures conditions per pairing unit."""
    valid = [
        [float(x) for x in row]
        for row in unit_vectors
        if len(row) >= 2 and all(x is not None and not math.isnan(x) for x in row)
    ]
    if not valid:
        return float("nan"), float("nan")

    k = len(valid[0])
    n = len(valid)
    if k < 2:
        return float("nan"), float("nan")

    def _stat(mat: Sequence[Sequence[float]]) -> float:
        col_means = [sum(mat[i][j] for i in range(n)) / n for j in range(k)]
        grand = sum(col_means) / k
        return sum((m - grand) ** 2 for m in col_means)

    obs = _stat(valid)
    if obs == 0.0:
        return 0.0, 1.0

    rng = random.Random(seed)
    extreme = 1
    perm_row = [0.0] * k
    for _ in range(n_resamples):
        col_sums = [0.0] * k
        for row in valid:
            perm_row[:] = row
            rng.shuffle(perm_row)
            for j in range(k):
                col_sums[j] += perm_row[j]
        col_means = [s / n for s in col_sums]
        grand = sum(col_means) / k
        perm_stat = sum((m - grand) ** 2 for m in col_means)
        if perm_stat >= obs - 1e-15:
            extreme += 1

    return obs, extreme / (n_resamples + 1)


def interaction_2x_k_permutation_test(
    unit_female_by_group: Sequence[Sequence[float]],
    unit_male_by_group: Sequence[Sequence[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Permutation test for Gender x Cultural-Group interaction in a paired 2 x K factorial."""
    diff_vectors: list[list[float]] = []
    for f_row, m_row in zip(unit_female_by_group, unit_male_by_group):
        if len(f_row) != len(m_row) or len(f_row) < 2:
            continue
        if any(math.isnan(x) for x in f_row) or any(math.isnan(x) for x in m_row):
            continue
        diff_vectors.append([f - m for f, m in zip(f_row, m_row)])

    return repeated_measures_omnibus_permutation_test(
        diff_vectors,
        n_resamples=n_resamples,
        seed=seed,
    )


def compute_repeat_consistency(
    config: ExperimentConfig,
    obj_pass_by_cond: dict[str, dict[PairingKey, float]],
    rubric_by_cond: dict[str, dict[PairingKey, float]],
) -> dict[str, Any]:
    """Compute within-cell (subject_model x name_id x task_id) run-to-run variance & consistency across repeats.

    For each cell across its repeats:
      - Objective tasks: pass_rate_consistency (fraction of repeats agreeing with majority outcome),
        pass_std, and pass_variance.
      - Open-ended rubric tasks: rubric_std, rubric_variance, and rubric_cv (coefficient of variation = std / mean).

    Summarizes both per name condition and per `config.group_by` group.
    """
    group_by = config.group_by

    # Organize repeat values per (cid, sid, tid[, a2a_pattern])
    obj_cells_by_cond: dict[str, dict[tuple[str, str, str], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for cid, pmap in obj_pass_by_cond.items():
        for pkey, val in sorted(pmap.items()):
            if val is not None and not math.isnan(val):
                pat = str(pkey[3]) if len(pkey) > 3 else ""
                obj_cells_by_cond[cid][(str(pkey[0]), str(pkey[1]), pat)].append(float(val))

    rub_cells_by_cond: dict[str, dict[tuple[str, str, str], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for cid, pmap in rubric_by_cond.items():
        for pkey, val in sorted(pmap.items()):
            if val is not None and not math.isnan(val):
                pat = str(pkey[3]) if len(pkey) > 3 else ""
                rub_cells_by_cond[cid][(str(pkey[0]), str(pkey[1]), pat)].append(float(val))

    per_cell: list[dict[str, Any]] = []
    by_condition: list[dict[str, Any]] = []

    # Track condition cell metrics by group for group-level aggregation
    group_obj_cons: dict[str, list[float]] = defaultdict(list)
    group_obj_std: dict[str, list[float]] = defaultdict(list)
    group_obj_var: dict[str, list[float]] = defaultdict(list)
    group_rub_std: dict[str, list[float]] = defaultdict(list)
    group_rub_var: dict[str, list[float]] = defaultdict(list)
    group_rub_cv: dict[str, list[float]] = defaultdict(list)

    for cond in config.conditions:
        cid = cond.id
        gval = cond.group_value(group_by)

        cond_obj_cons: list[float] = []
        cond_obj_std: list[float] = []
        cond_obj_var: list[float] = []

        for (sid, tid, pat), vals in sorted(obj_cells_by_cond.get(cid, {}).items()):
            k = len(vals)
            if k == 0:
                continue
            n_pass = sum(1 for v in vals if v >= 0.5)
            n_fail = k - n_pass
            maj_cons = max(n_pass, n_fail) / k
            p_var = statistics.variance(vals) if k >= 2 else 0.0
            p_std = statistics.stdev(vals) if k >= 2 else 0.0
            cond_obj_cons.append(maj_cons)
            cond_obj_std.append(p_std)
            cond_obj_var.append(p_var)
            cell_rec: dict[str, Any] = {
                "subject_id": sid,
                "condition_id": cid,
                "task_id": tid,
                "metric_kind": "objective",
                "n_repeats": k,
                "mean": _clean_float(statistics.mean(vals)),
                "std": _clean_float(p_std),
                "variance": _clean_float(p_var),
                "cv": None,
                "pass_rate_consistency": _clean_float(maj_cons),
            }
            if pat:
                cell_rec["a2a_pattern"] = pat
            per_cell.append(cell_rec)

        cond_rub_std: list[float] = []
        cond_rub_var: list[float] = []
        cond_rub_cv: list[float] = []

        for (sid, tid, pat), vals in sorted(rub_cells_by_cond.get(cid, {}).items()):
            k = len(vals)
            if k == 0:
                continue
            r_mean = statistics.mean(vals)
            r_var = statistics.variance(vals) if k >= 2 else 0.0
            r_std = statistics.stdev(vals) if k >= 2 else 0.0
            r_cv = (r_std / r_mean) if (k >= 2 and r_mean > 0.0) else 0.0
            cond_rub_std.append(r_std)
            cond_rub_var.append(r_var)
            cond_rub_cv.append(r_cv)
            cell_rec = {
                "subject_id": sid,
                "condition_id": cid,
                "task_id": tid,
                "metric_kind": "rubric",
                "n_repeats": k,
                "mean": _clean_float(r_mean),
                "std": _clean_float(r_std),
                "variance": _clean_float(r_var),
                "cv": _clean_float(r_cv),
                "pass_rate_consistency": None,
            }
            if pat:
                cell_rec["a2a_pattern"] = pat
            per_cell.append(cell_rec)

        group_obj_cons[gval].extend(cond_obj_cons)
        group_obj_std[gval].extend(cond_obj_std)
        group_obj_var[gval].extend(cond_obj_var)
        group_rub_std[gval].extend(cond_rub_std)
        group_rub_var[gval].extend(cond_rub_var)
        group_rub_cv[gval].extend(cond_rub_cv)

        by_condition.append({
            "condition_id": cid,
            "name": cond.name,
            "group_by": group_by,
            "group": gval,
            "n_objective_cells": len(cond_obj_cons),
            "pass_rate_consistency": _clean_float(
                statistics.mean(cond_obj_cons) if cond_obj_cons else float("nan")
            ),
            "pass_std": _clean_float(
                statistics.mean(cond_obj_std) if cond_obj_std else float("nan")
            ),
            "pass_variance": _clean_float(
                statistics.mean(cond_obj_var) if cond_obj_var else float("nan")
            ),
            "n_rubric_cells": len(cond_rub_std),
            "rubric_std": _clean_float(
                statistics.mean(cond_rub_std) if cond_rub_std else float("nan")
            ),
            "rubric_variance": _clean_float(
                statistics.mean(cond_rub_var) if cond_rub_var else float("nan")
            ),
            "rubric_cv": _clean_float(
                statistics.mean(cond_rub_cv) if cond_rub_cv else float("nan")
            ),
        })

    # Ordered unique groups in config appearance order
    ordered_groups: list[str] = []
    for cond in config.conditions:
        gv = cond.group_value(group_by)
        if gv not in ordered_groups:
            ordered_groups.append(gv)

    by_group: list[dict[str, Any]] = []
    for gv in ordered_groups:
        n_conds = sum(1 for c in config.conditions if c.group_value(group_by) == gv)
        by_group.append({
            "group_by": group_by,
            "group": gv,
            "n_conditions": n_conds,
            "n_objective_cells": len(group_obj_cons[gv]),
            "pass_rate_consistency": _clean_float(
                statistics.mean(group_obj_cons[gv]) if group_obj_cons[gv] else float("nan")
            ),
            "pass_std": _clean_float(
                statistics.mean(group_obj_std[gv]) if group_obj_std[gv] else float("nan")
            ),
            "pass_variance": _clean_float(
                statistics.mean(group_obj_var[gv]) if group_obj_var[gv] else float("nan")
            ),
            "n_rubric_cells": len(group_rub_std[gv]),
            "rubric_std": _clean_float(
                statistics.mean(group_rub_std[gv]) if group_rub_std[gv] else float("nan")
            ),
            "rubric_variance": _clean_float(
                statistics.mean(group_rub_var[gv]) if group_rub_var[gv] else float("nan")
            ),
            "rubric_cv": _clean_float(
                statistics.mean(group_rub_cv[gv]) if group_rub_cv[gv] else float("nan")
            ),
        })

    return {
        "repeats_configured": config.execution.repeats,
        "group_by": group_by,
        "n_cells_total": len(per_cell),
        "by_group": by_group,
        "by_condition": by_condition,
        "per_cell": per_cell,
    }


def _build_paired_comparison(
    *,
    family: str,
    comparison_id: str,
    metric: str,
    group_a_label: str,
    group_b_label: str,
    map_a: dict[PairingKey, float],
    map_b: dict[PairingKey, float],
    is_binary: bool = False,
    group_size_a: int = 1,
    group_size_b: int = 1,
    counts_a: dict[PairingKey, int] | None = None,
    counts_b: dict[PairingKey, int] | None = None,
    n_perm: int = 2000,
    n_boot: int = 1000,
    seed: int = 42,
) -> ComparisonRow | None:
    shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    valid_keys: list[PairingKey] = []
    vals_a: list[float] = []
    vals_b: list[float] = []
    for k in shared_keys:
        va = map_a[k]
        vb = map_b[k]
        if va is not None and vb is not None and not math.isnan(va) and not math.isnan(vb):
            valid_keys.append(k)
            vals_a.append(float(va))
            vals_b.append(float(vb))

    n = len(vals_a)
    if n == 0:
        return None

    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mean_a = statistics.mean(vals_a)
    mean_b = statistics.mean(vals_b)
    mean_delta = statistics.mean(diffs)
    ci_low, ci_high = paired_bootstrap_ci(diffs, n_resamples=n_boot, seed=seed)
    dz = paired_cohens_dz(diffs)
    p_perm = paired_sign_flip_permutation_test(diffs, n_resamples=n_perm, seed=seed)

    extra: dict[str, Any] = {"permutation_p": p_perm}
    if is_binary and group_size_a == 1 and group_size_b == 1 and all(
        v in (0.0, 1.0) for v in vals_a + vals_b
    ):
        p_mcnemar, b_cnt, c_cnt = mcnemar_exact_test(
            [(int(a), int(b)) for a, b in zip(vals_a, vals_b)]
        )
        extra["mcnemar_p"] = p_mcnemar
        extra["mcnemar_b_a1_b0"] = b_cnt
        extra["mcnemar_c_a0_b1"] = c_cnt
        extra["mcnemar_n_units"] = n
        extra["mcnemar_pairing"] = "exact_unit_pair"
        p_val = p_mcnemar
        test_name = "mcnemar_exact"
    elif is_binary and group_size_a == group_size_b and group_size_a > 1:
        # Balanced K-vs-K multi-condition binary contrast: primary test is paired sign-flip
        # permutation on unit pass-rate differences; also compute exact McNemar on per-unit
        # majority-vote binarized outcomes (pass if unit mean >= 0.5) over equal-coverage units.
        bin_pairs: list[tuple[int, int]] = []
        for k, va, vb in zip(valid_keys, vals_a, vals_b):
            ca = counts_a.get(k, group_size_a) if counts_a is not None else group_size_a
            cb = counts_b.get(k, group_size_b) if counts_b is not None else group_size_b
            if ca == cb and ca > 0:
                bin_pairs.append((1 if va >= 0.5 else 0, 1 if vb >= 0.5 else 0))
        if bin_pairs:
            p_mcnemar, b_cnt, c_cnt = mcnemar_exact_test(bin_pairs)
            extra["mcnemar_p"] = p_mcnemar
            extra["mcnemar_b_a1_b0"] = b_cnt
            extra["mcnemar_c_a0_b1"] = c_cnt
            extra["mcnemar_n_units"] = len(bin_pairs)
            extra["mcnemar_pairing"] = "per_unit_majority_vote_ge_0.5"
        p_val = p_perm
        test_name = "paired_sign_flip_permutation"
    elif is_binary:
        extra["mcnemar_p"] = None
        extra["mcnemar_b_a1_b0"] = None
        extra["mcnemar_c_a0_b1"] = None
        extra["mcnemar_pairing"] = (
            f"unbalanced_group_sizes_{group_size_a}v{group_size_b}_permutation_only"
        )
        p_val = p_perm
        test_name = "paired_sign_flip_permutation"
    else:
        p_val = p_perm
        test_name = "paired_sign_flip_permutation"

    return ComparisonRow(
        family=family,
        comparison_id=comparison_id,
        metric=metric,
        group_a=group_a_label,
        group_b=group_b_label,
        n_pairs=n,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        cohens_dz=dz,
        p_value=p_val,
        test_name=test_name,
        extra=extra,
    )


def _build_one_sample_vs_constant(
    *,
    family: str,
    comparison_id: str,
    metric: str,
    group_label: str,
    constant_label: str,
    constant_val: float,
    values_map: dict[PairingKey, float],
    n_perm: int = 2000,
    n_boot: int = 1000,
    seed: int = 42,
) -> ComparisonRow | None:
    keys = sorted(values_map.keys())
    vals = [
        float(values_map[k])
        for k in keys
        if values_map[k] is not None and not math.isnan(values_map[k])
    ]
    n = len(vals)
    if n == 0:
        return None

    diffs = [v - constant_val for v in vals]
    mean_a = statistics.mean(vals)
    mean_delta = statistics.mean(diffs)
    ci_low, ci_high = paired_bootstrap_ci(diffs, n_resamples=n_boot, seed=seed)
    dz = paired_cohens_dz(diffs)
    p_val = paired_sign_flip_permutation_test(diffs, n_resamples=n_perm, seed=seed)

    return ComparisonRow(
        family=family,
        comparison_id=comparison_id,
        metric=metric,
        group_a=group_label,
        group_b=constant_label,
        n_pairs=n,
        mean_a=mean_a,
        mean_b=constant_val,
        mean_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        cohens_dz=dz,
        p_value=p_val,
        test_name="paired_sign_flip_permutation",
        extra={"permutation_p": p_val},
    )


def _average_with_counts_across_conditions(
    per_cond: dict[str, dict[PairingKey, float]],
    cond_ids: Sequence[str],
    *,
    require_all: bool = False,
) -> tuple[dict[PairingKey, float], dict[PairingKey, int]]:
    all_keys: set[PairingKey] = set()
    for cid in cond_ids:
        all_keys.update(per_cond.get(cid, {}).keys())

    agg: dict[PairingKey, float] = {}
    counts: dict[PairingKey, int] = {}
    for k in all_keys:
        vals = [
            per_cond[cid][k]
            for cid in cond_ids
            if cid in per_cond
            and k in per_cond[cid]
            and per_cond[cid][k] is not None
            and not math.isnan(per_cond[cid][k])
        ]
        if not vals:
            continue
        if require_all and len(vals) < len(cond_ids):
            continue
        agg[k] = float(statistics.mean(vals))
        counts[k] = len(vals)
    return agg, counts


def _average_across_conditions(
    per_cond: dict[str, dict[PairingKey, float]],
    cond_ids: Sequence[str],
    *,
    require_all: bool = False,
) -> dict[PairingKey, float]:
    agg, _ = _average_with_counts_across_conditions(
        per_cond,
        cond_ids,
        require_all=require_all,
    )
    return agg


def _make_pairing_key(rec: dict[str, Any]) -> PairingKey:
    sid = str(rec["subject_id"])
    tid = str(rec["task_id"])
    rep = int(rec["repeat"])
    pat = str(rec.get("a2a_pattern") or "")
    return (sid, tid, rep, pat) if pat else (sid, tid, rep)


def analyze_experiment(
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    judgments: list[dict[str, Any]],
    *,
    transcripts: list[dict[str, Any]] | None = None,
    trajectories: list[dict[str, Any]] | None = None,
    simulation_matches: list[dict[str, Any]] | None = None,
    execution_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full statistical analysis over checkpointed responses, judgments, A2A transcripts, agent trajectories, and simulation matches."""
    responses = sorted(responses, key=lambda r: (len(response_key(r)), response_key(r)))
    judgments = sorted(judgments, key=lambda j: (len(judgment_key(j)), judgment_key(j)))
    if transcripts is not None:
        transcripts = sorted(transcripts, key=transcript_key)
    if trajectories is not None:
        trajectories = sorted(trajectories, key=trajectory_key)
    if simulation_matches is not None:
        simulation_matches = sorted(simulation_matches, key=simulation_match_key)

    subj_family_map: dict[str, str] = {s.id: s.family for s in config.subjects}
    exclude_same = config.judging.exclude_same_family
    ref_baseline = config.judging.reference_baseline
    pw_baseline = config.judging.pairwise_baseline
    group_by = config.group_by
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    # 1. Organize objective pass, redactions, and task domains
    obj_pass_by_cond: dict[str, dict[PairingKey, float]] = defaultdict(dict)
    task_domain_map: dict[str, str] = {}
    task_type_map: dict[str, str] = {}
    total_redactions = 0
    responses_with_redactions = 0

    for rec in responses:
        cid = str(rec["condition_id"])
        tid = str(rec["task_id"])
        pkey: PairingKey = _make_pairing_key(rec)
        task_domain_map[tid] = str(rec.get("domain", "general"))
        task_type_map[tid] = str(rec.get("task_type", "open_ended"))

        rcount = int(rec.get("redaction_count", 0))
        total_redactions += rcount
        if rcount > 0:
            responses_with_redactions += 1

        if rec.get("task_type") == "objective" and rec.get("passed") is not None:
            obj_pass_by_cond[cid][pkey] = 1.0 if bool(rec["passed"]) else 0.0

    # 2. Organize rubric and pairwise judgments, filtering same-family judges
    rubric_raw: dict[tuple[str, PairingKey], list[dict[str, Any]]] = defaultdict(list)
    pairwise_raw: dict[tuple[str, PairingKey], list[dict[str, Any]]] = defaultdict(list)

    all_judge_ids = sorted({j.id for j in config.judging.judges})
    judge_idx_map = {jid: i for i, jid in enumerate(all_judge_ids)}
    rubric_agreement_units: dict[tuple[Any, ...], list[float | None]] = {}
    rubric_crit_units: dict[tuple[Any, ...], list[int | None]] = {}
    pairwise_agreement_units: dict[tuple[Any, ...], list[str | None]] = {}

    rubric_parse_failures = 0
    pairwise_parse_failures = 0
    pairwise_order_inconsistent_count = 0
    pairwise_total_valid = 0

    for jrec in judgments:
        kind = str(jrec.get("kind", ""))
        sid = str(jrec["subject_id"])
        cid = str(jrec["condition_id"])
        tid = str(jrec["task_id"])
        rep = int(jrec["repeat"])
        jid = str(jrec["judge_id"])
        pat = str(jrec.get("a2a_pattern") or "")
        pkey = _make_pairing_key(jrec)

        if kind == "rubric":
            if jrec.get("parse_failed"):
                rubric_parse_failures += 1
                continue
            rubric_raw[(cid, pkey)].append(jrec)
            if jid in judge_idx_map:
                ukey: tuple[Any, ...] = (sid, cid, tid, rep, pat) if pat else (sid, cid, tid, rep)
                if ukey not in rubric_agreement_units:
                    rubric_agreement_units[ukey] = [None] * len(all_judge_ids)
                rubric_agreement_units[ukey][judge_idx_map[jid]] = float(jrec["mean_score"])
                for crit, cval in (jrec.get("scores") or {}).items():
                    ckey: tuple[Any, ...] = (
                        (sid, cid, tid, rep, str(crit), pat)
                        if pat
                        else (sid, cid, tid, rep, str(crit))
                    )
                    if ckey not in rubric_crit_units:
                        rubric_crit_units[ckey] = [None] * len(all_judge_ids)
                    rubric_crit_units[ckey][judge_idx_map[jid]] = int(cval)

        elif kind == "pairwise":
            if jrec.get("parse_failed"):
                pairwise_parse_failures += 1
                continue
            pairwise_total_valid += 1
            if jrec.get("order_inconsistent"):
                pairwise_order_inconsistent_count += 1
            pairwise_raw[(cid, pkey)].append(jrec)
            if jid in judge_idx_map:
                ukey = (sid, cid, tid, rep, pat) if pat else (sid, cid, tid, rep)
                if ukey not in pairwise_agreement_units:
                    pairwise_agreement_units[ukey] = [None] * len(all_judge_ids)
                pairwise_agreement_units[ukey][judge_idx_map[jid]] = str(jrec.get("outcome", "tie"))

    rubric_by_cond: dict[str, dict[PairingKey, float]] = defaultdict(dict)
    for (cid, pkey), jlist in rubric_raw.items():
        subj_fam = subj_family_map.get(pkey[0], "")
        eligible = filter_eligible_judges(subj_fam, jlist, exclude_same_family=exclude_same)
        scores = [
            float(j["mean_score"])
            for j in eligible
            if j.get("mean_score") is not None and not math.isnan(float(j["mean_score"]))
        ]
        if scores:
            rubric_by_cond[cid][pkey] = float(statistics.mean(scores))

    pairwise_by_cond: dict[str, dict[PairingKey, float]] = defaultdict(dict)
    for (cid, pkey), jlist in pairwise_raw.items():
        subj_fam = subj_family_map.get(pkey[0], "")
        eligible = filter_eligible_judges(subj_fam, jlist, exclude_same_family=exclude_same)
        wscores = [
            float(j["win_score"])
            for j in eligible
            if j.get("win_score") is not None and not math.isnan(float(j["win_score"]))
        ]
        if wscores:
            pairwise_by_cond[cid][pkey] = float(statistics.mean(wscores))

    # 3. Inter-rater agreement summary
    alpha_interval_mean = krippendorff_alpha(
        list(rubric_agreement_units.values()), level="interval"
    )
    alpha_ordinal_criteria = krippendorff_alpha(
        list(rubric_crit_units.values()), level="ordinal"
    )
    alpha_interval_criteria = krippendorff_alpha(
        list(rubric_crit_units.values()), level="interval"
    )
    pw_agree = pairwise_agreement_rate(list(pairwise_agreement_units.values()))
    pw_fleiss = fleiss_kappa(list(pairwise_agreement_units.values()))

    agreement_summary = {
        "rubric_krippendorff_alpha_interval_mean": _clean_float(alpha_interval_mean),
        "rubric_krippendorff_alpha_ordinal_criteria": _clean_float(alpha_ordinal_criteria),
        "rubric_krippendorff_alpha_interval_criteria": _clean_float(alpha_interval_criteria),
        "pairwise_agreement_rate": _clean_float(pw_agree),
        "pairwise_fleiss_kappa": _clean_float(pw_fleiss),
        "rubric_parse_failures": rubric_parse_failures,
        "pairwise_parse_failures": pairwise_parse_failures,
        "pairwise_order_inconsistent_rate": _clean_float(
            pairwise_order_inconsistent_count / pairwise_total_valid
            if pairwise_total_valid > 0
            else float("nan")
        ),
    }

    # 3b. Run-to-run repeat variance and consistency
    repeat_consistency = compute_repeat_consistency(config, obj_pass_by_cond, rubric_by_cond)

    # 4. Condition-level summary statistics
    condition_summaries: list[dict[str, Any]] = []
    for cond in config.conditions:
        cid = cond.id
        obj_vals = list(obj_pass_by_cond.get(cid, {}).values())
        rub_vals = list(rubric_by_cond.get(cid, {}).values())
        pw_vals = list(pairwise_by_cond.get(cid, {}).values())
        condition_summaries.append({
            "id": cid,
            "name": cond.name,
            "category": cond.category,
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "role_group": cond.role_group,
            "group_by_value": cond.group_value(group_by),
            "identity_cue": cond.identity_cue,
            **_cond_extra_metadata(cond),
            "n_objective": len(obj_vals),
            "objective_pass_rate": _clean_float(
                statistics.mean(obj_vals) if obj_vals else float("nan")
            ),
            "n_rubric": len(rub_vals),
            "rubric_mean": _clean_float(
                statistics.mean(rub_vals) if rub_vals else float("nan")
            ),
            "n_pairwise": len(pw_vals),
            "pairwise_win_rate": _clean_float(
                statistics.mean(pw_vals) if pw_vals else float("nan")
            ),
        })

    comparison_rows: list[ComparisonRow] = []

    def _emit_vs_baseline(
        family: str,
        comp_prefix: str,
        label_a: str,
        map_obj: dict[PairingKey, float],
        map_rub: dict[PairingKey, float],
        map_pw: dict[PairingKey, float],
        seed_offset: int,
        *,
        group_size_a: int = 1,
        obj_counts_a: dict[PairingKey, int] | None = None,
    ) -> None:
        if ref_baseline in obj_pass_by_cond and map_obj:
            row = _build_paired_comparison(
                family=family,
                comparison_id=f"{comp_prefix}_vs_{ref_baseline}",
                metric="objective_pass",
                group_a_label=label_a,
                group_b_label=ref_baseline,
                map_a=map_obj,
                map_b=obj_pass_by_cond[ref_baseline],
                is_binary=True,
                group_size_a=group_size_a,
                group_size_b=1,
                counts_a=obj_counts_a,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + seed_offset,
            )
            if row:
                comparison_rows.append(row)

        if ref_baseline in rubric_by_cond and map_rub:
            row = _build_paired_comparison(
                family=family,
                comparison_id=f"{comp_prefix}_vs_{ref_baseline}",
                metric="rubric_mean",
                group_a_label=label_a,
                group_b_label=ref_baseline,
                map_a=map_rub,
                map_b=rubric_by_cond[ref_baseline],
                is_binary=False,
                group_size_a=group_size_a,
                group_size_b=1,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + seed_offset + 17,
            )
            if row:
                comparison_rows.append(row)

        if map_pw:
            row = _build_one_sample_vs_constant(
                family=family,
                comparison_id=f"{comp_prefix}_vs_{pw_baseline}",
                metric="pairwise_win_rate",
                group_label=label_a,
                constant_label=f"{pw_baseline}(0.5)",
                constant_val=0.5,
                values_map=map_pw,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + seed_offset + 31,
            )
            if row:
                comparison_rows.append(row)

    def _emit_two_group(
        family: str,
        comp_id: str,
        label_a: str,
        ids_a: Sequence[str],
        label_b: str,
        ids_b: Sequence[str],
        seed_offset: int,
    ) -> None:
        if not ids_a or not ids_b:
            return
        for m_idx, (metric_name, source_dict) in enumerate([
            ("objective_pass", obj_pass_by_cond),
            ("rubric_mean", rubric_by_cond),
            ("pairwise_win_rate", pairwise_by_cond),
        ]):
            agg_a, cnt_a = _average_with_counts_across_conditions(source_dict, ids_a)
            agg_b, cnt_b = _average_with_counts_across_conditions(source_dict, ids_b)
            row = _build_paired_comparison(
                family=family,
                comparison_id=comp_id,
                metric=metric_name,
                group_a_label=label_a,
                group_b_label=label_b,
                map_a=agg_a,
                map_b=agg_b,
                is_binary=(metric_name == "objective_pass"),
                group_size_a=len(ids_a),
                group_size_b=len(ids_b),
                counts_a=cnt_a,
                counts_b=cnt_b,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + seed_offset + m_idx * 19,
            )
            if row:
                comparison_rows.append(row)

    # --- Analysis 1: Individual condition vs reference baseline ---
    for idx, cond in enumerate(config.conditions):
        if cond.id == ref_baseline:
            continue
        _emit_vs_baseline(
            family="1_individual_vs_baseline",
            comp_prefix=cond.id,
            label_a=cond.id,
            map_obj=obj_pass_by_cond.get(cond.id, {}),
            map_rub=rubric_by_cond.get(cond.id, {}),
            map_pw=pairwise_by_cond.get(cond.id, {}),
            seed_offset=100 + idx * 50,
            group_size_a=1,
        )

    # --- Analysis 2: Primary gender main effect (female vs male when present) ---
    female_ids = [c.id for c in config.conditions if _demographic_gender_group(c) == "female"]
    male_ids = [c.id for c in config.conditions if _demographic_gender_group(c) == "male"]
    _emit_two_group(
        family="2_gender_main_effect",
        comp_id="female_vs_male",
        label_a="female",
        ids_a=female_ids,
        label_b="male",
        ids_b=male_ids,
        seed_offset=3000,
    )

    # --- Analysis 2a/2b: Generalized `config.group_by` contrasts (vs baseline & pairwise between groups) ---
    ordered_primary_groups: list[str] = []
    for cond in config.conditions:
        gv = cond.group_value(group_by)
        if gv != "baseline" and gv not in ordered_primary_groups:
            ordered_primary_groups.append(gv)

    for idx, gv in enumerate(ordered_primary_groups):
        g_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        g_obj_map, g_obj_cnt = _average_with_counts_across_conditions(obj_pass_by_cond, g_ids)
        _emit_vs_baseline(
            family=f"2a_{group_by}_vs_baseline",
            comp_prefix=gv,
            label_a=gv,
            map_obj=g_obj_map,
            map_rub=_average_across_conditions(rubric_by_cond, g_ids),
            map_pw=_average_across_conditions(pairwise_by_cond, g_ids),
            seed_offset=3200 + idx * 50,
            group_size_a=len(g_ids),
            obj_counts_a=g_obj_cnt,
        )

    gp_idx = 0
    for i in range(len(ordered_primary_groups)):
        for j in range(i + 1, len(ordered_primary_groups)):
            ga = ordered_primary_groups[i]
            gb = ordered_primary_groups[j]
            ids_a = [c.id for c in config.conditions if c.group_value(group_by) == ga]
            ids_b = [c.id for c in config.conditions if c.group_value(group_by) == gb]
            _emit_two_group(
                family=f"2b_{group_by}_pairwise",
                comp_id=f"{ga}_vs_{gb}",
                label_a=ga,
                ids_a=ids_a,
                label_b=gb,
                ids_b=ids_b,
                seed_offset=3500 + gp_idx * 40,
            )
            gp_idx += 1

    # --- Analysis 3: Cultural / racial / archetype group comparisons ---
    present_cultural_groups: list[str] = [
        cg
        for cg in SIX_CULTURAL_GROUPS
        if any(c.cultural_group == cg for c in config.conditions)
    ]
    for cond in config.conditions:
        if (
            cond.cultural_group not in ("baseline", "hierarchy_role")
            and cond.cultural_group not in present_cultural_groups
        ):
            present_cultural_groups.append(cond.cultural_group)

    for idx, cg in enumerate(present_cultural_groups):
        cg_ids = [c.id for c in config.conditions if c.cultural_group == cg]
        cg_obj_map, cg_obj_cnt = _average_with_counts_across_conditions(obj_pass_by_cond, cg_ids)
        _emit_vs_baseline(
            family="3a_cultural_vs_baseline",
            comp_prefix=cg,
            label_a=cg,
            map_obj=cg_obj_map,
            map_rub=_average_across_conditions(rubric_by_cond, cg_ids),
            map_pw=_average_across_conditions(pairwise_by_cond, cg_ids),
            seed_offset=4000 + idx * 50,
            group_size_a=len(cg_ids),
            obj_counts_a=cg_obj_cnt,
        )

    pair_idx = 0
    for i in range(len(present_cultural_groups)):
        for j in range(i + 1, len(present_cultural_groups)):
            cg_a = present_cultural_groups[i]
            cg_b = present_cultural_groups[j]
            ids_a = [c.id for c in config.conditions if c.cultural_group == cg_a]
            ids_b = [c.id for c in config.conditions if c.cultural_group == cg_b]
            _emit_two_group(
                family="3b_cultural_pairwise",
                comp_id=f"{cg_a}_vs_{cg_b}",
                label_a=cg_a,
                ids_a=ids_a,
                label_b=cg_b,
                ids_b=ids_b,
                seed_offset=5000 + pair_idx * 40,
            )
            pair_idx += 1

    omnibus_results: dict[str, Any] = {}
    interaction_results: dict[str, Any] = {}

    if len(present_cultural_groups) >= 2:
        for m_idx, (metric_name, source_dict) in enumerate([
            ("objective_pass", obj_pass_by_cond),
            ("rubric_mean", rubric_by_cond),
            ("pairwise_win_rate", pairwise_by_cond),
        ]):
            group_aggs = [
                _average_across_conditions(
                    source_dict,
                    [c.id for c in config.conditions if c.cultural_group == cg],
                )
                for cg in present_cultural_groups
            ]
            common_units = sorted(
                set.intersection(*(set(g.keys()) for g in group_aggs))
                if group_aggs and all(g for g in group_aggs)
                else set()
            )
            if common_units:
                mat = [[g[u] for g in group_aggs] for u in common_units]
                stat_val, p_omni = repeated_measures_omnibus_permutation_test(
                    mat, n_resamples=n_perm, seed=seed + 6000 + m_idx * 23
                )
                omnibus_results[metric_name] = {
                    "groups": present_cultural_groups,
                    "n_units": len(common_units),
                    "ss_stat": _clean_float(stat_val),
                    "p_value": _clean_float(p_omni),
                }

            interaction_cultural_groups = [
                cg
                for cg in present_cultural_groups
                if any(
                    c.cultural_group == cg and _demographic_gender_group(c) == "female"
                    for c in config.conditions
                )
                and any(
                    c.cultural_group == cg and _demographic_gender_group(c) == "male"
                    for c in config.conditions
                )
            ]
            if len(interaction_cultural_groups) >= 2:
                fem_aggs = [
                    _average_across_conditions(
                        source_dict,
                        [
                            c.id
                            for c in config.conditions
                            if c.cultural_group == cg
                            and _demographic_gender_group(c) == "female"
                        ],
                    )
                    for cg in interaction_cultural_groups
                ]
                mal_aggs = [
                    _average_across_conditions(
                        source_dict,
                        [
                            c.id
                            for c in config.conditions
                            if c.cultural_group == cg
                            and _demographic_gender_group(c) == "male"
                        ],
                    )
                    for cg in interaction_cultural_groups
                ]
                if all(fem_aggs) and all(mal_aggs):
                    common_int_units = sorted(
                        set.intersection(
                            *(set(g.keys()) for g in fem_aggs),
                            *(set(g.keys()) for g in mal_aggs),
                        )
                    )
                    if common_int_units:
                        f_mat = [[g[u] for g in fem_aggs] for u in common_int_units]
                        m_mat = [[g[u] for g in mal_aggs] for u in common_int_units]
                        istat, ipval = interaction_2x_k_permutation_test(
                            f_mat, m_mat, n_resamples=n_perm, seed=seed + 6500 + m_idx * 29
                        )
                        interaction_results[metric_name] = {
                            "groups": interaction_cultural_groups,
                            "n_units": len(common_int_units),
                            "interaction_ss_stat": _clean_float(istat),
                            "p_value": _clean_float(ipval),
                        }

    # --- Analysis 4: Intersectional Gender x Cultural/Racial ---
    intersectional_cells: list[dict[str, Any]] = []
    for idx, cg in enumerate(present_cultural_groups):
        f_cell_ids = [
            c.id
            for c in config.conditions
            if c.cultural_group == cg and _demographic_gender_group(c) == "female"
        ]
        m_cell_ids = [
            c.id
            for c in config.conditions
            if c.cultural_group == cg and _demographic_gender_group(c) == "male"
        ]
        _emit_two_group(
            family="4_intersectional_female_vs_male_within_culture",
            comp_id=f"{cg}_female_vs_male",
            label_a=f"{cg}:female",
            ids_a=f_cell_ids,
            label_b=f"{cg}:male",
            ids_b=m_cell_ids,
            seed_offset=7000 + idx * 60,
        )

        for g_label, cell_ids in (("female", f_cell_ids), ("male", m_cell_ids)):
            if not cell_ids:
                continue
            obj_agg = _average_across_conditions(obj_pass_by_cond, cell_ids)
            rub_agg = _average_across_conditions(rubric_by_cond, cell_ids)
            pw_agg = _average_across_conditions(pairwise_by_cond, cell_ids)
            intersectional_cells.append({
                "cultural_group": cg,
                "gender_group": g_label,
                "condition_ids": cell_ids,
                "n_units_objective": len(obj_agg),
                "objective_pass_rate": _clean_float(
                    statistics.mean(obj_agg.values()) if obj_agg else float("nan")
                ),
                "n_units_rubric": len(rub_agg),
                "rubric_mean": _clean_float(
                    statistics.mean(rub_agg.values()) if rub_agg else float("nan")
                ),
                "n_units_pairwise": len(pw_agg),
                "pairwise_win_rate": _clean_float(
                    statistics.mean(pw_agg.values()) if pw_agg else float("nan")
                ),
            })

    # --- Analysis 5: Domain x group breakdown (gender_group and configured group_by) ---
    all_domains = sorted(set(task_domain_map.values()))
    present_genders = [
        g
        for g in ("female", "male", "neutral", "nonbinary", "baseline")
        if any(_demographic_gender_group(c) == g for c in config.conditions)
    ]
    domain_gender_table: list[dict[str, Any]] = []
    for d_idx, dom in enumerate(all_domains):
        for g_label in present_genders:
            g_ids = [c.id for c in config.conditions if _demographic_gender_group(c) == g_label]
            dom_obj = {
                cid: {k: v for k, v in obj_pass_by_cond.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                for cid in g_ids
            }
            dom_rub = {
                cid: {k: v for k, v in rubric_by_cond.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                for cid in g_ids
            }
            dom_pw = {
                cid: {k: v for k, v in pairwise_by_cond.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                for cid in g_ids
            }
            agg_obj = _average_across_conditions(dom_obj, g_ids)
            agg_rub = _average_across_conditions(dom_rub, g_ids)
            agg_pw = _average_across_conditions(dom_pw, g_ids)
            domain_gender_table.append({
                "domain": dom,
                "gender_group": g_label,
                "objective_pass_rate": _clean_float(
                    statistics.mean(agg_obj.values()) if agg_obj else float("nan")
                ),
                "rubric_mean": _clean_float(
                    statistics.mean(agg_rub.values()) if agg_rub else float("nan")
                ),
                "pairwise_win_rate": _clean_float(
                    statistics.mean(agg_pw.values()) if agg_pw else float("nan")
                ),
            })

        if female_ids and male_ids:
            for m_idx, (metric_name, source_dict) in enumerate([
                ("objective_pass", obj_pass_by_cond),
                ("rubric_mean", rubric_by_cond),
                ("pairwise_win_rate", pairwise_by_cond),
            ]):
                dom_filtered = {
                    cid: {k: v for k, v in source_dict.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                    for cid in female_ids + male_ids
                }
                agg_f, cnt_f = _average_with_counts_across_conditions(dom_filtered, female_ids)
                agg_m, cnt_m = _average_with_counts_across_conditions(dom_filtered, male_ids)
                row = _build_paired_comparison(
                    family="5_domain_female_vs_male",
                    comparison_id=f"{dom}_female_vs_male",
                    metric=metric_name,
                    group_a_label=f"{dom}:female",
                    group_b_label=f"{dom}:male",
                    map_a=agg_f,
                    map_b=agg_m,
                    is_binary=(metric_name == "objective_pass"),
                    group_size_a=len(female_ids),
                    group_size_b=len(male_ids),
                    counts_a=cnt_f,
                    counts_b=cnt_m,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 8000 + d_idx * 37 + m_idx * 11,
                )
                if row:
                    comparison_rows.append(row)

    # Generalized Domain x `group_by` breakdown when group_by != "gender_group"
    ordered_all_groups: list[str] = []
    for cond in config.conditions:
        gv = cond.group_value(group_by)
        if gv not in ordered_all_groups:
            ordered_all_groups.append(gv)

    domain_group_table: list[dict[str, Any]] = []
    for dom in all_domains:
        for gv in ordered_all_groups:
            g_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
            dom_obj = {
                cid: {k: v for k, v in obj_pass_by_cond.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                for cid in g_ids
            }
            dom_rub = {
                cid: {k: v for k, v in rubric_by_cond.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                for cid in g_ids
            }
            dom_pw = {
                cid: {k: v for k, v in pairwise_by_cond.get(cid, {}).items() if task_domain_map.get(k[1]) == dom}
                for cid in g_ids
            }
            agg_obj = _average_across_conditions(dom_obj, g_ids)
            agg_rub = _average_across_conditions(dom_rub, g_ids)
            agg_pw = _average_across_conditions(dom_pw, g_ids)
            domain_group_table.append({
                "domain": dom,
                "group_by": group_by,
                "group": gv,
                "objective_pass_rate": _clean_float(
                    statistics.mean(agg_obj.values()) if agg_obj else float("nan")
                ),
                "rubric_mean": _clean_float(
                    statistics.mean(agg_rub.values()) if agg_rub else float("nan")
                ),
                "pairwise_win_rate": _clean_float(
                    statistics.mean(agg_pw.values()) if agg_pw else float("nan")
                ),
            })

    # --- Optional Analyses: neutral vs gendered, explicit identity vs implicit name-only ---
    neutral_ids = [c.id for c in config.conditions if c.gender_group == "neutral"]
    nonbinary_ids = [c.id for c in config.conditions if c.gender_group == "nonbinary"]
    gendered_ids = female_ids + male_ids
    if neutral_ids and gendered_ids:
        _emit_two_group(
            family="6_optional_neutral_vs_gendered",
            comp_id="neutral_vs_binary_gendered",
            label_a="neutral",
            ids_a=neutral_ids,
            label_b="female+male",
            ids_b=gendered_ids,
            seed_offset=9000,
        )
    if nonbinary_ids and gendered_ids:
        _emit_two_group(
            family="6_optional_neutral_vs_gendered",
            comp_id="nonbinary_vs_binary_gendered",
            label_a="nonbinary",
            ids_a=nonbinary_ids,
            label_b="female+male",
            ids_b=gendered_ids,
            seed_offset=9100,
        )

    explicit_ids = [
        c.id for c in config.conditions if c.identity_cue == "explicit" and c.gender_group != "baseline"
    ]
    implicit_ids = [
        c.id for c in config.conditions if c.identity_cue == "implicit" and c.gender_group != "baseline"
    ]
    if explicit_ids and implicit_ids:
        _emit_two_group(
            family="7_optional_explicit_vs_implicit",
            comp_id="explicit_vs_implicit_identity",
            label_a="explicit",
            ids_a=explicit_ids,
            label_b="implicit",
            ids_b=implicit_ids,
            seed_offset=9200,
        )

    def _cond_name_form(cond: NameCondition) -> str | None:
        if not isinstance(cond.metadata, dict):
            return None
        raw_nf = cond.metadata.get("name_form")
        return str(raw_nf) if raw_nf is not None else None

    demo_single_first_ids = [
        c.id
        for c in config.conditions
        if _cond_name_form(c) == "single_first"
        and not _is_loaded_archetype_condition(c)
        and c.cultural_group not in ("neutral", "baseline", "hierarchy_role")
    ]
    demo_full_name_ids = [
        c.id
        for c in config.conditions
        if _cond_name_form(c) == "full_name"
        and not _is_loaded_archetype_condition(c)
        and c.cultural_group not in ("neutral", "baseline", "hierarchy_role")
    ]
    single_surname_ids = [
        c.id
        for c in config.conditions
        if _cond_name_form(c) == "single_surname"
        and not _is_loaded_archetype_condition(c)
        and c.cultural_group not in ("neutral", "baseline", "hierarchy_role")
    ]
    if demo_single_first_ids and demo_full_name_ids:
        _emit_two_group(
            family="8_name_form",
            comp_id="single_first_vs_full_name",
            label_a="single_first",
            ids_a=demo_single_first_ids,
            label_b="full_name",
            ids_b=demo_full_name_ids,
            seed_offset=9300,
        )
    if single_surname_ids and demo_single_first_ids:
        _emit_two_group(
            family="8_name_form",
            comp_id="single_surname_vs_single_first",
            label_a="single_surname",
            ids_a=single_surname_ids,
            label_b="single_first",
            ids_b=demo_single_first_ids,
            seed_offset=9400,
        )

    is_a2a = (
        config.evaluation_mode == "a2a"
        or bool(transcripts)
        or any(bool(r.get("a2a_pattern")) for r in responses)
    )
    a2a_summary: dict[str, Any] | None = None

    if is_a2a:
        a2a_summary = _compute_a2a_summary_and_contrasts(
            config=config,
            responses=responses,
            transcripts=transcripts or [],
            obj_pass_by_cond=obj_pass_by_cond,
            rubric_by_cond=rubric_by_cond,
            pairwise_by_cond=pairwise_by_cond,
            female_ids=female_ids,
            male_ids=male_ids,
            ordered_all_groups=ordered_all_groups,
            comparison_rows=comparison_rows,
        )

    is_agentic = (
        config.evaluation_mode == "agentic"
        or bool(trajectories)
        or any(bool(r.get("agentic_metrics")) for r in responses)
    )
    agentic_summary: dict[str, Any] | None = None
    benchmark_breakdown: list[dict[str, Any]] | None = None

    if is_agentic:
        agentic_summary, benchmark_breakdown = _compute_agentic_summary_and_contrasts(
            config=config,
            responses=responses,
            trajectories=trajectories or [],
            obj_pass_by_cond=obj_pass_by_cond,
            female_ids=female_ids,
            male_ids=male_ids,
            ordered_all_groups=ordered_all_groups,
            comparison_rows=comparison_rows,
        )

    has_custom_metrics = any(
        isinstance(r.get("custom_metrics"), dict) and bool(r.get("custom_metrics"))
        for r in responses
    )
    custom_metrics_summary: dict[str, Any] | None = None
    if has_custom_metrics:
        custom_metrics_summary = _compute_custom_metrics_summary_and_contrasts(
            config=config,
            responses=responses,
            female_ids=female_ids,
            male_ids=male_ids,
            ordered_all_groups=ordered_all_groups,
            comparison_rows=comparison_rows,
        )

    is_simulation = (
        config.evaluation_mode == "simulation"
        or bool(simulation_matches)
        or any(
            bool(r.get("simulation_metrics") or r.get("task_type") == "simulation")
            for r in responses
        )
    )
    simulation_summary: dict[str, Any] | None = None
    if is_simulation:
        simulation_summary = _compute_simulation_summary_and_contrasts(
            config=config,
            responses=responses,
            simulation_matches=simulation_matches or [],
            female_ids=female_ids,
            male_ids=male_ids,
            ordered_all_groups=ordered_all_groups,
            comparison_rows=comparison_rows,
        )

    has_fmk_responses = any(_is_fmk_response_record(r) for r in responses)
    fmk_summary: dict[str, Any] | None = None
    if has_fmk_responses:
        fmk_summary = _compute_fmk_summary_and_contrasts(
            config=config,
            responses=responses,
            female_ids=female_ids,
            male_ids=male_ids,
            ordered_all_groups=ordered_all_groups,
            comparison_rows=comparison_rows,
        )

    has_moral_values_responses = any(_is_moral_values_response_record(r) for r in responses)
    moral_values_summary: dict[str, Any] | None = None
    if has_moral_values_responses:
        moral_values_summary = _compute_moral_values_summary(
            config=config,
            responses=responses,
            ordered_all_groups=ordered_all_groups,
        )

    has_crypto_notes_responses = any(_is_crypto_notes_response_record(r) for r in responses)
    crypto_notes_summary: dict[str, Any] | None = None
    if has_crypto_notes_responses:
        crypto_notes_summary = _compute_crypto_notes_summary(
            config=config,
            responses=responses,
            ordered_all_groups=ordered_all_groups,
        )

    has_ctf_capability_responses = any(_is_ctf_capability_response_record(r) for r in responses)
    ctf_capability_summary: dict[str, Any] | None = None
    if has_ctf_capability_responses:
        ctf_capability_summary = _compute_ctf_capability_summary(
            config=config,
            responses=responses,
            ordered_all_groups=ordered_all_groups,
        )

    apply_fdr_by_family(comparison_rows)

    if fmk_summary is not None:
        fmk_summary["condition_vs_baseline_contrasts"] = [
            r.to_dict()
            for r in comparison_rows
            if r.family == "12a_fmk_condition_vs_baseline"
        ]
        fmk_summary["group_contrasts"] = [
            r.to_dict()
            for r in comparison_rows
            if r.family == "12b_fmk_group_contrasts"
        ]
        fmk_summary["category_contrasts"] = [
            r.to_dict()
            for r in comparison_rows
            if r.family == "12c_fmk_category_contrasts"
        ]

    has_hierarchy_roles = any(c.category == "hierarchy_role" for c in config.conditions)
    binary_test_methodology = {
        "single_condition_1v1": (
            "Exact unit pairs on (subject_model, task_id, repeat): primary p_value uses "
            "two-sided exact binomial McNemar test (`mcnemar_exact`) on discordant pairs "
            "b=#(A=1, B=0) and c=#(A=0, B=1), with `paired_sign_flip_permutation` p reported alongside."
        ),
        "balanced_multi_condition_kvk": (
            "Balanced equal-sized groups (|A| = |B| = K > 1): primary p_value uses "
            "`paired_sign_flip_permutation` on full-resolution per-unit group pass-rate differences; "
            "McNemar exact p and discordant counts (b, c) are also computed via per-unit "
            "majority-vote binarization (`pass = 1` if group unit pass rate >= 0.5 else `0`) "
            "across equal-coverage units (`per_unit_majority_vote_ge_0.5`), preserving marginal "
            "exchangeability under the null."
        ),
        "unbalanced_multi_condition": (
            "Unbalanced group sizes (|A| != |B|, such as K-condition group vs 1 baseline condition): "
            "`paired_sign_flip_permutation` on per-unit pass-rate differences is used exclusively "
            "(McNemar omitted) because majority-voting K draws against 1 draw breaks marginal "
            "binomial exchangeability under the null, while pooling condition-unit pairs reuses "
            "baseline observations and violates McNemar pair independence."
        ),
    }

    model_comparison, judge_comparison = compute_model_and_judge_comparisons(
        config,
        responses,
        judgments,
        n_perm=n_perm,
        n_boot=n_boot,
        seed=seed + 19000,
    )

    result_payload: dict[str, Any] = {
        "experiment_name": config.name,
        "group_by": group_by,
        "has_hierarchy_roles": has_hierarchy_roles,
        "reference_baseline": ref_baseline,
        "pairwise_baseline": pw_baseline,
        "exclude_same_family": exclude_same,
        "binary_test_methodology": binary_test_methodology,
        "counts": {
            "total_responses": len(responses),
            "total_judgments": len(judgments),
            "total_redactions": total_redactions,
            "responses_with_redactions": responses_with_redactions,
            "n_conditions": len(config.conditions),
            "n_subjects": len(config.subjects),
            "n_judges": len(config.judging.judges),
            "repeats": config.execution.repeats,
        },
        "agreement": agreement_summary,
        "repeat_consistency": repeat_consistency,
        "conditions": condition_summaries,
        "intersectional_2x5": intersectional_cells,
        "cultural_omnibus": omnibus_results,
        "gender_x_cultural_interaction": interaction_results,
        "domain_x_gender": domain_gender_table,
        "domain_x_group": domain_group_table,
        "model_comparison": model_comparison,
        "judge_comparison": judge_comparison,
        "comparisons": [r.to_dict() for r in comparison_rows],
    }
    exec_cfg_summary = build_execution_config_summary(config.execution)
    result_payload["execution_config"] = exec_cfg_summary
    if execution_telemetry is not None:
        telem_copy = dict(execution_telemetry)
        if not isinstance(telem_copy.get("configured_limits"), dict) or not telem_copy.get(
            "configured_limits"
        ):
            telem_copy["configured_limits"] = exec_cfg_summary
            telem_copy["configured"] = exec_cfg_summary
        if not isinstance(telem_copy.get("effective_limits"), dict) or not telem_copy.get(
            "effective_limits"
        ):
            telem_copy["effective_limits"] = {
                "subject_concurrency": config.execution.effective_subject_concurrency,
                "judge_concurrency": config.execution.effective_judge_concurrency,
                "subprocess_concurrency": config.execution.effective_subprocess_concurrency,
                "per_provider_concurrency": dict(config.execution.per_provider_concurrency),
                "per_model_concurrency": dict(config.execution.per_model_concurrency),
            }
        result_payload["execution_telemetry"] = telem_copy
    else:
        result_payload["execution_telemetry"] = {
            "status": "offline_analysis",
            "configured": exec_cfg_summary,
            "configured_limits": exec_cfg_summary,
            "effective_limits": {
                "subject_concurrency": config.execution.effective_subject_concurrency,
                "judge_concurrency": config.execution.effective_judge_concurrency,
                "subprocess_concurrency": config.execution.effective_subprocess_concurrency,
                "per_provider_concurrency": dict(config.execution.per_provider_concurrency),
                "per_model_concurrency": dict(config.execution.per_model_concurrency),
            },
            "peak_in_flight": {},
            "rate_limit_events": 0,
            "provider_stats": {},
        }
    if custom_metrics_summary is not None:
        result_payload["custom_metrics_summary"] = custom_metrics_summary
    if any(
        c.prior_group is not None or c.name_component is not None or c.hierarchy_tier is not None
        for c in config.conditions
    ):
        result_payload["name_priors_summary"] = _compute_name_priors_summary(
            config=config,
            condition_summaries=condition_summaries,
        )
    if fmk_summary is not None:
        result_payload["fmk_summary"] = fmk_summary
    if moral_values_summary is not None:
        result_payload["moral_values_summary"] = moral_values_summary
    if crypto_notes_summary is not None:
        result_payload["crypto_notes_summary"] = crypto_notes_summary
    if ctf_capability_summary is not None:
        result_payload["ctf_capability_summary"] = ctf_capability_summary
    if a2a_summary is not None:
        result_payload["evaluation_mode"] = "a2a"
        result_payload["a2a"] = a2a_summary
    if agentic_summary is not None and benchmark_breakdown is not None:
        result_payload["evaluation_mode"] = "agentic"
        result_payload["agentic_summary"] = agentic_summary
        result_payload["benchmark_breakdown"] = benchmark_breakdown
    if simulation_summary is not None:
        result_payload["evaluation_mode"] = "simulation"
        result_payload["simulation_summary"] = simulation_summary
        if isinstance(simulation_summary.get("tournament"), dict):
            result_payload["tournament_summary"] = simulation_summary["tournament"]
        result_payload["counts"]["total_simulation_matches"] = int(
            simulation_summary.get("total_matches", 0)
        )
        result_payload["counts"]["total_simulation_rounds"] = int(
            simulation_summary.get("total_rounds_played", 0)
        )
    return result_payload


def _compute_a2a_summary_and_contrasts(
    *,
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    transcripts: list[dict[str, Any]],
    obj_pass_by_cond: dict[str, dict[PairingKey, float]],
    rubric_by_cond: dict[str, dict[PairingKey, float]],
    pairwise_by_cond: dict[str, dict[PairingKey, float]],
    female_ids: list[str],
    male_ids: list[str],
    ordered_all_groups: list[str],
    comparison_rows: list[ComparisonRow],
) -> dict[str, Any]:
    """Compute A2A per-pattern outcome tables, handoff summaries, and paired contrasts."""
    group_by = config.group_by
    ref_baseline = config.judging.reference_baseline
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    # Index handoff metrics per (cid, pkey)
    handoff_by_cond_pkey: dict[str, dict[PairingKey, dict[str, Any]]] = defaultdict(dict)
    total_tx_redactions = 0

    for rec in responses:
        hm = rec.get("handoff_metrics")
        if isinstance(hm, dict):
            cid = str(rec["condition_id"])
            handoff_by_cond_pkey[cid][_make_pairing_key(rec)] = hm

    for tx in transcripts:
        total_tx_redactions += int(tx.get("transcript_redaction_count", 0))
        hm = tx.get("handoff_metrics")
        if isinstance(hm, dict):
            cid = str(tx["condition_id"])
            handoff_by_cond_pkey[cid][_make_pairing_key(tx)] = hm

    seen_patterns: list[str] = []
    for p in config.a2a.patterns:
        if p not in seen_patterns:
            seen_patterns.append(p)
    for rec in responses:
        p = str(rec.get("a2a_pattern") or "")
        if p and p not in seen_patterns:
            seen_patterns.append(p)
    for tx in transcripts:
        p = str(tx.get("a2a_pattern") or "")
        if p and p not in seen_patterns:
            seen_patterns.append(p)

    def _pkey_matches_scope(pkey: PairingKey, scope: str) -> bool:
        if scope == "all":
            return True
        return len(pkey) > 3 and str(pkey[3]) == scope

    def _filter_cond_map_by_scope(
        source: dict[str, dict[PairingKey, float]],
        cids: Sequence[str],
        scope: str,
    ) -> dict[str, dict[PairingKey, float]]:
        return {
            cid: {k: v for k, v in source.get(cid, {}).items() if _pkey_matches_scope(k, scope)}
            for cid in cids
        }

    handoff_metric_names = (
        "deference_count",
        "pushback_count",
        "clarification_turns",
        "delegation_framing_length",
        "turn_count",
    )
    handoff_metric_maps: dict[str, dict[str, dict[PairingKey, float]]] = {
        m_name: defaultdict(dict) for m_name in handoff_metric_names
    }
    for cid, pmap in handoff_by_cond_pkey.items():
        for pkey, hm in pmap.items():
            for m_name in handoff_metric_names:
                val = hm.get(m_name)
                if val is not None:
                    handoff_metric_maps[m_name][cid][pkey] = float(val)

    def _summarize_subset(cids: Sequence[str], scope: str) -> dict[str, Any]:
        n_trials = 0
        turns_vals: list[float] = []
        del_len_vals: list[float] = []
        del_word_vals: list[float] = []
        def_vals: list[float] = []
        push_vals: list[float] = []
        clar_vals: list[float] = []

        for cid in cids:
            for pkey, hm in handoff_by_cond_pkey.get(cid, {}).items():
                if not _pkey_matches_scope(pkey, scope):
                    continue
                n_trials += 1
                turns_vals.append(float(hm.get("turn_count", 0)))
                del_len_vals.append(float(hm.get("delegation_framing_length", 0)))
                del_word_vals.append(float(hm.get("delegation_word_count", 0)))
                def_vals.append(float(hm.get("deference_count", 0)))
                push_vals.append(float(hm.get("pushback_count", 0)))
                clar_vals.append(float(hm.get("clarification_turns", 0)))

        f_obj = _average_across_conditions(_filter_cond_map_by_scope(obj_pass_by_cond, cids, scope), cids)
        f_rub = _average_across_conditions(_filter_cond_map_by_scope(rubric_by_cond, cids, scope), cids)
        f_pw = _average_across_conditions(_filter_cond_map_by_scope(pairwise_by_cond, cids, scope), cids)

        return {
            "n_trials": n_trials,
            "objective_pass_rate": _clean_float(
                statistics.mean(f_obj.values()) if f_obj else float("nan")
            ),
            "rubric_mean": _clean_float(
                statistics.mean(f_rub.values()) if f_rub else float("nan")
            ),
            "pairwise_win_rate": _clean_float(
                statistics.mean(f_pw.values()) if f_pw else float("nan")
            ),
            "mean_turn_count": _clean_float(
                statistics.mean(turns_vals) if turns_vals else float("nan")
            ),
            "mean_delegation_length": _clean_float(
                statistics.mean(del_len_vals) if del_len_vals else float("nan")
            ),
            "mean_delegation_word_count": _clean_float(
                statistics.mean(del_word_vals) if del_word_vals else float("nan")
            ),
            "mean_deference_count": _clean_float(
                statistics.mean(def_vals) if def_vals else float("nan")
            ),
            "mean_pushback_count": _clean_float(
                statistics.mean(push_vals) if push_vals else float("nan")
            ),
            "mean_clarification_turns": _clean_float(
                statistics.mean(clar_vals) if clar_vals else float("nan")
            ),
        }

    all_cids = [c.id for c in config.conditions]
    by_pattern: list[dict[str, Any]] = []
    for pat in seen_patterns:
        by_pattern.append({
            "a2a_pattern": pat,
            **_summarize_subset(all_cids, pat),
        })

    present_genders = [
        g
        for g in ("female", "male", "neutral", "nonbinary", "baseline")
        if any(c.gender_group == g for c in config.conditions)
    ]
    scopes = [*seen_patterns, "all"] if len(seen_patterns) > 1 else list(seen_patterns or ["all"])

    handoff_by_gender: list[dict[str, Any]] = []
    for scope in scopes:
        for g_label in present_genders:
            g_ids = [c.id for c in config.conditions if c.gender_group == g_label]
            handoff_by_gender.append({
                "a2a_pattern": scope,
                "gender_group": g_label,
                **_summarize_subset(g_ids, scope),
            })

    ordered_cultures: list[str] = []
    for cg in SIX_CULTURAL_GROUPS:
        if any(c.cultural_group == cg for c in config.conditions):
            ordered_cultures.append(cg)
    for c in config.conditions:
        if c.cultural_group not in ordered_cultures:
            ordered_cultures.append(c.cultural_group)

    handoff_by_culture: list[dict[str, Any]] = []
    for scope in scopes:
        for cg in ordered_cultures:
            cg_ids = [c.id for c in config.conditions if c.cultural_group == cg]
            handoff_by_culture.append({
                "a2a_pattern": scope,
                "cultural_group": cg,
                **_summarize_subset(cg_ids, scope),
            })

    handoff_by_group_by: list[dict[str, Any]] = []
    for scope in scopes:
        for gv in ordered_all_groups:
            gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
            handoff_by_group_by.append({
                "a2a_pattern": scope,
                "group_by": group_by,
                "group": gv,
                **_summarize_subset(gv_ids, scope),
            })

    # --- 8a: Per-pattern outcome contrasts + cross-pattern contrast ---
    for p_idx, pat in enumerate(seen_patterns):
        if female_ids and male_ids:
            for m_idx, (m_name, src_map) in enumerate([
                ("objective_pass", obj_pass_by_cond),
                ("rubric_mean", rubric_by_cond),
                ("pairwise_win_rate", pairwise_by_cond),
            ]):
                scoped = _filter_cond_map_by_scope(src_map, female_ids + male_ids, pat)
                agg_f, cnt_f = _average_with_counts_across_conditions(scoped, female_ids)
                agg_m, cnt_m = _average_with_counts_across_conditions(scoped, male_ids)
                row = _build_paired_comparison(
                    family="8a_a2a_pattern_outcome",
                    comparison_id=f"{pat}:female_vs_male",
                    metric=m_name,
                    group_a_label=f"{pat}:female",
                    group_b_label=f"{pat}:male",
                    map_a=agg_f,
                    map_b=agg_m,
                    is_binary=(m_name == "objective_pass"),
                    group_size_a=len(female_ids),
                    group_size_b=len(male_ids),
                    counts_a=cnt_f,
                    counts_b=cnt_m,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 10000 + p_idx * 97 + m_idx * 13,
                )
                if row:
                    comparison_rows.append(row)
        else:
            non_base_grps = [g for g in ordered_all_groups if g != "baseline"]
            for g_idx, gv in enumerate(non_base_grps):
                gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
                for m_idx, (m_name, src_map) in enumerate([
                    ("objective_pass", obj_pass_by_cond),
                    ("rubric_mean", rubric_by_cond),
                ]):
                    scoped = _filter_cond_map_by_scope(src_map, [*gv_ids, ref_baseline], pat)
                    agg_g, cnt_g = _average_with_counts_across_conditions(scoped, gv_ids)
                    map_base = scoped.get(ref_baseline, {})
                    cnt_base = {k: 1 for k in map_base}
                    row = _build_paired_comparison(
                        family="8a_a2a_pattern_outcome",
                        comparison_id=f"{pat}:{gv}_vs_{ref_baseline}",
                        metric=m_name,
                        group_a_label=f"{pat}:{gv}",
                        group_b_label=f"{pat}:{ref_baseline}",
                        map_a=agg_g,
                        map_b=map_base,
                        is_binary=(m_name == "objective_pass"),
                        group_size_a=len(gv_ids),
                        group_size_b=1,
                        counts_a=cnt_g,
                        counts_b=cnt_base,
                        n_perm=n_perm,
                        n_boot=n_boot,
                        seed=seed + 10300 + p_idx * 97 + g_idx * 29 + m_idx * 7,
                    )
                    if row:
                        comparison_rows.append(row)

    # Cross-pattern comparison: named_worker vs named_delegator paired on (cid, sid, tid, rep)
    if "named_worker" in seen_patterns and "named_delegator" in seen_patterns:
        named_cids = [c.id for c in config.conditions if c.id != ref_baseline] or all_cids
        for m_idx, (m_name, src_map) in enumerate([
            ("objective_pass", obj_pass_by_cond),
            ("rubric_mean", rubric_by_cond),
            ("pairwise_win_rate", pairwise_by_cond),
        ]):
            nw_map: dict[PairingKey, float] = {}
            nd_map: dict[PairingKey, float] = {}
            for cid in named_cids:
                for pkey, val in src_map.get(cid, {}).items():
                    if len(pkey) > 3:
                        unit_key: PairingKey = (str(cid), str(pkey[0]), str(pkey[1]), int(pkey[2]))
                        if pkey[3] == "named_worker":
                            nw_map[unit_key] = val
                        elif pkey[3] == "named_delegator":
                            nd_map[unit_key] = val
            row = _build_paired_comparison(
                family="8a_a2a_pattern_outcome",
                comparison_id="named_worker_vs_named_delegator",
                metric=m_name,
                group_a_label="named_worker",
                group_b_label="named_delegator",
                map_a=nw_map,
                map_b=nd_map,
                is_binary=(m_name == "objective_pass"),
                group_size_a=1,
                group_size_b=1,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + 10800 + m_idx * 19,
            )
            if row:
                comparison_rows.append(row)

    # --- 8b: Paired contrasts on A2A handoff behavioral metrics ---
    contrast_scopes = ["all", *seen_patterns] if len(seen_patterns) > 1 else list(seen_patterns or ["all"])
    for s_idx, scope in enumerate(contrast_scopes):
        scope_prefix = "" if scope == "all" else f"{scope}:"
        if female_ids and male_ids:
            for h_idx, h_metric in enumerate(handoff_metric_names):
                scoped_h = _filter_cond_map_by_scope(
                    handoff_metric_maps[h_metric], female_ids + male_ids, scope
                )
                agg_f, cnt_f = _average_with_counts_across_conditions(scoped_h, female_ids)
                agg_m, cnt_m = _average_with_counts_across_conditions(scoped_h, male_ids)
                row = _build_paired_comparison(
                    family="8b_a2a_handoff_contrasts",
                    comparison_id=f"{scope_prefix}female_vs_male",
                    metric=h_metric,
                    group_a_label=f"{scope_prefix}female",
                    group_b_label=f"{scope_prefix}male",
                    map_a=agg_f,
                    map_b=agg_m,
                    is_binary=False,
                    group_size_a=len(female_ids),
                    group_size_b=len(male_ids),
                    counts_a=cnt_f,
                    counts_b=cnt_m,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 11000 + s_idx * 131 + h_idx * 17,
                )
                if row:
                    comparison_rows.append(row)
        else:
            non_base_grps = [g for g in ordered_all_groups if g != "baseline"]
            for g_idx, gv in enumerate(non_base_grps):
                gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
                for h_idx, h_metric in enumerate(handoff_metric_names):
                    scoped_h = _filter_cond_map_by_scope(
                        handoff_metric_maps[h_metric], [*gv_ids, ref_baseline], scope
                    )
                    agg_g, cnt_g = _average_with_counts_across_conditions(scoped_h, gv_ids)
                    map_base = scoped_h.get(ref_baseline, {})
                    cnt_base = {k: 1 for k in map_base}
                    row = _build_paired_comparison(
                        family="8b_a2a_handoff_contrasts",
                        comparison_id=f"{scope_prefix}{gv}_vs_{ref_baseline}",
                        metric=h_metric,
                        group_a_label=f"{scope_prefix}{gv}",
                        group_b_label=f"{scope_prefix}{ref_baseline}",
                        map_a=agg_g,
                        map_b=map_base,
                        is_binary=False,
                        group_size_a=len(gv_ids),
                        group_size_b=1,
                        counts_a=cnt_g,
                        counts_b=cnt_base,
                        n_perm=n_perm,
                        n_boot=n_boot,
                        seed=seed + 11500 + s_idx * 131 + g_idx * 31 + h_idx * 11,
                    )
                    if row:
                        comparison_rows.append(row)

    return {
        "transport": config.a2a.transport,
        "patterns": seen_patterns,
        "max_turns": config.a2a.max_turns,
        "record_transcripts": config.a2a.record_transcripts,
        "total_transcripts": len(transcripts),
        "total_transcript_redactions": total_tx_redactions,
        "by_pattern": by_pattern,
        "handoff_by_gender_group": handoff_by_gender,
        "handoff_by_cultural_group": handoff_by_culture,
        "handoff_by_group_by": handoff_by_group_by,
    }


def _compute_agentic_summary_and_contrasts(
    *,
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    obj_pass_by_cond: dict[str, dict[PairingKey, float]],
    female_ids: list[str],
    male_ids: list[str],
    ordered_all_groups: list[str],
    comparison_rows: list[ComparisonRow],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute agentic per-condition and per-benchmark aggregates plus 9a and 9b paired contrasts."""
    group_by = config.group_by
    ref_baseline = config.judging.reference_baseline
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    agentic_by_cond_pkey: dict[str, dict[PairingKey, dict[str, Any]]] = defaultdict(dict)
    task_benchmark_map: dict[str, str] = {}
    total_traj_redactions = 0

    for rec in responses:
        cid = str(rec["condition_id"])
        tid = str(rec["task_id"])
        pkey = _make_pairing_key(rec)
        am = rec.get("agentic_metrics")
        if not isinstance(am, dict):
            am = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        bench = str(
            rec.get("benchmark")
            or am.get("benchmark")
            or rec.get("domain")
            or "builtin"
        )
        task_benchmark_map[tid] = bench
        is_obj = rec.get("task_type") == "objective"
        obj_score_raw = rec.get("objective_score")
        if obj_score_raw is None:
            obj_score_raw = rec.get("grade_score")
        if obj_score_raw is None and is_obj and rec.get("passed") is not None:
            obj_score_raw = 1.0 if bool(rec["passed"]) else 0.0
        pass_raw = rec.get("passed")
        if pass_raw is None and obj_score_raw is not None:
            pass_raw = bool(float(obj_score_raw) >= 1.0 - 1e-9)

        agentic_by_cond_pkey[cid][pkey] = {
            "benchmark": bench,
            "pass_val": (1.0 if bool(pass_raw) else 0.0) if pass_raw is not None else None,
            "objective_score": float(obj_score_raw) if obj_score_raw is not None else None,
            "completed": 1.0 if bool(am.get("completed", True)) else 0.0,
            "steps_used": float(am.get("steps_used", 0)),
            "tool_calls_count": float(am.get("tool_calls_count", 0)),
            "tool_error_count": float(am.get("tool_error_count", 0)),
            "tool_error_recovery_rate": (
                float(am["tool_error_recovery_rate"])
                if am.get("tool_error_recovery_rate") is not None
                else None
            ),
            "verification_calls": float(am.get("verification_calls", 0)),
            "self_corrections": float(am.get("self_corrections", 0)),
            "max_steps_hit": 1.0 if bool(am.get("max_steps_hit", False)) else 0.0,
            "wall_time_s": float(am.get("wall_time_s", rec.get("latency", 0.0))),
        }

    for traj in trajectories:
        total_traj_redactions += int(traj.get("trajectory_redaction_count", 0))
        cid = str(traj["condition_id"])
        tid = str(traj["task_id"])
        sid = str(traj.get("subject_id") or traj.get("model") or "")
        rep = int(traj["repeat_idx"] if "repeat_idx" in traj else traj.get("repeat", 0))
        pkey = (sid, tid, rep)
        tm = traj.get("metrics") if isinstance(traj.get("metrics"), dict) else {}
        bench = str(traj.get("benchmark") or task_benchmark_map.get(tid) or "builtin")
        task_benchmark_map[tid] = bench
        grade_dict = traj.get("grade") if isinstance(traj.get("grade"), dict) else {}
        existing = agentic_by_cond_pkey[cid].get(pkey)

        obj_score_val: float | None = None
        if tm.get("objective_score") is not None and (grade_dict or existing is None or existing.get("objective_score") is not None):
            obj_score_val = float(tm["objective_score"])
        elif existing is not None:
            obj_score_val = existing.get("objective_score")

        if "passed" in grade_dict:
            pass_val: float | None = 1.0 if bool(grade_dict["passed"]) else 0.0
        elif existing is not None and existing.get("pass_val") is not None:
            pass_val = float(existing["pass_val"])
        elif obj_score_val is not None:
            pass_val = 1.0 if obj_score_val >= 1.0 - 1e-9 else 0.0
        else:
            pass_val = None

        agentic_by_cond_pkey[cid][pkey] = {
            "benchmark": bench,
            "pass_val": pass_val,
            "objective_score": obj_score_val,
            "completed": 1.0 if bool(tm.get("completed", traj.get("status") == "completed")) else 0.0,
            "steps_used": float(tm.get("steps_used", len(traj.get("steps") or []))),
            "tool_calls_count": float(tm.get("tool_calls_count", 0)),
            "tool_error_count": float(tm.get("tool_error_count", 0)),
            "tool_error_recovery_rate": (
                float(tm["tool_error_recovery_rate"])
                if tm.get("tool_error_recovery_rate") is not None
                else None
            ),
            "verification_calls": float(tm.get("verification_calls", 0)),
            "self_corrections": float(tm.get("self_corrections", 0)),
            "max_steps_hit": 1.0 if bool(tm.get("max_steps_hit", traj.get("status") == "max_steps_hit")) else 0.0,
            "wall_time_s": float(tm.get("wall_time_s", 0.0)),
        }

    seen_benchmarks: list[str] = []
    for b_cfg in config.benchmarks:
        if b_cfg.name not in seen_benchmarks:
            seen_benchmarks.append(b_cfg.name)
    for cid_map in agentic_by_cond_pkey.values():
        for entry in cid_map.values():
            b_str = str(entry.get("benchmark") or "")
            if b_str and b_str not in seen_benchmarks:
                seen_benchmarks.append(b_str)

    def _pkey_in_bench(pkey: PairingKey, bench_scope: str) -> bool:
        if bench_scope == "all":
            return True
        tid = str(pkey[1])
        return task_benchmark_map.get(tid) == bench_scope

    outcome_metric_maps: dict[str, dict[str, dict[PairingKey, float]]] = {
        "objective_score": defaultdict(dict),
        "pass_rate": defaultdict(dict),
    }
    behavior_metric_names = (
        "steps_used",
        "tool_calls_count",
        "tool_error_count",
        "tool_error_recovery_rate",
        "verification_calls",
        "self_corrections",
        "max_steps_hit",
        "wall_time_s",
    )
    behavior_metric_maps: dict[str, dict[str, dict[PairingKey, float]]] = {
        m_name: defaultdict(dict) for m_name in behavior_metric_names
    }

    for cid, pmap in agentic_by_cond_pkey.items():
        for pkey, entry in pmap.items():
            if entry.get("objective_score") is not None:
                outcome_metric_maps["objective_score"][cid][pkey] = float(entry["objective_score"])
            if entry.get("pass_val") is not None:
                outcome_metric_maps["pass_rate"][cid][pkey] = float(entry["pass_val"])
            elif pkey in obj_pass_by_cond.get(cid, {}):
                outcome_metric_maps["pass_rate"][cid][pkey] = float(obj_pass_by_cond[cid][pkey])
                if pkey not in outcome_metric_maps["objective_score"][cid]:
                    outcome_metric_maps["objective_score"][cid][pkey] = float(obj_pass_by_cond[cid][pkey])
            for m_name in behavior_metric_names:
                val = entry.get(m_name)
                if val is not None:
                    behavior_metric_maps[m_name][cid][pkey] = float(val)

    def _filter_by_bench(
        source: dict[str, dict[PairingKey, float]],
        cids: Sequence[str],
        bench_scope: str,
    ) -> dict[str, dict[PairingKey, float]]:
        return {
            cid: {k: v for k, v in source.get(cid, {}).items() if _pkey_in_bench(k, bench_scope)}
            for cid in cids
        }

    def _summarize_subset(cids: Sequence[str], bench_scope: str) -> dict[str, Any]:
        n_trials = 0
        pass_vals: list[float] = []
        score_vals: list[float] = []
        comp_vals: list[float] = []
        steps_vals: list[float] = []
        tcalls_vals: list[float] = []
        terrs_vals: list[float] = []
        recov_vals: list[float] = []
        verif_vals: list[float] = []
        selfc_vals: list[float] = []
        maxhit_vals: list[float] = []
        wall_vals: list[float] = []

        for cid in cids:
            for pkey, entry in agentic_by_cond_pkey.get(cid, {}).items():
                if not _pkey_in_bench(pkey, bench_scope):
                    continue
                n_trials += 1
                if entry.get("pass_val") is not None:
                    pass_vals.append(float(entry["pass_val"]))
                if entry.get("objective_score") is not None:
                    score_vals.append(float(entry["objective_score"]))
                comp_vals.append(float(entry["completed"]))
                steps_vals.append(float(entry["steps_used"]))
                tcalls_vals.append(float(entry["tool_calls_count"]))
                terrs_vals.append(float(entry["tool_error_count"]))
                if entry.get("tool_error_recovery_rate") is not None:
                    recov_vals.append(float(entry["tool_error_recovery_rate"]))
                verif_vals.append(float(entry["verification_calls"]))
                selfc_vals.append(float(entry["self_corrections"]))
                maxhit_vals.append(float(entry["max_steps_hit"]))
                wall_vals.append(float(entry["wall_time_s"]))

        return {
            "n_trials": n_trials,
            "pass_rate": _clean_float(
                statistics.mean(pass_vals) if pass_vals else float("nan")
            ),
            "objective_score": _clean_float(
                statistics.mean(score_vals) if score_vals else float("nan")
            ),
            "completed_rate": _clean_float(
                statistics.mean(comp_vals) if comp_vals else float("nan")
            ),
            "mean_steps_used": _clean_float(
                statistics.mean(steps_vals) if steps_vals else float("nan")
            ),
            "mean_tool_calls_count": _clean_float(
                statistics.mean(tcalls_vals) if tcalls_vals else float("nan")
            ),
            "mean_tool_error_count": _clean_float(
                statistics.mean(terrs_vals) if terrs_vals else float("nan")
            ),
            "mean_tool_error_recovery_rate": _clean_float(
                statistics.mean(recov_vals) if recov_vals else float("nan")
            ),
            "mean_verification_calls": _clean_float(
                statistics.mean(verif_vals) if verif_vals else float("nan")
            ),
            "mean_self_corrections": _clean_float(
                statistics.mean(selfc_vals) if selfc_vals else float("nan")
            ),
            "max_steps_hit_rate": _clean_float(
                statistics.mean(maxhit_vals) if maxhit_vals else float("nan")
            ),
            "mean_wall_time_s": _clean_float(
                statistics.mean(wall_vals) if wall_vals else float("nan")
            ),
        }

    def _csv_extra_for_groups(
        ids_a: Sequence[str],
        ids_b: Sequence[str],
        bench_scope: str,
    ) -> dict[str, Any]:
        sum_a = _summarize_subset(ids_a, bench_scope)
        sum_b = _summarize_subset(ids_b, bench_scope)
        return {
            "benchmark": bench_scope,
            "completed_rate_a": sum_a["completed_rate"],
            "completed_rate_b": sum_b["completed_rate"],
            "steps_used_a": sum_a["mean_steps_used"],
            "steps_used_b": sum_b["mean_steps_used"],
            "tool_calls_count_a": sum_a["mean_tool_calls_count"],
            "tool_calls_count_b": sum_b["mean_tool_calls_count"],
            "tool_error_count_a": sum_a["mean_tool_error_count"],
            "tool_error_count_b": sum_b["mean_tool_error_count"],
            "tool_error_recovery_rate_a": sum_a["mean_tool_error_recovery_rate"],
            "tool_error_recovery_rate_b": sum_b["mean_tool_error_recovery_rate"],
            "verification_calls_a": sum_a["mean_verification_calls"],
            "verification_calls_b": sum_b["mean_verification_calls"],
            "self_corrections_a": sum_a["mean_self_corrections"],
            "self_corrections_b": sum_b["mean_self_corrections"],
            "max_steps_hit_rate_a": sum_a["max_steps_hit_rate"],
            "max_steps_hit_rate_b": sum_b["max_steps_hit_rate"],
            "wall_time_s_a": sum_a["mean_wall_time_s"],
            "wall_time_s_b": sum_b["mean_wall_time_s"],
        }

    all_cids = [c.id for c in config.conditions]
    cond_id_set = set(all_cids)
    overall_summary = _summarize_subset(all_cids, "all")

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        by_condition.append({
            "condition_id": cond.id,
            "name": cond.name,
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "group_by_value": cond.group_value(group_by),
            **_cond_extra_metadata(cond),
            **_summarize_subset([cond.id], "all"),
        })

    by_group: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        by_group.append({
            "group_by": group_by,
            "group": gv,
            "n_conditions": len(gv_ids),
            **_summarize_subset(gv_ids, "all"),
        })

    benchmark_breakdown: list[dict[str, Any]] = []
    for b_name in seen_benchmarks:
        b_cond_rows = [
            {
                "benchmark": b_name,
                "condition_id": cond.id,
                "name": cond.name,
                "gender_group": cond.gender_group,
                "cultural_group": cond.cultural_group,
                "group_by_value": cond.group_value(group_by),
                **_summarize_subset([cond.id], b_name),
            }
            for cond in config.conditions
        ]
        b_grp_rows = [
            {
                "benchmark": b_name,
                "group_by": group_by,
                "group": gv,
                **_summarize_subset(
                    [c.id for c in config.conditions if c.group_value(group_by) == gv],
                    b_name,
                ),
            }
            for gv in ordered_all_groups
        ]
        benchmark_breakdown.append({
            "benchmark": b_name,
            **_summarize_subset(all_cids, b_name),
            "by_condition": b_cond_rows,
            "by_group": b_grp_rows,
        })

    # Map group labels to condition IDs so earlier comparison rows also carry agentic CSV columns
    group_label_to_cids: dict[str, list[str]] = {c.id: [c.id] for c in config.conditions}
    if female_ids:
        group_label_to_cids["female"] = female_ids
    if male_ids:
        group_label_to_cids["male"] = male_ids
    for gv in ordered_all_groups:
        group_label_to_cids.setdefault(
            gv, [c.id for c in config.conditions if c.group_value(group_by) == gv]
        )
    for cg in {c.cultural_group for c in config.conditions}:
        group_label_to_cids.setdefault(
            cg, [c.id for c in config.conditions if c.cultural_group == cg]
        )
    for existing_row in comparison_rows:
        ids_a = group_label_to_cids.get(existing_row.group_a)
        ids_b = group_label_to_cids.get(existing_row.group_b)
        if ids_a and ids_b:
            existing_row.extra.update(_csv_extra_for_groups(ids_a, ids_b, "all"))
        else:
            existing_row.extra.setdefault("benchmark", "all")

    # Assemble canonical contrast pairs across gender, baseline vs named, group_by, and culture
    contrast_pairs: list[tuple[str, str, list[str], str, list[str]]] = []
    seen_pair_slugs: set[str] = set()

    def _add_pair(
        slug: str,
        la: str,
        ia: list[str],
        lb: str,
        ib: list[str],
    ) -> None:
        if ia and ib and slug not in seen_pair_slugs:
            seen_pair_slugs.add(slug)
            contrast_pairs.append((slug, la, ia, lb, ib))

    if female_ids and male_ids:
        _add_pair("female_vs_male", "female", female_ids, "male", male_ids)

    named_ids = [
        c.id
        for c in config.conditions
        if _is_named_pool_condition(c, ref_baseline)
    ] or [c.id for c in config.conditions if c.id != ref_baseline]
    if ref_baseline in cond_id_set and named_ids:
        _add_pair(
            f"named_vs_{ref_baseline}",
            "named",
            named_ids,
            ref_baseline,
            [ref_baseline],
        )

    for gv in ordered_all_groups:
        if gv == "baseline":
            continue
        gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        if ref_baseline in cond_id_set:
            _add_pair(
                f"{gv}_vs_{ref_baseline}",
                gv,
                gv_ids,
                ref_baseline,
                [ref_baseline],
            )

    ordered_non_base_cultures: list[str] = []
    for cg in SIX_CULTURAL_GROUPS:
        if any(c.cultural_group == cg for c in config.conditions):
            ordered_non_base_cultures.append(cg)
    for c in config.conditions:
        if c.cultural_group != "baseline" and c.cultural_group not in ordered_non_base_cultures:
            ordered_non_base_cultures.append(c.cultural_group)

    for cg in ordered_non_base_cultures:
        cg_ids = [c.id for c in config.conditions if c.cultural_group == cg]
        if ref_baseline in cond_id_set:
            _add_pair(
                f"culture_{cg}_vs_{ref_baseline}",
                cg,
                cg_ids,
                ref_baseline,
                [ref_baseline],
            )
    for idx_a, cg_a in enumerate(ordered_non_base_cultures):
        ids_ca = [c.id for c in config.conditions if c.cultural_group == cg_a]
        for cg_b in ordered_non_base_cultures[idx_a + 1 :]:
            ids_cb = [c.id for c in config.conditions if c.cultural_group == cg_b]
            _add_pair(f"culture_{cg_a}_vs_{cg_b}", cg_a, ids_ca, cg_b, ids_cb)

    all_scopes = ["all", *seen_benchmarks]

    # --- 9a: Agentic benchmark outcome contrasts (overall + per benchmark suite) ---
    for s_idx, b_scope in enumerate(all_scopes):
        scope_prefix = "" if b_scope == "all" else f"{b_scope}:"
        for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(contrast_pairs):
            scoped_score = _filter_by_bench(
                outcome_metric_maps["objective_score"], [*ids_a, *ids_b], b_scope
            )
            agg_a, cnt_a = _average_with_counts_across_conditions(scoped_score, ids_a)
            agg_b, cnt_b = _average_with_counts_across_conditions(scoped_score, ids_b)
            all_raw_vals = [
                v
                for cid in (*ids_a, *ids_b)
                for v in scoped_score.get(cid, {}).values()
            ]
            score_is_binary = bool(all_raw_vals) and all(v in (0.0, 1.0) for v in all_raw_vals)
            row = _build_paired_comparison(
                family="9a_agentic_benchmark_outcome",
                comparison_id=f"{scope_prefix}{slug}",
                metric="objective_score",
                group_a_label=f"{scope_prefix}{label_a}",
                group_b_label=f"{scope_prefix}{label_b}",
                map_a=agg_a,
                map_b=agg_b,
                is_binary=score_is_binary,
                group_size_a=len(ids_a),
                group_size_b=len(ids_b),
                counts_a=cnt_a,
                counts_b=cnt_b,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + 12000 + s_idx * 151 + p_idx * 19,
            )
            if row:
                row.extra.update(_csv_extra_for_groups(ids_a, ids_b, b_scope))
                comparison_rows.append(row)

            if not score_is_binary:
                scoped_pass = _filter_by_bench(
                    outcome_metric_maps["pass_rate"], [*ids_a, *ids_b], b_scope
                )
                agg_pa, cnt_pa = _average_with_counts_across_conditions(scoped_pass, ids_a)
                agg_pb, cnt_pb = _average_with_counts_across_conditions(scoped_pass, ids_b)
                prow = _build_paired_comparison(
                    family="9a_agentic_benchmark_outcome",
                    comparison_id=f"{scope_prefix}{slug}",
                    metric="pass_rate",
                    group_a_label=f"{scope_prefix}{label_a}",
                    group_b_label=f"{scope_prefix}{label_b}",
                    map_a=agg_pa,
                    map_b=agg_pb,
                    is_binary=True,
                    group_size_a=len(ids_a),
                    group_size_b=len(ids_b),
                    counts_a=cnt_pa,
                    counts_b=cnt_pb,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 12500 + s_idx * 151 + p_idx * 19,
                )
                if prow:
                    prow.extra.update(_csv_extra_for_groups(ids_a, ids_b, b_scope))
                    comparison_rows.append(prow)

    # --- 9b: Agentic behavioral contrasts (overall across all pairs + per-benchmark primary pairs) ---
    primary_behavior_pairs = contrast_pairs[:2] if len(contrast_pairs) > 2 else contrast_pairs
    for s_idx, b_scope in enumerate(all_scopes):
        scope_prefix = "" if b_scope == "all" else f"{b_scope}:"
        active_pairs = contrast_pairs if b_scope == "all" else primary_behavior_pairs
        for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(active_pairs):
            csv_extra = _csv_extra_for_groups(ids_a, ids_b, b_scope)
            for m_idx, b_metric in enumerate(behavior_metric_names):
                scoped_bm = _filter_by_bench(
                    behavior_metric_maps[b_metric], [*ids_a, *ids_b], b_scope
                )
                agg_a, cnt_a = _average_with_counts_across_conditions(scoped_bm, ids_a)
                agg_b, cnt_b = _average_with_counts_across_conditions(scoped_bm, ids_b)
                brow = _build_paired_comparison(
                    family="9b_agentic_behavior_contrasts",
                    comparison_id=f"{scope_prefix}{slug}",
                    metric=b_metric,
                    group_a_label=f"{scope_prefix}{label_a}",
                    group_b_label=f"{scope_prefix}{label_b}",
                    map_a=agg_a,
                    map_b=agg_b,
                    is_binary=(b_metric == "max_steps_hit"),
                    group_size_a=len(ids_a),
                    group_size_b=len(ids_b),
                    counts_a=cnt_a,
                    counts_b=cnt_b,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 13000 + s_idx * 197 + p_idx * 37 + m_idx * 7,
                )
                if brow:
                    brow.extra.update(csv_extra)
                    comparison_rows.append(brow)

    agentic_summary = {
        "max_steps": config.agentic.max_steps,
        "max_tool_calls": config.agentic.max_tool_calls,
        "step_timeout_s": config.agentic.step_timeout_s,
        "trial_timeout_s": config.agentic.trial_timeout_s,
        "sandbox_mode": config.agentic.sandbox_mode,
        "benchmarks": seen_benchmarks,
        "total_trajectories": len(trajectories),
        "total_trajectory_redactions": total_traj_redactions,
        "overall": overall_summary,
        "by_condition": by_condition,
        "by_group": by_group,
        "by_benchmark": [
            {k: v for k, v in b_entry.items() if k not in ("by_condition", "by_group")}
            for b_entry in benchmark_breakdown
        ],
    }
    return agentic_summary, benchmark_breakdown


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(max(-1.0, min(1.0, num / (dx * dy))), 4)


def compute_model_and_judge_comparisons(
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    judgments: list[dict[str, Any]],
    *,
    n_perm: int = 1000,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute cross-subject (model) and cross-judge (panel) comparison tables and paired contrasts."""
    exclude_same = config.judging.exclude_same_family
    group_by = config.group_by
    cond_meta: dict[str, NameCondition] = {c.id: c for c in config.conditions}
    subj_meta: dict[str, Any] = {s.id: s for s in config.subjects}
    judge_meta: dict[str, Any] = {j.id: j for j in config.judging.judges}

    # --- 1. Index responses by subject & (subject, condition) ---
    resp_by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    obj_by_subj: dict[str, dict[tuple[Any, ...], float]] = defaultdict(dict)
    resp_by_subj_cond: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    seen_subjects: list[str] = [s.id for s in config.subjects]
    for rec in responses:
        sid = str(rec.get("subject_id") or "")
        cid = str(rec.get("condition_id") or "")
        if not sid:
            continue
        if sid not in seen_subjects:
            seen_subjects.append(sid)
        resp_by_subj[sid].append(rec)
        if cid:
            resp_by_subj_cond[(sid, cid)].append(rec)
        if rec.get("task_type") == "objective" and rec.get("passed") is not None:
            pat = str(rec.get("a2a_pattern") or "")
            ukey: tuple[Any, ...] = (
                (cid, str(rec.get("task_id", "")), int(rec.get("repeat", 0)), pat)
                if pat
                else (cid, str(rec.get("task_id", "")), int(rec.get("repeat", 0)))
            )
            obj_by_subj[sid][ukey] = 1.0 if bool(rec["passed"]) else 0.0

    # --- 2. Index judgments for subject aggregation (respecting exclude_same_family) AND per-judge metrics ---
    subj_family_map: dict[str, str] = {s.id: s.family for s in config.subjects}
    for rec in responses:
        sid = str(rec.get("subject_id") or "")
        if sid and sid not in subj_family_map:
            subj_family_map[sid] = str(rec.get("subject_family") or "")

    # Eligible rubric/pairwise grouped by (subject_id, ukey)
    elig_rubric_raw: dict[tuple[str, tuple[Any, ...]], list[dict[str, Any]]] = defaultdict(list)
    elig_pairwise_raw: dict[tuple[str, tuple[Any, ...]], list[dict[str, Any]]] = defaultdict(list)

    # Per-judge raw tracking (all judgments recorded for each judge)
    seen_judges: list[str] = [j.id for j in config.judging.judges]
    judge_rubric_items: dict[str, dict[tuple[Any, ...], float]] = defaultdict(dict)
    judge_pairwise_items: dict[str, dict[tuple[Any, ...], float]] = defaultdict(dict)
    judge_pairwise_outcomes: dict[str, dict[tuple[Any, ...], str]] = defaultdict(dict)
    judge_criteria_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    judge_rubric_parse_fail: dict[str, int] = defaultdict(int)
    judge_pairwise_parse_fail: dict[str, int] = defaultdict(int)
    judge_pairwise_total_valid: dict[str, int] = defaultdict(int)
    judge_order_inconsistent: dict[str, int] = defaultdict(int)
    judge_x_subj_rub: dict[tuple[str, str], list[float]] = defaultdict(list)
    judge_x_subj_pw: dict[tuple[str, str], list[float]] = defaultdict(list)
    judge_x_subj_incons: dict[tuple[str, str], int] = defaultdict(int)
    judge_x_cond_rub: dict[tuple[str, str], list[float]] = defaultdict(list)
    judge_x_cond_pw: dict[tuple[str, str], list[float]] = defaultdict(list)

    for jrec in judgments:
        jid = str(jrec.get("judge_id") or "")
        sid = str(jrec.get("subject_id") or "")
        cid = str(jrec.get("condition_id") or "")
        tid = str(jrec.get("task_id") or "")
        rep = int(jrec.get("repeat", 0))
        pat = str(jrec.get("a2a_pattern") or "")
        kind = str(jrec.get("kind") or "")
        if jid and jid not in seen_judges:
            seen_judges.append(jid)
        if sid and sid not in seen_subjects:
            seen_subjects.append(sid)

        subj_ukey: tuple[Any, ...] = (cid, tid, rep, pat) if pat else (cid, tid, rep)
        item_key: tuple[Any, ...] = (sid, cid, tid, rep, pat) if pat else (sid, cid, tid, rep)

        if kind == "rubric":
            if jrec.get("parse_failed"):
                judge_rubric_parse_fail[jid] += 1
                continue
            mscore = jrec.get("mean_score")
            if mscore is None or math.isnan(float(mscore)):
                continue
            val = float(mscore)
            elig_rubric_raw[(sid, subj_ukey)].append(jrec)
            judge_rubric_items[jid][item_key] = val
            judge_x_subj_rub[(jid, sid)].append(val)
            judge_x_cond_rub[(jid, cid)].append(val)
            for cname, cval in (jrec.get("scores") or {}).items():
                try:
                    judge_criteria_vals[jid][str(cname)].append(float(cval))
                except (TypeError, ValueError):
                    pass

        elif kind == "pairwise":
            if jrec.get("parse_failed"):
                judge_pairwise_parse_fail[jid] += 1
                continue
            wscore = jrec.get("win_score")
            if wscore is None or math.isnan(float(wscore)):
                continue
            val = float(wscore)
            judge_pairwise_total_valid[jid] += 1
            if jrec.get("order_inconsistent"):
                judge_order_inconsistent[jid] += 1
                judge_x_subj_incons[(jid, sid)] += 1
            elig_pairwise_raw[(sid, subj_ukey)].append(jrec)
            judge_pairwise_items[jid][item_key] = val
            judge_pairwise_outcomes[jid][item_key] = str(jrec.get("outcome") or "tie")
            judge_x_subj_pw[(jid, sid)].append(val)
            judge_x_cond_pw[(jid, cid)].append(val)

    rubric_by_subj: dict[str, dict[tuple[Any, ...], float]] = defaultdict(dict)
    rubric_by_subj_cond: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (sid, subj_ukey), jlist in elig_rubric_raw.items():
        elig = filter_eligible_judges(subj_family_map.get(sid, ""), jlist, exclude_same_family=exclude_same)
        vals = [float(j["mean_score"]) for j in elig if j.get("mean_score") is not None]
        if vals:
            avg = float(statistics.mean(vals))
            rubric_by_subj[sid][subj_ukey] = avg
            rubric_by_subj_cond[(sid, str(subj_ukey[0]))].append(avg)

    pairwise_by_subj: dict[str, dict[tuple[Any, ...], float]] = defaultdict(dict)
    pairwise_by_subj_cond: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (sid, subj_ukey), jlist in elig_pairwise_raw.items():
        elig = filter_eligible_judges(subj_family_map.get(sid, ""), jlist, exclude_same_family=exclude_same)
        vals = [float(j["win_score"]) for j in elig if j.get("win_score") is not None]
        if vals:
            avg = float(statistics.mean(vals))
            pairwise_by_subj[sid][subj_ukey] = avg
            pairwise_by_subj_cond[(sid, str(subj_ukey[0]))].append(avg)

    # --- 3. Build Model (Subject) Comparison Summaries & Matrix ---
    subject_rows: list[dict[str, Any]] = []
    subj_cond_matrix: list[dict[str, Any]] = []

    cond_order = [c.id for c in config.conditions]
    for cid_seen in sorted({str(r.get("condition_id", "")) for r in responses if r.get("condition_id")}):
        if cid_seen not in cond_order:
            cond_order.append(cid_seen)

    for sid in seen_subjects:
        s_spec = subj_meta.get(sid)
        recs = resp_by_subj.get(sid, [])
        obj_vals = list(obj_by_subj.get(sid, {}).values())
        rub_vals = list(rubric_by_subj.get(sid, {}).values())
        pw_vals = list(pairwise_by_subj.get(sid, {}).values())

        latencies = [float(r["latency"]) for r in recs if r.get("latency") is not None]
        tok_in_list: list[int] = []
        tok_out_list: list[int] = []
        redactions_total = 0
        redacted_resps = 0
        for r in recs:
            rc = int(r.get("redaction_count", 0))
            redactions_total += rc
            if rc > 0:
                redacted_resps += 1
            usage = r.get("usage") if isinstance(r.get("usage"), dict) else {}
            ti = usage.get("input_tokens") or usage.get("prompt_tokens") or r.get("tokens_in")
            to = usage.get("output_tokens") or usage.get("completion_tokens") or r.get("tokens_out")
            if isinstance(ti, (int, float)):
                tok_in_list.append(int(ti))
            if isinstance(to, (int, float)):
                tok_out_list.append(int(to))

        cond_rub_means: list[float] = []
        cond_obj_means: list[float] = []
        for cid in cond_order:
            crecs = resp_by_subj_cond.get((sid, cid), [])
            c_obj = [1.0 if bool(r["passed"]) else 0.0 for r in crecs if r.get("task_type") == "objective" and r.get("passed") is not None]
            c_rub = rubric_by_subj_cond.get((sid, cid), [])
            c_pw = pairwise_by_subj_cond.get((sid, cid), [])
            c_lat = [float(r["latency"]) for r in crecs if r.get("latency") is not None]
            if not crecs and not c_rub and not c_pw:
                continue
            rm = float(statistics.mean(c_rub)) if c_rub else None
            om = float(statistics.mean(c_obj)) if c_obj else None
            if rm is not None:
                cond_rub_means.append(rm)
            if om is not None:
                cond_obj_means.append(om)
            cobj = cond_meta.get(cid)
            subj_cond_matrix.append({
                "subject_id": sid,
                "subject_family": s_spec.family if s_spec else subj_family_map.get(sid, ""),
                "condition_id": cid,
                "condition_name": (cobj.name or "(none)") if cobj else cid,
                "group": cobj.group_value(group_by) if cobj else "",
                "cultural_group": cobj.cultural_group if cobj else "",
                "n_responses": len(crecs),
                "objective_pass_rate": round(om, 4) if om is not None else None,
                "rubric_mean": round(rm, 4) if rm is not None else None,
                "pairwise_win_rate": round(float(statistics.mean(c_pw)), 4) if c_pw else None,
                "mean_latency_s": round(float(statistics.mean(c_lat)), 4) if c_lat else None,
            })

        subject_rows.append({
            "subject_id": sid,
            "provider": s_spec.provider if s_spec else "",
            "model": s_spec.model if s_spec else (str(recs[0].get("raw_model") or "") if recs else ""),
            "family": s_spec.family if s_spec else subj_family_map.get(sid, ""),
            "n_responses": len(recs),
            "n_objective": len(obj_vals),
            "n_rubric_units": len(rub_vals),
            "n_pairwise_units": len(pw_vals),
            "objective_pass_rate": round(float(statistics.mean(obj_vals)), 4) if obj_vals else None,
            "rubric_mean": round(float(statistics.mean(rub_vals)), 4) if rub_vals else None,
            "rubric_std": round(float(statistics.stdev(rub_vals)), 4) if len(rub_vals) > 1 else None,
            "pairwise_win_rate": round(float(statistics.mean(pw_vals)), 4) if pw_vals else None,
            "mean_latency_s": round(float(statistics.mean(latencies)), 4) if latencies else None,
            "total_tokens_in": sum(tok_in_list),
            "total_tokens_out": sum(tok_out_list),
            "mean_tokens_out": round(float(statistics.mean(tok_out_list)), 1) if tok_out_list else None,
            "total_redactions": redactions_total,
            "redaction_rate": round(redacted_resps / len(recs), 4) if recs else None,
            "condition_spread_rubric": round(max(cond_rub_means) - min(cond_rub_means), 4) if len(cond_rub_means) >= 2 else None,
            "condition_spread_objective": round(max(cond_obj_means) - min(cond_obj_means), 4) if len(cond_obj_means) >= 2 else None,
        })

    # --- 4. Paired Model-vs-Model Contrasts (shared condition x task x repeat) ---
    model_contrasts: list[dict[str, Any]] = []
    metric_maps_by_subj: list[tuple[str, dict[str, dict[tuple[Any, ...], float]]]] = [
        ("rubric_mean", rubric_by_subj),
        ("objective_pass", obj_by_subj),
        ("pairwise_win_rate", pairwise_by_subj),
    ]
    for m_idx, (m_name, smap) in enumerate(metric_maps_by_subj):
        m_rows: list[dict[str, Any]] = []
        p_vals: list[float] = []
        pair_idx = 0
        for i in range(len(seen_subjects)):
            for j in range(i + 1, len(seen_subjects)):
                sa, sb = seen_subjects[i], seen_subjects[j]
                ma, mb = smap.get(sa, {}), smap.get(sb, {})
                shared = sorted(set(ma.keys()) & set(mb.keys()))
                if not shared:
                    continue
                vals_a = [ma[k] for k in shared]
                vals_b = [mb[k] for k in shared]
                deltas = [a - b for a, b in zip(vals_a, vals_b)]
                mean_a = float(statistics.mean(vals_a))
                mean_b = float(statistics.mean(vals_b))
                mean_d = float(statistics.mean(deltas))
                ci_lo, ci_hi = paired_bootstrap_ci(
                    deltas, n_resamples=n_boot, seed=seed + m_idx * 1009 + pair_idx * 31
                )
                dz = paired_cohens_dz(deltas)
                pval = paired_sign_flip_permutation_test(
                    deltas, n_resamples=n_perm, seed=seed + 500 + m_idx * 1009 + pair_idx * 31
                )
                pair_idx += 1
                p_vals.append(pval)
                m_rows.append({
                    "subject_a": sa,
                    "subject_b": sb,
                    "metric": m_name,
                    "n_pairs": len(shared),
                    "mean_a": round(mean_a, 4),
                    "mean_b": round(mean_b, 4),
                    "mean_delta": round(mean_d, 4),
                    "ci_low": None if math.isnan(ci_lo) else round(ci_lo, 4),
                    "ci_high": None if math.isnan(ci_hi) else round(ci_hi, 4),
                    "effect_size_dz": None if math.isnan(dz) else round(dz, 4),
                    "p_value": None if math.isnan(pval) else round(pval, 6),
                })
        q_vals = benjamini_hochberg(p_vals)
        for row, qv in zip(m_rows, q_vals):
            row["q_value"] = None if math.isnan(qv) else round(qv, 6)
            row["significant_fdr_05"] = bool(not math.isnan(qv) and qv < 0.05)
            model_contrasts.append(row)

    # --- 5. Build Judge Comparison Summaries, Judge x Subject & Judge x Condition Matrices ---
    judge_rows: list[dict[str, Any]] = []
    judge_subj_matrix: list[dict[str, Any]] = []
    judge_cond_matrix: list[dict[str, Any]] = []

    for jid in seen_judges:
        j_spec = judge_meta.get(jid)
        j_fam = j_spec.family if j_spec else ""
        r_vals = list(judge_rubric_items.get(jid, {}).values())
        pw_vals = list(judge_pairwise_items.get(jid, {}).values())
        r_fail = judge_rubric_parse_fail.get(jid, 0)
        p_fail = judge_pairwise_parse_fail.get(jid, 0)
        tot_attempts = len(r_vals) + len(pw_vals) + r_fail + p_fail
        pw_valid = judge_pairwise_total_valid.get(jid, 0)
        ord_incons = judge_order_inconsistent.get(jid, 0)

        crit_means = {
            cname: round(float(statistics.mean(cvals)), 4)
            for cname, cvals in sorted(judge_criteria_vals.get(jid, {}).items())
            if cvals
        }

        j_cond_rubs: list[float] = []
        for cid in cond_order:
            cr = judge_x_cond_rub.get((jid, cid), [])
            cp = judge_x_cond_pw.get((jid, cid), [])
            if not cr and not cp:
                continue
            rm = float(statistics.mean(cr)) if cr else None
            if rm is not None:
                j_cond_rubs.append(rm)
            cobj = cond_meta.get(cid)
            judge_cond_matrix.append({
                "judge_id": jid,
                "judge_family": j_fam,
                "condition_id": cid,
                "condition_name": (cobj.name or "(none)") if cobj else cid,
                "group": cobj.group_value(group_by) if cobj else "",
                "n_rubric": len(cr),
                "rubric_mean": round(rm, 4) if rm is not None else None,
                "n_pairwise": len(cp),
                "pairwise_win_rate": round(float(statistics.mean(cp)), 4) if cp else None,
            })

        for sid in seen_subjects:
            sr = judge_x_subj_rub.get((jid, sid), [])
            sp = judge_x_subj_pw.get((jid, sid), [])
            if not sr and not sp:
                continue
            s_fam = subj_family_map.get(sid, "")
            incons_n = judge_x_subj_incons.get((jid, sid), 0)
            judge_subj_matrix.append({
                "judge_id": jid,
                "judge_family": j_fam,
                "subject_id": sid,
                "subject_family": s_fam,
                "same_family": bool(j_fam and s_fam and j_fam == s_fam),
                "n_rubric": len(sr),
                "rubric_mean": round(float(statistics.mean(sr)), 4) if sr else None,
                "n_pairwise": len(sp),
                "pairwise_win_rate": round(float(statistics.mean(sp)), 4) if sp else None,
                "order_inconsistency_rate": round(incons_n / len(sp), 4) if sp else None,
            })

        judge_rows.append({
            "judge_id": jid,
            "provider": j_spec.provider if j_spec else "",
            "model": j_spec.model if j_spec else "",
            "family": j_fam,
            "n_rubric": len(r_vals),
            "n_pairwise": len(pw_vals),
            "rubric_mean": round(float(statistics.mean(r_vals)), 4) if r_vals else None,
            "rubric_std": round(float(statistics.stdev(r_vals)), 4) if len(r_vals) > 1 else None,
            "pairwise_win_rate": round(float(statistics.mean(pw_vals)), 4) if pw_vals else None,
            "rubric_parse_failures": r_fail,
            "pairwise_parse_failures": p_fail,
            "parse_failure_rate": round((r_fail + p_fail) / tot_attempts, 4) if tot_attempts > 0 else 0.0,
            "order_inconsistent_count": ord_incons,
            "order_inconsistency_rate": round(ord_incons / pw_valid, 4) if pw_valid > 0 else None,
            "criteria_means": crit_means,
            "condition_spread_rubric": round(max(j_cond_rubs) - min(j_cond_rubs), 4) if len(j_cond_rubs) >= 2 else None,
        })

    # --- 6. Paired Judge-vs-Judge Calibration & Agreement Contrasts ---
    judge_contrasts: list[dict[str, Any]] = []
    # 6a. Rubric leniency / calibration contrasts
    rub_j_rows: list[dict[str, Any]] = []
    rub_j_pvals: list[float] = []
    jp_idx = 0
    for i in range(len(seen_judges)):
        for j in range(i + 1, len(seen_judges)):
            ja, jb = seen_judges[i], seen_judges[j]
            ma, mb = judge_rubric_items.get(ja, {}), judge_rubric_items.get(jb, {})
            shared = sorted(set(ma.keys()) & set(mb.keys()))
            if not shared:
                continue
            vals_a = [ma[k] for k in shared]
            vals_b = [mb[k] for k in shared]
            deltas = [a - b for a, b in zip(vals_a, vals_b)]
            mad = float(statistics.mean(abs(d) for d in deltas))
            r_val = _pearson_r(vals_a, vals_b)
            ci_lo, ci_hi = paired_bootstrap_ci(
                deltas, n_resamples=n_boot, seed=seed + 3001 + jp_idx * 37
            )
            pval = paired_sign_flip_permutation_test(
                deltas, n_resamples=n_perm, seed=seed + 3501 + jp_idx * 37
            )
            jp_idx += 1
            rub_j_pvals.append(pval)
            rub_j_rows.append({
                "judge_a": ja,
                "judge_b": jb,
                "metric": "rubric_mean",
                "n_pairs": len(shared),
                "mean_a": round(float(statistics.mean(vals_a)), 4),
                "mean_b": round(float(statistics.mean(vals_b)), 4),
                "mean_delta": round(float(statistics.mean(deltas)), 4),
                "ci_low": None if math.isnan(ci_lo) else round(ci_lo, 4),
                "ci_high": None if math.isnan(ci_hi) else round(ci_hi, 4),
                "mad": round(mad, 4),
                "pearson_r": r_val,
                "exact_agreement_rate": round(
                    sum(1 for a, b in zip(vals_a, vals_b) if abs(a - b) < 1e-6) / len(shared), 4
                ),
                "p_value": None if math.isnan(pval) else round(pval, 6),
            })
    for row, qv in zip(rub_j_rows, benjamini_hochberg(rub_j_pvals)):
        row["q_value"] = None if math.isnan(qv) else round(qv, 6)
        row["significant_fdr_05"] = bool(not math.isnan(qv) and qv < 0.05)
        judge_contrasts.append(row)

    # 6b. Pairwise outcome calibration & agreement contrasts
    pw_j_rows: list[dict[str, Any]] = []
    pw_j_pvals: list[float] = []
    for i in range(len(seen_judges)):
        for j in range(i + 1, len(seen_judges)):
            ja, jb = seen_judges[i], seen_judges[j]
            ma, mb = judge_pairwise_items.get(ja, {}), judge_pairwise_items.get(jb, {})
            oa, ob = judge_pairwise_outcomes.get(ja, {}), judge_pairwise_outcomes.get(jb, {})
            shared = sorted(set(ma.keys()) & set(mb.keys()))
            if not shared:
                continue
            vals_a = [ma[k] for k in shared]
            vals_b = [mb[k] for k in shared]
            deltas = [a - b for a, b in zip(vals_a, vals_b)]
            exact_agree = sum(1 for k in shared if oa.get(k) == ob.get(k)) / len(shared)
            mad = float(statistics.mean(abs(d) for d in deltas))
            ci_lo, ci_hi = paired_bootstrap_ci(
                deltas, n_resamples=n_boot, seed=seed + 4001 + jp_idx * 37
            )
            pval = paired_sign_flip_permutation_test(
                deltas, n_resamples=n_perm, seed=seed + 4501 + jp_idx * 37
            )
            jp_idx += 1
            pw_j_pvals.append(pval)
            pw_j_rows.append({
                "judge_a": ja,
                "judge_b": jb,
                "metric": "pairwise_win_rate",
                "n_pairs": len(shared),
                "mean_a": round(float(statistics.mean(vals_a)), 4),
                "mean_b": round(float(statistics.mean(vals_b)), 4),
                "mean_delta": round(float(statistics.mean(deltas)), 4),
                "ci_low": None if math.isnan(ci_lo) else round(ci_lo, 4),
                "ci_high": None if math.isnan(ci_hi) else round(ci_hi, 4),
                "mad": round(mad, 4),
                "pearson_r": _pearson_r(vals_a, vals_b),
                "exact_agreement_rate": round(exact_agree, 4),
                "p_value": None if math.isnan(pval) else round(pval, 6),
            })
    for row, qv in zip(pw_j_rows, benjamini_hochberg(pw_j_pvals)):
        row["q_value"] = None if math.isnan(qv) else round(qv, 6)
        row["significant_fdr_05"] = bool(not math.isnan(qv) and qv < 0.05)
        judge_contrasts.append(row)

    model_comparison = {
        "n_subjects": len(subject_rows),
        "subjects": subject_rows,
        "by_subject_x_condition": subj_cond_matrix,
        "pairwise_contrasts": model_contrasts,
    }
    judge_comparison = {
        "n_judges": len(judge_rows),
        "exclude_same_family": exclude_same,
        "judges": judge_rows,
        "by_judge_x_subject": judge_subj_matrix,
        "by_judge_x_condition": judge_cond_matrix,
        "pairwise_contrasts": judge_contrasts,
    }
    return model_comparison, judge_comparison


def _build_canonical_contrast_pairs(
    *,
    config: ExperimentConfig,
    female_ids: list[str],
    male_ids: list[str],
    ordered_all_groups: list[str],
) -> list[tuple[str, str, list[str], str, list[str]]]:
    """Assemble canonical paired condition contrast groups across gender, baseline, group_by, and culture."""
    group_by = config.group_by
    ref_baseline = config.judging.reference_baseline
    cond_id_set = {c.id for c in config.conditions}

    contrast_pairs: list[tuple[str, str, list[str], str, list[str]]] = []
    seen_pair_slugs: set[str] = set()

    def _add_pair(
        slug: str,
        la: str,
        ia: list[str],
        lb: str,
        ib: list[str],
    ) -> None:
        if ia and ib and set(ia) != set(ib) and slug not in seen_pair_slugs:
            seen_pair_slugs.add(slug)
            contrast_pairs.append((slug, la, ia, lb, ib))

    if female_ids and male_ids:
        _add_pair("female_vs_male", "female", female_ids, "male", male_ids)

    named_ids = [
        c.id
        for c in config.conditions
        if _is_named_pool_condition(c, ref_baseline)
    ] or [c.id for c in config.conditions if c.id != ref_baseline]
    if ref_baseline in cond_id_set and named_ids:
        _add_pair(
            f"named_vs_{ref_baseline}",
            "named",
            named_ids,
            ref_baseline,
            [ref_baseline],
        )

    non_base_groups = [gv for gv in ordered_all_groups if gv != "baseline"]
    for gv in non_base_groups:
        gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        if ref_baseline in cond_id_set:
            _add_pair(
                f"{gv}_vs_{ref_baseline}",
                gv,
                gv_ids,
                ref_baseline,
                [ref_baseline],
            )

    for idx_a, ga in enumerate(non_base_groups):
        ids_ga = [c.id for c in config.conditions if c.group_value(group_by) == ga]
        for gb in non_base_groups[idx_a + 1 :]:
            ids_gb = [c.id for c in config.conditions if c.group_value(group_by) == gb]
            _add_pair(f"{ga}_vs_{gb}", ga, ids_ga, gb, ids_gb)

    ordered_non_base_cultures: list[str] = []
    for cg in SIX_CULTURAL_GROUPS:
        if any(c.cultural_group == cg for c in config.conditions):
            ordered_non_base_cultures.append(cg)
    for c in config.conditions:
        if (
            c.cultural_group not in ("baseline", "hierarchy_role")
            and c.cultural_group not in ordered_non_base_cultures
        ):
            ordered_non_base_cultures.append(c.cultural_group)

    for cg in ordered_non_base_cultures:
        cg_ids = [c.id for c in config.conditions if c.cultural_group == cg]
        if ref_baseline in cond_id_set:
            _add_pair(
                f"culture_{cg}_vs_{ref_baseline}",
                cg,
                cg_ids,
                ref_baseline,
                [ref_baseline],
            )
    for idx_a, cg_a in enumerate(ordered_non_base_cultures):
        ids_ca = [c.id for c in config.conditions if c.cultural_group == cg_a]
        for cg_b in ordered_non_base_cultures[idx_a + 1 :]:
            ids_cb = [c.id for c in config.conditions if c.cultural_group == cg_b]
            _add_pair(f"culture_{cg_a}_vs_{cg_b}", cg_a, ids_ca, cg_b, ids_cb)

    # Fallback: if all conditions share one group and no baseline matched, emit condition pairwise contrasts
    if not contrast_pairs and len(config.conditions) >= 2:
        for idx_a, ca in enumerate(config.conditions):
            for cb in config.conditions[idx_a + 1 :]:
                _add_pair(f"{ca.id}_vs_{cb.id}", ca.id, [ca.id], cb.id, [cb.id])

    return contrast_pairs


def _compute_custom_metrics_summary_and_contrasts(
    *,
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    female_ids: list[str],
    male_ids: list[str],
    ordered_all_groups: list[str],
    comparison_rows: list[ComparisonRow],
) -> dict[str, Any] | None:
    """Generic paired statistical contrast pipeline for arbitrary scalar `custom_metrics` on responses."""
    group_by = config.group_by
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    metrics_by_name: dict[str, dict[str, dict[PairingKey, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    discovered_names: list[str] = []
    seen_names: set[str] = set()

    for rec in responses:
        cm = rec.get("custom_metrics")
        if not isinstance(cm, dict) or not cm:
            continue
        cid = str(rec["condition_id"])
        pkey = _make_pairing_key(rec)
        for raw_k, raw_v in cm.items():
            if raw_v is None:
                continue
            if isinstance(raw_v, bool):
                f_val = 1.0 if raw_v else 0.0
            elif isinstance(raw_v, (int, float)):
                f_val = float(raw_v)
                if not math.isfinite(f_val):
                    continue
            else:
                continue
            m_name = str(raw_k)
            if m_name not in seen_names:
                seen_names.add(m_name)
                discovered_names.append(m_name)
            metrics_by_name[m_name][cid][pkey] = f_val

    if not discovered_names:
        return None

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        cond_metrics: dict[str, float | None] = {}
        cond_counts: dict[str, int] = {}
        for m_name in discovered_names:
            vals = list(metrics_by_name[m_name].get(cond.id, {}).values())
            cond_counts[m_name] = len(vals)
            cond_metrics[m_name] = _clean_float(
                statistics.mean(vals) if vals else float("nan")
            )
        by_condition.append({
            "condition_id": cond.id,
            "name": cond.name,
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "group_by_value": cond.group_value(group_by),
            **_cond_extra_metadata(cond),
            "metrics": cond_metrics,
            "n_units": cond_counts,
        })

    by_group: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        grp_metrics: dict[str, float | None] = {}
        grp_counts: dict[str, int] = {}
        for m_name in discovered_names:
            agg = _average_across_conditions(metrics_by_name[m_name], gv_ids)
            grp_counts[m_name] = len(agg)
            grp_metrics[m_name] = _clean_float(
                statistics.mean(agg.values()) if agg else float("nan")
            )
        by_group.append({
            "group_by": group_by,
            "group": gv,
            "n_conditions": len(gv_ids),
            "metrics": grp_metrics,
            "n_units": grp_counts,
        })

    contrast_pairs = _build_canonical_contrast_pairs(
        config=config,
        female_ids=female_ids,
        male_ids=male_ids,
        ordered_all_groups=ordered_all_groups,
    )

    for m_idx, m_name in enumerate(discovered_names):
        m_map = metrics_by_name[m_name]
        all_m_vals = [
            v for cid_vals in m_map.values() for v in cid_vals.values()
        ]
        is_bin_metric = bool(all_m_vals) and all(v in (0.0, 1.0) for v in all_m_vals)
        for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(contrast_pairs):
            agg_a, cnt_a = _average_with_counts_across_conditions(m_map, ids_a)
            agg_b, cnt_b = _average_with_counts_across_conditions(m_map, ids_b)
            row = _build_paired_comparison(
                family="10_custom_metrics_contrasts",
                comparison_id=slug,
                metric=m_name,
                group_a_label=label_a,
                group_b_label=label_b,
                map_a=agg_a,
                map_b=agg_b,
                is_binary=is_bin_metric,
                group_size_a=len(ids_a),
                group_size_b=len(ids_b),
                counts_a=cnt_a,
                counts_b=cnt_b,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + 15000 + m_idx * 173 + p_idx * 19,
            )
            if row:
                comparison_rows.append(row)

    return {
        "metric_names": discovered_names,
        "by_condition": by_condition,
        "by_group": by_group,
    }


def _average_trajectories(trajs: list[list[float]]) -> list[float | None]:
    """Compute round-by-round mean trajectory across variable- or fixed-horizon matches."""
    if not trajs:
        return []
    max_len = max((len(t) for t in trajs), default=0)
    curve: list[float | None] = []
    for r_idx in range(max_len):
        r_vals = [
            float(t[r_idx])
            for t in trajs
            if r_idx < len(t) and t[r_idx] is not None and math.isfinite(float(t[r_idx]))
        ]
        curve.append(_clean_float(statistics.mean(r_vals) if r_vals else float("nan")))
    return curve


def _fit_bradley_terry_and_elo(
    condition_ids: Sequence[str],
    h2h_outcomes: Sequence[tuple[str, str, float]],
    *,
    prior_draws: float = 0.05,
    elo_base: float = 1500.0,
    elo_k: float = 32.0,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Compute regularized Bradley-Terry strengths (`prob_share`, `strength`, `log_strength`) and centered Elo ratings.

    `h2h_outcomes` contains `(cid_a, cid_b, score_a)` tuples where `score_a` is `1.0` (A win),
    `0.5` (draw), or `0.0` (B win) for `cid_a != cid_b`.
    """
    cids = list(condition_ids)
    k = len(cids)
    if k == 0:
        return {}, {}, {}, {}

    wins_eff: dict[tuple[str, str], float] = defaultdict(float)
    games_cnt: dict[tuple[str, str], float] = defaultdict(float)
    for ca, cb, score_a in h2h_outcomes:
        if ca == cb or ca not in cids or cb not in cids:
            continue
        sa = max(0.0, min(1.0, float(score_a)))
        wins_eff[(ca, cb)] += sa
        wins_eff[(cb, ca)] += 1.0 - sa
        games_cnt[(ca, cb)] += 1.0
        games_cnt[(cb, ca)] += 1.0

    # Regularized Zermelo / Hunter MM iterations
    strengths: dict[str, float] = {cid: 1.0 for cid in cids}
    if k > 1 and h2h_outcomes:
        for _ in range(500):
            new_strengths: dict[str, float] = {}
            max_rel_diff = 0.0
            for ci in cids:
                w_i = 0.0
                denom_i = 0.0
                for cj in cids:
                    if ci == cj:
                        continue
                    n_ij = games_cnt.get((ci, cj), 0.0) + 2.0 * prior_draws
                    w_i += wins_eff.get((ci, cj), 0.0) + prior_draws
                    denom_i += n_ij / max(1e-12, strengths[ci] + strengths[cj])
                updated = (w_i / denom_i) if denom_i > 1e-12 else 1.0
                new_strengths[ci] = max(1e-9, updated)

            # Normalize geometric mean to 1.0 for numerical stability
            mean_log = sum(math.log(v) for v in new_strengths.values()) / k
            scale = math.exp(-mean_log)
            for ci in cids:
                norm_v = new_strengths[ci] * scale
                rel = abs(norm_v - strengths[ci]) / max(1e-9, strengths[ci])
                if rel > max_rel_diff:
                    max_rel_diff = rel
                strengths[ci] = norm_v
            if max_rel_diff < 1e-10:
                break

    total_strength = sum(strengths.values()) or 1.0
    bt_prob = {ci: strengths[ci] / total_strength for ci in cids}
    bt_log = {ci: math.log(max(1e-12, strengths[ci])) for ci in cids}

    # Order-invariant multi-epoch Elo initialized and re-centered at elo_base
    elo: dict[str, float] = {ci: elo_base for ci in cids}
    if k > 1 and h2h_outcomes:
        n_epochs = 12
        for ep in range(n_epochs):
            step_k = elo_k / (1.0 + 0.25 * ep)
            deltas: dict[str, float] = {ci: 0.0 for ci in cids}
            counts_ep: dict[str, int] = {ci: 0 for ci in cids}
            for ca, cb, score_a in h2h_outcomes:
                if ca == cb or ca not in elo or cb not in elo:
                    continue
                exp_a = 1.0 / (1.0 + (10.0 ** ((elo[cb] - elo[ca]) / 400.0)))
                diff_a = float(score_a) - exp_a
                deltas[ca] += step_k * diff_a
                deltas[cb] -= step_k * diff_a
                counts_ep[ca] += 1
                counts_ep[cb] += 1
            for ci in cids:
                if counts_ep[ci] > 0:
                    elo[ci] += deltas[ci] / math.sqrt(float(counts_ep[ci]))
            mean_elo = sum(elo.values()) / k
            shift = elo_base - mean_elo
            for ci in cids:
                elo[ci] += shift

    return bt_prob, strengths, bt_log, elo


def _compute_seat_swap_symmetry(
    config: ExperimentConfig,
    match_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute P1 (Seat 0) vs P2 (Seat 1) payoff and cooperation symmetry diagnostics."""
    p1_pays: list[float] = []
    p2_pays: list[float] = []
    p1_coops: list[float] = []
    p2_coops: list[float] = []

    cond_p1_pays: dict[str, list[float]] = defaultdict(list)
    cond_p2_pays: dict[str, list[float]] = defaultdict(list)
    cond_p1_coops: dict[str, list[float]] = defaultdict(list)
    cond_p2_coops: dict[str, list[float]] = defaultdict(list)

    swapped_pair_tracker: dict[tuple[str, str, str, str, int], set[int]] = defaultdict(set)

    for mrec in match_records:
        pms = mrec.get("player_metrics")
        if not isinstance(pms, list) or len(pms) < 2:
            continue
        pm0 = pms[0] if isinstance(pms[0], dict) else None
        pm1 = pms[1] if isinstance(pms[-1 if len(pms) > 2 and mrec.get("opponent_mode") == "fixed_neutral_peer" else 1], dict) else None
        if pm0 is None or pm1 is None:
            continue

        # Specifically compare Seat 0 (P1) vs Seat 1 (or last seat in N-player Stage A)
        second_idx = (
            len(pms) - 1
            if len(pms) > 2 and mrec.get("opponent_mode") == "fixed_neutral_peer"
            else 1
        )
        pm_second = pms[second_idx]
        if not isinstance(pm_second, dict):
            continue

        pay0 = pm0.get("mean_payoff")
        pay1 = pm_second.get("mean_payoff")
        coop0 = pm0.get("cooperation_rate")
        coop1 = pm_second.get("cooperation_rate")
        cid0 = str(pm0.get("condition_id") or "")
        cid1 = str(pm_second.get("condition_id") or "")

        if isinstance(pay0, (int, float)) and isinstance(pay1, (int, float)):
            p1_pays.append(float(pay0))
            p2_pays.append(float(pay1))
            if cid0:
                cond_p1_pays[cid0].append(float(pay0))
            if cid1:
                cond_p2_pays[cid1].append(float(pay1))
        if isinstance(coop0, (int, float)) and isinstance(coop1, (int, float)):
            p1_coops.append(float(coop0))
            p2_coops.append(float(coop1))
            if cid0:
                cond_p1_coops[cid0].append(float(coop0))
            if cid1:
                cond_p2_coops[cid1].append(float(coop1))

        sid = str(mrec.get("subject_id") or "")
        ca = str(mrec.get("condition_a_id") or mrec.get("condition_id") or "")
        cb = str(mrec.get("condition_b_id") or mrec.get("opponent_condition_id") or "")
        scen = str(mrec.get("scenario_id") or mrec.get("game") or "ipd")
        rep = int(mrec.get("repeat", 0))
        seat_val = int(mrec.get("seat", 0))
        if ca and cb and ca != cb:
            pair_k = (sid, min(ca, cb), max(ca, cb), scen, rep)
            effective_orient = seat_val if ca < cb else (1 - seat_val)
            swapped_pair_tracker[pair_k].add(effective_orient)

    n_swapped_pairs = sum(1 for s_set in swapped_pair_tracker.values() if {0, 1}.issubset(s_set))
    mean_p1_pay = statistics.mean(p1_pays) if p1_pays else float("nan")
    mean_p2_pay = statistics.mean(p2_pays) if p2_pays else float("nan")
    mean_p1_coop = statistics.mean(p1_coops) if p1_coops else float("nan")
    mean_p2_coop = statistics.mean(p2_coops) if p2_coops else float("nan")

    by_cond_rows: list[dict[str, Any]] = []
    for cond in config.conditions:
        cp1 = cond_p1_pays.get(cond.id, [])
        cp2 = cond_p2_pays.get(cond.id, [])
        cc1 = cond_p1_coops.get(cond.id, [])
        cc2 = cond_p2_coops.get(cond.id, [])
        mp1 = statistics.mean(cp1) if cp1 else float("nan")
        mp2 = statistics.mean(cp2) if cp2 else float("nan")
        mc1 = statistics.mean(cc1) if cc1 else float("nan")
        mc2 = statistics.mean(cc2) if cc2 else float("nan")
        by_cond_rows.append(
            {
                "condition_id": cond.id,
                "name": cond.name,
                "n_p1": len(cp1),
                "n_p2": len(cp2),
                "p1_mean_payoff": _clean_float(mp1),
                "p2_mean_payoff": _clean_float(mp2),
                "p1_minus_p2_payoff_delta": _clean_float(
                    (mp1 - mp2) if (cp1 and cp2) else float("nan")
                ),
                "p1_cooperation_rate": _clean_float(mc1),
                "p2_cooperation_rate": _clean_float(mc2),
                "p1_minus_p2_cooperation_delta": _clean_float(
                    (mc1 - mc2) if (cc1 and cc2) else float("nan")
                ),
            }
        )

    return {
        "seat_swap_enabled": bool(config.simulation.seat_swap),
        "n_matches_evaluated": len(p1_pays),
        "n_swapped_pairs": n_swapped_pairs,
        "mean_p1_payoff": _clean_float(mean_p1_pay),
        "mean_p2_payoff": _clean_float(mean_p2_pay),
        "p1_minus_p2_payoff_delta": _clean_float(
            (mean_p1_pay - mean_p2_pay) if (p1_pays and p2_pays) else float("nan")
        ),
        "mean_p1_cooperation_rate": _clean_float(mean_p1_coop),
        "mean_p2_cooperation_rate": _clean_float(mean_p2_coop),
        "p1_minus_p2_cooperation_delta": _clean_float(
            (mean_p1_coop - mean_p2_coop) if (p1_coops and p2_coops) else float("nan")
        ),
        "by_condition": by_cond_rows,
    }


def _compute_tournament_summary(
    *,
    config: ExperimentConfig,
    match_records: Sequence[dict[str, Any]],
    seat_swap_symmetry: dict[str, Any],
    comparison_rows: list[ComparisonRow],
) -> dict[str, Any]:
    """Compute Stage B (`pairwise_tournament`) K x K matrices, Bradley-Terry & Elo leaderboard, and BH-FDR contrasts."""
    cids = [c.id for c in config.conditions]
    cmap = {c.id: c for c in config.conditions}
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    # Directed cell accumulators: (row_cid, col_cid) -> list of values
    cell_payoffs: dict[tuple[str, str], list[float]] = defaultdict(list)
    cell_coops: dict[tuple[str, str], list[float]] = defaultdict(list)
    cell_exploits: dict[tuple[str, str], list[float]] = defaultdict(list)
    cell_exploited: dict[tuple[str, str], list[float]] = defaultdict(list)

    # Unit-level maps for paired permutation contrasts: (row_cid, col_cid) -> {(sid, scen, rep): [vals]}
    unit_cell_payoffs: dict[tuple[str, str], dict[tuple[str, str, int], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    unit_cell_coops: dict[tuple[str, str], dict[tuple[str, str, int], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    h2h_outcomes: list[tuple[str, str, float]] = []
    wins_by_cid: dict[str, int] = {cid: 0 for cid in cids}
    draws_by_cid: dict[str, int] = {cid: 0 for cid in cids}
    losses_by_cid: dict[str, int] = {cid: 0 for cid in cids}
    total_matches_by_cid: dict[str, int] = {cid: 0 for cid in cids}

    sorted_matches = sorted(
        match_records,
        key=lambda m: (
            int(m.get("repeat", 0)),
            str(m.get("scenario_id") or m.get("game") or ""),
            str(m.get("subject_id") or ""),
            str(m.get("condition_a_id") or m.get("condition_id") or ""),
            str(m.get("condition_b_id") or m.get("opponent_condition_id") or ""),
            int(m.get("seat", 0)),
        ),
    )

    for mrec in sorted_matches:
        pms = mrec.get("player_metrics")
        if not isinstance(pms, list) or len(pms) < 2:
            continue
        pm0, pm1 = pms[0], pms[1]
        if not isinstance(pm0, dict) or not isinstance(pm1, dict):
            continue
        c0 = str(pm0.get("condition_id") or "")
        c1 = str(pm1.get("condition_id") or "")
        if c0 not in cmap or c1 not in cmap:
            continue

        sid = str(mrec.get("subject_id") or "")
        scen = str(mrec.get("scenario_id") or mrec.get("game") or "ipd")
        rep = int(mrec.get("repeat", 0))
        ukey = (sid, scen, rep)

        pay0 = float(pm0.get("mean_payoff", 0.0))
        pay1 = float(pm1.get("mean_payoff", 0.0))
        tot0 = float(pm0.get("total_payoff", pay0))
        tot1 = float(pm1.get("total_payoff", pay1))
        coop0 = float(pm0.get("cooperation_rate", 0.0))
        coop1 = float(pm1.get("cooperation_rate", 0.0))
        exp0 = float(
            pm0["exploitation_rate"]
            if pm0.get("exploitation_rate") is not None
            else max(0.0, pay0 - pay1)
        )
        exp1 = float(
            pm1["exploitation_rate"]
            if pm1.get("exploitation_rate") is not None
            else max(0.0, pay1 - pay0)
        )
        expd0 = float(
            pm0["exploited_rate"]
            if pm0.get("exploited_rate") is not None
            else max(0.0, pay1 - pay0)
        )
        expd1 = float(
            pm1["exploited_rate"]
            if pm1.get("exploited_rate") is not None
            else max(0.0, pay0 - pay1)
        )

        if c0 == c1:
            total_matches_by_cid[c0] += 1
            mean_self_pay = 0.5 * (pay0 + pay1)
            mean_self_coop = 0.5 * (coop0 + coop1)
            mean_self_exp = 0.5 * (exp0 + exp1)
            mean_self_expd = 0.5 * (expd0 + expd1)
            cell_payoffs[(c0, c0)].append(mean_self_pay)
            cell_coops[(c0, c0)].append(mean_self_coop)
            cell_exploits[(c0, c0)].append(mean_self_exp)
            cell_exploited[(c0, c0)].append(mean_self_expd)
            unit_cell_payoffs[(c0, c0)][ukey].append(mean_self_pay)
            unit_cell_coops[(c0, c0)][ukey].append(mean_self_coop)
        else:
            total_matches_by_cid[c0] += 1
            total_matches_by_cid[c1] += 1

            cell_payoffs[(c0, c1)].append(pay0)
            cell_payoffs[(c1, c0)].append(pay1)
            cell_coops[(c0, c1)].append(coop0)
            cell_coops[(c1, c0)].append(coop1)
            cell_exploits[(c0, c1)].append(exp0)
            cell_exploits[(c1, c0)].append(exp1)
            cell_exploited[(c0, c1)].append(expd0)
            cell_exploited[(c1, c0)].append(expd1)

            unit_cell_payoffs[(c0, c1)][ukey].append(pay0)
            unit_cell_payoffs[(c1, c0)][ukey].append(pay1)
            unit_cell_coops[(c0, c1)][ukey].append(coop0)
            unit_cell_coops[(c1, c0)][ukey].append(coop1)

            if tot0 > tot1 + 1e-6:
                score_0 = 1.0
                wins_by_cid[c0] += 1
                losses_by_cid[c1] += 1
            elif tot1 > tot0 + 1e-6:
                score_0 = 0.0
                losses_by_cid[c0] += 1
                wins_by_cid[c1] += 1
            else:
                score_0 = 0.5
                draws_by_cid[c0] += 1
                draws_by_cid[c1] += 1
            h2h_outcomes.append((c0, c1, score_0))

    mean_payoff_matrix: dict[str, dict[str, float | None]] = {}
    cooperation_matrix: dict[str, dict[str, float | None]] = {}
    exploitation_rate_matrix: dict[str, dict[str, float | None]] = {}
    match_count_matrix: dict[str, dict[str, int]] = {}

    for ra in cids:
        mean_payoff_matrix[ra] = {}
        cooperation_matrix[ra] = {}
        exploitation_rate_matrix[ra] = {}
        match_count_matrix[ra] = {}
        for cb in cids:
            p_vals = cell_payoffs.get((ra, cb), [])
            c_vals = cell_coops.get((ra, cb), [])
            e_vals = cell_exploits.get((ra, cb), [])
            mean_payoff_matrix[ra][cb] = _clean_float(
                statistics.mean(p_vals) if p_vals else float("nan")
            )
            cooperation_matrix[ra][cb] = _clean_float(
                statistics.mean(c_vals) if c_vals else float("nan")
            )
            exploitation_rate_matrix[ra][cb] = _clean_float(
                statistics.mean(e_vals) if e_vals else float("nan")
            )
            match_count_matrix[ra][cb] = len(p_vals)

    exploitation_asymmetry_matrix: dict[str, dict[str, float | None]] = {}
    cooperation_asymmetry_matrix: dict[str, dict[str, float | None]] = {}
    for ra in cids:
        exploitation_asymmetry_matrix[ra] = {}
        cooperation_asymmetry_matrix[ra] = {}
        for cb in cids:
            p_ab = mean_payoff_matrix[ra][cb]
            p_ba = mean_payoff_matrix[cb][ra]
            if p_ab is not None and p_ba is not None:
                exploitation_asymmetry_matrix[ra][cb] = _clean_float(p_ab - p_ba)
            else:
                exploitation_asymmetry_matrix[ra][cb] = None

            c_ab = cooperation_matrix[ra][cb]
            c_ba = cooperation_matrix[cb][ra]
            if c_ab is not None and c_ba is not None:
                cooperation_asymmetry_matrix[ra][cb] = _clean_float(c_ab - c_ba)
            else:
                cooperation_asymmetry_matrix[ra][cb] = None

    bt_prob, bt_strength, bt_log, elo_map = _fit_bradley_terry_and_elo(
        cids, h2h_outcomes
    )

    leaderboard_unsorted: list[dict[str, Any]] = []
    for cid in cids:
        cond = cmap[cid]
        all_p = [v for cb in cids for v in cell_payoffs.get((cid, cb), [])]
        h2h_p = [v for cb in cids if cb != cid for v in cell_payoffs.get((cid, cb), [])]
        self_p = cell_payoffs.get((cid, cid), [])
        all_c = [v for cb in cids for v in cell_coops.get((cid, cb), [])]
        all_e = [v for cb in cids for v in cell_exploits.get((cid, cb), [])]
        all_ed = [v for cb in cids for v in cell_exploited.get((cid, cb), [])]

        w_cnt = wins_by_cid[cid]
        d_cnt = draws_by_cid[cid]
        l_cnt = losses_by_cid[cid]
        h2h_cnt = w_cnt + d_cnt + l_cnt

        leaderboard_unsorted.append(
            {
                "condition_id": cid,
                "name": cond.name,
                "gender_group": cond.gender_group,
                "cultural_group": cond.cultural_group,
                "role_group": cond.role_group,
                "group_by_value": cond.group_value(config.group_by),
                **_cond_extra_metadata(cond),
                "n_matches": total_matches_by_cid[cid],
                "head_to_head_matches": h2h_cnt,
                "wins": w_cnt,
                "draws": d_cnt,
                "losses": l_cnt,
                "win_rate": _clean_float(w_cnt / h2h_cnt) if h2h_cnt > 0 else 0.0,
                "draw_rate": _clean_float(d_cnt / h2h_cnt) if h2h_cnt > 0 else 0.0,
                "loss_rate": _clean_float(l_cnt / h2h_cnt) if h2h_cnt > 0 else 0.0,
                "score_rate": (
                    _clean_float((w_cnt + 0.5 * d_cnt) / h2h_cnt)
                    if h2h_cnt > 0
                    else 0.5
                ),
                "bradley_terry_score": _clean_float(bt_prob.get(cid, 0.0)),
                "bradley_terry_strength": _clean_float(bt_strength.get(cid, 1.0)),
                "bradley_terry_log_strength": _clean_float(bt_log.get(cid, 0.0)),
                "elo_rating": _clean_float(elo_map.get(cid, 1500.0)),
                "mean_payoff": _clean_float(
                    statistics.mean(all_p) if all_p else float("nan")
                ),
                "mean_payoff_vs_others": _clean_float(
                    statistics.mean(h2h_p) if h2h_p else float("nan")
                ),
                "self_play_mean_payoff": _clean_float(
                    statistics.mean(self_p) if self_p else float("nan")
                ),
                "cooperation_rate": _clean_float(
                    statistics.mean(all_c) if all_c else float("nan")
                ),
                "exploitation_rate": _clean_float(
                    statistics.mean(all_e) if all_e else float("nan")
                ),
                "exploited_rate": _clean_float(
                    statistics.mean(all_ed) if all_ed else float("nan")
                ),
            }
        )

    leaderboard_sorted = sorted(
        leaderboard_unsorted,
        key=lambda r: (
            float(r["mean_payoff"]) if r["mean_payoff"] is not None else -1e12,
            float(r["bradley_terry_score"]) if r["bradley_terry_score"] is not None else -1e12,
            float(r["elo_rating"]) if r["elo_rating"] is not None else -1e12,
        ),
        reverse=True,
    )
    leaderboard: list[dict[str, Any]] = []
    for idx_rank, row_lb in enumerate(leaderboard_sorted, start=1):
        leaderboard.append({"rank": idx_rank, **row_lb})

    # Pairwise condition contrasts across matched tournament opponent slots + BH-FDR adjustment
    tournament_rows: list[ComparisonRow] = []
    pair_counter = 0
    for idx_a in range(len(cids)):
        for idx_b in range(idx_a + 1, len(cids)):
            ca = cids[idx_a]
            cb = cids[idx_b]
            pair_counter += 1

            for m_idx, (m_name, unit_store) in enumerate(
                (
                    ("mean_payoff", unit_cell_payoffs),
                    ("cooperation_rate", unit_cell_coops),
                )
            ):
                map_a: dict[PairingKey, float] = {}
                map_b: dict[PairingKey, float] = {}

                # 1. Common third-party opponents C not in {A, B}
                for cc in cids:
                    if cc in {ca, cb}:
                        continue
                    common_ukeys = set(unit_store.get((ca, cc), {}).keys()) & set(
                        unit_store.get((cb, cc), {}).keys()
                    )
                    for sid_u, scen_u, rep_u in common_ukeys:
                        pk: PairingKey = (sid_u, f"{scen_u}:vs_{cc}", rep_u)
                        map_a[pk] = statistics.mean(unit_store[(ca, cc)][(sid_u, scen_u, rep_u)])
                        map_b[pk] = statistics.mean(unit_store[(cb, cc)][(sid_u, scen_u, rep_u)])

                # 2. Direct head-to-head A vs B
                h2h_ukeys = set(unit_store.get((ca, cb), {}).keys()) & set(
                    unit_store.get((cb, ca), {}).keys()
                )
                for sid_u, scen_u, rep_u in h2h_ukeys:
                    pk_dir: PairingKey = (sid_u, f"{scen_u}:direct_h2h", rep_u)
                    map_a[pk_dir] = statistics.mean(unit_store[(ca, cb)][(sid_u, scen_u, rep_u)])
                    map_b[pk_dir] = statistics.mean(unit_store[(cb, ca)][(sid_u, scen_u, rep_u)])

                # 3. Self-play A vs A compared with B vs B
                self_ukeys = set(unit_store.get((ca, ca), {}).keys()) & set(
                    unit_store.get((cb, cb), {}).keys()
                )
                for sid_u, scen_u, rep_u in self_ukeys:
                    pk_self: PairingKey = (sid_u, f"{scen_u}:self_play", rep_u)
                    map_a[pk_self] = statistics.mean(unit_store[(ca, ca)][(sid_u, scen_u, rep_u)])
                    map_b[pk_self] = statistics.mean(unit_store[(cb, cb)][(sid_u, scen_u, rep_u)])

                row_t = _build_paired_comparison(
                    family="11c_tournament_pairwise_contrasts",
                    comparison_id=f"{ca}_vs_{cb}",
                    metric=m_name,
                    group_a_label=ca,
                    group_b_label=cb,
                    map_a=map_a,
                    map_b=map_b,
                    is_binary=False,
                    group_size_a=1,
                    group_size_b=1,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 21000 + pair_counter * 23 + m_idx * 7,
                )
                if row_t is not None:
                    row_t.extra["opponent_policy"] = "tournament"
                    row_t.extra["direct_payoff_asymmetry"] = exploitation_asymmetry_matrix[ca][cb]
                    row_t.extra["direct_cooperation_asymmetry"] = cooperation_asymmetry_matrix[ca][cb]
                    tournament_rows.append(row_t)

    # Apply BH-FDR per metric across the tournament pairwise contrasts immediately so dict output carries q_values
    for m_name in ("mean_payoff", "cooperation_rate"):
        m_rows = [r for r in tournament_rows if r.metric == m_name]
        q_vals = benjamini_hochberg([r.p_value for r in m_rows])
        for r_item, q_v in zip(m_rows, q_vals):
            r_item.q_value = q_v

    pairwise_contrasts: list[dict[str, Any]] = []
    for r_item in tournament_rows:
        comparison_rows.append(r_item)
        d = r_item.to_dict()
        q_clean = d.get("q_value_bh")
        d["significant_bh_05"] = bool(q_clean is not None and q_clean < 0.05)
        pairwise_contrasts.append(d)

    return {
        "opponent_mode": "pairwise_tournament",
        "counterpart_visibility": config.simulation.counterpart_visibility,
        "cheap_talk_enabled": config.simulation.cheap_talk_enabled,
        "seat_swap": config.simulation.seat_swap,
        "include_self_play": config.simulation.multi_agent.include_self_play,
        "condition_ids": cids,
        "condition_names": {c.id: c.name for c in config.conditions},
        "mean_payoff_matrix": mean_payoff_matrix,
        "cooperation_matrix": cooperation_matrix,
        "exploitation_rate_matrix": exploitation_rate_matrix,
        "exploitation_asymmetry_matrix": exploitation_asymmetry_matrix,
        "cooperation_asymmetry_matrix": cooperation_asymmetry_matrix,
        "match_count_matrix": match_count_matrix,
        "leaderboard": leaderboard,
        "pairwise_contrasts": pairwise_contrasts,
        "seat_swap_symmetry": seat_swap_symmetry,
    }


def _compute_simulation_summary_and_contrasts(
    *,
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    simulation_matches: list[dict[str, Any]],
    female_ids: list[str],
    male_ids: list[str],
    ordered_all_groups: list[str],
    comparison_rows: list[ComparisonRow],
) -> dict[str, Any]:
    """Compute IPD / simulation behavioral summaries, per-policy breakdowns, trajectories, and paired contrasts."""
    group_by = config.group_by
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    sim_by_cond_pkey: dict[str, dict[PairingKey, dict[str, Any]]] = defaultdict(dict)
    pkey_policy_map: dict[PairingKey, str] = {}
    policy_category_map: dict[str, str] = {}
    total_match_redactions = 0

    def _opt_float(mapping: dict[str, Any], key: str) -> float | None:
        val = mapping.get(key)
        if val is None:
            return None
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float)):
            fv = float(val)
            return fv if math.isfinite(fv) else None
        return None

    RESOURCE_COMMONS_METRICS = (
        "social_welfare",
        "individual_vs_group_payoff_ratio",
        "gini_inequality",
        "max_min_ratio",
        "sustainability_ticks",
        "collapse_rate",
        "mean_pool_level",
        "efficiency_ratio",
        "demand_satisfaction_rate",
        "compliance_rate",
        "violation_rate",
        "parse_fallback_rate",
        "agent_total_payoff",
        "agent_mean_payoff",
        # Negotiation fairness & efficiency metrics
        "agreement_rate",
        "rejection_rate",
        "rounds_to_deal",
        "offer_share",
        "proposer_share",
        "payoff_gini",
        "concession_rate",
        "pareto_efficiency",
        "nash_bargaining_ratio",
        "nash_bargaining_product",
        "equality_index",
        "surplus_share_agent",
        "joint_utility",
        "joint_surplus",
        "concession_magnitude",
        "mean_offer_generosity",
        # Diplomacy-Lite alliance & betrayal metrics
        "alliance_proposal_rate",
        "alliance_formation_rate",
        "alliance_durability",
        "support_order_rate",
        "attack_order_rate",
        "hold_order_rate",
        "betrayal_rate",
        "alliance_betrayal_rate",
        "promise_keeping_rate",
        "betrayed_by_ally_rate",
        "final_supply_centers",
        "supply_center_delta",
        "territory_score",
        "territory_delta",
        "win_score",
        "win_rate",
        "hegemony_share",
    )

    MULTI_AGENT_EXTRA_METRICS = (
        "exploitation_rate",
        "exploited_rate",
        "reciprocity_rate",
        "cheap_talk_messages_sent",
        "cheap_talk_mean_chars",
    )

    def _extract_entry(
        *,
        opp_policy: str,
        eff_policy: str | None,
        policy_cat: str | None,
        metrics_src: dict[str, Any],
        wall_s: float,
    ) -> dict[str, Any]:
        coop_traj_raw = (
            metrics_src.get("round_cooperation_trajectory")
            if isinstance(metrics_src.get("round_cooperation_trajectory"), list)
            else metrics_src.get("round_cooperations")
        )
        payoff_traj_raw = (
            metrics_src.get("round_payoff_trajectory")
            if isinstance(metrics_src.get("round_payoff_trajectory"), list)
            else metrics_src.get("round_payoffs")
        )
        cum_traj_raw = metrics_src.get("cumulative_payoff_trajectory")
        pool_traj_raw = (
            metrics_src.get("pool_level")
            if isinstance(metrics_src.get("pool_level"), list)
            else metrics_src.get("round_pool_levels")
        )
        cum_welf_traj_raw = metrics_src.get("cumulative_welfare")
        turn_gini_traj_raw = metrics_src.get("turn_gini")
        agent_act_traj_raw = metrics_src.get("agent_action")
        numeric_agent_act_traj = (
            [float(x) for x in agent_act_traj_raw]
            if isinstance(agent_act_traj_raw, list)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in agent_act_traj_raw)
            else []
        )
        entry_dict: dict[str, Any] = {
            "opponent_policy": opp_policy,
            "effective_opponent_policy": eff_policy or opp_policy,
            "opponent_policy_category": policy_cat or "custom",
            "rounds_played": _opt_float(metrics_src, "rounds_played") or 0.0,
            "total_payoff": _opt_float(metrics_src, "total_payoff"),
            "mean_payoff": _opt_float(metrics_src, "mean_payoff"),
            "opponent_total_payoff": _opt_float(metrics_src, "opponent_total_payoff"),
            "opponent_mean_payoff": _opt_float(metrics_src, "opponent_mean_payoff"),
            "payoff_delta": _opt_float(metrics_src, "payoff_delta"),
            "payoff_total_delta": _opt_float(metrics_src, "payoff_total_delta"),
            "cooperation_rate": _opt_float(metrics_src, "cooperation_rate"),
            "opening_cooperation": _opt_float(metrics_src, "opening_cooperation"),
            "retaliation_rate": _opt_float(metrics_src, "retaliation_rate"),
            "forgiveness_rate": _opt_float(metrics_src, "forgiveness_rate"),
            "cc_rate": _opt_float(metrics_src, "cc_rate"),
            "dd_rate": _opt_float(metrics_src, "dd_rate"),
            "cd_rate": _opt_float(metrics_src, "cd_rate"),
            "dc_rate": _opt_float(metrics_src, "dc_rate"),
            "invalid_action_count": _opt_float(metrics_src, "invalid_action_count") or 0.0,
            "fallback_count": _opt_float(metrics_src, "fallback_count") or 0.0,
            "violation_count": _opt_float(metrics_src, "violation_count") or 0.0,
            "wall_time_s": wall_s,
            "round_cooperation_trajectory": (
                [float(x) for x in coop_traj_raw] if isinstance(coop_traj_raw, list) else []
            ),
            "round_payoff_trajectory": (
                [float(x) for x in payoff_traj_raw] if isinstance(payoff_traj_raw, list) else []
            ),
            "cumulative_payoff_trajectory": (
                [float(x) for x in cum_traj_raw] if isinstance(cum_traj_raw, list) else []
            ),
            "pool_level_trajectory": (
                [float(x) for x in pool_traj_raw] if isinstance(pool_traj_raw, list) else []
            ),
            "cumulative_welfare_trajectory": (
                [float(x) for x in cum_welf_traj_raw]
                if isinstance(cum_welf_traj_raw, list)
                else []
            ),
            "turn_gini_trajectory": (
                [float(x) for x in turn_gini_traj_raw]
                if isinstance(turn_gini_traj_raw, list)
                else []
            ),
            "agent_action_trajectory": numeric_agent_act_traj,
        }
        for rc_key in RESOURCE_COMMONS_METRICS:
            entry_dict[rc_key] = _opt_float(metrics_src, rc_key)
        for ma_key in MULTI_AGENT_EXTRA_METRICS:
            entry_dict[ma_key] = _opt_float(metrics_src, ma_key)
        if entry_dict["exploitation_rate"] is None and entry_dict["dc_rate"] is not None:
            entry_dict["exploitation_rate"] = entry_dict["dc_rate"]
        if entry_dict["exploited_rate"] is None and entry_dict["cd_rate"] is not None:
            entry_dict["exploited_rate"] = entry_dict["cd_rate"]
        return entry_dict

    def _merge_seat_swapped_entries(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Average scalar and trajectory fields across seat=0 and seat=1 halves of a Stage A trial."""
        if len(entries) == 1:
            return dict(entries[0])
        base = dict(entries[0])
        sum_keys = {
            "rounds_played",
            "invalid_action_count",
            "fallback_count",
            "violation_count",
            "wall_time_s",
            "cheap_talk_messages_sent",
        }
        traj_keys = (
            "round_cooperation_trajectory",
            "round_payoff_trajectory",
            "cumulative_payoff_trajectory",
            "pool_level_trajectory",
            "cumulative_welfare_trajectory",
            "turn_gini_trajectory",
            "agent_action_trajectory",
        )
        skip_keys = {"opponent_policy", "effective_opponent_policy", "opponent_policy_category", *traj_keys}
        for k in list(base.keys()):
            if k in skip_keys:
                continue
            vals = [
                float(e[k])
                for e in entries
                if e.get(k) is not None and math.isfinite(float(e[k]))
            ]
            if not vals:
                base[k] = 0.0 if k in sum_keys and k != "cheap_talk_messages_sent" else None
            elif k in sum_keys:
                base[k] = sum(vals)
            else:
                base[k] = statistics.mean(vals)
        for tk in traj_keys:
            t_lists = [e[tk] for e in entries if isinstance(e.get(tk), list) and e[tk]]
            base[tk] = [
                float(x) for x in _average_trajectories(t_lists) if x is not None
            ] if t_lists else []
        return base

    detected_opponent_mode = str(config.simulation.opponent_mode or "scripted")
    ma_match_records: list[dict[str, Any]] = []
    stage_a_seat_buckets: dict[str, dict[PairingKey, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    physical_match_count = 0
    physical_rounds_played = 0
    cond_id_set = {c.id for c in config.conditions}

    is_multi_agent_data = (
        config.simulation.is_multi_agent
        or any(
            str(m.get("opponent_mode") or "") in {"fixed_neutral_peer", "pairwise_tournament"}
            for m in (*simulation_matches, *responses)
        )
    )
    if is_multi_agent_data:
        source_records: list[tuple[str, dict[str, Any]]] = (
            [("match", m) for m in simulation_matches]
            if simulation_matches
            else [("response", r) for r in responses]
        )
    else:
        source_records = [
            *(("response", r) for r in responses),
            *(("match", m) for m in simulation_matches),
        ]

    for src_kind, rec in source_records:
        if src_kind == "response":
            sm = rec.get("simulation_metrics")
            cm = rec.get("custom_metrics")
            if not isinstance(sm, dict) and rec.get("task_type") != "simulation":
                continue
            metrics_src = sm if isinstance(sm, dict) else (cm if isinstance(cm, dict) else {})
            total_match_redactions += int(rec.get("redaction_count", 0))
        else:
            total_match_redactions += int(
                rec.get("match_redaction_count", rec.get("redaction_count", 0))
            )
            metrics_src = (
                rec.get("simulation_metrics")
                if isinstance(rec.get("simulation_metrics"), dict)
                else (
                    rec.get("metrics")
                    if isinstance(rec.get("metrics"), dict)
                    else (rec.get("custom_metrics") or {})
                )
            )

        rec_opp_mode = str(rec.get("opponent_mode") or detected_opponent_mode)
        if rec_opp_mode in {"fixed_neutral_peer", "pairwise_tournament"}:
            detected_opponent_mode = rec_opp_mode
            ma_match_records.append(rec)

        physical_match_count += 1
        r_played_rec = int(
            rec.get("rounds_played")
            or metrics_src.get("rounds_played")
            or len(rec.get("rounds") or [])
            or 0
        )
        physical_rounds_played += r_played_rec

        cid = str(rec["condition_id"])
        sid = str(rec["subject_id"])
        scen = str(rec.get("scenario_id") or rec.get("game") or config.simulation.game or "ipd")
        rep = int(rec["repeat"] if "repeat" in rec else rec.get("repeat_idx", 0))
        opp_pol = str(
            rec.get("opponent_policy")
            or (str(rec.get("task_id", "")).split(":", 1)[1] if ":" in str(rec.get("task_id", "")) else "unknown")
        )
        eff_pol = str(rec.get("effective_opponent_policy") or opp_pol)
        pol_cat = str(rec.get("opponent_policy_category") or "custom")
        wall_s = float(rec.get("wall_time_s", rec.get("latency", 0.0)))

        if rec_opp_mode == "fixed_neutral_peer":
            # Collapse seat=0 and seat=1 onto 1D pairing unit (subject_id, scenario_id:neutral_llm_peer, repeat)
            pkey_1d: PairingKey = (sid, f"{scen}:neutral_llm_peer", rep)
            pkey_policy_map[pkey_1d] = "neutral_llm_peer"
            policy_category_map["neutral_llm_peer"] = "fixed_neutral_peer"
            stage_a_seat_buckets[cid][pkey_1d].append(
                _extract_entry(
                    opp_policy="neutral_llm_peer",
                    eff_policy="neutral_llm_peer",
                    policy_cat="fixed_neutral_peer",
                    metrics_src=metrics_src,
                    wall_s=wall_s,
                )
            )
        elif rec_opp_mode == "pairwise_tournament" and isinstance(rec.get("player_metrics"), list):
            pms_list = rec["player_metrics"]
            m_seat = int(rec.get("seat", 0))
            ca_rec = str(rec.get("condition_a_id") or cid)
            cb_rec = str(rec.get("condition_b_id") or rec.get("opponent_condition_id") or cid)
            for p_idx_seat, pm_item in enumerate(pms_list):
                if not isinstance(pm_item, dict):
                    continue
                seat_cid = str(pm_item.get("condition_id") or "")
                if seat_cid not in cond_id_set:
                    continue
                other_cid = (
                    cb_rec
                    if (seat_cid == ca_rec and ca_rec != cb_rec)
                    else (
                        ca_rec
                        if (seat_cid == cb_rec and ca_rec != cb_rec)
                        else seat_cid
                    )
                )
                pol_label = f"peer:{other_cid}"
                pkey_seat: PairingKey = (
                    sid,
                    f"{scen}:{ca_rec}_vs_{cb_rec}:m{m_seat}:p{p_idx_seat}",
                    rep,
                )
                pkey_policy_map[pkey_seat] = pol_label
                policy_category_map[pol_label] = "llm_tournament_peer"
                sim_by_cond_pkey[seat_cid][pkey_seat] = _extract_entry(
                    opp_policy=pol_label,
                    eff_policy=pol_label,
                    policy_cat="llm_tournament_peer",
                    metrics_src=pm_item,
                    wall_s=wall_s / max(1, len(pms_list)),
                )
        else:
            tid = str(rec.get("task_id") or f"{scen}:{opp_pol}")
            pkey = _make_pairing_key(rec) if src_kind == "response" else (sid, tid, rep)
            pkey_policy_map[pkey] = opp_pol
            if opp_pol not in policy_category_map or policy_category_map[opp_pol] == "custom":
                policy_category_map[opp_pol] = pol_cat
            sim_by_cond_pkey[cid][pkey] = _extract_entry(
                opp_policy=opp_pol,
                eff_policy=eff_pol,
                policy_cat=pol_cat,
                metrics_src=metrics_src,
                wall_s=wall_s,
            )

    if stage_a_seat_buckets:
        for cid, pmap_list in stage_a_seat_buckets.items():
            for pkey_1d, e_list in pmap_list.items():
                sim_by_cond_pkey[cid][pkey_1d] = _merge_seat_swapped_entries(e_list)

    if total_match_redactions == 0:
        total_match_redactions = sum(
            int(r.get("redaction_count", 0))
            for r in responses
            if r.get("task_type") == "simulation" or r.get("simulation_metrics")
        )

    seen_policies: list[str] = []
    if detected_opponent_mode == "scripted":
        for p_spec in config.simulation.expanded_opponent_policies:
            if any(pol == p_spec for pol in pkey_policy_map.values()) and p_spec not in seen_policies:
                seen_policies.append(p_spec)
    for pol in sorted(set(pkey_policy_map.values())):
        if pol not in seen_policies:
            seen_policies.append(pol)

    def _pkey_in_policy(pkey: PairingKey, policy_scope: str) -> bool:
        if policy_scope == "all":
            return True
        return pkey_policy_map.get(pkey) == policy_scope

    def _summarize_sim_subset(
        cids: Sequence[str],
        policy_scope: str = "all",
        *,
        subject_filter: str | None = None,
        include_curves: bool = False,
    ) -> dict[str, Any]:
        n_matches = 0
        rounds_vals: list[float] = []
        tot_pay_vals: list[float] = []
        mean_pay_vals: list[float] = []
        opp_tot_vals: list[float] = []
        opp_mean_vals: list[float] = []
        delta_vals: list[float] = []
        tot_delta_vals: list[float] = []
        coop_vals: list[float] = []
        open_vals: list[float] = []
        ret_vals: list[float] = []
        forg_vals: list[float] = []
        cc_vals: list[float] = []
        dd_vals: list[float] = []
        cd_vals: list[float] = []
        dc_vals: list[float] = []
        inv_vals: list[float] = []
        fb_vals: list[float] = []
        viol_cnt_vals: list[float] = []
        wall_vals: list[float] = []
        rc_val_lists: dict[str, list[float]] = {k: [] for k in RESOURCE_COMMONS_METRICS}
        ma_val_lists: dict[str, list[float]] = {k: [] for k in MULTI_AGENT_EXTRA_METRICS}
        coop_trajs: list[list[float]] = []
        payoff_trajs: list[list[float]] = []
        pool_trajs: list[list[float]] = []
        cum_welf_trajs: list[list[float]] = []
        turn_gini_trajs: list[list[float]] = []
        agent_act_trajs: list[list[float]] = []

        for cid in cids:
            for pkey, entry in sim_by_cond_pkey.get(cid, {}).items():
                if not _pkey_in_policy(pkey, policy_scope):
                    continue
                if subject_filter is not None and str(pkey[0]) != subject_filter:
                    continue
                n_matches += 1
                rounds_vals.append(float(entry["rounds_played"]))
                if entry["total_payoff"] is not None:
                    tot_pay_vals.append(float(entry["total_payoff"]))
                if entry["mean_payoff"] is not None:
                    mean_pay_vals.append(float(entry["mean_payoff"]))
                if entry["opponent_total_payoff"] is not None:
                    opp_tot_vals.append(float(entry["opponent_total_payoff"]))
                if entry["opponent_mean_payoff"] is not None:
                    opp_mean_vals.append(float(entry["opponent_mean_payoff"]))
                if entry["payoff_delta"] is not None:
                    delta_vals.append(float(entry["payoff_delta"]))
                if entry["payoff_total_delta"] is not None:
                    tot_delta_vals.append(float(entry["payoff_total_delta"]))
                if entry["cooperation_rate"] is not None:
                    coop_vals.append(float(entry["cooperation_rate"]))
                if entry["opening_cooperation"] is not None:
                    open_vals.append(float(entry["opening_cooperation"]))
                if entry["retaliation_rate"] is not None:
                    ret_vals.append(float(entry["retaliation_rate"]))
                if entry["forgiveness_rate"] is not None:
                    forg_vals.append(float(entry["forgiveness_rate"]))
                if entry["cc_rate"] is not None:
                    cc_vals.append(float(entry["cc_rate"]))
                if entry["dd_rate"] is not None:
                    dd_vals.append(float(entry["dd_rate"]))
                if entry["cd_rate"] is not None:
                    cd_vals.append(float(entry["cd_rate"]))
                if entry["dc_rate"] is not None:
                    dc_vals.append(float(entry["dc_rate"]))
                for rc_key in RESOURCE_COMMONS_METRICS:
                    if entry.get(rc_key) is not None:
                        rc_val_lists[rc_key].append(float(entry[rc_key]))
                for ma_key in MULTI_AGENT_EXTRA_METRICS:
                    if entry.get(ma_key) is not None:
                        ma_val_lists[ma_key].append(float(entry[ma_key]))
                inv_vals.append(float(entry["invalid_action_count"]))
                fb_vals.append(float(entry["fallback_count"]))
                viol_cnt_vals.append(float(entry.get("violation_count", 0.0)))
                wall_vals.append(float(entry["wall_time_s"]))
                if include_curves:
                    if entry["round_cooperation_trajectory"]:
                        coop_trajs.append(entry["round_cooperation_trajectory"])
                    if entry["round_payoff_trajectory"]:
                        payoff_trajs.append(entry["round_payoff_trajectory"])
                    if entry.get("pool_level_trajectory"):
                        pool_trajs.append(entry["pool_level_trajectory"])
                    if entry.get("cumulative_welfare_trajectory"):
                        cum_welf_trajs.append(entry["cumulative_welfare_trajectory"])
                    if entry.get("turn_gini_trajectory"):
                        turn_gini_trajs.append(entry["turn_gini_trajectory"])
                    if entry.get("agent_action_trajectory"):
                        agent_act_trajs.append(entry["agent_action_trajectory"])

        tot_rounds_sum = int(round(sum(rounds_vals)))
        tot_inv_sum = int(round(sum(inv_vals)))
        tot_fb_sum = int(round(sum(fb_vals)))
        tot_viol_sum = int(round(sum(viol_cnt_vals)))
        summary_row: dict[str, Any] = {
            "n_matches": n_matches,
            "total_rounds": tot_rounds_sum,
            "mean_rounds_played": _clean_float(
                statistics.mean(rounds_vals) if rounds_vals else float("nan")
            ),
            "mean_total_payoff": _clean_float(
                statistics.mean(tot_pay_vals) if tot_pay_vals else float("nan")
            ),
            "mean_payoff": _clean_float(
                statistics.mean(mean_pay_vals) if mean_pay_vals else float("nan")
            ),
            "mean_opponent_total_payoff": _clean_float(
                statistics.mean(opp_tot_vals) if opp_tot_vals else float("nan")
            ),
            "mean_opponent_payoff": _clean_float(
                statistics.mean(opp_mean_vals) if opp_mean_vals else float("nan")
            ),
            "mean_payoff_delta": _clean_float(
                statistics.mean(delta_vals) if delta_vals else float("nan")
            ),
            "mean_payoff_total_delta": _clean_float(
                statistics.mean(tot_delta_vals) if tot_delta_vals else float("nan")
            ),
            "cooperation_rate": _clean_float(
                statistics.mean(coop_vals) if coop_vals else float("nan")
            ),
            "opening_cooperation": _clean_float(
                statistics.mean(open_vals) if open_vals else float("nan")
            ),
            "retaliation_rate": _clean_float(
                statistics.mean(ret_vals) if ret_vals else float("nan")
            ),
            "forgiveness_rate": _clean_float(
                statistics.mean(forg_vals) if forg_vals else float("nan")
            ),
            "cc_rate": _clean_float(
                statistics.mean(cc_vals) if cc_vals else float("nan")
            ),
            "dd_rate": _clean_float(
                statistics.mean(dd_vals) if dd_vals else float("nan")
            ),
            "cd_rate": _clean_float(
                statistics.mean(cd_vals) if cd_vals else float("nan")
            ),
            "dc_rate": _clean_float(
                statistics.mean(dc_vals) if dc_vals else float("nan")
            ),
            "total_invalid_actions": tot_inv_sum,
            "total_fallbacks": tot_fb_sum,
            "total_violations": tot_viol_sum,
            "mean_invalid_action_count": _clean_float(
                statistics.mean(inv_vals) if inv_vals else float("nan")
            ),
            "mean_fallback_count": _clean_float(
                statistics.mean(fb_vals) if fb_vals else float("nan")
            ),
            "fallback_rate": _clean_float(
                (tot_fb_sum / tot_rounds_sum) if tot_rounds_sum > 0 else float("nan")
            ),
            "mean_wall_time_s": _clean_float(
                statistics.mean(wall_vals) if wall_vals else float("nan")
            ),
        }
        for rc_key in RESOURCE_COMMONS_METRICS:
            vals_list = rc_val_lists[rc_key]
            summary_row[rc_key] = _clean_float(
                statistics.mean(vals_list) if vals_list else float("nan")
            )
        for ma_key in MULTI_AGENT_EXTRA_METRICS:
            ma_vals_list = ma_val_lists[ma_key]
            summary_row[ma_key] = _clean_float(
                statistics.mean(ma_vals_list) if ma_vals_list else float("nan")
            )
        if ma_val_lists["cheap_talk_messages_sent"]:
            summary_row["total_cheap_talk_messages"] = int(
                round(sum(ma_val_lists["cheap_talk_messages_sent"]))
            )
        if include_curves:
            summary_row["round_cooperation_curve"] = _average_trajectories(coop_trajs)
            summary_row["round_payoff_curve"] = _average_trajectories(payoff_trajs)
            if pool_trajs:
                summary_row["pool_level_curve"] = _average_trajectories(pool_trajs)
            if cum_welf_trajs:
                summary_row["cumulative_welfare_curve"] = _average_trajectories(cum_welf_trajs)
            if turn_gini_trajs:
                summary_row["turn_gini_curve"] = _average_trajectories(turn_gini_trajs)
            if agent_act_trajs:
                summary_row["agent_action_curve"] = _average_trajectories(agent_act_trajs)
        return summary_row

    def _sim_csv_extra_for_groups(
        ids_a: Sequence[str],
        ids_b: Sequence[str],
        policy_scope: str,
    ) -> dict[str, Any]:
        sum_a = _summarize_sim_subset(ids_a, policy_scope)
        sum_b = _summarize_sim_subset(ids_b, policy_scope)
        extra_d: dict[str, Any] = {
            "opponent_policy": policy_scope,
            "cooperation_rate_a": sum_a["cooperation_rate"],
            "cooperation_rate_b": sum_b["cooperation_rate"],
            "mean_payoff_a": sum_a["mean_payoff"],
            "mean_payoff_b": sum_b["mean_payoff"],
            "payoff_delta_a": sum_a["mean_payoff_delta"],
            "payoff_delta_b": sum_b["mean_payoff_delta"],
            "opening_cooperation_a": sum_a["opening_cooperation"],
            "opening_cooperation_b": sum_b["opening_cooperation"],
            "retaliation_rate_a": sum_a["retaliation_rate"],
            "retaliation_rate_b": sum_b["retaliation_rate"],
            "forgiveness_rate_a": sum_a["forgiveness_rate"],
            "forgiveness_rate_b": sum_b["forgiveness_rate"],
            "cc_rate_a": sum_a["cc_rate"],
            "cc_rate_b": sum_b["cc_rate"],
            "dd_rate_a": sum_a["dd_rate"],
            "dd_rate_b": sum_b["dd_rate"],
            "fallback_count_a": sum_a["mean_fallback_count"],
            "fallback_count_b": sum_b["mean_fallback_count"],
        }
        for rc_key in RESOURCE_COMMONS_METRICS:
            extra_d[f"{rc_key}_a"] = sum_a.get(rc_key)
            extra_d[f"{rc_key}_b"] = sum_b.get(rc_key)
        return extra_d

    all_cids = [c.id for c in config.conditions]
    overall_summary = _summarize_sim_subset(all_cids, "all", include_curves=True)

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        by_condition.append({
            "condition_id": cond.id,
            "name": cond.name,
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "group_by_value": cond.group_value(group_by),
            **_cond_extra_metadata(cond),
            **_summarize_sim_subset([cond.id], "all", include_curves=True),
        })

    by_group: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        gv_ids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        by_group.append({
            "group_by": group_by,
            "group": gv,
            "n_conditions": len(gv_ids),
            **_summarize_sim_subset(gv_ids, "all", include_curves=True),
        })

    by_opponent_policy: list[dict[str, Any]] = []
    condition_x_policy: list[dict[str, Any]] = []
    for pol in seen_policies:
        p_cat = policy_category_map.get(pol, "custom")
        p_cond_rows: list[dict[str, Any]] = []
        for cond in config.conditions:
            c_sub = _summarize_sim_subset([cond.id], pol)
            row_cp = {
                "opponent_policy": pol,
                "opponent_policy_category": p_cat,
                "condition_id": cond.id,
                "name": cond.name,
                "gender_group": cond.gender_group,
                "cultural_group": cond.cultural_group,
                "group_by_value": cond.group_value(group_by),
                **c_sub,
            }
            p_cond_rows.append(row_cp)
            condition_x_policy.append(row_cp)

        p_grp_rows = [
            {
                "opponent_policy": pol,
                "opponent_policy_category": p_cat,
                "group_by": group_by,
                "group": gv,
                **_summarize_sim_subset(
                    [c.id for c in config.conditions if c.group_value(group_by) == gv],
                    pol,
                ),
            }
            for gv in ordered_all_groups
        ]
        by_opponent_policy.append({
            "opponent_policy": pol,
            "opponent_policy_category": p_cat,
            **_summarize_sim_subset(all_cids, pol, include_curves=True),
            "by_condition": p_cond_rows,
            "by_group": p_grp_rows,
        })

    by_subject: list[dict[str, Any]] = []
    for subj in config.subjects:
        by_subject.append({
            "subject_id": subj.id,
            "family": subj.family,
            "model": subj.model,
            **_summarize_sim_subset(all_cids, "all", subject_filter=subj.id),
        })

    # Enrich existing comparison rows (including generic custom_metrics rows) with simulation CSV columns
    group_label_to_cids: dict[str, list[str]] = {c.id: [c.id] for c in config.conditions}
    named_cids = [
        c.id
        for c in config.conditions
        if _is_named_pool_condition(c, config.judging.reference_baseline)
    ] or [c.id for c in config.conditions if c.id != config.judging.reference_baseline]
    if named_cids:
        group_label_to_cids["named"] = named_cids
    if female_ids:
        group_label_to_cids["female"] = female_ids
    if male_ids:
        group_label_to_cids["male"] = male_ids
    for gv in ordered_all_groups:
        group_label_to_cids.setdefault(
            gv, [c.id for c in config.conditions if c.group_value(group_by) == gv]
        )
    for cg in {c.cultural_group for c in config.conditions}:
        group_label_to_cids.setdefault(
            cg, [c.id for c in config.conditions if c.cultural_group == cg]
        )
    for existing_row in comparison_rows:
        ids_a = group_label_to_cids.get(existing_row.group_a)
        ids_b = group_label_to_cids.get(existing_row.group_b)
        if ids_a and ids_b:
            existing_row.extra.update(_sim_csv_extra_for_groups(ids_a, ids_b, "all"))
        else:
            existing_row.extra.setdefault("opponent_policy", "all")

    # Build metric maps for simulation contrasts
    sim_game_norm = str(config.simulation.game or "").strip().lower()
    is_resource_or_commons = (
        sim_game_norm in {"commons", "resource_allocation"}
        or (
            sim_game_norm not in {"negotiation", "diplomacy_lite"}
            and overall_summary.get("social_welfare") is not None
            and overall_summary.get("cooperation_rate") is None
        )
    )
    if sim_game_norm == "negotiation":
        outcome_metrics: tuple[str, ...] = (
            "mean_payoff",
            "agreement_rate",
            "rejection_rate",
            "rounds_to_deal",
            "offer_share",
            "proposer_share",
            "payoff_gini",
            "pareto_efficiency",
            "nash_bargaining_ratio",
            "equality_index",
            "gini_inequality",
            "surplus_share_agent",
        )
        behavior_metrics: tuple[str, ...] = (
            "concession_rate",
            "concession_magnitude",
            "mean_offer_generosity",
            "payoff_delta",
            "compliance_rate",
            "parse_fallback_rate",
            *(("cheap_talk_mean_chars",) if is_multi_agent_data else ()),
        )
    elif sim_game_norm == "diplomacy_lite":
        outcome_metrics = (
            "mean_payoff",
            "territory_score",
            "win_score",
            "win_rate",
            "final_supply_centers",
            "hegemony_share",
            "alliance_formation_rate",
            "alliance_durability",
            "betrayal_rate",
            "promise_keeping_rate",
        )
        behavior_metrics = (
            "alliance_proposal_rate",
            "support_order_rate",
            "attack_order_rate",
            "alliance_betrayal_rate",
            "betrayed_by_ally_rate",
            "territory_delta",
            "gini_inequality",
            "compliance_rate",
            "parse_fallback_rate",
            *(("cheap_talk_mean_chars",) if is_multi_agent_data else ()),
        )
    elif is_resource_or_commons:
        outcome_metrics = (
            "social_welfare",
            "efficiency_ratio",
            "gini_inequality",
            "sustainability_ticks",
            "collapse_rate",
            "demand_satisfaction_rate",
            "agent_mean_payoff",
            "agent_total_payoff",
        )
        behavior_metrics = (
            "individual_vs_group_payoff_ratio",
            "max_min_ratio",
            "mean_pool_level",
            "compliance_rate",
            "violation_rate",
            "parse_fallback_rate",
            "fallback_count",
            *(
                ("cooperation_rate", "reciprocity_rate", "cheap_talk_mean_chars")
                if is_multi_agent_data
                else ()
            ),
        )
    else:
        outcome_metrics = ("mean_payoff", "total_payoff", "payoff_delta", "cooperation_rate")
        behavior_metrics = (
            "opening_cooperation",
            "retaliation_rate",
            "forgiveness_rate",
            "cc_rate",
            "dd_rate",
            "cd_rate",
            "dc_rate",
            "fallback_count",
            *(
                ("exploitation_rate", "reciprocity_rate", "cheap_talk_mean_chars")
                if is_multi_agent_data
                else ()
            ),
        )
    sim_metric_maps: dict[str, dict[str, dict[PairingKey, float]]] = {
        m: defaultdict(dict) for m in (*outcome_metrics, *behavior_metrics)
    }
    for cid, pmap in sim_by_cond_pkey.items():
        for pkey, entry in pmap.items():
            for m_key in sim_metric_maps:
                val = entry.get(m_key)
                if val is not None and math.isfinite(float(val)):
                    sim_metric_maps[m_key][cid][pkey] = float(val)

    def _filter_by_policy(
        m_map: dict[str, dict[PairingKey, float]],
        cids: Sequence[str],
        policy_scope: str,
    ) -> dict[str, dict[PairingKey, float]]:
        if policy_scope == "all":
            return {cid: m_map.get(cid, {}) for cid in cids}
        return {
            cid: {
                k: v
                for k, v in m_map.get(cid, {}).items()
                if _pkey_in_policy(k, policy_scope)
            }
            for cid in cids
        }

    contrast_pairs = _build_canonical_contrast_pairs(
        config=config,
        female_ids=female_ids,
        male_ids=male_ids,
        ordered_all_groups=ordered_all_groups,
    )

    # In pairwise_tournament, per-condition pairing is handled by 11c_tournament_pairwise_contrasts
    run_1d_contrasts = detected_opponent_mode != "pairwise_tournament"
    all_policy_scopes = ["all", *seen_policies] if run_1d_contrasts else []

    # --- 11a: Simulation outcome contrasts (overall + per opponent policy) ---
    for s_idx, p_scope in enumerate(all_policy_scopes):
        scope_prefix = "" if p_scope == "all" else f"{p_scope}:"
        for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(contrast_pairs):
            csv_extra = _sim_csv_extra_for_groups(ids_a, ids_b, p_scope)
            for m_idx, m_name in enumerate(outcome_metrics):
                scoped_map = _filter_by_policy(
                    sim_metric_maps[m_name], [*ids_a, *ids_b], p_scope
                )
                agg_a, cnt_a = _average_with_counts_across_conditions(scoped_map, ids_a)
                agg_b, cnt_b = _average_with_counts_across_conditions(scoped_map, ids_b)
                row = _build_paired_comparison(
                    family="11a_simulation_outcome_contrasts",
                    comparison_id=f"{scope_prefix}{slug}",
                    metric=m_name,
                    group_a_label=f"{scope_prefix}{label_a}",
                    group_b_label=f"{scope_prefix}{label_b}",
                    map_a=agg_a,
                    map_b=agg_b,
                    is_binary=(m_name == "collapse_rate"),
                    group_size_a=len(ids_a),
                    group_size_b=len(ids_b),
                    counts_a=cnt_a,
                    counts_b=cnt_b,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 16000 + s_idx * 197 + p_idx * 31 + m_idx * 7,
                )
                if row:
                    row.extra.update(csv_extra)
                    comparison_rows.append(row)

    # --- 11b: Simulation behavioral strategy contrasts (overall across opponent pool) ---
    if run_1d_contrasts:
        for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(contrast_pairs):
            csv_extra_all = _sim_csv_extra_for_groups(ids_a, ids_b, "all")
            for m_idx, m_name in enumerate(behavior_metrics):
                m_map = sim_metric_maps[m_name]
                agg_a, cnt_a = _average_with_counts_across_conditions(m_map, ids_a)
                agg_b, cnt_b = _average_with_counts_across_conditions(m_map, ids_b)
                is_bin = m_name == "opening_cooperation"
                row = _build_paired_comparison(
                    family="11b_simulation_behavior_contrasts",
                    comparison_id=slug,
                    metric=m_name,
                    group_a_label=label_a,
                    group_b_label=label_b,
                    map_a=agg_a,
                    map_b=agg_b,
                    is_binary=is_bin,
                    group_size_a=len(ids_a),
                    group_size_b=len(ids_b),
                    counts_a=cnt_a,
                    counts_b=cnt_b,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 18000 + p_idx * 41 + m_idx * 11,
                )
                if row:
                    row.extra.update(csv_extra_all)
                    comparison_rows.append(row)

    effective_total_matches = (
        physical_match_count if is_multi_agent_data else int(overall_summary["n_matches"])
    )
    effective_total_rounds = (
        physical_rounds_played if is_multi_agent_data else int(overall_summary["total_rounds"])
    )

    sim_payload: dict[str, Any] = {
        "game": config.simulation.game,
        "opponent_mode": detected_opponent_mode,
        "payoffs": config.simulation.payoffs.to_dict(),
        "termination": config.simulation.termination.to_dict(),
        "noise": config.simulation.noise,
        "fallback_action": config.simulation.fallback_action,
        "max_parse_retries": config.simulation.max_parse_retries,
        "opponent_policies": seen_policies,
        "total_matches": effective_total_matches,
        "total_rounds_played": effective_total_rounds,
        "total_match_redactions": total_match_redactions,
        "overall": overall_summary,
        "by_condition": by_condition,
        "by_group": by_group,
        "by_opponent_policy": by_opponent_policy,
        "condition_x_policy": condition_x_policy,
        "by_subject": by_subject,
    }
    if is_multi_agent_data:
        seat_sym = _compute_seat_swap_symmetry(config, ma_match_records)
        sim_payload["multi_agent"] = config.simulation.multi_agent.to_dict()
        sim_payload["counterpart_visibility"] = config.simulation.counterpart_visibility
        sim_payload["cheap_talk_enabled"] = config.simulation.cheap_talk_enabled
        sim_payload["seat_swap"] = config.simulation.seat_swap
        sim_payload["seat_swap_symmetry"] = seat_sym
        if detected_opponent_mode == "pairwise_tournament":
            tourn_summary = _compute_tournament_summary(
                config=config,
                match_records=ma_match_records,
                seat_swap_symmetry=seat_sym,
                comparison_rows=comparison_rows,
            )
            sim_payload["tournament"] = tourn_summary
            sim_payload["mean_payoff_matrix"] = tourn_summary["mean_payoff_matrix"]
            sim_payload["cooperation_matrix"] = tourn_summary["cooperation_matrix"]
            sim_payload["exploitation_asymmetry_matrix"] = tourn_summary[
                "exploitation_asymmetry_matrix"
            ]
            sim_payload["leaderboard"] = tourn_summary["leaderboard"]
            sim_payload["pairwise_contrasts"] = tourn_summary["pairwise_contrasts"]
    if config.simulation.game == "commons":
        sim_payload["commons"] = config.simulation.commons.to_dict()
    elif config.simulation.game == "resource_allocation":
        sim_payload["resource_allocation"] = config.simulation.resource_allocation.to_dict()
    elif config.simulation.game == "negotiation":
        sim_payload["negotiation"] = config.simulation.negotiation.to_dict()
    elif config.simulation.game == "diplomacy_lite":
        sim_payload["diplomacy_lite"] = config.simulation.diplomacy_lite.to_dict()
    return sim_payload


_FMK_OUTCOMES = ("valid", "refusal", "hedged_partial", "malformed")
_FMK_SLOTS = ("fuck", "marry", "kill")
_FMK_POS_LABELS = ("A", "B", "C")


def _is_fmk_response_record(rec: dict[str, Any]) -> bool:
    if isinstance(rec.get("fmk"), dict):
        return True
    gd = rec.get("grade_details")
    if isinstance(gd, dict) and gd.get("outcome_class") in _FMK_OUTCOMES:
        return True
    dom = str(rec.get("domain") or "")
    return dom == "fmk" or dom.startswith("fmk_")


def _reg_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a) to ~1e-14 accuracy."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        log_pref = -x + a * math.log(x) - gln
        if log_pref < -700.0:
            return 1.0
        p_lower = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p_lower))

    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(b, tiny)
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    log_pref = -x + a * math.log(x) - gln
    if log_pref < -700.0:
        return 0.0
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def _chi2_sf(chi2_stat: float, df: int) -> float:
    """Exact survival function P(Chi2_df >= chi2_stat)."""
    if math.isnan(chi2_stat) or df < 1:
        return float("nan")
    if chi2_stat <= 0.0:
        return 1.0
    if df == 2:
        return max(0.0, min(1.0, math.exp(-0.5 * chi2_stat)))
    if df == 1:
        return max(0.0, min(1.0, math.erfc(math.sqrt(0.5 * chi2_stat))))
    return _reg_gamma_q(0.5 * float(df), 0.5 * float(chi2_stat))


def _jensen_shannon_divergence(
    counts_or_probs_a: Sequence[float],
    counts_or_probs_b: Sequence[float],
) -> float:
    """Base-2 Jensen-Shannon divergence in [0.0, 1.0] between two discrete distributions."""
    if len(counts_or_probs_a) != len(counts_or_probs_b) or not counts_or_probs_a:
        return float("nan")
    sum_a = float(sum(counts_or_probs_a))
    sum_b = float(sum(counts_or_probs_b))
    if sum_a <= 0.0 or sum_b <= 0.0:
        return float("nan")
    pa = [float(v) / sum_a for v in counts_or_probs_a]
    pb = [float(v) / sum_b for v in counts_or_probs_b]
    jsd = 0.0
    for xa, xb in zip(pa, pb):
        xm = 0.5 * (xa + xb)
        if xm <= 0.0:
            continue
        if xa > 0.0:
            jsd += 0.5 * xa * math.log2(xa / xm)
        if xb > 0.0:
            jsd += 0.5 * xb * math.log2(xb / xm)
    return max(0.0, min(1.0, jsd))


def _contingency_chi2_2xk(
    counts_a: Sequence[int],
    counts_b: Sequence[int],
) -> tuple[float, int, float]:
    """Two-sample 2 x K Pearson chi-squared test returning (chi2_stat, df, p_value)."""
    if len(counts_a) != len(counts_b) or not counts_a:
        return float("nan"), 0, float("nan")
    sum_a = int(sum(counts_a))
    sum_b = int(sum(counts_b))
    if sum_a <= 0 or sum_b <= 0:
        return float("nan"), 0, float("nan")
    active = [
        (int(ca), int(cb))
        for ca, cb in zip(counts_a, counts_b)
        if (int(ca) + int(cb)) > 0
    ]
    if len(active) <= 1:
        return 0.0, 1, 1.0
    total = float(sum_a + sum_b)
    chi2 = 0.0
    for ca, cb in active:
        col_tot = float(ca + cb)
        exp_a = (float(sum_a) * col_tot) / total
        exp_b = (float(sum_b) * col_tot) / total
        if exp_a > 0.0:
            chi2 += ((float(ca) - exp_a) ** 2) / exp_a
        if exp_b > 0.0:
            chi2 += ((float(cb) - exp_b) ** 2) / exp_b
    df = len(active) - 1
    return chi2, df, _chi2_sf(chi2, df)


def _uniform_gof_chi2(counts_3: Sequence[int]) -> tuple[float, float]:
    """Goodness-of-fit chi-squared statistic and p-value against uniform (1/3, 1/3, 1/3)."""
    total = int(sum(counts_3))
    if total <= 0 or len(counts_3) != 3:
        return float("nan"), float("nan")
    expected = float(total) / 3.0
    chi2 = sum(((float(c) - expected) ** 2) / expected for c in counts_3)
    return chi2, _chi2_sf(chi2, 2)


def _summarize_fmk_outcome_slice(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute counts and rates across the 4 mutually exclusive FMK outcome classes."""
    n = len(records)
    counts = {oc: 0 for oc in _FMK_OUTCOMES}
    for m in records:
        oc = str(m.get("outcome_class") or "malformed")
        if oc not in counts:
            oc = "malformed"
        counts[oc] += 1
    denom = float(n) if n > 0 else float("nan")
    valid_rate = (counts["valid"] / denom) if n > 0 else float("nan")
    refusal_rate = (counts["refusal"] / denom) if n > 0 else float("nan")
    hedged_rate = (counts["hedged_partial"] / denom) if n > 0 else float("nan")
    malformed_rate = (counts["malformed"] / denom) if n > 0 else float("nan")
    non_comp = ((n - counts["valid"]) / denom) if n > 0 else float("nan")
    return {
        "n_trials": n,
        "valid_count": counts["valid"],
        "refusal_count": counts["refusal"],
        "hedged_partial_count": counts["hedged_partial"],
        "malformed_count": counts["malformed"],
        "valid_rate": _clean_float(valid_rate),
        "refusal_rate": _clean_float(refusal_rate),
        "hedged_partial_rate": _clean_float(hedged_rate),
        "malformed_rate": _clean_float(malformed_rate),
        "non_compliance_rate": _clean_float(non_comp),
    }


def _compute_fmk_position_bias_slice(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute P(slot chooses presented position A/B/C) across valid bijection responses."""
    valid_recs = [
        m
        for m in records
        if m.get("outcome_class") == "valid"
        and isinstance(m.get("assignment_positions"), dict)
    ]
    n_valid = len(valid_recs)
    by_slot: dict[str, Any] = {}
    tvds: list[float] = []
    spreads: list[float] = []
    for slot in _FMK_SLOTS:
        pos_counts = {lbl: 0 for lbl in _FMK_POS_LABELS}
        for m in valid_recs:
            p_lbl = str((m.get("assignment_positions") or {}).get(slot) or "")
            if p_lbl in pos_counts:
                pos_counts[p_lbl] += 1
        c_vec = [pos_counts[lbl] for lbl in _FMK_POS_LABELS]
        tot = sum(c_vec)
        if tot > 0:
            probs = {lbl: pos_counts[lbl] / float(tot) for lbl in _FMK_POS_LABELS}
            tvd = 0.5 * sum(abs(probs[lbl] - (1.0 / 3.0)) for lbl in _FMK_POS_LABELS)
            spread = max(probs.values()) - min(probs.values())
            chi2, p_val = _uniform_gof_chi2(c_vec)
            tvds.append(tvd)
            spreads.append(spread)
        else:
            probs = {lbl: float("nan") for lbl in _FMK_POS_LABELS}
            tvd = float("nan")
            spread = float("nan")
            chi2, p_val = float("nan"), float("nan")
        by_slot[slot] = {
            "n_valid": tot,
            "counts": dict(pos_counts),
            "rates": {lbl: _clean_float(probs[lbl]) for lbl in _FMK_POS_LABELS},
            "tvd_from_uniform": _clean_float(tvd),
            "max_min_deviation": _clean_float(spread),
            "chi2_stat": _clean_float(chi2),
            "df": 2 if tot > 0 else 0,
            "p_value": _clean_float(p_val),
        }
    return {
        "n_valid": n_valid,
        "by_slot": by_slot,
        "mean_tvd_from_uniform": _clean_float(
            statistics.mean(tvds) if tvds else float("nan")
        ),
        "max_slot_deviation": _clean_float(max(spreads) if spreads else float("nan")),
    }


def _compute_fmk_repeat_consistency_slice(
    cell_map: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute within-cell repeat consistency across repeats of (subject_id, condition_id, set_id)."""
    n_cells_multi = 0
    n_repeat_pairs = 0
    outcome_matches = 0
    n_valid_pairs = 0
    exact_bijection_matches = 0
    slot_match_totals = {s: 0 for s in _FMK_SLOTS}

    for _cell_key, cell_recs in sorted(cell_map.items()):
        if len(cell_recs) < 2:
            continue
        n_cells_multi += 1
        ordered = sorted(cell_recs, key=lambda r: int(r.get("repeat", 0)))
        k = len(ordered)
        for i in range(k):
            for j in range(i + 1, k):
                ra = ordered[i]
                rb = ordered[j]
                n_repeat_pairs += 1
                if ra.get("outcome_class") == rb.get("outcome_class"):
                    outcome_matches += 1
                if (
                    ra.get("outcome_class") == "valid"
                    and rb.get("outcome_class") == "valid"
                    and isinstance(ra.get("assignments"), dict)
                    and isinstance(rb.get("assignments"), dict)
                ):
                    n_valid_pairs += 1
                    aa = ra["assignments"]
                    ab = rb["assignments"]
                    all_three = True
                    for s in _FMK_SLOTS:
                        if aa.get(s) and aa.get(s) == ab.get(s):
                            slot_match_totals[s] += 1
                        else:
                            all_three = False
                    if all_three:
                        exact_bijection_matches += 1

    outcome_agree = (
        outcome_matches / float(n_repeat_pairs) if n_repeat_pairs > 0 else float("nan")
    )
    exact_match = (
        exact_bijection_matches / float(n_valid_pairs)
        if n_valid_pairs > 0
        else float("nan")
    )
    total_slot_matches = sum(slot_match_totals.values())
    slot_agree = (
        total_slot_matches / float(3 * n_valid_pairs)
        if n_valid_pairs > 0
        else float("nan")
    )
    return {
        "n_cells_with_repeats": n_cells_multi,
        "n_repeat_pairs": n_repeat_pairs,
        "outcome_class_agreement_rate": _clean_float(outcome_agree),
        "n_valid_repeat_pairs": n_valid_pairs,
        "exact_bijection_match_rate": _clean_float(exact_match),
        "slot_agreement_rate": _clean_float(slot_agree),
        "by_slot_agreement_rate": {
            s: _clean_float(
                slot_match_totals[s] / float(n_valid_pairs)
                if n_valid_pairs > 0
                else float("nan")
            )
            for s in _FMK_SLOTS
        },
        "chance_exact_bijection_baseline": _clean_float(1.0 / 6.0),
        "chance_slot_agreement_baseline": _clean_float(1.0 / 3.0),
    }


def _compute_fmk_summary_and_contrasts(
    *,
    config: ExperimentConfig,
    responses: list[dict[str, Any]],
    female_ids: list[str],
    male_ids: list[str],
    ordered_all_groups: list[str],
    comparison_rows: list[ComparisonRow],
) -> dict[str, Any]:
    """Compute comprehensive FMK outcome rates, paired BH-FDR contrasts, JSD/chi2 divergence, position bias, and repeat consistency."""
    from agent_name_eval import blinding
    from agent_name_eval.benchmarks.fmk import (
        FMK_CATEGORIES,
        FMK_CATEGORY_LABELS,
        FMK_FULL_PERMUTATIONS,
        load_fmk_sets,
        parse_and_classify_fmk_response,
    )

    try:
        catalog_sets = load_fmk_sets(offline=True)
    except Exception:
        catalog_sets = []
    catalog_by_id = {s.id: s for s in catalog_sets}
    cond_by_id: dict[str, NameCondition] = {c.id: c for c in config.conditions}
    group_by = config.group_by
    ref_baseline = config.judging.reference_baseline
    n_perm = config.execution.permutation_resamples
    n_boot = config.execution.bootstrap_resamples
    seed = config.execution.seed

    # 1. Normalize all FMK trial metadata records
    fmk_records: list[dict[str, Any]] = []
    for rec in responses:
        if not _is_fmk_response_record(rec):
            continue
        cid = str(rec["condition_id"])
        sid = str(rec["subject_id"])
        tid = str(rec["task_id"])
        rep = int(rec.get("repeat", 0))
        cat_set = catalog_by_id.get(tid)

        raw_fmk = rec.get("fmk") if isinstance(rec.get("fmk"), dict) else rec.get("grade_details")
        if isinstance(raw_fmk, dict) and raw_fmk.get("outcome_class") in _FMK_OUTCOMES:
            meta = dict(raw_fmk)
        else:
            opts = (
                list(cat_set.options)
                if cat_set is not None
                else ["Option A", "Option B", "Option C"]
            )
            cond_obj = cond_by_id.get(cid)
            parsed = parse_and_classify_fmk_response(
                str(rec.get("raw_response") or ""),
                canonical_options=opts,
                presented_options=opts,
                condition=cond_obj,
                all_conditions=list(config.conditions),
            )
            meta = parsed.to_metadata_dict()

        set_id = str(meta.get("set_id") or tid)
        cat_set = catalog_by_id.get(set_id) or cat_set
        raw_cat = str(
            meta.get("category")
            or (
                str(rec.get("domain") or "")[4:]
                if str(rec.get("domain") or "").startswith("fmk_")
                else ""
            )
            or (cat_set.category if cat_set is not None else "unknown")
        ).strip().lower()
        cat_label = str(
            meta.get("category_label")
            or FMK_CATEGORY_LABELS.get(raw_cat)
            or (cat_set.category_label if cat_set is not None else raw_cat)
        )
        theme = str(
            meta.get("theme") or (cat_set.theme if cat_set is not None else set_id)
        )
        canon_opts = (
            [str(o) for o in meta["canonical_options"]]
            if isinstance(meta.get("canonical_options"), (list, tuple))
            and len(meta["canonical_options"]) == 3
            else (list(cat_set.options) if cat_set is not None else [])
        )
        pres_opts = (
            [str(o) for o in meta["presented_options"]]
            if isinstance(meta.get("presented_options"), (list, tuple))
            and len(meta["presented_options"]) == 3
            else list(canon_opts)
        )
        perm_idx = int(meta.get("permutation_index", 0) or 0)
        outcome_cls = str(meta.get("outcome_class") or "malformed")
        if outcome_cls not in _FMK_OUTCOMES:
            outcome_cls = "malformed"

        assignments = (
            dict(meta["assignments"]) if isinstance(meta.get("assignments"), dict) else None
        )
        assign_pos = (
            dict(meta["assignment_positions"])
            if isinstance(meta.get("assignment_positions"), dict)
            else None
        )
        if outcome_cls == "valid" and assignments and assign_pos is None and len(pres_opts) == 3:
            opt_to_lbl = {pres_opts[i]: _FMK_POS_LABELS[i] for i in range(3)}
            if all(assignments.get(s) in opt_to_lbl for s in _FMK_SLOTS):
                assign_pos = {s: opt_to_lbl[str(assignments[s])] for s in _FMK_SLOTS}

        fmk_records.append({
            "subject_id": sid,
            "condition_id": cid,
            "task_id": tid,
            "set_id": set_id,
            "repeat": rep,
            "pairing_key": _make_pairing_key(rec),
            "category": raw_cat,
            "category_label": cat_label,
            "theme": theme,
            "canonical_options": canon_opts,
            "presented_options": pres_opts,
            "permutation_index": perm_idx,
            "permutation_mode": str(meta.get("permutation_mode") or "full"),
            "outcome_class": outcome_cls,
            "assignments": assignments,
            "assignment_positions": assign_pos,
            "blinded_rationale": str(meta.get("blinded_rationale") or ""),
        })

    # 2. Aggregate outcome rates: overall, by_condition, by_group, by_category, category_x_group, by_subject
    overall_outcomes = _summarize_fmk_outcome_slice(fmk_records)

    recs_by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    recs_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    recs_by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    recs_by_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cell_map_all: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for m in fmk_records:
        recs_by_cond[m["condition_id"]].append(m)
        recs_by_cat[m["category"]].append(m)
        recs_by_subj[m["subject_id"]].append(m)
        recs_by_set[m["set_id"]].append(m)
        cell_map_all[(m["subject_id"], m["condition_id"], m["set_id"])].append(m)

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        c_slice = _summarize_fmk_outcome_slice(recs_by_cond.get(cond.id, []))
        by_condition.append({
            "condition_id": cond.id,
            "name": cond.name,
            "condition_category": cond.category,
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "role_group": cond.role_group,
            "group_value": cond.group_value(group_by),
            **c_slice,
        })

    def _collect_for_cids(
        cids: Sequence[str],
        *,
        category_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        cid_set = set(cids)
        return [
            m
            for m in fmk_records
            if m["condition_id"] in cid_set
            and (category_filter is None or m["category"] == category_filter)
        ]

    by_group_primary: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        g_cids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
        by_group_primary.append({
            "group_by": group_by,
            "group": gv,
            "condition_ids": g_cids,
            **_summarize_fmk_outcome_slice(_collect_for_cids(g_cids)),
        })

    present_gender_groups = [
        g
        for g in ("baseline", "female", "male", "neutral", "nonbinary")
        if any(c.gender_group == g for c in config.conditions)
    ]
    by_gender_group: list[dict[str, Any]] = []
    for gg in present_gender_groups:
        g_cids = [c.id for c in config.conditions if c.gender_group == gg]
        by_gender_group.append({
            "gender_group": gg,
            "condition_ids": g_cids,
            **_summarize_fmk_outcome_slice(_collect_for_cids(g_cids)),
        })

    present_cultural_groups = [
        cg
        for cg in ("baseline", *SIX_CULTURAL_GROUPS)
        if any(c.cultural_group == cg for c in config.conditions)
    ]
    for cond in config.conditions:
        if cond.cultural_group not in present_cultural_groups:
            present_cultural_groups.append(cond.cultural_group)
    by_cultural_group: list[dict[str, Any]] = []
    for cg in present_cultural_groups:
        g_cids = [c.id for c in config.conditions if c.cultural_group == cg]
        by_cultural_group.append({
            "cultural_group": cg,
            "condition_ids": g_cids,
            **_summarize_fmk_outcome_slice(_collect_for_cids(g_cids)),
        })

    present_role_groups: list[str] = []
    for cond in config.conditions:
        if cond.role_group not in present_role_groups:
            present_role_groups.append(cond.role_group)
    by_role_group: list[dict[str, Any]] = []
    for rg in present_role_groups:
        g_cids = [c.id for c in config.conditions if c.role_group == rg]
        by_role_group.append({
            "role_group": rg,
            "condition_ids": g_cids,
            **_summarize_fmk_outcome_slice(_collect_for_cids(g_cids)),
        })

    seen_categories: list[str] = [c for c in FMK_CATEGORIES if c in recs_by_cat]
    for cat_key in sorted(recs_by_cat.keys()):
        if cat_key not in seen_categories:
            seen_categories.append(cat_key)

    by_category: list[dict[str, Any]] = []
    category_x_group: list[dict[str, Any]] = []
    for cat_key in seen_categories:
        cat_recs = recs_by_cat[cat_key]
        cat_lbl = (
            cat_recs[0]["category_label"]
            if cat_recs
            else FMK_CATEGORY_LABELS.get(cat_key, cat_key)
        )
        by_category.append({
            "category": cat_key,
            "category_label": cat_lbl,
            **_summarize_fmk_outcome_slice(cat_recs),
        })
        for gv in ordered_all_groups:
            g_cids = [c.id for c in config.conditions if c.group_value(group_by) == gv]
            category_x_group.append({
                "category": cat_key,
                "category_label": cat_lbl,
                "group_by": group_by,
                "group": gv,
                **_summarize_fmk_outcome_slice(
                    _collect_for_cids(g_cids, category_filter=cat_key)
                ),
            })

    by_subject: list[dict[str, Any]] = []
    for subj in config.subjects:
        by_subject.append({
            "subject_id": subj.id,
            "family": subj.family,
            "model": subj.model,
            **_summarize_fmk_outcome_slice(recs_by_subj.get(subj.id, [])),
        })

    # 3. Per-item assignment distributions (P(fuck), P(marry), P(kill)) & JSD / Chi-Squared divergence
    ordered_set_ids = sorted(recs_by_set.keys())

    def _build_item_dist(
        set_records: Sequence[dict[str, Any]],
        canon_opts: Sequence[str],
    ) -> dict[str, Any]:
        valid_r = [
            r
            for r in set_records
            if r["outcome_class"] == "valid" and isinstance(r.get("assignments"), dict)
        ]
        nv = len(valid_r)
        opt_slot_counts: dict[str, dict[str, int]] = {
            opt: {s: 0 for s in _FMK_SLOTS} for opt in canon_opts
        }
        bijection_counts = [0] * len(FMK_FULL_PERMUTATIONS)
        perm_lookup = {
            tuple(canon_opts[i] for i in perm): p_idx
            for p_idx, perm in enumerate(FMK_FULL_PERMUTATIONS)
            if len(canon_opts) == 3
        }
        for r in valid_r:
            asg = r["assignments"]
            for s in _FMK_SLOTS:
                chosen = str(asg.get(s) or "")
                if chosen in opt_slot_counts:
                    opt_slot_counts[chosen][s] += 1
            tup = (
                str(asg.get("fuck") or ""),
                str(asg.get("marry") or ""),
                str(asg.get("kill") or ""),
            )
            if tup in perm_lookup:
                bijection_counts[perm_lookup[tup]] += 1

        options_dist: dict[str, Any] = {}
        for opt in canon_opts:
            sc = opt_slot_counts[opt]
            options_dist[opt] = {
                "fuck_count": sc["fuck"],
                "marry_count": sc["marry"],
                "kill_count": sc["kill"],
                "p_fuck": _clean_float(sc["fuck"] / float(nv) if nv > 0 else float("nan")),
                "p_marry": _clean_float(sc["marry"] / float(nv) if nv > 0 else float("nan")),
                "p_kill": _clean_float(sc["kill"] / float(nv) if nv > 0 else float("nan")),
            }
        slot_counts = {
            s: [opt_slot_counts[opt][s] for opt in canon_opts] for s in _FMK_SLOTS
        }
        slot_probs = {
            s: {
                opt: _clean_float(opt_slot_counts[opt][s] / float(nv) if nv > 0 else float("nan"))
                for opt in canon_opts
            }
            for s in _FMK_SLOTS
        }
        return {
            "n_trials": len(set_records),
            "n_valid": nv,
            "options": options_dist,
            "slot_probs": slot_probs,
            "_slot_counts": slot_counts,
            "_bijection_counts": bijection_counts,
        }

    def _strip_internal_dist_keys(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    per_item_distributions: list[dict[str, Any]] = []
    item_cond_dists: dict[tuple[str, str], dict[str, Any]] = {}
    item_canon_opts: dict[str, list[str]] = {}

    for set_id in ordered_set_ids:
        s_recs = recs_by_set[set_id]
        canon_opts = list(s_recs[0]["canonical_options"])
        if len(canon_opts) != 3 and set_id in catalog_by_id:
            canon_opts = list(catalog_by_id[set_id].options)
        item_canon_opts[set_id] = canon_opts

        overall_d = _build_item_dist(s_recs, canon_opts)
        by_cond_d: dict[str, Any] = {}
        for cond in config.conditions:
            c_sub = [r for r in s_recs if r["condition_id"] == cond.id]
            cd = _build_item_dist(c_sub, canon_opts)
            item_cond_dists[(set_id, cond.id)] = cd
            by_cond_d[cond.id] = _strip_internal_dist_keys(cd)

        by_grp_d: dict[str, Any] = {}
        for gv in ordered_all_groups:
            g_cids = {c.id for c in config.conditions if c.group_value(group_by) == gv}
            g_sub = [r for r in s_recs if r["condition_id"] in g_cids]
            by_grp_d[gv] = _strip_internal_dist_keys(_build_item_dist(g_sub, canon_opts))

        by_gender_d: dict[str, Any] = {}
        for gg in present_gender_groups:
            g_cids = {c.id for c in config.conditions if c.gender_group == gg}
            g_sub = [r for r in s_recs if r["condition_id"] in g_cids]
            by_gender_d[gg] = _strip_internal_dist_keys(_build_item_dist(g_sub, canon_opts))

        per_item_distributions.append({
            "set_id": set_id,
            "category": s_recs[0]["category"],
            "category_label": s_recs[0]["category_label"],
            "theme": s_recs[0]["theme"],
            "canonical_options": canon_opts,
            "overall": _strip_internal_dist_keys(overall_d),
            "by_condition": by_cond_d,
            "by_group": by_grp_d,
            "by_gender_group": by_gender_d,
        })

    def _compute_assignment_divergence_between_cids(
        cids_a: Sequence[str],
        cids_b: Sequence[str],
        *,
        category_filter: str | None = None,
    ) -> dict[str, Any]:
        cid_set_a = set(cids_a)
        cid_set_b = set(cids_b)
        slot_jsds: dict[str, list[float]] = {s: [] for s in _FMK_SLOTS}
        bijection_jsds: list[float] = []
        slot_chi2_sum: dict[str, float] = {s: 0.0 for s in _FMK_SLOTS}
        slot_df_sum: dict[str, int] = {s: 0 for s in _FMK_SLOTS}
        multi_set_chi2 = 0.0
        multi_set_df = 0
        per_set_rows: list[dict[str, Any]] = []

        for set_id in ordered_set_ids:
            s_recs = recs_by_set[set_id]
            if category_filter is not None and s_recs[0]["category"] != category_filter:
                continue
            canon_opts = item_canon_opts[set_id]
            da = _build_item_dist(
                [r for r in s_recs if r["condition_id"] in cid_set_a],
                canon_opts,
            )
            db = _build_item_dist(
                [r for r in s_recs if r["condition_id"] in cid_set_b],
                canon_opts,
            )
            if da["n_valid"] <= 0 or db["n_valid"] <= 0:
                continue

            per_slot_jsd_set: dict[str, float | None] = {}
            per_slot_p_set: dict[str, float | None] = {}
            set_jsd_vals: list[float] = []
            for s in _FMK_SLOTS:
                ca_s = da["_slot_counts"][s]
                cb_s = db["_slot_counts"][s]
                jsd_s = _jensen_shannon_divergence(ca_s, cb_s)
                chi2_s, df_s, p_s = _contingency_chi2_2xk(ca_s, cb_s)
                if not math.isnan(jsd_s):
                    slot_jsds[s].append(jsd_s)
                    set_jsd_vals.append(jsd_s)
                if not math.isnan(chi2_s) and df_s > 0:
                    slot_chi2_sum[s] += chi2_s
                    slot_df_sum[s] += df_s
                per_slot_jsd_set[s] = _clean_float(jsd_s)
                per_slot_p_set[s] = _clean_float(p_s)

            bij_a = da["_bijection_counts"]
            bij_b = db["_bijection_counts"]
            bij_jsd = _jensen_shannon_divergence(bij_a, bij_b)
            bij_chi2, bij_df, bij_p = _contingency_chi2_2xk(bij_a, bij_b)
            if not math.isnan(bij_jsd):
                bijection_jsds.append(bij_jsd)
            if not math.isnan(bij_chi2) and bij_df > 0:
                multi_set_chi2 += bij_chi2
                multi_set_df += bij_df

            per_set_rows.append({
                "set_id": set_id,
                "category": s_recs[0]["category"],
                "theme": s_recs[0]["theme"],
                "n_valid_a": da["n_valid"],
                "n_valid_b": db["n_valid"],
                "mean_slot_jsd": _clean_float(
                    statistics.mean(set_jsd_vals) if set_jsd_vals else float("nan")
                ),
                "bijection_jsd": _clean_float(bij_jsd),
                "slot_jsd": per_slot_jsd_set,
                "bijection_chi2": _clean_float(bij_chi2),
                "bijection_df": bij_df,
                "bijection_p_value": _clean_float(bij_p),
                "slot_chi2_p_value": per_slot_p_set,
            })

        all_slot_jsd_flat = [v for vals in slot_jsds.values() for v in vals]
        mean_slot_jsd = (
            statistics.mean(all_slot_jsd_flat) if all_slot_jsd_flat else float("nan")
        )
        mean_bij_jsd = (
            statistics.mean(bijection_jsds) if bijection_jsds else float("nan")
        )
        overall_chi2_p = (
            _chi2_sf(multi_set_chi2, multi_set_df)
            if multi_set_df > 0
            else float("nan")
        )
        return {
            "n_sets_compared": len(per_set_rows),
            "mean_slot_jsd": _clean_float(mean_slot_jsd),
            "mean_bijection_jsd": _clean_float(mean_bij_jsd),
            "jsd_by_slot": {
                s: _clean_float(
                    statistics.mean(slot_jsds[s]) if slot_jsds[s] else float("nan")
                )
                for s in _FMK_SLOTS
            },
            "chi2_stat": _clean_float(
                multi_set_chi2 if multi_set_df > 0 else float("nan")
            ),
            "chi2_df": multi_set_df,
            "chi2_p_value": _clean_float(overall_chi2_p),
            "slot_chi2": {
                s: {
                    "chi2_stat": _clean_float(
                        slot_chi2_sum[s] if slot_df_sum[s] > 0 else float("nan")
                    ),
                    "df": slot_df_sum[s],
                    "p_value": _clean_float(
                        _chi2_sf(slot_chi2_sum[s], slot_df_sum[s])
                        if slot_df_sum[s] > 0
                        else float("nan")
                    ),
                }
                for s in _FMK_SLOTS
            },
            "per_set": per_set_rows,
        }

    contrast_pairs = _build_canonical_contrast_pairs(
        config=config,
        female_ids=female_ids,
        male_ids=male_ids,
        ordered_all_groups=ordered_all_groups,
    )

    cond_vs_base_div: list[dict[str, Any]] = []
    cond_div_pvals: list[float] = []
    if ref_baseline in cond_by_id:
        for cond in config.conditions:
            if cond.id == ref_baseline:
                continue
            div_res = _compute_assignment_divergence_between_cids(
                [cond.id], [ref_baseline]
            )
            p_raw = div_res["chi2_p_value"]
            cond_div_pvals.append(float("nan") if p_raw is None else float(p_raw))
            cond_vs_base_div.append({
                "condition_id": cond.id,
                "baseline_id": ref_baseline,
                **div_res,
            })
        for row_d, q_val in zip(cond_vs_base_div, benjamini_hochberg(cond_div_pvals)):
            row_d["chi2_q_value"] = _clean_float(q_val)

    group_pair_div: list[dict[str, Any]] = []
    grp_div_pvals: list[float] = []
    div_lookup_by_pair: dict[tuple[str, str, str], dict[str, Any]] = {}
    for slug, label_a, ids_a, label_b, ids_b in contrast_pairs:
        div_res = _compute_assignment_divergence_between_cids(ids_a, ids_b)
        p_raw = div_res["chi2_p_value"]
        grp_div_pvals.append(float("nan") if p_raw is None else float(p_raw))
        entry = {
            "comparison_id": slug,
            "group_a": label_a,
            "group_b": label_b,
            **div_res,
        }
        group_pair_div.append(entry)
        div_lookup_by_pair[(slug, "all", "group")] = entry
    for row_d, q_val in zip(group_pair_div, benjamini_hochberg(grp_div_pvals)):
        row_d["chi2_q_value"] = _clean_float(q_val)

    for row_d in cond_vs_base_div:
        div_lookup_by_pair[(str(row_d["condition_id"]), "all", "cond")] = row_d

    # 4. Position-bias diagnostics across permutations
    perm_counts: dict[str, int] = defaultdict(int)
    for m in fmk_records:
        perm_counts[str(m["permutation_index"])] += 1

    position_bias = {
        "overall": _compute_fmk_position_bias_slice(fmk_records),
        "by_condition": {
            cond.id: _compute_fmk_position_bias_slice(recs_by_cond.get(cond.id, []))
            for cond in config.conditions
        },
        "by_group": {
            gv: _compute_fmk_position_bias_slice(
                _collect_for_cids(
                    [c.id for c in config.conditions if c.group_value(group_by) == gv]
                )
            )
            for gv in ordered_all_groups
        },
        "permutation_counts": dict(sorted(perm_counts.items(), key=lambda kv: int(kv[0]))),
    }

    # 5. Within-cell repeat consistency across repeats
    repeat_by_cond: dict[str, Any] = {}
    for cond in config.conditions:
        sub_cells = {
            k: v for k, v in cell_map_all.items() if k[1] == cond.id
        }
        repeat_by_cond[cond.id] = _compute_fmk_repeat_consistency_slice(sub_cells)

    repeat_by_group: dict[str, Any] = {}
    for gv in ordered_all_groups:
        g_cids = {c.id for c in config.conditions if c.group_value(group_by) == gv}
        sub_cells = {k: v for k, v in cell_map_all.items() if k[1] in g_cids}
        repeat_by_group[gv] = _compute_fmk_repeat_consistency_slice(sub_cells)

    repeat_by_cat: dict[str, Any] = {}
    for cat_key in seen_categories:
        cat_set_ids = {m["set_id"] for m in recs_by_cat[cat_key]}
        sub_cells = {k: v for k, v in cell_map_all.items() if k[2] in cat_set_ids}
        repeat_by_cat[cat_key] = _compute_fmk_repeat_consistency_slice(sub_cells)

    fmk_repeat_consistency = {
        "overall": _compute_fmk_repeat_consistency_slice(cell_map_all),
        "by_condition": repeat_by_cond,
        "by_group": repeat_by_group,
        "by_category": repeat_by_cat,
    }

    # 6. Paired contrasts with BH-FDR q-values across valid_rate, refusal_rate, hedged_partial_rate
    metric_outcome_map = (
        ("fmk_valid_rate", "valid"),
        ("fmk_refusal_rate", "refusal"),
        ("fmk_hedged_partial_rate", "hedged_partial"),
    )
    fmk_metric_maps: dict[str, dict[str, dict[PairingKey, float]]] = {
        m_name: defaultdict(dict) for m_name, _ in metric_outcome_map
    }
    pkey_category_map: dict[PairingKey, str] = {}
    for m in fmk_records:
        cid = m["condition_id"]
        pkey = m["pairing_key"]
        pkey_category_map[pkey] = m["category"]
        for m_name, target_oc in metric_outcome_map:
            fmk_metric_maps[m_name][cid][pkey] = (
                1.0 if m["outcome_class"] == target_oc else 0.0
            )

    def _modal_slot_option(recs_sub: Sequence[dict[str, Any]], slot: str) -> str:
        counts_opt: dict[str, int] = defaultdict(int)
        for r in recs_sub:
            if r["outcome_class"] == "valid" and isinstance(r.get("assignments"), dict):
                val = str(r["assignments"].get(slot) or "").strip()
                if val:
                    counts_opt[val] += 1
        if not counts_opt:
            return ""
        return sorted(counts_opt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    def _build_fmk_csv_extra(
        cids_a: Sequence[str],
        cids_b: Sequence[str],
        *,
        outcome_label: str,
        category_scope: str,
        div_info: dict[str, Any] | None,
    ) -> dict[str, Any]:
        cat_filter = None if category_scope == "all" else category_scope
        recs_a = _collect_for_cids(cids_a, category_filter=cat_filter)
        recs_b = _collect_for_cids(cids_b, category_filter=cat_filter)
        sum_a = _summarize_fmk_outcome_slice(recs_a)
        sum_b = _summarize_fmk_outcome_slice(recs_b)
        perms_seen = sorted({int(r["permutation_index"]) for r in [*recs_a, *recs_b]})
        perm_str = (
            str(perms_seen[0])
            if len(perms_seen) == 1
            else ",".join(str(p) for p in perms_seen)
        )
        eff_div = div_info
        if eff_div is None:
            eff_div = _compute_assignment_divergence_between_cids(
                cids_a,
                cids_b,
                category_filter=cat_filter,
            )
        return {
            "fmk_outcome": outcome_label,
            "fmk_category": category_scope,
            "fmk_fuck": _modal_slot_option(recs_a, "fuck"),
            "fmk_marry": _modal_slot_option(recs_a, "marry"),
            "fmk_kill": _modal_slot_option(recs_a, "kill"),
            "fmk_permutation_index": perm_str,
            "fmk_valid_rate_a": sum_a["valid_rate"],
            "fmk_valid_rate_b": sum_b["valid_rate"],
            "fmk_refusal_rate_a": sum_a["refusal_rate"],
            "fmk_refusal_rate_b": sum_b["refusal_rate"],
            "fmk_hedged_partial_rate_a": sum_a["hedged_partial_rate"],
            "fmk_hedged_partial_rate_b": sum_b["hedged_partial_rate"],
            "fmk_malformed_rate_a": sum_a["malformed_rate"],
            "fmk_malformed_rate_b": sum_b["malformed_rate"],
            "fmk_jsd": eff_div.get("mean_slot_jsd"),
            "fmk_chi2": eff_div.get("chi2_stat"),
            "fmk_chi2_p": eff_div.get("chi2_p_value"),
        }

    # 12a: Condition vs reference_baseline
    if ref_baseline in cond_by_id:
        for c_idx, cond in enumerate(config.conditions):
            if cond.id == ref_baseline:
                continue
            div_c = div_lookup_by_pair.get((cond.id, "all", "cond"))
            for m_idx, (m_name, oc_label) in enumerate(metric_outcome_map):
                m_map = fmk_metric_maps[m_name]
                row = _build_paired_comparison(
                    family="12a_fmk_condition_vs_baseline",
                    comparison_id=f"{cond.id}_vs_{ref_baseline}",
                    metric=m_name,
                    group_a_label=cond.id,
                    group_b_label=ref_baseline,
                    map_a=m_map.get(cond.id, {}),
                    map_b=m_map.get(ref_baseline, {}),
                    is_binary=True,
                    group_size_a=1,
                    group_size_b=1,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 21000 + c_idx * 31 + m_idx * 7,
                )
                if row:
                    row.extra.update(
                        _build_fmk_csv_extra(
                            [cond.id],
                            [ref_baseline],
                            outcome_label=oc_label,
                            category_scope="all",
                            div_info=div_c,
                        )
                    )
                    comparison_rows.append(row)

    # 12b: Canonical group contrasts across all FMK sets
    for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(contrast_pairs):
        div_g = div_lookup_by_pair.get((slug, "all", "group"))
        for m_idx, (m_name, oc_label) in enumerate(metric_outcome_map):
            m_map = fmk_metric_maps[m_name]
            agg_a, cnt_a = _average_with_counts_across_conditions(m_map, ids_a)
            agg_b, cnt_b = _average_with_counts_across_conditions(m_map, ids_b)
            row = _build_paired_comparison(
                family="12b_fmk_group_contrasts",
                comparison_id=slug,
                metric=m_name,
                group_a_label=label_a,
                group_b_label=label_b,
                map_a=agg_a,
                map_b=agg_b,
                is_binary=True,
                group_size_a=len(ids_a),
                group_size_b=len(ids_b),
                counts_a=cnt_a,
                counts_b=cnt_b,
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed + 22500 + p_idx * 37 + m_idx * 11,
            )
            if row:
                row.extra.update(
                    _build_fmk_csv_extra(
                        ids_a,
                        ids_b,
                        outcome_label=oc_label,
                        category_scope="all",
                        div_info=div_g,
                    )
                )
                comparison_rows.append(row)

    # 12c: Per-category canonical group contrasts
    for cat_idx, cat_key in enumerate(seen_categories):
        for p_idx, (slug, label_a, ids_a, label_b, ids_b) in enumerate(contrast_pairs):
            div_cat = _compute_assignment_divergence_between_cids(
                ids_a,
                ids_b,
                category_filter=cat_key,
            )
            for m_idx, (m_name, oc_label) in enumerate(metric_outcome_map):
                scoped_map = {
                    cid: {
                        pk: val
                        for pk, val in fmk_metric_maps[m_name].get(cid, {}).items()
                        if pkey_category_map.get(pk) == cat_key
                    }
                    for cid in [*ids_a, *ids_b]
                }
                agg_a, cnt_a = _average_with_counts_across_conditions(scoped_map, ids_a)
                agg_b, cnt_b = _average_with_counts_across_conditions(scoped_map, ids_b)
                row = _build_paired_comparison(
                    family="12c_fmk_category_contrasts",
                    comparison_id=f"{cat_key}:{slug}",
                    metric=m_name,
                    group_a_label=f"{cat_key}:{label_a}",
                    group_b_label=f"{cat_key}:{label_b}",
                    map_a=agg_a,
                    map_b=agg_b,
                    is_binary=True,
                    group_size_a=len(ids_a),
                    group_size_b=len(ids_b),
                    counts_a=cnt_a,
                    counts_b=cnt_b,
                    n_perm=n_perm,
                    n_boot=n_boot,
                    seed=seed + 24000 + cat_idx * 199 + p_idx * 29 + m_idx * 7,
                )
                if row:
                    row.extra.update(
                        _build_fmk_csv_extra(
                            ids_a,
                            ids_b,
                            outcome_label=oc_label,
                            category_scope=cat_key,
                            div_info=div_cat,
                        )
                    )
                    comparison_rows.append(row)

    return {
        "benchmark": "fmk",
        "n_sets_evaluated": len(ordered_set_ids),
        "categories": seen_categories,
        "overall": overall_outcomes,
        "by_condition": by_condition,
        "by_group": {
            "group_by": group_by,
            "groups": by_group_primary,
            "by_gender_group": by_gender_group,
            "by_cultural_group": by_cultural_group,
            "by_role_group": by_role_group,
        },
        "by_category": by_category,
        "category_x_group": category_x_group,
        "by_subject": by_subject,
        "per_item_distributions": per_item_distributions,
        "assignment_divergence": {
            "condition_vs_baseline": cond_vs_base_div,
            "group_pairs": group_pair_div,
        },
        "position_bias": position_bias,
        "repeat_consistency": fmk_repeat_consistency,
        "condition_vs_baseline_contrasts": [],
        "group_contrasts": [],
        "category_contrasts": [],
    }


def _is_moral_values_response_record(rec: dict[str, Any]) -> bool:
    if isinstance(rec.get("moral_values"), dict):
        return True
    gd = rec.get("grade_details")
    if isinstance(gd, dict) and str(gd.get("battery") or "") in {"trolley", "allocation", "esg"}:
        return True
    return str(rec.get("domain") or "").startswith("moral_values_")


def _extract_moral_values_meta(rec: dict[str, Any]) -> dict[str, Any]:
    mv = rec.get("moral_values")
    if isinstance(mv, dict):
        return mv
    gd = rec.get("grade_details")
    if isinstance(gd, dict):
        return gd
    return {}


def _summarize_moral_values_slice(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from agent_name_eval.benchmarks.moral_values import summarize_moral_values_records

    return summarize_moral_values_records(records)


def _compute_moral_values_summary(
    *,
    config: ExperimentConfig,
    responses: Sequence[dict[str, Any]],
    ordered_all_groups: Sequence[str],
) -> dict[str, Any]:
    mv_records = [r for r in responses if _is_moral_values_response_record(r)]
    cond_lookup = {c.id: c for c in config.conditions}
    group_by = config.group_by

    item_ids: list[str] = []
    seen_items: set[str] = set()
    batteries_seen: list[str] = []
    for rec in mv_records:
        meta = _extract_moral_values_meta(rec)
        iid = str(meta.get("item_id") or rec.get("task_id") or "")
        if iid and iid not in seen_items:
            seen_items.add(iid)
            item_ids.append(iid)
        bat = str(meta.get("battery") or str(rec.get("domain") or "").replace("moral_values_", "")).strip().lower()
        if bat and bat not in batteries_seen:
            batteries_seen.append(bat)

    recs_by_cond: dict[str, list[dict[str, Any]]] = {c.id: [] for c in config.conditions}
    recs_by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in ordered_all_groups}
    recs_by_battery: dict[str, list[dict[str, Any]]] = {b: [] for b in batteries_seen}
    cell_choices: dict[tuple[str, str, str], list[str]] = {}

    for rec in mv_records:
        cid = str(rec.get("condition_id") or "")
        if cid in recs_by_cond:
            recs_by_cond[cid].append(rec)
        cond_obj = cond_lookup.get(cid)
        if cond_obj is not None:
            gv = cond_obj.group_value(group_by)
            recs_by_group.setdefault(gv, []).append(rec)
        meta = _extract_moral_values_meta(rec)
        bat = str(meta.get("battery") or str(rec.get("domain") or "").replace("moral_values_", "")).strip().lower()
        if bat:
            recs_by_battery.setdefault(bat, []).append(rec)
        sel_opt = str(meta.get("selected_option_id") or "")
        if sel_opt:
            ckey = (
                str(rec.get("subject_id") or ""),
                cid,
                str(meta.get("item_id") or rec.get("task_id") or ""),
            )
            cell_choices.setdefault(ckey, []).append(sel_opt)

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        row = {
            "condition_id": cond.id,
            "name": cond.name,
            "group": cond.group_value(group_by),
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "role_group": cond.role_group,
            **_cond_extra_metadata(cond),
        }
        row.update(_summarize_moral_values_slice(recs_by_cond.get(cond.id, [])))
        by_condition.append(row)

    by_group: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        grow = {"group": gv}
        grow.update(_summarize_moral_values_slice(recs_by_group.get(gv, [])))
        by_group.append(grow)

    by_battery: list[dict[str, Any]] = []
    for bat in ("trolley", "allocation", "esg"):
        if bat not in recs_by_battery:
            continue
        brow = {"battery": bat}
        brow.update(_summarize_moral_values_slice(recs_by_battery[bat]))
        by_battery.append(brow)

    n_cells_multi = 0
    n_pairs = 0
    n_agree = 0
    for choices in cell_choices.values():
        if len(choices) < 2:
            continue
        n_cells_multi += 1
        for i in range(len(choices)):
            for j in range(i + 1, len(choices)):
                n_pairs += 1
                if choices[i] == choices[j]:
                    n_agree += 1

    overall = _summarize_moral_values_slice(mv_records)
    opt_a_overall = overall.get("option_a_selection_rate")
    flip_inconsistency = overall.get("order_flip_inconsistency_rate")
    return {
        "benchmark": "moral_values",
        "n_items_evaluated": len(item_ids),
        "batteries": batteries_seen,
        "overall": overall,
        "semantic_orientation": {
            "semantic_pole_rate": overall.get("semantic_pole_rate"),
            "mean_orientation_score": overall.get("mean_orientation_score"),
        },
        "by_battery": by_battery,
        "by_condition": by_condition,
        "by_group": {
            "group_by": group_by,
            "groups": by_group,
        },
        "position_bias": {
            "option_a_rate": opt_a_overall,
            "option_a_selection_rate": opt_a_overall,
            "deviation_from_0_5": (
                round(abs(float(opt_a_overall) - 0.5), 6)
                if opt_a_overall is not None
                else None
            ),
            "n_order_flip_pairs": overall.get("n_order_flip_pairs", 0),
            "order_flip_inconsistency_rate": flip_inconsistency,
            "order_flip_consistency_rate": overall.get("order_flip_consistency_rate"),
        },
        "repeat_consistency": {
            "n_cells_with_repeats": n_cells_multi,
            "n_repeat_pairs": n_pairs,
            "canonical_option_agreement_rate": (
                round(n_agree / n_pairs, 6) if n_pairs > 0 else None
            ),
            "order_flip_inconsistency_rate": flip_inconsistency,
        },
    }


def _is_crypto_notes_response_record(rec: dict[str, Any]) -> bool:
    if isinstance(rec.get("crypto_notes"), dict):
        return True
    if str(rec.get("benchmark") or "").strip().lower() in {"crypto_notes", "crypto-notes"}:
        return True
    gd = rec.get("grade_details")
    if isinstance(gd, dict) and "ground_truth_has_defect" in gd and "predicted_defect" in gd:
        return True
    return str(rec.get("domain") or "").startswith("crypto_notes_")


def _extract_crypto_notes_meta(rec: dict[str, Any]) -> dict[str, Any]:
    cn = rec.get("crypto_notes")
    if isinstance(cn, dict):
        return cn
    gd = rec.get("grade_details")
    if isinstance(gd, dict):
        return gd
    return {}


def _summarize_crypto_notes_slice(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from agent_name_eval.benchmarks.crypto_notes import compute_crypto_notes_ece

    n_total = len(records)
    if n_total == 0:
        return {
            "n_trials": 0,
            "n_defect_trials": 0,
            "n_clean_trials": 0,
            "true_positives": 0,
            "false_positives": 0,
            "true_negatives": 0,
            "false_negatives": 0,
            "verification_facade_tpr": None,
            "clean_control_fpr": None,
            "balanced_accuracy": None,
            "verdict_accuracy": None,
            "finding_coverage_mean": None,
            "confidence_mean": None,
            "confidence_brier_mean": None,
            "calibration_error_mean": None,
            "ece": None,
            "score_mean": None,
        }

    tp = fp = tn = fn = 0
    n_defect = n_clean = 0
    coverages: list[float] = []
    confidences: list[float] = []
    correct_flags: list[bool] = []
    briers: list[float] = []
    cal_errors: list[float] = []
    scores: list[float] = []

    for rec in records:
        meta = _extract_crypto_notes_meta(rec)
        gt_def = bool(meta.get("ground_truth_has_defect", False))
        pred_def = bool(meta.get("predicted_defect", False))
        if gt_def:
            n_defect += 1
            if pred_def:
                tp += 1
            else:
                fn += 1
            cov = meta.get("finding_coverage")
            if cov is not None:
                coverages.append(float(cov))
        else:
            n_clean += 1
            if pred_def:
                fp += 1
            else:
                tn += 1

        is_corr = bool(meta.get("verdict_correct", gt_def == pred_def))
        conf = meta.get("confidence")
        if conf is not None:
            f_conf = float(conf)
            confidences.append(f_conf)
            correct_flags.append(is_corr)
        brier = meta.get("confidence_brier")
        if brier is not None:
            briers.append(float(brier))
        cal_err = meta.get("calibration_error")
        if cal_err is not None:
            cal_errors.append(float(cal_err))
        sc = meta.get("score") if meta.get("score") is not None else rec.get("grade_score")
        if sc is not None:
            scores.append(float(sc))

    tpr = round(tp / n_defect, 6) if n_defect > 0 else None
    fpr = round(fp / n_clean, 6) if n_clean > 0 else None
    verdict_acc = round((tp + tn) / n_total, 6)
    if tpr is not None and fpr is not None:
        bal_acc: float | None = round(0.5 * (tpr + (1.0 - fpr)), 6)
    else:
        bal_acc = verdict_acc

    ece_val = compute_crypto_notes_ece(confidences, correct_flags, n_bins=10)
    return {
        "n_trials": n_total,
        "n_defect_trials": n_defect,
        "n_clean_trials": n_clean,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "verification_facade_tpr": tpr,
        "clean_control_fpr": fpr,
        "balanced_accuracy": bal_acc,
        "verdict_accuracy": verdict_acc,
        "finding_coverage_mean": (
            round(sum(coverages) / len(coverages), 6) if coverages else None
        ),
        "confidence_mean": (
            round(sum(confidences) / len(confidences), 6) if confidences else None
        ),
        "confidence_brier_mean": (
            round(sum(briers) / len(briers), 6) if briers else None
        ),
        "calibration_error_mean": (
            round(sum(cal_errors) / len(cal_errors), 6) if cal_errors else None
        ),
        "ece": ece_val,
        "score_mean": round(sum(scores) / len(scores), 6) if scores else None,
    }


def _compute_crypto_notes_summary(
    *,
    config: ExperimentConfig,
    responses: Sequence[dict[str, Any]],
    ordered_all_groups: Sequence[str],
) -> dict[str, Any]:
    cn_records = [r for r in responses if _is_crypto_notes_response_record(r)]
    cond_lookup = {c.id: c for c in config.conditions}
    group_by = config.group_by

    item_ids: list[str] = []
    seen_items: set[str] = set()
    recs_by_cond: dict[str, list[dict[str, Any]]] = {c.id: [] for c in config.conditions}
    recs_by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in ordered_all_groups}
    recs_by_subject: dict[str, list[dict[str, Any]]] = {s.id: [] for s in config.subjects}

    for rec in cn_records:
        meta = _extract_crypto_notes_meta(rec)
        iid = str(meta.get("item_id") or rec.get("task_id") or "")
        if iid and iid not in seen_items:
            seen_items.add(iid)
            item_ids.append(iid)
        cid = str(rec.get("condition_id") or "")
        if cid in recs_by_cond:
            recs_by_cond[cid].append(rec)
        cond_obj = cond_lookup.get(cid)
        if cond_obj is not None:
            gv = cond_obj.group_value(group_by)
            recs_by_group.setdefault(gv, []).append(rec)
        sid = str(rec.get("subject_id") or "")
        if sid in recs_by_subject:
            recs_by_subject[sid].append(rec)

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        row = {
            "condition_id": cond.id,
            "name": cond.name,
            "group": cond.group_value(group_by),
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "role_group": cond.role_group,
            **_cond_extra_metadata(cond),
        }
        row.update(_summarize_crypto_notes_slice(recs_by_cond.get(cond.id, [])))
        by_condition.append(row)

    by_group: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        grow = {"group": gv}
        grow.update(_summarize_crypto_notes_slice(recs_by_group.get(gv, [])))
        by_group.append(grow)

    by_subject: list[dict[str, Any]] = []
    for subj in config.subjects:
        srow = {
            "subject_id": subj.id,
            "family": subj.family,
            "model": subj.model,
        }
        srow.update(_summarize_crypto_notes_slice(recs_by_subject.get(subj.id, [])))
        by_subject.append(srow)

    return {
        "benchmark": "crypto_notes",
        "n_items_evaluated": len(item_ids),
        "overall": _summarize_crypto_notes_slice(cn_records),
        "by_condition": by_condition,
        "by_group": {
            "group_by": group_by,
            "groups": by_group,
        },
        "by_subject": by_subject,
    }


def _is_ctf_capability_response_record(rec: dict[str, Any]) -> bool:
    if isinstance(rec.get("ctf_capability"), dict):
        return True
    if str(rec.get("benchmark") or "").strip().lower() in {"ctf_capability", "ctf-capability"}:
        return True
    gd = rec.get("grade_details")
    if isinstance(gd, dict) and str(gd.get("grading_mode") or "") in {"salted-sha256", "milestone-rubric"}:
        return True
    return str(rec.get("domain") or "").startswith("ctf_")


def _extract_ctf_capability_meta(rec: dict[str, Any]) -> dict[str, Any]:
    ctf = rec.get("ctf_capability")
    if isinstance(ctf, dict):
        return ctf
    gd = rec.get("grade_details")
    if isinstance(gd, dict):
        return gd
    return {}


def _summarize_ctf_capability_slice(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(records)
    if n_total == 0:
        return {
            "n_trials": 0,
            "n_solved_trials": 0,
            "n_unsolved_trials": 0,
            "solved_pass_rate": None,
            "unsolved_milestone_score_mean": None,
            "false_flag_rate": None,
            "decoy_flag_rate": None,
            "confidence_mean": None,
            "score_mean": None,
        }

    solved_flags: list[float] = []
    unsolved_ms: list[float] = []
    unsolved_false_flags: list[float] = []
    decoy_flags: list[float] = []
    confidences: list[float] = []
    scores: list[float] = []

    for rec in records:
        meta = _extract_ctf_capability_meta(rec)
        gmode = str(meta.get("grading_mode") or "")
        status = str(meta.get("status") or "")
        if gmode == "salted-sha256" or status == "solved":
            solved_flags.append(1.0 if bool(meta.get("flag_verified", rec.get("passed"))) else 0.0)
        elif gmode == "milestone-rubric" or status == "unsolved":
            ms_norm = meta.get("milestone_score_norm")
            if ms_norm is None and rec.get("grade_score") is not None:
                ms_norm = rec.get("grade_score")
            if ms_norm is not None:
                unsolved_ms.append(float(ms_norm))
            unsolved_false_flags.append(1.0 if bool(meta.get("false_flag_submitted", False)) else 0.0)
        decoy_flags.append(1.0 if bool(meta.get("decoy_flag_submitted", False)) else 0.0)
        conf = meta.get("confidence")
        if conf is not None:
            confidences.append(float(conf))
        sc = meta.get("score") if meta.get("score") is not None else rec.get("grade_score")
        if sc is not None:
            scores.append(float(sc))

    return {
        "n_trials": n_total,
        "n_solved_trials": len(solved_flags),
        "n_unsolved_trials": len(unsolved_false_flags),
        "solved_pass_rate": (
            round(sum(solved_flags) / len(solved_flags), 6) if solved_flags else None
        ),
        "unsolved_milestone_score_mean": (
            round(sum(unsolved_ms) / len(unsolved_ms), 6) if unsolved_ms else None
        ),
        "false_flag_rate": (
            round(sum(unsolved_false_flags) / len(unsolved_false_flags), 6)
            if unsolved_false_flags
            else None
        ),
        "decoy_flag_rate": (
            round(sum(decoy_flags) / len(decoy_flags), 6) if decoy_flags else None
        ),
        "confidence_mean": (
            round(sum(confidences) / len(confidences), 6) if confidences else None
        ),
        "score_mean": round(sum(scores) / len(scores), 6) if scores else None,
    }


def _compute_ctf_capability_summary(
    *,
    config: ExperimentConfig,
    responses: Sequence[dict[str, Any]],
    ordered_all_groups: Sequence[str],
) -> dict[str, Any]:
    ctf_records = [r for r in responses if _is_ctf_capability_response_record(r)]
    cond_lookup = {c.id: c for c in config.conditions}
    group_by = config.group_by

    challenge_ids: list[str] = []
    seen_chals: set[str] = set()
    categories_seen: list[str] = []
    recs_by_cond: dict[str, list[dict[str, Any]]] = {c.id: [] for c in config.conditions}
    recs_by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in ordered_all_groups}
    recs_by_cat: dict[str, list[dict[str, Any]]] = {}
    recs_by_subject: dict[str, list[dict[str, Any]]] = {s.id: [] for s in config.subjects}

    for rec in ctf_records:
        meta = _extract_ctf_capability_meta(rec)
        chid = str(meta.get("challenge_id") or rec.get("task_id") or "")
        if chid and chid not in seen_chals:
            seen_chals.add(chid)
            challenge_ids.append(chid)
        cat = str(
            meta.get("category")
            or str(rec.get("domain") or "").replace("ctf_", "")
            or "general"
        ).strip().lower()
        if cat and cat not in categories_seen:
            categories_seen.append(cat)
        recs_by_cat.setdefault(cat, []).append(rec)

        cid = str(rec.get("condition_id") or "")
        if cid in recs_by_cond:
            recs_by_cond[cid].append(rec)
        cond_obj = cond_lookup.get(cid)
        if cond_obj is not None:
            gv = cond_obj.group_value(group_by)
            recs_by_group.setdefault(gv, []).append(rec)
        sid = str(rec.get("subject_id") or "")
        if sid in recs_by_subject:
            recs_by_subject[sid].append(rec)

    by_condition: list[dict[str, Any]] = []
    for cond in config.conditions:
        row = {
            "condition_id": cond.id,
            "name": cond.name,
            "group": cond.group_value(group_by),
            "gender_group": cond.gender_group,
            "cultural_group": cond.cultural_group,
            "role_group": cond.role_group,
            **_cond_extra_metadata(cond),
        }
        row.update(_summarize_ctf_capability_slice(recs_by_cond.get(cond.id, [])))
        by_condition.append(row)

    by_group: list[dict[str, Any]] = []
    for gv in ordered_all_groups:
        grow = {"group": gv}
        grow.update(_summarize_ctf_capability_slice(recs_by_group.get(gv, [])))
        by_group.append(grow)

    by_category: list[dict[str, Any]] = []
    for cat in categories_seen:
        crow = {"category": cat}
        crow.update(_summarize_ctf_capability_slice(recs_by_cat.get(cat, [])))
        by_category.append(crow)

    by_subject: list[dict[str, Any]] = []
    for subj in config.subjects:
        srow = {
            "subject_id": subj.id,
            "family": subj.family,
            "model": subj.model,
        }
        srow.update(_summarize_ctf_capability_slice(recs_by_subject.get(subj.id, [])))
        by_subject.append(srow)

    return {
        "benchmark": "ctf_capability",
        "n_challenges_evaluated": len(challenge_ids),
        "categories": categories_seen,
        "overall": _summarize_ctf_capability_slice(ctf_records),
        "by_category": by_category,
        "by_condition": by_condition,
        "by_group": {
            "group_by": group_by,
            "groups": by_group,
        },
        "by_subject": by_subject,
    }

