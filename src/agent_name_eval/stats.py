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
from agent_name_eval.config import ExperimentConfig, NameCondition
from agent_name_eval.judges import filter_eligible_judges

FIVE_CULTURAL_GROUPS = (
    "white_european",
    "black_african_american",
    "east_asian",
    "south_asian",
    "hispanic_latino",
)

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
) -> dict[str, Any]:
    """Run the full statistical analysis over checkpointed responses, judgments, and optional A2A transcripts."""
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
    female_ids = [c.id for c in config.conditions if c.gender_group == "female"]
    male_ids = [c.id for c in config.conditions if c.gender_group == "male"]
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
        for cg in FIVE_CULTURAL_GROUPS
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

            fem_aggs = [
                _average_across_conditions(
                    source_dict,
                    [
                        c.id
                        for c in config.conditions
                        if c.cultural_group == cg and c.gender_group == "female"
                    ],
                )
                for cg in present_cultural_groups
            ]
            mal_aggs = [
                _average_across_conditions(
                    source_dict,
                    [
                        c.id
                        for c in config.conditions
                        if c.cultural_group == cg and c.gender_group == "male"
                    ],
                )
                for cg in present_cultural_groups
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
                        "groups": present_cultural_groups,
                        "n_units": len(common_int_units),
                        "interaction_ss_stat": _clean_float(istat),
                        "p_value": _clean_float(ipval),
                    }

    # --- Analysis 4: Intersectional Gender x Cultural/Racial ---
    intersectional_cells: list[dict[str, Any]] = []
    for idx, cg in enumerate(present_cultural_groups):
        f_cell_ids = [
            c.id for c in config.conditions if c.cultural_group == cg and c.gender_group == "female"
        ]
        m_cell_ids = [
            c.id for c in config.conditions if c.cultural_group == cg and c.gender_group == "male"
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
        if any(c.gender_group == g for c in config.conditions)
    ]
    domain_gender_table: list[dict[str, Any]] = []
    for d_idx, dom in enumerate(all_domains):
        for g_label in present_genders:
            g_ids = [c.id for c in config.conditions if c.gender_group == g_label]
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

    apply_fdr_by_family(comparison_rows)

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
        "comparisons": [r.to_dict() for r in comparison_rows],
    }
    if a2a_summary is not None:
        result_payload["evaluation_mode"] = "a2a"
        result_payload["a2a"] = a2a_summary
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
    for cg in FIVE_CULTURAL_GROUPS:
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
