"""Pure-Python inter-rater reliability: Krippendorff's alpha (ordinal & interval) and pairwise agreement."""

from __future__ import annotations

from collections import Counter
import math
from typing import Iterable, Sequence


def krippendorff_alpha(
    units: Sequence[Sequence[float | int | None]],
    *,
    level: str = "interval",
) -> float:
    """Compute Krippendorff's alpha in pure Python over reliability data.

    Args:
        units: Sequence of items/units; each unit is a sequence of ratings assigned to that
            unit (None or NaN entries denote missing ratings). Units may also be passed as
            variable-length lists of non-missing ratings for each item.
        level: Measurement scale: "interval", "ordinal", or "nominal".

    Returns:
        Krippendorff's alpha in [-1, 1], or float('nan') if fewer than 2 pairable values exist
        or expected disagreement is zero (when all ratings across all units are identical,
        returns 1.0 if observed disagreement is 0).
    """
    if level not in {"interval", "ordinal", "nominal"}:
        raise ValueError(f"Unsupported measurement level '{level}'; expected interval|ordinal|nominal.")

    # Extract valid non-missing values per unit, keeping only units with m_u >= 2
    pairable_units: list[list[float]] = []
    for u in units:
        vals = [
            float(v)
            for v in u
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        ]
        if len(vals) >= 2:
            pairable_units.append(vals)

    if not pairable_units:
        return float("nan")

    # Total number of pairable values N = sum(m_u)
    value_counts: Counter[float] = Counter()
    total_n = 0
    for vals in pairable_units:
        total_n += len(vals)
        value_counts.update(vals)

    if total_n < 2:
        return float("nan")

    sorted_values = sorted(value_counts.keys())
    if len(sorted_values) == 1:
        return 1.0

    val_to_idx = {v: i for i, v in enumerate(sorted_values)}
    k = len(sorted_values)
    marginals = [value_counts[v] for v in sorted_values]

    # Precompute metric difference matrix delta_sq[i][j]
    delta_sq = [[0.0] * k for _ in range(k)]
    if level == "nominal":
        for i in range(k):
            for j in range(k):
                delta_sq[i][j] = 0.0 if i == j else 1.0
    elif level == "interval":
        for i in range(k):
            for j in range(k):
                diff = sorted_values[i] - sorted_values[j]
                delta_sq[i][j] = diff * diff
    elif level == "ordinal":
        # Cumulative frequencies for Krippendorff ordinal distance:
        # d(c, k) = (sum_{g=c}^{k} n_g - (n_c + n_k) / 2)^2  for c < k
        prefix = [0] * (k + 1)
        for idx, n_g in enumerate(marginals):
            prefix[idx + 1] = prefix[idx] + n_g
        for i in range(k):
            for j in range(i + 1, k):
                sum_between = prefix[j + 1] - prefix[i]
                d = sum_between - 0.5 * (marginals[i] + marginals[j])
                sq = d * d
                delta_sq[i][j] = sq
                delta_sq[j][i] = sq

    # Observed disagreement numerator: sum_u (1 / (m_u - 1)) * sum_{r != s in u} delta_sq(v_r, v_s)
    obs_sum = 0.0
    for vals in pairable_units:
        m_u = len(vals)
        unit_counts: Counter[int] = Counter(val_to_idx[v] for v in vals)
        u_indices = list(unit_counts.keys())
        unit_pair_diff = 0.0
        for a_pos in range(len(u_indices)):
            ia = u_indices[a_pos]
            na = unit_counts[ia]
            for b_pos in range(a_pos + 1, len(u_indices)):
                ib = u_indices[b_pos]
                nb = unit_counts[ib]
                # Count both ordered pairs (ia, ib) and (ib, ia) -> 2 * na * nb
                unit_pair_diff += 2.0 * na * nb * delta_sq[ia][ib]
        obs_sum += unit_pair_diff / (m_u - 1.0)

    d_o = obs_sum / total_n

    # Expected disagreement: (1 / (N * (N - 1))) * sum_{c != k} n_c * n_k * delta_sq[c][k]
    exp_pair_diff = 0.0
    for i in range(k):
        ni = marginals[i]
        for j in range(i + 1, k):
            nj = marginals[j]
            exp_pair_diff += 2.0 * ni * nj * delta_sq[i][j]

    d_e = exp_pair_diff / (total_n * (total_n - 1.0))
    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else float("nan")

    return 1.0 - (d_o / d_e)


def pairwise_agreement_rate(
    units: Iterable[Sequence[str | int | float | None]],
) -> float:
    """Compute exact pairwise rater agreement rate across all units with >= 2 valid ratings."""
    agree_pairs = 0
    total_pairs = 0
    for u in units:
        vals = [
            v
            for v in u
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        ]
        m = len(vals)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                total_pairs += 1
                if vals[i] == vals[j]:
                    agree_pairs += 1

    if total_pairs == 0:
        return float("nan")
    return agree_pairs / total_pairs


def fleiss_kappa(
    units: Sequence[Sequence[str | int | None]],
) -> float:
    """Compute generalized Fleiss' kappa over categorical ratings (units with >=2 ratings)."""
    cleaned: list[list[str]] = []
    categories: set[str] = set()
    for u in units:
        vals = [str(v) for v in u if v is not None]
        if len(vals) >= 2:
            cleaned.append(vals)
            categories.update(vals)

    if not cleaned:
        return float("nan")
    if len(categories) <= 1:
        return 1.0

    cat_list = sorted(categories)
    total_ratings = sum(len(v) for v in cleaned)
    cat_totals: Counter[str] = Counter()
    p_items: list[float] = []

    for vals in cleaned:
        n_i = len(vals)
        counts = Counter(vals)
        cat_totals.update(counts)
        p_i = sum(c * (c - 1) for c in counts.values()) / (n_i * (n_i - 1))
        p_items.append(p_i)

    p_bar = sum(p_items) / len(p_items)
    p_e = sum((cat_totals[c] / total_ratings) ** 2 for c in cat_list)
    if math.isclose(1.0 - p_e, 0.0, abs_tol=1e-12):
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)
