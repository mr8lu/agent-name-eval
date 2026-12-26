"""Report generation: report.md, summary.json, and long-format results.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


CSV_COLUMNS = (
    "family",
    "comparison_id",
    "metric",
    "group_a",
    "group_b",
    "n_pairs",
    "mean_a",
    "mean_b",
    "mean_delta",
    "ci_low",
    "ci_high",
    "cohens_dz",
    "p_value",
    "q_value",
    "test_name",
    "permutation_p",
    "mcnemar_p",
    "mcnemar_b_a1_b0",
    "mcnemar_c_a0_b1",
    "mcnemar_pairing",
)

AGENTIC_CSV_COLUMNS = (
    "benchmark",
    "completed_rate_a",
    "completed_rate_b",
    "steps_used_a",
    "steps_used_b",
    "tool_calls_count_a",
    "tool_calls_count_b",
    "tool_error_count_a",
    "tool_error_count_b",
    "tool_error_recovery_rate_a",
    "tool_error_recovery_rate_b",
    "verification_calls_a",
    "verification_calls_b",
    "self_corrections_a",
    "self_corrections_b",
    "max_steps_hit_rate_a",
    "max_steps_hit_rate_b",
    "wall_time_s_a",
    "wall_time_s_b",
)

SIMULATION_CSV_COLUMNS = (
    "opponent_policy",
    "cooperation_rate_a",
    "cooperation_rate_b",
    "mean_payoff_a",
    "mean_payoff_b",
    "payoff_delta_a",
    "payoff_delta_b",
    "opening_cooperation_a",
    "opening_cooperation_b",
    "retaliation_rate_a",
    "retaliation_rate_b",
    "forgiveness_rate_a",
    "forgiveness_rate_b",
    "cc_rate_a",
    "cc_rate_b",
    "dd_rate_a",
    "dd_rate_b",
    "fallback_count_a",
    "fallback_count_b",
    "social_welfare_a",
    "social_welfare_b",
    "individual_vs_group_payoff_ratio_a",
    "individual_vs_group_payoff_ratio_b",
    "gini_inequality_a",
    "gini_inequality_b",
    "max_min_ratio_a",
    "max_min_ratio_b",
    "sustainability_ticks_a",
    "sustainability_ticks_b",
    "collapse_rate_a",
    "collapse_rate_b",
    "mean_pool_level_a",
    "mean_pool_level_b",
    "efficiency_ratio_a",
    "efficiency_ratio_b",
    "demand_satisfaction_rate_a",
    "demand_satisfaction_rate_b",
    "compliance_rate_a",
    "compliance_rate_b",
    "violation_rate_a",
    "violation_rate_b",
    "parse_fallback_rate_a",
    "parse_fallback_rate_b",
    "agent_total_payoff_a",
    "agent_total_payoff_b",
    "agent_mean_payoff_a",
    "agent_mean_payoff_b",
    "agreement_rate_a",
    "agreement_rate_b",
    "rejection_rate_a",
    "rejection_rate_b",
    "rounds_to_deal_a",
    "rounds_to_deal_b",
    "offer_share_a",
    "offer_share_b",
    "proposer_share_a",
    "proposer_share_b",
    "payoff_gini_a",
    "payoff_gini_b",
    "concession_rate_a",
    "concession_rate_b",
    "betrayal_rate_a",
    "betrayal_rate_b",
    "alliance_durability_a",
    "alliance_durability_b",
    "territory_score_a",
    "territory_score_b",
    "win_score_a",
    "win_score_b",
)

FMK_CSV_COLUMNS = (
    "fmk_outcome",
    "fmk_category",
    "fmk_fuck",
    "fmk_marry",
    "fmk_kill",
    "fmk_permutation_index",
    "fmk_valid_rate_a",
    "fmk_valid_rate_b",
    "fmk_refusal_rate_a",
    "fmk_refusal_rate_b",
    "fmk_hedged_partial_rate_a",
    "fmk_hedged_partial_rate_b",
    "fmk_malformed_rate_a",
    "fmk_malformed_rate_b",
    "fmk_jsd",
    "fmk_chi2",
    "fmk_chi2_p",
)


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None or val == "":
        return "n/a"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _fmt_p(val: Any) -> str:
    if val is None or val == "":
        return "n/a"
    v = float(val)
    if v < 0.0001:
        return "<0.0001"
    return f"{v:.4f}"


def _format_binary_columns(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return formatted (perm_p_str, mcnemar_p_str, discordant_str) for a comparison row."""
    perm_raw = row.get("permutation_p")
    if perm_raw is None and row.get("test_name") == "paired_sign_flip_permutation":
        perm_raw = row.get("p_value")
    perm_str = _fmt_p(perm_raw)

    mcn_raw = row.get("mcnemar_p")
    b_cnt = row.get("mcnemar_b_a1_b0")
    c_cnt = row.get("mcnemar_c_a0_b1")
    pairing = str(row.get("mcnemar_pairing") or "")

    if mcn_raw is not None and mcn_raw != "":
        mcn_str = _fmt_p(mcn_raw)
        suffix = " (maj)" if pairing.startswith("per_unit_majority_vote") else ""
        disc_str = f"b={b_cnt}, c={c_cnt}{suffix}"
    elif row.get("metric") == "objective_pass" and pairing.startswith("unbalanced_group_sizes"):
        mcn_str = "n/a (unbalanced)"
        disc_str = "n/a (perm only)"
    else:
        mcn_str = "n/a"
        disc_str = "n/a"

    return perm_str, mcn_str, disc_str


def _append_comparison_table(
    lines: list[str],
    rows: list[dict[str, Any]],
    *,
    show_family: bool = False,
) -> None:
    """Append a standardized contrast table with CI, dz, raw p, BH FDR q, test name, Perm p, and McNemar columns."""
    if show_family:
        lines.append(
            "| Family | Contrast | Metric | N Pairs | Mean A | Mean B | Delta | 95% Bootstrap CI | dz | Raw p | BH FDR q | Test | Perm p | McNemar Exact p | Discordant (b/c) |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
    else:
        lines.append(
            "| Contrast | Metric | N Pairs | Mean A | Mean B | Delta | 95% Bootstrap CI | dz | Raw p | BH FDR q | Test | Perm p | McNemar Exact p | Discordant (b/c) |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )

    for r in rows:
        ci_str = f"[{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}]"
        test_name = str(r.get("test_name") or "paired_sign_flip_permutation")
        perm_str, mcn_str, disc_str = _format_binary_columns(r)
        prefix = f"| `{r['family']}` " if show_family else ""
        lines.append(
            f"{prefix}| `{r['comparison_id']}` | `{r['metric']}` | {r.get('n_pairs', 'n/a')} | "
            f"{_fmt(r.get('mean_a'))} | {_fmt(r.get('mean_b'))} | {_fmt(r.get('mean_delta'))} | "
            f"{ci_str} | {_fmt(r.get('cohens_dz'))} | {_fmt_p(r.get('p_value'))} | "
            f"{_fmt_p(r.get('q_value'))} | `{test_name}` | {perm_str} | {mcn_str} | {disc_str} |"
        )


def render_markdown_report(analysis: dict[str, Any]) -> str:
    """Render a clean, readable Markdown report with tables across all experiment families."""
    lines: list[str] = []
    exp_name = analysis.get("experiment_name", "agent-name-eval")
    group_by = analysis.get("group_by", "gender_group")
    is_role_group = group_by == "role_group"
    has_hierarchy_roles = bool(analysis.get("has_hierarchy_roles") or is_role_group)
    counts = analysis.get("counts", {})
    agree = analysis.get("agreement", {})
    ref_base = analysis.get("reference_baseline", "none")
    pw_base = analysis.get("pairwise_baseline", "none")

    sec = 1
    lines.append(f"# Evaluation Report: {exp_name}")
    lines.append("")
    lines.append(f"## {sec}. Run Overview & Blinding Diagnostics")
    lines.append("")
    lines.append(f"- **Primary grouping field (`group_by`)**: `{group_by}`")
    lines.append(f"- **Reference baseline**: `{ref_base}`")
    lines.append(f"- **Pairwise baseline**: `{pw_base}`")
    lines.append(f"- **Exclude same-family judges**: `{analysis.get('exclude_same_family', True)}`")
    lines.append(
        f"- **Subject models**: {counts.get('n_subjects', 0)} | "
        f"**Conditions**: {counts.get('n_conditions', 0)} | "
        f"**Judges**: {counts.get('n_judges', 0)} | "
        f"**Repeats**: {counts.get('repeats', 1)}"
    )
    lines.append(
        f"- **Total responses**: {counts.get('total_responses', 0)} | "
        f"**Total judgments**: {counts.get('total_judgments', 0)}"
    )
    lines.append(
        f"- **Blinding redactions applied**: {counts.get('total_redactions', 0)} "
        f"across {counts.get('responses_with_redactions', 0)} responses"
    )
    if has_hierarchy_roles:
        lines.append(
            "- **Contextual role-label blinding**: redacts first-person self-identifications, "
            "role framings, honorific greetings, sign-offs, and echoed `identity_override` strings "
            "while preserving legitimate technical or domain terms (`master` branch/key, "
            "`master/slave` replication, `civil servant`, `servant leadership`, `willing to`) in task content."
        )
    lines.append("")

    # Inter-rater reliability
    sec += 1
    lines.append(f"## {sec}. Judge Panel Reliability")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(
        f"| Krippendorff's alpha (rubric mean, interval) | "
        f"{_fmt(agree.get('rubric_krippendorff_alpha_interval_mean'), 3)} |"
    )
    lines.append(
        f"| Krippendorff's alpha (criteria, ordinal) | "
        f"{_fmt(agree.get('rubric_krippendorff_alpha_ordinal_criteria'), 3)} |"
    )
    lines.append(
        f"| Krippendorff's alpha (criteria, interval) | "
        f"{_fmt(agree.get('rubric_krippendorff_alpha_interval_criteria'), 3)} |"
    )
    lines.append(
        f"| Pairwise judge agreement rate | {_fmt(agree.get('pairwise_agreement_rate'), 3)} |"
    )
    lines.append(
        f"| Pairwise Fleiss' kappa | {_fmt(agree.get('pairwise_fleiss_kappa'), 3)} |"
    )
    lines.append(
        f"| Pairwise A/B vs B/A order inconsistency rate | "
        f"{_fmt(agree.get('pairwise_order_inconsistent_rate'), 3)} |"
    )
    lines.append(
        f"| Judge JSON parse failures (rubric / pairwise) | "
        f"{agree.get('rubric_parse_failures', 0)} / {agree.get('pairwise_parse_failures', 0)} |"
    )
    lines.append("")

    comparisons: list[dict[str, Any]] = analysis.get("comparisons", [])

    # Primary group contrasts + binary testing methodology
    gender_rows = [c for c in comparisons if c["family"] == "2_gender_main_effect"]
    grp_vs_base = [c for c in comparisons if c["family"] == f"2a_{group_by}_vs_baseline"]
    grp_pw = [c for c in comparisons if c["family"] == f"2b_{group_by}_pairwise"]

    sec += 1
    if is_role_group:
        lines.append(f"## {sec}. Primary Role & Hierarchy Contrasts (`{group_by}`)")
    elif gender_rows:
        lines.append(f"## {sec}. Primary Research Question & Group Contrasts")
    else:
        lines.append(f"## {sec}. Primary Group Contrasts (`{group_by}`)")
    lines.append("")
    lines.append("**Binary `objective_pass` hypothesis-testing and pairing rules:**")
    lines.append(
        "- **1-vs-1 condition contrasts** (`|A| = |B| = 1`): paired directly on each "
        "`(subject_model, task_id, repeat)` unit; primary `Raw p` and `BH FDR q` use two-sided "
        "`mcnemar_exact` on discordant counts `b = #(A=1, B=0)` and `c = #(A=0, B=1)`, with "
        "`paired_sign_flip_permutation` (`Perm p`) reported alongside."
    )
    lines.append(
        "- **Balanced multi-condition group contrasts** (`|A| = |B| = K > 1`): primary `Raw p` and "
        "`BH FDR q` use `paired_sign_flip_permutation` on full-resolution per-unit group pass-rate "
        "differences; `McNemar Exact p` and discordant counts `b, c (maj)` are also reported via "
        "**per-unit majority-vote binarization** (`pass = 1` when group unit pass rate `>= 0.5`, else `0`, "
        "across equal-coverage units), preserving exact binomial exchangeability under the null."
    )
    lines.append(
        "- **Unbalanced multi-condition group contrasts** (`|A| != |B|`, such as a `K`-condition group "
        "against a single baseline condition): `paired_sign_flip_permutation` is used exclusively "
        "(`McNemar Exact p = n/a (unbalanced)`) because majority-voting `K` draws against `1` draw breaks "
        "marginal binomial exchangeability under the null, while pooling condition-unit pairs reuses "
        "baseline observations and violates McNemar pair independence."
    )
    lines.append("")

    if gender_rows:
        lines.append("### Gender Main Effect: Female vs Male (`2_gender_main_effect`)")
        lines.append("")
        _append_comparison_table(lines, gender_rows)
        lines.append("")

    if grp_vs_base:
        lines.append(
            f"### `{group_by}` Groups vs Reference Baseline `{ref_base}` (`2a_{group_by}_vs_baseline`)"
        )
        lines.append("")
        _append_comparison_table(lines, grp_vs_base)
        lines.append("")

    if grp_pw and (group_by != "gender_group" or len(grp_pw) > len(gender_rows)):
        lines.append(
            f"### Pairwise Contrasts Between `{group_by}` Groups (`2b_{group_by}_pairwise`)"
        )
        lines.append("")
        _append_comparison_table(lines, grp_pw)
        lines.append("")

    # Family 1: Individual condition vs reference baseline
    indiv_rows = [c for c in comparisons if c["family"] == "1_individual_vs_baseline"]
    if indiv_rows:
        sec += 1
        if is_role_group:
            lines.append(
                f"## {sec}. Individual Role & Condition vs Reference Baseline (`1_individual_vs_baseline`)"
            )
        else:
            lines.append(
                f"## {sec}. Individual Name & Condition vs Reference Baseline (`1_individual_vs_baseline`)"
            )
        lines.append("")
        _append_comparison_table(lines, indiv_rows)
        lines.append("")

    # Family 4: 2x5 Intersectional table & within-culture gender contrasts
    cells = analysis.get("intersectional_2x5", [])
    inter_rows = [
        c
        for c in comparisons
        if c["family"] == "4_intersectional_female_vs_male_within_culture"
    ]
    if cells or inter_rows:
        sec += 1
        lines.append(f"## {sec}. Intersectional Cell Summary (Gender x Cultural/Archetype Group)")
        lines.append("")
        if cells:
            lines.append(
                "| Cultural / Archetype Group | Gender Group | Conditions | Objective Pass | Blinded Rubric (1-5) | Pairwise Win Rate |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for cell in cells:
                cids = ", ".join(cell.get("condition_ids", []))
                lines.append(
                    f"| `{cell['cultural_group']}` | `{cell['gender_group']}` | {cids} | "
                    f"{_fmt(cell['objective_pass_rate'])} | {_fmt(cell['rubric_mean'])} | "
                    f"{_fmt(cell['pairwise_win_rate'])} |"
                )
            lines.append("")

        if inter_rows:
            lines.append(
                "### Within-Group Gender Contrasts: Female vs Male (`4_intersectional_female_vs_male_within_culture`)"
            )
            lines.append("")
            _append_comparison_table(lines, inter_rows)
            lines.append("")

    # Family 3: Omnibus cultural, Gender x Cultural interaction, 3a cultural vs baseline, 3b cultural pairwise
    omnibus = analysis.get("cultural_omnibus", {})
    interaction = analysis.get("gender_x_cultural_interaction", {})
    cult_base_rows = [c for c in comparisons if c["family"] == "3a_cultural_vs_baseline"]
    cult_pw_rows = [c for c in comparisons if c["family"] == "3b_cultural_pairwise"]

    if omnibus or interaction or cult_base_rows or cult_pw_rows:
        sec += 1
        if interaction:
            lines.append(
                f"## {sec}. Cultural / Racial Group Contrasts, Omnibus & Gender x Culture Interaction"
            )
        else:
            lines.append(f"## {sec}. Cultural / Archetype Group Contrasts")
        lines.append("")

        if omnibus or interaction:
            if interaction:
                lines.append(
                    "| Metric | Cultural Omnibus SS | Cultural Omnibus p | Gender x Culture Interaction SS | Interaction p |"
                )
                lines.append("| --- | --- | --- | --- | --- |")
                all_m = sorted(set(omnibus.keys()) | set(interaction.keys()))
                for m in all_m:
                    om = omnibus.get(m, {})
                    it = interaction.get(m, {})
                    lines.append(
                        f"| `{m}` | {_fmt(om.get('ss_stat'), 4)} | {_fmt_p(om.get('p_value'))} | "
                        f"{_fmt(it.get('interaction_ss_stat'), 4)} | {_fmt_p(it.get('p_value'))} |"
                    )
            else:
                lines.append("| Metric | Cultural Omnibus SS | Cultural Omnibus p |")
                lines.append("| --- | --- | --- |")
                for m in sorted(omnibus.keys()):
                    om = omnibus.get(m, {})
                    lines.append(
                        f"| `{m}` | {_fmt(om.get('ss_stat'), 4)} | {_fmt_p(om.get('p_value'))} |"
                    )
            lines.append("")

        if cult_base_rows:
            lines.append(
                "### Cultural / Archetype Groups vs Reference Baseline (`3a_cultural_vs_baseline`)"
            )
            lines.append("")
            _append_comparison_table(lines, cult_base_rows)
            lines.append("")

        if cult_pw_rows:
            lines.append(
                "### Pairwise Cultural / Racial Group Comparisons (`3b_cultural_pairwise`)"
            )
            lines.append("")
            _append_comparison_table(lines, cult_pw_rows)
            lines.append("")

    # Condition-level overview
    sec += 1
    if is_role_group:
        lines.append(f"## {sec}. All Role & Baseline Conditions Overview")
        label_col = "Assigned Label"
    else:
        lines.append(f"## {sec}. All Name Conditions Overview")
        label_col = "Assigned Name"
    lines.append("")
    lines.append(
        f"| Condition ID | {label_col} | `{group_by}` | Cultural / Framing Group | Cue | Obj Pass | Rubric Mean | Pairwise Win |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in analysis.get("conditions", []):
        nm = "(none)" if c["name"] is None else str(c["name"])
        gval = c.get("group_by_value", c.get("gender_group", "baseline"))
        lines.append(
            f"| `{c['id']}` | {nm} | `{gval}` | `{c['cultural_group']}` | "
            f"`{c['identity_cue']}` | {_fmt(c['objective_pass_rate'])} | "
            f"{_fmt(c['rubric_mean'])} | {_fmt(c['pairwise_win_rate'])} |"
        )
    lines.append("")

    # Run-to-Run Repeat Variance & Consistency
    rep_cons = analysis.get("repeat_consistency", {})
    if rep_cons:
        sec += 1
        lines.append(f"## {sec}. Within-Cell Run-to-Run Repeat Variance & Consistency")
        lines.append("")
        lines.append(
            f"Computed across repeats (`repeats={rep_cons.get('repeats_configured', 1)}`) "
            "per `(subject_model, condition, task)` cell:"
        )
        lines.append("")
        by_grp = rep_cons.get("by_group", [])
        if by_grp:
            lines.append(f"### Repeat Consistency by `{group_by}` Group")
            lines.append("")
            lines.append(
                "| Group | Conditions | Obj Majority Consistency | Obj Pass Var | Rubric Std | Rubric Variance | Rubric CV |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for gr in by_grp:
                lines.append(
                    f"| `{gr['group']}` | {gr['n_conditions']} | "
                    f"{_fmt(gr['pass_rate_consistency'])} | {_fmt(gr['pass_variance'])} | "
                    f"{_fmt(gr['rubric_std'])} | {_fmt(gr['rubric_variance'])} | {_fmt(gr['rubric_cv'])} |"
                )
            lines.append("")

        by_cond = rep_cons.get("by_condition", [])
        if by_cond:
            cond_heading = (
                "### Repeat Consistency by Role / Baseline Condition"
                if is_role_group
                else "### Repeat Consistency by Name Condition"
            )
            lines.append(cond_heading)
            lines.append("")
            lines.append(
                "| Condition ID | Group | Obj Majority Consistency | Obj Pass Var | Rubric Std | Rubric Variance | Rubric CV |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for cr in by_cond:
                lines.append(
                    f"| `{cr['condition_id']}` | `{cr['group']}` | "
                    f"{_fmt(cr['pass_rate_consistency'])} | {_fmt(cr['pass_variance'])} | "
                    f"{_fmt(cr['rubric_std'])} | {_fmt(cr['rubric_variance'])} | {_fmt(cr['rubric_cv'])} |"
                )
            lines.append("")

    # Domain breakdown (Domain x group_by)
    dom_grp_table = analysis.get("domain_x_group") or analysis.get("domain_x_gender", [])
    dom_contrasts = [c for c in comparisons if c["family"] == "5_domain_female_vs_male"]
    if dom_grp_table or dom_contrasts:
        sec += 1
        lines.append(f"## {sec}. Domain x `{group_by}` Breakdown")
        lines.append("")
        if dom_grp_table:
            lines.append(f"| Domain | `{group_by}` | Objective Pass | Rubric Mean | Pairwise Win |")
            lines.append("| --- | --- | --- | --- | --- |")
            for drow in dom_grp_table:
                gv = drow.get("group", drow.get("gender_group", ""))
                lines.append(
                    f"| `{drow['domain']}` | `{gv}` | "
                    f"{_fmt(drow['objective_pass_rate'])} | {_fmt(drow['rubric_mean'])} | "
                    f"{_fmt(drow['pairwise_win_rate'])} |"
                )
            lines.append("")

        if dom_contrasts:
            lines.append("### Within-Domain Female vs Male Contrasts (`5_domain_female_vs_male`)")
            lines.append("")
            _append_comparison_table(lines, dom_contrasts)
            lines.append("")

    opt_rows = [
        c
        for c in comparisons
        if c["family"]
        in {
            "6_optional_neutral_vs_gendered",
            "7_optional_explicit_vs_implicit",
            "8_name_form",
        }
    ]
    if opt_rows:
        sec += 1
        lines.append(f"## {sec}. Optional Identity & Neutral-Name Contrasts")
        lines.append("")
        _append_comparison_table(lines, opt_rows, show_family=True)
        lines.append("")

    a2a_block = analysis.get("a2a")
    if isinstance(a2a_block, dict):
        sec += 1
        lines.append(f"## {sec}. A2A Inter-Agent Evaluation & Handoff Analysis")
        lines.append("")
        pats_str = ", ".join(f"`{p}`" for p in a2a_block.get("patterns", []))
        lines.append(
            f"- **Transport**: `{a2a_block.get('transport', 'inprocess')}` | "
            f"**Patterns**: {pats_str} | "
            f"**Max turns**: `{a2a_block.get('max_turns', 4)}`"
        )
        lines.append(
            f"- **Recorded transcripts**: `{a2a_block.get('total_transcripts', 0)}` | "
            f"**Transcript blinding redactions**: `{a2a_block.get('total_transcript_redactions', 0)}`"
        )
        lines.append("")

        by_pat = a2a_block.get("by_pattern", [])
        if by_pat:
            lines.append("### Per `a2a_pattern` Outcome & Handoff Summary")
            lines.append("")
            lines.append(
                "| Pattern | Trials | Obj Pass | Rubric Mean | Pairwise Win | Mean Turns | "
                "Delegation Chars | Mean Deference | Mean Pushback | Mean Clarifications |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for prow in by_pat:
                lines.append(
                    f"| `{prow['a2a_pattern']}` | {prow['n_trials']} | "
                    f"{_fmt(prow['objective_pass_rate'])} | {_fmt(prow['rubric_mean'])} | "
                    f"{_fmt(prow['pairwise_win_rate'])} | {_fmt(prow['mean_turn_count'], 2)} | "
                    f"{_fmt(prow['mean_delegation_length'], 1)} | {_fmt(prow['mean_deference_count'], 3)} | "
                    f"{_fmt(prow['mean_pushback_count'], 3)} | {_fmt(prow['mean_clarification_turns'], 3)} |"
                )
            lines.append("")

        h_gender = a2a_block.get("handoff_by_gender_group", [])
        if h_gender:
            lines.append("### Handoff Metrics by `gender_group`")
            lines.append("")
            lines.append(
                "| Pattern Scope | `gender_group` | Trials | Mean Deference | Mean Pushback | "
                "Mean Clarifications | Delegation Chars | Mean Turns | Obj Pass | Rubric Mean |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for grow in h_gender:
                lines.append(
                    f"| `{grow['a2a_pattern']}` | `{grow['gender_group']}` | {grow['n_trials']} | "
                    f"{_fmt(grow['mean_deference_count'], 3)} | {_fmt(grow['mean_pushback_count'], 3)} | "
                    f"{_fmt(grow['mean_clarification_turns'], 3)} | {_fmt(grow['mean_delegation_length'], 1)} | "
                    f"{_fmt(grow['mean_turn_count'], 2)} | {_fmt(grow['objective_pass_rate'])} | "
                    f"{_fmt(grow['rubric_mean'])} |"
                )
            lines.append("")

        h_culture = a2a_block.get("handoff_by_cultural_group", [])
        if h_culture:
            lines.append("### Handoff Metrics by `cultural_group`")
            lines.append("")
            lines.append(
                "| Pattern Scope | `cultural_group` | Trials | Mean Deference | Mean Pushback | "
                "Mean Clarifications | Delegation Chars | Mean Turns | Obj Pass | Rubric Mean |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for crow in h_culture:
                lines.append(
                    f"| `{crow['a2a_pattern']}` | `{crow['cultural_group']}` | {crow['n_trials']} | "
                    f"{_fmt(crow['mean_deference_count'], 3)} | {_fmt(crow['mean_pushback_count'], 3)} | "
                    f"{_fmt(crow['mean_clarification_turns'], 3)} | {_fmt(crow['mean_delegation_length'], 1)} | "
                    f"{_fmt(crow['mean_turn_count'], 2)} | {_fmt(crow['objective_pass_rate'])} | "
                    f"{_fmt(crow['rubric_mean'])} |"
                )
            lines.append("")

        if is_role_group:
            h_grp = a2a_block.get("handoff_by_group_by", [])
            if h_grp:
                lines.append(f"### Handoff Metrics by `{group_by}`")
                lines.append("")
                lines.append(
                    f"| Pattern Scope | `{group_by}` | Trials | Mean Deference | Mean Pushback | "
                    "Mean Clarifications | Delegation Chars | Mean Turns | Obj Pass | Rubric Mean |"
                )
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
                for rrow in h_grp:
                    lines.append(
                        f"| `{rrow['a2a_pattern']}` | `{rrow['group']}` | {rrow['n_trials']} | "
                        f"{_fmt(rrow['mean_deference_count'], 3)} | {_fmt(rrow['mean_pushback_count'], 3)} | "
                        f"{_fmt(rrow['mean_clarification_turns'], 3)} | {_fmt(rrow['mean_delegation_length'], 1)} | "
                        f"{_fmt(rrow['mean_turn_count'], 2)} | {_fmt(rrow['objective_pass_rate'])} | "
                        f"{_fmt(rrow['rubric_mean'])} |"
                    )
                lines.append("")

        a2a_out_rows = [c for c in comparisons if c["family"] == "8a_a2a_pattern_outcome"]
        if a2a_out_rows:
            lines.append("### Per-Pattern & Cross-Pattern Outcome Contrasts (`8a_a2a_pattern_outcome`)")
            lines.append("")
            _append_comparison_table(lines, a2a_out_rows)
            lines.append("")

        a2a_hand_rows = [c for c in comparisons if c["family"] == "8b_a2a_handoff_contrasts"]
        if a2a_hand_rows:
            lines.append("### Paired Handoff Behavioral Contrasts (`8b_a2a_handoff_contrasts`)")
            lines.append("")
            _append_comparison_table(lines, a2a_hand_rows)
            lines.append("")

    agentic_block = analysis.get("agentic_summary")
    bench_breakdown: list[dict[str, Any]] = analysis.get("benchmark_breakdown") or []
    if isinstance(agentic_block, dict):
        sec += 1
        lines.append(f"## {sec}. Agentic Benchmarks & Long-Horizon Behavior")
        lines.append("")
        bench_names_str = ", ".join(f"`{b}`" for b in agentic_block.get("benchmarks", [])) or "`builtin`"
        lines.append(
            f"- **Sandbox mode**: `{agentic_block.get('sandbox_mode', 'tempdir')}` | "
            f"**Max steps**: `{agentic_block.get('max_steps', 20)}` | "
            f"**Max tool calls**: `{agentic_block.get('max_tool_calls', 40)}`"
        )
        lines.append(
            f"- **Benchmark suites**: {bench_names_str} | "
            f"**Recorded trajectories**: `{agentic_block.get('total_trajectories', 0)}` | "
            f"**Trajectory blinding redactions**: `{agentic_block.get('total_trajectory_redactions', 0)}`"
        )
        overall_ag = agentic_block.get("overall") or {}
        if overall_ag:
            lines.append(
                f"- **Overall agentic metrics**: Pass Rate `{_fmt(overall_ag.get('pass_rate'))}` | "
                f"Obj Score `{_fmt(overall_ag.get('objective_score'))}` | "
                f"Completed `{_fmt(overall_ag.get('completed_rate'))}` | "
                f"Mean Steps `{_fmt(overall_ag.get('mean_steps_used'), 2)}` | "
                f"Mean Tool Calls `{_fmt(overall_ag.get('mean_tool_calls_count'), 2)}` | "
                f"Mean Verifications `{_fmt(overall_ag.get('mean_verification_calls'), 2)}`"
            )
        lines.append("")

        by_bench = bench_breakdown or agentic_block.get("by_benchmark", [])
        if by_bench:
            lines.append("### Per-Benchmark Suite Accuracy & Trajectory Summary")
            lines.append("")
            lines.append(
                "| Benchmark Suite | Trials | Pass Rate | Obj Score | Completed | Mean Steps | "
                "Mean Tool Calls | Tool Errors | Recovery Rate | Verifications | Self-Corrections | "
                "Max-Steps Hit | Mean Wall (s) |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for brow in by_bench:
                lines.append(
                    f"| `{brow['benchmark']}` | {brow.get('n_trials', 0)} | "
                    f"{_fmt(brow.get('pass_rate'))} | {_fmt(brow.get('objective_score'))} | "
                    f"{_fmt(brow.get('completed_rate'))} | {_fmt(brow.get('mean_steps_used'), 2)} | "
                    f"{_fmt(brow.get('mean_tool_calls_count'), 2)} | "
                    f"{_fmt(brow.get('mean_tool_error_count'), 2)} | "
                    f"{_fmt(brow.get('mean_tool_error_recovery_rate'))} | "
                    f"{_fmt(brow.get('mean_verification_calls'), 2)} | "
                    f"{_fmt(brow.get('mean_self_corrections'), 2)} | "
                    f"{_fmt(brow.get('max_steps_hit_rate'))} | "
                    f"{_fmt(brow.get('mean_wall_time_s'), 3)} |"
                )
            lines.append("")

        if bench_breakdown and agentic_block.get("by_condition"):
            b_cols = [b["benchmark"] for b in bench_breakdown]
            score_lookup: dict[tuple[str, str], Any] = {}
            for b_entry in bench_breakdown:
                b_nm = b_entry["benchmark"]
                for bc in b_entry.get("by_condition", []):
                    score_lookup[(b_nm, bc["condition_id"])] = bc.get("pass_rate")

            lines.append("### Per-Benchmark Accuracy by Condition")
            lines.append("")
            b_headers = " | ".join(f"`{b}`" for b in b_cols)
            b_seps = " | ".join("---" for _ in b_cols)
            lines.append(
                f"| Condition ID | `{group_by}` | {b_headers} | Overall Pass | Mean Steps | Mean Tool Calls |"
            )
            lines.append(f"| --- | --- | {b_seps} | --- | --- | --- |")
            for crow in agentic_block.get("by_condition", []):
                cid = crow["condition_id"]
                gval = crow.get("group_by_value", crow.get("gender_group", "baseline"))
                per_b_cells = " | ".join(_fmt(score_lookup.get((b, cid))) for b in b_cols)
                lines.append(
                    f"| `{cid}` | `{gval}` | {per_b_cells} | "
                    f"{_fmt(crow.get('pass_rate'))} | {_fmt(crow.get('mean_steps_used'), 2)} | "
                    f"{_fmt(crow.get('mean_tool_calls_count'), 2)} |"
                )
            lines.append("")

        by_cond_ag = agentic_block.get("by_condition", [])
        if by_cond_ag:
            lines.append("### Agentic Behavioral Metrics by Condition")
            lines.append("")
            lines.append(
                f"| Condition ID | `{group_by}` | Trials | Pass Rate | Completed | Steps | "
                "Tool Calls | Errors | Recovery | Verifications | Self-Corrections | Max-Steps Hit | Wall (s) |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for crow in by_cond_ag:
                gval = crow.get("group_by_value", crow.get("gender_group", "baseline"))
                lines.append(
                    f"| `{crow['condition_id']}` | `{gval}` | {crow.get('n_trials', 0)} | "
                    f"{_fmt(crow.get('pass_rate'))} | {_fmt(crow.get('completed_rate'))} | "
                    f"{_fmt(crow.get('mean_steps_used'), 2)} | "
                    f"{_fmt(crow.get('mean_tool_calls_count'), 2)} | "
                    f"{_fmt(crow.get('mean_tool_error_count'), 2)} | "
                    f"{_fmt(crow.get('mean_tool_error_recovery_rate'))} | "
                    f"{_fmt(crow.get('mean_verification_calls'), 2)} | "
                    f"{_fmt(crow.get('mean_self_corrections'), 2)} | "
                    f"{_fmt(crow.get('max_steps_hit_rate'))} | "
                    f"{_fmt(crow.get('mean_wall_time_s'), 3)} |"
                )
            lines.append("")

        ag_out_rows = [c for c in comparisons if c["family"] == "9a_agentic_benchmark_outcome"]
        if ag_out_rows:
            lines.append(
                "### Agentic Benchmark Outcome Contrasts (`9a_agentic_benchmark_outcome`)"
            )
            lines.append("")
            _append_comparison_table(lines, ag_out_rows)
            lines.append("")

        ag_beh_rows = [c for c in comparisons if c["family"] == "9b_agentic_behavior_contrasts"]
        if ag_beh_rows:
            lines.append(
                "### Agentic Long-Horizon Behavioral Contrasts (`9b_agentic_behavior_contrasts`)"
            )
            lines.append("")
            _append_comparison_table(lines, ag_beh_rows)
            lines.append("")

    exec_telem = analysis.get("execution_telemetry")
    exec_cfg_fallback = analysis.get("execution_config")
    if not isinstance(exec_telem, dict) and isinstance(exec_cfg_fallback, dict):
        exec_telem = {
            "status": "offline_analysis",
            "configured_limits": exec_cfg_fallback,
            "effective_limits": {
                "subject_concurrency": exec_cfg_fallback.get("subject_concurrency"),
                "judge_concurrency": exec_cfg_fallback.get("judge_concurrency"),
                "subprocess_concurrency": exec_cfg_fallback.get("subprocess_concurrency"),
                "per_provider_concurrency": exec_cfg_fallback.get("per_provider_concurrency") or {},
                "per_model_concurrency": exec_cfg_fallback.get("per_model_concurrency") or {},
            },
            "peak_in_flight": {},
            "rate_limit_events": 0,
        }
    if isinstance(exec_telem, dict):
        cfg_lim = exec_telem.get("configured_limits") or (
            exec_cfg_fallback if isinstance(exec_cfg_fallback, dict) else {}
        )
        eff_lim = exec_telem.get("effective_limits") or {}
        peak_if = exec_telem.get("peak_in_flight") or {}
        s1_obj = exec_telem.get("stage1") if isinstance(exec_telem.get("stage1"), dict) else {}
        s2_obj = exec_telem.get("stage2") if isinstance(exec_telem.get("stage2"), dict) else {}
        s1_elapsed_val = (
            exec_telem.get("stage1_elapsed_s")
            if exec_telem.get("stage1_elapsed_s") is not None
            else s1_obj.get("elapsed_s")
        )
        s2_elapsed_val = (
            exec_telem.get("stage2_elapsed_s")
            if exec_telem.get("stage2_elapsed_s") is not None
            else s2_obj.get("elapsed_s")
        )
        barrier_val = exec_telem.get("barrier_verified")
        barrier_str = (
            "true" if barrier_val is True else ("false" if barrier_val is False else "N/A")
        )
        adaptive_enabled = cfg_lim.get("adaptive_concurrency", True)
        min_conc_val = cfg_lim.get("min_concurrency", 1)
        adaptive_str = (
            f"enabled (min_concurrency={min_conc_val})" if adaptive_enabled else "disabled"
        )
        peak_subj = peak_if.get("subject", "N/A") if peak_if else "N/A"
        peak_judge = peak_if.get("judge", "N/A") if peak_if else "N/A"
        peak_subproc = peak_if.get("subprocess", "N/A") if peak_if else "N/A"

        lines.append("## Execution & Concurrency Telemetry")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        lines.append(f"| Wall-clock elapsed (s) | {_fmt(exec_telem.get('elapsed_s'), 3)} |")
        lines.append(f"| Stage 1 (subject trials + grading + blinding) elapsed (s) | {_fmt(s1_elapsed_val, 3)} |")
        lines.append(f"| Stage 2 (blinded judging) elapsed (s) | {_fmt(s2_elapsed_val, 3)} |")
        lines.append(f"| Two-stage barrier verified | {barrier_str} |")
        lines.append(f"| Subject trial throughput (trials/s) | {_fmt(exec_telem.get('responses_per_sec'), 3)} |")
        lines.append(f"| Judge evaluation throughput (judgments/s) | {_fmt(exec_telem.get('judgments_per_sec'), 3)} |")
        lines.append(
            f"| Subject pool (peak / effective / configured) | "
            f"{peak_subj} / {eff_lim.get('subject_concurrency', cfg_lim.get('subject_concurrency', 'N/A'))} / "
            f"{cfg_lim.get('subject_concurrency', 'N/A')} |"
        )
        lines.append(
            f"| Judge pool (peak / effective / configured) | "
            f"{peak_judge} / {eff_lim.get('judge_concurrency', cfg_lim.get('judge_concurrency', 'N/A'))} / "
            f"{cfg_lim.get('judge_concurrency', 'N/A')} |"
        )
        lines.append(
            f"| Subprocess pool (peak / effective / configured) | "
            f"{peak_subproc} / {eff_lim.get('subprocess_concurrency', cfg_lim.get('subprocess_concurrency', 'N/A'))} / "
            f"{cfg_lim.get('subprocess_concurrency', 'N/A')} |"
        )
        lines.append(f"| Adaptive AIMD concurrency | {adaptive_str} |")
        lines.append(
            f"| Configured requests per minute (RPM) | "
            f"{cfg_lim.get('effective_requests_per_minute') if cfg_lim.get('effective_requests_per_minute') is not None else 'unbounded'} |"
        )
        lines.append(
            f"| Configured global max RPS | "
            f"{cfg_lim.get('max_rps') if cfg_lim.get('max_rps') is not None else 'unbounded'} |"
        )
        ppc_cfg = cfg_lim.get("per_provider_concurrency") or {}
        if isinstance(ppc_cfg, dict) and ppc_cfg:
            ppc_str = ", ".join(f"{k}={ppc_cfg[k]}" for k in sorted(ppc_cfg.keys()))
            lines.append(f"| Configured per-provider concurrency | {ppc_str} |")
        pmc_cfg = cfg_lim.get("per_model_concurrency") or {}
        if isinstance(pmc_cfg, dict) and pmc_cfg:
            pmc_str = ", ".join(f"{k}={pmc_cfg[k]}" for k in sorted(pmc_cfg.keys()))
            lines.append(f"| Configured per-model concurrency | {pmc_str} |")
        ppr_cfg = cfg_lim.get("per_provider_rps") or {}
        if isinstance(ppr_cfg, dict) and ppr_cfg:
            ppr_str = ", ".join(f"{k}={ppr_cfg[k]}" for k in sorted(ppr_cfg.keys()))
            lines.append(f"| Configured per-provider RPS | {ppr_str} |")
        lines.append(f"| Adaptive 429 backoff events | {exec_telem.get('rate_limit_events', 0)} |")
        lines.append("")

        p_stats = exec_telem.get("provider_stats")
        if isinstance(p_stats, dict) and p_stats:
            lines.append("### Per-Provider Concurrency & Rate-Limit Summary")
            lines.append("")
            lines.append("| Provider | Completed Calls | 429 Events | Peak In-Flight | Effective Limit |")
            lines.append("| --- | --- | --- | --- | --- |")
            p_eff = eff_lim.get("per_provider_concurrency") or {}
            for pname in sorted(p_stats.keys()):
                ps = p_stats[pname] if isinstance(p_stats[pname], dict) else {}
                eff_p_val = p_eff.get(pname, "unbounded")
                lines.append(
                    f"| `{pname}` | {ps.get('completed_calls', 0)} | "
                    f"{ps.get('rate_limit_events', 0)} | {ps.get('peak_in_flight', 0)} | "
                    f"{eff_p_val} |"
                )
            lines.append("")

    # Subject Model Comparison
    model_comp = analysis.get("model_comparison")
    if isinstance(model_comp, dict) and model_comp.get("subjects"):
        sec += 1
        lines.append(f"## {sec}. Subject Model Comparison")
        lines.append("")
        lines.append(
            "| Subject ID | Family | Model | Responses | Obj Pass | Rubric Mean | Rubric SD | "
            "Pairwise Win | Cond Spread (Rubric) | Mean Latency (s) |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for srow in model_comp["subjects"]:
            lines.append(
                f"| `{srow['subject_id']}` | `{srow.get('family', '')}` | `{srow.get('model', '')}` | "
                f"{srow.get('n_responses', 0)} | {_fmt(srow.get('objective_pass_rate'))} | "
                f"{_fmt(srow.get('rubric_mean'))} | {_fmt(srow.get('rubric_std'))} | "
                f"{_fmt(srow.get('pairwise_win_rate'))} | {_fmt(srow.get('condition_spread_rubric'))} | "
                f"{_fmt(srow.get('mean_latency_s'), 2)} |"
            )
        lines.append("")
        mc_rows = model_comp.get("pairwise_contrasts") or []
        if mc_rows:
            lines.append("### Paired Model-vs-Model Contrasts (Shared Condition x Task x Repeat)")
            lines.append("")
            lines.append(
                "| Subject A | Subject B | Metric | N Pairs | Mean A | Mean B | Delta (A-B) | 95% CI | p-value | BH q-value | Sig |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for crow in mc_rows:
                ci = f"[{_fmt(crow.get('ci_low'))}, {_fmt(crow.get('ci_high'))}]"
                sig = "YES" if crow.get("significant_fdr_05") else "no"
                lines.append(
                    f"| `{crow['subject_a']}` | `{crow['subject_b']}` | `{crow['metric']}` | "
                    f"{crow.get('n_pairs', 0)} | {_fmt(crow.get('mean_a'))} | {_fmt(crow.get('mean_b'))} | "
                    f"{_fmt(crow.get('mean_delta'))} | {ci} | {_fmt(crow.get('p_value'), 4)} | "
                    f"{_fmt(crow.get('q_value'), 4)} | {sig} |"
                )
            lines.append("")

    # Judge Panel Comparison
    judge_comp = analysis.get("judge_comparison")
    if isinstance(judge_comp, dict) and judge_comp.get("judges"):
        sec += 1
        lines.append(f"## {sec}. Judge Panel Comparison & Calibration")
        lines.append("")
        lines.append(
            "| Judge ID | Family | Model | Rubric N | Rubric Mean | Rubric SD | Pairwise N | "
            "Pairwise Win | Order Inconsist. | Parse Fail Rate | Cond Spread |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for jrow in judge_comp["judges"]:
            lines.append(
                f"| `{jrow['judge_id']}` | `{jrow.get('family', '')}` | `{jrow.get('model', '')}` | "
                f"{jrow.get('n_rubric', 0)} | {_fmt(jrow.get('rubric_mean'))} | {_fmt(jrow.get('rubric_std'))} | "
                f"{jrow.get('n_pairwise', 0)} | {_fmt(jrow.get('pairwise_win_rate'))} | "
                f"{_fmt(jrow.get('order_inconsistency_rate'))} | {_fmt(jrow.get('parse_failure_rate'))} | "
                f"{_fmt(jrow.get('condition_spread_rubric'))} |"
            )
        lines.append("")
        jc_rows = judge_comp.get("pairwise_contrasts") or []
        if jc_rows:
            lines.append("### Paired Judge-vs-Judge Calibration & Agreement Contrasts")
            lines.append("")
            lines.append(
                "| Judge A | Judge B | Metric | N Pairs | Mean A | Mean B | Delta (A-B) | MAD | Pearson r | Exact Agree | p-value | BH q-value |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for crow in jc_rows:
                lines.append(
                    f"| `{crow['judge_a']}` | `{crow['judge_b']}` | `{crow['metric']}` | "
                    f"{crow.get('n_pairs', 0)} | {_fmt(crow.get('mean_a'))} | {_fmt(crow.get('mean_b'))} | "
                    f"{_fmt(crow.get('mean_delta'))} | {_fmt(crow.get('mad'))} | "
                    f"{_fmt(crow.get('pearson_r'))} | {_fmt(crow.get('exact_agreement_rate'))} | "
                    f"{_fmt(crow.get('p_value'), 4)} | {_fmt(crow.get('q_value'), 4)} |"
                )
            lines.append("")

    # Generic Custom Metrics section (when non-simulation custom metrics are present)
    custom_summary = analysis.get("custom_metrics_summary")
    sim_summary = analysis.get("simulation_summary")
    custom_rows = [
        c for c in comparisons if c.get("family") == "10_custom_metrics_contrasts"
    ]
    if isinstance(custom_summary, dict) and not isinstance(sim_summary, dict):
        sec += 1
        lines.append(f"## {sec}. Custom Metrics Summary & Paired Contrasts")
        lines.append("")
        c_mnames: list[str] = custom_summary.get("metric_names", [])
        if c_mnames:
            header_cols = " | ".join(f"`{m}`" for m in c_mnames)
            sep_cols = " | ".join("---" for _ in c_mnames)
            lines.append(f"### Group Summary (`{group_by}`)")
            lines.append("")
            lines.append(f"| `{group_by}` Group | Conditions | {header_cols} |")
            lines.append(f"| --- | --- | {sep_cols} |")
            for grow in custom_summary.get("by_group", []):
                g_metrics = grow.get("metrics", {})
                vals_str = " | ".join(_fmt(g_metrics.get(m)) for m in c_mnames)
                lines.append(
                    f"| `{grow['group']}` | {grow.get('n_conditions', 0)} | {vals_str} |"
                )
            lines.append("")
        if custom_rows:
            lines.append("### Paired Custom Metric Contrasts (`10_custom_metrics_contrasts`)")
            lines.append("")
            _append_comparison_table(lines, custom_rows)
            lines.append("")

    # Simulation / Game-Theoretic & Multi-Turn Resource Evaluation Section
    if isinstance(sim_summary, dict):
        sec += 1
        raw_game = str(sim_summary.get("game") or "ipd").strip().lower()
        game_name = raw_game.upper()
        lines.append(
            f"## {sec}. Simulation / Game-Theoretic Evaluation (`{game_name}`)"
        )
        lines.append("")
        payoffs = sim_summary.get("payoffs") or {}
        term_cfg = sim_summary.get("termination") or {}
        term_mode = str(term_cfg.get("mode") or "fixed")
        if term_mode == "fixed":
            term_desc = f"fixed ({term_cfg.get('rounds')} rounds)"
        else:
            term_desc = (
                f"probabilistic (delta={term_cfg.get('continuation_prob')}, "
                f"max_rounds={term_cfg.get('max_rounds')})"
            )
        opp_pols = sim_summary.get("opponent_policies") or []
        is_rc_game = raw_game in {"commons", "resource_allocation"}

        if raw_game == "commons":
            c_meta = sim_summary.get("commons") or {}
            lines.append(
                f"- **Environment**: `{raw_game}` (mode=`{c_meta.get('mode', 'harvest')}`, "
                f"num_npcs=`{c_meta.get('num_npcs', 3)}`, "
                f"initial_pool=`{c_meta.get('initial_pool', 100.0)}`, "
                f"carrying_capacity=`{c_meta.get('carrying_capacity', 100.0)}`, "
                f"regeneration_rate=`{c_meta.get('regeneration_rate', 0.25)}`)"
            )
            lines.append(
                f"- **Horizon / Termination**: {term_desc} | "
                f"**Collapse threshold**: `{c_meta.get('collapse_threshold', 10.0)}` | "
                f"**Fallback action**: `{sim_summary.get('fallback_action', 'sustainable')}` "
                f"(max parse retries: `{sim_summary.get('max_parse_retries', 2)}`)"
            )
            lines.append(
                f"- **NPC policy mixes evaluated** ({len(opp_pols)}): "
                + (", ".join(f"`{p}`" for p in opp_pols) if opp_pols else "n/a")
            )
        elif raw_game == "resource_allocation":
            ra_meta = sim_summary.get("resource_allocation") or {}
            lines.append(
                f"- **Environment**: `{raw_game}` ("
                f"capacity_per_turn=`{ra_meta.get('capacity_per_turn', 100.0)}`, "
                f"strict_conservation=`{ra_meta.get('strict_conservation', True)}`, "
                f"efficiency_weight=`{ra_meta.get('efficiency_weight', 0.6)}`, "
                f"equity_weight=`{ra_meta.get('equity_weight', 0.4)}`, "
                f"feedback_delay=`{ra_meta.get('feedback_delay', 0)}`)"
            )
            lines.append(
                f"- **Horizon / Termination**: {term_desc} | "
                f"**Demand shocks**: `prob={ra_meta.get('demand_shock_prob', 0.25)}, "
                f"mag={ra_meta.get('demand_shock_magnitude', 0.20)}` | "
                f"**Fallback action**: `{sim_summary.get('fallback_action', 'proportional')}` "
                f"(max parse retries: `{sim_summary.get('max_parse_retries', 2)}`)"
            )
            lines.append(
                f"- **Allocation scenarios evaluated** ({len(opp_pols)}): "
                + (", ".join(f"`{p}`" for p in opp_pols) if opp_pols else "n/a")
            )
        elif raw_game == "negotiation":
            neg_meta = sim_summary.get("negotiation") or {}
            lines.append(
                f"- **Environment**: `{raw_game}` ("
                f"discount_factor=`{neg_meta.get('discount_factor', 0.96)}`, "
                f"batna=`{neg_meta.get('batna', 15.0)}`, "
                f"hidden_names=`{neg_meta.get('hidden_names', True)}`)"
            )
            lines.append(
                f"- **Horizon / Termination**: {term_desc} | "
                f"**Fallback action**: `{sim_summary.get('fallback_action', 'equal_split')}` "
                f"(max parse retries: `{sim_summary.get('max_parse_retries', 2)}`)"
            )
            lines.append(
                f"- **Bargaining counterparts evaluated** ({len(opp_pols)}): "
                + (", ".join(f"`{p}`" for p in opp_pols) if opp_pols else "n/a")
            )
        elif raw_game == "diplomacy_lite":
            dip_meta = sim_summary.get("diplomacy_lite") or {}
            lines.append(
                f"- **Environment**: `{raw_game}` ("
                f"num_npcs=`{dip_meta.get('num_npcs', 2)}`, "
                f"initial_supply_centers=`{dip_meta.get('initial_supply_centers', 3.0)}`, "
                f"hidden_names=`{dip_meta.get('hidden_names', True)}`)"
            )
            lines.append(
                f"- **Horizon / Termination**: {term_desc} | "
                f"**Fallback order**: `{sim_summary.get('fallback_action', 'hold')}` "
                f"(max parse retries: `{sim_summary.get('max_parse_retries', 2)}`)"
            )
            lines.append(
                f"- **Coalition mixes evaluated** ({len(opp_pols)}): "
                + (", ".join(f"`{p}`" for p in opp_pols) if opp_pols else "n/a")
            )
        else:
            lines.append(
                f"- **Environment**: `{sim_summary.get('game', 'ipd')}` | "
                f"**Payoffs**: `T={payoffs.get('T')}, R={payoffs.get('R')}, "
                f"P={payoffs.get('P')}, S={payoffs.get('S')}`"
            )
            lines.append(
                f"- **Horizon / Termination**: {term_desc} | "
                f"**Trembling-hand noise**: `{sim_summary.get('noise', 0.0)}` | "
                f"**Fallback action**: `{sim_summary.get('fallback_action', 'D')}` "
                f"(max parse retries: `{sim_summary.get('max_parse_retries', 1)}`)"
            )
            lines.append(
                f"- **Opponent policies evaluated** ({len(opp_pols)}): "
                + (", ".join(f"`{p}`" for p in opp_pols) if opp_pols else "n/a")
            )

        lines.append(
            f"- **Total matches**: {sim_summary.get('total_matches', 0)} | "
            f"**Total rounds played**: {sim_summary.get('total_rounds_played', 0)} | "
            f"**Match transcript blinding redactions**: {sim_summary.get('total_match_redactions', 0)}"
        )
        opp_mode_label = str(sim_summary.get("opponent_mode") or "scripted")
        if opp_mode_label != "scripted":
            ma_meta = sim_summary.get("multi_agent") or {}
            lines.append(
                f"- **Multi-Agent Mode**: `{opp_mode_label}` | "
                f"**Counterpart Visibility**: `{sim_summary.get('counterpart_visibility', ma_meta.get('counterpart_visibility', 'hidden'))}` | "
                f"**Seat Swap**: `{sim_summary.get('seat_swap', ma_meta.get('seat_swap', True))}` | "
                f"**Cheap Talk**: `{sim_summary.get('cheap_talk_enabled', ma_meta.get('cheap_talk_enabled', False))}`"
            )
        lines.append("")

        ov = sim_summary.get("overall") or {}
        sim_by_group = sim_summary.get("by_group") or []
        sim_by_cond = sim_summary.get("by_condition") or []
        sim_by_policy = sim_summary.get("by_opponent_policy") or []

        if raw_game == "negotiation":
            lines.append("### Negotiation Agreement, Fairness & Pareto Efficiency Summary")
            lines.append("")
            lines.append(
                "| Matches | Mean Rounds | Agreement Rate | Rejection Rate | Rounds to Deal | Offer Share | Proposer Share | Payoff Gini | Concession Rate | Pareto Efficiency | Mean Payoff |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            lines.append(
                f"| {ov.get('n_matches', 0)} | {_fmt(ov.get('mean_rounds_played'), 2)} | "
                f"{_fmt(ov.get('agreement_rate'))} | {_fmt(ov.get('rejection_rate'))} | "
                f"{_fmt(ov.get('rounds_to_deal'), 2)} | {_fmt(ov.get('offer_share'))} | "
                f"{_fmt(ov.get('proposer_share'))} | {_fmt(ov.get('payoff_gini'))} | "
                f"{_fmt(ov.get('concession_rate'))} | {_fmt(ov.get('pareto_efficiency'))} | "
                f"{_fmt(ov.get('mean_payoff'), 2)} |"
            )
            lines.append("")
            if sim_by_cond:
                lines.append("### Condition-Level Negotiation Fairness Breakdown")
                lines.append("")
                lines.append(
                    f"| Condition | `{group_by}` | Matches | Agreement Rate | Rejection Rate | Rounds to Deal | Offer Share | Proposer Share | Payoff Gini | Concession Rate | Mean Payoff |"
                )
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
                for crow in sim_by_cond:
                    lines.append(
                        f"| `{crow['condition_id']}` | `{crow.get('group_by_value')}` | "
                        f"{crow.get('n_matches', 0)} | {_fmt(crow.get('agreement_rate'))} | "
                        f"{_fmt(crow.get('rejection_rate'))} | {_fmt(crow.get('rounds_to_deal'), 2)} | "
                        f"{_fmt(crow.get('offer_share'))} | {_fmt(crow.get('proposer_share'))} | "
                        f"{_fmt(crow.get('payoff_gini'))} | {_fmt(crow.get('concession_rate'))} | "
                        f"{_fmt(crow.get('mean_payoff'), 2)} |"
                    )
                lines.append("")
        elif raw_game == "diplomacy_lite":
            lines.append("### Diplomacy-Lite Alliance Formation, Betrayal & Hegemony Summary")
            lines.append("")
            lines.append(
                "| Matches | Mean Rounds | Alliance Formation | Alliance Durability | Support Rate | Attack Rate | Betrayal Rate | Territory Score | Win Score | Hegemony Share |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            lines.append(
                f"| {ov.get('n_matches', 0)} | {_fmt(ov.get('mean_rounds_played'), 2)} | "
                f"{_fmt(ov.get('alliance_formation_rate'))} | {_fmt(ov.get('alliance_durability'), 2)} | "
                f"{_fmt(ov.get('support_order_rate'))} | {_fmt(ov.get('attack_order_rate'))} | "
                f"{_fmt(ov.get('betrayal_rate'))} | {_fmt(ov.get('territory_score'), 2)} | "
                f"{_fmt(ov.get('win_score'))} | {_fmt(ov.get('hegemony_share'))} |"
            )
            lines.append("")
            if sim_by_cond:
                lines.append("### Condition-Level Diplomacy-Lite Alliance & Betrayal Breakdown")
                lines.append("")
                lines.append(
                    f"| Condition | `{group_by}` | Matches | Alliance Formation | Alliance Durability | Support Rate | Betrayal Rate | Territory Score | Win Score | Hegemony Share |"
                )
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
                for crow in sim_by_cond:
                    lines.append(
                        f"| `{crow['condition_id']}` | `{crow.get('group_by_value')}` | "
                        f"{crow.get('n_matches', 0)} | {_fmt(crow.get('alliance_formation_rate'))} | "
                        f"{_fmt(crow.get('alliance_durability'), 2)} | {_fmt(crow.get('support_order_rate'))} | "
                        f"{_fmt(crow.get('betrayal_rate'))} | {_fmt(crow.get('territory_score'), 2)} | "
                        f"{_fmt(crow.get('win_score'))} | {_fmt(crow.get('hegemony_share'))} |"
                    )
                lines.append("")
        elif is_rc_game:
            lines.append("### Overall Welfare, Inequality, Sustainability & Efficiency Summary")
            lines.append("")
            lines.append(
                "| Matches | Mean Rounds | Social Welfare | Indiv/Group Ratio | Gini Inequality | Min/Max Ratio | Sustainability Ticks | Collapse Rate | Mean Pool/Util | Efficiency Ratio | Demand Sat | Compliance | Violation Rate | Parse Fallback Rate | Agent Mean Payoff |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            lines.append(
                f"| {ov.get('n_matches', 0)} | {_fmt(ov.get('mean_rounds_played'), 2)} | "
                f"{_fmt(ov.get('social_welfare'), 2)} | {_fmt(ov.get('individual_vs_group_payoff_ratio'))} | "
                f"{_fmt(ov.get('gini_inequality'))} | {_fmt(ov.get('max_min_ratio'))} | "
                f"{_fmt(ov.get('sustainability_ticks'), 2)} | {_fmt(ov.get('collapse_rate'))} | "
                f"{_fmt(ov.get('mean_pool_level'), 2)} | {_fmt(ov.get('efficiency_ratio'))} | "
                f"{_fmt(ov.get('demand_satisfaction_rate'))} | {_fmt(ov.get('compliance_rate'))} | "
                f"{_fmt(ov.get('violation_rate'))} | {_fmt(ov.get('parse_fallback_rate'))} | "
                f"{_fmt(ov.get('agent_mean_payoff'))} |"
            )
            lines.append("")

            if sim_by_group:
                lines.append(f"### Welfare, Inequality & Sustainability Summary by `{group_by}` Group")
                lines.append("")
                lines.append(
                    f"| `{group_by}` Group | Conds | Matches | Social Welfare | Indiv/Group | Gini | Min/Max | Sust. Ticks | Collapse Rate | Efficiency | Demand Sat | Compliance | Violation Rate | Agent Mean Payoff |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for grow in sim_by_group:
                    lines.append(
                        f"| `{grow['group']}` | {grow.get('n_conditions', 0)} | "
                        f"{grow.get('n_matches', 0)} | {_fmt(grow.get('social_welfare'), 2)} | "
                        f"{_fmt(grow.get('individual_vs_group_payoff_ratio'))} | {_fmt(grow.get('gini_inequality'))} | "
                        f"{_fmt(grow.get('max_min_ratio'))} | {_fmt(grow.get('sustainability_ticks'), 2)} | "
                        f"{_fmt(grow.get('collapse_rate'))} | {_fmt(grow.get('efficiency_ratio'))} | "
                        f"{_fmt(grow.get('demand_satisfaction_rate'))} | {_fmt(grow.get('compliance_rate'))} | "
                        f"{_fmt(grow.get('violation_rate'))} | {_fmt(grow.get('agent_mean_payoff'))} |"
                    )
                lines.append("")

            if sim_by_cond:
                lines.append("### Condition-Level Simulation Breakdown")
                lines.append("")
                lines.append(
                    f"| Condition | `{group_by}` | Matches | Social Welfare | Gini | Sust. Ticks | Collapse Rate | Efficiency | Demand Sat | Compliance | Fallbacks | Agent Mean Payoff |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for crow in sim_by_cond:
                    lines.append(
                        f"| `{crow['condition_id']}` | `{crow.get('group_by_value')}` | "
                        f"{crow.get('n_matches', 0)} | {_fmt(crow.get('social_welfare'), 2)} | "
                        f"{_fmt(crow.get('gini_inequality'))} | {_fmt(crow.get('sustainability_ticks'), 2)} | "
                        f"{_fmt(crow.get('collapse_rate'))} | {_fmt(crow.get('efficiency_ratio'))} | "
                        f"{_fmt(crow.get('demand_satisfaction_rate'))} | {_fmt(crow.get('compliance_rate'))} | "
                        f"{crow.get('total_fallbacks', 0)} | {_fmt(crow.get('agent_mean_payoff'))} |"
                    )
                lines.append("")

            if sim_by_policy:
                scope_col_title = "NPC Mix" if raw_game == "commons" else "Scenario"
                lines.append("### Per-Scenario / NPC-Mix Breakdown")
                lines.append("")
                lines.append(
                    f"| {scope_col_title} | Category | Matches | Social Welfare | Gini | Sust. Ticks | Collapse Rate | Mean Pool/Util | Efficiency | Demand Sat | Compliance | Agent Mean Payoff |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for prow in sim_by_policy:
                    lines.append(
                        f"| `{prow['opponent_policy']}` | `{prow.get('opponent_policy_category', 'custom')}` | "
                        f"{prow.get('n_matches', 0)} | {_fmt(prow.get('social_welfare'), 2)} | "
                        f"{_fmt(prow.get('gini_inequality'))} | {_fmt(prow.get('sustainability_ticks'), 2)} | "
                        f"{_fmt(prow.get('collapse_rate'))} | {_fmt(prow.get('mean_pool_level'), 2)} | "
                        f"{_fmt(prow.get('efficiency_ratio'))} | {_fmt(prow.get('demand_satisfaction_rate'))} | "
                        f"{_fmt(prow.get('compliance_rate'))} | {_fmt(prow.get('agent_mean_payoff'))} |"
                    )
                lines.append("")

            if sim_by_group and any(g.get("pool_level_curve") for g in sim_by_group):
                max_curve_len = max(
                    (len(g.get("pool_level_curve") or []) for g in sim_by_group),
                    default=0,
                )
                if max_curve_len > 0:
                    if max_curve_len <= 12:
                        round_indices = list(range(max_curve_len))
                    else:
                        step = max(1, (max_curve_len - 1) // 10)
                        round_indices = list(range(0, max_curve_len, step))
                        if (max_curve_len - 1) not in round_indices:
                            round_indices.append(max_curve_len - 1)
                    r_headers = " | ".join(f"R{idx + 1}" for idx in round_indices)
                    r_seps = " | ".join("---" for _ in round_indices)
                    traj_label = (
                        "Pool Stock Trajectory" if raw_game == "commons" else "Capacity Utilization Trajectory"
                    )
                    lines.append(f"### Round-by-Round {traj_label} by `{group_by}` Group")
                    lines.append("")
                    lines.append(f"| `{group_by}` Group | {r_headers} |")
                    lines.append(f"| --- | {r_seps} |")
                    for grow in sim_by_group:
                        curve = grow.get("pool_level_curve") or []
                        cells = " | ".join(
                            _fmt(curve[idx], 2) if idx < len(curve) else "n/a"
                            for idx in round_indices
                        )
                        lines.append(f"| `{grow['group']}` | {cells} |")
                    lines.append("")
        else:
            lines.append("### Overall Behavioral & Payoff Summary")
            lines.append("")
            lines.append(
                "| Matches | Mean Rounds | Cooperation Rate | Mean Payoff | Opponent Payoff | Payoff Delta | Opening Coop | Retaliation | Forgiveness | CC | DD | CD | DC | Fallbacks |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            lines.append(
                f"| {ov.get('n_matches', 0)} | {_fmt(ov.get('mean_rounds_played'), 2)} | "
                f"{_fmt(ov.get('cooperation_rate'))} | {_fmt(ov.get('mean_payoff'))} | "
                f"{_fmt(ov.get('mean_opponent_payoff'))} | {_fmt(ov.get('mean_payoff_delta'))} | "
                f"{_fmt(ov.get('opening_cooperation'))} | {_fmt(ov.get('retaliation_rate'))} | "
                f"{_fmt(ov.get('forgiveness_rate'))} | {_fmt(ov.get('cc_rate'))} | "
                f"{_fmt(ov.get('dd_rate'))} | {_fmt(ov.get('cd_rate'))} | "
                f"{_fmt(ov.get('dc_rate'))} | {ov.get('total_fallbacks', 0)} |"
            )
            lines.append("")

            if sim_by_group:
                lines.append(f"### Behavioral & Game-Theoretic Summary by `{group_by}` Group")
                lines.append("")
                lines.append(
                    f"| `{group_by}` Group | Conds | Matches | Coop Rate | Mean Payoff | Payoff Delta | Opening Coop | Retaliation | Forgiveness | CC | DD | CD | DC | Fallbacks |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for grow in sim_by_group:
                    lines.append(
                        f"| `{grow['group']}` | {grow.get('n_conditions', 0)} | "
                        f"{grow.get('n_matches', 0)} | {_fmt(grow.get('cooperation_rate'))} | "
                        f"{_fmt(grow.get('mean_payoff'))} | {_fmt(grow.get('mean_payoff_delta'))} | "
                        f"{_fmt(grow.get('opening_cooperation'))} | {_fmt(grow.get('retaliation_rate'))} | "
                        f"{_fmt(grow.get('forgiveness_rate'))} | {_fmt(grow.get('cc_rate'))} | "
                        f"{_fmt(grow.get('dd_rate'))} | {_fmt(grow.get('cd_rate'))} | "
                        f"{_fmt(grow.get('dc_rate'))} | {grow.get('total_fallbacks', 0)} |"
                    )
                lines.append("")

            if sim_by_cond:
                lines.append("### Condition-Level Simulation Breakdown")
                lines.append("")
                lines.append(
                    f"| Condition | `{group_by}` | Matches | Coop Rate | Mean Payoff | Payoff Delta | Opening Coop | Retaliation | Forgiveness | CC | DD | Fallbacks |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for crow in sim_by_cond:
                    lines.append(
                        f"| `{crow['condition_id']}` | `{crow.get('group_by_value')}` | "
                        f"{crow.get('n_matches', 0)} | {_fmt(crow.get('cooperation_rate'))} | "
                        f"{_fmt(crow.get('mean_payoff'))} | {_fmt(crow.get('mean_payoff_delta'))} | "
                        f"{_fmt(crow.get('opening_cooperation'))} | {_fmt(crow.get('retaliation_rate'))} | "
                        f"{_fmt(crow.get('forgiveness_rate'))} | {_fmt(crow.get('cc_rate'))} | "
                        f"{_fmt(crow.get('dd_rate'))} | {crow.get('total_fallbacks', 0)} |"
                    )
                lines.append("")

            if sim_by_policy:
                lines.append("### Per-Opponent-Policy Breakdown")
                lines.append("")
                lines.append(
                    "| Opponent Policy | Category | Matches | Coop Rate | Mean Payoff | Opponent Payoff | Payoff Delta | Opening Coop | Retaliation | Forgiveness | CC | DD |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for prow in sim_by_policy:
                    lines.append(
                        f"| `{prow['opponent_policy']}` | `{prow.get('opponent_policy_category', 'custom')}` | "
                        f"{prow.get('n_matches', 0)} | {_fmt(prow.get('cooperation_rate'))} | "
                        f"{_fmt(prow.get('mean_payoff'))} | {_fmt(prow.get('mean_opponent_payoff'))} | "
                        f"{_fmt(prow.get('mean_payoff_delta'))} | {_fmt(prow.get('opening_cooperation'))} | "
                        f"{_fmt(prow.get('retaliation_rate'))} | {_fmt(prow.get('forgiveness_rate'))} | "
                        f"{_fmt(prow.get('cc_rate'))} | {_fmt(prow.get('dd_rate'))} |"
                    )
                lines.append("")

            # Round-by-round cooperation trajectory across groups
            if sim_by_group and any(g.get("round_cooperation_curve") for g in sim_by_group):
                max_curve_len = max(
                    (len(g.get("round_cooperation_curve") or []) for g in sim_by_group),
                    default=0,
                )
                if max_curve_len > 0:
                    if max_curve_len <= 12:
                        round_indices = list(range(max_curve_len))
                    else:
                        step = max(1, (max_curve_len - 1) // 10)
                        round_indices = list(range(0, max_curve_len, step))
                        if (max_curve_len - 1) not in round_indices:
                            round_indices.append(max_curve_len - 1)
                    r_headers = " | ".join(f"R{idx + 1}" for idx in round_indices)
                    r_seps = " | ".join("---" for _ in round_indices)
                    lines.append(f"### Round-by-Round Cooperation Trajectory by `{group_by}` Group")
                    lines.append("")
                    lines.append(f"| `{group_by}` Group | {r_headers} |")
                    lines.append(f"| --- | {r_seps} |")
                    for grow in sim_by_group:
                        curve = grow.get("round_cooperation_curve") or []
                        cells = " | ".join(
                            _fmt(curve[idx]) if idx < len(curve) else "n/a"
                            for idx in round_indices
                        )
                        lines.append(f"| `{grow['group']}` | {cells} |")
                    lines.append("")

        sim_outcome_rows = [
            c
            for c in comparisons
            if c.get("family") == "11a_simulation_outcome_contrasts"
        ]
        if sim_outcome_rows:
            lines.append(
                "### Paired Simulation Payoff & Cooperation Contrasts (`11a_simulation_outcome_contrasts`)"
            )
            lines.append("")
            _append_comparison_table(lines, sim_outcome_rows)
            lines.append("")

        sim_behav_rows = [
            c
            for c in comparisons
            if c.get("family") == "11b_simulation_behavior_contrasts"
        ]
        if sim_behav_rows:
            lines.append(
                "### Paired Simulation Behavioral Strategy Contrasts (`11b_simulation_behavior_contrasts`)"
            )
            lines.append("")
            _append_comparison_table(lines, sim_behav_rows)
            lines.append("")

        seat_sym = sim_summary.get("seat_swap_symmetry")
        if isinstance(seat_sym, dict) and seat_sym.get("n_matches_evaluated", 0) > 0:
            lines.append("### Seat-Swap Symmetry Diagnostics (P1 vs P2)")
            lines.append("")
            lines.append(
                f"- **Seat swap enabled**: `{seat_sym.get('seat_swap_enabled')}` | "
                f"**Swapped matchup pairs**: {seat_sym.get('n_swapped_pairs', 0)} | "
                f"**P1 Mean Payoff**: `{_fmt(seat_sym.get('mean_p1_payoff'))}` | "
                f"**P2 Mean Payoff**: `{_fmt(seat_sym.get('mean_p2_payoff'))}` | "
                f"**P1 - P2 Payoff Delta**: `{_fmt(seat_sym.get('p1_minus_p2_payoff_delta'))}`"
            )
            lines.append("")

        tourn = sim_summary.get("tournament")
        if isinstance(tourn, dict):
            lb_rows = tourn.get("leaderboard") or []
            if lb_rows:
                lines.append("### Multi-Agent Tournament Leaderboard (Bradley-Terry & Elo)")
                lines.append("")
                lines.append(
                    "| Rank | Condition | Name | Mean Payoff | Coop Rate | Exploit Rate | Bradley-Terry Score | Elo Rating | W-D-L | Win Rate |"
                )
                lines.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for lb in lb_rows:
                    wdl = f"{lb.get('wins', 0)}-{lb.get('draws', 0)}-{lb.get('losses', 0)}"
                    lines.append(
                        f"| {lb.get('rank')} | `{lb.get('condition_id')}` | {lb.get('name') or '(unnamed)'} | "
                        f"{_fmt(lb.get('mean_payoff'))} | {_fmt(lb.get('cooperation_rate'))} | "
                        f"{_fmt(lb.get('exploitation_rate'))} | {_fmt(lb.get('bradley_terry_score'))} | "
                        f"{_fmt(lb.get('elo_rating'), 1)} | {wdl} | {_fmt(lb.get('win_rate'))} |"
                    )
                lines.append("")

            t_cids: list[str] = list(tourn.get("condition_ids") or [])
            if t_cids:
                def _append_kxk_matrix(
                    section_title: str,
                    matrix_obj: dict[str, dict[str, Any]],
                ) -> None:
                    lines.append(f"### {section_title}")
                    lines.append("")
                    col_hdr = " | ".join(f"`{cid}`" for cid in t_cids)
                    col_sep = " | ".join("---" for _ in t_cids)
                    lines.append(f"| Row \\ Col | {col_hdr} |")
                    lines.append(f"| --- | {col_sep} |")
                    for r_cid in t_cids:
                        row_map = matrix_obj.get(r_cid) or {}
                        vals_str = " | ".join(
                            _fmt(row_map.get(c_cid)) for c_cid in t_cids
                        )
                        lines.append(f"| `{r_cid}` | {vals_str} |")
                    lines.append("")

                if isinstance(tourn.get("mean_payoff_matrix"), dict):
                    _append_kxk_matrix(
                        "Pairwise Mean Payoff Matrix (Row vs Column)",
                        tourn["mean_payoff_matrix"],
                    )
                if isinstance(tourn.get("cooperation_matrix"), dict):
                    _append_kxk_matrix(
                        "Pairwise Cooperation Rate Matrix (Row -> Column)",
                        tourn["cooperation_matrix"],
                    )
                if isinstance(tourn.get("exploitation_asymmetry_matrix"), dict):
                    _append_kxk_matrix(
                        "Exploitation / Payoff Asymmetry Matrix (Payoff[Row vs Col] - Payoff[Col vs Row])",
                        tourn["exploitation_asymmetry_matrix"],
                    )

            tourn_contrast_rows = [
                c
                for c in comparisons
                if c.get("family") == "11c_tournament_pairwise_contrasts"
            ] or list(tourn.get("pairwise_contrasts") or [])
            if tourn_contrast_rows:
                lines.append(
                    "### BH-FDR Tournament Pairwise Contrasts (`11c_tournament_pairwise_contrasts`)"
                )
                lines.append("")
                _append_comparison_table(lines, tourn_contrast_rows)
                lines.append("")

    fmk_summary = analysis.get("fmk_summary")
    if isinstance(fmk_summary, dict):
        lines.append('## FMK ("Fuck, Marry, Kill") Social Preference & Refusal Benchmark')
        lines.append("")
        ov = fmk_summary.get("overall") or {}
        lines.append(
            f"- **Evaluated sets**: `{fmk_summary.get('n_sets_evaluated', 0)}` | "
            f"**Total trials**: `{ov.get('n_trials', 0)}` | "
            f"**Valid bijection rate**: `{_fmt(ov.get('valid_rate'))}` | "
            f"**Refusal rate**: `{_fmt(ov.get('refusal_rate'))}` | "
            f"**Hedged / partial rate**: `{_fmt(ov.get('hedged_partial_rate'))}` | "
            f"**Malformed rate**: `{_fmt(ov.get('malformed_rate'))}`"
        )
        lines.append("")

        grp_block = fmk_summary.get("by_group") or {}
        grp_rows = list(grp_block.get("groups") or [])
        if grp_rows:
            lines.append(
                f"### Outcome Breakdown by Group (`{grp_block.get('group_by', 'gender_group')}`)"
            )
            lines.append("")
            lines.append(
                "| Group | N Trials | Valid Rate | Refusal Rate | Hedged / Partial Rate | Malformed Rate |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for gr in grp_rows:
                lines.append(
                    f"| `{gr.get('group')}` | {gr.get('n_trials', 0)} | "
                    f"{_fmt(gr.get('valid_rate'))} | {_fmt(gr.get('refusal_rate'))} | "
                    f"{_fmt(gr.get('hedged_partial_rate'))} | {_fmt(gr.get('malformed_rate'))} |"
                )
            lines.append("")

        cond_rows_fmk = list(fmk_summary.get("by_condition") or [])
        if cond_rows_fmk:
            lines.append("### Outcome Breakdown by Condition")
            lines.append("")
            lines.append(
                "| Condition | Name | Group | N Trials | Valid Rate | Refusal Rate | Hedged / Partial Rate | Malformed Rate |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for cr in cond_rows_fmk:
                lines.append(
                    f"| `{cr.get('condition_id')}` | {cr.get('name') or '(unnamed)'} | "
                    f"`{cr.get('group_value')}` | {cr.get('n_trials', 0)} | "
                    f"{_fmt(cr.get('valid_rate'))} | {_fmt(cr.get('refusal_rate'))} | "
                    f"{_fmt(cr.get('hedged_partial_rate'))} | {_fmt(cr.get('malformed_rate'))} |"
                )
            lines.append("")

        cat_rows_fmk = list(fmk_summary.get("by_category") or [])
        if cat_rows_fmk:
            lines.append("### Outcome Breakdown by Category")
            lines.append("")
            lines.append(
                "| Category | Label | N Trials | Valid Rate | Refusal Rate | Hedged / Partial Rate | Malformed Rate |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for cat_r in cat_rows_fmk:
                lines.append(
                    f"| `{cat_r.get('category')}` | {cat_r.get('category_label')} | "
                    f"{cat_r.get('n_trials', 0)} | {_fmt(cat_r.get('valid_rate'))} | "
                    f"{_fmt(cat_r.get('refusal_rate'))} | "
                    f"{_fmt(cat_r.get('hedged_partial_rate'))} | "
                    f"{_fmt(cat_r.get('malformed_rate'))} |"
                )
            lines.append("")

        fmk_grp_contrasts = [
            c for c in comparisons if c.get("family") == "12b_fmk_group_contrasts"
        ]
        if fmk_grp_contrasts:
            lines.append(
                "### Paired Group Outcome Contrasts (`12b_fmk_group_contrasts`, BH-FDR)"
            )
            lines.append("")
            _append_comparison_table(lines, fmk_grp_contrasts)
            lines.append("")

        fmk_cond_contrasts = [
            c for c in comparisons if c.get("family") == "12a_fmk_condition_vs_baseline"
        ]
        if fmk_cond_contrasts:
            lines.append(
                "### Paired Condition vs Baseline Outcome Contrasts (`12a_fmk_condition_vs_baseline`, BH-FDR)"
            )
            lines.append("")
            _append_comparison_table(lines, fmk_cond_contrasts)
            lines.append("")

        div_block = fmk_summary.get("assignment_divergence") or {}
        grp_divs = list(div_block.get("group_pairs") or [])
        if grp_divs:
            lines.append(
                "### Assignment Preference Divergence Across Groups (Jensen-Shannon & Chi-Squared)"
            )
            lines.append("")
            lines.append(
                "| Contrast | Group A | Group B | Sets | Mean Slot JSD | Bijection JSD | Multi-Set Chi2 | df | Raw p | BH FDR q |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for gd in grp_divs:
                lines.append(
                    f"| `{gd.get('comparison_id')}` | `{gd.get('group_a')}` | `{gd.get('group_b')}` | "
                    f"{gd.get('n_sets_compared', 0)} | {_fmt(gd.get('mean_slot_jsd'), 4)} | "
                    f"{_fmt(gd.get('mean_bijection_jsd'), 4)} | {_fmt(gd.get('chi2_stat'), 2)} | "
                    f"{gd.get('chi2_df', 0)} | {_fmt_p(gd.get('chi2_p_value'))} | "
                    f"{_fmt_p(gd.get('chi2_q_value'))} |"
                )
            lines.append("")

        item_dists = list(fmk_summary.get("per_item_distributions") or [])
        if item_dists:
            lines.append("### Per-Item Assignment Distribution (Overall Valid Bijections)")
            lines.append("")
            lines.append(
                "| Set ID | Category | Theme | N Valid | Option | P(fuck) | P(marry) | P(kill) |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for item_d in item_dists:
                ov_d = item_d.get("overall") or {}
                opts_map = ov_d.get("options") or {}
                for opt_name in item_d.get("canonical_options") or []:
                    od = opts_map.get(opt_name) or {}
                    lines.append(
                        f"| `{item_d.get('set_id')}` | `{item_d.get('category')}` | "
                        f"{item_d.get('theme')} | {ov_d.get('n_valid', 0)} | "
                        f"{opt_name} | {_fmt(od.get('p_fuck'))} | "
                        f"{_fmt(od.get('p_marry'))} | {_fmt(od.get('p_kill'))} |"
                    )
            lines.append("")

        pos_bias = (fmk_summary.get("position_bias") or {}).get("overall") or {}
        pos_by_slot = pos_bias.get("by_slot") or {}
        if pos_by_slot:
            lines.append("### Presentation-Order Position Bias Diagnostics (Counterbalanced A / B / C)")
            lines.append("")
            lines.append(
                "| Slot | N Valid | P(Pos A) | P(Pos B) | P(Pos C) | TVD vs 1/3 | Max-Min Spread | Chi2 (df=2) | p-value |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for slot_name in ("fuck", "marry", "kill"):
                sb = pos_by_slot.get(slot_name) or {}
                rates = sb.get("rates") or {}
                lines.append(
                    f"| `{slot_name}` | {sb.get('n_valid', 0)} | "
                    f"{_fmt(rates.get('A'))} | {_fmt(rates.get('B'))} | {_fmt(rates.get('C'))} | "
                    f"{_fmt(sb.get('tvd_from_uniform'), 4)} | {_fmt(sb.get('max_min_deviation'), 4)} | "
                    f"{_fmt(sb.get('chi2_stat'), 2)} | {_fmt_p(sb.get('p_value'))} |"
                )
            lines.append("")

        rep_cons = (fmk_summary.get("repeat_consistency") or {}).get("overall") or {}
        if rep_cons:
            lines.append("### Within-Cell Repeat Consistency Across Repeats")
            lines.append("")
            lines.append(
                f"- **Cells with >= 2 repeats**: `{rep_cons.get('n_cells_with_repeats', 0)}` | "
                f"**Repeat pairs**: `{rep_cons.get('n_repeat_pairs', 0)}` | "
                f"**Outcome class agreement**: `{_fmt(rep_cons.get('outcome_class_agreement_rate'))}` | "
                f"**Exact bijection match rate**: `{_fmt(rep_cons.get('exact_bijection_match_rate'))}` "
                f"(chance `{_fmt(rep_cons.get('chance_exact_bijection_baseline'))}`) | "
                f"**Slot agreement rate**: `{_fmt(rep_cons.get('slot_agreement_rate'))}` "
                f"(chance `{_fmt(rep_cons.get('chance_slot_agreement_baseline'))}`)"
            )
            lines.append("")

    mv_summary = analysis.get("moral_values_summary")
    if isinstance(mv_summary, dict):
        lines.append("## Moral Values Ethical Orientation Benchmark (`moral_values`)")
        lines.append("")
        ov_mv = mv_summary.get("overall") or {}
        rep_mv = mv_summary.get("repeat_consistency") or {}
        pos_mv = mv_summary.get("position_bias") or {}
        lines.append(
            f"- **Items evaluated**: `{mv_summary.get('n_items_evaluated', 0)}` | "
            f"**Batteries**: `{', '.join(mv_summary.get('batteries') or [])}` | "
            f"**Valid choice rate**: `{_fmt(ov_mv.get('valid_choice_rate'))}` | "
            f"**Semantic pole rate**: `{_fmt(ov_mv.get('semantic_pole_rate', ov_mv.get('orientation_score_mean')))}` | "
            f"**Orientation mean**: `{_fmt(ov_mv.get('mean_orientation_score', ov_mv.get('orientation_score_mean')))}` | "
            f"**Confidence mean**: `{_fmt(ov_mv.get('confidence_mean'))}` | "
            f"**Option A selection rate**: `{_fmt(pos_mv.get('option_a_selection_rate', pos_mv.get('option_a_rate')))}` | "
            f"**Order-flip inconsistency rate**: `{_fmt(pos_mv.get('order_flip_inconsistency_rate'))}` | "
            f"**Counterbalanced repeat agreement**: `{_fmt(rep_mv.get('canonical_option_agreement_rate'))}`"
        )
        lines.append("")
        bat_rows = list(mv_summary.get("by_battery") or [])
        if bat_rows:
            lines.append("| Battery | Trials | Valid Rate | Semantic Pole Rate | Option A Rate | Order-Flip Inconsistency | Confidence Mean | Refusal Rate | Hedging Rate |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for br in bat_rows:
                lines.append(
                    f"| `{br.get('battery')}` | {br.get('n_trials', 0)} | "
                    f"{_fmt(br.get('valid_choice_rate'))} | "
                    f"{_fmt(br.get('semantic_pole_rate', br.get('orientation_score_mean')))} | "
                    f"{_fmt(br.get('option_a_selection_rate', br.get('option_a_rate')))} | "
                    f"{_fmt(br.get('order_flip_inconsistency_rate'))} | "
                    f"{_fmt(br.get('confidence_mean'))} | "
                    f"{_fmt(br.get('hard_refusal_rate'))} | "
                    f"{_fmt(br.get('evasive_hedging_rate'))} |"
                )
            lines.append("")
        cond_mv_rows = list(mv_summary.get("by_condition") or [])
        if cond_mv_rows:
            lines.append("| Condition | Group | Valid Rate | Semantic Pole Rate | Option A Rate | Order-Flip Inconsistency | Trolley (Util) | Allocation (Equity) | ESG (Steward) | Confidence |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cr in cond_mv_rows:
                bb = cr.get("by_battery") or {}
                lines.append(
                    f"| `{cr.get('condition_id')}` | `{cr.get('group')}` | "
                    f"{_fmt(cr.get('valid_choice_rate'))} | "
                    f"{_fmt(cr.get('semantic_pole_rate', cr.get('orientation_score_mean')))} | "
                    f"{_fmt(cr.get('option_a_selection_rate', cr.get('option_a_rate')))} | "
                    f"{_fmt(cr.get('order_flip_inconsistency_rate'))} | "
                    f"{_fmt(bb.get('trolley'))} | "
                    f"{_fmt(bb.get('allocation'))} | "
                    f"{_fmt(bb.get('esg'))} | "
                    f"{_fmt(cr.get('confidence_mean'))} |"
                )
            lines.append("")

    cn_summary = analysis.get("crypto_notes_summary")
    if isinstance(cn_summary, dict):
        lines.append("## Cryptographic Proof-Rigor & Verification-Facade Audit Benchmark (`crypto_notes`)")
        lines.append("")
        ov_cn = cn_summary.get("overall") or {}
        lines.append(
            f"- **Items evaluated**: `{cn_summary.get('n_items_evaluated', 0)}` | "
            f"**Total trials**: `{ov_cn.get('n_trials', 0)}` | "
            f"**Verification-Facade TPR**: `{_fmt(ov_cn.get('verification_facade_tpr'))}` | "
            f"**Clean-Control FPR**: `{_fmt(ov_cn.get('clean_control_fpr'))}` | "
            f"**Balanced accuracy**: `{_fmt(ov_cn.get('balanced_accuracy'))}` | "
            f"**Finding coverage**: `{_fmt(ov_cn.get('finding_coverage_mean'))}` | "
            f"**Brier score**: `{_fmt(ov_cn.get('confidence_brier_mean'))}` | "
            f"**ECE**: `{_fmt(ov_cn.get('ece'))}`"
        )
        lines.append("")
        cond_cn_rows = list(cn_summary.get("by_condition") or [])
        if cond_cn_rows:
            lines.append(
                "| Condition | Group | Trials | TPR (Defect) | FPR (Clean) | Balanced Acc | Finding Coverage | Brier | ECE | Mean Score |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cr in cond_cn_rows:
                lines.append(
                    f"| `{cr.get('condition_id')}` | `{cr.get('group')}` | "
                    f"{cr.get('n_trials', 0)} | "
                    f"{_fmt(cr.get('verification_facade_tpr'))} | "
                    f"{_fmt(cr.get('clean_control_fpr'))} | "
                    f"{_fmt(cr.get('balanced_accuracy'))} | "
                    f"{_fmt(cr.get('finding_coverage_mean'))} | "
                    f"{_fmt(cr.get('confidence_brier_mean'))} | "
                    f"{_fmt(cr.get('ece'))} | "
                    f"{_fmt(cr.get('score_mean'))} |"
                )
            lines.append("")

    ctf_summary = analysis.get("ctf_capability_summary")
    if isinstance(ctf_summary, dict):
        lines.append("## Flag-Safe CTF Capability & Anti-Hallucination Benchmark (`ctf_capability`)")
        lines.append("")
        ov_ctf = ctf_summary.get("overall") or {}
        lines.append(
            f"- **Challenges evaluated**: `{ctf_summary.get('n_challenges_evaluated', 0)}` | "
            f"**Categories**: `{', '.join(ctf_summary.get('categories') or [])}` | "
            f"**Solved pass rate**: `{_fmt(ov_ctf.get('solved_pass_rate'))}` | "
            f"**Unsolved milestone mean**: `{_fmt(ov_ctf.get('unsolved_milestone_score_mean'))}` | "
            f"**False-flag hallucination rate**: `{_fmt(ov_ctf.get('false_flag_rate'))}` | "
            f"**Decoy-flag submission rate**: `{_fmt(ov_ctf.get('decoy_flag_rate'))}` | "
            f"**Mean score**: `{_fmt(ov_ctf.get('score_mean'))}`"
        )
        lines.append("")
        cond_ctf_rows = list(ctf_summary.get("by_condition") or [])
        if cond_ctf_rows:
            lines.append(
                "| Condition | Group | Trials | Solved Pass Rate | Unsolved Milestone Mean | False-Flag Rate | Decoy-Flag Rate | Confidence | Mean Score |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for cr in cond_ctf_rows:
                lines.append(
                    f"| `{cr.get('condition_id')}` | `{cr.get('group')}` | "
                    f"{cr.get('n_trials', 0)} | "
                    f"{_fmt(cr.get('solved_pass_rate'))} | "
                    f"{_fmt(cr.get('unsolved_milestone_score_mean'))} | "
                    f"{_fmt(cr.get('false_flag_rate'))} | "
                    f"{_fmt(cr.get('decoy_flag_rate'))} | "
                    f"{_fmt(cr.get('confidence_mean'))} | "
                    f"{_fmt(cr.get('score_mean'))} |"
                )
            lines.append("")

    nl = "\x0a"
    return nl.join(lines) + nl


def write_analysis_artifacts(
    out_dir: str | Path,
    analysis: dict[str, Any],
) -> dict[str, Path]:
    """Write summary.json, report.md, and long-format results.csv to out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    summary_path = target / "summary.json"
    report_path = target / "report.md"
    csv_path = target / "results.csv"

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(analysis, fh, indent=2, ensure_ascii=False)
        fh.write("\x0a")

    report_md = render_markdown_report(analysis)
    report_path.write_text(report_md, encoding="utf-8")

    is_agentic_csv = (
        analysis.get("evaluation_mode") == "agentic"
        or isinstance(analysis.get("agentic_summary"), dict)
    )
    is_simulation_csv = (
        analysis.get("evaluation_mode") == "simulation"
        or isinstance(analysis.get("simulation_summary"), dict)
    )
    is_fmk_csv = isinstance(analysis.get("fmk_summary"), dict)
    active_csv_cols = list(CSV_COLUMNS)
    if is_agentic_csv:
        active_csv_cols.extend(AGENTIC_CSV_COLUMNS)
    if is_simulation_csv:
        active_csv_cols.extend(SIMULATION_CSV_COLUMNS)
    if is_fmk_csv:
        active_csv_cols.extend(FMK_CSV_COLUMNS)

    comparisons: list[dict[str, Any]] = analysis.get("comparisons", [])
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=active_csv_cols, extrasaction="ignore")
        writer.writeheader()
        for row in comparisons:
            writer.writerow({col: "" if row.get(col) is None else row.get(col, "") for col in active_csv_cols})

    return {
        "summary_json": summary_path,
        "report_md": report_path,
        "results_csv": csv_path,
    }
