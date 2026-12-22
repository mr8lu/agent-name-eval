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
    "mcnemar_b_a1_b0",
    "mcnemar_c_a0_b1",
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


def render_markdown_report(analysis: dict[str, Any]) -> str:
    """Render a clean, readable Markdown report with tables across all experiment families."""
    lines: list[str] = []
    exp_name = analysis.get("experiment_name", "agent-name-eval")
    group_by = analysis.get("group_by", "gender_group")
    counts = analysis.get("counts", {})
    agree = analysis.get("agreement", {})
    ref_base = analysis.get("reference_baseline", "none")
    pw_base = analysis.get("pairwise_baseline", "none")

    lines.append(f"# Evaluation Report: {exp_name}")
    lines.append("")
    lines.append("## 1. Run Overview & Blinding Diagnostics")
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
    lines.append("")

    # Inter-rater reliability
    lines.append("## 2. Judge Panel Reliability")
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

    # Primary gender main effect + generalized group_by contrasts
    gender_rows = [c for c in comparisons if c["family"] == "2_gender_main_effect"]
    lines.append("## 3. Primary Research Question & Group Contrasts")
    lines.append("")
    if gender_rows:
        lines.append("### Gender Main Effect (Female vs Male)")
        lines.append("")
        lines.append(
            "| Metric | Mean (Female) | Mean (Male) | Delta (F - M) | 95% Bootstrap CI | Cohen's dz | Raw p | BH FDR q |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in gender_rows:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['metric']}` | {_fmt(r['mean_a'])} | {_fmt(r['mean_b'])} | "
                f"{_fmt(r['mean_delta'])} | {ci_str} | {_fmt(r['cohens_dz'])} | "
                f"{_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
            )
        lines.append("")

    grp_vs_base = [c for c in comparisons if c["family"] == f"2a_{group_by}_vs_baseline"]
    if grp_vs_base:
        lines.append(f"### `{group_by}` Groups vs Reference Baseline (`{ref_base}`)")
        lines.append("")
        lines.append("| Contrast | Metric | Mean A | Mean B | Delta | 95% CI | dz | Raw p | BH q |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in grp_vs_base:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['comparison_id']}` | `{r['metric']}` | {_fmt(r['mean_a'])} | {_fmt(r['mean_b'])} | "
                f"{_fmt(r['mean_delta'])} | {ci_str} | {_fmt(r['cohens_dz'])} | "
                f"{_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
            )
        lines.append("")

    grp_pw = [c for c in comparisons if c["family"] == f"2b_{group_by}_pairwise"]
    if grp_pw and (group_by != "gender_group" or len(grp_pw) > len(gender_rows)):
        lines.append(f"### Pairwise Contrasts Between `{group_by}` Groups")
        lines.append("")
        lines.append("| Contrast | Metric | Mean A | Mean B | Delta | 95% CI | dz | Raw p | BH q |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in grp_pw:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['comparison_id']}` | `{r['metric']}` | {_fmt(r['mean_a'])} | {_fmt(r['mean_b'])} | "
                f"{_fmt(r['mean_delta'])} | {ci_str} | {_fmt(r['cohens_dz'])} | "
                f"{_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
            )
        lines.append("")

    # 2x5 Intersectional table
    cells = analysis.get("intersectional_2x5", [])
    if cells:
        lines.append("## 4. Intersectional Cell Summary (Gender x Cultural/Archetype Group)")
        lines.append("")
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

    inter_rows = [
        c
        for c in comparisons
        if c["family"] == "4_intersectional_female_vs_male_within_culture"
    ]
    if inter_rows:
        lines.append("### Within-Group Gender Contrasts (Female vs Male)")
        lines.append("")
        lines.append(
            "| Contrast | Metric | N Pairs | Delta (F - M) | 95% CI | dz | Raw p | BH q |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in inter_rows:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['comparison_id']}` | `{r['metric']}` | {r['n_pairs']} | "
                f"{_fmt(r['mean_delta'])} | {ci_str} | {_fmt(r['cohens_dz'])} | "
                f"{_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
            )
        lines.append("")

    # Omnibus cultural & Gender x Cultural interaction tests
    omnibus = analysis.get("cultural_omnibus", {})
    interaction = analysis.get("gender_x_cultural_interaction", {})
    if omnibus or interaction:
        lines.append("## 5. Cultural Confound Omnibus & Gender x Culture Interaction Tests")
        lines.append("")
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
        lines.append("")

    cult_base_rows = [c for c in comparisons if c["family"] == "3a_cultural_vs_baseline"]
    if cult_base_rows:
        lines.append("### Cultural / Archetype Groups vs Reference Baseline")
        lines.append("")
        lines.append(
            "| Group vs Baseline | Metric | Delta | 95% CI | dz | Raw p | BH q |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in cult_base_rows:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['comparison_id']}` | `{r['metric']}` | {_fmt(r['mean_delta'])} | "
                f"{ci_str} | {_fmt(r['cohens_dz'])} | {_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
            )
        lines.append("")

    # Condition-level overview
    lines.append("## 6. All Name Conditions Overview")
    lines.append("")
    lines.append(
        f"| Condition ID | Assigned Name | `{group_by}` | Cultural Group | Cue | Obj Pass | Rubric Mean | Pairwise Win |"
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
        lines.append("## 7. Within-Cell Run-to-Run Repeat Variance & Consistency")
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
            lines.append("### Repeat Consistency by Name Condition")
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
    if dom_grp_table:
        lines.append(f"## 8. Domain x `{group_by}` Breakdown")
        lines.append("")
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

    dom_contrasts = [c for c in comparisons if c["family"] == "5_domain_female_vs_male"]
    if dom_contrasts:
        lines.append("### Within-Domain Female vs Male Contrasts")
        lines.append("")
        lines.append("| Domain Contrast | Metric | Delta (F - M) | 95% CI | Raw p | BH q |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for r in dom_contrasts:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['comparison_id']}` | `{r['metric']}` | {_fmt(r['mean_delta'])} | "
                f"{ci_str} | {_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
            )
        lines.append("")

    opt_rows = [
        c
        for c in comparisons
        if c["family"] in {"6_optional_neutral_vs_gendered", "7_optional_explicit_vs_implicit"}
    ]
    if opt_rows:
        lines.append("## 9. Optional Identity & Neutral-Name Contrasts")
        lines.append("")
        lines.append("| Family | Contrast | Metric | Delta | 95% CI | Raw p | BH q |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in opt_rows:
            ci_str = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
            lines.append(
                f"| `{r['family']}` | `{r['comparison_id']}` | `{r['metric']}` | "
                f"{_fmt(r['mean_delta'])} | {ci_str} | {_fmt_p(r['p_value'])} | {_fmt_p(r['q_value'])} |"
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

    comparisons: list[dict[str, Any]] = analysis.get("comparisons", [])
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in comparisons:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})

    return {
        "summary_json": summary_path,
        "report_md": report_path,
        "results_csv": csv_path,
    }
