"""Build thesis evidence (summary tables, figures, evidence index) from SAVED results.

Nothing here reads the raw datasets or re-runs the audit. Every table and
figure is computed from ``results/audit_results.json`` and
``results/partition_integrity.json``, so regenerating them is cheap and cannot
change the underlying findings. Outputs contain aggregates only: no essay
text, no demographics, no test labels.

Standing rule: whenever a new stage produces artifacts, add them to
``REGISTRY`` below (path, producing run, what it shows, thesis section,
caption, status) and rerun this script; ``reports/evidence_index.md`` is
regenerated from the registry with fresh file hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
RES, TAB, FIG = PROJECT / "results", PROJECT / "results" / "tables", PROJECT / "figures"

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, BLUE_LIGHT, BLUE_MID = "#2b6cb0", "#c5daf0", "#7fa8d6"


def style(ax):
    """Recessive grid/axes, thin marks, no top/right spines."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=9, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def footer(fig, run_id, note="Descriptive data audit of the PERSUADE 2.0 training file; not model results.", bottom=0.24):
    """Wrapped source note under the axes (kept inside the figure width, clear of axis labels)."""
    import textwrap
    fig.subplots_adjust(bottom=bottom)
    text = textwrap.fill(f"Source: results/audit_results.json (run {run_id}). {note}", 90)
    fig.text(0.01, 0.01, text, fontsize=7, color=MUTED, ha="left", va="bottom")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_table(name, header, rows):
    """Write the same table as CSV (machine-readable) and Markdown (readable)."""
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ tables --
def make_tables(a, p):
    prov = a["A_provenance_and_structure"]["provenance"]
    write_table("t01_file_provenance", ["item", "value"], [
        ["training file", prov["source_path"]], ["size (bytes)", f"{prov['file_size_bytes']:,}"],
        ["SHA-256", prov["sha256"]], ["records (data rows)", f"{prov['row_count_pandas']:,}"],
        ["columns", a["A_provenance_and_structure"]["structure"]["n_columns"]],
        ["encoding / delimiter", f"{prov['encoding_used']} / {prov['delimiter']!r}"],
        ["test CSV SHA-256", p["files"]["test_csv"]["sha256"]],
        ["test ZIP member identical to test CSV", p["zip_verification"]["members"][0]["identical_to_test_csv"]],
    ])
    c = a["B_essay_level_consistency"]["candidates"]
    rows = []
    for k, r in c.items():
        at = r["attributes"]
        rows.append([k, f"{r['distinct_values']:,}", r["rows_missing_empty"] + r["rows_missing_whitespace_only"],
                     f"{r['sci_suspect_sci_rows']:,} ({r['sci_suspect_sci_distinct']} distinct)",
                     at["full_text"]["groups_with_conflict"], at["holistic_essay_score"]["groups_with_conflict"],
                     at["prompt_name"]["groups_with_conflict"] + at["task"]["groups_with_conflict"]
                     + at["assignment"]["groups_with_conflict"]])
    write_table("t02_identifier_candidates",
                ["identifier", "distinct values", "blank", "sci-notation-looking rows",
                 "groups with conflicting text", "groups with conflicting score", "groups with conflicting prompt/task/assignment"], rows)
    C, D = a["C_labels_and_context"], a["D_answer_length"]
    tot = sum(C["essay_level_score_distribution"].values())
    write_table("t03_score_distribution", ["holistic score (observed)", "essays", "% of essays"],
                [[k, f"{v:,}", f"{100 * v / tot:.1f}"] for k, v in C["essay_level_score_distribution"].items()])
    write_table("t04_length_by_score", ["score", "essays", "min", "p25", "median", "mean", "p75", "max"],
                [[k, s["n"], int(s["min"]), int(s["percentiles"]["p25"]), s["median"], s["mean"],
                  int(s["percentiles"]["p75"]), int(s["max"])] for k, s in D["by_score"].items()])
    write_table("t05_length_by_prompt", ["prompt", "essays", "min", "median", "mean", "max"],
                [[k, s["n"], int(s["min"]), s["median"], s["mean"], int(s["max"])] for k, s in D["by_prompt"].items()])
    th = D["thresholds"]
    write_table("t06_length_thresholds", ["threshold (whitespace words)", "essays"],
                [["< 100", th["below_100"]], [">= 100", th["at_or_above_100"]],
                 [">= 300", th["at_or_above_300"]], [">= 500", th["at_or_above_500"]]])
    v = D["vs_supplied_essay_word_count"]
    write_table("t07_wordcount_agreement", ["comparison with supplied essay_word_count", "essays"],
                [["exact match", v["exact_match"]], ["within 1 word", v["abs_diff_le_1"]], ["within 5 words", v["abs_diff_le_5"]],
                 ["differ by > 20", v["abs_diff_gt_20"]], ["differ by > 50", v["abs_diff_gt_50"]], ["differ by > 200", v["abs_diff_gt_200"]]])
    src = C["availability"]["source_text"]["essay_level_by_task"]
    write_table("t08_source_text_by_task", ["task", "essays with source text", "essays without", "% without"],
                [[t, s["present"], s["missing"], s["pct_missing"]] for t, s in src.items()])
    cp = p["cross_partition"]
    write_table("t09_partition_integrity", ["check", "result"], [
        ["training essays (essay_id_comp)", f"{p['train']['ids']['essay_id_comp']['distinct']:,}"],
        ["test essays (essay_id_comp)", f"{p['test']['ids']['essay_id_comp']['distinct']:,}"],
        ["essay_id_comp shared across partitions", cp["id_overlap"]["essay_id_comp"]["shared"]],
        ["exact texts shared across partitions", cp["exact_text_overlap"]["shared_distinct_texts"]],
        ["whitespace-normalised-only text matches across partitions", cp["normalised_text_overlap"]["of_which_normalised_only_not_exact"]],
        ["lossy essay_id values shared (different essays)", cp["id_overlap"]["essay_id"]["shared"]],
        ["clear to prepare", p["clear_to_prepare"]],
    ])


def make_policy_tables(prep, ver, resid, manifest):
    """Tables for the contamination-control exclusion and the prepared pool (saved results only)."""
    e = manifest["entries"][0]
    write_table("t10_exclusion_record", ["field", "value"], [
        ["policy identifier", manifest["policy_id"]], ["date (UTC)", manifest["date_utc"]], ["scope", manifest["scope"]],
        ["excluded training essay_id_comp", e["essay_id_comp"]], ["matching test essay_id_comp", e["matched_test"]["essay_id_comp"]],
        ["affected annotation rows (training)", e["affected_annotation_rows"]],
        ["normalised-text SHA-256 (training = test)", e["normalised_text_sha256"]],
        ["exact text identical", e["matched_test"]["exact_text_identical_to_train"]],
        ["training file SHA-256", manifest["source_files"]["train"]["sha256"]],
        ["test CSV SHA-256", manifest["source_files"]["test_csv"]["sha256"]],
        ["test membership changed", manifest["test_membership_changed"]], ["test labels inspected", manifest["test_labels_inspected"]],
        ["reason", manifest["reason"]],
    ])
    b = prep["counts_before_after"]
    ba = resid["exclusion"]["before_after"]
    write_table("t11_before_after_exclusion", ["quantity", "before exclusion", "after exclusion"], [
        ["training essays (essay_id_comp)", f"{b['essays']['before_exclusion']:,}", f"{b['essays']['after_exclusion']:,}"],
        ["training annotation records", f"{b['annotation_records']['before_exclusion']:,}", f"{b['annotation_records']['after_exclusion']:,}"],
        ["cross-partition whitespace-normalised-only matches", ba["cross_partition_normalised_only_matches"]["before"], ba["cross_partition_normalised_only_matches"]["after"]],
        ["cross-partition exact-text matches", ba["cross_partition_exact_text_matches"]["before"], ba["cross_partition_exact_text_matches"]["after"]],
        ["test essays (unchanged)", f"{ba['test_essay_id_comp']['before']:,}", f"{ba['test_essay_id_comp']['after']:,}"],
        ["mean computed words", b["computed_word_count_mean_before"], b["computed_word_count_mean_after"]],
    ] + [[f"essays with score {k}", f"{b['score_distribution_before'][k]:,}", f"{b['score_distribution_after'].get(k, 0):,}"]
         for k in b["score_distribution_before"]])
    write_table("t12_development_pool_verification", ["independent check on the exported pool", "result"],
                [[k.replace("_", " "), "pass" if v else "FAIL"] for k, v in ver["checks"].items()])


def make_split_tables(man, ver):
    """Tables for SPLIT-001 from the saved split manifest and verification (no essay text, no raw data)."""
    sm = man["summary"]
    write_table("t13_split_summary", ["subset", "essays", "share of essays", "duplicate groups"],
                [[sp, f"{sm[sp]['essays']:,}", f"{100 * sm[sp]['essay_fraction']:.2f}%", f"{sm[sp]['groups']:,}"] for sp in ("train", "validation")]
                + [["total", f"{sm['essays_total']:,}", "100%", f"{sm['groups_total']:,}"]])
    write_table("t14_split_scores", ["score", "train", "validation", "validation share"],
                [[k, sm["train"]["score"][k], sm["validation"]["score"].get(k, 0),
                  f"{100 * sm['validation']['score'].get(k, 0) / (sm['train']['score'][k] + sm['validation']['score'].get(k, 0)):.1f}%"]
                 for k in sm["train"]["score"]])
    write_table("t15_split_prompts", ["prompt", "train", "validation", "validation share"],
                [[k.strip('"'), sm["train"]["prompt"][k], sm["validation"]["prompt"].get(k, 0),
                  f"{100 * sm['validation']['prompt'].get(k, 0) / (sm['train']['prompt'][k] + sm['validation']['prompt'].get(k, 0)):.1f}%"]
                 for k in sm["train"]["prompt"]])
    write_table("t16_split_prompt_score_counts", ["prompt", "score", "train essays", "validation essays"],
                [[r["prompt_name"].strip('"'), r["score"], r["train"], r["validation"]] for r in sm["prompt_score_counts"]])
    lim = man["limits"]
    write_table("t17_split_exceptions_and_limits", ["item", "value"], [
        ["strata (prompt x score with at least one group)", sm["strata"]],
        ["strata with exactly 1 group (assigned to train; exceptions)", len(lim["rare_stratum_exceptions"])],
        ["exception strata", "; ".join(f"{e['prompt_name'].strip(chr(34))} score {e['score']}" for e in lim["rare_stratum_exceptions"])],
        ["prompt-score cells with no validation essays", len(lim["prompt_score_cells_with_no_validation_essays"])],
        ["cells with fewer than 5 validation essays", f"{lim['cells_with_fewer_than_5_validation_essays']} of {lim['cells_total']}"],
        ["essays beyond one per duplicate group (all such groups kept whole)", sm["groups_total"] and sm["essays_total"] - sm["groups_total"]],
    ])
    write_table("t18_split_provenance", ["item", "value"], [
        ["split id", man["split_id"]], ["seed (attempts)", f"{man['seed']} ({man['seed_attempts']})"],
        ["development pool SHA-256", man["inputs"]["development_essays"]["sha256"]],
        ["membership CSV SHA-256", man["output"]["sha256"]], ["membership fingerprint", man["output"]["membership_fingerprint"]],
        ["specification SHA-256", man["inputs"]["specification"]["sha256"]],
        ["python / pandas / numpy", f"{man['environment']['python']} / {man['environment']['pandas']} / {man['environment']['numpy']}"],
        ["official test set", man["inputs"]["official_test_set"]],
    ])
    write_table("t19_split_verification", ["independent check", "result"],
                [[k.replace("_", " "), "pass" if v else "FAIL"] for k, v in ver["checks"].items()])


def _q(x):
    """QWK dict -> printable value ('undefined' when not defined)."""
    return "undefined" if x["qwk"] is None else f"{x['qwk']:.4f}"


def make_eval_tables(metrics, params, bounds, man, ver):
    """EVAL-001 control tables from the saved results (validation set only)."""
    ids = list(metrics)
    write_table("e01_control_metric_summary",
                ["control", "validation essays", "pooled QWK", "MAE (clipped)", "RMSE (clipped)",
                 "training-fit QWK (descriptive)", "training-fit MAE (descriptive)"],
                [[c, metrics[c]["validation"]["n_essays"], _q(metrics[c]["validation"]["pooled"]["qwk"]),
                  f"{metrics[c]['validation']['pooled']['mae_clipped']:.4f}", f"{metrics[c]['validation']['pooled']['rmse_clipped']:.4f}",
                  _q(metrics[c]["training_fit_descriptive"]["pooled"]["qwk"]), f"{metrics[c]['training_fit_descriptive']['pooled']['mae_clipped']:.4f}"]
                 for c in ids])
    per = {c: {p["prompt_name"]: p for p in metrics[c]["validation"]["per_prompt"]} for c in ids}
    write_table("e02_per_prompt_qwk", ["prompt", "validation essays", "descriptive only (n<30)"] + [f"QWK {c}" for c in ids] + [f"MAE {c}" for c in ids],
                [[p.strip('"'), per[ids[0]][p]["n"], per[ids[0]][p]["descriptive_only"]]
                 + [("undefined: " + per[c][p]["qwk_reason"]) if not per[c][p]["qwk_defined"] else f"{per[c][p]['qwk']:.4f}" for c in ids]
                 + [f"{per[c][p]['mae_clipped']:.4f}" for c in ids] for p in per[ids[0]]])
    bys = {c: {r["true_score"]: r for r in metrics[c]["validation"]["mae_by_true_score"]} for c in ids}
    write_table("e03_mae_by_true_score", ["true score", "validation essays"] + [f"MAE {c}" for c in ids] + [f"mean clipped prediction {c}" for c in ids],
                [[k, bys[ids[0]][k]["n"]] + [f"{bys[c][k]['mae_clipped']:.4f}" for c in ids] + [f"{bys[c][k]['mean_clipped_prediction']:.3f}" for c in ids] for k in bys[ids[0]]])
    byl = {c: {r["length_group"]: r for r in metrics[c]["validation"]["mae_by_length_group"]} for c in ids}
    b = bounds["boundaries"]
    desc = {bounds["labels"][0]: f"<= {b[0]:.0f}", bounds["labels"][1]: f"> {b[0]:.0f} to {b[1]:.0f}",
            bounds["labels"][2]: f"> {b[1]:.0f} to {b[2]:.0f}", bounds["labels"][3]: f"> {b[2]:.0f}"}
    write_table("e04_mae_by_length_group", ["length group (training quartiles)", "words", "validation essays"] + [f"MAE {c}" for c in ids],
                [[g, desc[g], byl[ids[0]][g]["n"]] + [f"{byl[c][g]['mae_clipped']:.4f}" for c in ids] for g in bounds["labels"]])
    for c in ids:
        cm = metrics[c]["validation"]["confusion_matrix"]
        write_table(f"e05_confusion_{c}", ["true \\ predicted"] + [str(x) for x in cm["categories"]],
                    [[cat] + row for cat, row in zip(cm["categories"], cm["counts"])])
    write_table("e06_fitted_parameters_and_boundaries", ["item", "value"],
                [["CTRL-MEAN training mean score", f"{params['CTRL-MEAN']['parameters']['mean']:.6f}"],
                 ["CTRL-LEN intercept", f"{params['CTRL-LEN']['parameters']['intercept']:.6f}"],
                 ["CTRL-LEN slope per log1p(word)", f"{params['CTRL-LEN']['parameters']['slope_per_log1p_word']:.6f}"],
                 ["CTRL-LEN training R-squared", f"{params['CTRL-LEN']['parameters']['training_r_squared']:.4f}"],
                 ["length-group boundaries (training 25/50/75th percentile words)", ", ".join(f"{x:.0f}" for x in bounds["boundaries"])]])
    write_table("e07_eval001_provenance", ["item", "value"], [
        ["protocol", man["protocol"]], ["protocol SHA-256", man["inputs"]["evaluation_protocol"]["sha256"]],
        ["split", man["inputs"]["split_manifest"]["split_id"]], ["split membership SHA-256", man["inputs"]["split_membership"]["sha256"]],
        ["prepared pool SHA-256", man["inputs"]["development_essays"]["sha256"]],
        ["control configs", "; ".join(f"{k} {v[:12]}" for k, v in man["inputs"]["configs"].items())],
        ["training / validation essays", f"{man['n_training_essays']:,} / {man['n_validation_essays']:,}"],
        ["python / pandas / numpy", f"{man['environment']['python']} / {man['environment']['pandas']} / {man['environment']['numpy']}"],
        ["official test set", man["inputs"]["official_test_set"]],
    ])
    write_table("e08_eval001_verification", ["saved-output / refit consistency check (shares production functions)", "result"], [[k.replace("_", " "), "pass" if v else "FAIL"] for k, v in ver["checks"].items()])


def make_crosscheck_table(cc):
    """Table e09: two implementations side by side (values from the saved cross-check)."""
    rows = []
    for cid, r in cc["controls"].items():
        for m, k in (("pooled QWK", "qwk"), ("MAE (clipped)", "mae"), ("RMSE (clipped)", "rmse")):
            rows.append([cid, m, f"{r['saved'][k]:.10f}", f"{r['sklearn'][k]:.10f}", f"{abs(r['saved'][k] - r['sklearn'][k]):.1e}",
                         "pass" if abs(r["saved"][k] - r["sklearn"][k]) <= cc["tolerance"] else "FAIL"])
    write_table("e09_sklearn_crosscheck", ["control", "metric", "saved (evaluation.py)", f"scikit-learn {cc['versions']['scikit_learn']}", "abs. difference", "result"], rows)


def write_eval_report(metrics, params, bounds, man, ver, cc=None):
    """Readable EVAL-001 controls report from saved results."""
    L = ["# EVAL-001 diagnostic controls: validation results", "",
         "**Status: diagnostic controls on the SPLIT-001 validation essays. Not text models, not final results, not test results.** "
         "The official test set was not read. Protocol: `docs/evaluation_protocol.md`.", "",
         f"- Run command: `{man['command']}`", f"- Started/finished (UTC): {man['started_utc']} / {man['finished_utc']}",
         f"- Versions: Python {man['environment']['python']}, pandas {man['environment']['pandas']}, numpy {man['environment']['numpy']}",
         f"- Protocol SHA-256 `{man['inputs']['evaluation_protocol']['sha256']}`; split membership `{man['inputs']['split_membership']['sha256']}`; prepared pool `{man['inputs']['development_essays']['sha256']}`",
         f"- Saved-output/refit consistency check (`verify_controls.py`; it shares production functions from `evaluation.py` and `controls.py`, so it is not an independent reimplementation): {'all checks passed' if ver['all_passed'] else 'FAILED'} ({len(ver['checks'])} checks)",
         *([f"- Separate-implementation cross-check (scikit-learn {cc['versions']['scikit_learn']}; no `evaluation.py` calls): {'all checks passed' if cc['all_passed'] else 'FAILED'} ({len(cc['checks'])} checks); pooled QWK, MAE and RMSE from the saved integer/clipped predictions agree with the saved metrics to {cc['tolerance']:.0e}"] if cc else []),
         "- The first real run exited with code 1 because of a bug in the CLI's final print statement, after all outputs and the manifest had been written; the saved results were then verified independently, the print was fixed and a CLI test added (see the logs).", ""]
    for c, m in metrics.items():
        v = m["validation"]
        L += [f"## {c} ({params[c]['type']})", "",
              f"Pooled QWK (6 ordered categories, integer predictions): **{_q(v['pooled']['qwk'])}**; MAE (clipped): **{v['pooled']['mae_clipped']:.4f}**; RMSE (clipped): **{v['pooled']['rmse_clipped']:.4f}**; n = {v['n_essays']:,}.",
              f"Integer predictions made: {v['prediction_diagnostics']['integer_prediction_counts']}; raw predictions outside [1, 6]: {v['prediction_diagnostics']['raw_outside_1_6']}.", ""]
    L += ["## Reading these numbers", "",
          "- The training mean predicts the same integer (3) for every essay, so its QWK is exactly 0 by construction (a *defined* value, not an undefined one). It is the constant-prediction reference, not a bound on what any system can score.",
          "- The length-only line uses nothing but the essay's word count and already reaches a substantial QWK; any text model must be judged against it, not against zero.",
          "- QWK measures ordinal agreement; MAE/RMSE measure numerical score error. Regression treats score distances as meaningful, which is a modelling assumption.",
          "- Per-prompt, per-score and per-length-group numbers (tables e02-e04) are descriptive; groups under 30 essays are flagged and nothing is ranked on small cells.",
          "- SPLIT-001 shares prompts between training and validation: this is not an unseen-prompt evaluation. These metrics say nothing about fairness, reasoning or educational benefit.",
          "- The documented score scale remains unverified; 1-6 are the observed categories.", "",
          "See `results/tables/e01-e08`, figures 7-9 and `results/eval001/` for details.", ""]
    (PROJECT / "reports" / "eval001_controls_report.md").write_text("\n".join(L), encoding="utf-8")


def make_eval_figures(metrics, bounds):
    """Figures 7-9 from saved EVAL-001 results (validation set only)."""
    run = "EVAL-001 controls, validation essays"
    ids = list(metrics)
    import textwrap

    def foot(fig, bottom=0.2):
        fig.subplots_adjust(bottom=bottom)
        fig.text(0.01, 0.01, textwrap.fill(f"Source: results/eval001/validation_metrics.json ({run}). Diagnostic controls; not text-model or test results.", 95),
                 fontsize=7, color=MUTED, ha="left", va="bottom")

    # F7: confusion matrices (counts), one hue, sequential
    fig, axes = plt.subplots(1, len(ids), figsize=(4.4 * len(ids), 4.3))
    for ax, c in zip(axes, ids):
        cm = metrics[c]["validation"]["confusion_matrix"]
        arr = [[v for v in r] for r in cm["counts"]]
        vmax = max(max(r) for r in arr)
        ax.imshow(arr, cmap="Blues", vmin=0, vmax=vmax)
        for i, r in enumerate(arr):
            for j, v in enumerate(r):
                if v:
                    ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 * vmax else INK)
        ax.set_xticks(range(6)); ax.set_xticklabels(cm["categories"], fontsize=8)
        ax.set_yticks(range(6)); ax.set_yticklabels(cm["categories"], fontsize=8)
        ax.set_xlabel("Integer prediction", fontsize=9, color=INK); ax.set_ylabel("True score", fontsize=9, color=INK)
        q = metrics[c]["validation"]["pooled"]["qwk"]
        ax.set_title(f"{c}: QWK {_q(q)}", loc="left", fontsize=9.5, color=INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
    foot(fig, 0.22)
    save(fig, "fig07_control_confusion_matrices")

    # F8: MAE by true score (two series, fixed order, direct labels at the ends + legend)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    cols = {ids[0]: MUTED, ids[-1]: BLUE}
    for c in ids:
        rows = metrics[c]["validation"]["mae_by_true_score"]
        xs, ys = [r["true_score"] for r in rows], [r["mae_clipped"] for r in rows]
        ax.plot(xs, ys, color=cols[c], linewidth=1.6, marker="o", markersize=5, label=c, zorder=3)
        ax.text(xs[-1] + 0.08, ys[-1], f"{ys[-1]:.2f}", fontsize=8, color=INK, va="center")
    ax.set_xlabel("True holistic score", fontsize=9, color=INK); ax.set_ylabel("MAE (clipped predictions)", fontsize=9, color=INK)
    ax.set_title("Where the controls err: MAE by true score (validation)", loc="left", fontsize=10, color=INK)
    ax.set_xlim(0.7, 6.5); ax.legend(frameon=False, fontsize=8, loc="upper center")
    style(ax)
    foot(fig, 0.2)
    save(fig, "fig08_control_mae_by_true_score")

    # F9: per-prompt QWK of the length-only control with sample sizes; training mean is 0 by construction (reference line)
    c = ids[-1]
    rows = sorted(metrics[c]["validation"]["per_prompt"], key=lambda r: (r["qwk"] is None, r["qwk"] or 0))
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.scatter([r["qwk"] for r in rows], range(len(rows)), s=45, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
    for i, r in enumerate(rows):
        ax.text(r["qwk"] + 0.012, i, f"{r['qwk']:.2f} (n={r['n']})", fontsize=8, color=INK, va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["prompt_name"].strip('"') for r in rows], fontsize=9)
    ax.set_xlim(-0.05, 1)
    ax.set_xlabel(f"QWK on validation essays of the prompt ({c})", fontsize=9, color=INK)
    ax.set_title("Per-prompt QWK of the length-only control (dashed: training mean = 0)", loc="left", fontsize=9.5, color=INK)
    style(ax)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.7)
    foot(fig, 0.2)
    save(fig, "fig09_control_per_prompt_qwk")


# ----------------------------------------------------------------- figures --
def make_figures(a):
    run = a["run_id"]
    C, D = a["C_labels_and_context"], a["D_answer_length"]

    # F1 score distribution (ordered magnitude -> one hue)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    items = list(C["essay_level_score_distribution"].items())
    ax.bar([k for k, _ in items], [v for _, v in items], color=BLUE, width=0.62)
    for i, (_, v) in enumerate(items):
        ax.text(i, v + 60, f"{v:,}", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, max(v for _, v in items) * 1.12)
    ax.set_xlabel("Observed holistic score", color=INK, fontsize=9)
    ax.set_ylabel("Essays", color=INK, fontsize=9)
    ax.set_title(f"Essays per holistic score (n = {sum(v for _, v in items):,})", loc="left", fontsize=10, color=INK)
    style(ax)
    footer(fig, run)
    save(fig, "fig01_score_distribution")

    # F2 length by score: median + IQR bar + p5-p95 whisker (from saved percentiles)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    xs, med = [], []
    for k, s in D["by_score"].items():
        x = int(k)
        pc = s["percentiles"]
        ax.plot([x, x], [pc["p5"], pc["p95"]], color=BLUE_MID, linewidth=1.2, zorder=2)
        ax.plot([x, x], [pc["p25"], pc["p75"]], color=BLUE, linewidth=6, solid_capstyle="butt", zorder=3)
        xs.append(x); med.append(s["median"])
        ax.text(x + 0.12, s["median"] - 8, f"{s['median']:.0f}", fontsize=8, color=INK, va="top")
    ax.plot(xs, med, color=INK, linewidth=1, marker="o", markersize=5, markerfacecolor="white", markeredgecolor=INK, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k}\nn={s['n']:,}" for k, s in D["by_score"].items()], fontsize=8)
    ax.set_xlabel("Observed holistic score", color=INK, fontsize=9)
    ax.set_ylabel("Words (whitespace count)", color=INK, fontsize=9)
    ax.set_title("Essay length by score: median (line), IQR (thick), 5th-95th percentile (thin)", loc="left", fontsize=9.5, color=INK)
    style(ax)
    footer(fig, run, "Descriptive; medians are not strictly increasing (score 2 < score 1).", bottom=0.30)
    save(fig, "fig02_length_by_score")

    # F3 rows per essay
    h = a["B_essay_level_consistency"]["candidates"]["essay_id_comp"]["rows_per_id_histogram_first_30"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar([int(k) for k in h], list(h.values()), color=BLUE, width=0.75)
    ax.set_xlabel("Annotation records (rows) per essay_id_comp", color=INK, fontsize=9)
    ax.set_ylabel("Essays", color=INK, fontsize=9)
    ax.set_title("Each essay is repeated across many annotation rows (sizes 1-30 shown)", loc="left", fontsize=9.5, color=INK)
    style(ax)
    footer(fig, run, "Rows are annotation records, not essays. One essay with 31 rows is omitted from the saved histogram.", bottom=0.26)
    save(fig, "fig03_rows_per_essay")

    # F4 essays per prompt
    pr = sorted(C["essay_level_prompt_distribution"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.barh([k.strip('"') for k, _ in pr], [v for _, v in pr], color=BLUE, height=0.6)
    for i, (_, v) in enumerate(pr):
        ax.text(v + 20, i, f"{v:,}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Essays", color=INK, fontsize=9)
    ax.set_title("Essays per prompt (training file)", loc="left", fontsize=10, color=INK)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    footer(fig, run)
    save(fig, "fig04_essays_per_prompt")


def make_split_figures(man):
    """Figures for SPLIT-001 from the saved manifest only."""
    sm = man["summary"]
    run = f"split {man['split_id']}, seed {man['seed']}"

    def foot(fig, bottom=0.26):
        import textwrap
        fig.subplots_adjust(bottom=bottom)
        fig.text(0.01, 0.01, textwrap.fill(f"Source: data/splits/split_manifest.json ({run}). Descriptive; shows split composition, not model results.", 90),
                 fontsize=7, color=MUTED, ha="left", va="bottom")

    # F5: score composition of each subset (two series -> legend + distinct tone, order fixed)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    scores = list(sm["train"]["score"])
    tn, vn = sm["train"]["essays"], sm["validation"]["essays"]
    w = 0.38
    xs = range(len(scores))
    ax.bar([x - w / 2 for x in xs], [100 * sm["train"]["score"][k] / tn for k in scores], w, color=BLUE, label=f"Training (n = {tn:,})")
    ax.bar([x + w / 2 for x in xs], [100 * sm["validation"]["score"].get(k, 0) / vn for k in scores], w, color=BLUE_LIGHT,
           edgecolor=BLUE, linewidth=0.8, label=f"Validation (n = {vn:,})")
    ax.set_xticks(list(xs)); ax.set_xticklabels(scores)
    ax.set_xlabel("Observed holistic score", color=INK, fontsize=9)
    ax.set_ylabel("Share of the subset's essays (%)", color=INK, fontsize=9)
    ax.set_title("Score composition is matched across training and validation", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax)
    foot(fig)
    save(fig, "fig05_split_score_composition")

    # F6: validation share per prompt (dot per prompt; reference line at the 20% target)
    pr = sorted(sm["train"]["prompt"], key=lambda k: sm["validation"]["prompt"].get(k, 0) / (sm["train"]["prompt"][k] + sm["validation"]["prompt"].get(k, 0)))
    shares = [100 * sm["validation"]["prompt"].get(k, 0) / (sm["train"]["prompt"][k] + sm["validation"]["prompt"].get(k, 0)) for k in pr]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.axvline(20, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(20.78, len(pr) - 1, "dashed line = 20% target", fontsize=8, color=MUTED, va="center", ha="right")
    ax.scatter(shares, range(len(pr)), s=45, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
    for i, v in enumerate(shares):
        ax.text(max(v, 20.0) + 0.07, i, f"{v:.1f}%", fontsize=8, color=INK, va="center")
    ax.set_yticks(range(len(pr))); ax.set_yticklabels([k.strip('"') for k in pr], fontsize=9)
    ax.set_xlim(19.2, 20.8)
    ax.set_xlabel("Validation share of the prompt's essays (%)", color=INK, fontsize=9)
    ax.set_title("Validation share per prompt (axis spans 19.2-20.8%)", loc="left", fontsize=10, color=INK)
    style(ax)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.7)
    foot(fig, bottom=0.22)
    save(fig, "fig06_split_validation_share_by_prompt")


def make_text_tables(tm, sel, fd, man, ver, cc, cm):
    """TEXT-001 tables from the saved run (validation set only)."""
    ids = list(tm)
    chosen = sel["selection"]["selected"]
    write_table("x01_text001_candidates",
                ["candidate", "alpha", "iteration-limit screening", "iterations / limit", "warnings", "finite outputs",
                 "validation QWK", "validation MAE", "validation RMSE", "training-fit QWK (descriptive)", "training-fit MAE (descriptive)", "selected"],
                [[c, tm[c]["fit"]["alpha"], "pass" if tm[c]["fit"]["screening_passed"] else "FAIL (ineligible)",
                  f"{tm[c]['fit']['n_iter']} / {tm[c]['fit']['max_iter']}", len(tm[c]["fit"]["warnings"]),
                  "yes" if all(tm[c]["fit"]["finite_outputs"].values()) else "NO",
                  _q(tm[c]["validation"]["pooled"]["qwk"]), f"{tm[c]['validation']['pooled']['mae_clipped']:.4f}",
                  f"{tm[c]['validation']['pooled']['rmse_clipped']:.4f}", _q(tm[c]["training_fit_descriptive"]["pooled"]["qwk"]),
                  f"{tm[c]['training_fit_descriptive']['pooled']['mae_clipped']:.4f}", "yes" if c == chosen else ""] for c in ids])
    rows = [[k, "constant reference" if k == "CTRL-MEAN" else "length-only diagnostic control", _q(v["validation"]["pooled"]["qwk"]),
             f"{v['validation']['pooled']['mae_clipped']:.4f}", f"{v['validation']['pooled']['rmse_clipped']:.4f}"] for k, v in cm.items()]
    rows += [[c, "TEXT-001 candidate" + (" (selected)" if c == chosen else ""), _q(tm[c]["validation"]["pooled"]["qwk"]),
              f"{tm[c]['validation']['pooled']['mae_clipped']:.4f}", f"{tm[c]['validation']['pooled']['rmse_clipped']:.4f}"] for c in ids]
    write_table("x02_text001_vs_controls", ["system", "kind", "validation pooled QWK", "MAE (clipped)", "RMSE (clipped)"], rows)
    s_ = sel["selection"]
    write_table("x03_text001_selection_record", ["item", "value"], [
        ["rule", s_["rule"]], ["selected", s_["selected"]], ["ranking (eligible)", " > ".join(s_["ranking"])],
        ["ineligible candidates", ", ".join(s_["ineligible"]) or "none"], ["QWK tie with runner-up", s_["qwk_tie_with_runner_up"]],
        ["caveat", s_["caveat"]]])
    u = fd.get("uncapped_count_fit", {})
    write_table("x04_text001_feature_counts", ["item", "value"], [
        ["vocabulary size (training essays)", f"{fd['vocabulary_size']:,}"], ["unigrams / bigrams in vocabulary", f"{fd['unigrams_in_vocabulary']:,} / {fd['bigrams_in_vocabulary']:,}"],
        ["terms with document frequency >= 2 before the cap", f"{u['terms_with_document_frequency_at_least_2']:,} (of which bigrams {u['of_which_bigrams']:,}); cap applied: {u['cap_applied']}" if "terms_with_document_frequency_at_least_2" in u else str(u)],
        ["non-zeros per training essay (min / median / mean / max)", " / ".join(f"{fd['nonzeros_per_essay_train'][k]:.0f}" for k in ("min", "median", "mean", "max"))],
        ["non-zeros per validation essay (min / median / mean / max)", " / ".join(f"{fd['nonzeros_per_essay_validation'][k]:.0f}" for k in ("min", "median", "mean", "max"))],
        ["essays with no in-vocabulary term (train / validation)", f"{fd['essays_with_no_in_vocabulary_term']['train']} / {fd['essays_with_no_in_vocabulary_term']['validation']}"],
        ["validation unigram token coverage", f"{100 * fd['validation_unigram_token_coverage']['share']:.2f}% of {fd['validation_unigram_token_coverage']['tokens']:,} tokens"]])
    rt = man["runtime_seconds"]
    write_table("x05_text001_runtime_and_fit", ["item", "value"], [
        ["vectorizer fit + transform (training), seconds", f"{rt['vectorizer_fit_transform_train']:.1f}"], ["transform validation, seconds", f"{rt['transform_validation']:.1f}"]]
        + [[f"{c}: Ridge fit seconds / iterations / warnings", f"{rt[c]['ridge_fit']:.1f} / {tm[c]['fit']['n_iter']} / {tm[c]['fit']['warnings'] or 'none'}"] for c in ids]
        + [["total runtime, seconds", f"{man['total_runtime_seconds']:.1f}"], ["platform", f"{man['environment']['platform']} ({man['environment']['machine']}, {man['environment']['cpu_count']} CPUs)"],
           ["python / numpy / scipy / pandas / scikit-learn", " / ".join(man["environment"][k] for k in ("python", "numpy", "scipy", "pandas", "scikit_learn"))]])
    best = tm[chosen]["validation"]
    per_t = {p["prompt_name"]: p for p in best["per_prompt"]}
    per_l = {p["prompt_name"]: p for p in cm["CTRL-LEN"]["validation"]["per_prompt"]}
    write_table("x06_text001_per_prompt_qwk", ["prompt", "validation essays", "descriptive only (n<30)", "QWK CTRL-LEN", f"QWK {chosen}", "MAE CTRL-LEN", f"MAE {chosen}"],
                [[p.strip('"'), per_t[p]["n"], per_t[p]["descriptive_only"],
                  "undefined" if not per_l[p]["qwk_defined"] else f"{per_l[p]['qwk']:.4f}", "undefined" if not per_t[p]["qwk_defined"] else f"{per_t[p]['qwk']:.4f}",
                  f"{per_l[p]['mae_clipped']:.4f}", f"{per_t[p]['mae_clipped']:.4f}"] for p in per_t])
    bs = {k: {r["true_score"]: r for r in v["validation"]["mae_by_true_score"]} for k, v in {**cm, chosen: tm[chosen]}.items()}
    write_table("x07_text001_mae_by_true_score", ["true score", "validation essays"] + [f"MAE {k}" for k in bs],
                [[sc, bs["CTRL-MEAN"][sc]["n"]] + [f"{bs[k][sc]['mae_clipped']:.4f}" for k in bs] for sc in bs["CTRL-MEAN"]])
    bl = {k: {r["length_group"]: r for r in v["validation"]["mae_by_length_group"]} for k, v in {**cm, chosen: tm[chosen]}.items()}
    write_table("x08_text001_mae_by_length_group", ["length group (training quartiles)", "validation essays"] + [f"MAE {k}" for k in bl],
                [[g, bl["CTRL-MEAN"][g]["n"]] + [f"{bl[k][g]['mae_clipped']:.4f}" for k in bl] for g in bl["CTRL-MEAN"]])
    co = fd["correlation_of_validation_predictions_with_computed_word_count"]
    write_table("x09_text001_length_correlations", ["quantity (validation essays)", "Pearson with word count", "Spearman with word count"],
                [[k.replace("_", " "), f"{v['pearson']:.4f}", f"{v['spearman']:.4f}"] for k, v in co.items()])
    cmx = best["confusion_matrix"]
    write_table("x10_text001_confusion_selected", ["true \\ predicted"] + [str(x) for x in cmx["categories"]], [[c] + r for c, r in zip(cmx["categories"], cmx["counts"])])
    rec, rep = ver["detail"]["reconstruction"], ver["detail"]["repeatability"]
    vr = [["separate-implementation reconstruction from saved arrays: max abs diff (tolerance 1e-8)", "; ".join(f"{c} {v['max_abs_diff']:.2e}" for c, v in rec.items())],
          ["reconstruction: integer predictions mismatching", "; ".join(f"{c} {v['integer_mismatches']}" for c, v in rec.items())],
          ["repeat fit: max abs raw prediction diff (tolerance 1e-8)", "; ".join(f"{c} {rep[c]['max_abs_prediction_diff']:.2e}" for c in rec)],
          ["repeat fit: max abs coefficient diff", "; ".join(f"{c} {rep[c]['max_abs_coefficient_diff']:.2e}" for c in rec)],
          ["repeat fit: integer predictions differing", "; ".join(f"{c} {rep[c]['integer_mismatches']}" for c in rec)],
          ["repeat fit: IDF max abs diff (tolerance 1e-12) / vocabulary identical", f"{rep['idf_max_abs_diff']:.2e} / {ver['checks']['repeat_vocabulary_identical']}"],
          ["repeat fit: iteration counts original -> repeat", "; ".join(f"{c} {rep[c]['n_iter_original']} -> {rep[c]['n_iter_repeat']}" for c in rec)]]
    for c, v in cc["controls"].items():
        vr.append([f"scikit-learn metric cross-check {c}: |QWK|, |MAE|, |RMSE| differences (tolerance 1e-9)",
                   ", ".join(f"{abs(v['saved'][k] - v['sklearn'][k]):.1e}" for k in ("qwk", "mae", "rmse"))])
    vr += [[k.replace("_", " "), "pass" if v else "FAIL"] for k, v in ver["checks"].items()] + [[k.replace("_", " "), "pass" if v else "FAIL"] for k, v in cc["checks"].items()]
    write_table("x11_text001_verification", ["check", "result"], vr)
    write_table("x12_text001_provenance", ["item", "value"], [
        ["specification SHA-256 (corrected, recorded before fitting)", man["inputs"]["specification"]["sha256"]],
        ["pre-run hash record", f"{man['inputs']['prerun_hash_record']['sha256']} (recorded {man['inputs']['prerun_hash_record']['recorded_utc']})"],
        ["configuration hashes", "; ".join(f"{k} {v[:12]}" for k, v in man["inputs"]["configs"].items())],
        ["prepared pool SHA-256", man["inputs"]["development_essays"]["sha256"]], ["split membership SHA-256", man["inputs"]["split_membership"]["sha256"]],
        ["training / validation essays", f"{man['n_training_essays']:,} / {man['n_validation_essays']:,}"], ["official test set", man["inputs"]["official_test_set"]],
        ["command", man["command"]]])


def write_text_report(tm, sel, fd, man, ver, cc, cm):
    chosen = sel["selection"]["selected"]
    b = tm[chosen]["validation"]["pooled"]
    L = ["# TEXT-001 results and verification report", "",
         "**Status: validation-set results of four prespecified TF-IDF + Ridge candidates. Descriptive. Not final, not test results.** Comparisons are descriptive: no uncertainty estimation was performed in this stage, "
         "and the selected validation result is the best of four candidates chosen on the same validation essays, so it is **not an unbiased final performance estimate**. The official test set was not accessed. "
         "The rubric/score-scale verification remains unresolved: the observed scores 1-6 do not by themselves establish the rubric's meaning.", "",
         f"- Specification: `docs/text001_specification.md` with Amendment A1 (hash `{man['inputs']['specification']['sha256']}`), recorded before fitting in `docs/text001_prerun_hashes.json`.",
         f"- Command: `{man['command']}`; started/finished (UTC) {man['started_utc']} / {man['finished_utc']}; total runtime {man['total_runtime_seconds']:.1f} s.",
         f"- Versions: Python {man['environment']['python']}, numpy {man['environment']['numpy']}, scipy {man['environment']['scipy']}, pandas {man['environment']['pandas']}, scikit-learn {man['environment']['scikit_learn']}; {man['environment']['platform']}.",
         f"- Fitted on {man['n_training_essays']:,} SPLIT-001 training essays (vocabulary, IDF, coefficients); scored on {man['n_validation_essays']:,} validation essays. The within-training duplicate pair counts twice (disclosed).", "",
         "## All four candidates (none omitted)", "",
         "| candidate | alpha | screening | iterations | warnings | validation QWK | MAE | RMSE |", "|---|---|---|---|---|---|---|---|"]
    for c, m in tm.items():
        L.append(f"| {c}{' (selected)' if c == chosen else ''} | {m['fit']['alpha']} | {'pass' if m['fit']['screening_passed'] else 'FAIL'} | {m['fit']['n_iter']}/{m['fit']['max_iter']} | {len(m['fit']['warnings'])} | "
                 f"{_q(m['validation']['pooled']['qwk'])} | {m['validation']['pooled']['mae_clipped']:.4f} | {m['validation']['pooled']['rmse_clipped']:.4f} |")
    L += ["", "The screening column is only the iteration-limit rule (iterations < 10000). **The iteration count alone does not establish the LSQR stopping reason or numerical convergence.** "
          "Warnings emitted during fitting and finite-output checks are recorded per candidate in `results/text001/validation_metrics.json`.", "",
          "## Against the two EVAL-001 yardsticks (same 3,120 validation essays)", "",
          "| system | kind | QWK | MAE | RMSE |", "|---|---|---|---|---|"]
    for k, v in cm.items():
        L.append(f"| {k} | {'training-mean constant reference' if k == 'CTRL-MEAN' else 'length-only diagnostic control'} | {_q(v['validation']['pooled']['qwk'])} | {v['validation']['pooled']['mae_clipped']:.4f} | {v['validation']['pooled']['rmse_clipped']:.4f} |")
    L.append(f"| {chosen} | TEXT-001 selected | {_q(b['qwk'])} | {b['mae_clipped']:.4f} | {b['rmse_clipped']:.4f} |")
    co = fd["correlation_of_validation_predictions_with_computed_word_count"]
    L += ["", "## Reading the results (descriptive)", "",
          f"- Prediction-length association on validation essays (Pearson): true scores {co['true_score_vs_word_count']['pearson']:.3f}; CTRL-LEN {co['CTRL-LEN']['pearson']:.3f}; {chosen} {co[chosen]['pearson']:.3f}. "
          "Having no length column does not make the model independent of length.",
          "- Training-fit versus validation QWK (descriptive): " + "; ".join(f"{c} {_q(m['training_fit_descriptive']['pooled']['qwk'])} vs {_q(m['validation']['pooled']['qwk'])}" for c, m in tm.items())
          + ". A large gap for small alpha indicates the model fits the training essays much more closely than unseen essays.",
          "- Subgroup tables (per prompt, by true score, by length group: `results/tables/x06-x08`) are descriptive; nothing is ranked on small cells.",
          "- Validation shares prompts with training: this is not an unseen-prompt evaluation. No claim about fairness, reasoning ability, understanding or educational benefit is made.",
          "- TF-IDF captures lexical patterns. The pipeline is an adaptation, not a replication of a published system.",
          "- The alpha grid was not extended. If the selected alpha is at an end of the grid, the best value may lie outside it: " + (
              "the selected alpha is at the grid boundary." if tm[chosen]["fit"]["alpha"] in (0.1, 100) else "the selected alpha is interior to the grid."), "",
          "## Verification (run in a fresh process; tolerances recorded before the run)", "",
          f"- Reconstruction, repeat-fit and integrity checks (`verify_text001.py`): {'all passed' if ver['all_passed'] else 'FAILED'} ({len(ver['checks'])} checks). The reconstruction uses our own tokeniser and TF-IDF arithmetic from the saved vocabulary, IDF, coefficients and intercept (no scikit-learn vectorizer); the repeat fit shares production code by design. Neither says anything about numerical convergence.",
          f"- scikit-learn metric cross-check (no `evaluation.py` calls) of the saved pooled QWK, MAE and RMSE from the saved integer/clipped predictions: {'all passed' if cc['all_passed'] else 'FAILED'} ({len(cc['checks'])} checks, tolerance 1e-9).",
          "- Numerical details: `results/tables/x11_text001_verification.md`.", ""]
    (PROJECT / "reports" / "text001_results_report.md").write_text("\n".join(L), encoding="utf-8")


def make_text_figures(tm, sel, cm, diag):
    """Figures 10-13 from saved TEXT-001 results only."""
    import textwrap
    import numpy as _np
    ids = list(tm)
    chosen = sel["selection"]["selected"]

    def foot(fig, bottom=0.2):
        fig.subplots_adjust(bottom=bottom)
        fig.text(0.01, 0.01, textwrap.fill("Source: results/text001/validation_metrics.json (TEXT-001, validation essays). Descriptive candidate results; not final or test results; "
                                           "the selected value is not an unbiased performance estimate.", 100), fontsize=7, color=MUTED, ha="left", va="bottom")

    # F10: QWK and MAE by alpha with the controls as reference lines
    alphas = [tm[c]["fit"]["alpha"] for c in ids]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, key, lab in ((axes[0], "qwk", "Validation pooled QWK"), (axes[1], "mae", "Validation MAE (clipped)")):
        vals = [tm[c]["validation"]["pooled"]["qwk"]["qwk"] if key == "qwk" else tm[c]["validation"]["pooled"]["mae_clipped"] for c in ids]
        ref = {k: (v["validation"]["pooled"]["qwk"]["qwk"] if key == "qwk" else v["validation"]["pooled"]["mae_clipped"]) for k, v in cm.items()}
        ax.axhline(ref["CTRL-LEN"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(alphas[0], ref["CTRL-LEN"], " CTRL-LEN (length-only control)", fontsize=7, color=MUTED, va="bottom")
        ax.plot(alphas, vals, color=BLUE, linewidth=1.6, marker="o", markersize=6, zorder=3)
        for a_, v_, c in zip(alphas, vals, ids):
            # labels are offset in points so they never sit under the selection ring or on the line
            if c == chosen:                                    # selected point: label placed where no line passes
                off, ha = ((-12, -19), "right") if key == "qwk" else ((9, -17), "left")
            else:
                off, ha = ((9, -15) if (key == "mae" and a_ == 10) else (9, 7)), "left"
            ax.annotate(f"{v_:.3f}" + ("" if tm[c]["fit"]["screening_passed"] else " (ineligible)"), xy=(a_, v_),
                        xytext=off, textcoords="offset points", fontsize=8, color=INK, ha=ha)
        ax.margins(x=0.12, y=0.14)
        sc = [a for a, c in zip(alphas, ids) if c == chosen][0]
        ax.scatter([sc], [vals[ids.index(chosen)]], s=130, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4)
        ax.set_xscale("log"); ax.set_xticks(alphas); ax.set_xticklabels([str(a) for a in alphas])
        ax.set_xlabel("Ridge alpha (log scale)", fontsize=9, color=INK); ax.set_ylabel(lab, fontsize=9, color=INK)
        style(ax)
    fig.suptitle("TEXT-001 candidates on validation essays (circled = selected; dashed = length-only control)", x=0.01, ha="left", fontsize=10, color=INK)
    foot(fig, 0.24)
    save(fig, "fig10_text001_qwk_mae_by_alpha")

    # F11: confusion matrix of the selected candidate
    cmx = tm[chosen]["validation"]["confusion_matrix"]
    arr = cmx["counts"]; vmax = max(max(r) for r in arr)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(arr, cmap="Blues", vmin=0, vmax=vmax)
    for i, r in enumerate(arr):
        for j, v in enumerate(r):
            if v:
                ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(6)); ax.set_xticklabels(cmx["categories"]); ax.set_yticks(range(6)); ax.set_yticklabels(cmx["categories"])
    ax.set_xlabel("Integer prediction", fontsize=9, color=INK); ax.set_ylabel("True score", fontsize=9, color=INK)
    ax.set_title(f"{chosen}: QWK {_q(tm[chosen]['validation']['pooled']['qwk'])}", loc="left", fontsize=9.5, color=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    foot(fig, 0.22)
    save(fig, "fig11_text001_confusion_selected")

    # F12: MAE by true score: three systems (fixed order), legend + end labels
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    series = [("CTRL-MEAN", cm["CTRL-MEAN"], MUTED, (0, (2, 2))), ("CTRL-LEN", cm["CTRL-LEN"], "#9bb7d4", "-"), (chosen, tm[chosen], BLUE, "-")]
    for name, m, col, ls in series:
        rows = m["validation"]["mae_by_true_score"]
        xs, ys = [r["true_score"] for r in rows], [r["mae_clipped"] for r in rows]
        ax.plot(xs, ys, color=col, linestyle=ls, linewidth=1.8, marker="o", markersize=5, label=name, zorder=3)
        ax.text(xs[-1] + 0.08, ys[-1], f"{ys[-1]:.2f}", fontsize=8, color=INK, va="center")
    ax.set_xlabel("True holistic score", fontsize=9, color=INK); ax.set_ylabel("MAE (clipped predictions)", fontsize=9, color=INK)
    ax.set_title("MAE by true score: the two yardsticks and the selected TEXT-001 candidate", loc="left", fontsize=9.5, color=INK)
    ax.set_xlim(0.7, 6.6); ax.legend(frameon=False, fontsize=8, loc="upper center"); style(ax)
    foot(fig, 0.22)
    save(fig, "fig12_text001_mae_by_true_score")

    # F13: predictions versus essay length (descriptive diagnostic; saved diagnostic CSV)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    d = diag.sort_values("computed_word_count")
    ax.scatter(d["computed_word_count"], d[f"raw_{chosen}"].clip(1, 6), s=6, color=BLUE, alpha=0.35, linewidth=0, label=f"{chosen} (clipped raw prediction)", zorder=2)
    ax.plot(d["computed_word_count"], d["raw_CTRL-LEN"].clip(1, 6), color=INK, linewidth=1.5, label="CTRL-LEN (length-only line)", zorder=3)
    ax.set_xlabel("Essay length (computed word count)", fontsize=9, color=INK); ax.set_ylabel("Predicted score", fontsize=9, color=INK)
    ax.set_title("Validation predictions versus essay length (descriptive diagnostic)", loc="left", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right", markerscale=3); style(ax)
    foot(fig, 0.22)
    save(fig, "fig13_text001_prediction_vs_length")


def make_token_tables(ta, lens):
    """ENCODER-001 token-coverage tables from the saved audit (training essays only; counts, no text)."""
    R = ta["results"]
    names = {"bert_uncased_hf": "bert-base-uncased (transformers fast)", "deberta_v3_hf": "deberta-v3-base (transformers wrapper)", "deberta_v3_spm": "deberta-v3-base (SentencePiece direct)"}
    write_table("k01_token_length_quantiles", ["tokenizer (content tokens, no special tokens)", "essays", "min", "p5", "p25", "median", "p75", "p95", "p99", "max", "mean", "median tokens per word"],
                [[names[k], r["tokens"]["n"], int(r["tokens"]["min"])] + [int(r["tokens"]["quantiles"][q]) for q in ("p5", "p25", "p50", "p75", "p95", "p99")]
                 + [int(r["tokens"]["max"]), f"{r['tokens']['mean']:.1f}", f"{r['tokens_per_word']['quantiles']['p50']:.3f}"] for k, r in R.items()])
    write_table("k02_budget_coverage", ["tokenizer", "special tokens added", "content budget (512 - special)", "essays exceeding", "% exceeding", "longer than 2x budget",
                                        "head truncation: share of all tokens kept", "essays whose ending is discarded", "tokens dropped per exceeding essay (median / max)",
                                        "% of exceeding essays losing more than 25%"],
                [[names[k], r["special_token_allowance"], r["content_budget_tokens"], f"{r['exceeding_budget']['essays']:,}", f"{100 * r['exceeding_budget']['share']:.1f}",
                  r["exceeding_budget"]["longer_than_multiples"]["2x"], f"{100 * r['head_truncation']['pooled_share_of_all_tokens_retained']:.1f}%",
                  f"{r['head_truncation']['essays_with_ending_discarded']:,}", f"{r['head_truncation']['tokens_dropped_per_exceeding_essay']['median']:.0f} / {r['head_truncation']['tokens_dropped_per_exceeding_essay']['max']:.0f}",
                  f"{100 * r['head_truncation']['share_of_exceeding_essays_losing_more_than_25_percent']:.1f}"] for k, r in R.items()])
    rows = []
    for k, r in R.items():
        for pol, key in (("head truncation (1 sequence, tail discarded)", None), ("even chunks, no overlap, nothing discarded", "even_chunks_no_overlap"), ("sliding windows, 128-token overlap, nothing discarded", "sliding_windows_overlap_128")):
            if key is None:
                rows.append([names[k], pol, "1", "1.00", f"{ta['data']['essays']:,}", f"{100 * r['head_truncation']['pooled_share_of_all_tokens_retained']:.1f}%"])
            else:
                c = r[key]
                rows.append([names[k], pol, " / ".join(f"{n}: {v:,}" for n, v in c["chunks_per_essay_distribution"].items()), f"{c['mean_chunks_per_essay']:.2f}", f"{c['total_chunks']:,}", "100%"])
    write_table("k03_input_policy_options", ["tokenizer", "input policy", "essays by number of sequences", "mean sequences per essay", "encoder sequences per epoch", "share of tokens seen"], rows)
    rb, rd = R["bert_uncased_hf"], R["deberta_v3_spm"]
    write_table("k04_exceeding_budget_by_score", ["true score (training)", "essays", "% exceeding budget: bert-base-uncased", "% exceeding budget: deberta-v3-base (SentencePiece)", "mean tokens: bert-base-uncased", "mean tokens: deberta-v3-base"],
                [[g["key"], g["n"], f"{100 * g['share_exceeding_budget']:.1f}", f"{100 * h['share_exceeding_budget']:.1f}", f"{g['mean_tokens']:.0f}", f"{h['mean_tokens']:.0f}"]
                 for g, h in zip(rb["by_true_score"], rd["by_true_score"])])
    write_table("k05_exceeding_budget_by_prompt", ["prompt (training)", "essays", "% exceeding budget: bert-base-uncased", "% exceeding budget: deberta-v3-base (SentencePiece)", "median tokens: deberta-v3-base"],
                [[g["key"].strip('"'), g["n"], f"{100 * g['share_exceeding_budget']:.1f}", f"{100 * h['share_exceeding_budget']:.1f}", f"{h['median_tokens']:.0f}"] for g, h in zip(rb["by_prompt"], rd["by_prompt"])])
    cc = ta["cross_checks"]
    d = cc["deberta_hf_vs_sentencepiece"]
    write_table("k06_tokenizer_cross_checks", ["check", "result"], [
        ["BERT: transformers fast tokenizer vs independent WordPiece implementation", f"{cc['bert_hf_vs_independent_wordpiece']['essays_with_different_count']} of {cc['bert_hf_vs_independent_wordpiece']['essays']:,} essays differ in token count"],
        ["DeBERTa: transformers wrapper vs the checkpoint's own SentencePiece model", f"{d['essays_with_different_count']:,} of {d['essays']:,} essays differ ({100 * d['share_different']:.1f}%); max difference {d['max_abs_difference']} tokens"],
        ["DeBERTa unknown tokens: transformers wrapper / SentencePiece", f"{cc['deberta_unknown_tokens']['hf_essays_with_unknown']:,} essays / {cc['deberta_unknown_tokens']['spm_essays_with_unknown']} essays"]]
        + [[f"unknown-token source (transformers wrapper): {x['codepoints']} ({', '.join(x['names'])})", f"{x['unknown_tokens']:,} tokens in {x['essays_affected']:,} essays"] for x in cc["deberta_hf_unknown_token_sources_in_context"][:6]]
        + [["fix_mistral_regex flag", cc["fix_mistral_regex_flag"]]])
    ch = ta["checkpoints"]
    write_table("k07_checkpoint_provenance", ["item", "value"], [[f"{r} revision (commit)", v["revision"]] for r, v in ch.items()]
                + [[f"{r}: {f} SHA-256", h] for r, v in ch.items() for f, h in v["tokenizer_files_sha256"].items() if f in ("vocab.txt", "tokenizer.json", "spm.model", "config.json")]
                + [["weights downloaded", ta["weights_downloaded"]], ["training run", ta["training_run"]],
                   ["data audited", f"{ta['data']['partition']} ({ta['data']['essays']:,} essays); validation text read: {ta['data']['validation_text_read']}; test text read: {ta['data']['test_text_read']}"],
                   ["versions", ", ".join(f"{k} {v}" for k, v in ta["environment"].items() if k in ("python", "transformers", "tokenizers", "sentencepiece"))], ["command", ta["command"]]])


def write_token_report(ta):
    R = ta["results"]
    b, d, sp = R["bert_uncased_hf"], R["deberta_v3_hf"], R["deberta_v3_spm"]
    cc = ta["cross_checks"]
    top = cc["deberta_hf_unknown_token_sources_in_context"][0]
    L = ["# ENCODER-001 training-only token-coverage report", "",
         "**Status: descriptive audit of SPLIT-001 TRAINING essays (12,473). Tokenizer files only: no model weights were downloaded and no model was trained.** "
         "Validation and test text were not read. Per-essay counts are saved; essay text is not. The audit informs the input policy in `docs/encoder001_specification.md` (proposed).", "",
         f"- Command: `{ta['command']}`; runtime {ta['runtime_seconds']['total']:.0f} s; started {ta['started_utc']}.",
         f"- Checkpoint revisions (tokenizer files): bert-base-uncased `{ta['checkpoints']['google-bert/bert-base-uncased']['revision']}`; deberta-v3-base `{ta['checkpoints']['microsoft/deberta-v3-base']['revision']}`.",
         "- Budget: both checkpoints declare 512 positions; both add 2 special tokens ([CLS], [SEP]) per sequence, leaving a **510-token content budget**. For DeBERTa-v3 (relative attention) 512 is the declared configuration, not a validated limit.", "",
         "## Findings", "",
         f"1. **A large share of essays does not fit.** {100 * b['exceeding_budget']['share']:.1f}% of training essays exceed 510 tokens with bert-base-uncased ({b['exceeding_budget']['essays']:,}) and {100 * sp['exceeding_budget']['share']:.1f}% with deberta-v3-base ({sp['exceeding_budget']['essays']:,}). "
         f"Median length is {b['tokens']['quantiles']['p50']:.0f} / {sp['tokens']['quantiles']['p50']:.0f} tokens; p95 {b['tokens']['quantiles']['p95']:.0f} / {sp['tokens']['quantiles']['p95']:.0f}; maximum {b['tokens']['max']:.0f} / {sp['tokens']['max']:.0f}.",
         f"2. **Head truncation would systematically remove endings, and mostly from high-scoring essays.** It keeps {100 * b['head_truncation']['pooled_share_of_all_tokens_retained']:.1f}% (BERT) / {100 * sp['head_truncation']['pooled_share_of_all_tokens_retained']:.1f}% (DeBERTa) of all tokens but discards the ending of every exceeding essay "
         f"(median {b['head_truncation']['tokens_dropped_per_exceeding_essay']['median']:.0f} / {sp['head_truncation']['tokens_dropped_per_exceeding_essay']['median']:.0f} tokens, up to {b['head_truncation']['tokens_dropped_per_exceeding_essay']['max']:.0f} / {sp['head_truncation']['tokens_dropped_per_exceeding_essay']['max']:.0f}). "
         "By true score, the share of essays exceeding the budget is " + ", ".join(f"score {g['key']}: {100 * g['share_exceeding_budget']:.0f}%" for g in sp["by_true_score"]) + " (DeBERTa SentencePiece counts). Length and score are strongly associated "
         f"(Spearman {sp['spearman_tokens_vs_true_score']:.2f}), so truncation would confound what the model can see with the label.",
         f"3. **Chunking keeps every token at modest cost.** Even, non-overlapping chunks of at most 510 tokens give at most {sp['even_chunks_no_overlap']['max_chunks']} chunks; mean {sp['even_chunks_no_overlap']['mean_chunks_per_essay']:.2f} per essay, "
         f"{sp['even_chunks_no_overlap']['total_chunks']:,} sequences per epoch versus {ta['data']['essays']:,} for truncation.",
         f"4. **The transformers DeBERTa wrapper is not faithful to the checkpoint's SentencePiece model on this data.** {cc['deberta_hf_vs_sentencepiece']['essays_with_different_count']:,} essays ({100 * cc['deberta_hf_vs_sentencepiece']['share_different']:.1f}%) get a different token count; "
         f"{cc['deberta_unknown_tokens']['hf_essays_with_unknown']:,} essays receive [UNK] tokens (SentencePiece: {cc['deberta_unknown_tokens']['spm_essays_with_unknown']}). The main source is {top['codepoints']} ({', '.join(top['names'])}): {top['unknown_tokens']:,} unknown tokens in {top['essays_affected']:,} essays; "
         "accent and control characters add a few hundred more. The warning-suggested flag `fix_mistral_regex=True` was tested and made counts worse, so it is not used. The ids of SentencePiece and the wrapper coincide, so SentencePiece can be used directly.",
         f"5. **BERT's tokenizer is faithful here:** the transformers fast tokenizer and an independent WordPiece implementation written for this audit agree on all {cc['bert_hf_vs_independent_wordpiece']['essays']:,} essays; no unknown tokens.", "",
         "See tables `k01`-`k07` and figures 14-16.", "",
         "## Limits", "",
         "- Counts are tokenizer counts for training essays only; validation and test lengths were deliberately not examined at this stage.",
         "- A 512 budget is the declared configuration of both checkpoints. Nothing here shows that either model processes longer inputs well; no such claim is adopted.",
         "- These are descriptive facts about the data, not a performance result for any encoder.", ""]
    (PROJECT / "reports" / "encoder001_token_coverage_report.md").write_text("\n".join(L), encoding="utf-8")


def make_token_figures(ta, lens):
    import textwrap
    import numpy as _np
    R = ta["results"]
    run = "ENCODER-001 token audit, SPLIT-001 training essays"

    def foot(fig, bottom=0.2):
        fig.subplots_adjust(bottom=bottom)
        fig.text(0.01, 0.01, textwrap.fill(f"Source: results/encoder001_token_audit ({run}). Descriptive; tokenizer counts only; no model was trained.", 95), fontsize=7, color=MUTED, ha="left", va="bottom")

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bins = _np.arange(0, 1900, 25)
    for col, lab, c, ls in (("tokens_bert_uncased_hf", "bert-base-uncased", MUTED, (0, (3, 2))), ("tokens_deberta_v3_spm", "deberta-v3-base (SentencePiece)", BLUE, "-")):
        h, e = _np.histogram(lens[col], bins=bins)
        ax.step(e[:-1], h, where="post", color=c, linestyle=ls, linewidth=1.6, label=f"{lab}: {100 * (lens[col] > 510).mean():.1f}% exceed 510")
    ax.axvline(510, color=INK, linewidth=1)
    ax.text(520, ax.get_ylim()[1] * 0.93, "510-token content budget", fontsize=8, color=INK, va="top")
    ax.set_xlabel("Essay length in content tokens (no special tokens)", fontsize=9, color=INK); ax.set_ylabel("Training essays per 25-token bin", fontsize=9, color=INK)
    ax.set_title("Token length of the 12,473 training essays", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.86)); style(ax)
    foot(fig, 0.22); save(fig, "fig14_token_length_distribution")

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    gb, gd = R["bert_uncased_hf"]["by_true_score"], R["deberta_v3_spm"]["by_true_score"]
    xs = _np.arange(len(gb)); w = 0.38
    ax.bar(xs - w / 2, [100 * g["share_exceeding_budget"] for g in gb], w, color=MUTED, label="bert-base-uncased")
    ax.bar(xs + w / 2, [100 * g["share_exceeding_budget"] for g in gd], w, color=BLUE, label="deberta-v3-base (SentencePiece)")
    for x, g in zip(xs + w / 2, gd):
        ax.text(x, 100 * g["share_exceeding_budget"] + 1.5, f"{100 * g['share_exceeding_budget']:.0f}%", ha="center", fontsize=8, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"{g['key']}\nn={g['n']:,}" for g in gd], fontsize=8)
    ax.set_ylim(0, 112); ax.set_xlabel("True holistic score", fontsize=9, color=INK); ax.set_ylabel("Essays exceeding the 510-token budget (%)", fontsize=9, color=INK)
    ax.set_title("Truncation would hit high-scoring essays hardest", loc="left", fontsize=10, color=INK); ax.legend(frameon=False, fontsize=8, loc="upper left"); style(ax)
    foot(fig, 0.27); save(fig, "fig15_exceeding_budget_by_score")

    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    dist = R["deberta_v3_spm"]["even_chunks_no_overlap"]["chunks_per_essay_distribution"]
    ks = list(dist); vs = [dist[k] for k in ks]
    ax.bar(ks, vs, color=BLUE, width=0.6)
    for k, v in zip(ks, vs):
        ax.text(k, v + 120, f"{v:,}", ha="center", fontsize=8, color=INK)
    ax.set_xlabel("Chunks per essay (even split, at most 510 tokens each, no overlap)", fontsize=9, color=INK); ax.set_ylabel("Training essays", fontsize=9, color=INK)
    ax.set_title("Chunking keeps every token: at most 4 chunks per essay (deberta-v3-base)", loc="left", fontsize=9.5, color=INK); ax.set_ylim(0, max(vs) * 1.12); style(ax)
    foot(fig, 0.22); save(fig, "fig16_chunks_per_essay")


def make_pilot_tables(tv, lc, nc, pr, pj):
    """ENCODER-001 implementation-check and pilot tables from saved results (training essays only; no text)."""
    te = tv["training_essays"]
    write_table("p01_tokenization_validation", ["item", "result"], [
        ["reference", f"original slow tokenizer ({tv['environments']['reference']['tokenizer_class']}, is_fast={tv['environments']['reference']['is_fast']}, transformers {tv['environments']['reference']['transformers']})"],
        ["special tokens (PAD, CLS, SEP, UNK) consistent across reference, direct SentencePiece and wrapper ids", tv["special_tokens_consistent"]],
        ["synthetic cases: direct SentencePiece identical to the reference", f"{tv['synthetic']['identical_to_reference']} of {tv['synthetic']['cases']}"],
        ["synthetic cases: transformers 5.x wrapper identical to the reference", f"{tv['synthetic']['wrapper_v5_identical_to_reference']} of {tv['synthetic']['cases']}"],
        ["training essays: identical ids (length and SHA-256 of the id sequence)", f"{te['identical']:,} of {te['compared']:,}"],
        ["training essays: differences / empty / invalid ids", f"{te['different_count']} / {te['empty']} / {te['invalid_ids']}"],
        ["legitimate unknown tokens under SentencePiece (essays / tokens)", f"{te['with_unknown']} / {te['unknown_tokens']}"],
        ["unexplained differences", tv["unexplained_differences"]], ["verdict (zero unexplained differences)", tv["verdict_zero_unexplained_differences"]],
        ["policy", tv["policy"]]] + [[f"category {c}: direct / wrapper identical", f"{v['direct_identical']}/{v['cases']} / {v['wrapper_identical']}/{v['cases']}"] for c, v in tv["synthetic"]["by_category"].items()])
    write_table("p02_tokenization_cases", ["case", "category", "tokens (reference)", "tokens (direct)", "direct identical", "wrapper v5 identical", "unknown (direct)", "unknown (wrapper)"],
                [[r["case"], r["category"], r["reference_tokens"], r["direct_tokens"], r["identical_to_reference"], r["wrapper_v5_identical_to_reference"], r["direct_unknown"], r["wrapper_unknown"]] for r in tv["synthetic"]["rows"]])
    write_table("p03_numerical_checks", ["check", "measured", "tolerance", "result"], [[c["check"], c["measured"], c["tolerance"], "pass" if c["passed"] else "FAIL"] for c in nc["checks"]])
    w = lc
    write_table("p04_load_and_backend_check", ["item", "value"], [
        ["pinned weights SHA-256", w["weights_sha256"]], ["missing / unexpected / mismatched keys", f"{w['n_missing_keys']} / {w['n_unexpected_keys']} (pre-training heads only) / {w['n_mismatched_keys']}"],
        ["parameters: total / word-embedding matrix / backbone", f"{w['parameters']['total']:,} / {w['parameters']['word_embedding_matrix']:,} / {w['parameters']['backbone_excluding_word_embeddings']:,}"],
        ["model card", w["parameters"]["model_card"]],
        ["MPS vs CPU essay vectors (6 real training essays): max abs / relative / min cosine", f"{w['mps_vs_cpu']['max_abs_difference']:.2e} / {w['mps_vs_cpu']['relative_max']:.2e} / {min(w['mps_vs_cpu']['cosine_similarity_per_essay']):.8f}"]])
    cf = pr["configurations"]
    mf = pr["manifest"]
    rows = []
    for c in cf:
        t = c.get("training")
        rows.append([c["name"], c["status"], c["finite"], c["stress_passed"], (f"{t['essays_per_second_median']:.3f}" if t else "-"), (f"{t['chunks_per_second_median']:.2f}" if t else "-"),
                     (f"{t['chunks_per_second_p5']:.2f}" if t else "-"), (f"{t['seconds_median']:.1f}" if t else "-"), (f"{t['seconds_p95']:.1f}" if t else "-"),
                     (f"{c['load_seconds']:.1f}" if "load_seconds" in c else "-"), (c.get("error") or "")[:120]])
    write_table("p05_pilot_configurations", ["configuration (micro-batch essays, gradient checkpointing)", "status", "finite loss and gradients", "stress check passed", "essays/s (median)", "chunks/s (median)",
                                              "chunks/s (5th percentile)", "step seconds (median)", "step seconds (95th percentile)", "weight load seconds", "error"], rows)
    write_table("p06_pilot_memory_stress", ["configuration", "real longest essays: after forward (MB)", "after backward (MB)", "synthetic worst case: after forward (MB)", "after backward (MB)", "peak resident memory of the process (MB)", "metric"],
                [[c["name"], f"{c['stress']['real_longest_essays']['after_forward_max_mb']:.0f}", f"{c['stress']['real_longest_essays']['after_backward_max_mb']:.0f}",
                  f"{c['stress']['synthetic_worst_case']['after_forward_mb']:.0f}", f"{c['stress']['synthetic_worst_case']['after_backward_mb']:.0f}",
                  f"{c['stress']['real_longest_essays']['peak_rss_mb']:.0f}", c["stress"]["real_longest_essays"]["memory_metric"]] for c in cf if c.get("stress")])
    if pj:
        rows = []
        for k in ("central", "pessimistic"):
            q = pj[k]
            rows.append([k, f"{q['train_epoch_seconds'] / 60:.1f}", f"{q['validation_pass_seconds'] / 60:.1f}", f"{q['checkpoint_seconds_per_run'] / 60:.1f}", f"{q['load_seconds_per_run']:.0f}", f"{q['per_run_seconds'] / 3600:.2f}",
                         f"{q['total_hours']:.1f}", f"{q['total_hours_with_contingency']:.1f}", f"{pj['gate_hours']}", "pass" if q["total_hours_with_contingency"] <= pj["gate_hours"] else "EXCEEDS"])
        write_table("p07_projection", ["projection", "training epoch (min)", "validation pass (min)", "checkpoint saves per run (min)", "load per run (s)", "one run (h)", "six runs (h)", "six runs + 25% contingency (h)", "gate (h)", "vs gate"], rows)
    ck = mf.get("checkpoint_timing")
    if ck and pj:
        from encoder001_pilot import project_total as _pt
        rows = []
        rmax = mf["environment"]["mps_recommended_max_memory_gb"] * 1024
        for c in cf:
            if c.get("training") and c["status"] == "ok":
                q = _pt(c["training"]["chunks_per_second_median"], c["inference"]["chunks_per_second"], c["load_seconds"], ck["save_weights_seconds"], ck["save_optimizer_seconds"])
                mem = c["stress"]["synthetic_worst_case"]["after_backward_mb"]
                rows.append([c["name"], f"{c['training']['essays_per_second_median']:.3f}", f"{q['total_hours']:.1f}", f"{q['total_hours_with_contingency']:.1f}", "pass" if q["total_hours_with_contingency"] <= pj["gate_hours"] else "EXCEEDS",
                             f"{max(mem, c['stress']['real_longest_essays']['after_backward_max_mb']) / 1024:.1f}", f"{100 * (1 - max(mem, c['stress']['real_longest_essays']['after_backward_max_mb']) / rmax):.0f}%"])
        write_table("p09_projection_by_configuration", ["configuration", "essays/s (median)", "six runs, central (h)", "with 25% contingency (h)", "vs 48 h gate", "highest sampled memory in the stress check (GB)",
                                                        "headroom below the MPS recommended maximum"], rows)
    write_table("p08_pilot_provenance", ["item", "value"], [
        ["primary measurement (automatic CPU fallback disabled)", mf["primary_measurement"]], ["PYTORCH_ENABLE_MPS_FALLBACK", mf["environment"]["PYTORCH_ENABLE_MPS_FALLBACK"]],
        ["device / chip / memory", f"{mf['environment']['device']} / {mf['environment']['chip']} / {mf['environment']['memory_gb']:.0f} GB (MPS recommended max {mf['environment']['mps_recommended_max_memory_gb']:.1f} GB)"],
        ["versions", f"python {mf['environment']['python']}, torch {mf['environment']['torch']}, numpy {mf['environment']['numpy']}"], ["platform", mf["environment"]["platform"]],
        ["pre-run record SHA-256", mf["inputs"]["prerun_record"]], ["specification SHA-256", mf["inputs"]["specification"]], ["pinned weights (revision, SHA-256)", f"{mf['inputs']['weights']['revision']} {mf['inputs']['weights']['sha256']}"],
        ["pilot subset hash (training essays only)", mf["inputs"]["pilot_subset_hash"]], ["validation text used / test data used", f"{mf['inputs']['validation_text_used']} / {mf['inputs']['test_data_used']}"],
        ["pilot weights saved / full runs started", f"{mf['pilot_weights_saved']} / {mf['full_runs_started']}"], ["command", mf["command"]],
        ["thermal state before", mf["environment"]["thermal_before"][:200]], ["thermal state after", mf["environment"]["thermal_after"][:200]]])


def write_pilot_report(tv, lc, nc, pr, pj):
    mf, cf = pr["manifest"], pr["configurations"]
    rec = mf["recommendation"]
    L = ["# ENCODER-001 implementation checks and feasibility pilot report", "",
         "**Status: pilot measurements and implementation checks only. No full fine-tuning run was started; no validation or test data was used; all pilot weights were discarded.** "
         "Governing documents: `docs/encoder001_specification.md` with Amendment A1 (hashes recorded before any weights download or pilot in `docs/encoder001_prerun_hashes.json`).", "",
         f"- Hardware/software: {mf['environment']['chip']}, {mf['environment']['memory_gb']:.0f} GB unified memory (MPS recommended maximum {mf['environment']['mps_recommended_max_memory_gb']:.1f} GB), torch {mf['environment']['torch']}, {mf['environment']['platform']}.",
         f"- Primary measurement: automatic CPU fallback **disabled** (`PYTORCH_ENABLE_MPS_FALLBACK={mf['environment']['PYTORCH_ENABLE_MPS_FALLBACK']}`); synchronised timing after {cf[0]['warmup_steps_excluded']} warm-up steps; pre-specified learning rate 2e-5, seed 1, 30 optimisation steps at effective batch 16 on a fixed 192-essay training subset.",
         f"- Pinned weights: revision `{mf['inputs']['weights']['revision']}`, SHA-256 `{mf['inputs']['weights']['sha256']}` (matches the repository's published hash).", "",
         "## 1. Tokenisation validation (Amendment A1, item 1)", "",
         f"Direct SentencePiece ids are identical to the checkpoint's original slow tokenizer on {tv['synthetic']['identical_to_reference']} of {tv['synthetic']['cases']} synthetic cases (whitespace, punctuation, accents, control characters, soft hyphen, mojibake, emoji, CJK, long word, empty input) "
         f"and on {tv['training_essays']['identical']:,} of {tv['training_essays']['compared']:,} training essays; special-token ids are consistent; **zero unexplained differences**. "
         f"The transformers 5.x wrapper matches the reference on only {tv['synthetic']['wrapper_v5_identical_to_reference']} of {tv['synthetic']['cases']} synthetic cases. Legitimate unknown tokens under SentencePiece in the training essays: {tv['training_essays']['unknown_tokens']}. "
         "Empty input and ids outside the embedding table are errors; unknown tokens are only counted.", "",
         "## 2. Numerical implementation checks", "", "| check | measured | tolerance | result |", "|---|---|---|---|"]
    L += [f"| {c['check']} | {c['measured']} | {c['tolerance']} | {'pass' if c['passed'] else 'FAIL'} |" for c in nc["checks"]]
    L += ["", f"Real-model load check: {lc['n_missing_keys']} missing keys, {lc['n_unexpected_keys']} unexpected keys (pre-training heads only), {lc['parameters']['total']:,} parameters; MPS and CPU essay vectors agree to a relative {lc['mps_vs_cpu']['relative_max']:.1e}.", "",
          "## 3. Pilot measurements (post-warm-up, synchronised)", "",
          "| configuration | status | essays/s (median) | chunks/s (median / 5th pct) | step s (median / 95th pct) | stress check |", "|---|---|---|---|---|---|"]
    for c in cf:
        t = c.get("training")
        L.append(f"| {c['name']} | {c['status']} | " + (f"{t['essays_per_second_median']:.3f} | {t['chunks_per_second_median']:.2f} / {t['chunks_per_second_p5']:.2f} | {t['seconds_median']:.1f} / {t['seconds_p95']:.1f}" if t else f"- | - | - ({c['error']})")
                 + f" | {'passed' if c['stress_passed'] else 'not passed'} |")
    L += ["", f"**Recommended setting (pre-specified rule): {('micro-batch ' + str(rec['micro_batch_essays']) + ' essays, gradient checkpointing ' + ('on' if rec['gradient_checkpointing'] else 'off')) if rec.get('recommended') else 'none: no configuration passed every check'}.** "
          "Effective batch stays 16 essays; accumulation = 16 / micro-batch. Memory figures are samples after the forward and backward passes, not a true peak (see table p06 for each configuration).", ""]
    if pj:
        c, p = pj["central"], pj["pessimistic"]
        L += ["## 4. Projection of the six full runs (estimate, not a promise)", "",
              f"Basis: configuration `{pj['basis_configuration']}`. One run = 4 epochs x (training epoch {c['train_epoch_seconds'] / 60:.0f} min + validation pass {c['validation_pass_seconds'] / 60:.1f} min) + checkpoint saves {c['checkpoint_seconds_per_run'] / 60:.1f} min + load {c['load_seconds_per_run']:.0f} s = {c['per_run_seconds'] / 3600:.2f} h.",
              f"- **Central** (median throughput): six runs {c['total_hours']:.1f} h; **with the 25% contingency {c['total_hours_with_contingency']:.1f} h** against the 48-hour gate: **{'PASSES' if pj['gate_passed_central_with_contingency'] else 'FAILS'}**.",
              f"- **Pessimistic** (5th-percentile throughput): {p['total_hours']:.1f} h; with contingency {p['total_hours_with_contingency']:.1f} h ({'EXCEEDS the gate: a risk' if pj['pessimistic_exceeds_gate_risk'] else 'within the gate'}).",
              "- Sensitivity to the assumed validation chunks per essay (1.30 / 1.403 / 1.50): " + ", ".join(f"{k}: {v:.1f} h" for k, v in pj["sensitivity_validation_chunks_per_essay"].items()) + " (with contingency).",
              "", "Assumptions and what is not captured:"] + [f"- {a_}" for a_ in pj["assumptions"]] + [""]
    if pj and mf.get("checkpoint_timing"):
        from encoder001_pilot import project_total as _pt
        rmax = mf["environment"]["mps_recommended_max_memory_gb"] * 1024
        L += ["## 5. Memory headroom and the alternatives (reported; the pre-specified rule above is not changed)", "",
              "| configuration | essays/s | six runs central incl. contingency (h) | highest sampled memory (GB) | headroom below MPS recommended maximum |", "|---|---|---|---|---|"]
        for c in cf:
            if c.get("training") and c["status"] == "ok":
                q = _pt(c["training"]["chunks_per_second_median"], c["inference"]["chunks_per_second"], c["load_seconds"], mf["checkpoint_timing"]["save_weights_seconds"], mf["checkpoint_timing"]["save_optimizer_seconds"])
                hi = max(c["stress"]["synthetic_worst_case"]["after_backward_mb"], c["stress"]["real_longest_essays"]["after_backward_max_mb"])
                L.append(f"| {c['name']} | {c['training']['essays_per_second_median']:.2f} | {q['total_hours_with_contingency']:.1f} | {hi / 1024:.1f} | {100 * (1 - hi / rmax):.0f}% |")
        L += ["", "Memory is sampled MPS driver-allocated memory, which can include cached blocks, so it overstates the minimum need and is not a true peak. "
              "A configuration close to the recommended maximum passed the stress check but leaves little margin against longer batches, other processes, or a different allocator state over a multi-day run. "
              "All four configurations fit the gate; choosing between the fastest setting and a lower-memory setting is a decision for the owner.", ""]
    L += ["## 6. What this pilot does not establish", "",
          "- It does not choose a learning rate, epoch count or configuration; it uses no validation or test data.",
          "- It does not show that fine-tuning will train well (no learning curve was assessed) nor that the projection will hold over days of continuous running.",
          "- Gradient-norm observation: pre-clipping gradient norms reached " + f"{max(x['grad_norm'] for c in cf if c.get('steps') for x in c['steps']):.0f}" + " against the clipping threshold 1.0 in the pilot (clipping is active early in training); all values stayed finite. This is not a finding about the quality of any learning rate.",
          "- Thermal state: macOS reported no thermal or performance warning before or after the 11-minute pilot; throttling over multi-day runs is unknown.",
          "- The full runs have **not** been started and need owner approval.", ""]
    (PROJECT / "reports" / "encoder001_pilot_report.md").write_text("\n".join(L), encoding="utf-8")


def make_pilot_figures(pr, pj):
    import textwrap
    cf = [c for c in pr["configurations"] if c.get("steps")]

    def foot(fig, bottom=0.2):
        fig.subplots_adjust(bottom=bottom)
        fig.text(0.01, 0.01, textwrap.fill("Source: results/encoder001_pilot (ENCODER-001 feasibility pilot, training essays only, pre-specified learning rate 2e-5 and seed 1). Measurements, not a training result.", 100), fontsize=7, color=MUTED, ha="left", va="bottom")

    # F17 seconds per optimisation step
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    cols = [BLUE, "#7fa8d6", MUTED, "#a7adb7"]
    for col, c in zip(cols, cf):
        ys = [s["seconds"] for s in c["steps"]]
        ax.plot(range(1, len(ys) + 1), ys, color=col, linewidth=1.5, marker="o", markersize=3, label=c["name"])
    ax.axvline(c["warmup_steps_excluded"] + 0.5, color=INK, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(c["warmup_steps_excluded"] + 0.8, ax.get_ylim()[1] * 0.97, "measured steps ->", fontsize=8, color=INK, va="top")
    ax.set_xlabel("Optimisation step (effective batch 16 essays)", fontsize=9, color=INK); ax.set_ylabel("Seconds per step (synchronised)", fontsize=9, color=INK)
    ax.set_title("Pilot: time per optimisation step by hardware configuration", loc="left", fontsize=10, color=INK); ax.legend(frameon=False, fontsize=8, loc="upper right"); style(ax)
    foot(fig, 0.24); save(fig, "fig17_pilot_step_seconds")

    # F18 memory stress
    ok = [c for c in pr["configurations"] if c.get("stress")]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    xs = list(range(len(ok))); w = 0.2
    series = [("real longest essays: after backward", [c["stress"]["real_longest_essays"]["after_backward_max_mb"] / 1024 for c in ok], BLUE),
              ("synthetic worst case: after backward", [c["stress"]["synthetic_worst_case"]["after_backward_mb"] / 1024 for c in ok], "#7fa8d6")]
    for i, (lab, vals, col) in enumerate(series):
        ax.bar([x + (i - 0.5) * 2 * w for x in xs], vals, 2 * w, color=col, label=lab)
        for x, v in zip(xs, vals):
            if v > 15:                                       # tall bars: label inside the bar, clear of the limit line
                ax.text(x + (i - 0.5) * 2 * w, v - 0.5, f"{v:.1f}", ha="center", va="top", fontsize=8, color="white")
            else:
                ax.text(x + (i - 0.5) * 2 * w, v + 0.1, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    rm = pr["manifest"]["environment"]["mps_recommended_max_memory_gb"]
    if rm:
        ax.axhline(rm, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(len(ok) - 0.55, rm - 0.35, f"MPS recommended maximum {rm:.1f} GB", fontsize=8, color=INK, ha="right", va="top")
        ax.set_ylim(0, rm * 1.28)
    ax.set_xticks(xs); ax.set_xticklabels([c["name"] for c in ok], fontsize=8); ax.set_ylabel("MPS driver-allocated memory (GB, sampled)", fontsize=9, color=INK)
    ax.set_title("Memory stress check by configuration", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); style(ax)
    foot(fig, 0.34); save(fig, "fig18_pilot_memory_stress")

    if pj:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        parts = [("training", "#2b6cb0"), ("validation", "#7fa8d6"), ("checkpoints", MUTED), ("load", "#c5daf0")]
        for i, k in enumerate(("central", "pessimistic")):
            q = pj[k]
            bottom = 0.0
            for name, col in parts:
                v = 6 * q["breakdown_hours_per_run"][name] * 1.25
                ax.barh(i, v, left=bottom, color=col, height=0.5, label=name if i == 0 else None)
                bottom += v
            ax.text(bottom + 0.4, i, f"{bottom:.1f} h", va="center", fontsize=9, color=INK)
        ax.axvline(pj["gate_hours"], color=INK, linewidth=1.2)
        ax.text(pj["gate_hours"] + 0.6, 0.5, "48 h gate", fontsize=8, color=INK, va="center", ha="left")
        ax.set_xlim(0, 58)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["central", "pessimistic"]); ax.invert_yaxis()
        ax.set_xlabel("Projected hours for six runs, incl. 25% contingency", fontsize=9, color=INK)
        ax.set_title("Projection against the 48-hour gate (estimate, not a promise)", loc="left", fontsize=10, color=INK); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4); style(ax)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.7)
        foot(fig, 0.36); save(fig, "fig19_pilot_projection")


# ---------------------------------------------------------------- registry --
def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def registry(a, p):
    run = a["run_id"]
    audit_cmd = f"audit run `{run}` (started {a['environment']['started_utc']}); command in the file's run record"
    integ = f"integrity run (started {p['environment']['started_utc']})"
    ev = "evidence build (this script, from saved results)"
    DESC = "Descriptive data audit - final evidence for the data/methods chapter; not experimental results."
    R = []

    def add(path, producer, shows, section, caption, status=DESC):
        R.append(dict(path=path, producer=producer, shows=shows, section=section, caption=caption, status=status))

    add("results/audit_results.json", audit_cmd, "All aggregate audit statistics, run environment, cross-checks.", "Appendix (data audit); source of Ch. 3 numbers", "Machine-readable output of the training-data audit.")
    add("reports/audit_report.md", audit_cmd, "Human-readable audit tables A-F with run-matched interpretation.", "Ch. 3 Data (supporting)", "Training-data audit report.")
    add("reports/analyst_notes.md", "hand-written for run " + run, "Interpretation, unresolved questions and unperformed checks for this run.", "Ch. 3 limitations / threats to validity", "Analyst notes (interpretation separated from measured facts).")
    add("results/conflicts_essay_id.csv", audit_cmd, "The one essay_id value that merges two essays (row refs, value hashes).", "Ch. 3 Data quality", "Identifier collision in essay_id (lossy form).")
    add("results/text_matches_essay_id_comp.csv", audit_cmd, "The whitespace-only duplicate pair within training.", "Ch. 3 Data quality", "Whitespace-normalised text match within the training file.")
    PREP = "Data preparation record - final for policy CC-001; contains no model results."
    BEFORE = "BEFORE-exclusion evidence (historical, kept unchanged); superseded as the preparation gate by the residual check."
    add("results/partition_integrity.json", integ, "Train/test identity and text overlap counts; ZIP verification.", "Appendix; Ch. 3 partition integrity", "Machine-readable partition-integrity results (before any exclusion).", BEFORE)
    add("reports/partition_integrity_report.md", integ, "Readable partition-integrity report; shows 1 near-duplicate across partitions.", "Ch. 3 Data (partition integrity)", "Train-test partition-integrity report (before exclusion).", BEFORE)
    add("results/partition_overlaps.csv", integ, "Listing of the cross-partition overlaps (ids and hash prefix only).", "Ch. 3 Data quality", "Cross-partition overlap listing (before exclusion).", BEFORE)
    add("docs/source_documentation.md", "manual documentation review, 2026-10-21; updated 2026-10-21 with direct reading of the rubric PDFs and the PERSUADE 2.0 preprint", "What the official README, the rubric files and the preprint verify (1-6 holistic scale, rater procedure) and what remains unresolved (published article, final-score derivation, column definitions, checksums).", "Ch. 3 Data source & licence; rubric description", "Source-documentation verification.", "Documentation record - rubric/scale now read from primary files; named items unresolved.")
    pol = "policy CC-001 runs (exclusion build, residual check, preparation, verification; see logs)"
    add("policies/CC-001_exclusion_manifest.json", "exclusion build run (logs/exclusion_build_*.txt)", "Explicit exclusion of one training essay with source hashes, normalised-text hash, reason, rows, date, policy id.", "Ch. 3 Data (contamination control); Appendix", "Contamination-control exclusion manifest (policy CC-001).", PREP)
    add("results/residual_integrity.json", pol, "Integrity check applying ONLY the explicit exclusion: before/after states, blockers removed and remaining.", "Ch. 3 Data (partition integrity)", "Residual partition-integrity results after exclusion.", PREP)
    add("reports/residual_integrity_report.md", pol, "Readable residual integrity report with before/after table.", "Ch. 3 Data (partition integrity)", "Residual train-test integrity report after exclusion policy CC-001.", PREP)
    add("results/overlaps_before_exclusion.csv", pol, "Cross-partition overlaps in the raw files (the excluded pair and the lossy essay_id collision).", "Ch. 3 Data quality", "Overlaps before exclusion.", PREP)
    add("results/residual_overlaps.csv", pol, "Overlaps remaining after exclusion: only the lossy essay_id collision between different essays.", "Ch. 3 Data quality", "Overlaps remaining after exclusion.", PREP)
    add("data/prepared/preparation_manifest.json", pol, "Source/output hashes, command, counts before/after, verification results, duplicate groups.", "Appendix (reproducibility); Ch. 3 Data preparation", "Preparation manifest for the development pool.", PREP)
    add("reports/preparation_report.md", pol, "Readable preparation summary with before/after counts and verification.", "Ch. 3 Data preparation", "Development-pool preparation report.", PREP)
    add("results/development_pool_verification.json", pol, "Independent re-check of the exported pool: recomputed hashes, duplicate keys, no overlap with test.", "Ch. 3 Data preparation (validation of preparation)", "Independent verification of the development pool.", PREP)
    add("data/prepared/development_essays.csv", pol, "DATA ARTIFACT: one record per essay (15,593) with original text. Contains student essays.", "Not for the thesis text; input to later stages only", "(not for publication) Development pool.", "Data artifact - contains student essays; do not copy into the thesis or share (licence CC BY-NC-SA 4.0).")
    EV = "EVAL-001 diagnostic control, validation essays only: not a text model, not a final result, not a test result."
    evr = "EVAL-001 controls run (logs/eval001_controls_*.txt) and verification (logs/eval001_verify_*.txt)"
    add("docs/evaluation_protocol.md", "written by hand and frozen BEFORE any evaluation code ran (hash recorded in controls manifest)", "Frozen EVAL-001: target, metrics, rounding, aggregation, selection and final-testing policy.", "Ch. 3 / Ch. 4 Evaluation protocol", "Evaluation protocol EVAL-001 (frozen before the controls were run).", "Protocol - frozen 21 Oct 2026; amendments must be dated")
    add("configs/eval001/training_mean.json", "written before the controls ran", "Configuration of the training-mean control.", "Appendix (control configuration)", "Training-mean control configuration.", EV)
    add("configs/eval001/length_only_ols.json", "written before the controls ran", "Configuration of the length-only OLS control (no hyperparameters).", "Appendix (control configuration)", "Length-only control configuration.", EV)
    add("results/eval001/controls_manifest.json", evr, "Command, versions, input/output hashes, headline metrics.", "Appendix (reproducibility)", "EVAL-001 controls manifest.", EV)
    add("results/eval001/validation_metrics.json", evr, "All validation metrics: pooled, per prompt, by score, by length group, confusion matrices.", "Ch. 4 Results (baselines); Appendix", "Machine-readable validation metrics for the diagnostic controls.", EV)
    add("results/eval001/fitted_parameters.json", evr, "Fitted parameters (training mean; OLS intercept and slope).", "Ch. 4 Baselines", "Fitted control parameters.", EV)
    add("results/eval001/length_group_boundaries.json", evr, "Length-group boundaries from training essays only.", "Ch. 4 Evaluation design", "Length-group boundaries (training quartiles).", EV)
    add("results/eval001/predictions/CTRL-MEAN_validation_predictions.csv", evr, "Raw, clipped and integer validation predictions of the training-mean control (ids and scores only).", "Appendix", "Training-mean validation predictions.", EV)
    add("results/eval001/predictions/CTRL-LEN_validation_predictions.csv", evr, "Raw, clipped and integer validation predictions of the length-only control (ids and scores only).", "Appendix", "Length-only validation predictions.", EV)
    add("results/eval001/controls_verification.json", evr, "Saved-output/refit consistency check (16 checks; shares production functions, so not an independent reimplementation).", "Appendix (reproducibility)", "Consistency check of the control results.", EV)
    add("reports/eval001_controls_report.md", ev + " from saved EVAL-001 results", "Readable summary of the control results with interpretation limits and the first run's exit-code note.", "Ch. 4 Baselines", "EVAL-001 diagnostic controls report.", EV)
    TX = "TEXT-001 specification (v2, Amendment A1), approved 21 Oct 2026 and executed; hashes recorded before fitting. See the TEXT-001 results for what was run."
    add("docs/text001_specification.md", "written by hand before any TF-IDF/Ridge fitting (hash will be recorded in the TEXT-001 run manifest)", "TF-IDF + Ridge baseline: exact feature settings, four alpha configurations, solver and iteration-limit screening rule, selection, outputs, diagnostics, stop rules, pre-recorded tolerances (Amendment A1); literature rationale separated from implementation choices.", "Ch. 3 / Ch. 4 Methods (conventional baseline)", "Specification of the TF-IDF + Ridge baseline (TEXT-001).", TX)
    for _n in ("tfidf_vectorizer", "ridge_a0p1", "ridge_a1", "ridge_a10", "ridge_a100"):
        add(f"configs/text001/{_n}.json", "written before any fitting", "TEXT-001 configuration (vectorizer settings or one of the four prespecified Ridge configurations).", "Appendix (configuration)", "TEXT-001 configuration file.", TX)
    if (PROJECT / "reports" / "figure_inspections.md").is_file():
        add("reports/figure_inspections.md", "hand-written after viewing the rendered PNG files", "Record of what was visually inspected, when, on which file hash, and the outcome.", "Appendix (figure quality control)", "Figure inspection record.", "Inspection record (genuine: written after viewing the file)")
    TK = "ENCODER-001 token-coverage audit: descriptive; SPLIT-001 training essays only; tokenizer files only (no weights, no training); no text saved."
    tka = "ENCODER-001 token audit run (logs/encoder001_token_audit_*.txt)"
    add("results/encoder001_token_audit/token_audit.json", tka, "All aggregates: quantiles, budget coverage, truncation retention, chunk counts, by score and prompt, tokenizer cross-checks, revisions and hashes.", "Ch. 3/4 Methods (input policy)", "Machine-readable token-coverage audit.", TK)
    add("results/encoder001_token_audit/training_token_lengths.csv", tka, "Per-essay token counts (three tokenizations), word counts, prompt and score for training essays; no text.", "Appendix", "Per-essay training token counts.", TK + " Per-essay counts only.")
    add("reports/encoder001_token_coverage_report.md", ev + " from the saved audit", "Readable findings: share exceeding 510, truncation loss by score, chunking cost, DeBERTa wrapper defect, BERT cross-check.", "Ch. 3/4 Methods (input policy)", "Training token-coverage report.", TK)
    add("archive/encoder001_token_audit_run1_20261021/", "first run of the audit (before the in-context unknown-token analysis was added)", "Original audit outputs and log, preserved unchanged; headline numbers identical in the rerun.", "Audit trail", "First token-audit run.", "Historical")
    add("data/tokenizers/", "pinned download of tokenizer, config and model-card files (data/tokenizers/downloaded_files.json lists hashes; NO weights)", "Tokenizer files and model cards of google-bert/bert-base-uncased (86b5e093...) and microsoft/deberta-v3-base (8ccc9b6f...).", "Appendix (checkpoint provenance)", "Pinned tokenizer files and model cards.", "Third-party files (Apache-2.0 / MIT)")
    add("docs/sources/sources_manifest.json", "shell download of primary sources; text extraction with pypdf", "URL, retrieval time, bytes and SHA-256 of every paper, preprint and rubric file read for this stage.", "Appendix (source provenance)", "Primary-source manifest.", "Source record")
    add("docs/sources/pdf/", "local reading copies (not for redistribution)", "The PDFs read (rubrics, PERSUADE 2.0 preprint, five essay-scoring papers, BERT, DeBERTa, DeBERTaV3).", "Appendix (source provenance) - do not redistribute", "Local reading copies of primary sources.", "Third-party copyrighted material")
    add("docs/encoder001_source_review.md", "manual reading of the downloaded primary texts and model cards", "Per-source record: exact source and pages, dataset and task, what is reported, relevance and differences, missing details, our own design choices; recommendation of ONE checkpoint.", "Ch. 2 Related work; Ch. 3 Methods", "ENCODER-001 source review.", "Source review - read directly from primary text; cited by PDF page")
    add("docs/encoder001_specification.md", "written by hand", "Proposed ENCODER-001 specification: checkpoint, input policy, fine-tuning setup, bounded budget, pilot, failure rules.", "Ch. 3 Methods (encoder system)", "Proposed ENCODER-001 specification.", "Specification v2 (Amendment A1): approved for implementation checks and the feasibility pilot ONLY; the six full runs are not approved; nothing has been trained for evaluation")
    xk = [("k01_token_length_quantiles", "Token-length quantiles for the three tokenizations.", "Table: token length of training essays."),
          ("k02_budget_coverage", "Share exceeding the 510-token budget and what head truncation would discard.", "Table: input-budget coverage."),
          ("k03_input_policy_options", "Sequences per essay and per epoch under truncation, chunking and overlapping windows.", "Table: input policy options."),
          ("k04_exceeding_budget_by_score", "Exceeding share by true score (truncation confound).", "Table: essays exceeding the budget by score."),
          ("k05_exceeding_budget_by_prompt", "Exceeding share by prompt.", "Table: essays exceeding the budget by prompt."),
          ("k06_tokenizer_cross_checks", "BERT agreement with an independent implementation; DeBERTa wrapper versus SentencePiece; unknown-token sources.", "Table: tokenizer cross-checks."),
          ("k07_checkpoint_provenance", "Revisions, file hashes, versions and scope of the audit.", "Table: checkpoint and tokenizer provenance.")]
    for n, shows, cap in xk:
        add(f"results/tables/{n}.csv", ev + " from the saved token audit", shows, "Ch. 3/4 Methods (summary table); .md twin for pasting", cap, TK)
    for n, shows, cap in [("fig14_token_length_distribution", "Training token-length distribution with the 510 budget.", "Figure: token length of training essays."),
                          ("fig15_exceeding_budget_by_score", "Share exceeding the budget by true score.", "Figure: essays exceeding the input budget by score."),
                          ("fig16_chunks_per_essay", "Chunks per essay under even chunking.", "Figure: chunks per essay.")]:
        add(f"figures/{n}.png", ev + " from the saved token audit", shows, "Ch. 3/4 Methods (input policy)", cap + " SVG twin alongside.", TK)
    for _f in ("token_audit.py", "run_token_audit.py"):
        add(f"src/{_f}", "code (tested in tests/test_token_audit.py)", "Token-audit statistics, independent WordPiece cross-check and runner.", "Appendix (implementation)", "Token-audit code.", "Code")
    EN = "ENCODER-001 implementation check or pilot measurement: no model was trained for evaluation; no validation or test data was used; pilot weights discarded."
    enr = "ENCODER-001 pre-run record, validation, checks and pilot (logs/encoder001_*)"
    add("docs/encoder001_prerun_hashes.json", "written before the weights download, tokenisation validation and pilot (genuine hashes of the amended specification and configurations; pre-recorded gate, contingency, tolerances)", "Proves which amended specification and configurations were frozen before any weights were downloaded or any pilot ran.", "Appendix (reproducibility)", "ENCODER-001 pre-run hash record.", "Protocol record - written before the pilot")
    add("archive/encoder001_spec_v1_20261021/", "original proposed specification v1, preserved unchanged", "ENCODER-001 as proposed before Amendment A1.", "Audit trail", "ENCODER-001 specification v1.", "Historical - superseded by Amendment A1")
    for _n in ("train_planned", "pilot"):
        add(f"configs/encoder001_enc/{_n}.json", "written before any weights download or pilot", "Planned full-run settings (not run) / the pre-specified pilot protocol.", "Appendix (configuration)", "ENCODER-001 configuration file.", "Protocol record - written before the pilot")
    add("data/models/weights_provenance.json", "pinned download (logs/encoder001_weights_download_*)", "Revision, size and SHA-256 of pytorch_model.bin, compared with the repository's published hash (match).", "Appendix (checkpoint provenance)", "Weights provenance record.", EN)
    add("data/models/", "pinned download of the checkpoint weights (371 MB) used only for implementation checks and the pilot", "microsoft/deberta-v3-base pytorch_model.bin at revision 8ccc9b6f..., plus config.json.", "Appendix (checkpoint provenance) - not for the thesis text", "Pinned checkpoint weights.", "Third-party model weights (MIT licence); data artifact")
    for _n, _w in (("tokenization_validation.json", "Direct SentencePiece vs the original slow tokenizer: 57 synthetic cases and 12,473 training essays, special tokens, legitimate unknown tokens, wrapper comparison."),
                   ("tokenization_synthetic_cases.json", "The synthetic strings used (no student text)."), ("reference_tokenization_raw.json", "Reference ids (synthetic) and per-essay id-sequence hashes from the original slow tokenizer (no text)."),
                   ("numerical_checks.json", "Measured differences for accumulation equivalence, pooling, loss weighting, incomplete step, standardisation, selection stop rule."),
                   ("load_and_backend_check.json", "Pinned weights load (0 missing keys), parameter counts vs the model card, MPS vs CPU essay-vector agreement.")):
        add(f"results/encoder001_checks/{_n}", enr, _w, "Ch. 3 Methods (implementation verification); Appendix", f"ENCODER-001 check: {_n}.", EN)
    add("results/encoder001_pilot/pilot_results.json", enr, "Manifest and per-configuration pilot measurements: per-step times, throughput, memory stress, inference timing, checkpoint timing, recommendation.", "Ch. 3 Methods (feasibility); Appendix", "Pilot measurements.", EN)
    add("results/encoder001_pilot/projection.json", enr, "Pre-specified projection of six runs with 25% contingency: central, pessimistic, sensitivity, assumptions, gate outcome.", "Ch. 3 Methods (feasibility)", "Pilot projection.", EN)
    add("reports/encoder001_pilot_report.md", ev + " from the saved checks and pilot", "Readable pilot report: tokenisation validation, numerical checks, measurements, recommended setting, projection, headroom, limits.", "Ch. 3 Methods (feasibility)", "ENCODER-001 implementation checks and feasibility pilot report.", EN)
    for _f in ("encoder001_tokenization.py", "encoder001_validate_tokenization.py", "encoder001_reference_tokenize.py", "encoder001_model.py", "encoder001_pilot.py", "run_encoder001_pilot.py", "encoder001_load_check.py", "encoder001_numerical_checks.py", "encoder001_download_weights.py"):
        add(f"src/{_f}", "code (tested in tests/test_encoder001_model.py and tests/test_encoder001_pilot.py)", "ENCODER-001 tokenisation, model, pooling, loss, accumulation, selection logic, pilot and checks.", "Appendix (implementation)", "ENCODER-001 code.", "Code")
    pxt = [("p01_tokenization_validation", "Direct SentencePiece vs the original slow tokenizer: zero unexplained differences.", "Table: tokenisation validation."), ("p02_tokenization_cases", "Per synthetic case results incl. the wrapper.", "Table: synthetic tokenisation cases."),
           ("p03_numerical_checks", "Measured numerical differences against pre-recorded tolerances.", "Table: numerical implementation checks."), ("p04_load_and_backend_check", "Weights load, parameter counts and MPS vs CPU agreement.", "Table: model load and backend check."),
           ("p05_pilot_configurations", "Pilot throughput and status per hardware configuration.", "Table: pilot configurations."), ("p06_pilot_memory_stress", "Memory stress results per configuration.", "Table: memory stress check."),
           ("p07_projection", "Central and pessimistic projection with contingency against the gate.", "Table: projection of the six runs."), ("p08_pilot_provenance", "Environment, hashes and command of the pilot.", "Table: pilot provenance."),
           ("p09_projection_by_configuration", "Projection and memory headroom for every configuration.", "Table: projection and headroom by configuration.")]
    for n, shows, cap in pxt:
        add(f"results/tables/{n}.csv", ev + " from the saved checks and pilot", shows, "Ch. 3 Methods (summary table); .md twin for pasting", cap, EN)
    for n, shows, cap in [("fig17_pilot_step_seconds", "Seconds per optimisation step by configuration.", "Figure: pilot step time."), ("fig18_pilot_memory_stress", "Sampled MPS memory in the stress check vs the recommended maximum.", "Figure: pilot memory stress."),
                          ("fig19_pilot_projection", "Projected hours for six runs vs the 48-hour gate.", "Figure: projection against the gate.")]:
        add(f"figures/{n}.png", ev + " from the saved pilot", shows, "Ch. 3 Methods (feasibility)", cap + " SVG twin alongside.", EN)
    FR = "ENCODER-001 full-run OPERATIONAL record (execution, storage, recovery); not a model result and not a test result."
    frr = "ENCODER-001 full-run stage (logs/encoder001_full_runs_*, logs/encoder001_*_check_*)"
    add("docs/encoder001_execution_record.json", frr, "Pre-launch record: hardware settings from the pilot, fixed run order, hashes of every input and code file, budget rule, original storage policy, tolerances. Frozen.", "Ch. 3 Methods (execution); Appendix", "ENCODER-001 execution record.", FR)
    add("docs/encoder001_execution_record.md", frr, "Readable twin of the execution record.", "Appendix", "ENCODER-001 execution record (readable).", FR)
    add("docs/encoder001_execution_record_amendment_S1.md", frr, "Storage-retention amendment: final recovery checkpoints retained via a hard-link watcher; hardening addendum; best-effort wording.", "Appendix (reproducibility)", "Storage-retention amendment S1.", FR)
    add("docs/encoder001_recovery_amendment_R1.md", frr, "Recovery amendment for the 21 Oct memory-pressure slowdown: incident, diagnosis, checkpoint position, work lost, fresh-process-per-run, stop mechanism, monitoring thresholds, tests, hashes.", "Ch. 3 Methods (execution deviations); Appendix", "Recovery amendment R1.", FR)
    add("docs/encoder001_recovery_amendment_R1.json", frr, "Machine-readable twin of amendment R1 with the hashes of the amended code.", "Appendix", "Recovery amendment R1 (data).", FR)
    add("archive/encoder001_driver_v1_20261021/", "driver and training module as launched (hashes in SHA256SUMS)", "The code that produced runs 1-3 and the first part of run 4, preserved unchanged.", "Audit trail", "ENCODER-001 driver v1.", "Historical - superseded by amendment R1")
    add("results/encoder001_runs/recovery_attempts/", frr, "Pre-termination snapshot, driver-log copy, checkpoint inspection and hashes, the separate copy of the recovery checkpoint (a DATA ARTIFACT of model/optimiser state), moved lock file.", "Appendix (incident record)", "Recovery attempt records.", FR)
    add("results/encoder001_runs/mps_smoke_and_resume_check.json", "logs/encoder001_mps_smoke_resume_*.txt", "Real-model smoke and resume check before the full runs: contents of the recovery file, MPS resume difference (about 4e-7), reload difference.", "Ch. 3 Methods (verification); Appendix", "Pre-launch smoke and resume check.", FR)
    add("results/encoder001_runs/recovery_harness_mps_check.json", "logs/encoder001_recovery_harness_mps_check_*.txt", "Real-model check of the amended harness: stop request at a step boundary, resume, attempt markers, preserved step log, reload.", "Ch. 3 Methods (verification); Appendix", "Recovery-harness check.", FR)
    add("results/encoder001_runs/retention_log.jsonl", frr, "Watcher log: hard links of final recovery checkpoints and hash verification against each manifest (verified / mismatch / missed).", "Appendix (reproducibility)", "Checkpoint retention log.", FR)
    for _f in ("encoder001_train.py", "run_encoder001_full.py", "run_encoder001_sequence.sh", "retain_final_recovery.py", "encoder001_resume_check.py", "encoder001_recovery_check.py", "write_encoder001_execution_record.py"):
        add(f"src/{_f}", "code (tested in tests/test_encoder001_train.py and tests/test_retain_final_recovery.py)", "ENCODER-001 full-run training loop, sequential driver, recovery/retention tools and checks.", "Appendix (implementation)", "ENCODER-001 full-run code.", "Code")
    ER = "ENCODER-001 six full runs, validation essays only: development result (epoch and learning rate selected on these essays); descriptive; not final, not a test result; seed range is not sampling uncertainty."
    erd = ER + " DATA ARTIFACT (model weights or per-essay predictions): do not publish; review before any use outside the project."
    err = "ENCODER-001 six full runs (logs/encoder001_full_runs_*, logs/encoder001_full_runs_resume_attempt2_*), verification (logs/encoder001_verification_*), results build (logs/encoder001_results_build_*)"
    add("results/encoder001_runs/learning_rate_selection.json", err, "Pre-specified learning-rate selection from all six runs (mean best-epoch QWK over three seeds per learning rate): 2e-5.", "Ch. 4 Results (encoder)", "ENCODER-001 learning-rate selection record.", ER)
    add("results/encoder001_runs/verification.json", err, "Independent recomputation of 24 run-epochs of metrics, selection recomputation, hashes, retention, step-log completeness, split and test-file statistics, and reload of all six best-epoch checkpoints at tolerance 1e-4.", "Ch. 3 Methods (verification); Appendix", "ENCODER-001 post-training verification.", ER)
    add("results/encoder001_runs/results_summary.json", err, "Machine-readable summary: compute accounting, learning-rate statistics, deltas against Ridge.", "Ch. 4 Results; Appendix", "ENCODER-001 results summary.", ER)
    for _r in ("lr1e-5_seed1", "lr2e-5_seed1", "lr1e-5_seed2", "lr2e-5_seed2", "lr1e-5_seed3", "lr2e-5_seed3"):
        add(f"results/encoder001_runs/{_r}/run_manifest.json", err, f"Manifest of run {_r}: settings, per-epoch metrics and timing, best epoch, memory, hashes of best weights and final recovery checkpoint, environment.", "Ch. 4 Results; Appendix", f"Run manifest {_r}.", ER)
        add(f"results/encoder001_runs/{_r}/predictions/", err, "Raw, clipped and integer validation predictions of every epoch (ids and scores only).", "Appendix", f"Epoch predictions {_r}.", erd)
        add(f"results/encoder001_runs/{_r}/metrics/", err, "EVAL-001 metrics of every epoch with validation-mode checks (eval mode, no gradients).", "Ch. 4 Results; Appendix", f"Epoch metrics {_r}.", ER)
        add(f"results/encoder001_runs/{_r}/steps.jsonl", err, "Per-step loss, gradient norm, step seconds, learning rate, attempt and replay marks (append-only).", "Appendix (reproducibility)", f"Step log {_r}.", ER)
        add(f"results/encoder001_runs/{_r}/best_epoch_weights.pt", err, "Best-epoch fp32 weights (about 0.70 GB), reloaded and verified.", "Appendix (reproducibility) - not for publication", f"Best-epoch weights {_r}.", erd)
        add(f"results/encoder001_runs/{_r}/recovery_retained/final_recovery.pt", err, "Retained final recovery checkpoint (hard link; about 2.2 GB), hash verified against the manifest.", "Appendix (reproducibility) - not for publication", f"Final recovery checkpoint {_r}.", erd)
    add("results/encoder001_runs/lr2e-5_seed2/steps_before_attempt2_preserved.jsonl", err, "Untouched copy of the step log of the interrupted run as it stood at the resume.", "Appendix (incident record)", "Preserved step log before resume.", ER)
    ext = [("r01_encoder_all_runs_by_epoch", "Every run and epoch: QWK, MAE, RMSE, training loss, timings.", "Table: ENCODER-001 validation results for every run and epoch."),
           ("r02_encoder_run_summary", "Best-epoch result of each of the six runs.", "Table: ENCODER-001 per-run results."),
           ("r03_encoder_learning_rate_summary", "Mean and range over three seeds per learning rate; the selection.", "Table: learning-rate comparison over three seeds."),
           ("r04_encoder_vs_ridge_and_controls", "Encoder against Ridge and both controls, with each selected-lr seed.", "Table: ENCODER-001 versus TEXT-001 and the controls."),
           ("r05_per_prompt_qwk", "Per-prompt QWK for CTRL-LEN, Ridge and the encoder (descriptive).", "Table: per-prompt QWK."),
           ("r06_mae_by_true_score", "MAE by true score for CTRL-LEN, Ridge and the encoder.", "Table: MAE by true score."),
           ("r07_mae_by_length_group", "MAE by training-quartile length group.", "Table: MAE by length group."),
           ("r08_encoder_confusion_lr2e-5_three_seeds_summed", "Confusion counts of the selected learning rate summed over three seeds.", "Table: confusion matrix (three seeds summed)."),
           ("r09_prediction_diagnostics", "Prediction range, out-of-range counts and integer prediction distribution per run.", "Table: prediction diagnostics."),
           ("r10_runtime_and_memory", "Wall time, median step time, slow steps and sampled memory per run.", "Table: runtime and memory."),
           ("r11_interruption_and_compute_accounting", "The slowdown, checkpoint position, replayed work, excess time and project total.", "Table: interruption and compute accounting."),
           ("r12_encoder_verification", "Verification checks and their outcomes.", "Table: post-training verification.")]
    for n, shows, cap in ext:
        add(f"results/tables/{n}.csv", err + " from the saved results", shows, "Ch. 4 Results (encoder); .md twin for pasting", cap, ER)
    for n, shows, cap in [("fig20_encoder_validation_qwk_by_epoch", "Validation QWK by epoch for all six runs with Ridge and CTRL-LEN references.", "Figure: ENCODER-001 validation QWK by epoch."),
                          ("fig21_encoder_vs_ridge_and_controls", "Seeds and means against the controls and Ridge for QWK and MAE.", "Figure: encoder versus Ridge and controls."),
                          ("fig22_encoder_step_time_and_memory", "Step time and sampled memory across all runs, the slowdown, the checkpoint and the recovery.", "Figure: step time and memory, including the interruption."),
                          ("fig23_encoder_mae_by_true_score", "MAE by true score: controls, Ridge and the encoder with the seed band.", "Figure: MAE by true score.")]:
        add(f"figures/{n}.png", err + " from the saved results", shows, "Ch. 4 Results (encoder)" + ("; Ch. 3 (execution deviations)" if n.startswith("fig22") else ""), cap + " SVG twin alongside.", ER)
    add("reports/encoder001_results_report.md", err + " from the saved results", "Readable six-run results and verification report with caveats.", "Ch. 4 Results (encoder)", "ENCODER-001 results and verification report.", ER)
    for _f in ("verify_encoder001_runs.py", "encoder001_results.py"):
        add(f"src/{_f}", "code (exercised by the verification and results build logs)", "Post-training verification / tables, figures and report from saved results.", "Appendix (implementation)", "ENCODER-001 verification and results code.", "Code")
    add("tests/test_encoder001_train.py", "code (232 tests pass)", "Training-loop, recovery, stop and monitor tests.", "Appendix (implementation)", "Tests for the training loop.", "Code")
    FE = "FINAL-EVAL-001 PROPOSED specification material: no test data, labels or test inference involved; synthetic-data tests only."
    for _f, _w, _c in (("docs/final_eval001_specification.md", "Proposed final test-evaluation specification: primary comparison, inventory, bootstrap design choices, stages, failure rules, open questions.", "FINAL-EVAL-001 proposed specification."),
                       ("configs/final_eval001/final_eval.json", "Machine-readable proposed settings (bootstrap 5,000 / seed 42 / 95% percentile; systems; tolerances).", "FINAL-EVAL-001 proposed configuration."),
                       ("docs/final_eval001_inventory.json", "Proposed frozen inventory of models, checkpoint hashes, preprocessing artifacts, code and records (hashes only; test files' recorded byte hashes copied from the earlier audit).", "FINAL-EVAL-001 artifact inventory."),
                       ("docs/final_eval001_proposed_hashes.json", "Hashes of the proposed specification, configuration, inventory and uncertainty code at proposal time.", "FINAL-EVAL-001 proposal hashes.")):
        add(_f, "FINAL-EVAL-001 proposal (no test access)", _w, "Ch. 3 Methods (final evaluation design); Appendix", _c, FE)
    for _f in ("final_eval_uncertainty.py", "final_eval001_inventory.py"):
        add(f"src/{_f}", "code (tests/test_final_eval_uncertainty.py, synthetic data only)", "Paired cluster bootstrap functions for QWK/MAE differences; inventory writer.", "Appendix (implementation)", "FINAL-EVAL-001 code.", "Code")
    add("tests/test_final_eval_uncertainty.py", "code (12 synthetic tests pass)", "Equivalence with explicit resampling and scikit-learn, group integrity, reproducibility, pairing, non-ensemble primary statistic, undefined QWK, coverage simulation.", "Appendix (implementation)", "Tests for the uncertainty functions.", "Code")
    FT = "FINAL-EVAL-001 official TEST evaluation (run once, 22 Oct 2026): primary ΔQWK (mean of three lr-2e-5 encoder seeds minus Ridge alpha 1) with a conditional paired-bootstrap interval; secondary results exploratory and unadjusted; validation values are labelled context; intervals are not significance tests."
    FTD = FT + " DATA ARTIFACT (per-essay predictions or student text): do not publish."
    ftr = "FINAL-EVAL-001 test stages (logs/final_eval001_gate_*, logs/final_eval001_freeze_inventory_*, logs/final_eval001_test_stages_*, logs/final_eval001_report_*)"
    for _f, _w, _c in (("docs/final_eval001_specification_amendment_A1.md", "Pre-test amendment: owner decisions and the five corrections (overlap, prompts, clustering claim, safeguards vs proof, secondary undefined QWK) plus implementation rules.", "FINAL-EVAL-001 amendment A1."),
                       ("docs/final_eval001_inventory_frozen.json", "Frozen inventory (artifact, code and record hashes) written after the reproduction gate and before any test text was processed; verified at every stage.", "FINAL-EVAL-001 frozen inventory.")):
        add(_f, ftr, _w, "Ch. 3 Methods (final evaluation); Appendix", _c, FT)
    for _f, _w in (("results/final_eval001/gate/gate_report.json", "Reproduction gate: every system's final inference code reproduced its saved validation predictions (encoders <= 1.4e-7, Ridge <= 2.2e-14, controls exact)."),
                   ("results/final_eval001/data/stageA_manifest.json", "Stage A: byte integrity, schema, counts, zero overlap with the post-exclusion development pool, known CC-001 match, prompt composition (no labels)."),
                   ("results/final_eval001/prediction_freeze.json", "Hashes of all 12 test prediction files recorded before the score column was loaded."),
                   ("results/final_eval001/labels_loaded.json", "When and which columns the label loader read (after the freeze)."),
                   ("results/final_eval001/test_metrics.json", "EVAL-001 metrics of all 12 systems on the test essays with validation context."),
                   ("results/final_eval001/bootstrap.json", "Paired cluster bootstrap: primary and secondary intervals, exclusion counts, seed variation, index hash."),
                   ("results/final_eval001/bootstrap_primary_resamples.npz", "The 5,000 primary resample values (QWK and MAE differences)."),
                   ("results/final_eval001/verification.json", "Independent verification: scikit-learn metrics, confusion matrices, primary point estimates, 20 explicit bootstrap resamples, index hash, freeze order, hashes.")):
        add(_f, ftr, _w, "Ch. 4 Results (final evaluation); Appendix", "FINAL-EVAL-001 record: " + _f.split("/")[-1] + ".", FT)
    add("results/final_eval001/predictions/", ftr, "Blind test predictions (id, raw, clipped, integer) of the 12 systems, inference logs and meta files.", "Appendix - not for publication", "FINAL-EVAL-001 test predictions.", FTD)
    add("results/final_eval001/data/test_essays_prepared.csv", ftr, "Label-free essay-level test table (text and hashes) used for inference.", "Appendix - not for publication", "Prepared test essays (no labels).", FTD)
    add("results/final_eval001/dryrun/", "logs/final_eval001_dryrun_* (validation essays standing in for the test set)", "Dry run of the label-dependent stages and the report builder on validation essays before the real run.", "Appendix (verification of the pipeline)", "Dry-run outputs (NOT results).", "Dry run on validation essays; not a result.")
    for _n, _w, _c in (("f01_final_primary_comparison", "Primary ΔQWK (endpoint) and supporting ΔMAE with 95% percentile intervals and bootstrap diagnostics, with validation context.", "Table: primary comparison."),
                       ("f02_final_all_systems_with_validation_context", "Test QWK/MAE/RMSE of all 12 systems beside validation context.", "Table: all systems, test with validation context."),
                       ("f03_final_secondary_intervals_exploratory", "Secondary per-system and per-seed intervals with undefined-resample counts and flags (exploratory).", "Table: secondary intervals."),
                       ("f04_final_seed_variation_descriptive", "Seed values, mean, range and SD for both learning rates on test, with validation context.", "Table: seed variation."),
                       ("f05_final_per_prompt_qwk_descriptive", "Per-prompt QWK (descriptive).", "Table: per-prompt QWK on test."),
                       ("f06_final_mae_by_true_score", "MAE by true score.", "Table: MAE by true score on test."),
                       ("f07_final_mae_by_length_group", "MAE by training-quartile length group.", "Table: MAE by length group on test."),
                       ("f08_final_test_composition", "Test composition: records, essays, groups, overlap, known match, prompts.", "Table: test composition."),
                       ("f09_final_verification", "Verification checks and outcomes.", "Table: final-evaluation verification.")):
        add(f"results/tables/{_n}.csv", ftr + " from the saved results", _w, "Ch. 4 Results (final evaluation); .md twin for pasting", _c, FT)
    for _n, _w, _c in (("fig24_final_primary_paired_differences", "Bootstrap distributions of ΔQWK and ΔMAE with point estimates and 95% intervals.", "Figure: primary paired differences."),
                       ("fig25_final_all_systems_with_validation_context", "All 12 systems on test (filled) with validation context (hollow).", "Figure: all systems, test with validation context."),
                       ("fig26_final_mae_by_true_score", "MAE by true score on test for CTRL-LEN, Ridge and the encoder.", "Figure: MAE by true score on test.")):
        add(f"figures/{_n}.png", ftr + " from the saved results", _w, "Ch. 4 Results (final evaluation)", _c + " SVG twin alongside.", FT)
    add("reports/final_eval001_report.md", ftr + " from the saved results", "Readable final-evaluation report: primary endpoint, secondary results, seed variation, subgroups, composition, verification, limitations.", "Ch. 4 Results (final evaluation)", "FINAL-EVAL-001 results and verification report.", FT)
    add("reports/final_eval001_compute_addendum.md", ftr, "Compute accounting, order of events and deviations (post-hoc, reads no labels).", "Ch. 3/4; Appendix", "FINAL-EVAL-001 compute addendum.", FT)
    for _f in ("final_eval_data.py", "final_eval_systems.py", "final_eval_predict_classical.py", "final_eval_predict_encoder.py", "final_eval_stages.py", "run_final_eval001.py", "final_eval_report.py", "final_eval_compute_addendum.py"):
        add(f"src/{_f}", "code (tests/test_final_eval_data.py, dry run and reproduction gate)", "FINAL-EVAL-001 data guards, inference, stages, driver and report builders.", "Appendix (implementation)", "FINAL-EVAL-001 code.", "Code")
    add("tests/test_final_eval_data.py", "code (7 synthetic tests pass)", "Tests of the pre-label loader allow-list, the freeze-gated label loader, label agreement and validity, overlap and header checks.", "Appendix (implementation)", "Tests for the final-evaluation data guards.", "Code")
    TXR = "TEXT-001 candidate result, validation essays only: descriptive; not final, not a test result; the selected value is not an unbiased final performance estimate."
    TXD = TXR + " DATA ARTIFACT derived from student essays: do not publish; review before any use outside the project."
    txr = "TEXT-001 run (logs/text001_run_*.txt), verification (logs/text001_verify_*.txt, logs/text001_sklearn_crosscheck_*.txt)"
    add("docs/text001_prerun_hashes.json", "written before the first fit (genuine hashes of the corrected specification and configurations, plus pre-recorded tolerances)", "Proves which specification and configurations were frozen before fitting, and fixes the verification tolerances in advance.", "Appendix (reproducibility)", "Pre-run hash record for TEXT-001.", "Protocol record - written before fitting")
    add("archive/text001_spec_v1_20261021/", "original proposed specification v1 and configurations (hashes in SHA256SUMS_v1.txt)", "The specification as proposed before Amendment A1, preserved unchanged.", "Audit trail", "TEXT-001 specification v1.", "Historical - superseded by Amendment A1")
    for _n, _w in (("run_manifest.json", "Command, versions, platform, runtimes, hashes of all inputs and outputs, selected candidate."), ("validation_metrics.json", "All four candidates: pooled/per-prompt/by-score/by-length metrics, confusion matrices, iteration counts, warnings, finite checks."),
                   ("selection.json", "Selection record: ranking, eligibility, tie-break path, caveat."), ("verification.json", "Integrity, reconstruction (separate implementation) and repeat-fit checks with numerical differences."),
                   ("crosscheck_sklearn.json", "scikit-learn recomputation of pooled QWK, MAE, RMSE and confusion matrices from the saved predictions (no evaluation.py calls)."),
                   ("length_diagnostic_validation.csv", "Per-essay validation predictions of all candidates and CTRL-LEN with computed word count (ids, scores, numbers only).")):
        add(f"results/text001/{_n}", txr, _w, "Ch. 4 Results (conventional baseline); Appendix", f"TEXT-001 {_n}.", TXR)
    add("results/text001/feature_diagnostics.json", txr, "Feature counts, coverage, length correlations; also top-weighted terms of the selected candidate (derived from student text).", "Ch. 4 (feature description); term list needs review", "TEXT-001 feature diagnostics.", TXD)
    add("results/text001/fitted/vocabulary_terms.json", txr, "The 50,000-term vocabulary fitted on training essays (saved without pickle).", "Appendix (reproducibility) - not for publication", "TEXT-001 vocabulary.", TXD)
    add("results/text001/fitted/idf.npy", txr, "IDF vector for the vocabulary.", "Appendix (reproducibility)", "TEXT-001 IDF vector.", TXD)
    for _c in ("a0p1", "a1", "a10", "a100"):
        add(f"results/text001/fitted/TEXT001-RIDGE-{_c}_model.npz", txr, f"Coefficients and intercept of candidate alpha {_c}.", "Appendix (reproducibility)", "TEXT-001 fitted Ridge model arrays.", TXD)
        add(f"results/text001/predictions/TEXT001-RIDGE-{_c}_validation_predictions.csv", txr, "Raw, clipped and integer validation predictions (ids and scores only).", "Appendix", "TEXT-001 validation predictions.", TXR)
    add("reports/text001_results_report.md", ev + " from saved TEXT-001 results", "Readable results and verification report with caveats.", "Ch. 4 Results (conventional baseline)", "TEXT-001 results and verification report.", TXR)
    for _f in ("text001.py", "verify_text001.py", "text001_length_diagnostic.py"):
        add(f"src/{_f}", "code (tested in tests/test_text001.py)", "TEXT-001 pipeline / verification / diagnostic code.", "Appendix (implementation)", "TEXT-001 code.", "Code")
    xt = [("x01_text001_candidates", "All four candidates with screening, iterations, warnings and validation metrics.", "Table: TEXT-001 candidate results on the validation essays."),
          ("x02_text001_vs_controls", "TEXT-001 candidates beside the constant reference and the length-only control.", "Table: TEXT-001 versus the EVAL-001 yardsticks."),
          ("x03_text001_selection_record", "Selection rule outcome and caveat.", "Table: TEXT-001 selection record."),
          ("x04_text001_feature_counts", "Vocabulary and feature counts, coverage.", "Table: TEXT-001 feature counts."),
          ("x05_text001_runtime_and_fit", "Runtime, iteration counts, warnings, versions.", "Table: TEXT-001 runtime and fit information."),
          ("x06_text001_per_prompt_qwk", "Per-prompt QWK of the length-only control and the selected candidate (descriptive).", "Table: per-prompt QWK."),
          ("x07_text001_mae_by_true_score", "MAE by true score for the three systems.", "Table: MAE by true score."),
          ("x08_text001_mae_by_length_group", "MAE by training-quartile length group for the three systems.", "Table: MAE by length group."),
          ("x09_text001_length_correlations", "Association of predictions with essay length.", "Table: correlation of predictions with essay length."),
          ("x10_text001_confusion_selected", "Confusion matrix of the selected candidate.", "Table: confusion matrix of the selected candidate."),
          ("x11_text001_verification", "Numerical verification results (reconstruction, repeat, scikit-learn cross-check).", "Table: TEXT-001 verification."),
          ("x12_text001_provenance", "Hashes, versions, command of the TEXT-001 run.", "Table: TEXT-001 provenance.")]
    for n, shows, cap in xt:
        add(f"results/tables/{n}.csv", ev + " from saved TEXT-001 results", shows, "Ch. 4 Results (summary table); .md twin for pasting", cap, TXR)
    for n, shows, cap in [("fig10_text001_qwk_mae_by_alpha", "Validation QWK and MAE across the four alphas, with the length-only control as reference.", "Figure: TEXT-001 validation QWK and MAE by regularisation strength."),
                          ("fig11_text001_confusion_selected", "Confusion matrix of the selected candidate.", "Figure: confusion matrix of the selected TEXT-001 candidate."),
                          ("fig12_text001_mae_by_true_score", "MAE by true score for the three systems.", "Figure: MAE by true score."),
                          ("fig13_text001_prediction_vs_length", "Selected candidate's predictions against essay length (descriptive diagnostic).", "Figure: validation predictions versus essay length.")]:
        add(f"figures/{n}.png", ev + " from saved TEXT-001 results", shows, "Ch. 4 Results (conventional baseline)", cap + " SVG twin alongside.", TXR)
    add("results/eval001/controls_crosscheck_sklearn.json", "separate-implementation cross-check run (logs/eval001_crosscheck_*.txt)", "Pooled QWK, MAE, RMSE and confusion matrices recomputed with scikit-learn from the SAVED integer/clipped predictions (all six categories specified), plus an exact-fraction check of the integer conversion; agrees with the saved metrics.", "Ch. 4 (validity of baseline numbers); Appendix", "Cross-check of control metrics with scikit-learn.", EV)
    add("src/crosscheck_controls.py", "code (tested in tests/test_evaluation.py)", "Cross-check script that deliberately does not import evaluation.py or controls.py.", "Appendix (implementation)", "Cross-check script.", "Code")
    add("archive/eval001_report_v1_20261021/eval001_controls_report.md", "earlier generation of the controls report", "Original controls report, preserved unchanged before the wording 'floor' was replaced by 'constant-prediction reference' and the verification description was corrected.", "Audit trail", "Original EVAL-001 controls report.", "Historical - superseded wording")
    add("src/evaluation.py", "code (tested in tests/test_evaluation.py)", "Metric implementations: clipping, half-up rounding, QWK with undefined handling, MAE, RMSE, subgroup summaries.", "Appendix (implementation); Ch. 3 evaluation", "Evaluation functions.", "Code")
    etabs = [("e01_control_metric_summary", "Headline validation metrics of both controls.", "Table: diagnostic control results on the validation essays."),
             ("e02_per_prompt_qwk", "Per-prompt QWK and MAE with sample sizes (descriptive).", "Table: per-prompt agreement of the controls."),
             ("e03_mae_by_true_score", "MAE by true score (regression to the mean visible).", "Table: control MAE by true score."),
             ("e04_mae_by_length_group", "MAE by training-quartile length group.", "Table: control MAE by essay-length group."),
             ("e05_confusion_CTRL-MEAN", "Confusion matrix of the training-mean control.", "Table: confusion matrix, training-mean control."),
             ("e05_confusion_CTRL-LEN", "Confusion matrix of the length-only control.", "Table: confusion matrix, length-only control."),
             ("e06_fitted_parameters_and_boundaries", "Fitted parameters and length boundaries.", "Table: control parameters."),
             ("e07_eval001_provenance", "Hashes and versions of the EVAL-001 run.", "Table: EVAL-001 provenance."),
             ("e08_eval001_verification", "Saved-output/refit consistency checks on the control results.", "Table: EVAL-001 consistency check."),
             ("e09_sklearn_crosscheck", "Pooled QWK, MAE and RMSE recomputed with scikit-learn from the saved predictions agree with the saved metrics.", "Table: cross-check of control metrics with a separate implementation (scikit-learn).")]
    for n, shows, cap in etabs:
        add(f"results/tables/{n}.csv", ev + " from saved EVAL-001 results", shows, "Ch. 4 Baselines (summary table); .md twin for pasting", cap, EV)
    for n, shows, cap in [("fig07_control_confusion_matrices", "What the controls predict vs the truth.", "Figure: confusion matrices of the diagnostic controls on validation."),
                          ("fig08_control_mae_by_true_score", "Controls shrink toward the middle: error grows at extreme scores.", "Figure: control MAE by true score."),
                          ("fig09_control_per_prompt_qwk", "Per-prompt QWK of the length-only control with sample sizes.", "Figure: per-prompt QWK of the length-only control.")]:
        add(f"figures/{n}.png", ev + " from saved EVAL-001 results", shows, "Ch. 4 Baselines", cap + " SVG twin alongside.", EV)
    SPL = "Split record - final for SPLIT-001; descriptive of the split, contains no model results."
    spl = "split run (logs/split_development_*.txt) and verification (logs/verify_split_*.txt)"
    add("docs/split_specification.md", "written by hand BEFORE the split was run (its hash is recorded in the split manifest)", "Rules, algorithm, validation plan and known limitations of the split, stated in advance.", "Ch. 3 / Ch. 4 Experimental design (data split)", "Pre-registered specification of the training/validation split.", SPL)
    add("data/splits/split_membership.csv", spl, "Mapping of every development essay_id_comp and duplicate_group_key to train or validation (no essay text).", "Appendix; input to later stages", "Split membership manifest.", SPL + " Contains identifiers, prompt and score only.")
    add("data/splits/split_manifest.json", spl, "Algorithm, seed 42, versions, command, input/output hashes, counts, exceptions, reproducibility results.", "Appendix (reproducibility); Ch. 3 data split", "Split manifest (machine-readable).", SPL)
    add("reports/split_report.md", spl, "Counts, score/prompt/prompt-score tables for both subsets, exceptions and coverage limits.", "Ch. 3 data split", "Training/validation split report.", SPL)
    add("results/split_verification.json", spl, "Independent verification of the saved split: coverage, disjointness, text non-crossing, CC-001 absence, reproduction, file integrity.", "Ch. 3 data split (validation of the split)", "Independent verification of the split.", SPL)
    stables = [
        ("t13_split_summary", "Achieved essay and group counts and proportions.", "Table: training and validation split sizes."),
        ("t14_split_scores", "Score counts per subset; shares match the 20% target.", "Table: holistic-score counts in training and validation."),
        ("t15_split_prompts", "Prompt counts per subset.", "Table: prompt counts in training and validation."),
        ("t16_split_prompt_score_counts", "Prompt x score counts for both subsets (long format).", "Table: prompt-by-score counts in training and validation."),
        ("t17_split_exceptions_and_limits", "Rare-stratum exceptions and coverage limits.", "Table: rare strata and validation coverage limits."),
        ("t18_split_provenance", "Seed, versions, hashes of the split.", "Table: split provenance."),
        ("t19_split_verification", "Independent checks on the split all pass.", "Table: independent verification of the split."),
    ]
    for n, shows, cap in stables:
        add(f"results/tables/{n}.csv", ev + " from the split manifest/verification", shows, "Ch. 3 data split (summary table); .md twin for pasting", cap, SPL)
    for n, shows, cap in [("fig05_split_score_composition", "Score composition is matched across subsets.", "Figure: score composition of the training and validation subsets."),
                          ("fig06_split_validation_share_by_prompt", "Every prompt has a validation share close to 20%.", "Figure: validation share per prompt.")]:
        add(f"figures/{n}.png", ev + " from the split manifest", shows, "Ch. 3 data split", cap + " SVG twin alongside.", SPL)
    tables = [
        ("t01_file_provenance", "Exact file identity and structure.", "Table: training file provenance."),
        ("t02_identifier_candidates", "Why essay_id_comp, not essay_id, is the grouping key.", "Table: candidate essay identifiers and consistency checks."),
        ("t03_score_distribution", "Observed score distribution at essay level.", "Table: essays per observed holistic score."),
        ("t04_length_by_score", "Length summaries per score (non-monotone at 1 vs 2).", "Table: essay length (words) by holistic score."),
        ("t05_length_by_prompt", "Length varies strongly by prompt.", "Table: essay length (words) by prompt."),
        ("t06_length_thresholds", "Counts at descriptive length thresholds.", "Table: essays by whitespace word-count thresholds."),
        ("t07_wordcount_agreement", "Agreement between computed and supplied word counts.", "Table: computed versus supplied essay_word_count."),
        ("t08_source_text_by_task", "Source-text missingness is determined by task.", "Table: source-text availability by task."),
        ("t09_partition_integrity", "Summary of train/test overlap checks.", "Table: train-test partition-integrity summary (before exclusion)."),
        ("t10_exclusion_record", "The policy CC-001 exclusion record.", "Table: contamination-control exclusion (policy CC-001)."),
        ("t11_before_after_exclusion", "Counts before and after excluding one training essay.", "Table: effect of the CC-001 exclusion on counts and overlaps."),
        ("t12_development_pool_verification", "Independent checks on the exported pool all pass.", "Table: independent verification of the development pool."),
    ]
    for n, shows, cap in tables:
        add(f"results/tables/{n}.csv", ev + (f" from audit run {run}" if n < "t09" else " from the integrity / exclusion / preparation results"), shows, "Ch. 3 Data (summary table); .md twin for pasting", cap)
    figs = [
        ("fig01_score_distribution", "Score distribution; unimodal, few scores of 1 and 6.", "Ch. 3 Data (labels)", "Figure: number of essays per holistic score in the training file."),
        ("fig02_length_by_score", "Length rises with score overall but is not strictly increasing.", "Ch. 3 Data / Ch. 4 motivation for a length-only control", "Figure: essay length by holistic score (median, IQR and 5th-95th percentile)."),
        ("fig03_rows_per_essay", "Rows are annotation records repeated per essay.", "Ch. 3 Data (unit of analysis)", "Figure: annotation records per essay."),
        ("fig04_essays_per_prompt", "Prompt coverage and imbalance.", "Ch. 3 Data (prompts)", "Figure: essays per prompt."),
    ]
    for n, shows, sec, cap in figs:
        add(f"figures/{n}.png", ev + f" from audit run {run}", shows, sec, cap + " SVG twin alongside.")
    add("archive/run_20261020T1622160000/", "first audit run (old Documents path)", "Historical first run, kept unchanged; superseded for provenance wording only.", "Audit trail", "Archived first audit run.", "Historical - superseded by run " + run)
    add("archive/run_20261020T2111120000/", "identical-content rerun", "Archive made before a cosmetic rerun; same run ID.", "Audit trail", "Archived rerun.", "Historical")
    for lg in sorted((PROJECT / "logs").glob("*.txt")):
        add(f"logs/{lg.name}", f"captured console output ({lg.name})", "Genuine command + console output of that run, with timestamps.", "Appendix (reproducibility)", "Execution log.", "Execution log")
    add("CONTEXT_HANDOVER.md", "manual", "Narrative state of the project, decisions, uncertainties.", "Not for thesis text; project record", "Project handover.", "Project record")
    return R


NOT_PRESERVED = [
    ("Alternative word-count rules (`\\w+`, apostrophe-aware regex) compared with supplied counts", "Exploratory diagnostic run interactively on 2026-10-20; console output not saved. Result recalled from the session: whitespace split matched 1,191 essays exactly, `\\w+` 426, apostrophe-aware 788. **Do not cite**; rerun as a logged script if needed."),
    ("Interactive ID-only query on the cross-partition pair and the lossy essay_id 5.04604E+12", "Exploratory; its findings were then added to the integrity code and are preserved in `results/partition_integrity.json`, so the saved result supersedes the ad hoc output."),
    ("Console output of the audit (2026-10-20, 2026-10-21) and integrity runs", "Not captured when they ran. Their command, environment and timestamps are stored in the JSON and report run records. From this stage on, logs are saved under `logs/`."),
    ("Screenshots", "None captured. The terminal pane was not captured as an image; no screenshot is claimed. Logs are provided as text instead."),
    ("Documentation fetch outputs", "Retrieved by a summarising tool; raw pages and rubric PDFs were not saved (the PDFs could not be decoded). See `docs/source_documentation.md` for what was and was not verified."),
]


def write_index(a, p, items):
    L = ["# Evidence index", "",
         "Each row is an artifact usable in the thesis. Hashes are SHA-256 prefixes at generation time. "
         "Generated by `src/make_evidence.py` from the registry in that file; **add new artifacts to the registry whenever a stage produces them.**", "",
         f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}  ", "",
         "**Status key.** *Descriptive data audit*: final evidence about the dataset (not experimental or model results). "
         "*Data preparation record*: documents policy CC-001 and the development pool. *Exploratory*: not preserved as an artifact and not citable (listed at the end). No model results exist yet.", "",
         "**Privacy.** Artifacts contain aggregates, pseudonymous dataset identifiers and hash prefixes only: no essay text, no demographics, no test labels.", "",
         "| Artifact | SHA-256 (12) | Status | Producing run | What it demonstrates | Suggested thesis section | Draft caption |", "|---|---|---|---|---|---|---|"]
    for it in items:
        path = PROJECT / it["path"]
        h = sha12(path) if path.is_file() else ("(directory)" if path.is_dir() else "MISSING")
        L.append(f"| `{it['path']}` | {h} | {it['status']} | {it['producer']} | {it['shows']} | {it['section']} | {it['caption']} |")
    L += ["", "## Exploratory or not preserved (do not cite as evidence)", "", "| Item | Note |", "|---|---|"]
    L += [f"| {a_} | {b} |" for a_, b in NOT_PRESERVED]
    L += ["", "## Notes", "",
          "- Figures were generated from saved results; nothing was re-audited to produce them.",
          "- The first evidence-build log (`make_evidence_20261020T212718Z.txt`) produced figures whose source footers overlapped axis labels; "
          "they were regenerated from the same saved results by later builds (later logs). Only the latest figure files exist on disk.",
          "- `logs/prepare_development_20261020T213616Z.txt` is the first preparation run; its summary line misreported the annotation-record "
          "count (source total instead of pool total). The code was corrected and rerun (`..._213637Z.txt`); the manifest and report on disk are from the corrected run.",
          "- The rubric/score-scale documentation check is NOT complete: observed scores 1-6 are data observations, not independently verified rubric documentation.",
          "- `logs/eval001_controls_20261020T215738Z.txt` (first and only real run of the controls) ends with exit code 1: a bug in the CLI's final print statement after all outputs and the manifest were written. The saved results were verified independently (`logs/eval001_verify_*.txt`); the print was fixed and a CLI test added; the controls were NOT rerun (the command refuses to overwrite).",
          "- Figure 3 uses the saved histogram of sizes 1-30; the single 31-row essay is not shown.",
          "- Figure/table captions are drafts; check numbers against the JSON before final submission.", ""]
    (PROJECT / "reports" / "evidence_index.md").write_text("\n".join(L), encoding="utf-8")
    missing = [it["path"] for it in items if not (PROJECT / it["path"]).exists()]
    return missing


def main():
    """Build tables, figures and the index; write this run's own log before indexing it."""
    lines = []

    def log(msg):
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line)
        lines.append(line)

    log(f"make_evidence start; command: {' '.join([sys.executable] + sys.argv)}; cwd: {Path.cwd()}")
    log(f"python {sys.version.split()[0]}; matplotlib {matplotlib.__version__}")
    a = json.loads((RES / "audit_results.json").read_text(encoding="utf-8"))
    p = json.loads((RES / "partition_integrity.json").read_text(encoding="utf-8"))
    log(f"inputs: results/audit_results.json (run {a['run_id']}), results/partition_integrity.json "
        f"(started {p['environment']['started_utc']}); raw datasets NOT read")
    make_tables(a, p)
    prep = json.loads((PROJECT / "data" / "prepared" / "preparation_manifest.json").read_text(encoding="utf-8"))
    ver = json.loads((RES / "development_pool_verification.json").read_text(encoding="utf-8"))
    resid = json.loads((RES / "residual_integrity.json").read_text(encoding="utf-8"))
    manifest = json.loads((PROJECT / "policies" / "CC-001_exclusion_manifest.json").read_text(encoding="utf-8"))
    make_policy_tables(prep, ver, resid, manifest)
    man = json.loads((PROJECT / "data" / "splits" / "split_manifest.json").read_text(encoding="utf-8"))
    sver = json.loads((RES / "split_verification.json").read_text(encoding="utf-8"))
    make_split_tables(man, sver)
    log("split tables written from data/splits/split_manifest.json and results/split_verification.json (no essay text read)")
    em = json.loads((RES / "eval001" / "validation_metrics.json").read_text(encoding="utf-8"))
    ep = json.loads((RES / "eval001" / "fitted_parameters.json").read_text(encoding="utf-8"))
    eb = json.loads((RES / "eval001" / "length_group_boundaries.json").read_text(encoding="utf-8"))
    eman = json.loads((RES / "eval001" / "controls_manifest.json").read_text(encoding="utf-8"))
    ever = json.loads((RES / "eval001" / "controls_verification.json").read_text(encoding="utf-8"))
    ccp = RES / "eval001" / "controls_crosscheck_sklearn.json"
    cc = json.loads(ccp.read_text(encoding="utf-8")) if ccp.is_file() else None
    make_eval_tables(em, ep, eb, eman, ever)
    if cc:
        make_crosscheck_table(cc)
    write_eval_report(em, ep, eb, eman, ever, cc)
    tdir = RES / "text001"
    if (tdir / "run_manifest.json").is_file():
        rd = lambda n: json.loads((tdir / n).read_text(encoding="utf-8"))  # noqa: E731
        tm, tsel, tfd, tman, tver, tcc = rd("validation_metrics.json"), rd("selection.json"), rd("feature_diagnostics.json"), rd("run_manifest.json"), rd("verification.json"), rd("crosscheck_sklearn.json")
        make_text_tables(tm, tsel, tfd, tman, tver, tcc, em)
        write_text_report(tm, tsel, tfd, tman, tver, tcc, em)
        log("TEXT-001 tables and report written from results/text001/*.json (validation set only; no test data)")
    tkp = RES / "encoder001_token_audit" / "token_audit.json"
    if tkp.is_file():
        tka_ = json.loads(tkp.read_text(encoding="utf-8"))
        tkl = pd.read_csv(RES / "encoder001_token_audit" / "training_token_lengths.csv")
        make_token_tables(tka_, tkl)
        write_token_report(tka_)
        log("ENCODER-001 token-coverage tables and report written from results/encoder001_token_audit (training essays only; counts, no text)")
    pdir = RES / "encoder001_pilot"
    cdir = RES / "encoder001_checks"
    if (pdir / "pilot_results.json").is_file() and (cdir / "tokenization_validation.json").is_file() and (cdir / "numerical_checks.json").is_file():
        rd2 = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
        tv_, lc_, nc_, pr_ = rd2(cdir / "tokenization_validation.json"), rd2(cdir / "load_and_backend_check.json"), rd2(cdir / "numerical_checks.json"), rd2(pdir / "pilot_results.json")
        pj_ = rd2(pdir / "projection.json") if (pdir / "projection.json").is_file() else None
        make_pilot_tables(tv_, lc_, nc_, pr_, pj_)
        write_pilot_report(tv_, lc_, nc_, pr_, pj_)
        log("ENCODER-001 pilot tables and report written from results/encoder001_checks and results/encoder001_pilot (training essays only; measurements)")
    log("EVAL-001 tables and report written from results/eval001/*.json (validation set only; no raw data, no test data)")
    log("policy tables written from policies/CC-001 manifest, residual_integrity.json, preparation_manifest.json, development_pool_verification.json")
    log("tables written: " + ", ".join(sorted(x.name for x in TAB.glob("*.csv"))))
    make_figures(a)
    make_split_figures(man)
    make_eval_figures(em, eb)
    if (RES / "encoder001_token_audit" / "token_audit.json").is_file():
        make_token_figures(tka_, tkl)
    if (RES / "encoder001_pilot" / "pilot_results.json").is_file():
        make_pilot_figures(pr_, pj_)
    if (RES / "text001" / "length_diagnostic_validation.csv").is_file():
        make_text_figures(tm, tsel, em, pd.read_csv(RES / "text001" / "length_diagnostic_validation.csv"))
    log("figures written: " + ", ".join(sorted(x.name for x in FIG.glob("*.png"))))
    (PROJECT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = PROJECT / "logs" / f"make_evidence_{stamp}.txt"
    log("log closed here; evidence index is written after this log is saved (so its hash is stable)")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    missing = write_index(a, p, registry(a, p))
    print("evidence index written; registered artifacts missing on disk:", missing or "none")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
