"""FINAL-EVAL-001 tables, figures and report, built from SAVED results (test mode writes to results/tables, figures/, reports/; dry-run mode writes under its own folder)."""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import make_evidence as me  # noqa: E402
from final_eval_systems import ALL_SYSTEMS, ENCODER_IDS, PRIMARY_REFERENCE, PRIMARY_SEEDS, RIDGE_IDS  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", me.INK, me.MUTED
f4 = lambda x: "undefined" if x is None else f"{x:.4f}"  # noqa: E731
f3 = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731


def ci(d):
    return "no interval (" + str(d.get("reason")) + ")" if not d.get("interval_reported") else f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"


def role(s):
    return "primary" if s in PRIMARY_SEEDS or s == PRIMARY_REFERENCE else "secondary"


def build(ctx):
    FE = ctx.out
    label = "TEST" if ctx.mode == "test" else "DRY-RUN (validation essays standing in for the test set; NOT a result)"
    if ctx.mode != "test":
        me.TAB, me.FIG = FE / "tables", FE / "figures"
    M = json.loads((FE / "test_metrics.json").read_text())
    B = json.loads((FE / "bootstrap.json").read_text())
    V = json.loads((FE / "verification.json").read_text())
    ctxv = M["validation_context"]
    S = M["systems"]
    arr = np.load(FE / "bootstrap_primary_resamples.npz")
    pr = B["primary"]
    pt = B["point_estimates"]
    enc2 = PRIMARY_SEEDS
    mean_enc_q = float(np.mean([pt[s]["qwk"] for s in enc2]))
    val_dq = float(np.mean([ctxv[s]["qwk"] for s in enc2]) - ctxv[PRIMARY_REFERENCE]["qwk"])
    val_dm = float(np.mean([ctxv[s]["mae"] for s in enc2]) - ctxv[PRIMARY_REFERENCE]["mae"])
    # f01
    rows = []
    for nm, d, val in (("ΔQWK = mean encoder-seed QWK − Ridge QWK (PRIMARY ENDPOINT)", pr["qwk_difference"], val_dq), ("ΔMAE = mean encoder-seed MAE − Ridge MAE (supporting evidence)", pr["mae_difference"], val_dm)):
        rows.append([nm, f"{d['point']:+.4f}", ci(d), f"{d['bootstrap_mean']:+.4f}", f"{d['bootstrap_sd']:.4f}", f"{d['bias_bootstrap_mean_minus_point']:+.5f}", d["n_resamples_used"], d["n_excluded_undefined"], f"{val:+.4f} (validation context)"])
    me.write_table("f01_final_primary_comparison", ["statistic", f"{ctx.mode} point estimate", "95% percentile interval", "bootstrap mean", "bootstrap SD", "bootstrap mean − point", "resamples used", "excluded (undefined QWK)", "validation context (point)"], rows)
    # f02
    rows = []
    for s in ALL_SYSTEMS:
        p, v = S[s]["pooled"], ctxv[s]
        rows.append([s, role(s), f4(p["qwk"]["qwk"]), f4(p["mae_clipped"]), f4(p["rmse_clipped"]), f4(v["qwk"]), f4(v["mae"]), f4(v["rmse"]), f"{p['qwk']['qwk'] - v['qwk']:+.4f}" if p["qwk"]["qwk"] is not None else "—"])
    me.write_table("f02_final_all_systems_with_validation_context", ["system", "role", f"{ctx.mode} QWK", f"{ctx.mode} MAE", f"{ctx.mode} RMSE", "validation QWK (context)", "validation MAE (context)", "validation RMSE (context)", "QWK change (test − validation)"], rows)
    # f03
    rows = []
    for s in ALL_SYSTEMS:
        for stat in ("qwk", "mae"):
            d = B["secondary_per_system"][s][stat]
            rows.append([s, stat.upper(), f4(d["point"]) if d["point"] is not None else "undefined", ci(d).replace("+", ""), d["n_excluded_undefined"], "FLAG >1% excluded" if d["flag_excluded_over_limit"] else ""])
    for s in enc2:
        for stat in ("qwk", "mae"):
            d = B["secondary_per_seed_difference"][s][stat]
            rows.append([f"{s} minus Ridge (alpha 1)", stat.upper() + " difference", f"{d['point']:+.4f}", ci(d), d["n_excluded_undefined"], "FLAG >1% excluded" if d["flag_excluded_over_limit"] else ""])
    me.write_table("f03_final_secondary_intervals_exploratory", ["system or contrast", "statistic", "point", "95% percentile interval", "resamples excluded (undefined QWK)", "flag"], rows)
    # f04 seed variation
    rows = []
    for lr, ids in (("2e-5 (primary)", PRIMARY_SEEDS), ("1e-5 (secondary)", [f"lr1e-5_seed{i}" for i in (1, 2, 3)])):
        q, mm = [pt[s]["qwk"] for s in ids], [pt[s]["mae"] for s in ids]
        vq = [ctxv[s]["qwk"] for s in ids]
        rows.append([lr, " / ".join(f"{x:.4f}" for x in q), f"{np.mean(q):.4f}", f"{min(q):.4f}–{max(q):.4f}", f"{np.std(q, ddof=1):.4f}", " / ".join(f"{x:.4f}" for x in mm), " / ".join(f"{x:.4f}" for x in vq)])
    me.write_table("f04_final_seed_variation_descriptive", ["learning rate", f"{ctx.mode} QWK seeds 1/2/3", "mean", "min–max", "sample SD (n=3)", f"{ctx.mode} MAE seeds 1/2/3", "validation QWK seeds 1/2/3 (context)"], rows)
    # f05..f07 subgroups
    def sub(key, name_field, extra):
        out = []
        base = S[PRIMARY_REFERENCE][key]
        for i, row in enumerate(base):
            nm = row[name_field]
            e = [S[s][key][i] for s in enc2]
            out.append((nm, row, e, S["CTRL-LEN"][key][i]))
        return out
    rows = []
    for nm, rr, e, cl in sub("per_prompt", "prompt_name", None):
        rows.append([nm, rr["n"], f3(cl["qwk"]), f3(rr["qwk"]), f"{np.mean([x['qwk'] for x in e]):.3f} [{min(x['qwk'] for x in e):.3f}–{max(x['qwk'] for x in e):.3f}]", "descriptive only (n<30)" if rr["n"] < 30 else ""])
    me.write_table("f05_final_per_prompt_qwk_descriptive", ["prompt", "test essays", "CTRL-LEN", "Ridge alpha 1", "encoder lr 2e-5 mean [min–max]", "note"], rows)
    rows = []
    for nm, rr, e, cl in sub("mae_by_true_score", "true_score", None):
        rows.append([nm, rr["n"], f3(cl["mae_clipped"]), f3(rr["mae_clipped"]), f"{np.mean([x['mae_clipped'] for x in e]):.3f} [{min(x['mae_clipped'] for x in e):.3f}–{max(x['mae_clipped'] for x in e):.3f}]"])
    me.write_table("f06_final_mae_by_true_score", ["true score", "test essays", "CTRL-LEN MAE", "Ridge alpha 1 MAE", "encoder lr 2e-5 MAE mean [min–max]"], rows)
    rows = []
    for nm, rr, e, cl in sub("mae_by_length_group", "length_group", None):
        rows.append([nm, rr["n"], f3(cl["mae_clipped"]), f3(rr["mae_clipped"]), f"{np.mean([x['mae_clipped'] for x in e]):.3f} [{min(x['mae_clipped'] for x in e):.3f}–{max(x['mae_clipped'] for x in e):.3f}]"])
    me.write_table("f07_final_mae_by_length_group", ["length group (training quartiles)", "test essays", "CTRL-LEN MAE", "Ridge alpha 1 MAE", "encoder lr 2e-5 MAE mean [min–max]"], rows)
    # f08 composition
    A = json.loads((FE / "data" / "stageA_manifest.json").read_text()) if ctx.mode == "test" else None
    rows = []
    if A:
        rows += [["records", A["facts"]["records"]], ["essays", A["facts"]["essays"]], ["duplicate groups (singleton groups expected)", f"{A['facts']['groups']} (largest group {A['facts']['max_group_size']})"],
                 ["overlap with post-exclusion development pool (id / exact / normalised text)", " / ".join(str(A["overlap_with_post_exclusion_development_pool"]["counts"][k]) for k in ("id", "exact_text", "normalised_text"))],
                 ["known match to the excluded raw-training essay (documented separately)", f"test essay {A['known_match_documented_separately']['test_essays_with_the_excluded_text']} vs {A['known_match_documented_separately']['excluded_training_essay']}; retained"],
                 ["prompts", A["prompt_composition"]["n_prompts"]], ["prompts not in the development pool", ", ".join(A["prompt_composition"]["prompts_not_in_development_pool"]) or "none"]]
        rows += [[f"prompt: {k}", v] for k, v in A["prompt_composition"]["counts"].items()]
    else:
        rows.append(["dry-run", "validation essays"])
    me.write_table("f08_final_test_composition", ["item", "value"], rows)
    rows = [[k, json.dumps({kk: vv for kk, vv in c.items() if kk not in ("columns_loaded",)}, default=str)[:260], "pass" if c.get("passed", True) else "FAIL"] for k, c in V["checks"].items()]
    me.write_table("f09_final_verification", ["check", "result", "status"], rows)
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    for ax, key, title in ((axes[0], "qwk_difference", "ΔQWK (encoder seeds mean − Ridge)"), (axes[1], "mae_difference", "ΔMAE (encoder seeds mean − Ridge)")):
        me.style(ax)
        x = arr[key][arr["usable"]]
        ax.hist(x, bins=60, color="#c5daf0" if key.startswith("qwk") else "#f6c9b6", edgecolor="white", linewidth=0.4)
        d = pr[key]
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.axvline(d["point"], color=BLUE if key.startswith("qwk") else ORANGE, lw=2)
        ax.axvspan(d["ci_low"], d["ci_high"], color=BLUE if key.startswith("qwk") else ORANGE, alpha=0.12)
        ax.set_title(f"{title}\npoint {d['point']:+.4f}, 95% [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("bootstrap value (5,000 paired group resamples)", color=INK)
        ax.set_yticks([])
    fig.subplots_adjust(bottom=0.26, top=0.82)
    fig.text(0.01, 0.1, "Solid line = point estimate on the full set; shaded band = 95% percentile interval; dashed = zero. Interval is conditional on these fitted models and this test set.", fontsize=7.5, color=INK)
    fig.text(0.01, 0.005, textwrap.fill(f"Source: {ctx.mode} bootstrap (results/final_eval001). {'DRY-RUN on validation essays: not a result.' if ctx.mode != 'test' else 'Seed variation is reported separately; the interval is not a significance test.'}", 130), fontsize=7, color=MUTED, ha="left", va="bottom")
    me.save(fig, "fig24_final_primary_paired_differences")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.2), sharey=True)
    order = list(reversed(ALL_SYSTEMS))
    for ax, stat, ttl in ((axes[0], "qwk", "QWK (higher is better)"), (axes[1], "mae", "MAE (lower is better)")):
        me.style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=me.GRID, linewidth=0.7)
        for i, s in enumerate(order):
            col = BLUE if s.startswith("lr1e-5") else ORANGE if s.startswith("lr2e-5") else INK if s == PRIMARY_REFERENCE else MUTED
            tv = pt[s][stat]
            vv = ctxv[s][stat]
            ax.plot([vv], [i], marker="o", mfc="white", mec=col, mew=1.3, ms=7, ls="none")
            ax.plot([tv], [i], marker="o", color=col, ms=7, ls="none")
            ax.text(tv, i + 0.32, f"{tv:.3f}", ha="center", fontsize=7, color=INK)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=8)
        ax.set_title(ttl, loc="left", fontsize=10, color=INK)
    fig.subplots_adjust(bottom=0.17, top=0.9, left=0.2, wspace=0.08)
    fig.suptitle(f"All 12 systems: {ctx.mode} results (filled) with validation context (hollow)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.075, "Blue = encoder lr 1e-5, orange = encoder lr 2e-5, black = Ridge alpha 1 (primary reference), grey = other Ridge candidates and controls. Hollow markers: validation, where selection was made.", fontsize=7.5, color=INK)
    fig.text(0.01, 0.005, "Source: results/final_eval001 and the saved validation metrics. Descriptive; secondary systems were not used for any selection.", fontsize=7, color=MUTED, ha="left", va="bottom")
    me.save(fig, "fig25_final_all_systems_with_validation_context")
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    me.style(ax)
    sc = np.arange(1, 7)
    g = lambda s: [r["mae_clipped"] for r in S[s]["mae_by_true_score"]]  # noqa: E731
    ax.plot(sc, g("CTRL-LEN"), color=MUTED, marker="s", ms=6, lw=1.4, ls="--", label="CTRL-LEN")
    ax.plot(sc, g(PRIMARY_REFERENCE), color=INK, marker="D", ms=6, lw=1.4, ls="-.", label="Ridge alpha 1")
    per = np.array([g(s) for s in enc2])
    ax.fill_between(sc, per.min(0), per.max(0), color=ORANGE, alpha=0.25, lw=0)
    ax.plot(sc, per.mean(0), color=ORANGE, marker="o", ms=7, lw=2, label="encoder lr 2e-5 (mean; band = min–max of 3 seeds)")
    n = [r["n"] for r in S[PRIMARY_REFERENCE]["mae_by_true_score"]]
    ax.set_xticks(sc)
    ax.set_xticklabels([f"{k}\n(n={m})" for k, m in zip(sc, n)], fontsize=8.5)
    ax.set_xlabel(f"True holistic score ({ctx.mode} essays)", color=INK)
    ax.set_ylabel("MAE of clipped predictions", color=INK)
    ax.set_title("MAE by true score (descriptive subgroup diagnostic)", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.3)
    fig.text(0.01, 0.005, f"Source: results/final_eval001 ({ctx.mode}). Not used to rank systems.", fontsize=7, color=MUTED, ha="left", va="bottom")
    me.save(fig, "fig26_final_mae_by_true_score")
    write_report(ctx, label, M, B, V, A, pt, ctxv, val_dq, val_dm)
    return {"tables": "f01-f09", "figures": "fig24-fig26", "label": label}


def write_report(ctx, label, M, B, V, A, pt, ctxv, val_dq, val_dm):
    FE = ctx.out
    pr = B["primary"]
    q, m = pr["qwk_difference"], pr["mae_difference"]
    enc = PRIMARY_SEEDS
    mean_q = float(np.mean([pt[s]["qwk"] for s in enc]))
    mean_m = float(np.mean([pt[s]["mae"] for s in enc]))
    excl0 = (q["ci_low"] <= 0.0 <= q["ci_high"])
    T = me.TAB
    read = lambda n: (T / f"{n}.md").read_text()  # noqa: E731
    stops = sorted(p.name for p in FE.glob("STOP_FOR_REVIEW_*.json"))
    L = [f"# FINAL-EVAL-001 results and verification report ({label})\n",
         "Specification: `docs/final_eval001_specification.md` with amendment A1 (proposal preserved); inventory frozen in `docs/final_eval001_inventory_frozen.json` before any test text was processed. "
         "Metrics follow EVAL-001 (QWK on integer predictions over categories 1–6; MAE/RMSE on predictions clipped to [1, 6]). Nothing was retrained, reselected, tuned or added; the primary comparison was fixed in advance.\n",
         "## Primary endpoint\n",
         f"Mean QWK of the three selected-encoder seeds (learning rate 2e-5): **{mean_q:.4f}**; QWK of the selected Ridge model (alpha 1): **{pt[PRIMARY_REFERENCE]['qwk']:.4f}**.\n",
         f"- **ΔQWK = {q['point']:+.4f}, 95% percentile interval [{q['ci_low']:+.4f}, {q['ci_high']:+.4f}]** (5,000 paired group resamples, seed 42; {q['n_resamples_used']} resamples used, {q['n_excluded_undefined']} excluded). "
         f"The interval {'contains' if excl0 else 'does not contain'} zero. This is a descriptive statement about the resampling interval, not a significance test and not a probability statement about the models.",
         f"- Supporting evidence (not a second primary criterion): ΔMAE = {m['point']:+.4f}, 95% interval [{m['ci_low']:+.4f}, {m['ci_high']:+.4f}] (negative = lower encoder error); mean encoder MAE {mean_m:.4f} against Ridge {pt[PRIMARY_REFERENCE]['mae']:.4f}.",
         f"- Validation context (selection was made on these essays): ΔQWK {val_dq:+.4f}, ΔMAE {val_dm:+.4f}.\n",
         read("f01_final_primary_comparison"),
         "**How to read the interval.** It is conditional on these six fitted encoders and the fitted Ridge model, and on this test set; it reflects how the difference would vary over other essay samples like this one (resampling duplicate groups, which are single essays here). It does not include retraining variability, the choice of learning rate, epoch and Ridge alpha (all made on validation essays), or dependence between essays by the same student or between similar essays beyond exact duplicates (unknown, cannot be modelled; likely to make the interval too narrow). Prompt proportions vary across resamples only among the prompts observed in this test set; this says nothing about unseen prompts. Seed variation is reported separately below and is not part of the interval; three seeds do not capture all training uncertainty.\n",
         "![paired differences](../figures/fig24_final_primary_paired_differences.png)\n" if ctx.mode == "test" else "",
         "## All 12 predefined systems (secondary results are exploratory and unadjusted)\n", read("f02_final_all_systems_with_validation_context"),
         "Figure `fig25_final_all_systems_with_validation_context`. Secondary intervals, with the number of resamples excluded for undefined QWK printed for every interval (the primary stopping rule is not applied to them):\n", read("f03_final_secondary_intervals_exploratory"),
         "## Seed variation (descriptive; not an interval)\n", read("f04_final_seed_variation_descriptive"),
         "## Subgroup diagnostics (descriptive; not used to rank systems)\n", read("f05_final_per_prompt_qwk_descriptive"), read("f06_final_mae_by_true_score"), read("f07_final_mae_by_length_group"), "Figure `fig26_final_mae_by_true_score`.\n",
         "## Test set composition and integrity\n", read("f08_final_test_composition"),
         "## Verification\n", read("f09_final_verification"),
         f"Execution safeguards (column allow-list at the pre-label loader, the freeze gate before the label loader, one fresh process per encoder, logs and timestamps) make early label access unlikely and leave a record; they are not proof of historical non-access, which rests on the project record. Stop-for-review files: {', '.join(stops) if stops else 'none'}.\n",
         "## Limitations\n",
         "- Epoch, learning rate and Ridge alpha were selected on validation essays; the test set was used once for evaluation, but the selection history is part of what these results are conditional on.",
         "- Intervals are conditional on the fitted models and this test set; unknown student and near-duplicate dependence is not modelled; the bootstrap does not estimate generalisation to unseen prompts.",
         "- Three seeds per learning rate; seed ranges are descriptive.",
         "- No practical-difference margin was specified; practical relevance is a separate judgement.",
         "- Unresolved earlier items: published PERSUADE article text, final-score derivation, column definitions, provider checksums, identifier definitions, 83 large word-count discrepancies.\n"]
    out = (PROJECT / "reports" / "final_eval001_report.md") if ctx.mode == "test" else (FE / "report_dryrun.md")
    out.write_text("\n".join(x for x in L if x != ""), encoding="utf-8")
