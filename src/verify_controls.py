"""Saved-output / refit consistency check for the EVAL-001 control results.

What it does: recomputes the headline numbers from the SAVED prediction files (not from memory),
refits both controls from the training essays and compares, and re-checks that the protocol,
configurations, prepared pool and split files are byte-identical to the hashes recorded at run time.

What it is NOT: an independent reimplementation. It calls the same production functions
(``evaluation.py`` and ``controls.py``) that produced the results, so a mistake inside those
functions would not be caught here. The separate-implementation check is
``crosscheck_controls.py`` (scikit-learn), which does not import them.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from controls import fit_and_predict, load_config, load_split_data
from dataset_audit import sha256_of_file
from evaluation import evaluate_predictions, to_integer_predictions, validate_prediction_frame

PROJECT = Path(__file__).resolve().parent.parent


def verify(out_dir, development_csv, membership_csv, split_manifest, protocol_md, config_dir) -> dict:
    out = Path(out_dir)
    man = json.loads((out / "controls_manifest.json").read_text(encoding="utf-8"))
    saved = json.loads((out / "validation_metrics.json").read_text(encoding="utf-8"))
    bounds = json.loads((out / "length_group_boundaries.json").read_text(encoding="utf-8"))
    tr, va, _ = load_split_data(development_csv, membership_csv, split_manifest)
    chk = {}
    chk["protocol_unchanged_since_run"] = sha256_of_file(Path(protocol_md)) == man["inputs"]["evaluation_protocol"]["sha256"]
    chk["configs_unchanged_since_run"] = all(sha256_of_file(Path(config_dir) / n) == h for n, h in man["inputs"]["configs"].items())
    chk["prepared_pool_unchanged"] = sha256_of_file(Path(development_csv)) == man["inputs"]["development_essays"]["sha256"]
    chk["split_membership_unchanged"] = sha256_of_file(Path(membership_csv)) == man["inputs"]["split_membership"]["sha256"]
    chk["split_manifest_unchanged"] = sha256_of_file(Path(split_manifest)) == man["inputs"]["split_manifest"]["sha256"]
    chk["output_files_match_recorded_hashes"] = all(
        sha256_of_file(Path(o["path"])) == o["sha256"] for k, o in man["outputs"].items() if k != "predictions") and all(
        sha256_of_file(Path(o["path"])) == o["sha256"] for o in man["outputs"]["predictions"].values())
    chk["boundaries_equal_training_percentiles"] = bool(np.allclose(
        bounds["boundaries"], [np.percentile(tr["computed_word_count"], q) for q in (25, 50, 75)]))
    for cfgname in ("training_mean.json", "length_only_ols.json"):
        cfg = load_config(Path(config_dir) / cfgname)
        cid = cfg["control_id"]
        pred = pd.read_csv(out / "predictions" / f"{cid}_validation_predictions.csv")
        pred = validate_prediction_frame(pred, va["essay_id_comp"])                    # exact essay coverage, finite values
        params, raw_va, _ = fit_and_predict(cfg, tr, va)                               # refit from scratch
        chk[f"{cid}_saved_raw_predictions_equal_refit"] = bool(np.allclose(pred["prediction_raw"], raw_va, rtol=0, atol=1e-12))
        chk[f"{cid}_integer_column_equals_protocol_conversion"] = bool(
            (pred["prediction_integer"].to_numpy() == to_integer_predictions(pred["prediction_raw"])).all())
        chk[f"{cid}_true_scores_match_split_validation"] = bool(
            (pred["true_score"].to_numpy() == va.set_index("essay_id_comp").loc[pred["essay_id_comp"], "true_score"].to_numpy()).all())
        fr = va.set_index("essay_id_comp").loc[pred["essay_id_comp"]].reset_index().assign(prediction_raw=pred["prediction_raw"].to_numpy())
        again = evaluate_predictions(fr, bounds)
        s = saved[cid]["validation"]
        chk[f"{cid}_metrics_recomputed_from_saved_predictions_match"] = bool(
            again["pooled"]["qwk"]["qwk"] == s["pooled"]["qwk"]["qwk"] or abs(again["pooled"]["qwk"]["qwk"] - s["pooled"]["qwk"]["qwk"]) < 1e-12
        ) and abs(again["pooled"]["mae_clipped"] - s["pooled"]["mae_clipped"]) < 1e-12 and abs(again["pooled"]["rmse_clipped"] - s["pooled"]["rmse_clipped"]) < 1e-12 \
            and again["confusion_matrix"]["counts"] == s["confusion_matrix"]["counts"]
    chk["training_mean_equals_mean_of_training_scores_only"] = abs(
        json.loads((out / "fitted_parameters.json").read_text())["CTRL-MEAN"]["parameters"]["mean"] - float(tr["true_score"].mean())) < 1e-12
    return {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": chk, "all_passed": all(chk.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify saved EVAL-001 control results.")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "eval001")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--membership", type=Path, default=PROJECT / "data" / "splits" / "split_membership.csv")
    ap.add_argument("--split-manifest", type=Path, default=PROJECT / "data" / "splits" / "split_manifest.json")
    ap.add_argument("--protocol", type=Path, default=PROJECT / "docs" / "evaluation_protocol.md")
    ap.add_argument("--config-dir", type=Path, default=PROJECT / "configs" / "eval001")
    args = ap.parse_args(argv)
    r = verify(args.out_dir, args.development, args.membership, args.split_manifest, args.protocol, args.config_dir)
    r["command"] = " ".join([sys.executable] + sys.argv)
    (args.out_dir / "controls_verification.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    for k, v in r["checks"].items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"all_passed={r['all_passed']}")
    return 0 if r["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
