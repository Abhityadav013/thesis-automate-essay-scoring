"""Verification of the saved TEXT-001 results (run in a fresh process after the run).

Three kinds of check, with tolerances read from the record written BEFORE the run (docs/text001_prerun_hashes.json):
  1. file integrity: specification, configurations, pre-run record, inputs and every saved output match their hashes;
  2. RECONSTRUCTION with a separate implementation: validation predictions rebuilt from the saved vocabulary, IDF vector,
     coefficients and intercept using our own tokeniser and TF-IDF arithmetic, without scikit-learn's vectorizer;
  3. REPEATABILITY: the whole fit is repeated (production code, fresh process) and compared within the recorded tolerance.
Repeatability and file checks share production code by design; check 2 does not. None of them says anything about the
numerical convergence of the solver. No bitwise identity is promised; the tolerance is the criterion.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crosscheck_controls import exact_clip_round
from dataset_audit import sha256_of_file
from text001 import CONFIG_FILES, TOKEN_PATTERN, VECTORIZER_CONFIG, fit_pipeline, load_text_split

PROJECT = Path(__file__).resolve().parent.parent


def reconstruct_raw(texts, terms, idf, coef, intercept) -> np.ndarray:
    """Predictions from saved arrays only: lowercase, regex tokens, unigrams + bigrams, 1+ln(tf), IDF, L2 norm, dot + intercept."""
    index = {t: i for i, t in enumerate(terms)}
    out = np.empty(len(texts))
    pat = re.compile(TOKEN_PATTERN)
    for k, text in enumerate(texts):
        toks = pat.findall(text.lower())
        grams = toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]
        counts = Counter(g for g in grams if g in index)
        w = {index[g]: (1.0 + math.log(c)) * idf[index[g]] for g, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in w.values()))
        out[k] = intercept + (sum(coef[i] * v for i, v in w.items()) / norm if norm > 0 else 0.0)
    return out


def nearest_boundary_distance(x: float) -> float:
    return abs(x - (math.floor(x) + 0.5))


def verify(out_dir, dev, mem, split_manifest, spec, config_dir, prerun_json) -> dict:
    out = Path(out_dir)
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    rec = json.loads(Path(prerun_json).read_text(encoding="utf-8"))
    tol = rec["pre_recorded_tolerances"]
    chk, detail = {}, {"tolerances_used": tol}
    chk["specification_matches_prerun_record_and_run_manifest"] = (sha256_of_file(Path(spec)) == rec["specification"]["sha256"]
                                                                  == man["inputs"]["specification"]["sha256"])
    chk["configs_match_prerun_record_and_run_manifest"] = all(
        sha256_of_file(Path(config_dir) / Path(p).name) == h == man["inputs"]["configs"][Path(p).name] for p, h in rec["configs"].items())
    chk["prerun_record_unchanged"] = sha256_of_file(Path(prerun_json)) == man["inputs"]["prerun_hash_record"]["sha256"]
    chk["prepared_pool_and_split_unchanged"] = (sha256_of_file(Path(dev)) == man["inputs"]["development_essays"]["sha256"]
                                                and sha256_of_file(Path(mem)) == man["inputs"]["split_membership"]["sha256"]
                                                and sha256_of_file(Path(split_manifest)) == man["inputs"]["split_manifest"]["sha256"])
    outs = man["outputs"]
    chk["saved_outputs_match_manifest_hashes"] = (
        all(sha256_of_file(Path(o["path"])) == o["sha256"] for o in outs["predictions"].values())
        and all(sha256_of_file(out / "fitted" / n) == h for n, h in outs["fitted_arrays"].items())
        and all(sha256_of_file(Path(outs[k]["path"])) == outs[k]["sha256"] for k in ("selection", "validation_metrics", "feature_diagnostics")))
    chk["test_set_not_an_input"] = man["inputs"]["official_test_set"].startswith("not read")

    tr, va, _ = load_text_split(dev, mem, split_manifest)
    terms = json.loads((out / "fitted" / "vocabulary_terms.json").read_text(encoding="utf-8"))
    idf = np.load(out / "fitted" / "idf.npy", allow_pickle=False)           # no pickle anywhere
    metrics = json.loads((out / "validation_metrics.json").read_text(encoding="utf-8"))
    chk["fit_records_present_for_all_four_candidates"] = (len(metrics) == 4 and all(
        m["fit"]["n_iter"] is not None and "warnings" in m["fit"] and all(m["fit"]["finite_outputs"].values()) for m in metrics.values()))
    detail["fit_records"] = {c: {"n_iter": m["fit"]["n_iter"], "max_iter": m["fit"]["max_iter"], "warnings": m["fit"]["warnings"],
                                 "screening_passed": m["fit"]["screening_passed"]} for c, m in metrics.items()}

    # 2. reconstruction (separate implementation)
    t0 = time.perf_counter()
    recon = {}
    for cid in metrics:
        z = np.load(out / "fitted" / f"{cid}_model.npz", allow_pickle=False)
        saved = pd.read_csv(out / "predictions" / f"{cid}_validation_predictions.csv").set_index("essay_id_comp").loc[va["essay_id_comp"]]
        raw = reconstruct_raw(list(va["full_text"]), terms, idf, z["coef"], float(z["intercept"]))
        d = np.abs(raw - saved["prediction_raw"].to_numpy())
        ints = np.array([exact_clip_round(float(x))[1] for x in raw])
        mism = np.flatnonzero(ints != saved["prediction_integer"].to_numpy())
        recon[cid] = {"max_abs_diff": float(d.max()), "integer_mismatches": int(len(mism)),
                      "mismatch_distance_to_rounding_boundary": [nearest_boundary_distance(float(raw[i])) for i in mism[:20]]}
        chk[f"{cid}_reconstruction_within_tolerance"] = bool(d.max() <= tol["reconstruction_max_abs_raw_prediction_diff"])
        chk[f"{cid}_reconstructed_integer_predictions_match"] = bool(len(mism) == 0)
    detail["reconstruction"] = recon
    detail["reconstruction_runtime_seconds"] = time.perf_counter() - t0

    # 3. repeatability
    t0 = time.perf_counter()
    cfg_vec = json.loads((Path(config_dir) / VECTORIZER_CONFIG).read_text(encoding="utf-8"))
    cfgs = [json.loads((Path(config_dir) / f).read_text(encoding="utf-8")) for f in CONFIG_FILES]
    pipe = fit_pipeline(tr, va, cfg_vec, cfgs)
    chk["repeat_vocabulary_identical"] = list(map(str, pipe["vectorizer"].get_feature_names_out())) == terms
    idf_d = float(np.abs(pipe["vectorizer"].idf_ - idf).max())
    chk["repeat_idf_within_tolerance"] = idf_d <= tol["repeat_idf_max_abs_diff"]
    rep = {"idf_max_abs_diff": idf_d}
    for cid, f in pipe["fits"].items():
        z = np.load(out / "fitted" / f"{cid}_model.npz", allow_pickle=False)
        saved = pd.read_csv(out / "predictions" / f"{cid}_validation_predictions.csv").set_index("essay_id_comp").loc[va["essay_id_comp"]]
        d = float(np.abs(f["raw_val"] - saved["prediction_raw"].to_numpy()).max())
        ints = np.array([exact_clip_round(float(x))[1] for x in f["raw_val"]])
        mism = np.flatnonzero(ints != saved["prediction_integer"].to_numpy())
        rep[cid] = {"max_abs_prediction_diff": d, "max_abs_coefficient_diff": float(np.abs(f["model"].coef_ - z["coef"]).max()),
                    "intercept_abs_diff": float(abs(f["model"].intercept_ - float(z["intercept"]))),
                    "integer_mismatches": int(len(mism)),
                    "mismatch_distance_to_rounding_boundary": [nearest_boundary_distance(float(f["raw_val"][i])) for i in mism[:20]],
                    "n_iter_original": metrics[cid]["fit"]["n_iter"], "n_iter_repeat": f["info"]["n_iter"],
                    "warnings_repeat": f["info"]["warnings"]}
        chk[f"{cid}_repeat_within_tolerance"] = d <= tol["repeat_max_abs_raw_prediction_diff"]
        chk[f"{cid}_repeat_integer_predictions_match"] = len(mism) == 0
    rep["runtime_seconds_repeat_fit"] = time.perf_counter() - t0
    detail["repeatability"] = rep
    return {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": chk, "all_passed": all(chk.values()),
            "detail": detail, "scope_note": "Does not establish numerical convergence of the solver. No bitwise identity is promised."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify saved TEXT-001 results (reconstruction and repeat fit).")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "text001")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--membership", type=Path, default=PROJECT / "data" / "splits" / "split_membership.csv")
    ap.add_argument("--split-manifest", type=Path, default=PROJECT / "data" / "splits" / "split_manifest.json")
    ap.add_argument("--spec", type=Path, default=PROJECT / "docs" / "text001_specification.md")
    ap.add_argument("--config-dir", type=Path, default=PROJECT / "configs" / "text001")
    ap.add_argument("--prerun", type=Path, default=PROJECT / "docs" / "text001_prerun_hashes.json")
    args = ap.parse_args(argv)
    target = args.out_dir / "verification.json"
    if target.exists():
        print(f"REFUSING to overwrite {target}", file=sys.stderr)
        return 2
    r = verify(args.out_dir, args.development, args.membership, args.split_manifest, args.spec, args.config_dir, args.prerun)
    r["command"] = " ".join([sys.executable] + sys.argv)
    target.write_text(json.dumps(r, indent=2), encoding="utf-8")
    for k, v in r["checks"].items():
        print(("PASS " if v else "FAIL ") + k)
    rc = r["detail"]["reconstruction"]; rp = r["detail"]["repeatability"]
    print("reconstruction max abs diff:", {c: f"{v['max_abs_diff']:.2e}" for c, v in rc.items()})
    print("repeat max abs prediction diff:", {c: f"{v['max_abs_prediction_diff']:.2e}" for c, v in rp.items() if isinstance(v, dict) and "max_abs_prediction_diff" in v})
    print(f"all_passed={r['all_passed']}")
    return 0 if r["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
