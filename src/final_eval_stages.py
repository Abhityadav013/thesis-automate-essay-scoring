"""FINAL-EVAL-001 stage functions (gate, frozen inventory, test preparation, blind inference, freeze, labels/metrics/bootstrap, independent verification).

Every function raises FinalEvalError on a specified failure; the CLI (src/run_final_eval001.py) stops and records it. A dry-run context (validation essays standing in for
the test set, written elsewhere) exercises the label-dependent stages before the real run; it never touches the test files.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix as sk_confusion

import final_eval_data as fd
from dataset_audit import sha256_of_file, to_python
from evaluation import evaluate_predictions
from final_eval_data import FinalEvalError, utc
from final_eval_systems import ALL_SYSTEMS, ENCODER_IDS, PRIMARY_REFERENCE, PRIMARY_SEEDS, RIDGE_IDS, saved_validation_raw
from final_eval_uncertainty import explicit_resample, group_index, index_hash, iter_group_counts, paired_bootstrap

PROJECT = Path(__file__).resolve().parent.parent
FE = PROJECT / "results" / "final_eval001"
CONFIG = json.loads((PROJECT / "configs" / "final_eval001" / "final_eval.json").read_text())
TOL = CONFIG["tolerances"]
# Public release: dataset locations come from environment variables (see README), defaulting to the local layout.
TEST_CSV = PROJECT / os.environ.get("PERSUADE_TEST_CSV", "data/raw/persuade/persuade_corpus_2.0_test.csv")
TRAIN_CSV = PROJECT / os.environ.get("PERSUADE_TRAIN_CSV", "data/raw/persuade/persuade_corpus_2.0_train.csv")
FROZEN = PROJECT / "docs" / "final_eval001_inventory_frozen.json"
PY = os.environ.get("AES_PYTHON", sys.executable)   # public release: was the project .venv interpreter


INFERENCE_CODE = ["src/final_eval_predict_classical.py", "src/final_eval_predict_encoder.py", "src/final_eval_systems.py", "src/encoder001_model.py", "src/encoder001_tokenization.py", "src/evaluation.py", "src/controls.py"]


def tol_for(system):
    return TOL["encoder_validation_reproduction_max_abs_raw"] if system in ENCODER_IDS else TOL["ridge_validation_reproduction_max_abs_raw"] if system in RIDGE_IDS else TOL["controls_validation_reproduction_max_abs_raw"]


def run_sub(args, log_path=None):
    t0 = time.perf_counter()
    p = subprocess.run([PY] + args, capture_output=True, text=True, cwd=PROJECT)
    if log_path:
        Path(log_path).write_text(f"# command: {' '.join(args)}\n# exit code: {p.returncode}\n# seconds: {time.perf_counter() - t0:.1f}\n--- stdout\n{p.stdout}\n--- stderr (tail)\n{p.stderr[-4000:]}\n")
    if p.returncode != 0:
        raise FinalEvalError(f"subprocess failed ({p.returncode}): {' '.join(args)}\n{p.stderr[-1500:]}")
    return p


# ------------------------------------------------------------------ gate --
def stage_gate(out=FE / "gate"):
    """Reproduction gate: each system's final inference code reproduces its saved validation predictions within the pre-recorded tolerance."""
    out.mkdir(parents=True, exist_ok=True)
    run_sub(["src/final_eval_predict_classical.py", "--split", "validation", "--out", str(out)], out / "classical_gate.log")
    for r in ENCODER_IDS:
        run_sub(["src/final_eval_predict_encoder.py", "--run", r, "--split", "validation", "--out", str(out)], out / f"{r}_gate.log")
    rows, ok = {}, True
    for s in ALL_SYSTEMS:
        g = pd.read_csv(out / f"{s}_validation_predictions.csv")
        sv = saved_validation_raw(s)
        same_ids = list(g["essay_id_comp"]) == list(sv["essay_id_comp"])
        d = float(np.abs(g["prediction_raw"].to_numpy() - sv["prediction_raw"].to_numpy()).max()) if same_ids else float("inf")
        mism = int((g["prediction_integer"].to_numpy() != sv["prediction_integer"].to_numpy()).sum()) if same_ids else -1
        rows[s] = {"same_ids_in_order": same_ids, "max_abs_raw_difference": d, "tolerance": tol_for(s), "integer_mismatches": mism, "passed": bool(same_ids and d <= tol_for(s)),
                   "output_sha256": sha256_of_file(out / f"{s}_validation_predictions.csv")}
        ok &= rows[s]["passed"]
    rep = {"created_utc": utc(), "all_passed": bool(ok), "systems": rows, "note": "same scripts and settings as the test inference; only --split differs",
           "inference_code_sha256": {p: sha256_of_file(PROJECT / p) for p in INFERENCE_CODE}}
    (out / "gate_report.json").write_text(json.dumps(to_python(rep), indent=2))
    if not ok:
        raise FinalEvalError("reproduction gate failed: " + ", ".join(s for s, r in rows.items() if not r["passed"]))
    return rep


# ------------------------------------------------------------- inventory --
def _hash_list():
    inv = json.loads((PROJECT / "docs" / "final_eval001_inventory.json").read_text())
    files = {}
    for r, v in inv["encoder_runs"].items():
        files[v["weights"]] = v["weights_sha256_in_manifest"]
        files[f"results/encoder001_runs/{r}/run_manifest.json"] = v["run_manifest_sha256"]
    for s, v in inv["text001_ridge"].items():
        files[v["model"]] = v["model_sha256"]
        files[v["config"]] = v["config_sha256"]
    for k, v in inv["encoder_shared_artifacts"].items():
        if isinstance(v, list) and len(v) == 2:                                          # [path, sha256]; the "inference" entry is a settings dict
            files[v[0]] = v[1]
    files.update(inv["text001_shared_artifacts"])
    files[inv["controls"]["fitted_parameters"]] = inv["controls"]["fitted_parameters_sha256"]
    files[inv["controls"]["length_group_boundaries"]] = inv["controls"]["length_group_boundaries_sha256"]
    files.update(inv["controls"]["configs"])
    files.update(inv["data_and_split"])
    return inv, files


def stage_freeze_inventory(new_code):
    """Complete and freeze the inventory (new file; the proposal is preserved): every proposal artifact re-hashed, plus all execution code, the gate report and the amendment."""
    if FROZEN.exists():
        raise FinalEvalError("frozen inventory already exists")
    gate = FE / "gate" / "gate_report.json"
    if not gate.is_file() or not json.loads(gate.read_text())["all_passed"]:
        raise FinalEvalError("the reproduction gate has not passed")
    for p, h in json.loads(gate.read_text())["inference_code_sha256"].items():
        if sha256_of_file(PROJECT / p) != h:
            raise FinalEvalError(f"inference code {p} changed after the reproduction gate: the gate no longer applies")
    inv, files = _hash_list()
    current = {}
    for p, h in files.items():
        cur = sha256_of_file(PROJECT / p)
        if cur != h:
            raise FinalEvalError(f"{p} differs from the proposed inventory")
        current[p] = cur
    code = {p: sha256_of_file(PROJECT / p) for p in sorted(set(new_code) | set(inv["code"]))}
    rec = {"status": "FROZEN before any test text was processed", "frozen_utc": utc(), "proposal_preserved": "docs/final_eval001_inventory.json and docs/final_eval001_specification.md (unchanged)",
           "artifacts_sha256": current, "code_sha256": code, "records_sha256": {p: sha256_of_file(PROJECT / p) for p in ["docs/final_eval001_specification.md", "docs/final_eval001_specification_amendment_A1.md",
                                                                                                                        "docs/final_eval001_proposed_hashes.json", "docs/final_eval001_inventory.json", "configs/final_eval001/final_eval.json",
                                                                                                                        "docs/evaluation_protocol.md", "results/final_eval001/gate/gate_report.json"]},
           "not_hash_frozen": {"src/make_evidence.py": "shared evidence registry edited after every stage; the report builder uses only its table-writing and plotting helpers (write_table, style, save)"}, "systems": list(ALL_SYSTEMS), "primary": {"encoder_seeds": PRIMARY_SEEDS, "reference": PRIMARY_REFERENCE},
           "official_test_files_recorded": inv["official_test_files_recorded_byte_hashes"], "test_data_processed_before_freeze": False}
    FROZEN.write_text(json.dumps(rec, indent=2))
    return rec


def verify_frozen_inventory():
    if not FROZEN.is_file():
        raise FinalEvalError("no frozen inventory")
    rec = json.loads(FROZEN.read_text())
    for sect in ("artifacts_sha256", "code_sha256", "records_sha256"):
        for p, h in rec[sect].items():
            if sha256_of_file(PROJECT / p) != h:
                raise FinalEvalError(f"frozen inventory mismatch: {p}")
    return {"verified_utc": utc(), "frozen_sha256": sha256_of_file(FROZEN), "n_files": sum(len(rec[s]) for s in ("artifacts_sha256", "code_sha256", "records_sha256"))}


# -------------------------------------------------------- stage A: prepare --
def stage_prepare():
    inv = json.loads(FROZEN.read_text())
    rec = inv["official_test_files_recorded"]["persuade_corpus_2.0_test.csv"]
    out = FE / "data"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "stageA_manifest.json").exists():
        raise FinalEvalError("stage A already done")
    chk = fd.check_bytes_and_header(TEST_CSV, TRAIN_CSV, rec["sha256"], rec["size_bytes"])
    df = fd.read_pre_label(TEST_CSV)
    tbl, facts = fd.build_essay_table(df)
    dev = pd.read_csv(PROJECT / "data/prepared/development_essays.csv", dtype=str, na_filter=False, usecols=["essay_id_comp", "exact_text_sha256", "text_norm_sha256", "prompt_name"])
    man = json.loads((PROJECT / "policies/CC-001_exclusion_manifest.json").read_text())["entries"][0]
    known = {"normalised_text_sha256": man["normalised_text_sha256"], "exact_text_sha256": man["matched_test"]["exact_text_sha256"], "test_essay_id_comp": man["matched_test"]["essay_id_comp"],
             "train_essay_id_comp": man["essay_id_comp"]}
    ov = fd.overlap_with_development(tbl, dev, known)
    if ov["overlap_with_development_pool"]:
        raise FinalEvalError(f"test essays overlap the post-exclusion development pool: {ov['counts']}")
    if not ov["known_cc001_match"]["matches_expectation"] or not ov["known_cc001_match"]["exact_hash_equals_manifest"]:
        raise FinalEvalError("the known CC-001 match is not as recorded")
    comp = fd.prompt_composition(tbl, set(dev["prompt_name"]))
    lossy = sorted(set(tbl["essay_id"]) & set(pd.read_csv(PROJECT / "data/prepared/development_essays.csv", dtype=str, na_filter=False, usecols=["essay_id"])["essay_id"]))
    path = out / "test_essays_prepared.csv"
    tbl.to_csv(path, index=False, lineterminator="\n")
    m = {"created_utc": utc(), "byte_integrity": chk, "facts": facts, "overlap_with_post_exclusion_development_pool": ov, "known_match_documented_separately": ov["known_cc001_match"],
         "essay_id_string_collisions_with_development": {"values": lossy, "note": "scientific-notation artifact of the essay_id string (known); the project identifier essay_id_comp has zero overlap"},
         "prompt_composition": comp, "columns_loaded": list(fd.PRE_LABEL_COLUMNS), "score_column_requested": False, "prepared_file": "results/final_eval001/data/test_essays_prepared.csv",
         "prepared_file_sha256": sha256_of_file(path), "note": "DATA ARTIFACT derived from student essays: do not publish"}
    (out / "stageA_manifest.json").write_text(json.dumps(to_python(m), indent=2))
    return m


# -------------------------------------------------- stage C: blind inference --
def stage_predict():
    out = FE / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*_test_predictions.csv")):
        raise FinalEvalError("test predictions already exist")
    run_sub(["src/final_eval_predict_classical.py", "--split", "test", "--out", str(out)], out / "classical_test.log")
    for r in ENCODER_IDS:
        run_sub(["src/final_eval_predict_encoder.py", "--run", r, "--split", "test", "--out", str(out)], out / f"{r}_test.log")
    tbl_ids = list(pd.read_csv(FE / "data" / "test_essays_prepared.csv", dtype=str, usecols=["essay_id_comp"])["essay_id_comp"])
    for s in ALL_SYSTEMS:
        p = pd.read_csv(out / f"{s}_test_predictions.csv")
        if list(p["essay_id_comp"].astype(str)) != tbl_ids or not np.isfinite(p["prediction_raw"]).all() or "true_score" in p.columns:
            raise FinalEvalError(f"prediction file for {s} fails the id/finite/blind check")
    return {"systems": len(ALL_SYSTEMS), "essays": len(tbl_ids)}


def stage_freeze():
    out = FE / "predictions"
    names = [f"{s}_test_predictions.csv" for s in ALL_SYSTEMS]
    for n in names:
        if not (out / n).is_file():
            raise FinalEvalError(f"missing prediction file {n}")
    p = FE / "prediction_freeze.json"
    if p.exists():
        raise FinalEvalError("freeze record exists")
    rec = {"created_utc": utc(), "prediction_sha256": {n: sha256_of_file(out / n) for n in names},
           "prepared_test_table_sha256": sha256_of_file(FE / "data" / "test_essays_prepared.csv"), "frozen_inventory_sha256": sha256_of_file(FROZEN), "labels_read_before_this_record": False,
           "note": "recorded before the score column is loaded; the label loader refuses to run without a matching record (execution safeguard, not proof of historical non-access)"}
    p.write_text(json.dumps(rec, indent=2))
    return rec


# ------------------------------------------------------------- evaluation --
@dataclass
class Context:
    mode: str                 # "test" | "dry-run"
    out: Path
    pred_dir: Path
    pred_suffix: str
    meta: pd.DataFrame        # essay_id_comp, duplicate_group_key, prompt_name, computed_word_count (blind fields)
    load_labels: object       # callable(expected_ids) -> (DataFrame[id,true_score], facts)


def context_test() -> Context:
    meta = pd.read_csv(FE / "data" / "test_essays_prepared.csv", dtype=str, na_filter=False, usecols=["essay_id_comp", "duplicate_group_key", "prompt_name", "computed_word_count"])
    meta["computed_word_count"] = meta["computed_word_count"].astype(int)
    return Context("test", FE, FE / "predictions", "test", meta,
                   lambda ids: fd.read_labels(TEST_CSV, FE / "prediction_freeze.json", FE / "predictions", ids))


def context_dry_run() -> Context:
    dev = pd.read_csv(PROJECT / "data/prepared/development_essays.csv", dtype=str, na_filter=False, usecols=["essay_id_comp", "duplicate_group_key", "prompt_name", "computed_word_count", "holistic_essay_score"])
    mem = pd.read_csv(PROJECT / "data/splits/split_membership.csv", dtype=str, usecols=["essay_id_comp", "split"])
    t = dev.merge(mem, on="essay_id_comp")
    t = t[t["split"] == "validation"].reset_index(drop=True)
    t["computed_word_count"] = t["computed_word_count"].astype(int)
    meta = t[["essay_id_comp", "duplicate_group_key", "prompt_name", "computed_word_count"]]
    labels = pd.DataFrame({"essay_id_comp": t["essay_id_comp"], "true_score": t["holistic_essay_score"].astype(int)})
    return Context("dry-run", FE / "dryrun", FE / "gate", "validation", meta, lambda ids: (labels, {"records_read": len(labels), "essays": len(labels), "labels_loaded_utc": utc(), "columns_loaded": ["dry-run: validation labels"]}))


def validation_context() -> dict:
    """Saved validation metrics of every system (clearly labelled context: selection was made on these essays)."""
    out = {}
    for r in ENCODER_IDS:
        m = json.loads((PROJECT / "results" / "encoder001_runs" / r / "run_manifest.json").read_text())["best_epoch"]
        out[r] = {"qwk": m["qwk"], "mae": m["mae"]}
        e = json.loads((PROJECT / "results" / "encoder001_runs" / r / "metrics" / f"epoch_{m['epoch']}_validation_metrics.json").read_text())
        out[r]["rmse"] = e["rmse"]
    for s in RIDGE_IDS:
        v = json.loads((PROJECT / "results/text001/validation_metrics.json").read_text())[s]["validation"]["pooled"]
        out[s] = {"qwk": v["qwk"]["qwk"], "mae": v["mae_clipped"], "rmse": v["rmse_clipped"]}
    for s in ("CTRL-MEAN", "CTRL-LEN"):
        v = json.loads((PROJECT / "results/eval001/validation_metrics.json").read_text())[s]["validation"]["pooled"]
        out[s] = {"qwk": v["qwk"]["qwk"], "mae": v["mae_clipped"], "rmse": v["rmse_clipped"]}
    return out


def stage_evaluate(ctx: Context):
    ctx.out.mkdir(parents=True, exist_ok=True)
    if (ctx.out / "test_metrics.json").exists():
        raise FinalEvalError("metrics already exist")
    meta = ctx.meta
    ids = list(meta["essay_id_comp"])
    preds = {}
    for s in ALL_SYSTEMS:
        p = pd.read_csv(ctx.pred_dir / f"{s}_{ctx.pred_suffix}_predictions.csv")
        if list(p["essay_id_comp"].astype(str)) != ids:
            raise FinalEvalError(f"{s}: predictions do not cover the essays once each in order")
        preds[s] = p
    labels, lfacts = ctx.load_labels(ids)
    lab = labels.set_index("essay_id_comp").loc[ids, "true_score"].to_numpy()
    bounds = json.loads((PROJECT / "results/eval001/length_group_boundaries.json").read_text())
    metrics = {}
    for s in ALL_SYSTEMS:
        fr = pd.DataFrame({"true_score": lab, "prediction_raw": preds[s]["prediction_raw"].to_numpy(), "prompt_name": meta["prompt_name"].to_numpy(), "computed_word_count": meta["computed_word_count"].to_numpy()})
        metrics[s] = evaluate_predictions(fr, bounds)
    (ctx.out / "labels_loaded.json").write_text(json.dumps(to_python(lfacts), indent=2))
    sy = {s: {"integer": preds[s]["prediction_integer"].to_numpy(), "clipped": preds[s]["prediction_clipped"].to_numpy()} for s in ALL_SYSTEMS}
    cfg = CONFIG["bootstrap"]
    boot = paired_bootstrap(lab, meta["duplicate_group_key"].to_numpy(), sy, PRIMARY_SEEDS, PRIMARY_REFERENCE, n_resamples=cfg["resamples"], seed=cfg["seed"], return_resamples=True)
    rs = boot.pop("resamples")
    np.savez(ctx.out / "bootstrap_primary_resamples.npz", qwk_difference=rs["qwk_difference"], mae_difference=rs["mae_difference"], usable=rs["usable"])
    (ctx.out / "bootstrap.json").write_text(json.dumps(to_python(boot), indent=2))
    (ctx.out / "test_metrics.json").write_text(json.dumps(to_python({"mode": ctx.mode, "systems": metrics, "validation_context": validation_context(), "labels": lfacts}), indent=2))
    return {"metrics": metrics, "bootstrap": boot}


# ----------------------------------------------------------- verification --
def stage_verify(ctx: Context):
    res = {"created_utc": utc(), "mode": ctx.mode, "checks": {}}
    ids = list(ctx.meta["essay_id_comp"])
    m = json.loads((ctx.out / "test_metrics.json").read_text())
    boot = json.loads((ctx.out / "bootstrap.json").read_text())
    lab_all, _ = ctx.load_labels(ids)                              # the same guarded loader (test: refuses without a matching freeze record)
    lab = lab_all.set_index("essay_id_comp").loc[ids, "true_score"].to_numpy()
    worst, conf_ok, int_ok = 0.0, True, True
    per = {}
    for s in ALL_SYSTEMS:
        p = pd.read_csv(ctx.pred_dir / f"{s}_{ctx.pred_suffix}_predictions.csv")
        raw = p["prediction_raw"].to_numpy()
        clipped = np.clip(raw, 1, 6)
        integer = np.floor(clipped + 0.5).astype(int)
        int_ok &= bool((integer == p["prediction_integer"].to_numpy()).all()) and bool(np.array_equal(clipped, p["prediction_clipped"].to_numpy()))
        q = float(cohen_kappa_score(lab, integer, weights="quadratic", labels=[1, 2, 3, 4, 5, 6]))
        mae = float(np.mean(np.abs(clipped - lab)))
        rmse = float(np.sqrt(np.mean((clipped - lab) ** 2)))
        cm = sk_confusion(lab, integer, labels=[1, 2, 3, 4, 5, 6]).tolist()
        sm = m["systems"][s]
        d = max(abs(q - sm["pooled"]["qwk"]["qwk"]), abs(mae - sm["pooled"]["mae_clipped"]), abs(rmse - sm["pooled"]["rmse_clipped"]))
        worst = max(worst, d)
        conf_ok &= cm == sm["confusion_matrix"]["counts"]
        per[s] = {"qwk": q, "mae": mae, "rmse": rmse}
    res["checks"]["independent_metrics"] = {"worst_abs_difference": worst, "tolerance": TOL["metric_crosscheck_abs"], "passed": bool(worst <= TOL["metric_crosscheck_abs"]), "n_systems": len(ALL_SYSTEMS)}
    res["checks"]["integer_conversion_and_clipping"] = {"passed": bool(int_ok)}
    res["checks"]["confusion_matrices_equal_scikit_learn"] = {"passed": bool(conf_ok)}
    # primary statistic recomputed from the independent per-system values
    pq = float(np.mean([per[s]["qwk"] for s in PRIMARY_SEEDS]) - per[PRIMARY_REFERENCE]["qwk"])
    pm = float(np.mean([per[s]["mae"] for s in PRIMARY_SEEDS]) - per[PRIMARY_REFERENCE]["mae"])
    res["checks"]["primary_point_estimates"] = {"independent_qwk_difference": pq, "saved_qwk_difference": boot["primary"]["qwk_difference"]["point"], "independent_mae_difference": pm,
                                                 "saved_mae_difference": boot["primary"]["mae_difference"]["point"],
                                                 "passed": bool(abs(pq - boot["primary"]["qwk_difference"]["point"]) <= 1e-9 and abs(pm - boot["primary"]["mae_difference"]["point"]) <= 1e-9)}
    # bootstrap: index hash and explicit recomputation of fixed resamples
    d = boot["design"]
    gid, G = group_index(ctx.meta["duplicate_group_key"])
    ih = index_hash(G, d["n_resamples"], d["seed"])
    arr = np.load(ctx.out / "bootstrap_primary_resamples.npz")
    k = TOL["bootstrap_reference_check_resamples"]
    pick = np.random.RandomState(20261022).choice(d["n_resamples"], size=k, replace=False)
    rows = np.concatenate([dr for _, dr, _ in iter_group_counts(G, d["n_resamples"], d["seed"])])
    mx = 0.0
    for b in pick:
        idx = explicit_resample(gid, rows[b])
        qq = {s: cohen_kappa_score(lab[idx], np.floor(np.clip(pd.read_csv(ctx.pred_dir / f"{s}_{ctx.pred_suffix}_predictions.csv")["prediction_raw"].to_numpy()[idx], 1, 6) + 0.5).astype(int), weights="quadratic", labels=[1, 2, 3, 4, 5, 6])
              for s in PRIMARY_SEEDS + [PRIMARY_REFERENCE]}
        ref = np.mean([qq[s] for s in PRIMARY_SEEDS]) - qq[PRIMARY_REFERENCE]
        mx = max(mx, abs(ref - arr["qwk_difference"][b]))
    res["checks"]["bootstrap"] = {"index_sha256_recomputed_equals_saved": bool(ih == d["index_sha256"]), "explicit_resamples_checked": int(k), "max_abs_difference_qwk_difference": float(mx),
                                  "tolerance": TOL["bootstrap_reference_check_abs"], "passed": bool(ih == d["index_sha256"] and mx <= TOL["bootstrap_reference_check_abs"]),
                                  "same_resamples_for_all_systems": "one draw of resample indices is shared (single generator pass; tested)"}
    res["checks"]["essay_counts"] = {"essays": len(ids), "unique_ids": len(set(ids)), "systems_with_exactly_these_essays": len(ALL_SYSTEMS), "passed": bool(len(ids) == len(set(ids)))}
    if ctx.mode == "test":
        fr = json.loads((FE / "prediction_freeze.json").read_text())
        lj = json.loads((ctx.out / "labels_loaded.json").read_text())
        res["checks"]["freeze_before_labels"] = {"freeze_utc": fr["created_utc"], "labels_loaded_utc": lj["labels_loaded_utc"], "passed": bool(fr["created_utc"] <= lj["labels_loaded_utc"]),
                                                  "columns_loaded": lj["columns_loaded"]}
        res["checks"]["prediction_hashes_equal_freeze"] = {"passed": all(sha256_of_file(FE / "predictions" / n) == h for n, h in fr["prediction_sha256"].items())}
        res["checks"]["frozen_inventory_still_matches"] = {**verify_frozen_inventory(), "passed": True}
    res["all_passed"] = bool(all(c.get("passed", True) for c in res["checks"].values()))
    (ctx.out / "verification.json").write_text(json.dumps(to_python(res), indent=2))
    if not res["all_passed"]:
        raise FinalEvalError("independent verification failed: " + ", ".join(k for k, c in res["checks"].items() if not c.get("passed", True)))
    return res
