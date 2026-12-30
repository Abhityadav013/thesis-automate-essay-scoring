"""TEXT-001: word-level TF-IDF (unigrams + bigrams) + Ridge regression, four fixed configurations.

Research purpose: measure what a transparent, lexical, linear model adds to the two EVAL-001 yardsticks
(the training-mean constant reference and the length-only diagnostic control), and give later encoder-based
systems a conventional comparison point. Specification: docs/text001_specification.md (with Amendment A1).

Rules enforced here
  * vocabulary, IDF and Ridge coefficients are fitted on SPLIT-001 TRAINING essays only; validation is only transformed;
  * the complete essay text is used (no truncation); no length, prompt, source, demographic or discourse feature;
  * exactly four prespecified Ridge configurations (solver lsqr, tol 1e-6, max_iter 10000); no custom solver;
  * the iteration-limit screening rule (n_iter_ < max_iter) is only a screen: iteration count alone does not establish
    LSQR's stopping reason or numerical convergence; iteration counts, warnings and finite-output checks are recorded;
  * candidates are scored with the EVAL-001 functions; selection is validation pooled QWK, then lower MAE, then larger alpha;
  * the official test set is never an input.
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge

from controls import prediction_table
from dataset_audit import sha256_of_file, to_python
from evaluation import evaluate_predictions, validate_prediction_frame

PROJECT = Path(__file__).resolve().parent.parent
TEXT_COLS = ("essay_id_comp", "duplicate_group_key", "holistic_essay_score", "prompt_name", "computed_word_count", "full_text")
CONFIG_FILES = ("ridge_a0p1.json", "ridge_a1.json", "ridge_a10.json", "ridge_a100.json")
VECTORIZER_CONFIG = "tfidf_vectorizer.json"
TOKEN_PATTERN = r"(?u)\b\w+\b"


class TextError(RuntimeError):
    """The TEXT-001 run cannot proceed honestly (input changed, invalid output, nothing eligible...)."""


# --------------------------------------------------------------------- data --
def load_text_split(development_csv, membership_csv, split_manifest):
    """Training and validation frames INCLUDING the essay text, after checking SPLIT-001 hashes.

    Failure: TextError if the prepared pool or membership differs from the hashes recorded by SPLIT-001,
    or if the membership does not cover the pool exactly once. No test data is read.
    """
    man = json.loads(Path(split_manifest).read_text(encoding="utf-8"))
    if sha256_of_file(Path(development_csv)) != man["inputs"]["development_essays"]["sha256"]:
        raise TextError("prepared development file differs from the hash recorded by SPLIT-001")
    if sha256_of_file(Path(membership_csv)) != man["output"]["sha256"]:
        raise TextError("split membership file differs from the hash recorded by SPLIT-001")
    dev = pd.read_csv(development_csv, usecols=list(TEXT_COLS), dtype=str, na_filter=False, encoding="utf-8")
    mem = pd.read_csv(membership_csv, usecols=["essay_id_comp", "split"], dtype=str, na_filter=False)
    if set(mem["essay_id_comp"]) != set(dev["essay_id_comp"]) or not mem["essay_id_comp"].is_unique:
        raise TextError("membership and development pool do not cover the same essays exactly once")
    df = dev.merge(mem, on="essay_id_comp", validate="one_to_one")
    df["true_score"] = df["holistic_essay_score"].astype(int)
    df["computed_word_count"] = df["computed_word_count"].astype(int)
    tr, va = df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "validation"].reset_index(drop=True)
    if len(tr) != man["summary"]["train"]["essays"] or len(va) != man["summary"]["validation"]["essays"]:
        raise TextError("split sizes differ from the SPLIT-001 manifest")
    return tr, va, man


# ---------------------------------------------------------------- vectorizer --
def build_vectorizer(cfg_vec: dict, **overrides) -> TfidfVectorizer:
    """TfidfVectorizer from the configuration file (overrides are for synthetic tests only)."""
    kw = dict(cfg_vec["kwargs"])
    kw["ngram_range"] = tuple(kw["ngram_range"])
    kw["dtype"] = getattr(np, kw["dtype"])
    kw.update(overrides)
    return TfidfVectorizer(**kw)


def build_ridge(cfg: dict):
    kw = dict(cfg["ridge_kwargs"])
    return Ridge(**kw)


def fit_candidate(cfg: dict, X_train, y_train, X_val) -> dict:
    """Fit one Ridge configuration on training features and predict validation and training essays.

    Records the iteration count, every warning emitted during the fit, finite-output checks and runtime.
    ``screening_passed`` is the iteration-limit screening rule only (n_iter_[0] < max_iter); it does NOT establish
    LSQR's stopping reason or numerical convergence. Non-finite outputs raise TextError (stop rule).
    """
    model = build_ridge(cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
    n_iter = None if model.n_iter_ is None else int(np.ravel(model.n_iter_)[0])
    max_iter = cfg["ridge_kwargs"]["max_iter"]
    t0 = time.perf_counter()
    raw_val, raw_tr = model.predict(X_val), model.predict(X_train)
    pred_s = time.perf_counter() - t0
    finite = {"coefficients": bool(np.isfinite(model.coef_).all()), "intercept": bool(np.isfinite(model.intercept_)),
              "validation_predictions": bool(np.isfinite(raw_val).all()), "training_predictions": bool(np.isfinite(raw_tr).all())}
    if not all(finite.values()):
        raise TextError(f"{cfg['config_id']}: non-finite output {finite}; stopped (specification stop rule)")
    info = {"config_id": cfg["config_id"], "alpha": cfg["ridge_kwargs"]["alpha"], "solver_used": model.solver_,
            "n_iter": n_iter, "max_iter": max_iter, "tol": cfg["ridge_kwargs"]["tol"],
            "screening_passed": bool(n_iter is not None and n_iter < max_iter),
            "screening_note": "iteration-limit screening only; does not establish LSQR's stopping reason or numerical convergence",
            "warnings": [f"{w.category.__name__}: {w.message}" for w in caught], "finite_outputs": finite,
            "runtime_seconds": {"ridge_fit": fit_s, "predict": pred_s}}
    return model, info, raw_val, raw_tr


def rank_candidates(results: list[dict]) -> dict:
    """EVAL-001 selection among eligible candidates.

    Eligible = passes the iteration-limit screening rule and has finite outputs. Highest validation pooled QWK
    (undefined counts as -inf); exact ties -> lower validation MAE; then the simpler configuration (larger alpha).
    Raises TextError if nothing is eligible (the experiment stops for review).
    """
    def key(r):
        q = r["validation_qwk"]
        return (-(q if q is not None else float("-inf")), r["validation_mae"], -r["alpha"])
    eligible = [r for r in results if r["screening_passed"] and r.get("finite", True)]
    if not eligible:
        raise TextError("no candidate passes the iteration-limit screening rule; stopped for review")
    ranked = sorted(eligible, key=key)
    tie = len(ranked) > 1 and ranked[0]["validation_qwk"] == ranked[1]["validation_qwk"]
    tie2 = tie and ranked[0]["validation_mae"] == ranked[1]["validation_mae"]
    return {"selected": ranked[0]["config_id"], "ranking": [r["config_id"] for r in ranked],
            "ineligible": [r["config_id"] for r in results if r not in eligible],
            "qwk_tie_with_runner_up": bool(tie), "mae_tie_too_so_larger_alpha_used": bool(tie2),
            "rule": "validation pooled QWK; ties by lower validation MAE; then larger alpha (simpler)",
            "caveat": "The selected validation result is the best of four candidates chosen on the same validation essays; it is not an unbiased final performance estimate."}


# ------------------------------------------------------------ feature counts --
def describe_counts(a) -> dict:
    a = np.asarray(a, dtype=float)
    return {"min": float(a.min()), "median": float(np.median(a)), "mean": float(a.mean()), "max": float(a.max())}


def feature_diagnostics(vec, X_train, X_val, val_texts, train_texts, do_uncapped=True) -> dict:
    """Feature counts and coverage (descriptive; not used for selection)."""
    terms = vec.get_feature_names_out()
    n_bi = int(sum(" " in t for t in terms))
    nnz_tr, nnz_va = np.diff(X_train.indptr), np.diff(X_val.indptr)
    vocab_uni = {t for t in terms if " " not in t}
    tot = cov = 0
    for t in val_texts:
        toks = re.findall(TOKEN_PATTERN, t.lower())
        tot += len(toks)
        cov += sum(1 for k in toks if k in vocab_uni)
    out = {"vocabulary_size": int(len(terms)), "unigrams_in_vocabulary": int(len(terms) - n_bi), "bigrams_in_vocabulary": n_bi,
           "bigram_share_of_vocabulary": n_bi / len(terms),
           "nonzeros_per_essay_train": describe_counts(nnz_tr), "nonzeros_per_essay_validation": describe_counts(nnz_va),
           "essays_with_no_in_vocabulary_term": {"train": int((nnz_tr == 0).sum()), "validation": int((nnz_va == 0).sum())},
           "validation_unigram_token_coverage": {"tokens": int(tot), "covered_by_unigram_vocabulary": int(cov), "share": cov / tot if tot else None}}
    if do_uncapped:
        try:
            t0 = time.perf_counter()
            cv = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, max_features=None, dtype=np.int32)
            cv.fit(train_texts)
            v = cv.get_feature_names_out()
            out["uncapped_count_fit"] = {"terms_with_document_frequency_at_least_2": int(len(v)),
                                         "of_which_bigrams": int(sum(" " in t for t in v)),
                                         "cap_applied": bool(len(v) > len(terms)), "runtime_seconds": time.perf_counter() - t0}
        except MemoryError:
            out["uncapped_count_fit"] = {"skipped": "MemoryError; recorded as not available"}
    return out


# ------------------------------------------------------------------- pipeline --
def fit_pipeline(tr: pd.DataFrame, va: pd.DataFrame, cfg_vec: dict, cfgs: list[dict]) -> dict:
    """Fit the vectorizer on TRAINING text, then every Ridge configuration; return models and raw predictions.

    Used by the run and by the repeatability check (same production code; the reconstruction check is the
    separate implementation). Validation text is only transformed.
    """
    t0 = time.perf_counter()
    vec = build_vectorizer(cfg_vec)
    X_tr = vec.fit_transform(tr["full_text"])
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    X_va = vec.transform(va["full_text"])
    t_tr = time.perf_counter() - t0
    y = tr["true_score"].to_numpy(dtype=float)
    fits = {}
    for cfg in cfgs:
        model, info, raw_va, raw_tr = fit_candidate(cfg, X_tr, y, X_va)
        fits[cfg["config_id"]] = {"cfg": cfg, "model": model, "info": info, "raw_val": raw_va, "raw_train": raw_tr}
    return {"vectorizer": vec, "X_train": X_tr, "X_val": X_va, "fits": fits,
            "runtime_seconds": {"vectorizer_fit_transform_train": t_fit, "transform_validation": t_tr}}


class TextRunner:
    """Runs TEXT-001 once (no overwrite) and saves every candidate's results."""

    def __init__(self, development_csv, membership_csv, split_manifest, spec_md, config_dir, prerun_json,
                 boundaries_json, controls_dir, out_dir, command=None):
        self.dev, self.mem, self.split_manifest = Path(development_csv), Path(membership_csv), Path(split_manifest)
        self.spec, self.config_dir, self.prerun = Path(spec_md), Path(config_dir), Path(prerun_json)
        self.boundaries, self.controls_dir, self.out = Path(boundaries_json), Path(controls_dir), Path(out_dir)
        self.command = command or " ".join(sys.argv)

    def check_prerun_hashes(self) -> dict:
        """The corrected specification and configurations must match the hashes recorded BEFORE fitting."""
        rec = json.loads(self.prerun.read_text(encoding="utf-8"))
        if rec.get("text_models_fitted_before_this_record") or rec.get("official_test_set_accessed"):
            raise TextError("pre-run record does not state a clean pre-fitting status")
        if sha256_of_file(self.spec) != rec["specification"]["sha256"]:
            raise TextError("specification differs from the hash recorded before fitting")
        for p, h in rec["configs"].items():
            if sha256_of_file(self.config_dir / Path(p).name) != h:
                raise TextError(f"configuration {p} differs from the hash recorded before fitting")
        return rec

    def run(self) -> dict:
        started = datetime.now(timezone.utc)
        t_start = time.perf_counter()
        if (self.out / "run_manifest.json").exists():
            raise TextError(f"{self.out/'run_manifest.json'} exists; refusing to overwrite TEXT-001 results")
        rec = self.check_prerun_hashes()
        tr, va, sman = load_text_split(self.dev, self.mem, self.split_manifest)
        bounds = json.loads(self.boundaries.read_text(encoding="utf-8"))
        cfg_vec = json.loads((self.config_dir / VECTORIZER_CONFIG).read_text(encoding="utf-8"))
        cfgs = [json.loads((self.config_dir / f).read_text(encoding="utf-8")) for f in CONFIG_FILES]
        if len(cfgs) != 4 or any(c["ridge_kwargs"]["solver"] != "lsqr" or c["ridge_kwargs"]["tol"] != 1e-06 or c["ridge_kwargs"]["max_iter"] != 10000 for c in cfgs):
            raise TextError("configurations differ from the specification (four lsqr, tol 1e-6, max_iter 10000)")
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "predictions").mkdir(exist_ok=True)
        (self.out / "fitted").mkdir(exist_ok=True)

        pipe = fit_pipeline(tr, va, cfg_vec, cfgs)
        vec, X_tr, X_va, fits = pipe["vectorizer"], pipe["X_train"], pipe["X_val"], pipe["fits"]
        terms = vec.get_feature_names_out()
        (self.out / "fitted" / "vocabulary_terms.json").write_text(json.dumps(list(map(str, terms)), ensure_ascii=False), encoding="utf-8")
        np.save(self.out / "fitted" / "idf.npy", vec.idf_.astype(np.float64), allow_pickle=False)

        metrics, summary, outputs = {}, [], {}
        for cid, f in fits.items():
            table = prediction_table(va, f["raw_val"])
            validate_prediction_frame(table, va["essay_id_comp"])
            pp = self.out / "predictions" / f"{cid}_validation_predictions.csv"
            table.to_csv(pp, index=False, lineterminator="\n", encoding="utf-8")
            np.savez(self.out / "fitted" / f"{cid}_model.npz", coef=f["model"].coef_.astype(np.float64),
                     intercept=np.float64(f["model"].intercept_), alpha=np.float64(f["cfg"]["ridge_kwargs"]["alpha"]))
            ev_va = evaluate_predictions(va.assign(prediction_raw=f["raw_val"]), bounds)
            ev_tr = evaluate_predictions(tr.assign(prediction_raw=f["raw_train"]), bounds)
            metrics[cid] = {"validation": ev_va, "training_fit_descriptive": {"n_essays": ev_tr["n_essays"], "pooled": ev_tr["pooled"]}, "fit": f["info"]}
            summary.append({"config_id": cid, "alpha": f["info"]["alpha"], "screening_passed": f["info"]["screening_passed"],
                            "finite": all(f["info"]["finite_outputs"].values()), "validation_qwk": ev_va["pooled"]["qwk"]["qwk"],
                            "validation_mae": ev_va["pooled"]["mae_clipped"], "validation_rmse": ev_va["pooled"]["rmse_clipped"]})
            outputs[cid] = {"path": str(pp), "sha256": sha256_of_file(pp), "rows": int(len(table))}
        selection = rank_candidates(summary)
        sel_id = selection["selected"]

        diag = feature_diagnostics(vec, X_tr, X_va, va["full_text"], tr["full_text"])
        words = va["computed_word_count"].to_numpy(dtype=float)
        from scipy.stats import pearsonr, spearmanr
        corr = {"true_score_vs_word_count": {"pearson": float(pearsonr(va["true_score"], words)[0]), "spearman": float(spearmanr(va["true_score"], words)[0])}}
        for cid, f in fits.items():
            corr[cid] = {"pearson": float(pearsonr(f["raw_val"], words)[0]), "spearman": float(spearmanr(f["raw_val"], words)[0])}
        cl = self.controls_dir / "predictions" / "CTRL-LEN_validation_predictions.csv"
        if cl.is_file():
            c = pd.read_csv(cl).set_index("essay_id_comp").loc[va["essay_id_comp"]]
            corr["CTRL-LEN"] = {"pearson": float(pearsonr(c["prediction_raw"], words)[0]), "spearman": float(spearmanr(c["prediction_raw"], words)[0])}
        diag["correlation_of_validation_predictions_with_computed_word_count"] = corr

        coef = fits[sel_id]["model"].coef_
        order = np.argsort(coef)
        diag["top_terms_selected_candidate"] = {
            "config_id": sel_id, "flag": "DERIVED FROM STUDENT TEXT: exploratory; review for personal information before any use outside this project",
            "highest_weight": [[str(terms[i]), float(coef[i])] for i in order[::-1][:20]],
            "lowest_weight": [[str(terms[i]), float(coef[i])] for i in order[:20]]}

        files = {"selection": self.out / "selection.json", "validation_metrics": self.out / "validation_metrics.json",
                 "feature_diagnostics": self.out / "feature_diagnostics.json"}
        files["selection"].write_text(json.dumps(to_python({"selection": selection, "candidates": summary}), indent=2), encoding="utf-8")
        files["validation_metrics"].write_text(json.dumps(to_python(metrics), indent=2), encoding="utf-8")
        files["feature_diagnostics"].write_text(json.dumps(to_python(diag), indent=2, ensure_ascii=False), encoding="utf-8")
        fitted_files = {p.name: sha256_of_file(p) for p in sorted((self.out / "fitted").iterdir())}
        manifest = {
            "protocol": "TEXT-001", "evaluation_protocol": "EVAL-001", "command": self.command,
            "started_utc": started.isoformat(timespec="seconds"), "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total_runtime_seconds": time.perf_counter() - t_start,
            "runtime_seconds": {**pipe["runtime_seconds"], **{c: f["info"]["runtime_seconds"] for c, f in fits.items()}},
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                            "scikit_learn": sklearn.__version__, "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()},
            "inputs": {"development_essays": {"path": str(self.dev), "sha256": sha256_of_file(self.dev)},
                       "split_membership": {"path": str(self.mem), "sha256": sha256_of_file(self.mem)},
                       "split_manifest": {"path": str(self.split_manifest), "sha256": sha256_of_file(self.split_manifest)},
                       "specification": {"path": str(self.spec), "sha256": sha256_of_file(self.spec)},
                       "prerun_hash_record": {"path": str(self.prerun), "sha256": sha256_of_file(self.prerun), "recorded_utc": rec["recorded_utc"]},
                       "configs": {f: sha256_of_file(self.config_dir / f) for f in (VECTORIZER_CONFIG, *CONFIG_FILES)},
                       "length_group_boundaries": {"path": str(self.boundaries), "sha256": sha256_of_file(self.boundaries)},
                       "official_test_set": "not read, not an input"},
            "n_training_essays": int(len(tr)), "n_validation_essays": int(len(va)),
            "outputs": {"predictions": outputs, "fitted_arrays": fitted_files,
                        **{k: {"path": str(p), "sha256": sha256_of_file(p)} for k, p in files.items()}},
            "selected": sel_id, "headline_validation": {s["config_id"]: s for s in summary},
        }
        (self.out / "run_manifest.json").write_text(json.dumps(to_python(manifest), indent=2), encoding="utf-8")
        return to_python(manifest)
