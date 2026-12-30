"""Two diagnostic controls for EVAL-001, fitted on SPLIT-001 training essays only.

Research purpose: before any text model exists, know what scores are reachable with no
text understanding at all. A constant (the training mean) and a straight line through
essay length give constant-prediction references that any text model should be compared against.
These are diagnostics, not model choices. No text, prompt, source or demographic input
is used, no hyperparameter is searched, and the official test set is never read.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit import sha256_of_file, to_python
from evaluation import (EvaluationError, evaluate_predictions, length_group_boundaries, to_integer_predictions,
                        clip_scores, validate_prediction_frame)

PROJECT = Path(__file__).resolve().parent.parent
USECOLS = ("essay_id_comp", "duplicate_group_key", "holistic_essay_score", "prompt_name", "computed_word_count")


class ControlError(RuntimeError):
    """The control run cannot proceed honestly (inputs changed, outputs exist...)."""


def load_split_data(development_csv, membership_csv, split_manifest):
    """Training and validation frames for SPLIT-001, after checking every recorded hash.

    Reads only identifiers, score, prompt and the computed word count (no essay text).
    Failure: ControlError if a file differs from its recorded hash or membership disagrees with the prepared pool.
    """
    man = json.loads(Path(split_manifest).read_text(encoding="utf-8"))
    if sha256_of_file(Path(development_csv)) != man["inputs"]["development_essays"]["sha256"]:
        raise ControlError("prepared development file differs from the hash recorded by SPLIT-001")
    if sha256_of_file(Path(membership_csv)) != man["output"]["sha256"]:
        raise ControlError("split membership file differs from the hash recorded by SPLIT-001")
    dev = pd.read_csv(development_csv, usecols=list(USECOLS), dtype=str, na_filter=False, encoding="utf-8")
    mem = pd.read_csv(membership_csv, usecols=["essay_id_comp", "split"], dtype=str, na_filter=False)
    if set(mem["essay_id_comp"]) != set(dev["essay_id_comp"]) or not mem["essay_id_comp"].is_unique:
        raise ControlError("membership and development pool do not cover the same essays exactly once")
    df = dev.merge(mem, on="essay_id_comp", validate="one_to_one")
    df["true_score"] = df["holistic_essay_score"].astype(int)
    df["computed_word_count"] = df["computed_word_count"].astype(int)
    tr, va = df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "validation"].reset_index(drop=True)
    if len(tr) != man["summary"]["train"]["essays"] or len(va) != man["summary"]["validation"]["essays"]:
        raise ControlError("split sizes differ from the SPLIT-001 manifest")
    return tr, va, man


def fit_training_mean(train_scores) -> dict:
    """Mean of the training scores (the only fitted parameter)."""
    s = np.asarray(train_scores, dtype=float)
    if s.size == 0:
        raise ControlError("no training essays")
    return {"mean": float(s.mean()), "n_training_essays": int(s.size)}


def predict_training_mean(params: dict, n: int) -> np.ndarray:
    return np.full(n, params["mean"], dtype=float)


def length_feature(word_counts) -> np.ndarray:
    """The single prespecified input: log1p(computed_word_count)."""
    return np.log1p(np.asarray(word_counts, dtype=float))


def fit_length_ols(train_word_counts, train_scores) -> dict:
    """Ordinary least squares with an intercept on log1p(word count); no regularisation or search.

    Failure: ControlError if the feature has no variance (the line would be undefined).
    """
    x, y = length_feature(train_word_counts), np.asarray(train_scores, dtype=float)
    if x.size < 2 or float(np.ptp(x)) == 0.0:
        raise ControlError("length feature has no variance in the training data; OLS undefined")
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"intercept": float(coef[0]), "slope_per_log1p_word": float(coef[1]),
            "training_r_squared": float(1 - (resid ** 2).sum() / ss_tot) if ss_tot else None,
            "n_training_essays": int(x.size), "solver": "numpy.linalg.lstsq"}


def predict_length_ols(params: dict, word_counts) -> np.ndarray:
    return params["intercept"] + params["slope_per_log1p_word"] * length_feature(word_counts)


def prediction_table(df: pd.DataFrame, raw) -> pd.DataFrame:
    """Separate raw, clipped and integer prediction columns for each essay (never merged)."""
    return pd.DataFrame({"essay_id_comp": df["essay_id_comp"], "duplicate_group_key": df["duplicate_group_key"],
                         "true_score": df["true_score"], "prediction_raw": np.asarray(raw, dtype=float),
                         "prediction_clipped": clip_scores(raw), "prediction_integer": to_integer_predictions(raw)})


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("protocol") != "EVAL-001" or cfg.get("type") not in ("training_mean", "length_only_ols") or cfg.get("hyperparameters"):
        raise ControlError(f"{path}: not a valid EVAL-001 control configuration (no hyperparameters allowed)")
    return cfg


def fit_and_predict(cfg: dict, tr: pd.DataFrame, va: pd.DataFrame):
    """Fit on training only; return (params, validation raw predictions, training raw predictions)."""
    if cfg["type"] == "training_mean":
        p = fit_training_mean(tr["true_score"])
        return p, predict_training_mean(p, len(va)), predict_training_mean(p, len(tr))
    p = fit_length_ols(tr["computed_word_count"], tr["true_score"])
    return p, predict_length_ols(p, va["computed_word_count"]), predict_length_ols(p, tr["computed_word_count"])


class ControlRunner:
    """Runs both controls once and saves predictions, parameters, metrics and a manifest."""

    def __init__(self, development_csv, membership_csv, split_manifest, protocol_md, config_dir, out_dir, command=None):
        self.dev, self.mem, self.split_manifest = Path(development_csv), Path(membership_csv), Path(split_manifest)
        self.protocol, self.config_dir, self.out = Path(protocol_md), Path(config_dir), Path(out_dir)
        self.command = command or " ".join(sys.argv)

    def run(self) -> dict:
        started = datetime.now(timezone.utc)
        if (self.out / "controls_manifest.json").exists():
            raise ControlError(f"{self.out/'controls_manifest.json'} exists; refusing to overwrite EVAL-001 control results")
        if not self.protocol.is_file():
            raise ControlError("evaluation protocol must exist before the controls are run")
        tr, va, sman = load_split_data(self.dev, self.mem, self.split_manifest)
        cfg_paths = [self.config_dir / "training_mean.json", self.config_dir / "length_only_ols.json"]
        cfgs = [load_config(p) for p in cfg_paths]
        bounds = length_group_boundaries(tr["computed_word_count"])       # training essays only
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "predictions").mkdir(exist_ok=True)
        fitted, metrics, outputs = {}, {}, {}
        for cfg in cfgs:
            cid = cfg["control_id"]
            params, raw_va, raw_tr = fit_and_predict(cfg, tr, va)
            table = prediction_table(va, raw_va)
            validate_prediction_frame(table, va["essay_id_comp"])         # rejects anything invalid
            path = self.out / "predictions" / f"{cid}_validation_predictions.csv"
            table.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
            outputs[cid] = {"path": str(path), "sha256": sha256_of_file(path), "rows": int(len(table))}
            fitted[cid] = {"type": cfg["type"], "parameters": params, "fit_on": "SPLIT-001 training essays only"}
            ev_va = evaluate_predictions(va.assign(prediction_raw=raw_va), bounds)
            ev_tr = evaluate_predictions(tr.assign(prediction_raw=raw_tr), bounds)
            metrics[cid] = {"validation": ev_va,
                            "training_fit_descriptive": {"n_essays": ev_tr["n_essays"], "pooled": ev_tr["pooled"]}}
        files = {"length_group_boundaries": self.out / "length_group_boundaries.json",
                 "fitted_parameters": self.out / "fitted_parameters.json",
                 "validation_metrics": self.out / "validation_metrics.json"}
        files["length_group_boundaries"].write_text(json.dumps(bounds, indent=2), encoding="utf-8")
        files["fitted_parameters"].write_text(json.dumps(to_python(fitted), indent=2), encoding="utf-8")
        files["validation_metrics"].write_text(json.dumps(to_python(metrics), indent=2), encoding="utf-8")
        manifest = {
            "protocol": "EVAL-001", "command": self.command, "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                            "platform": platform.platform()},
            "inputs": {"development_essays": {"path": str(self.dev), "sha256": sha256_of_file(self.dev)},
                       "split_membership": {"path": str(self.mem), "sha256": sha256_of_file(self.mem)},
                       "split_manifest": {"path": str(self.split_manifest), "sha256": sha256_of_file(self.split_manifest), "split_id": sman["split_id"]},
                       "evaluation_protocol": {"path": str(self.protocol), "sha256": sha256_of_file(self.protocol)},
                       "configs": {p.name: sha256_of_file(p) for p in cfg_paths},
                       "official_test_set": "not read, not an input"},
            "n_training_essays": int(len(tr)), "n_validation_essays": int(len(va)),
            "outputs": {"predictions": outputs, **{k: {"path": str(p), "sha256": sha256_of_file(p)} for k, p in files.items()}},
            "headline_validation": {cid: {"pooled_qwk": m["validation"]["pooled"]["qwk"],
                                          "mae_clipped": m["validation"]["pooled"]["mae_clipped"],
                                          "rmse_clipped": m["validation"]["pooled"]["rmse_clipped"]} for cid, m in metrics.items()},
        }
        manifest = to_python(manifest)
        (self.out / "controls_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
