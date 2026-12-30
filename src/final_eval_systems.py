"""FINAL-EVAL-001 inference for the classical systems (TEXT-001 Ridge candidates and the two controls) from SAVED artifacts, plus shared helpers.

The same functions produce the reproduction-gate predictions (validation essays) and the test predictions; only the input table differs. No fitting happens here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from controls import predict_length_ols, predict_training_mean
from evaluation import clip_scores, to_integer_predictions

PROJECT = Path(__file__).resolve().parent.parent
RIDGE_IDS = ("TEXT001-RIDGE-a0p1", "TEXT001-RIDGE-a1", "TEXT001-RIDGE-a10", "TEXT001-RIDGE-a100")
CONTROL_IDS = ("CTRL-MEAN", "CTRL-LEN")
ENCODER_IDS = tuple(f"lr{lr}_seed{s}" for lr in ("1e-5", "2e-5") for s in (1, 2, 3))
ALL_SYSTEMS = ENCODER_IDS + RIDGE_IDS + CONTROL_IDS
PRIMARY_SEEDS = ["lr2e-5_seed1", "lr2e-5_seed2", "lr2e-5_seed3"]
PRIMARY_REFERENCE = "TEXT001-RIDGE-a1"


def prediction_frame(ids, groups, raw) -> pd.DataFrame:
    """Blind prediction table: ids and predictions only (no score column exists in it)."""
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite predictions")
    return pd.DataFrame({"essay_id_comp": list(ids), "duplicate_group_key": list(groups), "prediction_raw": raw,
                         "prediction_clipped": clip_scores(raw), "prediction_integer": to_integer_predictions(raw)})


def ridge_raw(texts, system_id: str) -> np.ndarray:
    """Raw Ridge prediction from the saved vocabulary, IDF and coefficients (sublinear tf x idf, l2 norm), no pickle."""
    fit = PROJECT / "results" / "text001" / "fitted"
    terms = json.loads((fit / "vocabulary_terms.json").read_text(encoding="utf-8"))
    idf = np.load(fit / "idf.npy", allow_pickle=False)
    z = np.load(fit / f"{system_id}_model.npz", allow_pickle=False)
    kw = json.loads((PROJECT / "configs" / "text001" / "tfidf_vectorizer.json").read_text())["kwargs"]
    cv = CountVectorizer(vocabulary=terms, lowercase=kw["lowercase"], token_pattern=kw["token_pattern"], ngram_range=tuple(kw["ngram_range"]), dtype=np.float64, strip_accents=kw["strip_accents"])
    X = cv.transform(list(texts)).tocsr().astype(np.float64)
    X.data = 1.0 + np.log(X.data)                                                    # sublinear tf
    X = X.multiply(idf[None, :]).tocsr()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    X = sp.diags(1.0 / norms) @ X
    return np.asarray(X @ z["coef"]).ravel() + float(z["intercept"])


def control_raw(system_id: str, word_counts) -> np.ndarray:
    par = json.loads((PROJECT / "results" / "eval001" / "fitted_parameters.json").read_text())[system_id]["parameters"]
    return predict_training_mean(par, len(word_counts)) if system_id == "CTRL-MEAN" else predict_length_ols(par, word_counts)


def classical_predictions(table: pd.DataFrame) -> dict:
    """table: essay_id_comp, duplicate_group_key, full_text, computed_word_count. Returns {system: prediction frame}."""
    out = {}
    for s in RIDGE_IDS:
        out[s] = prediction_frame(table["essay_id_comp"], table["duplicate_group_key"], ridge_raw(table["full_text"], s))
    for s in CONTROL_IDS:
        out[s] = prediction_frame(table["essay_id_comp"], table["duplicate_group_key"], control_raw(s, table["computed_word_count"].to_numpy()))
    return out


def saved_validation_raw(system_id: str) -> pd.DataFrame:
    """Saved validation predictions of a system (the target of the reproduction gate)."""
    if system_id in ENCODER_IDS:
        m = json.loads((PROJECT / "results" / "encoder001_runs" / system_id / "run_manifest.json").read_text())
        p = PROJECT / "results" / "encoder001_runs" / system_id / "predictions" / f"epoch_{m['best_epoch']['epoch']}_validation_predictions.csv"
    elif system_id in RIDGE_IDS:
        p = PROJECT / "results" / "text001" / "predictions" / f"{system_id}_validation_predictions.csv"
    else:
        p = PROJECT / "results" / "eval001" / "predictions" / f"{system_id}_validation_predictions.csv"
    return pd.read_csv(p)
