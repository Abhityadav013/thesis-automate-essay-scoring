"""Evaluation functions for EVAL-001 (see docs/evaluation_protocol.md).

Research purpose: every compared system must be scored by identical, documented
code, so differences between systems reflect the systems and not the scoring.

Conventions fixed by the protocol
  * ordered categories [1, 2, 3, 4, 5, 6];
  * primary metric: pooled quadratic weighted kappa (QWK) on integer predictions;
  * secondary / additional: MAE and RMSE on predictions clipped to [1, 6];
  * integer conversion: clip, then nearest integer with exact halves rounded UP
    (implemented exactly, not via a library default);
  * invalid predictions stop the evaluation; nothing is dropped or imputed;
  * undefined QWK is reported as undefined with a reason, never as 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = (1, 2, 3, 4, 5, 6)
SCORE_MIN, SCORE_MAX = CATEGORIES[0], CATEGORIES[-1]
SMALL_GROUP = 30                     # groups below this size are flagged "descriptive only"
LENGTH_GROUP_LABELS = ("Q1 (shortest)", "Q2", "Q3", "Q4 (longest)")


class EvaluationError(ValueError):
    """Inputs are invalid; the evaluation must not continue (nothing is dropped silently)."""


# ------------------------------------------------------------- validation --
def as_true_scores(values) -> np.ndarray:
    """True scores as an int array; every value must be an integer in the category set.

    Failure: EvaluationError for missing, non-numeric, non-integer or out-of-category values.
    """
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"true scores are not numeric: {exc}") from exc
    if arr.size and (not np.isfinite(arr).all() or (arr != np.round(arr)).any()):
        raise EvaluationError("true scores must be finite integers")
    out = arr.astype(int)
    if out.size and (~np.isin(out, CATEGORIES)).any():
        raise EvaluationError(f"true scores must lie in {list(CATEGORIES)}")
    return out


def check_prediction_values(raw) -> np.ndarray:
    """Raw predictions as a float array; missing, non-numeric or non-finite values are rejected.

    Purpose: a failed prediction (NaN, inf, None, text) must surface as an error, because
    dropping it would make a system look better on an easier subset of essays.
    """
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"predictions are not numeric: {exc}") from exc
    if arr.ndim != 1:
        raise EvaluationError("predictions must be one-dimensional")
    if not np.isfinite(arr).all():
        bad = int((~np.isfinite(arr)).sum())
        raise EvaluationError(f"{bad} missing or non-finite prediction(s); evaluation stopped")
    return arr


def validate_prediction_frame(frame: pd.DataFrame, expected_ids) -> pd.DataFrame:
    """Check a prediction table against the required essay list and return it in that order.

    Requires columns ``essay_id_comp`` and ``prediction_raw``; ids must be unique and equal
    (as a set) to ``expected_ids``. Failure: EvaluationError naming the first problem.
    """
    for c in ("essay_id_comp", "prediction_raw"):
        if c not in frame.columns:
            raise EvaluationError(f"prediction table lacks column {c!r}")
    ids = frame["essay_id_comp"].astype(str)
    if ids.duplicated().any():
        raise EvaluationError(f"{int(ids.duplicated().sum())} duplicated essay id(s) in predictions")
    expected = list(map(str, expected_ids))
    missing, extra = set(expected) - set(ids), set(ids) - set(expected)
    if missing or extra:
        raise EvaluationError(f"predictions do not cover the evaluation essays exactly: {len(missing)} missing, {len(extra)} unexpected")
    check_prediction_values(frame["prediction_raw"].to_numpy())
    return frame.assign(essay_id_comp=ids).set_index("essay_id_comp").loc[expected].reset_index()


# ------------------------------------------------------------- conversion --
def clip_scores(raw) -> np.ndarray:
    return np.clip(check_prediction_values(raw), SCORE_MIN, SCORE_MAX)


def round_half_up(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    fl = np.floor(a)
    return (fl + ((a - fl) >= 0.5)).astype(int)


def to_integer_predictions(raw) -> np.ndarray:
    return round_half_up(clip_scores(raw))


# ---------------------------------------------------------------- metrics --
def confusion_matrix(y_true, y_pred, categories=CATEGORIES) -> np.ndarray:
    """K x K counts; rows = true category, columns = predicted category (all categories shown)."""
    cats = list(categories)
    t, p = as_true_scores(y_true), np.asarray(y_pred)
    if p.size and (p != np.round(p)).any():
        raise EvaluationError("integer predictions must be integers")
    p = p.astype(int)
    if len(t) != len(p):
        raise EvaluationError("true and predicted arrays differ in length")
    if p.size and (~np.isin(p, cats)).any():
        raise EvaluationError(f"integer predictions must lie in {cats}")
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)), dtype=np.int64)
    for a, b in zip(t, p):
        m[idx[a], idx[b]] += 1
    return m


def qwk(y_true, y_pred, categories=CATEGORIES) -> dict:
    """Quadratic weighted kappa on integer predictions over the explicit ordered categories.

    ``QWK = 1 - sum(w*O) / sum(w*E)`` with w_ij = (i-j)^2/(K-1)^2, O the confusion matrix and E the
    outer product of the marginals divided by N. Returns ``{"qwk", "defined", "reason", "n"}``;
    when the denominator is zero (one shared single category) or there are no essays, ``qwk`` is
    None and ``reason`` explains why. A constant prediction against varied truth is defined (= 0).
    """
    cats = list(categories)
    O = confusion_matrix(y_true, y_pred, cats).astype(float)
    n = int(O.sum())
    if n == 0:
        return {"qwk": None, "defined": False, "reason": "no essays", "n": 0}
    K = len(cats)
    i = np.arange(K)
    w = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / n
    denom = float((w * E).sum())
    if denom == 0.0:
        return {"qwk": None, "defined": False, "n": n,
                "reason": "true scores and integer predictions all fall in one and the same single category (zero expected disagreement)"}
    return {"qwk": float(1.0 - (w * O).sum() / denom), "defined": True, "reason": None, "n": n}


def mae(y_true, clipped) -> float:
    """Mean absolute error between true scores and clipped continuous predictions."""
    t, c = as_true_scores(y_true), np.asarray(clipped, dtype=float)
    if len(t) != len(c) or len(t) == 0:
        raise EvaluationError("MAE needs equal, non-empty arrays")
    return float(np.mean(np.abs(t - c)))


def rmse(y_true, clipped) -> float:
    """Root mean squared error between true scores and clipped continuous predictions."""
    t, c = as_true_scores(y_true), np.asarray(clipped, dtype=float)
    if len(t) != len(c) or len(t) == 0:
        raise EvaluationError("RMSE needs equal, non-empty arrays")
    return float(np.sqrt(np.mean((t - c) ** 2)))


# ---------------------------------------------------------- length groups --
def length_group_boundaries(train_word_counts) -> dict:
    """Quartile boundaries (25th/50th/75th percentile) from TRAINING word counts only.

    numpy linear interpolation. Saved by the caller and applied unchanged to other partitions.
    """
    w = np.asarray(train_word_counts, dtype=float)
    if w.size == 0 or not np.isfinite(w).all():
        raise EvaluationError("training word counts must be non-empty and finite")
    q = [float(np.percentile(w, p)) for p in (25, 50, 75)]
    return {"percentiles": [25, 50, 75], "boundaries": q, "labels": list(LENGTH_GROUP_LABELS),
            "rule": "<= p25 -> Q1; <= p50 -> Q2; <= p75 -> Q3; else Q4 (values equal to a boundary go to the lower group)",
            "source": "training essays only", "n_training_essays": int(w.size)}


def assign_length_groups(word_counts, bounds: dict) -> np.ndarray:
    """Label each essay with its length group using fixed (training-derived) boundaries."""
    b = bounds["boundaries"]
    w = np.asarray(word_counts, dtype=float)
    idx = np.searchsorted(np.asarray(b), w, side="left")      # equal to a boundary -> lower group
    return np.asarray(bounds["labels"])[idx]


# ------------------------------------------------------------- evaluation --
def evaluate_predictions(frame: pd.DataFrame, bounds: dict) -> dict:
    """Full EVAL-001 metric set for one system on one evaluation set.

    ``frame`` columns: ``true_score``, ``prediction_raw``, ``prompt_name``, ``computed_word_count``.
    Returns pooled QWK/MAE/RMSE, confusion matrix, per-prompt QWK (with n and a descriptive-only
    flag below 30 essays), MAE by true score, MAE by length group, and prediction diagnostics.
    Subgroup results are descriptive: they are never used to rank systems.
    """
    true = as_true_scores(frame["true_score"])
    raw = check_prediction_values(frame["prediction_raw"].to_numpy())
    clipped = clip_scores(raw)
    integer = to_integer_predictions(raw)
    out = {
        "n_essays": int(len(true)),
        "pooled": {"qwk": qwk(true, integer), "mae_clipped": mae(true, clipped), "rmse_clipped": rmse(true, clipped)},
        "confusion_matrix": {"categories": list(CATEGORIES), "rows": "true score", "columns": "integer prediction",
                             "counts": confusion_matrix(true, integer).tolist()},
        "prediction_diagnostics": {
            "raw_mean": float(raw.mean()), "raw_min": float(raw.min()), "raw_max": float(raw.max()),
            "raw_outside_1_6": int(((raw < SCORE_MIN) | (raw > SCORE_MAX)).sum()),
            "integer_prediction_counts": {int(c): int((integer == c).sum()) for c in CATEGORIES},
            "true_score_counts": {int(c): int((true == c).sum()) for c in CATEGORIES}},
    }
    d = pd.DataFrame({"prompt": frame["prompt_name"].to_numpy(), "t": true, "i": integer, "c": clipped,
                      "len_group": assign_length_groups(frame["computed_word_count"].to_numpy(), bounds)})
    per_prompt = []
    for p, g in sorted(d.groupby("prompt"), key=lambda kv: kv[0]):
        q = qwk(g["t"].to_numpy(), g["i"].to_numpy())
        per_prompt.append({"prompt_name": p, "n": int(len(g)), "qwk": q["qwk"], "qwk_defined": q["defined"],
                           "qwk_reason": q["reason"], "mae_clipped": mae(g["t"], g["c"]),
                           "descriptive_only": len(g) < SMALL_GROUP})
    out["per_prompt"] = per_prompt
    out["mae_by_true_score"] = [{"true_score": int(s), "n": int(len(g)), "mae_clipped": mae(g["t"], g["c"]),
                                 "rmse_clipped": rmse(g["t"], g["c"]), "mean_clipped_prediction": float(g["c"].mean()),
                                 "descriptive_only": len(g) < SMALL_GROUP}
                                for s, g in sorted(d.groupby("t"), key=lambda kv: kv[0])]
    out["mae_by_length_group"] = [{"length_group": lab, "n": int((d["len_group"] == lab).sum()),
                                   "mae_clipped": (mae(d.loc[d.len_group == lab, "t"], d.loc[d.len_group == lab, "c"])
                                                   if (d["len_group"] == lab).any() else None),
                                   "descriptive_only": int((d["len_group"] == lab).sum()) < SMALL_GROUP}
                                  for lab in bounds["labels"]]
    return out
