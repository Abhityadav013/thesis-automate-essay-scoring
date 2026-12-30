"""FINAL-EVAL-001 uncertainty functions: paired cluster bootstrap for differences in QWK and MAE (PROPOSED; exercised on synthetic data only).

Design (see docs/final_eval001_specification.md):
  * resampling unit = duplicate group (essays sharing a normalised text always move together); for the test set all groups are expected to be singletons;
  * B resamples drawn once from numpy ``Generator(PCG64(seed))``; the SAME resampled groups are used for every system and every seed (paired);
  * a resample is represented by a weight per essay = number of times its group was drawn; weighted statistics equal the statistics of the explicitly
    materialised resample (checked in tests); QWK is recomputed from the resample's weighted confusion matrix, never averaged from other quantities;
  * the primary statistic is mean over seeds of per-seed QWK minus the Ridge QWK, each QWK recomputed in the resample. Predictions are NEVER averaged
    into an ensemble;
  * a resample in which any QWK involved is undefined is excluded for all statistics and counted; too many exclusions stop the analysis;
  * intervals are two-sided percentile intervals (``numpy.percentile``, linear interpolation) and are conditional on the fitted models and the test set.
Nothing here reads data files; callers pass arrays.
"""

from __future__ import annotations

import hashlib

import numpy as np

K = 6                                                                  # score categories 1..6 (EVAL-001)
_I = np.arange(K)
W_QUAD = (_I[:, None] - _I[None, :]) ** 2 / (K - 1) ** 2


class UncertaintyError(RuntimeError):
    """The inputs cannot support the resampling analysis (shape/category problems, too many undefined resamples)."""


def group_index(group_keys) -> tuple[np.ndarray, int]:
    """Map group keys to 0..G-1 (first-appearance order). Essays with the same key share a group."""
    keys = [str(k) for k in group_keys]
    if not keys:
        raise UncertaintyError("no essays")
    uniq = {}
    gid = np.empty(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        gid[i] = uniq.setdefault(k, len(uniq))
    return gid, len(uniq)


def iter_group_counts(n_groups: int, n_resamples: int, seed: int, chunk: int = 250):
    """Yield (start, counts) with counts[b, g] = times group g is drawn in resample b (groups drawn uniformly with replacement, G draws per resample).

    One generator, rows drawn in order: the stream (and so the result) does not depend on ``chunk``.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        draws = rng.integers(0, n_groups, size=(m, n_groups))
        counts = np.stack([np.bincount(row, minlength=n_groups) for row in draws]).astype(np.int32)
        yield start, draws, counts


def index_hash(n_groups: int, n_resamples: int, seed: int, chunk: int = 250) -> str:
    """SHA-256 of all drawn group indices (int64, in draw order): proves which resamples were used."""
    h = hashlib.sha256()
    for _, draws, _ in iter_group_counts(n_groups, n_resamples, seed, chunk):
        h.update(np.ascontiguousarray(draws, dtype=np.int64).tobytes())
    return h.hexdigest()


def explicit_resample(gid: np.ndarray, draws_row: np.ndarray) -> np.ndarray:
    """Materialised essay indices of one resample (reference implementation for tests): members of each drawn group, in draw order."""
    members = {}
    for i, g in enumerate(gid):
        members.setdefault(int(g), []).append(i)
    return np.array([i for g in draws_row for i in members[int(g)]], dtype=np.int64)


def _check_scores(a, name):
    a = np.asarray(a)
    if a.ndim != 1 or len(a) == 0:
        raise UncertaintyError(f"{name} must be a non-empty 1-D array")
    return a


def cells_onehot(true, pred_int) -> np.ndarray:
    """N x 36 indicator of (true category, predicted category) for integer scores 1..6."""
    t, p = _check_scores(true, "true").astype(int), _check_scores(pred_int, "prediction").astype(int)
    if len(t) != len(p):
        raise UncertaintyError("true and predicted arrays differ in length")
    if t.min() < 1 or t.max() > K or p.min() < 1 or p.max() > K:
        raise UncertaintyError("scores must be integers in 1..6")
    oh = np.zeros((len(t), K * K))
    oh[np.arange(len(t)), (t - 1) * K + (p - 1)] = 1.0
    return oh


def qwk_from_cells(cells: np.ndarray):
    """QWK for each row of a (b, 36) weighted confusion table; returns (qwk, defined). Same definition as src/evaluation.qwk (undefined when the
    expected disagreement is zero or the weighted n is zero)."""
    O = cells.reshape(-1, K, K).astype(float)
    n = O.sum(axis=(1, 2))
    rows, cols = O.sum(axis=2), O.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        E = rows[:, :, None] * cols[:, None, :] / n[:, None, None]
        denom = (W_QUAD * E).sum(axis=(1, 2))
        q = 1.0 - (W_QUAD * O).sum(axis=(1, 2)) / denom
    defined = (n > 0) & (denom > 0) & np.isfinite(q)
    return np.where(defined, q, np.nan), defined


def weighted_mae(weights: np.ndarray, abs_err: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ abs_err) / weights.sum(axis=1)


def percentile_interval(x, level: float = 0.95) -> tuple[float, float]:
    """Two-sided percentile interval: the (1-level)/2 and (1+level)/2 percentiles (numpy default linear interpolation)."""
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(np.asarray(x, dtype=float), [a, 100 - a])
    return float(lo), float(hi)


def seed_variation(values) -> dict:
    """Descriptive variation across training seeds (n small: NOT an interval and NOT sampling uncertainty)."""
    v = np.asarray(values, dtype=float)
    return {"values": v.tolist(), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min()),
            "sample_sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n_seeds": int(len(v)),
            "note": "describes training-seed variation of these fitted models; three seeds do not capture all training uncertainty"}


def _system_arrays(true, system):
    t = np.asarray(true).astype(int)
    return cells_onehot(t, system["integer"]), np.abs(np.asarray(system["clipped"], dtype=float) - t)


def paired_bootstrap(true, group_keys, systems: dict, primary_seed_names: list[str], primary_reference: str, n_resamples: int = 5000, seed: int = 42,
                     level: float = 0.95, max_excluded_fraction: float = 0.01, chunk: int = 250, return_resamples: bool = False) -> dict:
    """Paired cluster bootstrap (FINAL-EVAL-001 with amendment A1).

    ``systems[name] = {"integer": int predictions 1..6, "clipped": clipped continuous predictions}``. Primary statistics:
    ``mean_{s in primary_seed_names} QWK_s - QWK_reference`` and the same for MAE, every QWK and MAE recomputed within each resample.

    Undefined QWK (amendment A1):
      * PRIMARY: a resample in which any QWK used by the primary statistic (the seeds and the reference) is undefined is excluded for both primary
        statistics and counted; more than ``max_excluded_fraction`` of resamples excluded, or an undefined primary point estimate, raises UncertaintyError.
      * SECONDARY: every secondary interval uses only the resamples in which the QWKs it involves are defined (MAE statistics: all resamples); the number
        excluded is reported with each interval, an interval resting on more than ``max_excluded_fraction`` excluded resamples is flagged, and an undefined
        point estimate yields no interval (reason reported). The primary stopping rule is NOT applied to secondary intervals.
    """
    t = _check_scores(true, "true").astype(int)
    gid, G = group_index(group_keys)
    if len(gid) != len(t):
        raise UncertaintyError("group keys and true scores differ in length")
    names = list(systems)
    for n in primary_seed_names + [primary_reference]:
        if n not in systems:
            raise UncertaintyError(f"unknown system {n!r}")
    cells = {n: _system_arrays(t, systems[n]) for n in names}
    qwk_b = {n: np.empty(n_resamples) for n in names}
    mae_b = {n: np.empty(n_resamples) for n in names}
    def_b = {n: np.ones(n_resamples, dtype=bool) for n in names}
    h = hashlib.sha256()
    for start, draws, counts in iter_group_counts(G, n_resamples, seed, chunk):
        h.update(np.ascontiguousarray(draws, dtype=np.int64).tobytes())
        w = counts[:, gid].astype(float)                                   # b x N essay weights = times the essay's group was drawn
        sl = slice(start, start + len(counts))
        for n in names:
            oh, ae = cells[n]
            q, d = qwk_from_cells(w @ oh)
            qwk_b[n][sl], mae_b[n][sl], def_b[n][sl] = q, weighted_mae(w, ae), d
    seeds = primary_seed_names
    ok_primary = np.logical_and.reduce([def_b[n] for n in seeds + [primary_reference]])
    excluded = int((~ok_primary).sum())
    if excluded / n_resamples > max_excluded_fraction:
        raise UncertaintyError(f"{excluded} of {n_resamples} resamples have an undefined primary QWK (limit {max_excluded_fraction:.1%}): analysis stops for review")
    one = np.ones((1, len(t)))
    point, point_defined = {}, {}
    for n in names:
        oh, ae = cells[n]
        q, d = qwk_from_cells(one @ oh)
        point[n] = {"qwk": float(q[0]) if d[0] else None, "mae": float(weighted_mae(one, ae)[0])}
        point_defined[n] = bool(d[0])
    if not all(point_defined[n] for n in seeds + [primary_reference]):
        raise UncertaintyError("an undefined QWK point estimate in the primary comparison: analysis stops for review")
    pq = float(np.mean([point[s]["qwk"] for s in seeds]) - point[primary_reference]["qwk"])
    pm = float(np.mean([point[s]["mae"] for s in seeds]) - point[primary_reference]["mae"])

    def summ(x, mask, point_value, undefined_reason=None):
        n_ex = int((~mask).sum())
        base = {"n_resamples_used": int(mask.sum()), "n_excluded_undefined": n_ex, "excluded_fraction": n_ex / n_resamples, "flag_excluded_over_limit": bool(n_ex / n_resamples > max_excluded_fraction)}
        if point_value is None or not mask.any():
            return {"point": point_value, "ci_low": None, "ci_high": None, "interval_reported": False, "reason": undefined_reason or "no defined resamples", **base}
        x = x[mask]
        lo, hi = percentile_interval(x, level)
        return {"point": point_value, "ci_low": lo, "ci_high": hi, "interval_reported": True, "bootstrap_mean": float(x.mean()), "bootstrap_sd": float(x.std(ddof=1)),
                "bias_bootstrap_mean_minus_point": float(x.mean() - point_value), **base}

    all_ok = np.ones(n_resamples, dtype=bool)
    d_q = np.mean([qwk_b[s] for s in seeds], axis=0) - qwk_b[primary_reference]
    d_m = np.mean([mae_b[s] for s in seeds], axis=0) - mae_b[primary_reference]
    sec_seed = {}
    for s in seeds:
        m = def_b[s] & def_b[primary_reference]
        sec_seed[s] = {"qwk": summ(qwk_b[s] - qwk_b[primary_reference], m, point[s]["qwk"] - point[primary_reference]["qwk"]),
                       "mae": summ(mae_b[s] - mae_b[primary_reference], all_ok, point[s]["mae"] - point[primary_reference]["mae"])}
    sec_sys = {}
    for n in names:
        sec_sys[n] = {"qwk": summ(qwk_b[n], def_b[n], point[n]["qwk"], "QWK undefined for this system on the full test set" if point[n]["qwk"] is None else None),
                      "mae": summ(mae_b[n], all_ok, point[n]["mae"])}
    out = {"design": {"n_resamples": n_resamples, "seed": seed, "level": level, "n_essays": int(len(t)), "n_groups": int(G), "max_group_size": int(np.bincount(gid).max()),
                      "unit": "duplicate group", "percentile_method": "numpy.percentile linear", "index_sha256": h.hexdigest(), "excluded_undefined_primary_resamples": excluded,
                      "undefined_qwk_rules": "primary: excluded jointly, stop above the limit; secondary: per-statistic exclusion, counted and flagged, never stops the evaluation"},
           "primary": {"definition": f"mean over {seeds} of QWK minus QWK of {primary_reference}; each QWK recomputed in every resample; no ensemble",
                       "qwk_difference": summ(d_q, ok_primary, pq), "mae_difference": summ(d_m, ok_primary, pm), "mae_difference_role": "supporting evidence, not a second primary criterion"},
           "secondary_per_seed_difference": sec_seed, "secondary_per_system": sec_sys,
           "seed_variation_reported_separately": {"qwk": seed_variation([point[s]["qwk"] for s in seeds]), "mae": seed_variation([point[s]["mae"] for s in seeds])},
           "point_estimates": point}
    if return_resamples:                                            # for verification only (large); the real run saves the index hash and the summaries
        out["resamples"] = {"qwk_difference": d_q, "mae_difference": d_m, "usable": ok_primary, "qwk": qwk_b, "mae": mae_b, "defined": def_b}
    return out
