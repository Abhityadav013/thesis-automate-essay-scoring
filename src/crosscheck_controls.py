"""Separate-implementation cross-check of the EVAL-001 control metrics.

Deliberately imports NOTHING from ``evaluation.py`` or ``controls.py``. It reads the SAVED
validation prediction files and recomputes, with scikit-learn:
  * pooled quadratic weighted kappa from the saved INTEGER predictions, all six categories given explicitly;
  * MAE and RMSE from the saved CLIPPED predictions;
  * the confusion matrix (six explicit categories).
It also re-derives the clipped and integer columns from the saved RAW predictions with exact rational
arithmetic (fractions), a third way of doing the clip-then-round-half-up conversion.
Everything is compared with the numbers saved by the original run (read as JSON, not recomputed).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import cohen_kappa_score, confusion_matrix, mean_absolute_error, root_mean_squared_error

PROJECT = Path(__file__).resolve().parent.parent
LABELS = [1, 2, 3, 4, 5, 6]
TOLERANCE = 1e-9


def exact_clip_round(raw: float) -> tuple[float, int]:
    """Clip to [1, 6] then round to the nearest integer, halves up, using exact fractions."""
    x = Fraction(raw)                               # exact value of the double
    x = min(max(x, 1), 6)
    n = (x + Fraction(1, 2)).__floor__()            # floor(x + 1/2): exact half-up rounding
    return float(x), int(n)


def crosscheck(out_dir) -> dict:
    out = Path(out_dir)
    saved = json.loads((out / "validation_metrics.json").read_text(encoding="utf-8"))
    res = {"controls": {}, "checks": {}}
    for cid in saved:
        f = out / "predictions" / f"{cid}_validation_predictions.csv"
        d = pd.read_csv(f)
        t, i, c, r = (d[k].to_numpy() for k in ("true_score", "prediction_integer", "prediction_clipped", "prediction_raw"))
        sk = {"qwk": float(cohen_kappa_score(t, i, labels=LABELS, weights="quadratic")),
              "mae": float(mean_absolute_error(t, c)), "rmse": float(root_mean_squared_error(t, c))}
        sv = saved[cid]["validation"]
        sa = {"qwk": sv["pooled"]["qwk"]["qwk"], "mae": sv["pooled"]["mae_clipped"], "rmse": sv["pooled"]["rmse_clipped"]}
        cm = confusion_matrix(t, i, labels=LABELS).tolist()
        exact = [exact_clip_round(float(x)) for x in r]
        res["controls"][cid] = {"n": int(len(d)), "saved": sa, "sklearn": sk, "prediction_file": str(f),
                                "confusion_matrix_sklearn": cm}
        ck = res["checks"]
        ck[f"{cid}_qwk_agrees"] = abs(sk["qwk"] - sa["qwk"]) <= TOLERANCE
        ck[f"{cid}_mae_agrees"] = abs(sk["mae"] - sa["mae"]) <= TOLERANCE
        ck[f"{cid}_rmse_agrees"] = abs(sk["rmse"] - sa["rmse"]) <= TOLERANCE
        ck[f"{cid}_confusion_matrix_agrees"] = cm == sv["confusion_matrix"]["counts"]
        ck[f"{cid}_clipped_column_equals_exact_fraction_clip"] = bool(np.array_equal(c, np.array([e[0] for e in exact])))
        ck[f"{cid}_integer_column_equals_exact_fraction_round_half_up"] = bool(np.array_equal(i, np.array([e[1] for e in exact])))
        ck[f"{cid}_all_values_finite_and_in_range"] = bool(np.isfinite(d[["prediction_raw", "prediction_clipped", "prediction_integer"]].to_numpy()).all()
                                                           and set(i) <= set(LABELS) and c.min() >= 1 and c.max() <= 6)
        ck[f"{cid}_essay_ids_unique"] = bool(d["essay_id_comp"].is_unique)
    res.update({"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tolerance": TOLERANCE,
                "labels": LABELS, "versions": {"scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                                               "python": sys.version.split()[0]},
                "all_passed": all(res["checks"].values()),
                "note": "Does not import evaluation.py or controls.py; compares with the numbers saved by the original run."})
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cross-check saved EVAL-001 metrics with scikit-learn.")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "eval001")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)
    r = crosscheck(args.out_dir)
    r["command"] = " ".join([sys.executable] + sys.argv)
    target = args.output or args.out_dir / "controls_crosscheck_sklearn.json"
    if target.exists():
        print(f"REFUSING to overwrite {target}", file=sys.stderr)
        return 2
    target.write_text(json.dumps(r, indent=2), encoding="utf-8")
    for cid, v in r["controls"].items():
        print(f"{cid}: saved QWK/MAE/RMSE = {v['saved']['qwk']:.10f}/{v['saved']['mae']:.10f}/{v['saved']['rmse']:.10f}; "
              f"scikit-learn = {v['sklearn']['qwk']:.10f}/{v['sklearn']['mae']:.10f}/{v['sklearn']['rmse']:.10f}")
    for k, v in r["checks"].items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"all_passed={r['all_passed']}")
    return 0 if r["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
