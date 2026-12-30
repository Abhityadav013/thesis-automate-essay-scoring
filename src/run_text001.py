"""CLI: run the four TEXT-001 TF-IDF + Ridge configurations (training/validation only; one run, no overwrite)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from text001 import TextError, TextRunner
from evaluation import EvaluationError

PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run TEXT-001 on SPLIT-001 training/validation (the official test set is never read).")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--membership", type=Path, default=PROJECT / "data" / "splits" / "split_membership.csv")
    ap.add_argument("--split-manifest", type=Path, default=PROJECT / "data" / "splits" / "split_manifest.json")
    ap.add_argument("--spec", type=Path, default=PROJECT / "docs" / "text001_specification.md")
    ap.add_argument("--config-dir", type=Path, default=PROJECT / "configs" / "text001")
    ap.add_argument("--prerun", type=Path, default=PROJECT / "docs" / "text001_prerun_hashes.json")
    ap.add_argument("--boundaries", type=Path, default=PROJECT / "results" / "eval001" / "length_group_boundaries.json")
    ap.add_argument("--controls-dir", type=Path, default=PROJECT / "results" / "eval001")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "text001")
    a = ap.parse_args(argv)
    try:
        m = TextRunner(a.development, a.membership, a.split_manifest, a.spec, a.config_dir, a.prerun, a.boundaries,
                       a.controls_dir, a.out_dir, " ".join([sys.executable] + sys.argv)).run()
    except (TextError, EvaluationError) as exc:
        print(f"TEXT-001 STOPPED: {exc}", file=sys.stderr)
        return 2
    for cid, h in m["headline_validation"].items():
        q = h["validation_qwk"]
        print(f"{cid}: validation pooled QWK={'undefined' if q is None else f'{q:.4f}'} MAE={h['validation_mae']:.4f} RMSE={h['validation_rmse']:.4f} "
              f"screening_passed={h['screening_passed']}")
    print(f"selected (validation QWK, then MAE, then larger alpha): {m['selected']}")
    print(f"total runtime {m['total_runtime_seconds']:.1f}s; wrote {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
