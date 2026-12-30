"""CLI: run the two EVAL-001 diagnostic controls (training/validation only; one run, no overwrite)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from controls import ControlError, ControlRunner
from evaluation import EvaluationError

PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run EVAL-001 diagnostic controls on SPLIT-001 training/validation.")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--membership", type=Path, default=PROJECT / "data" / "splits" / "split_membership.csv")
    ap.add_argument("--split-manifest", type=Path, default=PROJECT / "data" / "splits" / "split_manifest.json")
    ap.add_argument("--protocol", type=Path, default=PROJECT / "docs" / "evaluation_protocol.md")
    ap.add_argument("--config-dir", type=Path, default=PROJECT / "configs" / "eval001")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "eval001")
    args = ap.parse_args(argv)
    try:
        m = ControlRunner(args.development, args.membership, args.split_manifest, args.protocol, args.config_dir,
                          args.out_dir, " ".join([sys.executable] + sys.argv)).run()
    except (ControlError, EvaluationError) as exc:
        print(f"CONTROLS STOPPED: {exc}", file=sys.stderr)
        return 2
    for cid, h in m["headline_validation"].items():
        q = h["pooled_qwk"]["qwk"] if isinstance(h["pooled_qwk"], dict) else h["pooled_qwk"]
        print(f"{cid}: validation pooled QWK={'undefined' if q is None else f'{q:.4f}'} MAE={h['mae_clipped']:.4f} RMSE={h['rmse_clipped']:.4f}")
    print(f"training {m['n_training_essays']:,} / validation {m['n_validation_essays']:,} essays; wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
