"""CLI: build the essay-level training table (only if the integrity gate allows)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from prepare_training import PreparationError, TrainingEssayPreparer

PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prepare one record per training essay (no splits/features).")
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--exclusion-manifest", type=Path, default=None, help="explicit exclusion manifest (must match the integrity report)")
    ap.add_argument("--integrity-json", type=Path, default=PROJECT / "results" / "partition_integrity.json")
    ap.add_argument("--audit-json", type=Path, default=PROJECT / "results" / "audit_results.json")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "data" / "prepared")
    ap.add_argument("--report", type=Path, default=PROJECT / "reports" / "preparation_report.md")
    args = ap.parse_args(argv)
    try:
        m = TrainingEssayPreparer(args.train, args.integrity_json, args.audit_json, args.out_dir, args.report,
                                  command=" ".join([sys.executable] + sys.argv),
                                  exclusion_manifest=args.exclusion_manifest).run()
    except PreparationError as exc:
        print(f"PREPARATION STOPPED: {exc}", file=sys.stderr)
        return 2
    print(f"essays={m['counts']['essays']:,} verification_all_passed={m['verification_all_passed']}")
    print(f"wrote {m['output']['path']} and manifest")
    return 0 if m["verification_all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
