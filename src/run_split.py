"""CLI: create the fixed training/validation split (SPLIT-001). One run, no overwrite."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from split_development import SEED, DevelopmentSplitter, SplitError, render_split_report

PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Split the development pool into training/validation by duplicate group.")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--prepared-manifest", type=Path, default=PROJECT / "data" / "prepared" / "preparation_manifest.json")
    ap.add_argument("--exclusion-manifest", type=Path, default=PROJECT / "policies" / "CC-001_exclusion_manifest.json")
    ap.add_argument("--spec", type=Path, default=PROJECT / "docs" / "split_specification.md")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "data" / "splits")
    ap.add_argument("--report", type=Path, default=PROJECT / "reports" / "split_report.md")
    ap.add_argument("--seed", type=int, default=SEED, help="fixed by the specification (42); do not shop for seeds")
    args = ap.parse_args(argv)
    try:
        man = DevelopmentSplitter(args.development, args.prepared_manifest, args.exclusion_manifest, args.spec,
                                  args.out_dir, args.seed, " ".join([sys.executable] + sys.argv)).run()
    except SplitError as exc:
        print(f"SPLIT STOPPED: {exc}", file=sys.stderr)
        return 2
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_split_report(man), encoding="utf-8")
    s = man["summary"]
    print(f"train: {s['train']['essays']:,} essays / {s['train']['groups']:,} groups; "
          f"validation: {s['validation']['essays']:,} essays / {s['validation']['groups']:,} groups "
          f"({100 * s['validation']['essay_fraction']:.2f}% of essays)")
    print(f"rare-stratum exceptions: {len(man['limits']['rare_stratum_exceptions'])}; reproducibility: {man['reproducibility']}")
    print(f"wrote {man['output']['membership_csv']} (sha256 {man['output']['sha256']}) and manifest, report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
