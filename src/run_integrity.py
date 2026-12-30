"""CLI: train-test partition-integrity check (identity and text columns only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exclusions import ExclusionError, load_manifest
from partition_integrity import IntegrityError, PartitionIntegrityChecker, render_integrity_report

PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check train/test overlap by identity and text only.")
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--test-csv", required=True, type=Path)
    ap.add_argument("--test-zip", type=Path)
    ap.add_argument("--zip-password", default=None, help="password published in the official repository README")
    ap.add_argument("--exclusion-manifest", type=Path, default=None,
                    help="apply ONLY the explicit, verified exclusions in this manifest and report before/after")
    ap.add_argument("--json-name", default="partition_integrity.json", help="file name for the JSON result")
    ap.add_argument("--overlap-name", default="partition_overlaps.csv")
    ap.add_argument("--results-dir", type=Path, default=PROJECT / "results")
    ap.add_argument("--report", type=Path, default=PROJECT / "reports" / "partition_integrity_report.md")
    args = ap.parse_args(argv)
    try:
        manifest = load_manifest(args.exclusion_manifest) if args.exclusion_manifest else None
        r = PartitionIntegrityChecker(args.train, args.test_csv, args.test_zip, args.zip_password,
                                      args.results_dir, command=" ".join([sys.executable] + sys.argv),
                                      exclusion_manifest=manifest, overlap_file_name=args.overlap_name).run()
    except (IntegrityError, ExclusionError) as exc:
        print(f"INTEGRITY CHECK BLOCKED: {exc}", file=sys.stderr)
        return 2
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / args.json_name).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_integrity_report(r), encoding="utf-8")
    print(f"clear_to_prepare={r['clear_to_prepare']}; blocking={r['blocking_reasons']}; review={r['review_items']}")
    print(f"validation passed: {r['validation']['all_passed']}; wrote {args.report}")
    return 0 if r["validation"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
