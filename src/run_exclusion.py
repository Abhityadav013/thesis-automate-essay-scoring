"""CLI: build a contamination-control exclusion manifest (verified, identity columns only)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dataset_audit import sha256_of_file
from exclusions import DEFAULT_POLICY_ID, ExclusionError, build_manifest
from partition_integrity import IntegrityError, load_identity_columns

PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Create an exclusion manifest after verifying the claimed match.")
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--test-csv", required=True, type=Path)
    ap.add_argument("--train-id", required=True, help="training essay_id_comp to exclude")
    ap.add_argument("--test-id", required=True, help="test essay_id_comp it matches (whitespace-normalised)")
    ap.add_argument("--policy-id", default=DEFAULT_POLICY_ID)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out = args.out or PROJECT / "policies" / f"{args.policy_id}_exclusion_manifest.json"
    if out.exists():
        print(f"REFUSING to overwrite existing manifest {out}", file=sys.stderr)
        return 2
    try:
        m = build_manifest(load_identity_columns(args.train), load_identity_columns(args.test_csv),
                           sha256_of_file(args.train), sha256_of_file(args.test_csv), args.train, args.test_csv,
                           args.train_id, args.test_id, out, policy_id=args.policy_id,
                           command=" ".join([sys.executable] + sys.argv))
    except (ExclusionError, IntegrityError) as exc:
        print(f"MANIFEST NOT WRITTEN: {exc}", file=sys.stderr)
        return 2
    e = m["entries"][0]
    print(f"policy {m['policy_id']}: excluded train {e['essay_id_comp']} ({e['affected_annotation_rows']} rows) "
          f"matches test {e['matched_test']['essay_id_comp']}; normalised sha256 {e['normalised_text_sha256']}")
    print(f"wrote {out} (sha256 {m['_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
