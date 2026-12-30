"""Independent verification of the exported development pool (identity/text only).

Unlike the preparer's own checks, this re-derives everything from the EXPORTED
CSV: hashes are recomputed from the stored text, duplicate keys are checked
for consistency, and the pool is compared with the test partition (columns
``essay_id_comp``, ``essay_id``, ``full_text`` only; test scores are never
loaded). Results are aggregates and ids, never essay text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataset_audit import classify_scientific, normalise_whitespace, sha256_of_file
from exclusions import excluded_ids, load_manifest
from partition_integrity import load_identity_columns
from prepare_training import OUTPUT_COLUMNS

PROJECT = Path(__file__).resolve().parent.parent
BANNED = {"gender", "grade_level", "ell_status", "race_ethnicity", "economically_disadvantaged",
          "student_disability_status", "provider", "competition_set", "discourse_text", "discourse_type",
          "discourse_id", "hierarchical_id", "hierarchical_text"}


def verify(dev_path, test_path, manifest_path, expected_essays=None) -> dict:
    dev = pd.read_csv(dev_path, dtype=str, na_filter=False, encoding="utf-8")
    test = load_identity_columns(Path(test_path))
    ex = excluded_ids(load_manifest(manifest_path))
    sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731
    dev_exact = dev["full_text"].map(sha)
    dev_norm = dev["full_text"].map(lambda t: sha(normalise_whitespace(t)))
    test_exact = set(test["full_text"].map(sha))
    test_norm = set(test["full_text"].map(lambda t: sha(normalise_whitespace(t))))
    scores = pd.to_numeric(dev["holistic_essay_score"], errors="coerce")
    grp = dev.groupby("duplicate_group_key")["text_norm_sha256"].nunique()
    lossy_shared = sorted(set(dev["essay_id"]) & set(test["essay_id"]))
    checks = {
        "columns_exactly_as_specified": list(dev.columns) == list(OUTPUT_COLUMNS),
        "no_demographic_or_discourse_columns": not BANNED & set(dev.columns),
        "one_record_per_essay_id_comp": dev["essay_id_comp"].is_unique,
        "essay_count_as_expected": expected_essays is None or len(dev) == expected_essays,
        "excluded_essays_absent": not ex & set(dev["essay_id_comp"]),
        "scores_are_integers_1_to_6": bool(scores.notna().all() and (scores == scores.round()).all() and scores.between(1, 6).all()),
        "stored_exact_hash_matches_recomputed": bool((dev_exact == dev["exact_text_sha256"]).all()),
        "stored_normalised_hash_matches_recomputed": bool((dev_norm == dev["text_norm_sha256"]).all()),
        "duplicate_key_one_normalised_text_per_group": bool((grp == 1).all()),
        "same_normalised_text_means_same_duplicate_key": bool(dev.groupby("text_norm_sha256")["duplicate_group_key"].nunique().eq(1).all()),
        "no_exact_text_overlap_with_test": not (set(dev_exact) & test_exact),
        "no_whitespace_normalised_text_overlap_with_test": not (set(dev_norm) & test_norm),
        "no_essay_id_comp_overlap_with_test": not (set(dev["essay_id_comp"]) & set(test["essay_id_comp"])),
        "no_non_lossy_essay_id_overlap_with_test": all(classify_scientific(v) == "sci_suspect" for v in lossy_shared),
        "no_blank_text_or_ids": bool((dev["full_text"].str.strip() != "").all() and (dev["essay_id_comp"].str.strip() != "").all()),
    }
    sizes = dev.groupby("duplicate_group_key").size()
    return {
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {"development_pool": {"path": str(dev_path), "sha256": sha256_of_file(Path(dev_path)), "essays": int(len(dev))},
                  "test_csv": {"path": str(test_path), "sha256": sha256_of_file(Path(test_path)), "essays_read": int(test["essay_id_comp"].nunique())},
                  "exclusion_manifest": {"path": str(manifest_path), "sha256": sha256_of_file(Path(manifest_path))}},
        "test_columns_read": list(test.columns),
        "checks": checks, "all_passed": all(checks.values()),
        "duplicate_groups_size_gt_1": [{"duplicate_group_key": k, "essay_id_comp": sorted(dev.loc[dev.duplicate_group_key == k, "essay_id_comp"])}
                                       for k in sizes[sizes > 1].index],
        "review_lossy_essay_id_values_shared_with_test": [{"essay_id": v,
            "dev_essay_id_comp": sorted(dev.loc[dev.essay_id == v, "essay_id_comp"]),
            "test_essay_id_comp": sorted(set(test.loc[test.essay_id == v, "essay_id_comp"]))} for v in lossy_shared],
        "note": "Lossy-looking essay_id collisions between different essays are review items only; essay_id is not the key.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Independently verify the exported development pool against the test partition.")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--test-csv", required=True, type=Path)
    ap.add_argument("--exclusion-manifest", required=True, type=Path)
    ap.add_argument("--expected-essays", type=int, default=None)
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "development_pool_verification.json")
    args = ap.parse_args(argv)
    r = verify(args.development, args.test_csv, args.exclusion_manifest, args.expected_essays)
    r["command"] = " ".join([sys.executable] + sys.argv)
    args.out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in r["checks"].items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"all_passed={r['all_passed']}; wrote {args.out}")
    return 0 if r["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
