"""Independent verification of the saved split (reads essay text; prints aggregates only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataset_audit import normalise_whitespace, sha256_of_file
from exclusions import excluded_ids, load_manifest
from split_development import (assign_groups, build_groups, membership_hash, membership_table, validation_quota)

PROJECT = Path(__file__).resolve().parent.parent


def verify(split_dir, development_csv, exclusion_manifest, prepared_manifest, raw_hashes=None) -> dict:
    """Check the saved membership against the specification, from first principles.

    ``raw_hashes`` maps file path -> recorded SHA-256 for byte-identity checks (hashing bytes only).
    """
    split_dir = Path(split_dir)
    man = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    mem = pd.read_csv(split_dir / "split_membership.csv", dtype=str, na_filter=False, encoding="utf-8")
    dev = pd.read_csv(development_csv, dtype=str, na_filter=False, encoding="utf-8")
    cc = excluded_ids(load_manifest(exclusion_manifest))
    prep = json.loads(Path(prepared_manifest).read_text(encoding="utf-8"))
    sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731
    tr, va = mem[mem.split == "train"], mem[mem.split == "validation"]
    d = dev.assign(exact=dev["full_text"].map(sha), norm=dev["full_text"].map(lambda t: sha(normalise_whitespace(t))))
    side = d.merge(mem[["essay_id_comp", "split"]], on="essay_id_comp", how="left")
    chk = {}
    chk["every_development_essay_exactly_once"] = bool(mem["essay_id_comp"].is_unique and set(mem["essay_id_comp"]) == set(dev["essay_id_comp"])
                                                      and len(mem) == len(dev))
    chk["only_train_or_validation_labels"] = set(mem["split"]) <= {"train", "validation"}
    chk["essay_ids_disjoint"] = not set(tr.essay_id_comp) & set(va.essay_id_comp)
    chk["duplicate_groups_disjoint"] = not set(tr.duplicate_group_key) & set(va.duplicate_group_key)
    chk["exact_text_does_not_cross_split"] = not set(side.loc[side.split == "train", "exact"]) & set(side.loc[side.split == "validation", "exact"])
    chk["normalised_text_does_not_cross_split"] = not set(side.loc[side.split == "train", "norm"]) & set(side.loc[side.split == "validation", "norm"])
    chk["group_key_consistent_with_normalised_text"] = bool(side.groupby("norm")["duplicate_group_key"].nunique().eq(1).all())
    chk["cc001_essay_absent_from_both_sides"] = not cc & set(mem["essay_id_comp"])
    g = mem.groupby("duplicate_group_key")
    chk["each_group_on_one_side_with_one_prompt_and_score"] = bool(
        g["split"].nunique().eq(1).all() and g["prompt_name"].nunique().eq(1).all() and g["holistic_essay_score"].nunique().eq(1).all())
    # quota rules, recomputed from the membership alone
    grp = mem.drop_duplicates("duplicate_group_key")
    quota_ok, lone_ok = True, True
    for _, s in grp.groupby(["prompt_name", "holistic_essay_score"]):
        n, k = len(s), int((s["split"] == "validation").sum())
        if n == 1:
            lone_ok &= (s["split"].iloc[0] == "train")
        else:
            quota_ok &= (k == validation_quota(n)) and 1 <= k <= n - 1
    chk["quota_rule_holds_in_every_stratum"] = bool(quota_ok)
    chk["single_group_strata_are_in_train"] = bool(lone_ok)
    # reproduction from the input alone
    again = membership_table(dev[["essay_id_comp", "duplicate_group_key", "prompt_name", "holistic_essay_score"]],
                             assign_groups(build_groups(dev), man["seed"]))
    chk["rerun_reproduces_saved_membership"] = membership_hash(again) == man["output"]["membership_fingerprint"] == membership_hash(mem)
    chk["membership_csv_hash_matches_manifest"] = sha256_of_file(split_dir / "split_membership.csv") == man["output"]["sha256"]
    chk["prepared_file_matches_recorded_hashes"] = (sha256_of_file(Path(development_csv)) == man["inputs"]["development_essays"]["sha256"]
                                                    == prep["output"]["sha256"])
    chk["specification_unchanged_since_split"] = sha256_of_file(Path(man["inputs"]["specification"]["path"])) == man["inputs"]["specification"]["sha256"]
    chk["exclusion_manifest_unchanged"] = sha256_of_file(Path(exclusion_manifest)) == man["inputs"]["exclusion_manifest"]["sha256"]
    chk["preparation_manifest_unchanged"] = sha256_of_file(Path(prepared_manifest)) == man["inputs"]["preparation_manifest"]["sha256"]
    raw = {}
    for path, expected in (raw_hashes or {}).items():
        raw[path] = sha256_of_file(Path(path)) == expected
    chk["raw_files_byte_identical_to_recorded_hashes"] = bool(raw) and all(raw.values())
    return {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": chk,
            "all_passed": all(chk.values()), "raw_file_results": raw,
            "counts": {"train_essays": len(tr), "validation_essays": len(va),
                       "train_groups": int(tr.duplicate_group_key.nunique()), "validation_groups": int(va.duplicate_group_key.nunique())}}


def recorded_raw_hashes(prepared_manifest, exclusion_manifest) -> dict:
    """Raw-file hashes recorded by earlier stages (train CSV from the preparation manifest, test CSV from CC-001)."""
    prep = json.loads(Path(prepared_manifest).read_text(encoding="utf-8"))
    cc = load_manifest(exclusion_manifest)
    return {prep["source"]["path"]: prep["source"]["sha256"],
            cc["source_files"]["test_csv"]["path"]: cc["source_files"]["test_csv"]["sha256"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Independently verify the saved split.")
    ap.add_argument("--split-dir", type=Path, default=PROJECT / "data" / "splits")
    ap.add_argument("--development", type=Path, default=PROJECT / "data" / "prepared" / "development_essays.csv")
    ap.add_argument("--exclusion-manifest", type=Path, default=PROJECT / "policies" / "CC-001_exclusion_manifest.json")
    ap.add_argument("--prepared-manifest", type=Path, default=PROJECT / "data" / "prepared" / "preparation_manifest.json")
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "split_verification.json")
    args = ap.parse_args(argv)
    r = verify(args.split_dir, args.development, args.exclusion_manifest, args.prepared_manifest,
               recorded_raw_hashes(args.prepared_manifest, args.exclusion_manifest))
    r["command"] = " ".join([sys.executable] + sys.argv)
    args.out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    for k, v in r["checks"].items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"all_passed={r['all_passed']}; counts={r['counts']}; wrote {args.out}")
    return 0 if r["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
