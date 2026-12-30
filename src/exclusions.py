"""Explicit, documented contamination-control exclusions (policy CC-001 style).

Research purpose: a held-out test set is only trustworthy if no essay (or
near-identical copy) was available during development. If a training essay
matches a test essay after whitespace normalisation, the pre-agreed policy is
to drop the TRAINING side from all development data. The official test
membership is never changed.

Design rules
  * An exclusion is an explicit manifest entry, not a blanket waiver: it
    names the training ``essay_id_comp`` and the matching test essay, and
    carries the full SHA-256 of both the exact and the whitespace-normalised
    text, so it can be re-verified against the data at any time.
  * Building the manifest checks the claim (normalised hashes really are equal);
    applying it re-checks the claim against the current files. A mismatch
    stops the pipeline: it never silently suppresses anything.
  * Only identity/text columns are read; the test scores are never loaded.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataset_audit import normalise_whitespace, sha256_of_file

KEY = "essay_id_comp"
DEFAULT_POLICY_ID = "CC-001"
DEFAULT_REASON = ("Training essay matches a test essay after whitespace normalisation (identical words, different "
                  "spacing/line breaks, different identifiers). Contamination control: the training copy is removed "
                  "from all development data (training and validation); official test membership is unchanged.")
SCOPE = "all development data, including future training and validation subsets"


class ExclusionError(RuntimeError):
    """The exclusion claim does not match the data; nothing may proceed."""


def text_hashes(text: str) -> tuple[str, str]:
    """(SHA-256 of exact text, SHA-256 of whitespace-normalised text)."""
    return (hashlib.sha256(text.encode("utf-8")).hexdigest(),
            hashlib.sha256(normalise_whitespace(text).encode("utf-8")).hexdigest())


def _essay_facts(df: pd.DataFrame, essay_id: str, label: str) -> dict:
    """Facts about one essay_id_comp in an identity/text frame; raises if absent or inconsistent."""
    sub = df[df[KEY] == essay_id]
    if sub.empty:
        raise ExclusionError(f"{label} essay_id_comp {essay_id!r} not found")
    texts = sub["full_text"].unique()
    if len(texts) != 1:
        raise ExclusionError(f"{label} essay_id_comp {essay_id!r} has {len(texts)} different texts")
    exact, norm = text_hashes(texts[0])
    return {"essay_id_comp": essay_id, "essay_id": sub["essay_id"].iloc[0], "records": int(len(sub)),
            "record_refs": [int(i) + 1 for i in sub.index[:50]], "exact_text_sha256": exact,
            "normalised_text_sha256": norm, "words": len(texts[0].split())}


def build_manifest(train_df, test_df, train_sha256, test_sha256, train_path, test_path,
                   train_essay_id, test_essay_id, out_path, policy_id=DEFAULT_POLICY_ID,
                   reason=DEFAULT_REASON, command=None) -> dict:
    """Create and save the exclusion manifest after verifying the claim.

    Inputs: identity/text frames for both partitions (never scores), file
    hashes, and the two essay ids named by the policy. Output: the manifest
    dict (also written as JSON). Failure: ExclusionError if either essay is
    missing, has conflicting text, or the whitespace-normalised hashes differ.
    """
    tr = _essay_facts(train_df, train_essay_id, "train")
    te = _essay_facts(test_df, test_essay_id, "test")
    if tr["normalised_text_sha256"] != te["normalised_text_sha256"]:
        raise ExclusionError("normalised texts differ; the stated contamination does not exist, refusing to write an exclusion")
    manifest = {
        "policy_id": policy_id,
        "date_utc": datetime.now(timezone.utc).date().isoformat(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command or " ".join(sys.argv),
        "scope": SCOPE,
        "reason": reason,
        "test_membership_changed": False,
        "test_labels_inspected": False,
        "source_files": {"train": {"path": str(train_path), "sha256": train_sha256},
                         "test_csv": {"path": str(test_path), "sha256": test_sha256}},
        "entries": [{
            "partition": "train",
            "essay_id_comp": train_essay_id,
            "essay_id": tr["essay_id"],
            "affected_annotation_rows": tr["records"],
            "first_record_refs": tr["record_refs"][:5],
            "normalised_text_sha256": tr["normalised_text_sha256"],
            "exact_text_sha256": tr["exact_text_sha256"],
            "words": tr["words"],
            "matched_test": {"essay_id_comp": test_essay_id, "essay_id": te["essay_id"],
                             "annotation_rows": te["records"],
                             "normalised_text_sha256": te["normalised_text_sha256"],
                             "exact_text_sha256": te["exact_text_sha256"], "words": te["words"],
                             "exact_text_identical_to_train": tr["exact_text_sha256"] == te["exact_text_sha256"]},
        }],
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["_sha256"] = sha256_of_file(out)
    return manifest


def load_manifest(path) -> dict:
    """Read a manifest and check it has the fields the pipeline relies on."""
    p = Path(path)
    if not p.is_file():
        raise ExclusionError(f"exclusion manifest not found: {p}")
    m = json.loads(p.read_text(encoding="utf-8"))
    for k in ("policy_id", "scope", "entries", "source_files", "test_membership_changed"):
        if k not in m:
            raise ExclusionError(f"manifest lacks field {k!r}")
    if m["test_membership_changed"]:
        raise ExclusionError("manifest claims test membership was changed; policy forbids this")
    for e in m["entries"]:
        for k in ("essay_id_comp", "normalised_text_sha256", "affected_annotation_rows", "matched_test"):
            if k not in e:
                raise ExclusionError(f"manifest entry lacks {k!r}")
    m["_sha256"] = sha256_of_file(p)
    m["_path"] = str(p)
    return m


def excluded_ids(manifest: dict) -> set:
    return {e["essay_id_comp"] for e in manifest["entries"] if e["partition"] == "train"}


def verify_against_data(manifest, train_df, test_df, train_sha256, test_sha256) -> dict:
    """Re-check every manifest claim against the CURRENT files.

    Verifies: source hashes unchanged; each excluded training essay exists
    with the recorded normalised/exact hash and row count; its named test
    counterpart exists with the same normalised hash (so the exclusion is
    justified by a real cross-partition match). Any mismatch raises
    ExclusionError: an exclusion that cannot be justified is not applied.
    """
    sf = manifest["source_files"]
    if sf["train"]["sha256"] != train_sha256 or sf["test_csv"]["sha256"] != test_sha256:
        raise ExclusionError("source files differ from those recorded in the exclusion manifest")
    results = []
    for e in manifest["entries"]:
        tr = _essay_facts(train_df, e["essay_id_comp"], "train")
        te = _essay_facts(test_df, e["matched_test"]["essay_id_comp"], "test")
        checks = {
            "train_normalised_hash_matches_manifest": tr["normalised_text_sha256"] == e["normalised_text_sha256"],
            "train_exact_hash_matches_manifest": tr["exact_text_sha256"] == e["exact_text_sha256"],
            "train_row_count_matches_manifest": tr["records"] == e["affected_annotation_rows"],
            "test_counterpart_normalised_hash_matches_manifest": te["normalised_text_sha256"] == e["matched_test"]["normalised_text_sha256"],
            "train_and_test_normalised_texts_equal": tr["normalised_text_sha256"] == te["normalised_text_sha256"],
        }
        if not all(checks.values()):
            raise ExclusionError(f"exclusion for {e['essay_id_comp']} failed verification: "
                                 f"{[k for k, v in checks.items() if not v]}")
        results.append({"essay_id_comp": e["essay_id_comp"], "matched_test_essay_id_comp": e["matched_test"]["essay_id_comp"],
                        "affected_annotation_rows": e["affected_annotation_rows"], "checks": checks})
    return {"policy_id": manifest["policy_id"], "manifest_sha256": manifest["_sha256"], "entries": results, "verified": True}
