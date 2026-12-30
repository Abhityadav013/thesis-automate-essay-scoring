"""Tests for the explicit contamination-control exclusion (policy CC-001 style)."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import run_exclusion  # noqa: E402
from dataset_audit import DatasetAuditor, normalise_whitespace  # noqa: E402
from exclusions import ExclusionError, build_manifest, load_manifest  # noqa: E402
from partition_integrity import PartitionIntegrityChecker, load_identity_columns  # noqa: E402
from prepare_training import PreparationError, TrainingEssayPreparer  # noqa: E402
from test_dataset_audit import write_csv  # noqa: E402
from test_partition_and_prepare import CLEAN_TEST, SENTINEL, TRAIN, write_test_csv  # noqa: E402

TEST_WITH_TWIN = CLEAN_TEST + [("TW", "TWE", "one   two\nthree ")]   # whitespace twin of training essay C1


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def env(tmp, test_rows=TEST_WITH_TWIN, train_rows=TRAIN):
    tr, te = tmp / "train.csv", tmp / "test.csv"
    write_csv(tr, train_rows)
    write_test_csv(te, test_rows)
    return tr, te


def make_manifest(tmp, tr, te, out=None, train_id="C1", test_id="TW"):
    return build_manifest(load_identity_columns(tr), load_identity_columns(te), sha(tr), sha(te), tr, te,
                          train_id, test_id, out or tmp / "pol" / "CC-001.json", command="pytest")


def residual(tmp, tr, te, manifest_path):
    m = load_manifest(manifest_path)
    return PartitionIntegrityChecker(tr, te, output_dir=tmp / "res", command="pytest", exclusion_manifest=m).run()


# ------------------------------------------------------------ manifest --
def test_manifest_records_required_fields(tmp_path):
    tr, te = env(tmp_path)
    m = make_manifest(tmp_path, tr, te)
    e = m["entries"][0]
    assert m["policy_id"] == "CC-001" and m["date_utc"] and "contamination" in m["reason"].lower()
    assert e["essay_id_comp"] == "C1" and e["affected_annotation_rows"] == 2
    assert e["normalised_text_sha256"] == hashlib.sha256(normalise_whitespace("one two three").encode()).hexdigest()
    assert len(e["normalised_text_sha256"]) == 64 and e["matched_test"]["essay_id_comp"] == "TW"
    assert e["matched_test"]["normalised_text_sha256"] == e["normalised_text_sha256"]
    assert e["matched_test"]["exact_text_identical_to_train"] is False
    assert m["source_files"]["train"]["sha256"] == sha(tr) and m["source_files"]["test_csv"]["sha256"] == sha(te)
    assert m["test_membership_changed"] is False and m["test_labels_inspected"] is False
    assert "validation" in m["scope"]
    assert load_manifest(tmp_path / "pol" / "CC-001.json")["_sha256"] == m["_sha256"]


def test_manifest_refuses_false_claims(tmp_path):
    tr, te = env(tmp_path)
    with pytest.raises(ExclusionError, match="normalised texts differ"):
        make_manifest(tmp_path, tr, te, train_id="C5", test_id="TW")        # different words
    with pytest.raises(ExclusionError, match="not found"):
        make_manifest(tmp_path, tr, te, train_id="NOPE")
    assert not (tmp_path / "pol").exists()                                   # nothing written on refusal


def test_cli_will_not_overwrite_existing_manifest(tmp_path):
    tr, te = env(tmp_path)
    out = tmp_path / "m.json"
    args = ["--train", str(tr), "--test-csv", str(te), "--train-id", "C1", "--test-id", "TW", "--out", str(out)]
    assert run_exclusion.main(args) == 0
    first = out.read_bytes()
    assert run_exclusion.main(args) == 2 and out.read_bytes() == first


# ------------------------------------------------- residual integrity --
def test_exclusion_clears_only_the_named_overlap_and_reports_before_after(tmp_path):
    tr, te = env(tmp_path)
    test_hash = sha(te)
    make_manifest(tmp_path, tr, te)
    r = residual(tmp_path, tr, te, tmp_path / "pol" / "CC-001.json")
    assert r["raw_check"]["clear_to_prepare"] is False
    assert any("normalised-only" in b for b in r["raw_check"]["blocking_reasons"])
    assert r["clear_to_prepare"] is True and r["blocking_reasons"] == []
    x = r["exclusion"]
    assert x["verified"] and x["essays_removed"] == 1 and x["annotation_rows_removed"] == 2
    assert x["blockers_removed_by_exclusion"] and x["blockers_remaining_after_exclusion"] == []
    assert x["before_after"]["train_records"] == {"before": 7, "after": 5}
    assert x["before_after"]["train_essay_id_comp"] == {"before": 6, "after": 5}
    assert x["before_after"]["test_records"] == {"before": 3, "after": 3}
    assert x["before_after"]["cross_partition_normalised_only_matches"] == {"before": 1, "after": 0}
    assert x["test_membership_changed"] is False
    assert r["validation"]["all_passed"]
    assert sha(te) == test_hash                                              # test bytes untouched
    assert SENTINEL not in json.dumps(r)                                     # test labels never read
    before_csv = (tmp_path / "res" / "overlaps_before_exclusion.csv").read_text().strip().splitlines()
    after_csv = (tmp_path / "res" / "partition_overlaps.csv").read_text().strip().splitlines()
    assert len(before_csv) == 2 and len(after_csv) == 1                      # header + 1 overlap / header only


def test_other_overlaps_are_not_suppressed_by_the_exclusion(tmp_path):
    tr, te = env(tmp_path, test_rows=TEST_WITH_TWIN + [("TX", "TXE", "same text here")])   # exact copy of C5/C6 text
    make_manifest(tmp_path, tr, te)
    r = residual(tmp_path, tr, te, tmp_path / "pol" / "CC-001.json")
    assert r["clear_to_prepare"] is False
    assert any("exact texts shared" in b for b in r["blocking_reasons"])
    assert any("exact texts shared" in b for b in r["exclusion"]["blockers_remaining_after_exclusion"])


def test_unexpected_id_overlap_still_blocks_after_exclusion(tmp_path):
    tr, te = env(tmp_path, test_rows=TEST_WITH_TWIN + [("C5", "ZZ", "unrelated words entirely")])
    make_manifest(tmp_path, tr, te)
    r = residual(tmp_path, tr, te, tmp_path / "pol" / "CC-001.json")
    assert r["clear_to_prepare"] is False and any("essay_id_comp values shared" in b for b in r["blocking_reasons"])


def test_stale_or_tampered_manifest_is_rejected(tmp_path):
    tr, te = env(tmp_path)
    mp = tmp_path / "pol" / "CC-001.json"
    make_manifest(tmp_path, tr, te)
    # (a) tampered normalised hash
    d = json.loads(mp.read_text())
    d["entries"][0]["normalised_text_sha256"] = "0" * 64
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps(d))
    with pytest.raises(ExclusionError, match="failed verification"):
        residual(tmp_path, tr, te, bad)
    # (b) exclusion of an essay that does not match any test essay
    d = json.loads(mp.read_text())
    d["entries"][0]["essay_id_comp"] = "C5"
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps(d))
    with pytest.raises(ExclusionError):
        residual(tmp_path, tr, te, wrong)
    # (c) source file changed after the manifest was written
    write_test_csv(te, TEST_WITH_TWIN + [("TQ", "TQE", "added later")])
    with pytest.raises(ExclusionError, match="differ"):
        residual(tmp_path, tr, te, mp)


def test_manifest_claiming_test_change_is_refused(tmp_path):
    tr, te = env(tmp_path)
    make_manifest(tmp_path, tr, te)
    d = json.loads((tmp_path / "pol" / "CC-001.json").read_text())
    d["test_membership_changed"] = True
    p = tmp_path / "x.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ExclusionError, match="forbids"):
        load_manifest(p)


# ------------------------------------------------------- preparation --
def prep_env(tmp):
    tr, te = env(tmp)
    make_manifest(tmp, tr, te)
    mp = tmp / "pol" / "CC-001.json"
    integ = residual(tmp, tr, te, mp)
    (tmp / "integ.json").write_text(json.dumps(integ))
    (tmp / "audit.json").write_text(json.dumps(DatasetAuditor(tr, tmp / "res", command="p").run()))
    return tr, mp


def prepper(tmp, mp):
    return TrainingEssayPreparer(tmp / "train.csv", tmp / "integ.json", tmp / "audit.json", tmp / "out",
                                 tmp / "prep.md", command="pytest", exclusion_manifest=mp)


def test_preparation_excludes_only_the_named_essay_and_reports_before_after(tmp_path):
    tr, mp = prep_env(tmp_path)
    m = prepper(tmp_path, mp).run()
    assert m["verification_all_passed"], m["verification"]
    out = pd.read_csv(tmp_path / "out" / "development_essays.csv", dtype=str, na_filter=False)
    assert "C1" not in set(out.essay_id_comp) and len(out) == 5               # 6 essays - 1
    assert out.n_annotation_records.astype(int).sum() == 5                    # 7 rows - 2
    assert set(out.essay_id_comp) == {"C3", "C5", "C6", "C7", "C8"}
    b = m["counts_before_after"]
    assert b["essays"] == {"before_exclusion": 6, "after_exclusion": 5}
    assert b["annotation_records"] == {"before_exclusion": 7, "after_exclusion": 5}
    assert b["score_distribution_before"] == {"2": 1, "3": 2, "4": 1, "5": 2}
    assert b["score_distribution_after"] == {"2": 1, "3": 1, "4": 1, "5": 2}
    assert m["counts"]["annotation_records"] == 5 and m["counts"]["source_file_records"] == 7
    assert m["exclusion"]["essays_excluded"] == ["C1"] and m["exclusion"]["policy_id"] == "CC-001"
    assert m["exclusion"]["manifest_sha256"] == load_manifest(mp)["_sha256"]


def test_within_training_pairs_stay_linked_after_exclusion(tmp_path):
    tr, mp = prep_env(tmp_path)
    prepper(tmp_path, mp).run()
    out = pd.read_csv(tmp_path / "out" / "development_essays.csv", dtype=str, na_filter=False).set_index("essay_id_comp")
    assert out.duplicate_group_key["C5"] == out.duplicate_group_key["C6"] and out.duplicate_group_size["C5"] == "2"
    assert out.duplicate_group_key["C7"] == out.duplicate_group_key["C8"]
    assert out.duplicate_group_key["C5"] != out.duplicate_group_key["C7"]
    assert out.duplicate_group_size["C3"] == "1"


def test_prepared_text_still_matches_source_and_test_untouched(tmp_path):
    tr, mp = prep_env(tmp_path)
    before = sha(tmp_path / "test.csv"), sha(tr)
    prepper(tmp_path, mp).run()
    assert (sha(tmp_path / "test.csv"), sha(tr)) == before
    out = pd.read_csv(tmp_path / "out" / "development_essays.csv", dtype=str, na_filter=False).set_index("essay_id_comp")
    assert out.full_text["C3"] == "café “quoted”  x\r\ny "


def test_gate_requires_manifest_when_integrity_cleared_only_under_exclusion(tmp_path):
    tr, mp = prep_env(tmp_path)
    with pytest.raises(PreparationError, match="supply that manifest"):
        prepper(tmp_path, None).run()


def test_gate_rejects_different_manifest(tmp_path):
    tr, mp = prep_env(tmp_path)
    d = json.loads(mp.read_text())
    d["reason"] = "edited after verification"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(d))
    with pytest.raises(PreparationError, match="differs from the one"):
        prepper(tmp_path, other).run()


def test_unexcluded_overlap_still_blocks_preparation(tmp_path):
    tr, te = env(tmp_path)                                  # twin present, NO exclusion applied
    integ = PartitionIntegrityChecker(tr, te, output_dir=tmp_path / "res", command="p").run()
    (tmp_path / "integ.json").write_text(json.dumps(integ))
    (tmp_path / "audit.json").write_text(json.dumps(DatasetAuditor(tr, tmp_path / "res", command="p").run()))
    with pytest.raises(PreparationError, match="does not clear"):
        prepper(tmp_path, None).run()


# ------------------------------------------------ independent verifier --
def test_independent_verifier_passes_on_clean_pool_and_fails_on_contamination(tmp_path):
    from verify_development_pool import verify
    tr, mp = prep_env(tmp_path)
    prepper(tmp_path, mp).run()
    dev = tmp_path / "out" / "development_essays.csv"
    r = verify(dev, tmp_path / "test.csv", mp, expected_essays=5)
    assert r["all_passed"], r["checks"]
    assert r["duplicate_groups_size_gt_1"] and set(r["test_columns_read"]) == {"essay_id_comp", "essay_id", "full_text"}
    # contaminate: put the excluded essay back (it matches the test twin after normalisation)
    d = pd.read_csv(dev, dtype=str, na_filter=False)
    row = d.iloc[0].copy()
    row["essay_id_comp"], row["full_text"] = "C1", "one two three"
    row["exact_text_sha256"] = hashlib.sha256(b"one two three").hexdigest()
    row["text_norm_sha256"] = hashlib.sha256(b"one two three").hexdigest()
    bad = tmp_path / "bad.csv"
    pd.concat([d, row.to_frame().T]).to_csv(bad, index=False)
    r2 = verify(bad, tmp_path / "test.csv", mp, expected_essays=6)
    assert r2["all_passed"] is False
    assert r2["checks"]["excluded_essays_absent"] is False
    assert r2["checks"]["no_whitespace_normalised_text_overlap_with_test"] is False
