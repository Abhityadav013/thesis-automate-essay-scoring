"""Known-answer tests for the partition-integrity check and essay preparation.

All data are tiny synthetic CSVs; expected values are derived by hand from the
rows written in each test.
"""

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import partition_integrity as pi  # noqa: E402
from dataset_audit import DatasetAuditor  # noqa: E402
from partition_integrity import IntegrityError, PartitionIntegrityChecker  # noqa: E402
from prepare_training import (OUTPUT_COLUMNS, PreparationError, TrainingEssayPreparer,  # noqa: E402
                              assign_duplicate_groups, find_inconsistent_attributes, validate_score)
from test_dataset_audit import write_csv  # noqa: E402

SENTINEL = "SENTINEL_TEST_SCORE_9"


def write_test_csv(path, rows):
    """rows: (essay_id_comp, essay_id, text). Adds label/other columns that must never be read."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["essay_id", "essay_id_comp", "full_text", "holistic_essay_score", "gender"])
        for comp, eid, text in rows:
            w.writerow([eid, comp, text, SENTINEL, "SENTINEL_DEMOGRAPHIC"])


TRAIN = [  # (essay_id, comp, text, score, task, source_text, wc)
    ("A1", "C1", "one two three", "3", "Independent", "", "3"),
    ("A1", "C1", "one two three", "3", "Independent", "", "3"),
    ("A5", "C5", "same text here", "3", "Independent", "", "3"),
    ("A6", "C6", "same text here", "4", "Independent", "", "3"),   # identical text, different essay id
    ("A7", "C7", "norm  text\nhere", "5", "Independent", "", "3"),
    ("A8", "C8", "norm text here", "5", "Independent", "", "3"),   # equal only after whitespace normalisation
    ("5.4E+12", "C3", "café “quoted”  x\r\ny ", "2", "Text dependent", "src", "4"),
]


def run_integrity(tmp, train_rows, test_rows, **kw):
    tr, te = tmp / "train.csv", tmp / "test.csv"
    write_csv(tr, train_rows)
    write_test_csv(te, test_rows)
    return tr, te, PartitionIntegrityChecker(tr, te, output_dir=tmp / "res", command="pytest", **kw).run()


CLEAN_TEST = [("T1", "TE1", "a completely different essay text"), ("T2", "TE2", "another unrelated essay")]


# ------------------------------------------------------------ integrity --
def test_clean_partitions_are_cleared_and_labels_never_read(tmp_path, monkeypatch):
    seen = []
    real = pd.read_csv

    def spy(path, *a, **k):
        seen.append((Path(path).name, k.get("usecols"), k.get("nrows")))
        return real(path, *a, **k)

    monkeypatch.setattr(pi.pd, "read_csv", spy)
    _, _, r = run_integrity(tmp_path, TRAIN, CLEAN_TEST)
    assert r["clear_to_prepare"] is True and r["blocking_reasons"] == []
    assert r["cross_partition"]["id_overlap"]["essay_id_comp"]["shared"] == 0
    assert r["cross_partition"]["exact_text_overlap"]["shared_distinct_texts"] == 0
    test_reads = [s for s in seen if s[0] == "test.csv" and s[2] is None]
    assert test_reads and all(set(u) == {"essay_id_comp", "essay_id", "full_text"} for _, u, _ in test_reads)
    assert r["columns_read_from_test"] and SENTINEL not in json.dumps(r) and "SENTINEL_DEMOGRAPHIC" not in json.dumps(r)
    assert r["validation"]["all_passed"]


def test_shared_id_blocks(tmp_path):
    _, _, r = run_integrity(tmp_path, TRAIN, CLEAN_TEST + [("C5", "X", "brand new words")])
    assert r["clear_to_prepare"] is False
    assert r["cross_partition"]["id_overlap"]["essay_id_comp"]["shared"] == 1
    assert any("essay_id_comp values shared" in b for b in r["blocking_reasons"])


def test_exact_text_overlap_blocks_with_hash_not_text(tmp_path):
    _, _, r = run_integrity(tmp_path, TRAIN, CLEAN_TEST + [("TX", "TXE", "one two three")])
    assert r["cross_partition"]["exact_text_overlap"]["shared_distinct_texts"] == 1
    ex = r["cross_partition"]["exact_text_overlap"]["examples"][0]
    assert ex["train_ids"] == ["C1"] and ex["test_ids"] == ["TX"] and len(ex["text_hash10"]) == 10
    assert "one two three" not in json.dumps(r)
    assert r["clear_to_prepare"] is False


def test_whitespace_only_text_overlap_blocks(tmp_path):
    _, _, r = run_integrity(tmp_path, TRAIN, CLEAN_TEST + [("TN", "TNE", "one   two\nthree ")])
    n = r["cross_partition"]["normalised_text_overlap"]
    assert n["of_which_normalised_only_not_exact"] == 1
    assert r["cross_partition"]["exact_text_overlap"]["shared_distinct_texts"] == 0
    assert r["clear_to_prepare"] is False


def test_conflicting_text_for_one_id_and_blank_id_block(tmp_path):
    test_rows = CLEAN_TEST + [("T1", "T9", "a second, conflicting text for T1"), ("", "T8", "text with blank comp id")]
    _, _, r = run_integrity(tmp_path, TRAIN, test_rows)
    ids = r["test"]["ids"]["essay_id_comp"]
    assert ids["ids_with_conflicting_texts"] == 1 and ids["blank"] == 1
    assert ids["conflict_examples"][0]["id"] == "T1"
    assert r["clear_to_prepare"] is False


def test_repeats_inside_test_are_reported_not_blocking(tmp_path):
    test_rows = CLEAN_TEST + [("TE3", "T3", "another unrelated essay")]    # same text as TE2 under another id
    _, _, r = run_integrity(tmp_path, TRAIN, test_rows)
    assert r["test"]["repeated_text_across_ids"]["exact_texts_shared_by_multiple_ids"] == 1
    assert r["clear_to_prepare"] is True
    assert any("inside the test partition" in x for x in r["review_items"])


def test_lossy_scientific_essay_id_overlap_is_review_only(tmp_path):
    _, _, r = run_integrity(tmp_path, TRAIN, CLEAN_TEST + [("TE4", "5.4E+12", "unique text for test four")])
    o = r["cross_partition"]["id_overlap"]["essay_id"]
    assert o["shared"] == 1 and o["shared_sci_suspect_lossy_form"] == 1 and o["shared_not_sci_suspect"] == 0
    assert r["clear_to_prepare"] is True and any("scientific-notation" in x for x in r["review_items"])


def test_plain_essay_id_overlap_blocks(tmp_path):
    _, _, r = run_integrity(tmp_path, TRAIN, CLEAN_TEST + [("TE5", "A1", "unique text for test five")])
    assert r["cross_partition"]["id_overlap"]["essay_id"]["shared_not_sci_suspect"] == 1
    assert r["clear_to_prepare"] is False


def test_missing_required_test_column_raises(tmp_path):
    tr, te = tmp_path / "t.csv", tmp_path / "x.csv"
    write_csv(tr, TRAIN)
    te.write_text("essay_id,full_text\nA,b\n")
    with pytest.raises(IntegrityError, match="essay_id_comp"):
        PartitionIntegrityChecker(tr, te, output_dir=tmp_path / "r", command="p").run()


def test_zip_member_hash_matches_and_mismatch(tmp_path):
    tr, te, _ = run_integrity(tmp_path, TRAIN, CLEAN_TEST)
    z = tmp_path / "test.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(te, "persuade_corpus_2.0_test.csv")
    r = PartitionIntegrityChecker(tr, te, z, "pw", tmp_path / "res", command="p").run()["zip_verification"]
    assert r["members"][0]["sha256"] == hashlib.sha256(te.read_bytes()).hexdigest()
    assert r["members"][0]["identical_to_test_csv"] is True and "byte-identical" in r["conclusion"]
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("persuade_corpus_2.0_test.csv", "different,bytes\n")
    r2 = PartitionIntegrityChecker(tr, te, z, "pw", tmp_path / "res", command="p").run()["zip_verification"]
    assert r2["members"][0]["identical_to_test_csv"] is False and "No decompressed member" in r2["conclusion"]


def test_zip_unsupported_encryption_is_reported_as_limitation(tmp_path, monkeypatch):
    tr, te, _ = run_integrity(tmp_path, TRAIN, CLEAN_TEST)
    z = tmp_path / "test.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("m.csv", "x")

    def boom(self, *a, **k):
        raise NotImplementedError("That compression method is not supported")

    monkeypatch.setattr(zipfile.ZipFile, "open", boom)
    r = PartitionIntegrityChecker(tr, te, z, "pw", tmp_path / "res", command="p").run()
    assert r["zip_verification"]["conclusion"].startswith("UNVERIFIED")
    assert any("ZIP member could not be verified" in x for x in r["review_items"])


# ---------------------------------------------------------- preparation --
@pytest.mark.parametrize("raw,expected", [
    ("1", (1, None)), ("6", (6, None)), (" 4 ", (4, None)), ("4.0", (4, None)),
    ("", (None, "missing")), ("   ", (None, "missing")), ("abc", (None, "non_numeric")),
    ("3.5", (None, "non_integer")), ("0", (None, "out_of_range")), ("7", (None, "out_of_range")),
    ("-2", (None, "out_of_range")), ("1e0", (None, "non_integer")),
])
def test_validate_score(raw, expected):
    assert validate_score(raw) == expected


def test_find_inconsistent_attributes():
    df = pd.DataFrame({"essay_id_comp": ["a", "a", "b", "b"], "essay_id": ["1", "1", "2", "2"],
                       "full_text": ["t", "t", "u", "u"], "holistic_essay_score": ["3", "4", "2", "2"],
                       "prompt_name": ["p", "p", "q", "q"], "assignment": ["x", "x", "", "y"],
                       "task": ["k"] * 4, "source_text": [""] * 4, "essay_word_count": ["1"] * 4})
    r = find_inconsistent_attributes(df)
    assert r["holistic_essay_score"] == 1 and r["assignment"] == 1          # blank vs value counts as conflict
    assert r["full_text"] == 0 and r["task"] == 0


def test_assign_duplicate_groups():
    h = pd.Series(["aa" * 32, "bb" * 32, "aa" * 32])
    d = assign_duplicate_groups(h)
    assert d.duplicate_group_key.tolist() == ["txt-" + "aa" * 8, "txt-" + "bb" * 8, "txt-" + "aa" * 8]
    assert d.duplicate_group_size.tolist() == [2, 1, 2]


def build_env(tmp, train_rows=TRAIN, test_rows=CLEAN_TEST, with_audit=True):
    tr, te = tmp / "train.csv", tmp / "test.csv"
    write_csv(tr, train_rows)
    write_test_csv(te, test_rows)
    integ = PartitionIntegrityChecker(tr, te, output_dir=tmp / "res", command="p").run()
    (tmp / "integ.json").write_text(json.dumps(integ))
    if with_audit:
        audit = DatasetAuditor(tr, tmp / "res", command="p").run()
        (tmp / "audit.json").write_text(json.dumps(audit))
    return tr


def prep(tmp):
    return TrainingEssayPreparer(tmp / "train.csv", tmp / "integ.json", tmp / "audit.json",
                                 tmp / "out", tmp / "prep.md", command="pytest")


def test_end_to_end_preparation(tmp_path):
    tr = build_env(tmp_path)
    m = prep(tmp_path).run()
    assert m["verification_all_passed"], m["verification"]
    out = pd.read_csv(tmp_path / "out" / "development_essays.csv", dtype=str, na_filter=False)
    src = pd.read_csv(tr, dtype=str, na_filter=False)
    assert len(out) == 6 == src.essay_id_comp.nunique()                         # one record per essay
    assert out.n_annotation_records.astype(int).sum() == len(src) == 7          # agrees with raw rows
    assert list(out.columns) == list(OUTPUT_COLUMNS)
    banned = {"gender", "grade_level", "ell_status", "race_ethnicity", "discourse_text", "discourse_type", "provider"}
    assert not banned & set(out.columns)
    # original text preserved byte-for-byte, including odd whitespace, CRLF, unicode
    for comp, text in src.drop_duplicates("essay_id_comp").set_index("essay_id_comp").full_text.items():
        assert out.set_index("essay_id_comp").full_text[comp] == text
    special = out.set_index("essay_id_comp").full_text["C3"]
    assert special == "café “quoted”  x\r\ny "
    assert out.set_index("essay_id_comp").essay_id["C3"] == "5.4E+12"           # identifier kept as string
    assert out.set_index("essay_id_comp").holistic_essay_score["C6"] == "4"
    assert out.set_index("essay_id_comp").computed_word_count["C7"] == "3"
    assert out.set_index("essay_id_comp").essay_word_count_supplied["C3"] == "4"


def test_duplicate_groups_kept_together_and_unique_otherwise(tmp_path):
    build_env(tmp_path)
    prep(tmp_path).run()
    out = pd.read_csv(tmp_path / "out" / "development_essays.csv", dtype=str, na_filter=False).set_index("essay_id_comp")
    assert out.duplicate_group_key["C5"] == out.duplicate_group_key["C6"]       # identical text
    assert out.duplicate_group_key["C7"] == out.duplicate_group_key["C8"]       # whitespace-only difference
    assert out.duplicate_group_key["C5"] != out.duplicate_group_key["C7"]
    assert out.duplicate_group_key["C1"] != out.duplicate_group_key["C3"]
    assert out.duplicate_group_size["C5"] == "2" and out.duplicate_group_size["C1"] == "1"
    m = json.loads((tmp_path / "out" / "preparation_manifest.json").read_text())
    assert m["counts"]["duplicate_groups_size_gt_1"] == 2 and m["counts"]["essays_in_duplicate_groups"] == 4
    assert m["output"]["sha256"] == hashlib.sha256((tmp_path / "out" / "development_essays.csv").read_bytes()).hexdigest()


def test_gate_blocks_when_overlap_found(tmp_path):
    build_env(tmp_path, test_rows=CLEAN_TEST + [("C1", "ZZ", "whatever different text")])
    with pytest.raises(PreparationError, match="does not clear"):
        prep(tmp_path).run()
    assert not (tmp_path / "out" / "development_essays.csv").exists()


def test_gate_blocks_when_training_file_changed_since_integrity_check(tmp_path):
    tr = build_env(tmp_path)
    with open(tr, "ab") as fh:
        fh.write(b"\n")
    with pytest.raises(PreparationError, match="differs"):
        prep(tmp_path).run()


def test_gate_blocks_without_integrity_report(tmp_path):
    build_env(tmp_path)
    (tmp_path / "integ.json").unlink()
    with pytest.raises(PreparationError, match="missing"):
        prep(tmp_path).run()


def test_conflicting_essay_attributes_stop_export(tmp_path):
    rows = TRAIN + [("A1", "C1", "one two three", "4", "Independent", "", "3")]     # C1 now has scores 3 and 4
    build_env(tmp_path, train_rows=rows, with_audit=False)
    with pytest.raises(PreparationError, match="disagree"):
        prep(tmp_path).run()
    assert not (tmp_path / "out" / "development_essays.csv").exists()


@pytest.mark.parametrize("bad,reason", [("3.5", "non_integer"), ("7", "out_of_range"), ("", "missing"), ("abc", "non_numeric")])
def test_invalid_scores_stop_export(tmp_path, bad, reason):
    rows = [r for r in TRAIN if r[1] != "C3"] + [("A9", "C9", "text nine here", bad, "Independent", "", "3")]
    build_env(tmp_path, train_rows=rows, with_audit=False)
    with pytest.raises(PreparationError, match=reason):
        prep(tmp_path).run()
    assert not (tmp_path / "out" / "development_essays.csv").exists()


def test_agreement_with_audit_is_a_real_check(tmp_path):
    build_env(tmp_path)
    a = json.loads((tmp_path / "audit.json").read_text())
    a["C_labels_and_context"]["essay_level_score_distribution"]["1"] = 99          # corrupt the audit
    (tmp_path / "audit.json").write_text(json.dumps(a))
    m = prep(tmp_path).run()
    assert m["verification"]["score_distribution_equals_audit_minus_excluded"] is False and m["verification_all_passed"] is False
