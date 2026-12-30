"""Known-answer tests for the dataset audit, using tiny synthetic CSVs.

Each expected number below is derived by hand from the synthetic rows in
``ROWS`` (see the comment next to each assertion). Run with:
    .venv/bin/python -m pytest -q
"""

import csv
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dataset_audit import (AuditError, DatasetAuditor, classify_scientific, count_words,  # noqa: E402
                           describe_numeric, normalise_whitespace)
from report import render_report  # noqa: E402
import run_audit  # noqa: E402

COLUMNS = ["essay_id", "essay_id_comp", "competition_set", "full_text", "holistic_essay_score",
           "discourse_id", "discourse_start", "discourse_end", "discourse_text", "prompt_name",
           "assignment", "task", "source_text", "essay_word_count"]

# (essay_id, essay_id_comp, text, score, task, source_text, supplied_word_count)
ROWS = [
    ("A1", "C1", "one two three", "3", "Independent", "", "3"),            # row 1
    ("A1", "C1", "one two three", "3", "Independent", "", "3"),            # row 2: repeated essay row
    ("A2", "C2", "alpha beta", "4", "Independent", "", "2"),               # row 3 \ conflicting scores
    ("A2", "C2", "alpha beta", "5", "Independent", "", "2"),               # row 4 / inside ONE essay id
    ("5.4E+12", "C3", "x y z w", "2", "Text dependent", "src", "5"),       # row 5 \ scientific-notation id shared
    ("5.4E+12", "C4", "p q", "2", "Text dependent", "src", "2"),           # row 6 / by two different essays
    ("A5", "C5", "same text here", "3", "Independent", "", "3"),           # row 7 \ identical text,
    ("A6", "C6", "same text here", "3", "Independent", "", "3"),           # row 8 / different ids
    ("A7", "C7", "norm  text\nhere", "3", "Independent", "", "3"),         # row 9 \ equal only after
    ("A8", "C8", "norm text here", "3", "Independent", "", "3"),           # row 10/ whitespace normalisation
    ("", "C9", "solo essay", "1", "Independent", "", "2"),                 # row 11: blank essay_id
    ("   ", "C10", "solo two", "1", "Independent", "", "2"),               # row 12: whitespace-only essay_id
]


def write_csv(path, rows, header=COLUMNS):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for eid, comp, text, score, task, src, wc in rows:
            w.writerow([eid, comp, "train", text, score, "d1", "0", str(len(text)), text,
                        "Prompt " + task[:1], "assignment" if task != "Independent" else "", task, src, wc])


@pytest.fixture(scope="module")
def audit(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    src = d / "synthetic.csv"
    write_csv(src, ROWS)
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    a = DatasetAuditor(src, d / "out", grouping_key="essay_id_comp", command="pytest")
    res = a.run()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before, "source was modified!"
    return res, d


def test_helpers():
    assert count_words("a  b\tc\nd") == 4
    assert count_words("   ") == 0
    assert normalise_whitespace("  a \n b\t c ") == "a b c"
    assert normalise_whitespace("A,b") == "A,b"  # no punctuation/case change
    s = describe_numeric([1, 2, 3, 4])
    assert (s["n"], s["min"], s["median"], s["mean"], s["max"]) == (4, 1, 2.5, 2.5, 4)
    assert describe_numeric([]) == {"n": 0}


def test_scientific_notation_classification():
    assert classify_scientific("5.40889E+12") == "sci_suspect"
    assert classify_scientific("4E+11") == "sci_suspect"
    assert classify_scientific("1234567E8901") == "ambiguous"     # looks numeric, may be a real hex code
    assert classify_scientific("9AB4C2D7F1E0") is None
    assert classify_scientific("12345678") is None


def test_structure_and_missing(audit):
    res, _ = audit
    A = res["A_provenance_and_structure"]
    assert A["structure"]["data_records_csv_module"] == 12 == A["provenance"]["row_count_pandas"]
    assert A["structure"]["records_with_wrong_field_count"] == 0
    eid = A["missing_values_by_column"]["essay_id"]
    assert (eid["empty"], eid["whitespace_only"], eid["sci_suspect_sci_rows"]) == (1, 1, 2)


def test_conflicting_score_inside_one_essay_id(audit):
    res, _ = audit
    r = res["B_essay_level_consistency"]["candidates"]["essay_id"]
    sc = r["attributes"]["holistic_essay_score"]
    assert sc["groups_with_conflict"] == 1          # only A2
    assert sc["rows_in_conflicting_groups"] == 2
    assert sc["examples"][0]["id"] == "A2"
    assert sc["examples"][0]["first_row_refs"] == [3, 4]
    assert r["attributes"]["full_text"]["groups_with_conflict"] == 1   # 5.4E+12 shared by 2 texts
    assert r["sci_suspect_sci_rows"] == 2 and r["sci_suspect_sci_distinct"] == 1
    assert r["distinct_values"] == 7 and r["rows_missing_empty"] == 1 and r["rows_missing_whitespace_only"] == 1
    assert r["rows_per_id"]["max"] == 2


def test_comp_key_has_same_score_conflict_but_no_text_conflict(audit):
    res, _ = audit
    r = res["B_essay_level_consistency"]["candidates"]["essay_id_comp"]
    assert r["distinct_values"] == 10
    assert r["attributes"]["holistic_essay_score"]["groups_with_conflict"] == 1  # C2
    assert r["attributes"]["full_text"]["groups_with_conflict"] == 0


def test_identifier_mapping(audit):
    res, _ = audit
    m = res["B_essay_level_consistency"]["identifier_mappings"]
    fwd = m["essay_id->essay_id_comp"]
    assert fwd["essay_id_values_mapping_to_multiple_essay_id_comp"] == 1   # 5.4E+12 -> C3, C4
    assert fwd["rows_used"] == 10 and fwd["rows_excluded_blank"] == 2
    assert m["essay_id_comp->essay_id"]["essay_id_comp_values_mapping_to_multiple_essay_id"] == 0
    assert m["one_to_one"] is False


def test_no_clean_key_without_override(tmp_path):
    src = tmp_path / "s.csv"
    write_csv(src, ROWS)
    res = DatasetAuditor(src, tmp_path / "o", command="pytest").run()
    rec = res["B_essay_level_consistency"]["grouping_key_recommendation"]
    assert rec["recommended_key"] is None          # both keys carry blockers
    assert "skipped" in res["C_labels_and_context"]


def test_clean_key_is_recommended(tmp_path):
    src = tmp_path / "s.csv"
    write_csv(src, [r for r in ROWS if r[0] in ("A1", "A5", "A6")])
    res = DatasetAuditor(src, tmp_path / "o", command="pytest").run()
    assert res["B_essay_level_consistency"]["grouping_key_recommendation"]["recommended_key"] in ("essay_id", "essay_id_comp")


def test_labels_and_lengths(audit):
    res, _ = audit
    C, D = res["C_labels_and_context"], res["D_answer_length"]
    assert C["essays_total"] == 10 and C["essays_consistent"] == 9          # C2 excluded
    assert C["essay_level_score_distribution"] == {"1": 2, "2": 2, "3": 5}
    assert C["row_level_observed_score_values"] == {"1": 2, "2": 2, "3": 6, "4": 1, "5": 1}
    # source_text present for Text dependent (C3, C4), blank for all Independent
    by_task = C["availability"]["source_text"]["essay_level_by_task"]
    assert by_task["Text dependent"]["missing"] == 0 and by_task["Independent"]["present"] == 0
    # words: C1 3, C3 4, C4 2, C5 3, C6 3, C7 3, C8 3, C9 2, C10 2
    assert D["overall"]["min"] == 2 and D["overall"]["max"] == 4
    assert D["overall"]["mean"] == round(25 / 9, 3)
    assert D["thresholds"]["below_100"] == 9 and D["thresholds"]["at_or_above_100"] == 0
    v = D["vs_supplied_essay_word_count"]
    assert v["exact_match"] == 8 and v["computed_smaller"] == 1 and v["abs_diff_le_1"] == 9  # C3: 4 vs 5


def test_repeated_text(audit):
    res, _ = audit
    E = res["E_repeated_text"]
    assert E["normalised_groups_with_multiple_exact_variants"] == 1          # C7/C8 text
    comp = E["per_key"]["essay_id_comp"]
    assert comp["exact_text_shared_by_different_ids"]["distinct_texts"] == 1  # "same text here"
    assert comp["exact_text_shared_by_different_ids"]["ids_involved"] == 2
    assert comp["normalised_match_with_exact_variants_across_ids"]["normalised_texts"] == 1
    assert comp["same_id_repeated_rows"]["ids_with_more_than_one_row"] == 2   # only C1 and C2 have 2 rows
    eid = E["per_key"]["essay_id"]["same_id_repeated_rows"]
    assert eid["ids_with_more_than_one_row"] == 3 and eid["extra_rows_beyond_first"] == 3
    assert eid["multi_row_ids_sharing_one_exact_text"] == 2 and eid["ids_with_multiple_exact_texts"] == 1


def test_test_data_not_found_is_scoped(audit):
    res, _ = audit
    f = res["F_test_data"]
    assert f["files"] == []
    assert "No test file found in the searched scope" in f["status"] and "elsewhere" in f["status"]
    assert "outstanding" in f["status"]


def test_runtime_cross_checks_pass(audit):
    res, _ = audit
    failed = [c for c in res["validation"]["cross_checks"] if not c["passed"]]
    assert not failed, failed


def test_malformed_record_is_reported_not_skipped(tmp_path):
    src = tmp_path / "bad.csv"
    write_csv(src, ROWS[:3])
    with open(src, "a", encoding="utf-8") as fh:
        fh.write("A9,C9,train,short row only\n")      # too few fields
    res = DatasetAuditor(src, tmp_path / "o", grouping_key="essay_id_comp", command="pytest").run()
    s = res["A_provenance_and_structure"]
    assert s["structure"]["records_with_wrong_field_count"] == 1
    assert s["structure"]["wrong_field_count_examples"][0]["row_ref"] == 4
    assert s["provenance"]["row_count_pandas"] == 4      # the bad row is kept, not dropped


def test_non_utf8_and_missing_file_block(tmp_path):
    bad = tmp_path / "latin.csv"
    bad.write_bytes(b"essay_id,essay_id_comp\nA,caf\xe9\n")
    with pytest.raises(AuditError):
        DatasetAuditor(bad, tmp_path / "o", command="pytest").run()
    with pytest.raises(AuditError):
        DatasetAuditor(tmp_path / "nope.csv", tmp_path / "o", command="pytest").run()


def _mini(tmp_path, **kw):
    src = tmp_path / "persuade_corpus_2.0_train.csv"
    write_csv(src, ROWS[:2])
    return src, DatasetAuditor(src, tmp_path / "o", grouping_key="essay_id_comp", command="pytest", **kw)


def test_test_file_candidate_is_hashed_bytes_only(tmp_path):
    payload = b"secret_label_column,labels\n1,2\n"
    (tmp_path / "persuade_corpus_2.0_test.csv").write_bytes(payload)
    src, a = _mini(tmp_path)
    res = a.run()
    f = res["F_test_data"]
    assert [Path(c["path"]).name for c in f["files"]] == ["persuade_corpus_2.0_test.csv"]
    assert f["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert f["files"][0]["size_bytes"] == len(payload)
    assert f["candidate_contents_inspected"] is False
    assert "secret_label_column" not in str(res)       # contents never parsed or reported


def test_explicit_companion_files_exist_and_missing(tmp_path):
    z = tmp_path / "test.zip"
    z.write_bytes(b"PK-fake")
    src, a = _mini(tmp_path, companion_files=[z, tmp_path / "absent.csv"])
    f = a.run()["F_test_data"]
    assert f["files"][0]["exists"] and f["files"][0]["sha256"] == hashlib.sha256(b"PK-fake").hexdigest()
    assert f["files"][1] == {"path": str(tmp_path / "absent.csv"), "exists": False}
    assert "EXIST" in f["status"] and "NOT inspected" in f["status"]


def test_equivalent_copy_hash_comparison(tmp_path):
    src, _ = _mini(tmp_path)
    same, diff = tmp_path / "same.csv", tmp_path / "diff.csv"
    same.write_bytes(src.read_bytes())
    diff.write_bytes(src.read_bytes() + b"\n")
    a = DatasetAuditor(src, tmp_path / "o", grouping_key="essay_id_comp", command="pytest",
                       equivalent_copies=[same, diff, tmp_path / "gone.csv"])
    eq = a.run()["A_provenance_and_structure"]["provenance"]["equivalent_copies"]
    assert [e["sha256_matches_source"] for e in eq] == [True, False, None]


def test_final_hash_check_passes_and_detects_modification(tmp_path):
    src, a = _mini(tmp_path)
    res = a.run()
    chk = res["A_provenance_and_structure"]["provenance"]["final_integrity_check"]
    assert chk["unchanged"] and chk["sha256_before"] == chk["sha256_after"]

    class Tampering(DatasetAuditor):          # simulates the source changing mid-audit
        def audit_test_data(self):
            with open(self.source_path, "ab") as fh:
                fh.write(b"\n")
            return super().audit_test_data()

    src2 = tmp_path / "t.csv"
    write_csv(src2, ROWS[:2])
    res2 = Tampering(src2, tmp_path / "o2", grouping_key="essay_id_comp", command="pytest").run()
    assert res2["validation"]["all_passed"] is False
    assert res2["A_provenance_and_structure"]["provenance"]["final_integrity_check"]["unchanged"] is False


def test_run_id_is_deterministic_and_content_sensitive(tmp_path):
    src, a = _mini(tmp_path)
    r1 = a.run()["run_id"]
    r2 = DatasetAuditor(src, tmp_path / "o", grouping_key="essay_id_comp", command="other").run()["run_id"]
    assert r1 == r2 and len(r1) == 12
    write_csv(src, ROWS[:3])
    assert DatasetAuditor(src, tmp_path / "o", grouping_key="essay_id_comp", command="x").run()["run_id"] != r1


def test_notes_attached_only_when_they_match_the_run(tmp_path):
    _, a = _mini(tmp_path)
    res = a.run()
    rid = res["run_id"]
    notes = tmp_path / "notes.md"
    notes.write_text(f"<!-- applies-to-run: {rid} -->\nMY-INTERPRETATION")
    assert "MY-INTERPRETATION" in render_report(res, notes)
    notes.write_text("<!-- applies-to-run: 000000000000 -->\nSTALE-TEXT")
    out = render_report(res, notes)
    assert "STALE-TEXT" not in out and "Analyst notes NOT attached" in out and rid in out
    notes.write_text("no marker at all\nUNMARKED-TEXT")
    out = render_report(res, notes)
    assert "UNMARKED-TEXT" not in out and "no marker" in out
    assert "No analyst notes file found" in render_report(res, tmp_path / "missing.md")


def test_previous_outputs_are_archived_not_lost(tmp_path):
    results, reports, archive = tmp_path / "results", tmp_path / "reports", tmp_path / "archive"
    results.mkdir(); reports.mkdir()
    (results / "audit_results.json").write_text('{"environment": {"started_utc": "2026-01-02T03:04:05+00:00"}}')
    (results / "conflicts_x.csv").write_text("old-conflicts")
    (reports / "audit_report.md").write_text("OLD REPORT")
    (reports / "analyst_notes.md").write_text("OLD NOTES")
    dest = run_audit.archive_previous(results, reports / "audit_report.md", reports / "analyst_notes.md", archive)
    d = Path(dest)
    assert d.parent == archive and "20260102T030405" in d.name
    assert (d / "audit_report.md").read_text() == "OLD REPORT"
    assert (d / "analyst_notes.md").read_text() == "OLD NOTES"
    assert (d / "conflicts_x.csv").read_text() == "old-conflicts"
    assert not (results / "conflicts_x.csv").exists()                  # stale CSV removed from live results
    assert (reports / "audit_report.md").read_text() == "OLD REPORT"   # live report untouched until rewrite
    dest2 = run_audit.archive_previous(results, reports / "audit_report.md", reports / "analyst_notes.md", archive)
    assert dest2 != dest and d.is_dir()                                 # never overwritten


def test_missing_core_column_blocks(tmp_path):
    src = tmp_path / "s.csv"
    write_csv(src, ROWS[:2])
    import pandas as pd
    pd.read_csv(src, dtype=str).drop(columns=["assignment"]).to_csv(src, index=False)
    with pytest.raises(AuditError, match="assignment"):
        DatasetAuditor(src, tmp_path / "o", command="pytest").run()


def test_nonintegral_offsets_are_counted_not_truncated(tmp_path):
    src = tmp_path / "s.csv"
    write_csv(src, ROWS[:2])
    import pandas as pd
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    df.loc[0, "discourse_start"] = "1.5"
    df.to_csv(src, index=False)
    r = DatasetAuditor(src, tmp_path / "o", grouping_key="essay_id_comp", command="pytest").run()
    d = r["row_semantics"]["discourse_text_vs_full_text"]
    assert d["of_which_nonintegral_offsets"] == 1 and d["unusable_offsets_total"] == 1
    assert d["offset_slice_equals_text"] == 1     # the other row still evaluated normally
