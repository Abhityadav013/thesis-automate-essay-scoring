"""Synthetic tests of the FINAL-EVAL-001 data loaders and guards (no real data, no test-set data)."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import final_eval_data as fd  # noqa: E402
from final_eval_data import FinalEvalError  # noqa: E402

HEADER = ["essay_id", "essay_id_comp", "competition_set", "full_text", "holistic_essay_score", "prompt_name"]


def write_csv(path, rows, header=HEADER):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def make_rows(n_essays=5, per=3, scores=None, texts=None):
    rows = []
    for i in range(n_essays):
        sc = (scores or {}).get(i, str(1 + i % 6))
        for r in range(per):
            rows.append([f"E{i}", f"ID{i:03d}", "x", (texts or {}).get(i, f"essay number {i} words words"), sc, "P1" if i % 2 else "P2"])
    return rows


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_pre_label_loader_refuses_score_and_other_columns(tmp_path):
    p = tmp_path / "t.csv"
    write_csv(p, make_rows())
    df = fd.read_pre_label(p)
    assert list(df.columns) == list(fd.PRE_LABEL_COLUMNS) or set(df.columns) == set(fd.PRE_LABEL_COLUMNS)
    assert "holistic_essay_score" not in df.columns
    for bad in (("essay_id_comp", "holistic_essay_score"), ("essay_id_comp", "competition_set")):
        with pytest.raises(FinalEvalError, match="not allowed before the prediction freeze"):
            fd.read_pre_label(p, usecols=bad)


def test_bytes_and_header_checks(tmp_path):
    t, tr = tmp_path / "test.csv", tmp_path / "train.csv"
    write_csv(t, make_rows())
    write_csv(tr, make_rows())
    ok = fd.check_bytes_and_header(t, tr, sha(t), t.stat().st_size)
    assert ok["header_equals_training_header"]
    with pytest.raises(FinalEvalError, match="SHA-256"):
        fd.check_bytes_and_header(t, tr, "0" * 64, t.stat().st_size)
    with pytest.raises(FinalEvalError, match="size"):
        fd.check_bytes_and_header(t, tr, sha(t), 1)
    write_csv(tr, make_rows(), header=HEADER[:-1] + ["other"])
    with pytest.raises(FinalEvalError, match="header differs"):
        fd.check_bytes_and_header(t, tr, sha(t), t.stat().st_size)


def test_essay_table_checks_consistency_counts_and_groups(tmp_path):
    p = tmp_path / "t.csv"
    write_csv(p, make_rows(5, 3, texts={4: "essay number 0 words words"}))     # essay 4 duplicates essay 0's text
    df = fd.read_pre_label(p)
    tbl, facts = fd.build_essay_table(df, expect_records=15, expect_essays=5)
    assert facts["essays"] == 5 and facts["max_group_size"] == 2 and facts["groups"] == 4 and "holistic_essay_score" not in tbl.columns
    with pytest.raises(FinalEvalError, match="records, expected"):
        fd.build_essay_table(df, expect_records=14, expect_essays=5)
    bad = df.copy()
    bad.loc[0, "full_text"] = "different text"                               # records of one essay disagree
    with pytest.raises(FinalEvalError, match="disagreeing full_text"):
        fd.build_essay_table(bad, expect_records=15, expect_essays=5)
    blank = df.copy()
    blank.loc[3, "full_text"] = " "
    with pytest.raises(FinalEvalError):
        fd.build_essay_table(blank, expect_records=15, expect_essays=5)


def test_overlap_and_known_match_reporting():
    test = pd.DataFrame({"essay_id_comp": ["A", "B", "C"], "exact_text_sha256": ["e1", "e2", "e3"], "text_norm_sha256": ["n1", "n2", "n3"]})
    dev = pd.DataFrame({"essay_id_comp": ["X", "Y"], "exact_text_sha256": ["x1", "y1"], "text_norm_sha256": ["x", "y"]})
    known = {"normalised_text_sha256": "n2", "exact_text_sha256": "e2", "test_essay_id_comp": "B", "train_essay_id_comp": "RAW"}
    ok = fd.overlap_with_development(test, dev, known)
    assert not ok["overlap_with_development_pool"] and ok["known_cc001_match"]["matches_expectation"] and ok["known_cc001_match"]["exact_hash_equals_manifest"]
    dev2 = pd.DataFrame({"essay_id_comp": ["X", "C"], "exact_text_sha256": ["x1", "e3"], "text_norm_sha256": ["x", "n3"]})
    bad = fd.overlap_with_development(test, dev2, known)
    assert bad["overlap_with_development_pool"] and bad["counts"]["id"] == 1 and bad["counts"]["exact_text"] == 1 and bad["counts"]["normalised_text"] == 1
    off = fd.overlap_with_development(test, dev, {**known, "test_essay_id_comp": "A"})
    assert not off["known_cc001_match"]["matches_expectation"]


def freeze_setup(tmp_path, ids):
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "s_test_predictions.csv").write_text("essay_id_comp,prediction_raw\n" + "".join(f"{i},3.0\n" for i in ids))
    fr = tmp_path / "freeze.json"
    fr.write_text(json.dumps({"created_utc": "2026-10-22T00:00:00+00:00", "prediction_sha256": {"s_test_predictions.csv": sha(pred / "s_test_predictions.csv")}}))
    return fr, pred


def test_label_loader_needs_a_matching_freeze_record(tmp_path):
    t = tmp_path / "test.csv"
    write_csv(t, make_rows())
    ids = [f"ID{i:03d}" for i in range(5)]
    with pytest.raises(FinalEvalError, match="no prediction freeze record"):
        fd.read_labels(t, tmp_path / "missing.json", tmp_path, ids)
    fr, pred = freeze_setup(tmp_path, ids)
    lab, facts = fd.read_labels(t, fr, pred, ids)
    assert list(lab["true_score"]) == [1, 2, 3, 4, 5] and facts["columns_loaded"] == ["essay_id_comp", "holistic_essay_score"]
    (pred / "s_test_predictions.csv").write_text("changed\n")                  # a prediction file altered after the freeze
    with pytest.raises(FinalEvalError, match="differs from the freeze record"):
        fd.read_labels(t, fr, pred, ids)


def test_label_loader_never_picks_an_arbitrary_row_and_validates_scores(tmp_path):
    ids = [f"ID{i:03d}" for i in range(5)]
    fr, pred = freeze_setup(tmp_path, ids)
    t = tmp_path / "test.csv"
    rows = make_rows()
    rows[1][4] = "5"                                                            # one record of essay 0 disagrees with the others
    write_csv(t, rows)
    with pytest.raises(FinalEvalError, match="disagreeing scores"):
        fd.read_labels(t, fr, pred, ids)
    for bad, why in (("", "missing"), ("3.5", "non_integer"), ("7", "out_of_range"), ("abc", "non_numeric")):
        write_csv(t, make_rows(scores={2: bad}))
        with pytest.raises(FinalEvalError, match=why):
            fd.read_labels(t, fr, pred, ids)
    write_csv(t, make_rows(scores={2: "4.0"}))                                  # integer-valued text is accepted, like the development pool
    lab, _ = fd.read_labels(t, fr, pred, ids)
    assert list(lab["true_score"])[2] == 4
    with pytest.raises(FinalEvalError, match="differ from the prediction essays"):
        fd.read_labels(t, fr, pred, ids + ["ZZZ"])


def test_prompt_composition_reports_observed_prompts_only():
    t = pd.DataFrame({"prompt_name": ["P1", "P1", "P2", "NEW"]})
    c = fd.prompt_composition(t, ["P1", "P2", "P3"])
    assert c["counts"] == {"P1": 2, "P2": 1, "NEW": 1} and c["prompts_not_in_development_pool"] == ["NEW"] and "unseen prompts" in c["note"]
