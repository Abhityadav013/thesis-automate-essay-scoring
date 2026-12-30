"""Known-answer tests for the fixed training/validation split (SPLIT-001)."""

import hashlib
import inspect
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from split_development import (DevelopmentSplitter, SplitError, assign_groups, build_groups,  # noqa: E402
                               membership_hash, membership_table, validation_quota)
from verify_split import recorded_raw_hashes, verify  # noqa: E402
from dataset_audit import normalise_whitespace  # noqa: E402

SHA = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731


def make_rows():
    """Synthetic pool: P1/score3 has 10 singleton groups; P1/score4 one lone group;
    P2/score3 has 2 groups, one of them a duplicate PAIR (2 essays); P2/score5 has 3 groups."""
    rows, n = [], 0

    def add(prompt, score, text, key=None):
        nonlocal n
        n += 1
        norm = SHA(normalise_whitespace(text))
        rows.append(dict(essay_id_comp=f"E{n:03d}", full_text=text, holistic_essay_score=str(score), prompt_name=prompt,
                         duplicate_group_key=key or "txt-" + norm[:16], exact_text_sha256=SHA(text), text_norm_sha256=norm))
    for i in range(10):
        add("P1", 3, f"p1 s3 essay number {i}")
    add("P1", 4, "p1 s4 lone essay")
    add("P2", 3, "pair text here")
    add("P2", 3, "pair   text\nhere")                      # whitespace twin -> same group key
    add("P2", 3, "p2 s3 single essay")
    for i in range(3):
        add("P2", 5, f"p2 s5 essay {i}")
    df = pd.DataFrame(rows)
    df["duplicate_group_size"] = df.groupby("duplicate_group_key")["essay_id_comp"].transform("size").astype(str)
    df["n_annotation_records"] = "5"
    return df


def setup(tmp, df=None, spec=True):
    df = make_rows() if df is None else df
    dev = tmp / "development_essays.csv"
    df.to_csv(dev, index=False)
    raw_train, raw_test = tmp / "raw_train.csv", tmp / "raw_test.csv"
    raw_train.write_text("raw train bytes")
    raw_test.write_text("raw test bytes")
    prep = tmp / "preparation_manifest.json"
    prep.write_text(json.dumps({"output": {"sha256": hashlib.sha256(dev.read_bytes()).hexdigest()}, "verification_all_passed": True,
                                "counts": {"essays": len(df)},
                                "source": {"path": str(raw_train), "sha256": hashlib.sha256(raw_train.read_bytes()).hexdigest()}}))
    cc = tmp / "cc.json"
    cc.write_text(json.dumps({"policy_id": "CC-001", "scope": "all development data", "test_membership_changed": False,
                              "source_files": {"train": {"path": str(raw_train), "sha256": "x"},
                                               "test_csv": {"path": str(raw_test), "sha256": hashlib.sha256(raw_test.read_bytes()).hexdigest()}},
                              "entries": [{"partition": "train", "essay_id_comp": "EXCLUDED1", "normalised_text_sha256": "n",
                                           "affected_annotation_rows": 3, "matched_test": {}}]}))
    spec_p = tmp / "spec.md"
    if spec:
        spec_p.write_text("spec")
    return dev, prep, cc, spec_p


def splitter(tmp, dev, prep, cc, spec, seed=42):
    return DevelopmentSplitter(dev, prep, cc, spec, tmp / "splits", seed, "pytest")


# -------------------------------------------------------------- algorithm --
@pytest.mark.parametrize("n,k", [(0, 0), (1, 0), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 2), (10, 2),
                                 (12, 2), (13, 3), (20, 4), (100, 20)])
def test_validation_quota(n, k):
    assert validation_quota(n) == k
    if n >= 2:
        assert 1 <= validation_quota(n) <= n - 1


def test_build_groups_stops_on_inconsistent_group():
    df = make_rows()
    df.loc[df.essay_id_comp == "E012", "holistic_essay_score"] = "4"       # one member of the pair gets another score
    with pytest.raises(SplitError, match="inconsistent prompt or score"):
        build_groups(df)
    df = make_rows()
    df.loc[df.essay_id_comp == "E012", "prompt_name"] = "P9"
    with pytest.raises(SplitError):
        build_groups(df)


def test_assignment_rules_on_known_strata():
    df = make_rows()
    a = assign_groups(build_groups(df), 42).set_index("duplicate_group_key")
    m = membership_table(df, a.reset_index())
    cnt = lambda p, s, sp: len(m[(m.prompt_name == p) & (m.holistic_essay_score == s) & (m.split == sp)])  # noqa: E731
    assert cnt("P1", 3, "validation") == 2 and cnt("P1", 3, "train") == 8        # n=10 -> k=2
    assert cnt("P1", 4, "validation") == 0 and cnt("P1", 4, "train") == 1        # lone group -> train (exception)
    assert m.loc[m.holistic_essay_score == 4, "rare_stratum_exception"].all()
    assert m.loc[(m.prompt_name == "P2") & (m.holistic_essay_score == 3), "stratum_groups"].eq(2).all()
    assert cnt("P2", 3, "validation") in (1, 2) and cnt("P2", 3, "train") in (1, 2)   # 1 group each side (pair = 2 essays)
    assert cnt("P2", 5, "validation") == 1 and cnt("P2", 5, "train") == 2        # n=3 -> k=1
    pair = m[m.duplicate_group_key == df.loc[df.essay_id_comp == "E012", "duplicate_group_key"].iloc[0]]
    assert len(pair) == 2 and pair["split"].nunique() == 1                       # duplicate pair never separated
    assert not m["split"].isna().any() and m["essay_id_comp"].is_unique


def test_deterministic_and_row_order_independent_and_seed_matters():
    df = make_rows()
    h = membership_hash(membership_table(df, assign_groups(build_groups(df), 42)))
    assert h == membership_hash(membership_table(df, assign_groups(build_groups(df), 42)))
    sh = df.sample(frac=1.0, random_state=7)
    assert h == membership_hash(membership_table(sh, assign_groups(build_groups(sh), 42)))
    assert h != membership_hash(membership_table(df, assign_groups(build_groups(df), 43)))   # the seed is actually used


def test_splitter_has_no_test_set_input():
    names = " ".join(inspect.signature(DevelopmentSplitter.__init__).parameters)
    assert "test" not in names


# ------------------------------------------------------------- end to end --
def test_end_to_end_outputs_and_hash_tie(tmp_path):
    dev, prep, cc, spec = setup(tmp_path)
    dev_bytes = dev.read_bytes()
    man = splitter(tmp_path, dev, prep, cc, spec).run()
    assert dev.read_bytes() == dev_bytes                                          # prepared file untouched
    assert man["inputs"]["development_essays"]["sha256"] == hashlib.sha256(dev_bytes).hexdigest()
    assert man["inputs"]["official_test_set"].startswith("not read")
    assert man["seed"] == 42 and man["seed_attempts"] == 1
    assert man["reproducibility"] == {"rerun_identical": True, "row_order_independent": True}
    mem = pd.read_csv(tmp_path / "splits" / "split_membership.csv", dtype=str, na_filter=False)
    assert "full_text" not in mem.columns and len(mem) == 17 and mem.essay_id_comp.is_unique
    assert man["summary"]["train"]["essays"] + man["summary"]["validation"]["essays"] == 17
    assert man["output"]["sha256"] == hashlib.sha256((tmp_path / "splits" / "split_membership.csv").read_bytes()).hexdigest()
    assert len(man["limits"]["rare_stratum_exceptions"]) == 1
    assert man["limits"]["rare_stratum_exceptions"][0]["prompt_name"] == "P1"


def test_refuses_second_run_and_does_not_overwrite(tmp_path):
    dev, prep, cc, spec = setup(tmp_path)
    splitter(tmp_path, dev, prep, cc, spec).run()
    before = (tmp_path / "splits" / "split_membership.csv").read_bytes()
    with pytest.raises(SplitError, match="refusing to re-split"):
        splitter(tmp_path, dev, prep, cc, spec, seed=7).run()
    assert (tmp_path / "splits" / "split_membership.csv").read_bytes() == before


def test_stops_without_writing_when_inputs_are_wrong(tmp_path):
    dev, prep, cc, spec = setup(tmp_path / "a") if (tmp_path / "a").mkdir() is None else None
    with open(dev, "a") as fh:                                                    # prepared file changed after preparation
        fh.write("\n")
    with pytest.raises(SplitError, match="does not match its preparation manifest"):
        splitter(tmp_path / "a", dev, prep, cc, spec).run()
    assert not (tmp_path / "a" / "splits").exists()

    (tmp_path / "b").mkdir()
    bad = make_rows()
    bad.loc[bad.essay_id_comp == "E012", "holistic_essay_score"] = "4"
    dev, prep, cc, spec = setup(tmp_path / "b", bad)
    with pytest.raises(SplitError, match="inconsistent"):
        splitter(tmp_path / "b", dev, prep, cc, spec).run()
    assert not (tmp_path / "b" / "splits" / "split_membership.csv").exists()

    (tmp_path / "c").mkdir()
    withcc = make_rows()
    withcc.loc[0, "essay_id_comp"] = "EXCLUDED1"                                  # CC-001 essay sneaks into the pool
    dev, prep, cc, spec = setup(tmp_path / "c", withcc)
    with pytest.raises(SplitError, match="CC-001"):
        splitter(tmp_path / "c", dev, prep, cc, spec).run()

    (tmp_path / "d").mkdir()
    dev, prep, cc, spec = setup(tmp_path / "d", spec=False)
    with pytest.raises(SplitError, match="specification"):
        splitter(tmp_path / "d", dev, prep, cc, spec).run()


# --------------------------------------------------------------- verifier --
def run_and_verify(tmp, df=None):
    dev, prep, cc, spec = setup(tmp, df)
    splitter(tmp, dev, prep, cc, spec).run()
    return dev, prep, cc


def v(tmp, dev, prep, cc):
    return verify(tmp / "splits", dev, cc, prep, recorded_raw_hashes(prep, cc))


def test_verifier_passes_on_a_correct_split(tmp_path):
    dev, prep, cc = run_and_verify(tmp_path)
    r = v(tmp_path, dev, prep, cc)
    assert r["all_passed"], [k for k, x in r["checks"].items() if not x]
    assert r["counts"]["train_essays"] + r["counts"]["validation_essays"] == 17


def tamper(tmp, mutate):
    p = tmp / "splits" / "split_membership.csv"
    mem = pd.read_csv(p, dtype=str, na_filter=False)
    mutate(mem)
    mem.to_csv(p, index=False)


def failed(r):
    return {k for k, x in r["checks"].items() if not x}


def test_verifier_detects_a_separated_duplicate_pair(tmp_path):
    dev, prep, cc = run_and_verify(tmp_path)
    def mutate(mem):
        i = mem.index[mem.essay_id_comp == "E013"][0]
        mem.loc[i, "split"] = "validation" if mem.loc[i, "split"] == "train" else "train"
    tamper(tmp_path, mutate)
    f = failed(v(tmp_path, dev, prep, cc))
    assert {"duplicate_groups_disjoint", "each_group_on_one_side_with_one_prompt_and_score", "normalised_text_does_not_cross_split"} <= f


def test_verifier_detects_missing_duplicate_and_unknown_ids(tmp_path):
    dev, prep, cc = run_and_verify(tmp_path)
    tamper(tmp_path, lambda mem: mem.drop(index=0, inplace=True))
    assert "every_development_essay_exactly_once" in failed(v(tmp_path, dev, prep, cc))
    (tmp_path / "x").mkdir()
    dev, prep, cc = run_and_verify(tmp_path / "x")
    def dup(mem):
        mem.loc[len(mem)] = mem.iloc[0]
    tamper(tmp_path / "x", dup)
    assert "every_development_essay_exactly_once" in failed(v(tmp_path / "x", dev, prep, cc))


def test_verifier_detects_cc001_essay_and_quota_violation(tmp_path):
    dev, prep, cc = run_and_verify(tmp_path)
    tamper(tmp_path, lambda mem: mem.__setitem__("essay_id_comp", mem["essay_id_comp"].where(mem.index != 0, "EXCLUDED1")))
    f = failed(v(tmp_path, dev, prep, cc))
    assert "cc001_essay_absent_from_both_sides" in f
    (tmp_path / "q").mkdir()
    dev, prep, cc = run_and_verify(tmp_path / "q")
    def all_train(mem):
        mem["split"] = "train"
    tamper(tmp_path / "q", all_train)
    f = failed(v(tmp_path / "q", dev, prep, cc))
    assert {"quota_rule_holds_in_every_stratum", "rerun_reproduces_saved_membership", "membership_csv_hash_matches_manifest"} <= f


def test_verifier_detects_text_crossing_when_group_keys_are_inconsistent(tmp_path):
    df = make_rows()
    twin = df.index[df.essay_id_comp == "E012"][0]
    df.loc[twin, "duplicate_group_key"] = "txt-different-key"                      # E012/E013 share normalised text but not a key
    df.loc[twin, "duplicate_group_size"] = "1"
    dev, prep, cc = run_and_verify(tmp_path, df)
    assert "group_key_consistent_with_normalised_text" in failed(v(tmp_path, dev, prep, cc))   # inconsistency always detected
    def force_cross(mem):                                                         # put the twins on different sides
        mem.loc[mem.essay_id_comp == "E012", "split"] = "train"
        mem.loc[mem.essay_id_comp == "E013", "split"] = "validation"
    tamper(tmp_path, force_cross)
    f = failed(v(tmp_path, dev, prep, cc))
    assert "normalised_text_does_not_cross_split" in f and "exact_text_does_not_cross_split" not in f


def test_verifier_detects_changed_prepared_or_raw_files(tmp_path):
    dev, prep, cc = run_and_verify(tmp_path)
    (tmp_path / "raw_test.csv").write_text("changed")
    assert "raw_files_byte_identical_to_recorded_hashes" in failed(v(tmp_path, dev, prep, cc))
    (tmp_path / "y").mkdir()
    dev, prep, cc = run_and_verify(tmp_path / "y")
    with open(dev, "a") as fh:
        fh.write("\n")
    assert "prepared_file_matches_recorded_hashes" in failed(v(tmp_path / "y", dev, prep, cc))
