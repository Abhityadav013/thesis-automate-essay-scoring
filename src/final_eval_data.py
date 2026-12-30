"""FINAL-EVAL-001 data stages: label-free test preparation (stage A) and the guarded label loader (stage E).

Safeguards (amendment A1, point 4): the pre-label loader refuses any request that includes a score column; the label loader refuses to run unless a prediction
freeze record exists and matches the prediction files. These make early label access unlikely and leave a record; they are not proof of historical non-access.
Nothing here selects, tunes or drops essays: every failed check raises FinalEvalError and the evaluation stops.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataset_audit import count_words, normalise_whitespace, sha256_of_file
from prepare_training import assign_duplicate_groups, validate_score

PROJECT = Path(__file__).resolve().parent.parent
KEY = "essay_id_comp"
PRE_LABEL_COLUMNS = ("essay_id", "essay_id_comp", "full_text", "prompt_name")          # the only columns the stage-A loader may request
LABEL_COLUMNS = ("essay_id_comp", "holistic_essay_score")
SCORE_COLUMN = "holistic_essay_score"
EXPECTED_RECORDS, EXPECTED_ESSAYS = 112117, 10402                                       # recorded by the earlier partition-integrity check
REQUIRED_HEADER = ("essay_id", "essay_id_comp", "full_text", "holistic_essay_score", "prompt_name")


class FinalEvalError(RuntimeError):
    """A pre-test check failed: the evaluation stops for review (nothing is repaired or dropped)."""


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_header(path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


def check_bytes_and_header(test_csv, train_csv, recorded_sha256, recorded_size) -> dict:
    """Byte-level integrity (not evaluation) and schema: size and SHA-256 equal the audit record; header equals the training file's and has the needed columns."""
    p = Path(test_csv)
    size = p.stat().st_size
    if size != recorded_size:
        raise FinalEvalError(f"test file size {size} differs from the recorded {recorded_size}")
    got = sha256_of_file(p)
    if got != recorded_sha256:
        raise FinalEvalError("test file SHA-256 differs from the audit record")
    h, ht = read_header(p), read_header(train_csv)
    if h != ht:
        raise FinalEvalError("test header differs from the training header")
    missing = [c for c in REQUIRED_HEADER if c not in h]
    if missing:
        raise FinalEvalError(f"required columns missing: {missing}")
    return {"sha256": got, "size_bytes": size, "n_columns": len(h), "header_equals_training_header": True}


def read_pre_label(path, usecols=PRE_LABEL_COLUMNS) -> pd.DataFrame:
    """Allow-listed columns only; a request for the score column (or any column outside the allow-list) raises."""
    bad = [c for c in usecols if c not in PRE_LABEL_COLUMNS]
    if bad:
        raise FinalEvalError(f"column(s) {bad} are not allowed before the prediction freeze")
    return pd.read_csv(path, usecols=list(usecols), dtype=str, na_filter=False, encoding="utf-8")


def build_essay_table(df: pd.DataFrame, expect_records=EXPECTED_RECORDS, expect_essays=EXPECTED_ESSAYS) -> tuple[pd.DataFrame, dict]:
    """One row per essay_id_comp from the record-level frame: consistency of id/text/prompt across records, hashes, word count, duplicate groups. No label involved."""
    if len(df) != expect_records:
        raise FinalEvalError(f"{len(df)} records, expected {expect_records}")
    if (df[KEY].str.strip() == "").any() or (df["full_text"].str.strip() == "").any():
        raise FinalEvalError("blank essay id or blank text")
    g = df.groupby(KEY, sort=False)
    for c in ("essay_id", "full_text", "prompt_name"):
        bad = int((g[c].nunique() > 1).sum())
        if bad:
            raise FinalEvalError(f"{bad} essays have disagreeing {c} across their records")
    first = g.head(1).reset_index(drop=True)
    size = g.size().reindex(first[KEY]).to_numpy()
    if len(first) != expect_essays:
        raise FinalEvalError(f"{len(first)} essays, expected {expect_essays}")
    text = first["full_text"]
    out = pd.DataFrame({KEY: first[KEY], "essay_id": first["essay_id"], "prompt_name": first["prompt_name"], "full_text": text,
                        "n_records": size, "computed_word_count": text.map(count_words),
                        "exact_text_sha256": text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()),
                        "text_norm_sha256": text.map(lambda s: hashlib.sha256(normalise_whitespace(s).encode("utf-8")).hexdigest())})
    grp = assign_duplicate_groups(out["text_norm_sha256"])
    out["duplicate_group_key"] = grp["duplicate_group_key"].to_numpy()
    out["duplicate_group_size"] = grp["duplicate_group_size"].to_numpy()
    facts = {"records": int(len(df)), "essays": int(len(out)), "records_per_essay_min": int(size.min()), "records_per_essay_max": int(size.max()),
             "groups": int(out["duplicate_group_key"].nunique()), "max_group_size": int(out["duplicate_group_size"].max()),
             "words_min": int(out["computed_word_count"].min()), "words_max": int(out["computed_word_count"].max())}
    return out, facts


def overlap_with_development(test: pd.DataFrame, dev: pd.DataFrame, known: dict | None = None) -> dict:
    """Overlap of test essays with the POST-EXCLUSION development pool (expected zero on id, exact text and normalised text), and the separately documented
    known match to the original raw-training essay excluded by CC-001."""
    res = {"id": sorted(set(test[KEY]) & set(dev[KEY])), "exact_text": sorted(set(test["exact_text_sha256"]) & set(dev["exact_text_sha256"])),
           "normalised_text": sorted(set(test["text_norm_sha256"]) & set(dev["text_norm_sha256"]))}
    res["counts"] = {k: len(v) for k, v in res.items() if isinstance(v, list)}
    res["overlap_with_development_pool"] = any(res["counts"].values())
    if known:
        hit = test[test["text_norm_sha256"] == known["normalised_text_sha256"]]
        res["known_cc001_match"] = {"test_essays_with_the_excluded_text": list(hit[KEY]), "expected": known["test_essay_id_comp"],
                                    "exact_hash_equals_manifest": bool((hit["exact_text_sha256"] == known["exact_text_sha256"]).all()) if len(hit) else False,
                                    "matches_expectation": list(hit[KEY]) == [known["test_essay_id_comp"]], "excluded_training_essay": known["train_essay_id_comp"],
                                    "status": "documented separately; retained in the test set (owner decision 3)"}
    return res


def prompt_composition(test: pd.DataFrame, dev_prompts) -> dict:
    counts = test["prompt_name"].value_counts()
    dev = set(dev_prompts)
    return {"n_prompts": int(len(counts)), "counts": {str(k): int(v) for k, v in counts.items()},
            "prompts_not_in_development_pool": sorted(str(k) for k in counts.index if k not in dev),
            "note": "bootstrap prompt proportions vary only among these observed prompts; this does not estimate generalisation to unseen prompts"}


def freeze_matches(freeze_record_path, prediction_dir) -> dict:
    """The label loader's gate: the freeze record exists and every listed prediction file still has its recorded SHA-256."""
    p = Path(freeze_record_path)
    if not p.is_file():
        raise FinalEvalError("no prediction freeze record: labels may not be read")
    rec = json.loads(p.read_text())
    for name, h in rec["prediction_sha256"].items():
        f = Path(prediction_dir) / name
        if not f.is_file() or sha256_of_file(f) != h:
            raise FinalEvalError(f"prediction file {name} is missing or differs from the freeze record")
    return rec


def read_labels(path, freeze_record_path, prediction_dir, expected_ids) -> tuple[pd.DataFrame, dict]:
    """Essay-level labels, loaded only after the freeze check. Every record of an essay must carry the same valid score: disagreement, blank, non-integer or
    out-of-range stops the evaluation; no row's score is picked arbitrarily and nothing is dropped. Returns (frame[id, true_score], facts)."""
    rec = freeze_matches(freeze_record_path, prediction_dir)
    raw = pd.read_csv(path, usecols=list(LABEL_COLUMNS), dtype=str, na_filter=False, encoding="utf-8")
    g = raw.groupby(KEY, sort=False)[SCORE_COLUMN]
    disagree = int((g.nunique() > 1).sum())
    if disagree:
        raise FinalEvalError(f"{disagree} essays have disagreeing scores across their annotation records; nothing is selected arbitrarily")
    per = g.first()
    scores, reasons = {}, {}
    for v in per.unique():
        s, why = validate_score(v)
        scores[v] = s
        if why:
            reasons[why] = reasons.get(why, 0) + int((per == v).sum())
    if reasons:
        raise FinalEvalError(f"invalid scores (essay counts by reason): {reasons}")
    out = pd.DataFrame({KEY: per.index, "true_score": per.map(scores).astype(int).to_numpy()})
    if set(out[KEY]) != set(expected_ids) or len(out) != len(set(expected_ids)):
        raise FinalEvalError("label essays differ from the prediction essays")
    facts = {"records_read": int(len(raw)), "essays": int(len(out)), "essays_with_all_records_in_agreement": int(len(out)), "freeze_record_utc": rec.get("created_utc"),
             "labels_loaded_utc": utc(), "columns_loaded": list(LABEL_COLUMNS)}
    return out, facts
