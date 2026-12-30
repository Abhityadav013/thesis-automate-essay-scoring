"""Prepare a one-record-per-essay training table (no features, no splits).

Research purpose: the raw file has one row per annotation, with the essay
repeated on each row. A learning experiment needs exactly one record per
essay. This module builds that table *without altering any original value*,
after proving that the repeated fields agree and that the training essays do
not overlap the official test partition.

Hard rules
  * Refuses to run unless the partition-integrity report says
    ``clear_to_prepare`` AND was produced from the same training bytes.
  * Never drops, merges or rewrites an essay. Any inconsistency or invalid
    score aborts the export with a clear message.
  * Demographic fields and gold discourse annotations are not carried over.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataset_audit import (DatasetAuditor, count_words, normalise_whitespace, sha256_of_file, to_python)
from exclusions import excluded_ids, load_manifest

KEY = "essay_id_comp"
# Fields that must hold one value per essay before one is chosen as "the" value.
CONSISTENCY_FIELDS = ("essay_id", "full_text", "holistic_essay_score", "prompt_name",
                      "assignment", "task", "source_text", "essay_word_count")
OUTPUT_COLUMNS = ("essay_id_comp", "essay_id", "full_text", "holistic_essay_score", "prompt_name",
                  "assignment", "task", "source_text", "essay_word_count_supplied", "computed_word_count",
                  "n_annotation_records", "source_first_record_ref", "source_first_start_line",
                  "source_record_refs", "exact_text_sha256", "text_norm_sha256",
                  "duplicate_group_key", "duplicate_group_size")
# Source columns deliberately NOT carried into the prepared table.
EXCLUDED_NOTE = ("Demographic/student fields (gender, grade_level, ell_status, race_ethnicity, "
                 "economically_disadvantaged, student_disability_status), provider, competition_set, and all "
                 "discourse/hierarchical annotation columns are excluded: they are not predictive inputs for this task.")
SCORE_MIN, SCORE_MAX = 1, 6
_INT_LIKE = re.compile(r"^[+-]?\d+(\.0+)?$")


class PreparationError(RuntimeError):
    """Preparation stopped; nothing was exported."""


def validate_score(raw: str):
    """Return ``(score, None)`` or ``(None, reason)`` for one raw score string.

    Accepts integer-valued text such as "4" or "4.0"; rejects blank, non-numeric,
    non-integer ("3.5") and out-of-range values. The 1-6 bounds are the range
    this project has chosen to validate against; they were observed in the data
    and described by secondary sources, but the provider's rubric PDFs were not
    machine-readable here (see docs/source_documentation.md).
    """
    v = raw.strip()
    if v == "":
        return None, "missing"
    try:
        f = float(v)
    except ValueError:
        return None, "non_numeric"
    if not f.is_integer() or not _INT_LIKE.match(v):
        return None, "non_integer"
    n = int(f)
    if not SCORE_MIN <= n <= SCORE_MAX:
        return None, "out_of_range"
    return n, None


def find_inconsistent_attributes(df: pd.DataFrame, key: str = KEY, fields=CONSISTENCY_FIELDS) -> dict:
    """Per field: how many ``key`` groups hold more than one distinct raw value.

    Independent of the audit's implementation (plain pandas ``nunique``), so
    agreement between the two is a genuine cross-check. Blank is a value, so
    a group mixing blank and non-blank counts as inconsistent.
    """
    g = df.groupby(key, sort=False)
    return {f: int((g[f].nunique() > 1).sum()) for f in fields}


def assign_duplicate_groups(norm_hashes: pd.Series) -> pd.DataFrame:
    """Deterministic duplicate-group key from whitespace-normalised text hashes.

    Essays with the same normalised text share the key ``txt-<first 16 hex>``;
    all others get a key of their own. Group size is returned too. No essay is
    removed: the key only tells later code which essays must stay together.
    """
    keys = "txt-" + norm_hashes.str[:16]
    return pd.DataFrame({"duplicate_group_key": keys, "duplicate_group_size": keys.map(keys.value_counts())})


class TrainingEssayPreparer:
    """Builds and verifies the essay-level training table."""

    def __init__(self, train_path, integrity_json, audit_json, out_dir, report_path, command=None,
                 exclusion_manifest=None):
        self.exclusion_manifest = Path(exclusion_manifest) if exclusion_manifest else None
        self.train_path = Path(train_path)
        self.integrity_json, self.audit_json = Path(integrity_json), Path(audit_json)
        self.out_dir, self.report_path = Path(out_dir), Path(report_path)
        self.command = command or " ".join(sys.argv)

    def check_gate(self) -> dict:
        """Stop unless the integrity report allows preparation for these exact bytes."""
        if not self.integrity_json.is_file():
            raise PreparationError(f"Integrity report missing: {self.integrity_json}. Run the integrity check first.")
        integ = json.loads(self.integrity_json.read_text(encoding="utf-8"))
        if not integ.get("clear_to_prepare"):
            raise PreparationError("Integrity report does not clear preparation: " + "; ".join(integ.get("blocking_reasons", [])))
        ex = integ.get("exclusion")
        if ex and not self.exclusion_manifest:
            raise PreparationError("The integrity report is clear only under an explicit exclusion policy; "
                                   "supply that manifest with --exclusion-manifest.")
        if self.exclusion_manifest:
            if not ex or not ex.get("verified"):
                raise PreparationError("An exclusion manifest was given but the integrity report did not verify it.")
            if load_manifest(self.exclusion_manifest)["_sha256"] != ex["manifest_sha256"]:
                raise PreparationError("Exclusion manifest differs from the one the integrity report verified.")
        current = sha256_of_file(self.train_path)
        if current != integ["files"]["train"]["sha256"]:
            raise PreparationError("Training file differs from the one the integrity report examined; rerun the check.")
        return integ

    def load_source(self) -> DatasetAuditor:
        """Strict parse (second record-level parse + pandas) reusing the audited loader."""
        a = DatasetAuditor(self.train_path, self.out_dir, command=self.command)
        a.audit_provenance()
        a.detect_delimiter()
        parsed = a.parse_structure()
        a.load_dataframe()
        if parsed["records_with_wrong_field_count"] or parsed["csv_errors"]:
            raise PreparationError("Malformed records exist in the training file; resolve before preparing.")
        if parsed["data_records_csv_module"] != len(a.df):
            raise PreparationError("Record count differs between csv module and pandas.")
        return a

    def build_table(self, a: DatasetAuditor, exclude_ids=frozenset()):
        """One validated record per ``essay_id_comp`` (original values only).

        Consistency and score validation run on EVERY essay first (the
        excluded ones included, so nothing is hidden). Only then are the
        explicitly excluded essays removed, and duplicate groups are assigned
        within the remaining development pool. Returns ``(table, excluded)``.
        """
        df = a.df
        if (df[KEY].str.strip() == "").any():
            raise PreparationError(f"Blank {KEY} values exist; cannot form essay records.")
        bad = {k: v for k, v in find_inconsistent_attributes(df).items() if v}
        if bad:
            raise PreparationError(f"Essay-level fields disagree within {KEY} groups: {bad}. Nothing exported.")
        df = df.assign(_pos=range(len(df)))
        grp = df.groupby(KEY, sort=False)
        first = grp["_pos"].first()
        size = grp.size()
        refs = grp["_pos"].apply(lambda s: ";".join(str(i + 1) for i in s))
        rep = df.iloc[first.to_numpy()].set_index(KEY)
        scores, reasons = {}, {}
        for raw in rep["holistic_essay_score"].unique():
            val, why = validate_score(raw)
            scores[raw] = val
            if why:
                reasons[why] = reasons.get(why, 0) + int((rep["holistic_essay_score"] == raw).sum())
        if reasons:
            raise PreparationError(f"Invalid holistic scores (essay counts by reason): {reasons}. Nothing exported.")
        text = rep["full_text"]
        norm = text.map(lambda s: hashlib.sha256(normalise_whitespace(s).encode("utf-8")).hexdigest())
        out = pd.DataFrame({
            "essay_id_comp": rep.index, "essay_id": rep["essay_id"].to_numpy(), "full_text": text.to_numpy(),
            "holistic_essay_score": rep["holistic_essay_score"].map(scores).astype(int).to_numpy(),
            "prompt_name": rep["prompt_name"].to_numpy(), "assignment": rep["assignment"].to_numpy(),
            "task": rep["task"].to_numpy(), "source_text": rep["source_text"].to_numpy(),
            "essay_word_count_supplied": rep["essay_word_count"].to_numpy(),
            "computed_word_count": text.map(count_words).to_numpy(),
            "n_annotation_records": size.reindex(rep.index).to_numpy(),
            "source_first_record_ref": (first.to_numpy() + 1),
            "source_first_start_line": [a.start_lines[i] for i in first.to_numpy()],
            "source_record_refs": refs.reindex(rep.index).to_numpy(),
            "exact_text_sha256": text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()).to_numpy(),
            "text_norm_sha256": norm.to_numpy(),
        })
        excluded = out[out["essay_id_comp"].isin(exclude_ids)]
        if len(excluded) != len(exclude_ids):
            raise PreparationError("Excluded essay id(s) not found in the training file: "
                                   f"{sorted(set(exclude_ids) - set(excluded['essay_id_comp']))}")
        out = out[~out["essay_id_comp"].isin(exclude_ids)].reset_index(drop=True)
        dup = assign_duplicate_groups(out["text_norm_sha256"])
        out["duplicate_group_key"] = dup["duplicate_group_key"].to_numpy()
        out["duplicate_group_size"] = dup["duplicate_group_size"].to_numpy()
        excluded = excluded.copy()
        return out, excluded

    def run(self) -> dict:
        started = datetime.now(timezone.utc)
        integ = self.check_gate()
        manifest_in = load_manifest(self.exclusion_manifest) if self.exclusion_manifest else None
        excl_ids = excluded_ids(manifest_in) if manifest_in else frozenset()
        a = self.load_source()
        table, excluded = self.build_table(a, excl_ids)
        table = table[list(OUTPUT_COLUMNS)]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.out_dir / "development_essays.csv"
        table.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n", encoding="utf-8")

        back = pd.read_csv(out_path, dtype=str, na_filter=False, encoding="utf-8")
        src_first = a.df.groupby(KEY, sort=False).first()
        audit = json.loads(self.audit_json.read_text(encoding="utf-8"))
        C, D = audit["C_labels_and_context"], audit["D_answer_length"]
        dist = back["holistic_essay_score"].value_counts().sort_index().to_dict()
        ex_scores = excluded["holistic_essay_score"].astype(int).value_counts().to_dict()
        expected_dist = {k: v - ex_scores.get(int(k), 0) for k, v in C["essay_level_score_distribution"].items()}
        expected_dist = {k: v for k, v in expected_dist.items() if v}
        n_before = C["essays_total"]
        ex_words_sum = int(excluded["computed_word_count"].sum())
        mean_expected = (D["overall"]["mean"] * n_before - ex_words_sum) / (n_before - len(excluded))
        excluded_refs = sorted(int(x) for s_ in excluded["source_record_refs"] for x in s_.split(";"))
        all_refs = sorted(int(x) for s_ in table["source_record_refs"] for x in s_.split(";"))
        checks = {
            "readback_rows_equal_table_rows": len(back) == len(table),
            "full_text_identical_to_source_for_every_essay": bool(
                (back.set_index(KEY)["full_text"] == src_first["full_text"].reindex(back[KEY]).to_numpy()).all()),
            "essay_id_strings_identical_to_source": bool(
                (back.set_index(KEY)["essay_id"] == src_first["essay_id"].reindex(back[KEY]).to_numpy()).all()),
            "annotation_records_sum_equals_source_rows_minus_excluded": int(table["n_annotation_records"].sum()) == len(a.df) - int(excluded["n_annotation_records"].sum()),
            "essay_count_equals_audit_minus_excluded": len(table) == C["essays_total"] - len(excluded) and C["essays_total"] == C["essays_consistent"],
            "source_rows_equal_audit": len(a.df) == audit["A_provenance_and_structure"]["provenance"]["row_count_pandas"],
            "source_sha_equals_audit": a._source_sha == audit["A_provenance_and_structure"]["provenance"]["sha256"],
            "score_distribution_equals_audit_minus_excluded": {str(k): int(v) for k, v in dist.items()} == expected_dist,
            "computed_word_count_stats_consistent_with_audit": (
                int(table["computed_word_count"].min()) >= int(D["overall"]["min"])
                and int(table["computed_word_count"].max()) <= int(D["overall"]["max"])
                and abs(float(table["computed_word_count"].mean()) - mean_expected) < 0.01),
            "record_ref_lists_cover_every_non_excluded_row_once": all_refs == sorted(set(range(1, len(a.df) + 1)) - set(excluded_refs)),
            "excluded_essays_absent_from_output": not set(excl_ids) & set(table[KEY]),
            "excluded_rows_equal_manifest": (not manifest_in) or int(excluded["n_annotation_records"].sum()) == sum(e["affected_annotation_rows"] for e in manifest_in["entries"]),
        }
        sha_after = sha256_of_file(self.train_path)
        checks["source_unchanged_after_preparation"] = sha_after == a._source_sha
        dup_groups = table[table["duplicate_group_size"] > 1]
        manifest = {
            "command": self.command, "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": {"python": sys.version.split()[0], "pandas": pd.__version__},
            "source": {"path": str(self.train_path), "sha256": a._source_sha, "records": int(len(a.df))},
            "integrity_report": {"path": str(self.integrity_json), "sha256": sha256_of_file(self.integrity_json),
                                 "clear_to_prepare": integ["clear_to_prepare"]},
            "audit_results": {"path": str(self.audit_json), "sha256": sha256_of_file(self.audit_json),
                              "run_id": audit.get("run_id")},
            "output": {"path": str(out_path), "sha256": sha256_of_file(out_path), "size_bytes": out_path.stat().st_size,
                       "columns": list(OUTPUT_COLUMNS), "encoding": "utf-8", "quoting": "all fields quoted; read with dtype=str"},
            "counts": {"essays": int(len(table)), "annotation_records": int(table["n_annotation_records"].sum()),
                       "source_file_records": int(len(a.df)),
                       "score_distribution": {str(k): int(v) for k, v in dist.items()},
                       "duplicate_groups_size_gt_1": int(dup_groups["duplicate_group_key"].nunique()),
                       "essays_in_duplicate_groups": int(len(dup_groups))},
            "duplicate_groups": [{"duplicate_group_key": k, "essay_id_comp": g[KEY].tolist(),
                                  "source_first_record_refs": g["source_first_record_ref"].tolist()}
                                 for k, g in dup_groups.groupby("duplicate_group_key")],
            "exclusion": ({"policy_id": manifest_in["policy_id"], "manifest_path": manifest_in["_path"],
                           "manifest_sha256": manifest_in["_sha256"], "scope": manifest_in["scope"],
                           "essays_excluded": sorted(excl_ids), "annotation_rows_excluded": int(excluded["n_annotation_records"].sum())}
                          if manifest_in else None),
            "counts_before_after": {
                "essays": {"before_exclusion": int(C["essays_total"]), "after_exclusion": int(len(table))},
                "annotation_records": {"before_exclusion": int(len(a.df)), "after_exclusion": int(table["n_annotation_records"].sum())},
                "score_distribution_before": C["essay_level_score_distribution"],
                "score_distribution_after": {str(k): int(v) for k, v in dist.items()},
                "computed_word_count_mean_before": D["overall"]["mean"],
                "computed_word_count_mean_after": round(float(table["computed_word_count"].mean()), 3)},
            "excluded_source_columns_note": EXCLUDED_NOTE,
            "purpose": "Development pool (contamination-controlled): to be split into training/validation later. Not yet split.",
            "rules": {"key": KEY, "score_validation": f"integer in [{SCORE_MIN},{SCORE_MAX}], else abort",
                      "word_count": "computed_word_count = len(full_text.split()); supplied value preserved separately",
                      "duplicate_group_key": "txt- + first 16 hex of SHA-256(whitespace-normalised text); pairs must stay together in any future split"},
            "verification": checks, "verification_all_passed": all(checks.values()),
        }
        manifest = to_python(manifest)
        (self.out_dir / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(render_preparation_report(manifest), encoding="utf-8")
        return manifest


def render_preparation_report(m: dict) -> str:
    """Short Markdown summary of the manifest (no essay text)."""
    c = m["counts"]
    L = ["# Development-pool preparation report", "",
         f"Command: `{m['command']}`  ", f"Started/finished (UTC): {m['started_utc']} / {m['finished_utc']}", "",
         "No validation split, features or models were created.", "",
         "## Sources and output", "",
         f"- Source: `{m['source']['path']}` (SHA-256 `{m['source']['sha256']}`, {m['source']['records']:,} records)",
         f"- Integrity gate: `{m['integrity_report']['path']}` clear_to_prepare = {m['integrity_report']['clear_to_prepare']}",
         f"- Audit used for agreement checks: run `{m['audit_results']['run_id']}`",
         f"- Output: `{m['output']['path']}` ({m['output']['size_bytes']:,} bytes, SHA-256 `{m['output']['sha256']}`)", "",
         "## Counts", "", f"- Essays in the prepared pool: {c['essays']:,}; annotation records they represent: {c['annotation_records']:,} (source file holds {c['source_file_records']:,})",
         f"- Score distribution: {c['score_distribution']}",
         f"- Duplicate groups (size > 1): {c['duplicate_groups_size_gt_1']} covering {c['essays_in_duplicate_groups']} essays", ""]
    for g in m["duplicate_groups"]:
        L.append(f"  - `{g['duplicate_group_key']}`: {g['essay_id_comp']} (first records {g['source_first_record_refs']})")
    if m.get("exclusion"):
        x, b = m["exclusion"], m["counts_before_after"]
        L += ["", f"## Exclusion policy {x['policy_id']}", "",
              f"- Excluded from ALL development data: {x['essays_excluded']} ({x['annotation_rows_excluded']} annotation rows); scope: {x['scope']}",
              f"- Manifest: `{x['manifest_path']}` (SHA-256 `{x['manifest_sha256']}`)", "",
              "| quantity | before exclusion | after exclusion |", "|---|---|---|",
              f"| essays | {b['essays']['before_exclusion']:,} | {b['essays']['after_exclusion']:,} |",
              f"| annotation records | {b['annotation_records']['before_exclusion']:,} | {b['annotation_records']['after_exclusion']:,} |",
              f"| mean computed words | {b['computed_word_count_mean_before']} | {b['computed_word_count_mean_after']} |", "",
              f"Score distribution before: {b['score_distribution_before']}  ", f"Score distribution after: {b['score_distribution_after']}"]
    L += ["", "Essays sharing a duplicate-group key are retained and must stay together (never split across training and "
          "validation); the final retention/exclusion policy for this within-training pair remains an open decision.",
          "", "## Verification", ""]
    L += [f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in m["verification"].items()]
    L += ["", f"Excluded columns: {m['excluded_source_columns_note']}", ""]
    return "\n".join(L)
