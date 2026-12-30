"""Train/test partition-integrity check (identity and text overlap only).

Research purpose: before any essay-level table is exported, confirm that the
official training and test releases do not share essays. Shared essays would
silently inflate every later test score.

Privacy / scope rules enforced by the code
  * The test CSV is read with ``usecols=("essay_id_comp", "essay_id", "full_text")``.
    No score, prompt, task or demographic column is loaded, so test labels and
    distributions cannot be analysed here.
  * Output contains counts, identifiers and 10-character text hashes, never text.
  * The ZIP is never extracted: its decompressed member is streamed through
    SHA-256 only. Nothing on disk is overwritten.
"""

from __future__ import annotations

import csv
import hashlib
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit import (classify_scientific, file_fingerprint, normalise_whitespace,
                           sha256_of_file, to_python)

ID_COLUMNS = ("essay_id_comp", "essay_id", "full_text")
KEY = "essay_id_comp"
CHUNK = 8 * 1024 * 1024


class IntegrityError(RuntimeError):
    """The check cannot be carried out honestly (missing file/column...)."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_identity_columns(path: Path) -> pd.DataFrame:
    """Read ONLY the identity/text columns of a CSV, all as strings.

    Purpose: the minimum data needed for overlap checks (and nothing
    label-related). Failure: IntegrityError if the file or a required
    column is absent; pandas raises on malformed lines (never skipped).
    """
    if not path.is_file():
        raise IntegrityError(f"File not found: {path}")
    header = list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)
    missing = [c for c in ID_COLUMNS if c not in header]
    if missing:
        raise IntegrityError(f"{path.name} lacks required column(s) {missing}")
    df = pd.read_csv(path, usecols=list(ID_COLUMNS), dtype=str, na_filter=False,
                     encoding="utf-8", engine="c", on_bad_lines="error")
    if set(df.columns) != set(ID_COLUMNS):
        raise IntegrityError("unexpected columns were loaded; refusing to continue")
    return df


class PartitionIntegrityChecker:
    """Compares the official training and test partitions by identity and text."""

    def __init__(self, train_path, test_csv_path, test_zip_path=None, zip_password=None,
                 output_dir="results", max_examples=20, command=None, exclusion_manifest=None,
                 overlap_file_name="partition_overlaps.csv"):
        self.train_path, self.test_path = Path(train_path), Path(test_csv_path)
        self.zip_path = Path(test_zip_path) if test_zip_path else None
        self.zip_password = zip_password
        self.output_dir = Path(output_dir)
        self.max_examples = max_examples
        self.command = command or " ".join(sys.argv)
        self.cross_checks: list[dict] = []
        self.exclusion_manifest = exclusion_manifest      # loaded manifest dict or None
        self.overlap_file_name = overlap_file_name

    def _check(self, name, passed, detail=""):
        self.cross_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # ------------------------------------------------------------ loading --
    def load_identity_columns(self, path: Path) -> pd.DataFrame:
        """Read ONLY the identity/text columns (see module-level function)."""
        return load_identity_columns(path)

    # ----------------------------------------------------------- profiling --
    def profile_partition(self, df: pd.DataFrame, label: str) -> dict:
        """Within-partition identity quality for one release.

        Reports per identifier: blank values, distinct values, and groups where
        one identifier carries more than one exact text (conflicting identity),
        plus repeated texts across different ids. Assumes blank = empty or
        whitespace-only. Output also stores per-row text hashes for the
        cross-partition step (kept in ``self._hashes``).
        """
        n = len(df)
        codes, uniq = pd.factorize(df["full_text"])
        exact = np.array([_sha(s) for s in uniq], dtype=object)
        norm = np.array([_sha(normalise_whitespace(s)) for s in uniq], dtype=object)
        text_blank = np.array([s.strip() == "" for s in uniq])[codes]
        row_exact, row_norm = exact[codes], norm[codes]
        self._hashes[label] = (row_exact, row_norm, text_blank)
        res: dict = {"records": n, "blank_texts": int(text_blank.sum()), "ids": {}}
        for col in ("essay_id_comp", "essay_id"):
            vals = df[col].to_numpy()
            blank = np.array([v.strip() == "" for v in vals])
            kinds = [classify_scientific(v) for v in vals[~blank]]
            d = pd.DataFrame({"k": vals[~blank], "t": row_exact[~blank], "row": df.index.to_numpy()[~blank] + 1})
            g = d.groupby("k", sort=False)
            nun = g["t"].nunique()
            conflicts = nun[nun > 1]
            res["ids"][col] = {
                "blank": int(blank.sum()),
                "distinct": int(d.k.nunique()),
                "sci_suspect_rows": int(sum(k == "sci_suspect" for k in kinds)),
                "ids_with_conflicting_texts": int(len(conflicts)),
                "conflict_examples": [
                    {"id": k, "n_texts": int(v), "first_record_refs": d.row[d.k == k].head(5).tolist()}
                    for k, v in conflicts.head(self.max_examples).items()],
            }
            if col == KEY:
                tn = d.groupby("t")["k"].nunique()
                nn = pd.DataFrame({"n": row_norm[~blank], "k": vals[~blank]}).groupby("n")["k"].nunique()
                res["repeated_text_across_ids"] = {
                    "exact_texts_shared_by_multiple_ids": int((tn > 1).sum()),
                    "normalised_texts_shared_by_multiple_ids": int((nn > 1).sum()),
                    "examples": [{"text_hash10": h[:10],
                                  "ids": sorted(d.k[d.t == h].unique().tolist())[:10]}
                                 for h in tn[tn > 1].head(self.max_examples).index],
                }
        return res

    # --------------------------------------------------------------- cross --
    def compare_partitions(self, train: pd.DataFrame, test: pd.DataFrame, overlap_name=None) -> dict:
        """Cross-partition overlaps: ids, exact text, whitespace-normalised text.

        Definitions: an id overlap = same string in both partitions;
        exact-text overlap = identical text (SHA-256); normalised-only overlap
        = texts equal after collapsing whitespace but not identical.
        Scientific-notation-looking ``essay_id`` values are lossy, so their
        overlaps are reported separately as *review* items.
        Assumption: string equality of identifiers (no repair).
        """
        out: dict = {"id_overlap": {}}
        rows_out = []
        for col in ("essay_id_comp", "essay_id"):
            tr = set(v for v in train[col] if v.strip())
            te = set(v for v in test[col] if v.strip())
            shared = sorted(tr & te)
            suspect = [v for v in shared if classify_scientific(v) == "sci_suspect"]
            out["id_overlap"][col] = {
                "train_distinct": len(tr), "test_distinct": len(te),
                "shared": len(shared), "shared_sci_suspect_lossy_form": len(suspect),
                "shared_not_sci_suspect": len(shared) - len(suspect),
                "examples": shared[: self.max_examples],
                "example_comp_ids": [{"id": v, "train_essay_id_comp": sorted(set(train.loc[train[col] == v, KEY]))[:5],
                                     "test_essay_id_comp": sorted(set(test.loc[test[col] == v, KEY]))[:5]}
                                    for v in shared[: self.max_examples]],
            }
            trc, tec = train[col].value_counts(), test[col].value_counts()
            for v in shared:
                rows_out.append(("shared_" + col, v, "", int(trc[v]), int(tec[v])))
        (te_e, te_n, te_b), (tr_e, tr_n, tr_b) = self._hashes["test"], self._hashes["train"]
        tr_exact, te_exact = set(tr_e[~tr_b]), set(te_e[~te_b])
        shared_exact = tr_exact & te_exact
        tr_norm, te_norm = set(tr_n[~tr_b]), set(te_n[~te_b])
        shared_norm = tr_norm & te_norm

        def ids_for(df, hashes, h, which, col=KEY):
            mask = hashes[which] == h
            return sorted(set(df[col].to_numpy()[mask]))[:5]

        def words_for(df, hashes, h, which):
            mask = hashes[which] == h
            return sorted({len(t.split()) for t in df["full_text"].to_numpy()[mask][:1]})
        normalised_only = []
        for h in sorted(shared_norm):
            tr_set = set(tr_e[(tr_n == h) & ~tr_b])
            te_set = set(te_e[(te_n == h) & ~te_b])
            if not (tr_set & te_set):
                normalised_only.append(h)
        out["exact_text_overlap"] = {
            "shared_distinct_texts": len(shared_exact),
            "train_rows_involved": int(np.isin(tr_e, list(shared_exact)).sum()) if shared_exact else 0,
            "test_rows_involved": int(np.isin(te_e, list(shared_exact)).sum()) if shared_exact else 0,
            "examples": [{"text_hash10": h[:10], "train_ids": ids_for(train, self._hashes["train"], h, 0),
                          "test_ids": ids_for(test, self._hashes["test"], h, 0),
                          "train_essay_id": ids_for(train, self._hashes["train"], h, 0, "essay_id"),
                          "test_essay_id": ids_for(test, self._hashes["test"], h, 0, "essay_id")}
                         for h in sorted(shared_exact)[: self.max_examples]]}
        out["normalised_text_overlap"] = {
            "shared_distinct_normalised_texts": len(shared_norm),
            "of_which_normalised_only_not_exact": len(normalised_only),
            "examples": [{"text_hash10": h[:10], "train_ids": ids_for(train, self._hashes["train"], h, 1),
                          "test_ids": ids_for(test, self._hashes["test"], h, 1),
                          "train_essay_id": ids_for(train, self._hashes["train"], h, 1, "essay_id"),
                          "test_essay_id": ids_for(test, self._hashes["test"], h, 1, "essay_id"),
                          "words_train": words_for(train, self._hashes["train"], h, 1),
                          "words_test": words_for(test, self._hashes["test"], h, 1)}
                         for h in normalised_only[: self.max_examples]]}
        for h in sorted(shared_exact):
            rows_out.append(("exact_text", ";".join(ids_for(train, self._hashes["train"], h, 0)) + " | " +
                             ";".join(ids_for(test, self._hashes["test"], h, 0)), h[:10], int((tr_e == h).sum()), int((te_e == h).sum())))
        for h in normalised_only:
            rows_out.append(("normalised_only_text", ";".join(ids_for(train, self._hashes["train"], h, 1)) + " | " +
                             ";".join(ids_for(test, self._hashes["test"], h, 1)), h[:10], int((tr_n == h).sum()), int((te_n == h).sum())))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / (overlap_name or self.overlap_file_name)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["overlap_type", "ids(train | test for text types)", "text_hash10", "train_rows", "test_rows"])
            w.writerows(rows_out)
        out["overlap_file"] = str(path) + f" ({len(rows_out)} rows)"
        return out

    # ----------------------------------------------------------------- zip --
    def verify_zip(self, csv_sha256: str) -> dict:
        """Compare the ZIP's decompressed member(s) with the existing test CSV.

        Lists member names, sizes and encryption flags; for each member, streams
        the decompressed bytes through SHA-256 (nothing is written to disk).
        Uses the password published in the official repository README only if
        the member is encrypted. If the compression or encryption method is
        unsupported by the standard library (e.g. AES), the limitation is
        reported instead of guessing.
        """
        if self.zip_path is None or not self.zip_path.is_file():
            return {"checked": False, "limitation": "ZIP not supplied or not found"}
        res: dict = {"checked": True, "zip": file_fingerprint(self.zip_path), "members": []}
        try:
            with zipfile.ZipFile(self.zip_path) as zf:
                for info in zf.infolist():
                    m = {"name": info.filename, "is_dir": info.is_dir(), "compressed_bytes": info.compress_size,
                         "uncompressed_bytes": info.file_size, "encrypted": bool(info.flag_bits & 0x1),
                         "compress_type": info.compress_type}
                    if not info.is_dir():
                        pwd = self.zip_password.encode() if (m["encrypted"] and self.zip_password) else None
                        try:
                            h = hashlib.sha256()
                            with zf.open(info, pwd=pwd) as fh:
                                while chunk := fh.read(CHUNK):
                                    h.update(chunk)
                            m["sha256"] = h.hexdigest()
                            m["identical_to_test_csv"] = m["sha256"] == csv_sha256
                        except (RuntimeError, NotImplementedError, zipfile.BadZipFile) as exc:
                            m["limitation"] = f"{type(exc).__name__}: {exc}"
                    res["members"].append(m)
        except zipfile.BadZipFile as exc:
            res["limitation"] = f"not a readable ZIP: {exc}"
        files = [m for m in res["members"] if not m["is_dir"]]
        if any("limitation" in m for m in files) or "limitation" in res:
            res["conclusion"] = "UNVERIFIED: at least one member could not be decompressed/hashed (see limitation)."
        elif any(m.get("identical_to_test_csv") for m in files):
            res["conclusion"] = ("A decompressed ZIP member is byte-identical to the local test CSV. "
                                 "This does not prove either matches the provider's release.")
        else:
            res["conclusion"] = "No decompressed member matches the local test CSV hash."
        return res

    # ------------------------------------------------------------- driver --
    def _decide(self, tr, te, cp):
        """Blocking reasons and review items for one evaluated state (see ``run``)."""
        blockers, review = [], []
        for label, p in (("train", tr), ("test", te)):
            if p["ids"][KEY]["blank"]:
                blockers.append(f"{label}: {p['ids'][KEY]['blank']} blank {KEY}")
            if p["ids"][KEY]["ids_with_conflicting_texts"]:
                blockers.append(f"{label}: {p['ids'][KEY]['ids_with_conflicting_texts']} {KEY} values with conflicting texts")
            if p["blank_texts"]:
                blockers.append(f"{label}: {p['blank_texts']} blank texts")
        if cp["id_overlap"][KEY]["shared"]:
            blockers.append(f"{cp['id_overlap'][KEY]['shared']} {KEY} values shared by train and test")
        if cp["id_overlap"]["essay_id"]["shared_not_sci_suspect"]:
            blockers.append(f"{cp['id_overlap']['essay_id']['shared_not_sci_suspect']} essay_id values (not lossy-looking) shared across partitions")
        if cp["id_overlap"]["essay_id"]["shared_sci_suspect_lossy_form"]:
            review.append(f"{cp['id_overlap']['essay_id']['shared_sci_suspect_lossy_form']} scientific-notation essay_id values appear in both partitions (lossy form; may be coincidence; the essays differ)")
        if cp["exact_text_overlap"]["shared_distinct_texts"]:
            blockers.append(f"{cp['exact_text_overlap']['shared_distinct_texts']} exact texts shared across partitions")
        if cp["normalised_text_overlap"]["of_which_normalised_only_not_exact"]:
            blockers.append(f"{cp['normalised_text_overlap']['of_which_normalised_only_not_exact']} whitespace-normalised-only text matches across partitions")
        if te["repeated_text_across_ids"]["exact_texts_shared_by_multiple_ids"] or \
                te["repeated_text_across_ids"]["normalised_texts_shared_by_multiple_ids"]:
            review.append("repeated texts across different ids inside the test partition (not blocking; test membership is not altered)")
        trr = tr["repeated_text_across_ids"]
        if trr["exact_texts_shared_by_multiple_ids"] or trr["normalised_texts_shared_by_multiple_ids"]:
            review.append(f"training partition: {trr['exact_texts_shared_by_multiple_ids']} exact and "
                          f"{trr['normalised_texts_shared_by_multiple_ids']} whitespace-normalised texts shared by different ids "
                          "(must stay together via duplicate-group key)")
        if te["ids"]["essay_id"]["ids_with_conflicting_texts"]:
            review.append(f"test: {te['ids']['essay_id']['ids_with_conflicting_texts']} essay_id values (lossy) carry >1 text")
        if tr["ids"]["essay_id"]["ids_with_conflicting_texts"]:
            review.append(f"train: {tr['ids']['essay_id']['ids_with_conflicting_texts']} essay_id value(s) (lossy) carry >1 text; essay_id is not the key")
        return blockers, review

    def _evaluate(self, train, test, overlap_name) -> dict:
        """Profile both partitions, compare them, and decide (one state of the data)."""
        out = {"train": self.profile_partition(train, "train"), "test": self.profile_partition(test, "test")}
        out["cross_partition"] = self.compare_partitions(train, test, overlap_name)
        out["blocking_reasons"], out["review_items"] = self._decide(out["train"], out["test"], out["cross_partition"])
        return out

    def run(self) -> dict:
        """Run all checks and decide whether preparation may proceed.

        Without an exclusion manifest: ``clear_to_prepare`` is False (with
        reasons) if any training essay id has conflicting texts or is blank,
        or any id/text overlap exists across partitions. Lossy
        scientific-notation ``essay_id`` overlaps are 'review' items.

        With an exclusion manifest (explicit, verified entries only): the same
        checks run twice, BEFORE (raw files) and AFTER removing exactly the
        listed training essays. The top-level verdict is the AFTER state; the
        BEFORE state is kept under ``raw_check``. Every other conflict or
        overlap still blocks. Nothing in the files is changed either way.
        """
        started = datetime.now(timezone.utc)
        self._hashes: dict = {}
        res = {"environment": {"command": self.command, "python": sys.version.split()[0],
                               "pandas": pd.__version__, "started_utc": started.isoformat(timespec="seconds")}}
        res["files"] = {"train": file_fingerprint(self.train_path), "test_csv": file_fingerprint(self.test_path)}
        train, test = self.load_identity_columns(self.train_path), self.load_identity_columns(self.test_path)
        res["columns_read_from_test"] = list(test.columns)

        m = self.exclusion_manifest
        raw_name = "overlaps_before_exclusion.csv" if m else None
        raw = self._evaluate(train, test, raw_name)
        if m is None:
            res.update(raw)
        else:
            from exclusions import excluded_ids, verify_against_data
            ver = verify_against_data(m, train, test, res["files"]["train"]["sha256"], res["files"]["test_csv"]["sha256"])
            ids = excluded_ids(m)
            kept = train[~train[KEY].isin(ids)]
            removed_rows = len(train) - len(kept)
            expected_rows = sum(e["affected_annotation_rows"] for e in m["entries"])
            self._check("rows removed by exclusion == rows recorded in manifest", removed_rows == expected_rows,
                        f"{removed_rows} vs {expected_rows}")
            residual = self._evaluate(kept, test, self.overlap_file_name)
            res.update(residual)
            gone = [b for b in raw["blocking_reasons"] if b not in residual["blocking_reasons"]]
            res["raw_check"] = {"train": raw["train"], "test": raw["test"], "cross_partition": raw["cross_partition"],
                                "blocking_reasons": raw["blocking_reasons"], "review_items": raw["review_items"],
                                "clear_to_prepare": not raw["blocking_reasons"]}
            res["exclusion"] = {
                **ver, "manifest_path": m["_path"], "scope": m["scope"],
                "essays_removed": len(ids), "annotation_rows_removed": removed_rows,
                "blockers_removed_by_exclusion": gone, "blockers_remaining_after_exclusion": residual["blocking_reasons"],
                "test_membership_changed": False,
                "before_after": {
                    "train_records": {"before": len(train), "after": len(kept)},
                    "train_essay_id_comp": {"before": raw["train"]["ids"][KEY]["distinct"], "after": residual["train"]["ids"][KEY]["distinct"]},
                    "test_records": {"before": len(test), "after": len(test)},
                    "test_essay_id_comp": {"before": raw["test"]["ids"][KEY]["distinct"], "after": residual["test"]["ids"][KEY]["distinct"]},
                    "cross_partition_normalised_only_matches": {
                        "before": raw["cross_partition"]["normalised_text_overlap"]["of_which_normalised_only_not_exact"],
                        "after": residual["cross_partition"]["normalised_text_overlap"]["of_which_normalised_only_not_exact"]},
                    "cross_partition_exact_text_matches": {
                        "before": raw["cross_partition"]["exact_text_overlap"]["shared_distinct_texts"],
                        "after": residual["cross_partition"]["exact_text_overlap"]["shared_distinct_texts"]},
                },
            }
            res["review_items"] = residual["review_items"] + [
                f"policy {m['policy_id']}: {len(ids)} training essay(s) excluded from all development data ({', '.join(sorted(ids))}); official test membership unchanged"]
        res["zip_verification"] = self.verify_zip(res["files"]["test_csv"]["sha256"])
        zv = res["zip_verification"]
        if zv.get("conclusion", "").startswith("UNVERIFIED") or not zv.get("checked"):
            res["review_items"].append("ZIP member could not be verified against the CSV")
        res["clear_to_prepare"] = not res["blocking_reasons"]

        self._check("train record count read == rows in file fingerprint load", raw["train"]["records"] == len(train))
        self._check("test columns read are exactly the identity/text columns", set(res["columns_read_from_test"]) == set(ID_COLUMNS))
        self._check("source files unchanged (SHA-256 re-hash)",
                    sha256_of_file(self.train_path) == res["files"]["train"]["sha256"]
                    and sha256_of_file(self.test_path) == res["files"]["test_csv"]["sha256"])
        res["validation"] = {"cross_checks": self.cross_checks, "all_passed": all(c["passed"] for c in self.cross_checks)}
        res["environment"]["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return to_python(res)


def render_integrity_report(r: dict) -> str:
    """Markdown rendering of the integrity results (counts and ids only)."""
    f = r["files"]
    L = ["# Train-test partition-integrity report", "",
         f"Command: `{r['environment']['command']}`  ",
         f"Started/finished (UTC): {r['environment']['started_utc']} / {r['environment']['finished_utc']}", "",
         "Scope: identity and text columns only (`essay_id_comp`, `essay_id`, `full_text`). Test scores and other test "
         "columns were **not loaded**. Output holds counts, identifiers and hash prefixes, never text.", "",
         f"## Verdict: clear to prepare = **{r['clear_to_prepare']}**", ""]
    if "exclusion" in r:
        x, rc = r["exclusion"], r["raw_check"]
        L += [f"Mode: **explicit exclusion policy {x['policy_id']}** applied. Verdict above is the state AFTER the exclusion "
              f"(scope: {x['scope']}). The state BEFORE it is kept under `raw_check` in the JSON and in "
              "`partition_integrity_report.md`.", "",
              f"- Before exclusion: clear = {rc['clear_to_prepare']}; blocking: {'; '.join(rc['blocking_reasons']) or 'none'}",
              f"- Exclusion verified against current files: {x['verified']} (manifest SHA-256 `{x['manifest_sha256']}`)",
              f"- Essays removed: {x['essays_removed']}; annotation rows removed: {x['annotation_rows_removed']}; test membership changed: {x['test_membership_changed']}",
              f"- Blockers removed by the exclusion: {'; '.join(x['blockers_removed_by_exclusion']) or 'none'}",
              f"- Blockers remaining: {'; '.join(x['blockers_remaining_after_exclusion']) or 'none'}", "",
              "| quantity | before | after |", "|---|---|---|"]
        L += [f"| {k} | {v['before']:,} | {v['after']:,} |" for k, v in x["before_after"].items()]
        L += [""]
    L += ["Blocking reasons: " + ("; ".join(r["blocking_reasons"]) if r["blocking_reasons"] else "none"), "",
          "Review items (non-blocking): " + ("; ".join(r["review_items"]) if r["review_items"] else "none"), "",
          "## Files (SHA-256 re-checked at end of run)", "",
          "| file | size | SHA-256 |", "|---|---|---|"]
    for k, v in f.items():
        L.append(f"| {v['path']} | {v['size_bytes']:,} | `{v['sha256']}` |")
    for label in ("train", "test"):
        p = r[label]
        L += ["", f"## {label} partition", "", f"Records: {p['records']:,}; blank texts: {p['blank_texts']}", "",
              "| identifier | blank | distinct | sci-notation-looking rows | ids with >1 exact text |", "|---|---|---|---|---|"]
        for col, d in p["ids"].items():
            L.append(f"| {col} | {d['blank']} | {d['distinct']:,} | {d['sci_suspect_rows']:,} | {d['ids_with_conflicting_texts']} |")
        for col, d in p["ids"].items():
            for e in d["conflict_examples"][:5]:
                L.append(f"\n- conflict `{col}`={e['id']}: {e['n_texts']} texts, first records {e['first_record_refs']}")
        rt = p["repeated_text_across_ids"]
        L += ["", f"Repeated text across different `essay_id_comp` values: exact {rt['exact_texts_shared_by_multiple_ids']}, "
                  f"whitespace-normalised {rt['normalised_texts_shared_by_multiple_ids']}"]
        for e in rt["examples"][:5]:
            L.append(f"- text `{e['text_hash10']}`: ids {e['ids']}")
    cp = r["cross_partition"]
    L += ["", "## Cross-partition overlap", "", "| check | count |", "|---|---|"]
    for col, d in cp["id_overlap"].items():
        L.append(f"| `{col}` shared (train distinct {d['train_distinct']:,}, test distinct {d['test_distinct']:,}) | {d['shared']} "
                 f"(lossy-looking: {d['shared_sci_suspect_lossy_form']}, other: {d['shared_not_sci_suspect']}) |")
    L += [f"| exact texts shared | {cp['exact_text_overlap']['shared_distinct_texts']} |",
          f"| whitespace-normalised texts shared | {cp['normalised_text_overlap']['shared_distinct_normalised_texts']} "
          f"(normalised-only: {cp['normalised_text_overlap']['of_which_normalised_only_not_exact']}) |", "",
          f"Overlap listing: {cp['overlap_file']}", ""]
    for col, d in cp["id_overlap"].items():
        for e in d["example_comp_ids"][:5]:
            L.append(f"- shared `{col}` {e['id']}: train essay_id_comp {e['train_essay_id_comp']}, test essay_id_comp {e['test_essay_id_comp']}")
    for e in cp["normalised_text_overlap"]["examples"][:5]:
        L.append(f"- normalised-only text match `{e['text_hash10']}`: train {e['train_ids']} (essay_id {e['train_essay_id']}, "
                 f"{e['words_train']} words) vs test {e['test_ids']} (essay_id {e['test_essay_id']}, {e['words_test']} words)")
    for e in cp["exact_text_overlap"]["examples"][:5]:
        L.append(f"- exact text match `{e['text_hash10']}`: train {e['train_ids']} vs test {e['test_ids']}")
    L.append("")
    z = r["zip_verification"]
    L += ["## ZIP member check", ""]
    if not z.get("checked"):
        L.append(f"Not checked: {z.get('limitation')}")
    else:
        L += [f"ZIP: {z['zip']['path']} ({z['zip']['size_bytes']:,} bytes, SHA-256 `{z['zip']['sha256']}`)", "",
              "| member | encrypted | uncompressed bytes | SHA-256 of decompressed bytes | identical to test CSV |", "|---|---|---|---|---|"]
        for m in z["members"]:
            L.append(f"| {m['name']} | {m['encrypted']} | {m['uncompressed_bytes']:,} | `{m.get('sha256', m.get('limitation', ''))}` | {m.get('identical_to_test_csv', '')} |")
        L += ["", z.get("conclusion", z.get("limitation", ""))]
    L += ["", "## Validation", "", f"All passed: **{r['validation']['all_passed']}**", ""]
    L += [f"- {'PASS' if c['passed'] else 'FAIL'}: {c['check']} {c['detail']}" for c in r["validation"]["cross_checks"]]
    return "\n".join(L) + "\n"
