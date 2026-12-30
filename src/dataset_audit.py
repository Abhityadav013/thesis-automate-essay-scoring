"""Dataset audit for the PERSUADE 2.0 training CSV (read-only).

The audit answers four questions before any modelling is attempted:
  1. What does one CSV row represent?
  2. Which column(s) identify one complete essay, and do the essay-level
     fields (text, score, prompt, task ...) agree across the rows of an essay?
  3. What labels / assessment context are observed?
  4. Is the data sufficient for a reproducible holistic-scoring experiment?

Design rules followed throughout
  * The source file is only ever opened for reading.
  * Every column is read as a *string* (no type inference). Identifiers such as
    ``5.40889E+12`` are therefore reported as found, never "repaired".
  * Nothing is deduplicated, dropped or corrected. Problems are counted and
    reported; deciding what to do about them is a later, human decision.
  * Output contains aggregates and row references, never essay text.

"Row reference" convention: ``row_ref`` is the 1-based number of the data
record (the header is not counted). ``start_line`` is the physical line of
the file where that record begins; they differ because essays contain
newlines inside quoted fields.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import platform
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants --
CANDIDATE_ID_COLUMNS = ("essay_id", "essay_id_comp")

# Fields that *should* be constant within one essay. If they are not, either
# the essay identifier is not a clean essay key or the data has quality issues.
ESSAY_LEVEL_ATTRIBUTES = (
    "full_text", "holistic_essay_score", "prompt_name", "assignment", "task",
    "competition_set", "source_text", "essay_word_count",
)
# Subset that must be single-valued and present for an essay to be used in
# essay-level summaries (score distribution, length, ...).
CORE_ATTRIBUTES = ("full_text", "holistic_essay_score", "prompt_name", "assignment", "task")
# Core attributes that must also be *present*. ``assignment`` may legitimately
# be blank for some tasks, so it only has to be single-valued when present.
REQUIRED_PRESENT = ("full_text", "holistic_essay_score", "prompt_name", "task")

# Long free-text fields: shown as short hashes, never as text.
LONG_TEXT_ATTRIBUTES = {"full_text", "assignment", "source_text", "full_text__normalised"}

NORMALISED_TEXT = "full_text__normalised"
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
LENGTH_THRESHOLDS = (100, 300, 500)
SCI_NOTATION = re.compile(r"^[+-]?\d+(\.\d+)?[eE][+-]?\d+$")
# Pattern that SUGGESTS an identifier was converted to a float and printed
# (decimal point or explicit exponent sign, e.g. 5.40889E+12). The cause
# (spreadsheet, other tool, or the provider's release itself) is NOT
# established. A bare "123E456" is *ambiguous*: it can be a genuine
# alphanumeric/hex code that merely looks numeric.
SCI_SUSPECT_PATTERN = re.compile(r"^[+-]?\d+\.\d+[eE][+-]?\d+$|^[+-]?\d+[eE][+-]\d+$")
NA_LIKE_TOKENS = {"na", "n/a", "nan", "none", "null", "nil", "#n/a"}
CHUNK = 8 * 1024 * 1024


class AuditError(RuntimeError):
    """Raised when the audit cannot continue honestly (never swallowed)."""


# ------------------------------------------------------------ plain helpers --
def normalise_whitespace(text: str) -> str:
    """Conservative normalisation: collapse every run of whitespace to one
    space and trim the ends. Case, punctuation, spelling and Unicode form are
    deliberately left untouched."""
    return " ".join(text.split())


def classify_scientific(value: str):
    """Return ``"sci_suspect"``, ``"ambiguous"`` or ``None`` for one string.

    sci_suspect = possible identifier conversion (precision may be lost; cause unverified);
    ambiguous   = digits-E-digits with no point/sign, which may be a real code.
    The value is never altered.
    """
    v = value.strip()
    if SCI_SUSPECT_PATTERN.match(v):
        return "sci_suspect"
    if SCI_NOTATION.match(v):
        return "ambiguous"
    return None


def count_words(text: str) -> int:
    """Word-count rule used everywhere in this audit: the number of
    whitespace-separated chunks, ``len(text.split())``. Hyphenated words and
    tokens such as "can't" each count once. This is NOT a transformer-token
    count."""
    return len(text.split())


def describe_numeric(values) -> dict:
    """Summary statistics (n, min, median, mean, max, percentiles).

    Percentiles use numpy's default linear interpolation. Returns ``{"n": 0}``
    for empty input rather than raising, so empty subgroups stay visible.
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "mean": round(float(arr.mean()), 3),
        "max": float(arr.max()),
        "percentiles": {f"p{p}": float(np.percentile(arr, p)) for p in PERCENTILES},
    }


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


def file_fingerprint(path) -> dict:
    """Existence, size, mtime and SHA-256 of a file, reading BYTES ONLY.

    Purpose: tie every file mentioned in the audit (training copies, test
    release files) to an exact byte content without parsing it, so no labels
    or distributions are ever seen. Output: dict; a missing file yields
    ``exists: False`` rather than an exception, so absence is itself recorded.
    Assumption: a hash proves the local copy is identical to another local
    copy, NOT that it is authentic with respect to the provider's release.
    """
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {"path": str(p), "exists": True, "size_bytes": st.st_size,
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            "sha256": sha256_of_file(p)}


def sha256_of_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def results_fingerprint(results: dict) -> str:
    """Short deterministic ID of a run's *content*.

    Hash of the result sections with volatile items (environment, audit
    timestamp) removed. Hand-written notes must quote this ID to be attached
    to a report, which stops notes written for an older run from being
    silently appended to a new one.
    """
    import copy
    import json
    r = copy.deepcopy(results)
    r.pop("environment", None)
    r.pop("run_id", None)
    r.get("A_provenance_and_structure", {}).get("provenance", {}).pop("audit_timestamp_utc", None)
    r.get("A_provenance_and_structure", {}).get("provenance", {}).pop("final_integrity_check", None)
    blob = json.dumps(r, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def to_python(obj):
    """Recursively convert numpy / pathlib objects so ``json`` can store them."""
    if isinstance(obj, dict):
        return {str(k): to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [to_python(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ------------------------------------------------------------------ auditor --
class DatasetAuditor:
    """Runs sections A-F of the audit and keeps the loaded data in memory."""

    def __init__(self, source_path, output_dir, grouping_key=None, max_examples=20,
                 command=None, companion_files=(), equivalent_copies=()):
        self.source_path = Path(source_path)
        self.output_dir = Path(output_dir)
        self.grouping_key_override = grouping_key
        self.max_examples = max_examples
        self.command = command or " ".join(sys.argv)
        self.companion_files = [Path(p) for p in companion_files]    # e.g. test CSV / ZIP: hashed, never parsed
        self.equivalent_copies = [Path(p) for p in equivalent_copies]  # other copies of the training file
        self.df: pd.DataFrame | None = None
        self.results: dict = {}
        self.cross_checks: list[dict] = []
        self.start_lines: list[int] = []
        self._cache: dict = {}
        self._text_tables: dict = {}

    # ------------------------------------------------------------ plumbing --
    def _check(self, name, passed, detail=""):
        """Record a self-consistency check; failures are reported, not hidden."""
        self.cross_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    def _arrays(self, col):
        """Return ``(codes, blank)`` per row for a column or pseudo-column.

        ``codes`` are integer labels for distinct raw strings (factorised, so
        large text fields are hashed once, not once per row); ``blank`` is True
        where the value is empty or whitespace-only. Working on distinct
        values keeps a 600 MB table tractable.
        """
        if col in self._cache:
            return self._cache[col]
        if col == NORMALISED_TEXT:
            codes_t, uniq_t = self._factorised("full_text")
            _, blank = self._arrays("full_text")
            norm_u = [normalise_whitespace(s) for s in uniq_t]
            ncodes_u, _ = pd.factorize(pd.Series(norm_u, dtype=object))
            out = (ncodes_u[codes_t], blank)
        else:
            codes, uniq = self._factorised(col)
            blank_u = np.array([s.strip() == "" for s in uniq], dtype=bool)
            out = (codes, blank_u[codes])
        self._cache[col] = out
        return out

    def _factorised(self, col):
        key = ("fact", col)
        if key not in self._cache:
            codes, uniq = pd.factorize(self.df[col])
            self._cache[key] = (codes, np.asarray(uniq, dtype=object))
        return self._cache[key]

    def _value(self, col, row_index):
        """Display value for a row: hash prefix for long text, else clipped."""
        if col == NORMALISED_TEXT:
            col = "full_text"
        raw = self.df[col].iat[row_index]
        if col in LONG_TEXT_ATTRIBUTES:
            return "<blank>" if raw.strip() == "" else f"sha256:{_short_hash(raw)}"
        return repr(raw[:60])

    def _row_ref(self, i):
        return int(i) + 1

    # --------------------------------------------------------- A. structure --
    def audit_provenance(self) -> dict:
        """A1. Hash, size, encoding, line endings of the raw bytes.

        Purpose: fix exactly which file was audited so results can be tied to
        it later (reproducibility). Inputs: ``self.source_path``. Output:
        dict with sha256, size, mtime, UTC timestamp, encoding verdict.
        Assumptions: UTF-8 is the candidate encoding; verified by strict
        decoding of every byte (no replacement characters allowed).
        Failure: raises AuditError if the file is missing/unreadable.
        """
        p = self.source_path
        if not p.is_file():
            raise AuditError(f"Source file not found or not a regular file: {p}")
        stat = p.stat()
        sha = hashlib.sha256()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        bom, first, decode_error = False, True, None
        non_ascii = cr = nul = 0
        try:
            with open(p, "rb") as fh:
                while chunk := fh.read(CHUNK):
                    if first:
                        bom = chunk.startswith(codecs.BOM_UTF8)
                        first = False
                    sha.update(chunk)
                    non_ascii += len(chunk) - len(chunk.translate(None, bytes(range(128, 256))))
                    cr += chunk.count(b"\r")
                    nul += chunk.count(b"\x00")
                    if decode_error is None:
                        try:
                            decoder.decode(chunk)
                        except UnicodeDecodeError as exc:
                            decode_error = f"{exc.reason} near byte {exc.start}"
                if decode_error is None:
                    decoder.decode(b"", final=True)
        except OSError as exc:
            raise AuditError(f"Cannot read {p}: {exc}") from exc
        self._source_stat = (stat.st_size, stat.st_mtime_ns)
        self._source_sha = sha.hexdigest()
        res = {
            "source_path": str(p),
            "file_size_bytes": stat.st_size,
            "file_mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "sha256": sha.hexdigest(),
            "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "encoding_used": "utf-8-sig" if bom else "utf-8",
            "utf8_bom_present": bom,
            "valid_strict_utf8": decode_error is None,
            "utf8_decode_error": decode_error,
            "non_ascii_bytes": non_ascii,
            "carriage_return_bytes": cr,
            "nul_bytes": nul,
        }
        self._encoding = res["encoding_used"] if decode_error is None else None
        if self._encoding is None:
            raise AuditError(f"File is not valid UTF-8 ({decode_error}); a different "
                             "encoding must be chosen by a human before auditing.")
        return res

    def detect_delimiter(self) -> dict:
        """A2. Decide the delimiter from the header line and prove it by parsing.

        Output: chosen delimiter plus the count of each candidate in the
        header. Failure: AuditError if the header does not split into >1 column.
        """
        with open(self.source_path, encoding=self._encoding, newline="") as fh:
            header_line = fh.readline()
        counts = {repr(d): header_line.count(d) for d in (",", ";", "\t", "|")}
        try:
            chosen = csv.Sniffer().sniff(header_line, delimiters=",;\t|").delimiter
        except csv.Error:
            chosen = max((",", ";", "\t", "|"), key=header_line.count)
        if header_line.count(chosen) == 0:
            raise AuditError("Could not determine a delimiter from the header line.")
        self.delimiter = chosen
        return {"delimiter": chosen, "header_delimiter_counts": counts}

    def parse_structure(self) -> dict:
        """A3. Independent record-level parse with the stdlib csv module (strict).

        Purpose: count records and flag any record whose field count differs
        from the header, plus any csv-level error. This second parse exists
        because pandas can silently pad short rows; here nothing is skipped
        silently. Output: counts, offending record numbers (capped), physical
        start line of every record (used for row references).
        Assumptions: RFC-4180 quoting. Failure: csv errors are recorded, and
        parsing continues so the full extent of the damage is known.
        """
        csv.field_size_limit(sys.maxsize)
        errors, bad_len = [], []
        n_rec = 0
        starts: list[int] = []
        max_field = 0
        with open(self.source_path, encoding=self._encoding, newline="") as fh:
            reader = csv.reader(fh, delimiter=self.delimiter, strict=True)
            header = next(reader)
            n_cols = len(header)
            prev_line = reader.line_num
            while True:
                try:
                    rec = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    errors.append({"after_record": n_rec, "line": reader.line_num, "error": str(exc)})
                    prev_line = reader.line_num
                    if len(errors) > 10000:
                        raise AuditError("More than 10000 csv-level errors; stopping.")
                    continue
                n_rec += 1
                starts.append(prev_line + 1)
                prev_line = reader.line_num
                if len(rec) != n_cols:
                    bad_len.append({"row_ref": n_rec, "start_line": starts[-1], "fields": len(rec)})
                for f in rec:
                    if len(f) > max_field:
                        max_field = len(f)
        self.start_lines = starts
        self.header = header
        dup = [c for c, k in Counter(header).items() if k > 1]
        return {
            "columns": header,
            "n_columns": n_cols,
            "duplicate_column_names": dup,
            "data_records_csv_module": n_rec,
            "records_with_wrong_field_count": len(bad_len),
            "wrong_field_count_examples": bad_len[: self.max_examples],
            "csv_errors": len(errors),
            "csv_error_examples": errors[: self.max_examples],
            "max_field_length_chars": max_field,
            "physical_lines_in_file": prev_line,
        }

    def load_dataframe(self) -> None:
        """Load every column as a string, with no NA conversion.

        ``dtype=str`` + ``na_filter=False`` means "" stays "" and nothing is
        coerced (so ``5.40889E+12`` stays text). ``on_bad_lines='error'`` makes
        pandas raise on too-long lines instead of skipping them; AuditError
        wraps that so the failure is explicit. NOTE: pandas pads SHORT rows with
        "" without any warning (verified by test), so short rows are detected
        only by the independent csv-module pass in ``parse_structure``.
        """
        try:
            df = pd.read_csv(self.source_path, sep=self.delimiter, dtype=str, na_filter=False,
                             encoding=self._encoding, engine="c", on_bad_lines="error")
        except Exception as exc:  # pandas raises several types; all are blockers
            raise AuditError(f"pandas could not parse the file strictly: {exc}") from exc
        self.df = df

    def audit_missing_values(self) -> dict:
        """A4. Missing / whitespace-only / NA-like / scientific-notation counts per column.

        Definitions: *empty* = "" ; *whitespace-only* = non-empty but
        ``str.strip()==""`` ; *NA-like* = literal tokens such as "NA", "nan"
        that a naive reader might treat as missing (reported, NOT treated as
        missing here) ; *suspected-conversion scientific notation* = whole value like
        ``5.40889E+12`` (suggests possible identifier conversion; cause unverified)
        ; *ambiguous digit-E-digit* = e.g. ``1234567E8901``, which may be a
        genuine alphanumeric code and is therefore only flagged, not judged.
        """
        n = len(self.df)
        out = {}
        for col in self.df.columns:
            codes, uniq = self._factorised(col)
            counts = np.bincount(codes, minlength=len(uniq))
            empty = counts[[s == "" for s in uniq]].sum() if len(uniq) else 0
            ws = counts[[(s != "" and s.strip() == "") for s in uniq]].sum()
            na_like = counts[[s.strip().lower() in NA_LIKE_TOKENS for s in uniq]].sum()
            kinds = [classify_scientific(s) for s in uniq]
            xl_mask = [k == "sci_suspect" for k in kinds]
            amb_mask = [k == "ambiguous" for k in kinds]
            out[col] = {
                "empty": int(empty), "whitespace_only": int(ws),
                "na_like_tokens": int(na_like),
                "sci_suspect_sci_rows": int(counts[xl_mask].sum()),
                "sci_suspect_sci_distinct": int(sum(xl_mask)),
                "ambiguous_digit_E_digit_rows": int(counts[amb_mask].sum()),
                "ambiguous_digit_E_digit_distinct": int(sum(amb_mask)),
                "distinct_values": int(len(uniq)),
                "pct_blank": round(100 * (empty + ws) / n, 3) if n else 0.0,
            }
        return out

    # ------------------------------------------------------- row semantics --
    def audit_row_semantics(self) -> dict:
        """What does one row represent? Tests the hypothesis "one row per
        annotated discourse element, with the whole essay repeated on every
        row".

        Checks: uniqueness of discourse_id / hierarchical_id; whether
        discourse_text occurs inside full_text and whether the start/end
        offsets slice exactly that text. Failure mode: columns absent are
        reported as such. Output is counts only.
        """
        cols = set(self.df.columns)
        res: dict = {}
        for col in ("discourse_id", "hierarchical_id"):
            if col in cols:
                codes, uniq = self._factorised(col)
                _, blank = self._arrays(col)
                counts = np.bincount(codes, minlength=len(uniq))
                nonblank_u = np.array([s.strip() != "" for s in uniq])
                dup_vals = int(((counts > 1) & nonblank_u).sum())
                res[col] = {"rows_blank": int(blank.sum()),
                            "distinct_nonblank": int(nonblank_u.sum()),
                            "values_used_by_more_than_one_row": dup_vals}
        if {"full_text", "discourse_text", "discourse_start", "discourse_end"} <= cols:
            exact = stripped = contained = absent = bad_off = nonintegral = blank_d = 0
            for full, d, s, e in zip(self.df["full_text"], self.df["discourse_text"],
                                     self.df["discourse_start"], self.df["discourse_end"]):
                if d.strip() == "":
                    blank_d += 1
                    continue
                try:
                    fs, fe = float(s), float(e)
                    if not (fs.is_integer() and fe.is_integer()):
                        nonintegral += 1      # never truncate: counted and treated as unusable
                        raise ValueError
                    s_i, e_i = int(fs), int(fe)
                except ValueError:
                    bad_off += 1
                    s_i = e_i = None
                if s_i is not None and full[s_i:e_i] == d:
                    exact += 1
                elif s_i is not None and full[s_i:e_i].strip() == d.strip():
                    stripped += 1
                elif d.strip() in full:
                    contained += 1
                else:
                    absent += 1
            res["discourse_text_vs_full_text"] = {
                "offset_slice_equals_text": exact,
                "offset_slice_equals_text_after_strip": stripped,
                "text_found_in_full_text_but_offsets_differ": contained,
                "text_not_found_in_full_text": absent,
                "unusable_offsets_total": bad_off,
                "of_which_nonintegral_offsets": nonintegral,
                "offset_convention_note": "Python character offsets assumed; convention NOT verified against provider documentation.",
                "blank_discourse_text": blank_d,
            }
        return res

    # --------------------------------------------- B. essay-level consistency --
    def _group_conflicts(self, key, attr, collect_rows=True):
        """Does ``attr`` take exactly one non-blank value within each ``key`` group?

        Purpose: an essay key is only usable if essay-level fields do not
        change between rows of the same essay. Inputs: column names (or the
        normalised-text pseudo-column). Output: group counts and, for
        conflicting groups, every row reference.
        Assumptions: blank values are "missing", not a value; a group mixing
        blank and one non-blank value is *partially blank*, not conflicting.
        Rows whose key is blank are excluded here (and counted elsewhere).
        """
        kc, kb = self._arrays(key)
        ac, ab = self._arrays(attr)
        valid = np.flatnonzero(~kb)
        df = pd.DataFrame({"k": kc[valid], "a": np.where(ab[valid], -1, ac[valid]), "row": valid})
        sizes = df.groupby("k", sort=False).size()
        nun = df[df.a >= 0].groupby("k", sort=False)["a"].nunique().reindex(sizes.index, fill_value=0)
        blank_any = (df.a < 0).groupby(df.k, sort=False).any().reindex(sizes.index)
        blank_all = (df.a < 0).groupby(df.k, sort=False).all().reindex(sizes.index)
        conflict_keys = nun.index[nun > 1]
        conflicts = []
        if collect_rows and len(conflict_keys):
            sub = df[df.k.isin(conflict_keys)]
            _, key_uniq = self._factorised(key)
            for k, grp in sub.groupby("k", sort=False):
                rows = sorted(grp.row.tolist())
                first_by_code = {}
                for r, a in zip(grp.row.tolist(), grp.a.tolist()):
                    first_by_code.setdefault(a, r)
                conflicts.append({
                    "id": key_uniq[k], "attribute": attr,
                    "n_distinct_values": int(nun[k]), "n_rows": len(rows),
                    "row_refs": [self._row_ref(r) for r in rows],
                    "first_row_start_line": self.start_lines[rows[0]] if self.start_lines else None,
                    "values": [self._value(attr, r) for r in list(first_by_code.values())[:6]],
                })
        return {
            "groups": int(len(sizes)),
            "groups_with_conflict": int((nun > 1).sum()),
            "groups_partially_blank": int((blank_any & ~blank_all).sum()),
            "groups_all_blank": int(blank_all.sum()),
            "rows_in_conflicting_groups": int(sizes[conflict_keys].sum()) if len(conflict_keys) else 0,
        }, conflicts, sizes

    def audit_identifier_candidate(self, key) -> dict:
        """B1. Full consistency profile for one candidate essay identifier.

        Reports missing ids, distinct ids, rows per id, and for every
        essay-level attribute how many id-groups hold conflicting values.
        Writes the complete conflict list (row references + value hashes, no
        text) to ``conflicts_<key>.csv``. Failure: none beyond missing columns,
        which are reported as ``present_column: False``.
        """
        codes, uniq = self._factorised(key)
        _, blank = self._arrays(key)
        empty = int(np.sum(self.df[key].to_numpy() == ""))
        ws = int(blank.sum()) - empty
        kinds = Counter(classify_scientific(v) for v in self.df[key].to_numpy()[~blank])
        uk = [classify_scientific(v) for v in uniq]
        res = {
            "column": key,
            "rows_missing_empty": empty,
            "rows_missing_whitespace_only": ws,
            "distinct_values": int(len(set(codes[~blank].tolist()))),
            "sci_suspect_sci_rows": int(kinds["sci_suspect"]),
            "sci_suspect_sci_distinct": int(sum(k == "sci_suspect" for k in uk)),
            "ambiguous_digit_E_digit_rows": int(kinds["ambiguous"]),
            "ambiguous_digit_E_digit_distinct": int(sum(k == "ambiguous" for k in uk)),
            "attributes": {},
        }
        all_conflicts = []
        sizes = None
        attrs = [a for a in ESSAY_LEVEL_ATTRIBUTES if a in self.df.columns]
        for attr in attrs + [NORMALISED_TEXT]:
            if attr == NORMALISED_TEXT and "full_text" not in self.df.columns:
                continue
            summary, conflicts, sizes = self._group_conflicts(key, attr)
            summary["examples"] = [
                {k: v for k, v in c.items() if k != "row_refs"} | {"first_row_refs": c["row_refs"][:5]}
                for c in conflicts[: self.max_examples]]
            res["attributes"][attr] = summary
            all_conflicts.extend(conflicts)
        res["attributes_missing_from_file"] = [a for a in ESSAY_LEVEL_ATTRIBUTES if a not in self.df.columns]
        if sizes is not None:
            res["rows_per_id"] = describe_numeric(sizes.to_numpy())
            dist = Counter(sizes.tolist())
            res["rows_per_id_histogram_first_30"] = {int(k): int(dist[k]) for k in sorted(dist)[:30]}
            self._check(f"{key}: rows in id-groups + blank-id rows == total rows",
                        int(sizes.sum()) + int(blank.sum()) == len(self.df),
                        f"{int(sizes.sum())} + {int(blank.sum())} vs {len(self.df)}")
        res["conflict_file"] = self._write_conflicts(key, all_conflicts)
        res["total_conflict_records"] = len(all_conflicts)
        return res

    def _write_conflicts(self, key, conflicts) -> str | None:
        if not conflicts:
            return None
        path = self.output_dir / f"conflicts_{key}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "attribute", "n_distinct_values", "n_rows",
                        "first_row_start_line", "row_refs(max 200)", "distinct_values(max 6; long text as hash)"])
            for c in conflicts:
                refs = c["row_refs"]
                w.writerow([c["id"], c["attribute"], c["n_distinct_values"], c["n_rows"],
                            c["first_row_start_line"],
                            ";".join(map(str, refs[:200])) + (";..." if len(refs) > 200 else ""),
                            " | ".join(c["values"])])
        return str(path)

    def audit_identifier_mappings(self, candidates) -> dict:
        """B2. Do two identifier columns map onto each other one-to-one?

        For each ordered pair (A, B): number of A values that co-occur with
        more than one B value. A one-to-one mapping means both directions
        report zero. Rows with a blank in either column are excluded and
        counted.
        """
        out = {}
        for a, b in permutations(candidates, 2):
            ac, ab = self._arrays(a)
            bc, bb = self._arrays(b)
            ok = np.flatnonzero(~ab & ~bb)
            df = pd.DataFrame({"a": ac[ok], "b": bc[ok], "row": ok})
            nb = df.groupby("a", sort=False)["b"].nunique()
            multi = nb[nb > 1]
            _, auniq = self._factorised(a)
            rows_per = df.groupby("a", sort=False).size()
            out[f"{a}->{b}"] = {
                "rows_used": int(len(ok)),
                "rows_excluded_blank": int(len(self.df) - len(ok)),
                f"distinct_{a}": int(nb.size),
                f"{a}_values_mapping_to_multiple_{b}": int(len(multi)),
                "max_distinct_targets_for_one_value": int(nb.max()) if len(nb) else 0,
                "rows_belonging_to_multi_target_values": int(rows_per[multi.index].sum()) if len(multi) else 0,
                "examples": [{"id": auniq[k], "n_targets": int(v), "n_rows": int(rows_per[k])}
                             for k, v in multi.sort_values(ascending=False).head(self.max_examples).items()],
            }
        if len(candidates) == 2:
            a, b = candidates
            out["one_to_one"] = (out[f"{a}->{b}"][f"{a}_values_mapping_to_multiple_{b}"] == 0
                                 and out[f"{b}->{a}"][f"{b}_values_mapping_to_multiple_{a}"] == 0)
        return out

    def recommend_grouping_key(self, id_results) -> dict:
        """B3. Rule-based recommendation for the essay grouping key.

        A candidate is "clean" if it has no blank identifiers and no
        *observed* inconsistency: no conflicting group for any CORE attribute
        (text, score, prompt, assignment, task) and no required attribute
        entirely blank in a group. Suspected identifier conversion
        (scientific-notation pattern; cause unverified) is recorded as a
        WARNING, not a blocker: it hurts provenance and joining to other
        sources, but only matters for grouping if it causes collisions, which
        the conflict checks would already show. Among clean candidates the one
        with the most distinct values is preferred (a coarser key would merge
        different essays). If none is clean the function returns ``None`` and
        lists the blockers: a human must decide; nothing is auto-deduplicated.
        A user override via ``--grouping-key`` is honoured but still reported.
        """
        evidence = {}
        for key, r in id_results.items():
            blockers, warnings = [], []
            if r["rows_missing_empty"] + r["rows_missing_whitespace_only"]:
                blockers.append("blank identifiers present")
            if r["sci_suspect_sci_distinct"]:
                warnings.append(f"{r['sci_suspect_sci_distinct']} distinct suspected-conversion scientific-notation "
                                "values (possible identifier conversion; cause unverified; not repairable from this file)")
            for a in CORE_ATTRIBUTES:
                s = r["attributes"].get(a)
                if s and s["groups_with_conflict"]:
                    blockers.append(f"{s['groups_with_conflict']} groups with conflicting {a}")
                if s and a in REQUIRED_PRESENT and s["groups_all_blank"]:
                    blockers.append(f"{s['groups_all_blank']} groups with {a} entirely blank")
            evidence[key] = {"clean": not blockers, "blockers": blockers, "warnings": warnings,
                             "distinct_values": r["distinct_values"]}
        clean = [k for k, e in evidence.items() if e["clean"]]
        chosen = max(clean, key=lambda k: evidence[k]["distinct_values"]) if clean else None
        source = "rule"
        if self.grouping_key_override:
            if self.grouping_key_override not in self.df.columns:
                raise AuditError(f"--grouping-key {self.grouping_key_override!r} is not a column")
            chosen, source = self.grouping_key_override, "user_override"
        return {"recommended_key": chosen, "source": source, "evidence": evidence,
                "note": ("No candidate passed every check; essay-level sections skipped."
                         if chosen is None else
                         "Recommendation is evidence-based, not a decision; conflicting records "
                         "are retained and listed in the conflicts_*.csv files.")}

    # ------------------------------------------------- essay-level table --
    def build_essay_table(self, key) -> pd.DataFrame:
        """One row per ``key`` value, using only fields that agree within the group.

        Value taken for each attribute = its first non-blank value in file order.
        ``consistent`` is True when no CORE attribute is multi-valued and the
        text is present; only those essays enter essay-level statistics. The
        excluded count is reported, never dropped silently.
        """
        kc, kb = self._arrays(key)
        valid = np.flatnonzero(~kb)
        base = pd.DataFrame({"k": kc[valid], "row": valid})
        table = base.groupby("k", sort=False).agg(first_row=("row", "min"), n_rows=("row", "size"))
        bad_groups: set = set()
        for attr in CORE_ATTRIBUTES:
            if attr not in self.df.columns:
                continue
            ac, ab = self._arrays(attr)
            d = pd.DataFrame({"k": kc[valid], "a": np.where(ab[valid], -1, ac[valid]), "row": valid})
            nb = d[d.a >= 0].sort_values("row")
            nun = nb.groupby("k", sort=False)["a"].nunique().reindex(table.index, fill_value=0)
            bad = (nun > 1) | ((nun == 0) & (attr in REQUIRED_PRESENT))
            bad_groups |= set(nun.index[bad])
            table[attr + "_row"] = nb.drop_duplicates("k").set_index("k")["row"].reindex(table.index)
        for attr in ("source_text", "essay_word_count"):
            if attr in self.df.columns:
                ac, ab = self._arrays(attr)
                d = pd.DataFrame({"k": kc[valid], "ok": ~ab[valid], "row": valid})
                nb = d[d.ok].sort_values("row")
                table[attr + "_row"] = nb.drop_duplicates("k").set_index("k")["row"].reindex(table.index)
        table["consistent"] = ~table.index.isin(list(bad_groups))
        self._essay_key = key
        return table

    def _essay_values(self, table, attr):
        """Fetch ``attr`` strings for each essay from its chosen row ('' if none)."""
        rows = table[attr + "_row"]
        col = self.df[attr].to_numpy()
        return pd.Series([col[int(r)] if pd.notna(r) else "" for r in rows], index=table.index)

    # ------------------------------------------------- C. labels / context --
    def audit_labels(self, table) -> dict:
        """C. Observed scores, prompt/task distributions, source-text availability.

        Observed score values are listed exactly as stored. Whether they match
        the *documented* rubric scale cannot be established from the CSV and is
        left as an explicit open question. Essay-level numbers use only
        consistent essays from ``table``.
        """
        res: dict = {}
        sc = self.df["holistic_essay_score"]
        row_vals = Counter(sc.map(lambda s: "<blank>" if s.strip() == "" else s))
        numeric = pd.to_numeric(pd.Series(list(row_vals)), errors="coerce")
        res["row_level_observed_score_values"] = dict(sorted(row_vals.items()))
        res["row_level_nonnumeric_nonblank_values"] = {
            v: row_vals[v] for v, num in zip(row_vals, numeric) if pd.isna(num) and v != "<blank>"}
        res["row_level_blank_scores"] = int(row_vals.get("<blank>", 0))
        res["all_observed_numeric_values_are_integers"] = bool(
            all(float(v).is_integer() for v, num in zip(row_vals, numeric) if pd.notna(num)))
        res["documented_scale"] = ("NOT VERIFIED: the dataset documentation was not available to "
                                   "this audit; observed values above must be compared with it.")

        cons = table[table.consistent]
        res["essays_total"] = int(len(table))
        res["essays_consistent"] = int(len(cons))
        res["essays_excluded_inconsistent_or_missing_core_field"] = int(len(table) - len(cons))
        score = self._essay_values(cons, "holistic_essay_score")
        res["essay_level_score_distribution"] = dict(sorted(Counter(score).items()))
        self._check("essay-level score counts sum to consistent essays",
                    sum(res["essay_level_score_distribution"].values()) == len(cons))

        for col, label in (("prompt_name", "prompt"), ("task", "task")):
            vals = self._essay_values(cons, col)
            res[f"essay_level_{label}_distribution"] = dict(Counter(vals).most_common())
            res[f"row_level_{label}_distribution"] = dict(Counter(self.df[col]).most_common())
        for col in ("competition_set", "provider"):
            if col in self.df.columns:
                res[f"row_level_{col}_distribution"] = dict(Counter(self.df[col]).most_common())

        prompt = self._essay_values(cons, "prompt_name")
        task = self._essay_values(cons, "task")
        pt = pd.crosstab(prompt, task)
        res["prompt_to_task_consistent"] = bool(((pt > 0).sum(axis=1) <= 1).all())
        res["prompts_mapping_to_multiple_tasks"] = int(((pt > 0).sum(axis=1) > 1).sum())

        avail = {}
        for col in ("assignment", "source_text"):
            if col not in self.df.columns:
                avail[col] = "column absent"
                continue
            rowblank = self._arrays(col)[1]
            entry = {"row_level_blank": int(rowblank.sum()),
                     "row_level_pct_blank": round(100 * rowblank.mean(), 3)}
            have = self._essay_values(cons, col).map(lambda s: s.strip() != "")
            by_task = pd.crosstab(task, have.map({True: "present", False: "missing"}))
            for lab in ("present", "missing"):
                if lab not in by_task.columns:
                    by_task[lab] = 0
            entry["essay_level_by_task"] = {
                t: {"present": int(by_task.loc[t, "present"]), "missing": int(by_task.loc[t, "missing"]),
                    "pct_missing": round(100 * by_task.loc[t, "missing"] / by_task.loc[t].sum(), 2)}
                for t in by_task.index}
            avail[col] = entry
        res["availability"] = avail
        return res

    # ------------------------------------------------------- D. length --
    def audit_lengths(self, table) -> dict:
        """D. Word counts of complete essays (rule: ``len(text.split())``).

        Thresholds (<100, >=100/300/500) are descriptive only. Compares the
        computed count with the supplied ``essay_word_count`` (essay-level,
        first non-blank value). Counts are computed once per distinct text.
        """
        cons = table[table.consistent].copy()
        codes, uniq = self._factorised("full_text")
        wc_u = np.array([count_words(s) for s in uniq])
        cons["words"] = wc_u[codes[cons["full_text_row"].astype(int).to_numpy()]]
        cons["score"] = self._essay_values(cons, "holistic_essay_score")
        cons["prompt"] = self._essay_values(cons, "prompt_name")
        w = cons["words"]
        res = {
            "counting_rule": "len(full_text.split()) - whitespace-separated chunks; not transformer tokens",
            "essays_measured": int(len(cons)),
            "overall": describe_numeric(w),
            "thresholds": {"below_100": int((w < 100).sum()), **{f"at_or_above_{t}": int((w >= t).sum())
                                                                   for t in LENGTH_THRESHOLDS}},
            "by_prompt": {p: describe_numeric(g.words) for p, g in sorted(cons.groupby("prompt"))},
            "by_score": {s: describe_numeric(g.words) for s, g in sorted(cons.groupby("score"))},
        }
        res["thresholds"]["check_below_plus_at_or_above_100_equals_total"] = (
            res["thresholds"]["below_100"] + res["thresholds"]["at_or_above_100"] == len(cons))
        self._check("length thresholds partition essays at 100", res["thresholds"]["check_below_plus_at_or_above_100_equals_total"])

        # independent re-implementation on a seeded random sample of distinct texts
        rng = random.Random(0)
        sample = rng.sample(range(len(uniq)), min(300, len(uniq)))
        agree = all(len(re.findall(r"\S+", uniq[i])) == wc_u[i] for i in sample)
        self._check("word counts: str.split() == regex \\S+ on 300 sampled texts", agree)

        if "essay_word_count" in self.df.columns:
            supplied = pd.to_numeric(self._essay_values(cons, "essay_word_count"), errors="coerce")
            ok = supplied.notna()
            diff = (cons.loc[ok, "words"] - supplied[ok])
            res["vs_supplied_essay_word_count"] = {
                "essays_with_numeric_supplied_count": int(ok.sum()),
                "essays_without": int((~ok).sum()),
                "exact_match": int((diff == 0).sum()),
                "abs_diff_le_1": int((diff.abs() <= 1).sum()),
                "abs_diff_le_5": int((diff.abs() <= 5).sum()),
                "abs_diff_gt_20": int((diff.abs() > 20).sum()),
                "abs_diff_gt_50": int((diff.abs() > 50).sum()),
                "abs_diff_gt_200": int((diff.abs() > 200).sum()),
                "computed_greater": int((diff > 0).sum()),
                "computed_smaller": int((diff < 0).sum()),
                "diff_computed_minus_supplied": describe_numeric(diff),
                "abs_diff": describe_numeric(diff.abs()),
            }
            nconf = self._group_conflicts(self._essay_key, "essay_word_count", collect_rows=False)[0]
            res["vs_supplied_essay_word_count"]["essay_groups_with_varying_supplied_count"] = nconf["groups_with_conflict"]
        return res

    # ------------------------------------------------- E. repeated text --
    def audit_repeated_text(self, candidates, id_results) -> dict:
        """E. Three kinds of repetition, kept separate.

        1. Several rows of the same id (expected if rows are annotations).
        2. Byte-identical text under *different* ids.
        3. Texts equal only after whitespace normalisation (exact variants).
        Matches are listed, never removed, and are not evidence of copying.
        Writes ``text_matches_<key>.csv`` with hashes and ids, no text.
        """
        tc, tb = self._arrays("full_text")
        nc, _ = self._arrays(NORMALISED_TEXT)
        res = {"distinct_nonblank_exact_texts": int(len(set(tc[~tb].tolist()))),
               "distinct_nonblank_normalised_texts": int(len(set(nc[~tb].tolist())))}
        _, tuniq = self._factorised("full_text")
        pairs = pd.DataFrame({"t": tc, "n": nc, "row": np.arange(len(tc))})[~tb]
        var = pairs.groupby("n")["t"].nunique()
        res["normalised_groups_with_multiple_exact_variants"] = int((var > 1).sum())
        res["per_key"] = {}
        for key in candidates:
            kc, kb = self._arrays(key)
            _, kuniq = self._factorised(key)
            ok = ~tb & ~kb
            d = pd.DataFrame({"t": tc[ok], "n": nc[ok], "k": kc[ok], "row": np.flatnonzero(ok)})
            r = {}
            sizes = d.groupby("k").size()
            r["same_id_repeated_rows"] = {
                "ids_with_more_than_one_row": int((sizes > 1).sum()),
                "extra_rows_beyond_first": int((sizes - 1).sum()),
                "multi_row_ids_sharing_one_exact_text": int(
                    ((d.groupby("k")["t"].nunique() == 1) & (sizes > 1)).sum()),
                "ids_with_multiple_exact_texts": int((d.groupby("k")["t"].nunique() > 1).sum()),
                "ids_with_multiple_exact_but_one_normalised_text": int(
                    ((d.groupby("k")["t"].nunique() > 1) & (d.groupby("k")["n"].nunique() == 1)).sum()),
            }
            rows_out = []
            ex = d.groupby("t")["k"].nunique()
            multi_t = ex[ex > 1].index
            sub = d[d.t.isin(multi_t)]
            for t, g in sub.groupby("t"):
                ids = sorted({kuniq[k] for k in g.k})
                rows_out.append(("exact_text_across_ids", _short_hash(tuniq[t]), len(ids), ids,
                                 len(g), [self._row_ref(x) for x in g.row]))
            r["exact_text_shared_by_different_ids"] = {
                "distinct_texts": int(len(multi_t)),
                "ids_involved": int(sub.k.nunique()),
                "rows_involved": int(len(sub)),
                "ids_per_text_max": int(ex.max()) if len(ex) else 0,
            }
            # normalised-only: normalised group spans >1 id AND has >1 exact variant
            nv = d.groupby("n").agg(ids=("k", "nunique"), exact=("t", "nunique"))
            mo = nv[(nv.ids > 1) & (nv.exact > 1)]
            sub2 = d[d.n.isin(mo.index)]
            for n_, g in sub2.groupby("n"):
                ids = sorted({kuniq[k] for k in g.k})
                rows_out.append(("normalised_only_match_across_ids", _short_hash(str(n_)), len(ids), ids,
                                 len(g), [self._row_ref(x) for x in g.row]))
            r["normalised_match_with_exact_variants_across_ids"] = {
                "normalised_texts": int(len(mo)), "ids_involved": int(sub2.k.nunique()),
                "rows_involved": int(len(sub2))}
            r["normalised_variants_confined_to_one_id"] = int(((nv.ids == 1) & (nv.exact > 1)).sum())
            if rows_out:
                path = self.output_dir / f"text_matches_{key}.csv"
                with open(path, "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["match_type", "text_hash10", "n_ids", "ids(max 20)", "n_rows", "row_refs(max 100)"])
                    for mt, h, ni, ids, nr, refs in rows_out:
                        w.writerow([mt, h, ni, ";".join(ids[:20]), nr, ";".join(map(str, refs[:100]))])
                r["match_file"] = str(path)
            res["per_key"][key] = r
        return res

    # --------------------------------------------------- F. test data --
    def audit_test_data(self) -> dict:
        """F. Record existence, size and SHA-256 of test-release files, bytes only.

        Files come from ``companion_files`` (explicit paths given by the
        user). If none are given, fall back to a narrow, non-recursive search
        of the training file's own directory for names containing "persuade"
        or sibling names with "train" swapped for test/holdout/eval. Nothing
        is parsed: labels and distributions are not inspected. A hash shows
        which bytes are present locally, not that they match the provider's
        release. NOTE: an earlier run searched only the old training
        directory, so "no test file found" described that location alone.
        """
        folder = self.source_path.parent
        name = self.source_path.name
        swaps = {name.replace("train", w) for w in ("test", "holdout", "eval")} - {name}
        if self.companion_files:
            scope = "explicit paths supplied by the user"
            paths = self.companion_files
        else:
            scope = (f"{folder} (non-recursive), names containing 'persuade' or sibling names {sorted(swaps)}")
            paths = [p for p in sorted(folder.iterdir())
                     if p != self.source_path and p.is_file()
                     and ("persuade" in p.name.lower() or p.name in swaps)]
        files = [file_fingerprint(p) for p in paths]
        present = [f for f in files if f["exists"]]
        if present:
            status = ("Test-release file(s) EXIST locally; bytes hashed only. Contents, labels and "
                      "distributions were NOT inspected. Authenticity against the provider's release is "
                      "unverified. Partition-integrity checks (id/text overlap) remain outstanding.")
        else:
            status = (f"No test file found in the searched scope ({scope}). This does not mean none exists "
                      "elsewhere. Test acquisition and partition-integrity checks remain outstanding.")
        return {"search_scope": scope, "files": files, "candidate_contents_inspected": False, "status": status}

    # ------------------------------------------------------- orchestration --
    def run(self) -> dict:
        """Run sections A-F in order and return the aggregate results dict."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc)
        R = self.results
        R["environment"] = {
            "command": self.command, "working_directory": str(Path.cwd()),
            "python": sys.version.split()[0], "executable": sys.executable,
            "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__,
            "started_utc": started.isoformat(timespec="seconds"),
        }
        prov = self.audit_provenance()
        prov.update(self.detect_delimiter())
        parsed = self.parse_structure()
        self.load_dataframe()
        missing_core = [c for c in CORE_ATTRIBUTES if c not in self.df.columns]
        if missing_core:
            raise AuditError(f"Required column(s) absent from the file: {missing_core}; refusing to "
                             "audit a structurally different dataset without a human decision.")
        prov["row_count_pandas"] = int(len(self.df))
        prov["equivalent_copies"] = []
        for p in self.equivalent_copies:
            fp = file_fingerprint(p)
            fp["sha256_matches_source"] = bool(fp.get("sha256") == prov["sha256"]) if fp["exists"] else None
            prov["equivalent_copies"].append(fp)
        self._check("csv-module record count == pandas row count",
                    parsed["data_records_csv_module"] == len(self.df),
                    f"{parsed['data_records_csv_module']} vs {len(self.df)}")
        R["A_provenance_and_structure"] = {"provenance": prov, "structure": parsed,
                                           "missing_values_by_column": self.audit_missing_values()}
        R["row_semantics"] = self.audit_row_semantics()

        cands = [c for c in CANDIDATE_ID_COLUMNS if c in self.df.columns]
        if not cands:
            raise AuditError(f"None of the candidate identifier columns {CANDIDATE_ID_COLUMNS} exist.")
        id_res = {c: self.audit_identifier_candidate(c) for c in cands}
        B = {"candidates": id_res, "identifier_mappings": self.audit_identifier_mappings(cands) if len(cands) > 1 else {}}
        B["grouping_key_recommendation"] = self.recommend_grouping_key(id_res)
        R["B_essay_level_consistency"] = B

        key = B["grouping_key_recommendation"]["recommended_key"]
        if key:
            table = self.build_essay_table(key)
            self._check("essay table rows == distinct non-blank ids", len(table) == id_res[key]["distinct_values"]
                        if key in id_res else True)
            R["C_labels_and_context"] = self.audit_labels(table)
            R["D_answer_length"] = self.audit_lengths(table)
        else:
            R["C_labels_and_context"] = R["D_answer_length"] = {"skipped": "no clean grouping key; see B"}
        R["E_repeated_text"] = self.audit_repeated_text(cands, id_res)
        R["F_test_data"] = self.audit_test_data()

        st = self.source_path.stat()
        final_sha = sha256_of_file(self.source_path)     # second full hash, after all processing
        unchanged = ((st.st_size, st.st_mtime_ns) == self._source_stat and final_sha == self._source_sha)
        prov["final_integrity_check"] = {"sha256_before": self._source_sha, "sha256_after": final_sha,
                                         "size_bytes_after": st.st_size, "unchanged": unchanged}
        self._check("source file SHA-256, size and mtime identical before and after audit", unchanged,
                    f"{self._source_sha[:12]} vs {final_sha[:12]}")
        R["validation"] = {"cross_checks": self.cross_checks,
                           "all_passed": all(c["passed"] for c in self.cross_checks)}
        R["environment"]["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out = to_python(R)
        out["run_id"] = results_fingerprint(out)
        return out
