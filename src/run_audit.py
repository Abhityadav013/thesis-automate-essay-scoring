"""Command-line entry point for the PERSUADE 2.0 dataset audit.

Example:
    .venv/bin/python src/run_audit.py \
        --source "$PERSUADE_TRAIN_CSV"

Only aggregates are printed; essay text never reaches the console.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from dataset_audit import AuditError, DatasetAuditor
from report import render_report

PROJECT = Path(__file__).resolve().parent.parent


def archive_previous(results_dir: Path, report: Path, notes: Path, archive_root: Path = PROJECT / "archive") -> str | None:
    """Copy (never move or delete) the previous run's outputs into ``archive/``.

    The folder is named after the old run's start time (from its JSON, else
    the file mtime) and is never overwritten, so earlier evidence survives
    every rerun. Returns the archive folder, or None if nothing existed.
    """
    old_json = results_dir / "audit_results.json"
    existing = [p for p in (old_json, report, notes, *sorted(results_dir.glob("*.csv"))) if p.is_file()]
    if not existing:
        return None
    stamp = None
    try:
        stamp = json.loads(old_json.read_text(encoding="utf-8"))["environment"]["started_utc"]
    except (OSError, KeyError, ValueError):
        pass
    if not stamp:
        stamp = datetime.fromtimestamp(existing[0].stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    base = archive_root / ("run_" + "".join(c for c in stamp if c.isalnum()))
    dest, n = base, 1
    while dest.exists():
        n += 1
        dest = Path(f"{base}_{n}")
    dest.mkdir(parents=True)
    for p in existing:
        shutil.copy2(p, dest / p.name)
    # Stale per-run CSVs would otherwise be mistaken for the new run's output.
    for p in results_dir.glob("*.csv"):
        if (dest / p.name).is_file():
            p.unlink()
    return str(dest)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Read-only audit of the PERSUADE 2.0 training CSV.")
    ap.add_argument("--source", type=Path, help="path to the training CSV (never modified); required unless --rerender")
    ap.add_argument("--rerender", action="store_true",
                    help="rebuild the Markdown report from the existing results JSON (no audit, no archive); "
                         "use after writing notes that quote the run ID")
    ap.add_argument("--results-dir", type=Path, default=PROJECT / "results")
    ap.add_argument("--report", type=Path, default=PROJECT / "reports" / "audit_report.md")
    ap.add_argument("--notes", type=Path, default=PROJECT / "reports" / "analyst_notes.md",
                    help="hand-written interpretation appended to the report if it exists")
    ap.add_argument("--companion-file", action="append", default=[], type=Path,
                    help="test-release file to record (exists/size/SHA-256, bytes only; never parsed). Repeatable.")
    ap.add_argument("--equivalent-copy", action="append", default=[], type=Path,
                    help="another copy of the training file to hash and compare. Repeatable.")
    ap.add_argument("--archive-note", default=None, help="(with --rerender) archive folder to cite in the report")
    ap.add_argument("--grouping-key", default=None,
                    help="override the evidence-based essay key (e.g. essay_id_comp)")
    args = ap.parse_args(argv)

    if args.rerender:
        results = json.loads((args.results_dir / "audit_results.json").read_text(encoding="utf-8"))
        args.report.write_text(render_report(results, args.notes, args.archive_note), encoding="utf-8")
        print(f"re-rendered {args.report} for run_id={results.get('run_id')}")
        return 0
    if args.source is None:
        ap.error("--source is required unless --rerender is given")

    # Archive BEFORE auditing: the audit overwrites results/*.csv as it runs.
    args.results_dir.mkdir(parents=True, exist_ok=True)
    archived = archive_previous(args.results_dir, args.report, args.notes)

    auditor = DatasetAuditor(args.source, args.results_dir, grouping_key=args.grouping_key,
                             companion_files=args.companion_file, equivalent_copies=args.equivalent_copy,
                             command=" ".join([sys.executable] + sys.argv))
    try:
        results = auditor.run()
    except AuditError as exc:
        print(f"AUDIT BLOCKED: {exc}", file=sys.stderr)
        return 2

    (args.results_dir / "audit_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(results, args.notes, archived), encoding="utf-8")

    prov = results["A_provenance_and_structure"]["provenance"]
    key = results["B_essay_level_consistency"]["grouping_key_recommendation"]["recommended_key"]
    print(f"rows={prov['row_count_pandas']:,} sha256={prov['sha256'][:16]}... recommended_key={key}")
    print(f"run_id={results['run_id']} archived_previous={archived}")
    print(f"validation all passed: {results['validation']['all_passed']}")
    print(f"wrote {args.results_dir/'audit_results.json'} and {args.report}")
    return 0 if results["validation"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
