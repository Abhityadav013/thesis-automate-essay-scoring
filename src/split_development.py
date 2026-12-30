"""Fixed training/validation split of the development pool (SPLIT-001).

Research purpose: later stages must fit on a training part and select models on
a validation part, with the official test set kept for final evaluation. The
split therefore has to be made once, be reproducible, and keep identical or
whitespace-matching essays on the same side. The full rules are written in
``docs/split_specification.md`` (written before this code was run).

The split reads no essay text and never touches the official test set; it works
from the prepared table's identifiers, prompt, score and duplicate-group key.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit import sha256_of_file, to_python
from exclusions import excluded_ids, load_manifest

SPLIT_ID = "SPLIT-001"
SEED = 42
VAL_FRACTION = Fraction(1, 5)
USECOLS = ("essay_id_comp", "duplicate_group_key", "prompt_name", "holistic_essay_score",
           "duplicate_group_size", "n_annotation_records")
ALGORITHM = (
    "Groups = duplicate_group_key. Strata = (prompt_name, holistic_essay_score) at group level. "
    "Per stratum with n groups: n=1 -> train (rare-stratum exception); n>=2 -> validation quota "
    "k=floor(n*1/5+1/2) clamped to [1, n-1]. Groups in a stratum are ordered ascending by "
    "SHA-256('<seed>|<prompt>|<score>|<group_key>'); the first k go to validation. Strata processed in "
    "sorted (prompt, numeric score) order. No RNG stream is used; membership does not depend on input row order.")


class SplitError(RuntimeError):
    """The split cannot be made honestly; nothing is written."""


def validation_quota(n: int, fraction: Fraction = VAL_FRACTION) -> int:
    """Validation groups for a stratum of ``n`` groups.

    n < 2 -> 0 (the lone group stays in training). Otherwise round-half-up of
    n x fraction using exact integer arithmetic, clamped to [1, n-1] so each
    side keeps at least one group. Example: n=2 -> 1, n=5 -> 1, n=12 -> 2.
    """
    if n < 2:
        return 0
    k = (2 * n * fraction.numerator + fraction.denominator) // (2 * fraction.denominator)
    return min(max(k, 1), n - 1)


def order_key(seed: int, prompt: str, score: int, group_key: str) -> str:
    """Seeded, deterministic ordering key (see specification, rule 5)."""
    return hashlib.sha256(f"{seed}|{prompt}|{score}|{group_key}".encode("utf-8")).hexdigest()


def build_groups(df: pd.DataFrame) -> pd.DataFrame:
    """One row per duplicate group; stops if a group has >1 prompt or >1 score.

    Assumption being tested: all members of a duplicate group share prompt
    and score. If it fails, assigning the group to one stratum would be
    arbitrary, so the split must stop (SplitError).
    """
    g = df.groupby("duplicate_group_key", sort=True)
    n_prompt, n_score = g["prompt_name"].nunique(), g["holistic_essay_score"].nunique()
    bad = sorted(set(n_prompt[n_prompt > 1].index) | set(n_score[n_score > 1].index))
    if bad:
        raise SplitError(f"{len(bad)} duplicate group(s) have inconsistent prompt or score (first: {bad[:5]}); split stopped.")
    groups = g.agg(prompt_name=("prompt_name", "first"), score=("holistic_essay_score", "first"),
                   n_essays=("essay_id_comp", "size")).reset_index()
    groups["score"] = groups["score"].astype(int)
    return groups


def assign_groups(groups: pd.DataFrame, seed: int = SEED, fraction: Fraction = VAL_FRACTION) -> pd.DataFrame:
    """Assign each group to train/validation by the stratified rule.

    Returns the groups with columns ``split``, ``stratum_groups`` and
    ``rare_stratum_exception``. Does not look at input order: strata and
    groups are sorted before anything is decided.
    """
    out = []
    for (prompt, score), s in sorted(groups.groupby(["prompt_name", "score"], sort=False), key=lambda kv: (kv[0][0], kv[0][1])):
        s = s.assign(_k=[order_key(seed, prompt, score, k) for k in s["duplicate_group_key"]]).sort_values("_k")
        n = len(s)
        k = validation_quota(n, fraction)
        split = ["validation"] * k + ["train"] * (n - k)
        out.append(s.assign(split=split, stratum_groups=n, rare_stratum_exception=(n == 1)).drop(columns="_k"))
    return pd.concat(out, ignore_index=True)


def membership_table(df: pd.DataFrame, assigned: pd.DataFrame) -> pd.DataFrame:
    """Essay-level membership in the development file's row order (no essay text)."""
    m = df[["essay_id_comp", "duplicate_group_key"]].merge(
        assigned[["duplicate_group_key", "split", "prompt_name", "score", "stratum_groups", "rare_stratum_exception"]],
        on="duplicate_group_key", how="left", validate="many_to_one")
    return m.rename(columns={"score": "holistic_essay_score"})


def membership_hash(m: pd.DataFrame) -> str:
    """Order-independent fingerprint of who is in which split."""
    lines = sorted(f"{a}|{b}" for a, b in zip(m["essay_id_comp"], m["split"]))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def summarise(m: pd.DataFrame) -> dict:
    """Counts and proportions needed for the report (aggregates only)."""
    total = len(m)
    out = {"essays_total": total}
    for sp in ("train", "validation"):
        s = m[m["split"] == sp]
        out[sp] = {"essays": len(s), "essay_fraction": round(len(s) / total, 5), "groups": int(s["duplicate_group_key"].nunique()),
                   "score": {str(k): int(v) for k, v in s["holistic_essay_score"].value_counts().sort_index().items()},
                   "prompt": {k: int(v) for k, v in s["prompt_name"].value_counts().sort_index().items()}}
    out["groups_total"] = int(m["duplicate_group_key"].nunique())
    out["group_fraction_validation"] = round(out["validation"]["groups"] / out["groups_total"], 5)
    pt = pd.crosstab([m["prompt_name"], m["holistic_essay_score"]], m["split"]).reindex(columns=["train", "validation"], fill_value=0)
    out["prompt_score_counts"] = [{"prompt_name": p, "score": int(sc), "train": int(r["train"]), "validation": int(r["validation"])}
                                  for (p, sc), r in pt.iterrows()]
    grp = m.drop_duplicates("duplicate_group_key").groupby(["prompt_name", "holistic_essay_score"]).size()
    out["strata"] = len(grp)
    sizes = grp.value_counts().sort_index()
    out["strata_by_group_count"] = {int(k): int(v) for k, v in sizes.items()}
    return out


def exceptions_and_limits(m: pd.DataFrame, summary: dict) -> dict:
    """Rare-stratum exceptions and the coverage limitations they cause."""
    exc = m[m["rare_stratum_exception"]].drop_duplicates("duplicate_group_key")
    one_val = [r for r in summary["prompt_score_counts"] if r["validation"] == 0]
    lists = [{"prompt_name": r["prompt_name"], "score": r["score"], "train_essays": r["train"]} for r in one_val]
    return {
        "rare_stratum_exceptions": [{"prompt_name": r["prompt_name"], "score": int(r["holistic_essay_score"]),
                                     "duplicate_group_key": r["duplicate_group_key"], "assigned": "train"} for _, r in exc.iterrows()],
        "prompt_score_cells_with_no_validation_essays": lists,
        "validation_essays_per_cell_min_nonzero": min([r["validation"] for r in summary["prompt_score_counts"] if r["validation"]] or [0]),
        "cells_with_fewer_than_5_validation_essays": sum(1 for r in summary["prompt_score_counts"] if r["validation"] < 5),
        "cells_total": len(summary["prompt_score_counts"]),
    }


class DevelopmentSplitter:
    """Runs and records the split; refuses to run twice."""

    def __init__(self, development_csv, prepared_manifest, exclusion_manifest, spec_path, out_dir,
                 seed=SEED, command=None):
        self.dev = Path(development_csv)
        self.prepared_manifest = Path(prepared_manifest)
        self.exclusion_manifest = Path(exclusion_manifest)
        self.spec = Path(spec_path)
        self.out_dir = Path(out_dir)
        self.seed = seed
        self.command = command or " ".join(sys.argv)

    def run(self) -> dict:
        started = datetime.now(timezone.utc)
        membership_path = self.out_dir / "split_membership.csv"
        if membership_path.exists():
            raise SplitError(f"{membership_path} already exists; refusing to re-split (one seed, one run).")
        if not self.spec.is_file():
            raise SplitError("Written split specification is missing; write it before splitting.")
        prep = json.loads(self.prepared_manifest.read_text(encoding="utf-8"))
        dev_sha = sha256_of_file(self.dev)
        if dev_sha != prep["output"]["sha256"] or not prep.get("verification_all_passed"):
            raise SplitError("Prepared file does not match its preparation manifest (or that run failed verification).")
        cc = load_manifest(self.exclusion_manifest)
        df = pd.read_csv(self.dev, usecols=list(USECOLS), dtype=str, na_filter=False, encoding="utf-8")
        if len(df) != prep["counts"]["essays"] or not df["essay_id_comp"].is_unique:
            raise SplitError("Essay count/uniqueness differs from the preparation manifest.")
        if excluded_ids(cc) & set(df["essay_id_comp"]):
            raise SplitError("An essay excluded by CC-001 is present in the development pool.")

        groups = build_groups(df)                                   # stops on inconsistent prompt/score
        sizes_ok = (df.groupby("duplicate_group_key").size().reindex(groups["duplicate_group_key"]).to_numpy()
                    == groups["n_essays"].to_numpy()).all()
        assigned = assign_groups(groups, self.seed)
        m = membership_table(df, assigned)
        if m["split"].isna().any():
            raise SplitError("Some essays received no assignment.")

        # reproducibility evidence: same input & seed again, and with the input rows in a different order
        again = membership_table(df, assign_groups(build_groups(df), self.seed))
        shuffled = df.sample(frac=1.0, random_state=0)
        shuf = membership_table(shuffled, assign_groups(build_groups(shuffled), self.seed))
        h = membership_hash(m)
        repro = {"rerun_identical": membership_hash(again) == h, "row_order_independent": membership_hash(shuf) == h}
        if not all(repro.values()):
            raise SplitError(f"Split is not reproducible: {repro}")

        summary = summarise(m)
        limits = exceptions_and_limits(m, summary)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        m.to_csv(membership_path, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n", encoding="utf-8")
        manifest = {
            "split_id": SPLIT_ID, "seed": self.seed, "seed_attempts": 1, "validation_fraction_target": str(VAL_FRACTION),
            "algorithm": ALGORITHM,
            "command": self.command, "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                            "platform": platform.platform()},
            "inputs": {"development_essays": {"path": str(self.dev), "sha256": dev_sha, "essays": int(len(df))},
                       "preparation_manifest": {"path": str(self.prepared_manifest), "sha256": sha256_of_file(self.prepared_manifest)},
                       "exclusion_manifest": {"path": str(self.exclusion_manifest), "sha256": cc["_sha256"],
                                              "policy_id": cc["policy_id"], "excluded_essay_id_comp": sorted(excluded_ids(cc))},
                       "specification": {"path": str(self.spec), "sha256": sha256_of_file(self.spec)},
                       "official_test_set": "not read, not an input"},
            "output": {"membership_csv": str(membership_path), "sha256": sha256_of_file(membership_path),
                       "membership_fingerprint": h, "columns": list(m.columns)},
            "group_sizes_consistent_with_input": bool(sizes_ok),
            "reproducibility": repro,
            "summary": summary, "limits": limits,
        }
        manifest = to_python(manifest)
        (self.out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest


def render_split_report(man: dict) -> str:
    """Readable report of the split (aggregates only)."""
    s, lim = man["summary"], man["limits"]
    L = [f"# Split report: {man['split_id']}", "",
         f"Command: `{man['command']}`  ", f"Started/finished (UTC): {man['started_utc']} / {man['finished_utc']}  ",
         f"Seed {man['seed']} (attempts: {man['seed_attempts']}); Python {man['environment']['python']}, pandas {man['environment']['pandas']}, numpy {man['environment']['numpy']}", "",
         "No preprocessing, features, models or test-set evaluation were used. The official test set was not read.", "",
         "## Algorithm", "", man["algorithm"], "",
         "## Inputs and outputs (SHA-256)", "",
         f"- Development pool: `{man['inputs']['development_essays']['path']}` `{man['inputs']['development_essays']['sha256']}`",
         f"- Preparation manifest: `{man['inputs']['preparation_manifest']['sha256']}`; exclusion manifest ({man['inputs']['exclusion_manifest']['policy_id']}): `{man['inputs']['exclusion_manifest']['sha256']}`",
         f"- Specification: `{man['inputs']['specification']['path']}` `{man['inputs']['specification']['sha256']}`",
         f"- Membership: `{man['output']['membership_csv']}` `{man['output']['sha256']}` (order-independent fingerprint `{man['output']['membership_fingerprint']}`)", "",
         "## Counts", "", "| subset | essays | share of essays | duplicate groups |", "|---|---|---|---|"]
    for sp in ("train", "validation"):
        L.append(f"| {sp} | {s[sp]['essays']:,} | {100 * s[sp]['essay_fraction']:.2f}% | {s[sp]['groups']:,} |")
    L += [f"| total | {s['essays_total']:,} | 100% | {s['groups_total']:,} |", "",
          f"Achieved validation share: {100 * s['validation']['essay_fraction']:.2f}% of essays ({100 * s['group_fraction_validation']:.2f}% of groups); "
          "target was about 20%. Not adjusted by breaking groups.", "",
          "## Scores", "", "| score | train | validation | validation share |", "|---|---|---|---|"]
    for k in s["train"]["score"]:
        t, v = s["train"]["score"][k], s["validation"]["score"].get(k, 0)
        L.append(f"| {k} | {t:,} | {v:,} | {100 * v / (t + v):.1f}% |")
    L += ["", "## Prompts", "", "| prompt | train | validation | validation share |", "|---|---|---|---|"]
    for k in s["train"]["prompt"]:
        t, v = s["train"]["prompt"][k], s["validation"]["prompt"].get(k, 0)
        L.append(f"| {k} | {t:,} | {v:,} | {100 * v / (t + v):.1f}% |")
    L += ["", "## Prompt x score counts (train / validation)", ""]
    pts = pd.DataFrame(s["prompt_score_counts"])
    cells = pts.assign(c=pts["train"].astype(str) + " / " + pts["validation"].astype(str)).pivot(index="prompt_name", columns="score", values="c").fillna("0 / 0")
    L += ["| prompt | " + " | ".join(f"score {c}" for c in cells.columns) + " |", "|---|" + "---|" * len(cells.columns)]
    L += [f"| {p} | " + " | ".join(r) + " |" for p, r in cells.iterrows()]
    L += ["", "## Strata, exceptions and coverage limits", "",
          f"- Strata (prompt x score with at least one group): {s['strata']}; strata by number of groups: {s['strata_by_group_count']}",
          f"- Rare-stratum exceptions (single group, assigned to train): {len(lim['rare_stratum_exceptions'])}"]
    L += [f"  - {e['prompt_name']}, score {e['score']} (group `{e['duplicate_group_key']}`)" for e in lim["rare_stratum_exceptions"]]
    L += [f"- Prompt-score cells with no validation essays: {len(lim['prompt_score_cells_with_no_validation_essays'])} of {lim['cells_total']}",
          f"- Cells with fewer than 5 validation essays: {lim['cells_with_fewer_than_5_validation_essays']} of {lim['cells_total']} "
          "(per-cell validation estimates will be unstable)", "",
          "Limitations: validation shares prompts with training (seen-prompt performance only); only identical or "
          "whitespace-normalised text is kept together; no student identifiers exist; the documented score scale is unverified.", "",
          "## Reproducibility", "", f"- Rerun with same input and seed identical: {man['reproducibility']['rerun_identical']}",
          f"- Identical when input rows are reordered: {man['reproducibility']['row_order_independent']}", ""]
    return "\n".join(L)
