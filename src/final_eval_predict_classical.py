"""CLI: Ridge and control predictions for one split (validation = reproduction gate; test = blind inference). Writes prediction files without any score column."""
import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from final_eval_systems import classical_predictions  # noqa: E402


def load_table(split: str) -> pd.DataFrame:
    if split == "validation":
        dev = pd.read_csv(PROJECT / "data/prepared/development_essays.csv", dtype=str, na_filter=False, usecols=["essay_id_comp", "duplicate_group_key", "full_text", "computed_word_count"])
        mem = pd.read_csv(PROJECT / "data/splits/split_membership.csv", dtype=str, usecols=["essay_id_comp", "split"])
        t = dev.merge(mem, on="essay_id_comp", validate="one_to_one")
        t = t[t["split"] == "validation"].reset_index(drop=True)
    else:
        t = pd.read_csv(PROJECT / "results/final_eval001/data/test_essays_prepared.csv", dtype=str, na_filter=False, usecols=["essay_id_comp", "duplicate_group_key", "full_text", "computed_word_count"])
    t["computed_word_count"] = t["computed_word_count"].astype(int)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = load_table(a.split)
    for name, fr in classical_predictions(t).items():
        dest = a.out / f"{name}_{a.split}_predictions.csv"
        if dest.exists():
            sys.exit(f"REFUSING to overwrite {dest}")
        fr.to_csv(dest, index=False, lineterminator="\n")
        print("wrote", dest, len(fr), flush=True)


if __name__ == "__main__":
    main()
