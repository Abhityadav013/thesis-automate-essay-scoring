"""Write the PROPOSED FINAL-EVAL-001 inventory: saved models, checkpoint hashes, preprocessing artifacts, code and frozen records.

Hashes project files only. It never opens the official test files; their recorded byte hashes are copied from the earlier audit record.
Refuses to overwrite. The inventory becomes binding only when the owner approves FINAL-EVAL-001.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "docs" / "final_eval001_inventory.json"
RUNS = PROJECT / "results" / "encoder001_runs"


def sha(p):
    h = hashlib.sha256()
    with open(PROJECT / p, "rb") as f:
        while c := f.read(16 << 20):
            h.update(c)
    return h.hexdigest()


def main():
    if OUT.exists():
        sys.exit("REFUSING to overwrite " + str(OUT))
    rec = json.loads((PROJECT / "docs/encoder001_execution_record.json").read_text())
    ver = json.loads((RUNS / "verification.json").read_text())
    sel = json.loads((RUNS / "learning_rate_selection.json").read_text())
    audit = json.loads((PROJECT / "results/audit_results.json").read_text())["F_test_data"]["files"]
    txs = json.loads((PROJECT / "results/text001/selection.json").read_text())["selection"]
    enc = {}
    for lr in ("1e-5", "2e-5"):
        for s in (1, 2, 3):
            rid = f"lr{lr}_seed{s}"
            m = json.loads((RUNS / rid / "run_manifest.json").read_text())
            be = m["best_epoch"]["epoch"]
            enc[rid] = {"role": "primary" if lr == "2e-5" else "secondary", "learning_rate": float(lr), "seed": s, "best_epoch": be,
                        "weights": f"results/encoder001_runs/{rid}/best_epoch_weights.pt", "weights_sha256": sha(f"results/encoder001_runs/{rid}/best_epoch_weights.pt"),
                        "weights_sha256_in_manifest": m["best_epoch_weights"]["sha256"], "run_manifest_sha256": sha(f"results/encoder001_runs/{rid}/run_manifest.json"),
                        "validation_predictions": f"results/encoder001_runs/{rid}/predictions/epoch_{be}_validation_predictions.csv",
                        "validation_predictions_sha256": sha(f"results/encoder001_runs/{rid}/predictions/epoch_{be}_validation_predictions.csv"),
                        "validation_qwk": m["best_epoch"]["qwk"], "validation_mae": m["best_epoch"]["mae"], "standardiser": m["standardiser"],
                        "reload_verification": ver["phase4_reload"]["runs"][rid]["max_abs_raw_difference"]}
    ridge = {}
    for a in ("0p1", "1", "10", "100"):
        ridge[f"TEXT001-RIDGE-a{a}"] = {"role": "primary" if a == "1" else "secondary", "model": f"results/text001/fitted/TEXT001-RIDGE-a{a}_model.npz", "model_sha256": sha(f"results/text001/fitted/TEXT001-RIDGE-a{a}_model.npz"),
                                        "config": f"configs/text001/ridge_a{a}.json", "config_sha256": sha(f"configs/text001/ridge_a{a}.json"),
                                        "validation_predictions": f"results/text001/predictions/TEXT001-RIDGE-a{a}_validation_predictions.csv",
                                        "validation_predictions_sha256": sha(f"results/text001/predictions/TEXT001-RIDGE-a{a}_validation_predictions.csv")}
    inv = {
        "status": "PROPOSED; binding only on owner approval of FINAL-EVAL-001. Compiled without reading any test data.", "compiled_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_records": {"encoder_selected_learning_rate": sel["selection"]["selected_learning_rate"], "encoder_selection_file_sha256": sha("results/encoder001_runs/learning_rate_selection.json"),
                              "ridge_selected": txs["selected"], "ridge_selection_file_sha256": sha("results/text001/selection.json"),
                              "encoder_verification_sha256": sha("results/encoder001_runs/verification.json")},
        "encoder_runs": enc,
        "encoder_shared_artifacts": {"pretrained_weights": ("data/models/microsoft__deberta-v3-base/pytorch_model.bin", rec["inputs"]["data/models/microsoft__deberta-v3-base/pytorch_model.bin"]),
                                     "model_config": ("data/models/microsoft__deberta-v3-base/config.json", rec["inputs"]["data/models/microsoft__deberta-v3-base/config.json"]),
                                     "sentencepiece_model": ("data/tokenizers/microsoft__deberta-v3-base/spm.model", rec["inputs"]["data/tokenizers/microsoft__deberta-v3-base/spm.model"]),
                                     "inference": {"input_policy": "even non-overlapping chunks of at most 510 content tokens, [CLS] chunk [SEP]", "pooling": "mean over all content tokens", "head": "dropout (inactive in eval) + Linear(768,1)",
                                                   "precision": "float32", "device": "mps, PYTORCH_ENABLE_MPS_FALLBACK=0", "validation_micro_batch_essays": 8, "target": "raw prediction = z * training std + training mean"}},
        "text001_ridge": ridge,
        "text001_shared_artifacts": {p: sha(p) for p in ["results/text001/fitted/vocabulary_terms.json", "results/text001/fitted/idf.npy", "configs/text001/tfidf_vectorizer.json", "results/text001/feature_diagnostics.json"]},
        "controls": {"fitted_parameters": "results/eval001/fitted_parameters.json", "fitted_parameters_sha256": sha("results/eval001/fitted_parameters.json"),
                     "length_group_boundaries": "results/eval001/length_group_boundaries.json", "length_group_boundaries_sha256": sha("results/eval001/length_group_boundaries.json"),
                     "configs": {p: sha(p) for p in ["configs/eval001/training_mean.json", "configs/eval001/length_only_ols.json"]}},
        "data_and_split": {p: sha(p) for p in ["data/prepared/development_essays.csv", "data/splits/split_membership.csv", "policies/CC-001_exclusion_manifest.json"]},
        "frozen_specifications": {p: sha(p) for p in ["docs/evaluation_protocol.md", "docs/text001_specification.md", "docs/encoder001_specification.md", "docs/split_specification.md",
                                                       "docs/encoder001_execution_record.json", "docs/encoder001_recovery_amendment_R1.json"]},
        "code": {p: sha(p) for p in ["src/evaluation.py", "src/controls.py", "src/text001.py", "src/encoder001_model.py", "src/encoder001_tokenization.py", "src/final_eval_uncertainty.py", "src/prepare_training.py", "src/dataset_audit.py"]},
        "official_test_files_recorded_byte_hashes": {Path(f["path"]).name: {"sha256": f["sha256"], "size_bytes": f["size_bytes"], "mtime_utc": f["mtime_utc"], "source": "results/audit_results.json (earlier audit; not recomputed here)"} for f in audit},
        "test_set_known_facts_without_labels": {"records": 112117, "distinct_essay_id_comp": 10402, "text_columns_read_so_far": ["essay_id", "essay_id_comp", "full_text"], "labels_read": False,
                                                "within_test_normalised_texts_shared_by_multiple_ids": 0, "one_normalised_text_shared_with_excluded_training_essay": "see policies/CC-001_exclusion_manifest.json (IDs not distributed)"}}
    OUT.write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
