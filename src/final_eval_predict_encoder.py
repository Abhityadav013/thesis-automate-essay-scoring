"""CLI: predictions of ONE saved encoder run (best-epoch weights) for one split, in a fresh process. Same code and settings for the validation reproduction gate
and the test inference: eval mode, no gradients, float32, MPS with CPU fallback disabled, essays in table order, micro-batch 8, chunk budget 510."""
import os
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from dataset_audit import sha256_of_file  # noqa: E402
from encoder001_model import EssayRegressor, from_z, load_pretrained_encoder, predict_z  # noqa: E402
from encoder001_pilot import device_sync, memory_sample  # noqa: E402
from encoder001_tokenization import DirectTokenizer  # noqa: E402
from final_eval_predict_classical import load_table  # noqa: E402
from final_eval_systems import prediction_frame  # noqa: E402

WEIGHTS_DIR = PROJECT / "data" / "models" / "microsoft__deberta-v3-base"
MICRO_BATCH, BUDGET, DEVICE = 8, 510, "mps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dest = a.out / f"{a.run}_{a.split}_predictions.csv"
    if dest.exists():
        sys.exit(f"REFUSING to overwrite {dest}")
    a.out.mkdir(parents=True, exist_ok=True)
    man = json.loads((PROJECT / "results" / "encoder001_runs" / a.run / "run_manifest.json").read_text())
    wfile = PROJECT / "results" / "encoder001_runs" / a.run / "best_epoch_weights.pt"
    assert sha256_of_file(wfile) == man["best_epoch_weights"]["sha256"], "best-epoch weights differ from the manifest"
    t = load_table(a.split)
    tok = DirectTokenizer(PROJECT / "data" / "tokenizers" / "microsoft__deberta-v3-base" / "spm.model")
    ids = [tok.encode_content(x) for x in t["full_text"]]
    t0 = time.perf_counter()
    model = EssayRegressor(load_pretrained_encoder(WEIGHTS_DIR, device=DEVICE, dtype=torch.float32)).to(DEVICE)
    model.load_state_dict(torch.load(wfile, map_location="cpu", weights_only=True))
    model.to(DEVICE)
    z, info = predict_z(model, ids, MICRO_BATCH, DEVICE, BUDGET, device_sync(DEVICE))
    raw = from_z(z, man["standardiser"]["mean"], man["standardiser"]["std"])
    fr = prediction_frame(t["essay_id_comp"], t["duplicate_group_key"], raw)
    tmp = dest.with_name(dest.name + ".tmp")
    fr.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, dest)
    meta = {"run": a.run, "split": a.split, "essays": len(fr), "chunks": info["n_chunks"], "seconds": time.perf_counter() - t0, "memory": memory_sample(DEVICE), "torch": torch.__version__,
            "weights_sha256": man["best_epoch_weights"]["sha256"], "micro_batch": MICRO_BATCH, "device": DEVICE, "precision": "float32", "output_sha256": sha256_of_file(dest)}
    (a.out / f"{a.run}_{a.split}_inference_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print(json.dumps(meta, default=float), flush=True)


if __name__ == "__main__":
    main()
