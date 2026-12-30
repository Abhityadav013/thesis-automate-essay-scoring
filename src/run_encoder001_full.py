"""CLI: the six ENCODER-001 full runs, strictly sequential (never two training jobs at once).

``PYTORCH_ENABLE_MPS_FALLBACK=0`` is set BEFORE PyTorch is imported, as in the pilot. Hardware settings are those the pilot rule selected:
micro-batch 1, gradient accumulation 16, gradient checkpointing off, float32. Nothing here reads the official test set, adds learning rates,
seeds or models, or changes a setting based on validation scores.
"""
import os
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import argparse  # noqa: E402
import signal  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from dataset_audit import sha256_of_file, to_python  # noqa: E402
from encoder001_model import EssayRegressor, fit_standardiser, load_pretrained_encoder, select_learning_rate, set_seed  # noqa: E402
from encoder001_tokenization import DirectTokenizer  # noqa: E402
from encoder001_train import CheckpointedStop, Data, RunControl, RunSpec, StopForReview, free_gib, train_run  # noqa: E402

OUT = PROJECT / "results" / "encoder001_runs"
RECORD = PROJECT / "docs" / "encoder001_execution_record.json"
AMENDMENT_R1 = PROJECT / "docs" / "encoder001_recovery_amendment_R1.json"     # added after the 21 Oct slowdown; supplies the hashes of the amended code
STOP_REQUEST = OUT / "STOP_REQUEST"
EXIT_MORE_RUNS, EXIT_STOP_REVIEW, EXIT_CHECKPOINTED = 10, 3, 4
WEIGHTS_DIR = PROJECT / "data" / "models" / "microsoft__deberta-v3-base"


def run_id(lr, seed):
    return f"lr{lr:.0e}_seed{seed}".replace("e-0", "e-")


def load_data() -> Data:
    dev = pd.read_csv(PROJECT / "data" / "prepared" / "development_essays.csv", dtype=str, na_filter=False,
                      usecols=["essay_id_comp", "full_text", "holistic_essay_score", "prompt_name", "computed_word_count", "duplicate_group_key"])
    mem = pd.read_csv(PROJECT / "data" / "splits" / "split_membership.csv", usecols=["essay_id_comp", "split"], dtype=str)
    df = dev.merge(mem, on="essay_id_comp", validate="one_to_one")
    tr, va = df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "validation"].reset_index(drop=True)
    assert (len(tr), len(va)) == (12473, 3120), (len(tr), len(va))
    assert set(df["split"]) == {"train", "validation"}, "unexpected split labels (the official test set must never appear here)"
    tok = DirectTokenizer(PROJECT / "data" / "tokenizers" / "microsoft__deberta-v3-base" / "spm.model")
    ytr = tr["holistic_essay_score"].astype(int).to_numpy()
    mean, std = fit_standardiser(ytr)
    meta = va[["essay_id_comp", "duplicate_group_key", "prompt_name"]].copy()
    meta["computed_word_count"] = va["computed_word_count"].astype(float)
    meta["true_score"] = va["holistic_essay_score"].astype(int)
    bounds = json.loads((PROJECT / "results" / "eval001" / "length_group_boundaries.json").read_text())
    return Data(train_ids=[tok.encode_content(t) for t in tr["full_text"]], train_y=ytr, val_ids=[tok.encode_content(t) for t in va["full_text"]], val_meta=meta,
                bounds=bounds, mean=mean, std=std, extra={"train_chunks": None})


def check_integrity(rec):
    assert sha256_of_file(PROJECT / "docs" / "encoder001_specification.md") == rec["frozen"]["specification"], "frozen specification changed"
    for p, h in rec["frozen"]["configs"].items():
        assert sha256_of_file(PROJECT / p) == h, f"{p} changed"
    for p, h in rec["inputs"].items():
        assert sha256_of_file(PROJECT / p) == h, f"input {p} changed since the execution record"
    code = rec["code"]
    if AMENDMENT_R1.exists():                               # the original record stays frozen; amended code is checked against the dated amendment
        code = {**code, **json.loads(AMENDMENT_R1.read_text())["code_after"]}
    for p, h in code.items():
        assert sha256_of_file(PROJECT / p) == h, f"code {p} changed since the execution record / recovery amendment"


def install_stop_handlers():
    """SIGTERM/SIGINT request a graceful stop (checkpoint at the next optimiser-step boundary). A second signal exits at once WITHOUT a checkpoint."""
    flag = {"signal": None}

    def on_signal(signum, frame):
        if flag["signal"] is not None:
            print("second signal: exiting immediately WITHOUT a checkpoint", file=sys.stderr, flush=True)
            os._exit(130)
        flag["signal"] = signum
        print(f"signal {signum} received: will checkpoint at the next optimiser-step boundary and stop", flush=True)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    return flag


def pending_runs(order, out=OUT):
    """Runs without a completed manifest, in the fixed order: completed runs are skipped, never rerun."""
    return [item for item in order if not (Path(out) / run_id(item["lr"], item["seed"]) / "run_manifest.json").exists()]


def append_handover(rid, manifest):
    be = manifest["best_epoch"]
    lines = [f"\n\n## Update, {datetime.now(timezone.utc).strftime('%d %B %Y %H:%M UTC')} (Claude, automatic): ENCODER-001 run {rid} completed\n",
             f"Best epoch {be['epoch']}: validation QWK {be['qwk']:.4f}, MAE {be['mae']:.4f}. Wall time {manifest['wall_seconds'] / 3600:.2f} h. All epochs: " +
             "; ".join(f"epoch {e['epoch']} QWK {e['qwk']:.4f} MAE {e['mae']:.4f}" for e in manifest["epochs"]) +
             f". Outputs in `results/encoder001_runs/{rid}/`. No settings were changed in response to validation scores.\n"]
    with open(PROJECT / "CONTEXT_HANDOVER.md", "a", encoding="utf-8") as f:
        f.writelines(lines)


def prune_recovery(rdir: Path, manifest):
    """Disk policy (execution record): after a run completes, its large recovery checkpoint is deleted; its hash, size and progress stay in the manifest."""
    p = rdir / "recovery" / "current.pt"
    info = {"deleted": str(p), "bytes": p.stat().st_size, "sha256": manifest["recovery_checkpoint_final"]["sha256"], "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reason": "disk policy: 20 GiB free at launch; best-epoch weights are kept for every run"}
    p.unlink()
    (rdir / "recovery_pruned.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="resume the single interrupted run (running status + recovery checkpoint) instead of refusing")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--single-run", action="store_true", help="process exactly one run (the first not completed) then exit; exit code 10 = more runs remain (fresh process per run)")
    a = ap.parse_args(argv)
    rec = json.loads(RECORD.read_text())
    check_integrity(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "RUNNING.lock"
    if lock.exists():
        print(f"REFUSING: {lock} exists (another driver may be running, or a previous one died; inspect before removing)", file=sys.stderr)
        return 2
    stop_file = OUT / "STOP_FOR_REVIEW.json"
    ckpt_stop_file = OUT / "STOPPED_CHECKPOINTED.json"
    if STOP_REQUEST.exists():
        print(f"REFUSING: stale {STOP_REQUEST} exists; remove it deliberately", file=sys.stderr)
        return 2
    if ckpt_stop_file.exists() and not a.resume:
        print(f"REFUSING: {ckpt_stop_file} exists (a checkpointed stop); inspect it and restart with --resume", file=sys.stderr)
        return 2
    if stop_file.exists():
        print(f"REFUSING: {stop_file} exists; review it first", file=sys.stderr)
        return 2
    lock.write_text(json.dumps({"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    stop_flag = install_stop_handlers()
    try:
        if ckpt_stop_file.exists():                           # --resume after a checkpointed stop: archive the marker, never delete it
            arch = OUT / "recovery_attempts"
            arch.mkdir(exist_ok=True)
            ckpt_stop_file.rename(arch / f"STOPPED_CHECKPOINTED_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
        assert a.device != "mps" or torch.backends.mps.is_available()
        gstart_path = OUT / "global_start.json"
        if not gstart_path.exists():
            gstart_path.write_text(json.dumps({"global_start_posix": time.time(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
        gstart = json.loads(gstart_path.read_text())["global_start_posix"]
        t0 = time.perf_counter()
        data = load_data()
        print(f"data ready in {time.perf_counter() - t0:.0f}s: {len(data.train_ids)} train / {len(data.val_ids)} validation essays; standardiser mean {data.mean:.4f} std {data.std:.4f}", flush=True)
        wfile = WEIGHTS_DIR / "pytorch_model.bin"

        def factory():
            enc = load_pretrained_encoder(WEIGHTS_DIR, device=a.device, dtype=torch.float32)
            return EssayRegressor(enc).to(a.device)

        order = rec["run_order"]
        rec_max_mb = torch.mps.recommended_max_memory() / 2**20 if a.device == "mps" else None
        done_here = 0
        for i, item in enumerate(order):
            rid = run_id(item["lr"], item["seed"])
            rdir = OUT / rid
            if (rdir / "run_manifest.json").exists():
                print(f"{rid}: already completed, skipping", flush=True)
                continue
            spec = RunSpec(run_id=rid, lr=item["lr"], seed=item["seed"], epochs=4, effective_batch=16, micro_batch=1, recovery_every_steps=rec["storage_policy"]["recovery_every_steps"],
                           min_free_gib=rec["storage_policy"]["min_free_gib"])
            if a.single_run and done_here >= 1:
                return EXIT_MORE_RUNS
            ctrl = RunControl(global_start=gstart, budget_hours=48.0, contingency=0.25, runs_remaining_after=len(order) - i - 1,
                              stop_requested=lambda: stop_flag["signal"] is not None or STOP_REQUEST.exists(), memory_limit_mb=rec_max_mb)
            resuming = (rdir / "recovery" / "current.pt").exists()
            if resuming and not a.resume:
                print(f"REFUSING: {rid} has an interrupted state; rerun with --resume", file=sys.stderr)
                return 2
            print(f"=== {rid} ({i + 1}/{len(order)}) start {datetime.now(timezone.utc).isoformat(timespec='seconds')} free disk {free_gib(OUT):.1f} GiB resume={resuming}", flush=True)
            manifest = train_run(spec, data, factory, rdir, a.device, ctrl, log=lambda m: print(m, flush=True), resume=resuming,
                                 extra_manifest={"execution_record_sha256": sha256_of_file(RECORD), "standardiser": {"mean": data.mean, "std": data.std}})
            prune_recovery(rdir, manifest)
            append_handover(rid, manifest)
            os.system(f"cd '{PROJECT}' && .venv/bin/python src/make_evidence.py > /dev/null 2>&1")
            print(f"=== {rid} completed; best epoch {manifest['best_epoch']}", flush=True)
            done_here += 1
        if a.single_run and pending_runs(order):
            return EXIT_MORE_RUNS
        # all six present: selection
        runs = {}
        for item in order:
            rid = run_id(item["lr"], item["seed"])
            m = json.loads((OUT / rid / "run_manifest.json").read_text())
            runs.setdefault(item["lr"], {})[item["seed"]] = {"status": "ok", "best_qwk": m["best_epoch"]["qwk"], "best_mae": m["best_epoch"]["mae"], "best_epoch": m["best_epoch"]["epoch"]}
        sel = select_learning_rate(runs)
        (OUT / "learning_rate_selection.json").write_text(json.dumps(to_python({"runs": runs, "selection": sel}), indent=2))
        print("selection:", json.dumps(to_python(sel)), flush=True)
        return 0
    except CheckpointedStop as exc:
        ckpt_stop_file.write_text(json.dumps({"reason": exc.reason, "detail": exc.detail[:3000], "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                              "note": "state was checkpointed at an optimiser-step boundary; restart with --resume; settings unchanged"}, indent=2))
        print(f"CHECKPOINTED STOP: {exc.reason}: {exc.detail[:500]}", file=sys.stderr, flush=True)
        if STOP_REQUEST.exists():
            (OUT / "recovery_attempts").mkdir(exist_ok=True)
            STOP_REQUEST.rename(OUT / "recovery_attempts" / f"STOP_REQUEST_consumed_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
        return EXIT_CHECKPOINTED if exc.reason == "stop_requested" else EXIT_STOP_REVIEW
    except StopForReview as exc:
        stop_file.write_text(json.dumps({"reason": exc.reason, "detail": exc.detail[:3000], "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                         "note": "STOPPED FOR REVIEW; no settings were changed and no further runs were started"}, indent=2))
        print(f"STOP FOR REVIEW: {exc.reason}: {exc.detail[:500]}", file=sys.stderr, flush=True)
        return 3
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
