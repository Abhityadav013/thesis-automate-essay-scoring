"""ENCODER-001 full-run training loop: one fine-tuning run with per-epoch validation, recovery checkpoints and stop-for-review rules.

Research purpose: fine-tune the pinned deberta-v3-base encoder + regression head on the SPLIT-001 training essays under the
amended specification (Amendment A1 and the dated execution record), scoring every epoch on the validation essays with the
EVAL-001 functions, and keep everything needed to audit, resume or reload the run.

Operational rules implemented here (all testable on a tiny model on CPU):
  * every run initialises from the pinned pretrained checkpoint and a fresh seeded head (the model factory is called once per run);
  * micro-batch 1 essay, 16-essay optimiser steps, partial last step averaged over its actual essay count;
  * validation runs in eval mode with gradients disabled (asserted and recorded);
  * recovery checkpoints (model, optimiser, scheduler, RNG states, progress) written atomically every N steps and at epoch ends;
  * best-epoch weights (QWK, then MAE, then earlier epoch) kept; predictions and metrics saved for EVERY epoch;
  * STOP FOR REVIEW (never silently change settings, never discard essays) on: failed run, non-finite values, unsupported operation,
    out-of-memory, low disk space, or a revised projection exceeding the remaining part of the time budget.
"""

from __future__ import annotations

import collections
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from controls import prediction_table
from dataset_audit import to_python
from encoder001_model import (build_optimizer, build_scheduler, from_z, optimiser_step, predict_z, select_epoch, set_seed, to_z)
from encoder001_pilot import device_sync, memory_sample
from evaluation import evaluate_predictions, validate_prediction_frame

GIB = 2 ** 30


# ----------------------------------------------------------------- exceptions --
class StopForReview(RuntimeError):
    """The run stops for human review (never auto-recovered): carries a machine-readable reason."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class NonFiniteError(StopForReview):
    def __init__(self, detail: str = ""):
        super().__init__("non_finite_values", detail)


class CheckpointedStop(StopForReview):
    """A requested (or monitor-triggered) stop taken at an optimiser-step boundary AFTER a recovery checkpoint was written; resumable with ``--resume``."""


class SimulatedInterrupt(BaseException):
    """Used only by tests to emulate a crash after a recovery checkpoint was written."""


# ------------------------------------------------------------------- settings --
@dataclass
class RunSpec:
    run_id: str
    lr: float
    seed: int
    epochs: int = 4
    effective_batch: int = 16
    micro_batch: int = 1
    max_grad_norm: float = 1.0
    warmup_fraction: float = 0.10
    weight_decay: float = 0.01
    recovery_every_steps: int = 195
    val_micro_batch: int = 8
    chunk_budget: int = 510
    min_free_gib: float = 4.0


@dataclass
class RunControl:
    """Budget and test hooks. ``global_start`` is a POSIX timestamp of the start of the whole execution."""
    global_start: float | None = None
    budget_hours: float = 48.0
    contingency: float = 0.25
    runs_remaining_after: int = 0
    per_run_overhead_seconds: float = 120.0
    report_first_epoch: bool = True
    inject_nan_at_global_step: int | None = None
    interrupt_after_global_step: int | None = None
    min_free_override_gib: float | None = None
    # --- recovery amendment R1 (operational only; none of this touches model, optimiser, seed, data or selection)
    stop_requested: object = None                 # callable() -> bool, polled at every optimiser-step boundary
    monitor_window: int = 20                      # steps in the rolling median
    slow_step_seconds: float = 12.0               # rolling-median step time counted as "slow" (healthy median is about 3.5-4.5 s)
    slow_streak_stop: int = 10                    # consecutive slow evaluations that trigger checkpoint-and-stop
    memory_limit_mb: float | None = None          # sampled MPS driver memory above this corroborates a slowdown as memory pressure
    memory_streak_stop: int = 5                   # shorter streak when memory/swap pressure corroborates
    swap_fraction_limit: float = 0.90
    fake_step_seconds: object = None              # test hook: callable(global_step) -> seconds replacing the measured time in the monitor
    fake_memory: object = None                    # test hook: callable() -> dict(driver_mb=..., swap_fraction=...)


@dataclass
class Data:
    train_ids: list
    train_y: np.ndarray
    val_ids: list
    val_meta: pd.DataFrame            # essay_id_comp, duplicate_group_key, prompt_name, computed_word_count, true_score
    bounds: dict
    mean: float
    std: float
    extra: dict = field(default_factory=dict)


# -------------------------------------------------------------------- helpers --
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(obj, path: Path) -> dict:
    """torch.save to a temporary file, fsync, then atomic rename. Returns size and seconds."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    t0 = time.perf_counter()
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return {"bytes": path.stat().st_size, "seconds": time.perf_counter() - t0}


def free_gib(path) -> float:
    return shutil.disk_usage(path).free / GIB


def rng_state(device: str) -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if device == "mps":
        try:
            st["torch_mps"] = torch.mps.get_rng_state()
        except Exception as exc:                       # recorded: exact MPS resumption is not guaranteed
            st["torch_mps_unavailable"] = str(exc)
    return st


def set_rng_state(st: dict, device: str) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch_cpu"])
    if device == "mps" and "torch_mps" in st:
        torch.mps.set_rng_state(st["torch_mps"])


def epoch_order(seed: int, epoch: int, n: int) -> np.ndarray:
    """Data order of an epoch: a permutation fixed by (seed, epoch): resumable without storing the permutation."""
    return np.random.RandomState(seed * 1000 + epoch).permutation(n)


def steps_per_epoch(n_train: int, effective_batch: int) -> int:
    return -(-n_train // effective_batch)


def projection_remaining(epoch_seconds: list[float], epochs_left_this_run: int, runs_after: int, epochs_per_run: int, per_run_overhead: float, contingency: float) -> dict:
    """Revised projection of the remaining work: median measured wall seconds per epoch (training + validation + checkpointing)."""
    med = float(np.median(epoch_seconds))
    epochs_left = epochs_left_this_run + runs_after * epochs_per_run
    raw = epochs_left * med + runs_after * per_run_overhead
    return {"median_epoch_wall_seconds": med, "epochs_left_total": epochs_left, "remaining_seconds": raw, "remaining_seconds_with_contingency": raw * (1 + contingency),
            "remaining_hours_with_contingency": raw * (1 + contingency) / 3600}


def parse_swap_usage(text: str) -> float | None:
    """Used fraction from ``sysctl vm.swapusage`` output ("total = 11264.00M  used = 7855.06M  free = ..."), or None if it cannot be parsed."""
    import re
    m = re.search(r"total = ([\d.]+)M\s+used = ([\d.]+)M", text)
    return float(m.group(2)) / float(m.group(1)) if m and float(m.group(1)) > 0 else None


def swap_fraction() -> float | None:
    try:
        return parse_swap_usage(subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout)
    except Exception:
        return None


def release_cached_memory(device: str) -> dict:
    """Operational (not a guaranteed fix): collect garbage and ask the MPS allocator to release cached blocks; returns before/after driver memory."""
    before = memory_sample(device).get("driver_allocated_mb")
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return {"driver_mb_before": before, "driver_mb_after": memory_sample(device).get("driver_allocated_mb")}


# ----------------------------------------------------------------- validation --
def validate_epoch(model, data: Data, spec: RunSpec, device: str, epoch: int, out_dir: Path) -> dict:
    """Score all validation essays in eval mode with gradients disabled; save predictions and EVAL-001 metrics for this epoch."""
    sync = device_sync(device)
    head_grad = model.head.weight.grad.detach().clone() if model.head.weight.grad is not None else None
    t0 = time.perf_counter()
    z, t = predict_z(model, data.val_ids, spec.val_micro_batch, device, spec.chunk_budget, sync)      # eval(), torch.no_grad() inside
    mode = {"model_training_during_validation": bool(model.training), "grad_enabled_after_call": bool(torch.is_grad_enabled())}
    if head_grad is not None:
        mode["head_gradient_unchanged_by_validation"] = bool(torch.equal(head_grad, model.head.weight.grad.detach()))
    if not np.isfinite(z).all():
        raise NonFiniteError(f"non-finite validation predictions in epoch {epoch}")
    raw = from_z(z, data.mean, data.std)
    table = prediction_table(data.val_meta, raw)
    validate_prediction_frame(table, data.val_meta["essay_id_comp"])
    table.to_csv(out_dir / "predictions" / f"epoch_{epoch}_validation_predictions.csv", index=False, lineterminator="\n")
    metrics = evaluate_predictions(data.val_meta.assign(prediction_raw=raw), data.bounds)
    seconds = time.perf_counter() - t0
    rec = {"epoch": epoch, "validation_seconds": seconds, "validation_chunks": t["n_chunks"], "validation_mode": mode, "metrics": metrics,
           "qwk": metrics["pooled"]["qwk"]["qwk"], "mae": metrics["pooled"]["mae_clipped"], "rmse": metrics["pooled"]["rmse_clipped"]}
    (out_dir / "metrics" / f"epoch_{epoch}_validation_metrics.json").write_text(json.dumps(to_python(rec), indent=2), encoding="utf-8")
    return rec


# ------------------------------------------------------------------- the run --
def train_run(spec: RunSpec, data: Data, model_factory, out_dir, device: str, ctrl: RunControl | None = None, log=print, resume: bool = False,
              extra_manifest: dict | None = None) -> dict:
    """Run (or resume) one fine-tuning run. Returns the run manifest; raises StopForReview (after recording it) on any stop condition."""
    ctrl = ctrl or RunControl()
    out_dir = Path(out_dir)
    rec_path, best_path = out_dir / "recovery" / "current.pt", out_dir / "best_epoch_weights.pt"
    status_path = out_dir / "run_status.json"
    if out_dir.exists() and any(out_dir.iterdir()) and not resume:
        raise StopForReview("output_directory_not_empty", f"{out_dir} already has content; refusing to overwrite (use resume for an interrupted run)")
    for sub in ("predictions", "metrics", "recovery"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    sync = device_sync(device)
    started = datetime.now(timezone.utc)
    t_run = time.perf_counter()
    n_train = len(data.train_ids)
    spe = steps_per_epoch(n_train, spec.effective_batch)
    total_steps = spec.epochs * spe
    min_free = ctrl.min_free_override_gib if ctrl.min_free_override_gib is not None else spec.min_free_gib

    def write_status(status, reason=None, detail=None, **kw):
        status_path.write_text(json.dumps({"run_id": spec.run_id, "status": status, "reason": reason, "detail": detail, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **kw}, indent=2), encoding="utf-8")

    state = {"epochs": [], "resume_events": [], "step_seconds_all": [], "memory_samples": [], "epoch_wall_seconds": [], "checkpoint_saves": [], "best": None}
    model = opt = sch = None
    progress = {"epoch": 0, "step": 0, "global_step": 0, "essays_consumed": 0}
    try:
        if free_gib(out_dir) < min_free:
            raise StopForReview("storage_low", f"free space {free_gib(out_dir):.1f} GiB below the {min_free} GiB limit at start")
        set_seed(spec.seed)
        t_load = time.perf_counter()
        model = model_factory()                                  # fresh pretrained weights + fresh seeded head, every run
        load_seconds = time.perf_counter() - t_load
        opt = build_optimizer(model, spec.lr, spec.weight_decay)
        sch = build_scheduler(opt, total_steps, spec.warmup_fraction)
        trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        if resume and rec_path.exists():
            ck = torch.load(rec_path, map_location="cpu", weights_only=False)      # our own file, written by this code
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sch.load_state_dict(ck["scheduler"])
            set_rng_state(ck["rng"], device)
            progress = dict(ck["progress"])
            state.update({k: ck[k] for k in ("epochs", "best", "epoch_wall_seconds", "checkpoint_saves", "resume_events")})
            state["resume_events"].append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "from_progress": dict(progress),
                                           "mps_rng_restored": "torch_mps" in ck["rng"], "note": "exact bitwise continuation is not guaranteed on MPS"})
            log(f"[{spec.run_id}] RESUMED from epoch {progress['epoch']}, step {progress['step']} (global step {progress['global_step']})")
            del ck
        attempt = len(state["resume_events"]) + 1                                       # attempt 1 = the original start; each resume adds one
        write_status("running", attempt=attempt)
        z_train = to_z(data.train_y, data.mean, data.std)
        steps_path = out_dir / "steps.jsonl"
        prior_max_gs = 0
        if attempt > 1 and steps_path.exists():
            prior = [json.loads(l) for l in steps_path.read_text().splitlines() if l.strip()]
            prior_max_gs = max((r["global_step"] for r in prior if "global_step" in r), default=0)
            keep = out_dir / f"steps_before_attempt{attempt}_preserved.jsonl"
            if not keep.exists():
                shutil.copy2(steps_path, keep)                                          # untouched copy of everything logged so far
        step_log = open(steps_path, "a", encoding="utf-8")
        if attempt > 1:
            step_log.write(json.dumps({"event": "resume", "attempt": attempt, "resume_from_global_step": progress["global_step"], "previous_max_logged_global_step": prior_max_gs,
                                       "steps_replayed": max(0, prior_max_gs - progress["global_step"]), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
            step_log.flush()
        window = collections.deque(maxlen=ctrl.monitor_window)
        slow_streak, mem_corroborated, last_mem = 0, False, {}

        def save_recovery(reason):
            if free_gib(out_dir) < min_free:
                raise StopForReview("storage_low", f"free space {free_gib(out_dir):.1f} GiB below {min_free} GiB before a recovery checkpoint")
            info = atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sch.state_dict(), "rng": rng_state(device), "progress": dict(progress),
                                "spec": asdict(spec), "epochs": state["epochs"], "best": state["best"], "epoch_wall_seconds": state["epoch_wall_seconds"],
                                "checkpoint_saves": state["checkpoint_saves"], "resume_events": state["resume_events"]}, rec_path)
            state["checkpoint_saves"].append({"reason": reason, "global_step": progress["global_step"], **info})
            return info

        for epoch in range(progress["epoch"], spec.epochs):
            order = epoch_order(spec.seed, epoch, n_train)
            t_epoch = time.perf_counter()
            ep_secs, ep_chunks, ep_essays, ep_loss, ep_clipped = [], 0, 0, [], 0
            resumed_midepoch = bool(attempt > 1 and epoch == progress["epoch"] and progress["step"] > 0)
            for step in range(progress["step"] if epoch == progress["epoch"] else 0, spe):
                idx = order[step * spec.effective_batch:(step + 1) * spec.effective_batch]       # the last step of an epoch can be incomplete
                info = optimiser_step(model, opt, sch, [data.train_ids[i] for i in idx], z_train[idx], spec.micro_batch, spec.max_grad_norm, device, spec.chunk_budget, sync)
                if ctrl.inject_nan_at_global_step is not None and progress["global_step"] == ctrl.inject_nan_at_global_step:
                    info["loss"] = float("nan")
                    info["finite"] = False
                if not info["finite"] or not np.isfinite(info["loss"]) or not np.isfinite(info["grad_norm"]):
                    raise NonFiniteError(f"loss {info['loss']} / gradient norm {info['grad_norm']} at global step {progress['global_step']} (epoch {epoch}, step {step})")
                progress["global_step"] += 1
                progress["essays_consumed"] += len(idx)
                progress["epoch"], progress["step"] = epoch, step + 1
                ep_secs.append(info["seconds"] + info["optimizer_seconds"])
                ep_chunks += info["n_chunks"]
                ep_essays += info["n_essays"]
                ep_loss.append(info["loss"])
                ep_clipped += int(info["grad_norm"] > spec.max_grad_norm)
                step_log.write(json.dumps({"epoch": epoch, "step": step, "global_step": progress["global_step"], "essays": info["n_essays"], "chunks": info["n_chunks"], "loss": info["loss"],
                                           "grad_norm": info["grad_norm"], "seconds": ep_secs[-1], "lr": opt.param_groups[0]["lr"], "attempt": attempt,
                                           "replayed": progress["global_step"] <= prior_max_gs}) + "\n")
                step_log.flush()
                # ---- within-epoch monitoring: persistent slowdown (and memory/swap pressure) -> checkpoint at this step boundary, then stop
                window.append(ctrl.fake_step_seconds(progress["global_step"]) if ctrl.fake_step_seconds else ep_secs[-1])
                if progress["global_step"] % 10 == 0 or ctrl.fake_memory:
                    last_mem = ctrl.fake_memory() if ctrl.fake_memory else {"driver_mb": memory_sample(device).get("driver_allocated_mb"), "swap_fraction": swap_fraction()}
                    mem_corroborated = bool((ctrl.memory_limit_mb and last_mem.get("driver_mb") and last_mem["driver_mb"] > ctrl.memory_limit_mb)
                                            or (last_mem.get("swap_fraction") is not None and last_mem["swap_fraction"] > ctrl.swap_fraction_limit))
                slow = len(window) == window.maxlen and float(np.median(window)) > ctrl.slow_step_seconds
                slow_streak = slow_streak + 1 if slow else 0
                if slow_streak == 1:
                    log(f"[{spec.run_id}] WARNING: rolling median step time {np.median(window):.1f}s exceeds {ctrl.slow_step_seconds}s (memory/swap: {last_mem})")
                if slow_streak >= (ctrl.memory_streak_stop if mem_corroborated else ctrl.slow_streak_stop):
                    kind = "memory_pressure" if mem_corroborated else "persistent_slowdown"
                    save_recovery(kind + " stop")
                    raise CheckpointedStop(kind, json.dumps({"rolling_median_step_seconds": float(np.median(window)), "streak": slow_streak, "memory": last_mem,
                                                             "checkpoint_global_step": progress["global_step"], "epoch": epoch, "step": step + 1}))
                if ctrl.stop_requested is not None and ctrl.stop_requested():
                    save_recovery("stop requested")
                    raise CheckpointedStop("stop_requested", json.dumps({"checkpoint_global_step": progress["global_step"], "epoch": epoch, "step": step + 1}))
                if progress["global_step"] % 50 == 0:
                    ms = memory_sample(device)
                    state["memory_samples"].append({"global_step": progress["global_step"], **ms})
                    log(f"[{spec.run_id}] epoch {epoch + 1}/{spec.epochs} step {step + 1}/{spe} loss(mean last 50) {np.mean(ep_loss[-50:]):.4f} step {np.mean(ep_secs[-50:]):.2f}s "
                        f"mem {ms.get('driver_allocated_mb', ms['peak_rss_mb']):.0f} MB free disk {free_gib(out_dir):.1f} GiB")
                if (step + 1) % spec.recovery_every_steps == 0 and step + 1 < spe:
                    save_recovery("periodic")
                if ctrl.interrupt_after_global_step is not None and progress["global_step"] == ctrl.interrupt_after_global_step:
                    save_recovery("test interrupt")
                    raise SimulatedInterrupt()
            train_seconds = time.perf_counter() - t_epoch
            release = release_cached_memory(device)                    # operational memory measure (not a guaranteed fix); recorded below
            # ---- validation (eval mode, no gradients)
            rec = validate_epoch(model, data, spec, device, epoch + 1, out_dir)
            has = len(ep_secs) > 0           # false when a checkpoint was taken at an epoch's last step and the resumed process has no training steps left in that epoch
            rec.update({"train_seconds": train_seconds, "train_loss_mean": float(np.mean(ep_loss)) if has else None, "train_steps": len(ep_secs), "train_essays": ep_essays, "train_chunks": ep_chunks,
                        "step_seconds_median": float(np.median(ep_secs)) if has else None, "step_seconds_p95": float(np.percentile(ep_secs, 95)) if has else None,
                        "essays_per_second": ep_essays / sum(ep_secs) if has else None, "chunks_per_second": ep_chunks / sum(ep_secs) if has else None,
                        "clipped_step_fraction": ep_clipped / len(ep_secs) if has else None,
                        "memory_after_epoch": memory_sample(device), "cache_release": release, "attempt_at_epoch_end": attempt, "resumed_mid_epoch_partial_training_stats": resumed_midepoch})
            state["epochs"].append({k: v for k, v in rec.items() if k != "metrics"})
            cand = {"epoch": epoch + 1, "qwk": rec["qwk"], "mae": rec["mae"]}
            is_best = state["best"] is None or select_epoch([state["best"], cand])["epoch"] == cand["epoch"]
            if is_best:
                if free_gib(out_dir) < min_free:
                    raise StopForReview("storage_low", "free space below limit before saving best-epoch weights")
                info = atomic_save(model.state_dict(), best_path)
                state["best"] = {**cand, "saved_bytes": info["bytes"]}
                log(f"[{spec.run_id}] epoch {epoch + 1}: validation QWK {rec['qwk']:.4f} MAE {rec['mae']:.4f} -> new best epoch (weights saved, {info['bytes'] / 2**20:.0f} MB)")
            else:
                log(f"[{spec.run_id}] epoch {epoch + 1}: validation QWK {rec['qwk']:.4f} MAE {rec['mae']:.4f} (best remains epoch {state['best']['epoch']})")
            progress["epoch"], progress["step"] = epoch + 1, 0
            save_recovery("epoch end")
            state["epoch_wall_seconds"].append(time.perf_counter() - t_epoch)
            # ---- first-epoch report (throughput, memory, revised projection) and budget check
            proj = None
            if ctrl.global_start is not None:
                proj = projection_remaining(state["epoch_wall_seconds"], spec.epochs - (epoch + 1), ctrl.runs_remaining_after, spec.epochs, ctrl.per_run_overhead_seconds, ctrl.contingency)
                elapsed = time.time() - ctrl.global_start
                proj.update({"elapsed_hours": elapsed / 3600, "budget_hours": ctrl.budget_hours, "remaining_budget_hours": ctrl.budget_hours - elapsed / 3600})
                proj["fits_remaining_budget"] = bool(proj["remaining_hours_with_contingency"] <= proj["remaining_budget_hours"])
            if epoch == 0 and ctrl.report_first_epoch and has and not resumed_midepoch:
                (out_dir / "first_epoch_report.json").write_text(json.dumps({
                    "run_id": spec.run_id, "epoch_train_seconds": train_seconds, "essays_per_second": rec["essays_per_second"], "chunks_per_second": rec["chunks_per_second"],
                    "step_seconds_median": rec["step_seconds_median"], "validation_seconds": rec["validation_seconds"], "memory_samples_max": max((m.get("driver_allocated_mb", m["peak_rss_mb"]) for m in state["memory_samples"]), default=None),
                    "memory_after_epoch": rec["memory_after_epoch"], "free_disk_gib": free_gib(out_dir), "operational_checks_passed": True, "updated_projection": proj,
                    "pilot_reference": "pilot median 4.05 essays/s, 6.07 chunks/s (micro-batch 1, checkpointing off)"}, indent=2), encoding="utf-8")
                log(f"[{spec.run_id}] FIRST-EPOCH REPORT: {rec['essays_per_second']:.2f} essays/s, {rec['chunks_per_second']:.2f} chunks/s; projection: {json.dumps(proj)}")
            if proj is not None and not proj["fits_remaining_budget"] and not (epoch + 1 == spec.epochs and ctrl.runs_remaining_after == 0):
                raise StopForReview("projection_exceeds_remaining_budget", json.dumps(proj))
        step_log.close()
        total = time.perf_counter() - t_run
        best_epoch_rec = state["best"]
        manifest = {
            "run_id": spec.run_id, "status": "completed", "spec": asdict(spec), "steps_per_epoch": spe, "total_steps": total_steps, "trainable_parameters": trainable,
            "started_utc": started.isoformat(timespec="seconds"), "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "wall_seconds": total, "model_load_seconds": load_seconds,
            "epochs": state["epochs"], "best_epoch": best_epoch_rec, "resume_events": state["resume_events"], "checkpoint_saves": len(state["checkpoint_saves"]),
            "checkpoint_save_seconds_total": float(sum(c["seconds"] for c in state["checkpoint_saves"])),
            "memory_samples_max_mb": max((m.get("driver_allocated_mb", m["peak_rss_mb"]) for m in state["memory_samples"]), default=None),
            "peak_rss_mb": max((m["peak_rss_mb"] for m in state["memory_samples"]), default=None),
            "best_epoch_weights": {"path": str(best_path), "bytes": best_path.stat().st_size, "sha256": sha256_file(best_path)},
            "recovery_checkpoint_final": {"path": str(rec_path), "bytes": rec_path.stat().st_size, "sha256": sha256_file(rec_path)},
            "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(), "device": device,
                            "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")},
            **(extra_manifest or {})}
        (out_dir / "run_manifest.json").write_text(json.dumps(to_python(manifest), indent=2), encoding="utf-8")
        write_status("completed")
        return manifest
    except SimulatedInterrupt:
        raise
    except CheckpointedStop as exc:
        write_status("stopped_checkpointed", exc.reason, exc.detail[:2000], progress=progress)
        raise
    except StopForReview as exc:
        write_status("stopped_for_review", exc.reason, exc.detail[:2000], progress=progress)
        raise
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        reason = ("out_of_memory" if "out of memory" in str(exc).lower() else "unsupported_operation" if isinstance(exc, NotImplementedError) or "not implemented" in str(exc).lower()
                  else "run_failed")
        write_status("failed", reason, msg[:2000], progress=progress, traceback_tail=traceback.format_exc()[-1500:])
        raise StopForReview(reason, msg) from exc
    finally:
        model = opt = sch = None


# ----------------------------------------------------------------- reload check --
def reload_and_predict(model_factory, weights_path, data: Data, spec: RunSpec, device: str) -> np.ndarray:
    """Rebuild the model from the pinned checkpoint, load a saved best-epoch state dict and predict the validation essays (eval, no grad)."""
    model = model_factory()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.to(device)
    z, _ = predict_z(model, data.val_ids, spec.val_micro_batch, device, spec.chunk_budget, device_sync(device))
    return from_z(z, data.mean, data.std)
