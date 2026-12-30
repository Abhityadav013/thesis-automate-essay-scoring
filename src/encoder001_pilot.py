"""ENCODER-001 feasibility pilot: measurement logic, memory stress and the pre-specified projection (Amendment A1).

Research purpose: before six multi-hour fine-tuning runs are started, find out whether the chosen model can be trained on the
available hardware, how fast, with which micro-batch / checkpointing setting, and whether the whole plan fits the 48-hour
gate. The pilot uses ONLY training essays, a pre-specified learning rate and seed, fresh pretrained weights per hardware
configuration, and throws all pilot weights away. It cannot choose a learning rate, epoch count or configuration for the full runs.

Measurement rules: every timed step is bracketed by a device synchronisation; the first steps are warm-up and excluded;
automatic CPU fallback is disabled for the primary measurement (set by the CLI before PyTorch is imported); memory is SAMPLED
(not a true peak) after the forward pass, after the backward pass and after the optimiser step.
"""

from __future__ import annotations

import gc
import hashlib
import resource
import time
import traceback

import numpy as np
import torch

from encoder001_model import ChunkBatch, EssayRegressor, build_optimizer, build_scheduler, make_batch, optimiser_step, predict_z, set_seed
from encoder001_tokenization import CLS, PAD, SEP


# ------------------------------------------------------------ pure selection --
def pilot_order(essay_ids) -> list[str]:
    """Training essay ids ordered by SHA-256 of 'pilot|' + id (deterministic, independent of file order)."""
    return sorted(essay_ids, key=lambda e: hashlib.sha256(f"pilot|{e}".encode()).hexdigest())


def pilot_subsets(essay_ids, n_train: int = 192, n_infer: int = 64) -> tuple[list[str], list[str]]:
    """The fixed training subset and the disjoint set of essays used for forward-only timing."""
    o = pilot_order(essay_ids)
    return o[:n_train], o[n_train:n_train + n_infer]


def longest_essays(ids, token_counts, k: int = 8) -> list[str]:
    """The k training essays with the most tokens (ties broken by id)."""
    pairs = sorted(zip(ids, token_counts), key=lambda p: (-int(p[1]), p[0]))
    return [p[0] for p in pairs[:k]]


# ---------------------------------------------------------------- statistics --
def step_stats(step_seconds, step_chunks, step_essays) -> dict:
    """Throughput statistics over measured (post-warm-up) steps: median, 5th percentile (pessimistic) and totals."""
    s, c, e = (np.asarray(x, dtype=float) for x in (step_seconds, step_chunks, step_essays))
    chunks_per_s, essays_per_s = c / s, e / s
    return {"steps": int(len(s)), "seconds_median": float(np.median(s)), "seconds_p95": float(np.percentile(s, 95)), "seconds_total": float(s.sum()),
            "chunks_per_second_median": float(np.median(chunks_per_s)), "chunks_per_second_p5": float(np.percentile(chunks_per_s, 5)),
            "essays_per_second_median": float(np.median(essays_per_s)), "essays_per_second_p5": float(np.percentile(essays_per_s, 5)),
            "chunks_per_second_overall": float(c.sum() / s.sum()), "essays_per_second_overall": float(e.sum() / s.sum())}


def recommend(configs: list[dict]) -> dict:
    """Pre-specified rule: among configurations with finite values, no OOM/unsupported op and a passed stress check, the highest
    median essays per second; ties go to lower memory after backward (real stress). Reports the reasons others were excluded."""
    ok = [c for c in configs if c["status"] == "ok" and c["finite"] and c["stress_passed"]]
    excluded = [{"config": c["name"], "status": c["status"], "finite": c["finite"], "stress_passed": c["stress_passed"], "error": c.get("error")} for c in configs if c not in ok]
    if not ok:
        return {"recommended": None, "excluded": excluded, "note": "no configuration passed every check; the plan is not feasible as specified"}
    best = sorted(ok, key=lambda c: (-c["training"]["essays_per_second_median"], c["stress"]["real_after_backward_driver_mb"]))[0]
    return {"recommended": best["name"], "micro_batch_essays": best["micro_batch_essays"], "gradient_checkpointing": best["gradient_checkpointing"], "excluded": excluded}


def project_total(train_chunks_per_s: float, infer_chunks_per_s: float, load_s: float, save_weights_s: float, save_optimizer_s: float,
                  runs: int = 6, epochs: int = 4, train_chunks_per_epoch: float = 17500, val_essays: int = 3120, val_chunks_per_essay: float = 1.403,
                  saves_per_run: int = 4, contingency: float = 0.25) -> dict:
    """The pre-specified projection of ALL six runs, ALL epoch validation passes and checkpoint overhead, plus contingency.

    train epoch = chunks per epoch / training chunks per second; validation pass = essays x chunks per essay / forward-only chunks per
    second; checkpoint overhead = saves per run x (weights + optimiser state save time); model load once per run.
    Returns seconds and hours with the contingency applied to the total. It is an ESTIMATE, not a promise.
    """
    t_train = train_chunks_per_epoch / train_chunks_per_s
    t_val = val_essays * val_chunks_per_essay / infer_chunks_per_s
    t_ckpt = saves_per_run * (save_weights_s + save_optimizer_s)
    per_run = epochs * (t_train + t_val) + t_ckpt + load_s
    total = runs * per_run
    withc = total * (1 + contingency)
    return {"train_epoch_seconds": t_train, "validation_pass_seconds": t_val, "checkpoint_seconds_per_run": t_ckpt, "load_seconds_per_run": load_s,
            "per_run_seconds": per_run, "total_seconds": total, "total_hours": total / 3600, "total_hours_with_contingency": withc / 3600,
            "breakdown_hours_per_run": {"training": epochs * t_train / 3600, "validation": epochs * t_val / 3600, "checkpoints": t_ckpt / 3600, "load": load_s / 3600}}


# ------------------------------------------------------------------ memory --
def memory_sample(device: str) -> dict:
    """Sampled memory (MB). On MPS: allocated by tensors and driver-allocated; always: process peak resident memory so far."""
    out = {"peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}      # macOS reports bytes
    if device == "mps":
        out["current_allocated_mb"] = torch.mps.current_allocated_memory() / 2**20
        out["driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    return out


def device_sync(device: str):
    if device == "mps":
        return torch.mps.synchronize
    return None


def empty_cache(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def synthetic_worst_case_batch(n_sequences: int, vocab: int = 128000, length: int = 512, seed: int = 0, device=None) -> ChunkBatch:
    """n sequences of exactly `length` tokens ([CLS] + 510 content + [SEP]), random valid ids: the worst case for activation memory."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab, (n_sequences, length), generator=g)
    ids[:, 0], ids[:, -1] = CLS, SEP
    att = torch.ones_like(ids)
    con = torch.ones_like(ids)
    con[:, 0] = 0
    con[:, -1] = 0
    b = ChunkBatch(ids, att, con, torch.arange(n_sequences) // 4, max(1, n_sequences // 4))   # 4 chunks per essay
    if device is not None:
        b = ChunkBatch(*(t.to(device) for t in (b.input_ids, b.attention_mask, b.content_mask, b.essay_index)), b.n_essays)
    return b


# ------------------------------------------------------------ one configuration --
def stress_step(model, optimizer, essays_ids, targets_z, micro_batch, device, budget=510) -> dict:
    """One optimisation step with memory sampled after every micro-batch forward and backward and after the optimiser step."""
    sync = device_sync(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    tz = torch.as_tensor(np.asarray(targets_z), dtype=torch.float32).to(device)
    n_total, fw, bw, chunks = len(essays_ids), [], [], 0
    for i in range(0, n_total, micro_batch):
        part = essays_ids[i:i + micro_batch]
        b = make_batch(part, device, budget)
        pred = model(b)
        if sync:
            sync()
        fw.append(memory_sample(device))
        loss = ((pred - tz[i:i + len(part)]) ** 2).sum() / n_total
        loss.backward()
        if sync:
            sync()
        bw.append(memory_sample(device))
        chunks += int(b.input_ids.shape[0])
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if sync:
        sync()
    after = memory_sample(device)
    key = "driver_allocated_mb" if device == "mps" else "peak_rss_mb"
    return {"n_chunks": chunks, "after_forward_max_mb": max(m[key] for m in fw), "after_backward_max_mb": max(m[key] for m in bw), "after_optimizer_mb": after[key],
            "peak_rss_mb": after["peak_rss_mb"], "finite": bool(np.isfinite(float(gn)) and np.isfinite(float(loss.detach().cpu()))), "grad_norm": float(gn),
            "memory_metric": key}


def run_configuration(name, model_factory, subset_ids, subset_z, infer_ids, stress_real_ids, stress_real_z, micro_batch, checkpointing, device,
                      steps=30, warmup_steps=5, effective_batch=16, lr=2e-5, seed=1, budget=510, measure_checkpoint=False, worst_case_chunks_per_essay=4) -> dict:
    """Fresh weights -> `steps` optimiser steps (timed after warm-up) -> forward-only timing -> memory stress -> discard everything.

    ``model_factory()`` must return a NEW EssayRegressor with freshly loaded pretrained weights on ``device`` (so each configuration
    starts from the same weights; the head is initialised from the seed). Any exception (out of memory, unsupported operation) marks
    the configuration as failed with the error recorded; nothing is retried or hidden.
    """
    res = {"name": name, "micro_batch_essays": micro_batch, "gradient_checkpointing": checkpointing, "status": "ok", "finite": True, "stress_passed": False, "error": None}
    sync = device_sync(device)
    empty_cache(device)
    t_load = time.perf_counter()
    try:
        set_seed(seed)
        model = model_factory()
        if sync:
            sync()
        res["load_seconds"] = time.perf_counter() - t_load
        if checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        res["trainable_parameters"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        opt = build_optimizer(model, lr)
        sch = build_scheduler(opt, steps, 0.10)
        order = np.random.RandomState(seed).permutation(len(subset_ids))
        per_step, finite_all = [], True
        pos = 0
        for step in range(steps):
            if pos + effective_batch > len(order):
                order, pos = np.random.RandomState(seed + step).permutation(len(subset_ids)), 0
            idx = order[pos:pos + effective_batch]
            pos += effective_batch
            t0 = time.perf_counter()
            info = optimiser_step(model, opt, sch, [subset_ids[i] for i in idx], subset_z[idx], micro_batch, 1.0, device, budget, sync)
            wall = time.perf_counter() - t0
            mem = memory_sample(device)
            per_step.append({"step": step, "loss": info["loss"], "grad_norm": info["grad_norm"], "chunks": info["n_chunks"], "essays": info["n_essays"],
                             "seconds": wall, "forward_backward_seconds": info["seconds"], "optimizer_seconds": info["optimizer_seconds"], "finite": info["finite"],
                             "driver_allocated_mb": mem.get("driver_allocated_mb"), "peak_rss_mb": mem["peak_rss_mb"]})
            finite_all &= info["finite"]
            if not info["finite"]:
                break
        res["steps"] = per_step
        res["finite"] = bool(finite_all)
        m = [s for s in per_step[warmup_steps:]]
        res["training"] = step_stats([s["seconds"] for s in m], [s["chunks"] for s in m], [s["essays"] for s in m])
        res["warmup_steps_excluded"] = warmup_steps
        res["first_steps_seconds"] = [s["seconds"] for s in per_step[:warmup_steps]]
        # forward-only timing on different training essays (projection of validation-pass cost)
        predict_z(model, infer_ids[:8], 8, device, budget, sync)                     # warm-up
        _, t = predict_z(model, infer_ids, 8, device, budget, sync)
        res["inference"] = {"essays": len(infer_ids), "chunks": t["n_chunks"], "seconds": t["seconds"], "chunks_per_second": t["n_chunks"] / t["seconds"]}
        # memory stress
        real = stress_step(model, opt, stress_real_ids, stress_real_z, micro_batch, device, budget)
        syn_batch = synthetic_worst_case_batch(micro_batch * worst_case_chunks_per_essay, vocab=min(128000, int(model.encoder.config.vocab_size)), device=device)
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(syn_batch)
        if sync:
            sync()
        fw = memory_sample(device)
        pred.sum().backward()
        if sync:
            sync()
        bw = memory_sample(device)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sync:
            sync()
        key = real["memory_metric"]
        res["stress"] = {"real_longest_essays": real, "real_after_backward_driver_mb": real["after_backward_max_mb"],
                         "synthetic_worst_case": {"sequences": int(syn_batch.input_ids.shape[0]), "sequence_length": 512, "after_forward_mb": fw.get(key, fw["peak_rss_mb"]),
                                                  "after_backward_mb": bw.get(key, bw["peak_rss_mb"]), "finite": bool(torch.isfinite(gn)), "grad_norm": float(gn)}}
        res["stress_passed"] = bool(real["finite"] and res["stress"]["synthetic_worst_case"]["finite"])
        if measure_checkpoint:
            res["checkpoint_timing"] = measure_checkpoint_overhead(model, opt, device)
    except Exception as exc:                      # out of memory, unsupported operation, anything else: recorded, never hidden
        res["status"] = "failed"
        res["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        res["traceback_tail"] = traceback.format_exc()[-1200:]
        res.setdefault("training", None)
    finally:
        model = opt = sch = pred = syn_batch = None      # all pilot weights and optimiser state are discarded
        empty_cache(device)
    res["peak_rss_mb_after_discard"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return res


def measure_checkpoint_overhead(model, optimizer, device, tmp_dir=None) -> dict:
    """Time (and size) of saving weights and optimiser state to TEMPORARY files, which are deleted immediately (nothing is kept)."""
    import os
    import tempfile
    sync = device_sync(device)
    d = tempfile.mkdtemp(prefix="enc001_ckpt_", dir=tmp_dir)
    out = {}
    try:
        if sync:
            sync()
        t0 = time.perf_counter()
        torch.save(model.state_dict(), os.path.join(d, "weights.pt"))
        out["save_weights_seconds"] = time.perf_counter() - t0
        out["weights_mb"] = os.path.getsize(os.path.join(d, "weights.pt")) / 2**20
        t0 = time.perf_counter()
        torch.save(optimizer.state_dict(), os.path.join(d, "optimizer.pt"))
        out["save_optimizer_seconds"] = time.perf_counter() - t0
        out["optimizer_mb"] = os.path.getsize(os.path.join(d, "optimizer.pt")) / 2**20
    finally:
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)
    out["temporary_files_deleted"] = not os.path.exists(d)
    return out
