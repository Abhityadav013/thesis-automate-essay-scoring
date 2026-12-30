"""ENCODER-001 model, pooling, loss and optimiser-step logic (deberta-v3-base + chunk aggregation + regression head).

Research purpose: turn whole essays into one numerical score prediction while (a) never discarding essay content
(chunking), (b) never letting padding or special tokens influence the essay vector, and (c) giving every essay the same
weight in the loss regardless of how many chunks it has. The functions are small and separately testable because
Amendment A1 prescribes their exact numerical behaviour:

  * pooling excludes padding and the special tokens [CLS]/[SEP]; chunk means are weighted by content-token counts, which
    equals a mean over all content tokens of the essay;
  * the loss is the squared error per ESSAY averaged over the essays of the optimiser step (not over chunks);
  * with gradient accumulation each micro-batch is scaled by 1 / (essays in the whole optimiser step), so an incomplete
    step (fewer than 16 essays) is averaged over its actual essay count;
  * dropout can be disabled and float64 used for the numerical accumulation-equivalence test.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from encoder001_tokenization import CLS, CONTENT_BUDGET, PAD, SEP, chunk_ids

HIDDEN = 768


# ------------------------------------------------------------------ batching --
@dataclass
class ChunkBatch:
    """Padded chunk tensors for a group of essays."""
    input_ids: torch.Tensor          # [n_chunks, T]
    attention_mask: torch.Tensor     # [n_chunks, T]  1 for real tokens (including [CLS]/[SEP])
    content_mask: torch.Tensor       # [n_chunks, T]  1 only for content tokens (excludes padding, [CLS], [SEP])
    essay_index: torch.Tensor        # [n_chunks]     which essay of the group each chunk belongs to
    n_essays: int


def make_batch(essays_ids: list[list[int]], device=None, budget: int = CONTENT_BUDGET) -> ChunkBatch:
    """Chunk each essay (even, non-overlapping, nothing discarded), wrap as [CLS] chunk [SEP], pad to the longest chunk."""
    chunks, owner = [], []
    for e, ids in enumerate(essays_ids):
        for piece in chunk_ids(ids, budget):
            chunks.append([CLS] + piece + [SEP])
            owner.append(e)
    T = max(len(c) for c in chunks)
    ids = torch.full((len(chunks), T), PAD, dtype=torch.long)
    att = torch.zeros((len(chunks), T), dtype=torch.long)
    con = torch.zeros((len(chunks), T), dtype=torch.long)
    for i, c in enumerate(chunks):
        ids[i, :len(c)] = torch.tensor(c)
        att[i, :len(c)] = 1
        con[i, 1:len(c) - 1] = 1                       # content tokens only
    b = ChunkBatch(ids, att, con, torch.tensor(owner, dtype=torch.long), len(essays_ids))
    if device is not None:
        b = ChunkBatch(*(t.to(device) for t in (b.input_ids, b.attention_mask, b.content_mask, b.essay_index)), b.n_essays)
    return b


# ------------------------------------------------------------------- pooling --
def pool_essays(hidden: torch.Tensor, content_mask: torch.Tensor, essay_index: torch.Tensor, n_essays: int) -> torch.Tensor:
    m = content_mask.to(hidden.dtype).unsqueeze(-1)
    chunk_sum = (hidden * m).sum(dim=1)                                   # [n_chunks, H]
    chunk_cnt = content_mask.to(hidden.dtype).sum(dim=1)                  # [n_chunks]
    essay_sum = torch.zeros(
        n_essays, 
        hidden.shape[-1],
        dtype=hidden.dtype,
        device=hidden.device).index_add(0, essay_index, chunk_sum)
    essay_cnt = torch.zeros(
        n_essays,
        dtype=hidden.dtype,
        device=hidden.device).index_add(0, essay_index, chunk_cnt)
    if bool((essay_cnt <= 0).any()):
        raise ValueError("an essay has no content tokens")
    return essay_sum / essay_cnt.unsqueeze(-1)


def pool_essays_via_chunk_means(hidden: torch.Tensor, content_mask: torch.Tensor, essay_index: torch.Tensor, n_essays: int) -> torch.Tensor:
    """Second implementation, written as the specification states it: chunk means weighted by content-token counts."""
    out = []
    for e in range(n_essays):
        idx = (essay_index == e).nonzero(as_tuple=True)[0]
        means, counts = [], []
        for c in idx.tolist():
            sel = content_mask[c].bool()
            means.append(hidden[c][sel].mean(dim=0))
            counts.append(float(sel.sum()))
        w = torch.tensor(counts, dtype=hidden.dtype, device=hidden.device)
        out.append((torch.stack(means) * w.unsqueeze(-1)).sum(0) / w.sum())
    return torch.stack(out)


# --------------------------------------------------------------------- model --
class EssayRegressor(nn.Module):
    """DeBERTa-v3-base encoder (all weights trainable) + dropout + linear head on the pooled essay vector."""

    def __init__(self, encoder: nn.Module, hidden: int = HIDDEN, head_dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(hidden, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, batch: ChunkBatch) -> torch.Tensor:
        h = self.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
        v = pool_essays(h, batch.content_mask, batch.essay_index, batch.n_essays)
        return self.head(self.dropout(v)).squeeze(-1)                     # standardised-score predictions, one per essay


def disable_dropout(model: nn.Module) -> None:
    """Set every dropout probability to zero (used only for the numerical equivalence test)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        for attr in ("hidden_dropout_prob", "attention_dropout", "dropout_prob"):
            if hasattr(m, attr) and isinstance(getattr(m, attr), float):
                setattr(m, attr, 0.0)
    cfg = getattr(getattr(model, "encoder", model), "config", None)
    if cfg is not None:
        for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob", "pooler_dropout"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, 0.0)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------- target scaling --
def fit_standardiser(train_scores) -> tuple[float, float]:
    """Mean and (population) standard deviation of the TRAINING scores; both are saved with the run."""
    a = np.asarray(train_scores, dtype=float)
    if a.size == 0 or float(a.std()) == 0.0:
        raise ValueError("cannot standardise: no training scores or zero variance")
    return float(a.mean()), float(a.std())


def to_z(y, mean: float, std: float):
    return (np.asarray(y, dtype=float) - mean) / std


def from_z(z, mean: float, std: float):
    return np.asarray(z, dtype=float) * std + mean


# ----------------------------------------------------------------- optimiser --
def build_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.01, betas=(0.9, 0.999), eps: float = 1e-8):
    """AdamW; weight decay is not applied to one-dimensional parameters (biases and layer-norm weights)."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=betas, eps=eps)


def build_scheduler(optimizer, total_steps: int, warmup_fraction: float = 0.10):
    """Linear warm-up over the first ``warmup_fraction`` of steps, then linear decay to zero at ``total_steps``."""
    warm = max(1, int(round(warmup_fraction * total_steps)))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


# --------------------------------------------------------- one optimiser step --
def accumulate_gradients(model: EssayRegressor, essays_ids: list[list[int]], targets_z, micro_batch: int, device=None,
                         budget: int = CONTENT_BUDGET, sync=None) -> dict:
    """Forward/backward for ONE optimiser step over ``essays_ids`` (any number of essays, e.g. an incomplete final step).

    Each micro-batch contributes (sum of its per-essay squared errors) / (number of essays in the WHOLE step), so the accumulated
    gradient equals the gradient of the mean per-essay squared error over the step, independent of the micro-batch size and of
    how many chunks each essay has. Returns the step loss, the number of essays and chunks, and the timing of the pass.
    """
    n_total = len(essays_ids)
    tz = torch.as_tensor(np.asarray(targets_z), dtype=next(model.parameters()).dtype)
    if device is not None:
        tz = tz.to(device)
    loss_total, n_chunks = 0.0, 0
    if sync:
        sync()
    t0 = time.perf_counter()
    for i in range(0, n_total, micro_batch):
        part = essays_ids[i:i + micro_batch]
        batch = make_batch(part, device, budget)
        pred = model(batch)
        sq = (pred - tz[i:i + len(part)]) ** 2
        loss = sq.sum() / n_total                                         # per-essay, divided by the step's essay count
        loss.backward()
        loss_total += float(loss.detach().cpu())
        n_chunks += int(batch.input_ids.shape[0])
    if sync:
        sync()
    return {"loss": loss_total, "n_essays": n_total, "n_chunks": n_chunks, "seconds": time.perf_counter() - t0}


def optimiser_step(model, optimizer, scheduler, essays_ids, targets_z, micro_batch, max_grad_norm=1.0, device=None, budget=CONTENT_BUDGET, sync=None) -> dict:
    """Accumulate gradients, clip, update, advance the schedule. Returns loss, gradient norm and timings."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    info = accumulate_gradients(model, essays_ids, targets_z, micro_batch, device, budget, sync)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    if sync:
        sync()
    t0 = time.perf_counter()
    optimizer.step()
    scheduler.step()
    if sync:
        sync()
    info.update({"grad_norm": float(gn), "optimizer_seconds": time.perf_counter() - t0})
    info["finite"] = bool(np.isfinite(info["loss"]) and np.isfinite(info["grad_norm"]))
    return info


@torch.no_grad()
def predict_z(model: EssayRegressor, essays_ids, micro_batch: int, device=None, budget: int = CONTENT_BUDGET, sync=None) -> tuple[np.ndarray, dict]:
    """Standardised predictions in eval mode (deterministic dropout-off), in the given essay order, with chunk counts and timing."""
    model.eval()
    out, n_chunks = [], 0
    if sync:
        sync()
    t0 = time.perf_counter()
    for i in range(0, len(essays_ids), micro_batch):
        b = make_batch(essays_ids[i:i + micro_batch], device, budget)
        out.append(model(b).detach().cpu().numpy())
        n_chunks += int(b.input_ids.shape[0])
    if sync:
        sync()
    return np.concatenate(out), {"n_chunks": n_chunks, "seconds": time.perf_counter() - t0}


# ---------------------------------------------------------- selection (A1) --
def select_epoch(epochs: list[dict]) -> dict:
    """Run checkpoint: highest validation QWK; ties lower MAE; then the earlier epoch. ``epochs`` items: epoch, qwk, mae."""
    best = sorted(epochs, key=lambda e: (-(e["qwk"] if e["qwk"] is not None else float("-inf")), e["mae"], e["epoch"]))[0]
    return best


def select_learning_rate(runs: dict, seeds=(1, 2, 3)) -> dict:
    """Learning-rate selection under Amendment A1.

    ``runs[lr][seed] = {"status": "ok" | "failed", "best_qwk": float, "best_mae": float, ...}``. Selection is made ONLY if every
    learning rate has every seed present and successful. Otherwise the result is ``STOP_FOR_REVIEW`` with the reasons, no learning
    rate is selected, and no average over an unequal set of surviving seeds is ever computed.
    """
    problems = []
    for lr, by_seed in runs.items():
        for s in seeds:
            r = by_seed.get(s)
            if r is None:
                problems.append(f"lr {lr}: seed {s} missing")
            elif r["status"] != "ok":
                problems.append(f"lr {lr}: seed {s} {r['status']}")
    if problems:
        return {"decision": "STOP_FOR_REVIEW", "selected_learning_rate": None, "reasons": problems, "note": "failed or missing runs are preserved; no selection is made and no unequal-seed average is compared"}
    stats = {lr: {"mean_qwk": float(np.mean([runs[lr][s]["best_qwk"] for s in seeds])), "mean_mae": float(np.mean([runs[lr][s]["best_mae"] for s in seeds])),
                  "range_qwk": [float(min(runs[lr][s]["best_qwk"] for s in seeds)), float(max(runs[lr][s]["best_qwk"] for s in seeds))]} for lr in runs}
    chosen = sorted(runs, key=lambda lr: (-stats[lr]["mean_qwk"], stats[lr]["mean_mae"], lr))[0]
    return {"decision": "SELECTED", "selected_learning_rate": chosen, "per_learning_rate": stats, "rule": "mean best-epoch QWK over all three seeds; ties lower mean MAE, then lower learning rate"}


# ------------------------------------------------------------------- loading --
def load_pretrained_encoder(model_dir, device=None, dtype=torch.float32):
    """Load the pinned deberta-v3-base encoder from a local directory (config.json + pytorch_model.bin, weights_only loading)."""
    from transformers import DebertaV2Model
    enc = DebertaV2Model.from_pretrained(str(model_dir), local_files_only=True, dtype=dtype)
    return enc.to(device) if device is not None else enc
