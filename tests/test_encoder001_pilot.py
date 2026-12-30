"""Tests for the ENCODER-001 pilot logic: subset rules, statistics, the pre-specified projection and a CPU plumbing run with a tiny random model."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from encoder001_model import EssayRegressor  # noqa: E402
from encoder001_pilot import (longest_essays, measure_checkpoint_overhead, pilot_order, pilot_subsets, project_total, recommend, run_configuration,  # noqa: E402
                              step_stats, synthetic_worst_case_batch)
from test_encoder001_model import essays, tiny_model  # noqa: E402


def test_pilot_subsets_are_deterministic_disjoint_and_independent_of_input_order():
    ids = [f"E{i:04d}" for i in range(500)]
    a, b = pilot_subsets(ids, 192, 64)
    a2, b2 = pilot_subsets(list(reversed(ids)), 192, 64)
    assert (a, b) == (a2, b2) and len(a) == 192 and len(b) == 64 and not set(a) & set(b)
    assert pilot_order(ids)[:3] != ids[:3]                                  # not simply the first ids
    assert pilot_order(["x", "y"]) == pilot_order(["y", "x"])


def test_longest_essays_ties_by_id():
    assert longest_essays(["a", "b", "c", "d"], [10, 30, 30, 20], 3) == ["b", "c", "d"]


def test_step_stats_by_hand():
    s = step_stats([2.0, 4.0, 2.0, 2.0], [20, 20, 10, 10], [16, 16, 16, 16])
    # throughputs: 10, 5, 5, 5 chunks/s -> median 5 ; essays/s: 8, 4, 8, 8 -> median 8
    assert s["chunks_per_second_median"] == 5.0 and s["essays_per_second_median"] == 8.0 and s["seconds_total"] == 10.0
    assert s["chunks_per_second_overall"] == pytest.approx(60 / 10) and s["steps"] == 4


def test_projection_arithmetic_by_hand():
    p = project_total(train_chunks_per_s=10, infer_chunks_per_s=40, load_s=20, save_weights_s=3, save_optimizer_s=6)
    # train epoch 17500/10 = 1750 s ; validation 3120*1.403/40 = 109.4358 s ; checkpoints 4*(3+6) = 36 s
    assert p["train_epoch_seconds"] == pytest.approx(1750) and p["validation_pass_seconds"] == pytest.approx(3120 * 1.403 / 40)
    per_run = 4 * (1750 + 3120 * 1.403 / 40) + 36 + 20
    assert p["per_run_seconds"] == pytest.approx(per_run) and p["total_seconds"] == pytest.approx(6 * per_run)
    assert p["total_hours_with_contingency"] == pytest.approx(6 * per_run * 1.25 / 3600)
    assert project_total(10, 40, 20, 3, 6, contingency=0.0)["total_hours_with_contingency"] == pytest.approx(p["total_hours"])


def cfg(name, eps, mem, status="ok", finite=True, stress=True):
    return {"name": name, "micro_batch_essays": 2, "gradient_checkpointing": False, "status": status, "finite": finite, "stress_passed": stress, "error": None,
            "training": {"essays_per_second_median": eps}, "stress": {"real_after_backward_driver_mb": mem}}


def test_recommendation_rule():
    r = recommend([cfg("a", 1.0, 5000), cfg("b", 2.0, 9000), cfg("c", 2.0, 7000), cfg("d", 9.0, 1000, status="failed"), cfg("e", 9.0, 1000, stress=False), cfg("f", 9.0, 1000, finite=False)])
    assert r["recommended"] == "c"                                                    # fastest eligible; tie broken by lower memory
    assert {e["config"] for e in r["excluded"]} == {"d", "e", "f"}
    assert recommend([cfg("d", 9.0, 1, status="failed")])["recommended"] is None


def test_worst_case_batch_shape_and_masks():
    b = synthetic_worst_case_batch(8, vocab=200)
    assert b.input_ids.shape == (8, 512) and int(b.content_mask.sum()) == 8 * 510 and b.n_essays == 2


def tiny_factory():
    return tiny_model(dropout=0.1, dtype=torch.float32)


def test_configuration_runner_plumbing_on_cpu_with_a_tiny_model():
    es = essays(32, seed=3, lo=5, hi=30)
    z = np.random.RandomState(0).randn(32)
    r = run_configuration("tiny", tiny_factory, es[:16], z[:16], es[16:24], es[24:28], z[24:28], micro_batch=2, checkpointing=False, device="cpu",
                          steps=6, warmup_steps=2, effective_batch=8, lr=1e-3, seed=1, budget=8, measure_checkpoint=True, worst_case_chunks_per_essay=2)
    assert r["status"] == "ok" and r["finite"] and r["stress_passed"] and r["error"] is None
    assert len(r["steps"]) == 6 and r["training"]["steps"] == 4 and r["warmup_steps_excluded"] == 2        # warm-up steps excluded from the statistics
    assert r["trainable_parameters"] > 0 and r["inference"]["chunks"] >= 8
    assert r["checkpoint_timing"]["temporary_files_deleted"] and r["checkpoint_timing"]["weights_mb"] > 0


def test_configuration_runner_records_failures_instead_of_hiding_them():
    def boom():
        raise RuntimeError("MPS backend out of memory (simulated)")
    r = run_configuration("oom", boom, [[5, 6, 7]] * 4, np.zeros(4), [[5, 6, 7]], [[5, 6, 7]], np.zeros(1), 1, False, "cpu", steps=2, warmup_steps=1, effective_batch=2)
    assert r["status"] == "failed" and "out of memory" in r["error"] and r["stress_passed"] is False


def test_each_configuration_starts_from_the_same_fresh_weights():
    es, z = essays(16, seed=3, lo=5, hi=30), np.random.RandomState(0).randn(16)
    firsts = []

    def factory():
        m = tiny_model(dropout=0.0, dtype=torch.float32, seed=5)
        firsts.append(torch.cat([p.detach().flatten().clone() for p in m.parameters()]))
        return m
    for name in ("a", "b"):
        run_configuration(name, factory, es[:8], z[:8], es[8:12], es[12:14], z[12:14], 1, False, "cpu", steps=3, warmup_steps=1, effective_batch=4, budget=8, worst_case_chunks_per_essay=2)
    assert torch.equal(firsts[0], firsts[1])                                      # a new model is built each time; the first run's updates did not leak
