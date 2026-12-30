"""Tests for the ENCODER-001 full-run training loop on a tiny random model (CPU, float64): resume equivalence, partial batches, validation mode,
stop-for-review behaviour, per-epoch outputs and fresh initialisation per run."""
import json
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import encoder001_train as et  # noqa: E402
from encoder001_model import fit_standardiser  # noqa: E402
from test_encoder001_model import essays, tiny_model  # noqa: E402

BOUNDS = {"percentiles": [25, 50, 75], "boundaries": [5.0, 10.0, 15.0], "labels": ["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"]}


def make_data(n_train=37, n_val=21):
    rng = np.random.RandomState(5)
    ytr = rng.randint(1, 7, n_train)
    yva = np.concatenate([np.arange(1, 7), rng.randint(1, 7, n_val - 6)])
    mean, std = fit_standardiser(ytr)
    meta = pd.DataFrame({"essay_id_comp": [f"V{i:03d}" for i in range(n_val)], "duplicate_group_key": [f"g{i}" for i in range(n_val)],
                         "prompt_name": ["A" if i % 2 else "B" for i in range(n_val)], "computed_word_count": rng.randint(1, 20, n_val), "true_score": yva})
    return et.Data(train_ids=essays(n_train, 11), train_y=ytr, val_ids=essays(n_val, 12), val_meta=meta, bounds=BOUNDS, mean=mean, std=std)


def spec(**kw):
    base = dict(run_id="t", lr=1e-3, seed=1, epochs=2, effective_batch=16, micro_batch=1, recovery_every_steps=1, val_micro_batch=4, chunk_budget=7, min_free_gib=0.0)
    base.update(kw)
    return et.RunSpec(**base)


def factory():
    return tiny_model(dropout=0.1)


def test_steps_per_epoch():
    assert et.steps_per_epoch(37, 16) == 3 and et.steps_per_epoch(32, 16) == 2 and et.steps_per_epoch(12473, 16) == 780


def test_run_outputs_every_epoch_and_validation_is_eval_no_grad(tmp_path):
    d = make_data()
    m = et.train_run(spec(), d, factory, tmp_path / "r", "cpu", log=lambda *_: None)
    assert m["status"] == "completed" and len(m["epochs"]) == 2 and m["steps_per_epoch"] == 3
    for e in (1, 2):
        pr = pd.read_csv(tmp_path / "r" / "predictions" / f"epoch_{e}_validation_predictions.csv")
        assert len(pr) == 21 and pr["prediction_raw"].notna().all() and list(pr["essay_id_comp"]) == list(d.val_meta["essay_id_comp"])
        mj = json.loads((tmp_path / "r" / "metrics" / f"epoch_{e}_validation_metrics.json").read_text())
        assert mj["validation_mode"]["model_training_during_validation"] is False and mj["validation_mode"]["grad_enabled_after_call"] is True
        assert mj["validation_mode"]["head_gradient_unchanged_by_validation"] is True
    steps = [json.loads(l) for l in (tmp_path / "r" / "steps.jsonl").read_text().splitlines()]
    assert [s["essays"] for s in steps] == [16, 16, 5, 16, 16, 5] and steps[-1]["global_step"] == 6
    assert (tmp_path / "r" / "best_epoch_weights.pt").exists() and (tmp_path / "r" / "recovery" / "current.pt").exists()
    ck = torch.load(tmp_path / "r" / "recovery" / "current.pt", weights_only=False)
    assert set(ck) >= {"model", "optimizer", "scheduler", "rng", "progress", "epochs", "best"} and set(ck["rng"]) >= {"python", "numpy", "torch_cpu"}
    assert ck["progress"]["epoch"] == 2 and ck["progress"]["step"] == 0 and ck["progress"]["essays_consumed"] == 74


def test_refuses_to_overwrite_existing_output(tmp_path):
    d = make_data()
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "x").write_text("keep")
    with pytest.raises(et.StopForReview, match="output_directory_not_empty"):
        et.train_run(spec(), d, factory, tmp_path / "r", "cpu", log=lambda *_: None)
    assert (tmp_path / "r" / "x").read_text() == "keep"


def test_resume_equals_uninterrupted_run_on_cpu(tmp_path):
    d = make_data()
    full = et.train_run(spec(), d, factory, tmp_path / "full", "cpu", log=lambda *_: None)
    with pytest.raises(et.SimulatedInterrupt):
        et.train_run(spec(), d, factory, tmp_path / "part", "cpu", et.RunControl(interrupt_after_global_step=4), log=lambda *_: None)   # mid-epoch 2
    res = et.train_run(spec(), d, factory, tmp_path / "part", "cpu", log=lambda *_: None, resume=True)
    assert res["resume_events"] and res["resume_events"][0]["from_progress"]["global_step"] == 4
    for e in (1, 2):
        a = pd.read_csv(tmp_path / "full" / "predictions" / f"epoch_{e}_validation_predictions.csv")["prediction_raw"].to_numpy()
        b = pd.read_csv(tmp_path / "part" / "predictions" / f"epoch_{e}_validation_predictions.csv")["prediction_raw"].to_numpy()
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    sa = torch.load(tmp_path / "full" / "best_epoch_weights.pt", weights_only=True)
    sb = torch.load(tmp_path / "part" / "best_epoch_weights.pt", weights_only=True)
    assert all(torch.allclose(sa[k], sb[k], atol=1e-9, rtol=0) for k in sa)


def test_resume_mid_epoch_keeps_dropout_stream_identical_on_cpu(tmp_path):
    # dropout 0.1 is active in training: equality above already requires the restored RNG stream; here interrupt at the very first step
    d = make_data()
    full = et.train_run(spec(epochs=1), d, factory, tmp_path / "f", "cpu", log=lambda *_: None)
    with pytest.raises(et.SimulatedInterrupt):
        et.train_run(spec(epochs=1), d, factory, tmp_path / "p", "cpu", et.RunControl(interrupt_after_global_step=1), log=lambda *_: None)
    et.train_run(spec(epochs=1), d, factory, tmp_path / "p", "cpu", log=lambda *_: None, resume=True)
    a = pd.read_csv(tmp_path / "f" / "predictions" / "epoch_1_validation_predictions.csv")["prediction_raw"].to_numpy()
    b = pd.read_csv(tmp_path / "p" / "predictions" / "epoch_1_validation_predictions.csv")["prediction_raw"].to_numpy()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_non_finite_loss_stops_for_review_and_is_recorded(tmp_path):
    d = make_data()
    with pytest.raises(et.NonFiniteError):
        et.train_run(spec(), d, factory, tmp_path / "r", "cpu", et.RunControl(inject_nan_at_global_step=2), log=lambda *_: None)
    st = json.loads((tmp_path / "r" / "run_status.json").read_text())
    assert st["status"] == "stopped_for_review" and st["reason"] == "non_finite_values"
    assert not (tmp_path / "r" / "run_manifest.json").exists()


def test_projection_exceeding_remaining_budget_stops(tmp_path):
    import time
    d = make_data()
    ctrl = et.RunControl(global_start=time.time() - 48 * 3600 + 1.0, runs_remaining_after=5, per_run_overhead_seconds=0)
    with pytest.raises(et.StopForReview, match="projection_exceeds_remaining_budget"):
        et.train_run(spec(), d, factory, tmp_path / "r", "cpu", ctrl, log=lambda *_: None)
    assert (tmp_path / "r" / "first_epoch_report.json").exists()
    assert json.loads((tmp_path / "r" / "run_status.json").read_text())["status"] == "stopped_for_review"


def test_projection_fits_budget_continues_and_reports_first_epoch(tmp_path):
    import time
    d = make_data()
    m = et.train_run(spec(), d, factory, tmp_path / "r", "cpu", et.RunControl(global_start=time.time(), runs_remaining_after=1), log=lambda *_: None)
    rep = json.loads((tmp_path / "r" / "first_epoch_report.json").read_text())
    assert m["status"] == "completed" and rep["updated_projection"]["fits_remaining_budget"] is True and rep["essays_per_second"] > 0


def test_projection_arithmetic_by_hand():
    p = et.projection_remaining([100.0, 120.0, 110.0], epochs_left_this_run=1, runs_after=2, epochs_per_run=4, per_run_overhead=60, contingency=0.25)
    assert p["median_epoch_wall_seconds"] == 110.0 and p["epochs_left_total"] == 9
    assert p["remaining_seconds"] == pytest.approx(9 * 110 + 2 * 60) and p["remaining_hours_with_contingency"] == pytest.approx((9 * 110 + 120) * 1.25 / 3600)


def test_low_disk_space_stops_before_training(tmp_path):
    d = make_data()
    with pytest.raises(et.StopForReview, match="storage_low"):
        et.train_run(spec(min_free_gib=1e9), d, factory, tmp_path / "r", "cpu", log=lambda *_: None)


def test_each_run_starts_from_fresh_weights_not_from_previous_run(tmp_path):
    d = make_data()
    calls = []

    def counting_factory():
        calls.append(1)
        return factory()
    et.train_run(spec(run_id="a", epochs=1), d, counting_factory, tmp_path / "a", "cpu", log=lambda *_: None)
    m2 = et.train_run(spec(run_id="b", epochs=1), d, counting_factory, tmp_path / "b", "cpu", log=lambda *_: None)
    assert len(calls) == 2                                                          # the factory (pretrained + fresh head) runs once per run
    a = pd.read_csv(tmp_path / "a" / "predictions" / "epoch_1_validation_predictions.csv")["prediction_raw"].to_numpy()
    b = pd.read_csv(tmp_path / "b" / "predictions" / "epoch_1_validation_predictions.csv")["prediction_raw"].to_numpy()
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)                              # same seed, same fresh start -> identical, so nothing leaked between runs
    assert m2["best_epoch"]["epoch"] == 1


def test_reload_reproduces_saved_predictions(tmp_path):
    d = make_data()
    m = et.train_run(spec(), d, factory, tmp_path / "r", "cpu", log=lambda *_: None)
    be = m["best_epoch"]["epoch"]
    saved = pd.read_csv(tmp_path / "r" / "predictions" / f"epoch_{be}_validation_predictions.csv")["prediction_raw"].to_numpy()
    re = et.reload_and_predict(factory, tmp_path / "r" / "best_epoch_weights.pt", d, spec(), "cpu")
    np.testing.assert_allclose(re, saved, atol=1e-9, rtol=0)


def test_epoch_order_is_a_permutation_fixed_by_seed_and_epoch():
    a, b = et.epoch_order(1, 0, 50), et.epoch_order(1, 0, 50)
    assert (a == b).all() and sorted(a) == list(range(50)) and not (a == et.epoch_order(1, 1, 50)).all() and not (a == et.epoch_order(2, 0, 50)).all()


# ------------------------------------------------------------- recovery amendment R1 --
def test_stop_request_checkpoints_at_step_boundary_and_resume_matches_uninterrupted(tmp_path):
    d = make_data()
    full = et.train_run(spec(), d, factory, tmp_path / "full", "cpu", log=lambda *_: None)
    flag = {"stop": False}
    seen = {"n": 0}

    def stop():                                  # becomes true after 4 steps, polled at every step boundary
        seen["n"] += 1
        return seen["n"] >= 4
    with pytest.raises(et.CheckpointedStop) as ei:
        et.train_run(spec(recovery_every_steps=1000), d, factory, tmp_path / "part", "cpu", et.RunControl(stop_requested=stop), log=lambda *_: None)
    assert ei.value.reason == "stop_requested"
    st = json.loads((tmp_path / "part" / "run_status.json").read_text())
    ck = torch.load(tmp_path / "part" / "recovery" / "current.pt", weights_only=False)
    assert st["status"] == "stopped_checkpointed" and ck["progress"]["global_step"] == 4 and ck["progress"]["epoch"] == 1 and ck["progress"]["step"] == 1   # saved AT the boundary
    res = et.train_run(spec(recovery_every_steps=1000), d, factory, tmp_path / "part", "cpu", log=lambda *_: None, resume=True)
    assert res["status"] == "completed" and res["resume_events"][0]["from_progress"]["global_step"] == 4
    for e in (1, 2):
        a = pd.read_csv(tmp_path / "full" / "predictions" / f"epoch_{e}_validation_predictions.csv")["prediction_raw"].to_numpy()
        b = pd.read_csv(tmp_path / "part" / "predictions" / f"epoch_{e}_validation_predictions.csv")["prediction_raw"].to_numpy()
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_resume_marks_attempts_replays_and_preserves_old_step_log(tmp_path):
    d = make_data()
    sp = spec(recovery_every_steps=2)                                    # checkpoint at global step 2; interrupt hook saves again at 4 -> replay needs an OLDER checkpoint
    with pytest.raises(et.SimulatedInterrupt):
        et.train_run(sp, d, factory, tmp_path / "r", "cpu", et.RunControl(interrupt_after_global_step=3), log=lambda *_: None)
    # emulate the real incident: steps logged beyond the checkpoint (hook saved at 3; pretend steps 4,5 were logged afterwards, unsaved)
    with open(tmp_path / "r" / "steps.jsonl", "a") as f:
        for g in (4, 5):
            f.write(json.dumps({"epoch": 1, "step": g - 3, "global_step": g, "seconds": 99.0}) + "\n")
    before = (tmp_path / "r" / "steps.jsonl").read_text()
    et.train_run(sp, d, factory, tmp_path / "r", "cpu", log=lambda *_: None, resume=True)
    assert (tmp_path / "r" / "steps_before_attempt2_preserved.jsonl").read_text() == before
    rows = [json.loads(l) for l in (tmp_path / "r" / "steps.jsonl").read_text().splitlines()]
    marker = next(r for r in rows if r.get("event") == "resume")
    assert marker["attempt"] == 2 and marker["resume_from_global_step"] == 3 and marker["previous_max_logged_global_step"] == 5 and marker["steps_replayed"] == 2
    new = [r for r in rows if r.get("attempt") == 2 and "global_step" in r]
    assert [r["global_step"] for r in new][:3] == [4, 5, 6] and [r["replayed"] for r in new][:3] == [True, True, False]
    assert (tmp_path / "r" / "steps.jsonl").read_text().startswith(before)                                    # old lines untouched; the log is append-only


def test_persistent_slowdown_checkpoints_and_stops(tmp_path):
    d = make_data()
    ctrl = et.RunControl(monitor_window=3, slow_step_seconds=12.0, slow_streak_stop=2, fake_step_seconds=lambda g: 50.0 if g >= 2 else 4.0)
    with pytest.raises(et.CheckpointedStop) as ei:
        et.train_run(spec(recovery_every_steps=1000), d, factory, tmp_path / "r", "cpu", ctrl, log=lambda *_: None)
    assert ei.value.reason == "persistent_slowdown"
    ck = torch.load(tmp_path / "r" / "recovery" / "current.pt", weights_only=False)
    assert ck["progress"]["global_step"] >= 4 and json.loads((tmp_path / "r" / "run_status.json").read_text())["status"] == "stopped_checkpointed"


def test_slowdown_with_memory_pressure_is_labelled_and_stops_sooner(tmp_path):
    d = make_data()
    ctrl = et.RunControl(monitor_window=3, slow_step_seconds=12.0, slow_streak_stop=10, memory_streak_stop=1, memory_limit_mb=18000,
                         fake_step_seconds=lambda g: 50.0, fake_memory=lambda: {"driver_mb": 18700.0, "swap_fraction": 0.5})
    with pytest.raises(et.CheckpointedStop) as ei:
        et.train_run(spec(recovery_every_steps=1000), d, factory, tmp_path / "r", "cpu", ctrl, log=lambda *_: None)
    assert ei.value.reason == "memory_pressure"


def test_no_false_alarm_on_isolated_spikes_or_memory_alone(tmp_path):
    d = make_data()
    spikes = {3: 200.0, 9: 150.0}
    ctrl = et.RunControl(monitor_window=3, slow_step_seconds=12.0, slow_streak_stop=2, memory_limit_mb=1000, memory_streak_stop=1,
                         fake_step_seconds=lambda g: spikes.get(g, 4.0), fake_memory=lambda: {"driver_mb": 99999.0, "swap_fraction": None})
    m = et.train_run(spec(recovery_every_steps=1000), d, factory, tmp_path / "r", "cpu", ctrl, log=lambda *_: None)   # high memory alone never stops; median ignores single spikes
    assert m["status"] == "completed"


def test_swap_parse_and_cache_release_are_safe_on_cpu():
    assert et.parse_swap_usage("total = 1000.00M  used = 250.00M  free = 750.00M  (encrypted)") == pytest.approx(0.25)
    assert et.parse_swap_usage("garbage") is None
    assert set(et.release_cached_memory("cpu")) == {"driver_mb_before", "driver_mb_after"}


def test_driver_skips_completed_runs_and_keeps_fixed_order(tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    import importlib
    drv = importlib.import_module("run_encoder001_full")
    order = [{"lr": 1e-5, "seed": 1}, {"lr": 2e-5, "seed": 1}, {"lr": 1e-5, "seed": 2}]
    for rid in ("lr1e-5_seed1", "lr2e-5_seed1"):
        (tmp_path / rid).mkdir()
    (tmp_path / "lr1e-5_seed1" / "run_manifest.json").write_text("{}")                     # completed
    (tmp_path / "lr2e-5_seed1" / "recovery").mkdir()                                       # interrupted, no manifest
    assert drv.pending_runs(order, tmp_path) == order[1:]                                  # completed skipped; interrupted run comes first


def test_sigterm_sets_flag_without_dying_and_second_signal_exits(tmp_path):
    import subprocess
    code = ("import sys,time,os; sys.path.insert(0,%r); import run_encoder001_full as d; f=d.install_stop_handlers(); print('ready',flush=True)\n"
            "while f['signal'] is None: time.sleep(0.05)\nprint('flag seen',f['signal'],flush=True)\nopen(%r,'w').write('ok')\ntime.sleep(30)\n" % (str(ROOT / "src"), str(tmp_path / "ok")))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    p.terminate()                                                       # SIGTERM: must NOT kill the process
    for _ in range(100):
        if (tmp_path / "ok").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "ok").exists() and p.poll() is None
    p.terminate()                                                       # second signal: immediate exit 130
    assert p.wait(timeout=10) == 130
