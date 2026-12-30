"""Known-answer tests for EVAL-001 metrics and the two diagnostic controls.

Expected values are derived by hand (derivations in comments), not by calling the code under test.
With K = 6 categories the QWK weight is w_ij = (i - j)^2 / 25.
"""

import hashlib
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from controls import (ControlError, ControlRunner, fit_and_predict, fit_length_ols, fit_training_mean,  # noqa: E402
                      load_split_data, prediction_table)
from evaluation import (CATEGORIES, EvaluationError, as_true_scores, assign_length_groups, check_prediction_values,  # noqa: E402
                        clip_scores, confusion_matrix, evaluate_predictions, length_group_boundaries, mae, qwk,
                        rmse, round_half_up, to_integer_predictions, validate_prediction_frame)


# --------------------------------------------------------------- rounding --
@pytest.mark.parametrize("raw,clipped,integer", [
    (0.2, 1.0, 1), (1.0, 1.0, 1), (1.49, 1.49, 1), (1.5, 1.5, 2), (2.5, 2.5, 3), (3.5, 3.5, 4), (4.5, 4.5, 5),
    (5.5, 5.5, 6), (5.51, 5.51, 6), (6.7, 6.0, 6), (-4.0, 1.0, 1), (100.0, 6.0, 6),
    (2.4999999999999996, 2.4999999999999996, 2), (2.5000000000000004, 2.5000000000000004, 3)])
def test_clip_then_round_half_up(raw, clipped, integer):
    assert clip_scores([raw])[0] == clipped
    assert to_integer_predictions([raw])[0] == integer


def test_halves_round_up_unlike_library_defaults():
    assert round_half_up([2.5, 4.5])[0] == 3 and round_half_up([2.5, 4.5])[1] == 5
    assert round(2.5) == 2 and float(np.round(4.5)) == 4          # banker's rounding would give a different answer
    assert list(round_half_up(np.array([1.5, 2.5, 3.5, 4.5, 5.5]))) == [2, 3, 4, 5, 6]


# ------------------------------------------------------------------- QWK --
def test_perfect_predictions():
    y = [1, 2, 3, 4, 5, 6]
    q = qwk(y, y)
    assert q["defined"] and q["qwk"] == pytest.approx(1.0)
    assert mae(y, y) == 0.0 and rmse(y, y) == 0.0
    assert np.array_equal(confusion_matrix(y, y), np.eye(6, dtype=int))


def test_maximal_disagreement_gives_minus_one():
    # true [1,1,6,6], pred [6,6,1,1]: O has (1,6)=2,(6,1)=2; E_ij=1 for i,j in {1,6}; w(1,6)=1, w(i,i)=0
    # sum wO = 4, sum wE = E(1,6)+E(6,1) = 2  ->  QWK = 1 - 4/2 = -1
    assert qwk([1, 1, 6, 6], [6, 6, 1, 1])["qwk"] == pytest.approx(-1.0)
    assert mae([1, 1, 6, 6], [6, 6, 1, 1]) == 5.0 and rmse([1, 1, 6, 6], [6, 6, 1, 1]) == 5.0


def test_small_hand_derived_examples():
    # true [1,2,3,4], pred [1,2,3,3]: sum wO = w(4,3)=1/25=0.04.
    # marginals true:1,1,1,1 (cats 1-4); pred:1,1,2 (cats 1-3); sum over i of (i-j)^2: j=1:14, j=2:6, j=3:6
    # sum wE = (14*1 + 6*1 + 6*2)/(25*4) = 32/100 = 0.32  ->  QWK = 1 - 0.04/0.32 = 0.875
    assert qwk([1, 2, 3, 4], [1, 2, 3, 3])["qwk"] == pytest.approx(0.875)
    # true [1,1,2,2], pred [1,2,2,2]: sum wO = 1/25 = 0.04; E(1,2)=2*3/4=1.5, E(2,1)=2*1/4=0.5 -> sum wE = 2/25 = 0.08 -> 0.5
    assert qwk([1, 1, 2, 2], [1, 2, 2, 2])["qwk"] == pytest.approx(0.5)


def test_constant_predictions_against_varied_truth_are_defined_and_zero():
    t = [1, 2, 3, 4, 5, 6]
    q = qwk(t, [3] * 6)
    assert q["defined"] is True and q["qwk"] == pytest.approx(0.0, abs=1e-12)    # O equals E when predictions are constant
    assert mae(t, [3.0] * 6) == pytest.approx(9 / 6)                              # |1-3|+|2-3|+0+1+2+3 = 9
    assert rmse(t, [3.0] * 6) == pytest.approx(math.sqrt(19 / 6))                 # 4+1+0+1+4+9 = 19


def test_qwk_undefined_cases_report_reason_not_zero():
    q = qwk([3, 3, 3], [3, 3, 3])
    assert q["qwk"] is None and q["defined"] is False and "single category" in q["reason"] and q["n"] == 3
    q = qwk([], [])
    assert q["qwk"] is None and q["reason"] == "no essays"
    q = qwk([3, 3], [4, 4])              # truth constant, prediction constant but different -> defined (denominator > 0)
    assert q["defined"] is True


def test_out_of_range_predictions_are_clipped_for_all_metrics_and_raw_is_preserved():
    raw = [-3.0, 0.2, 7.8, 100.0]
    true = [1, 2, 5, 6]
    assert list(clip_scores(raw)) == [1.0, 1.0, 6.0, 6.0]
    assert list(to_integer_predictions(raw)) == [1, 1, 6, 6]
    assert mae(true, clip_scores(raw)) == pytest.approx(0.5)                      # (0 + 1 + 1 + 0) / 4
    assert rmse(true, clip_scores(raw)) == pytest.approx(math.sqrt(0.5))
    df = pd.DataFrame({"essay_id_comp": list("abcd"), "duplicate_group_key": list("wxyz"), "true_score": true})
    t = prediction_table(df, raw)
    assert list(t["prediction_raw"]) == raw and list(t["prediction_clipped"]) == [1, 1, 6, 6] and list(t["prediction_integer"]) == [1, 1, 6, 6]


def test_confusion_matrix_orientation_and_all_categories_shown():
    m = confusion_matrix([1, 1, 2], [2, 1, 2])
    assert m.shape == (6, 6) and m[0, 0] == 1 and m[0, 1] == 1 and m[1, 1] == 1 and m.sum() == 3 and m[1, 0] == 0


# --------------------------------------------------------- invalid inputs --
@pytest.mark.parametrize("bad", [[1.0, float("nan")], [1.0, float("inf")], [1.0, -float("inf")], [1.0, None], [1.0, "abc"]])
def test_missing_or_nonfinite_predictions_are_rejected(bad):
    with pytest.raises(EvaluationError):
        check_prediction_values(bad)
    with pytest.raises(EvaluationError):
        to_integer_predictions(bad)


def test_invalid_true_scores_and_integer_predictions_rejected():
    for bad in ([0, 1], [7, 1], [2.5, 1], [float("nan"), 1], ["x", 1]):
        with pytest.raises(EvaluationError):
            as_true_scores(bad)
    with pytest.raises(EvaluationError):
        qwk([1, 2], [1, 7])                      # integer prediction outside categories
    with pytest.raises(EvaluationError):
        qwk([1, 2], [1.5, 2])                    # non-integer 'integer' prediction
    with pytest.raises(EvaluationError):
        qwk([1, 2], [1])                         # length mismatch
    with pytest.raises(EvaluationError):
        mae([1, 2], [1.0])


def test_prediction_frame_must_cover_exactly_the_evaluation_essays():
    ids = ["a", "b", "c"]
    ok = pd.DataFrame({"essay_id_comp": ["c", "a", "b"], "prediction_raw": [3.0, 1.0, 2.0]})
    out = validate_prediction_frame(ok, ids)
    assert list(out["essay_id_comp"]) == ids and list(out["prediction_raw"]) == [1.0, 2.0, 3.0]
    with pytest.raises(EvaluationError, match="missing"):
        validate_prediction_frame(ok.iloc[:2], ids)
    with pytest.raises(EvaluationError, match="unexpected"):
        validate_prediction_frame(pd.concat([ok, pd.DataFrame({"essay_id_comp": ["z"], "prediction_raw": [1.0]})]), ids)
    with pytest.raises(EvaluationError, match="duplicated"):
        validate_prediction_frame(pd.concat([ok, ok.iloc[:1]]), ids)
    with pytest.raises(EvaluationError, match="non-finite"):
        validate_prediction_frame(ok.assign(prediction_raw=[3.0, float("nan"), 2.0]), ids)
    with pytest.raises(EvaluationError, match="column"):
        validate_prediction_frame(ok.rename(columns={"prediction_raw": "p"}), ids)


# ----------------------------------------------------------- length groups --
def test_length_groups_use_training_boundaries_with_lower_group_on_ties():
    b = length_group_boundaries([100, 200, 300, 400, 500])        # percentiles at positions 1,2,3 -> exactly 200, 300, 400
    assert b["boundaries"] == [200.0, 300.0, 400.0] and b["source"] == "training essays only"
    labels = assign_length_groups([50, 200, 201, 300, 301, 400, 401, 9999], b)
    assert [l.split()[0] for l in labels] == ["Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4"]
    assert length_group_boundaries([100, 200, 300, 400, 500, 10_000_000])["boundaries"] != b["boundaries"]   # depends only on what it is given


# --------------------------------------------------------------- evaluation --
def make_frame():
    return pd.DataFrame({
        "true_score": [1, 2, 3, 4, 5, 6, 3, 3],
        "prediction_raw": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0, -1.0],
        "prompt_name": ["A"] * 6 + ["B", "B"],
        "computed_word_count": [100, 200, 300, 400, 500, 600, 250, 350]})


def test_evaluate_predictions_structure_and_values():
    b = length_group_boundaries([100, 200, 300, 400, 500])
    r = evaluate_predictions(make_frame(), b)
    assert r["n_essays"] == 8
    # clipped predictions: 1,2,3,4,5,6,6,1 ; errors 0,0,0,0,0,0,3,2 -> MAE 5/8 ; RMSE sqrt(13/8)
    assert r["pooled"]["mae_clipped"] == pytest.approx(5 / 8) and r["pooled"]["rmse_clipped"] == pytest.approx(math.sqrt(13 / 8))
    assert r["prediction_diagnostics"]["raw_outside_1_6"] == 2
    assert sum(map(sum, r["confusion_matrix"]["counts"])) == 8
    pa = {p["prompt_name"]: p for p in r["per_prompt"]}
    assert pa["A"]["n"] == 6 and pa["A"]["qwk"] == pytest.approx(1.0) and pa["A"]["descriptive_only"] is True   # n < 30
    assert pa["B"]["n"] == 2 and pa["B"]["qwk_defined"] in (True, False)
    by = {s["true_score"]: s for s in r["mae_by_true_score"]}
    assert by[3]["n"] == 3 and by[3]["mae_clipped"] == pytest.approx((0 + 3 + 2) / 3)
    lg = {g["length_group"]: g for g in r["mae_by_length_group"]}
    assert sum(g["n"] for g in lg.values()) == 8
    assert lg["Q1 (shortest)"]["n"] == 2                                         # words 100 and 200 (<= 200)


def test_undefined_per_prompt_qwk_is_reported_with_reason():
    f = pd.DataFrame({"true_score": [3, 3, 2, 4], "prediction_raw": [3.0, 3.0, 2.0, 4.0], "prompt_name": ["X", "X", "Y", "Y"],
                      "computed_word_count": [100, 200, 300, 400]})
    r = evaluate_predictions(f, length_group_boundaries([100, 200, 300, 400]))
    x = {p["prompt_name"]: p for p in r["per_prompt"]}["X"]
    assert x["qwk"] is None and x["qwk_defined"] is False and x["qwk_reason"]


def test_evaluation_rejects_invalid_predictions_instead_of_dropping():
    f = make_frame()
    f.loc[2, "prediction_raw"] = float("nan")
    with pytest.raises(EvaluationError):
        evaluate_predictions(f, length_group_boundaries([100, 200, 300]))


# ----------------------------------------------------------------- controls --
def test_training_mean_uses_only_training_scores():
    assert fit_training_mean([1, 2, 3, 6])["mean"] == pytest.approx(3.0)
    with pytest.raises(ControlError):
        fit_training_mean([])


def test_ols_recovers_exact_line_and_ignores_validation():
    w = np.array([100, 200, 400, 800, 1600])
    y = 2.0 + 3.0 * np.log1p(w)
    p = fit_length_ols(w, y)
    assert p["intercept"] == pytest.approx(2.0) and p["slope_per_log1p_word"] == pytest.approx(3.0) and p["training_r_squared"] == pytest.approx(1.0)
    tr = pd.DataFrame({"true_score": [1, 2, 3, 4, 5], "computed_word_count": [100, 200, 300, 400, 500]})
    va1 = pd.DataFrame({"true_score": [1, 6], "computed_word_count": [100, 900]})
    va2 = pd.DataFrame({"true_score": [6, 6], "computed_word_count": [10, 10_000]})
    cfg = {"type": "length_only_ols"}
    assert fit_and_predict(cfg, tr, va1)[0] == fit_and_predict(cfg, tr, va2)[0]                 # fit never sees validation
    m1, m2 = fit_and_predict({"type": "training_mean"}, tr, va1)[0], fit_and_predict({"type": "training_mean"}, tr, va2)[0]
    assert m1 == m2 == {"mean": 3.0, "n_training_essays": 5}
    with pytest.raises(ControlError, match="no variance"):
        fit_length_ols([300, 300, 300], [1, 2, 3])


def synth(tmp):
    rng = np.random.RandomState(1)
    n = 60
    df = pd.DataFrame({"essay_id_comp": [f"E{i:03d}" for i in range(n)], "duplicate_group_key": [f"g{i}" for i in range(n)],
                       "holistic_essay_score": rng.randint(1, 7, n).astype(str), "prompt_name": rng.choice(["P1", "P2"], n),
                       "computed_word_count": rng.randint(150, 900, n).astype(str), "full_text": "text"})
    split = ["train" if i % 5 else "validation" for i in range(n)]
    dev = tmp / "development_essays.csv"
    df.to_csv(dev, index=False)
    mem = tmp / "split_membership.csv"
    pd.DataFrame({"essay_id_comp": df["essay_id_comp"], "split": split}).to_csv(mem, index=False)
    man = tmp / "split_manifest.json"
    man.write_text(json.dumps({"split_id": "SPLIT-001",
                               "inputs": {"development_essays": {"sha256": hashlib.sha256(dev.read_bytes()).hexdigest()}},
                               "output": {"sha256": hashlib.sha256(mem.read_bytes()).hexdigest()},
                               "summary": {"train": {"essays": split.count("train")}, "validation": {"essays": split.count("validation")}}}))
    proto = tmp / "protocol.md"
    proto.write_text("protocol")
    cfgd = tmp / "cfg"
    cfgd.mkdir()
    for name in ("training_mean", "length_only_ols"):
        (cfgd / f"{name}.json").write_text((Path(__file__).resolve().parent.parent / "configs" / "eval001" / f"{name}.json").read_text())
    return dev, mem, man, proto, cfgd, df, np.array(split)


def test_controls_end_to_end_on_synthetic_split(tmp_path):
    dev, mem, man, proto, cfgd, df, split = synth(tmp_path)
    dev_bytes = dev.read_bytes()
    m = ControlRunner(dev, mem, man, proto, cfgd, tmp_path / "out", "pytest").run()
    assert dev.read_bytes() == dev_bytes
    tr_scores = df.loc[split == "train", "holistic_essay_score"].astype(int)
    fitted = json.loads((tmp_path / "out" / "fitted_parameters.json").read_text())
    assert fitted["CTRL-MEAN"]["parameters"]["mean"] == pytest.approx(tr_scores.mean())       # training mean, not the overall mean
    assert fitted["CTRL-MEAN"]["parameters"]["mean"] != pytest.approx(df["holistic_essay_score"].astype(int).mean())
    for cid in ("CTRL-MEAN", "CTRL-LEN"):
        p = pd.read_csv(tmp_path / "out" / "predictions" / f"{cid}_validation_predictions.csv")
        assert list(p.columns) == ["essay_id_comp", "duplicate_group_key", "true_score", "prediction_raw", "prediction_clipped", "prediction_integer"]
        assert set(p["essay_id_comp"]) == set(df.loc[split == "validation", "essay_id_comp"]) and len(p) == 12
        assert np.isfinite(p[["prediction_raw", "prediction_clipped", "prediction_integer"]].to_numpy()).all()
    b = json.loads((tmp_path / "out" / "length_group_boundaries.json").read_text())
    assert b["boundaries"] == pytest.approx([float(np.percentile(df.loc[split == "train", "computed_word_count"].astype(int), q)) for q in (25, 50, 75)])
    assert m["inputs"]["evaluation_protocol"]["sha256"] == hashlib.sha256(proto.read_bytes()).hexdigest()
    assert m["inputs"]["official_test_set"].startswith("not read")
    metrics = json.loads((tmp_path / "out" / "validation_metrics.json").read_text())
    assert metrics["CTRL-MEAN"]["validation"]["pooled"]["qwk"]["qwk"] == pytest.approx(0.0, abs=1e-9)   # constant prediction
    assert metrics["CTRL-LEN"]["validation"]["n_essays"] == 12


def test_controls_refuse_overwrite_changed_inputs_and_missing_protocol(tmp_path):
    dev, mem, man, proto, cfgd, df, split = synth(tmp_path)
    ControlRunner(dev, mem, man, proto, cfgd, tmp_path / "out", "p").run()
    with pytest.raises(ControlError, match="refusing to overwrite"):
        ControlRunner(dev, mem, man, proto, cfgd, tmp_path / "out", "p").run()
    with pytest.raises(ControlError, match="protocol"):
        ControlRunner(dev, mem, man, tmp_path / "none.md", cfgd, tmp_path / "out2", "p").run()
    with open(dev, "a") as fh:
        fh.write("\n")
    with pytest.raises(ControlError, match="differs"):
        load_split_data(dev, mem, man)


def test_config_with_hyperparameters_is_rejected_and_runner_has_no_test_input(tmp_path):
    from controls import load_config
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"protocol": "EVAL-001", "type": "length_only_ols", "hyperparameters": {"alpha": 1}}))
    with pytest.raises(ControlError):
        load_config(p)
    assert "test" not in " ".join(inspect.signature(ControlRunner.__init__).parameters)


def test_independent_verifier_passes_then_detects_tampering(tmp_path):
    from verify_controls import verify
    dev, mem, man, proto, cfgd, df, split = synth(tmp_path)
    ControlRunner(dev, mem, man, proto, cfgd, tmp_path / "out", "p").run()
    r = verify(tmp_path / "out", dev, mem, man, proto, cfgd)
    assert r["all_passed"], [k for k, v in r["checks"].items() if not v]
    p = tmp_path / "out" / "predictions" / "CTRL-LEN_validation_predictions.csv"
    t = pd.read_csv(p)
    t.loc[0, "prediction_raw"] += 0.5                                                # tamper with a saved prediction
    t.to_csv(p, index=False)
    f = {k for k, v in verify(tmp_path / "out", dev, mem, man, proto, cfgd)["checks"].items() if not v}
    assert {"CTRL-LEN_saved_raw_predictions_equal_refit", "output_files_match_recorded_hashes"} <= f
    proto.write_text("protocol edited after the run")
    assert "protocol_unchanged_since_run" in {k for k, v in verify(tmp_path / "out", dev, mem, man, proto, cfgd)["checks"].items() if not v}


def test_cli_runs_to_completion_with_exit_code_zero(tmp_path, capsys):
    import run_controls
    dev, mem, man, proto, cfgd, df, split = synth(tmp_path)
    rc = run_controls.main(["--development", str(dev), "--membership", str(mem), "--split-manifest", str(man),
                            "--protocol", str(proto), "--config-dir", str(cfgd), "--out-dir", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert rc == 0 and "CTRL-MEAN" in out and "CTRL-LEN" in out and "pooled QWK=" in out
    assert run_controls.main(["--development", str(dev), "--membership", str(mem), "--split-manifest", str(man),
                              "--protocol", str(proto), "--config-dir", str(cfgd), "--out-dir", str(tmp_path / "out")]) == 2   # no overwrite


# ------------------------------------------------ separate-implementation check --
def test_crosscheck_module_imports_no_production_evaluation_code():
    import ast
    tree = ast.parse((Path(__file__).resolve().parent.parent / "src" / "crosscheck_controls.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert not imported & {"evaluation", "controls", "dataset_audit", "split_development"}
    assert "sklearn" in imported


@pytest.mark.parametrize("raw,clipped,integer", [(2.5, 2.5, 3), (1.5, 1.5, 2), (6.5, 6.0, 6), (0.2, 1.0, 1), (-9.0, 1.0, 1),
                                                 (2.4999999999999996, 2.4999999999999996, 2), (5.5, 5.5, 6)])
def test_exact_fraction_conversion_matches_protocol(raw, clipped, integer):
    from crosscheck_controls import exact_clip_round
    assert exact_clip_round(raw) == (clipped, integer)


def test_crosscheck_agrees_on_a_real_run_and_detects_tampering(tmp_path):
    from crosscheck_controls import crosscheck, main
    dev, mem, man, proto, cfgd, df, split = synth(tmp_path)
    ControlRunner(dev, mem, man, proto, cfgd, tmp_path / "out", "p").run()
    r = crosscheck(tmp_path / "out")
    assert r["all_passed"], [k for k, v in r["checks"].items() if not v]
    assert r["labels"] == [1, 2, 3, 4, 5, 6]
    for c in r["controls"].values():
        assert abs(c["saved"]["qwk"] - c["sklearn"]["qwk"]) < 1e-9 and abs(c["saved"]["mae"] - c["sklearn"]["mae"]) < 1e-9
    assert main(["--out-dir", str(tmp_path / "out")]) == 0
    assert main(["--out-dir", str(tmp_path / "out")]) == 2                              # no overwrite of the saved cross-check
    mp = tmp_path / "out" / "validation_metrics.json"                                   # tamper with the SAVED metrics
    m = json.loads(mp.read_text())
    m["CTRL-LEN"]["validation"]["pooled"]["mae_clipped"] += 0.01
    mp.write_text(json.dumps(m))
    assert "CTRL-LEN_mae_agrees" in {k for k, v in crosscheck(tmp_path / "out")["checks"].items() if not v}
    p = tmp_path / "out" / "predictions" / "CTRL-MEAN_validation_predictions.csv"       # tamper with a saved integer prediction
    t = pd.read_csv(p)
    t.loc[0, "prediction_integer"] = 6
    t.to_csv(p, index=False)
    f = {k for k, v in crosscheck(tmp_path / "out")["checks"].items() if not v}
    assert "CTRL-MEAN_integer_column_equals_exact_fraction_round_half_up" in f and "CTRL-MEAN_qwk_agrees" in f
