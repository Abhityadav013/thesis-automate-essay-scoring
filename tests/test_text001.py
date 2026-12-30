"""Synthetic checks for TEXT-001 (TF-IDF + Ridge). Tiny corpora with hand-derived expectations; no real data, no test set."""

import hashlib
import inspect
import json
import math
import random
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import text001  # noqa: E402
from evaluation import length_group_boundaries  # noqa: E402
from text001 import (CONFIG_FILES, TextError, TextRunner, build_vectorizer, feature_diagnostics, fit_candidate,  # noqa: E402
                     fit_pipeline, rank_candidates)
from verify_text001 import reconstruct_raw, verify  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
REAL_CFG = PROJECT / "configs" / "text001"
VEC = json.loads((REAL_CFG / "tfidf_vectorizer.json").read_text())


# ----------------------------------------------------------- representation --
def test_min_df_applies_before_max_features():
    docs = ["a a a a " + "z " * 100, "a b", "b b c", "b c"]        # z: df=1 but by far the highest term frequency
    v = build_vectorizer(VEC, ngram_range=(1, 1), min_df=2, max_features=2)
    v.fit(docs)
    assert set(v.vocabulary_) == {"a", "b"}                          # z excluded by min_df, c (tf 2) cut by max_features


def test_analyzer_lowercases_keeps_single_chars_splits_apostrophes_and_builds_bigrams():
    an = build_vectorizer(VEC).build_analyzer()
    assert an("A Don't, THE cat") == ["a", "don", "t", "the", "cat", "a don", "don t", "t the", "the cat"]


def test_vocabulary_and_idf_come_from_training_text_only():
    v = build_vectorizer(VEC, ngram_range=(1, 1), min_df=1)
    v.fit(["red green", "green blue"])
    vocab, idf = dict(v.vocabulary_), v.idf_.copy()
    X = v.transform(["red purple purple purple", "orange yellow"])
    assert dict(v.vocabulary_) == vocab and np.array_equal(v.idf_, idf)           # validation text changes nothing
    assert "purple" not in v.vocabulary_ and X.shape[1] == 3
    assert X[0].nnz == 1 and X[1].nnz == 0                                         # unseen words ignored; second essay all-zero


def test_sublinear_tf_idf_and_l2_values_by_hand():
    v = build_vectorizer(VEC, ngram_range=(1, 1), min_df=1)
    X = v.fit_transform(["a a b", "b c"]).toarray()                                # vocabulary a, b, c ; n = 2 documents
    idf_a, idf_b, idf_c = math.log(3 / 2) + 1, math.log(3 / 3) + 1, math.log(3 / 2) + 1   # smooth idf = ln((1+n)/(1+df)) + 1
    w = np.array([(1 + math.log(2)) * idf_a, 1.0 * idf_b, 0.0])                    # tf: a=2 -> 1+ln2, b=1 -> 1
    assert X[0] == pytest.approx(w / np.linalg.norm(w))
    w2 = np.array([0.0, 1.0 * idf_b, 1.0 * idf_c])
    assert X[1] == pytest.approx(w2 / np.linalg.norm(w2))
    assert np.linalg.norm(X[0]) == pytest.approx(1.0) and list(v.vocabulary_) == ["a", "b", "c"]


# --------------------------------------------------------------------- Ridge --
def ridge_cfg(alpha=1.0, max_iter=10000):
    c = json.loads((REAL_CFG / "ridge_a1.json").read_text())
    c["ridge_kwargs"] = {**c["ridge_kwargs"], "alpha": alpha, "max_iter": max_iter}
    return c


def test_lsqr_solution_matches_exact_dense_ridge_solution():
    rng = np.random.RandomState(0)
    X = sp.random(60, 40, density=0.3, random_state=rng, format="csr")
    y = rng.randint(1, 7, 60).astype(float)
    for alpha in (0.1, 1.0, 10.0, 100.0):
        m, info, *_ = fit_candidate(ridge_cfg(alpha), X, y, X)
        Xd = X.toarray()
        xm, ym = Xd.mean(0), y.mean()
        Xc = Xd - xm
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(40), Xc.T @ (y - ym))
        assert np.abs(m.coef_ - w).max() < 1e-4 and abs(m.intercept_ - (ym - xm @ w)) < 1e-4     # test tolerance for lsqr tol 1e-6
        assert info["solver_used"] == "lsqr" and info["screening_passed"] is True and info["n_iter"] < 10000


def test_screening_rule_flags_iteration_limit_and_is_documented_as_a_screen_only():
    rng = np.random.RandomState(1)
    X = sp.random(200, 300, density=0.1, random_state=rng, format="csr")
    y = rng.randint(1, 7, 200).astype(float)
    _, info, *_ = fit_candidate(ridge_cfg(0.1, max_iter=1), X, y, X)
    assert info["n_iter"] == 1 and info["screening_passed"] is False
    assert "does not establish" in info["screening_note"]


def test_fit_records_warnings_and_rejects_non_finite_output(monkeypatch):
    X = sp.random(30, 10, density=0.5, random_state=0, format="csr")
    y = np.arange(30) % 6 + 1.0
    real_fit = Ridge.fit

    def noisy_fit(self, *a, **k):
        warnings.warn("custom solver note")
        return real_fit(self, *a, **k)
    monkeypatch.setattr(Ridge, "fit", noisy_fit)
    _, info, *_ = fit_candidate(ridge_cfg(), X, y, X)
    assert any("custom solver note" in w for w in info["warnings"])
    monkeypatch.setattr(Ridge, "predict", lambda self, X: np.full(X.shape[0], np.nan))
    with pytest.raises(TextError, match="non-finite"):
        fit_candidate(ridge_cfg(), X, y, X)


# ----------------------------------------------------------------- selection --
def cand(cid, alpha, qwk, mae, passed=True):
    return {"config_id": cid, "alpha": alpha, "screening_passed": passed, "finite": True, "validation_qwk": qwk, "validation_mae": mae}


def test_selection_rules():
    r = rank_candidates([cand("a", 0.1, 0.60, 0.9), cand("b", 1, 0.70, 0.9), cand("c", 10, 0.65, 0.8)])
    assert r["selected"] == "b" and r["ranking"] == ["b", "c", "a"] and not r["qwk_tie_with_runner_up"]
    r = rank_candidates([cand("a", 1, 0.70, 0.9), cand("b", 10, 0.70, 0.8)])                  # exact QWK tie -> lower MAE
    assert r["selected"] == "b" and r["qwk_tie_with_runner_up"] and not r["mae_tie_too_so_larger_alpha_used"]
    r = rank_candidates([cand("a", 1, 0.70, 0.9), cand("b", 100, 0.70, 0.9), cand("c", 10, 0.70, 0.9)])   # tie on both -> larger alpha
    assert r["selected"] == "b" and r["mae_tie_too_so_larger_alpha_used"]
    r = rank_candidates([cand("a", 1, 0.99, 0.1, passed=False), cand("b", 10, 0.50, 0.9)])    # best but ineligible is excluded
    assert r["selected"] == "b" and r["ineligible"] == ["a"]
    with pytest.raises(TextError, match="screening"):
        rank_candidates([cand("a", 1, 0.9, 0.1, passed=False)])


# ------------------------------------------------------- synthetic pipeline --
WORDS = "the a an of to and in that is it for as was with be by on not he this are essay school students should because many people think good bad important".split()


def synth(tmp, n_train=90, n_val=30, seed=3):
    rng = random.Random(seed)
    n = n_train + n_val
    rows = []
    for i in range(n):
        k = rng.randint(25, 90)
        words = [rng.choice(WORDS) for _ in range(k)]
        score = min(6, max(1, 1 + sum(w in ("important", "because", "should") for w in words) // 2 + rng.randint(0, 2)))
        text = " ".join(words) + (" Don't!" if i % 7 == 0 else "")
        rows.append(dict(essay_id_comp=f"E{i:03d}", duplicate_group_key=f"g{i}", holistic_essay_score=str(score),
                         prompt_name=rng.choice(["P1", "P2"]), computed_word_count=str(len(text.split())), full_text=text))
    df = pd.DataFrame(rows)
    split = ["train"] * n_train + ["validation"] * n_val
    dev, mem, man = tmp / "development_essays.csv", tmp / "split_membership.csv", tmp / "split_manifest.json"
    df.to_csv(dev, index=False)
    pd.DataFrame({"essay_id_comp": df["essay_id_comp"], "split": split}).to_csv(mem, index=False)
    man.write_text(json.dumps({"split_id": "SPLIT-001", "inputs": {"development_essays": {"sha256": hashlib.sha256(dev.read_bytes()).hexdigest()}},
                               "output": {"sha256": hashlib.sha256(mem.read_bytes()).hexdigest()},
                               "summary": {"train": {"essays": n_train}, "validation": {"essays": n_val}}}))
    cfgd = tmp / "cfg"
    shutil.copytree(REAL_CFG, cfgd)
    spec = tmp / "spec.md"
    spec.write_text("specification text")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    prerun = tmp / "prerun.json"
    prerun.write_text(json.dumps({"recorded_utc": "2026-10-21T00:00:00+00:00", "text_models_fitted_before_this_record": False,
                                  "official_test_set_accessed": False, "specification": {"sha256": sha(spec)},
                                  "configs": {f"configs/text001/{p.name}": sha(p) for p in cfgd.glob("*.json")},
                                  "pre_recorded_tolerances": {"sklearn_metric_crosscheck_abs": 1e-9, "reconstruction_max_abs_raw_prediction_diff": 1e-8,
                                                              "repeat_max_abs_raw_prediction_diff": 1e-8, "repeat_idf_max_abs_diff": 1e-12}}))
    bounds = tmp / "bounds.json"
    bounds.write_text(json.dumps(length_group_boundaries(df.loc[:n_train - 1, "computed_word_count"].astype(int))))
    return dev, mem, man, spec, cfgd, prerun, bounds, df


def runner(tmp, parts, out="out"):
    dev, mem, man, spec, cfgd, prerun, bounds, df = parts
    return TextRunner(dev, mem, man, spec, cfgd, prerun, bounds, tmp / "controls", tmp / out, "pytest")


def load_cfgs(cfgd):
    return json.loads((cfgd / "tfidf_vectorizer.json").read_text()), [json.loads((cfgd / f).read_text()) for f in CONFIG_FILES]


def test_pipeline_is_deterministic_and_reconstruction_matches_model(tmp_path):
    dev, mem, man, spec, cfgd, prerun, bounds, df = synth(tmp_path)
    tr, va, _ = text001.load_text_split(dev, mem, man)
    cv, cf = load_cfgs(cfgd)
    a, b = fit_pipeline(tr, va, cv, cf), fit_pipeline(tr, va, cv, cf)
    terms, idf = list(a["vectorizer"].get_feature_names_out()), a["vectorizer"].idf_
    for cid, f in a["fits"].items():
        assert np.abs(f["raw_val"] - b["fits"][cid]["raw_val"]).max() < 1e-12                       # deterministic repeat
        rec = reconstruct_raw(list(va["full_text"]), terms, idf, f["model"].coef_, float(f["model"].intercept_))
        assert np.abs(rec - f["raw_val"]).max() < 1e-9                                              # separate implementation agrees
    assert set(a["fits"]) == {"TEXT001-RIDGE-a0p1", "TEXT001-RIDGE-a1", "TEXT001-RIDGE-a10", "TEXT001-RIDGE-a100"}


def test_zero_feature_validation_essay_gets_the_intercept(tmp_path):
    dev, mem, man, spec, cfgd, prerun, bounds, df = synth(tmp_path)
    tr, va, _ = text001.load_text_split(dev, mem, man)
    va = va.copy()
    va.loc[0, "full_text"] = "qqqq zzzz"                                                              # no in-vocabulary term
    cv, cf = load_cfgs(cfgd)
    p = fit_pipeline(tr, va, cv, cf[:1])
    f = next(iter(p["fits"].values()))
    assert p["X_val"][0].nnz == 0 and f["raw_val"][0] == pytest.approx(f["model"].intercept_)
    d = feature_diagnostics(p["vectorizer"], p["X_train"], p["X_val"], va["full_text"], tr["full_text"])
    assert d["essays_with_no_in_vocabulary_term"]["validation"] == 1
    assert d["unigrams_in_vocabulary"] + d["bigrams_in_vocabulary"] == d["vocabulary_size"]
    assert d["uncapped_count_fit"]["cap_applied"] is False


def test_end_to_end_run_saves_everything_and_verifier_passes(tmp_path):
    parts = synth(tmp_path)
    m = runner(tmp_path, parts).run()
    out = tmp_path / "out"
    assert sorted(m["headline_validation"]) == sorted(["TEXT001-RIDGE-a0p1", "TEXT001-RIDGE-a1", "TEXT001-RIDGE-a10", "TEXT001-RIDGE-a100"])
    assert m["inputs"]["official_test_set"].startswith("not read") and m["selected"] in m["headline_validation"]
    assert {p.suffix for p in (out / "fitted").iterdir()} <= {".json", ".npz", ".npy"}              # no pickle files
    np.load(out / "fitted" / "idf.npy", allow_pickle=False)
    sel = json.loads((out / "selection.json").read_text())
    assert "not an unbiased final performance estimate" in sel["selection"]["caveat"]
    fd = json.loads((out / "feature_diagnostics.json").read_text())
    assert "STUDENT TEXT" in fd["top_terms_selected_candidate"]["flag"].upper() and len(fd["top_terms_selected_candidate"]["highest_weight"]) == 20
    for cid in m["headline_validation"]:
        p = pd.read_csv(out / "predictions" / f"{cid}_validation_predictions.csv")
        assert list(p.columns) == ["essay_id_comp", "duplicate_group_key", "true_score", "prediction_raw", "prediction_clipped", "prediction_integer"]
        assert len(p) == 30 and np.isfinite(p.iloc[:, 3:].to_numpy()).all()
    mets = json.loads((out / "validation_metrics.json").read_text())
    assert all(v["fit"]["n_iter"] is not None and "warnings" in v["fit"] for v in mets.values())
    dev, mem, man, spec, cfgd, prerun, bounds, df = parts
    r = verify(out, dev, mem, man, spec, cfgd, prerun)
    assert r["all_passed"], [k for k, v in r["checks"].items() if not v]
    assert r["detail"]["tolerances_used"]["repeat_max_abs_raw_prediction_diff"] == 1e-8
    # tamper: edit a saved coefficient -> hash, reconstruction and prediction checks fail
    z = dict(np.load(out / "fitted" / "TEXT001-RIDGE-a1_model.npz", allow_pickle=False))
    z["coef"] = z["coef"] + 0.5
    np.savez(out / "fitted" / "TEXT001-RIDGE-a1_model.npz", **z)
    f = {k for k, v in verify(out, dev, mem, man, spec, cfgd, prerun)["checks"].items() if not v}
    assert "saved_outputs_match_manifest_hashes" in f and "TEXT001-RIDGE-a1_reconstruction_within_tolerance" in f


def test_guards_overwrite_changed_spec_changed_config_and_no_test_input(tmp_path):
    parts = synth(tmp_path)
    runner(tmp_path, parts).run()
    with pytest.raises(TextError, match="refusing to overwrite"):
        runner(tmp_path, parts).run()
    dev, mem, man, spec, cfgd, prerun, bounds, df = parts
    spec.write_text("edited after the pre-run record")
    with pytest.raises(TextError, match="specification differs"):
        runner(tmp_path, parts, "out2").run()
    spec.write_text("specification text")
    c = json.loads((cfgd / "ridge_a10.json").read_text())
    c["ridge_kwargs"]["alpha"] = 7
    (cfgd / "ridge_a10.json").write_text(json.dumps(c))
    with pytest.raises(TextError, match="differs from the hash recorded"):
        runner(tmp_path, parts, "out3").run()
    assert "test" not in " ".join(inspect.signature(TextRunner.__init__).parameters)


def test_changed_prepared_file_stops_the_run(tmp_path):
    parts = synth(tmp_path)
    with open(parts[0], "a") as fh:
        fh.write("\n")
    with pytest.raises(TextError, match="differs"):
        runner(tmp_path, parts).run()
    assert not (tmp_path / "out" / "run_manifest.json").exists()


def test_real_configuration_files_match_the_specification():
    cfgs = [json.loads((REAL_CFG / f).read_text()) for f in CONFIG_FILES]
    assert [c["ridge_kwargs"]["alpha"] for c in cfgs] == [0.1, 1, 10, 100]
    for c in cfgs:
        k = c["ridge_kwargs"]
        assert (k["solver"], k["tol"], k["max_iter"], k["fit_intercept"]) == ("lsqr", 1e-06, 10000, True)
        assert "iteration_limit_screening_rule" in c and "convergence_rule" not in c
    k = VEC["kwargs"]
    assert (k["ngram_range"], k["min_df"], k["max_features"], k["sublinear_tf"], k["use_idf"], k["smooth_idf"], k["norm"], k["lowercase"],
            k["token_pattern"], k["stop_words"], k["strip_accents"]) == ([1, 2], 2, 50000, True, True, True, "l2", True, r"(?u)\b\w+\b", None, None)
