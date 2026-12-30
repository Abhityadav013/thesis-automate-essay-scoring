"""CLI for FINAL-EVAL-001. Stages: gate | freeze-inventory | prepare | predict | freeze | evaluate | verify | report | all-test | dry-run.

PYTORCH_ENABLE_MPS_FALLBACK=0 is set for child processes. Each stage stops with exit code 3 on a FinalEvalError and writes results/final_eval001/STOP_FOR_REVIEW_<stage>.json.
"""
import os
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import final_eval_stages as st  # noqa: E402
from final_eval_data import FinalEvalError, utc  # noqa: E402

NEW_CODE = ["src/final_eval_data.py", "src/final_eval_systems.py", "src/final_eval_predict_classical.py", "src/final_eval_predict_encoder.py", "src/final_eval_stages.py",
            "src/run_final_eval001.py", "src/final_eval_report.py", "src/final_eval_uncertainty.py", "src/final_eval001_inventory.py", "src/encoder001_pilot.py", "src/dataset_audit.py",
            "src/prepare_training.py", "src/exclusions.py", "src/evaluation.py", "src/controls.py", "src/encoder001_model.py", "src/encoder001_tokenization.py",
            "tests/test_final_eval_data.py", "tests/test_final_eval_uncertainty.py"]


def run_stage(name, fn):
    print(f"=== stage {name} start {utc()}", flush=True)
    try:
        r = fn()
    except FinalEvalError as exc:
        p = st.FE / f"STOP_FOR_REVIEW_{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"stage": name, "reason": str(exc)[:4000], "utc": utc(), "note": "no setting, system or seed was changed; nothing was retrained or reselected"}, indent=2))
        print(f"STOP FOR REVIEW at stage {name}: {str(exc)[:600]}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    print(f"=== stage {name} done {utc()}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gate", "freeze-inventory", "prepare", "predict", "freeze", "evaluate", "verify", "report", "all-test", "dry-run"])
    a = ap.parse_args()
    s = a.stage
    if s == "gate":
        run_stage("gate", st.stage_gate)
    elif s == "freeze-inventory":
        run_stage("freeze-inventory", lambda: st.stage_freeze_inventory(NEW_CODE))
    elif s == "dry-run":
        ctx = st.context_dry_run()
        run_stage("dry-run-evaluate", lambda: st.stage_evaluate(ctx))
        run_stage("dry-run-verify", lambda: st.stage_verify(ctx))
    else:
        order = ["prepare", "predict", "freeze", "evaluate", "verify"] if s == "all-test" else [s]
        for stage in order:
            if stage != "report":
                run_stage("verify-frozen-inventory", st.verify_frozen_inventory)
            if stage == "prepare":
                run_stage("prepare", st.stage_prepare)
            elif stage == "predict":
                run_stage("predict", st.stage_predict)
            elif stage == "freeze":
                run_stage("freeze", st.stage_freeze)
            elif stage == "evaluate":
                run_stage("evaluate", lambda: st.stage_evaluate(st.context_test()))
            elif stage == "verify":
                run_stage("verify", lambda: st.stage_verify(st.context_test()))
            elif stage == "report":
                import final_eval_report as fr
                run_stage("report", lambda: fr.build(st.context_test()))


if __name__ == "__main__":
    main()
