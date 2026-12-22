"""CPU-only tests for the Run5 tooling (diagnose/summarize/queue/smoke)."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import diagnose_v5 as d5  # noqa: E402
import queue_run5 as q5  # noqa: E402
import smoke_run5 as sr  # noqa: E402
import summarize_v5_val as s5  # noqa: E402

PLAN_PATH = ROOT / "docs" / "experiments" / "v1_tier" / "Run5_plan.json"


def _load_plan() -> dict:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _write_run(
    output_root: Path,
    run: str,
    counts,
    *,
    dataset: str = "SYSU-CD-256",
    summary_best_epoch=None,
    diagnostics: bool = False,
    arm=None,
    seed=None,
    protocol: str = "strict",
    eval_split: str = "val",
    epochs_planned=None,
) -> Path:
    """Create a synthetic Run5 run dir with a protocol-valid summary and CSV.

    Rows are 0-based (epoch 0..n-1) and carry protocol/eval_split, matching
    models/train.py. Summary metadata matches the fields written by train.py.
    """
    arm_meta = dict(arm or {})
    match = re.match(r"^Run5_(.+)_sysu_seed(\d+)_strict$", run)
    if seed is None:
        seed = int(arm_meta.get("seed", match.group(2) if match else 42))
    router = str(arm_meta.get("router_mode") or "off")
    ictpd = str(arm_meta.get("ictpd_mode") or "off")
    ecsr = str(arm_meta.get("ecsr_mode") or "off")
    run_dir = output_root / "v1_tier" / run / dataset
    run_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "epoch,tp,fp,fn,tn,precision,recall,f1,iou,oa,kappa,seconds,loss,"
        "protocol,eval_split,best_f1,params_m,flops_g,"
        "innovation_ramp,i_weight_eff,e_weight_eff\n"
    )
    lines = [header]
    epoch_rows = []
    running_best = 0.0
    for i, (tp, fp, fn, tn) in enumerate(counts):
        m = d5.metrics_from_counts(tp, fp, fn, tn)
        running_best = max(running_best, m["f1"])
        epoch_rows.append({"epoch": i, **m})
        row_metrics = ",".join(
            f"{m[k]:.12f}" for k in ("precision", "recall", "f1", "iou", "oa", "kappa")
        )
        lines.append(
            f"{i},{tp},{fp},{fn},{tn},{row_metrics},10.0,1.0,"
            f"{protocol},{eval_split},{running_best:.12f},2.894018,1.062109184,"
            f"1.0,0.0,0.05\n"
        )
    (run_dir / "train_log.csv").write_text("".join(lines), encoding="utf-8")
    best = max(epoch_rows, key=lambda r: (r["f1"], -r["epoch"]))
    n_planned = len(counts) if epochs_planned is None else int(epochs_planned)
    summary = {
        "dataset": dataset,
        "run": run,
        "protocol": protocol,
        "eval_split": eval_split,
        "best_epoch": best["epoch"] if summary_best_epoch is None else summary_best_epoch,
        "best_f1": best["f1"],
        "best_checkpoint": f"x_best_F1={best['f1']}.pth",
        "seed": seed,
        "epochs_planned": n_planned,
        "epochs": len(counts),
        "impl_version": "run5-evidence-1",
        "router_mode": router,
        "params_m": 2.894018,
        "train_params_m": 2.894018,
        "flops_g": 1.062109184,
        "finished": "2026-12-21 18:00:00",
        "test_pending": True,
        "innovation": {
            "ictpd_mode": ictpd,
            "ecsr_mode": ecsr,
            "router_mode": router,
            "policy": "pulse",
            "start": 5,
            "ramp": 5,
            "decay_start": 30,
            "end": 60,
            "ecsr_student_start": 5,
            "ictpd_student_start": 5,
            "evidence_start": 10,
            "ictpd_weight": 0.0,
            "ecsr_weight": 0.05,
        },
    }
    _write_json(run_dir / "summary.json", summary)
    if diagnostics:
        _write_json(
            run_dir / "diagnostics_val_best.json",
            {
                "schema": "run5-diagnostics-1",
                "subset": {"pairs": 256},
                "backbone": {"tp": 1, "fp": 2, "fn": 3, "tn": 4, "f1": 0.5},
                "error_groups": {"structure_fn": {"pixels": 10}},
            },
        )
        _write_json(
            run_dir / "diagnostics_val_epoch_059.json",
            {"schema": "run5-diagnostics-1", "subset": {"pairs": 256}, "backbone": {}},
        )
    return run_dir


def test_diagnose_metrics_transitions_and_finalize():
    m = d5.metrics_from_counts(100, 20, 20, 200)
    assert m["precision"] == pytest.approx(100 / 120)
    assert m["recall"] == pytest.approx(100 / 120)
    assert m["f1"] == pytest.approx(2 * 100 / 240)
    assert m["iou"] == pytest.approx(100 / 140)
    assert m["oa"] == pytest.approx(300 / 340)

    bp = torch.tensor([[0, 0, 1, 0, 0, 1, 1, 0]], dtype=torch.bool)
    pp = torch.tensor([[0, 1, 0, 0, 0, 1, 0, 0]], dtype=torch.bool)
    gt = torch.tensor([[0, 1, 1, 0, 1, 1, 0, 0]], dtype=torch.bool)
    valid = torch.tensor([[True, True, True, True, True, True, True, False]])
    groups = {"e": torch.tensor([[False, False, True, False, False, False, False, False]])}
    t = d5.transitions_from_masks(bp, pp, valid, base_gt=gt, groups=groups)
    g = t["global"]
    assert g["fn_to_tp"] == 1  # pos1: base 0, pert 1, gt 1
    assert g["tp_to_fn"] == 1  # pos2: base 1, pert 0, gt 1
    assert g["fp_to_tn"] == 1  # pos6: base 1, pert 0, gt 0
    assert g["base_fp"] == 1 and g["base_fn"] == 2 and g["base_tn"] == 2
    assert t["e"]["fn_to_tp"] == 0 and t["e"]["tp_to_fn"] == 1
    fin = d5.finalize_transitions(t)
    assert fin["global"]["fn_to_tp_rate"] == pytest.approx(0.5)
    assert fin["e"]["tp_to_fn_rate"] == pytest.approx(1.0)
    acc = {}
    d5.add_transitions(acc, t)
    d5.add_transitions(acc, t)
    assert acc["global"]["fn_to_tp"] == 2


def test_diagnose_error_subtypes():
    margin = torch.full((1, 16, 16), -3.0)
    mask = torch.zeros((1, 16, 16), dtype=torch.long)
    # Component A: whole missed 2x2 GT block.
    mask[0, 1:3, 1:3] = 1
    # Component B: 6x6 GT block, mostly predicted foreground.
    mask[0, 5:11, 5:11] = 1
    margin[0, 5:11, 5:11] = 3.0
    # Missed interior pixel (3x3 all GT) and missed boundary pixel (has a
    # non-GT neighbour above).
    margin[0, 7, 7] = -3.0
    margin[0, 5, 7] = -3.0
    # FP adjacent to the GT boundary, and a far-background FP (>4 px away).
    margin[0, 4, 7] = 3.0
    margin[0, 0, 14] = 3.0
    # Ignored pixel must not contribute even with a foreground margin.
    mask[0, 14, 14] = 255
    margin[0, 14, 14] = 5.0
    c = d5.error_subtypes_from_margin(margin, mask)
    assert c["whole_miss_px"] == 4
    assert c["whole_miss_components"] == 1
    assert c["interior_miss_px"] == 1
    assert c["other_fn_px"] == 1
    assert c["boundary_bleed_px"] == 1
    assert c["far_bg_fp_px"] == 1
    assert c["other_fp_px"] == 0
    assert c["total_fn_px"] == 6
    assert c["total_fp_px"] == 2
    assert c["total_error_px"] == 8
    assert c["whole_miss_px"] + c["interior_miss_px"] + c["other_fn_px"] == c["total_fn_px"]
    assert c["boundary_bleed_px"] + c["far_bg_fp_px"] + c["other_fp_px"] == c["total_fp_px"]


def test_summarize_analyze_run_and_diagnostics_scan(tmp_path):
    out = tmp_path / "out"
    # Epoch 1 best (higher F1), epoch 2 worse; diagnostics_val_best + epoch file.
    _write_run(
        out,
        "Run5_B_sysu_seed42_strict",
        [(100, 20, 20, 200), (90, 40, 30, 180)],
        diagnostics=True,
    )
    arm = {
        "arm": "B",
        "run": "Run5_B_sysu_seed42_strict",
        "router_mode": "off",
        "ictpd_mode": "off",
        "ecsr_mode": "off",
        "gates": [],
    }
    data = s5.analyze_run(arm, out / "v1_tier" / arm["run"] / "SYSU-CD-256")
    assert data["complete"] is True
    assert data["best_epoch"] == 0
    assert data["best_f1"] == pytest.approx(2 * 100 / 240)
    m1 = d5.metrics_from_counts(100, 20, 20, 200)
    m2 = d5.metrics_from_counts(90, 40, 30, 180)
    assert data["tail20_f1"] == pytest.approx((m1["f1"] + m2["f1"]) / 2)
    assert data["last_epoch"] == 1
    assert data["epoch_consistent"] is True
    assert set(data["diagnostics"]) == {"best", "epoch_059"}
    assert data["diagnostics"]["best"]["schema"] == "run5-diagnostics-1"
    assert data["cost"]["total_train_seconds"] == pytest.approx(20.0)


def _screen_fixture(tmp_path):
    plan = _load_plan()
    plan["stages"]["screen"]["approved"] = True
    plan_path = tmp_path / "Run5_plan.json"
    _write_json(plan_path, plan)
    out = tmp_path / "out"
    num = tmp_path / "dataset" / "num.txt"
    num.parent.mkdir(parents=True, exist_ok=True)
    # B: 100/20/20/200; P: 101/19/19/201; R: 105/18/15/202 (R six-metric positive vs B).
    # Full 200 epochs (0..199) to match the frozen strict protocol.
    n_epochs = int(plan["train"]["epochs"])
    arms = {a["arm"]: a for a in plan["stages"]["screen"]["arms"]}
    _write_run(out, "Run5_B_sysu_seed42_strict", [(100, 20, 20, 200)] * n_epochs, arm=arms["B"])
    _write_run(out, "Run5_P_sysu_seed42_strict", [(101, 19, 19, 201)] * n_epochs, arm=arms["P"])
    _write_run(out, "Run5_R_sysu_seed42_strict", [(105, 18, 15, 202)] * n_epochs, arm=arms["R"])
    return plan, plan_path, out


def test_summarize_build_report_gates_and_approval(tmp_path):
    plan, plan_path, out = _screen_fixture(tmp_path)

    unapproved = copy.deepcopy(plan)
    unapproved["stages"]["screen"]["approved"] = False
    p_un = tmp_path / "unapproved.json"
    _write_json(p_un, unapproved)
    with pytest.raises(s5.SummaryError):
        s5.build_report(unapproved, p_un, out, "screen")
    rep_dry = s5.build_report(unapproved, p_un, out, "screen", dry_run=True)
    assert rep_dry["dry_run"] is True

    rep = s5.build_report(plan, plan_path, out, "screen")
    assert rep["schema"] == "run5-screen-report-1"
    assert rep["complete"] is True
    r = rep["gates"]["R"]
    assert r["performance"]["passed"] is True
    assert r["vs_control"]["passed"] is True
    assert r["vs_control"]["best_control_arm"] == "P"
    assert r["delivery_six_metrics_all_positive"]["passed"] is True
    assert rep["verdicts"]["R"]["passed"] is True
    assert "P" in rep["runs"] and "B" in rep["runs"]
    assert rep["runs"]["R"]["diffs_vs_baseline"]["f1"]["diff_pp"] > 0.5
    assert rep["screen_summary"]["baseline_arm"] == "B"
    assert rep["screen_summary"]["candidate_next_stage_allowed"] is True
    assert rep["stop_rule"]["action"] == "continue"
    assert rep["screen_summary"]["stop_rule_action"] == "continue"

    checked = s5.build_report(plan, plan_path, out, "screen", check_run="P")
    assert checked["schema"] == "run5-check-run-1"
    assert checked["arm"] == "P"
    assert checked["gates"]["performance"]["passed"] is True


def test_summarize_identities_incomplete_epochs_and_missing_counts(tmp_path):
    plan = _load_plan()
    plan["stages"]["screen"]["approved"] = True
    plan_path = tmp_path / "Run5_plan.json"
    _write_json(plan_path, plan)
    out = tmp_path / "out"
    arms = {a["arm"]: a for a in plan["stages"]["screen"]["arms"]}
    counts = [(100, 20, 20, 200)] * int(plan["train"]["epochs"])
    _write_run(out, "Run5_B_sysu_seed42_strict", counts, arm=arms["B"])
    _write_run(out, "Run5_P_sysu_seed42_strict", counts, arm=arms["P"], protocol="test")
    r_dir = _write_run(
        out, "Run5_R_sysu_seed42_strict", [(105, 18, 15, 202)] * len(counts), arm=arms["R"]
    )

    rep = s5.build_report(plan, plan_path, out, "screen")
    assert rep["complete"] is False
    p_run = rep["runs"]["P"]
    assert p_run["complete"] is False
    assert any("identity mismatch: protocol" in e for e in p_run["errors"])
    assert rep["verdicts"]["P"]["passed"] is False
    assert rep["gates"]["R"]["performance"]["passed"] is True

    # Wrong epoch budget: 2 rows instead of 200 is incomplete under plan.
    short = s5.analyze_run(
        {**arms["R"], "run": "Run5_R_sysu_seed42_strict"},
        out / "v1_tier" / "Run5_R_sysu_seed42_strict" / "SYSU-CD-256",
        plan=plan,
    )
    assert short["complete"] is True and short["epochs"] == 200

    short_dir = tmp_path / "short" / "v1_tier" / "Run5_R_sysu_seed42_strict" / "SYSU-CD-256"
    short_root = tmp_path / "short"
    _write_run(short_root, "Run5_R_sysu_seed42_strict", [(105, 18, 15, 202)] * 2, arm=arms["R"])
    short = s5.analyze_run(
        {**arms["R"], "run": "Run5_R_sysu_seed42_strict"},
        short_dir,
        plan=plan,
    )
    assert short["complete"] is False
    assert any("epochs incomplete" in e for e in short["errors"])
    assert any("identity mismatch: epochs_planned" in e for e in short["errors"])

    # Missing TP/FP/FN/TN counts must invalidate the run.
    csv_path = r_dir / "train_log.csv"
    raw_lines = csv_path.read_text(encoding="utf-8").splitlines()
    stripped = ["epoch,seconds,protocol,eval_split,best_f1"]
    for i in range(len(raw_lines) - 1):
        stripped.append(f"{i},10.0,strict,val,0.0")
    csv_path.write_text("\n".join(stripped) + "\n", encoding="utf-8")
    no_counts = s5.analyze_run(
        {**arms["R"], "run": "Run5_R_sysu_seed42_strict"}, r_dir, plan=plan
    )
    assert no_counts["complete"] is False
    assert any("missing TP/FP/FN/TN counts" in e for e in no_counts["errors"])


def _synthetic_run(f1, *, fp=0, fn=0, tp=100, tn=100, phot=None):
    run = {
        "complete": True,
        "best_f1": f1,
        "best_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
    if phot is not None:
        run["diagnostics"] = {
            "best": {
                "photometric_perturbation": {
                    "available": True,
                    "transitions": {
                        "global": {
                            "tp_to_fn_rate": phot[0],
                            "tn_to_fp_rate": phot[1],
                        }
                    },
                }
            }
        }
    return run


def test_stop_rule_mechanism_and_confirmation_gates():
    plan = _load_plan()
    # R is 0.35 pp below P and both FP and FN increase -> pause module arms.
    runs = {
        "P": _synthetic_run(0.8160, fp=1000, fn=1000),
        "R": _synthetic_run(0.8125, fp=1010, fn=1010),
    }
    stop = s5.evaluate_stop_rule(plan, runs)
    assert stop["evaluated"] is True
    assert stop["action"] == "pause_module"
    assert stop["pause_module"] is True
    assert stop["r_vs_p"]["fp_increased"] and stop["r_vs_p"]["fn_increased"]

    # One error count improves -> no pause.
    runs["R"] = _synthetic_run(0.8125, fp=990, fn=1010)
    stop2 = s5.evaluate_stop_rule(plan, runs)
    assert stop2["action"] == "continue"

    # Drop smaller than 0.30 pp -> no pause.
    runs["R"] = _synthetic_run(0.8158, fp=1010, fn=1010)
    stop3 = s5.evaluate_stop_rule(plan, runs)
    assert stop3["action"] == "continue"

    # Mechanism attribution: controls, net error reduction vs R and photometric.
    mruns = {
        "R": _synthetic_run(0.8150, fp=1000, fn=1000),
        "E5_RANDOM": _synthetic_run(0.8180, fp=950, fn=980),
        "E5": _synthetic_run(0.8200, fp=900, fn=900),
        "I5_SHUFFLE": _synthetic_run(0.8190, fp=980, fn=980, phot=(0.12, 0.06)),
        "I5_NOINTERV": _synthetic_run(0.8185, fp=990, fn=990, phot=(0.12, 0.06)),
        "I5": _synthetic_run(0.8210, fp=970, fn=970, phot=(0.10, 0.05)),
    }
    mech = s5.evaluate_mechanisms(plan, mruns, ["E5", "I5"])
    assert mech["E5"]["passed"] is True
    assert mech["E5"]["checks"]["net_error_reduction"]["passed"] is True
    assert mech["E5"]["checks"]["net_error_reduction"]["fp_delta"] == -100
    assert mech["I5"]["passed"] is True
    assert mech["I5"]["checks"]["photometric_no_worsen"]["passed"] is True

    # I5 with worse photometric robustness than a control fails.
    mruns["I5"] = _synthetic_run(0.8210, fp=970, fn=970, phot=(0.13, 0.05))
    mech_bad = s5.evaluate_mechanisms(plan, mruns, ["I5"])
    assert mech_bad["I5"]["passed"] is False
    assert any("tp_to_fn_rate" in r for r in mech_bad["I5"]["reasons"])

    # Confirmation seeds 42/43/44: mean dF1 >= +0.50pp and >=2 positive seeds.
    base_counts = (100, 20, 20, 200)
    cand_counts = (105, 18, 15, 202)
    b_m = d5.metrics_from_counts(*base_counts)
    c_m = d5.metrics_from_counts(*cand_counts)
    cruns = {}
    for seed in (42, 43, 44):
        cruns[f"B@seed{seed}"] = {
            "complete": True,
            "best_f1": b_m["f1"],
            "best_metrics": {k: b_m[k] for k in s5.SIX_METRICS},
            "best_counts": dict(zip(("tp", "fp", "fn", "tn"), base_counts)),
            "best_epoch": 0,
        }
        cruns[f"R@seed{seed}"] = {
            "complete": True,
            "best_f1": c_m["f1"],
            "best_metrics": {k: c_m[k] for k in s5.SIX_METRICS},
            "best_counts": dict(zip(("tp", "fp", "fn", "tn"), cand_counts)),
            "best_epoch": 0,
        }
    conf = s5.evaluate_confirmation(plan, cruns, "B", ["R"], [42, 43, 44])
    assert conf["candidates"]["R"]["passed"] is True
    assert conf["passed_candidates"] == ["R"]
    assert conf["candidates"]["R"]["mean_delta_f1_pp"] == pytest.approx(
        (c_m["f1"] - b_m["f1"]) * 100.0
    )


def test_build_report_controls_required_and_optional_arms(tmp_path):
    plan = _load_plan()
    for stage in ("screen", "module", "controls"):
        plan["stages"][stage]["approved"] = True
    plan_path = tmp_path / "Run5_plan.json"
    _write_json(plan_path, plan)
    out = tmp_path / "out"
    n = int(plan["train"]["epochs"])
    plan_arms = {}
    for st in plan["stages"].values():
        for item in st.get("arms", []):
            plan_arms.setdefault(item["arm"], item)

    def write(arm_name, counts, *, seed=42):
        _write_run(
            out,
            f"Run5_{arm_name}_sysu_seed{seed}_strict",
            counts * n,
            arm=plan_arms[arm_name],
            seed=seed,
        )

    # Only E5 passes its module gates: R ties B (fails performance), I5 ties B.
    write("B", [(100, 20, 20, 200)])
    write("P", [(101, 19, 19, 201)])
    write("R", [(100, 20, 20, 200)])
    write("E5", [(110, 15, 12, 205)])
    write("I5", [(100, 20, 20, 200)])
    write("E5_RANDOM", [(104, 19, 16, 201)])

    rep = s5.build_report(plan, plan_path, out, "controls")
    assert rep["complete"] is True
    assert rep["required_arms"] == ["E5_RANDOM"]
    assert set(rep["optional_arms"]) == {"R_NOPROTECT", "I5_SHUFFLE", "I5_NOINTERV"}
    assert rep["mechanism"]["E5"]["passed"] is True
    assert rep["mechanism"]["E5"]["checks"]["net_error_reduction"]["passed"] is True
    assert rep["screen_summary"]["mechanism_passed_branches"] == ["E5"]
    assert rep["screen_summary"]["passed_branches"] == ["E5"]
    # Next stage (seeds) has no arms configured yet -> not allowed to seed yet.
    assert rep["screen_summary"]["candidate_next_stage_allowed"] is False
    assert any(
        "next stage 'seeds' has no configured arms" in r
        for r in rep["screen_summary"]["blocked_reasons"]
    )

    # Remove the required control -> stage becomes incomplete and blocked.
    plan2 = copy.deepcopy(plan)
    plan2["stages"]["controls"]["arms"] = [
        a for a in plan2["stages"]["controls"]["arms"] if a["arm"] != "E5_RANDOM"
    ]
    p2 = tmp_path / "plan_missing_control.json"
    _write_json(p2, plan2)
    rep_missing = s5.build_report(plan2, p2, out, "controls")
    assert rep_missing["complete"] is False
    assert rep_missing["screen_summary"]["missing_required_controls"] == ["E5_RANDOM"]
    assert any(
        "required controls missing from stage" in r
        for r in rep_missing["screen_summary"]["blocked_reasons"]
    )


def test_build_report_seeds_confirmation_and_seed42_rejected(tmp_path):
    plan = _load_plan()
    for stage in ("screen", "module", "controls", "seeds"):
        plan["stages"][stage]["approved"] = True
    plan["stages"]["seeds"]["arms"] = [
        {"arm": "B", "seed": 43},
        {"arm": "B", "seed": 44},
        {"arm": "R", "seed": 43},
        {"arm": "R", "seed": 44},
    ]
    plan_path = tmp_path / "Run5_plan.json"
    _write_json(plan_path, plan)
    out = tmp_path / "out"
    n = int(plan["train"]["epochs"])
    screen_arms = {a["arm"]: a for a in plan["stages"]["screen"]["arms"]}
    for seed in (42, 43, 44):
        for arm_name, counts in (
            ("B", [(100, 20, 20, 200)] * n),
            ("R", [(105, 18, 15, 202)] * n),
        ):
            _write_run(
                out,
                f"Run5_{arm_name}_sysu_seed{seed}_strict",
                counts,
                arm=screen_arms[arm_name],
                seed=seed,
            )
    rep = s5.build_report(plan, plan_path, out, "seeds")
    assert rep["complete"] is True
    assert rep["stage"] == "seeds"
    assert set(rep["screen_summary"]["complete_arms"]) == {
        "B@seed43", "B@seed44", "R@seed43", "R@seed44",
    }
    conf = rep["confirmation"]
    assert conf["passed_candidates"] == ["R"]
    assert conf["candidates"]["R"]["n_seeds"] == 3
    assert conf["candidates"]["R"]["mean_delta_f1_pp"] > 0.5
    assert conf["candidates"]["R"]["positive_seeds"] == 3
    assert rep["screen_summary"]["candidate_next_stage_allowed"] is True

    # Listing the plan seed (42) in the seeds stage is rejected.
    bad = copy.deepcopy(plan)
    bad["stages"]["seeds"]["arms"].append({"arm": "R", "seed": 42})
    bad_path = tmp_path / "Run5_plan_bad_seed.json"
    _write_json(bad_path, bad)
    with pytest.raises(s5.SummaryError):
        s5.build_report(bad, bad_path, out, "seeds")


def test_queue_stage_approval_tasks_and_gpu_policy(tmp_path, monkeypatch):
    plan = _load_plan()
    plan["stages"]["screen"]["approved"] = False
    with pytest.raises(q5.QueueError):
        q5.stage_arms(plan, "screen")
    plan["stages"]["screen"]["approved"] = True
    arms = q5.stage_arms(plan, "screen")
    assert [a["arm"] for a in arms] == ["B", "P", "R"]
    tasks = q5.build_tasks(plan, "screen", 42)
    assert [t["id"] for t in tasks] == [
        "train:B", "diagnose:B", "train:P", "diagnose:P",
        "train:R", "diagnose:R", "summarize",
    ]
    train_tasks = [t for t in tasks if t["kind"] == "train"]
    assert [t["master_port"] for t in train_tasks] == [29701, 29702, 29703]
    assert len({t["master_port"] for t in train_tasks}) == len(train_tasks)
    # Per-arm seed override when run name is absent.
    plan2 = copy.deepcopy(plan)
    plan2["stages"]["screen"]["arms"][0]["run"] = ""
    plan2["stages"]["screen"]["arms"][0]["seed"] = 43
    tasks2 = q5.build_tasks(plan2, "screen", 42)
    assert tasks2[0]["run"] == "Run5_B_sysu_seed43_strict"
    assert tasks2[0]["cmd"][-1] == "43"

    monkeypatch.setenv("GPU", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    q5.gpu_policy_check()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(q5.QueueError):
        q5.gpu_policy_check()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("GPU", "0")
    with pytest.raises(q5.QueueError):
        q5.gpu_policy_check()


def test_queue_dry_run_writes_no_state(tmp_path, monkeypatch, capsys):
    plan = _load_plan()
    plan_path = tmp_path / "plan.json"
    _write_json(plan_path, plan)
    monkeypatch.setenv("GPU", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    out = tmp_path / "out"
    rc = q5.main([
        "run", "--plan", str(plan_path), "--output-root", str(out),
        "--stage", "module", "--dry-run",
    ])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "train:E5" in printed and "train:I5" in printed and "dry-run" in printed
    assert not (out / "v1_tier" / "Run5_queue_state.json").exists()
    # A non-dry-run on an unapproved stage must be refused.
    with pytest.raises(q5.QueueError):
        q5.main([
            "run", "--plan", str(plan_path), "--output-root", str(out),
            "--stage", "module",
        ])


def test_queue_requires_prior_stage_approval(tmp_path, monkeypatch):
    plan = _load_plan()
    plan["stages"]["screen"]["approved"] = False
    plan["stages"]["module"]["approved"] = True  # screen stays unapproved
    plan_path = tmp_path / "plan.json"
    _write_json(plan_path, plan)
    monkeypatch.setenv("GPU", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(q5.QueueError, match="requires approved stage 'screen'"):
        q5.main([
            "run", "--plan", str(plan_path), "--output-root", str(tmp_path / "out"),
            "--stage", "module",
        ])


def test_queue_parallel_runs_ready_tasks_with_distinct_ports(tmp_path, monkeypatch):
    plan = _load_plan()
    plan_path = tmp_path / "plan.json"
    _write_json(plan_path, plan)
    monkeypatch.setenv("GPU", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(q5.time, "sleep", lambda _s: None)

    class _FakeProc:
        def __init__(self, cmd, env, poll_calls):
            self.cmd = cmd
            self.env = env
            self.polls = 0
            self.max_concurrent_polls = poll_calls

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

    popen_calls = []
    active = []
    max_active = {"n": 0}

    def fake_popen(cmd, **kwargs):
        active.append(cmd[-1])
        max_active["n"] = max(max_active["n"], len(active))
        popen_calls.append((list(cmd), dict(kwargs.get("env") or {})))
        return _FakeProc(cmd, kwargs.get("env") or {}, active)

    monkeypatch.setattr(q5.subprocess, "Popen", fake_popen)
    out = tmp_path / "out"
    rc = q5.main([
        "run", "--plan", str(plan_path), "--output-root", str(out),
        "--stage", "screen", "--max-parallel", "3", "--no-memory-wait",
    ])
    assert rc == 0
    # All three screen trains are launched in the same pass (parallel), and
    # each receives its own torchrun master port; then all diagnoses run.
    train_ports = [env.get("MASTER_PORT") for cmd, env in popen_calls if "train_one.sh" in " ".join(cmd)]
    assert sorted(train_ports) == ["29701", "29702", "29703"]
    diag_ports = [env.get("MASTER_PORT") for cmd, env in popen_calls if "diagnose_one.sh" in " ".join(cmd)]
    assert len(diag_ports) == 3 and all(p is None for p in diag_ports)
    assert all("train_one.sh" in " ".join(cmd) for cmd, _ in popen_calls[:3])
    assert max_active["n"] >= 3
    state = q5.load_state(out / "v1_tier" / "Run5_queue_state.json")
    assert all(t["status"] == "done" and t["rc"] == 0 for t in state["tasks"])


def test_smoke_plan_and_mode_validation():
    plan = sr.load_plan(ROOT, str(PLAN_PATH))
    arms = sr.collect_arms(plan)
    names = [a["arm"] for a in arms]
    assert names == ["B", "P", "R", "E5", "I5", "R_NOPROTECT", "E5_RANDOM",
                     "I5_SHUFFLE", "I5_NOINTERV", "I5_E5"]
    sr.validate_arm_modes(arms)

    bad_router = [{"arm": "X", "router_mode": "v3", "ictpd_mode": "off", "ecsr_mode": "off"}]
    with pytest.raises(sr.SmokeError):
        sr.validate_arm_modes(bad_router)
    bad_e = [{"arm": "X", "router_mode": "off", "ictpd_mode": "off", "ecsr_mode": "v5_evidence"}]
    with pytest.raises(sr.SmokeError):
        sr.validate_arm_modes(bad_e)
    bad_i = [{"arm": "X", "router_mode": "off", "ictpd_mode": "v5_full", "ecsr_mode": "off"}]
    with pytest.raises(sr.SmokeError):
        sr.validate_arm_modes(bad_i)


def test_smoke_run5_cli_cpu_skip_train():
    proc = subprocess.run(
        [
            sys.executable, str(TOOLS / "smoke_run5.py"),
            "--project-root", str(ROOT),
            "--plan", "docs/experiments/v1_tier/Run5_plan.json",
            "--device", "cpu", "--skip-train",
        ],
        capture_output=True, text=True, cwd=str(ROOT), check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:] + proc.stdout[-2000:]
    assert '"passed": true' in proc.stdout
    assert "PASSED (10 arm configs" in proc.stdout
