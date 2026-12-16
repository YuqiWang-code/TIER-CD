"""Tests for tools/summarize_v4_val.py (Run4 screen summary + gates + report)."""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "summarize_v4_val.py"

_spec = importlib.util.spec_from_file_location("summarize_v4_val", TOOL_PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


BANK_SHA = "fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c"
STATS_SHA = "e30ba7af3857251f9a51f640e592bc2d7ebac723991a9e1ef887952290f5534a"
EPOCHS = 25


# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------


def screen_arm_specs():
    return [
        {"arm": "B", "run": "Run4_B_sysu_seed42_strict", "router_mode": "off",
         "ictpd_mode": "off", "ecsr_mode": "off", "gates": []},
        {"arm": "A", "run": "Run4_A_sysu_seed42_strict", "router_mode": "v3",
         "ictpd_mode": "off", "ecsr_mode": "off", "gates": []},
        {"arm": "I4", "run": "Run4_I4_sysu_seed42_strict", "router_mode": "v3",
         "ictpd_mode": "v4_full", "ecsr_mode": "off", "gates": ["ictpd"]},
        {"arm": "E4_POINT", "run": "Run4_E4_POINT_sysu_seed42_strict",
         "router_mode": "off", "ictpd_mode": "off", "ecsr_mode": "v4_point",
         "gates": ["ecsr_point"]},
        {"arm": "E4", "run": "Run4_E4_sysu_seed42_strict", "router_mode": "off",
         "ictpd_mode": "off", "ecsr_mode": "v4_full", "gates": ["ecsr"]},
    ]


def make_plan(approved=True, arms=None, stage="screen", epochs=EPOCHS):
    return {
        "schema": "run4-plan-1",
        "version": "v1_tier",
        "dataset": "SYSU",
        "dataset_dir": "SYSU-CD-256",
        "seed": 42,
        "impl_version": "run4-router-1",
        "epochs": epochs,
        "batch_size": 16,
        "gpu": 1,
        "eval_split": "val",
        "train_protocol": "strict",
        "assets": {
            "ictpd_bank": {"path": "/assets/ictpd_bank.pth", "sha256": BANK_SHA},
            "ictpd_v4_center_stats": {"path": "/assets/stats.json", "sha256": STATS_SHA},
        },
        "schedule": {
            "ictpd_teacher_start": 5,
            "ictpd_student_start": 6,
            "ecsr_student_start": 5,
            "ramp_epochs": 5,
            "decay_start": 30,
            "end": 60,
            "ictpd_weight": 0.1,
            "ecsr_weight": 0.05,
        },
        "gate_spec": {
            "performance": {
                "f1_baseline_pp": 0.5,
                "iou_direction": "positive",
                "tail20_margin_pp": -0.3,
                "vs_control_pp": 0.2,
            },
            "ictpd": {
                "coverage_pos_min": 0.3,
                "coverage_neg_min": 0.3,
                "g_positive_fraction_max": 0.9,
                "g_gap_min": 0.0,
                "counterfactual_both_negative": True,
            },
            "ecsr": {
                "pair_auroc_min": 0.6,
                "pair_selected_frac_min": 0.05,
                "pair_selected_frac_max": 0.9,
                "pair_min_n_each_direction": 50,
                "pair_sep_u_le0_min": 0.0,
            },
            "delivery_six_metrics_all_positive": True,
        },
        "stop_rule": "Pre-registered screen gates only.",
        "stages": {
            stage: {
                "approved": bool(approved),
                "arms": copy.deepcopy(arms if arms is not None else screen_arm_specs()),
            }
        },
    }


def arm_by_name(plan, name):
    for arm in plan["stages"]["screen"]["arms"]:
        if arm["arm"] == name:
            return arm
    raise KeyError(name)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_plan(tmp_path, plan, name="plan.json"):
    path = Path(tmp_path) / name
    write_json(path, plan)
    return path


def make_config(plan, arm):
    mode_router = arm.get("router_mode", "off")
    mode_ictpd = arm.get("ictpd_mode", "off")
    mode_ecsr = arm.get("ecsr_mode", "off")
    v4 = str(mode_ictpd).startswith("v4_")
    bank = (
        {"path": "/assets/ictpd_bank.pth", "sha256": BANK_SHA}
        if mode_ictpd in ("v4_full", "v4_no_interv")
        else None
    )
    stats = (
        {"path": "/assets/stats.json", "sha256": STATS_SHA}
        if mode_ictpd in ("v4_full", "v4_no_interv")
        else None
    )
    return {
        "dataset": plan["dataset"],
        "version": plan["version"],
        "run": arm["run"],
        "seed": plan["seed"],
        "epochs": plan["epochs"],
        "impl_version": plan["impl_version"],
        "router_mode": mode_router,
        "ictpd_mode": mode_ictpd,
        "ecsr_mode": mode_ecsr,
        "innovation_policy": "pulse",
        "innovation_start": 5,
        "innovation_ramp": 5,
        "innovation_decay_start": 30,
        "innovation_end": 60,
        "ictpd_weight": 0.1,
        "ecsr_weight": 0.05,
        "ecsr_student_start": 5,
        "ictpd_student_start": 6 if v4 else None,
        "ictpd_bank": bank,
        "ictpd_v4_center_stats": stats,
        "innovation": {
            "router_mode": mode_router,
            "ictpd_mode": mode_ictpd,
            "ecsr_mode": mode_ecsr,
            "policy": "pulse",
            "start": 5,
            "ramp": 5,
            "decay_start": 30,
            "end": 60,
            "ictpd_weight": 0.1,
            "ecsr_weight": 0.05,
            "ecsr_student_start": 5,
            "ictpd_student_start": 6 if v4 else None,
        },
    }


def make_f1_series(best, last, tail20, best_epoch=4, n=EPOCHS):
    m = min(20, n)
    if m > 1:
        tail_const = (m * tail20 - last) / (m - 1)
    else:
        tail_const = tail20
    fill = max(0.0, min(best, last, tail_const) - 0.05)
    arr = [fill] * n
    arr[best_epoch] = best
    for idx in range(n - m, n):
        arr[idx] = tail_const
    arr[-1] = last
    return arr


def default_ictpd_stage():
    return {
        "gt_stable_n": 100,
        "gt_changed_n": 100,
        "pos_group_n": 100,
        "neg_group_n": 100,
        "g_mean": 0.2,
        "g_abs_mean": 0.2,
        "g_positive_fraction": 0.2,
        "g_mean_stable": 0.1,
        "g_mean_changed": 0.3,
        "g_gap": 0.2,
        "coverage_pos": 0.8,
        "coverage_neg": 0.7,
        "stable_fp_n": 1,
        "stable_fp_coverage_neg": 0.1,
    }


def default_ecsr_scalars():
    return {
        "add_n": 100,
        "remove_n": 100,
        "pair_add_n": 60,
        "pair_remove_n": 70,
        "pair_selected_frac": 0.3,
        "pair_auroc": 0.8,
        "pair_sep_mean_u_le0": 0.1,
        "pair_sep_mean_u_gt0": 0.2,
        "u_mean": 0.15,
    }


def make_diag(plan, arm, kind, sha, ckpt_path):
    return {
        "schema": "run4-diagnostics-1",
        "run": arm["run"],
        "dataset": plan["dataset"],
        "split": "val",
        "checkpoint": {
            "path": ckpt_path,
            "sha256": sha,
            "epoch": plan["epochs"] - 1 if kind == "last" else 4,
            "kind": kind,
        },
        "config": {
            "impl_version": plan["impl_version"],
            "router_mode": arm.get("router_mode", "off"),
            "ictpd_mode": arm.get("ictpd_mode", "off"),
            "ecsr_mode": arm.get("ecsr_mode", "off"),
        },
        "subset": {
            "size": 256,
            "seed": plan["seed"],
            "fingerprint": "deadbeef",
            "num_images": 256,
        },
        "backbone": {
            "tp": 100,
            "fp": 10,
            "fn": 10,
            "tn": 100,
            "precision": 0.75,
            "recall": 0.70,
            "f1": 0.80,
            "iou": 0.60,
        },
        "counterfactual": {"available": True, "delta_fp": -2, "delta_fn": -1},
        "ictpd": {
            "available": True,
            "mode": arm.get("ictpd_mode", "off"),
            "scalars": {
                "stage2": default_ictpd_stage(),
                "stage3": default_ictpd_stage(),
            },
        },
        "ecsr": {
            "available": True,
            "mode": arm.get("ecsr_mode", "off"),
            "scalars": default_ecsr_scalars(),
        },
    }


def write_run(
    output_root,
    plan,
    arm,
    *,
    best=0.800,
    last=0.760,
    tail20=0.700,
    best_epoch=4,
    recall=0.700,
    precision=0.750,
    oa=0.800,
    iou=0.600,
    kappa=0.700,
    f1_series=None,
):
    run = arm["run"]
    run_dir = mod.run_dir_for(output_root, plan, run)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pth"
    last_path = ckpt_dir / "last.pth"
    best_path.write_bytes(f"best-weights-{run}".encode())
    last_path.write_bytes(f"last-weights-{run}".encode())
    best_sha = sha256_file(best_path)
    last_sha = sha256_file(last_path)

    if f1_series is None:
        f1_series = make_f1_series(best, last, tail20, best_epoch, plan["epochs"])

    csv_path = run_dir / "train_log.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["epoch", "f1", "iou", "recall", "precision", "oa", "kappa",
             "eval_split", "protocol"]
        )
        for idx, f1 in enumerate(f1_series):
            writer.writerow(
                [idx, repr(float(f1)), repr(float(iou)), repr(float(recall)),
                 repr(float(precision)), repr(float(oa)), repr(float(kappa)),
                 "val", "strict"]
            )

    best_value = max(f1_series)
    best_ep_actual = f1_series.index(best_value)
    summary = {
        "dataset": plan["dataset_dir"],
        "run": run,
        "protocol": "strict",
        "eval_split": "val",
        "best_f1": best_value,
        "best_epoch": best_ep_actual,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": best_sha,
        "last_checkpoint": str(last_path),
        "last_checkpoint_sha256": last_sha,
        "seed": plan["seed"],
        "epochs_planned": plan["epochs"],
        "epochs": plan["epochs"],
        "impl_version": plan["impl_version"],
        "router_mode": arm.get("router_mode", "off"),
        "innovation": {
            "router_mode": arm.get("router_mode", "off"),
            "ictpd_mode": arm.get("ictpd_mode", "off"),
            "ecsr_mode": arm.get("ecsr_mode", "off"),
            "policy": "pulse",
            "start": 5,
            "ramp": 5,
            "decay_start": 30,
            "end": 60,
            "ecsr_student_start": 5,
            "ictpd_student_start": 6 if str(arm.get("ictpd_mode", "")).startswith("v4_") else None,
            "ictpd_weight": 0.1,
            "ecsr_weight": 0.05,
        },
        "finished": "2026-12-16 10:00:00",
    }
    summary_path = run_dir / "summary.json"
    write_json(summary_path, summary)
    config_path = run_dir / "config.json"
    write_json(config_path, make_config(plan, arm))
    diag_best_path = run_dir / "diagnostics_val_best.json"
    diag_last_path = run_dir / "diagnostics_val_last.json"
    write_json(diag_best_path, make_diag(plan, arm, "best", best_sha, str(best_path)))
    write_json(diag_last_path, make_diag(plan, arm, "last", last_sha, str(last_path)))
    return {
        "run_dir": run_dir,
        "csv": csv_path,
        "summary": summary_path,
        "config": config_path,
        "best": best_path,
        "last": last_path,
        "diag_best": diag_best_path,
        "diag_last": diag_last_path,
        "best_sha": best_sha,
        "last_sha": last_sha,
    }


def read_log(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def write_log(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def invoke_main(capsys, argv):
    rc = mod.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def check_run_cli(capsys, plan_path, output_root, run, stage="screen"):
    rc, out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(output_root),
         "--stage", stage, "--check-run", run],
    )
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1, (out, err)
    payload = json.loads(lines[0])
    return rc, payload, lines[0], err


def prepared(tmp_path, plan, arm_name="I4", label="out", **run_kwargs):
    out_root = Path(tmp_path) / label
    arm = arm_by_name(plan, arm_name)
    rec = write_run(out_root, plan, arm, **run_kwargs)
    return out_root, arm, rec


def make_eval(
    best=0.800,
    iou=0.600,
    tail=0.700,
    last=0.760,
    recall=0.700,
    precision=0.750,
    oa=0.800,
    kappa=0.700,
    status="complete",
    run="Run",
    arm="X",
):
    return {
        "status": status,
        "run": run,
        "arm": arm,
        "metrics": {
            "best_val_f1": best,
            "f1": best,
            "best_val_epoch": 4,
            "iou": iou,
            "tail20_f1": tail,
            "last_val_f1": last,
            "drop": best - last,
            "recall": recall,
            "precision": precision,
            "oa": oa,
            "kappa": kappa,
        },
    }


def ictpd_diag(stage2=None, stage3=None, cf=None, available=True, flat=None, include=True):
    diag = {
        "counterfactual": (
            cf if cf is not None
            else {"available": True, "delta_fp": -2, "delta_fn": -1}
        )
    }
    if not include:
        return diag
    if flat is not None:
        scalars = flat
    else:
        scalars = {
            "stage2": stage2 if stage2 is not None else default_ictpd_stage(),
            "stage3": stage3 if stage3 is not None else default_ictpd_stage(),
        }
    diag["ictpd"] = {"available": available, "mode": "v4_full", "scalars": scalars}
    return diag


def ecsr_diag(scalars=None, available=True, include=True):
    diag = {}
    if include:
        diag["ecsr"] = {
            "available": available,
            "mode": "v4_full",
            "scalars": scalars if scalars is not None else default_ecsr_scalars(),
        }
    return diag


def arm_with_diags(diag_best, diag_last=None, status="complete"):
    return {
        "status": status,
        "diag_best": diag_best,
        "diag_last": diag_best if diag_last is None else diag_last,
    }


# ---------------------------------------------------------------------------
# check-run tests
# ---------------------------------------------------------------------------


def test_check_run_ok(tmp_path, capsys):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan)
    out, arm, _rec = prepared(tmp_path, plan, "I4")
    rc, payload, raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
    assert rc == 0
    assert payload == {
        "ok": True,
        "run": arm["run"],
        "arm": "I4",
        "failures": [],
    }
    assert raw == mod.compact_line(payload)
    assert " " not in raw

    # Passing the tier root (already ending in plan.version) also works.
    rc2, payload2, _raw2, _ = check_run_cli(
        capsys, plan_path, out / plan["version"], arm["run"]
    )
    assert rc2 == 0
    assert payload2["ok"] is True

    # A valid arm with ictpd_mode=off needs no assets; ECSR full too.
    out_e4, arm_e4, _ = prepared(tmp_path, plan, "E4", label="out_e4")
    rc3, payload3, _, _ = check_run_cli(capsys, plan_path, out_e4, arm_e4["run"])
    assert rc3 == 0 and payload3["ok"] is True


def test_check_run_missing_artifacts(tmp_path, capsys):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan)
    targets = [
        "summary.json",
        "config.json",
        "train_log.csv",
        "diagnostics_val_best.json",
        "diagnostics_val_last.json",
        "ckpt/best.pth",
        "ckpt/last.pth",
        "run_dir",
    ]
    for idx, rel in enumerate(targets):
        out, arm, rec = prepared(tmp_path, plan, "I4", label=f"loss_{idx}")
        if rel == "run_dir":
            shutil.rmtree(rec["run_dir"])
        else:
            (rec["run_dir"] / rel).unlink()
        rc, payload, _raw, _err = check_run_cli(
            capsys, plan_path, out, arm["run"]
        )
        assert rc == 2, rel
        assert payload["ok"] is False, rel
        assert payload["run"] == arm["run"], rel
        assert payload["failures"], rel
        if rel == "run_dir":
            assert any("missing run directory" in f for f in payload["failures"])
        else:
            name = rel.split("/")[-1]
            assert any("missing" in f.lower() for f in payload["failures"]), (rel, payload)
            assert any(name in f or "checkpoint" in f for f in payload["failures"]), (rel, payload)


@pytest.mark.parametrize(
    "label,expected",
    [
        ("finished_false", "finished"),
        ("finished_absent", "finished"),
        ("eval_split", "eval_split"),
        ("protocol", "protocol"),
        ("seed", "seed"),
        ("dataset", "dataset"),
        ("epochs", "epochs"),
        ("epochs_planned", "epochs"),
        ("impl_version", "impl_version"),
        ("innovation_ictpd_mode", "ictpd_mode"),
        ("top_router_mode", "router_mode"),
    ],
)
def test_check_run_summary_mismatches(tmp_path, capsys, label, expected):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan, f"plan_{label}.json")
    out, arm, rec = prepared(tmp_path, plan, "I4", label=f"out_{label}")
    summary = read_json(rec["summary"])
    if label == "finished_false":
        summary["finished"] = False
    elif label == "finished_absent":
        summary.pop("finished")
    elif label == "eval_split":
        summary["eval_split"] = "test"
    elif label == "protocol":
        summary["protocol"] = "loose"
    elif label == "seed":
        summary["seed"] = 7
    elif label == "dataset":
        summary["dataset"] = "OTHER"
    elif label == "epochs":
        summary["epochs"] = 24
    elif label == "epochs_planned":
        summary["epochs_planned"] = 24
    elif label == "impl_version":
        summary["impl_version"] = "run3-router-1"
    elif label == "innovation_ictpd_mode":
        summary["innovation"]["ictpd_mode"] = "off"
    elif label == "top_router_mode":
        summary["router_mode"] = "off"
    else:  # pragma: no cover
        raise AssertionError(label)
    write_json(rec["summary"], summary)
    rc, payload, _raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
    assert rc == 2, label
    assert payload["ok"] is False, label
    assert payload["failures"], label
    assert any(expected in f for f in payload["failures"]), (label, payload["failures"])


@pytest.mark.parametrize(
    "label,needle",
    [
        ("policy", "innovation_policy"),
        ("start", "innovation_start"),
        ("ramp", "innovation_ramp"),
        ("decay_start", "innovation_decay_start"),
        ("end", "innovation_end"),
        ("ictpd_weight", "ictpd_weight"),
        ("ecsr_weight", "ecsr_weight"),
        ("ecsr_student_start", "ecsr_student_start"),
        ("ictpd_student_start_5", "ictpd_student_start"),
        ("router_mode", "router_mode"),
        ("ictpd_mode", "ictpd_mode"),
        ("ictpd_bank_sha", "ictpd_bank"),
        ("ictpd_bank_null", "ictpd_bank"),
        ("ictpd_stats_null", "ictpd_v4_center_stats"),
        ("ictpd_stats_sha", "ictpd_v4_center_stats"),
        ("impl_version", "impl_version"),
    ],
)
def test_check_run_config_mismatches(tmp_path, capsys, label, needle):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan, f"plan_{label}.json")
    out, arm, rec = prepared(tmp_path, plan, "I4", label=f"out_{label}")
    config = read_json(rec["config"])
    if label == "policy":
        config["innovation_policy"] = "linear"
    elif label == "start":
        config["innovation_start"] = 6
    elif label == "ramp":
        config["innovation_ramp"] = 4
    elif label == "decay_start":
        config["innovation_decay_start"] = 31
    elif label == "end":
        config["innovation_end"] = 61
    elif label == "ictpd_weight":
        config["ictpd_weight"] = 0.2
    elif label == "ecsr_weight":
        config["ecsr_weight"] = 0.1
    elif label == "ecsr_student_start":
        config["ecsr_student_start"] = 6
    elif label == "ictpd_student_start_5":
        config["ictpd_student_start"] = 5
    elif label == "router_mode":
        config["router_mode"] = "off"
    elif label == "ictpd_mode":
        config["ictpd_mode"] = "off"
    elif label == "ictpd_bank_sha":
        config["ictpd_bank"]["sha256"] = "0" * 64
    elif label == "ictpd_bank_null":
        config["ictpd_bank"] = None
    elif label == "ictpd_stats_null":
        config["ictpd_v4_center_stats"] = None
    elif label == "ictpd_stats_sha":
        config["ictpd_v4_center_stats"]["sha256"] = "0" * 64
    elif label == "impl_version":
        config["impl_version"] = "run3-router-1"
    else:  # pragma: no cover
        raise AssertionError(label)
    write_json(rec["config"], config)
    rc, payload, _raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
    assert rc == 2, label
    assert payload["ok"] is False, label
    assert any("config" in f for f in payload["failures"]), (label, payload["failures"])
    assert any(needle in f for f in payload["failures"]), (label, payload["failures"])

    # v4_sign asset handling and non-v4 student-start absent/5 rules.
    sign_arm = {
        "arm": "I4_SIGN",
        "run": "Run4_I4_SIGN_sysu_seed42_strict",
        "router_mode": "v3",
        "ictpd_mode": "v4_sign",
        "ecsr_mode": "off",
        "gates": ["ictpd"],
    }
    sign_cfg = make_config(plan, sign_arm)
    assert sign_cfg["ictpd_bank"] is None
    assert mod.validate_config(sign_cfg, plan, sign_arm) == []
    bad_sign = copy.deepcopy(sign_cfg)
    bad_sign["ictpd_bank"] = {"sha256": "deadbeef"}
    errs = mod.validate_config(bad_sign, plan, sign_arm)
    assert any("ictpd_bank" in e for e in errs)
    bad_sign2 = copy.deepcopy(sign_cfg)
    bad_sign2["ictpd_v4_center_stats"] = {"sha256": "deadbeef"}
    assert any(
        "ictpd_v4_center_stats" in e
        for e in mod.validate_config(bad_sign2, plan, sign_arm)
    )

    non_v4_arm = dict(sign_arm, arm="B", run="Run4_B_x", router_mode="off",
                      ictpd_mode="off", ecsr_mode="off", gates=[])
    non_v4_cfg = make_config(plan, non_v4_arm)
    assert mod.validate_config(non_v4_cfg, plan, non_v4_arm) == []
    del non_v4_cfg["ictpd_student_start"]
    del non_v4_cfg["innovation"]["ictpd_student_start"]
    assert not any(
        "ictpd_student_start" in e
        for e in mod.validate_config(non_v4_cfg, plan, non_v4_arm)
    )
    non_v4_cfg["ictpd_student_start"] = 6
    non_v4_cfg["innovation"]["ictpd_student_start"] = 6
    assert any(
        "ictpd_student_start" in e
        for e in mod.validate_config(non_v4_cfg, plan, non_v4_arm)
    )


def test_check_run_checkpoint_mismatches(tmp_path, capsys):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan)
    cases = [
        "best_bytes",
        "last_bytes",
        "best_missing",
        "last_missing",
        "summary_best_sha",
        "summary_last_sha",
    ]
    for label in cases:
        out, arm, rec = prepared(tmp_path, plan, "I4", label=f"out_{label}")
        summary = read_json(rec["summary"])
        if label == "best_bytes":
            rec["best"].write_bytes(b"corrupted-best")
        elif label == "last_bytes":
            rec["last"].write_bytes(b"corrupted-last")
        elif label == "best_missing":
            rec["best"].unlink()
        elif label == "last_missing":
            rec["last"].unlink()
        elif label == "summary_best_sha":
            summary["best_checkpoint_sha256"] = "0" * 64
            write_json(rec["summary"], summary)
        elif label == "summary_last_sha":
            summary["last_checkpoint_sha256"] = "0" * 64
            write_json(rec["summary"], summary)
        rc, payload, _raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
        assert rc == 2, label
        assert payload["ok"] is False, label
        assert payload["failures"], label
        if "best" in label:
            assert any("best" in f.lower() for f in payload["failures"]), (label, payload)
        else:
            assert any("last" in f.lower() for f in payload["failures"]), (label, payload)

    # Removing summary last_* keys still succeeds by deriving last.pth.
    out, arm, rec = prepared(tmp_path, plan, "I4", label="out_derive_last")
    summary = read_json(rec["summary"])
    summary.pop("last_checkpoint")
    summary.pop("last_checkpoint_sha256")
    write_json(rec["summary"], summary)
    rc, payload, _raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
    assert rc == 0, payload
    assert payload["ok"] is True


@pytest.mark.parametrize(
    "label,kind",
    [
        ("schema_best", "best"),
        ("run_best", "best"),
        ("split_best", "best"),
        ("ckpt_sha_best", "best"),
        ("ckpt_sha_last", "last"),
        ("ckpt_missing_sha_best", "best"),
        ("invalid_json_last", "last"),
        ("diag_best_missing", "best"),
        ("diag_last_missing", "last"),
    ],
)
def test_check_run_diag_mismatches(tmp_path, capsys, label, kind):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan, f"plan_{label}.json")
    out, arm, rec = prepared(tmp_path, plan, "I4", label=f"out_{label}")
    path = rec["diag_best"] if kind == "best" else rec["diag_last"]
    if label == "diag_best_missing" or label == "diag_last_missing":
        path.unlink()
    elif label == "invalid_json_last":
        path.write_text("{not-json", encoding="utf-8")
    else:
        diag = read_json(path)
        if label == "schema_best":
            diag["schema"] = "run4-diagnostics-0"
        elif label == "run_best":
            diag["run"] = "SomeOtherRun"
        elif label == "split_best":
            diag["split"] = "test"
        elif label == "ckpt_sha_best" or label == "ckpt_sha_last":
            diag["checkpoint"]["sha256"] = "0" * 64
        elif label == "ckpt_missing_sha_best":
            diag["checkpoint"].pop("sha256")
        write_json(path, diag)
    rc, payload, _raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
    assert rc == 2, label
    assert payload["ok"] is False, label
    assert payload["failures"], label
    name = "diagnostics_val_best.json" if kind == "best" else "diagnostics_val_last.json"
    assert any(name in f for f in payload["failures"]), (label, payload["failures"])


@pytest.mark.parametrize(
    "label,needle",
    [
        ("row_count", "row count"),
        ("missing_iou_col", "missing column 'iou'"),
        ("epoch_bad", "epoch"),
        ("f1_text", "invalid f1"),
        ("f1_nan", "invalid f1"),
        ("eval_split", "eval_split"),
        ("protocol", "protocol"),
        ("csv_missing", "missing train_log.csv"),
    ],
)
def test_check_run_train_log_validation(tmp_path, capsys, label, needle):
    plan = make_plan()
    plan_path = write_plan(tmp_path, plan, f"plan_{label}.json")
    out, arm, rec = prepared(tmp_path, plan, "I4", label=f"out_{label}")
    if label == "csv_missing":
        rec["csv"].unlink()
    else:
        rows = read_log(rec["csv"])
        header = rows[0]
        data = rows[1:]
        if label == "row_count":
            data = data[:-1]
        elif label == "missing_iou_col":
            iou_idx = header.index("iou")
            header = [c for i, c in enumerate(header) if i != iou_idx]
            data = [[v for i, v in enumerate(r) if i != iou_idx] for r in data]
        elif label == "epoch_bad":
            data[1][header.index("epoch")] = "0"
        elif label == "f1_text":
            data[2][header.index("f1")] = "abc"
        elif label == "f1_nan":
            data[2][header.index("f1")] = "nan"
        elif label == "eval_split":
            data[1][header.index("eval_split")] = "test"
        elif label == "protocol":
            data[1][header.index("protocol")] = "loose"
        write_log(rec["csv"], [header] + data)
    rc, payload, _raw, _err = check_run_cli(capsys, plan_path, out, arm["run"])
    assert rc == 2, label
    assert payload["ok"] is False, label
    assert payload["failures"], label
    assert any(needle.lower() in f.lower() for f in payload["failures"]), (
        label, payload["failures"]
    )


# ---------------------------------------------------------------------------
# metrics + gate tests
# ---------------------------------------------------------------------------


def test_metrics_math_and_summary_fallback(tmp_path):
    plan = make_plan()
    arm = arm_by_name(plan, "I4")
    series = [0.50] * EPOCHS
    series[6] = 0.90
    for idx in range(7, EPOCHS - 1):
        series[idx] = 0.80
    series[-1] = 0.70
    rec = write_run(
        tmp_path / "out", plan, arm,
        f1_series=series, recall=0.71, precision=0.76, oa=0.81, iou=0.61, kappa=0.74,
    )
    ev = mod.evaluate_run(plan, arm, rec["run_dir"])
    assert ev["status"] == "complete", ev["reasons"]
    m = ev["metrics"]
    expected_tail = sum(series[-20:]) / 20.0
    assert m["best_val_f1"] == pytest.approx(0.90)
    assert m["best_val_epoch"] == 6
    assert m["recall"] == pytest.approx(0.71)
    assert m["precision"] == pytest.approx(0.76)
    assert m["oa"] == pytest.approx(0.81)
    assert m["iou"] == pytest.approx(0.61)
    assert m["kappa"] == pytest.approx(0.74)
    assert m["tail20_f1"] == pytest.approx(expected_tail, abs=1e-12)
    assert m["last_val_f1"] == pytest.approx(0.70)
    assert m["drop"] == pytest.approx(0.20)
    assert m["best_checkpoint_sha256"] == sha256_file(rec["best"])
    assert m["last_checkpoint_sha256"] == sha256_file(rec["last"])

    # If train_log.csv disappears, metrics fall back to summary fields.
    out2 = tmp_path / "out_fallback"
    rec2 = write_run(out2, plan, arm)
    rec2["csv"].unlink()
    summary = read_json(rec2["summary"])
    summary.update({
        "best_f1": 0.88,
        "best_epoch": 3,
        "best_precision": 0.77,
        "best_recall": 0.72,
        "best_oa": 0.83,
        "best_iou": 0.66,
        "best_kappa": 0.70,
        "tail20_f1": 0.80,
        "last_f1": 0.76,
        "drop": 0.12,
    })
    write_json(rec2["summary"], summary)
    ev2 = mod.evaluate_run(plan, arm, rec2["run_dir"])
    assert ev2["status"] == "missing"
    assert any("train_log.csv" in r for r in ev2["reasons"])
    m2 = ev2["metrics"]
    assert m2["best_val_f1"] == pytest.approx(0.88)
    assert m2["best_val_epoch"] == 3
    assert m2["precision"] == pytest.approx(0.77)
    assert m2["recall"] == pytest.approx(0.72)
    assert m2["oa"] == pytest.approx(0.83)
    assert m2["iou"] == pytest.approx(0.66)
    assert m2["kappa"] == pytest.approx(0.70)
    assert m2["tail20_f1"] == pytest.approx(0.80)
    assert m2["last_val_f1"] == pytest.approx(0.76)
    assert m2["drop"] == pytest.approx(0.12)


def test_gate_performance_boundaries():
    plan = make_plan()
    spec = mod.gate_spec(plan)
    base = make_eval(0.8000, 0.6000, 0.7000)

    # Exactly at every threshold: +0.5pp F1, +0.0001 IoU, -0.3pp tail20.
    at = make_eval(0.8050, 0.6001, 0.6970)
    res = mod.eval_performance_gate(at, base, spec)
    assert res["passed"] is True, res["detail"]["reasons"]
    checks = res["detail"]["checks"]
    assert checks["best_val_f1_delta_pp"]["value"] == pytest.approx(0.5)
    assert checks["tail20_delta_pp"]["value"] == pytest.approx(-0.3)

    below_f1 = make_eval(0.8049, 0.6001, 0.6970)
    assert mod.eval_performance_gate(below_f1, base, spec)["passed"] is False
    zero_iou = make_eval(0.8050, 0.6000, 0.6970)
    assert mod.eval_performance_gate(zero_iou, base, spec)["passed"] is False
    below_tail = make_eval(0.8050, 0.6001, 0.6969)
    assert mod.eval_performance_gate(below_tail, base, spec)["passed"] is False

    missing_base = make_eval(0.8000, 0.6000, 0.7000, status="missing")
    assert mod.eval_performance_gate(at, missing_base, spec)["passed"] is False
    assert any("baseline B incomplete" in r
               for r in mod.eval_performance_gate(at, missing_base, spec)["detail"]["reasons"])


def test_gate_vs_control_and_delivery_boundaries():
    plan = make_plan()
    spec = mod.gate_spec(plan)
    names = {a["arm"] for a in screen_arm_specs()}
    assert mod.vs_control_targets("I4", arm_by_name(plan, "I4"), names) == ["A"]
    assert mod.vs_control_targets("E4", arm_by_name(plan, "E4"), names) == ["E4_POINT"]

    # +0.2pp exact vs control passes.
    i4 = make_eval(best=0.8050)
    a_at = make_eval(best=0.8030)
    res = mod.eval_vs_control_gate("I4", i4, ["A"], {"A": a_at}, spec)
    assert res["passed"] is True
    assert res["detail"]["comparisons"][0]["delta_pp"] == pytest.approx(0.2)

    a_below = make_eval(best=0.8031)
    assert mod.eval_vs_control_gate("I4", i4, ["A"], {"A": a_below}, spec)["passed"] is False
    assert mod.eval_vs_control_gate("I4", i4, ["A"], {}, spec)["passed"] is False

    # E4 compares against E4_POINT.
    e4 = make_eval(best=0.8050)
    point = make_eval(best=0.8030)
    assert mod.eval_vs_control_gate(
        "E4", e4, ["E4_POINT"], {"E4_POINT": point}, spec
    )["passed"] is True
    point_hi = make_eval(best=0.8031)
    assert mod.eval_vs_control_gate(
        "E4", e4, ["E4_POINT"], {"E4_POINT": point_hi}, spec
    )["passed"] is False

    base = make_eval(best=0.8, recall=0.7, precision=0.75, oa=0.8, iou=0.6, kappa=0.7)
    ok_arm = make_eval(
        best=0.8000001, recall=0.7000001, precision=0.7500001, oa=0.8000001,
        iou=0.6000001, kappa=0.7000001,
    )
    # Unrounded diffs all > 0 pass even though they round to zero.
    assert mod.eval_delivery_gate(ok_arm, base, spec)["passed"] is True
    bad_arm = make_eval(
        best=0.8000001, recall=0.7000001, precision=0.7500001, oa=0.8000001,
        iou=0.6000001, kappa=0.7,
    )
    bad = mod.eval_delivery_gate(bad_arm, base, spec)
    assert bad["passed"] is False
    assert bad["detail"]["diffs"]["kappa"] == 0.0
    assert any("kappa" in r for r in bad["detail"]["reasons"])
    assert mod.eval_delivery_gate(
        ok_arm, make_eval(status="missing"), spec
    )["passed"] is False


def test_gate_ictpd_mechanism():
    spec = mod.gate_spec(make_plan())
    # Simple aggregate pass (flat scalars).
    flat = default_ictpd_stage()
    flat.update({
        "coverage_pos": 0.3, "coverage_neg": 0.3,
        "g_positive_fraction": 0.9,
        "g_mean_stable": 0.10, "g_mean_changed": 0.10,
    })
    res = mod.eval_ictpd_gate(arm_with_diags(ictpd_diag(flat=flat)), spec)
    assert res["passed"] is True, res["detail"]
    kinds = res["detail"]["kinds"]
    assert kinds["best"]["extracted"]["g_gap"] == pytest.approx(0.0)
    assert kinds["best"]["extracted"]["coverage_pos"] == pytest.approx(0.3)

    # Weighted aggregation across stage2/stage3 at exact boundaries.
    s2 = default_ictpd_stage()
    s2.update({
        "coverage_pos": 0.2, "coverage_neg": 0.2,
        "pos_group_n": 100, "neg_group_n": 100,
        "g_positive_fraction": 0.95,
        "gt_stable_n": 150, "gt_changed_n": 50,
        "g_mean_stable": 0.10, "g_mean_changed": 0.20,
    })
    s3 = default_ictpd_stage()
    s3.update({
        "coverage_pos": 0.4, "coverage_neg": 0.4,
        "pos_group_n": 100, "neg_group_n": 100,
        "g_positive_fraction": 0.85,
        "gt_stable_n": 100, "gt_changed_n": 100,
        "g_mean_stable": 0.30, "g_mean_changed": 0.25,
    })
    res2 = mod.eval_ictpd_gate(arm_with_diags(ictpd_diag(s2, s3)), spec)
    assert res2["passed"] is True, res2["detail"]
    ex = res2["detail"]["kinds"]["best"]["extracted"]
    assert ex["coverage_pos"] == pytest.approx(0.3)
    assert ex["coverage_neg"] == pytest.approx(0.3)
    assert ex["g_positive_fraction"] == pytest.approx(0.9)
    # changed weights 50/100, stable weights 150/100
    exp_changed = (0.20 * 50 + 0.25 * 100) / 150.0
    exp_stable = (0.10 * 150 + 0.30 * 100) / 250.0
    assert ex["g_gap"] == pytest.approx(exp_changed - exp_stable)

    # Failure variants.
    failures = []
    cf_bad = ictpd_diag(flat=flat)
    cf_bad["counterfactual"] = {"available": False, "delta_fp": -2, "delta_fn": -1}
    failures.append(cf_bad)
    cf_fp0 = ictpd_diag(flat=flat)
    cf_fp0["counterfactual"] = {"available": True, "delta_fp": 0, "delta_fn": -1}
    failures.append(cf_fp0)
    cf_fn_pos = ictpd_diag(flat=flat)
    cf_fn_pos["counterfactual"] = {"available": True, "delta_fp": -2, "delta_fn": 0.5}
    failures.append(cf_fn_pos)
    low_pos = dict(flat, coverage_pos=0.29)
    failures.append(ictpd_diag(flat=low_pos))
    low_neg = dict(flat, coverage_neg=0.29)
    failures.append(ictpd_diag(flat=low_neg))
    gpos_hi = dict(flat, g_positive_fraction=0.91)
    failures.append(ictpd_diag(flat=gpos_hi))
    ggap_neg = dict(flat, g_mean_stable=0.10, g_mean_changed=0.09)
    failures.append(ictpd_diag(flat=ggap_neg))
    failures.append(ictpd_diag(available=False))
    failures.append(ictpd_diag(include=False))
    for idx, diag in enumerate(failures):
        got = mod.eval_ictpd_gate(arm_with_diags(diag), spec)
        assert got["passed"] is False, idx
        assert got["detail"]["reasons"], idx

    # Both best and last diagnostics must pass.
    good = ictpd_diag(flat=flat)
    bad_last = ictpd_diag(flat=dict(flat, coverage_pos=0.1))
    both = mod.eval_ictpd_gate(arm_with_diags(good, bad_last), spec)
    assert both["passed"] is False
    assert both["detail"]["kinds"]["best"]["passed"] is True
    assert both["detail"]["kinds"]["last"]["passed"] is False
    assert mod.eval_ictpd_gate(
        arm_with_diags(good, status="missing"), spec
    )["passed"] is False


def test_gate_ecsr_and_ecsr_point():
    spec = mod.gate_spec(make_plan())
    boundary = {
        "pair_auroc": 0.6,
        "pair_selected_frac": 0.05,
        "pair_add_n": 50,
        "pair_remove_n": 50,
        "pair_sep_mean_u_le0": 0.0,
    }
    res = mod.eval_ecsr_gate(arm_with_diags(ecsr_diag(boundary)), spec)
    assert res["passed"] is True, res["detail"]
    assert res["detail"]["gate"] == "ecsr"
    upper = dict(boundary, pair_selected_frac=0.9)
    assert mod.eval_ecsr_gate(arm_with_diags(ecsr_diag(upper)), spec)["passed"] is True

    fail_variants = [
        ("auroc_null", dict(boundary, pair_auroc=None)),
        ("auroc_low", dict(boundary, pair_auroc=0.599)),
        ("frac_low", dict(boundary, pair_selected_frac=0.049)),
        ("frac_high", dict(boundary, pair_selected_frac=0.901)),
        ("add_low", dict(boundary, pair_add_n=49)),
        ("remove_low", dict(boundary, pair_remove_n=49)),
        ("sep_low", dict(boundary, pair_sep_mean_u_le0=-0.0001)),
    ]
    for label, scalars in fail_variants:
        got = mod.eval_ecsr_gate(arm_with_diags(ecsr_diag(scalars)), spec)
        assert got["passed"] is False, label
        assert got["detail"]["reasons"], label
    null_res = mod.eval_ecsr_gate(
        arm_with_diags(ecsr_diag(dict(boundary, pair_auroc=None))), spec
    )
    assert any("null" in r for r in null_res["detail"]["reasons"])

    missing_auroc = dict(boundary)
    missing_auroc.pop("pair_auroc")
    assert mod.eval_ecsr_gate(
        arm_with_diags(ecsr_diag(missing_auroc)), spec
    )["passed"] is False
    assert mod.eval_ecsr_gate(
        arm_with_diags(ecsr_diag(boundary), ecsr_diag(dict(boundary, pair_auroc=0.5))), spec
    )["passed"] is False
    assert mod.eval_ecsr_gate(
        arm_with_diags(ecsr_diag(boundary, available=False)), spec
    )["passed"] is False
    assert mod.eval_ecsr_gate(arm_with_diags(ecsr_diag(include=False)), spec)["passed"] is False

    # v4_point gate: only fields present are enforced.
    point = {
        "add_n": 50,
        "remove_n": 50,
        "pair_selected_frac": 0.05,
        "pair_sep_mean_u_le0": 0.0,
    }
    pt = mod.eval_ecsr_gate(arm_with_diags(ecsr_diag(point)), spec, point=True)
    assert pt["passed"] is True, pt["detail"]
    assert pt["detail"]["gate"] == "ecsr_point"
    only_add = mod.eval_ecsr_gate(
        arm_with_diags(ecsr_diag({"add_n": 100})), spec, point=True
    )
    assert only_add["passed"] is True
    conds = only_add["detail"]["kinds"]["best"]["conditions"]
    assert conds["add_n"]["passed"] is True
    assert conds["remove_n"]["skipped"] is True
    for label, scalars in [
        ("add", dict(point, add_n=49)),
        ("remove", dict(point, remove_n=49)),
        ("frac", dict(point, pair_selected_frac=0.95)),
        ("sep", dict(point, pair_sep_mean_u_le0=-0.1)),
    ]:
        got = mod.eval_ecsr_gate(
            arm_with_diags(ecsr_diag(scalars)), spec, point=True
        )
        assert got["passed"] is False, label


# ---------------------------------------------------------------------------
# report / CLI tests
# ---------------------------------------------------------------------------


ALL_PASS_RUNS = {
    "B": dict(best=0.800, tail20=0.700, iou=0.600),
    "A": dict(best=0.800, tail20=0.700, iou=0.600),
    "E4_POINT": dict(best=0.800, tail20=0.700, iou=0.600),
    "I4": dict(best=0.810, tail20=0.700, iou=0.610, recall=0.710,
               precision=0.760, oa=0.810, kappa=0.710),
    "E4": dict(best=0.810, tail20=0.700, iou=0.610, recall=0.710,
               precision=0.760, oa=0.810, kappa=0.710),
}


def write_all_runs(output_root, plan, **overrides):
    recs = {}
    for arm_name, kwargs in ALL_PASS_RUNS.items():
        arm = arm_by_name(plan, arm_name)
        params = dict(kwargs)
        params.update(overrides.get(arm_name, {}))
        recs[arm_name] = write_run(output_root, plan, arm, **params)
    return recs


def test_report_dry_run_schema_atomic(tmp_path, capsys):
    plan = make_plan(approved=False)
    plan_path = write_plan(tmp_path, plan)
    out_root = tmp_path / "out"
    report_path = tmp_path / "reports" / "screen.json"
    rc, _out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out_root),
         "--stage", "screen", "--report", str(report_path)],
    )
    assert rc == 2
    assert "not approved" in err
    assert not report_path.exists()

    # --dry-run allows unapproved stage; default report path is tier-rooted.
    rc, _out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out_root),
         "--stage", "screen", "--dry-run"],
    )
    assert rc == 0, err
    default_report = out_root / plan["version"] / "Run4_screen_report.json"
    assert default_report.is_file()
    report = read_json(default_report)
    assert report["schema"] == "run4-screen-report-1"
    assert report["dry_run"] is True
    assert report["stage_approved"] is False
    assert report["stage"] == "screen"
    assert report["complete"] is False
    assert report["plan"]["sha256"] == sha256_file(plan_path)
    assert report["plan"]["schema"] == "run4-plan-1"
    assert report["plan"]["path"] == str(plan_path)
    assert report["tool"]
    assert report["created_utc"]
    assert report["stop_rule"] == plan["stop_rule"]
    for key in ("runs", "gates", "verdicts", "screen_summary"):
        assert key in report
    assert set(report["screen_summary"]) >= {
        "baseline", "baseline_complete", "passing_arms"
    }
    assert report["screen_summary"]["baseline"] == "B"
    assert report["screen_summary"]["baseline_complete"] is False
    assert report["screen_summary"]["passing_arms"] == []
    # Atomic write leaves no tmp file next to the report.
    leftovers = [p.name for p in default_report.parent.iterdir() if p.name != default_report.name]
    assert leftovers == []
    assert not any(p.name.endswith(".tmp") for p in report_path.parent.glob("*"))

    # Explicit --report path is created atomically too.
    rc, _out, _err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out_root),
         "--stage", "screen", "--report", str(report_path), "--dry-run"],
    )
    assert rc == 0
    assert report_path.is_file()
    assert [p.name for p in report_path.parent.iterdir()] == ["screen.json"]
    assert read_json(report_path)["schema"] == "run4-screen-report-1"


def test_report_all_pass_emit_stage(tmp_path, capsys):
    plan = make_plan(approved=True)
    plan_path = write_plan(tmp_path, plan)
    out_root = tmp_path / "out"
    recs = write_all_runs(out_root, plan)
    report_path = tmp_path / "report.json"
    rc, out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out_root),
         "--stage", "screen", "--report", str(report_path), "--emit-stage"],
    )
    assert rc == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    emitted = json.loads(lines[0])
    assert emitted == {
        "stage": "screen",
        "emit_stage": True,
        "candidate_next_stage": ["I4", "E4"],
        "passing_arms": ["I4", "E4"],
    }
    assert lines[0] == mod.compact_line(emitted)

    report = read_json(report_path)
    assert report["schema"] == "run4-screen-report-1"
    assert report["complete"] is True
    assert report["stage_approved"] is True
    assert report["dry_run"] is False
    assert set(report["runs"]) == {arm["run"] for arm in screen_arm_specs()}
    assert report["screen_summary"]["passing_arms"] == ["I4", "E4"]
    assert report["screen_summary"]["baseline_complete"] is True

    verdicts = report["verdicts"]
    assert verdicts["B"]["overall"] == "baseline"
    assert verdicts["B"]["candidate_next_stage"] is False
    assert verdicts["A"]["overall"] == "control"
    assert verdicts["A"]["failed_gates"] == []
    assert verdicts["E4_POINT"]["overall"] == "control"
    assert verdicts["E4_POINT"]["failed_gates"] == []
    for name in ("I4", "E4"):
        assert verdicts[name]["overall"] == "pass", verdicts[name]
        assert verdicts[name]["failed_gates"] == []
        assert verdicts[name]["performance_pass"] is True
        assert verdicts[name]["mechanism_pass"] is True
        assert verdicts[name]["delivery_pass"] is True
        assert verdicts[name]["candidate_next_stage"] is True

    gates = report["gates"]
    assert gates["B"] == {}
    assert gates["A"] == {}
    assert set(gates["I4"]) == {
        "performance", "vs_control", "delivery_six_metrics_all_positive", "ictpd"
    }
    assert set(gates["E4"]) == {
        "performance", "vs_control", "delivery_six_metrics_all_positive", "ecsr"
    }
    assert set(gates["E4_POINT"]) == {"ecsr_point"}
    assert gates["E4_POINT"]["ecsr_point"]["passed"] is True
    assert all(g["passed"] for g in gates["I4"].values())
    assert all(g["passed"] for g in gates["E4"].values())

    i4_run = arm_by_name(plan, "I4")["run"]
    i4_metrics = report["runs"][i4_run]["metrics"]
    assert i4_metrics["best_val_f1"] == pytest.approx(0.810)
    assert i4_metrics["tail20_f1"] == pytest.approx(0.700, abs=1e-9)
    assert i4_metrics["drop"] == pytest.approx(0.050)
    assert i4_metrics["best_checkpoint_sha256"] == sha256_file(recs["I4"]["best"])
    assert report["runs"][i4_run]["status"] == "complete"
    diags = report["runs"][i4_run]["diagnostics"]
    assert diags["val_best"]["present"] is True
    assert diags["val_last"]["present"] is True
    assert diags["val_best"]["schema"] == "run4-diagnostics-1"
    assert diags["val_best"]["ictpd_available"] is True


def test_report_missing_or_invalid_baseline_and_arms(tmp_path, capsys):
    # 1. Baseline B run directory absent.
    plan = make_plan(approved=True)
    plan_path = write_plan(tmp_path, plan, "plan1.json")
    out1 = tmp_path / "out1"
    recs = {}
    for arm_name, params in ALL_PASS_RUNS.items():
        if arm_name == "B":
            continue
        recs[arm_name] = write_run(out1, plan, arm_by_name(plan, arm_name), **params)
    report1_path = tmp_path / "report1.json"
    rc, _out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out1),
         "--stage", "screen", "--report", str(report1_path)],
    )
    assert rc == 0, err
    rep = read_json(report1_path)
    assert rep["complete"] is False
    assert rep["screen_summary"]["baseline_complete"] is False
    assert rep["screen_summary"]["passing_arms"] == []
    b_run = arm_by_name(plan, "B")["run"]
    assert rep["runs"][b_run]["status"] == "missing"
    assert rep["runs"][b_run]["reasons"]
    assert rep["verdicts"]["B"]["overall"] == "baseline"
    assert rep["verdicts"]["I4"]["overall"] == "fail"
    assert rep["verdicts"]["I4"]["candidate_next_stage"] is False
    assert rep["verdicts"]["I4"]["performance_pass"] is False
    assert "performance" in rep["verdicts"]["I4"]["failed_gates"]
    assert "delivery_six_metrics_all_positive" in rep["verdicts"]["I4"]["failed_gates"]

    # 2. Baseline B present but diagnostics invalid.
    plan_path2 = write_plan(tmp_path, plan, "plan2.json")
    out2 = tmp_path / "out2"
    recs2 = write_all_runs(out2, plan)
    diag_b = read_json(recs2["B"]["diag_best"])
    diag_b["schema"] = "wrong-schema"
    write_json(recs2["B"]["diag_best"], diag_b)
    report2_path = tmp_path / "report2.json"
    rc, _out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path2), "--output-root", str(out2),
         "--stage", "screen", "--report", str(report2_path)],
    )
    assert rc == 0, err
    rep2 = read_json(report2_path)
    assert rep2["complete"] is False
    assert rep2["screen_summary"]["baseline_complete"] is False
    assert rep2["runs"][b_run]["status"] == "invalid"
    assert any("schema" in r for r in rep2["runs"][b_run]["reasons"])
    assert rep2["gates"]["I4"]["performance"]["passed"] is False

    # 3. One arm missing (E4) and one arm invalid (I4 corrupted diag).
    plan_path3 = write_plan(tmp_path, plan, "plan3.json")
    out3 = tmp_path / "out3"
    write_run(out3, plan, arm_by_name(plan, "B"), **ALL_PASS_RUNS["B"])
    write_run(out3, plan, arm_by_name(plan, "A"), **ALL_PASS_RUNS["A"])
    write_run(out3, plan, arm_by_name(plan, "E4_POINT"), **ALL_PASS_RUNS["E4_POINT"])
    rec_i4 = write_run(out3, plan, arm_by_name(plan, "I4"), **ALL_PASS_RUNS["I4"])
    diag_i4 = read_json(rec_i4["diag_best"])
    diag_i4["schema"] = "bad"
    write_json(rec_i4["diag_best"], diag_i4)
    report3_path = tmp_path / "report3.json"
    rc, _out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path3), "--output-root", str(out3),
         "--stage", "screen", "--report", str(report3_path)],
    )
    assert rc == 0, err
    rep3 = read_json(report3_path)
    assert rep3["complete"] is False
    i4_run = arm_by_name(plan, "I4")["run"]
    e4_run = arm_by_name(plan, "E4")["run"]
    assert rep3["runs"][i4_run]["status"] == "invalid"
    assert rep3["runs"][i4_run]["reasons"]
    assert rep3["runs"][e4_run]["status"] == "missing"
    assert rep3["verdicts"]["I4"]["overall"] == "fail"
    assert rep3["verdicts"]["E4"]["overall"] == "fail"
    assert rep3["verdicts"]["I4"]["candidate_next_stage"] is False
    assert rep3["verdicts"]["E4"]["candidate_next_stage"] is False
    assert rep3["screen_summary"]["passing_arms"] == []


def test_report_controls_and_point_informational(tmp_path, capsys):
    plan = make_plan(approved=True)
    plan_path = write_plan(tmp_path, plan)
    out_root = tmp_path / "out"
    recs = write_all_runs(out_root, plan)
    # E4_POINT's ecsr_point gate fails, but it stays a control.
    for key in ("diag_best", "diag_last"):
        diag = read_json(recs["E4_POINT"][key])
        diag["ecsr"]["scalars"]["add_n"] = 10
        diag["ecsr"]["scalars"]["remove_n"] = 10
        write_json(recs["E4_POINT"][key], diag)
    report_path = tmp_path / "report_point.json"
    rc, out, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out_root),
         "--stage", "screen", "--report", str(report_path), "--emit-stage"],
    )
    assert rc == 0, err
    rep = read_json(report_path)
    assert rep["complete"] is True
    assert rep["runs"][arm_by_name(plan, "E4_POINT")["run"]]["status"] == "complete"
    assert rep["gates"]["E4_POINT"]["ecsr_point"]["passed"] is False
    assert rep["verdicts"]["E4_POINT"]["overall"] == "control"
    assert rep["verdicts"]["E4_POINT"]["failed_gates"] == []
    assert rep["verdicts"]["E4_POINT"]["candidate_next_stage"] is False
    assert rep["screen_summary"]["passing_arms"] == ["I4", "E4"]
    emitted = json.loads([l for l in out.splitlines() if l.strip()][0])
    assert emitted["candidate_next_stage"] == ["I4", "E4"]

    # E4 mechanism failure removes it from candidates; controls stay controls.
    for key in ("diag_best", "diag_last"):
        diag = read_json(recs["E4"][key])
        diag["ecsr"]["scalars"]["pair_auroc"] = None
        write_json(recs["E4"][key], diag)
    report2_path = tmp_path / "report_e4fail.json"
    rc, out2, err = invoke_main(
        capsys,
        ["--plan", str(plan_path), "--output-root", str(out_root),
         "--stage", "screen", "--report", str(report2_path), "--emit-stage"],
    )
    assert rc == 0, err
    rep2 = read_json(report2_path)
    assert rep2["verdicts"]["E4"]["overall"] == "fail"
    assert rep2["verdicts"]["E4"]["failed_gates"] == ["ecsr"]
    assert rep2["verdicts"]["E4"]["candidate_next_stage"] is False
    assert rep2["verdicts"]["A"]["overall"] == "control"
    assert rep2["verdicts"]["E4_POINT"]["overall"] == "control"
    assert rep2["gates"]["A"] == {}
    assert rep2["gates"]["B"] == {}
    assert rep2["screen_summary"]["passing_arms"] == ["I4"]
    emitted2 = json.loads([l for l in out2.splitlines() if l.strip()][0])
    assert emitted2["candidate_next_stage"] == ["I4"]
    assert emitted2["passing_arms"] == ["I4"]
