"""CPU-only tests for the Run6 tooling (_plan/summarize/queue/smoke/collect_metrics)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import collect_metrics as cm  # noqa: E402
import diagnose_v6 as d6  # noqa: E402
import queue_run6 as q6  # noqa: E402
import smoke_run6 as sr  # noqa: E402
import summarize_v6_val as s6  # noqa: E402

PLAN_PATH = ROOT / "docs" / "experiments" / "v1_tier" / "Run6_plan.json"


def _plan() -> dict:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _write_run(
    output_root: Path,
    plan: dict,
    arm_id: str,
    counts,
    *,
    epochs_planned: int | None = None,
    summary_overrides: dict | None = None,
) -> Path:
    arm = next(a for a in plan["arms"] if a["id"] == arm_id)
    dataset = arm["dataset"]
    run = arm["run"]
    run_dir = output_root / "v1_tier" / run / dataset
    run_dir.mkdir(parents=True, exist_ok=True)
    header = "epoch,tp,fp,fn,tn,precision,recall,f1,iou,oa,kappa,protocol,eval_split,seconds\n"
    lines = [header]
    metric_rows = []
    for i, (tp, fp, fn, tn) in enumerate(counts):
        m = d6.metrics_from_counts(tp, fp, fn, tn)
        metric_rows.append({"epoch": i, **m})
        lines.append(
            f"{i},{tp},{fp},{fn},{tn},{m['precision']:.12f},{m['recall']:.12f},"
            f"{m['f1']:.12f},{m['iou']:.12f},{m['oa']:.12f},{m['kappa']:.12f},"
            f"strict,val,10.0\n"
        )
    (run_dir / "train_log.csv").write_text("".join(lines), encoding="utf-8")
    best = max(metric_rows, key=lambda r: (r["f1"], -r["epoch"]))
    n_planned = len(counts) if epochs_planned is None else int(epochs_planned)
    summary = {
        "dataset": dataset,
        "run": run,
        "protocol": "strict",
        "eval_split": "val",
        "best_epoch": best["epoch"],
        "best_f1": best["f1"],
        "best_checkpoint": f"/ckpt/{run}/{dataset}/best.pth",
        "seed": 42,
        "epochs_planned": n_planned,
        "epochs": len(counts),
        "impl_version": "run6-evidence-1",
        "router_mode": "off",
        "params_m": 2.894018,
        "train_params_m": 2.894018,
        "flops_g": 1.062109184,
        "finished": "2026-12-22 18:00:00",
        "test_pending": True,
        "innovation": {
            "ictpd_mode": arm["ictpd_mode"],
            "ecsr_mode": arm["ecsr_mode"],
            "router_mode": "off",
            "policy": "pulse",
            "start": 5,
            "ramp": 5,
            "decay_start": 30,
            "end": 60,
            "ictpd_student_start": arm["ictpd_student_start"],
            "ecsr_student_start": arm["ecsr_student_start"],
            "evidence_start": 10,
            "ictpd_weight": arm["ictpd_weight"],
            "ecsr_weight": arm["ecsr_weight"],
        },
    }
    if summary_overrides:
        summary.update(summary_overrides)
    _write_json(run_dir / "summary.json", summary)
    for kind in s6.DIAG_KINDS:
        _write_json(
            run_dir / f"diagnostics_val_{kind}.json",
            {"schema": "run6-diagnostics-1", "subset": {"size": 256, "kind": kind}},
        )
    return run_dir


class TestRun6Tools:
    def test_metrics_and_diagnose_groups(self):
        m = d6.metrics_from_counts(100, 20, 20, 200)
        assert m["precision"] == pytest.approx(100 / 120)
        assert m["f1"] == pytest.approx(2 * 100 / 240)
        margin = torch.full((1, 16, 16), -3.0)
        mask = torch.zeros((1, 16, 16), dtype=torch.long)
        mask[0, 1:3, 1:3] = 1
        # A 3x3 GT block with its center predicted foreground and boundary missed.
        mask[0, 4:7, 4:7] = 1
        margin[0, 5, 5] = 3.0
        margin[0, 4, 4] = -3.0
        # Far-background FP.
        margin[0, 15, 15] = 3.0
        g = d6.v6_group_masks_from_margin(margin, mask)
        groups, gt, valid, pred = g
        assert set(groups) == {"fn_struct", "fn_rest", "fp_near", "fp_far"}
        union = groups["fn_struct"] | groups["fn_rest"] | groups["fp_near"] | groups["fp_far"]
        assert torch.equal(union, (gt ^ pred) & valid)
        for a in groups.values():
            for b in groups.values():
                if a is not b:
                    assert not bool((a & b).any())
        assert int(groups["fn_struct"].sum()) == 12
        assert int(groups["fn_rest"].sum()) == 0
        assert int(groups["fp_far"].sum()) == 1
        assert int(groups["fp_near"].sum()) == 0

    def test_summarize_gates_and_interaction(self, tmp_path):
        plan = _plan()
        plan["protocol"]["epochs"] = 3
        plan["stages"]["main"]["approved"] = True
        out = tmp_path / "out"
        # F1: B ~0.800; E +0.56pp; I +0.63pp; ALL +~2pp.
        counts = {
            "B": (800, 200, 200, 8800),
            "E": (806, 188, 194, 8812),
            "I": (807, 186, 193, 8814),
            "ALL": (820, 160, 180, 8840),
        }
        for ds_arm in plan["arms"]:
            _write_run(out, plan, ds_arm["id"], [counts[ds_arm["arm"]]] * 3)
        report = s6.build_report(plan, PLAN_PATH, out, "main", dry_run=False)
        assert report["schema"] == "run6-report-1"
        assert report["complete"] is True
        assert set(report["datasets"]) == {"LEVIR-CD-256", "SYSU-CD-256"}
        for ds, info in report["datasets"].items():
            assert info["complete"] is True
            assert info["gates"]["performance"]["B"]["pass"] is True
            assert info["gates"]["performance"]["ALL"]["pass"] is True
            assert info["gates"]["six_metrics_all_positive"]["ALL"]["pass"] is True
            mc = info["gates"]["module_contribution"]
            assert mc["evaluable"] is True
            assert mc["ictpd"]["pass"] is True
            assert mc["ecsr"]["pass"] is True
            assert mc["deltas_pp"]["I_minus_B"] > 0
            assert mc["deltas_pp"]["interaction_ALL_minus_I_minus_E_plus_B"] > 0
        # Wrong arm weights in summary make the run incomplete.
        bad = tmp_path / "bad_out"
        plan_bad = copy.deepcopy(plan)
        for ds_arm in plan_bad["arms"]:
            _write_run(bad, plan_bad, ds_arm["id"], [counts[ds_arm["arm"]]] * 3)
        run_dir = bad / "v1_tier" / plan["arms"][0]["run"] / plan["arms"][0]["dataset"]
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        summary["innovation"]["ictpd_weight"] = 0.5
        _write_json(run_dir / "summary.json", summary)
        # Refresh mtime-independent bytes are read fresh by analyze_run.
        r = s6.analyze_run(plan, plan["arms"][0], bad)
        assert r["status"] == "incomplete"
        assert any("innovation.ictpd_weight" in e for e in r["errors"])

    def test_queue_requires_approval_and_builds_tasks(self, tmp_path):
        plan = _plan()
        assert plan["stages"]["main"]["approved"] is True
        plan["stages"]["main"]["approved"] = False
        with pytest.raises(q6.QueueError):
            q6.stage_arms(plan, "main", require_approved=True)
        arms = q6.stage_arms(plan, "main", require_approved=False)
        assert [a["id"] for a in arms] == [
            "B_LEVIR", "I_LEVIR", "E_LEVIR", "ALL_LEVIR",
            "B_SYSU", "I_SYSU", "E_SYSU", "ALL_SYSU",
        ]
        # Build tasks through a temporary approved plan file.
        plan["stages"]["main"]["approved"] = True
        p = tmp_path / "plan.json"
        _write_json(p, plan)
        loaded = q6.load_plan(p)
        tasks = q6.build_tasks(
            loaded, p, "main", tmp_path, tmp_path / "out", seed=42, require_approved=True
        )
        ids = [t["id"] for t in tasks]
        assert ids[0] == "train:B_LEVIR"
        assert "diagnose:B_LEVIR:epoch_059" in ids
        assert ids[-1] == "summarize:main"
        assert len(tasks) == 8 * 6 + 1

    def test_queue_bank_task_and_parallel_dependencies(self, tmp_path):
        plan = _plan()
        plan["bank_assets"]["LEVIR-CD-256"]["sha256"] = None
        plan["stages"]["main"]["approved"] = True
        p = tmp_path / "plan.json"
        _write_json(p, plan)
        loaded = q6.load_plan(p)
        ckpt = tmp_path / "ckpt"
        data = tmp_path / "data"
        tasks = q6.build_tasks(
            loaded, p, "main", tmp_path, tmp_path / "out", seed=42,
            require_approved=True, ckpt_root=ckpt, data_root=data,
            python_exe="/env/python",
        )
        by_id = {t["id"]: t for t in tasks}
        assert tasks[0]["id"] == "prepare:bank:LEVIR-CD-256"
        assert tasks[0]["kind"] == "bank"
        assert tasks[0]["cmd"][1].endswith("build_ictpd_bank.py")
        assert "--device" in tasks[0]["cmd"]
        assert by_id["train:I_LEVIR"]["depends_on"] == ["prepare:bank:LEVIR-CD-256"]
        assert by_id["train:ALL_LEVIR"]["depends_on"] == ["prepare:bank:LEVIR-CD-256"]
        assert by_id["train:E_LEVIR"]["depends_on"] == []
        assert by_id["train:B_LEVIR"]["depends_on"] == []
        # Non-B diagnose tasks wait for their own train and the B reference train.
        assert by_id["diagnose:I_LEVIR:best"]["depends_on"] == ["train:I_LEVIR", "train:B_LEVIR"]
        assert by_id["diagnose:B_LEVIR:best"]["depends_on"] == ["train:B_LEVIR"]
        assert by_id["diagnose:ALL_SYSU:last"]["depends_on"] == ["train:ALL_SYSU", "train:B_SYSU"]
        assert by_id["summarize:main"]["depends_on"] == [t["id"] for t in tasks if t["id"] != "summarize:main"]
        assert len(tasks) == 8 * 6 + 2  # 48 arm tasks + bank task + summarize
        # Bank completion freezes the sha into the plan atomically.
        q6.update_plan_bank_sha(p, "LEVIR-CD-256", "a" * 64)
        updated = json.loads(p.read_text(encoding="utf-8"))
        assert updated["bank_assets"]["LEVIR-CD-256"]["sha256"] == "a" * 64
        assert updated["bank_assets"]["SYSU-CD-256"]["sha256"].startswith("fbe9987c")

    def test_queue_gpu_policy_accepts_plan_gpu(self, monkeypatch):
        q6.gpu_policy_check(0, 0, "0")
        assert q6.build_parser().parse_args([]).gpu == 0
        for gpu, plan_gpu, cuda in ((0, 1, "0"), (1, 0, "0"), (0, 0, "1")):
            with pytest.raises(q6.QueueError):
                q6.gpu_policy_check(gpu, plan_gpu, cuda)
        with pytest.raises(q6.QueueError):
            q6.gpu_policy_check(-1, 0, None)
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "30000\n", "")
        assert q6.gpu_free_mib(0, runner=fake_run) == 30000
        assert "-i" in calls[0] and calls[0][-1] == "0"

    def test_summarize_incomplete_exit_code_and_dry_run(self, tmp_path):
        plan = _plan()
        plan["protocol"]["epochs"] = 3
        plan["stages"]["main"]["approved"] = True
        plan_path = tmp_path / "plan.json"
        _write_json(plan_path, plan)
        out = tmp_path / "out"
        # Only one of eight arms present -> formal summary must be nonzero, report still written.
        _write_run(out, plan, "B_SYSU", [(800, 200, 200, 8800)] * 3)
        report_path = tmp_path / "report.json"
        args = ["--plan", str(plan_path), "--output-root", str(out),
                "--stage", "main", "--report", str(report_path)]
        rc = s6.main(args)
        assert rc == 2
        assert report_path.is_file()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["complete"] is False
        assert "I_SYSU" in report["incomplete_arms"]
        # Dry-run still returns zero for incomplete runs.
        assert s6.main(args + ["--dry-run"]) == 0

    def test_summarize_missing_or_malformed_diagnostics_are_incomplete(self, tmp_path):
        plan = _plan()
        plan["protocol"]["epochs"] = 3
        out = tmp_path / "out"
        counts = {
            "B": (800, 200, 200, 8800),
            "E": (806, 188, 194, 8812),
            "I": (807, 186, 193, 8814),
            "ALL": (820, 160, 180, 8840),
        }
        arm = next(a for a in plan["arms"] if a["id"] == "B_LEVIR")
        for ds_arm in plan["arms"]:
            _write_run(out, plan, ds_arm["id"], [counts[ds_arm["arm"]]] * 3)
        run_dir = out / "v1_tier" / arm["run"] / arm["dataset"]
        # Malformed diagnostics must mark the arm incomplete, not stay "present".
        (run_dir / "diagnostics_val_best.json").write_text("{}", encoding="utf-8")
        r = s6.analyze_run(plan, arm, out)
        assert r["status"] == "incomplete"
        assert any("diagnostics_val_best.json" in e for e in r["errors"])
        # Missing diagnostics must also be an explicit error.
        (run_dir / "diagnostics_val_best.json").write_text(
            json.dumps({"schema": "run6-diagnostics-1", "subset": {"size": 256}}),
            encoding="utf-8",
        )
        (run_dir / "diagnostics_val_epoch_059.json").unlink()
        r = s6.analyze_run(plan, arm, out)
        assert r["status"] == "incomplete"
        assert any("diagnostics_val_epoch_059.json not found" in e for e in r["errors"])

    def test_queue_status_and_reset_cli_without_plan(self, tmp_path):
        state_path = tmp_path / "state.json"
        state = {
            "schema": "run6-queue-1", "status": "failed", "stage": "main",
            "tasks": [
                {"id": "train:B_LEVIR", "status": "failed", "returncode": 1, "log": "x.log"},
                {"id": "diagnose:B_LEVIR:best", "status": "completed", "returncode": 0, "log": "y.log"},
            ],
        }
        _write_json(state_path, state)
        assert q6.main(["--status", "--state", str(state_path)]) == 0
        assert q6.main(["--reset-failed-only", "--state", str(state_path)]) == 0
        updated = json.loads(state_path.read_text(encoding="utf-8"))
        statuses = {t["id"]: t["status"] for t in updated["tasks"]}
        assert statuses["train:B_LEVIR"] == "pending"
        assert statuses["diagnose:B_LEVIR:best"] == "completed"

    def test_collect_metrics_best_epoch_uses_unrounded_counts(self, tmp_path):
        out = tmp_path / "out"
        run_dir = out / "v1_tier" / "Run5_DEMO_sysu_seed42_strict" / "SYSU-CD-256"
        run_dir.mkdir(parents=True)
        header = "epoch,tp,fp,fn,tn,precision,recall,f1,iou,oa,kappa,protocol,eval_split,seconds\n"
        # Both rows round to f1=0.500000 at 6 decimals, but row 1 has the strictly larger count F1.
        rows = [
            "0,1000,1000,1000,7000,0.500000,0.500000,0.500000,0.333333,0.800000,0.500000,strict,val,1.0\n",
            "1,2000,1999,1999,14002,0.500125,0.500125,0.500125,0.333444,0.800050,0.500150,strict,val,1.0\n",
        ]
        # Force identical rounded CSV f1 to prove selection uses counts.
        rows[1] = rows[1].replace("0.500125", "0.500000")
        (run_dir / "train_log.csv").write_text(header + "".join(rows), encoding="utf-8")
        parsed = cm.parse_log(run_dir / "train_log.csv")
        assert parsed["best_epoch"] == 1

    def test_collect_metrics_run6_identity(self, tmp_path):
        plan = _plan()
        out = tmp_path / "out"
        arm = next(a for a in plan["arms"] if a["id"] == "ALL_SYSU")
        run_dir = _write_run(out, plan, arm["id"], [(800, 200, 200, 8800)] * 3)
        cfg = {
            "version": "v1_tier", "run": arm["run"], "dataset": "SYSU-CD-256",
            "protocol": "strict", "seed": 42, "epochs": 3, "impl_version": "run6-evidence-1",
            "router_mode": "off", "ictpd_mode": "v6_full", "ecsr_mode": "v6_full",
            "ictpd_weight": 0.025, "ecsr_weight": 0.025,
            "innovation_policy": "pulse", "innovation_start": 5, "innovation_ramp": 5,
            "innovation_decay_start": 30, "innovation_end": 60,
            "ecsr_student_start": 5, "ictpd_student_start": 10, "evidence_start": 10,
        }
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        _write_json(run_dir / "config.json", cfg)
        comp = {"deploy_params_m": 2.894018, "train_params_m": 5.124386, "flops_g": 1.062109184}
        _write_json(run_dir / "complexity.json", comp)
        records = cm.collect(out, "v1_tier")
        assert len(records) == 1
        rec = records[0]
        assert rec["Protocol"] == "strict-val"
        assert rec["Best Epoch"] == 0
        assert "Run6 arm=ALL" in rec["备注"]
        # Wrong weight combination must be rejected.
        bad_cfg = dict(cfg, ecsr_weight=0.0)
        with pytest.raises(RuntimeError):
            cm._check_run6_identity("v1_tier", arm["run"], "SYSU-CD-256", cm.parse_log(run_dir / "train_log.csv"), bad_cfg, summary)
        # Label/dataset mismatch in run name must be rejected.
        with pytest.raises(RuntimeError):
            cm._check_run6_identity("v1_tier", "Run6_ALL_LEVIR_seed42_strict", "SYSU-CD-256", {"f1": 0.5}, cfg, {})

    def test_smoke_validate_arm_modes(self):
        plan = _plan()
        arms = sr.collect_arms(plan)
        sr.validate_arm_modes(arms)
        assert len(arms) == 8
        bad = copy.deepcopy(plan)
        bad["arms"][0]["ictpd_weight"] = 0.05
        with pytest.raises(sr.SmokeError):
            sr.validate_arm_modes(sr.collect_arms(bad))

    def test_diagnose_nflip_masks_stay_on_cpu(self):
        # Regression: valid/gt may be CUDA while n_map/pred/ph_pred are CPU.
        # _accumulate_nflip must move every mask to CPU before combining.
        h = w = 10
        valid = torch.ones(1, h, w, dtype=torch.bool)
        gt = torch.zeros(1, h, w, dtype=torch.bool)
        gt[:, 0:2, 0:2] = True
        valid[:, 0, 0] = False  # ignore pixel
        n_map = torch.full((1, h, w), 0.7)
        n_map[:, :, 6:] = 0.2
        pred = torch.zeros(1, h, w, dtype=torch.bool)
        ph_pred = torch.ones(1, h, w, dtype=torch.bool)
        acc = d6._new_nflip_acc()
        d6._accumulate_nflip(acc, n_map, pred, ph_pred, valid, gt)
        res = d6._finalize_nflip(acc, True)
        far_bg = d6._dilate(gt, 4)
        expected_bg = int((valid & (~gt) & (~far_bg)).sum().item())
        assert res["high"]["background_pixels"] + res["low"]["background_pixels"] == expected_bg
        assert res["high"]["background_pixels"] > 0
        assert res["low"]["background_pixels"] > 0

    def test_smoke_plan_approved_accepts_bool(self, tmp_path):
        plan = _plan()
        # Preflight (approved=false) and post-approval (approved=true) are both valid.
        for value in (False, True):
            plan["stages"]["main"]["approved"] = value
            path = tmp_path / f"plan_{value}.json"
            _write_json(path, plan)
            loaded = sr.load_plan(ROOT, str(path))
            assert loaded["stages"]["main"]["approved"] is value
        plan["stages"]["main"]["approved"] = "yes"
        path = tmp_path / "plan_bad.json"
        _write_json(path, plan)
        with pytest.raises(sr.SmokeError):
            sr.load_plan(ROOT, str(path))
