# TIER-CD Run5 (`v1_tier`) scripts

Run5 studies **where error supervision is placed** (E5_REGION / R) and **how features
are perturbed** (E5, I5) while the deployment graph stays the frozen C1 baseline
(2,894,018 parameters, 1.062109184 GFLOPs, no router, no deep supervision).  The
official task and gate definitions are in
`docs/temporary/TIER-CD_Run5_轻量化变化检测改进方案.md`; the machine-readable
registration is `docs/experiments/v1_tier/Run5_plan.json`.

All stages are gated by `approved` flags in the plan.  `screen` was approved by
the user on 2026-12-21; `module`, `controls`, `seeds`, `joint`, `cross` and `freeze`
remain `approved=false` and must be enabled one at a time after the previous stage's
report is reviewed.

## Prerequisites and hard constraints

- **Physical GPU1 only.** `common.sh` refuses `GPU != 1` and forces
  `CUDA_VISIBLE_DEVICES=1`; the training command uses `--device cuda:0` inside that
  single visible GPU.  GPU0 is never used.
- Server environment (same as Run4): project `/home/yqwang/projects/TIER-CD`, tiercd
  Python `/home/yqwang/miniforge3/envs/tiercd/bin/python`, data root
  `/share_datasets/CD` (`SYSU-CD-256`), outputs `/home/yqwang/outputs/TIER-CD`,
  checkpoints `/share_datasets/yqwang/checkpoints/TIER-CD`.
- Only `SYSU` seed 42 is registered for the first screen.  Validation is used for
  model selection and diagnostics; **test is never accessed** by these scripts.
- The frozen prototype bank (k=16) is the only asset:
  `$CKPT_ROOT/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth`,
  sha256 `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`.
  Run5 has **no** Run4 center-statistics file and **no** router.  Only ICTPD v5
  arms (`I5`, `I5_SHUFFLE`, `I5_NOINTERV`, `I5_E5`) need the bank.
- Output layout:
  `$OUTPUT_ROOT/v1_tier/Run5_<ARM>_sysu_seed<SEED>_strict/SYSU-CD-256/`
  and the same relative path under `$CKPT_ROOT` for checkpoints.
  Training logs go to `$OUTPUT_ROOT/v1_tier/Run5_logs/<RUN>_train.log` (never
  inside the run directory before torchrun starts).

## Registered arms

| Stage | Arm | ictpd_mode | ecsr_mode | Gates |
|---|---|---|---|---|
| screen | `B` | off | off | baseline |
| screen | `P` | off | v4_point | performance (E4_POINT reuse) |
| screen | `R` | off | v5_region | performance, vs_control(P), six |
| module | `E5` | off | v5_full | performance, vs_control(P,R), six |
| module | `I5` | v5_full | v5_evidence | performance, vs_control(P,R), six |
| controls | `R_NOPROTECT` | off | v5_noprotect | ablation reference |
| controls | `E5_RANDOM` | off | v5_random | ablation reference |
| controls | `I5_SHUFFLE` | v5_shuffle | v5_evidence | ablation reference |
| controls | `I5_NOINTERV` | v5_no_interv | v5_evidence | ablation reference |
| joint | `I5_E5` | v5_full | v5_joint | performance, vs_control(E5,I5) with -0.10pp tolerance |

`seeds`, `cross` and `freeze` stages are placeholders (`arms: []`, `pending: true`):
seed-confirmation arms and cross-dataset runs are only defined after the earlier
stage results exist.  `I5_E5` is registered for the joint group (E5 replays plus
I5 evidence weights on all three views) but is not approved.

Gate definitions (`gate_spec` in `Run5_plan.json`):

- `performance`: best-val F1 ≥ baseline B + 0.50 pp, IoU positive, Tail20 ≥ B − 0.30 pp.
- `vs_control`: F1 ≥ the strongest listed control + 0.20 pp.  `I5_E5` overrides
  this with `vs_control_pp: -0.1` because the spec allows a 0.10 pp tolerance
  against the stronger single branch.
- `delivery_six_metrics_all_positive`: all six unrounded deltas vs B
  (Precision, Recall, F1, IoU, OA, Kappa) > 0.
- Metrics are always recomputed from all TP/FP/FN/TN counts.
- `mechanism_requirements`: E5 (and the joint arm) must beat `E5_RANDOM` and
  reduce both FP and FN relative to R; I5 must beat `I5_SHUFFLE` and
  `I5_NOINTERV`, and must not worsen either photometric perturbation direction;
  R must beat `R_NOPROTECT`.  The `controls` stage only requires the controls
  belonging to branches that actually passed the `module` stage.
- `stop_rule`: if R's best F1 is at least 0.30 pp below P while both R's FP and
  FN increase, E5 and I5 are flagged paused in the report.  Per the Run5 spec
  this triggers manual review before using R as a base; stage approval in the
  plan is still required.
- `confirmation` (seeds stage): every required candidate is compared with B on
  seeds 42/43/44; the mean paired ΔF1 must be ≥ +0.50 pp and at least two of
  the three seeds must be positive.  Seeds entries have the form
  `{"arm": "B" | "<candidate>", "seed": 43 | 44, "run": "Run5_<ARM>_sysu_seed<SEED>_strict"}`
  (`run` optional; modes are inherited from the base arm; seed 42 is pulled
  from the screen/module stage and must not be listed again).

## Training schedule registered in the plan

`--impl-version 5 --version v1_tier --router-mode off --innovation-policy pulse
--innovation-start 5 --innovation-ramp 5 --innovation-decay-start 30
--innovation-end 60 --ictpd-weight 0.0 --ecsr-weight 0.05
--ecsr-student-start 5 --ictpd-student-start 5 --evidence-start 10`.

The student auxiliary coefficient rises linearly from epoch 5 to 0.05 at epoch 10,
decays from epoch 30 and reaches zero at epoch 60.  `B` has weights 0.  For I5 the
teacher evidence weights only enter the region loss from 0-based epoch 10
(`evidence_start`); earlier epochs use equal weights.  `train_one.sh` also saves
diagnostic checkpoints at epochs 10, 30 and 59
(`diagnostic_epoch_010/030/059.pth`); `diagnose_one.sh` diagnoses best, last and
any of those files it finds.

## Files

- `common.sh` — paths, GPU1 policy, arm table (`arm_config`), frozen bank,
  stage-approval and lock helpers.
- `prepare_assets.sh` — verify the frozen bank (offline; never overwrites it; no
  center stats).
- `train_one.sh <ARM> [SEED=42] [DATASET=SYSU]` — one arm; refuses to start
  unless that arm+seed exists in an approved plan stage and the arm's
  registered modes match the plan; `RESUME=none` default refuses an existing
  run dir, `RESUME=auto` resumes.  Does not take the GPU1 lock itself; the
  driver/queue does.
- `train_screen.sh` — manual serial driver for one stage (`STAGE=screen` default);
  requires `APPROVED=1` and `plan.stages.<stage>.approved == true`; per arm
  train then diagnose, then summarize; fails fast and logs failures to
  `$OUTPUT_ROOT/v1_tier/Run5_logs/Run5_<stage>_failures.log`.
- `diagnose_one.sh <ARM> [SEED=42]` — requires the same approval/plan match as
  `train_one.sh`; runs `tools/diagnose_v5.py` on the val subset (256 pairs,
  seed 42) for best/last and diagnostic epochs; writes
  `diagnostics_val_{best,last,epoch_010,...}.json` inside the run dir.
- `summarize.sh` — emits `$OUTPUT_ROOT/v1_tier/Run5_<STAGE>_report.json` and a
  compact `candidate_next_stage` line.  `STAGE=screen` default.
- `queue_gpu1.sh` — background (or `BACKGROUND=0` foreground) wrapper around
  `tools/queue_run5.py run`; requires `APPROVED=1` and an approved stage (the
  queue also requires every stage listed in that stage's `requires` to be
  approved); takes the shared GPU1 flock; waits for free memory on GPU1.
  Ready tasks at the same dependency level run concurrently up to
  `MAX_PARALLEL` (default 4; forwarded as `--max-parallel`), each train arm
  gets its own torchrun master port (29701 + arm index) and child `MASTER_PORT`.
- `wait_then_queue_gpu1.sh` — one-shot waiter that holds the Run5 queue behind the
  CASA-CD DualStream Run5 pipeline on GPU1: waits until its PID exits, verifies
  GPU1 is idle (`WAIT_GPU_IDLE_MIB`, default 30000 MiB) and then runs
  `queue_gpu1.sh` with `APPROVED=1` for `STAGE=screen`.
- `README.md` — this file.

## Local validation (no GPU, no server)

```bash
# Unit/regression tests on CPU (includes domain/evidence/queue/summarize tests)
python -m pytest tests -q

# Synthetic end-to-end smoke on CPU (no server, no dataset, no bank required)
python tools/smoke_run5.py --skip-train --device cpu --project-root .
```

`tools/smoke_run5.py` validates plan schema/gpu/schedule/modes, script/tool
presence, CLI flags, and runs every registered arm on a synthetic CPU batch with
both eval and training forwards plus a backward pass.  It does not train.

## Planned server usage (only after explicit approval)

1. Review `Run5_plan.json`, then set the relevant stage `"approved": true`
   (initially `screen`).  Approve one stage at a time.
2. `bash train_scripts/v1_tier/Run5/prepare_assets.sh --check-only`
   (bank must match the frozen sha).
3. Dry-run the queue first:
   `python tools/queue_run5.py run --plan docs/experiments/v1_tier/Run5_plan.json --stage screen --dry-run`
4. Launch the parallel GPU1 queue (still requires `APPROVED=1`; independent
   arms run concurrently up to `MAX_PARALLEL=4`):
   `APPROVED=1 bash train_scripts/v1_tier/Run5/queue_gpu1.sh`
   (`STAGE=screen`, `SEED=42`; status/reset commands are printed by the wrapper).
   To queue behind the existing GPU1 CASA Run5 pipeline (8 experiments), launch
   instead:
   `STAGE=screen APPROVED=1 bash train_scripts/v1_tier/Run5/wait_then_queue_gpu1.sh`
   (defaults: `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/pipeline.pid`
   and `pipeline_status.json`; log `/tmp/v1_run5_wait.log`).
5. Inspect `$OUTPUT_ROOT/v1_tier/Run5_<stage>_report.json` and the diagnostics
   before approving `module`, then `controls`, then defining `seeds` etc.
6. Only after the joint stage passes: define cross-dataset arms and the freeze
   stage; test is accessed only after a frozen candidate exists.

Manual single-arm form (does not require the queue):
`RESUME=none bash train_scripts/v1_tier/Run5/train_one.sh E5 42` (only after the
`module` stage is approved in `Run5_plan.json`; the script enforces this)
followed by `bash train_scripts/v1_tier/Run5/diagnose_one.sh E5 42`.
This bypasses the queue wrapper and the `APPROVED=1` shell gate, but not the
plan-stage approval check inside the scripts.

## Run5 vs Run4 changes relevant to these scripts

- No router (`--router-mode off` is mandatory under impl-version 5); no Run4
  center-statistics file is read or passed.
- New modes: `v5_region`, `v5_noprotect`, `v5_evidence`, `v5_full`, `v5_random`,
  `v5_joint` (ECSR) and `v5_full`, `v5_no_interv`, `v5_shuffle` (ICTPD).
- `diagnose_v5.py` additionally records same-image pixel transitions, error-type
  groups, threshold sweep and fixed ±20% local-difference / photometric
  perturbations; report schema `run5-screen-report-1`.
- Queue waits on GPU1 memory before each task, continues remaining arms after a
  failure (exit code 5 if any task failed), and always ends with summarize.
