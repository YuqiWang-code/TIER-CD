# TIER-CD Run4 (v1_tier) training / diagnostics shell + GPU1 queue

Run4 is the pre-registered, implementation-v4 screening round for `v1_tier` on
SYSU-CD-256 (`protocol=strict`). All commands in this directory run from the
repository root on the server (`/home/yqwang/projects/TIER-CD`) with the
`tiercd` conda environment.

## Hard rule: GPU 1 only

Run4 training and diagnostics use **physical GPU 1 only**:

- `CUDA_VISIBLE_DEVICES=1` is forced by `common.sh`; it refuses `GPU != 1` and
  refuses an incoming `CUDA_VISIBLE_DEVICES` other than `1`.
- Tools are passed `--device cuda:0`, i.e. the single visible logical GPU
  (physical GPU 1).
- GPU 0 is never used. If GPU 1 is busy, the queue **waits** for
  `memory.free >= 12000 MiB` (poll every 120 s) and never switches cards.
- `tools/queue_run4.py` refuses `--gpu != 1`; `train_one.sh`/`diagnose_one.sh`
  refuse `GPU != 1`.

## Arms and flags

Arm → (`--router-mode`, `--ictpd-mode`, `--ecsr-mode`, need bank, need stats)
as defined in `common.sh`:

| Arm | router | ictpd | ecsr | bank | stats |
|---|---|---|---|---|---|
| `B` | `off` | `off` | `off` | 0 | 0 |
| `A` | `v3` | `off` | `off` | 0 | 0 |
| `I4` | `v3` | `v4_full` | `off` | 1 | 1 |
| `E4_POINT` | `off` | `off` | `v4_point` | 0 | 0 |
| `E4` | `off` | `off` | `v4_full` | 0 | 0 |
| `I4_SIGN` (future control) | `v3` | `v4_sign` | `off` | 0 | 0 |
| `I4_NOINTERV` (future control) | `v3` | `v4_no_interv` | `off` | 1 | 1 |
| `E4_PAIR` (future control) | `off` | `off` | `v4_pair` | 0 | 0 |
| `A_E4` (future joint) | `v3` | `off` | `v4_full` | 0 | 0 |
| `I4_E4` (future joint) | `v3` | `v4_full` | `v4_full` | 1 | 1 |

Only the `screen` stage is approved in `docs/experiments/v1_tier/Run4_plan.json`
(arms in order: `B A I4 E4_POINT E4`, seed 42). Future/control arms require a
separate plan approval; the scripts refuse unapproved stages.

Common training flags (`train_one.sh`): `--impl-version 4 --dataset SYSU
--version v1_tier --protocol strict --tfm-mode diff_mean --batch-size 16
--epochs 200 --aug basic --loss-type hinge --lovasz-weight 2.0 --warmup-epochs 5
--clip-grad 1.0 --workers 8 --eval-workers 4 --eval-batch-size 8
--lr-backbone 1e-4 --lr-head 3e-4 --weight-decay 5e-4 --min-lr 1e-6
--eval-every 1 --innovation-policy pulse ...`.

Innovation schedule (from the plan): teacher start epoch 5, ramp 5 epochs
(5→10), decay start epoch 30, end epoch 60; `ictpd_weight=0.10`,
`ecsr_weight=0.05`; `ictpd_student_start=6` for v4 ICTPD arms (`5` otherwise),
`ecsr_student_start=5`.

## Frozen assets (train split only)

Server paths under `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/SYSU-CD-256/`:

- Bank: `ictpd_bank_k16.pth`
  sha256 `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`
  (already exists on the server; Run4 never fits or overwrites it).
- v4 center stats: `ictpd_v4_center_stats.json`
  sha256 `e30ba7af3857251f9a51f640e592bc2d7ebac723991a9e1ef887952290f5534a`
  (installed atomically from the repo copy
  `docs/experiments/v1_tier/Run4_ictpd_v4_center_stats.json` if missing).
  A differing existing stats file is only replaced with `FORCE=1`/`--force`.

Verify/install assets once before the screen (also checked by `train_one.sh`
for arms that need them):

```bash
bash train_scripts/v1_tier/Run4/prepare_assets.sh
# or only verify:
bash train_scripts/v1_tier/Run4/prepare_assets.sh --check-only
# explicit overwrite of a differing stats file:
FORCE=1 bash train_scripts/v1_tier/Run4/prepare_assets.sh
```

## Output layout

- Parent tier root: `/home/yqwang/outputs/TIER-CD` (passed as `--output-root` to
  `summarize_v4_val.py`/`diagnose_v4.py`; they append `v1_tier/<run>/SYSU-CD-256`).
- Run output dir:
  `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_<ARM>_sysu_seed42_strict/SYSU-CD-256`
- Checkpoint dir:
  `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/Run4_<ARM>_sysu_seed42_strict/SYSU-CD-256`
- Training console log (outside the run dir so `--resume none` stays valid):
  `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_logs/Run4_<ARM>_sysu_seed42_strict_train.log`
- Diagnostics: `<run_dir>/diagnostics_val_best.json` and
  `<run_dir>/diagnostics_val_last.json` (`schema=run4-diagnostics-1`).
- Screen report: `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_screen_report.json`.
- Queue state: `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_queue_state.json`.
- Per-task queue logs: `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_queue_logs/`
  (`train_<ARM>.log`, `diagnose_<ARM>_<best|last>.log`, `summarize_screen.log`).
- Controller launch log: `/tmp/v1_run4_screen_queue.log` (override with `LOG=...`).

`summary.json` is written with a non-empty `finished` field only when training
completes; diagnostics are val-only. The test split is never used (protocol
strict, `test_pending`), and no test-set evaluation is run in Run4 screen.

## Recommended: GPU1 queue (background)

```bash
APPROVED=1 bash train_scripts/v1_tier/Run4/queue_gpu1.sh
# optional overrides:
#   LOG=/tmp/v1_run4_screen_queue.log  STATE=...  LOG_DIR=...  MIN_FREE_MIB=12000  POLL_SECONDS=120
#   BACKGROUND=0 ...   # foreground (no setsid; logs to terminal)
#   ... --once         # trailing args go to queue_run4.py run (e.g. --once, --dry-run)
```

The wrapper checks `APPROVED=1`, verifies `Run4_plan.json` GPU=1 and
`stages.screen.approved == true`, takes a non-blocking `flock` on
`/tmp/tiercd_v1_gpu1.lock` (same lock used by manual `train_screen.sh`), then
launches:

```
tools/queue_run4.py run --plan <plan> --project-root <root> --output-root <out> \
  --ckpt-root <ckpt> --data-root /share_datasets/CD --stage screen --gpu 1 \
  --state <STATE> --log-dir <LOG_DIR> --python <tiercd python> --torchrun <tiercd torchrun> \
  --min-free-mib 12000 --poll-seconds 120
```

It prints `PID`, `LOG`, `STATE`, `LOG_DIR` and the status command. The process
is detached with `setsid nohup ... >> <LOG> 2>&1 < /dev/null &`.

Queue behaviour (`tools/queue_run4.py`):

- CLI:
  - `run` (options above; also `--max-attempts 2`, `--retry-delay-seconds 30`,
    `--base-master-port 29701`, `--once`, `--dry-run`)
  - `status --state PATH`
  - `reset-failed --state PATH`
- Task order (strictly sequential on GPU1):
  for each arm in plan order: `train:<ARM>` → `diagnose:<ARM>:best` →
  `diagnose:<ARM>:last`; then `summarize:screen`.
  Total tasks = `3 * len(arms) + 1` (one train + two diagnostics per arm + one
  summarize).
- Master port per arm: `29701 + arm_index` (screen uses 29701–29705).
- GPU1 wait: before each train/diagnose task the controller queries
  `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits`
  and requires GPU index 1 `memory.free >= --min-free-mib` (12000 MiB). If busy
  it logs `GPU1 busy ... waiting`, updates `state.updated_utc`, sleeps
  `--poll-seconds` (120 s) and retries indefinitely; it never switches to GPU 0.
- Retries: failed tasks are retried up to `--max-attempts` (default 2) with
  `--retry-delay-seconds` (default 30 s); `--once` disables automatic retries.
  Train retries after a failed attempt with existing run artifacts pass
  `RESUME=auto` (first attempt uses `RESUME=none` unless `RESUME` is set
  explicitly). If a train task ends failed, its two diagnose tasks are marked
  failed (dependency) and the next arm continues; summarize still runs at the
  end. Exit code is 0 only when all tasks are done.
- Validation after each task: train requires `<run_dir>/summary.json` with a
  non-empty `finished` key; diagnose requires `diagnostics_val_<kind>.json`
  with `schema == "run4-diagnostics-1"`; summarize requires a non-empty report.
- Interrupts: SIGINT/SIGTERM kills the active child process group, marks the
  active task failed (`interrupted ...`) and saves the state before exiting 130.
  Use `reset-failed` to re-queue it.
- Stale state: a `running` task whose child pid is no longer alive is recovered
  as `stale_pid` (retried if `attempts < max_attempts`, else failed).

State file JSON (`schema: "run4-queue-1"`) fields include:
`created_utc`, `updated_utc`, `stage`, `gpu` (must be 1), `plan_sha256`
(frozen; a changed plan refuses reuse of the state), `plan`, `dataset`,
`version`, `dataset_dir`, `project_root`, `output_root`, `ckpt_root`,
`data_root`, `log_dir`, `python`, `torchrun`, `summarize_report`, `status`
(`initialized|running|finished|finished_with_failures|stopped|error|reset_failed`),
`controller_pid`, `controller_argv`, `started_utc`, `finished_utc`,
`max_attempts`, `min_free_mib`, `poll_seconds`, `retry_delay_seconds`,
`base_master_port`, `error`, and `tasks`. Each task has `id`, `kind`
(`train|diagnose|summarize`), `arm`, `run`, optional `diag_kind`/`checkpoint`,
`status` (`pending|running|done|failed`), `attempts`, `pid`, `started_utc`,
`finished_utc`, `exit_code`, `log`, `error`, `retry_at` (epoch seconds, 0 when
none); summarize tasks also store `stdout_tail`.

Check progress / reset failures:

```bash
PY=/home/yqwang/miniforge3/envs/tiercd/bin/python
STATE=/home/yqwang/outputs/TIER-CD/v1_tier/Run4_queue_state.json
$PY tools/queue_run4.py status --state "$STATE"
$PY tools/queue_run4.py reset-failed --state "$STATE"
tail -f /tmp/v1_run4_screen_queue.log
tail -f /home/yqwang/outputs/TIER-CD/v1_tier/Run4_queue_logs/train_B.log
```

`reset-failed` resets tasks with `status=failed` to `pending` (`attempts=0`,
`error=None`, timestamps/exit_code cleared, `retry_at=0`) and leaves `done`
tasks untouched. Then launch the queue again with the same `STATE` (the plan
sha must match).

`--dry-run` prints the plan summary, task list and paths without creating the
state/log files or executing anything (allowed even if the stage is not
approved).

## Manual equivalent (no queue)

Requires `APPROVED=1` and the same plan checks; uses the same GPU1 lock and
runs sequentially with fail-fast (first failure is appended to
`$OUTPUT_ROOT/v1_tier/Run4_logs/Run4_screen_failures.log`):

```bash
APPROVED=1 bash train_scripts/v1_tier/Run4/train_screen.sh
```

Individual steps:

```bash
# one arm (SEED default 42, only DATASET=SYSU supported)
bash train_scripts/v1_tier/Run4/train_one.sh I4 42
# resume after interruption (requires last.pth + config.json + train_log.csv):
RESUME=auto bash train_scripts/v1_tier/Run4/train_one.sh I4 42
# best + last checkpoints on val split (CUDA_VISIBLE_DEVICES=1, --device cuda:0):
bash train_scripts/v1_tier/Run4/diagnose_one.sh I4 42
# report for the screen stage:
STAGE=screen bash train_scripts/v1_tier/Run4/summarize.sh
```

`train_one.sh` refuses a non-empty run/checkpoint directory unless
`RESUME=auto`, and MASTER_PORT defaults to 29701 (override with `MASTER_PORT`).
`diagnose_one.sh` resolves the best checkpoint from `summary.json`
(`best_checkpoint` / glob fallback) and the last checkpoint from
`last.pth` (`*_last*.pth` fallback).

## Gates and pre-registration

Pre-registered gates live in `docs/experiments/v1_tier/Run4_plan.json`
(`gate_spec`, per-arm `gates`, `stages.screen.gates`, and the six delivery
metrics pointer). Do not edit the plan to fit results; `summarize_v4_val.py`
emits the screen report and the `--emit-stage` candidate-next-stage JSON
(printed to stdout; also captured in the queue state `stdout_tail`). Decisions
about moving to controls/joint arms require a new explicit plan approval, not
a queue restart.

## Files

- `common.sh` — paths, conda/PYTHONPATH, GPU1-only enforcement, asset paths,
  arm table (`arm_config`), `expect_asset`, `require_stage_approved`,
  `lock_gpu1`.
- `prepare_assets.sh` — verify bank; verify/install v4 center stats atomically.
- `train_one.sh` — train one arm on GPU1 (`RESUME=none|auto`).
- `diagnose_one.sh` — diagnose best/last checkpoints on val only.
- `summarize.sh` — emit stage report (`--emit-stage`).
- `train_screen.sh` — manual serial screen driver (`APPROVED=1`).
- `queue_gpu1.sh` — background/foreground launcher for `tools/queue_run4.py`.
- `../../tools/queue_run4.py` — stdlib-only GPU1 queue controller.
