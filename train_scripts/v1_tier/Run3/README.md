# Run3 scripts (TIER-CD, v1_tier, strict protocol, GPU1 only)

Run3 trains the pre-registered innovation arms with the frozen C1 recipe
(`epochs=200, batch=16, crop=256, workers=8, eval_workers=4, eval_batch=8,
lr=1e-4, aux_lr=3e-4, wd=5e-4, warmup=5, min_lr=1e-6, clip=1.0, eval_every=1,
tfm_mode=diff_mean, aug=basic, loss=hinge, lovasz=2.0, protocol=strict`) plus
`--impl-version 3` and the Run3 flags (`--router-mode`, `--ictpd-mode`,
`--ecsr-mode`, `--ictpd-weight`, `--ecsr-weight`, `--innovation-policy pulse`,
`--innovation-start 5 --innovation-ramp 5 --innovation-decay-start 30
--innovation-end 60 --ecsr-student-start 10`, `--save-diagnostic-epochs
10,30,59`, bank flags for bank modes). No legacy flags are passed (no
`--protocol test-as-val`, no deep supervision, no joint-encode/sync-bn, no
cutmix, no strong augmentation).

All scripts source `common.sh`: `set -euo pipefail`, server paths, arm table,
GPU1-only guard, conda env `tiercd`, locks and plan gates. Files are LF, no BOM.

## Server paths

| Variable | Value |
| --- | --- |
| `ROOT` | `/home/yqwang/projects/TIER-CD` |
| `OUTROOT` | `/home/yqwang/outputs/TIER-CD` |
| `CKROOT` | `/share_datasets/yqwang/checkpoints/TIER-CD` |
| `DATAROOT` | `/share_datasets/CD` |
| encoder weights | `/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth` |
| bank asset | `${CKROOT}/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth` |
| conda | `source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd` |

Verified Run2 SYSU train-split bank sha256 (reused unchanged; from Run2
configs/audit, not refit): `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`.
`prepare_bank.sh` also verifies the bank `meta` (`dataset=SYSU-CD-256`,
`split=train`, `k=16`, `temperature=0.1`, `algorithm_version=ictpd-bank-v1`,
`seed=2026`, `train_list_sha256` against the current SYSU `list/train.txt`,
`encoder_weights_sha256` against the encoder file, finite non-zero rows of
`bank2 (16,32)` and `bank3 (16,96)`), and supports `--expected-sha`,
`--sha-file`, `--check-only` (default). It refuses `--build/--force/--refit/
--overwrite` and never writes/fits the bank. Non-SYSU datasets currently have
no bank asset; bank arms for them are refused until a verified asset exists.

## GPU1-only policy and locks

- Physical GPU 1 only. `common.sh` rejects `GPUS` other than 1/unset and
  `CUDA_VISIBLE_DEVICES` other than `1`/unset (so `CUDA_VISIBLE_DEVICES=0`
  fails) and exports `GPUS=1 CUDA_VISIBLE_DEVICES=1`. Scripts also verify
  `nvidia-smi -i 1` exists (override `RUN3_SKIP_GPU_CHECK=1` only for local
  dry checks). GPU0 is never used or queried.
- Manual scripts take an exclusive flock on GPU1 (`$TIERCD_LOCK_DIR/gpu1.lock`,
  default `~/.cache/tiercd-locks`). Every train/diagnose invocation also takes
  an exclusive per-run lock (`run_<RUN>.lock`), preventing duplicate training
  or diagnosis of the same run name.
- `QUEUE_ALLOW_CONCURRENT=1` is NOT a general bypass: `lock_gpu` accepts it
  only when `TIERCD_QUEUE_DIR` and `TIERCD_QUEUE_TASK` are set by the single
  queue controller (`tools/queue_gpu1.py`), which holds the shared GPU1 lock
  and schedules memory itself. Any manual process setting
  `QUEUE_ALLOW_CONCURRENT=1` without those variables is refused.
- `flock` requires a filesystem supporting it (ext4/tmpfs; avoid NFS).

## Arm table

| ARM | router | ictpd | ecsr | ictpd_w | ecsr_w | bank |
| --- | --- | --- | --- | --- | --- | --- |
| `B` | off | off | off | 0 | 0 | no |
| `I3_ARCH` | v3 | off | off | 0 | 0 | no |
| `I3` | v3 | v3_full | off | 0.10 | 0 | yes |
| `I3_NOPRED` | v3 | v3_no_pred | off | 0.10 | 0 | no |
| `I3_NOINTERV` | v3 | v3_no_interv | off | 0.10 | 0 | yes |
| `I3_MATCH` | v3 | v3_match | off | 0.10 | 0 | yes |
| `E3_WEIGHT` | off | off | v3_weight | 0 | 0.10 | no |
| `E3` | off | off | v3_full | 0 | 0.10 | no |
| `E3_NOCF` | off | off | v3_nocf | 0 | 0.10 | no |
| `E3_MATCH` | off | off | v3_match | 0 | 0.10 | no |
| `IE3` | v3 | v3_full | v3_full | 0.10 | 0.10 | yes |

Run names: `Run3_<ARM>_<dataset lowercase>_seed<seed>_strict`; canonical
datasets `SYSU-CD-256`, `LEVIR-CD-256`, `WHU-CD-256`, `CDD-CD-256`. Scripts
accept short keys (`SYSU`, `LEVIR`, `WHU`, `CDD`) or canonical names.
Unknown ARM is refused. Seed-repeat arms just use another seed argument.

Outputs: `${OUTROOT}/v1_tier/<RUN>/<canonical>/` (config.json, train_log.csv,
summary.json, val_metrics.json, diagnostics JSONs, test_metrics.json).
Checkpoints: `${CKROOT}/v1_tier/<RUN>/<canonical>/` (`last.pth`, best
`<canonical>_best_F1=<f>.pth`, `periodic/<epoch>.pth`). Reports:
`docs/experiments/v1_tier/Run3_<stage>_report.json` (or `--report-dir`).
Screen failure log: `${OUTROOT}/_reports/v1_tier/Run3_screen_failures.log`.
Smoke: `${OUTROOT}/_smoke/v1_tier/Run3_<UTC ts>/smoke_report.json`.
Queue: `${OUTROOT}/_queue/Run3/` (`state.json`, `jobs.tsv`, `controller.log`,
`logs/<task>.log`, `peak_estimates.json`, `peak_probe.json`). Quarantined
diagnostic stubs: `${OUTROOT}/v1_tier/<RUN>/<canonical>/Run3_artifacts/quarantine/`
(never deleted). Freeze manifest: `docs/experiments/v1_tier/Run3_freeze.json`.
Pre-registration: `docs/experiments/v1_tier/Run3_plan.json`.

## Plan approval gates

Every training/diagnosis call requires the run to be listed in an approved
stage of `Run3_plan.json` (`common.sh:run_approved_stage` / `gate_train_run`).
For non-screen stages (`controls`, `seeds`, `joint`, `cross`) the script also
runs `python tools/summarize_v3_val.py --plan <plan> --check-run <run>` so the
evidence/prerequisite gates must pass. Stage drivers (`train_screen.sh`,
`train_confirm.sh`, `train_all.sh`, `freeze.sh`) additionally require
`APPROVED=1` and the stage's `approved: true` (and for non-screen stages,
non-empty `evidence`). `freeze.sh` requires `plan.freeze.approved: true`.
`test_one.sh`/`test_all.sh` require the frozen manifest; `test_all.sh` also
requires `APPROVED=1`. Refusals print a clear message and exit nonzero
(`7` for plan/stage/manifest gate refusals). Controls, seed repeats, joint,
cross-dataset and freeze are unapproved until the lead approves them in the
plan; nothing here enables them automatically.

## Scripts

- `prepare_bank.sh [DATASET] [--check-only] [--expected-sha SHA] [--sha-file PATH]`
  Verifies the existing SYSU bank asset; prints path, sha256 and meta; exits
  nonzero on any mismatch; never modifies the asset.
- `smoke.sh` Runs CPU `pytest tests/test_innovations_v3*.py tests/test_tools_v3.py`
  and `python tools/smoke_run3.py --out-dir <ts dir>` on GPU1; report path
  printed; exits nonzero on failure (report still written). Takes run lock
  `Run3_smoke` and exclusive GPU1 lock.
- `tools/smoke_run3.py [--out-dir DIR] [--local] [--peak] [--output PATH]`
  CPU/GPU1 smoke report `smoke_report.json` under
  `${OUTROOT}/_smoke/v1_tier/Run3_<ts>` (or `--out-dir`; `--local` defaults to
  `.tmp/smoke_run3` and skips GPU requirements). `--peak` runs batch16/crop256
  forward+backward for B, E3_WEIGHT, I3_ARCH, I3, E3 on the visible GPU and
  writes `peak_probe.json` with `peak_alloc_mb`/`peak_reserved_mb`. Refuses
  `CUDA_VISIBLE_DEVICES` containing 0. Exit nonzero on required failures.
- `train_one.sh <ARM> <DATASET> <SEED>` (`RESUME=none|auto`, default `none`)
  Refuses unknown arm, unapproved run, output/ckpt dirs that are non-empty
  when `RESUME=none` (or missing `last.pth` + `config.json` + `train_log.csv`
  when `RESUME=auto`). Never deletes anything. Verifies bank for bank arms,
  takes per-run + GPU1 locks, logs `[run] start ...` and `exec`s
  `torchrun --nproc_per_node=1 --master_port "$PORT" -- models/train.py ...`
  on physical GPU1. `PORT` default 29731 (set a free port when running
  multiple queue jobs simultaneously). train.py logs `[run] end` and
  `[mem] peak_alloc_mb=... peak_reserved_mb=...`; stdout goes to the queue
  task log when queue-launched. Missing/incomplete runs exit nonzero.
- `diagnose_one.sh <ARM> <DATASET> <SEED> [best|last|epoch010|epoch030|epoch059|all] [--full-epoch N]`
  Validates checkpoint existence (`last.pth` or best checkpoint discovered via
  `summary.json.best_checkpoint` / stdout `BEST_CKPT=`), refuses `_smoke`
  paths, requires the run to be listed in an approved stage, takes per-run +
  GPU1 locks, and runs `python tools/diagnose_v3.py --checkpoint ... --dataset
  <canonical> --run <RUN> --split val ... --output .../diagnostics_val_<kind>.json`
  on GPU1. `all` runs the five kinds; `epoch059` is the only one that runs
  `--full-epoch 59` by default. Existing diagnostics are not overwritten unless
  `DIAG_OVERWRITE=1` (old file kept as `.prev_<timestamp>.json`).
- `train_screen.sh` Requires `APPROVED=1` + `screen.approved=true`; loops
  `B, I3_ARCH, E3_WEIGHT, I3, E3` (SYSU seed42): `train_one.sh`, then
  `diagnose_one.sh` for best,last,epoch010,epoch030,epoch059. Per-arm failures
  are appended to `Run3_screen_failures.log` and the loop continues with the
  remaining independent arms; at the end it runs
  `python tools/summarize_v3_val.py --stage screen --output-root "$OUTROOT"
  --plan "$PLAN" --report "$REPORT_DIR/Run3_screen_report.json"` and exits
  nonzero if anything failed. Never runs unapproved arms. Prefer the queue
  controller for scheduled execution.
- `train_confirm.sh <controls|seeds|joint>` Requires `APPROVED=1`, the stage
  approved with evidence, and runs only the pending runs emitted by
  `python tools/summarize_v3_val.py --plan "$PLAN" --emit-stage <stage>`
  (`arm<TAB>dataset_key<TAB>seed`), each followed by `diagnose_one.sh ... all`,
  then emits `Run3_<stage>_report.json`.
- `train_all.sh` Same for the approved `cross` stage (serial; requires
  `APPROVED=1` and `cross.approved=true` with evidence), emits
  `Run3_cross_report.json`.
- `freeze.sh` Requires `APPROVED=1` and `plan.freeze.approved=true`; calls
  `python tools/build_v3_freeze.py --plan "$PLAN" --manifest "$MANIFEST"
  --output-root "$OUTROOT" --ckpt-root "$CKROOT" --data-root "$DATAROOT"
  --apply`. The tool validates stages, evidence and checkpoints; refuses
  unapproved freeze.
- `test_one.sh <RUN> <DATASET> <CKPT> <SHA256>` Refuses missing manifest,
  `_smoke` paths, non-frozen/mismatched entries
  (`build_v3_freeze.py --check-entry "$RUN" "$DATASET" "$CKPT" "$SHA256"` and
  `sha256sum -c`). If `test_metrics.json` already exists it is validated via
  `--check-test` instead of overwritten; a leftover `.pending.json` is kept
  and refused. Otherwise runs `python models/test.py --dataset "$ds" --version
  v1_tier --checkpoint "$ck" --split test --data-root "$DATAROOT"
  --eval-batch-size 8 --workers 4 --crop-size 256 --verify-deploy --output
  <tmp>`, validates via `--check-test`, then atomically moves to
  `test_metrics.json` and attaches it with `--check-test ... --apply`. Takes
  per-run + GPU1 locks.
- `test_all.sh` Requires `APPROVED=1`, a frozen `Run3_freeze.json`
  (`status=frozen`, `protocol=strict`, `round=Run3`, non-empty `checkpoints`),
  and calls `test_one.sh` for each manifest entry.
- `queue_gpu1.sh` Requires `GPUS=1`/unset, `APPROVED=1`,
  `screen.approved=true`; exports `CUDA_VISIBLE_DEVICES=1` (via common.sh) and
  runs `python tools/queue_gpu1.py --queue-dir ${QUEUE_DIR:-$OUTROOT/_queue/Run3}
  --output-root "$OUTROOT/v1_tier" --plan "$PLAN" --max-jobs ${MAX_JOBS:-2}
  --poll-seconds ${POLL_SECONDS:-60} --sample-seconds ${SAMPLE_SECONDS:-45}
  --gpu 1 --report-dir "$REPORT_DIR" "$@"`.

## Queue controller (`tools/queue_gpu1.py`)

Single controller only: exclusive non-blocking flock on
`<queue-dir>/controller.lock`; a second controller exits 1 with a message. It
also holds a shared GPU1 lock so manual scripts are refused while the queue is
running. GPU1 only (`--gpu 1` fixed; verifies `nvidia-smi -i 1`; refuses if
`CUDA_VISIBLE_DEVICES` is not `1` or unset). Never kills processes it did not
launch; never touches GPU0. SIGTERM/SIGINT stops launching new tasks, waits for
running children, and exits.

Task schedule (priority order):

1. `run2_diag` (priority 10): completes the missing Run2 screen diagnostics
   for B/I2/E2 (best+last) using `tools/diagnose_v2.py` (val split) on GPU1,
   locating checkpoints via each run's `summary.json` (`best_checkpoint`) or
   `last.pth` in the Run2 ckpt dir. Existing invalid diagnostics (including the
   692 B error stub) are quarantined to
   `Run2_artifacts/quarantine/diagnostics_val_<kind>_stub_<size>B.json` (never
   deleted) and regenerated; valid ones (per `validate_diagnostics_file`) are
   skipped. Once all six are valid it emits
   `Run2_screen_report.json` via `summarize_v2_val.py --stage screen
   --output-root ... --plan <Run2_plan.json> --report <report-dir>/...`;
   done only if the report exists.
2. `run3_smoke` (priority 20): runs `bash train_scripts/v1_tier/Run3/smoke.sh`;
   done when it exits 0 and a `smoke_report.json` exists under the smoke dir.
3. `run3_peak` (priority 30, depends on smoke): `python tools/smoke_run3.py
   --peak --output <queue-dir>/peak_probe.json`; reads observed
   `peak_alloc_mb`/`peak_reserved_mb` to update `peak_estimates.json`.
4. Screen arms `B, I3_ARCH, E3_WEIGHT, I3, E3` SYSU seed42 (priority 40,
   depend on smoke). Each arm task is executed through an internal worker
   (`queue_gpu1.py --internal-task arm ...`) that validates state via
   `tools/summarize_v3_val.py` (`validate_run`, `validate_diagnostics_file`):
   skips training if the run is complete (summary.json complete/200 epochs,
   best ckpt + last.pth exist); resumes interrupted valid state with
   `RESUME=auto` only when `last.pth` + `config.json` + `train_log.csv` are
   present; otherwise refuses non-empty outputs (no deletion). Runs `bash
   train_one.sh <ARM> SYSU-CD 42` then `diagnose_one.sh` best and last (skips
   already-valid files; quarantines stale `.pending.json`), requiring both
   valid diagnostics. Retries only for arm tasks with bounded attempts
   (`--max-attempts`, default 3 = initial + 2 auto-resume attempts); then
   `failed`. No infinite retries.
5. `run3_screen_report` (priority 100; runs once arm tasks reach terminal
   states, or is skipped with a reason recorded when it cannot be produced):
   `python tools/summarize_v3_val.py --stage screen --output-root "$OUTROOT"
   --plan "$PLAN" --report "$REPORT_DIR/Run3_screen_report.json"`.

GPU1 memory gate: after the controller samples
`nvidia-smi -i 1 --query-gpu=memory.total,memory.used,memory.free
--format=csv,noheader,nounits`, it requires two consecutive samples at least
`--sample-seconds` apart (default 45s; poll 60s) that are consistent
(`max(512, ceil(0.05*total))` MiB tolerance) before launching a new task. The
effective free memory must satisfy
`free_mib >= ceil(1.25 * expected_peak_mib) + reserve_mib`, where
`reserve_mib = max(4096, ceil(0.10 * total_mem_mib))`. For already-running
queue tasks, the controller measures actual GPU memory via
`nvidia-smi --query-compute-apps=pid,used_memory` over each task's process
tree; if measurements are unavailable it reserves that task's full expected
peak, otherwise it reserves only the remaining headroom
`max(0, expected_peak - measured)` (so tasks ramping toward their peak are not
double-counted past their expected peak). `--max-jobs` (default 2) caps
concurrent tasks, but the memory gate normally limits concurrency to 1 on a
shared GPU. Peak estimates (`peak_estimates.json`) start conservative:
B/I3_ARCH/E3_WEIGHT 4096 MiB, other arms 6144 MiB, run2_diag/smoke/peak
4096 MiB, report 512 MiB; observed peaks from `smoke_run3.py --peak`,
`summary.json` or training logs update the stored max.

State and logs: `<queue-dir>/state.json` (atomic writes), `jobs.tsv`, and
`logs/<task>.log`; controller decisions go to `controller.log` (and stdout).
Task statuses: `pending`, `running`, `done`, `failed`, `skipped`. Tasks that
remain blocked at controller exit are marked `skipped`. Children get
`CUDA_VISIBLE_DEVICES=1`, `GPUS=1`, `QUEUE_ALLOW_CONCURRENT=1`,
`TIERCD_QUEUE_DIR`, `TIERCD_QUEUE_TASK`, `PYTHONUNBUFFERED=1`, and the queue
dir for per-task state; each child is started in its own session. Running
children are re-attached after controller restart by PID; dead re-attached arm
tasks go back to pending with `RESUME=auto` only if resumable, else failed.
Only tasks launched by the queue are ever killed. The controller exits 0 when
all tasks are terminal and none failed/skipped, 1 on failures/skips or lock
busy, 2 on configuration/validation errors.

Unit/dry checks (no GPU needed): `python tools/queue_gpu1.py --self-test`
(parsing, dataset/run naming, memory math, sample consistency, selection
order/MAX_JOBS, pid tree, plan validation, readiness, peak store, stub
quarantine, atomic state).  The scheduler core (`decide_starts` and helpers)
is a pure function and is exercised with synthetic `free_mib` values by
`--self-test`; no GPU sampling is needed locally.

## Expected screen execution order

1. `bash train_scripts/v1_tier/Run3/prepare_bank.sh SYSU --check-only`
2. `APPROVED=1 bash train_scripts/v1_tier/Run3/smoke.sh`
3. Queue: `APPROVED=1 bash train_scripts/v1_tier/Run3/queue_gpu1.sh`
   (runs run2_diag, smoke, peak, then the five screen arms as GPU1 permits,
   then the screen report). Alternatively manual:
   `APPROVED=1 bash train_scripts/v1_tier/Run3/train_screen.sh` (serial).
4. Later stages only after the lead approves them in the plan:
   `APPROVED=1 bash train_scripts/v1_tier/Run3/train_confirm.sh controls`
   (then `seeds`, `joint`), `APPROVED=1 bash .../train_all.sh` (cross),
   `APPROVED=1 bash .../freeze.sh`, `APPROVED=1 bash .../test_all.sh`.

## Server notes

- Local Windows repo has no GPU/CUDA and no `/share_datasets`; scripts were
  checked locally with Git Bash (`bash -n`), `py_compile`, `smoke_run3.py
  --local`, and `queue_gpu1.py --self-test`.
- After upload to the server, make scripts executable:
  `chmod +x /home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run3/*.sh`.
- Ensure `tools/smoke_run3.py` and `tools/queue_gpu1.py` are uploaded and the
  `tiercd` conda env has torch, torchvision, fvcore (for FLOPs reporting;
  smoke still passes params checks without it), and pytest (tests import).
- Tools used by the scripts must exist on the server at the same repo revision:
  `tools/summarize_v3_val.py`, `tools/diagnose_v3.py`,
  `tools/build_v3_freeze.py`, `tools/summarize_v2_val.py`,
  `tools/diagnose_v2.py`, `models/train.py` (with the Run3 flags),
  `models/test.py` (`--verify-deploy`, `--split test`).
- `flock` is required; keep `TIERCD_LOCK_DIR` on local ext4/tmpfs if
  `$HOME` is on NFS.
- Server GPU1 is shared with other users (~5 GB free in recent checks); the
  controller's memory gate may legitimately leave tasks pending/waiting until
  enough free memory is consistently observed. Do not lower the reserve or
  bypass the gate manually.
- Queue logs: `<queue-dir>/logs/<task>.log`; controller log:
  `<queue-dir>/controller.log`; task state: `<queue-dir>/state.json`;
  peak observations: `<queue-dir>/peak_probe.json` and
  `peak_estimates.json`.
- Gate refusals exit 7; GPU policy/lock issues exit 2/5/6; missing bank exits
  4; untrained/incomplete run exits nonzero from tools.
