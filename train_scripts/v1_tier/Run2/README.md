# v1_tier Run2 entrypoints

Shell entrypoints for the `v1_tier` Run2 protocol (strict, single GPU, 200 epochs,
batch 16, crop 256) described in
`docs/已归档的想法和快照/v1_tier/TIER-CD_v1_tier_Run2_Audit_and_Iteration.md` (sections 6-9).
All scripts source `common.sh`, use the `tiercd` conda env, operate in
`/home/yqwang/projects/TIER-CD`, and only support canonical dataset aliases
`LEVIR | WHU | SYSU | CDD`.

## Fixed constraints

- Single GPU: `GPUS` must be one non-negative integer (default `0`) and is
  exported as `CUDA_VISIBLE_DEVICES`. `PORT` defaults to `29681`.
- `common.sh`'s `lock_gpu` takes an exclusive `flock` on
  `$HOME/.cache/tiercd-locks/gpu${GPUS}.lock` and exits non-zero on conflict.
  It only coordinates cooperating Run2 scripts on the same host; it cannot
  reserve a card against other projects. Confirm with `nvidia-smi` that the
  card is idle before launching.
- Run names follow `Run2_<ARM>_<dataset lower>_seed<seed>_strict`. Formal seeds
  are 42, 43, 44 only. Outputs:
  - `/home/yqwang/outputs/TIER-CD/v1_tier/<RUN>/<canonical>/`
  - `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/<RUN>/<canonical>/`
- ICTPD bank asset (train split only, seed 2026, k=16, temperature=0.1,
  algorithm `ictpd-bank-v1`):
  `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/<canonical>/ictpd_bank_k16.pth`.
  `prepare_bank.sh` reuses and verifies an existing asset and never passes
  `--force`; a mismatching asset is a hard error.
- `train_one.sh` freezes the full Run2 recipe (`ictpd-weight .05`,
  `ecsr-weight .05`, pulse schedule start 5 / ramp 5 / decay-start 30 / end 60,
  `ecsr-student-start 10`). It refuses extra flags and refuses to overwrite an
  existing run unless `RESUME=auto`, which requires `last.pth`, `config.json`
  and `train_log.csv`. Only the pre-registered screen runs
  (`B/I2/E2` on `SYSU` seed 42) are allowed without a plan entry; every other
  run must be approved in `Run2_plan.json` and pass
  `summarize_v2_val.py --check-run`.
- Arms: `B`, `I2`, `E2`, `IE2`, `I1P`, `E1P`, `I2_NOPRED`, `I2_NOINTERV`,
  `I2_MATCH`, `E2_WEIGHT`, `E2_NOCF`, `E2_MATCH`. Mode mapping is in
  `common.sh::arm_modes`.

## Commands (server)

Run from the repository root; all `.sh` files are LF and invoked with `bash`:

```bash
cd /home/yqwang/projects/TIER-CD
D=train_scripts/v1_tier/Run2
for f in "$D"/*.sh; do bash -n "$f" || exit; done

# Bank and smoke (no approval needed; smoke writes only under _smoke/)
GPUS=0 bash "$D/prepare_bank.sh" SYSU
GPUS=0 bash "$D/smoke.sh"

# Stage A: screen B/I2/E2 on SYSU seed 42 (requires explicit approval)
APPROVED=1 GPUS=0 bash "$D/train_screen.sh"

# Later stages: fill Run2_plan.json from val reports and set approved=true
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" controls
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" seeds
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" joint
APPROVED=1 GPUS=0 bash "$D/train_all.sh"

# Freeze (val-only manifest) and test (only frozen entries)
APPROVED=1 bash "$D/freeze.sh"
APPROVED=1 GPUS=0 bash "$D/test_all.sh"
```

For an interrupted screen, never rerun the whole loop over completed runs:
resume the single run with `RESUME=auto`, then run the missing
`diagnose_one.sh` calls and
`python tools/summarize_v2_val.py --stage screen --output-root ... --plan ...`.
`train_confirm.sh` / `train_all.sh` emit TSV (`arm, dataset, seed`) from the
approved plan and skip runs that already have complete results.

## Stage workflow and gates

1. `smoke.sh` must pass on the server (all modes, schedules, resume, bank
   checks, real-data BF16 batches). Run1 val diagnostics are done separately.
2. **screen** (`SYSU`, seed 42): `B`, `I2`, `E2`, followed by best/last val
   diagnostics and a `Run2_screen_report.json` written by
   `summarize_v2_val.py`. Pre-registered gates: best val F1 delta vs B >= +0.5 pp,
   IoU same direction, tail20 delta >= -0.3 pp, plus the mechanism diagnostics
   of the audit spec sections 3.4 / 4.4.
3. **controls**: paired arms for a passing mechanism (`I2` vs `I1P`, `I2_MATCH`,
   `I2_NOINTERV`; `E2` vs `E1P`, `E2_MATCH`, `E2_NOCF`); requires >= +0.2 pp
   over each core ablation and over the old same-schedule arm.
4. **seeds**: SYSU seeds 43/44 for B and each passing arm; paired mean best
   val F1 delta >= +0.5 pp, >= 2/3 seeds positive, no seed below -0.5 pp,
   mean tail20 delta >= -0.3 pp. Existing B seed42 is reused.
5. **joint**: `IE2` on SYSU seed 42 only if both single mechanisms passed;
   then seeds 43/44 if the joint arm is not below max(I2, E2) - 0.1 pp and
   both mechanism diagnostics pass.
6. **cross**: seed 42 B + selected arms on LEVIR, WHU, CDD, only after the
   SYSU mechanism and seed gates pass. Any dataset drop > 0.5 pp must be
   reported, never hidden by changing the recipe.
7. **freeze**: `build_v2_freeze.py --plan ... --apply` writes
   `docs/experiments/v1_tier/Run2_freeze.json` (status `frozen`, protocol
   `strict`) only from runs explicitly registered in the approved plan with
   valid val evidence. Run without `--apply` first to review.
8. **test**: `test_all.sh` reads the frozen manifest; `test_one.sh` verifies
   the manifest entry and checkpoint SHA256, writes
   `test_metrics.pending.json` (kept for investigation if interrupted; a second
   run refuses while it exists), validates via `--check-test`, atomically
   moves to `test_metrics.json`, and records `final_test` with `--apply`.
   Already validated test JSON is reused, never recomputed.

## Approval rules

- `APPROVED=1` is required for `train_screen.sh`, `train_confirm.sh`,
  `train_all.sh`, `freeze.sh` and `test_all.sh`.
- The plan template `docs/experiments/v1_tier/Run2_plan.json` starts with all
  stages and `freeze` unapproved and empty except the pre-registered screen
  runs (`approved=false`, listed for reference only). Tools never set
  `approved=true`; the human reviewer fills in `runs` and `evidence` from the
  val reports and approves explicitly.
- Selection is validation-only. Test numbers must never be used to choose
  checkpoints, arms or schedules, and `_smoke` outputs never enter the
  formal reports.

See `docs/已归档的想法和快照/v1_tier/TIER-CD_v1_tier_Run2_Audit_and_Iteration.md` sections 7-9
for the full gate definitions, tool CLI contracts and execution checklist.
