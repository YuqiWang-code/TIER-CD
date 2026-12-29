"""TIER-CD training entry point (Run0 defaults preserved; Run1 switches opt-in).

Launch (server, 2 GPUs):
    torchrun --nproc_per_node=2 --master_port=29501 models/train.py \\
        --dataset SYSU --version v0_baseline --run Run1_R0_sysu_seed42_strict \\
        --protocol strict --seed 42

protocol=test-as-val evaluates the test split every epoch and saves the best test
F1 (Run0 behaviour, optimistic). protocol=strict evaluates val every epoch, saves
the best val F1, and never touches test during training; run models/test.py once
on the frozen checkpoint for the final test metrics.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TIERBaseline, run7, run8, run10  # noqa: E402
from models.build import build_deploy_model, build_model  # noqa: E402
from models.complexity import model_complexity  # noqa: E402
from models.data import canonical_dataset  # noqa: E402
from models.engine import (  # noqa: E402
    build_loaders,
    build_optimizer,
    evaluate,
    get_world_size,
    is_main_process,
    load_checkpoint,
    remove_old_best,
    restore_rng,
    save_checkpoint,
    seed_everything,
    train_one_epoch,
)

DEFAULT_WEIGHTS = "/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth"
IMPL_VERSION = "run2-pulse-1"
IMPL_VERSIONS = {
    2: "run2-pulse-1", 3: "run3-router-1", 4: "run4-router-1",
    5: "run5-evidence-1", 6: "run6-evidence-1", 7: "run7-evidence-1", 8: "run8-evidence-2",
    9: "run9-evidence-1", 10: "run10-evidence-2",
}


def impl_version(args):
    value = getattr(args, "impl_version", None)
    if isinstance(value, str) and value in IMPL_VERSIONS.values():
        return value
    return IMPL_VERSIONS.get(impl_version_num(args), IMPL_VERSION)


def impl_version_num(args):
    value = getattr(args, "impl_version_num", None)
    if value is not None:
        return int(value)
    value = getattr(args, "impl_version", 2)
    if isinstance(value, str):
        for num, text in IMPL_VERSIONS.items():
            if text == value:
                return num
        try:
            return int(value)
        except ValueError:
            return 2
    return int(value)


BANK_K = 16
BANK_TEMPERATURE = 0.1
BANK_SEED = 2026
BANK_ALGORITHM_VERSION = "ictpd-bank-v1"
BANK_META_REQUIRED = (
    "dataset", "split", "train_list_sha256", "encoder_weights_sha256",
    "seed", "k", "temperature", "algorithm_version",
)

# v1_tier freezes the C1 recipe: these are not tunables inside the version.
V1_C1 = {
    "protocol": "strict",
    "loss_type": "hinge",
    "lovasz_weight": 2.0,
    "aug": "basic",
    "cutmix_prob": 0.0,
    "tfm_mode": "diff_mean",
    "deep_supervision": False,
    "joint_encode": False,
    "sync_bn": False,
    "batch_size": 16,
    "crop_size": 256,
    "epochs": 200,
}
V1_DEPLOY_PARAMS_M = 2.894018
V1_FLOPS_G = 1.062109184
V3_ROUTER_PARAMS = 8258  # 2 * EvidenceRouter: (2C*16+16+16+1) at C=96 and C=160
V3_DEPLOY_PARAMS_M = 2.894018 + V3_ROUTER_PARAMS / 1e6
V3_ROUTER_MACS = 4_476_928  # theoretical Conv1x1 MACs of both routers at 256x256 input
LEGACY_ICTPD_MODES = ("full", "no_pred", "no_interv")
LEGACY_ECSR_MODES = ("full", "no_cf", "weight")
V3_ICTPD_MODES = ("v3_full", "v3_no_pred", "v3_no_interv", "v3_match")
V3_ECSR_MODES = ("v3_full", "v3_weight", "v3_match", "v3_nocf")
V4_ICTPD_MODES = ("v4_full", "v4_no_interv", "v4_sign")
V4_ECSR_MODES = ("v4_full", "v4_point", "v4_pair")
V5_ICTPD_MODES = ("v5_full", "v5_no_interv", "v5_shuffle")
V5_ECSR_MODES = (
    "v5_region", "v5_noprotect", "v5_evidence", "v5_full", "v5_random", "v5_joint",
)
V6_ICTPD_MODES = ("v6_full",)
V6_ECSR_MODES = ("v6_full",)
ICTPD_V4_STATS_VERSION = "ictpd-v4-stats-1"
INNOV_CSV_FIELDS = [
    "ictpd_loss", "ecsr_loss", "innovation_ramp",
    "ictpd_pred", "ictpd_common", "ictpd_change", "ictpd_inv", "ictpd_surprise", "ictpd_reliability",
    "ictpd_cells_n", "ictpd_stable_cells_n",
    "ecsr_action", "ecsr_cf", "ecsr_kd", "ecsr_fixed_rate", "ecsr_damage_rate",
    "ecsr_fn_n", "ecsr_fp_n", "ecsr_add_n", "ecsr_remove_n", "ecsr_reliable_add_n",
    "ecsr_reliable_remove_n", "ecsr_correct_n", "ecsr_fixed_n", "ecsr_damaged_n",
]
V2_INNOV_FIELDS = [
    "i2_pred", "i2_common", "i2_rank", "i2_inv", "i2_evidence",
    "i2_stable_n", "i2_changed_n", "i2_gs_n", "i2_gc_n",
    "i2_excess_stable_sum", "i2_excess_changed_sum",
    "e2_teacher", "e2_cf", "e2_student",
    "e2_add_n", "e2_remove_n", "e2_acc_add_n", "e2_acc_remove_n",
    "e2_struct_fixed_n", "e2_fixed_n", "e2_damage_n",
    "e2_correct_n", "e2_correct_fg_n", "e2_correct_bg_n",
    "e2_damage_fg_n", "e2_damage_bg_n",
]
INNOV_CSV_FIELDS = INNOV_CSV_FIELDS + V2_INNOV_FIELDS
V3_INNOV_FIELDS = [
    "i3_route", "i3_partition", "i3_teacher", "i3_self_kl", "i3_cross_kl",
    "i3_w_mean", "i3_eff_w_stable", "i3_eff_w_changed",
    "i3_g_mean", "i3_g_abs_mean", "i3_route_sat",
    "i3_stable_n", "i3_changed_n", "i3_valid_n",
    "e3_student", "e3_teacher", "e3_l_add", "e3_l_remove",
    "e3_add_n", "e3_remove_n", "e3_sel_add_n", "e3_sel_remove_n",
    "e3_denom_add", "e3_denom_remove",
    "e3_cov_effective", "e3_cov_add", "e3_cov_remove",
    "e3_struct_coverage", "e3_struct_fixed_n",
    "e3_raw_precision", "e3_raw_precision_add", "e3_raw_precision_remove",
    "e3_raw_acc_n", "e3_raw_fixed_n", "e3_raw_acc_add_n", "e3_raw_acc_remove_n",
    "e3_net_gain", "e3_fg_damage", "e3_bg_damage", "e3_damage_n",
    "e3_sel_cov_add", "e3_sel_cov_remove",
    "e3_w_add_sum", "e3_w_remove_sum",
    "e3_cf", "e3_keep_edit", "e3_present_classes",
]
INNOV_CSV_FIELDS = INNOV_CSV_FIELDS + V3_INNOV_FIELDS
V4_INNOV_FIELDS = [
    "i4_route", "i4_pos_loss", "i4_neg_loss", "i4_pos_weight", "i4_neg_weight",
    "i4_pos_mass", "i4_neg_mass", "i4_pos_cells_n", "i4_neg_cells_n",
    "i4_g_pos_mean", "i4_g_neg_mean", "i4_g_mean", "i4_g_abs_mean",
    "i4_g_positive_fraction", "i4_teacher",
    "e4_student", "e4_l_add", "e4_l_remove", "e4_add_n", "e4_remove_n",
    "e4_pair_add_n", "e4_pair_remove_n", "e4_point_add_n", "e4_point_remove_n",
    "e4_no_neighbor_add_n", "e4_no_neighbor_remove_n", "e4_u_gt0_n", "e4_u_le0_n",
    "e4_pair_selected_frac", "e4_fn_total", "e4_fp_total",
    "e4_add_cov", "e4_remove_cov", "e4_neighbor_cov_add", "e4_neighbor_cov_remove",
    "e4_pair_sep_mean_u_le0", "e4_pair_sep_mean_u_gt0", "e4_pair_sep_positive_frac",
    "e4_u_mean", "e4_m_add_mean", "e4_m_remove_mean",
]
INNOV_CSV_FIELDS = INNOV_CSV_FIELDS + V4_INNOV_FIELDS
# Run5 fields are appended only for impl-version 5 so older CSV headers stay valid.
V5_INNOV_FIELDS = [
    "e5_fn_struct_px_n", "e5_fn_struct_sel_n", "e5_fn_struct_win_n",
    "e5_fn_struct_win_any_n", "e5_fn_struct_img_n",
    "e5_fn_rest_px_n", "e5_fn_rest_sel_n", "e5_fn_rest_win_n",
    "e5_fn_rest_win_any_n", "e5_fn_rest_img_n",
    "e5_fp_struct_px_n", "e5_fp_struct_sel_n", "e5_fp_struct_win_n",
    "e5_fp_struct_win_any_n", "e5_fp_struct_img_n",
    "e5_fp_rest_px_n", "e5_fp_rest_sel_n", "e5_fp_rest_win_n",
    "e5_fp_rest_win_any_n", "e5_fp_rest_img_n",
    "e5_fn_px_n", "e5_fp_px_n", "e5_sel_total_n", "e5_win_total_n",
    "e5_interv_win_n", "e5_protect_bg_n", "e5_protect_fg_n",
    "e5_error", "e5_protect", "e5_area", "e5_loss", "e5_q_mean", "e5_q_fn_mean",
    "e5_q_fp_mean",
    "e5_error_plus", "e5_protect_plus", "e5_area_plus", "e5_q_mean_plus",
    "e5_q_fn_mean_plus", "e5_q_fp_mean_plus",
    "e5_error_minus", "e5_protect_minus", "e5_area_minus", "e5_q_mean_minus",
    "e5_q_fn_mean_minus", "e5_q_fp_mean_minus",
    "i5_scale0_e_mean", "i5_scale0_h_mean", "i5_scale0_c_mean",
    "i5_scale0_r_mean", "i5_scale0_q_fn_mean", "i5_scale0_q_fp_mean",
    "i5_scale0_valid_n", "i5_scale0_teacher",
    "i5_scale1_e_mean", "i5_scale1_h_mean", "i5_scale1_c_mean",
    "i5_scale1_r_mean", "i5_scale1_q_fn_mean", "i5_scale1_q_fp_mean",
    "i5_scale1_valid_n", "i5_scale1_teacher",
    "i5_teacher", "i5_teacher_self", "i5_teacher_cross",
    "i5_q_fn_mean", "i5_q_fp_mean", "i5_shuffle",
]
V6_INNOV_FIELDS = [
    "e6_fn_struct_px_n", "e6_fn_struct_sel_n", "e6_fn_struct_win_n",
    "e6_fn_struct_win_any_n", "e6_fn_struct_img_n",
    "e6_fn_struct_sel_ratio_img_mean", "e6_fn_struct_quota_sum", "e6_fn_struct_share_mean",
    "e6_fn_rest_px_n", "e6_fn_rest_sel_n", "e6_fn_rest_win_n",
    "e6_fn_rest_win_any_n", "e6_fn_rest_img_n",
    "e6_fn_rest_sel_ratio_img_mean", "e6_fn_rest_quota_sum", "e6_fn_rest_share_mean",
    "e6_fp_near_px_n", "e6_fp_near_sel_n", "e6_fp_near_win_n",
    "e6_fp_near_win_any_n", "e6_fp_near_img_n",
    "e6_fp_near_sel_ratio_img_mean", "e6_fp_near_quota_sum", "e6_fp_near_share_mean",
    "e6_fp_far_px_n", "e6_fp_far_sel_n", "e6_fp_far_win_n",
    "e6_fp_far_win_any_n", "e6_fp_far_img_n",
    "e6_fp_far_sel_ratio_img_mean", "e6_fp_far_quota_sum", "e6_fp_far_share_mean",
    "e6_fn_px_n", "e6_fp_px_n", "e6_sel_total_n", "e6_win_total_n",
    "e6_interv_win_n", "e6_interv_region_px_n", "e6_k_fp_far_mean", "e6_k_fp_far_sum",
    "e6_interv_win_img_n", "e6_interv_region_any_img_n",
    "e6_error_fn_struct", "e6_error_fn_rest", "e6_error_fp_near", "e6_error_fp_far",
    "e6_error", "e6_protect", "e6_protect_tn", "e6_protect_tp",
    "e6_protect_n", "e6_protect_tn_n", "e6_protect_tp_n", "e6_loss",
    "e6_worst_normal_n", "e6_worst_plus_n", "e6_worst_minus_n",
    "i6_scale0_bg_cells_n", "i6_scale0_q50", "i6_scale0_q90", "i6_scale0_gap",
    "i6_scale0_q50_raw", "i6_scale0_q90_raw", "i6_scale0_q50_eff", "i6_scale0_q90_eff",
    "i6_scale0_ref_epoch",
    "i6_scale0_ref_valid", "i6_scale0_e0_mean", "i6_scale0_e1_mean",
    "i6_scale0_a_mean", "i6_scale0_b_mean", "i6_scale0_c_mean",
    "i6_scale0_C_mean", "i6_scale0_V_mean", "i6_scale0_N_mean", "i6_scale0_teacher",
    "i6_scale1_bg_cells_n", "i6_scale1_q50", "i6_scale1_q90", "i6_scale1_gap",
    "i6_scale1_q50_raw", "i6_scale1_q90_raw", "i6_scale1_q50_eff", "i6_scale1_q90_eff",
    "i6_scale1_ref_epoch",
    "i6_scale1_ref_valid", "i6_scale1_e0_mean", "i6_scale1_e1_mean",
    "i6_scale1_a_mean", "i6_scale1_b_mean", "i6_scale1_c_mean",
    "i6_scale1_C_mean", "i6_scale1_V_mean", "i6_scale1_N_mean", "i6_scale1_teacher",
    "i6_teacher", "i6_teacher_self", "i6_teacher_cross",
    "i6_student", "i6_H0_n", "i6_H1_n", "i6_H0_C_mean", "i6_H0_N_mean",
    "i6_H0_V_mean", "i6_H0_sp_m_mean", "i6_H0_sp_shift_mean", "i6_H0_equal_loss",
    "i6_H0_weighted_loss", "i6_H0_weight_C_mean", "i6_H0_weight_N_mean",
    "i6_H1_C_mean", "i6_H1_V_mean", "i6_H1_N_mean", "i6_H1_sp_neg_m_mean",
    "i6_H1_equal_loss", "i6_H1_weighted_loss", "i6_H1_weight_V_mean",
    "i6_equal_loss", "i6_weighted_loss", "i6_equal_shift_term", "i6_a0", "i6_a1",
]
RUN2_CSV_FIELDS = [
    "innovation_policy", "i_weight_eff", "e_weight_eff", "i_teacher_loss", "e_teacher_loss",
    "main_grad_norm", "aux_grad_norm", "peak_alloc_mb", "peak_reserved_mb",
    "train_graph_params_m", "trainable_params_m", "frozen_params_m",
]


def needs_ictpd_bank(mode):
    return mode not in ("off", "v2_no_pred", "v3_no_pred", "v4_sign", "v10_full")


def needs_ictpd_v4_stats(mode):
    return mode in ("v4_full", "v4_no_interv")


def parse_args(argv=None):
    p = argparse.ArgumentParser("TIER-CD training")
    p.add_argument("--dataset", required=True, help="LEVIR | WHU | SYSU | CDD (mapped to *-256 dirs)")
    p.add_argument("--data-root", default="/share_datasets/CD")
    p.add_argument("--output-root", default="/home/yqwang/outputs/TIER-CD")
    p.add_argument("--ckpt-root", default="/share_datasets/yqwang/checkpoints/TIER-CD")
    p.add_argument("--version", default="v0_baseline")
    p.add_argument("--run", default=None)
    p.add_argument("--protocol", choices=("test-as-val", "strict"), default="test-as-val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder-weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16, help="global batch size across GPUs")
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=float, default=5.0)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--run7-prefix", action="store_true", help="train Run7 shared C1 epochs 0..4")
    p.add_argument("--architecture", choices=("C1", "C10"), default="C1")
    p.add_argument("--run10-prefix", action="store_true", help="train Run10 shared C10 epochs 0..4")
    p.add_argument("--run10-raw", action="store_true", help="SYSU B control without confidence from epoch 20")
    p.add_argument("--run9-prefix", action="store_true", help="train Run9 shared C1 epochs 0..4")
    p.add_argument("--run8-prefix", action="store_true", help="train Run8 shared C1 epochs 0..4")
    p.add_argument("--resume", default="auto", help="auto | path | none")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--master-port", type=int, default=29501)
    # Run1 candidates (defaults = Run0)
    p.add_argument("--loss-type", choices=("hinge", "softmax"), default="hinge")
    p.add_argument("--lovasz-weight", type=float, default=2.0)
    p.add_argument("--aug", choices=("basic", "strong"), default="basic")
    p.add_argument("--cutmix-prob", type=float, default=0.0)
    p.add_argument("--tfm-mode", choices=("concat", "diff_mean"), default="concat")
    p.add_argument("--deep-supervision", action="store_true")
    p.add_argument("--sync-bn", action="store_true")
    p.add_argument("--joint-encode", action="store_true")
    # v1_tier training-only mechanisms (defaults = off, i.e. bit-for-bit C1 recipe)
    p.add_argument(
        "--ictpd-mode",
        choices=("off", "full", "no_pred", "no_interv",
                 "v2_full", "v2_no_pred", "v2_no_interv", "v2_match",
                 "v3_full", "v3_no_pred", "v3_no_interv", "v3_match",
                 "v4_full", "v4_no_interv", "v4_sign",
                 "v5_full", "v5_no_interv", "v5_shuffle",
                 "v6_full", "v7_full", "v8_full", "v9_full", "v10_full"),
        default="off",
    )
    p.add_argument(
        "--ecsr-mode",
        choices=("off", "full", "no_cf", "weight",
                 "v2_full", "v2_no_cf", "v2_weight", "v2_match",
                 "v3_full", "v3_weight", "v3_match", "v3_nocf",
                 "v4_full", "v4_point", "v4_pair",
                 "v5_region", "v5_noprotect", "v5_evidence", "v5_full", "v5_random", "v5_joint",
                 "v6_full", "v7_full", "v8_full", "v9_full", "v10_full"),
        default="off",
    )
    p.add_argument("--impl-version", dest="impl_version_num", type=int, default=2, choices=(2, 3, 4, 5, 6, 7, 8, 9, 10),
                   help="implementation version: 2=Run2 pulse (default), 3=Run3 router/ICTPS/ECSR-v3, "
                        "4=Run4 ICTPD/ECSR-v4, 5=Run5 region/evidence/intervention, "
                        "6=Run6 LEVIR+SYSU 2x2 ablations, 7/8/9=paired C1, 10=paired C10")
    p.add_argument("--router-mode", choices=("off", "v3"), default="off",
                   help="Run3 EvidenceRouter in the deployment graph (requires impl-version 3)")
    p.add_argument("--save-diagnostic-epochs", default="",
                   help="comma-separated epochs to save diagnostic_epoch_<EEE>.pth (e.g. 10,30,59)")
    p.add_argument("--ictpd-bank", default="", help="bank .pt built by tools/build_ictpd_bank.py")
    p.add_argument("--ictpd-bank-sha", default="", help="expected bank sha256 when resuming")
    p.add_argument("--ictpd-v4-stats", default="",
                   help="ICTPD v4 centre-stat JSON (required by v4_full/v4_no_interv)")
    p.add_argument("--ictpd-v4-stats-sha", default="",
                   help="expected ICTPD v4 centre-stat sha256 when resuming")
    p.add_argument("--ictpd-weight", type=float, default=0.10)
    p.add_argument("--ecsr-weight", type=float, default=0.10)
    p.add_argument("--innovation-start", type=int, default=5, help="0-based epoch where innovation losses start")
    p.add_argument("--innovation-ramp", type=int, default=5)
    p.add_argument("--innovation-policy", choices=("legacy", "pulse"), default="legacy")
    p.add_argument("--innovation-decay-start", type=int, default=30)
    p.add_argument("--innovation-end", type=int, default=60)
    p.add_argument("--ecsr-student-start", type=int, default=10)
    p.add_argument("--ictpd-student-start", type=int, default=None,
                   help="0-based epoch where the ICTPD student pulse starts "
                        "(default 6 for v4_* modes, else innovation-start)")
    p.add_argument("--evidence-start", type=int, default=10,
                   help="Run5/Run6: first 0-based epoch where teacher evidence is applied "
                        "(registered value 10; I6 student starts at epoch 10)")
    return p.parse_args(argv)


def validate_v1(args):
    """Refuse to train a v1_tier run that silently drifts from the frozen C1 recipe."""
    if impl_version_num(args) != 10 and (getattr(args, "architecture", "C1") == "C10"
                                         or getattr(args, "run10_raw", False)):
        raise SystemExit("C10 and --run10-raw require --impl-version 10")
    for version in (7, 8, 9, 10):
        if impl_version_num(args) != version and (
                getattr(args, f"run{version}_prefix", False)
                or f"v{version}_full" in (args.ictpd_mode, args.ecsr_mode)
                or (getattr(args, "run", None) or "").startswith(f"Run{version}_")):
            raise SystemExit(f"Run{version} requires --impl-version {version}")
    if args.version != "v1_tier":
        if (impl_version_num(args) != 2 or getattr(args, "router_mode", "off") != "off"
                or args.ictpd_mode.startswith(("v2_", "v3_", "v4_", "v5_", "v6_"))
                or args.ecsr_mode.startswith(("v2_", "v3_", "v4_", "v5_", "v6_"))):
            raise SystemExit("Run3-Run10 impl-version/router/v2-v10 modes require --version v1_tier")
        return
    smoke = bool(args.limit_train or args.limit_test)
    for key, want in V1_C1.items():
        # Smoke runs may shrink the schedule and the batch; they must not change the recipe.
        if smoke and key in ("epochs", "batch_size"):
            continue
        got = getattr(args, key)
        if got != want:
            raise SystemExit(f"v1_tier freezes {key}={want!r} (got {got!r}); use another --version for exploration")
    if needs_ictpd_bank(args.ictpd_mode) and not args.ictpd_bank:
        raise SystemExit("v1_tier: --ictpd-bank is required when ictpd_mode needs a prototype bank")
    if needs_ictpd_v4_stats(args.ictpd_mode) and not args.ictpd_v4_stats:
        raise SystemExit("v1_tier: --ictpd-v4-stats is required when ictpd_mode needs centre stats")
    v3_ictpd = args.ictpd_mode.startswith("v3_")
    v3_ecsr = args.ecsr_mode.startswith("v3_")
    v2_ictpd = args.ictpd_mode.startswith("v2_")
    v2_ecsr = args.ecsr_mode.startswith("v2_")
    v4_ictpd = args.ictpd_mode.startswith("v4_")
    v4_ecsr = args.ecsr_mode.startswith("v4_")
    v5_ictpd = args.ictpd_mode.startswith("v5_")
    v5_ecsr = args.ecsr_mode.startswith("v5_")
    v6_ictpd = args.ictpd_mode.startswith("v6_")
    v6_ecsr = args.ecsr_mode.startswith("v6_")
    v1_ictpd = args.ictpd_mode in LEGACY_ICTPD_MODES
    v1_ecsr = args.ecsr_mode in LEGACY_ECSR_MODES
    impl_num = impl_version_num(args)
    if impl_num in (7, 8, 9, 10):
        run7.validate(args)
    elif impl_num == 6:
        if (v1_ictpd or v1_ecsr or v2_ictpd or v2_ecsr or v3_ictpd or v3_ecsr
                or v4_ictpd or v4_ecsr or v5_ictpd or v5_ecsr):
            raise SystemExit("impl-version 6 supports only off/v6_full innovation modes")
        if args.router_mode != "off":
            raise SystemExit("Run6 removes the router: impl-version 6 requires --router-mode off")
        if args.innovation_policy != "pulse":
            raise SystemExit("Run6 impl-version 6 requires --innovation-policy pulse")
        want_i = 0.025 if v6_ictpd else 0.0
        want_e = 0.025 if v6_ecsr else 0.0
        if (args.innovation_start != 5 or args.innovation_ramp != 5
                or args.innovation_decay_start != 30 or args.innovation_end != 60
                or args.ecsr_student_start != 5 or args.ictpd_student_start != 10
                or abs(args.ictpd_weight - want_i) > 1e-12
                or abs(args.ecsr_weight - want_e) > 1e-12
                or getattr(args, "evidence_start", 10) != 10):
            raise SystemExit(
                "Run6 pre-registered schedule is start=5 ramp=5 decay_start=30 end=60 "
                "ecsr_student_start=5 ictpd_student_start=10 evidence_start=10; "
                "auxiliary peak weights are 0.025 for each enabled module and 0.0 for a disabled one"
            )
    elif impl_num == 5:
        if (v1_ictpd or v1_ecsr or v2_ictpd or v2_ecsr or v3_ictpd or v3_ecsr
                or v4_ictpd or v6_ictpd or v6_ecsr):
            raise SystemExit("impl-version 5 supports off/v5 modes plus ecsr v4_point only")
        if v4_ecsr and args.ecsr_mode != "v4_point":
            raise SystemExit("impl-version 5 supports off/v5 modes plus ecsr v4_point only")
        if args.router_mode != "off":
            raise SystemExit("Run5 removes the router: impl-version 5 requires --router-mode off")
        if args.innovation_policy != "pulse":
            raise SystemExit("Run5 impl-version 5 requires --innovation-policy pulse")
        if (args.innovation_start != 5 or args.innovation_ramp != 5
                or args.innovation_decay_start != 30 or args.innovation_end != 60
                or args.ecsr_student_start != 5 or args.ictpd_student_start != 5
                or abs(args.ictpd_weight) > 1e-12 or abs(args.ecsr_weight - 0.05) > 1e-12
                or getattr(args, "evidence_start", 10) != 10):
            raise SystemExit(
                "Run5 pre-registered schedule is start=5 ramp=5 decay_start=30 end=60 "
                "ecsr_student_start=5 ictpd_student_start=5 ictpd_weight=0.0 "
                "ecsr_weight=0.05 evidence_start=10"
            )
        if v5_ictpd and args.ecsr_mode not in ("v5_evidence", "v5_joint"):
            raise SystemExit(
                "Run5: ICTPD v5 teacher modes require --ecsr-mode v5_evidence or v5_joint"
            )
        if args.ecsr_mode in ("v5_evidence", "v5_joint") and not v5_ictpd:
            raise SystemExit(
                f"Run5: --ecsr-mode {args.ecsr_mode} requires an ICTPD v5 teacher mode"
            )
    elif impl_num == 4:
        if v1_ictpd or v1_ecsr or v2_ictpd or v2_ecsr or v3_ictpd or v3_ecsr or v5_ictpd or v5_ecsr or v6_ictpd or v6_ecsr:
            raise SystemExit("impl-version 4 supports only off/v4 innovation modes")
        if v4_ictpd and args.router_mode != "v3":
            raise SystemExit("ICTPD v4 modes require --router-mode v3")
        if args.router_mode == "v3" and args.tfm_mode != "diff_mean":
            raise SystemExit("router-mode v3 requires --tfm-mode diff_mean")
        if args.innovation_policy != "pulse":
            raise SystemExit("Run4 impl-version 4 requires --innovation-policy pulse")
        if (args.innovation_start != 5 or args.innovation_ramp != 5
                or args.innovation_decay_start != 30 or args.innovation_end != 60
                or abs(args.ictpd_weight - 0.10) > 1e-12 or abs(args.ecsr_weight - 0.05) > 1e-12
                or args.ecsr_student_start != 5):
            raise SystemExit(
                "Run4 pre-registered schedule is start=5 ramp=5 decay_start=30 end=60 "
                "ictpd_weight=0.10 ecsr_weight=0.05 ecsr_student_start=5"
            )
        want_istart = 6 if v4_ictpd else 5
        if args.ictpd_student_start != want_istart:
            raise SystemExit(
                f"Run4 pre-registered schedule requires ictpd_student_start={want_istart} "
                f"for ictpd_mode={args.ictpd_mode} (got {args.ictpd_student_start})"
            )
    elif impl_num == 3:
        if v1_ictpd or v1_ecsr or v2_ictpd or v2_ecsr or v4_ictpd or v4_ecsr or v5_ictpd or v5_ecsr or v6_ictpd or v6_ecsr:
            raise SystemExit("impl-version 3 supports only off/v3 innovation modes")
        if v3_ictpd and args.router_mode != "v3":
            raise SystemExit("ICTPD v3 modes require --router-mode v3")
        if args.router_mode == "v3" and args.tfm_mode != "diff_mean":
            raise SystemExit("router-mode v3 requires --tfm-mode diff_mean")
        if (v3_ictpd or v3_ecsr or args.router_mode == "v3") and args.innovation_policy != "pulse":
            raise SystemExit("Run3 router/v3 modes require --innovation-policy pulse")
    else:
        if (v3_ictpd or v3_ecsr or v4_ictpd or v4_ecsr or v5_ictpd or v5_ecsr
                or v6_ictpd or v6_ecsr or args.router_mode == "v3"):
            raise SystemExit("v3-v6 modes/router_mode require the matching --impl-version")
        if (v2_ictpd or v2_ecsr) and args.innovation_policy != "pulse":
            raise SystemExit("v2 innovation modes require --innovation-policy pulse")
    if args.innovation_policy == "pulse":
        if not (0 <= args.innovation_start < args.innovation_end):
            raise SystemExit("pulse: require 0 <= innovation_start < innovation_end")
        if not (args.innovation_start <= args.innovation_decay_start < args.innovation_end):
            raise SystemExit("pulse: require innovation_start <= innovation_decay_start < innovation_end")
        if not (0 <= args.ecsr_student_start < args.innovation_end):
            raise SystemExit("pulse: require 0 <= ecsr_student_start < innovation_end")
        if not (0 <= args.ictpd_student_start < args.innovation_end):
            raise SystemExit("pulse: require 0 <= ictpd_student_start < innovation_end")
        if args.ictpd_student_start < args.innovation_start:
            raise SystemExit("pulse: require ictpd_student_start >= innovation_start")
        if args.innovation_ramp < 1:
            raise SystemExit("pulse: require innovation_ramp >= 1")
    if args.save_diagnostic_epochs:
        try:
            epochs = [int(x) for x in args.save_diagnostic_epochs.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("save-diagnostic-epochs must be comma-separated integers")
        if not epochs or any(e < 0 or e >= args.epochs for e in epochs):
            raise SystemExit(f"save-diagnostic-epochs must be within [0, {args.epochs})")
    if args.ictpd_mode == "off" and args.ecsr_mode == "off":
        print("[v1] both innovations off -> B arm (strict baseline)", flush=True)


def diagnostic_epochs(args):
    raw = getattr(args, "save_diagnostic_epochs", "") or ""
    return {int(x) for x in raw.split(",") if x.strip()} if raw.strip() else set()


def load_ictpd_bank(args, model, fresh):
    """Attach the frozen prototype bank and verify its full provenance strictly."""
    mode = getattr(args, "ictpd_mode", "off")
    if not needs_ictpd_bank(mode):
        if mode != "off" and is_main_process():
            print(f"[ictpd] mode={mode} needs no prototype bank", flush=True)
        return None
    if not os.path.isfile(args.ictpd_bank):
        raise SystemExit(f"ICTPD bank not found: {args.ictpd_bank}")
    digest = _sha256(args.ictpd_bank)
    caller_sha = (args.ictpd_bank_sha or "").strip()
    if fresh:
        if caller_sha and caller_sha != digest:
            raise SystemExit(
                f"ICTPD bank hash mismatch: actual {digest} != --ictpd-bank-sha {caller_sha}"
            )
        # The measured hash becomes part of the checkpoint args/config from now on.
        args.ictpd_bank_sha = digest
    else:
        if not caller_sha:
            raise SystemExit("resume: missing ictpd_bank_sha from checkpoint/config; refusing unverified bank")
        if digest != caller_sha:
            raise SystemExit(f"ICTPD bank hash changed: actual {digest} != checkpoint/config {caller_sha}")
    payload = torch.load(args.ictpd_bank, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise SystemExit("ICTPD bank payload must be a dict")
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise SystemExit("ICTPD bank has no provenance meta")
    missing = [key for key in BANK_META_REQUIRED if key not in meta]
    if missing:
        raise SystemExit(f"ICTPD bank meta missing fields: {missing}")
    if meta["dataset"] != args.dataset:
        raise SystemExit(f"ICTPD bank dataset {meta['dataset']!r} != {args.dataset!r}")
    if meta["split"] != "train":
        raise SystemExit(f"ICTPD bank split {meta['split']!r} != 'train' (bank must be train-only)")
    if meta["k"] != BANK_K:
        raise SystemExit(f"ICTPD bank k {meta['k']!r} != {BANK_K}")
    if meta["seed"] != BANK_SEED:
        raise SystemExit(f"ICTPD bank seed {meta['seed']!r} != {BANK_SEED}")
    try:
        temperature = float(meta["temperature"])
    except (TypeError, ValueError):
        raise SystemExit(f"ICTPD bank temperature invalid: {meta['temperature']!r}")
    if abs(temperature - BANK_TEMPERATURE) > 1e-6:
        raise SystemExit(f"ICTPD bank temperature {temperature!r} != {BANK_TEMPERATURE}")
    if meta["algorithm_version"] != BANK_ALGORITHM_VERSION:
        raise SystemExit(
            f"ICTPD bank algorithm_version {meta['algorithm_version']!r} != {BANK_ALGORITHM_VERSION}"
        )
    train_list = os.path.join(args.data_root, args.dataset, "list", "train.txt")
    if not os.path.isfile(train_list):
        raise SystemExit(f"ICTPD bank check: train list not found: {train_list}")
    if _sha256(train_list) != meta["train_list_sha256"]:
        raise SystemExit(f"ICTPD bank train_list_sha256 does not match {train_list}")
    if not os.path.isfile(args.encoder_weights):
        raise SystemExit(f"ICTPD bank check: encoder weights not found: {args.encoder_weights}")
    if _sha256(args.encoder_weights) != meta["encoder_weights_sha256"]:
        raise SystemExit(f"ICTPD bank encoder_weights_sha256 does not match {args.encoder_weights}")
    for name, channels in (("bank2", 32), ("bank3", 96)):
        tensor = payload.get(name)
        if not torch.is_tensor(tensor):
            raise SystemExit(f"ICTPD bank {name} missing/not a tensor")
        if tuple(tensor.shape) != (BANK_K, channels):
            raise SystemExit(f"ICTPD bank {name} shape {tuple(tensor.shape)} != ({BANK_K}, {channels})")
        if not torch.isfinite(tensor).all():
            raise SystemExit(f"ICTPD bank {name} contains NaN/Inf")
        norms = tensor.float().norm(dim=1)
        if not torch.isfinite(norms).all() or (norms <= 0).any():
            raise SystemExit(f"ICTPD bank {name} has zero/non-finite row norms")
    if fresh:
        model.ictpd.init_from_student(model.encoder.state_dict(), payload)
    if is_main_process():
        print(f"[ictpd] bank={args.ictpd_bank} sha256={digest} fresh_fit={fresh} meta={meta}", flush=True)
    return {"path": args.ictpd_bank, "sha256": digest, "fresh_fit": fresh, "meta": meta}


def load_ictpd_v4_stats(args, model, fresh):
    """Attach/verify the frozen ICTPD-v4 centre statistics for v4_full / v4_no_interv."""
    mode = getattr(args, "ictpd_mode", "off")
    if not needs_ictpd_v4_stats(mode):
        if mode.startswith("v4_") and is_main_process():
            print(f"[ictpd-v4] mode={mode} needs no centre stats", flush=True)
        return None
    path = getattr(args, "ictpd_v4_stats", "") or ""
    if not path or not os.path.isfile(path):
        raise SystemExit(f"ICTPD v4 centre stats not found: {path!r}")
    digest = _sha256(path)
    caller_sha = (getattr(args, "ictpd_v4_stats_sha", "") or "").strip()
    if fresh:
        if caller_sha and caller_sha != digest:
            raise SystemExit(
                f"ICTPD v4 stats hash mismatch: actual {digest} != --ictpd-v4-stats-sha {caller_sha}"
            )
        args.ictpd_v4_stats_sha = digest
    else:
        if not caller_sha:
            raise SystemExit("resume: missing ictpd_v4_stats_sha from checkpoint/config; refusing unverified stats")
        if digest != caller_sha:
            raise SystemExit(f"ICTPD v4 stats hash changed: actual {digest} != checkpoint/config {caller_sha}")
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise SystemExit("ICTPD v4 stats must be a JSON object")
    if payload.get("algorithm_version") != ICTPD_V4_STATS_VERSION:
        raise SystemExit(
            f"ICTPD v4 stats algorithm_version {payload.get('algorithm_version')!r} "
            f"!= {ICTPD_V4_STATS_VERSION!r}"
        )
    if payload.get("split") != "val_fixed_256":
        raise SystemExit(f"ICTPD v4 stats split {payload.get('split')!r} != 'val_fixed_256'")
    if canonical_dataset(str(payload.get("dataset", ""))) != args.dataset:
        raise SystemExit(
            f"ICTPD v4 stats dataset {payload.get('dataset')!r} != {args.dataset!r}"
        )
    if not hasattr(model, "ictpd") or not hasattr(model.ictpd, "set_center_stats"):
        raise SystemExit("ICTPD v4 stats given but the model has no v4 ICTPD module")
    model.ictpd.set_center_stats(payload)
    if is_main_process():
        print(
            f"[ictpd-v4] stats={path} sha256={digest} fresh_set={fresh} "
            f"dataset={payload.get('dataset')} split={payload.get('split')}",
            flush=True,
        )
    return {
        "path": path,
        "sha256": digest,
        "algorithm_version": payload.get("algorithm_version"),
        "dataset": payload.get("dataset"),
        "split": payload.get("split"),
    }


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_fingerprints(data_root, dataset, *, include_test=True):
    list_dir = os.path.join(data_root, dataset, "list")
    out = {}
    for split in (("train", "val", "test") if include_test else ("train", "val")):
        path = os.path.join(list_dir, f"{split}.txt")
        if os.path.isfile(path):
            digest = _sha256(path)
            out[split] = {
                "sha256": digest,
                "sha256_16": digest[:16],
                "lines": sum(1 for line in open(path) if line.strip()),
            }
    return out


def environment_info():
    """Record the actual runtime so random-seed files are not mistaken for determinism."""
    import platform
    import socket

    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "gpu_names": [],
        "gpu_count": torch.cuda.device_count(),
    }
    try:
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return info


def git_commit():
    env = os.environ.get("TIERCD_GIT_COMMIT")
    if env:
        return env.strip()
    marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".commit")
    if os.path.isfile(marker):
        with open(marker, "r", encoding="utf-8") as fh:
            value = fh.read().strip()
        if value:
            return value
    try:
        return subprocess.check_output(["git", "-C", os.path.dirname(os.path.dirname(__file__)), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def core_config(args, world_size=1):
    cfg = {
        "dataset": args.dataset,
        "version": args.version,
        "run": args.run,
        "protocol": args.protocol,
        "seed": args.seed,
        "world_size": world_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "crop_size": args.crop_size,
        "data_root": args.data_root,
        "encoder_weights": args.encoder_weights,
        "encoder_weights_sha256": _sha256(args.encoder_weights) if os.path.isfile(args.encoder_weights) else None,
        "split_fingerprints": split_fingerprints(args.data_root, args.dataset, include_test=impl_version_num(args) != 10),
        "lr_backbone": args.lr_backbone,
        "lr_head": args.lr_head,
        "weight_decay": args.weight_decay,
        "min_lr": args.min_lr,
        "warmup_epochs": args.warmup_epochs,
        "clip_grad": args.clip_grad,
        "no_amp": bool(args.no_amp),
        "eval_every": args.eval_every,
        "aug": args.aug,
        "loss_type": args.loss_type,
        "lovasz_weight": args.lovasz_weight,
        "tfm_mode": args.tfm_mode,
        "sync_bn": bool(args.sync_bn),
        "joint_encode": bool(args.joint_encode),
        "deep_supervision": bool(args.deep_supervision),
        "cutmix_prob": args.cutmix_prob,
        "ictpd_mode": args.ictpd_mode,
        "ecsr_mode": args.ecsr_mode,
        "router_mode": args.router_mode,
        "innovation_policy": args.innovation_policy,
        "innovation_start": args.innovation_start,
        "innovation_ramp": args.innovation_ramp,
        "innovation_decay_start": args.innovation_decay_start,
        "innovation_end": args.innovation_end,
        "ecsr_student_start": args.ecsr_student_start,
        "ictpd_student_start": args.ictpd_student_start,
        "ictpd_weight": args.ictpd_weight,
        "ecsr_weight": args.ecsr_weight,
        "ictpd_bank_sha": (args.ictpd_bank_sha or "").strip(),
        "ictpd_v4_stats_sha": (getattr(args, "ictpd_v4_stats_sha", "") or "").strip(),
        "git_commit": git_commit(),
        "impl_version": impl_version(args),
    }
    if (impl_version_num(args) >= 5 or args.ictpd_mode.startswith(("v5_", "v6_"))
            or args.ecsr_mode.startswith(("v5_", "v6_"))):
        cfg["evidence_start"] = int(getattr(args, "evidence_start", 10))
    if impl_version_num(args) == 10:
        cfg.update(architecture=args.architecture, run10_raw=args.run10_raw, sysu_ema=run10.ema_config(args))
    if impl_version_num(args) in (7, 8, 9, 10):
        prefix_key = f"run{impl_version_num(args)}_prefix"
        cfg[prefix_key] = getattr(args, prefix_key)
        cfg.update(physical_gpu=args.physical_gpu, workers=args.workers,
                   eval_workers=args.eval_workers, eval_batch_size=args.eval_batch_size,
                   save_diagnostic_epochs=args.save_diagnostic_epochs)
    return cfg


def diff_config(old, new, strict_keys=()):
    mismatch = []
    for key, value in new.items():
        if key in old:
            if old[key] != value:
                mismatch.append((key, old[key], value))
        elif key in strict_keys:
            mismatch.append((key, "<missing>", value))
    return mismatch


def resolve_resume(args, run_dir, ckpt_dir):
    """Resolve the resume source before any output directory/file is created or overwritten."""
    def _nonempty(path):
        return os.path.exists(path) and (not os.path.isdir(path) or bool(os.listdir(path)))

    if args.resume == "none":
        for path in (run_dir, ckpt_dir):
            if _nonempty(path):
                raise SystemExit(f"resume=none refuses existing outputs: {path}")
        return ""
    if args.resume == "auto":
        last = os.path.join(ckpt_dir, "last.pth")
        required = (last, os.path.join(run_dir, "config.json"), os.path.join(run_dir, "train_log.csv"))
        missing = [path for path in required if not os.path.isfile(path)]
        if (any(getattr(args, f"run{v}_prefix", False) for v in (7, 8, 9, 10))
                and missing == [last] and not _nonempty(ckpt_dir)
                and set(os.listdir(run_dir)) <= {"config.json", "complexity.json", "train_log.csv"}):
            # A first-batch OOM leaves only metadata and the CSV header.
            with open(required[2], newline="") as fh:
                rows = csv.DictReader(fh)
                empty = "epoch" in (rows.fieldnames or ()) and next(rows, None) is None
            with open(required[1], encoding="utf-8") as fh:
                previous = json.load(fh)
            current = core_config(args)
            if empty and not diff_config(previous, current, strict_keys=tuple(current)):
                return ""
        if missing:
            raise SystemExit(
                "resume=auto requires existing " + ", ".join(missing)
                + "; pass --resume none only for a genuinely new run"
            )
        return last
    if not os.path.isfile(args.resume):
        raise SystemExit(f"resume checkpoint not found: {args.resume}")
    for name in ("config.json", "train_log.csv"):
        path = os.path.join(run_dir, name)
        if not os.path.isfile(path):
            raise SystemExit(f"explicit resume requires existing {path}")
    return args.resume


def param_breakdown(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "train_graph_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
        "train_graph_params_m": total / 1e6,
        "trainable_params_m": trainable / 1e6,
        "frozen_params_m": (total - trainable) / 1e6,
    }


def fmt_innov_value(key, value):
    if value is None:
        return ""
    if key.endswith("_n"):
        return f"{int(value)}"
    return f"{float(value):.6f}"


def main():
    args = parse_args()
    if args.ictpd_student_start is None:
        if args.ictpd_mode.startswith("v4_"):
            args.ictpd_student_start = 6
        elif args.ictpd_mode.startswith(("v6_", "v7_", "v8_", "v9_")):
            args.ictpd_student_start = 10
        else:
            args.ictpd_student_start = args.innovation_start
    args.dataset = canonical_dataset(args.dataset)
    args.impl_version = impl_version(args)
    validate_v1(args)
    paired = args.impl_version_num in (7, 8, 9, 10)
    prefix_run = paired and getattr(args, f"run{args.impl_version_num}_prefix")
    c10 = args.impl_version_num == 10
    if c10:
        args.sysu_ema = run10.ema_config(args)
    partitioned = args.impl_version_num in (8, 9, 10)
    if paired:
        run7.deterministic_setup()
        args.physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    end_epoch = run7.PREFIX_EPOCHS if prefix_run else args.epochs
    if args.run is None:
        args.run = f"Run0_{args.dataset.lower()}_seed{args.seed}"

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world = dist.get_world_size()
        torch.cuda.set_device(local_rank)
    else:
        rank, local_rank, world = 0, 0, 1
    if args.innovation_policy == "pulse" and world > 1:
        raise SystemExit("innovation-policy=pulse is single-GPU only (world_size must be 1)")
    device = torch.device("cuda", local_rank)

    seed_everything(args.seed)
    run_dir = os.path.join(args.output_root, args.version, args.run, args.dataset)
    ckpt_dir = os.path.join(args.ckpt_root, args.version, args.run, args.dataset)

    # ---- resume validation happens BEFORE any output is created or overwritten ----
    resume_path = resolve_resume(args, run_dir, ckpt_dir)
    caller_bank_sha = (args.ictpd_bank_sha or "").strip()
    caller_stats_sha = (getattr(args, "ictpd_v4_stats_sha", "") or "").strip()
    resume_cfg = None
    resume_ckpt = None
    if resume_path:
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as fh:
            resume_cfg = json.load(fh)
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(resume_ckpt, dict) or "model" not in resume_ckpt:
            raise SystemExit(f"resume checkpoint malformed: {resume_path}")
        old_args = dict(resume_ckpt.get("args", {}))
        strict_resume = (
            args.innovation_policy != "legacy"
            or impl_version_num(args) != 2
            or args.router_mode != "off"
            or args.ictpd_mode.startswith(("v2_", "v3_", "v4_", "v5_"))
            or args.ecsr_mode.startswith(("v2_", "v3_", "v4_", "v5_"))
        )
        # The checkpoint/config hash is authoritative; a CLI hash must agree with it.
        old_bank_sha = (
            old_args.get("ictpd_bank_sha")
            or (resume_cfg or {}).get("ictpd_bank_sha")
            or ((resume_cfg or {}).get("ictpd_bank") or {}).get("sha256")
            or ""
        ).strip()
        if needs_ictpd_bank(args.ictpd_mode):
            if not old_bank_sha:
                if strict_resume:
                    raise SystemExit("resume: checkpoint/config has no ictpd_bank_sha; refusing unverified bank")
            else:
                if caller_bank_sha and caller_bank_sha != old_bank_sha:
                    raise SystemExit(
                        f"--ictpd-bank-sha {caller_bank_sha} != checkpoint/config hash {old_bank_sha}"
                    )
        args.ictpd_bank_sha = old_bank_sha
        old_stats_sha = (
            old_args.get("ictpd_v4_stats_sha")
            or (resume_cfg or {}).get("ictpd_v4_stats_sha")
            or ((resume_cfg or {}).get("ictpd_v4_center_stats") or {}).get("sha256")
            or ""
        ).strip()
        if needs_ictpd_v4_stats(args.ictpd_mode):
            if not old_stats_sha:
                if strict_resume:
                    raise SystemExit("resume: checkpoint/config has no ictpd_v4_stats_sha; refusing unverified stats")
            elif caller_stats_sha and caller_stats_sha != old_stats_sha:
                raise SystemExit(
                    f"--ictpd-v4-stats-sha {caller_stats_sha} != checkpoint/config hash {old_stats_sha}"
                )
        args.ictpd_v4_stats_sha = old_stats_sha
        core = core_config(args, world)
        core_compare = core
        if not strict_resume:
            core_compare = {k: v for k, v in core.items() if k not in ("git_commit", "impl_version")}
        mism = diff_config(resume_cfg or {}, core_compare, strict_keys=tuple(core_compare) if strict_resume else ())
        if mism:
            details = "; ".join(f"{k}: config={a!r} args={b!r}" for k, a, b in mism)
            raise RuntimeError(f"resume config mismatch vs config.json: {details}")
        ckpt_keys = (
            tuple(k for k in core_compare
                  if k not in ("world_size", "split_fingerprints", "encoder_weights_sha256",
                               "git_commit", "impl_version"))
            if strict_resume else ()
        )
        mism = diff_config(old_args, core_compare, strict_keys=ckpt_keys)
        if mism:
            details = "; ".join(f"{k}: ckpt={a!r} args={b!r}" for k, a, b in mism)
            raise RuntimeError(f"resume config mismatch vs checkpoint args: {details}")

    train_generator = torch.Generator().manual_seed(args.seed)
    train_set, eval_set, train_loader, train_sampler, eval_split = build_loaders(
        args, world, generator=train_generator
    )
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    args.warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    args.eval_split = eval_split

    model = build_model(vars(args), encoder_weights=args.encoder_weights, pretrained=True).to(device)
    if args.sync_bn and distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    # Fresh runs fit the frozen bank from the just-initialized student; resumes verify the
    # bank provenance and hash against the checkpoint config before loading optimizer state.
    bank_info = load_ictpd_bank(args, model, fresh=not resume_path)
    stats_info = load_ictpd_v4_stats(args, model, fresh=not resume_path)

    prefix = None
    fresh_config = core_config(args, world) if not resume_path and is_main_process() else {}
    if paired and not prefix_run and not resume_path:
        prefix = run7.read_prefix(args, fresh_config, steps_per_epoch)
    complexity = {}
    if is_main_process():
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
            deploy = build_deploy_model(vars(args)).to(device)
            complexity = model_complexity(model, input_size=args.crop_size, device=device, deploy_model=deploy)
        complexity.update(param_breakdown(model))
        if paired:
            # Measure the deployment operators before CUDA switches training
            # interpolation to its deterministic decomposition.
            torch.use_deterministic_algorithms(True)
        if c10:
            run10.check_budget(complexity)
        elif args.version == "v1_tier":
            got_params, got_flops = complexity["deploy_params_m"], complexity["flops_g"]
            expected_params = V3_DEPLOY_PARAMS_M if args.router_mode == "v3" else V1_DEPLOY_PARAMS_M
            if abs(got_params - expected_params) > 1e-9:
                raise SystemExit(
                    f"v1_tier deployment graph drifted: params={got_params:.6f}M flops={got_flops:.6f}G "
                    f"(expected {expected_params:.6f}M for router_mode={args.router_mode})"
                )
            if args.router_mode == "off":
                if got_flops is None or abs(got_flops - V1_FLOPS_G) > 1e-5 * V1_FLOPS_G:
                    raise SystemExit(
                        f"v1_tier deployment graph drifted: flops={got_flops!r}G (expected {V1_FLOPS_G}G)"
                    )
            else:
                # The two routers add 8,258 params and 4,476,928 Conv1x1 MACs at 256x256
                # (0.42% of C1). Require the measured delta in this window and record it.
                lo, hi = V1_FLOPS_G * 1.002, V1_FLOPS_G * 1.010
                if got_flops is None or not (lo <= got_flops <= hi):
                    raise SystemExit(
                        f"v1_tier deploy graph (router v3) flops={got_flops!r}G outside "
                        f"expected window [{lo:.6f}, {hi:.6f}]G"
                    )
                complexity["c1_flops_g"] = V1_FLOPS_G
                complexity["router_params"] = V3_ROUTER_PARAMS
                complexity["router_macs_theory"] = V3_ROUTER_MACS
                complexity["router_flops_delta_g"] = got_flops - V1_FLOPS_G
        if not resume_path:
            os.makedirs(run_dir, exist_ok=True)
            os.makedirs(ckpt_dir, exist_ok=True)
            config = {
                **fresh_config,
                **vars(args),
                "world_size": world,
                "steps_per_epoch": steps_per_epoch,
                "environment": environment_info(),
                "ictpd_bank": bank_info,
                "ictpd_v4_center_stats": stats_info,
                "innovation": {
                    "ictpd_mode": args.ictpd_mode,
                    "ecsr_mode": args.ecsr_mode,
                    "router_mode": args.router_mode,
                    "impl_version": impl_version(args),
                    "policy": args.innovation_policy,
                    "ictpd_weight": args.ictpd_weight,
                    "ecsr_weight": args.ecsr_weight,
                    "start": args.innovation_start,
                    "ramp": args.innovation_ramp,
                    "decay_start": args.innovation_decay_start,
                    "end": args.innovation_end,
                    "ecsr_student_start": args.ecsr_student_start,
                    "ictpd_student_start": args.ictpd_student_start,
                    "evidence_start": int(getattr(args, "evidence_start", 10)),
                },
                "hash_note": "split_fingerprints.sha256 is full SHA256; sha256_16 is the legacy truncated form",
            }
            with open(os.path.join(run_dir, "complexity.json"), "w") as f:
                json.dump(complexity, f, indent=2)
            with open(os.path.join(run_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2)
        print(
            f"[model] deploy={complexity['deploy_params_m']:.3f}M train={complexity['train_params_m']:.3f}M "
            f"flops={complexity['flops_g']:.3f}G @ {args.crop_size}",
            flush=True,
        )
    if distributed:
        dist.barrier()

    if distributed:
        # During the warm-up epochs the innovation terms are scaled by ramp=0, so the
        # auxiliary losses exist in the graph but contribute nothing; their parameters
        # legitimately receive no gradient until the ramp starts.
        innovations_on = args.ictpd_mode != "off" or args.ecsr_mode != "off"
        ddp_model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=innovations_on,
        )
    else:
        ddp_model = model

    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)

    ema = run10.make_ema(model, args) if c10 else None
    start_epoch = 0
    best_f1 = -1.0 if paired else 0.0
    if prefix is not None:
        start_epoch, best_f1 = run7.start_branch(
            prefix, ddp_model, optimizer, args, train_generator, run_dir, ckpt_dir, complexity, ema=ema)
        del prefix
    if resume_path:
        ckpt = load_checkpoint(resume_path, ddp_model, optimizer, device=device, ema=ema)
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_f1 = float(ckpt.get("best_f1", 0.0))
        restore_rng(ckpt, train_generator)
        csv_path = os.path.join(run_dir, "train_log.csv")
        with open(csv_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows or int(rows[-1]["epoch"]) != start_epoch - 1:
            raise RuntimeError(
                "resume: last csv epoch does not match checkpoint epoch; resolve manually (no auto-pick)"
            )
        if start_epoch > end_epoch:
            raise SystemExit(f"resume: checkpoint epoch {start_epoch - 1} is beyond epochs={end_epoch}")
        if is_main_process():
            history = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "resume_path": os.path.abspath(resume_path),
                "start_epoch": start_epoch,
                "best_f1": best_f1,
                "git_commit": git_commit(),
                "impl_version": impl_version(args),
                "argv": list(sys.argv),
                "environment": environment_info(),
            }
            with open(os.path.join(run_dir, "resume_history.jsonl"), "a") as fh:
                fh.write(json.dumps(history) + "\n")
            print(f"[resume] {resume_path} -> epoch {start_epoch}, best_f1={best_f1:.4f}", flush=True)

    csv_path = os.path.join(run_dir, "train_log.csv")
    csv_fields = [
        "epoch", "global_step", "loss", "ce", "lovasz", "lr_backbone", "lr_head",
        "recall", "precision", "oa", "f1", "iou", "kappa",
        "params_m", "flops_g", "seconds", "best_f1",
        "eval_split", "protocol", "tp", "fp", "tn", "fn", "pred_fg_ratio", "gt_fg_ratio",
        "main_loss", "aux2_loss", "aux3_loss", "train_params_m",
    ]
    innovation_on = args.ictpd_mode != "off" or args.ecsr_mode != "off"
    use_v5 = (
        impl_version_num(args) >= 5
        or args.ictpd_mode.startswith(("v5_", "v6_"))
        or args.ecsr_mode.startswith(("v5_", "v6_"))
    )
    use_v6 = (
        impl_version_num(args) >= 6
        or args.ictpd_mode.startswith("v6_")
        or args.ecsr_mode.startswith("v6_")
    )
    active_innov_fields = (
        list(INNOV_CSV_FIELDS)
        + (V5_INNOV_FIELDS if use_v5 else [])
        + (V6_INNOV_FIELDS if use_v6 else [])
    )
    if partitioned:
        if c10:
            from models.innovations.ictpd_v10 import I10_FIELDS as i_fields
            from models.innovations.ecsr_v10 import E10_FIELDS as e_fields
            csv_fields.extend(run10.VAL_FIELDS)
        elif args.impl_version_num == 9:
            from models.innovations.ictpd_v9 import I9_FIELDS as i_fields
            from models.innovations.ecsr_v9 import E9_FIELDS as e_fields
        else:
            from models.innovations.ictpd_v8 import I8_FIELDS as i_fields
            from models.innovations.ecsr_v8 import E8_FIELDS as e_fields
        csv_fields.extend(run8.ERROR_FIELDS)
        active_innov_fields = ["ictpd_loss", "ecsr_loss", "evidence_active", *i_fields, *e_fields]
        if c10:
            active_innov_fields.extend(run10.TRAIN_FIELDS)
    elif paired:
        from models.innovations.ictpd_v7 import I7_FIELDS
        from models.innovations.ecsr_v7 import E7_FIELDS
        active_innov_fields = ["ictpd_loss", "ecsr_loss", "evidence_active", *I7_FIELDS, *E7_FIELDS]
    if args.version == "v1_tier" or innovation_on:
        csv_fields = csv_fields + active_innov_fields
    if args.innovation_policy == "pulse":
        csv_fields = csv_fields + RUN2_CSV_FIELDS
    header = csv_fields
    if is_main_process():
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(header)
        else:
            with open(csv_path, newline="") as fh:
                header = next(csv.reader(fh))
            missing_cols = [col for col in csv_fields if col not in header]
            if missing_cols:
                raise RuntimeError(f"resume: existing CSV header lacks columns: {missing_cols}")

    diag_epochs = diagnostic_epochs(args)
    save_raw_start = c10 and args.dataset == "SYSU-CD-256" and not (innovation_on or prefix_run or args.run10_raw)
    if save_raw_start:
        diag_epochs.add(19)
    last_epoch_peak = {}
    for epoch in range(start_epoch, end_epoch):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if partitioned:
            train_set.set_epoch(epoch)
        losses = train_one_epoch(
            ddp_model, train_loader, optimizer, device, epoch, steps_per_epoch, total_steps, args, print_fn=print, ema=ema
        )
        grad_diag = losses.pop("_grad_diag", None)
        metrics = None
        if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1):
            metrics = evaluate(
                ema if ema is not None else ddp_model, eval_set, device, batch_size=args.eval_batch_size,
                num_workers=args.eval_workers, amp=not args.no_amp, error_partition=partitioned
            )
        elapsed = time.time() - t0

        if is_main_process():
            if paired and not c10 and run7.PREFIX_EPOCHS <= epoch < 10:
                run7.compare_early_epoch(args, dict(metrics, epoch=epoch, main_loss=f"{losses['main']:.6f}"))
            last_epoch_peak = {
                "peak_alloc_mb": losses.get("peak_alloc_mb"),
                "peak_reserved_mb": losses.get("peak_reserved_mb"),
            }
            f1 = metrics["f1"] if metrics else float("nan")
            improved = metrics is not None and f1 > best_f1
            if improved:
                best_f1 = f1
            last_path = os.path.join(ckpt_dir, "last.pth")
            save_checkpoint(last_path, ddp_model, optimizer, epoch, best_f1, args, metrics, train_generator, ema=ema)
            if epoch in diag_epochs:
                diag_path = os.path.join(ckpt_dir, f"diagnostic_epoch_{epoch:03d}.pth")
                save_checkpoint(diag_path, ddp_model, optimizer, epoch, best_f1, args, metrics, train_generator, ema=ema)
            if improved:
                best_path = os.path.join(ckpt_dir, f"{args.dataset}_best_F1={best_f1:.4f}.pth")
                save_checkpoint(best_path, ddp_model, optimizer, epoch, best_f1, args, metrics, train_generator, ema=ema)
                remove_old_best(ckpt_dir, best_path)
                with open(os.path.join(run_dir, "summary.json"), "w") as f:
                    json.dump({
                        "dataset": args.dataset, "run": args.run, "protocol": args.protocol,
                        "eval_split": eval_split, "best_f1": best_f1, "best_epoch": epoch,
                        "best_checkpoint": best_path,
                        "best_checkpoint_sha256": _sha256(best_path),
                        "seed": args.seed, "epochs_planned": args.epochs,
                        "impl_version": impl_version(args),
                        "router_mode": args.router_mode,
                        "params_m": complexity.get("deploy_params_m"),
                        "train_params_m": complexity.get("train_params_m"),
                        "flops_g": complexity.get("flops_g"),
                        "innovation": {
                            "ictpd_mode": args.ictpd_mode, "ecsr_mode": args.ecsr_mode,
                            "router_mode": args.router_mode,
                            "policy": args.innovation_policy,
                            "start": args.innovation_start, "ramp": args.innovation_ramp,
                            "decay_start": args.innovation_decay_start, "end": args.innovation_end,
                            "ecsr_student_start": args.ecsr_student_start,
                            "ictpd_student_start": args.ictpd_student_start,
                            "evidence_start": int(getattr(args, "evidence_start", 10)),
                            "ictpd_weight": args.ictpd_weight, "ecsr_weight": args.ecsr_weight,
                        },
                    }, f, indent=2)

            row = {
                "epoch": epoch,
                "global_step": epoch * steps_per_epoch + steps_per_epoch,
                "loss": f"{losses['loss']:.6f}",
                "ce": f"{losses['ce']:.6f}",
                "lovasz": f"{losses['lovasz']:.6f}",
                "lr_backbone": f"{optimizer.param_groups[0]['lr']:.3e}",
                "lr_head": f"{optimizer.param_groups[1]['lr']:.3e}",
                "recall": f"{metrics['recall']:.6f}" if metrics else "",
                "precision": f"{metrics['precision']:.6f}" if metrics else "",
                "oa": f"{metrics['oa']:.6f}" if metrics else "",
                "f1": f"{metrics['f1']:.6f}" if metrics else "",
                "iou": f"{metrics['iou']:.6f}" if metrics else "",
                "kappa": f"{metrics['kappa']:.6f}" if metrics else "",
                "params_m": f"{complexity.get('deploy_params_m', 0):.4f}",
                "flops_g": f"{complexity.get('flops_g', 0):.4f}",
                "seconds": f"{elapsed:.1f}",
                "best_f1": f"{best_f1:.6f}",
                "eval_split": eval_split,
                "protocol": args.protocol,
                "tp": metrics["tp"] if metrics else "",
                "fp": metrics["fp"] if metrics else "",
                "tn": metrics["tn"] if metrics else "",
                "fn": metrics["fn"] if metrics else "",
                "pred_fg_ratio": f"{metrics['pred_fg_ratio']:.6f}" if metrics else "",
                "gt_fg_ratio": f"{metrics['gt_fg_ratio']:.6f}" if metrics else "",
                "main_loss": f"{losses['main']:.6f}",
                "aux2_loss": f"{losses['aux2']:.6f}" if args.deep_supervision else "",
                "aux3_loss": f"{losses['aux3']:.6f}" if args.deep_supervision else "",
                "train_params_m": f"{complexity.get('train_params_m', 0):.4f}",
            }
            if partitioned:
                row.update({key: metrics[key] for key in run8.ERROR_FIELDS})
                if c10:
                    row.update({key: metrics[key] for key in run10.VAL_FIELDS})
            for key in RUN2_CSV_FIELDS:
                if key in ("train_graph_params_m", "trainable_params_m", "frozen_params_m"):
                    row[key] = f"{complexity.get(key, 0):.6f}"
                elif key == "innovation_policy":
                    row[key] = args.innovation_policy
                elif key in ("i_weight_eff", "e_weight_eff", "i_teacher_loss", "e_teacher_loss",
                             "main_grad_norm", "aux_grad_norm", "peak_alloc_mb", "peak_reserved_mb"):
                    value = losses.get(key)
                    row[key] = "" if value is None else f"{float(value):.6f}"
            innovation_keys = [k for k in active_innov_fields if k in losses]
            for key in innovation_keys:
                row[key] = fmt_innov_value(key, losses[key])
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writerow({k: row.get(k, "") for k in header})
            if args.innovation_policy == "pulse":
                entry = {
                    "epoch": epoch,
                    "innovation_policy": args.innovation_policy,
                    "i_weight_eff": float(losses.get("i_weight_eff", 0.0)),
                    "e_weight_eff": float(losses.get("e_weight_eff", 0.0)),
                    "i_teacher_loss": losses.get("i_teacher_loss"),
                    "e_teacher_loss": losses.get("e_teacher_loss"),
                    "peak_alloc_mb": losses.get("peak_alloc_mb"),
                    "peak_reserved_mb": losses.get("peak_reserved_mb"),
                    "main_loss": float(losses.get("main", 0.0)),
                    "total_loss": float(losses.get("loss", 0.0)),
                }
                if c10:
                    entry["detail_groups"] = metrics["detail_groups"]
                if not paired:
                    entry["innovation_ramp"] = float(losses.get("innovation_ramp", 0.0))
                    entry["i2_active"] = entry["i_weight_eff"] > 0
                    entry["e2_student_active"] = entry["e_weight_eff"] > 0
                for key in active_innov_fields:
                    value = losses.get(key)
                    if value is None:
                        entry[key] = 0 if key.endswith("_n") else None
                    elif key.endswith("_n"):
                        entry[key] = int(value)
                    else:
                        entry[key] = float(value)
                with open(os.path.join(run_dir, "innovation_stats.jsonl"), "a") as f:
                    f.write(json.dumps(entry) + "\n")
            elif innovation_keys:
                with open(os.path.join(run_dir, "innovation_stats.jsonl"), "a") as f:
                    f.write(json.dumps({"epoch": epoch, **{k: losses[k] for k in innovation_keys}}) + "\n")
            if save_raw_start and epoch == 19:
                run8.save_photo_control(run_dir, ckpt_dir, epoch=19)
            if partitioned and not c10 and epoch == 59 and args.dataset == "SYSU-CD-256" and not innovation_on:
                run8.save_photo_control(run_dir, ckpt_dir)
            if grad_diag:
                with open(os.path.join(run_dir, "grad_diag.jsonl"), "a") as f:
                    for item in grad_diag:
                        f.write(json.dumps({"epoch": epoch, **item}) + "\n")
            if metrics:
                log_terms = (("ictpd_loss", "ecsr_loss", "i_weight_eff", "e_weight_eff") if paired
                             else ("ictpd_loss", "ecsr_loss", "innovation_ramp"))
                print(
                    f"[epoch {epoch}] loss={losses['loss']:.4f} F1={metrics['f1']:.4f} "
                    f"Rec={metrics['recall']:.4f} Pre={metrics['precision']:.4f} OA={metrics['oa']:.4f} "
                    f"IoU={metrics['iou']:.4f} Kappa={metrics['kappa']:.4f} "
                    f"params={complexity.get('deploy_params_m', 0):.3f}M flops={complexity.get('flops_g', 0):.3f}G "
                    f"time={elapsed:.0f}s best={best_f1:.4f}"
                    + (
                        " " + " ".join(
                            f"{k}={losses[k]:.{6 if paired else 4}f}" for k in log_terms
                            if k in losses
                        )
                        if innovation_on else ""
                    ),
                    flush=True,
                )
            if "peak_reserved_mb" in losses:
                print(
                    f"[mem] epoch={epoch} peak_alloc_mb={losses.get('peak_alloc_mb'):.1f} "
                    f"peak_reserved_mb={losses.get('peak_reserved_mb'):.1f}",
                    flush=True,
                )
        if distributed:
            dist.barrier()

    if is_main_process():
        summary_path = os.path.join(run_dir, "summary.json")
        summary = json.loads(open(summary_path).read()) if os.path.exists(summary_path) else {}
        best_path = summary.get("best_checkpoint")
        if best_path and os.path.exists(best_path):
            summary["best_checkpoint_sha256"] = _sha256(best_path)
        summary.update({
            "dataset": args.dataset,
            "run": args.run,
            "protocol": args.protocol,
            "eval_split": eval_split,
            "best_f1": best_f1,
            "seed": args.seed,
            "epochs": end_epoch,
            "impl_version": impl_version(args),
            "router_mode": args.router_mode,
            "peak_alloc_mb": last_epoch_peak.get("peak_alloc_mb"),
            "peak_reserved_mb": last_epoch_peak.get("peak_reserved_mb"),
            "params_m": complexity.get("deploy_params_m"),
            "train_params_m": complexity.get("train_params_m"),
            "flops_g": complexity.get("flops_g"),
            "csv": csv_path,
            "ictpd_bank": bank_info,
            "ictpd_v4_center_stats": stats_info,
            "innovation": {
                "ictpd_mode": args.ictpd_mode,
                "ecsr_mode": args.ecsr_mode,
                "router_mode": args.router_mode,
                "policy": args.innovation_policy,
                "start": args.innovation_start,
                "ramp": args.innovation_ramp,
                "decay_start": args.innovation_decay_start,
                "end": args.innovation_end,
                "ecsr_student_start": args.ecsr_student_start,
                "ictpd_student_start": args.ictpd_student_start,
                "evidence_start": int(getattr(args, "evidence_start", 10)),
                "ictpd_weight": args.ictpd_weight,
                "ecsr_weight": args.ecsr_weight,
            },
            "test_pending": args.protocol == "strict",
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        if paired:
            summary.update(run7.cost_summary(csv_path, args, steps_per_epoch, summary["best_epoch"]))
        if c10:
            summary.update(architecture=args.architecture, run10_raw=args.run10_raw, sysu_ema=args.sysu_ema,
                           validation_weights="ema" if ema is not None and summary["best_epoch"] >= 5 else "online")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[done] best_f1={best_f1:.4f} -> {run_dir}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
