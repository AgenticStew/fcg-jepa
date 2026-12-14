#!/usr/bin/env python3
"""
One-command reproduction & verification CLI for Factorized Causal-Geometric JEPA (FCG-JEPA).

Examples:
  python reproduce.py --print-tables   # Instant (CPU): print verified 6-seed tables from results/
  python reproduce.py --figures        # Instant (CPU): regenerate all 5 PDF/PNG paper figures
  python reproduce.py --quick          # ~60s (1 GPU): live seed-0 sanity check on PointMaze-U & PushT-Distractor
  python reproduce.py --verify6        # Full 6-seed camera-ready benchmark (168 tasks/regime)
  python reproduce.py --ablations      # Full 7-row isolated component ablation study
  python reproduce.py --baselines      # Full Cycle 0 9-baseline survey (3 seeds x 6 regimes)
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, "src")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def rhu(val, ndigits=1):
    """Standard half-up rounding matching paper tables and figures."""
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return float(Decimal(f"{float(val):.10f}").quantize(q, rounding=ROUND_HALF_UP))


def print_tables():
    c4_path = os.path.join(RESULTS_DIR, "results_cycle4_final.json")
    ab_path = os.path.join(RESULTS_DIR, "results_cycle4_ablations.json")
    c4 = json.load(open(c4_path))
    ab = json.load(open(ab_path))

    print("\n=== FCG-JEPA: 6-Seed Camera-Ready Summary (N=6 seeds, 168 closed-loop tasks/regime) ===")
    for env in ["PointMaze-U", "PointMaze-Clean", "PushT-Clean", "PushT-Distractor", "PushT-OOD-Distractor", "MultiObject-Contact"]:
        print(f"\n[{env}]")
        header = f"  {'Method':18s} | {'CEM ↑':13s} | {'GD ↑':13s} | {'GD Stall ↓':10s} | {'Key Probe R² ↑':16s} | {'dDyn / dSt ↓':15s} | {'NullDrift ↓':11s}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for m in ["sigreg", "polarreg", "slow_svreg", "ac_mtm", "fcg_jepa_noaug", "fcg_jepa"]:
            d = c4["summary"][env][m]
            cem = f"{rhu(d['cem_success_rate']['mean']*100, 1):5.1f}±{rhu(d['cem_success_rate']['std']*100, 1):4.1f}%"
            gd = f"{rhu(d['gd_success_rate']['mean']*100, 1):5.1f}±{rhu(d['gd_success_rate']['std']*100, 1):4.1f}%"
            st = f"{rhu(d['gd_stall_rate']['mean']*100, 1):5.1f}%"
            if "heavy_resting_r2" in d:
                kp = f"hvy={rhu(d['heavy_resting_r2']['mean'], 3):+.3f}"
            elif "block_resting_r2" in d:
                kp = f"blk={rhu(d['block_resting_r2']['mean'], 3):+.3f}"
            elif "geodesic_spearman" in d:
                kp = f"geoS={rhu(d['geodesic_spearman']['mean'], 3):+.3f}"
            else:
                kp = f"ag={rhu(d['agent_r2']['mean'], 3):+.3f}"
            if "distractor_dyn_r2" in d and "distractor_static_r2" in d:
                dist = f"{rhu(d['distractor_dyn_r2']['mean'], 3):+.3f} / {rhu(d['distractor_static_r2']['mean'], 3):+.3f}"
            else:
                dist = "clean"
            nd = f"{rhu(d['null_action_drift']['mean'], 3):.3f}"
            print(f"  {m:18s} | {cem:13s} | {gd:13s} | {st:10s} | {kp:16s} | {dist:15s} | {nd:11s}")

    print("\n=== 7-Row Isolated Component Ablation (PointMaze-U, Seeds 0..2) ===")
    pm = ab["seven_row_summary"]["PointMaze-U"]
    for m in ["fcg_jepa", "fcg_jepa_noaug", "abl_no_kurtosis", "abl_linear_pin", "abl_no_dual_stasis", "c3_tg_wcs", "c1_cap_reg"]:
        d = pm[m]
        print(f"  {m:20s} | CEM: {rhu(d['cem_success_rate']['mean']*100, 1):5.1f}% | GD: {rhu(d['gd_success_rate']['mean']*100, 1):5.1f}% | GD Stall: {rhu(d['gd_stall_rate']['mean']*100, 1):5.1f}% | geoS: {rhu(d['geodesic_spearman']['mean'], 3):.3f}")


def run_quick():
    sys.path.insert(0, SRC_DIR)
    import time
    import torch
    from envs import make_env
    from novel_cycle4 import run_stage1_cycle4_discovery, train_cycle4_variant
    from eval_mpc import evaluate_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running quick seed-0 FCG-JEPA sanity verification on {device}...")
    for env_name in ["PointMaze-U", "PushT-Distractor"]:
        t0 = time.perf_counter()
        env = make_env(env_name, device=device)
        frames, actions, states = env.generate_offline_dataset(n_eps=400, ep_len=40, seed=0)
        del states  # strict zero privileged state labels during training
        s1_cache = run_stage1_cycle4_discovery(frames, actions, seed=0, disc_steps=380, c_wiener=1.65, device=device)
        model, train_info = train_cycle4_variant(
            "fcg_jepa", frames, actions, s1_cache, seed=0, n_steps=850, batch_size=256, lr=1.8e-3, device=device
        )
        n_params = sum(p.numel() for p in model.parameters())
        metrics = evaluate_model(model, env, seed=0, n_planning_tasks=28)
        elapsed = time.perf_counter() - t0
        extra = (
            f"geoS={metrics['geodesic_spearman']:.3f}, gd_stall={metrics['gd_stall_rate']*100:.1f}%"
            if env_name == "PointMaze-U"
            else f"blk_rest_r2={metrics['block_resting_r2']:.3f}, dDyn={metrics['distractor_dyn_r2']:.3f}, dSt={metrics['distractor_static_r2']:.3f}"
        )
        print(
            f"  [{env_name}] params={n_params:,} | total={elapsed:.1f}s | "
            f"CEM={metrics['cem_success_rate']*100:.1f}% | GD={metrics['gd_success_rate']*100:.1f}% | {extra}"
        )


def main():
    p = argparse.ArgumentParser(description="FCG-JEPA Reproduction & Verification Suite")
    p.add_argument("--print-tables", action="store_true", help="Print exact verified 6-seed & ablation tables from results/")
    p.add_argument("--figures", action="store_true", help="Regenerate all 5 PDF & PNG paper figures from results/")
    p.add_argument("--quick", action="store_true", help="Run ~60s live seed-0 GPU sanity check on PointMaze-U & PushT-Distractor")
    p.add_argument("--verify6", action="store_true", help="Run full 6-seed camera-ready benchmark (~15 min on RTX 5090)")
    p.add_argument("--ablations", action="store_true", help="Run full 7-row isolated ablation study")
    p.add_argument("--baselines", action="store_true", help="Run full Cycle 0 9-baseline survey")
    args = p.parse_args()

    if not any(vars(args).values()):
        args.print_tables = True

    if args.print_tables:
        print_tables()
    if args.figures:
        subprocess.run([sys.executable, os.path.join(SRC_DIR, "generate_figures.py")], check=True)
    if args.quick:
        run_quick()
    if args.verify6:
        subprocess.run([sys.executable, os.path.join(SRC_DIR, "run_cycle4_final.py"), "--mode", "verify6"], cwd=SRC_DIR, check=True)
    if args.ablations:
        subprocess.run([sys.executable, os.path.join(SRC_DIR, "run_cycle4_final.py"), "--mode", "ablations"], cwd=SRC_DIR, check=True)
    if args.baselines:
        subprocess.run([sys.executable, os.path.join(SRC_DIR, "run_baselines.py")], cwd=SRC_DIR, check=True)


if __name__ == "__main__":
    main()
