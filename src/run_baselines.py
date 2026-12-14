"""
Cycle 0 Baseline Verification Runner for JEPA Breakthrough Lab.

Executes all 9 late-2025/2026 JEPA baselines across 3 deterministic seeds (0, 1, 2) on:
  1. PushT-Clean
  2. PushT-Distractor (+ zero-shot OOD evaluation on PushT-OOD-Distractor)
  3. PointMaze-U (distractor U-Maze + clean U-Maze evaluation check & PointMaze-Clean benchmark)
  4. MultiObject-Contact (two-timescale contact arena + static & orbiting distractors)

Incrementally checkpoints after each environment finishes and saves final structured JSON results to:
  /home/agentic_works/video-studio/projects/jepa-breakthrough-lab/lab/results_cycle0_baselines.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch

from baselines import BASELINE_NAMES, train_baseline
from envs import MultiObjectEnv, PointMazeEnv, PushTEnv, make_env, set_seed
from eval_mpc import evaluate_model


def aggregate_seed_metrics(seed_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean +/- std across seeds for all scalar metrics."""
    agg: Dict[str, Any] = {}
    if not seed_records:
        return agg

    keys = list(seed_records[0].keys())
    for k in keys:
        v0 = seed_records[0][k]
        if isinstance(v0, bool):
            vals = [1.0 if bool(r[k]) else 0.0 for r in seed_records]
            agg[f"{k}_rate"] = round(float(np.mean(vals)), 4)
        elif isinstance(v0, (int, float)):
            vals = [float(r[k]) for r in seed_records]
            agg[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
            }
        elif isinstance(v0, dict):
            sub_agg: Dict[str, Any] = {}
            for sk in v0.keys():
                svals = [float(r[k][sk]) for r in seed_records]
                sub_agg[sk] = {
                    "mean": round(float(np.mean(svals)), 4),
                    "std": round(float(np.std(svals, ddof=0)), 4),
                }
            agg[k] = sub_agg
    return agg


def compute_dataset_diagnostics(env_name: str, frames: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> Dict[str, float]:
    """Verify physical dataset statistics (contact ratios, resting frame fractions, zero-action fractions)."""
    info: Dict[str, float] = {
        "n_episodes": int(frames.shape[0]),
        "ep_len": int(actions.shape[1]),
        "near_zero_action_frac": round(float((actions.norm(dim=-1) < 0.015).to(torch.float32).mean().item()), 4),
    }
    if "PushT" in env_name:
        db = (states[:, 1:, 2:4] - states[:, :-1, 2:4]).norm(dim=-1) + (states[:, 1:, 4] - states[:, :-1, 4]).abs()
        contact_frac = float((db > 1e-6).to(torch.float32).mean().item())
        info["contact_step_frac"] = round(contact_frac, 4)
        info["resting_step_frac"] = round(1.0 - contact_frac, 4)
        info["pre_contact_frame_frac"] = round(float((states[:, :, 5] == 0.0).to(torch.float32).mean().item()), 4)
    elif "PointMaze" in env_name:
        info["wall_collision_step_frac"] = round(float(states[:, 1:, 2].mean().item()), 4)
    elif "MultiObject" in env_name:
        dp = (states[:, 1:, 2:4] - states[:, :-1, 2:4]).norm(dim=-1)
        dh = (states[:, 1:, 6:8] - states[:, :-1, 6:8]).norm(dim=-1)
        info["light_puck_move_frac"] = round(float((dp > 1e-5).to(torch.float32).mean().item()), 4)
        info["heavy_block_move_frac"] = round(float((dh > 1e-5).to(torch.float32).mean().item()), 4)
        info["heavy_pre_contact_frame_frac"] = round(float((states[:, :, 8] == 0.0).to(torch.float32).mean().item()), 4)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 0 JEPA World Model Baseline Suite")
    parser.add_argument("--n-eps", type=int, default=400)
    parser.add_argument("--ep-len", type=int, default=40)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-tasks", type=int, default=28)
    parser.add_argument(
        "--out",
        type=str,
        default="/home/agentic_works/video-studio/projects/jepa-breakthrough-lab/lab/results_cycle0_baselines.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        _ = torch.zeros(1, device=device)
        torch.cuda.synchronize()

    t_suite_start = time.perf_counter()

    train_envs = [
        "PushT-Clean",
        "PushT-Distractor",
        "PointMaze-U",
        "MultiObject-Contact",
    ]

    all_eval_envs = [
        "PushT-Clean",
        "PushT-Distractor",
        "PushT-OOD-Distractor",
        "PointMaze-U",
        "PointMaze-Clean",
        "MultiObject-Contact",
    ]

    per_seed: Dict[str, Dict[str, Dict[str, Any]]] = {
        e: {b: {} for b in BASELINE_NAMES} for e in all_eval_envs
    }
    dataset_stats: Dict[str, Any] = {}
    completed_eval_envs: List[str] = []

    def save_results_json(is_complete: bool = False) -> float:
        """Atomically checkpoint current summary + per_seed results to disk."""
        summary_cur: Dict[str, Dict[str, Any]] = {}
        for e_name in all_eval_envs:
            b_summaries: Dict[str, Any] = {}
            for bname in BASELINE_NAMES:
                records = [per_seed[e_name][bname][str(s)] for s in args.seeds if str(s) in per_seed[e_name][bname]]
                if records:
                    b_summaries[bname] = aggregate_seed_metrics(records)
            if b_summaries:
                summary_cur[e_name] = b_summaries

        elapsed_sec = round(time.perf_counter() - t_suite_start, 2)
        payload = {
            "metadata": {
                "cycle": 0,
                "status": "complete" if is_complete else "in_progress",
                "completed_eval_envs": list(completed_eval_envs),
                "n_baselines": len(BASELINE_NAMES),
                "baselines": list(BASELINE_NAMES),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "pytorch_version": torch.__version__,
                "seeds": args.seeds,
                "n_eps": args.n_eps,
                "ep_len": args.ep_len,
                "n_steps": args.n_steps,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "n_planning_tasks": args.n_tasks,
                "total_wall_clock_sec": elapsed_sec,
                "dataset_diagnostics": dataset_stats,
            },
            "summary": summary_cur,
            "per_seed": per_seed,
        }
        out_abs = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        tmp_path = f"{out_abs}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        os.replace(tmp_path, out_abs)
        return elapsed_sec

    print(
        f"=== Starting Cycle 0 JEPA Baseline Suite on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ===",
        flush=True,
    )
    print(
        f"Baselines: {len(BASELINE_NAMES)} | Seeds: {args.seeds} | Steps: {args.n_steps} | Batch: {args.batch_size}",
        flush=True,
    )

    for env_name in train_envs:
        env = make_env(env_name, device=device)
        ood_env = make_env("PushT-OOD-Distractor", device=device) if env_name == "PushT-Distractor" else None
        pm_clean_env = make_env("PointMaze-Clean", device=device) if env_name == "PointMaze-U" else None

        for seed in args.seeds:
            set_seed(seed)
            # Generate offline dataset in GPU VRAM; `states` used ONLY for dataset sanity diagnostics, NEVER passed to train_baseline
            frames, actions, states = env.generate_offline_dataset(
                n_eps=args.n_eps, ep_len=args.ep_len, seed=100 + seed
            )
            if seed == args.seeds[0]:
                dataset_stats[env_name] = compute_dataset_diagnostics(env_name, frames, actions, states)
                print(f"\n[{env_name}] Dataset stats: {dataset_stats[env_name]}", flush=True)
            del states

            for bname in BASELINE_NAMES:
                model, train_info = train_baseline(
                    baseline_name=bname,
                    frames=frames,
                    actions=actions,
                    seed=seed,
                    n_steps=args.n_steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                )

                eval_res = evaluate_model(
                    model=model,
                    env=env,
                    seed=seed,
                    n_planning_tasks=args.n_tasks,
                )
                eval_res["train_time_sec"] = train_info["train_time_sec"]
                eval_res["final_pred_loss"] = round(train_info["pred"], 5)
                eval_res["final_reg_loss"] = round(train_info["reg"], 5)
                per_seed[env_name][bname][str(seed)] = eval_res

                msg = (
                    f"  {env_name:19s} | s={seed} | {bname:12s} | "
                    f"tr={train_info['train_time_sec']:4.2f}s ev={eval_res['eval_time_sec']:4.2f}s | "
                    f"rH={eval_res['rankme_H']:5.1f} rZ={eval_res['rankme_Z']:4.1f} | "
                    f"CEM={eval_res['cem_success_rate']:.3f} GD={eval_res['gd_success_rate']:.3f} "
                    f"stGD={eval_res['gd_stall_rate']:.3f}"
                )
                print(msg, flush=True)

                # Zero-shot OOD Distractor evaluation for models trained on PushT-Distractor
                if ood_env is not None:
                    ood_res = evaluate_model(
                        model=model,
                        env=ood_env,
                        seed=seed,
                        eval_mode="ood_distractor",
                        n_planning_tasks=args.n_tasks,
                    )
                    ood_res["train_time_sec"] = train_info["train_time_sec"]
                    per_seed["PushT-OOD-Distractor"][bname][str(seed)] = ood_res
                    print(
                        f"  {'PushT-OOD-Distractor':19s} | s={seed} | {bname:12s} | "
                        f"zero-shot ev={ood_res['eval_time_sec']:4.2f}s | "
                        f"CEM={ood_res['cem_success_rate']:.3f} GD={ood_res['gd_success_rate']:.3f} "
                        f"stGD={ood_res['gd_stall_rate']:.3f}",
                        flush=True,
                    )

                del model

            del frames, actions
            if device.type == "cuda":
                torch.cuda.empty_cache()

        completed_eval_envs.append(env_name)
        if ood_env is not None:
            completed_eval_envs.append("PushT-OOD-Distractor")
        ck_sec = save_results_json(is_complete=False)
        print(f"  [Checkpoint] Saved partial results ({completed_eval_envs}) at {ck_sec:.1f}s -> {args.out}", flush=True)

        # For PointMaze-U, also run clean U-Maze training check across all 9 baselines
        # so PointMaze-Clean proves the Euclidean-vs-Geodesic wall trap independently of distractors!
        if pm_clean_env is not None:
            for seed in args.seeds:
                set_seed(seed)
                fc, ac, sc = pm_clean_env.generate_offline_dataset(
                    n_eps=args.n_eps, ep_len=args.ep_len, seed=200 + seed
                )
                if seed == args.seeds[0]:
                    dataset_stats["PointMaze-Clean"] = compute_dataset_diagnostics("PointMaze-Clean", fc, ac, sc)
                    print(f"\n[PointMaze-Clean] Dataset stats: {dataset_stats['PointMaze-Clean']}", flush=True)
                del sc
                for bname in BASELINE_NAMES:
                    mc, tic = train_baseline(
                        baseline_name=bname,
                        frames=fc,
                        actions=ac,
                        seed=seed,
                        n_steps=750,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        device=device,
                    )
                    rc = evaluate_model(mc, pm_clean_env, seed=seed, n_planning_tasks=args.n_tasks)
                    rc["train_time_sec"] = tic["train_time_sec"]
                    rc["final_pred_loss"] = round(tic["pred"], 5)
                    rc["final_reg_loss"] = round(tic["reg"], 5)
                    per_seed["PointMaze-Clean"][bname][str(seed)] = rc
                    print(
                        f"  {'PointMaze-Clean':19s} | s={seed} | {bname:12s} | "
                        f"tr={tic['train_time_sec']:4.2f}s ev={rc['eval_time_sec']:4.2f}s | "
                        f"geoS={rc['geodesic_spearman']:.3f} eucS={rc['euclid_spearman']:.3f} | "
                        f"CEM={rc['cem_success_rate']:.3f} GD={rc['gd_success_rate']:.3f} stGD={rc['gd_stall_rate']:.3f}",
                        flush=True,
                    )
                    del mc
                del fc, ac
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            completed_eval_envs.append("PointMaze-Clean")
            ck_sec = save_results_json(is_complete=False)
            print(f"  [Checkpoint] Saved partial results ({completed_eval_envs}) at {ck_sec:.1f}s -> {args.out}", flush=True)

    total_sec = save_results_json(is_complete=True)
    print(f"\n=== Cycle 0 Suite Complete in {total_sec:.1f}s ({total_sec/60.0:.2f} min). Saved to {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
