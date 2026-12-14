"""
Cycle 1 Novel JEPA Benchmark Runner for JEPA Breakthrough Lab.

Executes all 4 novel Cycle 1 JEPA methods (`c1_cap_reg`, `c1_causal_geodesic`, `c1_dual_causal_h`, `c1_causal_bisim`)
under the EXACT same datasets, seeds (0, 1, 2), training budget (`n_steps=850`, `750` on `PointMaze-Clean`),
and closed-loop CEM / GD-MPC protocol (`n_tasks=28`) as Cycle 0 baselines.

Incrementally checkpoints atomically after each environment finishes to:
  /home/agentic_works/video-studio/projects/jepa-breakthrough-lab/lab/results_cycle1.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import torch

from envs import make_env, set_seed
from eval_mpc import evaluate_model
from novel_cycle1 import NOVEL_METHOD_NAMES, train_novel_method
from run_baselines import aggregate_seed_metrics, compute_dataset_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 1 Novel JEPA World Model Benchmark Suite")
    parser.add_argument("--n-eps", type=int, default=400)
    parser.add_argument("--ep-len", type=int, default=40)
    parser.add_argument("--n-steps", type=int, default=850)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-tasks", type=int, default=28)
    parser.add_argument("--methods", type=str, nargs="+", default=list(NOVEL_METHOD_NAMES))
    parser.add_argument(
        "--envs",
        type=str,
        nargs="+",
        default=["PushT-Clean", "PushT-Distractor", "PointMaze-U", "MultiObject-Contact"],
    )
    parser.add_argument("--skip-ood-and-clean-maze", action="store_true")
    parser.add_argument(
        "--out",
        type=str,
        default="/home/agentic_works/video-studio/projects/jepa-breakthrough-lab/lab/results_cycle1.json",
    )
    args = parser.parse_args()

    for m in args.methods:
        if m not in NOVEL_METHOD_NAMES:
            raise ValueError(f"Unknown method '{m}'. Expected subset of {NOVEL_METHOD_NAMES}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        _ = torch.zeros(1, device=device)
        torch.cuda.synchronize()

    t_suite_start = time.perf_counter()

    all_eval_envs: List[str] = []
    for e in args.envs:
        all_eval_envs.append(e)
        if e == "PushT-Distractor" and not args.skip_ood_and_clean_maze:
            all_eval_envs.append("PushT-OOD-Distractor")
        if e == "PointMaze-U" and not args.skip_ood_and_clean_maze:
            all_eval_envs.append("PointMaze-Clean")

    per_seed: Dict[str, Dict[str, Dict[str, Any]]] = {
        e: {m: {} for m in args.methods} for e in all_eval_envs
    }
    dataset_stats: Dict[str, Any] = {}
    completed_eval_envs: List[str] = []

    def save_results_json(is_complete: bool = False) -> float:
        """Atomically checkpoint current summary + per_seed results to disk."""
        summary_cur: Dict[str, Dict[str, Any]] = {}
        for e_name in all_eval_envs:
            m_summaries: Dict[str, Any] = {}
            for mname in args.methods:
                records = [per_seed[e_name][mname][str(s)] for s in args.seeds if str(s) in per_seed[e_name][mname]]
                if records:
                    m_summaries[mname] = aggregate_seed_metrics(records)
            if m_summaries:
                summary_cur[e_name] = m_summaries

        elapsed_sec = round(time.perf_counter() - t_suite_start, 2)
        payload = {
            "metadata": {
                "cycle": 1,
                "status": "complete" if is_complete else "in_progress",
                "completed_eval_envs": list(completed_eval_envs),
                "n_methods": len(args.methods),
                "methods": list(args.methods),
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
        f"=== Starting Cycle 1 Novel JEPA Suite on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ===",
        flush=True,
    )
    print(
        f"Methods: {args.methods} | Seeds: {args.seeds} | Steps: {args.n_steps} | Batch: {args.batch_size}",
        flush=True,
    )

    for env_name in args.envs:
        env = make_env(env_name, device=device)
        ood_env = (
            make_env("PushT-OOD-Distractor", device=device)
            if (env_name == "PushT-Distractor" and not args.skip_ood_and_clean_maze)
            else None
        )
        pm_clean_env = (
            make_env("PointMaze-Clean", device=device)
            if (env_name == "PointMaze-U" and not args.skip_ood_and_clean_maze)
            else None
        )

        for seed in args.seeds:
            set_seed(seed)
            # Identical offline dataset seeds (`100 + seed`) as Cycle 0 baselines; `states` NEVER passed to training!
            frames, actions, states = env.generate_offline_dataset(
                n_eps=args.n_eps, ep_len=args.ep_len, seed=100 + seed
            )
            if seed == args.seeds[0]:
                dataset_stats[env_name] = compute_dataset_diagnostics(env_name, frames, actions, states)
                print(f"\n[{env_name}] Dataset stats: {dataset_stats[env_name]}", flush=True)
            del states

            for mname in args.methods:
                model, train_info = train_novel_method(
                    method_name=mname,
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
                if "gate_dim" in train_info:
                    eval_res["active_gate_dim"] = round(train_info["gate_dim"], 3)
                if "causal_rank" in train_info:
                    eval_res["active_causal_rank_H"] = round(train_info["causal_rank"], 3)
                per_seed[env_name][mname][str(seed)] = eval_res

                extra_tag = ""
                if "gate_dim" in train_info:
                    extra_tag = f" gD={train_info['gate_dim']:4.1f}"
                elif "causal_rank" in train_info:
                    extra_tag = f" cRk={train_info['causal_rank']:4.1f}"

                msg = (
                    f"  {env_name:19s} | s={seed} | {mname:18s} | "
                    f"tr={train_info['train_time_sec']:4.2f}s ev={eval_res['eval_time_sec']:4.2f}s | "
                    f"rH={eval_res['rankme_H']:5.1f} rZ={eval_res['rankme_Z']:4.1f}{extra_tag} | "
                    f"CEM={eval_res['cem_success_rate']:.3f} GD={eval_res['gd_success_rate']:.3f} "
                    f"stGD={eval_res['gd_stall_rate']:.3f}"
                )
                print(msg, flush=True)

                if ood_env is not None:
                    ood_res = evaluate_model(
                        model=model,
                        env=ood_env,
                        seed=seed,
                        eval_mode="ood_distractor",
                        n_planning_tasks=args.n_tasks,
                    )
                    ood_res["train_time_sec"] = train_info["train_time_sec"]
                    per_seed["PushT-OOD-Distractor"][mname][str(seed)] = ood_res
                    print(
                        f"  {'PushT-OOD-Distractor':19s} | s={seed} | {mname:18s} | "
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

        # Exact match to Cycle 0 `PointMaze-Clean` protocol (`seed=200+seed`, `750` steps when main `n_steps>=750`)
        if pm_clean_env is not None:
            pm_steps = min(750, args.n_steps)
            for seed in args.seeds:
                set_seed(seed)
                fc, ac, sc = pm_clean_env.generate_offline_dataset(
                    n_eps=args.n_eps, ep_len=args.ep_len, seed=200 + seed
                )
                if seed == args.seeds[0]:
                    dataset_stats["PointMaze-Clean"] = compute_dataset_diagnostics("PointMaze-Clean", fc, ac, sc)
                    print(f"\n[PointMaze-Clean] Dataset stats: {dataset_stats['PointMaze-Clean']}", flush=True)
                del sc
                for mname in args.methods:
                    mc, tic = train_novel_method(
                        method_name=mname,
                        frames=fc,
                        actions=ac,
                        seed=seed,
                        n_steps=pm_steps,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        device=device,
                    )
                    rc = evaluate_model(mc, pm_clean_env, seed=seed, n_planning_tasks=args.n_tasks)
                    rc["train_time_sec"] = tic["train_time_sec"]
                    rc["final_pred_loss"] = round(tic["pred"], 5)
                    rc["final_reg_loss"] = round(tic["reg"], 5)
                    if "gate_dim" in tic:
                        rc["active_gate_dim"] = round(tic["gate_dim"], 3)
                    if "causal_rank" in tic:
                        rc["active_causal_rank_H"] = round(tic["causal_rank"], 3)
                    per_seed["PointMaze-Clean"][mname][str(seed)] = rc
                    print(
                        f"  {'PointMaze-Clean':19s} | s={seed} | {mname:18s} | "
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
    print(f"\n=== Cycle 1 Suite Complete in {total_sec:.1f}s ({total_sec/60.0:.2f} min). Saved to {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
