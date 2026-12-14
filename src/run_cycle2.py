"""
Cycle 2 `WCS-JEPA` Benchmark Runner (Cached Stage-1 Whitened Empirical-Wiener Discovery + 3 Stage-2 Variants).

Supports:
  1. `--stage1-only`: Runs the fast Stage-1 Whitened Empirical-Wiener Theorem Pre-Flight Gate across
     specified environments and prints/verifies held-out `y_ctrl` vs `H_disc` linear probes + SNR gaps!
  2. Full Suite: Caches Stage 1 (`y_ctrl`, `y_nc`, `diagnostics`) ONCE per `(env, seed)` (discarding `E_disc`),
     trains `c2_wcs_cap`, `c2_wcs_geo`, and `c2_wcs_inv` under the exact Cycle 0/1 protocol
     (`n_steps=850`, `750` on `PointMaze-Clean`, `n_tasks=28`, `seeds=[0,1,2]`), and saves atomically
     after every environment to `/home/agentic_works/video-studio/projects/jepa-breakthrough-lab/lab/results_cycle2.json`.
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
from novel_cycle2 import (
    CYCLE2_METHOD_NAMES,
    run_stage1_whitened_causal_discovery,
    train_cycle2_variant,
)
from run_baselines import aggregate_seed_metrics, compute_dataset_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 2 WCS-JEPA Suite on RTX 5090")
    parser.add_argument("--n-eps", type=int, default=400)
    parser.add_argument("--ep-len", type=int, default=40)
    parser.add_argument("--n-steps", type=int, default=850)
    parser.add_argument("--disc-steps", type=int, default=380)
    parser.add_argument("--c-wiener", type=float, default=1.65)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-tasks", type=int, default=28)
    parser.add_argument("--methods", type=str, nargs="+", default=list(CYCLE2_METHOD_NAMES))
    parser.add_argument(
        "--envs",
        type=str,
        nargs="+",
        default=["PushT-Clean", "PushT-Distractor", "PointMaze-U", "MultiObject-Contact"],
    )
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--skip-ood-and-clean-maze", action="store_true")
    parser.add_argument(
        "--out",
        type=str,
        default="/home/agentic_works/video-studio/projects/jepa-breakthrough-lab/lab/results_cycle2.json",
    )
    args = parser.parse_args()

    for m in args.methods:
        if m not in CYCLE2_METHOD_NAMES:
            raise ValueError(f"Unknown method '{m}'. Expected subset of {CYCLE2_METHOD_NAMES}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        _ = torch.zeros(1, device=device)
        torch.cuda.synchronize()

    t_suite_start = time.perf_counter()

    if args.stage1_only:
        print(
            f"=== Stage-1 Whitened Empirical-Wiener Theorem Pre-Flight Gate ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) ===",
            flush=True,
        )
        print(f"Envs: {args.envs} | Seeds: {args.seeds} | disc_steps={args.disc_steps} | c_wiener={args.c_wiener}", flush=True)
        for env_name in args.envs:
            env = make_env(env_name, device=device)
            for seed in args.seeds:
                set_seed(seed)
                d_seed = 200 + seed if env_name == "PointMaze-Clean" else 100 + seed
                frames, actions, _ = env.generate_offline_dataset(
                    n_eps=args.n_eps, ep_len=args.ep_len, seed=d_seed
                )
                s1 = run_stage1_whitened_causal_discovery(
                    frames=frames,
                    actions=actions,
                    seed=seed,
                    disc_steps=args.disc_steps,
                    c_wiener=args.c_wiener,
                    env_for_diag=env,
                    device=device,
                )
                print(f"  [{env_name} | s={seed}] ({s1.stage1_sec:.2f}s) -> {s1.diagnostics}", flush=True)
                del frames, actions, s1
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        print(f"=== Stage-1 Pre-Flight Finished in {time.perf_counter() - t_suite_start:.2f}s ===", flush=True)
        return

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
    stage1_per_seed: Dict[str, Dict[str, Any]] = {}
    dataset_stats: Dict[str, Any] = {}
    completed_eval_envs: List[str] = []

    def save_results_json(is_complete: bool = False) -> float:
        summary_cur: Dict[str, Dict[str, Any]] = {}
        for e_name in all_eval_envs:
            m_summaries: Dict[str, Any] = {}
            for mname in args.methods:
                records = [per_seed[e_name][mname][str(s)] for s in args.seeds if str(s) in per_seed[e_name][mname]]
                if records:
                    m_summaries[mname] = aggregate_seed_metrics(records)
            if m_summaries:
                summary_cur[e_name] = m_summaries

        stage1_summary: Dict[str, Any] = {}
        for e_name, s_map in stage1_per_seed.items():
            recs = [s_map[str(s)] for s in args.seeds if str(s) in s_map]
            if recs:
                stage1_summary[e_name] = aggregate_seed_metrics(recs)

        elapsed_sec = round(time.perf_counter() - t_suite_start, 2)
        payload = {
            "metadata": {
                "cycle": 2,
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
                "disc_steps": args.disc_steps,
                "c_wiener": args.c_wiener,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "n_planning_tasks": args.n_tasks,
                "total_wall_clock_sec": elapsed_sec,
                "dataset_diagnostics": dataset_stats,
            },
            "stage1_theorem_summary": stage1_summary,
            "stage1_theorem_per_seed": stage1_per_seed,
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
        f"=== Starting Cycle 2 WCS-JEPA Suite on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ===",
        flush=True,
    )
    print(
        f"Methods: {args.methods} | Seeds: {args.seeds} | Steps: {args.n_steps} | disc_steps: {args.disc_steps} | c_wiener: {args.c_wiener}",
        flush=True,
    )

    def _run_env_block(env_name: str, dataset_seed_base: int, n_steps_run: int, ood_eval_also: bool = False) -> None:
        env = make_env(env_name, device=device)
        ood_env = make_env("PushT-OOD-Distractor", device=device) if ood_eval_also else None
        stage1_per_seed[env_name] = {}

        for seed in args.seeds:
            set_seed(seed)
            frames, actions, states = env.generate_offline_dataset(
                n_eps=args.n_eps, ep_len=args.ep_len, seed=dataset_seed_base + seed
            )
            if seed == args.seeds[0]:
                dataset_stats[env_name] = compute_dataset_diagnostics(env_name, frames, actions, states)
                print(f"\n[{env_name}] Dataset stats: {dataset_stats[env_name]}", flush=True)
            del states

            # Stage 1 runs ONCE per `(env, seed)` and is shared across all 3 Cycle 2 variants!
            s1_cache = run_stage1_whitened_causal_discovery(
                frames=frames,
                actions=actions,
                seed=seed,
                disc_steps=args.disc_steps,
                c_wiener=args.c_wiener,
                env_for_diag=env,
                device=device,
            )
            stage1_per_seed[env_name][str(seed)] = s1_cache.diagnostics
            probe_kv = [
                f"{k.replace('stage1_yctrl_', '')}:{v:.3f}"
                for k, v in s1_cache.diagnostics.items()
                if k.startswith("stage1_yctrl_")
            ]
            print(
                f"  [Stage1 {env_name:15s} | s={seed}] {s1_cache.stage1_sec:4.2f}s | "
                f"r={s1_cache.r_active}/{s1_cache.d_eff} SNR={s1_cache.diagnostics['stage1_max_snr']:.1f}.."
                f"{s1_cache.diagnostics['stage1_min_kept_snr']:.1f} (drop={s1_cache.diagnostics['stage1_next_dropped_snr']:.2f}) | "
                f"probes={probe_kv}",
                flush=True,
            )

            for mname in args.methods:
                model, train_info = train_cycle2_variant(
                    method_name=mname,
                    frames=frames,
                    actions=actions,
                    stage1_cache=s1_cache,
                    seed=seed,
                    n_steps=n_steps_run,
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
                eval_res["stage1_time_sec"] = train_info["stage1_time_sec"]
                eval_res["stage2_time_sec"] = train_info["stage2_time_sec"]
                eval_res["train_time_sec"] = train_info["train_time_sec"]
                eval_res["final_pred_loss"] = round(train_info["pred"], 5)
                eval_res["final_reg_loss"] = round(train_info["reg"], 5)
                eval_res["stage1_r_active"] = s1_cache.r_active
                per_seed[env_name][mname][str(seed)] = eval_res

                if "geodesic_spearman" in eval_res:
                    extra_str = f"geoS={eval_res['geodesic_spearman']:.3f} eucS={eval_res['euclid_spearman']:.3f}"
                else:
                    extra_str = f"rH={eval_res['rankme_H']:5.1f} rZ={eval_res['rankme_Z']:4.1f}"

                print(
                    f"  {env_name:19s} | s={seed} | {mname:12s} | "
                    f"s2={train_info['stage2_time_sec']:4.2f}s ev={eval_res['eval_time_sec']:4.2f}s | "
                    f"{extra_str} | CEM={eval_res['cem_success_rate']:.3f} GD={eval_res['gd_success_rate']:.3f} "
                    f"stGD={eval_res['gd_stall_rate']:.3f}",
                    flush=True,
                )

                if ood_env is not None:
                    ood_res = evaluate_model(
                        model=model,
                        env=ood_env,
                        seed=seed,
                        eval_mode="ood_distractor",
                        n_planning_tasks=args.n_tasks,
                    )
                    ood_res["stage1_time_sec"] = train_info["stage1_time_sec"]
                    ood_res["stage2_time_sec"] = train_info["stage2_time_sec"]
                    ood_res["train_time_sec"] = train_info["train_time_sec"]
                    ood_res["stage1_r_active"] = s1_cache.r_active
                    per_seed["PushT-OOD-Distractor"][mname][str(seed)] = ood_res
                    print(
                        f"  {'PushT-OOD-Distractor':19s} | s={seed} | {mname:12s} | "
                        f"zero-shot ev={ood_res['eval_time_sec']:4.2f}s | "
                        f"CEM={ood_res['cem_success_rate']:.3f} GD={ood_res['gd_success_rate']:.3f} "
                        f"stGD={ood_res['gd_stall_rate']:.3f}",
                        flush=True,
                    )

                del model

            del frames, actions, s1_cache
            if device.type == "cuda":
                torch.cuda.empty_cache()

        completed_eval_envs.append(env_name)
        if ood_env is not None:
            completed_eval_envs.append("PushT-OOD-Distractor")
        ck_sec = save_results_json(is_complete=False)
        print(f"  [Checkpoint] Saved partial results ({completed_eval_envs}) at {ck_sec:.1f}s -> {args.out}", flush=True)

    for env_name in args.envs:
        do_ood = (env_name == "PushT-Distractor") and (not args.skip_ood_and_clean_maze)
        _run_env_block(env_name, dataset_seed_base=100, n_steps_run=args.n_steps, ood_eval_also=do_ood)
        if env_name == "PointMaze-U" and not args.skip_ood_and_clean_maze:
            _run_env_block("PointMaze-Clean", dataset_seed_base=200, n_steps_run=min(750, args.n_steps), ood_eval_also=False)

    total_sec = save_results_json(is_complete=True)
    print(f"\n=== Cycle 2 Suite Complete in {total_sec:.1f}s ({total_sec/60.0:.2f} min). Saved to {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
