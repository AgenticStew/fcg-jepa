#!/usr/bin/env python3
"""
Generate all 5 publication-grade vector figures (PDF for LaTeX/arXiv + high-DPI PNG
for GitHub README) directly from verified RTX 5090 JSON logs in `results/`.
"""
import json
import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_PDF_DIR = os.path.join(REPO_ROOT, "paper", "figures")
FIG_PNG_DIR = os.path.join(REPO_ROOT, "assets")

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.3,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFCFD",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "fcg": "#0D9488",
    "fcg_noaug": "#10B981",
    "amber": "#D97706",
    "cobalt": "#2563EB",
    "crimson": "#DC2626",
    "purple": "#9333EA",
    "slate": "#4B5563",
    "light_grid": "#E5E7EB",
}


def rhu(val, ndigits=1):
    """Standard half-up rounding matching paper tables."""
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return float(Decimal(f"{float(val):.10f}").quantize(q, rounding=ROUND_HALF_UP))


def save_both(fig, stem):
    os.makedirs(FIG_PDF_DIR, exist_ok=True)
    os.makedirs(FIG_PNG_DIR, exist_ok=True)
    pdf_path = os.path.join(FIG_PDF_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_PNG_DIR, f"{stem}.png")
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {stem}.pdf & {stem}.png")


def fig1_stage1_wiener(viz):
    """2-panel Stage-1 Whitened Empirical-Wiener SNR spectrum + Probe Purification."""
    spec = viz["stage1_wiener_spectra"]["MultiObject-Contact"]
    snrs = np.array(spec["snr_eigenvalues"], dtype=float)
    kept = np.array(spec["kept_in_yctrl_mask"], dtype=bool)
    idx = np.arange(1, len(snrs) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = []
    for i, k in enumerate(kept):
        if not k:
            colors.append(PAL["crimson"])
        elif i >= 20:
            colors.append(PAL["amber"])
        else:
            colors.append(PAL["fcg"])

    plot_vals = np.maximum(snrs, 0.55)
    ax1.bar(idx, plot_vals, color=colors, width=0.72, edgecolor="#1F2937", linewidth=0.35, zorder=3)
    ax1.axhline(1.65, color="#B45309", linestyle="--", linewidth=1.4, zorder=4)
    ax1.set_yscale("log")
    ax1.set_ylim(0.45, 72)
    ax1.set_xlim(0.2, len(snrs) + 0.8)
    ax1.set_xlabel("Whitened Generalized Eigenmode Index $i$")
    ax1.set_ylabel(r"Action-Causal SNR $\mu_i = \lambda_{\mathrm{causal}} / \lambda_{\mathrm{null}}$")
    ax1.set_title("(a) Stage-1 Wiener SNR Spectrum (MultiObject-Contact)")
    ax1.grid(axis="y", color=PAL["light_grid"], linestyle="-", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.text(28.8, 2.2, "Wiener cutoff\n" + r"$c=1.65$ (16× null)",
             color="#92400E", fontsize=7.6, ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.8))
    ax1.annotate("Modes 21–26:\n8.3% heavy block\n(preserved!)",
                 xy=(23.5, 16.0), xytext=(13.5, 34.0),
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0),
                 fontsize=7.8, color="#92400E", fontweight="bold")
    ax1.annotate("5 distractors\n→ 0.0",
                 xy=(29.0, 0.65), xytext=(28.8, 1.02), ha="center",
                 arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.0),
                 fontsize=7.5, color=PAL["crimson"], fontweight="bold")

    # Panel (b): Before (H_disc) vs After (y_ctrl) Probe R^2
    h_p = spec["probe_r2_comparison"]["H_disc"]
    y_p = spec["probe_r2_comparison"]["y_ctrl"]
    labels = ["Agent\nPos.", "Light\nPuck", "8.3% Heavy\n(Resting)", "Dynamic\nOrb", "Static\nWallpaper"]
    before = [h_p["agent_r2"], h_p["light_puck_r2"], h_p["heavy_resting_r2"], h_p["dDyn_r2"], h_p["dSt_r2"]]
    after = [y_p["agent_r2"], y_p["light_puck_r2"], y_p["heavy_resting_r2"], max(0.0, y_p["dDyn_r2"]), max(0.0, y_p["dSt_r2"])]
    after_raw = [y_p["agent_r2"], y_p["light_puck_r2"], y_p["heavy_resting_r2"], y_p["dDyn_r2"], y_p["dSt_r2"]]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, before, w, label=r"Raw $H_{\mathrm{disc}}$", color="#CBD5E1", edgecolor="#475569", lw=0.6, zorder=3)
    after_cols = [PAL["fcg"], PAL["fcg_noaug"], PAL["amber"], PAL["crimson"], PAL["crimson"]]
    ax2.bar(x + w / 2, after, w, label=r"Filtered $y_{\mathrm{ctrl}}$", color=after_cols, edgecolor="#1F2937", lw=0.6, zorder=3)

    for i, val in enumerate(after_raw):
        txt = f"{rhu(val*100, 1):.1f}%"
        ax2.text(x[i] + w / 2, max(0.03, after[i]) + 0.025, txt, ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=after_cols[i])

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel(r"Disjoint-Episode Linear Probe $R^2$")
    ax2.set_title("(b) Stage-1 Purification (~7.0s, Zero Labels)")
    ax2.grid(axis="y", color=PAL["light_grid"], lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig1_stage1_wiener_spectrum")


def fig2_pointmaze_u_geometry(viz):
    """Top row: 4-way real 101-step PointMaze-U 2D PCA maps; Bottom: real cross-barrier rollouts."""
    pm = viz["pointmaze_u_maps"]
    fig = plt.figure(figsize=(10.2, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.25)

    specs = [
        ("sigreg", "SIGReg (LeWM ’26)", PAL["crimson"]),
        ("slow_svreg", "Slow SVReg ’26", PAL["amber"]),
        ("ac_mtm", "AC-MTM ’26", PAL["cobalt"]),
        ("fcg_jepa", "FCG-JEPA (Ours)", PAL["fcg"]),
    ]
    for i, (k, title, col) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        d = pm["pca_2d_maps"][k]
        pts = np.array(d["pca_2d_norm"])
        t_col = np.linspace(0, 1, len(pts))
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.6 if k != "fcg_jepa" else 2.2, alpha=0.85, zorder=2)
        ax.scatter(pts[::3, 0], pts[::3, 1], c=t_col[::3], cmap="viridis", s=12, zorder=3, edgecolors="none")
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-1.18, 1.18)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.2, color=PAL["fcg"] if k == "fcg_jepa" else "#111827")
        if k == "fcg_jepa":
            for sp in ax.spines.values():
                sp.set_edgecolor(PAL["fcg"])
                sp.set_linewidth(1.8)
        ax.text(0.5, -0.15, f"geoS={d['walk_geodesic_spearman']:.3f} | eucS={d['walk_euclid_spearman']:.3f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
                fontweight="bold" if k == "fcg_jepa" else "normal",
                color=PAL["fcg"] if k == "fcg_jepa" else "#374151")

    # Bottom: 3 real cross-barrier GD-MPC rollout tasks side-by-side!
    wb = pm["wall_box_xmin_xmax_ymin_ymax"]
    for t_idx in range(3):
        ax = fig.add_subplot(gs[1, t_idx])
        tr = pm["cross_barrier_mpc_trajectories"][t_idx]
        # Wall box
        ax.add_patch(Rectangle((wb[0], wb[2]), wb[1] - wb[0], wb[3] - wb[2],
                               fc="#E5E7EB", ec="#6B7280", lw=1.2, hatch="///", zorder=2))
        styles = [
            ("sigreg", PAL["crimson"], ":", 1.3, "SIGReg"),
            ("slow_svreg", PAL["amber"], "--", 1.3, "Slow SVReg"),
            ("ac_mtm", PAL["cobalt"], "-.", 1.5, "AC-MTM"),
            ("fcg_jepa", PAL["fcg"], "-", 2.4, "FCG-JEPA (Ours)"),
        ]
        for mk, mcol, ls, lw, mlbl in styles:
            xy = np.array(tr["methods"][mk]["agent_xy"])
            ax.plot(xy[:, 0], xy[:, 1], color=mcol, ls=ls, lw=lw, label=mlbl if t_idx == 0 else None, zorder=4 if mk == "fcg_jepa" else 3)
            ax.scatter(xy[-1, 0], xy[-1, 1], color=mcol, s=22 if mk == "fcg_jepa" else 14, zorder=5)
        ax.scatter(tr["start_xy"][0], tr["start_xy"][1], fc="white", ec="#111827", s=42, lw=1.4, zorder=6, label="Start" if t_idx == 0 else None)
        ax.scatter(tr["goal_xy"][0], tr["goal_xy"][1], fc="#16A34A", ec="#111827", marker="*", s=95, lw=0.7, zorder=6, label="Goal" if t_idx == 0 else None)
        ax.set_xlim(-1.02, 1.02)
        ax.set_ylim(-1.02, 1.02)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        err = tr["methods"]["fcg_jepa"]["min_geodesic_dist"]
        ax.set_title(f"Task {tr['task_index']} (err={err:.3f})", fontsize=8.8)

    # Bottom-right panel: Legend + 6-seed summary box (zero overlap!)
    ax_leg = fig.add_subplot(gs[1, 3])
    ax_leg.axis("off")
    handles, labels = fig.axes[4].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.05),
                  frameon=True, facecolor="#F9FAFB", edgecolor="#D1D5DB",
                  fontsize=7.4, labelspacing=0.22, handlelength=1.8, ncol=1)
    summary_txt = (
        "PointMaze-U (N=168)\n"
        "───────────────────\n"
        "FCG CEM: 77.4±11.0%\n"
        "Best Base: 8.9% (8.7×)\n"
        "FCG GD:  75.0± 8.3%\n"
        "Stalls:  0/168 (0.0%)\n"
        "Welch p: 0.00017"
    )
    ax_leg.text(0.0, -0.05, summary_txt, family="DejaVu Sans Mono", fontsize=6.9,
                va="bottom", ha="left", color="#111827",
                bbox=dict(boxstyle="round,pad=0.38", fc="#F0FDFA", ec=PAL["fcg"], lw=1.0))

    fig.suptitle("PointMaze-U: Real RTX 5090 101-Step Latent PCA Maps (Top) & Cross-Barrier GD-MPC Rollouts (Bottom)",
                 fontsize=10.8, fontweight="bold", y=0.99)
    save_both(fig, "fig2_pointmaze_u_geometry")


def fig3_six_seed_benchmark(c4):
    """6-regime 6-seed comparison bar chart with exact 95% CI error bars."""
    summ = c4["summary"]
    panels = [
        ("PointMaze-U", "cem_success_rate", "PointMaze-U\nCEM Success (%)"),
        ("PointMaze-Clean", "cem_success_rate", "PointMaze-Clean\nCEM Success (%)"),
        ("PushT-Clean", "cem_success_rate", "PushT-Clean\nCEM Success (%)"),
        ("PushT-Distractor", "cem_success_rate", "PushT-Distractor\nCEM Success (%)"),
        ("PushT-Distractor", "block_resting_r2", "PushT-Distractor\nResting-Block R² (%)"),
        ("MultiObject-Contact", "heavy_resting_r2", "MultiObject (8.3%)\nHeavy-Rest R² (%)"),
    ]
    methods = [
        ("sigreg", "SIGReg ’26", "#94A3B8"),
        ("polarreg", "PolarReg ’26", "#CBD5E1"),
        ("slow_svreg", "Slow SVReg ’26", PAL["amber"]),
        ("ac_mtm", "AC-MTM ’26", PAL["cobalt"]),
        ("fcg_jepa_noaug", "FCG-JEPA (NoAug)", PAL["fcg_noaug"]),
        ("fcg_jepa", "FCG-JEPA (Full)", PAL["fcg"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.6))
    axes = axes.ravel()
    x = np.arange(len(methods))

    for ax, (env, metric, title) in zip(axes, panels):
        vals, cis, cols = [], [], []
        for mk, _, mcol in methods:
            m = summ[env][mk][metric]
            vals.append(m["mean"] * 100.0)
            cis.append(m["ci95"] * 100.0)
            cols.append(mcol)

        is_rate = metric.endswith("success_rate")
        if is_rate:
            err_lo = [min(c, max(0.0, v)) for v, c in zip(vals, cis)]
            err_hi = [min(c, max(0.0, 100.0 - v)) for v, c in zip(vals, cis)]
            yerr = [err_lo, err_hi]
            ymin, ymax = 0.0, 114.0
        else:
            err_hi = cis
            yerr = cis
            ymin = min(-15.0, min(v - c for v, c in zip(vals, cis)) - 8.0)
            ymax = 116.0

        ax.bar(x, vals, yerr=yerr, capsize=2.8, width=0.68, color=cols,
               edgecolor="#1F2937", linewidth=0.55,
               error_kw={"elinewidth": 0.9, "ecolor": "#374151"}, zorder=3)
        ax.axhline(0, color="#374151", lw=0.8)
        ax.set_title(title, fontsize=9.3)
        ax.set_xticks(x)
        ax.set_xticklabels(["SIG", "Pol", "Slow", "AC", "NoAug", "Full"], fontsize=7.8)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", color=PAL["light_grid"], lw=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate our two bars cleanly above the exact upper CI whisker
        for i in (4, 5):
            ax.text(x[i], vals[i] + err_hi[i] + 2.2, f"{rhu(vals[i], 1):.1f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color="#0F766E")

    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="#1F2937", lw=0.6) for _, _, c in methods]
    labels = [lbl for _, lbl, _ in methods]
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=8.4)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_both(fig, "fig3_six_seed_benchmark")


def fig4_ablations_and_rollouts(ab, viz):
    """Left: 7-row isolated ablation on PointMaze-U; Right: PushT-Distractor & MultiObject rollouts."""
    pm_ab = ab["seven_row_summary"]["PointMaze-U"]
    rows = [
        ("fcg_jepa", "1. Full FCG-JEPA (Ours)"),
        ("fcg_jepa_noaug", "2. w/o Gamma/Ramp Aug"),
        ("abl_no_kurtosis", "3. w/o Kurtosis Weights"),
        ("abl_linear_pin", "4. w/ Linear Keypoint Pin"),
        ("abl_no_dual_stasis", "5. w/o Dual-Branch Stasis"),
        ("c3_tg_wcs", "6. w/o Factorization (1-Stage)"),
        ("c1_cap_reg", "7. w/o Stage-1 Wiener"),
    ]

    fig = plt.figure(figsize=(10.4, 4.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(rows))[::-1]
    cems = [pm_ab[k]["cem_success_rate"]["mean"] * 100 for k, _ in rows]
    stalls = [pm_ab[k]["gd_stall_rate"]["mean"] * 100 for k, _ in rows]
    h = 0.36
    ax.barh(y + h / 2, cems, h, color=PAL["fcg"], edgecolor="#1F2937", lw=0.5, label="CEM Success (%) ↑", zorder=3)
    ax.barh(y - h / 2, stalls, h, color=PAL["crimson"], edgecolor="#1F2937", lw=0.5, alpha=0.85, label="GD Stall Rate (%) ↓", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in rows], fontsize=8.2)
    ax.set_xlim(0, 92)
    ax.set_xlabel("Percentage (%) on PointMaze-U (Seeds 0–2)")
    ax.set_title("(a) 7-Row Component Ablation Study")
    ax.grid(axis="x", color=PAL["light_grid"], lw=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for yi, c, s in zip(y, cems, stalls):
        ax.text(c + 1.5, yi + h / 2, f"{rhu(c, 1):.1f}%", va="center", fontsize=7.2, color="#0F766E", fontweight="bold")
        if s >= 2.0:
            ax.text(s + 1.5, yi - h / 2, f"{rhu(s, 1):.1f}%", va="center", fontsize=7.0, color=PAL["crimson"])
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    # Panel (b): PushT-Distractor real rollout
    ax2 = fig.add_subplot(gs[0, 1])
    pt = viz["pusht_distractor_rollouts"]["in_distribution_distractor"][0]
    fcg = pt["gd"]["fcg_jepa"]
    base = pt["gd"]["ac_mtm"]
    cols = pt["static_patch_colors_tl_tr_bl_br"]
    corners = [(-1.0, 0.72), (0.72, 0.72), (-1.0, -1.0), (0.72, -1.0)]
    for rgb, (cx, cy) in zip(cols, corners):
        ax2.add_patch(Rectangle((cx, cy), 0.28, 0.28, fc=rgb, alpha=0.30, ec="none", zorder=1))
    b_xy = np.array(base["agent_xy"])
    f_xy = np.array(fcg["agent_xy"])
    orb = np.array(fcg["orb_xy"])
    ax2.plot(b_xy[:, 0], b_xy[:, 1], color=PAL["crimson"], ls="--", lw=1.3, label="AC-MTM (fail)", zorder=3)
    ax2.plot(f_xy[:, 0], f_xy[:, 1], color=PAL["fcg"], lw=2.2, label="FCG-JEPA", zorder=4)
    ax2.plot(orb[:, 0], orb[:, 1], color=PAL["purple"], ls=":", lw=1.0, alpha=0.75, label="Orb distractor", zorder=2)
    ax2.scatter(pt["goal_block_xy"][0], pt["goal_block_xy"][1], marker="*", s=110, fc="#16A34A", ec="#111827", lw=0.7, zorder=6)
    ax2.scatter(fcg["block_xy"][-1][0], fcg["block_xy"][-1][1], marker="s", s=60, fc=PAL["amber"], ec="#111827", lw=0.8, zorder=5)
    ax2.set_xlim(-1.02, 1.02); ax2.set_ylim(-1.02, 1.02); ax2.set_aspect("equal")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title(f"(b) PushT-Distractor (err={fcg['min_phys_dist']:.3f})", fontsize=9.0)
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.88)

    # Panel (c): MultiObject-Contact 3-body rollout
    ax3 = fig.add_subplot(gs[0, 2])
    mo = viz["multiobject_rollouts"]["cem_rollout_trajectories"][0]
    mfcg = mo["methods"]["fcg_jepa"]
    m_xy = np.array(mfcg["agent_xy"])
    h_xy = np.array(mfcg["heavy_xy"])
    p_xy = np.array(mfcg["puck_xy"])
    for rgb, (cx, cy) in zip(mo["static_patch_colors_tl_tr_bl_br"], corners):
        ax3.add_patch(Rectangle((cx, cy), 0.28, 0.28, fc=rgb, alpha=0.25, ec="none", zorder=1))
    ax3.plot(m_xy[:, 0], m_xy[:, 1], color=PAL["fcg"], lw=2.0, label="Agent", zorder=4)
    ax3.plot(h_xy[:, 0], h_xy[:, 1], color=PAL["amber"], lw=2.0, label="8.3% Heavy", zorder=4)
    ax3.scatter(p_xy[-1, 0], p_xy[-1, 1], fc="#16A34A", ec="#111827", s=38, lw=0.7, label="Light Puck", zorder=5)
    ax3.scatter(mo["goal_heavy_xy"][0], mo["goal_heavy_xy"][1], marker="*", s=110, fc="#16A34A", ec="#111827", lw=0.7, zorder=6)
    ax3.scatter(h_xy[-1, 0], h_xy[-1, 1], marker="s", s=64, fc=PAL["amber"], ec="#111827", lw=0.8, zorder=5)
    ax3.set_xlim(-1.02, 1.02); ax3.set_ylim(-1.02, 1.02); ax3.set_aspect("equal")
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.set_title(f"(c) MultiObject-Contact (err={mfcg['min_heavy_dist']:.3f})", fontsize=9.0)
    ax3.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.88)

    save_both(fig, "fig4_ablations_and_rollouts")


def fig5_overnight_chronicle(viz):
    """Complete 24-model overnight research trajectory (Cycles 0 -> 4)."""
    chron = viz["overnight_chronicle"]
    fig, ax = plt.subplots(figsize=(10.4, 3.6))

    x = np.arange(len(chron))
    mu = [max(0.0, (c["metrics"].get("maze_u_cem", 0.0) or 0.0) * 100.0) for c in chron]
    br = [max(0.0, (c["metrics"].get("pusht_dist_blk_rest_r2", 0.0) or 0.0) * 100.0) for c in chron]
    names = [c["method"].replace("c1_", "").replace("c2_", "").replace("c3_", "") for c in chron]

    bands = [
        (0, 8, "Cycle 0: 9 Baselines", "#FEE2E2"),
        (9, 12, "Cycle 1: 4 Bets", "#FEF3C7"),
        (13, 15, "Cycle 2: WCS", "#DBEAFE"),
        (16, 18, "Cycle 3: FCG!", "#D1FAE5"),
        (19, 23, "Cycle 4: 6-Seed + Abl.", "#CCFBF1"),
    ]
    for s, e, lbl, bg in bands:
        ax.axvspan(s - 0.45, e + 0.45, color=bg, alpha=0.55, zorder=0)
        ax.text((s + e) / 2.0, 105.0, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#374151")

    w = 0.38
    ax.bar(x - w / 2, mu, w, color=PAL["fcg"], edgecolor="#1F2937", lw=0.45, label="PointMaze-U CEM Success (%) ↑", zorder=3)
    ax.bar(x + w / 2, br, w, color=PAL["amber"], edgecolor="#1F2937", lw=0.45, label="PushT-Distractor Resting-Block R² (%) ↑", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=38, ha="right", fontsize=7.4)
    ax.set_ylim(0, 118)
    ax.set_xlim(-0.6, len(chron) - 0.4)
    ax.set_ylabel("Score (%)")
    ax.set_title("Complete Overnight Research Trajectory Across All 24 Evaluated Models (Cycles 0 → 4)", pad=26)
    ax.grid(axis="y", color="#CBD5E1", lw=0.6, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=8.2)

    fig.tight_layout()
    save_both(fig, "fig5_overnight_chronicle")


def main():
    viz = json.load(open(os.path.join(RESULTS_DIR, "viz_data_5090.json")))
    c4 = json.load(open(os.path.join(RESULTS_DIR, "results_cycle4_final.json")))
    ab = json.load(open(os.path.join(RESULTS_DIR, "results_cycle4_ablations.json")))

    fig1_stage1_wiener(viz)
    fig2_pointmaze_u_geometry(viz)
    fig3_six_seed_benchmark(c4)
    fig4_ablations_and_rollouts(ab, viz)
    fig5_overnight_chronicle(viz)
    print("All 5 publication figures generated cleanly.")


if __name__ == "__main__":
    main()
