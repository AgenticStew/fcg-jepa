# Factorized Causal-Geometric JEPA (`FCG-JEPA`)

**Solving Distractor Capture, Rare-Contact Erasure, and Geodesic Planning Stalls in Latent World Models**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25182498.svg)](https://doi.org/10.5281/zenodo.25182498)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-0D9488.svg)](paper/fcg_jepa_paper.pdf)
[![LaTeX Source](https://img.shields.io/badge/arXiv-LaTeX%20Source-2563EB.svg)](paper/main.tex)
[![License: MIT](https://img.shields.io/badge/License-MIT-E8A54B.svg)](LICENSE)
[![Params: 560,712](https://img.shields.io/badge/Test--Time%20Params-560%2C712%20(Parity)-10B981.svg)](#core-mechanism)

---

## Overview

End-to-end JEPA world models (`SIGReg`/`LeWM`, `SADL`, `PolarReg`, `SVReg`, `Slow SVReg`, `MotionJEPA`, `TC-LeWM`, `AC-MTM`) break down when confronted simultaneously with four real-world challenges:

1. **Representation collapse** across both encoder backbone $H$ and normalized projector $Z$
2. **Non-convex geodesic barriers & fixed-point planning stalls** (*Stuck in Place*, `arXiv:2611.25415`)
3. **Rare-contact resting manipulanda** (objects stationary on `69%–92%` of frames)
4. **Static patterned clutter AND moving deterministic distractors**

We prove the **Whitened Causal-Innovation Subspace Identifiability Theorem** and operationalize it in **Factorized Causal-Geometric JEPA (`FCG-JEPA`)** — requiring **zero privileged state labels**, **zero paired clean/distractor views**, **zero manual slow/fast channel splits**, and **strict test-time parameter parity** (`560,712` params vs. `560,160–560,224` across baselines, `<0.1%` delta; all training-only helpers are deleted via `del` prior to evaluation).

<p align="center">
  <img src="assets/fig2_pointmaze_u_geometry.png" alt="PointMaze-U 101-step PCA Maps & Cross-Barrier Rollouts" width="95%" />
</p>

---

## Core Mechanism

*Three decoupled training stages compiled into one standard `560,712`-parameter JEPA at zero inference overhead:*

1. **Stage 1 — Whitened Empirical-Wiener Causal Subspace Discovery (`~7.0s`):**
   An unsupervised spatial-moment chart extracts object features $\to$ **reduced-rank ZCA whitening** makes controllable and exogenous subspaces strictly orthogonal ($\operatorname{col}(A_{\mathrm{wh}}) \perp \operatorname{col}(B_{\mathrm{wh}})$) $\to$ within-episode ANOVA + AR(2) drift cancellation removes static wallpaper and predictable orbiting orbs $\to$ cross-fitted $k \in \{1, 3\}$ counterfactuals calibrated against a **`16×` action-permutation null** apply **Empirical Wiener Shrinkage** ($g_i = \max(0, 1 - c/\mu_i)$, $c = 1.65$) plus **unsupervised innovation-kurtosis mode weights** $\alpha_i$.
2. **Stage 2A — Pure Vector-Space Geodesic-Contact Shaping (`~6.1s`):**
   Runs one-sided `CAP-Reg` inside distractor-free $y_{\mathrm{ctrl}}$ (zero pixels!) using a **strictly nonlinear `0.0`-skip `MLP_topo`** (preventing *Global Euclidean Keypoint Pinning*) and a **`DualBranchResidualPredictor` + Calibrated Stasis Overshoot** (eliminating wall-push hallucinated-progress stalls).
3. **Stage 2B — Visual Amortization (`~5.3s`):**
   Compiles $Z_{\mathrm{geo}}$ into a standard `ConvEncoder(3, 128, 64, use_bn_projector=True)` + `DualBranchResidualPredictor` (`560,712` params) with Parseval orthogonality against dropped non-causal modes $y_{\mathrm{nc}}$ and monotonic gamma + smooth spatial-ramp invariance. Every Stage-1/2A auxiliary is deleted before test time.

<p align="center">
  <img src="assets/fig1_stage1_wiener_spectrum.png" alt="Stage-1 Empirical Wiener SNR Spectrum and Probe Purification" width="95%" />
</p>

---

## Camera-Ready 6-Seed Results (`N = 6` Seeds = `168` Tasks/Regime on RTX 5090)

Every number below comes directly from [`results/results_cycle4_final.json`](results/results_cycle4_final.json) (verify instantaneously via `python reproduce.py --print-tables`):

| Benchmark (`168` Closed-Loop Tasks) | `FCG-JEPA` (Full) | `FCG-JEPA` (Pure Math `NoAug`) | Strongest of Top-4 2026 Baselines | Gain & Welch $p$-value |
| :--- | :---: | :---: | :---: | :--- |
| **`PointMaze-U`** CEM / GD (`Stall`) | **`77.4%` / `75.0%` (`0.0%`)** | `69.7%` / `74.4%` (`2.4%`) | `8.9%` (`AC-MTM`, `47.4%` stall) | **`8.7×` CEM (`p = 0.00017`)**, `0/168` stalls |
| **`PointMaze-Clean`** CEM / GD (`Stall`) | `88.1%` / `65.5%` (`0.0%`) | **`91.1%` / `70.2%` (`0.0%`)** | `37.5%` / `42.3%` (`AC-MTM`) | **`2.4×` CEM (`p = 2.0e-6`)**, `geoS = 0.953` |
| **`PushT-Clean`** CEM / GD (`blkR`) | `81.0%` / **`68.5%`** (`0.962`) | **`85.7%`** / `60.1%` (**`0.964`**) | `46.4%` / `27.4%` (`PolarReg`) | **`2.5×` GD (`p = 1.0e-6`)**, `blkR = 0.964` |
| **`PushT-Distractor`** CEM / GD (`blkR`) | `49.4%` / **`44.1%`** (**`0.969`**) | **`56.6%`** / `35.7%` (`0.959`) | `26.2%` / `19.1%` (`-0.146` `AC-MTM`) | **`+1.07` $R^2$ (`p < 1e-6`)**, `0/0` leaks |
| **`MultiObject-Contact`** `hvyR` / `puck` | `0.870` / **`0.944`** | **`0.913`** / `0.933` | `-0.041` / `0.459` (`AC-MTM`) | **`+0.954` heavy $R^2$ (`p < 1e-6`)**, `10×` less drift |
| **`PushT-OOD`** CEM / `Agent` / `dSt` | **`20.8%`** / **`0.968`** / **`-0.055`** | `14.3%` / `0.692` / `+0.458` | `17.3%` / `0.726` / `+0.384` (`AC-MTM`) | **`93×` lower drift**, only positive OOD `blkR` |

<p align="center">
  <img src="assets/fig3_six_seed_benchmark.png" alt="6-Seed Statistical Benchmark" width="95%" />
</p>

### 7-Row Isolated Component Ablations & Real Manipulation Rollouts

Every architectural piece is causally isolated in [`results/results_cycle4_ablations.json`](results/results_cycle4_ablations.json): restoring a `0.90` linear skip (`abl_linear_pin`) cuts `PointMaze-U` CEM by `-33.3 pp` (`stalls 0% → 36.5%`), removing `DualBranch+Stasis` explodes stalls to `44.8%`, removing factorization (`c3_tg_wcs`) collapses to `1.2%`, and removing Stage-1 Wiener (`c1_cap_reg`) collapses to `3.6%–8.3%`.

<p align="center">
  <img src="assets/fig4_ablations_and_rollouts.png" alt="7-Row Component Ablation and Manipulation Rollouts" width="95%" />
</p>

### Complete Overnight Discovery Log (All 24 Prototypes, Cycles 0 → 4)

All negative results, dead ends, and pivots across Cycles 0–4 are documented transparently in [`docs/LAB_LOG.md`](docs/LAB_LOG.md) and [`paper/fcg_jepa_paper.pdf`](paper/fcg_jepa_paper.pdf) (Section 7):

<p align="center">
  <img src="assets/fig5_overnight_chronicle.png" alt="All 24 Models Evaluated Across Cycles 0 to 4" width="95%" />
</p>

---

## Quickstart & 1-Command Reproduction

Tested on **NVIDIA RTX 5090**, CUDA 12.8, PyTorch 2.7.1 (runs on any single CUDA GPU; ~18.5s per full `FCG-JEPA` training run on a 5090).

```bash
git clone https://github.com/AgenticStew/fcg-jepa.git
cd fcg-jepa
pip install -r requirements.txt

# 1. Instant CPU verification of all 6-seed & ablation tables from raw JSON logs
python reproduce.py --print-tables

# 2. Instant CPU regeneration of all 5 paper vector PDFs & README PNGs
python reproduce.py --figures

# 3. Live ~60s single-GPU sanity check (seed 0 on PointMaze-U & PushT-Distractor)
python reproduce.py --quick

# 4. Full 6-seed camera-ready statistical verification & 7-row ablations
python reproduce.py --verify6
python reproduce.py --ablations
```

---

## Repository Structure

```text
fcg-jepa/
├── reproduce.py                  # 1-command CLI (--print-tables, --figures, --quick, --verify6, --ablations)
├── paper/
│   ├── fcg_jepa_paper.pdf        # Compiled camera-ready preprint PDF
│   ├── main.tex                  # Clean arXiv-ready LaTeX source
│   ├── references.bib            # Complete BibTeX bibliography
│   ├── arxiv_source.tar.gz       # Ready-to-upload arXiv submission bundle
│   └── figures/                  # Vector PDF figures generated directly from results/
├── src/
│   ├── envs.py                   # Vectorized GPU SDF physics (PushT, PointMaze, MultiObject)
│   ├── models.py                 # ConvEncoder, Standard/Gated Predictors & JEPAWorldModel (560,160–560,712 params)
│   ├── baselines.py              # 9 published 2025–2026 JEPA baselines
│   ├── eval_mpc.py               # Disjoint-episode Ridge probes, CEM-MPC, GD-MPC & stall diagnostics
│   ├── novel_cycle1..4.py        # Full Cycles 1–4 progression & final FCG-JEPA implementation
│   ├── run_cycle4_final.py       # 6-seed verification + exact Welch/paired p-values & ablations
│   └── generate_figures.py       # Reproduces all 5 publication figures from JSON
├── results/                      # Verified Cycle 0–4 JSON logs & real RTX 5090 viz tensors (2.3 MB total)
├── docs/                         # Complete overnight LAB_LOG.md & 2026 literature/theorem audits
└── assets/                       # High-DPI README figures
```

---

## Honest Limitations

- **`MultiObject-Contact` Agent-Proximity Shortcut:** Blind `AC-MTM` (`heavy_resting_r2 = -0.041`) statistically ties `FCG-JEPA` on 3-body CEM (`38.1%` vs. `32.1%`, `p_pair = 0.368`, `p_welch = 0.434`) because goal images finish with the expert pusher adjacent to the moved heavy block. Evaluating neutral-agent-return goal images is important future work.
- **Stage-1 Spatial-Moment Scope:** Stage 1 currently uses a 2D spatial-moment chart suited to top-down `32×32` environments. Scaling to 3D articulated robotics and natural video requires replacing the 2D splat chart with frozen ViT / DINOv2 / V-JEPA 2 patch tokens while preserving the same reduced-rank ZCA whitening and Empirical Wiener machinery.
- **Reward-Free Boundary:** As shown by Pendharkar (`arXiv:2606.30068`), any reward-free controllability filter drops exogenous task cues (e.g., traffic lights) unless paired with task signals.

## Transparent AI-Assisted Research Note

Autonomous AI research and coding agents assisted with literature synthesis, mathematical theorem auditing, PyTorch implementation, and multi-cycle experiment orchestration under human direction and verification on a local NVIDIA RTX 5090 GPU. Every result, $p$-value, trajectory, and figure in this repository is directly reproducible from the included source code and raw JSON logs.

## Citation

```bibtex
@misc{roseinnes2026fcgjepa,
  title={Factorized Causal-Geometric JEPA: Solving Distractor Capture, Rare-Contact Erasure, and Geodesic Planning Stalls in Latent World Models},
  author={Rose-Innes, Stewart},
  year={2026},
  month={December},
  doi={10.5281/zenodo.25182498},
  url={https://github.com/AgenticStew/fcg-jepa}
}
```
