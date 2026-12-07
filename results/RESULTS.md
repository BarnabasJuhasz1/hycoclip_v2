# HyCoCLIP v2: results of the most important models

State on 2026-12-07, for the colleague taking over the project.

**How this file was built.**
- Sections 1–8 and 10 are the tables of `output_validation/report_2026-11-26/REPORT.md`, copied unchanged. That report was built on 2026-11-26 from 492 raw result files by `build_report.py`.
- Section 9 adds the fast-path validation run.
- All figures are copies in `figs/` next to this file.
- Regenerate with `python output_validation/results_2026-12-07/build_results.py` (in the repo).

**Evaluation.**
- Fixed evaluator (≥ 2026-10-22). Scoring is −Lorentz distance for hyperbolic models and cosine for CLIP.
- Accuracies are mean per-class accuracy in %.
- c12, U1 and U1_noscore show mean ± sample std over 3 seeds (0, 1, 2). All other rows are single runs.

## 0. Summary

- **20k iterations.**
  - Domain cones + batch negatives (c12) beat HyCoCLIP (`hycoclip_vanila`) on every downstream metric: ImageNet 19.73 vs 17.14, 18-dataset mean 28.11 vs 26.36, TIE 5.661 vs 5.987, retrieval 57.18 vs 52.25.
  - U1 (c12 + HyperHi5 chain, aperture live in the negative term) matches c12 downstream. It raises HyperLex g from 0.136 to 0.476, but HierarCaps AUC g falls from 0.976 to 0.687.
- **90k iterations.**
  - HyCoCLIP leads on most downstream metrics: ImageNet 33.28 vs U1 30.73, retrieval 72.94 vs 69.55, TIE 4.171 vs 4.540.
  - U1_noscore keeps the HyperLex lead (0.489 vs 0.375).
- **Geometry.**
  - HyCoCLIP's apertures are saturated near 90°, and its text→image cones are never violated (viol 0.000).
  - In c12 and every chain model, apertures are 27–56° and almost all matched pairs fall outside the cone (viol 0.97–1.00 for all four pair types).
  - The chain arms (U1, U1_noscore, c12_floor) push images and captions to larger radii and order H1–H4 by radius (Section 4a).
- **Fast training path.** It gives the same results within seed noise (Section 9).

### Model → config

| model in the tables | config (`configs/fixed/`) | run directory |
|---|---|---|
| hycoclip_vanila | `hycoclip_vanila_20k.py` | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/hycoclip_vanila_20k` |
| hycoclip_vanila 90k | original 90k run (`configs/train_hycoclip_vit_b.py`, 90k) | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/checkpoints/backup/training/hycoclip_vanila` |
| CLIP / CLIP 90k | `clip_20k.py` / original 90k run | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/clip_20k`, `/leonardo_work/IscrC_HyCo-V2/shared/checkpoints/backup/training/clip` |
| c16 | `c16.py` | `/leonardo_scratch/fast/IscrC_TBSP/anja/output/training/c16` |
| c12 | `c12.py`, `c12_s1.py`, `c12_s2.py` | `…/output/training/c12` (fast TBSP), `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/c12_s1`, `c12_s2` |
| c12_undetach | `c12_undetach.py` | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/c12_undetach` |
| c12_hierchain | `c12_hierchain.py` | `…/output/training/c12_hierchain` (fast TBSP) |
| c12_floor | `c12_hierchain_floor.py` | `…/output/training/c12_hierchain_floor` (fast TBSP) |
| U1 (main method) | `c12_hierchain_undetach.py` (+ `_s1`, `_s2`) | `…/output/training/c12_hierchain_undetach` (fast TBSP), `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/c12_hierchain_undetach_s1`, `_s2` |
| U1_noscore | `c12_hierchain_undetach_noscore.py` (+ `_s1`, `_s2`) | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/c12_hierchain_undetach_noscore{,_s1,_s2}` |
| U1 90k / U1_noscore 90k | `c12_hierchain_undetach_full90k.py` / `c12_hierchain_undetach_noscore_full90k.py` | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training/…_full90k` |
| c12 90k (continued) | c12 continued to 90k (`_jobs/extend_90k.sh`) | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training_moved/c12_90k` |

## 1. Models

The significant models: the step-by-step chain from the HyCoCLIP baseline to the main method, its controls, and the 90k runs. Settings are read from each run's resolved config.yaml. Seed families: c12, U1 and U1_noscore have 3 seeds (0, 1, 2); every table shows mean ± sample std over them.


### 20k models (full 20k schedule)

| model | what it is | schedule | n seeds | geometry | curvature | negatives | chain | status |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | HyCoCLIP baseline: meru cones, learned curvature (init 1.0), no negatives, no hierarchy chain. | full 20k | 1 | meru | 1.0 (learned, clamp [c0/10, 10·c0]) | off | off | done |
| CLIP | Euclidean CLIP baseline (cosine, no boxes). | full 20k | 1 | none | — | off | off | done |
| c16 | Domain cones (θ_max 60°, ρ_min 0.4), fixed curvature 0.5, no negatives. | full 20k | 1 | domain | 0.5 (fixed) | off | off | done |
| c12 | c16 + batch hard negatives (aperture detached in the negative term). | full 20k | 3 | domain | 0.5 (fixed) | batch; detach=True | off | done |
| c12_undetach | c12 with the aperture NOT detached in the negative term; no hierarchy (control for U1). | full 20k | 1 | domain | 0.5 (fixed) | batch; detach=False | off | done |
| c12_hierchain | c12 + HyperHi5 hierarchy chain (λ_chain 0.4, radial margin λ_rad 1.0, δ 0.05, score-weighted). | full 20k | 1 | domain | 0.5 (fixed) | batch; detach=True | λ_chain=0.4 | done |
| c12_floor | c12_hierchain + box-text radius floor (Δ 0.1, λ_f 2.0; δ 0.025). | full 20k | 1 | domain | 0.5 (fixed) | batch; detach=True | λ_chain=0.4 | done |
| U1 | c12_hierchain with the aperture NOT detached in the negative term (main method). | full 20k | 3 | domain | 0.5 (fixed) | batch; detach=False | λ_chain=0.4 | done |
| U1_noscore | U1 without HyperHi5 pair scores (use_scores off, constant η). | full 20k | 3 | domain | 0.5 (fixed) | batch; detach=False | λ_chain=0.4 | done |


### 90k models

| model | what it is | schedule | n seeds | geometry | curvature | negatives | chain | status |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila 90k | HyCoCLIP baseline, end of its 90k schedule. | full 90k | 1 | meru | 1.0 (learned, clamp [c0/10, 10·c0]) | off | off | done |
| CLIP 90k | CLIP baseline, end of its 90k schedule. | full 90k | 1 | none | — | off | off | done |
| c12 90k (continued)† | c12's 20k run continued to 90k (LR re-warm to 0.5×, second cosine) — not a fresh 90k schedule. | continued run (to 90k, 500-step re-warm to 0.5× LR) | 1 | domain | 0.5 (fixed) | batch; detach=True | off | done |
| U1 90k | U1 trained on the full 90k schedule (same schedule as the baselines' 90k runs). | full 90k | 1 | domain | 0.5 (fixed) | batch; detach=False | λ_chain=0.4 | done |
| U1_noscore 90k | U1_noscore trained on the full 90k schedule. | full 90k | 1 | domain | 0.5 (fixed) | batch; detach=False | λ_chain=0.4 | done |


## 2. Downstream tasks

Fixed evaluator (scripts/evaluate.py via _jobs/eval_fixed.sh). Scoring: −d_L (Lorentz distance) for hyperbolic models, cosine for CLIP. Accuracy = mean per-class accuracy (%).


### 2a. Summary

| model | n | ImageNet | 18-ds mean | TIE ↓ | LCA ↓ | R@ mean | CIFAR-20 | Entity-13 | Entity-30 |
|---|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 1 | 17.14 | 26.36 | 5.987 | 3.104 | 52.25 | 30.73 | 47.75 | 36.21 |
| CLIP | 1 | 16.04 | 24.51 | 6.086 | 3.174 | 53.78 | 26.16 | 48.29 | 35.57 |
| c16 | 1 | 19.27 | 27.41 | 5.739 | 3.015 | 56.69 | 34.92 | 51.84 | 35.98 |
| c12 | 3 | 19.73 ± 0.09 | 28.11 ± 0.45 | 5.661 ± 0.020 | 2.990 ± 0.019 | 57.18 ± 0.42 | 33.91 ± 0.58 | 53.60 ± 0.28 | 36.65 ± 0.74 |
| c12_undetach | 1 | 19.46 | 28.01 | 5.694 | 3.009 | 57.05 | 33.47 | 54.45 | 36.78 |
| c12_hierchain | 1 | 19.32 | 27.93 | 5.773 | 3.062 | 56.86 | 33.54 | 55.51 | 37.98 |
| c12_floor | 1 | 19.50 | 27.87 | 5.667 | 2.985 | 57.27 | 31.95 | 52.83 | 37.97 |
| U1 | 3 | 19.77 ± 0.15 | 28.12 ± 0.68 | 5.631 ± 0.025 | 2.970 ± 0.021 | 57.75 ± 0.35 | 33.25 ± 0.85 | 54.67 ± 1.89 | 38.01 ± 0.78 |
| U1_noscore | 3 | 19.92 ± 0.10 | 28.18 ± 0.42 | 5.637 ± 0.024 | 2.968 ± 0.018 | 57.17 ± 0.31 | 33.25 ± 1.29 | 55.12 ± 1.16 | 37.86 ± 1.10 |
| hycoclip_vanila 90k | 1 | 33.28 | 36.30 | 4.171 | 2.399 | 72.94 | 45.20 | 64.93 | 43.72 |
| CLIP 90k | 1 | 28.71 | 32.51 | 4.620 | 2.589 | 72.18 | 32.83 | 57.90 | 42.67 |
| c12 90k (continued)† | 1 | 31.76 | 36.38 | 4.332 | 2.471 | 72.66 | 42.39 | 62.35 | 41.97 |
| U1 90k | 1 | 30.73 | 35.39 | 4.540 | 2.561 | 69.55 | 39.12 | 63.85 | 42.86 |
| U1_noscore 90k | 1 | 30.18 | 34.47 | 4.579 | 2.575 | 68.31 | 39.62 | 63.23 | 42.43 |

R@ mean = mean of the 8 COCO / Flickr30k recall columns. Coarse-label columns: classification among the coarse class names. † continued run, different schedule (Section 1).


### 2b. Zero-shot classification, all 18 datasets

| model | imagenet | cars | food101 | cifar10 | cifar100 | cub2011 | sun397 | aircraft | dtd | pets | flowers102 | stl10 | eurosat | resisc45 | mnist | clevr | pcam | sst2 | mean (18) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 17.14 | 2.44 | 20.20 | 63.93 | 29.94 | 6.74 | 27.18 | 1.32 | 13.14 | 21.84 | 8.07 | 80.34 | 31.59 | 21.59 | 10.12 | 12.50 | 56.39 | 50.00 | 26.36 |
| CLIP | 16.04 | 2.52 | 15.19 | 51.25 | 23.96 | 5.49 | 27.68 | 1.56 | 12.39 | 20.58 | 8.18 | 78.31 | 27.41 | 22.98 | 10.00 | 13.20 | 54.46 | 50.00 | 24.51 |
| c16 | 19.27 | 2.74 | 22.70 | 70.04 | 36.26 | 4.63 | 30.68 | 1.56 | 12.02 | 24.33 | 4.98 | 82.17 | 31.41 | 23.35 | 8.05 | 13.99 | 54.79 | 50.37 | 27.41 |
| c12 | 19.73 ± 0.09 | 3.07 ± 0.32 | 24.81 ± 2.35 | 68.12 ± 0.53 | 34.72 ± 0.28 | 6.68 ± 0.13 | 31.07 ± 0.33 | 1.49 ± 0.07 | 12.41 ± 0.73 | 23.62 ± 0.48 | 8.49 ± 1.04 | 82.88 ± 0.77 | 36.09 ± 1.22 | 24.83 ± 1.10 | 8.49 ± 1.60 | 14.54 ± 0.80 | 54.75 ± 3.00 | 50.11 ± 0.19 | 28.11 ± 0.45 |
| c12_undetach | 19.46 | 2.93 | 23.99 | 69.27 | 35.06 | 6.91 | 30.75 | 1.56 | 12.18 | 22.07 | 7.06 | 83.45 | 35.46 | 25.78 | 10.60 | 12.75 | 55.00 | 50.00 | 28.01 |
| c12_hierchain | 19.32 | 2.86 | 26.82 | 67.36 | 35.15 | 5.73 | 30.11 | 1.26 | 13.14 | 23.74 | 10.80 | 82.38 | 34.28 | 24.81 | 9.51 | 13.25 | 53.20 | 49.07 | 27.93 |
| c12_floor | 19.50 | 3.05 | 26.25 | 68.45 | 33.71 | 6.40 | 30.86 | 1.82 | 13.56 | 23.65 | 8.44 | 82.56 | 31.83 | 25.00 | 10.00 | 12.50 | 54.05 | 49.95 | 27.87 |
| U1 | 19.77 ± 0.15 | 2.99 ± 0.07 | 26.45 ± 0.89 | 68.49 ± 2.03 | 34.50 ± 0.96 | 6.72 ± 0.58 | 31.15 ± 0.24 | 1.56 ± 0.22 | 13.00 ± 0.57 | 23.08 ± 0.90 | 8.94 ± 0.47 | 82.98 ± 0.95 | 32.97 ± 1.78 | 26.10 ± 0.68 | 8.96 ± 4.54 | 14.53 ± 1.22 | 53.82 ± 0.81 | 50.19 ± 0.89 | 28.12 ± 0.68 |
| U1_noscore | 19.92 ± 0.10 | 2.75 ± 0.23 | 26.43 ± 1.05 | 68.60 ± 2.45 | 35.38 ± 0.83 | 7.12 ± 0.37 | 30.73 ± 0.35 | 1.43 ± 0.17 | 13.23 ± 1.06 | 24.28 ± 1.38 | 8.85 ± 1.64 | 82.65 ± 0.89 | 33.62 ± 1.31 | 24.66 ± 0.70 | 9.92 ± 0.16 | 13.54 ± 0.83 | 54.50 ± 2.04 | 49.59 ± 0.78 | 28.18 ± 0.42 |
| hycoclip_vanila 90k | 33.28 | 5.20 | 43.93 | 82.27 | 47.83 | 11.71 | 45.27 | 2.62 | 20.43 | 40.09 | 17.64 | 92.50 | 38.23 | 35.85 | 15.28 | 12.89 | 56.55 | 51.77 | 36.30 |
| CLIP 90k | 28.71 | 4.60 | 32.69 | 66.59 | 37.21 | 8.11 | 42.90 | 2.32 | 17.82 | 35.54 | 13.95 | 89.61 | 35.97 | 34.16 | 13.46 | 19.39 | 52.90 | 49.32 | 32.51 |
| c12 90k (continued)† | 31.76 | 5.80 | 42.03 | 80.55 | 48.15 | 9.36 | 44.85 | 2.03 | 17.82 | 41.56 | 15.86 | 91.37 | 43.48 | 38.61 | 18.09 | 12.72 | 60.79 | 49.99 | 36.38 |
| U1 90k | 30.73 | 5.35 | 42.08 | 77.26 | 44.19 | 9.64 | 44.05 | 2.00 | 20.05 | 41.67 | 19.77 | 88.89 | 38.40 | 34.65 | 10.05 | 23.07 | 55.18 | 49.95 | 35.39 |
| U1_noscore 90k | 30.18 | 5.22 | 38.82 | 76.99 | 43.41 | 10.94 | 42.85 | 2.04 | 19.36 | 39.47 | 15.34 | 90.93 | 40.43 | 34.76 | 13.18 | 12.50 | 54.33 | 49.65 | 34.47 |


### 2c. Hierarchical classification (ImageNet, WordNet)

| model | TIE ↓ | LCA ↓ | Jaccard ↑ | hier. precision ↑ | hier. recall ↑ |
|---|---|---|---|---|---|
| hycoclip_vanila | 5.987 | 3.104 | 0.630 | 0.745 | 0.737 |
| CLIP | 6.086 | 3.174 | 0.624 | 0.738 | 0.735 |
| c16 | 5.739 | 3.015 | 0.646 | 0.756 | 0.749 |
| c12 | 5.661 ± 0.020 | 2.990 ± 0.019 | 0.651 ± 0.001 | 0.760 ± 0.001 | 0.754 ± 0.001 |
| c12_undetach | 5.694 | 3.009 | 0.649 | 0.759 | 0.753 |
| c12_hierchain | 5.773 | 3.062 | 0.645 | 0.754 | 0.750 |
| c12_floor | 5.667 | 2.985 | 0.651 | 0.760 | 0.754 |
| U1 | 5.631 ± 0.025 | 2.970 ± 0.021 | 0.653 ± 0.002 | 0.762 ± 0.002 | 0.755 ± 0.001 |
| U1_noscore | 5.637 ± 0.024 | 2.968 ± 0.018 | 0.652 ± 0.002 | 0.761 ± 0.001 | 0.754 ± 0.001 |
| hycoclip_vanila 90k | 4.171 | 2.399 | 0.749 | 0.830 | 0.827 |
| CLIP 90k | 4.620 | 2.589 | 0.721 | 0.809 | 0.807 |
| c12 90k (continued)† | 4.332 | 2.471 | 0.739 | 0.822 | 0.820 |
| U1 90k | 4.540 | 2.561 | 0.725 | 0.812 | 0.808 |
| U1_noscore 90k | 4.579 | 2.575 | 0.722 | 0.810 | 0.807 |


### 2d. Retrieval (Recall@k, %)

| model | coco t2i R@5 | coco t2i R@10 | coco i2t R@5 | coco i2t R@10 | flickr t2i R@5 | flickr t2i R@10 | flickr i2t R@5 | flickr i2t R@10 | mean (8) |
|---|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 30.42 | 40.96 | 41.86 | 52.90 | 51.70 | 62.86 | 63.70 | 73.60 | 52.25 |
| CLIP | 30.99 | 42.24 | 42.46 | 53.74 | 53.60 | 65.60 | 65.60 | 76.00 | 53.78 |
| c16 | 33.49 | 44.78 | 45.44 | 56.78 | 56.74 | 68.40 | 69.00 | 78.90 | 56.69 |
| c12 | 34.19 ± 0.17 | 45.35 ± 0.06 | 45.29 ± 0.63 | 57.25 ± 0.26 | 57.91 ± 0.39 | 69.63 ± 0.36 | 69.53 ± 1.92 | 78.27 ± 1.40 | 57.18 ± 0.42 |
| c12_undetach | 34.84 | 45.86 | 46.38 | 58.04 | 57.28 | 68.98 | 68.10 | 76.90 | 57.05 |
| c12_hierchain | 33.93 | 45.17 | 45.32 | 56.92 | 57.52 | 68.72 | 69.10 | 78.20 | 56.86 |
| c12_floor | 34.14 | 45.36 | 45.08 | 57.60 | 57.92 | 69.68 | 69.70 | 78.70 | 57.27 |
| U1 | 34.50 ± 0.08 | 45.74 ± 0.21 | 46.41 ± 0.26 | 57.93 ± 0.22 | 58.70 ± 0.92 | 69.67 ± 0.48 | 70.30 ± 1.31 | 78.77 ± 1.11 | 57.75 ± 0.35 |
| U1_noscore | 34.22 ± 0.26 | 45.47 ± 0.27 | 45.77 ± 0.35 | 57.62 ± 0.55 | 58.00 ± 0.24 | 69.47 ± 0.70 | 68.80 ± 1.39 | 78.03 ± 0.95 | 57.17 ± 0.31 |
| hycoclip_vanila 90k | 49.29 | 61.03 | 62.04 | 73.44 | 76.06 | 84.76 | 85.90 | 91.00 | 72.94 |
| CLIP 90k | 47.98 | 60.09 | 62.34 | 73.38 | 74.54 | 83.24 | 85.20 | 90.70 | 72.18 |
| c12 90k (continued)† | 48.17 | 60.15 | 62.00 | 73.00 | 76.16 | 84.24 | 85.80 | 91.80 | 72.66 |
| U1 90k | 45.46 | 57.74 | 58.26 | 69.96 | 72.76 | 82.04 | 81.40 | 88.80 | 69.55 |
| U1_noscore 90k | 45.02 | 56.76 | 58.14 | 69.02 | 71.46 | 80.20 | 79.90 | 86.00 | 68.31 |


### 2e. Coarse-label zero-shot classification

| model | CIFAR-20 direct | CIFAR-20 fine→coarse | Entity-13 direct | Entity-13 fine→coarse | Entity-30 direct | Entity-30 fine→coarse |
|---|---|---|---|---|---|---|
| hycoclip_vanila | 30.73 | 48.82 | 47.75 | 67.58 | 36.21 | 53.81 |
| CLIP | 26.16 | 41.54 | 48.29 | 67.14 | 35.57 | 52.93 |
| c16 | 34.92 | 54.74 | 51.84 | 70.98 | 35.98 | 57.56 |
| c12 | 33.91 ± 0.58 | 52.88 ± 0.61 | 53.60 ± 0.28 | 71.49 ± 0.46 | 36.65 ± 0.74 | 58.02 ± 0.33 |
| c12_undetach | 33.47 | 53.64 | 54.45 | 71.32 | 36.78 | 57.23 |
| c12_hierchain | 33.54 | 52.98 | 55.51 | 71.12 | 37.98 | 57.31 |
| c12_floor | 31.95 | 51.48 | 52.83 | 71.17 | 37.97 | 58.32 |
| U1 | 33.25 ± 0.85 | 52.70 ± 0.90 | 54.67 ± 1.89 | 71.53 ± 0.52 | 38.01 ± 0.78 | 57.76 ± 0.56 |
| U1_noscore | 33.25 ± 1.29 | 53.40 ± 1.08 | 55.12 ± 1.16 | 71.63 ± 0.32 | 37.86 ± 1.10 | 58.53 ± 0.40 |
| hycoclip_vanila 90k | 45.20 | 65.64 | 64.93 | 83.35 | 43.72 | 74.08 |
| CLIP 90k | 32.83 | 54.66 | 57.90 | 80.32 | 42.67 | 69.21 |
| c12 90k (continued)† | 42.39 | 64.60 | 62.35 | 81.65 | 41.97 | 71.85 |
| U1 90k | 39.12 | 61.79 | 63.85 | 80.51 | 42.86 | 70.23 |
| U1_noscore 90k | 39.62 | 60.85 | 63.23 | 80.29 | 42.43 | 69.12 |

direct: classify among the coarse class names. fine→coarse: classify among the fine classes of the set and map the prediction to its coarse class. CIFAR-100 test (10,000 images); ImageNet val restricted to the BREEDS Entity-13 (260 classes) / Entity-30 (240 classes) sets.


## 3. Lexical hierarchy and entailment benchmarks

| model | HyperLex g | HyperLex g (nouns) | HyperLex cos | HC precision | HC recall | HC d_corr | HC AUC g | HC AUC angle-only | HC AUC radius-only | CIFAR coarse→fine T30 z |
|---|---|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 0.301 | 0.334 | 0.194 | 0.055 | 0.215 | 0.900 | 0.973 | 0.990 | 0.424 | 2.12 |
| CLIP | n/a | n/a | 0.129 | 0.068 | 0.185 | 0.878 | n/a | 0.985 | 0.385 | — |
| c16 | 0.169 | 0.207 | 0.158 | 0.105 | 0.182 | 0.837 | 0.937 | 0.993 | 0.558 | — |
| c12 | 0.136 ± 0.008 | 0.173 ± 0.006 | 0.149 ± 0.003 | 0.095 ± 0.002 | 0.107 ± 0.003 | 0.664 ± 0.009 | 0.976 ± 0.001 | 0.992 ± 0.000 | 0.660 ± 0.001 | -2.95 ± 1.05 |
| c12_undetach | 0.105 | 0.129 | 0.134 | 0.124 | 0.181 | 0.716 | 0.968 | 0.992 | 0.661 | 2.75 |
| c12_hierchain | 0.293 | 0.329 | 0.001 | 0.105 | 0.096 | 0.498 | 0.749 | 0.953 | 0.598 | -2.38 |
| c12_floor | 0.482 | 0.523 | 0.046 | 0.044 | 0.271 | 0.878 | 0.671 | 0.966 | 0.516 | 0.71 |
| U1 | 0.476 ± 0.004 | 0.515 ± 0.004 | 0.054 ± 0.010 | 0.047 ± 0.001 | 0.274 ± 0.010 | 0.858 ± 0.008 | 0.687 ± 0.005 | 0.960 ± 0.001 | 0.522 ± 0.003 | 1.45 ± 0.65 |
| U1_noscore | 0.481 ± 0.010 | 0.528 ± 0.009 | 0.064 ± 0.005 | 0.053 ± 0.001 | 0.305 ± 0.004 | 0.890 ± 0.004 | 0.732 ± 0.005 | 0.964 ± 0.001 | 0.528 ± 0.005 | 0.76 ± 0.88 |
| hycoclip_vanila 90k | 0.375 | 0.413 | 0.223 | 0.095 | 0.344 | 0.903 | 0.984 | 0.990 | 0.468 | — |
| CLIP 90k | n/a | n/a | 0.132 | 0.093 | 0.254 | 0.921 | n/a | 0.981 | 0.415 | — |
| c12 90k (continued)† | 0.146 | 0.184 | 0.150 | 0.188 | 0.201 | 0.640 | 0.975 | 0.994 | 0.682 | -2.82 |
| U1 90k | 0.334 | 0.372 | 0.025 | 0.151 | 0.204 | 0.375 | 0.725 | 0.953 | 0.608 | -0.86 |
| U1_noscore 90k | 0.489 | 0.531 | 0.066 | 0.067 | 0.362 | 0.859 | 0.734 | 0.967 | 0.541 | -0.60 |

HyperLex: Spearman ρ with the graded human hypernymy score (2,616 pairs; nouns 2,163); g = 1 − Ξ/ω (cone score, hyperbolic only), cos = cosine. HC = HierarCaps: precision / recall / d_corr with the paper protocol (Alper & Averbuch-Elor, ECCV 2024; root = hyperboloid origin, CLIP: ""), AUC = true vs corrupted chains (23,479) with the chain score g, its angle part, or its radius part (0.5 = chance). T30 z: directed coarse→fine radial test on CIFAR-100 (paper Table 30, z ≥ 1.6 one-sided).


## 4. Embedding geometry

Geometry report on 1,000 GRIT probe samples (grit_native_1k). I image, Ib box image, T caption, Tb box text; H1–H4 HyperHi5 levels (H4 most general). Not defined for CLIP (Euclidean).


### 4a. N1: median radius √c·‖x̃‖

| model | I | Ib | T | Tb | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 0.198 | 0.198 | 0.117 | 0.099 | — | — | — | — |
| c16 | 0.700 | 0.686 | 0.483 | 0.418 | 0.417 | 0.417 | 0.417 | 0.417 |
| c12 | 0.503 ± 0.000 | 0.447 ± 0.001 | 0.443 ± 0.000 | 0.418 ± 0.000 | 0.418 (1/3) | 0.418 (1/3) | 0.418 (1/3) | 0.418 (1/3) |
| c12_undetach | 0.528 | 0.464 | 0.457 | 0.419 | — | — | — | — |
| c12_hierchain | 0.500 | 0.444 | 0.441 | 0.418 | 0.429 | 0.428 | 0.426 | 0.423 |
| c12_floor | 0.682 | 0.662 | 0.573 | 0.522 | 0.477 | 0.432 | 0.429 | 0.425 |
| U1 | 0.685 ± 0.001 | 0.664 ± 0.002 | 0.563 ± 0.001 | 0.508 ± 0.000 | 0.482 ± 0.001 | 0.433 ± 0.001 | 0.428 ± 0.001 | 0.425 ± 0.001 |
| U1_noscore | 0.712 ± 0.001 | 0.692 ± 0.002 | 0.587 ± 0.001 | 0.532 ± 0.001 | 0.473 (1/3) | 0.432 (1/3) | 0.429 (1/3) | 0.424 (1/3) |
| hycoclip_vanila 90k | 0.200 | 0.200 | 0.122 | 0.100 | 0.083 | 0.080 | 0.079 | 0.079 |
| c12 90k (continued)† | 0.547 | 0.440 | 0.454 | 0.418 | — | — | — | — |
| U1 90k | 0.560 | 0.481 | 0.464 | 0.421 | — | — | — | — |
| U1_noscore 90k | 0.766 | 0.739 | 0.605 | 0.536 | — | — | — | — |

H1–H4: only where a HyperHi5-level extraction exists.


### 4b. N2: median aperture (°) and saturation

| model | aperture I | aperture Ib | aperture T | aperture Tb | saturated I | saturated Ib | saturated T | saturated Tb |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 89.9 | 89.9 | 89.9 | 89.9 | 0.827 | 0.885 | 1.000 | 1.000 |
| c16 | 29.7 | 30.3 | 45.8 | 55.9 | 0.000 | 0.000 | 0.000 | 0.737 |
| c12 | 43.5 ± 0.0 | 50.9 ± 0.2 | 51.4 ± 0.0 | 56.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| c12_undetach | 41.0 | 48.3 | 49.3 | 55.7 | 0.000 | 0.000 | 0.000 | 0.000 |
| c12_hierchain | 43.9 | 51.3 | 51.7 | 56.0 | 0.000 | 0.032 | 0.013 | 0.788 |
| c12_floor | 30.5 | 31.6 | 37.2 | 41.6 | 0.000 | 0.000 | 0.000 | 0.000 |
| U1 | 30.4 ± 0.1 | 31.5 ± 0.1 | 38.0 ± 0.0 | 43.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| U1_noscore | 29.1 ± 0.1 | 30.0 ± 0.1 | 36.2 ± 0.1 | 40.6 ± 0.1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| hycoclip_vanila 90k | 86.5 | 89.9 | 89.9 | 89.9 | 0.421 | 0.596 | 1.000 | 1.000 |
| c12 90k (continued)† | 39.3 | 51.9 | 49.7 | 56.0 | 0.000 | 0.000 | 0.000 | 0.000 |
| U1 90k | 38.2 | 46.0 | 48.2 | 55.3 | 0.000 | 0.000 | 0.000 | 0.000 |
| U1_noscore 90k | 26.9 | 28.0 | 35.0 | 40.3 | 0.000 | 0.000 | 0.000 | 0.000 |

saturated = fraction of apertures within 0.01 rad of their ceiling.


### 4c. N3: cone violation rate (η = 1) and z vs shuffled pairs

| model | viol T⊒I | viol Tb⊒Ib | viol Ib⊒I | viol Tb⊒T | z T⊒I | z Tb⊒Ib | z Ib⊒I | z Tb⊒T |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 0.000 | 0.000 | 0.988 | 0.319 | 36.67 | 11.95 | -25.27 | 115.80 |
| c16 | 0.929 | 0.498 | 1.000 | 0.945 | 100.48 | 78.46 | 0.00 | 218.01 |
| c12 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.002 | 0.996 ± 0.002 | 0.00 ± 0.00 | 0.00 ± 0.00 | 65.17 ± 9.50 | 60.74 ± 18.30 |
| c12_undetach | 1.000 | 1.000 | 0.995 | 0.995 | 0.00 | 0.00 | 62.12 | 79.08 |
| c12_hierchain | 1.000 | 1.000 | 0.992 | 0.999 | 0.00 | 0.00 | 87.03 | 31.60 |
| c12_floor | 1.000 | 1.000 | 1.000 | 0.994 | 0.00 | -0.36 | 0.00 | 27.84 |
| U1 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.986 ± 0.002 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 101.52 ± 13.19 |
| U1_noscore | 1.000 ± 0.000 | 1.000 ± 0.001 | 1.000 ± 0.000 | 0.995 ± 0.002 | 0.00 ± 0.00 | 0.24 ± 1.35 | 0.00 ± 0.00 | 11.80 ± 5.02 |
| hycoclip_vanila 90k | 0.000 | 0.000 | 0.999 | 0.363 | 90.58 | 30.41 | -0.02 | 143.06 |
| c12 90k (continued)† | 1.000 | 1.000 | 0.974 | 0.988 | 0.00 | 0.00 | 171.27 | 101.99 |
| U1 90k | 1.000 | 1.000 | 0.993 | 0.981 | 0.00 | 0.00 | 87.01 | 123.96 |
| U1_noscore 90k | 0.999 | 0.999 | 1.000 | 0.981 | 44.70 | 1.80 | 0.00 | 84.18 |

viol = fraction of matched pairs whose child lies outside the parent's cone.


### 4d. N4 radial excess z, N5 taxonomy regression

| model | N4 z T⊒I | N4 z Tb⊒Ib | N4 z Ib⊒I | N4 z Tb⊒T | N5 r²_cos | N5 Δr²_norm | N5 Mantel p | N5 taxonomy r |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 0.00 | 0.00 | 0.22 | 7.99 | 0.2516 | 0.0069 | 0.0934 | 0.5016 |
| c16 | 0.00 | 0.00 | 8.48 | 4.30 | — | — | — | — |
| c12 | -0.33 ± 0.61 | 0.24 ± 0.49 | 2.54 ± 1.42 | -0.81 ± 0.93 | 0.2239 ± 0.0075 | 0.0040 ± 0.0056 | 0.4856 ± 0.4339 | 0.4732 ± 0.0079 |
| c12_undetach | -0.03 | -0.38 | 1.48 | -0.63 | 0.2364 | 0.0036 | 0.2339 | 0.4862 |
| c12_hierchain | 0.97 | 0.25 | -0.84 | -0.82 | 0.2515 | 0.0002 | 0.7399 | 0.5015 |
| c12_floor | 0.00 | -1.44 | 4.11 | 1.31 | 0.2355 | 0.0028 | 0.1994 | 0.4853 |
| U1 | 0.00 ± 0.00 | 0.62 ± 0.09 | 1.97 ± 1.21 | 0.92 ± 0.50 | 0.2282 ± 0.0056 | 0.0053 ± 0.0034 | 0.1600 ± 0.1067 | 0.4777 ± 0.0058 |
| U1_noscore | 0.00 ± 0.00 | 0.47 ± 0.05 | 1.72 ± 0.27 | 2.40 ± 0.50 | 0.2395 ± 0.0094 | 0.0043 ± 0.0009 | 0.1572 ± 0.0473 | 0.4893 ± 0.0096 |
| hycoclip_vanila 90k | 0.00 | 0.00 | 3.81 | 6.29 | — | — | — | — |
| c12 90k (continued)† | 0.00 | 1.10 | 0.60 | -4.01 | 0.2227 | 0.0033 | 0.2541 | 0.4719 |
| U1 90k | 0.00 | 0.50 | 0.58 | -0.41 | 0.2257 | 0.0055 | 0.1272 | 0.4751 |
| U1_noscore 90k | 0.00 | 0.52 | 3.25 | 2.69 | 0.2325 | 0.0111 | 0.0286 | 0.4821 |


### 4e. Cone margin g = 1 − Ξ/ω: median (matched pairs) and matched-vs-shuffled AUC

| model | median g T⊒I | median g Tb⊒Ib | median g Ib⊒I | median g Tb⊒T | AUC T⊒I | AUC Tb⊒Ib | AUC Ib⊒I | AUC Tb⊒T |
|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila | 0.269 | 0.327 | -0.127 | 0.043 | 0.975 | 0.922 | 0.993 | 0.949 |
| c16 | -0.257 | 0.001 | -2.077 | -0.373 | 0.946 | 0.831 | 0.853 | 0.858 |
| c12 | -0.703 ± 0.006 | -0.742 ± 0.003 | -0.617 ± 0.002 | -0.653 ± 0.003 | 0.969 ± 0.001 | 0.690 ± 0.002 | 0.773 ± 0.001 | 0.943 ± 0.003 |
| c12_undetach | -0.751 | -0.755 | -0.608 | -0.639 | 0.971 | 0.672 | 0.764 | 0.912 |
| c12_hierchain | -0.698 | -0.755 | -0.612 | -0.653 | 0.966 | 0.676 | 0.772 | 0.916 |
| c12_floor | -1.029 | -0.805 | -1.819 | -0.923 | 0.962 | 0.732 | 0.812 | 0.856 |
| U1 | -1.007 ± 0.005 | -0.752 ± 0.006 | -1.858 ± 0.020 | -0.857 ± 0.002 | 0.961 ± 0.003 | 0.739 ± 0.002 | 0.834 ± 0.002 | 0.846 ± 0.002 |
| U1_noscore | -1.058 ± 0.012 | -0.807 ± 0.003 | -2.007 ± 0.005 | -0.923 ± 0.002 | 0.967 ± 0.003 | 0.736 ± 0.002 | 0.840 ± 0.005 | 0.826 ± 0.002 |
| hycoclip_vanila 90k | 0.236 | 0.277 | -0.149 | 0.036 | 0.996 | 0.959 | 0.994 | 0.965 |
| c12 90k (continued)† | -0.672 | -0.807 | -0.448 | -0.657 | 0.983 | 0.696 | 0.780 | 0.952 |
| U1 90k | -0.710 | -0.772 | -0.655 | -0.647 | 0.987 | 0.667 | 0.758 | 0.877 |
| U1_noscore 90k | -1.047 | -0.781 | -2.228 | -0.939 | 0.982 | 0.759 | 0.832 | 0.821 |

g > 0: child inside the parent's cone. AUC 0.5 = matched pairs not separated from shuffled ones.


## 5. 90k runs: every 10k checkpoint

Each 90k run evaluated at 10k, 20k, …, 90k with the same pipeline. U1_90k, U1_noscore_90k and the hycoclip_vanila run share one schedule (4k warmup, cosine to 0 at 90k); c12 90k is the continued run (its 20k row is c12 seed 0 — byte-identical checkpoint; its 10k checkpoint was not evaluated).

| run | step | ImageNet | 18-ds mean | TIE ↓ | R@ mean | HyperLex g | HC recall | HC AUC g | Entity-30 |
|---|---|---|---|---|---|---|---|---|---|
| U1 90k | 10k | 10.30 | 22.28 | 6.998 | 38.21 | 0.479 | 0.211 | 0.682 | 29.04 |
| U1 90k | 20k | 16.17 | 25.51 | 6.104 | 51.50 | 0.435 | 0.229 | 0.684 | 35.99 |
| U1 90k | 30k | 18.79 | 27.59 | 5.699 | 55.54 | 0.417 | 0.167 | 0.716 | 35.59 |
| U1 90k | 40k | 21.21 | 28.17 | 5.512 | 59.36 | 0.365 | 0.171 | 0.721 | 37.77 |
| U1 90k | 50k | 23.62 | 30.44 | 5.187 | 63.37 | 0.332 | 0.184 | 0.719 | 41.25 |
| U1 90k | 60k | 26.50 | 32.24 | 4.912 | 66.72 | 0.351 | 0.192 | 0.731 | 41.46 |
| U1 90k | 70k | 27.92 | 33.21 | 4.797 | 67.09 | 0.356 | 0.206 | 0.723 | 43.38 |
| U1 90k | 80k | 29.93 | 34.76 | 4.633 | 68.84 | 0.333 | 0.213 | 0.720 | 42.26 |
| U1 90k | 90k | 30.73 | 35.39 | 4.540 | 69.55 | 0.334 | 0.204 | 0.725 | 42.86 |
| U1_noscore 90k | 10k | 10.55 | 22.53 | 6.917 | 39.76 | 0.483 | 0.225 | 0.717 | 29.13 |
| U1_noscore 90k | 20k | 16.39 | 25.40 | 6.042 | 51.17 | 0.462 | 0.286 | 0.714 | 37.86 |
| U1_noscore 90k | 30k | 18.76 | 27.05 | 5.772 | 56.26 | 0.473 | 0.294 | 0.715 | 36.05 |
| U1_noscore 90k | 40k | 22.44 | 29.77 | 5.386 | 61.07 | 0.467 | 0.320 | 0.719 | 38.38 |
| U1_noscore 90k | 50k | 25.01 | 30.57 | 5.046 | 62.96 | 0.476 | 0.322 | 0.714 | 40.63 |
| U1_noscore 90k | 60k | 24.97 | 31.13 | 5.128 | 62.80 | 0.481 | 0.340 | 0.734 | 41.78 |
| U1_noscore 90k | 70k | 28.12 | 33.02 | 4.751 | 66.23 | 0.494 | 0.354 | 0.737 | 43.24 |
| U1_noscore 90k | 80k | 28.51 | 33.35 | 4.778 | 65.96 | 0.487 | 0.347 | 0.737 | 41.33 |
| U1_noscore 90k | 90k | 30.18 | 34.47 | 4.579 | 68.31 | 0.489 | 0.362 | 0.734 | 42.43 |
| hycoclip_vanila 90k | 10k | 9.08 | 21.00 | 7.177 | 34.53 | 0.229 | 0.158 | 0.944 | 25.00 |
| hycoclip_vanila 90k | 20k | 14.66 | 23.61 | 6.239 | 48.21 | 0.284 | 0.215 | 0.965 | 33.89 |
| hycoclip_vanila 90k | 30k | 18.19 | 26.38 | 5.812 | 54.08 | 0.272 | 0.240 | 0.977 | 34.98 |
| hycoclip_vanila 90k | 40k | 21.00 | 28.08 | 5.516 | 60.26 | 0.297 | 0.275 | 0.978 | 37.60 |
| hycoclip_vanila 90k | 50k | 23.51 | 30.22 | 5.210 | 62.05 | 0.363 | 0.263 | 0.980 | 39.52 |
| hycoclip_vanila 90k | 60k | 26.81 | 31.25 | 4.834 | 65.73 | 0.356 | 0.284 | 0.981 | 42.75 |
| hycoclip_vanila 90k | 70k | 29.93 | 33.73 | 4.515 | 69.23 | 0.365 | 0.316 | 0.983 | 43.62 |
| hycoclip_vanila 90k | 80k | 32.44 | 35.58 | 4.266 | 72.36 | 0.370 | 0.337 | 0.985 | 43.85 |
| hycoclip_vanila 90k | 90k | 33.28 | 36.30 | 4.171 | 72.94 | 0.375 | 0.344 | 0.984 | 43.72 |
| c12 90k (continued)† | 10k | — | — | — | — | — | — | — | — |
| c12 90k (continued)† | 20k | 19.74 | 28.59 | 5.683 | 57.16 | 0.128 | 0.108 | 0.975 | 36.07 |
| c12 90k (continued)† | 30k | 18.43 | 27.40 | 5.797 | 56.16 | 0.141 | 0.106 | 0.972 | 33.81 |
| c12 90k (continued)† | 40k | 21.80 | 28.88 | 5.430 | 60.48 | 0.141 | 0.146 | 0.976 | 37.99 |
| c12 90k (continued)† | 50k | 23.98 | 30.62 | 5.147 | 63.32 | 0.141 | 0.147 | 0.975 | 37.43 |
| c12 90k (continued)† | 60k | 26.60 | 33.01 | 4.839 | 67.34 | 0.137 | 0.175 | 0.980 | 38.58 |
| c12 90k (continued)† | 70k | 29.45 | 34.55 | 4.519 | 70.24 | 0.145 | 0.188 | 0.973 | 41.87 |
| c12 90k (continued)† | 80k | 31.06 | 36.11 | 4.406 | 72.14 | 0.146 | 0.198 | 0.975 | 41.56 |
| c12 90k (continued)† | 90k | 31.76 | 36.38 | 4.332 | 72.66 | 0.146 | 0.201 | 0.975 | 41.97 |

Single seed. CLIP 90k is in Sections 2–3 (final checkpoint only).

![90k runs, every evaluated 10k checkpoint](figs/A6_90k_vs_step.png)

*90k runs, every evaluated 10k checkpoint: ImageNet zero-shot accuracy, retrieval mean R@k (8 COCO/Flickr numbers) and HyperLex ρ with the chain score g (same files and scoring as the report's Section 7). Evaluated so far: U1_90k: 9/9 steps; U1_noscore_90k: 9/9 steps; c12_90k (continued): 8/9 steps; vanila (90k run): 9/9 steps.*

## 6. Ablations and sensitivity (20k)


### 6a. U1 family (one change each vs U1)

| model | change vs parent | n | ImageNet | 18-ds mean | TIE ↓ | R@ mean | HyperLex g | HC recall | HC AUC g | HC d_corr | Entity-30 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U1 | negatives.detach_aperture True → False | 3 | 19.77 ± 0.15 | 28.12 ± 0.68 | 5.631 ± 0.025 | 57.75 ± 0.35 | 0.476 ± 0.004 | 0.274 ± 0.010 | 0.687 ± 0.005 | 0.858 ± 0.008 | 38.01 ± 0.78 |
| U1_noscore | use_scores False, eta_mode const | 3 | 19.92 ± 0.10 | 28.18 ± 0.42 | 5.637 ± 0.024 | 57.17 ± 0.31 | 0.481 ± 0.010 | 0.305 ± 0.004 | 0.732 ± 0.005 | 0.890 ± 0.004 | 37.86 ± 1.10 |
| U1_norad | λ_rad 1.0 → 0 | 1 | 20.01 | 28.38 | 5.609 | 57.38 | 0.450 | 0.230 | 0.680 | 0.804 | 37.00 |
| U1_orig | chains proposed → original | 1 | 20.11 | 28.47 | 5.607 | 57.63 | 0.476 | 0.284 | 0.688 | 0.859 | 37.36 |
| c12_undetach (no hierarchy) | negatives.detach_aperture True → False | 1 | 19.46 | 28.01 | 5.694 | 57.05 | 0.105 | 0.181 | 0.968 | 0.716 | 36.78 |
| c12_hierchain (aperture detached) | + HyperHi5 hierarchy chain (λ_chain, λ_rad) | 1 | 19.32 | 27.93 | 5.773 | 56.86 | 0.293 | 0.096 | 0.749 | 0.498 | 37.98 |


### 6b. U1_noscore sensitivity (seed 0, one hyperparameter each)

| model | change vs U1_noscore | ImageNet | 18-ds mean | TIE ↓ | R@ mean | HyperLex g | HC recall | HC AUC g | HC d_corr | Entity-30 |
|---|---|---|---|---|---|---|---|---|---|---|
| U1_noscore (seed 0) | — | 19.96 | 28.33 | 5.658 | 57.53 | 0.490 | 0.301 | 0.727 | 0.893 | 37.77 |
| U1_noscore λ_chain 0.2 | λ_chain 0.4 → 0.2 | 19.85 | 28.41 | 5.647 | 57.87 | 0.475 | 0.277 | 0.725 | 0.875 | 39.58 |
| U1_noscore λ_chain 0.8 | λ_chain 0.4 → 0.8 | 19.57 | 27.79 | 5.718 | 56.71 | 0.479 | 0.297 | 0.735 | 0.903 | 38.51 |
| U1_noscore λ_rad 3.0 | λ_rad 1.0 → 3.0 | 19.85 | 27.97 | 5.641 | 57.13 | 0.511 | 0.322 | 0.774 | 0.903 | 37.81 |
| U1_noscore δ 0.025 | δ 0.05 → 0.025 | 19.96 | 28.23 | 5.658 | 57.37 | 0.488 | 0.313 | 0.729 | 0.906 | 40.30 |
| U1_noscore δ 0.1 | δ 0.05 → 0.1 | 19.93 | 28.09 | 5.648 | 58.11 | 0.484 | 0.312 | 0.728 | 0.891 | 38.89 |

Seed-0 runs only, so compare against the U1_noscore seed std in 6a.


## 7. Distance-to-origin (radius) distributions

‖x̃‖ is a monotone function of the geodesic distance to the origin: d = asinh(√c·‖x̃‖)/√c (see docs/CONVENTIONS.md).


Histogram + KDE of the space-component norm ‖x̃‖ per entity (images, image boxes, captions, box texts) and HyperHi5 level H1–H4 (H4 most general), 168 batches of 768 GRIT samples (visualizations/scripts/spatial_norm_dist_3.py). Every model is plotted on the same data pipeline (HierChainGroundedMapper, seed 0). The x-axis is zoomed per plot to its 0.5–99.5 percentile, so positions are not comparable across plots by eye; the medians are in Section 4a. Curvature is 0.5 for all c-arms and learned (from 1.0) for hycoclip_vanila. No plot for CLIP (unit-norm embeddings).


### 7a. 20k models (KDE)

| **hycoclip_vanila — 20k** | **c16 — 20k** |
|---|---|
| ![hycoclip_vanila — 20k](figs/hycoclip_vanila_20k_step20k_kde.png) | ![c16 — 20k](figs/c16_step20k_kde.png) |
| **c12 — 20k** | **c12_undetach — 20k** |
| ![c12 — 20k](figs/c12_step20k_kde.png) | ![c12_undetach — 20k](figs/c12_undetach_step20k_kde.png) |
| **c12_hierchain — 20k** | **c12_floor — 20k** |
| ![c12_hierchain — 20k](figs/c12_hierchain_kde.png) | ![c12_floor — 20k](figs/c12_hierchain_floor_kde.png) |
| **U1 — 20k** | **U1_noscore — 20k** |
| ![U1 — 20k](figs/c12_hierchain_undetach_step20k_kde.png) | ![U1_noscore — 20k](figs/c12_hierchain_undetach_noscore_step20k_kde.png) |

### 7b. 90k runs: step 20k vs step 90k (KDE)

| **hycoclip_vanila 90k — step 20k** | **hycoclip_vanila 90k — step 90k** |
|---|---|
| ![hycoclip_vanila 90k — step 20k](figs/hycoclip_vanila_step20k_kde.png) | ![hycoclip_vanila 90k — step 90k](figs/hycoclip_vanila_step90k_kde.png) |
| **c12 90k (continued) — step 20k** | **c12 90k (continued) — step 90k** |
| ![c12 90k (continued) — step 20k](figs/c12_step20k_kde.png) | ![c12 90k (continued) — step 90k](figs/c12_90k_step90k_kde.png) |
| **U1 90k — step 20k** | **U1 90k — step 90k** |
| ![U1 90k — step 20k](figs/c12_hierchain_undetach_full90k_step20k_kde.png) | ![U1 90k — step 90k](figs/c12_hierchain_undetach_full90k_step90k_kde.png) |
| **U1_noscore 90k — step 20k** | **U1_noscore 90k — step 90k** |
| ![U1_noscore 90k — step 20k](figs/c12_hierchain_undetach_noscore_full90k_step20k_kde.png) | ![U1_noscore 90k — step 90k](figs/c12_hierchain_undetach_noscore_full90k_step90k_kde.png) |

### 7c. Same plots as histograms (20k models)

| **hycoclip_vanila — 20k, histogram + KDE** | **c16 — 20k, histogram + KDE** |
|---|---|
| ![hycoclip_vanila — 20k, histogram + KDE](figs/hycoclip_vanila_20k_step20k.png) | ![c16 — 20k, histogram + KDE](figs/c16_step20k.png) |
| **c12 — 20k, histogram + KDE** | **c12_undetach — 20k, histogram + KDE** |
| ![c12 — 20k, histogram + KDE](figs/c12_step20k.png) | ![c12_undetach — 20k, histogram + KDE](figs/c12_undetach_step20k.png) |
| **c12_hierchain — 20k, histogram + KDE** | **c12_floor — 20k, histogram + KDE** |
| ![c12_hierchain — 20k, histogram + KDE](figs/c12_hierchain.png) | ![c12_floor — 20k, histogram + KDE](figs/c12_hierchain_floor.png) |
| **U1 — 20k, histogram + KDE** | **U1_noscore — 20k, histogram + KDE** |
| ![U1 — 20k, histogram + KDE](figs/c12_hierchain_undetach_step20k.png) | ![U1_noscore — 20k, histogram + KDE](figs/c12_hierchain_undetach_noscore_step20k.png) |

## 8. Paper figures

scripts/paper_figs.py (built from saved outputs; captions from paper_figs_data/manifest.json).

![Radius density](figs/A2_radius_kde.png)

*Radius density (Gaussian KDE, cut at the data range) of u = √c·d_geo per entity; image, box image, caption, box text: GRIT probe (shard 02050, n = 1000, cmp_ARM d_geo); H1–H4: every annotated HyperHi5 box of shards 02049+02050 (hierchain npz). Shared x-axis; dashed line = ρ_min of the domain aperture.*

![Hierarchy probe](figs/A1a_hier_order_rate.png)

*Hierarchy probe: per chain link, the fraction of valid pairs whose parent is closer to the origin than its child (u = √c·d_geo), all annotated HyperHi5 boxes of GRIT shards 02049+02050; U1: mean of seeds 0–2 with min–max bar.*

![Hierarchy probe](figs/A1b_hier_median_u.png)

*Hierarchy probe: median u = √c·d_geo of box text and H1–H4 per model (own y-axis per panel; U1: mean of seeds 0–2 with min–max bar). Same records as A1a.*

![Radial force on box text per loss term, mean over instances of w·∂T/∂u](figs/A4_forces_box_text.png)

*Radial force on box text per loss term, mean over instances of w·∂T/∂u (u = √c·d_geo; > 0 = gradient descent moves box text toward the origin) at 5k, 10k, 15k, 20k; 8 fixed batches of 192 (scripts/loss_forces.py); panels: c12, c12_hierchain, U1, c12_undetach.*

![Weighted loss term w·T vs training step](figs/A5_terms_vs_step.png)

*Weighted loss term w·T vs training step (checkpoints 5k–20k), mean over 8 fixed batches of 192 (scripts/loss_forces.py, contrastive / negative pools of 192, not training's 768); c12 vs U1. L_neg weight = λ_neg(t) at that step.*

### Per-sample hierarchy figures (crops, HyperHi5 chains, entailment cones)

![Gene Kelly — Sample 009981144](figs/A3_cones_009981144.png)

*Gene Kelly — Sample 009981144: every node at its true u (edges green solid = child inside the parent's cone in 512-D, red dashed = outside) and, per edge, the exterior angle vs the parent's aperture; arms vanila_90k, c12, U1 (geometry of scripts/chain_cones_sample.py).*

![dry grass — Sample 009980679](figs/A3_cones_009980679.png)

*dry grass — Sample 009980679: every node at its true u (edges green solid = child inside the parent's cone in 512-D, red dashed = outside) and, per edge, the exterior angle vs the parent's aperture; arms vanila_90k, c12, U1 (geometry of scripts/chain_cones_sample.py).*

![cottage — Sample 009988381.parent001](figs/A3_cones_009988381.parent001.png)

*cottage — Sample 009988381.parent001: every node at its true u (edges green solid = child inside the parent's cone in 512-D, red dashed = outside) and, per edge, the exterior angle vs the parent's aperture; arms vanila_90k, c12, U1 (geometry of scripts/chain_cones_sample.py).*

### Per-sample hierarchy figures: c12, c12_hierchain, c12_hierchain_floor (20k)

An earlier version of the figures above, made on 2026-10-21 with `scripts/chain_cones_sample.py` (`_jobs/chain_cones_sample.sh`). It uses that script's default models, c12, c12_hierchain and c12_hierchain_floor, at their 20k checkpoints.

- **Nodes:** the HyperHi5 levels H4 … H1 of each crop's chain (H4 most general), the box text, the crop, the caption and the full image.
- **Edges:** green solid = child inside the parent's cone in 512-D; red dashed = outside.
- **Small panels:** the exact hyperbolic plane through the origin, the parent and the child. Each is titled with the exterior angle vs the parent's aperture and d|p| = child radius − parent radius.

![Sample 009981144](figs/chain_cones_009981144.png)

*Sample 009981144, “Gene Kelly, in a flotation divice stands in front of a bank of gauges looking up.” (crops “Gene Kelly” and “gauges”). One row group per model: the whole hierarchy at true radius (left) and one exact-plane panel per edge (right). Edges inside the cone: c12 0/15, c12_hierchain 4/15, c12_hierchain_floor 4/15.*

![Sample 009980679](figs/chain_cones_009980679.png)

*Sample 009980679, “Two ants exploring body of dead bumblebee on the dry grass”. Same layout as 009981144.*

![Sample 009988381, crop parent001](figs/chain_cones_009988381.parent001.png)

*Sample 009988381, crop parent001, “Cottage in the woods” (chain house → building → structure → object). Same layout, one crop. Edges inside the cone: c12 0/8, c12_hierchain 3/8, c12_hierchain_floor 3/8.*

![Sample 009983027, all three models](figs/chain_cones_009983027_arms.png)

*Sample 009983027, “Athlete collects orange cones from the basketball court” (crops “orange cones”, “the basketball court”, “Athlete”). Radius ladder per model: every node at its true Poincaré norm |p| (x-axis, toward the origin = more general; lanes are schematic). Edges inside the cone: c12 0/22, c12_hierchain 8/22, c12_hierchain_floor 9/22.*

![Sample 009983027, c12](figs/chain_cones_009983027_c12.png)

*Sample 009983027, c12 only: radius ladder (left) and one exact-plane panel per edge (right).*

![Sample 009983027, c12_hierchain](figs/chain_cones_009983027_c12_hierchain.png)

*Sample 009983027, c12_hierchain only: radius ladder (left) and one exact-plane panel per edge (right).*

![Sample 009983027, c12_hierchain_floor](figs/chain_cones_009983027_c12_hierchain_floor.png)

*Sample 009983027, c12_hierchain_floor only: radius ladder (left) and one exact-plane panel per edge (right).*

## 9. Fast training path: validation run (2026-11-27)

`hycoclip_vanila_20k_fast` = `hycoclip_vanila_20k` plus the throughput switches of `configs/arms/_fast.py`:

- tokenization in the data workers;
- `torch.compile` of both encoders;
- fused AdamW.

Same model, loss, data and schedule. Training took 2 h 20 min instead of 2 h 47 min (−24% per iteration). Metrics are computed with the report's own code (build_meeting_report.get). The last row of each table gives the c12 seed std as a scale for run-to-run variation.

- Most differences are smaller than that std: ImageNet +0.03, 18-ds mean −0.19, retrieval −0.02, Entity-30 −0.24, HyperLex −0.007, HC AUC −0.001.
- About 1–2 std: TIE −0.036 and LCA −0.026, both slightly *better*.
- Clearly above c12's std: Entity-13 +1.53 (but U1's Entity-13 seed std is 1.89) and ImageNet with angle scoring −0.48 (not in the table; c12's angle-ImageNet seed range is 0.17).
- Geometry: c12's seed std is ≈ 0 and the fast run differs by at most 0.007 (viol Tb⊒T).
- One run each, so these are single comparisons, not a test.

Downstream and lexical:

| run | ImageNet | 18-ds mean | TIE ↓ | LCA ↓ | R@ mean | CIFAR-20 | Entity-13 | Entity-30 | HyperLex g | HC AUC g |
|---|---|---|---|---|---|---|---|---|---|---|
| hycoclip_vanila_20k (eager, 0.497 s/iter) | 17.14 | 26.36 | 5.987 | 3.104 | 52.25 | 30.73 | 47.75 | 36.21 | 0.301 | 0.973 |
| hycoclip_vanila_20k_fast (0.377 s/iter) | 17.17 | 26.17 | 5.951 | 3.078 | 52.23 | 31.33 | 49.28 | 35.97 | 0.294 | 0.972 |
| *c12 seed std (3 seeds), for scale* | 0.09 | 0.45 | 0.020 | 0.019 | 0.42 | 0.58 | 0.28 | 0.74 | 0.008 | 0.001 |

Geometry (1,000 GRIT probe samples, as Section 4):

| run | radius T | radius Tb | radius I | aperture T (°) | viol Tb⊒T | g AUC T⊒I | g AUC Tb⊒T |
|---|---|---|---|---|---|---|---|
| hycoclip_vanila_20k (eager, 0.497 s/iter) | 0.117 | 0.099 | 0.198 | 89.9 | 0.319 | 0.975 | 0.949 |
| hycoclip_vanila_20k_fast (0.377 s/iter) | 0.117 | 0.100 | 0.198 | 89.9 | 0.326 | 0.977 | 0.948 |
| *c12 seed std (3 seeds), for scale* | 0.000 | 0.000 | 0.000 | 0.0 | 0.002 | 0.001 | 0.003 |


## 10. Notes

- All numbers come from the fixed evaluator (2026-10-22 or later). The old evaluate.py outputs (angle classification, dot-product retrieval on models2 models) are not used anywhere.
- hycoclip_vanila and CLIP rows are their full-20k-schedule runs; their 90k rows are the end of separate 90k runs. The 20k checkpoints of those 90k runs (mid-schedule) appear only in Section 5.
- c12 90k is a continued run (20k schedule, then a second learning-rate cycle to 90k, last 10k resumed in a second job), not the fresh 90k schedule of U1_90k / U1_noscore_90k / the baselines.
- HierarCaps paper protocol: the paper's root is CLIP's embedding of ""; hyperbolic models use the hyperboloid origin. BREEDS class sets are a port of the robustness library's construction (scripts/build_breeds_sets.py); superclass lists match the BREEDS paper.
- Seed std uses ddof = 1 over 3 seeds; single-seed rows (everything except c12, U1, U1_noscore) have no error bar.
- The same numbers, every other model, the metric glossary and the raw-file index (paths, checkpoint sha256, job IDs) are in output_validation/meeting_2026-11-04/REPORT.html.

## 11. Where the raw files are

| what | path |
|---|---|
| downstream JSONs (keys `dist_*`, `ang_*`) | `output_validation/eval_fixed/<label>/eval_zero_shot_{classification,retrieval}.json`, `eval_hierarchical_metrics.json`; TIE/LCA also in `_jobs/round2_eval_<label>.log` |
| HierarCaps / HyperLex / coarse-label | `output_validation/round2/<task>_<label>.json`, `output_validation/round1/<task>_<label>.json` |
| geometry (Sections 4, 9) | `output_validation/g1to4_<label>_<step>k.json`, `cifar_hier_<label>_<step>k_g5_leafonly_paper.json`, embeddings `cmp_ARM_n1000_<label>_<step>k.npz`, `hierchain_<label>_<step>k.npz` |
| radius-density plots | `visualizations/new/<run>_step<K>k{,_kde}.png` (script `visualizations/scripts/spatial_norm_dist_3.py`) |
| paper figures | `output_validation/paper_figs/` (+ data in `paper_figs_data/`), script `scripts/paper_figs.py` |
| full report (every model, glossary, file index, checkpoint sha256, job ids) | `output_validation/meeting_2026-11-04/REPORT.html` |
| focused report this file is built from | `output_validation/report_2026-11-26/REPORT.{md,html}` |

`output_validation/` and `visualizations/` are inside the repo folder on fast TBSP (`/leonardo_scratch/fast/IscrC_TBSP/anja/repo/hycoclip_v2`), readable only by IscrC_TBSP members. The run directories copied on 2026-12-07 are under `/leonardo_scratch/fast/IscrC_HyCo-V2/anja` (HyCo-V2 members).
