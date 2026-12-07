# HyCoCLIP v2 hand-over (2026-12-07)

This note is for the colleague taking over the project from Anja Stanić (`astanic0`).
It says what the project is, where it stands, where every file lives on Leonardo, how to
train and evaluate, and what has to happen before the storage and budget deadlines.

## 1. What the project is

HyCoCLIP (Pal et al., ICLR 2025) embeds images, texts and their box crops in Lorentz
hyperbolic space and trains with a contrastive loss plus entailment cones:
text ⊐ image, box_text ⊐ box_image, box_image ⊐ image and box_text ⊐ text.
This repo (`hycoclip_v2`, branch `anja`) changes the cones and adds a hierarchy loss:

- **Domain cones.** The aperture is capped at θ_max = 60° and the radius has a floor of
  ρ_min = 0.4 (`enforce_domain`). Curvature is fixed at 0.5.
  Upstream HyCoCLIP uses MERU-style cones with a learned curvature.
- **Batch hard negatives.** For each parent, the 16 most violating in-batch children are
  pushed outside its cone. `detach_aperture` decides whether these negatives can also
  shrink the parent's cone.
- **HyperHi5 hierarchy chain.** About 15% of GRIT training samples have, for the drawn box, a
  4-level chain of increasingly general text (H4 ⊐ H3 ⊐ H2 ⊐ H1 ⊐ box text, H4 the most
  general) with pairwise scores. The chain loss makes each more general level entail the
  next, adds a radial margin, and optionally weights pairs by their HyperHi5 score.

**Main method = U1** (`configs/fixed/c12_hierchain_undetach.py`). It is c12 (domain cones,
c = 0.5, batch negatives) plus the hierarchy chain, with the aperture **not** detached in
the negative term. **U1_noscore** is the same without the HyperHi5 pair scores.

Every model is a ViT-B/16 image encoder with a 12-layer text transformer. Training uses
GRIT, batch 768 on 4×A100, AdamW at lr 5e-4, 4k warm-up, then cosine. The runs are 20k
iterations (90k for the long ones).

## 2. Where the results stand (read these first)

- **All results in one file:** `results/RESULTS.md` in the repo, with its figures in
  `results/figs/`. A copy is in `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/handover/results/`,
  which HyCo-V2 members can read. It covers:
  - downstream, lexical and geometry tables of the most important models, plus the 90k checkpoints and the ablations;
  - distance-to-origin distributions and the paper / per-sample cone figures;
  - the fast-path validation and a raw-file index.
  - Regenerate with `python output_validation/results_2026-12-07/build_results.py`.
- **Main report (facts only, self-contained HTML with plots):**
  `output_validation/report_2026-11-26/REPORT.html` (`REPORT.md` next to it). It covers
  the significant models and 3-seed means for c12, U1 and U1_noscore.
- **Full report (every model, metric glossary, file index, checkpoint sha256, job ids):**
  `output_validation/meeting_2026-11-04/REPORT.html`.

`output_validation/` sits inside the repo folder on fast TBSP. It is gitignored, so it is
**not** on GitHub.

Headline numbers (`report_2026-11-26`, fixed evaluator, scoring = −Lorentz distance):

| model | ImageNet | 18-dataset mean | TIE ↓ | retrieval R@ mean | HyperLex g | HierarCaps AUC g |
|---|---|---|---|---|---|---|
| hycoclip_vanila 20k | 17.14 | 26.36 | 5.987 | 52.25 | 0.301 | 0.973 |
| c12 20k (3 seeds) | 19.73 | 28.11 | 5.661 | 57.18 | 0.136 | 0.976 |
| U1 20k (3 seeds) | 19.77 | 28.12 | 5.631 | 57.75 | 0.476 | 0.687 |
| U1_noscore 20k (3 seeds) | 19.92 | 28.18 | 5.637 | 57.17 | 0.481 | 0.732 |
| hycoclip_vanila 90k | **33.28** | **36.30** | **4.171** | **72.94** | 0.375 | **0.984** |
| U1 90k | 30.73 | 35.39 | 4.540 | 69.55 | 0.334 | 0.725 |
| U1_noscore 90k | 30.18 | 34.47 | 4.579 | 68.31 | **0.489** | 0.734 |

What the numbers show:

- **At 20k,** domain cones with negatives (c12) beat the HyCoCLIP baseline on every
  downstream metric. U1 matches c12 downstream and greatly improves HyperLex (lexical
  entailment), but its HierarCaps cone AUC drops.
- **At 90k,** plain HyCoCLIP (`hycoclip_vanila`) beats U1 / U1_noscore on most
  downstream metrics. U1_noscore keeps the HyperLex advantage.
  - This is the main open question for the paper: the 20k gain does not survive longer training.
  - The c12 90k row in the report is a *continued* run (20k + a second LR cycle), not a fresh 90k schedule.
- **Seed noise:** the 3-seed std is about 0.1 on ImageNet, 0.4–0.7 on the 18-dataset mean
  and 0.3–0.4 on retrieval. Single-seed differences smaller than that are not meaningful.

Older background documents (gitignored, in `docs/` on fast TBSP):

- `docs/RUNS_SUMMARY.md`: the loss in formulas and all early arms c1–c17. State as of Oct 5.
- `docs/HIERARCHY_LOSSES_APERTURE.md`: analysis of the deep/reweight losses.
- `docs/CONVENTIONS.md`: the three different "radius" quantities in the code. Read this before touching geometry code.
- `docs/SPEED_AND_HANG_2026-11-26.md`: training speed and the NCCL hang (Section 6).

## 3. Code map (repo, branch `anja`)

| what | where |
|---|---|
| models | `hycoclip/models2.py`: `HyCoCLIP`, `HyCoCLIPHierChain` (U1 family). `hycoclip/models.py` is legacy. |
| losses | `hycoclip/losses.py`: `hycoclip_loss`, `entailment_loss` (aperture modes, negatives), `hier_chain_loss`, `enforce_domain` |
| geometry | `hycoclip/lorentz.py` |
| data | `hycoclip/data/webdataset_mapper.py`: `GroundedDatasetTarMapper` (GRIT), `HierChainGroundedMapper` (GRIT + HyperHi5 chain). `hycoclip/data/collate.py` tokenizes in the workers. |
| training | `scripts/train.py --config configs/fixed/<arm>.py --num-gpus 4 --output-dir <dir>` |
| run configs ("arms") | `configs/fixed/<arm>.py`, one file per run. Shared blocks (aperture, calibrated negatives) are in `configs/arms/_frozen.py`. The base config is `configs/train_hycoclip_vit_l.py` / `_vit_b.py`. |
| evaluation | `scripts/evaluate.py` (zero-shot classification on 18 datasets, COCO/Flickr retrieval, WordNet TIE/LCA), `scripts/round2_evals.py` (HierarCaps, HyperLex, CIFAR-20, BREEDS), `scripts/geometry_report_1to4.py` / `_5.py` (embedding geometry) |
| tables / figures | `scripts/round1_table.py`, `scripts/round2_table.py`, `scripts/paper_figs.py` |
| tests (no pytest; run `python tests/<file>.py`) | `tests/test_hier_chain.py`, `test_new_arms.py`, `test_eval_scoring.py`, `test_fast_train_path.py`, … |
| exact Python env | `requirements-hycoclipFT-frozen.txt` |

Arm naming:
- `c12_*`: domain cones at 60° with batch negatives.
- `_hierchain`: + HyperHi5 chain.
- `_undetach`: aperture not detached in the negative term.
- `_noscore`: no pair scores.
- `_s1` / `_s2`: seeds.
- `_full90k`: a fresh 90k schedule.
- `hycoclip_vanila_20k`: the HyCoCLIP baseline.
- `clip_20k`: Euclidean CLIP.

Git:
- `anja` contains everything up to 2026-12-07.
- The old experiment branches `v2` (June, one debugging commit) and `inner_product` (May,
  inner-product logits) were **not** merged. `inner_product` changes the loss.
- `anja` is on GitHub (`origin/anja`, github.com/BarnabasJuhasz1/hycoclip_v2; pushed 2026-12-07). `git log origin/anja..anja` lists any local commits not pushed yet.

## 4. Where the files are on Leonardo

Project areas and who can read them:
- `IscrC_TBSP` (budget ends **2026-12-26**). Readable only by IscrC_TBSP members:
  ispinell, astanic0, mmigliar, lmoresca, vsantini, gdamelyd, sfacchia, lromani0, dtegliuc, ecela000.
- `IscrC_HyCo-V2` (budget ends 2027-04-02). Members: gdamelyd, astanic0, bjuhasz0.
- **If you are not in IscrC_TBSP (e.g. bjuhasz0), you cannot read anything in the TBSP rows below.**

| what | path | area |
|---|---|---|
| repo (working copy, branch `anja`) | `/leonardo_scratch/fast/IscrC_TBSP/anja/repo/hycoclip_v2` | fast TBSP |
| result reports, eval JSONs, figures | `<repo>/output_validation/` (`eval_fixed/<arm>/`, `round1/`, `round2/`, `paper_figs/`, `report_2026-11-26/`, `meeting_2026-11-04/`) | fast TBSP |
| docs | `<repo>/docs/` | fast TBSP |
| job scripts (SLURM) | `/leonardo_scratch/fast/IscrC_TBSP/anja/_jobs/` | fast TBSP |
| Python env `hycoclipFT` (torch 2.7, py3.9) | `/leonardo_scratch/fast/IscrC_TBSP/anja/envs/hycoclipFT` | fast TBSP |
| NCCL 2.27.5 (fixes the start-up hang) | `/leonardo_scratch/fast/IscrC_TBSP/anja/envs/nccl-2.27.5/lib/libnccl.so.2` | fast TBSP |
| round-1 runs (c12, c12_hierchain, U1, floor arms, …) | `/leonardo_scratch/fast/IscrC_TBSP/anja/output/training/<arm>/` (some entries are links to the copy below) | fast TBSP |
| **round-2 runs + older runs + hycoclip_vanila 90k (copy, verified)** | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/` (`output/training/`, `output/training_moved/`, `checkpoints/backup/training/hycoclip_vanila/`, `datasets/`) | fast HyCo-V2 |
| GRIT training shards (2051 tars) + box-area sidecar | `/leonardo_work/IscrC_TBSP/anja/datasets/train/GRIT/{processed,box_area}` (the repo's `datasets/train/GRIT` links here) | work TBSP |
| HyperHi5 chains | `/leonardo_work/IscrC_HyCo-V2/shared/datasets/HyperHi5/v1/json_pairwise` | work HyCo-V2 |
| eval datasets | `<repo>/datasets/eval/` (ImageNet val and SUN397 link to `/leonardo_work/IscrC_HyCo-V2/shared/datasets/`), `<repo>/datasets/coco`, `<repo>/datasets/flickr30k`; HyperLex/HierarCaps in `/leonardo_scratch/fast/IscrC_TBSP/anja/datasets/eval_step8/` | mixed |
| PixmoCap, old partial GRIT copy | `/leonardo_scratch/fast/IscrC_TBSP/anja/datasets/train/` | fast TBSP |

Inside a run directory:
- `checkpoint_000XXXXX.pth` every 5k (model, optimizer, scheduler, scaler, iteration);
- `config.yaml` (the resolved config);
- `log-rank0.txt` (losses every 100 iterations);
- TensorBoard events.

## 5. Deadlines and what to do about them

1. **IscrC_TBSP budget ends 2026-12-26.** 30,223 h were left on 2026-12-02.
   - A 4-GPU job bills 32 h per hour, so that is about 940 node-hours.
   - Unused hours are lost. After that date, submit with `--account=IscrC_HyCo-V2`.
2. **TBSP storage is kept 6 months after the project end (until ~2027-06-26)**, then CINECA deletes it.
   - Everything that should survive must move to HyCo-V2 areas before then: repo + `output_validation`, `_jobs`, env, GRIT, eval datasets, round-1 runs.
   - Space is tight. HyCo-V2 fast is 1 TB and ~620 GB of it now holds the scratch copy. HyCo-V2 work had ~285 GB free. GRIT alone is ~760 GB.
   - Pruning checkpoints, e.g. keeping only the evaluated steps per run, will be necessary.
3. **Personal `$SCRATCH` (`/leonardo_scratch/large/userexternal/astanic0`) deletes files not accessed for 40 days.**
   - On 2026-11-27 it already deleted 289 old checkpoints: the repulsion/reweight/deep_prop/clip-pixmocap arms, and `hycoclip_vanila`'s final checkpoint and logs.
   - Everything left there was copied to `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/` on 2026-12-07: 18,209 files, 619 GB, byte-identical, with sha256 spot-checked against the recorded hashes.
   - **Use the HyCo-V2 copy; the scratch originals will disappear from ~2026-12-12.**
   - On 2026-12-07 every reference was switched to the copy:
     - the 73 symlinks in `/leonardo_scratch/fast/IscrC_TBSP/anja/output/training`. Old targets: `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/.symlinks_repointed_20261207.tsv`.
     - the 11 scripts that used `$SCRATCH` paths: `_jobs/round2_{train,eval,watch,smoke_all}.sh`, `train_resilient.sh`, `g5_paper.sh`, `paper_probe_cones.sh`, `grit_box_area.sh`, `scripts/round2_evals.py`, `scripts/build_breeds_sets.py`, `output_validation/meeting_2026-11-04/scripts/build_meeting_report.py`. Backups are `*.bak_20261207`, in `_jobs/` and `_jobs/backup/`.
   - New runs from these scripts now write to `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/training`.

## 6. Training on Leonardo

Speed: one 20k run takes ~2.8 h (U1 ~3.0 h); a 90k run takes ~12.4 h (U1 ~13.4 h).

- **Fast path (−25%, validated):**
  - Add these lines to an arm config (example: `configs/fixed/hycoclip_vanila_20k_fast.py`):
    ```python
    from ..arms._fast import FAST as _FAST
    train.tokenize_in_workers = _FAST.tokenize_in_workers
    train.compile = _FAST.compile
    optim.optimizer.fused = _FAST.fused
    ```
  - Speed: vanila 0.377 s/iter, U1 0.411 s/iter. A 20k run is then ~2.2 h; 90k is ~9.5 h (vanila) or ~10.3 h (U1).
  - The `hycoclip_vanila_20k_fast` validation run matched the normal run within seed noise.
- **Start-up hang:** with the environment's NCCL 2.26.2, about 1 launch in 6 hangs in the first ~100 iterations.
  - Preloading NCCL 2.27.5 fixed it: 0 of 43 runs hung, against 12 of 71 on 2.26.2.
  - In a job script: `export LD_PRELOAD=/leonardo_scratch/fast/IscrC_TBSP/anja/envs/nccl-2.27.5/lib/libnccl.so.2`.
- **Launcher:** `_jobs/train_resilient.sh <arm>` (4 GPUs, 32 CPUs). It sets a 5-min NCCL timeout, restarts inside the job if it still hangs, and uses NCCL 2.27.5 with `NCCL_2275=1`:
  ```
  sbatch --account=IscrC_HyCo-V2 --export=ALL,NCCL_2275=1 --time=02:30:00 \
         --job-name=tr_<arm> --output=<log> /leonardo_scratch/fast/IscrC_TBSP/anja/_jobs/train_resilient.sh <arm> [out_root]
  ```
  Its paths (conda in `/leonardo/home/userexternal/astanic0/miniconda3`, env, output root) are Anja's; adapt them to yours.
- **Evaluation:** `_jobs/round2_eval.sh <arm>` (1 GPU, ~50 min). It runs the fixed evaluator (`eval_fixed.sh`, dist + ang), geometry, and the HierarCaps/HyperLex/coarse evals. Outputs go to `output_validation/eval_fixed/<arm>/` and `output_validation/round2/`.
- **Queue:**
  - Priority is driven by QOS plus fairshare, and HyCo-V2 fairshare is currently better.
  - Moving a pending job to another account resets its queue age, so submit on the right account from the start.
  - In November only jobs of ≤2 h were seen to get backfilled.
- **Gotchas:**
  - `--resume` restarts the data stream from the beginning, so a split run re-sees its first batches. Run 90k unsplit (24 h limit).
  - The login node kills processes at ~10 CPU-minutes. Use partition `lrd_all_serial` for CPU work.
  - The hierarchical metrics JSON is `{}`. TIE/LCA appear only in the eval log line `[tie score: …]`.
  - A dumped `config.yaml` has `interpolation: BICUBIC` as a string, which breaks scripts that rebuild the dataloader from it; use `configs/fixed/*.py`.
  - Never compare pre-2026-10-22 eval numbers (unprefixed JSON keys) with the fixed evaluator's `dist_*` numbers.

## 7. Open questions / suggested next steps

- Why the 20k advantage of the domain cones + chain disappears at 90k, while plain HyCoCLIP
  keeps improving. Candidate checks:
  - a fresh 90k c12, since only a continued run exists;
  - curvature / ρ_min at long schedules;
  - the negative-term weight late in training.
- HierarCaps cone AUC falls with the chain loss (0.98 → 0.69–0.73), although the angle-only
  AUC stays ~0.96. The radius term looks like the cause (see the score split in the main report).
- Decide what to migrate to HyCo-V2 before TBSP storage expires (Section 5).
