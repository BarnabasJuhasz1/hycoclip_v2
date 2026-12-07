# CLAUDE.md: context for coding agents (state 2026-12-07)

Research code: HyCoCLIP v2. Lorentz-hyperbolic image/text/box embeddings with entailment cones,
domain-capped apertures, batch hard negatives and a HyperHi5 hierarchy-chain loss. Runs on the
CINECA Leonardo booster (4×A100-64GB nodes, SLURM). Branch `anja` holds everything; the
human-facing hand-over is `HANDOVER.md`. Read it for results, data locations and deadlines.

## Environment and commands

- Python: `/leonardo_scratch/fast/IscrC_TBSP/anja/envs/hycoclipFT/bin/python`.
  - Also reachable as `~astanic0/envs/hycoclipFT`. torch 2.7.0+cu126, timm 1.0.15, webdataset 0.2.100.
  - Exact list: `requirements-hycoclipFT-frozen.txt`. The system python has no torch.
- Tests: there is no pytest. Run `python tests/<file>.py`; CPU tests are fine on the login node.
- Login node limits: it kills processes after ~10 CPU-minutes, and anything that reads a whole GRIT tar or builds a model on the GPU.
  - CPU work: `sbatch -p lrd_all_serial` (4 h).
  - GPU work: `-p boost_usr_prod --qos=normal` (debug: `--qos=boost_qos_dbg`, 30 min, 2 jobs).
- Job scripts and logs must live on `/leonardo_scratch/...`. The agent scratchpad (`/scratch_local`) is node-local, so jobs pointing there fail.
- Accounts: `IscrC_TBSP` ends **2026-12-26**; `IscrC_HyCo-V2` ends 2027-04-02. Submit on the right account from the start: `scontrol update Account=` resets queue age.
- Train: `python scripts/train.py --config configs/fixed/<arm>.py --num-gpus 4 --output-dir <dir> --checkpoint-period 5000` inside one 4-GPU task.
  - Preferred launcher: `/leonardo_scratch/fast/IscrC_TBSP/anja/_jobs/train_resilient.sh <arm> [out_root]` with `--export=ALL,NCCL_2275=1`.
- Eval: `_jobs/round2_eval.sh <arm>` (fixed evaluator + geometry + `scripts/round2_evals.py`).
  - Outputs: `output_validation/eval_fixed/<arm>/eval_*.json` (keys `dist_*` / `ang_*`) and `output_validation/round2/<task>_<arm>.json`.

## Where things are

| what | path |
|---|---|
| repo | `/leonardo_scratch/fast/IscrC_TBSP/anja/repo/hycoclip_v2` (fast TBSP, readable only by IscrC_TBSP members) |
| job scripts | `/leonardo_scratch/fast/IscrC_TBSP/anja/_jobs/` (not in git) |
| results, reports | `results/RESULTS.md` (committed, portable: all key tables + figures in `results/figs/`, built by `output_validation/results_2026-12-07/build_results.py` from `report_2026-11-26/REPORT.md`); `output_validation/` (gitignored): `report_2026-11-26/REPORT.{md,html}`, `meeting_2026-11-04/REPORT.html` |
| docs | `docs/` (gitignored): `CONVENTIONS.md` (3 radius conventions), `RUNS_SUMMARY.md` (loss formulas, c1–c17), `HIERARCHY_LOSSES_APERTURE.md`, `SPEED_AND_HANG_2026-11-26.md` |
| round-1 runs | `/leonardo_scratch/fast/IscrC_TBSP/anja/output/training/<arm>/` (some entries are symlinks into the HyCo-V2 copy) |
| round-2 + older runs | `/leonardo_scratch/fast/IscrC_HyCo-V2/anja/output/{training,training_moved}/<arm>/` (copy of `$SCRATCH`, verified 2026-12-07) |
| GRIT shards / box-area sidecar | `/leonardo_work/IscrC_TBSP/anja/datasets/train/GRIT/{processed,box_area}` (`datasets/train/GRIT` links here) |
| HyperHi5 | `/leonardo_work/IscrC_HyCo-V2/shared/datasets/HyperHi5/v1/json_pairwise` |
| NCCL 2.27.5 | `/leonardo_scratch/fast/IscrC_TBSP/anja/envs/nccl-2.27.5/lib/libnccl.so.2` |

`$SCRATCH` (`/leonardo_scratch/large/userexternal/astanic0`) purges files not accessed for 40 days; it has already deleted
checkpoints. Never write anything you want to keep there. Since 2026-12-07 all job scripts and the
`output/training` symlinks point to the HyCo-V2 copy (`/leonardo_scratch/fast/IscrC_HyCo-V2/anja`), and new runs go there.

## Code map

- `hycoclip/models2.py`
  - `CLIPBaseline` → `MERU` → `HyCoCLIP` → `HyCoCLIPHierChain`.
  - `encode_image`/`encode_text`: alpha → `enforce_domain` (domain mode) → `exp_map0`.
  - `encode_text` accepts token lists or a pre-padded tensor.
  - `hycoclip/models.py` is legacy (only the old repulsion/reweight/remodulate arms; their checkpoints were purged).
- `hycoclip/losses.py`
  - `hycoclip_loss`, `entailment_loss` (aperture `meru`/`domain`; negatives `none`/`reversed`/`batch` with `hard_k`, `detach_aperture`), `hier_chain_loss`, `enforce_domain`.
  - Constants: `MERU_GLOBAL_THRESH` 0.7, `MERU_LOCAL_THRESH` 1.2.
- `hycoclip/data/webdataset_mapper.py`
  - `ImageTextWebDataset` (grouped tar reader), `GroundedDatasetTarMapper`, `HierChainGroundedMapper` (+ `box_area_folder`), `hier_chain_model_inputs`.
- `hycoclip/config.py`: LazyConfig/LazyFactory. Opt-in train flags:
  - `tokenize_in_workers`
  - `dataloader_mp_context`
  - `ddp_fp16_builtin_hook`
  - `compile` (applied in `scripts/train.py`, not in `build_model`, so evals never compile)
- `configs/fixed/<arm>.py`: one file per run, each a parent arm + ONE change.
  - Calibrated blocks: `configs/arms/_frozen.py` (`APERTURE_DOMAIN_60`, `NEG_BATCH_C12`, …).
  - Throughput switches: `configs/arms/_fast.py` (`FAST` dict).
  - Config modules imported by other configs must not export non-underscore functions (LazyConfig turns them into DictConfigs).
- `hycoclip/evaluation/scoring.py`: the single scoring implementation (`dist`/`ang`/`radial`/`dot`).
- Main method U1 = `c12_hierchain_undetach`; U1_noscore = `c12_hierchain_undetach_noscore`; baseline = `hycoclip_vanila_20k`; CLIP = `clip_20k`.

## Invariants and conventions (keep them)

- New behaviour goes behind a config flag that defaults off. Flags-off must stay bit-identical; `tests/test_new_arms.py` and `tests/test_hier_chain.py` check this.
- The entailment path runs in fp32 (`.float()` in `entailment_loss`); keep it.
- Correct eval scoring for hyperbolic models is `dist` (−d_L); Euclidean CLIP uses `ang`.
  - Numbers from evaluate.py before 2026-10-22 (unprefixed JSON keys) used the CLIP branch on models2 models and must not sit next to `dist` numbers.
- "radius" means three different things (`d_geo`, `rho_sp`, `diagnostics rho`); see `docs/CONVENTIONS.md`.
- `docs/` and `output_validation/` are gitignored on purpose. Do not force-add them.
- Reports for the professor are facts only (no interpretation). They are built from raw files by `output_validation/*/build_report.py` / `build_meeting_report.py`.

## Known pitfalls

- Start-up NCCL hang (~1 in 6 launches, first ~100 iterations).
  - Cause: torch 2.7 + NCCL 2.26.2.
  - Fix: `LD_PRELOAD` NCCL 2.27.5 (0 of 43 hung vs 12 of 71).
  - The flight recorder showed the same collective order on all ranks; one rank's host thread stalls inside a DDP bucket all-reduce.
  - `torch.cuda.nccl.version()` shows the compile-time version; use `ncclGetVersion` via ctypes for the runtime one.
- `--resume` rebuilds the dataloader and replays the data stream from step 1. Run 90k unsplit (24 h).
- LinearWarmupCosineDecayLR asserts warmup (4000) < total_steps. For smoke runs, keep `num_iterations` and stop the run early.
- The hierarchical-metrics JSON is `{}`. TIE/LCA/J/PH/RH are only in the eval log line `[tie score: …]`.
- Dumped `config.yaml` has `interpolation: BICUBIC` (a string), which breaks rebuilding the dataloader from it. Use `configs/fixed/*.py`.
- GRIT TAR crops are 224×224 white-padded squares, so box sizes come from the box-area sidecar (built from GRIT-20M parquet with a lexicographic shard mapping; do not re-derive).
- `unzip`/`cp -a` keep old mtimes. Files extracted onto `$SCRATCH` can be purged on the next nightly run.
- The user runs several sessions in parallel. Before moving or relaunching any run, check `squeue -u $USER`, `sacct`, and the job-id lists in `_jobs/` (`round2_jobids.txt`, `speed/jobids.txt`). Use `mv -T` with an existence check on the target.

## State on 2026-12-07

- Round 1 and 2 are done: 20k arms, 3 seeds for c12/U1/U1_noscore, 90k runs for vanila/CLIP/U1/U1_noscore, U1_noscore sensitivity.
- Headline: domain cones + negatives beat HyCoCLIP at 20k, but HyCoCLIP vanila is better at 90k on most downstream metrics. U1 wins on HyperLex but loses HierarCaps cone AUC.
- Fast path validated at 20k: hycoclip_vanila_20k_fast evals are within seed noise. Job scripts: `_jobs/train_resilient.sh`. Details: `docs/SPEED_AND_HANG_2026-11-26.md`.
- Open: migrate the TBSP storage (repo, env, `_jobs`, GRIT, `output_validation`) to HyCo-V2 before ~2027-06. `anja` is on GitHub (`origin` = github.com/BarnabasJuhasz1/hycoclip_v2, pushed 2026-12-07); check `git log origin/anja..anja` for unpushed commits.
