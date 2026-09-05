#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

"""
Run entailment-cone diagnostics (hycoclip.diagnostics) on a trained
checkpoint over a small held-out batch, write a JSON summary, and plot
rho / aperture histograms (one figure per entity type, consistent x-range
across entity types for side-by-side comparison).

NOTE on "held-out": HyCoCLIP's data pipeline (hycoclip.data.webdataset_mapper)
has no official train/val split -- the whole of GRIT is streamed for
training. As a pragmatic stand-in, this script defaults to the
highest-indexed TAR shard, which is unlikely to have been sampled much by
early-training diagnostics snapshots. Pass --tarfiles to use something else.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from loguru import logger
from omegaconf import OmegaConf

from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.data.webdataset_mapper import GroundedDatasetTarMapper, ImageTextWebDataset
from hycoclip.diagnostics import DEFAULT_ENTAILMENT_CFG, ENTITY_TYPES, run_diagnostics
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--checkpoint-path", required=True, help="Path to a trained HyCoCLIP checkpoint (.pth).")
_AA("--train-config", default=None,
    help="Path to the training config.yaml for this checkpoint. Defaults to "
         "'config.yaml' next to --checkpoint-path.")
_AA("--tarfiles", default=None,
    help="Glob pattern for held-out TAR shard(s). Defaults to the "
         "highest-indexed shard under the training dataset's tarfiles dir.")
_AA("--n-batches", type=int, default=4, help="Number of held-out batches to run.")
_AA("--batch-size", type=int, default=16, help="Batch size (kept small: this runs on CPU).")
_AA("--num-workers", type=int, default=2)
_AA("--seed", type=int, default=0)
_AA("--output-dir", default=None,
    help="Where to write diagnostics.json and the histogram PNGs. Defaults "
         "to a 'diagnostics' folder next to --checkpoint-path.")


def _default_tarfiles(train_cfg) -> str:
    example_glob = train_cfg.dataset.tarfiles[0]
    tar_dir = os.path.dirname(example_glob)
    shards = sorted(glob.glob(os.path.join(tar_dir, "*.tar")))
    if not shards:
        raise FileNotFoundError(f"No TAR shards found under {tar_dir!r}.")
    logger.warning(
        f"No --tarfiles given and HyCoCLIP has no official held-out split; "
        f"defaulting to the highest-indexed shard: {shards[-1]}"
    )
    return shards[-1]


def build_held_out_batches(train_cfg, tarfiles: str, n_batches: int, batch_size: int,
                            num_workers: int, seed: int) -> list[dict]:
    # Eval-style preprocessing (deterministic resize + center-crop), NOT the
    # training-time random-resized-crop augmentation -- appropriate for a
    # diagnostics snapshot.
    dataset = ImageTextWebDataset(
        tarfiles=tarfiles,
        mapper=GroundedDatasetTarMapper(),  # default image_transform: Resize+CenterCrop+ToTensor
        buffer_size=64,
        initial_buffer_size=16,
        seed=seed,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        collate_fn=LazyFactory.safe_collate,
    )
    loader_iter = iter(loader)
    batches = [next(loader_iter) for _ in range(n_batches)]
    return batches


def plot_histograms(raw: dict, output_dir: str) -> None:
    """One figure per entity type for rho, and one per entity type for
    aperture (radians); x-range is shared across entity types within each
    metric so the figures are comparable side by side."""
    os.makedirs(output_dir, exist_ok=True)

    rho_all = torch.cat([raw[name]["rho"] for name in ENTITY_TYPES])
    ap_all = torch.cat([raw[name]["aperture_rad"] for name in ENTITY_TYPES])
    rho_xlim = (0.0, rho_all.max().item() * 1.05)
    ap_xlim = (0.0, ap_all.max().item() * 1.05)

    for name in ENTITY_TYPES:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(raw[name]["rho"].numpy(), bins=30, range=rho_xlim, color="#4C72B0")
        ax.set_xlim(rho_xlim)
        ax.set_xlabel(r"$\rho = \sqrt{curv} \cdot \Vert x_{\mathrm{space}} \Vert$ (dimensionless)")
        ax.set_ylabel("count")
        ax.set_title(f"rho distribution — {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{name}_rho_hist.png"), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(raw[name]["aperture_rad"].numpy(), bins=30, range=ap_xlim, color="#DD8452")
        ax.set_xlim(ap_xlim)
        ax.set_xlabel("half-aperture angle (radians)")
        ax.set_ylabel("count")
        ax.set_title(f"aperture distribution — {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{name}_aperture_hist.png"), dpi=150)
        plt.close(fig)

    logger.info(f"Wrote histograms for {len(ENTITY_TYPES)} entity types to {output_dir}")


def main(_A: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.dirname(_A.checkpoint_path)
    train_config_path = _A.train_config or os.path.join(ckpt_dir, "config.yaml")
    output_dir = _A.output_dir or os.path.join(ckpt_dir, "diagnostics")

    logger.info(f"Loading train config from {train_config_path}")
    train_cfg = LazyConfig.load(train_config_path)

    logger.info(f"Building model and loading checkpoint from {_A.checkpoint_path}")
    model = LazyFactory.build_model(train_cfg, device).eval()
    CheckpointManager(model=model).load(_A.checkpoint_path, model_only=True)

    tarfiles = _A.tarfiles or _default_tarfiles(train_cfg)
    logger.info(f"Loading {_A.n_batches} held-out batches (batch_size={_A.batch_size}) from {tarfiles}")
    batches = build_held_out_batches(
        train_cfg, tarfiles, _A.n_batches, _A.batch_size, _A.num_workers, _A.seed
    )

    entail_weight = float(train_cfg.model.entail_weight)
    summary, raw = run_diagnostics(
        model, batches, Tokenizer(), device, entail_weight,
        cfg=DEFAULT_ENTAILMENT_CFG, seed=_A.seed,
    )
    summary["meta"] = {
        "checkpoint_path": _A.checkpoint_path,
        "train_config_path": train_config_path,
        "tarfiles": tarfiles,
        "n_batches": _A.n_batches,
        "batch_size": _A.batch_size,
        "seed": _A.seed,
        "entail_weight": entail_weight,
        "entailment_cfg": OmegaConf.to_container(DEFAULT_ENTAILMENT_CFG, resolve=True),
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "diagnostics.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Wrote JSON summary to {json_path}")

    plot_histograms(raw, output_dir)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
