from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from torch import Tensor
from omegaconf import OmegaConf
from loguru import logger
from tqdm import tqdm
from torch.cuda import amp
import seaborn as sns
import matplotlib.pyplot as plt

from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.utils.checkpointing import CheckpointManager
from hycoclip.tokenizer import Tokenizer


parser = argparse.ArgumentParser(description=__doc__)
_AA = parser.add_argument
_AA("--checkpoint-path", help="Path to checkpoint of a trained HyCoCLIP/MERU/CLIP model.")
_AA("--train-config", help="Path to train config (.yaml/py) for given checkpoint.")
_AA("--dist-save-path", help="Path to save spatial norm distribution figure.")


def get_space_norm(x: Tensor):
    return torch.sqrt(torch.sum(x**2, dim=-1, keepdim=True))


def main(_A: argparse.Namespace):
    device = (
        torch.cuda.current_device()
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    # Create evaluation and training config objects.
    _C_TRAIN = LazyConfig.load(_A.train_config)
    logger.info(OmegaConf.to_yaml(_C_TRAIN))

    logger.info("Command line args:")
    for arg in vars(_A):
        logger.info(f"{arg:<20}: {getattr(_A, arg)}")

    dataloader = LazyFactory.build_dataloader(_C_TRAIN)
    tokenizer = Tokenizer()

    logger.info(f"Generating norm distribution for checkpoint in {_A.checkpoint_path}...")

    model = LazyFactory.build_model(_C_TRAIN, device).eval()
    CheckpointManager(model=model).load(_A.checkpoint_path)
    model = model.eval()

    image_norms, box_image_norms = [], []
    text_norms, box_text_norms = [], []
    batches = 0

    hier_norms_0, hier_norms_1, hier_norms_2, hier_norms_3, hier_norms_4 = [], [], [], [], []
    # Old mappers serve `text_hierarchy` (levels H0..H3); `HierChainGroundedMapper`
    # serves `hier_texts` (levels H1..H4) with "" for unannotated boxes.
    hier_level_offset = 0

    for batch in tqdm(dataloader, desc=f"Generating representation norms"):

        with torch.inference_mode():
            tokens = tokenizer(batch["text"])
            box_tokens = tokenizer(batch["box_text"])

            if "hier_texts" in batch:
                hier_level_offset = 1
                hierarchies = [batch["hier_texts"][r] for r in torch.nonzero(batch["hier_mask"]).flatten().tolist()]
            else:
                hierarchies = batch["text_hierarchy"]
            hierarchy_tokens = [tokenizer(hier) for hier in hierarchies]

            image_feats = model.encode_image(batch["image"].to(model.device), project=True)
            box_image_feats = model.encode_image(batch["box_image"].to(model.device), project=True)
            text_feats = model.encode_text(tokens, project=True)
            box_text_feats = model.encode_text(box_tokens, project=True)

            image_norms.append(get_space_norm(image_feats).to("cpu").detach().numpy())
            box_image_norms.append(get_space_norm(box_image_feats).to("cpu").detach().numpy())
            text_norms.append(get_space_norm(text_feats).to("cpu").detach().numpy())
            box_text_norms.append(get_space_norm(box_text_feats).to("cpu").detach().numpy())

            if hierarchy_tokens:
                hierarchy_feats_0 = model.encode_text([hier[0] for hier in hierarchy_tokens], project=True)
                hierarchy_feats_1 = model.encode_text([hier[1] for hier in hierarchy_tokens], project=True)
                hierarchy_feats_2 = model.encode_text([hier[2] for hier in hierarchy_tokens], project=True)
                hierarchy_feats_3 = model.encode_text([hier[3] for hier in hierarchy_tokens], project=True)
                # hierarchy_feats_4 = model.encode_text([hier[4] for hier in hierarchy_tokens], project=True)

                hier_norms_0.append(get_space_norm(hierarchy_feats_0).to("cpu").detach().numpy())
                hier_norms_1.append(get_space_norm(hierarchy_feats_1).to("cpu").detach().numpy())
                hier_norms_2.append(get_space_norm(hierarchy_feats_2).to("cpu").detach().numpy())
                hier_norms_3.append(get_space_norm(hierarchy_feats_3).to("cpu").detach().numpy())
                # hier_norms_4.append(get_space_norm(hierarchy_feats_4).to("cpu").detach().numpy())

            batches += 1

            if batches > 167:      # Limit to 167 batches.
                break

    # image_norms, text_norms, etc has shape BATCH x DIM
    image_norms = np.concatenate(image_norms, axis=0)
    # print(f"IMG SHAPE AFTER CONCAT: {image_norms.shape}")
    box_image_norms = np.concatenate(box_image_norms, axis=0)
    text_norms = np.concatenate(text_norms, axis=0)
    # print(f"TXT SHAPE AFTER CONCAT: {text_norms.shape}")
    box_text_norms = np.concatenate(box_text_norms, axis=0)

    hier_norms_0 = np.concatenate(hier_norms_0, axis=0)
    # print(f"HIER SHAPE AFTER CONCAT: {hier_norms_0.shape}")
    hier_norms_1 = np.concatenate(hier_norms_1, axis=0)
    hier_norms_2 = np.concatenate(hier_norms_2, axis=0)
    hier_norms_3 = np.concatenate(hier_norms_3, axis=0)
    # hier_norms_4 = np.concatenate(hier_norms_4, axis=0)

    logger.info(f"Shape of norms: {image_norms.shape}, {box_image_norms.shape}, {text_norms.shape}, {box_text_norms.shape}")
    logger.info(f"Image norm, Mean: {image_norms.mean():.4f}, Min: {image_norms.min():.4f}, Max: {image_norms.max():.4f}")
    logger.info(f"Box image norm, Mean: {box_image_norms.mean():.4f}, Min: {box_image_norms.min():.4f}, Max: {box_image_norms.max():.4f}")
    logger.info(f"Text norm, Mean: {text_norms.mean():.4f}, Min: {text_norms.min():.4f}, Max: {text_norms.max():.4f}")
    logger.info(f"Box text norm, Mean: {box_text_norms.mean():.4f}, Min: {box_text_norms.min():.4f}, Max: {box_text_norms.max():.4f}")

    all_image_norms = np.concatenate([image_norms, box_image_norms], axis=0)
    all_text_norms = np.concatenate([text_norms, box_text_norms], axis=0)
    logger.info(f"Modality Gap Without Hierarchies ( |Image - Text| ) Norm, Mean: {np.abs((all_image_norms - all_text_norms).mean()):.4f}")


    hier_labels = [f"H{l + hier_level_offset}" for l in range(4)]
    hier_labels[3] += " (general)"
    logger.info(f"Hierarchy samples: {hier_norms_0.shape[0]}")
    logger.info(f"Hierarchy level {hier_labels[0]} norm, Mean: {hier_norms_0.mean():.4f}, Min: {hier_norms_0.min():.4f}, Max: {hier_norms_0.max():.4f}")
    logger.info(f"Hierarchy level {hier_labels[1]} norm, Mean: {hier_norms_1.mean():.4f}, Min: {hier_norms_1.min():.4f}, Max: {hier_norms_1.max():.4f}")
    logger.info(f"Hierarchy level {hier_labels[2]} norm, Mean: {hier_norms_2.mean():.4f}, Min: {hier_norms_2.min():.4f}, Max: {hier_norms_2.max():.4f}")
    logger.info(f"Hierarchy level {hier_labels[3]} norm, Mean: {hier_norms_3.mean():.4f}, Min: {hier_norms_3.min():.4f}, Max: {hier_norms_3.max():.4f}")
    # logger.info(f"Hierarchy level 4 (general) norm, Mean: {hier_norms_4.mean():.4f}, Min: {hier_norms_4.min():.4f}, Max: {hier_norms_4.max():.4f}")

    all_text_norms_with_hier = np.concatenate([text_norms, box_text_norms, hier_norms_0, hier_norms_1, hier_norms_2, hier_norms_3], axis=0)
    average_text = all_text_norms_with_hier.mean()
    average_image = all_image_norms.mean()
    logger.info(f"Modality Gap Including Hierarchies ( |Image - Text| ) Norm, Mean: {(average_image - average_text):.4f}")

    # check chamfer distance


    series = [
        (image_norms, 'Images'),
        (box_image_norms, 'Image boxes'),
        (text_norms, 'Texts'),
        (box_text_norms, 'Text boxes'),
        (hier_norms_0, hier_labels[0]),
        (hier_norms_1, hier_labels[1]),
        (hier_norms_2, hier_labels[2]),
        (hier_norms_3, hier_labels[3]),
        # (hier_norms_4, 'H4 (general)'),
    ]

    # Zoom to where the values are: 0.5th-99.5th percentile of all norms, plus a small margin.
    all_norms = np.concatenate([all_image_norms, all_text_norms_with_hier], axis=0)
    lo, hi = np.percentile(all_norms, [0.5, 99.5])
    margin = 0.05 * (hi - lo)

    # Figure 1: histograms with KDE overlay.
    plt.figure(figsize=(10,4))
    for norms, label in series:
        sns.histplot(data=norms.squeeze(), bins='auto', stat="percent", kde=True, element="step", alpha=0.5, label=label)
    plt.xlim(lo - margin, hi + margin)
    plt.xlabel((r'$\Vert \mathbf{\tilde{p}} \Vert$'))
    plt.ylabel('% of samples')
    plt.legend()
    plt.savefig(_A.dist_save_path, bbox_inches="tight", dpi=300)

    # Figure 2: the smoothed KDE lines only, same series order (same colors) and zoom.
    plt.figure(figsize=(10,4))
    for norms, label in series:
        sns.kdeplot(data=norms.squeeze(), cut=0, linewidth=2, label=label)
    plt.xlim(lo - margin, hi + margin)
    plt.xlabel((r'$\Vert \mathbf{\tilde{p}} \Vert$'))
    plt.ylabel('Density')
    plt.legend()
    root, ext = os.path.splitext(_A.dist_save_path)
    plt.savefig(f"{root}_kde{ext}", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    _A = parser.parse_args()
    main(_A)
