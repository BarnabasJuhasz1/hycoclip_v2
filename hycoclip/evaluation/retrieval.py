#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

# Modified from github.com/facebookresearch/meru

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from loguru import logger
from tqdm import tqdm

from hycoclip.data.evaluation import CocoCaptions, Flickr30kCaptions
from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.tokenizer import Tokenizer


class ZeroShotRetrievalEvaluator:
    """
    Evaluate trained models for zero-shot image and text retrieval.

    Scores and rankings come from `hycoclip.evaluation.scoring` (shared with
    scripts/eval_retrieval_modes.py). Results are keyed `<mode>_<dataset>_{t2i,i2t}_r<k>`,
    plus `<mode>_recall_mean` (mean of all recalls), for every requested mode.
    """

    def __init__(
        self,
        datasets: list[str],
        data_dir: str | Path,
        ks: list[int] = [5, 10],
        image_size: int = 224,
        modes: list[str] | None = None,
    ):
        """
        Args:
            datasets: List of dataset names to evaluate on, these names should be
                among supported datasets in `DatasetCatalog`.
            data_dir: Path to directory containing sub-directories of all datasets
                that are supported by the dataset catalog.
            ks: Top-k image/text to retrieve for calculating metrics.
            image_size: Resize images to this size for evaluation. All images
                are _squeezed_ in squares using bicubic interpolation.
            modes: Scoring rules (see `scoring.MODES`). Default: "dist" for hyperbolic
                models, "ang" (cosine) for Euclidean ones.
        """
        self._datasets = datasets
        self._data_dir = Path(data_dir).resolve()
        self._ks = ks
        self._image_size = image_size
        self._modes = modes
        super().__init__()

    @torch.inference_mode()
    def __call__(self, model) -> dict[str, float]:
        model = model.eval()
        space = S.embedding_space(model)
        modes = S.resolve_modes(space, self._modes)
        kappa = S.curvature(model)
        logger.info(f"Zero-shot retrieval: {space} model, kappa={kappa}, modes={modes}")

        _resize = (self._image_size, self._image_size)
        image_transform = T.Compose(
            [T.Resize(_resize, T.InterpolationMode.BICUBIC), T.ToTensor()]
        )

        # Encode all images and captions once; every mode scores the same embeddings.
        encoded = {}
        for dname in self._datasets:
            data_loader = DatasetCatalog.build(
                dname, self._data_dir, "test", image_transform
            )
            enc = _encode_dataset(data_loader, model)
            enc["image_feats"] = enc["image_feats"].double()   # CPU float64 from here on
            enc["text_feats"] = enc["text_feats"].double()
            if space == "euclidean":
                S.log_unit_norm(enc["image_feats"], f"{dname} image embeddings")
                S.log_unit_norm(enc["text_feats"], f"{dname} caption embeddings")
            encoded[dname] = enc

        # Collect results per mode in this dict:
        results_dict = {}
        for m in modes:
            score = S.score_fn(m, kappa)
            rec = {}
            for dname in self._datasets:
                rec.update(recalls(encoded[dname], dname, score, self._ks))
            results_dict.update({f"{m}_{k}": v for k, v in rec.items()})
            results_dict[f"{m}_recall_mean"] = float(np.mean(list(rec.values())))

        return results_dict


def recalls(enc: dict, dname: str, score, ks: list[int], chunk: int = S.RET_CHUNK) -> dict[str, float]:
    """Text-to-image then image-to-text recall@k of one encoded dataset under one score."""
    image_ids = torch.tensor(enc["image_ids"])
    text_ids = torch.tensor(enc["text_ids"])
    keep = max(ks)
    t2i = S.rank(text_ids, enc["text_feats"], image_ids, enc["image_feats"], score, keep, chunk)
    i2t = S.rank(image_ids, enc["image_feats"], text_ids, enc["text_feats"], score, keep, chunk)
    res = {}
    for k in ks:
        res[f"{dname}_t2i_r{k}"] = _compute_recall(t2i, enc["text_to_image_gt"], k)
    for k in ks:
        res[f"{dname}_i2t_r{k}"] = _compute_recall(i2t, enc["image_to_text_gt"], k)
    return res


def _compute_recall(
    predictions: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    K: int,
):
    """
    Compute recall @ K for COCO and Flickr30K image/text retrieval.

    Args:
        predictions: Dict with integer keys representing image (or text) IDs, and
            values being a ranked list of retrieved text (or image) IDs.
        ground_truth: Dict with integer keys representing image (or text) IDs
            (same as `predictions`) and values being a list of integer IDs
            of the paired text/images.
        K: Measure recall among Top-K retrievals.

    Returns:
        Single float value giving the average recall@k across all ground-truth.
    """

    num_correct_retrievals = 0.0
    for query_id, paired_ids in ground_truth.items():
        predictions_id = predictions.get(query_id, [])

        if set(predictions_id[:K]) & paired_ids:
            num_correct_retrievals += 1.0

    return 100.0 * num_correct_retrievals / len(ground_truth)


@torch.inference_mode()
def _encode_dataset(
    data_loader: CocoCaptions | Flickr30kCaptions,
    model,
):
    """
    Extract image-text features and their instance IDs using a given dataset
    (COCO or Flickr30k) and a given model (MERU or CLIP).
    """

    encoded_data = {
        "image_ids": [],
        "text_ids": [],
        "image_feats": [],
        "text_feats": [],
        # Dict mapping as {image_id: {matching_text_ids} } and vice-versa.
        "image_to_text_gt": defaultdict(set),
        "text_to_image_gt": defaultdict(set),
    }

    tokenizer = Tokenizer()

    for inst in tqdm(data_loader, desc="Extracting image-text features"):
        # Add entries to ground-truth dict.
        image_id = inst["image_id"]
        encoded_data["image_to_text_gt"][image_id].update(inst["caption_ids"])

        for _id in inst["caption_ids"]:
            encoded_data["text_to_image_gt"][_id].add(image_id)

        image_feats = model.encode_image(
            inst["image"][None, ...].to(model.device), project=True
        )

        caption_tokens = tokenizer(inst["captions"])
        caption_feats = model.encode_text(caption_tokens, project=True)

        # Add current entries to extracted features and IDs.
        encoded_data["image_ids"].append(inst["image_id"])
        encoded_data["image_feats"].append(image_feats.cpu())
        encoded_data["text_ids"].extend(inst["caption_ids"])
        encoded_data["text_feats"].append(caption_feats.cpu())

    # shape: (dataset_size, model.embed_dim), (dataset_size, model.embed_dim)
    encoded_data["image_feats"] = torch.cat(encoded_data["image_feats"], dim=0)
    encoded_data["text_feats"] = torch.cat(encoded_data["text_feats"], dim=0)

    return encoded_data
