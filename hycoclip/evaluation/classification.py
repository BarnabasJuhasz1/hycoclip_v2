#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

# Modified from github.com/facebookresearch/meru

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from loguru import logger
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy
from tqdm import tqdm

from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.catalog import DatasetCatalog
from hycoclip.evaluation.class_names import CLASS_NAMES
from hycoclip.tokenizer import Tokenizer


class ZeroShotClassificationEvaluator:
    """
    Evaluate trained models for zero-shot image classification, wherein the entire
    model is transferred to the downstream task without additional training. This
    protocol is similar to CLIP: the classifier weights are constructed by encoding
    text prompts of class labels using text encoder.

    Class embeddings and scores come from `hycoclip.evaluation.scoring` (shared with
    scripts/eval_zeroshot_modes.py). Results are keyed `<mode>_<dataset>`, plus
    `<mode>_acc_mean` (mean over the datasets), for every requested mode.

    Reference: CLIP paper (https://arxiv.org/abs/2103.00020)
    """

    def __init__(
        self,
        datasets_and_prompts: dict[str, list[str]],
        data_dir: str | Path,
        image_size: int = 224,
        modes: list[str] | None = None,
        batch_size: int = 64,
    ):
        """
        Args:
            datasets_and_prompts: Dictionary mapping between dataset name and
                a list of prompt templates to fill using its class names. Add
                a single `{}` in prompt to fill with class name. Datasets
                should be among supported datasets in `DatasetCatalog`.
            data_dir: Path to directory containing sub-directories of all datasets
                that are supported by the dataset catalog.
            image_size: Resize and crop images to this size for evaluation. We
                resize the smaller image edge (keeping aspect ratio same) using
                bicubic interpolation, and take a square center crop.
            modes: Scoring rules (see `scoring.MODES`). Default: "dist" for hyperbolic
                models, "ang" (cosine) for Euclidean ones.
            batch_size: Image-encoding batch size.
        """
        self._datasets_and_prompts = datasets_and_prompts
        self._data_dir = Path(data_dir).resolve()
        self._modes = modes
        self._batch_size = batch_size
        self._image_transform = T.Compose(
            [
                T.Resize(image_size, T.InterpolationMode.BICUBIC),
                T.CenterCrop(image_size),
                T.ToTensor(),
            ]
        )

    def _encode_images(self, model, dname: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Test-split image embeddings (CPU float64) and labels of one dataset."""
        loader = DataLoader(
            DatasetCatalog.build(dname, self._data_dir, "test", self._image_transform),
            batch_size=self._batch_size,
        )
        image_feats, labels = _encode_dataset(loader, model, project=True)
        image_feats, labels = image_feats.double().cpu(), labels.cpu()
        if S.embedding_space(model) == "euclidean":
            S.log_unit_norm(image_feats, f"{dname} image embeddings")
        return image_feats, labels

    @torch.inference_mode()
    def __call__(self, model) -> dict[str, float]:
        model = model.eval()
        space = S.embedding_space(model)
        modes = S.resolve_modes(space, self._modes)
        kappa = S.curvature(model)
        logger.info(f"Zero-shot classification: {space} model, kappa={kappa}, modes={modes}")
        tokenizer = Tokenizer()

        acc = {m: {} for m in modes}
        for dname, prompts in self._datasets_and_prompts.items():
            classifier = S.class_embeddings(model, tokenizer, CLASS_NAMES[dname], prompts)
            logger.info(f"Classifier shape: {classifier.size()}")
            image_feats, labels = self._encode_images(model, dname)

            for m in modes:
                preds = S.predict(image_feats, classifier, S.score_fn(m, kappa))
                acc[m][dname] = macro_accuracy(preds, labels, DatasetCatalog.NUM_CLASSES[dname])

            logger.info(
                f"Zero-shot evaluation: {dname}, {len(image_feats)} images, {len(classifier)} classes "
                + " ".join(f"[{m} acc.: {acc[m][dname]:.1f}%]" for m in modes)
            )

        # Collect results per mode in this dict:
        results_dict = {}
        for m in modes:
            results_dict.update({f"{m}_{d}": v for d, v in acc[m].items()})
            results_dict[f"{m}_acc_mean"] = float(np.mean(list(acc[m].values())))
        return results_dict


def macro_accuracy(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """torchmetrics' default (macro / mean per-class) accuracy, in percent."""
    return float(MulticlassAccuracy(num_classes)(preds, labels)) * 100.0


def _encode_dataset(
    data_loader: DataLoader,
    model,
    project: bool,
):
    """
    Extract image features and labels for a given dataset using the given model.

    Args:
        data_loader: PyTorch dataset or dataloader that serves instances/batches
            of `(image, label)` tuples.
        model: Model that implements `encode_image` method to extract features.
        project: Input argument to `model.encode_image`.
    """

    # Collect batches of extracted image features and labels (as-is from loader).
    all_image_feats, all_labels = [], []

    for images, labels in tqdm(data_loader, desc=f"Extracting image feats"):
        with torch.inference_mode():
            image_feats = model.encode_image(images.to(model.device), project)

        # all_image_feats.append(image_feats.cpu())
        all_image_feats.append(image_feats)
        all_labels.append(labels)

    logger.info(f"Extracted {len(all_image_feats)} batches of image features.")
    return torch.cat(all_image_feats, dim=0), torch.cat(all_labels, dim=0)
