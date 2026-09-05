"""
Test (b): loading the M0 checkpoint (checkpoint_00030000.pth, hycoclip_vanila
run) and running a small real batch through the REAL trained encoders/curv/
alpha must produce identical hycoclip_loss outputs before vs after the
losses.py refactor.

No GPU is available on this node, so this deliberately does NOT run the full
15-dataset eval_zero_shot_classification protocol (that needs tensorflow-
datasets-backed downloads and would be slow on CPU). Instead it exercises the
exact same real forward path (real trained visual/textual encoders, real
curv, real visual_alpha/textual_alpha, real exp_map0) on a tiny batch of the
repo's own real demo images, then feeds the resulting real feature tensors
into both the pre-refactor loss formula (reproduced verbatim, same as in
test_a) and the current (refactored) hycoclip_loss from the repo.
"""

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T

from hycoclip import lorentz as L
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.utils.checkpointing import CheckpointManager
from hycoclip.tokenizer import Tokenizer
from hycoclip.losses import hycoclip_loss, get_targets

CKPT_PATH = "/leonardo_scratch/large/userexternal/astanic0/anja/checkpoints/backup/training/hycoclip_vanila/checkpoint_00030000.pth"
TRAIN_CFG_PATH = "/leonardo_scratch/large/userexternal/astanic0/anja/checkpoints/backup/training/hycoclip_vanila/config.yaml"


def reference_hycoclip_loss(image_feats, text_feats, box_image_feats, box_text_feats,
                             all_image_feats, all_text_feats, _curv, _rank, _scale,
                             entail_weight=1.0):
    """Verbatim pre-refactor implementation (identical to test_a's copy)."""
    image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
    text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
    box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
    box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

    targets = get_targets(image_logits.size(0), image_logits.device, _rank)

    contrastive_loss = 0.25 * (
        nn.functional.cross_entropy(_scale * image_logits, targets)
        + nn.functional.cross_entropy(_scale * text_logits, targets)
        + nn.functional.cross_entropy(_scale * box_image_logits, targets)
        + nn.functional.cross_entropy(_scale * box_text_logits, targets)
    )

    _angle = L.oxy_angle(text_feats, image_feats, _curv)
    _aperture = L.half_aperture(text_feats, _curv)

    _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
    _box_aperture = L.half_aperture(box_text_feats, _curv)

    _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
    _box_image_aperture = L.half_aperture(box_image_feats, _curv)

    _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
    _box_text_aperture = L.half_aperture(box_text_feats, _curv)

    _global_aperture_thresh = 0.7
    _local_aperture_thresh = 1.2

    text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
    box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
    cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
    cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()

    entailment_loss = 0.5 * (
        text_image_entailment_loss
        + box_text_image_entailment_loss
        + cross_image_entailment_loss
        + cross_text_entailment_loss
    )

    loss = contrastive_loss
    loss = loss + entail_weight * entailment_loss

    return {
        "loss": loss,
        "logging": {
            "contrastive_loss": contrastive_loss,
            "text_image_entailment_loss": text_image_entailment_loss,
            "box_text_image_entailment_loss": box_text_image_entailment_loss,
            "cross_image_entailment_loss": cross_image_entailment_loss,
            "cross_text_entailment_loss": cross_text_entailment_loss,
            "entailment_loss": entailment_loss,
            "logit_scale": _scale,
            "curv": _curv,
        },
    }


def load_image(path, image_size=224):
    img = Image.open(path).convert("RGB")
    tfm = T.Compose([
        T.Resize(image_size, T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
    ])
    return tfm(img)


def load_box_image(path, image_size=224):
    """Deterministic 'box' crop: a different, smaller center region resized back up."""
    img = Image.open(path).convert("RGB")
    tfm = T.Compose([
        T.Resize(image_size, T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.CenterCrop(image_size // 2),
        T.Resize(image_size, T.InterpolationMode.BICUBIC),
        T.ToTensor(),
    ])
    return tfm(img)


def main():
    device = torch.device("cpu")

    print(f"Loading train config from {TRAIN_CFG_PATH}")
    _C_TRAIN = LazyConfig.load(TRAIN_CFG_PATH)
    model = LazyFactory.build_model(_C_TRAIN, device).eval()

    print(f"Loading checkpoint weights from {CKPT_PATH}")
    CheckpointManager(model=model).load(CKPT_PATH, model_only=True)

    assets_dir = "/leonardo_scratch/fast/IscrC_TBSP/anja/repo/hycoclip_v2/assets"
    image_paths = [
        f"{assets_dir}/taj_mahal.jpg",
        f"{assets_dir}/new_york.jpg",
        f"{assets_dir}/HyCoCLIP_diagram.jpg",
    ]
    captions = [
        "a photo of the Taj Mahal in India.",
        "a photo of New York City skyline.",
        "a diagram of the HyCoCLIP model architecture.",
    ]
    box_captions = [
        "the Taj Mahal.",
        "New York.",
        "HyCoCLIP.",
    ]

    images = torch.stack([load_image(p) for p in image_paths]).to(device)
    box_images = torch.stack([load_box_image(p) for p in image_paths]).to(device)

    tokenizer = Tokenizer()
    tokens = tokenizer(captions)
    box_tokens = tokenizer(box_captions)

    with torch.inference_mode():
        image_feats = model.encode_image(images, project=True)
        text_feats = model.encode_text(tokens, project=True)
        box_image_feats = model.encode_image(box_images, project=True)
        box_text_feats = model.encode_text(box_tokens, project=True)

        _curv = model.curv.exp()
        _scale = model.logit_scale.exp()

        # world_size == 1 on this node: gather_across_processes is a no-op cat.
        all_image_feats = image_feats
        all_text_feats = text_feats

        entail_weight = float(_C_TRAIN.model.entail_weight)  # 0.2 for this checkpoint
        print(f"curv={_curv.item():.6f} scale={_scale.item():.6f} entail_weight={entail_weight}")

        common = dict(
            image_feats=image_feats, text_feats=text_feats,
            box_image_feats=box_image_feats, box_text_feats=box_text_feats,
            all_image_feats=all_image_feats, all_text_feats=all_text_feats,
            _curv=_curv, _rank=0, _scale=_scale,
        )

        ref = reference_hycoclip_loss(**common, entail_weight=entail_weight)
        new = hycoclip_loss(**common, entail_weight=entail_weight)  # entailment_cfg=None -> defaults

    print(f"\n{'key':32s} {'reference':>18s} {'refactored':>18s} {'abs diff':>12s}")
    all_ok = True
    for key in ["loss"]:
        r, n = ref[key].item(), new[key].item()
        diff = abs(r - n)
        all_ok &= diff < 1e-5
        print(f"{key:32s} {r:18.10f} {n:18.10f} {diff:12.2e}")

    for key in ref["logging"]:
        r, n = ref["logging"][key], new["logging"][key]
        if not torch.is_tensor(r):
            continue
        r, n = r.item(), n.item()
        diff = abs(r - n)
        all_ok &= diff < 1e-5
        print(f"{key:32s} {r:18.10f} {n:18.10f} {diff:12.2e}")

    print()
    print("RESULT:", "PASS (all diffs < 1e-5, real M0 checkpoint weights)" if all_ok else "FAIL")
    assert all_ok


if __name__ == "__main__":
    main()
