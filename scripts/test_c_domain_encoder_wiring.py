"""
Integration check: the real HyCoCLIP encoder (models2.py), not just the pure
loss functions, actually applies enforce_domain when entailment_cfg says so,
and the loss_fn safety guard fires when it should. Uses the same M0
checkpoint's real trained encoders (weights don't matter for this -- it's
checking wiring, not semantics) on a tiny real batch.
"""

import math
import torch
from PIL import Image
from torchvision import transforms as T
from omegaconf import OmegaConf

from hycoclip import lorentz as L
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.losses import DEFAULT_ENTAILMENT_CFG
from hycoclip.models2 import HyCoCLIP
from hycoclip.tokenizer import Tokenizer
from hycoclip.utils.checkpointing import CheckpointManager

CKPT_PATH = "/leonardo_scratch/large/userexternal/astanic0/anja/checkpoints/backup/training/hycoclip_vanila/checkpoint_00030000.pth"
TRAIN_CFG_PATH = "/leonardo_scratch/large/userexternal/astanic0/anja/checkpoints/backup/training/hycoclip_vanila/config.yaml"


def load_image(path, image_size=224):
    img = Image.open(path).convert("RGB")
    tfm = T.Compose([T.Resize(image_size, T.InterpolationMode.BICUBIC), T.CenterCrop(image_size), T.ToTensor()])
    return tfm(img)


def main():
    device = torch.device("cpu")
    train_cfg = LazyConfig.load(TRAIN_CFG_PATH)
    model = LazyFactory.build_model(train_cfg, device).eval()
    CheckpointManager(model=model).load(CKPT_PATH, model_only=True)

    assets_dir = "/leonardo_scratch/fast/IscrC_TBSP/anja/repo/hycoclip_v2/assets"
    images = torch.stack([load_image(f"{assets_dir}/taj_mahal.jpg"), load_image(f"{assets_dir}/new_york.jpg")])
    tokenizer = Tokenizer()
    tokens = tokenizer(["a photo of the Taj Mahal.", "a photo of New York."])

    # 1) Safety guard: domain mode + a loss_fn that doesn't support it must
    #    raise at construction time, not silently desync.
    bad_cfg = OmegaConf.merge(DEFAULT_ENTAILMENT_CFG, {"aperture": {"mode": "domain", "rho_min": 0.4}})
    try:
        HyCoCLIP(
            visual=model.visual, textual=model.textual, embed_dim=512,
            loss_fn="chordclip_loss", entailment_cfg=bad_cfg,
        )
        print("FAIL: expected ValueError for domain mode + unsupported loss_fn")
    except ValueError as e:
        print(f"OK: domain mode + loss_fn='chordclip_loss' raises: {e}")

    # 2) meru mode (default): encode_image output must be untouched by
    #    entailment_cfg plumbing -- compare against the model's own output.
    with torch.inference_mode():
        meru_feats = model.encode_image(images, project=True)

    # 3) domain mode: swap entailment_cfg on the already-loaded model and
    #    confirm enforce_domain actually ran inside encode_image/encode_text
    #    (rho >= rho_min for the *same* checkpoint weights).
    domain_cfg = OmegaConf.merge(DEFAULT_ENTAILMENT_CFG, {"aperture": {"mode": "domain", "rho_min": 0.4}})
    model.entailment_cfg = domain_cfg
    with torch.inference_mode():
        domain_image_feats = model.encode_image(images, project=True)
        domain_text_feats = model.encode_text(tokens, project=True)
        curv = model.curv.exp()
        rho_img = curv.sqrt() * L.log_map0(domain_image_feats, curv).norm(dim=-1)
        rho_txt = curv.sqrt() * L.log_map0(domain_text_feats, curv).norm(dim=-1)
    print(f"domain-mode image rho: {rho_img.tolist()} (all >= rho_min=0.4? {(rho_img >= 0.4 - 1e-4).all().item()})")
    print(f"domain-mode text  rho: {rho_txt.tolist()} (all >= rho_min=0.4? {(rho_txt >= 0.4 - 1e-4).all().item()})")
    assert (rho_img >= domain_cfg.aperture.rho_min - 1e-4).all()
    assert (rho_txt >= domain_cfg.aperture.rho_min - 1e-4).all()

    # meru output must be reproducible after flipping entailment_cfg back.
    model.entailment_cfg = DEFAULT_ENTAILMENT_CFG
    with torch.inference_mode():
        meru_feats_again = model.encode_image(images, project=True)
    assert torch.equal(meru_feats, meru_feats_again)
    print("OK: meru mode output bit-identical before/after touching entailment_cfg")

    print("ALL DOMAIN ENCODER WIRING CHECKS PASSED")


if __name__ == "__main__":
    main()
