"""Score-weighted hierarchy chain: HierChainGroundedMapper, hier_chain_loss, HyCoCLIPHierChain.

CPU, small dims. Tests 9a/9b read the real GRIT + HyperHi5 shards and are skipped
when those are absent (run from the repo root).

    python tests/test_hier_chain.py      # or: pytest tests/test_hier_chain.py
"""
import math
import os

import torch
from omegaconf import OmegaConf
from torch import nn
from torchvision import transforms as T

from hycoclip import diagnostics, losses
from hycoclip import lorentz as L
from hycoclip.data.webdataset_mapper import (
    GroundedDatasetTarMapper, HierChainGroundedMapper, ImageTextWebDataset,
    hier_chain_fields, hier_chain_model_inputs, hier_norm,
)
from hycoclip.encoders.text_encoders import TransformerTextEncoder
from hycoclip.models2 import HyCoCLIP, HyCoCLIPHierChain
from hycoclip.tokenizer import Tokenizer

APERTURE = OmegaConf.create(dict(mode="domain", rho_min=0.4, theta_max_final=1.0472, theta_max_warmup_frac=0.15))
NEG_NONE = dict(mode="none")
NEG_BATCH = dict(mode="batch", gamma=dict(text_image=0.6, box_text_image=0.4, cross_text=0.6, cross_image=None),
                 lambda_neg=0.9, lambda_neg_warmup_frac=0.1, batch_mask_sim_threshold=None,
                 batch_subsample_m=None, hard_k=4, detach_aperture=True)
HIER = dict(lambda_chain=0.4, lambda_rad=1.0, delta=0.05, s0=0.5, eta_hi=1.0, eta_lo=0.6,
            use_scores=True, eta_mode="score", use_proposed=True, top_floor_delta=0.0, d2_weight=0.0)
HIER_CFG = OmegaConf.create(HIER)
THETA_FINAL = 1.0472
GRIT = "datasets/train/GRIT/tar_fitted"
HH5 = "datasets/train/HyperHi5/v1/json_pairwise"
TOK = Tokenizer()


# ----------------------------------------------------------------------------- helpers

class _TinyVisual(nn.Module):
    width = 16

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3 * 8 * 8, self.width)

    def forward(self, x):
        return self.net(x.flatten(1))


def _model_kwargs(neg, curv):
    return dict(
        visual=_TinyVisual(),
        textual=TransformerTextEncoder(arch="L1_W32_A2", vocab_size=49408, context_length=77),
        embed_dim=16, curv_init=curv, learn_curv=False, entail_weight=0.2,
        use_boxes=True, use_hierarchies=False, loss_fn="hycoclip_loss",
        entailment_cfg=OmegaConf.create(dict(aperture=OmegaConf.to_container(APERTURE), negatives=neg)),
    )


def _models(neg=NEG_NONE, curv=0.5, hier=HIER):
    torch.manual_seed(0)
    parent = HyCoCLIP(**_model_kwargs(neg, curv))
    torch.manual_seed(0)
    child = HyCoCLIPHierChain(**_model_kwargs(neg, curv), hier=hier)
    child.load_state_dict(parent.state_dict())
    return parent, child


def _batch(n=6, seed=0, annotated=(0, 2, 3)):
    g = torch.Generator().manual_seed(seed)
    chains = [["healthcare professional", "medical staff", "person", "individual"],
              ["umbrella", "item", "tool", "object"],
              ["nurse", "staff", "person", "being"],
              ["dog", "canine", "mammal", "animal"]]
    box_text = ["A nurse", "an umbrella", "the nurse", "a small dog", "a red car", "a tall tree"][:n]
    texts = [f"photo number {i} of {box_text[i]}" for i in range(n)]
    hier_mask = torch.tensor([i in annotated for i in range(n)])
    hier_texts, scores, pair = [], torch.zeros(n, 4), torch.zeros(n, 4, dtype=torch.bool)
    for i in range(n):
        if hier_mask[i]:
            t, s, v, _ = hier_chain_fields(
                {"original": {"hierarchy": [box_text[i]] + chains[i % 4],
                              "pairwise_scores": {str(l): {"final_score": 0.55 + 0.1 * l + 0.01 * i} for l in range(4)}}},
                box_text[i], use_proposed=True)
            hier_texts.append(t)
            scores[i], pair[i] = torch.tensor(s), torch.tensor(v)
        else:
            hier_texts.append([""] * 4)
    return {
        "image": torch.rand(n, 3, 8, 8, generator=g), "box_image": torch.rand(n, 3, 8, 8, generator=g),
        "text": texts, "box_text": box_text,
        "hier_mask": hier_mask, "hier_texts": hier_texts, "hier_scores": scores, "hier_pair_mask": pair,
    }


def _forward(model, batch, step=100, total=1000, hier=True):
    args = (batch["image"], batch["box_image"], TOK(batch["text"]), TOK(batch["box_text"]))
    if not hier:
        return model(*args, step=step, total_steps=total)
    return model(*args, step=step, total_steps=total, **hier_chain_model_inputs(batch, TOK))


def _point(u, curv, direction):
    """Lorentz point whose radius sqrt(c)*d_geo(O, x) is exactly u, on `direction`."""
    v = direction / direction.norm() * (u / curv.sqrt())
    return L.exp_map0(v.unsqueeze(0), curv)[0]


# ----------------------------------------------------------------------------- tests

def test_1_base_unchanged():
    for neg in (NEG_NONE, NEG_BATCH):
        for curv in (0.5, 2.0):
            parent, child = _models(neg, curv)
            batch = _batch()
            base = _forward(parent, batch, hier=False)["loss"]
            # (a) no annotated row
            none = dict(batch, hier_mask=torch.zeros(6, dtype=torch.bool))
            assert torch.equal(_forward(child, none)["loss"], base), "hier_mask all False changed the loss"
            # (b) hierarchy present, every lambda = 0
            _, child0 = _models(neg, curv, hier=dict(HIER, lambda_chain=0.0, lambda_rad=0.0, d2_weight=0.0))
            out = _forward(child0, batch)
            assert torch.equal(out["loss"], base), "all-zero lambdas changed the loss"
            assert set(out) == {"loss", "logging"} and set(out["logging"]) == set(_forward(parent, batch, hier=False)["logging"])
            # and with the real lambdas the hierarchy term does change it
            assert not torch.equal(_forward(child, batch)["loss"], base)


def test_2_no_leakage():
    _, child = _models(NEG_BATCH)

    def loss_and_grads(batch):
        child.zero_grad()
        loss = _forward(child, batch)["loss"]
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in child.named_parameters() if p.grad is not None}

    batch = _batch()
    loss_a, grads_a = loss_and_grads(batch)
    tampered = dict(batch)
    tampered["hier_texts"] = [t if batch["hier_mask"][i] else ["zebra", "horse", "dog", "cat"]
                              for i, t in enumerate(batch["hier_texts"])]
    tampered["hier_scores"] = torch.where(batch["hier_mask"][:, None], batch["hier_scores"], torch.full((6, 4), 0.97))
    tampered["hier_pair_mask"] = batch["hier_pair_mask"] | ~batch["hier_mask"][:, None]
    loss_b, grads_b = loss_and_grads(tampered)
    assert torch.equal(loss_a, loss_b)
    assert grads_a.keys() == grads_b.keys() and all(torch.equal(grads_a[k], grads_b[k]) for k in grads_a)


def test_3_equal_string_mask():
    assert hier_norm("A nurse") == hier_norm("nurse") == "nurse"
    assert hier_norm("The  Dog's  bowl!") == "dogs bowl"
    ann = {"original": {"hierarchy": ["A nurse", "nurse", "staff", "person", "individual"],
                        "pairwise_scores": {str(l): {"final_score": 0.8} for l in range(4)}}}
    texts, scores, valid, used_proposed = hier_chain_fields(ann, "A nurse", use_proposed=True)
    assert texts == ["nurse", "staff", "person", "individual"] and not used_proposed
    assert valid == [False, True, True, True]
    # proposed chain carries its own scores
    ann["proposed"] = {"hierarchy": ["A nurse", "nurse", "person", "staff", "individual"],
                       "pairwise_scores": {str(l): {"final_score": 0.1 * (l + 1)} for l in range(4)}}
    texts, scores, _, used_proposed = hier_chain_fields(ann, "A nurse", use_proposed=True)
    assert used_proposed and texts[1] == "person" and scores == [0.1, 0.2, 0.30000000000000004, 0.4]
    assert hier_chain_fields(ann, "A nurse", use_proposed=False)[1] == [0.8] * 4


def test_4_level_indexing():
    torch.manual_seed(1)
    n, curv = 5, torch.tensor(0.5)
    chain = L.exp_map0(torch.randn(n, 5, 16) * 0.3, curv)
    scores = 0.5 + 0.5 * torch.rand(n, 4)            # distinct per row and per level
    pair = torch.ones(n, 4, dtype=torch.bool)
    pair[1, 2] = pair[3, 0] = False
    t = losses.hier_chain_terms(chain, scores, pair, curv, THETA_FINAL, HIER_CFG, APERTURE)
    assert len(t["rows"]) == n * 4 - 2
    for k, (i, l) in enumerate(zip(t["rows"].tolist(), t["levels"].tolist())):
        assert pair[i, l]
        assert torch.equal(t["s_hat"][k], losses.hier_score_weight(scores[i, l], HIER_CFG))
        exp_xi = L.oxy_angle(chain[i, l + 1].unsqueeze(0), chain[i, l].unsqueeze(0), curv)[0]
        assert torch.allclose(t["xi"][k], exp_xi), "pair l must be (parent=chain[l+1], child=chain[l])"


def test_5_geometry():
    for c in (0.5, 2.0):
        curv = torch.tensor(c, dtype=torch.float64)
        d = torch.randn(16, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        rho = APERTURE.rho_min
        near, far = _point(rho, curv, d), _point(rho + 0.1, curv, d)
        only_pair0 = torch.tensor([[True, False, False, False]])
        scores = torch.full((1, 4), 0.9)

        def one_pair(child, parent):   # chain[:, 0] = child, chain[:, 1] = parent
            return torch.stack([child, parent] + [torch.zeros_like(child)] * 3).unsqueeze(0)

        for theta in (math.pi / 2, THETA_FINAL):
            # parent at rho_min, child further out on the same ray: satisfied
            ok = losses.hier_chain_terms(one_pair(far, near), scores, only_pair0, curv, theta, HIER_CFG, APERTURE)
            assert ok["hinge"].item() == 0 and ok["margin"].item() == 0, (c, theta, ok["hinge"], ok["margin"])
            # swapped: parent outside, child inside -> both violated
            bad = losses.hier_chain_terms(one_pair(near, far), scores, only_pair0, curv, theta, HIER_CFG, APERTURE)
            assert bad["hinge"].item() > 0 and bad["margin"].item() > 0
        # margin gradient: parent moves inward, child outward
        p = _point(rho + 0.1, curv, d).clone().requires_grad_(True)
        ch = _point(rho + 0.05, curv, d).clone().requires_grad_(True)
        t = losses.hier_chain_terms(one_pair(ch, p), scores, only_pair0, curv, THETA_FINAL, HIER_CFG, APERTURE)
        t["margin"].sum().backward()
        radial = lambda x: (x.grad * x.detach()).sum() / x.detach().norm()
        assert radial(p) > 0, "descent must move the parent inward"
        assert radial(ch) < 0, "descent must move the child outward"


def test_6_eta():
    s = torch.linspace(0.0, 1.0, 101)
    s_hat = losses.hier_score_weight(s, HIER_CFG)
    eta = losses.hier_eta(s_hat, HIER_CFG)
    assert torch.all(s_hat[s <= 0.5] == 0)
    assert torch.all(eta[1:] <= eta[:-1]), "eta must be non-increasing in s"
    assert eta[0].item() == 1.0 and abs(eta[-1].item() - 0.6) < 1e-6
    assert torch.all(eta[s > 0.5][1:] < eta[s > 0.5][:-1]), "eta must be strictly decreasing above s0"
    const = OmegaConf.create(dict(HIER, eta_mode="const", use_scores=False))
    assert torch.all(losses.hier_score_weight(s, const) == 1) and torch.all(losses.hier_eta(s_hat, const) == 1.0)


def test_7_finite_gradients():
    for c in (0.5, 2.0):
        curv = torch.tensor(c)
        torch.manual_seed(3)
        raw = torch.randn(3, 5, 16)
        raw[:, 0] = raw[:, 0] / raw[:, 0].norm(dim=-1, keepdim=True) * (1e-4 / curv.sqrt())   # box at u = rho_min + 1e-4
        raw.requires_grad_(True)
        pts = L.exp_map0(losses.enforce_domain(raw, curv, APERTURE), curv)
        # row 0: all five entries co-located (Xi undefined) and marked invalid
        chain = torch.cat([pts[0, 0].expand(1, 5, 16), pts[1:]], dim=0)
        pair = torch.ones(3, 4, dtype=torch.bool)
        pair[0] = False
        u0 = losses.hier_radius(chain[1, 0], curv).item()
        assert abs(u0 - (APERTURE.rho_min + 1e-4)) < 5e-5, u0   # float32 sinh/asinh round trip
        for theta in (math.pi / 2, THETA_FINAL):
            cfg = OmegaConf.create(dict(HIER, top_floor_delta=0.05, d2_weight=0.1))
            loss = losses.hier_chain_loss(chain, 0.5 + 0.5 * torch.rand(3, 4), pair, curv, theta, cfg, APERTURE)
            raw.grad = None
            loss.backward(retain_graph=True)
            assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()


def test_8_u_identity():
    for dtype, tol in ((torch.float64, 1e-6), (torch.float32, 1e-5)):
        for c in (0.5, 1.0, 2.0):
            curv = torch.tensor(c, dtype=dtype)
            g = torch.Generator().manual_seed(4)
            v = torch.randn(256, 512, generator=g, dtype=dtype)
            u = torch.linspace(0.4, 3.0, 256, dtype=dtype)
            x = L.exp_map0(v / v.norm(dim=-1, keepdim=True) * (u / curv.sqrt())[:, None], curv)
            err = (losses.hier_radius(x, curv) - diagnostics.rho_from_hyperboloid(x, curv)).abs().max().item()
            assert err < tol, (dtype, c, err)


def _iter_mapper(mapper, tar, n=None):
    ds = ImageTextWebDataset(tarfiles=tar, mapper=mapper, buffer_size=0, infinite_stream=False, seed=0)
    for k, sample in enumerate(ds):
        if n is not None and k >= n:
            return
        yield sample


def test_9a_mapper_same_boxes():
    tar = f"{GRIT}/00000.tar"
    if not os.path.exists(tar):
        print("  (skipped: GRIT shard not found)")
        return
    tf = [T.Resize(32), T.CenterCrop(32), T.ToTensor()]
    base = list(_iter_mapper(GroundedDatasetTarMapper(image_transform=tf, seed=0), tar, 500))
    hier = list(_iter_mapper(HierChainGroundedMapper(image_transform=tf, seed=0, hier_folder=HH5), tar, 500))
    assert len(base) == len(hier) == 500
    for a, b in zip(base, hier):
        assert a["__key__"] == b["__key__"] and a["box_text"] == b["box_text"]
        assert torch.equal(a["box_image"], b["box_image"]) and torch.equal(a["image"], b["image"])
        if not b["hier_mask"]:
            assert b["hier_texts"] == [""] * 4 and not b["hier_scores"].any() and not b["hier_pair_mask"].any()


def test_9b_mapper_hier_rate():
    tars = [f"{GRIT}/00000.tar", f"{GRIT}/00001.tar"]   # both correctly aligned with their HyperHi5 JSON
    if not all(os.path.exists(t) for t in tars):
        print("  (skipped: GRIT shards not found)")
        return
    mapper = HierChainGroundedMapper(image_transform=[T.Resize(8), T.CenterCrop(8), T.ToTensor()], seed=0, hier_folder=HH5)
    n = ann = valid = 0
    for tar in tars:
        for s in _iter_mapper(mapper, tar):
            n += 1
            ann += int(s["hier_mask"])
            valid += int(s["hier_pair_mask"].sum())
    rate = ann / n
    print(f"  hier_mask rate on 00000+00001: {ann}/{n} = {rate:.4f}; valid pairs per annotated row {valid / max(1, ann):.3f}")
    assert 0.10 < rate < 0.17, rate


if __name__ == "__main__":
    import sys
    import time
    failed = 0
    for name, fn in sorted((k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)):
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
        except Exception as e:   # noqa: BLE001 -- report every test, then exit non-zero
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
