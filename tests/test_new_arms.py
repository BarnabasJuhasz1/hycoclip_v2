"""c12_hierchain_cap, c12_hierchain_floor, c12_tboxI: flags off are bit-identical, flags on are what the spec says.

CPU, small dims. Test 1 compares against goldens written by the code BEFORE these flags existed:

    python tests/test_new_arms.py                                   # run the tests
    PYTHONPATH=<pre-edit copy> python tests/test_new_arms.py --write-golden   # (re)write tests/data/new_arms_golden_pre.pt
"""
import math
import os
import sys

import torch
from omegaconf import OmegaConf

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
from test_hier_chain import _batch, _forward, _point, _TinyVisual   # noqa: E402

from hycoclip import losses   # noqa: E402
from hycoclip import lorentz as L   # noqa: E402
from hycoclip.encoders.text_encoders import TransformerTextEncoder   # noqa: E402
from hycoclip.models2 import HyCoCLIP, HyCoCLIPHierChain   # noqa: E402

torch.set_num_threads(1)

# c12's own entailment_cfg and c12_hierchain's hier block (configs/arms/_frozen.py, configs/fixed/c12_hierchain.py).
APERTURE = dict(mode="domain", rho_min=0.4, theta_max_final=1.0472, theta_max_warmup_frac=0.15)
NEG_C12 = dict(mode="batch", gamma=dict(text_image=0.6682, box_text_image=0.4577, cross_text=0.6419, cross_image=None),
               lambda_neg=0.9015, lambda_neg_warmup_frac=0.10, batch_mask_sim_threshold=None, batch_subsample_m=None,
               hard_k=16, detach_aperture=True)
HIER = dict(lambda_chain=0.4, lambda_rad=1.0, delta=0.05, s0=0.5, eta_hi=1.0, eta_lo=0.6,
            use_scores=True, eta_mode="score", use_proposed=True, top_floor_delta=0.0, d2_weight=0.0)
HIER_OFF = dict(HIER, caption_link=False, box_text_floor_delta=0.0, box_text_floor_lambda=2.0)
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "new_arms_golden_pre.pt")
TOTAL = 20000
STEPS = (100, 5000)


def _entailment_cfg(**extra):
    return OmegaConf.create(dict(aperture=APERTURE, negatives=NEG_C12, **extra))


def _kwargs(entailment_cfg):
    return dict(
        visual=_TinyVisual(),
        textual=TransformerTextEncoder(arch="L1_W32_A2", vocab_size=49408, context_length=77),
        embed_dim=16, curv_init=0.5, learn_curv=False, entail_weight=0.2,
        use_boxes=True, use_hierarchies=False, loss_fn="hycoclip_loss", entailment_cfg=entailment_cfg,
    )


def _c12(**extra):
    torch.manual_seed(0)
    return HyCoCLIP(**_kwargs(_entailment_cfg(**extra)))


def _c12_hierchain(hier=HIER, **extra):
    torch.manual_seed(0)
    return HyCoCLIPHierChain(**_kwargs(_entailment_cfg(**extra)), hier=hier)


def _batches():
    b = _batch()
    return {"ann": b, "noann": dict(b, hier_mask=torch.zeros(6, dtype=torch.bool))}


def _run(model, batch, step, hier):
    model.zero_grad()
    out = _forward(model, batch, step=step, total=TOTAL, hier=hier)
    out["loss"].backward()
    return {
        "loss": out["loss"].detach().clone(),
        "logging": {k: (v.detach().clone() if torch.is_tensor(v) else torch.tensor(v)) for k, v in out["logging"].items()},
        "out_keys": sorted(out),
        "grads": {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None},
    }


def _golden_runs(c12_extra=None, hier=HIER):
    """Every (arm, batch, step) result; `c12_extra`/`hier` select the flag spelling."""
    res = {}
    for step in STEPS:
        for name, batch in _batches().items():
            res[f"c12/{name}/{step}"] = _run(_c12(**(c12_extra or {})), batch, step, hier=False)
            res[f"c12_hierchain/{name}/{step}"] = _run(_c12_hierchain(hier), batch, step, hier=True)
    return res


def _assert_same(a, b, tag):
    assert torch.equal(a["loss"], b["loss"]), (tag, a["loss"], b["loss"])
    assert a["out_keys"] == b["out_keys"], (tag, a["out_keys"], b["out_keys"])
    assert a["logging"].keys() == b["logging"].keys(), (tag, set(a["logging"]) ^ set(b["logging"]))
    for k in a["logging"]:
        assert torch.equal(a["logging"][k], b["logging"][k]), (tag, k)
    assert a["grads"].keys() == b["grads"].keys(), tag
    for k in a["grads"]:
        assert torch.equal(a["grads"][k], b["grads"][k]), (tag, k)


# ----------------------------------------------------------------------------- tests

def test_1_flags_off_bit_identical():
    golden = torch.load(GOLDEN)
    for spelling, kw in (("absent", {}),
                         ("explicit_off", dict(c12_extra=dict(pos_box_text_image=False), hier=HIER_OFF))):
        runs = _golden_runs(**kw)
        assert runs.keys() == golden.keys()
        for tag in golden:
            _assert_same(golden[tag], runs[tag], f"{spelling}:{tag}")
    # struct-mode entailment_cfg (as instantiated from a LazyConfig) reads the absent flag as off too
    cfg = _entailment_cfg()
    OmegaConf.set_struct(cfg, True)
    assert cfg.get("pos_box_text_image", False) is False


def _chain_and_caption(n=7, seed=1):
    torch.manual_seed(seed)
    curv = torch.tensor(0.5)
    pts = L.exp_map0(losses.enforce_domain(torch.randn(n, 6, 16) * 0.3, curv, OmegaConf.create(APERTURE)), curv)
    return pts[:, :5], pts[:, 5], curv


def test_2_caption_link():
    chain, caption, curv = _chain_and_caption()
    ap = OmegaConf.create(APERTURE)
    scores = 0.4 + 0.6 * torch.rand(7, 4)
    pair = torch.rand(7, 4) > 0.3
    theta = losses.theta_max_at(1000, TOTAL, ap)
    for eta_hi in (1.0, 0.9):
        cfg = losses.check_hier_chain_cfg(dict(HIER, eta_hi=eta_hi, caption_link=True), ap)
        off = losses.hier_chain_terms(chain, scores, pair, curv, theta, cfg, ap)
        on = losses.hier_chain_terms(chain, scores, pair, curv, theta, cfg, ap, caption)
        # links 0-3: every per-pair quantity unchanged
        for k in ("rows", "levels", "s_hat", "eta", "omega", "xi", "u_parent", "u_child", "hinge", "margin"):
            assert torch.equal(off[k], on[k]), k
        # caption link: parent = box text (chain[:, 0]), child = caption, eta = eta_hi, weight 1
        xi = L.oxy_angle(chain[:, 0], caption, curv)
        omega = losses.aperture(chain[:, 0], curv, ap, theta)
        hinge = torch.clamp(xi - eta_hi * omega, min=0)
        margin = torch.clamp(losses.hier_radius(chain[:, 0], curv) - losses.hier_radius(caption, curv) + cfg.delta, min=0)
        assert torch.allclose(on["cap_hinge"], hinge) and torch.allclose(on["cap_margin"], margin)
        assert (hinge > 0).any() and (margin > 0).any(), "test chain must activate the caption link"
        r_off, r_on = losses.reduce_hier_chain_terms(off, cfg), losses.reduce_hier_chain_terms(on, cfg)
        assert torch.allclose(r_on["L_chain"] - r_off["L_chain"], 0.25 * hinge.sum() / 7, atol=1e-6)
        assert torch.allclose(r_on["L_rad"] - r_off["L_rad"], 0.25 * margin.sum() / 7, atol=1e-6)

    # Through the model: with every dataset score below s0 (s_hat = 0) links 0-3 vanish and the
    # whole L_h is the caption link at weight 1, eta = eta_hi = 1.
    batch = _batches()["ann"]
    batch = dict(batch, hier_scores=torch.full_like(batch["hier_scores"], 0.3))
    base = _forward(_c12(), batch, step=1000, total=TOTAL, hier=False)["loss"]
    assert torch.equal(_forward(_c12_hierchain(HIER), batch, step=1000, total=TOTAL)["loss"], base)
    model = _c12_hierchain(dict(HIER, caption_link=True))
    loss = _forward(model, batch, step=1000, total=TOTAL)["loss"]
    from hycoclip.tokenizer import Tokenizer
    tok = Tokenizer()
    with torch.no_grad():
        box = model.encode_text(tok(batch["box_text"]), project=True)
        cap = model.encode_text(tok(batch["text"]), project=True)
    rows = batch["hier_mask"].nonzero().flatten()
    c = model.curv.exp()
    th = losses.theta_max_at(1000, TOTAL, model.entailment_cfg.aperture)
    hinge = torch.clamp(L.oxy_angle(box[rows], cap[rows], c) - 1.0 * losses.aperture(box[rows], c, model.entailment_cfg.aperture, th), min=0)
    margin = torch.clamp(losses.hier_radius(box[rows], c) - losses.hier_radius(cap[rows], c) + 0.05, min=0)
    expect = 0.4 * 0.25 * hinge.sum() / len(rows) + 1.0 * 0.25 * margin.sum() / len(rows)
    assert expect > 0
    assert torch.allclose(loss - base, expect, atol=1e-5), (loss - base, expect)


def test_3_floor():
    ap = OmegaConf.create(APERTURE)
    cfg = losses.check_hier_chain_cfg(dict(HIER, box_text_floor_delta=0.1, box_text_floor_lambda=2.0), ap)
    for c in (0.5, 2.0):
        curv = torch.tensor(c)
        d = torch.randn(16, generator=torch.Generator().manual_seed(5))
        # zero (value and gradient) once u >= rho_min + Delta
        x = torch.stack([_point(u, curv, d) for u in (0.5, 0.5 + 1e-3, 0.9)]).requires_grad_(True)
        f = losses.box_text_floor_loss(x, curv, cfg, ap)
        f.backward()
        assert f.item() == 0 and torch.all(x.grad == 0)
        # gradient pushes u outward
        x = _point(0.45, curv, d).unsqueeze(0).requires_grad_(True)
        f = losses.box_text_floor_loss(x, curv, cfg, ap)
        f.backward()
        assert abs(f.item() - 0.05) < 1e-5, f
        assert (x.grad * x.detach()).sum() < 0, "descent must move the box text outward"
        # finite at u = rho_min + 1e-4, through the real enforce_domain path
        raw = (d / d.norm() * (1e-4 / curv.sqrt())).unsqueeze(0).requires_grad_(True)
        x = L.exp_map0(losses.enforce_domain(raw, curv, ap), curv)
        assert abs(losses.hier_radius(x, curv).item() - 0.4001) < 5e-5
        f = losses.box_text_floor_loss(x, curv, cfg, ap)
        f.backward()
        assert torch.isfinite(f) and torch.isfinite(raw.grad).all() and raw.grad.norm() > 0

    # Through the model: the term covers every row, annotated or not, and also when n_ann = 0.
    hier = dict(HIER, box_text_floor_delta=1.0, box_text_floor_lambda=2.0)   # wide floor so the tiny model's rows are active
    from hycoclip.tokenizer import Tokenizer
    tok = Tokenizer()
    for name, batch in _batches().items():
        off = _forward(_c12_hierchain(HIER), batch, step=1000, total=TOTAL)["loss"]
        model = _c12_hierchain(hier)
        on = _forward(model, batch, step=1000, total=TOTAL)["loss"]
        with torch.no_grad():
            u = losses.hier_radius(model.encode_text(tok(batch["box_text"]), project=True), model.curv.exp())
        per_row = torch.clamp(0.4 + 1.0 - u, min=0)
        unann = ~batch["hier_mask"]
        assert (per_row[unann] > 0).all(), "unannotated rows must be active in this test"
        assert torch.allclose(on - off, 2.0 * per_row.mean(), atol=1e-5), (name, on - off, 2.0 * per_row.mean())


def test_4_box_text_image():
    torch.manual_seed(2)
    curv = torch.tensor(0.5)
    ap = OmegaConf.create(APERTURE)
    feats = [L.exp_map0(losses.enforce_domain(torch.randn(8, 16) * 0.3, curv, ap), curv) for _ in range(4)]
    text, image, box_text, box_image = feats
    pairs = ("text_image", "box_text_image", "cross_image", "cross_text")
    for step in (0, 1000, 5000):
        kw = dict(step=step, total_steps=TOTAL, all_image_feats=image, all_text_feats=text,
                  all_box_image_feats=box_image, all_box_text_feats=box_text)
        off = losses.entailment_loss(text, image, box_text, box_image, curv, _entailment_cfg(), **kw)
        on = losses.entailment_loss(text, image, box_text, box_image, curv, _entailment_cfg(pos_box_text_image=True), **kw)
        assert off.keys() == on.keys()
        for p in pairs:
            assert torch.equal(off[f"{p}_entailment_loss"], on[f"{p}_entailment_loss"]), p
            assert torch.equal(off[f"{p}_neg_loss"], on[f"{p}_neg_loss"]), p   # no new negatives
        assert torch.equal(off["negatives_loss"], on["negatives_loss"])
        theta = losses.theta_max_at(step, TOTAL, ap)
        new_pair = torch.clamp(L.oxy_angle(box_text, image, curv) - losses.aperture(box_text, curv, ap, theta), min=0).mean()
        assert new_pair > 0
        # same per-pair weight 0.5 as the other four
        assert torch.allclose(on["entailment_loss"] - off["entailment_loss"], 0.5 * new_pair, atol=1e-6)
        assert torch.allclose(on["entailment_loss"], 0.5 * (sum(on[f"{p}_entailment_loss"] for p in pairs) + new_pair))

    # Through the model: same output/logging keys, loss moves by entail_weight * 0.5 * h(Tbox ⊒ I).
    batch = _batches()["ann"]
    a = _forward(_c12(), batch, step=1000, total=TOTAL, hier=False)
    b = _forward(_c12(pos_box_text_image=True), batch, step=1000, total=TOTAL, hier=False)
    assert a.keys() == b.keys() and a["logging"].keys() == b["logging"].keys()
    assert torch.equal(a["logging"]["contrastive_loss"], b["logging"]["contrastive_loss"])
    assert b["loss"] > a["loss"]


if __name__ == "__main__":
    import time
    if "--write-golden" in sys.argv:
        import hycoclip
        print(f"writing {GOLDEN} from {hycoclip.__file__}")
        torch.save(_golden_runs(), GOLDEN)
        sys.exit(0)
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
