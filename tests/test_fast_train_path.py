"""
The throughput switches of configs/arms/_fast.py feed the model the same inputs:

  1. pad_tokens == encode_text's own truncation + padding of a token list
  2. encode_text(list) == encode_text(padded tensor) == encode_text with
     text_pad_multiple=16 (tiny random model, fp32, eval mode)
  3. TokenizingCollate's text/box_text tokens == pad_tokens(Tokenizer()(...))
  4. TokenizingCollate's hier_inputs == hier_chain_model_inputs + pad_tokens
  5. nn.Module.compile() keeps state_dict keys (checkpoints stay loadable)

    python tests/test_fast_train_path.py
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hycoclip.data.collate import TokenizingCollate  # noqa: E402
from hycoclip.data.webdataset_mapper import hier_chain_model_inputs  # noqa: E402
from hycoclip.encoders.text_encoders import TransformerTextEncoder  # noqa: E402
from hycoclip.models2 import HyCoCLIP  # noqa: E402
from hycoclip.tokenizer import Tokenizer, pad_tokens  # noqa: E402

CTX = 77
tok = Tokenizer()
TEXTS = [
    "a dog", "two people riding horses on a beach at sunset", "",
    " ".join(["very long caption"] * 60),  # > 77 tokens: truncated
    "the red car", "an old man reading a newspaper in the park",
]
BOX = ["dog", "people", "sunset", "caption", "car", "newspaper"]


def list_path_tokens(token_list):
    """encode_text's list handling (models2.CLIPBaseline), copied verbatim."""
    tokens = [t.clone() for t in token_list]
    for idx, inst_tokens in enumerate(tokens):
        if len(inst_tokens) > CTX:
            eot_token = inst_tokens[-1]
            inst_tokens = inst_tokens[:CTX]
            inst_tokens[-1] = eot_token
            tokens[idx] = inst_tokens
    return torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)


class TinyVisual(nn.Module):
    width = 32

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 32)

    def forward(self, x):
        return self.proj(x.mean(dim=(2, 3)))


def test_pad_tokens():
    toks = tok(TEXTS)
    a, b = list_path_tokens(toks), pad_tokens(toks, CTX)
    assert a.dtype == b.dtype and torch.equal(a, b), "pad_tokens != encode_text list path"
    assert b.shape[1] == CTX and b[3, -1] == toks[3][-1], "truncated row must end with its EOT"
    assert pad_tokens([], CTX).shape == (0, 1)


def test_encode_text_paths():
    torch.manual_seed(0)
    model = HyCoCLIP(TinyVisual(), TransformerTextEncoder("L2_W64", vocab_size=49408, context_length=CTX),
                     embed_dim=16, entail_weight=0.2).eval()
    toks = tok(TEXTS)
    with torch.no_grad():
        f_list = model.encode_text([t.clone() for t in toks], project=True)
        f_tensor = model.encode_text(pad_tokens(toks, CTX), project=True)
        model.text_pad_multiple = 16
        short = tok(BOX)  # max length well below 16 -> padded up to 16
        f_bucket = model.encode_text(pad_tokens(toks, CTX), project=True)
        f_short = model.encode_text(pad_tokens(short, CTX), project=True)
        model.text_pad_multiple = None
        f_short_ref = model.encode_text([t.clone() for t in short], project=True)
    assert torch.equal(f_list, f_tensor), "padded-tensor input differs from list input"
    d1 = (f_list - f_bucket).abs().max().item()
    d2 = (f_short - f_short_ref).abs().max().item()
    assert d1 < 1e-5 and d2 < 1e-5, f"bucketed padding changed features: {d1:.2e} {d2:.2e}"
    print(f"  encode_text: list == tensor bitwise; bucketed max|diff| {d1:.1e} (long), {d2:.1e} (short)")


def test_collate():
    samples = [{"__key__": str(i), "image": torch.rand(3, 4, 4), "box_image": torch.rand(3, 4, 4),
                "text": t, "box_text": b} for i, (t, b) in enumerate(zip(TEXTS, BOX))]
    batch = TokenizingCollate(CTX)(samples)
    assert torch.equal(batch["text_tokens"], pad_tokens(tok(TEXTS), CTX))
    assert torch.equal(batch["box_text_tokens"], pad_tokens(tok(BOX), CTX))
    assert batch["text"] == TEXTS and batch["image"].shape == (len(TEXTS), 3, 4, 4)


def test_collate_hier():
    hier_texts = [["animal", "mammal", "organism", "entity"], [""] * 4,
                  ["vehicle", "machine", "object", "entity"]]
    samples = []
    for i, ht in enumerate(hier_texts):
        ann = bool(ht[0])
        samples.append({"__key__": str(i), "image": torch.rand(3, 4, 4), "box_image": torch.rand(3, 4, 4),
                        "text": TEXTS[i], "box_text": BOX[i],
                        "hier_mask": torch.tensor(ann), "hier_texts": ht,
                        "hier_scores": torch.rand(4), "hier_pair_mask": torch.tensor([ann] * 4)})
    batch = TokenizingCollate(CTX)(samples)
    ref = hier_chain_model_inputs(batch, tok)
    got = batch["hier_inputs"]
    assert torch.equal(got["hier_tokens"], pad_tokens(ref["hier_tokens"], CTX))
    for k in ("hier_index", "hier_rows", "hier_scores", "hier_pair_mask"):
        assert torch.equal(got[k], ref[k]), k
    # no annotated row at all
    for s in samples:
        s["hier_mask"] = torch.tensor(False)
    empty = TokenizingCollate(CTX)(samples)["hier_inputs"]
    assert empty["hier_rows"].numel() == 0 and empty["hier_tokens"].shape == (0, 1)


def test_compile_keeps_state_dict_keys():
    m = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2))
    keys = list(m.state_dict())
    m.compile()
    assert list(m.state_dict()) == keys


if __name__ == "__main__":
    for fn in (test_pad_tokens, test_encode_text_paths, test_collate, test_collate_hier,
               test_compile_keeps_state_dict_keys):
        fn()
        print(f"ok  {fn.__name__}")
