"""hycoclip/evaluation/scoring.py: model-family detection, scores, ranking, tie rules.

CPU, no checkpoint, no model build (instances are made with object.__new__, which is all
isinstance needs).

    python tests/test_eval_scoring.py      # or: pytest tests/test_eval_scoring.py
"""
import torch
from torch import nn

import hycoclip.models as M1
import hycoclip.models2 as M2
from hycoclip import lorentz as L
from hycoclip.evaluation import scoring as S
from hycoclip.evaluation.classification import ZeroShotClassificationEvaluator
from hycoclip.evaluation.retrieval import ZeroShotRetrievalEvaluator


class _Unknown(nn.Module):
    pass


def _bare(cls):
    return object.__new__(cls)


def test_embedding_space():
    for cls in (M2.MERU, M2.HyCoCLIP, M2.HyCoCLIPHierChain, M2.HyCoCLIP_Re_Weight, M1.MERU, M1.HyCoCLIP):
        assert S.embedding_space(_bare(cls)) == "hyperbolic", cls
    for cls in (M2.CLIPBaseline, M1.CLIPBaseline):
        assert S.embedding_space(_bare(cls)) == "euclidean", cls
    try:
        S.embedding_space(_Unknown())
    except TypeError as e:
        assert "Unrecognised model class" in str(e)
    else:
        raise AssertionError("unknown class must raise")


def test_resolve_modes():
    assert S.resolve_modes("hyperbolic", None) == ["dist"]
    assert S.resolve_modes("euclidean", None) == ["ang"]
    assert S.resolve_modes("hyperbolic", ["dist", "ang"]) == ["dist", "ang"]
    for space, modes in (("euclidean", ["dist"]), ("hyperbolic", ["cos"])):
        try:
            S.resolve_modes(space, modes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{space} {modes} must raise")


def test_evaluators_refuse_unknown_class():
    for ev in (ZeroShotRetrievalEvaluator(datasets=[], data_dir="."),
               ZeroShotClassificationEvaluator(datasets_and_prompts={}, data_dir=".")):
        try:
            ev(_Unknown())
        except TypeError:
            pass
        else:
            raise AssertionError(f"{type(ev).__name__} must refuse an unknown model class")


def test_scores():
    torch.manual_seed(0)
    k = 0.5
    q = torch.randn(7, 16, dtype=torch.float64) * 0.4
    c = torch.randn(11, 16, dtype=torch.float64) * 0.4
    # dist ranks exactly like the Lorentz inner product of the original HyCoCLIP evaluator.
    Sd = S.score_fn("dist", k)(q, c)
    Si = L.pairwise_inner(q, c, torch.tensor(k, dtype=torch.float64))
    assert Sd.dtype == torch.float64
    assert torch.equal(Sd.argsort(dim=1), Si.argsort(dim=1))
    # ang ignores the radius; dot does not.
    scale = torch.rand(11, 1, dtype=torch.float64) + 0.5
    assert torch.allclose(S.score_fn("ang")(q, c), S.score_fn("ang")(q, c * scale))
    assert torch.allclose(S.score_fn("dot")(q, c), q @ c.T)
    # radial ignores the direction.
    perm = torch.randperm(16)
    assert torch.allclose(S.score_fn("radial", k)(q, c), S.score_fn("radial", k)(q, c[:, perm]))


def test_ties():
    q = torch.ones(2, 3, dtype=torch.float64)
    c = torch.ones(4, 3, dtype=torch.float64)
    ranked = S.rank(torch.tensor([0, 1]), q, torch.tensor([10, 20, 30, 40]), c, S.score_fn("ang"), keep=3)
    assert ranked == {0: [10, 20, 30], 1: [10, 20, 30]}
    assert S.predict(q, c, S.score_fn("ang")).tolist() == [0, 0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
