"""pairwise_oxy_angle must agree with oxy_angle on the same pairs.

Regression test for the bug fixed 2026-09-23: pairwise_oxy_angle divided by
||x||^2 where oxy_angle divides by ||x||. At u_sp < 1 that inflated the
exterior angle to ~180 deg for every pair, which silently disabled every
batch-mode negative term (the hinge relu(aper + gamma - Xi) is 0 when Xi is
always ~pi) and corrupted every gamma calibrated through it.

    python tests/test_lorentz_oxy_angle.py      # or: pytest tests/
"""
import math

import torch

from hycoclip import lorentz as L

R2D = 180.0 / math.pi
TOL_DEG = 1e-4
U_SP_GRID = (0.2, 0.5, 1.0, 2.0)   # 1.0 is the value at which the bug is invisible


def _points_at_u_sp(n: int, dim: int, u_sp: float, curv: torch.Tensor, seed: int) -> torch.Tensor:
    """n random points whose dimensionless radius sqrt(c)*||x_space|| is exactly
    `u_sp`. exp_map0 maps a tangent vector of norm r to space-norm
    sinh(sqrt(c) r)/sqrt(c), so u_sp = sinh(sqrt(c) r)  =>  r = asinh(u_sp)/sqrt(c).
    """
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, dim, generator=g, dtype=torch.float64)
    v = v / v.norm(dim=-1, keepdim=True) * (math.asinh(u_sp) / float(curv.sqrt()))
    return L.exp_map0(v, curv)


def test_pairwise_diagonal_matches_elementwise():
    """diag(pairwise_oxy_angle(x, y)) == oxy_angle(x, y), to < 1e-4 deg."""
    for curv_val in (0.5, 1.0, 2.0):
        curv = torch.tensor(curv_val, dtype=torch.float64)
        for u_sp in U_SP_GRID:
            x = _points_at_u_sp(64, 128, u_sp, curv, seed=0)
            y = _points_at_u_sp(64, 128, u_sp, curv, seed=1)
            el = L.oxy_angle(x, y, curv)
            pw = torch.diagonal(L.pairwise_oxy_angle(x, y, curv))
            err = float((el - pw).abs().max()) * R2D
            assert err < TOL_DEG, (
                f"curv={curv_val} u_sp={u_sp}: pairwise diagonal differs from "
                f"elementwise by {err:.6g} deg (tol {TOL_DEG})"
            )
            print(f"  curv={curv_val:<4} u_sp={u_sp:<4} "
                  f"Xi={float(el.median())*R2D:7.3f} deg   max|diff|={err:.3e} deg  OK")


def test_pairwise_offdiagonal_matches_elementwise_on_shuffled_pairs():
    """Off-diagonal entries are real angles too: pairwise[i, perm[i]] must equal
    oxy_angle(x[i], y[perm[i]]). Guards the broadcasting, not just the diagonal."""
    curv = torch.tensor(1.0, dtype=torch.float64)
    for u_sp in U_SP_GRID:
        x = _points_at_u_sp(48, 128, u_sp, curv, seed=2)
        y = _points_at_u_sp(48, 128, u_sp, curv, seed=3)
        perm = torch.randperm(48, generator=torch.Generator().manual_seed(4))
        full = L.pairwise_oxy_angle(x, y, curv)
        picked = full[torch.arange(48), perm]
        el = L.oxy_angle(x, y[perm], curv)
        err = float((el - picked).abs().max()) * R2D
        assert err < TOL_DEG, f"u_sp={u_sp}: off-diagonal differs by {err:.6g} deg"
        print(f"  u_sp={u_sp:<4} off-diagonal max|diff|={err:.3e} deg  OK")


def test_asymmetric_shapes():
    """The real call site passes (B_local, D) against (B_global, D) with
    B_local != B_global -- shapes must not silently transpose."""
    curv = torch.tensor(1.0, dtype=torch.float64)
    x = _points_at_u_sp(8, 64, 0.5, curv, seed=5)
    y = _points_at_u_sp(20, 64, 0.5, curv, seed=6)
    out = L.pairwise_oxy_angle(x, y, curv)
    assert out.shape == (8, 20), out.shape
    for i in (0, 3, 7):
        el = L.oxy_angle(x[i:i+1].expand(20, -1).contiguous(), y, curv)
        err = float((out[i] - el).abs().max()) * R2D
        assert err < TOL_DEG, f"row {i} differs by {err:.6g} deg"
    print(f"  asymmetric (8,64) x (20,64) -> {tuple(out.shape)}, rows match elementwise  OK")


if __name__ == "__main__":
    print("test_pairwise_diagonal_matches_elementwise");            test_pairwise_diagonal_matches_elementwise()
    print("test_pairwise_offdiagonal_matches_elementwise_on_shuffled_pairs"); test_pairwise_offdiagonal_matches_elementwise_on_shuffled_pairs()
    print("test_asymmetric_shapes");                                 test_asymmetric_shapes()
    print("\nall passed")
