"""Numeric checks of the elementary facts the RuleCheck links prove (formal/TensorEngine/Proofs/RuleCheck), on the
executed ops (tensor_engine/torch_ops.py), float64 CPU: the RMS norm's change bound (NormLip.lean,
`rmsnorm_change_le`), the flat (orthonormal-rows) update's action (LinkActions.lean, `updateAction_flat`) and the
coherent-sum bound of the contraction's change (LinkContract.lean, `sq_sum_le_card_mul`)."""
import torch

from tensor_engine import torch_ops
from tests import bands
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/claims/rulecheck.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

torch.manual_seed(0)


def _ms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean(-1)


def test_rmsnorm_change_le():
    """ms(N(u) - N(v)) <= 4 ms(u - v) / (ms(v) + eps), the relative change of the executed RMS norm; tight-ish for
    nearly antipodal inputs, so random directions and scales (also tiny vectors against eps) are mixed."""
    for n in (1, 2, 7, 64):
        for eps in (0.0, 1e-12, 1e-3, 1.0):
            u = torch.randn(2000, n, dtype=torch.float64) * torch.rand(2000, 1, dtype=torch.float64) * 3
            v = torch.randn(2000, n, dtype=torch.float64) * torch.rand(2000, 1, dtype=torch.float64) * 3
            v[:500] = -u[:500] + 1e-3 * torch.randn(500, n, dtype=torch.float64)
            lhs = _ms(torch_ops.norm(u, (-1,), eps=eps) - torch_ops.norm(v, (-1,), eps=eps))
            rhs = 4 * _ms(u - v) / (_ms(v) + eps)
            assert torch.all(lhs <= rhs * (1 + 1e-9) + 1e-12), (n, eps, (lhs - rhs).max())



def test_rmsnorm_change_le_tight():
    """The constant 4 is sharp: for eps = 0 and u = -delta v (delta -> 0+), N(u) = -N(v), so the left side is 4 ms(N v)
    = 4 while 4 ms(u - v) / ms(v) = 4 (1 + delta)^2 -> 4; the ratio tends to 1 and a smaller constant fails."""
    n = 16
    v = torch.randn(n, dtype=torch.float64)
    for delta in (1e-1, 1e-3, 1e-6):
        u = -delta * v
        lhs = _ms(torch_ops.norm(u, (-1,), eps=0.0) - torch_ops.norm(v, (-1,), eps=0.0))
        rhs = 4 * _ms(u - v) / _ms(v)
        assert lhs <= rhs * (1 + 1e-12)
        assert abs(lhs.item() - 4.0) < 1e-9 and abs(rhs.item() - 4 * (1 + delta) ** 2) < 1e-9
    assert lhs > 3.99 * _ms(u - v) / _ms(v)          # 3.99 instead of 4 would fail


def test_flat_update_action():
    """ΔW = s Q with Q of orthonormal rows (m <= n): ms_m(ΔW x) <= s^2 (n/m) ms_n(x), and Q's mean squared entry is
    1/n (the entry scale s^2/n the model reads)."""
    for m, n in ((3, 3), (4, 9), (16, 64)):
        q, _ = torch.linalg.qr(torch.randn(n, m, dtype=torch.float64))   # n x m, orthonormal columns
        Q = q.T                                                         # m x n, orthonormal rows
        s = 0.37
        x = torch.randn(500, n, dtype=torch.float64)
        y = x @ (s * Q).T
        assert torch.all(_ms(y) <= s ** 2 * n / m * _ms(x) * (1 + 1e-12))
        assert abs(Q.pow(2).mean().item() - 1 / n) < 1e-12


def test_coherent_sum():
    """(Σ_c y_c)^2 <= d Σ_c y_c^2: the aligned gain d^2 of a contraction's change over d features."""
    for d in (1, 5, 50):
        y = torch.randn(1000, d, dtype=torch.float64)
        y[:100] = 1.0                                               # equality: all equal
        assert torch.all(y.sum(-1).pow(2) <= d * y.pow(2).sum(-1) * (1 + 1e-12))


def _ceil_size(n: float) -> int:
    """The witness's hidden width (WitnessNet.lean, `wn1`): ceil(N) + 1, an integer, of order N."""
    import math
    return math.ceil(n) + 1


def test_integer_size_law():
    """Sizes are integers, so only of order N^e (Sizes.lean, `SizeTheta`): the witness's hidden width ceil(N) + 1
    satisfies N <= n(N) <= 3 N for every N >= 1 (the constants `sizeTheta_wn1` proves), but no integer-valued size
    equals c N exactly: along N the ratio n(N) / N is not constant."""
    grid = [1.0, 1.3, 2.0, 2.01, 7.5, 16.0, 100.25, 1000.0]
    ratios = []
    for n in grid:
        w = _ceil_size(n)
        assert n <= w <= 3 * n
        ratios.append(w / n)
    assert max(ratios) - min(ratios) > 0.5


def test_witness_network_scales():
    """The witness network of WitnessNet.lean, executed (float64, CPU): Rademacher weights with entry scales s_1 = 1,
    s_2 = N^(-1/2), s_3 = N^(-1), hidden widths ceil(N) + 1, input 1, output size 1, zero biases. At init the
    forward second moments are width-independent up to the output's, as the engine derives: ms(y1) = 1,
    ms(relu y1) ~ 1/2, ms(y2) ~ 1/2 (the sum over the N hidden units of s_2^2 relu(y1)^2 = 1/2), ms(relu y2) ~ 1/4,
    and the scalar output's second moment N^-1 / 4 (the N^-1 of sigma_out = N^-1 against a fan-in N): the witness is
    a genuine non-degenerate network, not the zero network."""
    g = torch.Generator().manual_seed(0)
    for n in (32, 128, 512):
        h = _ceil_size(n)
        s2, s3 = n ** -0.5, 1.0 / n
        samples = 400
        ms = {"y1": [], "h1": [], "y2": [], "h2": [], "y3": []}
        for _ in range(samples):
            sign = lambda *shape: (torch.randint(0, 2, shape, generator=g, dtype=torch.int64) * 2 - 1).to(torch.float64)
            x = torch.ones(1, dtype=torch.float64)
            y1 = sign(h, 1) @ x
            h1 = torch.relu(y1)
            y2 = s2 * sign(h, h) @ h1
            h2 = torch.relu(y2)
            y3 = s3 * sign(1, h) @ h2
            for key, v in (("y1", y1), ("h1", h1), ("y2", y2), ("h2", h2), ("y3", y3)):
                ms[key].append(v.pow(2).mean().item() * (n if key == "y3" else 1))
        assert abs(sum(ms["y1"]) / samples - 1.0) < 1e-12
        # the exact means at width h = n + 1: h1 is a fair coin's indicator, each y2 has second moment s_2^2 (the
        # positive h1), h2 half of y2's (symmetric signs), and y3's is s_3^2 times the sum of h2^2
        exact = {"h1": 0.5, "y2": h / (2 * n), "h2": h / (4 * n), "y3": h * h / (4 * n * n)}
        for key, value in exact.items():
            assert abs(sum(ms[key]) / samples - value) < bands.mean(ms[key], tests=3 * len(exact)), key


def test_pretrained_head_witness():
    """The pretrained head of WitnessGrown.lean (`rule_model_pretrained_head_nonvacuous`): fan-in n = ceil(N) + 1, input 1,
    weight W0 + G with W0 Rademacher with entries 1/N and G the constant matrix 1/N. Its logits are y = a + Z with
    a = n/N and Z = (1/N) sum of n signs: E y^2 = (n/N)^2 + n/N^2, between 1 and 10 (the Lean theorems: at least 1, at
    most a constant), while the random part alone has E Z^2 = n/N^2 <= 3/N. The executed network, torch, float64."""
    g = torch.Generator().manual_seed(11)
    for big_n in (4.0, 16.0, 64.0, 256.0):
        n = _ceil_size(big_n)
        samples = 20000
        signs = (torch.randint(0, 2, (samples, n), generator=g, dtype=torch.int64) * 2 - 1).to(torch.float64)
        w0 = signs / big_n                                       # one output row of W0
        x = torch.ones(n, dtype=torch.float64)
        y_random = w0 @ x
        y = (w0 + 1.0 / big_n) @ x                               # (W0 + G) x
        exact = (n / big_n) ** 2 + n / big_n ** 2
        assert 1.0 <= exact <= 10.0
        # the rows are iid: one draw per sample, and E y^2 = exact, E y_random^2 = n / N^2 hold exactly
        assert abs(y.pow(2).mean().item() / exact - 1.0) < bands.mean_rel(y.pow(2).numpy(), exact, tests=8)
        random_rel = bands.mean_rel(y_random.pow(2).numpy(), n / big_n ** 2, tests=8)
        assert abs(y_random.pow(2).mean().item() / (n / big_n ** 2) - 1.0) < random_rel
        assert n / big_n ** 2 <= 3.0 / big_n
        assert (y.pow(2).mean().item() - y_random.pow(2).mean().item()) > 0.9    # the grown part carries the Θ(1)
