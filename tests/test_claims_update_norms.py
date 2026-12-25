"""Area UpdateNorms: the claims in tensor_engine/claims/update_norms.py (update-RMS matching, the Sinkhorn-balanced
update, QK-Clip).

(a) the rules compute from the claims: patch a claim, the rule changes;
(b) the identities hold numerically on the executed torch code (`Balanced.balance`, `UnitRMS.execute`, the clip
    rescaling), float64;
(c) the Lean templates fill without a missing placeholder.
"""
import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Mono
from tensor_engine.exponents import mono_min
from tensor_engine.calculus import Orthogonal, Transform
from tensor_engine.claims import update_norms as area
from tensor_engine.claims.core import claims_computed
from tensor_engine.claims.update_norms import (BALANCED_RANK_ONE_SIGN, BALANCED_UNIT_ROWS, ORTHOGONAL_FULL_RANK_RMS,
                                               QK_CLIP, UNIT_RMS_RESCALE)
from tensor_engine.errors import FirstStepRefused
from tensor_engine.step_constants import Column, GradientLaw, Stat, StepResponse

from tensor_engine.update_norms import Balanced, UnitRMS, clip_factor

from .patching import patch_claim

F = Fraction
n = Mono.of(width=1)
DT = torch.float64


def test_area_and_claim_names():
    assert area.AREA == "UpdateNorms"
    assert [c.name for c in area.CLAIMS] == ["unit_rms_rescale", "orthogonal_full_rank_rms", "orthogonal_band_rms",
                                             "balanced_unit_rows",
                                             "balanced_diagonal", "balanced_rank_one_sign", "qk_clip"]


def test_lean_templates_fill():
    import re
    for claim in area.CLAIMS:
        assert not re.search(r"\{(c\d+|k)_", claim.lean()), claim.name


# ---------------------------------------------------------------- (a) the rules read the claims

def test_unit_rms_entry_reads_its_claim(monkeypatch):
    t, fi, fo = UnitRMS(), n, n
    assert t.entry(Mono.of(gradient=1), fi, fo) == Mono()
    rank_one = UnitRMS(Orthogonal(rank="one"))
    assert rank_one.entry(Mono(), fi, fo) == n * F(-1, 2)        # -min(fan_in, fan_out) / 2: the published rule
    assert UnitRMS(Orthogonal(rank="one"), by="actual").entry(Mono(), fi, fo) == Mono()
    patched = dataclasses.replace(UNIT_RMS_RESCALE, terms=((("gamma", F(1)), ("ratio", F(2))),))
    patch_claim(monkeypatch, area, "UNIT_RMS_RESCALE", patched)
    assert rank_one.entry(Mono(), fi, fo) == -n


def test_full_rank_rms_reads_its_constant(monkeypatch):
    assert Orthogonal().full_rank_rms(np.int64(4), 16) == pytest.approx(0.25)
    patched = dataclasses.replace(ORTHOGONAL_FULL_RANK_RMS, constants=(("frobenius_per_rank", F(4)),))
    patch_claim(monkeypatch, area, "ORTHOGONAL_FULL_RANK_RMS", patched)
    assert Orthogonal().full_rank_rms(4, 16) == pytest.approx(0.5)


@pytest.mark.parametrize("rows,cols", [(4.5, 8), (4, 8.5), (0, 8), (4, -1), (4.0, 8),
                                      (math.inf, 8), (4, math.nan), (True, 8), (10 ** 400, 8),
                                      (np.timedelta64(1, "ns"), 4)])
def test_full_rank_rms_refuses_invalid_dimensions_before_reading_the_claim(monkeypatch, rows, cols):
    orthogonal = Orthogonal()
    transform = UnitRMS(orthogonal, by="shape")
    law = GradientLaw(rows, (Column(cols, 1.0, 1.0),), 1.0, Stat(rms=1.0), 1.0)
    inner_steps = []

    def first_step(self, law, betas):
        inner_steps.append(law)
        return StepResponse(1.0, 1.0)

    monkeypatch.setattr(Orthogonal, "first_step", first_step)
    with claims_computed() as computed:
        with pytest.raises(ValueError, match="positive integer rows and cols"):
            orthogonal.full_rank_rms(rows, cols)
        with pytest.raises(ValueError, match="positive integer rows and cols"):
            transform.first_step(law, (0.9, 0.95))
    assert inner_steps == [law]
    assert computed == set()


def test_refused_unit_rms_vector_first_step_skips_full_rank_rms():
    transform = UnitRMS(Orthogonal(), by="shape")
    law = GradientLaw(8, (Column(1, 1.0, 1.0),), 1.0, Stat(rms=1.0), 1.0, matrix=False)
    with claims_computed() as computed:
        with pytest.raises(FirstStepRefused, match="on a vector"):
            transform.first_step(law, (0.9, 0.95))
    assert computed == set()


def test_a_transform_without_a_first_step_rule_refuses_and_an_orthogonal_one_has_a_gain():
    law = GradientLaw(4, (Column(8, 1.0, 1.0),), 1.0, Stat(rms=1.0), 1.0)
    with pytest.raises(FirstStepRefused, match="defines no first-step rule, so none exists"):
        Transform().first_step(law, (0.9, 0.95))
    assert Orthogonal().first_step(law, (0.9, 0.95)).gain > 0


def test_balanced_entry_reads_its_claim(monkeypatch):
    g = Mono.of(width=F(-3, 2))
    assert Balanced().entry(g, n, n) == Mono()
    patch_claim(monkeypatch, area, "BALANCED_UNIT_ROWS",
                dataclasses.replace(BALANCED_UNIT_ROWS, terms=((("grad", F(1)),),)))
    assert Balanced().entry(g, n, n) == g


def test_clip_factor_reads_its_claim(monkeypatch):
    # the score n^1/2 L^-1 vanishes where depth outgrows width^1/2: the clip binds only where it grows
    assert clip_factor(Mono.of(width=F(1, 2), depth=-1)) == mono_min([Mono(), Mono.of(width=F(-1, 2), depth=1)])
    assert clip_factor(Mono.of(width=-1)) == Mono()
    patch_claim(monkeypatch, area, "QK_CLIP", dataclasses.replace(QK_CLIP, terms=((("score", F(0)),),)))
    assert clip_factor(Mono.of(width=F(1, 2))) == Mono()


# ---------------------------------------------------------------- (b) the identities on the executed code

def _orthonormal(rows, cols, gen):
    q, _ = torch.linalg.qr(torch.randn(rows, cols, generator=gen, dtype=DT))
    return q


def test_orthogonal_full_rank_rms_and_the_published_rule_at_rank_r():
    gen = torch.Generator().manual_seed(0)
    for m, k in ((12, 20), (20, 12), (16, 16)):
        for r in (1, 3, min(m, k)):
            U, V = _orthonormal(m, r, gen), _orthonormal(k, r, gen)
            Q = U @ V.T
            assert Q.pow(2).mean().item() == pytest.approx(r / (m * k), rel=1e-12)
            gamma = 0.18
            published = gamma * math.sqrt(max(m, k)) * Q
            assert published.pow(2).mean().item() == pytest.approx(gamma ** 2 * r / min(m, k), rel=1e-12)
        assert Orthogonal().full_rank_rms(m, k) == pytest.approx(1 / math.sqrt(max(m, k)))


def test_unit_rms_rescale_on_any_matrix():
    gen = torch.Generator().manual_seed(1)
    Q = torch.randn(7, 5, generator=gen, dtype=DT)
    rms = Q.pow(2).mean().sqrt()
    assert ((3.0 * Q).pow(2).mean().sqrt() / rms).item() == pytest.approx(3.0)
    assert (0.2 / rms * Q).pow(2).mean().sqrt().item() == pytest.approx(0.2)


def _sign(x):
    return torch.sign(x)


def test_balanced_rank_one_is_a_sign_outer_product():
    gen = torch.Generator().manual_seed(2)
    a, b = torch.randn(9, generator=gen, dtype=DT), torch.randn(13, generator=gen, dtype=DT)
    a[3], b[[1, 7]] = 0.0, 0.0
    G = torch.outer(a, b)
    nb = int((b != 0).sum())
    for k in (3, 5, 11):
        U = Balanced().balance(G, tau=0.0, iterations=k) / math.sqrt(13)
        assert torch.allclose(U, torch.outer(_sign(a), _sign(b)) / math.sqrt(nb), atol=1e-12), k
        assert torch.allclose(math.sqrt(13) * U @ b, _sign(a) * math.sqrt(13 / nb) * b.abs().sum(), atol=1e-10)
    one = Balanced().balance(G, tau=0.0, iterations=1) / math.sqrt(13)            # K = 1: the input's magnitudes kept
    assert torch.allclose(one, torch.outer(_sign(a), b / b.norm()), atol=1e-12)
    assert torch.allclose(Balanced().balance(G * torch.tensor([1.0] * 8 + [0.0], dtype=DT)[:, None], tau=0.0),
                          Balanced().balance(torch.outer(a * torch.tensor([1.0] * 8 + [0.0], dtype=DT), b), tau=0.0))
    assert BALANCED_RANK_ONE_SIGN.terms == ()


def test_balanced_is_a_diagonal_rescaling_with_unit_rows_and_scale_free():
    gen = torch.Generator().manual_seed(3)
    G = torch.randn(20, 3, generator=gen, dtype=DT) @ torch.randn(3, 30, generator=gen, dtype=DT)
    D = Balanced().balance(G)
    assert torch.linalg.matrix_rank(D).item() == 3
    assert torch.allclose(D.pow(2).mean(dim=1), torch.ones(20, dtype=DT))          # unit-RMS rows
    ratio = D / G
    assert torch.allclose(ratio, ratio[:, :1] * ratio[:1, :] / ratio[0, 0], rtol=1e-9)   # D = diag(r) G diag(c)
    assert torch.allclose(Balanced().balance(1e-3 * G), D) and torch.allclose(Balanced().balance(7.0 * G), D)
    G[4] *= 1e-6                                                     # below tau x the mean row norm: zeroed
    assert Balanced().balance(G)[4].abs().max().item() == 0.0
    assert torch.allclose(Balanced().balance(G, side="out"), Balanced().balance(G.T).T)


def test_qk_clip_rescaling_is_exact():
    gen = torch.Generator().manual_seed(4)
    u, v = torch.randn(4, 8, generator=gen, dtype=DT), torch.randn(4, 8, generator=gen, dtype=DT)
    S = u @ v.T
    tau = 0.5 * S.abs().max().item()
    eta = tau / S.abs().max().item()
    for alpha in (0.5, 0.2, 1.0):
        clipped = (eta ** alpha * u) @ (eta ** (1 - alpha) * v).T
        assert clipped.abs().max().item() == pytest.approx(tau)
    uc, ur, vc, vr = u[:, :5], u[:, 5:], v[:, :5], v[:, 5:]           # decoupled parts, the second key untouched
    assert torch.allclose((eta ** 0.5 * uc) @ (eta ** 0.5 * vc).T + (eta * ur) @ vr.T, eta * S)
