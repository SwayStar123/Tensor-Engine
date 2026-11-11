"""The boundary-level calibration of the particle-noise null on the shipped path (5440 limit runs): a topic of its own,
apart from the test's power and false alarms (`test_tp_particle_noise`)."""
import pytest
import torch

from tensor_engine.tp.program import LimitModel

from .tp_checks import dropout_case


VIRTUAL = 128           # particles per unit of the full-count runs: the detector's supported domain (`nulltest`)


@pytest.mark.slow
def test_particle_dominated_keeps_its_level_at_a_boundary_dropout_row():
    """`nulltest.particle_dominated` at the shipped threshold of a one-row family (ALPHA, 16 full-count and 32
    quarter-count seeds, `FEWER` = 4: the dropout run's in `test_tp_particle_noise`) at the null's boundary (theta = w /
    N) on the shipped path (`VIRTUAL` particles per unit, a 256-coordinate sample). The
    row is the logits' fresh-mask noise (`limit_rows`' mask-drawing limit, its RMS coefficient as `lead_over_layers`)
    plus a fixed limit term: per entry, term + residue, the residue symmetric about zero (two masks swap), so E q =
    theta + w / N + u / N^2 with the shipped cross term, O(1 / N^2) term and law. theta = w / N by Richardson on
    held-out seeds, the term along a fixed random direction. Measured on held-out seeds and inputs (data seed 1, run
    seeds from 100000): 11 of 120 at 128 per unit. Not at 64, outside the supported domain: there the loss seed's
    expansion over the logits' series moved it from 10 to 14 of 120 on that draw and this test's own draw read 10 of
    60, beyond the bound. The reason is `particle_t`'s O(1 / N^2) term: on 200 + 200 held-out seeds at 64 per unit
    u / N^2 = 4.9e-5 +- 2.7e-5 against w / N = 1.7e-3, a t shift of -27 u / N^2 over D's residue-only standard error of
    about -0.9, which halves at 128 (findings_log 2026-11-11). The bound
    is the binomial(60, ALPHA) count exceeded with probability at most 0.01 (the false-failure probability at the
    nominal level). It catches only a level several times nominal: a true level of 0.15 passes with probability 0.30."""
    from scipy.stats import binom
    from tensor_engine.tp.compare import FEWER, FEWER_SEEDS, by_tensor
    from tensor_engine.tp.nulltest import ALPHA, particle_dominated
    case, inputs = dropout_case(0)
    graph, d, rules, opt, base, tokens, targets, steps = case
    seeds, trials, held = 16, 60, 320
    n, m = seeds * trials, FEWER_SEEDS * seeds * trials

    def residues(seeds, fewer: int) -> torch.Tensor:
        out = []
        for seed in seeds:
            limit = LimitModel(graph, d, rules, opt, base, None, None, base_lr=0.02, virtual=VIRTUAL // fewer,
                               sample=256 // fewer, seed=seed)
            limit.train(tokens, targets, steps, inputs)
            (layer,) = by_tensor(limit.noise(tokens, inputs, step=steps))["W_out"]
            out.append(layer.terms[0].coef.double().flatten())
        return torch.stack(out)
    full, fewer = residues(range(n), 1), residues(range(n, n + m), FEWER)
    held_full = residues(range(n + m, n + m + held), 1)
    held_fewer = residues(range(n + m + held, n + m + 2 * held), FEWER)
    w = (FEWER ** 2 * held_full.square().mean() - held_fewer.square().mean()) / (FEWER ** 2 - FEWER)
    assert w > 0, w
    term = torch.randn(full.shape[1], generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    term *= (w / term.square().mean()).sqrt()

    def coefficients(residue: torch.Tensor) -> list:
        return (term + residue).square().mean(dim=1).sqrt().tolist()
    k = FEWER_SEEDS * seeds
    calls = sum(particle_dominated(coefficients(full[i * seeds:(i + 1) * seeds]),
                                   coefficients(fewer[i * k:(i + 1) * k]), FEWER, 1) for i in range(trials))
    bound = int(binom.isf(0.01, trials, ALPHA))
    assert calls <= bound, (calls, bound)
