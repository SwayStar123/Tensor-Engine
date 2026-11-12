"""The boundary-level calibration of the particle-noise null on the shipped path (5440 limit runs): a topic of its own,
apart from the test's power and false alarms (`test_tp_particle_noise`)."""
import pytest
import torch

from tensor_engine.tp.program import LimitModel

from .tp_checks import dropout_case


@pytest.mark.slow
def test_particle_dominated_keeps_its_level_at_a_boundary_dropout_row():
    """Boundary null theta = w/N on the shipped dropout logits, at 128 particles/unit and sample 256.
    Use 16 full-count and 32 quarter-count seeds per trial, with theta estimated on held-out seeds. The acceptance
    count is the binomial(60, ALPHA) upper 0.01 tail; passing this smoke check does not establish calibration.
    See docs/findings_log.md, 2026-11-11, for the measured bias and draw history."""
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
            limit = LimitModel(graph, d, rules, opt, base, None, None, base_lr=0.02, virtual=128 // fewer,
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
