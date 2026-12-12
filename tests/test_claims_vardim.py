"""Numerical engine checks for rectangular Gaussian initialization; these are not Lean proofs.

The public graph paths expand a scalar one to the growing input, execute an up projection,
ReLU and an independent down projection, and retain their output before a fixed readout.
Both ordinary matrices and broadcast stacks with growing heads are covered.
"""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import Graph, SGD, derive_for, parameterize
from tensor_engine import torch_ops
from tensor_engine.claims import AXIOMS_DIR, GENERATED_DIR, AREAS, axioms_lean, generated_lean
from tensor_engine.claims import vardim
from tensor_engine.parameterization import MultiplierFree
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import GrownMatrix, LimitModel
from tensor_engine.tp.series import Series
from tests import bands
from tests.cached import cache, copied


pytestmark = pytest.mark.usefixtures("one_thread")

GAUGE = MultiplierFree()


def test_registered_claims_and_generated_statements_are_current():
    assert AREAS["Vardim"] is vardim
    assert (GENERATED_DIR / "Vardim.lean").read_text() == generated_lean("Vardim")
    assert (AXIOMS_DIR / "Vardim.lean").read_text() == axioms_lean("Vardim")
    assert {c.name for c in vardim.CLAIMS} == {
        "rectangular_master_univ", "rectangular_relu_backprop", "rectangular_transpose_limit",
        "rectangular_univ_witness", "stacked_relu_backprop",
        "cdc_class_master", "cdc_channel_factorization", "cdc_expansion_witness",
        "cdc_class_universality", "cdc_iid_law", "cdc_gaussian_kernel", "cdc_channel_witness",
        "cdc_master_commensurate", "cdc_zdot_identification",
        "cdc_plus_zdot_identification", "cdc_plus_zdot_derivative",
        "cdc_plus_master_commensurate",
        "cdc_moment_feedback_witness", "cdc_silu_universality_witness", "cdc_master_real_ratios",
        "cdc_plus_master_real_ratios", "cdc_plus_real_ratio_witness",
        "vardim_forward_rate", "vardim_complete_of_summable", "vardim_as_of_summable", "vardim_as_balanced_profiles",
        "vardim_gaussian_forward_rate", "vardim_gaussian_as_of_summable", "vardim_balanced_rate",
        "vardim_balanced_complete", "vardim_balanced_as_of_summable", "vardim_feedback_balanced_rate",
        "vardim_feedback_as_of_summable", "vardim_feedback_as_balanced_profiles", "vardim_feedback_as_of_ratio",
        "vardim_feedback_balanced_witness", "vardim_slow_min_not_as",
        "vardim_unbalanced_transpose_not_prob",
        "localize_moment_feedback", "local_feedback_master_real_ratios", "rms_norm_layer_norm_real_ratios",
        "uniform_tight_empirical_abs_power",
        "cdc_bplike_plus_master_real_ratios", "cdc_bplike_plus_witness",
        "vardim_feedback_initial_balanced_rate", "vardim_feedback_initial_as_of_summable",
        "vardim_feedback_initial_as_balanced_profiles", "vardim_feedback_initial_as_of_ratio",
        "vardim_feedback_initial_bplike_law", "vardim_feedback_initial_witness",
        "vardim_shared_innovations_as", "vardim_gaussian_shared_innovations_as", "vardim_shared_vs_product",
        "vardim_shared_feedback_as", "vardim_shared_feedback_witness",
        "vardim_shared_innovations_rate", "vardim_borel_forward_rate", "vardim_borel_as_of_summable",
        "vardim_borel_gaussian_forward_rate", "vardim_borel_step_witness", "vardim_borel_gaussian_witness",
        "vardim_shared_step_witness",
        "vardim_borel_local_rate", "vardim_borel_balanced_rate", "vardim_borel_balanced_as_of_summable",
        "vardim_borel_ratio_tendsto", "vardim_borel_reallimit_continuous", "vardim_borel_witness",
        "vardim_borel_gaussian_as_of_summable", "vardim_controlled_as_poly_profiles", "vardim_feedback_forward_rate",
        "vardim_companion_identify", "vardim_stein_direct_necessity", "vardim_stein_monomial_necessity",
        "vardim_counterexample_6a", "vardim_counterexample_6b", "vardim_counterexample_76",
        "vardim_transpose_spike_degree", "vardim_transpose_refocus",
    }


@pytest.mark.parametrize("n,m", [(3, 13), (19, 13), (52, 13)])
def test_transpose_reuse_exact_mse_for_unrelated_dimensions(n, m):
    errors = []
    trials = 512
    for seed in (0, 11, 29):
        weights = torch.randn(trials, n, m, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        hidden = weights @ torch.ones(m, dtype=torch.float64) / math.sqrt(m)
        output = (weights.transpose(1, 2) @ hidden.unsqueeze(-1)).squeeze(-1) / math.sqrt(m)
        errors.extend((output.mean(-1) - n / m).square().tolist())
    # mean(z) = chi²(n)/m. Var((mean(z)-n/m)²) = (8n²+48n)/m⁴.
    tolerance = bands.gaussian_mean(len(errors), math.sqrt((8 * n * n + 48 * n) / m ** 4))
    assert sum(errors) / len(errors) == pytest.approx(2 * n / m ** 2, abs=tolerance)


def test_nonconstant_rectangular_rademacher_transpose_witness():
    m, d, trials = 64, 4, 128
    errors = []
    for seed in (0, 11, 29):
        weights = (2 * torch.randint(0, 2, (trials, d * m, m),
                                   generator=torch.Generator().manual_seed(seed)) - 1).to(torch.float64)
        hidden = weights @ torch.ones(m, dtype=torch.float64) / math.sqrt(m)
        output = (weights.transpose(1, 2) @ hidden.unsqueeze(-1)).squeeze(-1) / math.sqrt(m)
        assert hidden.var() > 0.5
        errors.extend((output.mean(-1) - d).tolist())
    tolerance = bands.gaussian_mean(len(errors), math.sqrt(2 * d * (m - 1) / m ** 2))
    assert sum(errors) / len(errors) == pytest.approx(0, abs=tolerance)


@copied
def _graph(expansion=None, *, heads=None, head_dim=None):
    graph = Graph()
    width = graph.dim("width", width=1)
    scalar = graph.dim("scalar")
    classes = graph.dim("classes")
    ones = graph.expand(graph.input("x", scalar, encoding="dense"), (width,), "ones", new=())
    base = {"width": 8, "scalar": 1, "classes": 2}
    if expansion is not None:
        hidden = graph.dim("hidden", width=1)
        base["hidden"] = expansion * base["width"]
        pre = graph.linear(ones, hidden, "up")
    else:
        group, member_out = graph.dim("heads", width=1), graph.dim("head_dim")
        base.update(heads=heads, head_dim=head_dim)
        pre = graph.grouped(ones, group, member_out, "up")
    post = graph.act(pre, "relu", name="relu")
    out = graph.linear(post, width, "down")
    graph.loss(graph.linear(out, classes, "readout"))
    derivation = derive_for(graph, SGD)
    return graph, base, derivation, parameterize(derivation, SGD, GAUGE)


CASES = [pytest.param({"expansion": d}, id=f"mlp-{d}") for d in (1, 2, 4, 7)] + [
    pytest.param({"heads": h, "head_dim": d}, id=f"heads-{h}-dim-{d}")
    # heads=8 is exactly CDC.Backprop.Stacked (H=input width); the others are supplementary numeric coverage.
    for h, d in ((2, 3), (4, 4), (4, 8), (8, 4))
]


@pytest.mark.parametrize("case", CASES)
def test_rectangular_graph_fanin_and_dimension_ratios(case):
    graph, base, derivation, rules = _graph(**case)
    virtual = 3
    limit = LimitModel(graph, derivation, rules, SGD, base, virtual=virtual, sample=16)
    finite = GraphModel(graph, derivation, rules, Shape(base, {"width": virtual}, {}))
    hidden_base = base.get("hidden", base.get("heads", 1) * base.get("head_dim", 1))
    ratio = hidden_base / base["width"]
    for name, expected_ratio in (("up", ratio), ("down", 1 / ratio)):
        matrix = limit.params[f"{name}__0"]
        assert isinstance(matrix, GrownMatrix)
        result = derivation.params[name]
        multiplier = GAUGE.multiplier(result)
        assert rules[name].multiplier == multiplier
        assert rules[name].init_std == result.sigma - multiplier
        assert matrix.scale.coef == pytest.approx(1)
        assert matrix.scale.exp == 0
        assert matrix.gauss.rho == pytest.approx(expected_ratio)
        assert matrix.c_out / matrix.c_in == pytest.approx(expected_ratio)
        op = graph.tensors[name].producer
        fanin = math.prod(finite.shape.size(graph, d.name) for d in op.param.in_dims)
        assert finite.weight_std(op) == pytest.approx(1 / math.sqrt(fanin))
    if "heads" in base:
        up = limit.params["up__0"]
        assert up.members == base["heads"] * virtual
        assert up.c_out == up.members * base["head_dim"]
        assert finite.params["up__0"].shape == (up.members, base["head_dim"], up.c_in)


@cache
def _relu_measurements(expansion=None, *, heads=None, head_dim=None):
    """Per-seed output and cotangent energies from one TP and one finite model at each seed."""
    graph, base, derivation, rules = _graph(expansion, heads=heads, head_dim=head_dim)
    virtual, seeds = 128, (0, 11, 29, 47, 71, 101)
    n_out = base["width"] * virtual
    n_hidden = (base["hidden"] if "hidden" in base else base["heads"] * base["head_dim"]) * virtual
    expansion = n_hidden / n_out
    tokens = torch.zeros(1, 1, dtype=torch.long)
    inputs = {"x": torch.ones(1, 1, 1, dtype=torch.float64)}
    forward, backward = [], []
    for seed in seeds:
        limit = LimitModel(graph, derivation, rules, SGD, base, virtual=virtual, sample=16, seed=seed)
        values = limit.forward(tokens, inputs=inputs)
        output = values[("down", 0)]
        assert set(output.value.terms) == {0}
        limit_energy = output.value.coef(0).square().mean().item()
        up, down = limit.params["up__0"], limit.params["down__0"]
        assert isinstance(up, GrownMatrix) and isinstance(down, GrownMatrix)
        assert up.gauss.rho == pytest.approx(expansion)
        assert down.gauss.rho == pytest.approx(1 / expansion)
        # Seed the actual tape at the MLP output: the objective is sum(y), before the readout.
        limit.tape.backward([(output, Series.of(torch.ones(output.shape, dtype=torch.float64)))])
        cotangent = values[("relu", 0)].grad
        assert cotangent is not None
        assert set(cotangent.terms) == {0}
        limit_grad_energy = cotangent.coef(0).square().mean().item()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            finite = GraphModel(graph, derivation, rules, Shape(base, {"width": virtual}, {})).double()
        logits, recorded = finite(tokens, inputs=inputs, record=True, retain_grad=True)
        del logits
        with torch.no_grad():
            up_weight = finite.params["up__0"].reshape(n_hidden, n_out)
            down_weight = finite.params["down__0"].reshape(n_out, n_hidden)
            direct = down_weight @ torch.relu(up_weight @ torch.ones(n_out, dtype=torch.float64))
            torch.testing.assert_close(recorded["down"][0].reshape(-1), direct, rtol=1e-12, atol=1e-12)
            expected = down_weight.T @ torch.ones(n_out, dtype=torch.float64)
        recorded["down"][0].sum().backward()
        actual = recorded["relu"][0].grad
        assert actual is not None
        torch.testing.assert_close(actual.reshape(-1), expected, rtol=1e-12, atol=1e-12)
        forward.append((direct.square().mean().item(), limit_energy))
        backward.append((actual.square().mean().item(), limit_grad_energy))
        del finite, recorded, up_weight, down_weight
    return n_out, n_hidden, forward, backward


@pytest.mark.parametrize("case", CASES)
def test_rectangular_relu_energy_matches_tp_and_executed_graph(case):
    n_out, n_hidden, energies, _ = _relu_measurements(**case)
    finite_energies, limit_energies = zip(*energies)
    # If A = mean(relu(N(0,1))²), E A = 1/2 and Var A = 5/(4 n_hidden).
    # Conditional output energy is A * chi²(n_out)/n_out, with an independent chi².
    variance = 1 / (2 * n_out) + 5 / (4 * n_hidden) + 5 / (2 * n_out * n_hidden)
    tolerance = bands.gaussian_mean(len(energies), math.sqrt(variance), tests=2)
    assert sum(finite_energies) / len(energies) == pytest.approx(0.5, abs=tolerance)
    assert sum(limit_energies) / len(energies) == pytest.approx(0.5, abs=tolerance)


@pytest.mark.parametrize("case", CASES)
def test_rectangular_relu_down_transpose_cotangent_matches_vardim(case):
    """CDC.Backprop: the ReLU-output cotangent of sum(y) is Bᵀ1, with energy 1/expansion."""
    n_out, n_hidden, _, energies = _relu_measurements(**case)
    finite_energies, limit_energies = zip(*energies)
    expansion = n_hidden / n_out
    # B has entry variance 1/n_hidden; Bᵀ1 has independent N(0, 1/expansion) entries.
    variance = 2 / (expansion ** 2 * n_hidden)
    tolerance = bands.gaussian_mean(len(energies), math.sqrt(variance), tests=2)
    assert sum(finite_energies) / len(energies) == pytest.approx(1 / expansion, abs=tolerance)
    assert sum(limit_energies) / len(energies) == pytest.approx(1 / expansion, abs=tolerance)


@pytest.mark.parametrize("d", [2, 4])
def test_nonlinear_silu_rademacher_transpose_witness(d):
    """The shipped SiLU in Uᵀ SiLU(U1/√m)/√m has mean d/2."""
    m, trials = 64, 128
    means = []
    for seed in (0, 11, 29):
        weights = (2 * torch.randint(0, 2, (trials, d * m, m),
                                   generator=torch.Generator().manual_seed(seed)) - 1).to(torch.float64)
        hidden = weights @ torch.ones(m, dtype=torch.float64) / math.sqrt(m)
        activated = torch_ops.act(hidden, "silu")
        output = (weights.transpose(1, 2) @ activated.unsqueeze(-1)).squeeze(-1) / math.sqrt(m)
        means.extend(output.mean(-1).tolist())
    # Symmetry gives E[Z SiLU(Z)]=1/2 even at finite m. E[Z⁴]≤3 bounds Var(mean)≤3d/m.
    tolerance = bands.gaussian_mean(len(means), math.sqrt(3 * d / m))
    assert sum(means) / len(means) == pytest.approx(d / 2, abs=tolerance)
