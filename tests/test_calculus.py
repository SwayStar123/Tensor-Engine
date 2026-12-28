"""Optimizer calculus: rules of any optimizer from its gradient transform, against Qiu et al. 2025 Table 1."""
import dataclasses
import itertools
import re
from fractions import Fraction

import pytest

from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.assumptions import (ATTAINED_STEP_MAGNITUDE, BACKWARD_ALIGNMENT, ExactRank,
                                       CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, RANDOM_BACKWARD_INDEPENDENCE,
                                       TRAINED_RANDOM_BACKWARD_INDEPENDENCE,
                                       READOUT_COHERENCE, SUMMED_BACKWARD_NONCANCELLATION, TESTED_USE_NONCANCELLATION,
                                       FIXED_ID_LAW, UPDATE_INPUT_ALIGNMENT, Structure, VANISHING_Z_DOT,
                                       RANK_STABLE_LIMIT, declared_positions)
from tensor_engine.claims import CLAIMS
from tensor_engine.calculus import (check_betas, executed_transforms, Elementwise, ADAM, ADAM_MINI, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Identity,
                                   Grafted, Kronecker, Momentum, Orthogonal, Rotated, Transform, step_degree)
from tensor_engine.dual import DUAL
from tensor_engine.exponents import ONE
from tensor_engine.solve import BROADCAST_MEAN_PREFIX
from tensor_engine.param_geometry import ParamGeometry, param_geometry
from tensor_engine.claims.core import beta_hypotheses
from tensor_engine.relative import Relative
from tensor_engine.update_norms import ADAFACTOR, Clipped, PostSecondMoment, SignOrthogonal, UnitRMS
from tensor_engine.filter_transforms import AdEMAMix, Corrected

from tensor_engine.model_zoo.models import deep_transformer, mlp
from tests import references as ref

pytestmark = pytest.mark.usefixtures("one_thread")


n = lambda p: Mono.of(width=p)  # noqa: E731
MATRICES = ("W_in", "W_h1", "W_out")


def test_chains_give_the_classic_closed_forms():
    """The rules the hand-written SGD / Adam / Muon classes encoded, now derived by chains (muP gauge,
    multiplier 1): Adam lr = mu, eps = grad; SGD lr = mu - grad; Muon (matrices) lr = mu + max(fi, fo)/2
    with Adam for vectors; Lion as Adam with no eps anywhere. grad is the one each coefficient is sized at: SGD's
    the run's peak (`ParamResult.grad_peak`), eps the run's smallest reading (`ParamResult.eps_gradient`)."""
    for graph in (mlp(), deep_transformer()):
        for opt in (SGD, ADAM, MUON, LION):
            d = derive_for(graph, opt, init_independent_of=("depth",))
            rules = parameterize(d, opt)
            for name, r in d.params.items():
                fi, fo, matrix = r.param.fan_in, r.param.fan_out, r.param.is_matrix
                peak, small = r.grad if r.grad_peak is None else r.grad_peak, r.eps_gradient or r.grad
                lr = {"sgd": r.mu - peak, "adam": r.mu, "lion": r.mu,
                      "muon": r.mu + fi.max(fo) / 2 if matrix else r.mu}[opt.name]
                eps = {"sgd": None, "adam": small, "lion": None,
                       "muon": small + (fi + fo) / 2 if matrix else small}[opt.name]
                assert rules[name].lr == lr, (opt.name, name)
                assert rules[name].eps == eps, (opt.name, name)


def test_every_damped_transform_states_its_below_damping_degree():
    """The transient rule belongs to the transform, including wrappers; Chain resolves matrices and vectors."""
    from tensor_engine.calculus import Elementwise, Grafted
    from tensor_engine.update_norms import UnitRMS

    damped = (
        (Elementwise(), 1),
        (Elementwise(power=2), 1),
        (ADAFACTOR.transform, 1),
        (ADAM_MINI.transform, 1),
        (Orthogonal(), 1),
        (Kronecker(), 1),
        (Rotated(), 1),
        (Grafted(Identity(), Orthogonal()), 1),
        (Grafted(Elementwise(), Orthogonal()), 0),
        (UnitRMS(Orthogonal(), by="shape"), 1),
        (UnitRMS(Orthogonal(), by="actual"), 0),
    )
    probe = Mono.of(gradient=1)
    for transform, degree in damped:
        assert transform.eps(probe, Mono(), Mono()) is not None
        assert transform.below_damping_degree() == degree, transform
    for transform in (Identity(), Elementwise(damped=False)):
        assert transform.eps(probe, Mono(), Mono()) is None
        assert transform.below_damping_degree() is None

    assert Grafted(Identity(), Identity()).below_damping_degree() is None
    assert Grafted(Elementwise(damped=False), SignOrthogonal()).below_damping_degree() is None

    graph = mlp()
    geometry = param_geometry(graph)
    chain = Chain(UnitRMS(Orthogonal(), by="actual"))
    assert chain.below_damping_degree(graph.params["W_h1"], geometry["W_h1"]) == 0
    assert chain.below_damping_degree(graph.params["b_h1"], geometry["b_h1"]) == 1


def test_soap_spread_interpolates_from_the_rank_one_rule_to_adams():
    """Endpoints from the paper (`QIU_WIDTH`): spread 0 its SOAP cell, spread 1 Adam's. In between, the linear blend of
    the two cells and per-side spreads acting through their mean are the engine's own behaviour."""
    graph = mlp(biases=False)
    adam = parameterize(derive_for(graph, ADAM), ADAM)
    soap, adam_claim = (ref.QIU_WIDTH[name][("hidden", "lr")] for name in ("SOAP_BOTH", "ADAM"))

    def blend(spread):
        return soap * (1 - spread) + adam_claim * spread

    for spread in (Fraction(0), Fraction(2, 3), Fraction(1)):
        opt = Chain(Rotated(True, True, rank="one", spread=spread), "soap")
        rules = parameterize(derive_for(graph, opt), opt)
        assert rules["W_h1"].lr == blend(spread), (spread, rules["W_h1"].lr)
        if spread == 1:
            for w in MATRICES:
                assert (rules[w].lr, rules[w].eps) == (adam[w].lr, adam[w].eps), w
    sides = Chain(Rotated(True, True, rank="one", spread=(Fraction(3, 4), Fraction(1, 4))), "soap")
    rules = parameterize(derive_for(graph, sides), sides)
    assert rules["W_h1"].lr == blend((Fraction(3, 4) + Fraction(1, 4)) / 2)


def test_rank_one_orthogonal_keeps_muons_lr():
    """A rank-one orthogonalised update (one unit singular value) has smaller entries but is aligned,
    so the stored update size moves with it: the lr is sqrt(fan_out / fan_in) either way."""
    one = Chain(Orthogonal(rank="one"), "muon_rank_one")
    graph = mlp(biases=False)
    full, rank_one = (parameterize(derive_for(graph, o), o) for o in (MUON, one))
    for w in MATRICES:
        assert full[w].lr == rank_one[w].lr, (w, full[w].lr, rank_one[w].lr)


def test_keeps_sign_settings_that_would_flip_a_sign_are_refused():
    """`Transform.keeps_sign` rests on positive factors: UnitRMS's gamma and AdEMAMix's alpha (its first numerator is
    (1 + alpha (1 - beta3)) g) cannot be negative, nor Balanced's relative threshold tau (`keeps_sign` is tau == 0)
    (the executed declarations: `tests/step_constants_cases.py`)."""
    from tensor_engine.update_norms import Balanced, UnitRMS
    for bad in (lambda: UnitRMS(gamma=0.0), lambda: UnitRMS(gamma=-0.2), lambda: AdEMAMix(alpha=-1.0),
                lambda: Balanced(tau=-0.1)):
        with pytest.raises(ValueError):
            bad()
    assert AdEMAMix(alpha=0.0).keeps_sign and UnitRMS(gamma=0.2).keeps_sign and Balanced(tau=0.0).keeps_sign


ONE_BLOCK = (Mono(), Mono())
MLP_ROLES = {"input": "W_in", "hidden": "W_h1", "output": "W_out"}
QIU_OPTIMIZERS = {
    "SGD": SGD, "ADAM": ADAM, "MUON": MUON,
    "SHAMPOO_QUARTER": Chain(Kronecker("1/4", "1/4", rank="one")), "SHAMPOO_HALF": Chain(Kronecker("1/2", "1/2", rank="one")),
    "SOAP_BOTH": Chain(Rotated(True, True, rank="one")),
    "SOAP_LEFT": Chain(Rotated(True, False, rank="one"), "soap_left"),
    "SHAMPOO_QUARTER_BLOCKED": Chain(Kronecker("1/4", "1/4", block=ONE_BLOCK, rank="one")),
    "SHAMPOO_HALF_BLOCKED": Chain(Kronecker("1/2", "1/2", block=ONE_BLOCK, rank="one")),
    "SOAP_BOTH_BLOCKED": Chain(Rotated(True, True, block=ONE_BLOCK, rank="one")),
}


@pytest.mark.parametrize("name", sorted(ref.QIU_WIDTH))
def test_width_rules_match_qiu_et_al_table(name):
    """Qiu et al.'s lr and eps per layer (`QIU_WIDTH`); SGD has no eps."""
    opt = QIU_OPTIMIZERS[name]
    rules = parameterize(derive_for(mlp(biases=False), opt), opt)
    claims = ref.QIU_WIDTH[name]
    for role, w in MLP_ROLES.items():
        for quantity in ("lr", "eps"):
            assert getattr(rules[w], quantity) == claims.get((role, quantity)), (name, role, quantity)


def test_depth_rules_match_qiu_et_al_appendix_c():
    """The depth part of lr and eps of every block weight (`QIU_DEPTH`)."""
    graph = deep_transformer()
    for name in dict.fromkeys(optimizer for optimizer, _ in ref.QIU_DEPTH):
        opt = QIU_OPTIMIZERS[name]
        rules = parameterize(derive_for(graph, opt, init_independent_of=("depth",)), opt)
        for w in ("W_q", "W_up", "W_down"):
            for quantity in ("lr", "eps"):
                assert getattr(rules[w], quantity).get("depth") == ref.QIU_DEPTH[(name, quantity)].get("depth"), (
                    name, w, quantity)


def test_optimizers_outside_the_paper_follow_their_transform_against_adam():
    """No paper cell: all three have Adam's lr; eps is Adam's (Adam-mini), none (undamped Lion), or Adam's times the
    power of g it is added to (Adafactor, g^2)."""
    graph = mlp(biases=False)
    adam, lion, mini, adafactor = (parameterize(derive_for(graph, o), o) for o in (ADAM, LION, ADAM_MINI, ADAFACTOR))
    for w in MATRICES:
        assert lion[w].lr == mini[w].lr == adafactor[w].lr == adam[w].lr, w
        assert lion[w].eps is None
        assert mini[w].eps == adam[w].eps, w
        assert adafactor[w].eps == adam[w].eps * ADAFACTOR.transform.inner.power, w


def test_normalising_is_derived_from_the_transform():
    assert all(o.transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient") != 0 for o in (SGD, SHAMPOO2))
    assert all(o.transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient") == 0
               for o in (ADAM, LION, MUON, SHAMPOO, SOAP, ADAFACTOR, ADAM_MINI))


def test_full_rank_shampoo_and_soap_are_orthogonalisation():
    """With many positions per batch (full-rank gradients) Shampoo(1/4, 1/4) and two-sided SOAP both
    normalise every singular value: they have Muon's learning rates, and on a sphere HyperP's
    width-independent relative step for hidden matrices (rank one they would need n^-1/2)."""
    from tensor_engine import Sphere
    muon = parameterize(derive_for(deep_transformer(), MUON, init_independent_of=("depth",)), MUON)
    for t in (Kronecker("1/4", "1/4", rank="full"), Rotated(True, True, rank="full")):
        opt = Chain(t)
        rules = parameterize(derive_for(deep_transformer(), opt, init_independent_of=("depth",)), opt)
        for w in ("embed", "W_q", "W_down", "unembed"):
            assert rules[w].lr == muon[w].lr, (t, w)
        sphere = Sphere(opt)
        on_sphere = parameterize(derive_for(deep_transformer(), sphere, init_independent_of=("depth",)), sphere)
        assert on_sphere["W_q"].lr.get("width") == 0


def test_grafting_mixed_component_dampings_shares_the_smaller():
    """One optimizer-group eps over components whose eps exponents differ (sqrt(v)'s against L's, or against SOAP's
    rotated sqrt(v) of the same grade) tracks the smaller on every ray, under the stated `SHARED_DAMPING`; equal
    exponents (Adam's against Adam-mini's rows) state nothing."""
    from tensor_engine.calculus import SHARED_DAMPING, Elementwise, Grafted
    opt = Chain(Grafted(Elementwise(), Kronecker("1/4", "1/4")))
    rules = parameterize(derive_for(mlp(biases=False), opt), opt)
    assert SHARED_DAMPING in opt.transform.assumes and rules["W_h1"].eps is not None
    assert SHARED_DAMPING in Grafted(Elementwise(), Rotated()).assumes
    assert SHARED_DAMPING not in Grafted(Elementwise(), Elementwise(moment="rows")).assumes
    assert SHARED_DAMPING not in Grafted(Elementwise(), Elementwise()).assumes


def _tiny_setup(optimizer):
    graph = deep_transformer(modern=True)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    return graph, d, parameterize(d, optimizer)


def _tiny_model(graph, d, rules):
    import torch

    from tensor_engine.torch_model import GraphModel, Shape

    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    torch.manual_seed(0)
    return GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))


def _train(model, opt, steps=5):
    import torch

    from tensor_engine.torch_model import loss_fn

    torch.manual_seed(1)
    for _ in range(steps):
        tokens = torch.randint(0, 32, (4, 16))
        opt.zero_grad()
        loss_fn(model(tokens)[0], tokens).backward()
        opt.step()


@pytest.mark.parametrize("chain", [SOAP, SHAMPOO, LION, SGD])
def test_engine_optimizer_runs_every_chain_as_its_transform_on_free_groups(chain):
    """The groups derived from a descriptor (`param_groups(optimizer=...)`) run the same steps as hand-built free
    groups naming the transform (matrices its transform, vectors its vector rule). This took over the check that
    `EngineOptimizer(sphere=False)` equals the removed ChainOptimizer (which ran exactly those hand-built groups):
    the equality itself is redundant now that one side is gone, and the behaviour dump's `engine * settings` blocks
    still hold the values ChainOptimizer produced."""
    import torch

    from tensor_engine.calculus import transform_named
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    graph, d, rules = _tiny_setup(chain)
    a = _tiny_model(graph, d, rules)
    b = _tiny_model(graph, d, rules)
    ga = param_groups(a, 1e-3, 1e-8, optimizer=chain, base_betas=(0.9, 0.99))
    gb = [{key: g[key] for key in ("params", "name", "lr", "betas", "eps", "weight_decay") if key in g}   # its scalars
          for g in param_groups(b, 1e-3, 1e-8, optimizer=chain, base_betas=(0.9, 0.99))]
    transform = transform_named(chain.transform.name)
    for g in gb:
        name = g["name"].rsplit("__", 1)[0]
        g["optimizer"] = Chain(transform)
        g["transform"] = transform if g["params"][0].dim() > 1 else transform.vectors()
        g["out_ndim"] = len(graph.params[name].out_dims)
        g.setdefault("eps", 1e-8)
    _train(a, EngineOptimizer(ga))
    _train(b, EngineOptimizer(gb))
    for (name, p), q in zip(a.params.items(), b.params.values()):
        assert torch.allclose(p, q, atol=1e-6), name


def test_soap_rank_one_step_needs_a_damping_above_the_arithmetic_noise():
    """SOAP's rank-one step u v^T (claims.ROTATED_DAMPING: Frobenius ||G|| / (||G|| + eps) <= 1) holds for any eps > 0
    in exact arithmetic, but a float32 gradient a b^T is rank one only to ~1e-7 relative and the float32 rotation adds
    ~1e-7 ||G||_F per coordinate. Adam in the rotated basis makes every noise coordinate above eps O(1) or larger, so
    the step needs eps / ||G||_F well above float32's unit roundoff (findings 2026-10-02, `validate.BASE_EPS`)."""
    import torch

    from tensor_engine.calculus import transform_named

    gen = torch.Generator().manual_seed(3)
    a, b = torch.randn(128, generator=gen), torch.randn(96, generator=gen).clamp_min(0)     # relu-like input
    for dtype in (torch.float32, torch.float64):
        G = torch.outer(a.to(dtype), b.to(dtype))       # rounded in dtype: rank one only to its unit roundoff
        frob = G.norm().item()
        exact = transform_named("soap").execute(G, {}, 1, (0.9, 0.99), 1e-4 * frob)
        assert abs(exact.norm().item() - 1) < 1e-3, dtype
        assert torch.linalg.matrix_rank(exact.double(), rtol=1e-3) == 1, dtype
        tiny = transform_named("soap").execute(G, {}, 1, (0.9, 0.99), 1e-13 * frob).norm().item()
        assert (tiny > 10) if dtype == torch.float32 else (abs(tiny - 1) < 1e-2), (dtype, tiny)


def test_soap_second_moment_stays_with_the_eigenvalue_rank_when_the_basis_turns():
    """The documented convention (`calculus.Rotated.execute`): at a basis refresh the second moment is kept as it is in the new
    basis, so slot k continues the k-th smallest eigenvalue's direction (eigh's order), with no transport of v. Pinned on
    a step after a basis change; a diagonal-preserving transport of v (|Q_new^T Q_old|^2) gives a different update, so
    changing the convention is deliberate: update this test and the docstring."""
    import torch

    from tensor_engine.calculus import transform_named

    b1, b2, eps = 0.9, 0.5, 1e-8
    gen = torch.Generator(device="cpu").manual_seed(0)
    g1, g2 = (torch.randn(4, 3, generator=gen, dtype=torch.float64) for _ in range(2))
    state = {}
    transform_named("soap", every=1).execute(g1, state, 1, (b1, b2), eps)
    old_l, old_r, old_v = state["QL"].clone(), state["QR"].clone(), state["v"].clone()
    u2 = transform_named("soap", every=1).execute(g2, state, 2, (b1, b2), eps)

    left = b2 * (1 - b2) * g1 @ g1.T + (1 - b2) * g2 @ g2.T
    right = b2 * (1 - b2) * g1.T @ g1 + (1 - b2) * g2.T @ g2
    ql = torch.linalg.eigh(left + eps * torch.eye(4, dtype=torch.float64))[1]
    qr = torch.linalg.eigh(right + eps * torch.eye(3, dtype=torch.float64))[1]
    assert (ql.T @ old_l).abs().diagonal().min() < 0.99 and (qr.T @ old_r).abs().diagonal().min() < 0.99   # it turned

    def update(v_before):
        rotated = ql.T @ g2 @ qr
        v = b2 * v_before + (1 - b2) * rotated ** 2
        m = ql.T @ ((b1 * (1 - b1) * g1 + (1 - b1) * g2) / (1 - b1 ** 2)) @ qr
        return ql @ (m / ((v / (1 - b2 ** 2)).sqrt() + eps)) @ qr.T

    assert torch.allclose(u2, update(old_v), rtol=1e-10, atol=1e-12)
    transported = update((ql.T @ old_l) ** 2 @ old_v @ ((qr.T @ old_r) ** 2).T)
    assert (u2 - transported).norm() > 1e-2 * transported.norm()


def test_soap_on_the_sphere_keeps_the_radius():
    from tensor_engine.calculus import Sphere
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    opt = Sphere(SOAP, edge=ADAM)
    model = _tiny_model(*_tiny_setup(opt))
    groups = param_groups(model, 1e-2, 1e-8, optimizer=opt, base_betas=(0.9, 0.99))
    radius = {g["name"]: g["params"][0].norm().item() for g in groups if g["sphere"]}
    _train(model, EngineOptimizer(groups))
    assert {g["transform"] for g in groups if g["sphere"]} >= {Rotated(rank="full")}
    for g in groups:
        if g["sphere"]:
            assert g["params"][0].norm().item() == pytest.approx(radius[g["name"]], rel=1e-4), g["name"]


def test_execution_reads_the_transform_from_the_descriptor():
    """Shampoo^2 executes with its own exponents (1/2, 1/2), not Shampoo's defaults; Lion's vectors take
    sign steps (the chain's vector rule), not Adam's."""
    from tensor_engine.calculus import Elementwise, Sphere
    from tensor_engine.torch_optim import update_config
    from tensor_engine.model_zoo.models import mlp

    graph = mlp()
    w, b = graph.params["W_h1"], graph.params["b_h1"]
    geometry = param_geometry(graph)
    assert update_config(Sphere(ADAM), w, geometry["W_h1"])["transform"] == Elementwise()
    assert update_config(ADAM, w, geometry["W_h1"])["transform"] == Elementwise()
    assert update_config(SHAMPOO2, w, geometry["W_h1"])["transform"] == Kronecker("1/2", "1/2", rank="full")
    assert update_config(SHAMPOO, w, geometry["W_h1"])["transform"] == Kronecker("1/4", "1/4", rank="full")
    assert update_config(LION, b, geometry["b_h1"])["transform"] == Elementwise(damped=False)
    assert update_config(ADAM, b, geometry["b_h1"])["transform"] == Elementwise()
    assert update_config(SGD, b, geometry["b_h1"])["transform"] == Identity()
    assert update_config(MUON, b, geometry["b_h1"])["transform"] == Elementwise(memory_class="fixed")
    assert update_config(ADAFACTOR, w, geometry["W_h1"])["transform"] == ADAFACTOR.transform
    assert update_config(ADAM_MINI, w, geometry["W_h1"])["transform"] == Elementwise(moment="rows")
    with pytest.raises(UnsupportedMeasurementError, match="no torch execution"):
        update_config(Chain(Kronecker(block=(Mono(), Mono()))), w, geometry["W_h1"])


def test_every_transform_states_its_vector_rule():
    """Each transform says what its vectors run (no default): SGD -> SGD, the elementwise family -> itself
    (Adafactor keeps its eps1 on g^2, power 2), Muon / Shampoo / SOAP -> Adam, a graft -> its norm's."""
    from tensor_engine.calculus import Elementwise, Grafted
    adam = Elementwise()
    assert SGD.vectors == Identity() and ADAM.vectors == adam and LION.vectors == Elementwise(damped=False)
    assert ADAFACTOR.vectors == Clipped(Elementwise(power=2, moment="factored"), 1.0)
    assert ADAM_MINI.vectors == Elementwise(moment="block")
    assert MUON.vectors == Elementwise(memory_class="fixed")
    assert SHAMPOO.vectors == SOAP.vectors == adam
    assert Grafted(Identity(), Kronecker()).vectors() == Identity()
    rules = parameterize(derive_for(mlp(), ADAFACTOR), ADAFACTOR)
    assert rules["b_h1"].eps == parameterize(derive_for(mlp(), ADAM), ADAM)["b_h1"].eps * 2


def test_sphere_vectors_follow_the_inner_optimizers_vector_rule():
    """Sphere(SGD) / Sphere(LION) vectors run SGD / sign steps, unconstrained (they had Adam's rules)."""
    from tensor_engine import Sphere
    for inner in (SGD, LION, ADAM, MUON):
        sphere = Sphere(inner)
        free = parameterize(derive_for(mlp(), inner), inner)
        on = parameterize(derive_for(mlp(), sphere), sphere)
        graph = mlp()
        geometry = param_geometry(graph)
        for name, p in graph.params.items():
            if not p.is_matrix:
                assert sphere.transform_for(p, geometry[name]) == inner.vectors
                assert sphere.manifold_for(p, geometry[name]) is None
                assert (on[name].lr, on[name].eps, on[name].weight_decay) == \
                    (free[name].lr, free[name].eps, free[name].weight_decay), (inner.name, name)


def test_executability_is_the_transforms_own_answer():
    from tensor_engine.calculus import Elementwise, Grafted, Rotated
    from tensor_engine.linear_filter import Filter
    one = Mono()
    assert Elementwise(power=2, moment="factored").executable and not Kronecker(block=(one, one)).executable
    assert not Rotated(True, False, rank="one").executable and Grafted(Elementwise(), Kronecker()).executable
    assert Kronecker(block=(one, one)).momentum_filter((0.9, 0.99)) == Filter.ema(0.9)     # declared: sde reads it
    assert Kronecker("1/2", "1/4").transposed() == Kronecker("1/4", "1/2")


def test_transforms_state_their_assumptions_and_derive_for_reports_them():
    """Orthogonal assumes a flat singular spectrum over its rank; derive_for reports the assumptions of the
    transforms its trained parameters run, once each."""
    from tensor_engine import Sphere
    from tensor_engine.assumptions import BROAD_PREMISE_EXPORT, DENSE_GRADIENT_SUPPORT
    from tensor_engine.calculus import (EIGENBASIS_DIAGONAL_GRADIENT, FACTORED_SECOND_MOMENT, SPECTRUM_SIZED_EPS,
                                        FLAT_SPECTRUM, FULL_RANK_GRADIENT, ORTHOGONAL_INPUT_CAPTURE,
                                        POST_FILTER_NORMALISATION_MEMORY,
                                        NONZERO_SIGN_ARGUMENTS, RANK_ONE_GRADIENT, SHARED_DAMPING,
                                        UNCERTIFIED_INPUT_CAPTURE, Elementwise, Grafted)
    from tensor_engine.newton_schulz import orthogonal_saturated_branch
    orthogonal = (FLAT_SPECTRUM, orthogonal_saturated_branch(), ORTHOGONAL_INPUT_CAPTURE)
    assert Orthogonal().assumes == orthogonal
    assert Elementwise().assumes == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,)
    assert Elementwise(power=2).assumes == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,)
    with pytest.raises(ValueError, match="no damping to place"):
        Elementwise(power=2, damped=False)
    assert Elementwise(damped=False).assumes == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, NONZERO_SIGN_ARGUMENTS)
    # one eps on sqrt(v) and ||M||_F; Adam's norm pins the flat step's entries, so its rank is a premise
    assert Grafted(Elementwise(), Orthogonal()).assumes == (
        CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, *orthogonal, SHARED_DAMPING, FULL_RANK_GRADIENT)
    def transforms(optimizer):          # keep only transform-owned assumptions (capture premises: tests/test_capture.py)
        from tensor_engine.assumptions import (ACT_GRADIENT_INDEPENDENCE, GAUSSIAN_INIT_DRAWS, RANDOM_FORWARD_INDEPENDENCE,
                                               RELU_CHANGE_UNMASKED, SPLIT_DRAW_LAW, UNBUILT_CHANGE_INDEPENDENCE)
        from tensor_engine.claims.positivity import READINGS, SIGN_OWN_UPDATE_READINGS
        # a sign step's own update readings, a grouped twin's (emitted) included, are its transform's
        # (`SIGN_OWN_UPDATE_READINGS`)
        sign_own = {key[1:] for key in SIGN_OWN_UPDATE_READINGS}
        # the primitives' attained rows' readings (`positivity.READINGS`); the init-scale random backward: an eps onset reading's (`solve.eps_readings`), not a transform's
        # the program's kernel regularity, read off the graph and the step's sign type (`kernel_regularity.stated`)
        # a linear map's init law and propagation split (`primitives/linear.py`, `rules.py`); an activation's attained
        # backward row's gradient independence (`positivity`)
        primitive = {VANISHING_Z_DOT, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, RANDOM_BACKWARD_INDEPENDENCE,
                     SUMMED_BACKWARD_NONCANCELLATION, BACKWARD_ALIGNMENT, TESTED_USE_NONCANCELLATION,
                     RANDOM_FORWARD_INDEPENDENCE, FIXED_ID_LAW, BROAD_PREMISE_EXPORT, UPDATE_INPUT_ALIGNMENT,
                     DENSE_GRADIENT_SUPPORT, RANK_STABLE_LIMIT, DENSE_GRADIENT_SUPPORT.remainder, RELU_CHANGE_UNMASKED,
                     SPLIT_DRAW_LAW, UNBUILT_CHANGE_INDEPENDENCE, GAUSSIAN_INIT_DRAWS, ACT_GRADIENT_INDEPENDENCE,
                     *(r for key, premises in READINGS.items()
                       if (*key[1:4], key[4].rpartition(": ")[2]) not in sign_own for r in premises),
                     declared_positions(Mono())}
        d = derive_for(mlp(), optimizer)
        capture = {s for c in d.capture.values() for s in c.stated}
        assert capture <= set(d.stated)
        crossover = {s for found in d.crossovers.values() for c in found for s in c.stated}
        assert crossover <= set(d.stated)       # a recorded crossover's premises reach `stated` (tests/test_crossovers.py)
        # the solver's, stated with their members (an attained part read beside an unattained rest: `bound_types`)
        desiderata = {"non-lazy tensor", "nondegenerate read", "attained change not cancelled"}
        return tuple(s for s in d.stated if s not in primitive | capture | crossover
                     and (s.family or s.name) not in desiderata
                     and not s.name.startswith((BROADCAST_MEAN_PREFIX, READOUT_COHERENCE)))

    # Muon's scale-free capture does not imply attainment: its matrices state it too (`attained_damping_floor`); the
    # sign coherence, here and for Shampoo, is the Adam edge's (the biases'): no matrix's change reads it
    # (`InitStructure.delta_claims`)
    assert transforms(MUON) == (*orthogonal, ATTAINED_STEP_MAGNITUDE, POST_FILTER_NORMALISATION_MEMORY,
                                CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE)
    # on the sphere the retraction leaves Muon's row space: its capture is the uncertified one; its normalised step's
    # lr reads the full rank, which the mlp's undeclared counts leave stated
    assert transforms(Sphere(MUON, edge=ADAM)) == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, ATTAINED_STEP_MAGNITUDE,
                                                   POST_FILTER_NORMALISATION_MEMORY, FLAT_SPECTRUM,
                                                   orthogonal[1], UNCERTIFIED_INPUT_CAPTURE, FULL_RANK_GRADIENT)
    assert transforms(ADAM) == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, ATTAINED_STEP_MAGNITUDE)
    assert transforms(LION) == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, NONZERO_SIGN_ARGUMENTS, ATTAINED_STEP_MAGNITUDE,
                                  POST_FILTER_NORMALISATION_MEMORY)
    assert transforms(Chain(Kronecker())) == (FULL_RANK_GRADIENT, SPECTRUM_SIZED_EPS, EIGENBASIS_DIAGONAL_GRADIENT,
                                              ATTAINED_STEP_MAGNITUDE, CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE)
    assert transforms(Chain(Kronecker(rank="one"))) == (RANK_ONE_GRADIENT, EIGENBASIS_DIAGONAL_GRADIENT,
                                                        ATTAINED_STEP_MAGNITUDE, CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE)
    assert FACTORED_SECOND_MOMENT in transforms(ADAFACTOR)


@pytest.mark.parametrize("spread", [Fraction(-1, 4), Fraction(5, 4), (Fraction(1, 2), Fraction(3, 2))])
def test_rotated_spread_is_in_the_unit_interval(spread):
    with pytest.raises(ValueError, match="spread"):
        Rotated(True, True, rank="one", spread=spread)
    Rotated(True, True, rank="one", spread=(Fraction(3, 4), Fraction(1, 5)))


def _saved(state) -> bytes:
    import io

    import torch
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def test_optimizer_state_dicts_load_with_weights_only():
    """Param groups carry transform objects; `state_dict` keeps them out (plain data) and loading puts this
    optimizer's back: a save / torch.load(weights_only=True) / load round trip continues the same run."""
    import io

    import torch

    from tensor_engine.geometry import HYPERP
    from tensor_engine.torch_model import param_groups
    from tensor_engine.calculus import transform_named
    from tensor_engine.torch_optim import EngineOptimizer

    a = _tiny_model(*_tiny_setup(HYPERP))
    opt_a = EngineOptimizer(param_groups(a, 1e-2, 1e-8, optimizer=HYPERP, base_betas=(0.9, 0.99)))
    _train(a, opt_a, 2)
    saved = torch.load(io.BytesIO(_saved({"model": {k: p.detach().clone() for k, p in a.params.items()},
                                          "opt": opt_a.state_dict()})), weights_only=True)
    b = _tiny_model(*_tiny_setup(HYPERP))
    with torch.no_grad():
        for k, p in b.params.items():
            p.copy_(saved["model"][k])
    opt_b = EngineOptimizer(param_groups(b, 1e-2, 1e-8, optimizer=HYPERP, base_betas=(0.9, 0.99)))
    opt_b.load_state_dict(saved["opt"])
    assert all("transform" in g for g in opt_b.param_groups)
    _train(a, opt_a, 2)
    _train(b, opt_b, 2)
    for (name, p), q in zip(a.params.items(), b.params.values()):
        assert torch.equal(p, q), name
    w = torch.nn.Parameter(torch.randn(4, 3))
    by_transform = EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1,
                                     "transform": transform_named("muon")}])
    legacy = EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "direction": "muon"}])
    for opt in (by_transform, legacy):
        torch.load(io.BytesIO(_saved(opt.state_dict())), weights_only=True)


def test_engine_optimizer_group_checks():
    """A group's named direction must agree with its transform; the removed ChainOptimizer's 'kind' is refused; a
    group naming nothing is refused; ``momentum`` sets Muon's own."""
    import torch

    from tensor_engine.calculus import Elementwise
    from tensor_engine.torch_optim import EngineOptimizer
    w = torch.nn.Parameter(torch.randn(4, 3))
    with pytest.raises(ValueError, match="contradicts"):
        EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "transform": Orthogonal(),
                          "direction": "adam"}])
    with pytest.raises(ValueError, match="kind"):
        EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "kind": "muon"}])
    with pytest.raises(ValueError, match="names no transform.*transform=.*direction="):
        EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "name": "layer1"}])
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "direction": "adam"}])
    assert opt.param_groups[0]["transform"] == Elementwise()
    opt = EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "transform": Orthogonal()}], momentum=0.5)
    assert opt.param_groups[0]["transform"] == Orthogonal(momentum=0.5)
    opt = EngineOptimizer([{"optimizer": Chain(Orthogonal(momentum=0.8)), "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "transform": Orthogonal(momentum=0.8)}],
                          momentum=None)
    assert opt.param_groups[0]["transform"] == Orthogonal(momentum=0.8)


def test_engine_optimizer_default_keeps_the_transforms_own_momentum():
    import torch

    from tensor_engine.torch_optim import EngineOptimizer
    w = torch.nn.Parameter(torch.randn(4, 3))
    opt = EngineOptimizer([{"optimizer": Chain(Orthogonal(momentum=0.9)), "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "transform": Orthogonal(momentum=0.9)}])
    assert opt.param_groups[0]["transform"] == Orthogonal(momentum=0.9)
    opt = EngineOptimizer([{"optimizer": Chain(Orthogonal(momentum=0.9)), "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [w], "lr": 0.1, "transform": Orthogonal(momentum=0.9)}],
                          momentum=0.5)
    assert opt.param_groups[0]["transform"] == Orthogonal(momentum=0.5)


def test_engine_optimizer_rejects_sparse_gradient_atomically_with_parameter_name():
    import torch

    from tensor_engine.torch_optim import EngineOptimizer

    dense = torch.nn.Parameter(torch.tensor([1.0]))
    parameter = torch.nn.Parameter(torch.randn(7, 4))
    output = dense.sum() + torch.nn.functional.embedding(torch.tensor([1, 2, 1]), parameter, sparse=True).sum()
    output.backward()
    optimizer = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [dense], "name": "dense", "lr": 0.1,
                                  "direction": "adam"},
                                 {"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [parameter], "name": "embedding.weight", "lr": 0.1,
                                  "direction": "adam"}])
    dense_before = dense.detach().clone()
    sparse_before = parameter.detach().clone()
    with pytest.raises(UnsupportedMeasurementError, match="parameter group 'embedding.weight': sparse gradients have no .* rule"):
        optimizer.step()
    assert torch.equal(dense, dense_before)
    assert torch.equal(parameter, sparse_before)
    assert optimizer.state == {}


def test_executed_transforms_come_from_the_transform_classes():
    """One registry (`Transform.variants`) feeds the by-name entry points; a graft keeps its direction's rank cap
    and transposes both parts."""
    from tensor_engine.calculus import Elementwise, Grafted, executed_transforms
    assert tuple(t.name for t in executed_transforms()) == (
        "sgd", "sgd_nesterov", "adam", "lion", "adam_factored", "adam_mini_rows", "adam_mini_columns", "adam_amsgrad",
        "muon", "shampoo", "soap", "adam_trust", "sgd_trust", "adam_factored_clipped_relative", "muon_rms",
        "muon_rows_moment_rms", "sign_muon_entry_moment_rms", "adam_factored_clipped", "balanced",
        "sgd_no_momentum_entry_moment", "ademamix_adam", "mars_adam", "mars_lion", "mars_muon")
    assert all(t.executable for t in executed_transforms())
    assert Grafted(Elementwise(), Orthogonal(rank="one")).cap == Mono()
    capped = Chain(Grafted(Elementwise(), Orthogonal(rank=n(1))))
    assert capped.rank_for(mlp().params["W_h1"], param_geometry(mlp())["W_h1"]) == n(1)
    assert Grafted(Elementwise(), Kronecker("1/2", "1/4")).transposed() == Grafted(Elementwise(), Kronecker("1/4", "1/2"))


def test_assumptions_follow_the_rank_regime():
    from tensor_engine.dual import Dual
    from tensor_engine.calculus import (DAMPING_ABOVE_ROUNDOFF, DEGENERATE_EIGENBASIS, EIGENBASIS_DIAGONAL_GRADIENT, STABLE_EIGENBASES,
                                        FLAT_GRADIENT_SPECTRUM, FLAT_SPECTRUM, FULL_RANK_GRADIENT, SPECTRUM_SIZED_EPS,
                                        ORTHOGONAL_INPUT_CAPTURE, RANK_ONE_GRADIENT)
    from tensor_engine.newton_schulz import ORTHOGONAL_LINEAR_BRANCH, orthogonal_saturated_branch
    common = (orthogonal_saturated_branch(), ORTHOGONAL_INPUT_CAPTURE)
    assert Orthogonal(rank="one").assumes == Orthogonal(rank=ONE).assumes == (RANK_ONE_GRADIENT, *common)
    assert Orthogonal(rank=ONE).structure == Structure.ALIGNED
    assert Orthogonal().assumes == (FLAT_SPECTRUM, *common)
    fixed = Orthogonal(rank=ExactRank(ONE))
    assert (fixed.cap, fixed.structure, fixed.assumes) == (ExactRank(ONE), Structure.FLAT, Orthogonal().assumes)
    # polar's lr is rank-free; the linear branch's entries do not grow with r, so its lr reads the full rank
    assert Orthogonal(branch="linear").assumes == (FULL_RANK_GRADIENT, FLAT_SPECTRUM, ORTHOGONAL_LINEAR_BRANCH,
                                                   ORTHOGONAL_INPUT_CAPTURE)
    assert Dual(rank=ONE).rank == "one" and Dual(rank=ONE).assumes == Orthogonal(rank="one").assumes
    assert Dual().assumes == Orthogonal().assumes
    diagonal = EIGENBASIS_DIAGONAL_GRADIENT
    # E: a U V^T step (SOAP; Shampoo at e_left + e_right = 1/2) reads the spectrum for its eps only
    full, grown = (FULL_RANK_GRADIENT, SPECTRUM_SIZED_EPS), (SPECTRUM_SIZED_EPS,)
    assert Kronecker(rank="full").assumes == Kronecker().assumes == (*full, diagonal)
    assert Kronecker("1/2", "1/2").assumes == (FULL_RANK_GRADIENT, FLAT_GRADIENT_SPECTRUM, diagonal)
    assert not SPECTRUM_SIZED_EPS.gradient_rank and FLAT_GRADIENT_SPECTRUM.gradient_rank
    for unresolved in (Kronecker(rank="auto"), Rotated(rank="auto"), Orthogonal(rank="auto"), Dual(rank="auto")):
        for read in ("assumes", "cap", "structure"):     # an unresolved "auto" claims no regime
            with pytest.raises(ValueError, match="rank 'auto' is unresolved"):
                getattr(unresolved, read)
    assert Kronecker(rank=n(1)).assumes == (*grown, diagonal)
    assert Kronecker(rank="one").assumes == (RANK_ONE_GRADIENT, diagonal)
    rotated = (FLAT_SPECTRUM, diagonal, DAMPING_ABOVE_ROUNDOFF, DEGENERATE_EIGENBASIS, STABLE_EIGENBASES)
    assert Rotated(rank="full").assumes == Rotated().assumes == (*full, *rotated)
    for rank in (n(1), ExactRank(ONE)):
        assert Rotated(rank=rank).assumes == (*grown, *rotated)
    assert Rotated(rank="one").assumes == (RANK_ONE_GRADIENT, diagonal, DAMPING_ABOVE_ROUNDOFF, DEGENERATE_EIGENBASIS, STABLE_EIGENBASES)
    assert Rotated(rank="one", spread=Fraction(1, 2)).assumes == (RANK_ONE_GRADIENT, DEGENERATE_EIGENBASIS, STABLE_EIGENBASES)
    # One-sided rotation needs the one-coordinate model.
    assert Rotated(True, False, rank="one").assumes == (RANK_ONE_GRADIENT, DEGENERATE_EIGENBASIS, STABLE_EIGENBASES)
    one_sided = Rotated(True, False, rank="auto")
    one = ParamGeometry(n(1), n(1), base_fan_in=64, base_fan_out=64, base_uses=1)
    few, many = (dataclasses.replace(one, base_uses=r) for r in (8, 1024))
    growing, faster = (dataclasses.replace(few, uses=n(k)) for k in (1, 2))
    assert Rotated(rank="auto").resolved(faster).rank == "full"
    assert Rotated(rank="auto").resolved(few).rank == Rotated(rank="auto").resolved(many).rank == ExactRank(ONE)
    assert Rotated(rank="auto").resolved(growing).rank == ExactRank(growing.uses)
    for rank in ("full", n(1), ExactRank(ONE)):
        with pytest.raises(DerivationError, match="one-sided SOAP has only the rank-one model"):
            Rotated(False, True, rank=rank)
    for refused in (one, few, many, growing):
        with pytest.raises(DerivationError, match="one-sided SOAP has only the rank-one model"):
            one_sided.resolved(refused)
    with pytest.raises(DerivationError, match="only in the rank-one regime 'one'"):
        Rotated(spread=Fraction(1, 2))
    with pytest.raises(ValueError, match="cannot shrink"):
        Kronecker(rank=n(-1))


@pytest.mark.parametrize("graph", [mlp(), deep_transformer()])
def test_orthogonal_assumptions_follow_each_executed_parameter_transform(graph):
    from tensor_engine.calculus import Elementwise, ORTHOGONAL_INPUT_CAPTURE
    from tensor_engine.newton_schulz import orthogonal_saturated_branch
    saturated = orthogonal_saturated_branch()
    geometry = param_geometry(graph)
    derivation = derive_for(graph, MUON, init_independent_of=("depth",))
    for name, param in graph.params.items():
        if not param.trainable:
            continue
        transform = MUON.transform_for(param, geometry[name])
        if isinstance(transform, Orthogonal):
            assert saturated in transform.assumes, name
            assert ORTHOGONAL_INPUT_CAPTURE in transform.assumes, name
            assert saturated in derivation.param_stated[name], name
            assert ORTHOGONAL_INPUT_CAPTURE in derivation.param_stated[name], name
        elif isinstance(transform, Elementwise):
            assert saturated not in transform.assumes, name
            assert ORTHOGONAL_INPUT_CAPTURE not in transform.assumes, name
            assert saturated not in derivation.param_stated[name], name
            assert ORTHOGONAL_INPUT_CAPTURE not in derivation.param_stated[name], name
        else:
            pytest.fail(f"{name}: unexpected Muon transform {transform}")

def test_manifold_names_are_str_enums():
    from tensor_engine.calculus import Manifold, ManifoldPer, ManifoldStep

    manifold = Manifold("row", "raw")
    assert manifold.per is ManifoldPer.ROW
    assert manifold.step is ManifoldStep.RAW
    assert str(manifold.per) == "row" and str(manifold.step) == "raw"
    with pytest.raises(ValueError, match="unknown sphere"):
        Manifold("column", "raw")


@pytest.mark.parametrize("form", list(Momentum), ids=str)
def test_momentum_forms_declare_their_executed_filter(form):
    """Each form's filter is the impulse response of its executed step (SGD runs heavy ball, Balanced the Nesterov
    EMA): linear, so the response is the filter exactly."""
    import numpy as np
    import torch

    state, mu = {}, 0.8
    out = [form.step(torch.tensor([1.0 if k == 0 else 0.0], dtype=torch.float64), state, mu).item() for k in range(20)]
    np.testing.assert_allclose(out, form.filter(mu)(np.arange(20)), rtol=1e-12, atol=1e-15)
    assert Identity().momentum_filter((mu, 0.99)) == Momentum.HEAVY_BALL.filter(mu)


def test_every_executed_variant_states_its_filter_and_a_grafts_is_its_directions():
    """Every executed variant states its momentum filter; a graft's executed rows are its direction's (a positive
    multiple each step), so its filter is the direction's."""
    from tensor_engine.calculus import Elementwise, Grafted, Orthogonal, executed_transforms
    from tensor_engine.linear_filter import Filter
    from tensor_engine.update_norms import UnitRMS
    betas = (0.9, 0.99)
    for transform in executed_transforms():
        assert isinstance(transform.momentum_filter(betas), Filter), transform.name
    muon = Orthogonal().momentum_filter(betas)
    assert muon != Identity().momentum_filter(betas)
    assert Grafted(Identity(memory_class="fixed"), Orthogonal()).momentum_filter(betas) == muon
    assert UnitRMS(Grafted(Elementwise(memory_class="fixed"), Orthogonal()), by="actual").momentum_filter(betas) == muon


@pytest.mark.parametrize("opt", [SHAMPOO, SHAMPOO2, DUAL, MUON], ids=["shampoo", "shampoo2", "dual", "muon"])
def test_a_spectral_entry_reading_states_the_comparable_singular_values_it_rests_on(opt):
    """claims.SPECTRAL_ENTRY_SCALE reads the singular values' RMS as their common scale: every derivation reading it
    states a premise linked to it (Muon's and the dual step's `FLAT_SPECTRUM`, Shampoo's flat gradient spectrum or
    spectrum-sized eps)."""
    d = derive_for(mlp(biases=False), opt)
    assert "spectral_entry_scale" in d.claims_read
    assert any(s in CLAIMS["spectral_entry_scale"].rests for s in d.stated)


def test_a_sign_step_states_that_its_arguments_are_nonzero():
    """`sign_step` reads +-1 entries, so an undamped (sign) step states `NONZERO_SIGN_ARGUMENTS`; Adam's does not."""
    from tensor_engine.calculus import NONZERO_SIGN_ARGUMENTS, Elementwise
    assert NONZERO_SIGN_ARGUMENTS in Elementwise(damped=False).assumes
    assert NONZERO_SIGN_ARGUMENTS not in Elementwise().assumes
    assert NONZERO_SIGN_ARGUMENTS in derive_for(mlp(), LION).stated


def _hypotheses():
    return [(t, claim, h) for t in executed_transforms() for claim, hs in t.beta_domain().items() for h in hs]


def test_each_claim_states_its_declared_beta_hypotheses_jointly_in_the_statement_reading_the_betas():
    from tensor_engine.claims.core import beta_hypotheses
    assert _hypotheses()
    for claim in {claim for _, claim, _ in _hypotheses()}:
        claim = CLAIMS[claim]
        scaling = claim.lean_scaling or ""
        reading = scaling if re.search(r"\bb[12]\b", scaling) else claim.lean_identity
        assert beta_hypotheses(claim.betas) in reading, claim.name


BETAS_IN = [(0.9, 0.99), (0.0, 0.0), (0.0, 0.5), (0.7, 0.5), (0.0, 0.99)]
BETAS_OUT = [(0.9, 0.0), (1.0, 0.5), (-0.1, 0.5), (0.5, 1.0), (0.5, -0.1)]


@pytest.mark.parametrize("transform, claim", [(Elementwise(), "adam_step_bound"), (SOAP.transform, "rotated_damping")])
def test_adam_and_soap_take_b2_zero_only_at_b1_zero_and_name_the_claim(transform, claim):
    for betas in BETAS_IN:
        check_betas(transform, betas, "W")
    for betas in BETAS_OUT:
        with pytest.raises(ValueError, match=f"claim {claim}'s hypothesis"):
            check_betas(transform, betas, "W")


def test_the_step_bound_refusal_reads_the_betas_exactly():
    """0.9^2 < 0.81 exactly in binary: the core decides at the floats' rationals (the refusals: `tests/plants`)."""
    for transform in (Elementwise(), SOAP.transform, SHAMPOO.transform, SHAMPOO2.transform):
        check_betas(transform, (0.9, 0.81), "W")


BETAS_GROWING = [(0.9, 0.5), (0.75, 0.5625), (0.5, 0.2)]     # b2 <= b1^2: the step's bound grows over the run


@pytest.mark.parametrize("total, growing, inside", [
    (Fraction(1, 4), [(0.9, 0.5), (0.5, 0.0625)], [(0.5, 0.1), (0.9, 0.81)]),       # 0.0625^(1/4) = 0.5 exactly
    (Fraction(1), BETAS_GROWING, [(0.9, 0.81)])])        # e > 1/2: Adam's domain (against the smallest gradient)
def test_kronecker_off_degree_zero_refuses_b1_at_or_above_b2_to_its_capped_total_exponent(total, growing, inside):
    transform = Kronecker(total / 2, total / 2)
    for betas in growing:
        with pytest.raises(ValueError, match=r"claim power_direction_bound's hypothesis \(b1 < b2\^\("
                           + f"{min(total, Fraction(1, 2))}" + r"\)\) ∨ \(b2 = 0\)"):
            check_betas(transform, betas, "W")
    for betas in inside:
        check_betas(transform, betas, "W")


def test_kronecker_at_degree_zero_is_refused_by_the_step_bound_alone():
    """Total exponent 1/2: one owner, `step_bound`, where `power_direction_bound` would refuse the same region."""
    transform = Kronecker("1/4", "1/4")
    assert "power_direction_bound" not in transform.beta_domain()
    for betas in BETAS_GROWING:
        with pytest.raises(ValueError, match="claim step_bound"):
            check_betas(transform, betas, "W")
    check_betas(transform, (0.9, 0.81), "W")


def test_ademamix_refuses_beta3_squared_at_or_above_beta2_only_with_a_slow_term():
    for betas in ((0.9, 0.999), (0.9, 0.99)):       # beta3 = 0.9999 at memory 1000: the paper's betas included
        with pytest.raises(ValueError, match=r"claim step_bound \(e\).*numerator ratio 0\.9999 "):
            check_betas(AdEMAMix(), betas, "W")
    check_betas(AdEMAMix(), (0.9, 0.9999), "W")
    check_betas(AdEMAMix(memory=10.0), (0.9, 0.99), "W")       # beta3 = 0.99
    check_betas(AdEMAMix(alpha=0.0), (0.9, 0.99), "W")         # no slow term


def _settings(transform) -> list:
    """The total exponents e of each Kronecker it holds (the claims' own variable), read from the fields, not from
    `beta_domain`."""
    found = [transform.e_left + transform.e_right] if isinstance(transform, Kronecker) else []
    for f in dataclasses.fields(transform):
        if isinstance(part := getattr(transform, f.name), Transform):
            found += _settings(part)
    return [e for e in found if e > 0]


def _lean_hypotheses_hold(claim, b1, b2, settings):
    """The claim's Lean beta hypotheses (the text its proof assumes), evaluated at (b1, b2) and at each total exponent
    e of ``settings`` it reads: an oracle independent of the hypotheses' `holds`, which `check_betas` calls. A claim's
    own variable (`b`) is read as b2; b1 < b2 ^ e is compared exactly as b1^q < b2^p (e = p/q, b1 >= 0)."""
    base = beta_hypotheses(CLAIMS[claim].betas)
    texts = [base]
    if "min e" in base:
        texts = [base.replace("b1 < b2 ^ min e (1 / 2)", f"b1 ^ {m.denominator} < b2 ^ {m.numerator}")
                 for m in (min(e, Fraction(1, 2)) for e in settings)]
        assert texts, f"{claim} reads e but no setting gives one"
    names = {"b1": Fraction(b1), "b2": Fraction(b2), "b": Fraction(b2)}     # exact, as the core compares
    for text in texts:
        text = text.replace("≤", "<=").replace("∨", " or ").replace("∧", " and ").replace("^", "**")
        text = re.sub(r"(?<![<>=])=(?!=)", "==", text)
        if not all(eval(part, names) for part in text.split(" → ")):
            return False
    return True


BETA_GRID = [-1e-3, 0.0, 1e-3, 0.0625, 0.1, 0.5, 0.5625, 0.75, 0.81, 0.9, 0.99, 0.999, 0.9999, 1.0]


WRAPPED = [Grafted(Identity(), Kronecker("1/2", "1/2")), Grafted(Elementwise(), Kronecker("1/8", "1/8")),
           UnitRMS(Kronecker("1/8", "1/8")), Grafted(Kronecker("1/8", "1/8"), Kronecker("1/2", "1/2")),
           Grafted(AdEMAMix(), Elementwise()), Grafted(Elementwise(), AdEMAMix()), UnitRMS(AdEMAMix())]


def test_inside_the_beta_domains_only_step_bound_refuses_and_never_a_fixed_step_size():
    """Every executed transform and wrapped or grafted Kronecker / AdEMAMix steps, each claim a held transform declares
    read at that transform's settings: outside a claim's beta domain the group is refused naming the hypothesis; inside
    it passes or is refused naming claim `step_bound` (whose verdicts `tests/test_step_bound.py` checks), only for a step
    of gradient degree 0 that does not fix its own size."""
    seen = 0
    for transform in (*executed_transforms(), *WRAPPED):
        domain, settings = transform.beta_domain(), _settings(transform)
        for betas in itertools.product(BETA_GRID, repeat=2):
            inside = all(_lean_hypotheses_hold(claim, *betas, settings) for claim in domain)
            seen += 1
            if not inside:
                with pytest.raises(ValueError, match="hypothesis"):
                    check_betas(transform, betas, "W")
                continue
            try:
                check_betas(transform, betas, "W")
            except ValueError as refusal:
                assert "claim step_bound" in str(refusal) and not transform.step_size_fixed
                assert step_degree(transform, None) == 0
    assert seen


def test_a_transform_fixing_its_step_size_owes_no_whole_run_bound():
    """A clip, a trust-ratio normalisation or a measured-RMS rescale sets the step's size itself: AdEMAMix's refused betas
    pass under them."""
    ademamix = AdEMAMix()
    fixed = AdEMAMix(Elementwise(memory_class="fixed"))     # the normalisations impose fixed memory
    with pytest.raises(ValueError, match="claim step_bound"):
        check_betas(ademamix, (0.9, 0.99), "W")
    for transform in (Clipped(ademamix), Relative(fixed), UnitRMS(fixed, by="actual")):
        check_betas(transform, (0.9, 0.99), "W")
    for transform in (UnitRMS(ademamix), Relative(ademamix, normalised=False)):
        assert not transform.step_size_fixed


def _runs_damped_adam_step(transform):
    if isinstance(transform, Elementwise):
        return transform.damped
    parts = (getattr(transform, f.name) for f in dataclasses.fields(transform))
    return any(_runs_damped_adam_step(part) for part in parts if isinstance(part, Transform))


def test_every_transform_running_a_damped_adam_step_refuses_b2_zero_with_momentum():
    running = [t for t in executed_transforms() if _runs_damped_adam_step(t)]
    running.append(Grafted(Elementwise(), MUON.transform))
    assert any(isinstance(t, Relative) for t in running)
    for transform in running:
        with pytest.raises(ValueError, match="adam_step_bound"):
            check_betas(transform, (0.9, 0.0), "W")


def test_default_betas_pass_every_transform_but_ademamix():
    """(0.9, 0.99) passes every executed transform but AdEMAMix (beta3 = 0.9999 at memory 1000: refused above)."""
    for transform in executed_transforms():
        if not isinstance(transform, AdEMAMix):
            check_betas(transform, (0.9, 0.99), "W")


def test_param_groups_refuse_betas_outside_the_claims_naming_the_claim():
    from tests.plants.refusals_0 import BatchNormStack, _batch_norm_stack
    traced = _batch_norm_stack()
    scale = {"width": 16, "depth": 1}
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    def build(betas):
        return traced.param_groups(BatchNormStack(**scale), rules, scale, 1e-3, 1e-8, reference=scale, optimizer=ADAM,
                                    base_betas=betas)
    build((0.9, 0.99))
    with pytest.raises(DerivationError, match="claim adam_step_bound's hypothesis"):
        build((0.9, 0.0))


def test_grafts_and_wrappers_carry_their_parts_size_crossovers():
    """A graft's eps is its parts' min and its size the norm part's, a wrapper's entry is its inner's: each holds only
    where the part's does. A fixed entry (PostSecondMoment's, UnitRMS by the step's own RMS) has no entry crossover."""
    name, geometry = "b_in", param_geometry(mlp())["b_in"]
    geometry = dataclasses.replace(geometry, base_fan_in=64, base_fan_out=16, base_uses=8)
    soap, sign, adam = Rotated(), SignOrthogonal(), Elementwise()
    damped, sized = soap.eps_crossovers(name, geometry), sign.entry_crossovers(name, geometry)
    assert damped and sized                                                       # planted: each part has one
    for graft in (Grafted(soap, adam), Grafted(adam, soap), Grafted(soap, soap)):
        assert graft.eps_crossovers(name, geometry) == damped, graft.name
    assert Grafted(sign, adam).entry_crossovers(name, geometry) == sized
    assert Grafted(adam, sign).entry_crossovers(name, geometry) == ()              # the direction's size is not read
    assert Corrected(sign).entry_crossovers(name, geometry) == sized
    assert set(sized) <= set(PostSecondMoment(Corrected(sign)).eps_crossovers(name, geometry))
    assert UnitRMS(sign).entry_crossovers(name, geometry) == ()                    # full rank over full rank: exact
    one = SignOrthogonal(rank="one")                # its entry over the full-rank one's: the latter's crossover too
    assert not one.entry_crossovers(name, geometry) and UnitRMS(one).entry_crossovers(name, geometry) == sized
    assert Relative(sign, normalised=False).entry_crossovers(name, geometry) == sized
    for fixed in (PostSecondMoment(sign), UnitRMS(sign, by="actual"), Relative(sign, normalised=True)):
        assert fixed.entry(ONE, geometry.read_fan_in, geometry.fan_out) == ONE
        assert fixed.entry_crossovers(name, geometry) == ()
    clean = Grafted(adam, adam)
    assert clean.eps_crossovers(name, geometry) == clean.entry_crossovers(name, geometry) == ()
