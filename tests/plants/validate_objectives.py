"""Plants of `tensor_engine.validate`'s declared objectives (`_objective`, `_HeldObjective`, `draw_targets`) and of its
module measurement (`_ModuleRecorder`, `_module_measure`, `module_conformance`, `compare`)."""
from __future__ import annotations

import contextlib
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine import validate as V
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.exponents import Mono
from tensor_engine.frontend import _symbolic_trace, node_block, stack_stream, stream_positions, trace
from tensor_engine.graph import Graph
from tensor_engine.index_maps import IndexMap, Map
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.keymask import objective
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import compare, expected_quantities, gate, measured, module_conformance
from tests.joint_router import joint_router
from tests.plants import Plant, guards
from tests.plants.validate import (OFF_DOMAIN, ON_DOMAIN, STEEPER, _cheap, _domain, _in_domain, _mlp_fired,
                                   _mlp_measured, _router_rows, _says)
from tests.test_conformance import MLP_SIZES
from tests.test_module_conformance import (EXAMPLE, MODULE_SEEDS, MODULE_SIZES, ONE_BLOCK_EXAMPLE, SDPA_EXAMPLE,
                                           BiaslessMLP, DroppedAttention, FrozenEmbeddingPreNormStack, ReluStack,
                                           ShiftedActivation)
from tests.test_use_sum_noncancellation import _module

U = UnsupportedMeasurementError

NOT_CHECKS = {"tensor_engine.validate:_zero_init_use": "whether a tensor is a zero-init parameter's output, a lookup"}


# ----- declared objectives --------------------------------------------------------------------------------------------
def _boundary(law: Objective | None = CROSS_ENTROPY, features: int = 1, grows: bool = False) -> tuple:
    """(graph, t): an input over ``features`` dims of 5 classes (``grows``: by width), a loss boundary under ``law``."""
    g = Graph()
    t = g.input("y", tuple(g.dim(f"c{i}", base_size=5, **({"width": 1} if grows else {})) for i in range(features)))
    g.loss(t, law)
    return g, t


def _supplied(y, targets):        # a supplied cotangent law
    return torch.ones_like(y)


LOGITS = torch.ones(2, 3, 5)


def _objective(law=CROSS_ENTROPY, features=1, y=LOGITS, targets=None):
    return V._objective(*_boundary(law, features), y, targets, 2)


def _two_losses(seq: int):
    """`_mean` of two cross-entropy boundaries, the second over ``seq`` positions."""
    g = Graph()
    x = g.input("x", g.dim("in", base_size=4))
    for name in ("a", "b"):
        g.loss(g.linear(x, g.dim(f"c{name}", base_size=5), f"W{name}"), CROSS_ENTROPY)
    return V._mean(g, [torch.ones(2, 3, 5), torch.ones(2, seq, 5)], 2, lambda t, y: y.sum(), lambda t, y: 1.0)


def _held(law=CROSS_ENTROPY, data=None) -> V._HeldObjective:
    g, t = _boundary(law)
    return V._HeldObjective(g, t, 1.0, 0, data)


def _targets(law=CROSS_ENTROPY, data=None):
    g, _ = _boundary(law)
    return V.draw_targets(g, data, [LOGITS], 2, 3)


TARGETS = DataLaw(gaussian_target_rms=1.0)


# ----- the module recorder --------------------------------------------------------------------------------------------
X = torch.ones(2, 3, 4)
ROLES = ("batch", "pos", "feat")


class _Marked(nn.Module):
    """A linear map returning its output and marking it (its first ``positions``; None: all) an auxiliary objective."""

    def __init__(self, positions: int | None = None):
        super().__init__()
        self.lin, self.positions = nn.Linear(4, 4), positions

    def forward(self, x):
        y = self.lin(x)
        objective(y if self.positions is None else y[:, :self.positions])
        return y


def _marked(positions: int | None = None) -> tuple:
    """A `_Marked` run's recorder and the axis roles of its loss values by structural position."""
    recorder = V._ModuleRecorder(_symbolic_trace(_Marked(positions), (X,)),
                                 SimpleNamespace(stack_outside={}, stream_carried={}))
    recorder.run(X)
    return recorder, {recorder.positions[n]: ROLES for n in recorder.returned[:1] + recorder.objectives}


def _rows(positions: int | None = None, roles=ROLES):
    recorder, roles_at = _marked(positions)
    return recorder.rows({at: roles for at in roles_at} if roles else {})


def _laid_out(roles):
    recorder, roles_at = _marked()
    return recorder.laid_out({at: roles for at in roles_at}, recorder.returned[0])


def _loss(declared: bool):
    """`_Marked`'s loss, its auxiliary term's objective ``declared`` or not."""
    recorder, roles_at = _marked()
    (name,) = recorder.objectives
    auxiliary = {recorder.positions[name]: lambda y, features, batch: y.sum()} if declared else {}
    return recorder.loss(roles_at, lambda y, features, batch: y.sum(), auxiliary)


class _Gated(nn.Module):
    """A residual gated by its input (``act`` of it; None: itself): no carried chain shows its stream."""

    def __init__(self, act=None):
        super().__init__()
        self.lin, self.act = nn.Linear(4, 4), act

    def forward(self, x):
        return (x + self.lin(x)) * (x if self.act is None else self.act(x))


class _GatedStack(nn.Module):
    def __init__(self, *acts):
        super().__init__()
        self.blocks = nn.ModuleList([_Gated(act) for act in acts])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


STACKS = {"blocks": frozenset()}


def _recorder(*deeper):
    """A one-block `_GatedStack`'s recorder, its stream carried as in a deeper build of blocks ``deeper``."""
    gm = _symbolic_trace(_GatedStack(*deeper), (X,))
    carried = stream_positions(gm.graph.nodes, lambda n: node_block(n, STACKS))
    return V._ModuleRecorder(_symbolic_trace(_GatedStack(None), (X,)),
                             SimpleNamespace(stack_outside=STACKS, stream_carried=carried))


# ----- module measurement ---------------------------------------------------------------------------------------------
class MeanReturned(BiaslessMLP):
    """`BiaslessMLP` returning its outputs' mean: its objective, the batch's reduction included."""

    def forward(self, x):
        return super().forward(x).mean()


@cache
def _traced(build, example=EXAMPLE, layout: str = "BF", axes: tuple | None = None, law=None) -> tuple:
    """(trace, derivation, Adam rules) of ``build`` over ``axes`` (items; None: width 16, 32) under ``law``."""
    traced = trace(build, example, None if axes is not None else (16, 32), {"x": layout},
                   axes=None if axes is None else dict(axes), objective=law)
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


def _measured(build=ShiftedActivation, fault: str | None = None):
    """`_module_measure` of ``build`` at two widths; ``fault`` "unstepped": its derivation declares the stepped ``up``
    unstepped; "recording": the after-step recording holds one value more."""
    traced, d, rules = _traced(build)
    real = V._recorded_values

    def grown(recorder, name, position, role=None):
        xs = real(recorder, name, position, role)
        return xs if xs[0].requires_grad else [*xs, xs[0]]
    with mock.patch.object(V, "_recorded_values", grown) if fault == "recording" else contextlib.nullcontext():
        return V._module_measure(build, EXAMPLE, traced, replace(d, unstepped={"up.weight": ()})
                                 if fault == "unstepped" else d, rules, ADAM, "width", (1, 2), base_lr=1e-3,
                                 base_eps=1e-8, base_betas=(0.9, 0.99), seeds=1, steps=1, device="cpu",
                                 stack_sizes={})


STREAM = stack_stream("blocks")


def _stream_start(moved: bool):
    """`_module_measure` of `FrozenEmbeddingPreNormStack` along depth from one block; with ``moved``, an executor whose
    after-step recording moves the frozen stream start (no stepped parameter computes it)."""
    traced = trace(FrozenEmbeddingPreNormStack, ONE_BLOCK_EXAMPLE, None, {"ids": "BT"},
                   axes={"width": (16, 32), "depth": (1, 2)}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    real = V._recorded_values

    def shifted(recorder, name, position, role=None):
        xs = real(recorder, name, position, role)
        return [x + 1 for x in xs] if name == STREAM and not xs[0].requires_grad else xs
    with mock.patch.object(V, "_recorded_values", shifted) if moved else contextlib.nullcontext():
        return V._module_measure(FrozenEmbeddingPreNormStack, ONE_BLOCK_EXAMPLE, traced, d, parameterize(d, ADAM), ADAM,
                                 "depth", (1, 2, 4), base_lr=1e-3, base_eps=1e-8, base_betas=DEFAULT_BETAS, seeds=1,
                                 steps=1, device="cpu", stack_sizes={"depth": 1})


def _slices_lost(lost: bool):
    """`_module_measure` of `_FusedMHC` along depth, its row slices' gradients recorded at the first pass; with
    ``lost``, missing at the second (forced), so null blocks would be left out at one pass and pooled at the other."""
    from tests.mhc_depth_cases import _FusedMHC
    traced = trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    real, passes = V._slices_unrecorded, []

    def unrecorded(stepper, positions, changed_null, residues):
        passes.append(None)
        if lost and len(passes) > 1:
            return frozenset(key[1] for key in changed_null if key[0] == "grad")
        return real(stepper, positions, changed_null, residues)
    with mock.patch.object(V, "_slices_unrecorded", unrecorded):
        return V._module_measure(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), traced, d,
                                 parameterize(d, ADAM), ADAM, "depth", (2, 4), base_lr=1e-3, base_eps=V.BASE_EPS,
                                 base_betas=DEFAULT_BETAS, seeds=1, steps=1, device="cpu", stack_sizes={"depth": 2})


def _biasless() -> tuple:
    return _traced(BiaslessMLP)


def _module_clean(build):
    """A clean reading of ``build``'s module run: every axis of its trace measuring every expected quantity (and its
    input's forward), with `gate` neither failing nor underpowered; nothing unobservable."""
    def clean(result) -> bool:
        traced, d, _ = _traced(build)
        return set(result) == set(traced.build_axes) and not result.unobservable and all(
            expected_quantities(d.graph) <= measured(checks) and gate(checks, MODULE_SIZES) == ([], [])
            for checks in result.values())
    return clean


def _module_fired(name: str):
    """A fired reading of a module run: some axis failing a row of parameter ``name``."""
    return lambda result: any(name in failure for checks in result.values()
                              for failure in V.fired(checks, MODULE_SIZES))


def _module_run(wrong: bool):
    """`test_module_conformance`'s MLP run, ``up.weight``'s init std raised by width with ``wrong``."""
    traced, d, rules = _biasless()
    if wrong:
        rules = {**rules, "up.weight": replace(rules["up.weight"], init_std=rules["up.weight"].init_std
                                               + Mono.of(width=1))}
    return module_conformance(BiaslessMLP, EXAMPLE, traced, d, rules, ADAM, seeds=MODULE_SEEDS)


def _off_domain_run():
    """`BiaslessMLP`'s module run against a derivation whose axis the engine excludes (`joint_router(-1)` off its rule
    domain): a derivation the caller supplies, which no trace of this module gives."""
    traced, _, rules = _biasless()
    return module_conformance(BiaslessMLP, EXAMPLE, traced, derive_for(joint_router(-1).along(OFF_DOMAIN), ADAM),
                              rules, ADAM, seeds=1)


class BiasedMLP(BiaslessMLP):
    """`BiaslessMLP` with a readout bias drawn at std 1 (a torch-default bias would not lead W h at these widths)."""

    def __init__(self, width):
        super().__init__(width)
        self.down = nn.Linear(width, 8)
        nn.init.normal_(self.down.bias, std=1.0)


def _biased_run(wrong: bool):
    """`module_conformance` of `BiasedMLP`, ``down.bias``'s init std raised by width with ``wrong``: the trace's init
    plan must carry a bias's exponent into the model. Its bias rows are powered from 17 seeds."""
    traced, d, rules = _traced(BiasedMLP)
    if wrong:
        rules = {**rules, "down.bias": replace(rules["down.bias"], init_std=rules["down.bias"].init_std
                                               + Mono.of(width=1))}
    return module_conformance(BiasedMLP, EXAMPLE, traced, d, rules, ADAM, seeds=2 * MODULE_SEEDS)


class Identity(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x):
        return x


def _misused(build=BiaslessMLP, example=EXAMPLE, layout="BF", axes=None, law=None, **options):
    """`module_conformance` of ``build`` traced over ``axes`` (None: width 16, 32) under ``law``, one seed, with
    ``options``."""
    traced, d, rules = _traced(build, example, layout, None if axes is None else tuple(axes.items()), law)
    return module_conformance(build, example, traced, d, rules, ADAM, **{"seeds": 1, **options})


def _hidden(hidden: bool):
    """`_biasless` under SGD (no eps rows), one seed, allowing unobservable quantities, its executor's reading injected
    empty; with ``hidden``, a trace hiding every quantity, its parameters' gradients included: an axis with no check;
    else every quantity missing. No real module was found that hides its parameter and output rows, so the injected
    reading is the fault."""
    traced = _biasless()[0]
    d = derive_for(traced.graph, SGD)
    real = V._module_measure

    def measure(*args, **kwargs):
        data, executed, unchecked, _, _ = real(*args, **kwargs)
        return {r: {} for r in data}, executed, unchecked, {}, {}
    if hidden:
        names = (*d.graph.tensors, *d.graph.params)
        traced = replace(traced, unobservable={(quantity, name): "hidden by the plant" for name in names
                                               for quantity in ("forward", "grad", "delta", "param", "update", "own")})
    with mock.patch.object(V, "_module_measure", measure):
        return module_conformance(BiaslessMLP, EXAMPLE, traced, d, parameterize(d, SGD), SGD, seeds=1,
                                  allow_unobservable=True)


class TwiceReturned(BiaslessMLP):
    """`BiaslessMLP` returning its output twice: neither returned value is located as the loss's."""

    def forward(self, x):
        y = super().forward(x)
        return y, y


def _surrogate(build) -> str | None:
    """`UserModule.surrogate` of ``build`` traced under a cross-entropy."""
    return V.UserModule(build, EXAMPLE, *_traced(build, law=CROSS_ENTROPY)).surrogate()


def _dropped():
    """`module_conformance` of SDPA with dropout (no reference path: its internals unobservable), not allowed."""
    traced = trace(DroppedAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"}, check=False)
    d = derive_for(traced.graph, ADAM)
    return module_conformance(DroppedAttention, SDPA_EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, seeds=1)


def _stack_example(model):
    return (torch.randn(2, 4, model.blocks[0].proj.in_features),)


class _Joined(nn.Module):
    """Its first two positions joined back after its own (`torch.cat`): a concat whose extent sums its parts'."""

    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        y = self.proj(x)
        return self.out(torch.cat([y, y[:, :2]], 1))


def _wrong_extents():
    """`module_conformance` of `_Joined`, its concat's index map planted to read the first part at every position: its
    derived extent the second part's, which execution refutes (`validate.executed_extents`)."""
    def joined(self, op):
        return IndexMap((Map("all"),) + (Map(),) * (len(op.inputs) - 1), None)
    with mock.patch.object(type(PRIMITIVES["concat"]), "index_map", joined):
        return _misused(_Joined, lambda model: (torch.randn(2, 6, 3),), "BTF", law=CROSS_ENTROPY)


# each misuse a guard of `module_conformance` refuses before (or, unobservable, after) measuring
MISUSES = ((ValueError, lambda: _misused(steps=0)), (ValueError, lambda: _misused(seeds=0)),
           (ValueError, lambda: _misused(lambda: BiaslessMLP(16), axes={})),
           (ValueError, lambda: _misused(Identity, lambda model: (torch.randn(4, model.width),), law=CROSS_ENTROPY)),
           (ValueError, lambda: _misused(ratios={"bogus": (1, 2, 4)})), (ValueError, lambda: _misused(ratios=(1, 2))),
           (ValueError, lambda: _misused(ratios=(0, 1, 2))), (ValueError, lambda: _misused(ratios=(1, 1.03, 2))),
           (ValueError, lambda: _misused(ReluStack, _stack_example, "BTF", {"width": (8, 16), "depth": (1, 2)},
                                         law=CROSS_ENTROPY, ratios={"depth": (1, 2, 4)})),
           (ValueError, lambda: module_conformance(BiaslessMLP, EXAMPLE, *_biasless(), ADAM, seeds=1, axes=["bogus"])),
           (U, lambda: _hidden(False)), (ValueError, lambda: _hidden(True)), (U, _dropped),
           (DerivationError, _wrong_extents))


def _compared(edit=lambda data: data, measured=_mlp_measured, rules: bool = True, axis: str = "width") -> list:
    d, rendered, data, executed = measured()
    data = edit(data)
    return compare(d.graph, d, axis, tuple(data), data, rendered if rules else None, executed=executed)


def _mlp_clean(checks) -> bool:
    """Every quantity of the MLP's first step measured, `gate` neither failing nor underpowered."""
    d = _mlp_measured()[0]
    return measured(checks) == expected_quantities(d.graph, first_step=True) and gate(checks, MLP_SIZES) == ([], [])


PLANTS = {
    "tensor_engine.validate:_objective": (
        Plant(lambda: _objective(MSE), lambda: _objective(MSE, 1, LOGITS, torch.zeros_like(LOGITS)), raises=ValueError),
        *guards(_objective, (), {(CROSS_ENTROPY, 2, torch.ones(2, 3, 5, 5)): U,
                                 (CROSS_ENTROPY, 1, LOGITS, torch.zeros(2, dtype=torch.long)): ValueError})),
    "tensor_engine.validate:_mean": guards(_two_losses, (3,), [(5,)], U),
    "tensor_engine.validate:_seeded": guards(
        lambda law, ratios: V._seeded(*_boundary(law, grows=True), ratios), (CROSS_ENTROPY, None),
        [(Objective("cross_entropy", "mean", "mean", "mean"), None)]),
    "tensor_engine.validate:draw_targets": (Plant(lambda: _targets(MSE), lambda: _targets(MSE, TARGETS),
                                                  raises=ValueError),
                                            Plant(lambda: _targets(Objective(_supplied)), _targets, raises=U)),
    "tensor_engine.validate:_HeldObjective.__call__": Plant(lambda: _held()(LOGITS, 2, 2),
                                                            lambda: _held()(LOGITS, 1, 2), raises=U),
    "tensor_engine.validate:_HeldObjective._draw": Plant(lambda: _held(MSE)._draw(LOGITS),
                                                         lambda: _held(MSE, TARGETS)._draw(LOGITS), raises=ValueError),
    "tensor_engine.validate:_stacks_of": Plant(lambda: _recorder(torch.relu, torch.relu),
                                                             lambda: _recorder(None, None), raises=U),
    "tensor_engine.validate:_ModuleRecorder.rows": guards(_rows, (), [(None, None), (1,)], U),
    "tensor_engine.validate:_ModuleRecorder.laid_out": guards(_laid_out, (ROLES,), [(("batch", "pos", "other"),)], U),
    "tensor_engine.validate:_ModuleRecorder.loss": Plant(lambda: _loss(False), lambda: _loss(True), raises=U),
    "tensor_engine.validate:UserModule.surrogate": (
        Plant(lambda: _module("repeated", logits=True, objective=replace(CROSS_ENTROPY, law=None)).surrogate(),
              lambda: _module("repeated", logits=True).surrogate(),
              **_says("its objective's law is undeclared")),
        Plant(lambda: _surrogate(TwiceReturned), lambda: _surrogate(BiaslessMLP),
              **_says("no returned value is located"))),
    "tensor_engine.validate:_module_measured": (
        *guards(lambda fault: _measured(fault=fault), (None,), {
            ("unstepped",): ValueError, ("recording",): ValueError}),
        Plant(lambda: _measured(MeanReturned), _measured, raises=U),
        Plant(lambda: _stream_start(True), lambda: _stream_start(False), raises=ValueError),
        Plant(lambda: _slices_lost(True), lambda: _slices_lost(False), raises=ValueError)),
    "tensor_engine.validate:module_conformance": (
        Plant(lambda: _module_run(True), lambda: _module_run(False), fired=_module_fired("up.weight"),
              silent=_module_clean(BiaslessMLP)),
        Plant(lambda: _biased_run(True), lambda: _biased_run(False), fired=_module_fired("down.bias"),
              silent=_module_clean(BiasedMLP)),
        Plant(_off_domain_run, lambda: _module_run(False), fired=lambda result: bool(result) and all(
            map(_domain, result.values())), silent=_module_clean(BiaslessMLP)),
        *(Plant(misuse, _misused, raises=error) for error, misuse in MISUSES)),
    "tensor_engine.validate:compare": (
        Plant(lambda: _compared(STEEPER), _compared, fired=_mlp_fired, silent=_mlp_clean),
        Plant(*(lambda ray=ray: _compared(measured=lambda: _router_rows(ray), axis="t")
                for ray in (OFF_DOMAIN, ON_DOMAIN)), fired=_domain, silent=_in_domain),
        Plant(lambda: _compared(measured=_cheap, rules=False), lambda: _compared(measured=_cheap), raises=ValueError)),
}
