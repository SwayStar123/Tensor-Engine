"""Plants of the engine's own derivation refusals: the solver's graph and assumption checks, the optimizer calculus's
rank and cap checks, the slice, primitive, onset, fixed-point, SDE and certificate guards, each on a small graph or a
corrupted input the refusal exists to catch."""
from __future__ import annotations

import copy
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tensor_engine import (ADAM, MUON, SGD, Assumptions, BroadcastMean, Graph, Mono, derive_for, effective_positions,
                           finite_width, parts, solve, structural)
from tensor_engine.along import ALONG_ENTRIES, checked_entries
from tensor_engine.assumptions import BACKWARD_ALIGNMENT, EPS_DAMPED_ONSET, Checked
from tensor_engine.backward_scale import _refusal, _tall, _uncounted, weight_read
from tensor_engine.bounds import _damping_change
from tensor_engine.calculus import (SHAMPOO2, SOAP, Chain, Elementwise, Identity, Orthogonal, Orthogonaliser, Sphere,
                                    _check_spectral_cap, _checked_rank, check_rank_one, clip_binds)
from tensor_engine import contract
from tensor_engine.desiderata import Desideratum
from tensor_engine.errors import (CertificateValidationError, DerivationError, OpenBranchConstants,
                                  UnsupportedMeasurementError)
from tensor_engine.exponents import ONE
from tensor_engine.fixpoint import Unsolved, check_monotone
from tensor_engine.graph import Reduction
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.onset import DegenerateInit, onset
from tensor_engine.param_geometry import Share, param_geometry
from tensor_engine.primitives import (PRIMITIVES, check_forward_homogeneity, check_rule_sets,
                                      forward_homogeneity_theorem)
from tensor_engine.primitives.base import own_counts, per_entry_support
from tensor_engine.primitives.depth_read import _whole
from tensor_engine.primitives.norm import _not_feature_statistics
from tensor_engine.primitives.position_reduce import _checked_table
from tensor_engine.primitives.route import moe_block
from tensor_engine.primitives import softmax
from tensor_engine.primitives.softmax import _proved_min, causal_narrows, check_rows, row_count
from tensor_engine.provenance import broadcast_parameter_means
from tensor_engine.relative import LAMB
from tensor_engine.rulelang import NOTHING, ONE_, Attr, Input, Need, RuleSet, Under, semantics
from tensor_engine import sde
from tensor_engine.sde import (H, Innovations, MemoryClocks, Undetermined, _run_clock_carrier, schedule,
                               transform_rule_data)
from tensor_engine.tangent import _checked
from tensor_engine.update_norms import NORMUON, Clipped, PostSecondMoment, SecondMoment
from tests.plants import Plant, guards
from tests.plants.engine_rest import V, alternative
from tests.test_backward_scale import _square, chain
from tests.test_causal_rows import _shaped
from tests.test_claims_attention import (_executed, _multiplied, _one_key_attention, _op, _rectangular,
                                         _sequence_attention, _tabled, _thin_attention)
from tests.test_batch_duration import DRIFT, FIXED_ADAM, GAUSSIAN_SCALE, _memory_refusal, _probe, with_innovations
from tests.test_bounds_rank import _one_use
from tests.test_eps_gated import conditioned
from tests.test_fused_slices import Attention, SwiGLU, derived, tied_halves
from tests.test_frozen_reads import _final
from tests.test_lineage import _weighted_read
from tests.test_provenance import _copy_bias_graph
from tests.test_rank_reading import FEW, _graph as _counted
from tests.test_routing import _rebased


def _last(module, name: str, run):
    """What the last call of ``module.name`` returned while ``run()`` ran (a check reached only through its caller)."""
    seen, real = [], getattr(module, name)

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, name, spy)
        run()
    return seen[-1]


def _use(graph: Graph, name: str):
    return graph.tensors[name].producer


def _uses_of(graph: Graph, name: str) -> list:
    return [op for op in graph.ops if op.param is not None and op.param.name == name]


# ----- solve ----------------------------------------------------------------------------------------------------------

def _k_one():
    """moe_block at a reference k = 1: its renormalised router is untrained only where the experts grow alone."""
    return _rebased(moe_block(), {"experts": 1, "topk": 1})


def _frozen_k_one():
    graph = _k_one()
    graph.freeze("W_router")
    return graph


@cache
def _previous_solve():
    """transformer (Adam)'s derivation and the inputs and build of its final `_check_previous_solve` (certified)."""
    with pytest.MonkeyPatch.context() as patch:
        d, inputs = _final(patch, transformer(), ADAM)
    return d, inputs, solve._built(*inputs)


def _previous_solve_held(reads):
    """`_check_previous_solve` on a copy of the derivation whose held-init check read ``reads(built)``."""
    d, inputs, built = _previous_solve()
    d = copy.deepcopy(d)
    d.held_check = solve.HeldCheck((), (), reads=tuple(sorted(reads(built))))
    return solve._check_previous_solve(*inputs, d, built)


def _frozen(names, pretrained=False):
    graph = mlp()
    for name in names:
        graph.freeze(name, pretrained=pretrained)
    return solve._check_frozen(graph, {"b_in", "b_h1", "b_out"})


def _broadcast_mean(copies: bool, inferred: bool = False):
    """A mean supplied on a bias use with or without ``copies``: the inferred one if ``inferred``."""
    graph, output = _copy_bias_graph() if copies else _uncopied_bias()
    mean = dict(broadcast_parameter_means(graph))[output.name] if inferred else BroadcastMean(Mono())
    return solve._check_broadcast_means(graph, Assumptions(broadcast_means=((output.name, mean),)))


def _uncopied_bias():
    """`test_provenance`'s use without copies: a bias over the features it is added to."""
    graph = Graph()
    features = graph.dim("features")
    output = graph.bias(graph.input("x", (features,), encoding="dense"), "shifted", dims=(features,))
    graph.loss(output)
    return graph, output


def _two_copies():
    """A bias over data copies along two growing dims, read out by a random W_out: one sum over (c1, c2)."""
    g = Graph()
    c1, c2, features = g.dim("c1", width=1), g.dim("c2", width=1), g.dim("features")
    output = g.bias(g.input("x", (c1, c2, features), encoding="dense"), "shifted", dims=(features,))
    g.loss(g.linear(output, g.dim("out"), "W_out"))
    return g, output


def _two_summed():
    """A linear map summing over two growing dims (a, b): its rules read its init coherence along both alike."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    y = g.linear(g.input("x", (a, b), encoding="dense"), g.dim("out"), "W")
    g.loss(y)
    return g, y


def _two_contracted():
    """A contraction summing over two growing dims (a, b): its rules read the coherent size it is named along."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    s = g.contract(g.input("x", (a, b), encoding="dense"), g.input("y", (a, b), encoding="dense"), (a, b), "s")
    g.loss(s)
    return g, s


def _coherent(build, entry):
    graph, output = build()
    return solve._check_coherent_tensors(graph, Assumptions(init_coherent=(entry(graph, output),)))


COHERENT_FAULTS = (
    lambda g, y: (_two_summed()[1], ("a",)),                    # another graph's tensor
    lambda g, y: (g.tensors["x"], ("a",)),                      # a graph input: no sum
    lambda g, y: (y, ("out",)),                                 # a dim it does not sum over
)


def _copy_readout() -> Graph:
    """`test_copy_sum`'s readout mixed with a separating weight's other use: a sum over copies derived neither
    identical nor mean-zero (`provenance.CopySum.bound`)."""
    g = Graph()
    vocab, n, out = g.dim("vocab", base_size=8), g.dim("n", base_size=16), g.dim("out", base_size=8)
    copies = g.dim("copies", width=1, base_size=2)
    tok = g.input("tok", vocab)
    reads = [g.linear(g.expand(g.linear(tok, n, e), (copies, n), f"{e}_c", new=(0,)), out, f"W_c{e}",
                      shared="W_cE" if e == "F" else None) for e in "EF"]
    g.loss(g.act(g.add(*reads, "y"), "tanh"))
    return g


def _copy_sums(resolved: bool):
    g = _copy_readout()
    return solve._check_copy_sums(g, solve.resolve_assumptions(g, Assumptions()) if resolved
                                  else Assumptions(init_coherent=()))


def _averages(resolved: bool):
    g = _weighted_read("attend")
    return solve._check_averages(g, solve.resolve_assumptions(g, Assumptions()) if resolved
                                 else Assumptions(init_coherent=()))


LEAST = {"s": {"a": Mono(), "b": Mono.of(width=-1)}}


@cache
def _adam_transformer():
    return derive_for(transformer(), ADAM)


def _adam_contract() -> tuple[str, ...]:
    """The update of Adam's contract on a transformer's hidden matrix."""
    d = _adam_transformer()
    return d.contract["W_q0"].update


def _with_extra(extra):
    """Adam's descriptor holding ``extra`` as a field of its own."""
    out = copy.deepcopy(ADAM)
    out.extra = extra
    return out


def _loop() -> dict:
    """A dict containing itself."""
    loop = {}
    loop["loop"] = loop
    return loop


class _Undeclared(Chain):
    """A user descriptor not declaring its identity."""


class _Keyed(Chain):
    """A user descriptor declaring its identity."""
    contract_key = "keyed@1"


def _contract_mismatch(recorded: bool, optimizer):
    """`contract.mismatch` on one of Adam's transformer parameters: its recorded contract, or none."""
    d = _adam_transformer()
    name, update = next(iter(d.contract.items()))
    r = d.params[name]
    return contract.mismatch(update if recorded else None, optimizer, r.param, r.geometry)


def _onset_claimed():
    """Adam's transformer derivation recording an eps-damped onset on a parameter whose SOAP sizing finds none."""
    d = copy.copy(_adam_transformer())
    name = next(n for n in sorted(solve.eps_params(d, SOAP)) if EPS_DAMPED_ONSET not in d.param_stated.get(n, ()))
    d.param_stated = {**d.param_stated, name: d.param_stated.get(name, ()) + (EPS_DAMPED_ONSET,)}
    return solve.eps_mismatch(d, SOAP)


@cache
def _moe_fixed_top():
    return derive_for(moe_block(fixed_top=True), ADAM)


def _under_read(failed: bool):
    """`under_read` of moe_block (k fixed)'s derivation with W_gate held, with a failed requirement resting on
    W_gate's change if ``failed``."""
    d = copy.copy(_moe_fixed_top())
    d.held_inits = ("W_gate",)      # the derivation floats it (its dim crosses the axes): held, it is read per axis
    if failed:
        resting = solve.rests_on(d.graph, {("delta", "W_gate"): ("W_gate",)}, d.assumptions)
        quantity, tensor = next(key for key, uses in resting.items() if "W_gate" in uses)
        d.violations = (solve.Violation(tensor, quantity, f"violated: {tensor}", Mono.of(width=1)),)
    return solve.under_read(d, d.assumptions.propagation)


def _bounded(verdicts) -> bool:
    return any(v.kind is Checked.BOUNDED for v in verdicts.values())


def _assumed_mean():
    graph, output = _copy_bias_graph()
    return graph, Assumptions(broadcast_means=((output.name, BroadcastMean(Mono())),))


def _sampled_check(check, *, mu: int = 1, grad: int = 1, coupled: str = "weight",
                   corrupt=lambda certificate, evaluators: None):
    """``check`` (`solve._verify_sampled_rules` or `_verify_gradients`) on the certified search of mu[weight] <= 1 or
    >= 5 under <= 3 (`tests.plants.engine_rest._search`), its gradient sampled as mu, against a returned rule of mu
    width^``mu`` and gradient width^``grad``, ``coupled``'s mu read as sampled (another's: none returned);
    ``corrupt`` edits the certificate or the evaluators first."""
    token = solve._gradient_evaluators.set({})
    try:
        desideratum = Desideratum("stability", (alternative(1, 1), alternative(5, -1)), "a split")
        certificate = solve._certify_branches([(alternative(3, 1), "upper")], [V], [V], "width", {}, (desideratum,),
                                              {V: Fraction(1)}, (("grad[weight]",), lambda label, point: point[0]))
        corrupt(certificate, solve._gradient_evaluators.get())
        rule = SimpleNamespace(mu=Mono.of(width=mu), grad=Mono.of(width=grad))
        derivation = SimpleNamespace(params={"weight": rule}, factors={}, coupled={f"mu[{coupled}]": "sampled"})
        return check(derivation, (certificate,))
    finally:
        solve._gradient_evaluators.reset(token)


def _reach(build, name: str):
    """What the read of the conditioning vector by ``name`` reaches in HDiT's skeleton (`tests.test_eps_gated`)."""
    graph = build()
    op = graph.tensors[name].producer
    return solve._gate_reach(graph, solve._consumers(graph), {}, op, 0)


def _writes(cancelling: bool, start_trains: bool = False) -> Graph:
    """A stream with the write y and, ``cancelling``, its negation -y; its start frozen unless ``start_trains``
    (`solve._accumulation_checked`)."""
    g = Graph()
    vocab, width, out = g.dim("vocab"), g.dim("d", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("tokens", vocab), width, "W_e"), "stream", depth=Mono.of(depth=1))
    y = g.linear(g.input("side", vocab), width, "W")
    h = g.residual(h, y, "plus")
    if cancelling:
        h = g.residual(h, g.scale(y, Mono(), name="neg", base_factor=-1.0), "minus")
    g.loss(g.linear(g.norm(h, "read", gain=False), out, "W_out"))
    if not start_trains:
        g.freeze("W_e")
    return g


SOLVE = {
    "tensor_engine.solve:_accumulation_checked": (
        Plant(lambda: solve._accumulation_checked(_writes(True), "stream"),
              lambda: solve._accumulation_checked(_writes(False), "stream")),
        Plant(lambda: solve._accumulation_checked(_writes(False, start_trains=True), "stream"),     # a moving start
              lambda: solve._accumulation_checked(_writes(False), "stream"))),
    "tensor_engine.solve:_verify_sampled_rules": (
        Plant(lambda: _sampled_check(solve._verify_sampled_rules, coupled="other"),
              lambda: _sampled_check(solve._verify_sampled_rules), raises=CertificateValidationError),
        Plant(lambda: _sampled_check(solve._verify_sampled_rules, mu=2),
              lambda: _sampled_check(solve._verify_sampled_rules), raises=CertificateValidationError)),
    "tensor_engine.solve:_verify_gradients": tuple(
        Plant(lambda fault=fault: _sampled_check(solve._verify_gradients, **fault),
              lambda: _sampled_check(solve._verify_gradients), raises=CertificateValidationError) for fault in (
            {"coupled": "other"}, {"mu": 2},
            {"corrupt": lambda certificate, evaluators: evaluators.pop(id(certificate))},
            {"corrupt": lambda certificate, evaluators: certificate.sample_inputs["grad[weight]"].update({0: 2})},
            {"corrupt": lambda certificate, evaluators: evaluators.update(
                {id(certificate): (certificate, lambda label, point: point[0] + 1)})},
            {"grad": 2})),
    "tensor_engine.solve:_gate_reach": (
        Plant(lambda: _reach(lambda: conditioned(True), "enc.W_mod"),
              lambda: _reach(lambda: conditioned(False), "enc.W_mod")),
        Plant(lambda: _reach(lambda: conditioned(True), "enc.W_mod"),
              lambda: _reach(lambda: conditioned(True, tied=("W_mod",)), "enc.W_mod")),
        Plant(lambda: _reach(lambda: conditioned(False, zero_exits=True), "enc.W_mod"),
              lambda: _reach(lambda: conditioned(False), "enc.W_mod"))),
    "tensor_engine.solve:_check_gradient_free_rays": (
        Plant(lambda: solve._check_gradient_free_rays(_k_one()), lambda: solve._check_gradient_free_rays(moe_block()),
              raises=DerivationError),
        Plant(lambda: solve._check_gradient_free_rays(_frozen_k_one()),
              lambda: solve._check_gradient_free_rays(moe_block()), raises=DerivationError)),
    "tensor_engine.solve:_check_previous_solve": Plant(
        lambda: _previous_solve_held(lambda built: ()), lambda: _previous_solve_held(lambda built: built.known_read),
        raises=AssertionError),
    "tensor_engine.solve:_check_frozen": (
        Plant(lambda: _frozen(["b_h1"]), lambda: _frozen([]), raises=DerivationError),
        Plant(lambda: _frozen(["b_h1"]), lambda: _frozen(["b_h1"], pretrained=True), raises=DerivationError)),
    "tensor_engine.solve:_check_broadcast_means": (
        Plant(lambda: _broadcast_mean(False), lambda: _broadcast_mean(True), raises=ValueError),
        Plant(lambda: _broadcast_mean(False), lambda: _broadcast_mean(False, inferred=True), raises=ValueError)),
    "tensor_engine.solve:_check_assumed_names": (
        Plant(lambda: solve._check_assumed_names(mlp(), Assumptions(across_overlaps=(("h0", Mono()),))),
              lambda: solve._check_assumed_names(mlp(), Assumptions()), raises=DerivationError),
        Plant(lambda: solve._check_assumed_names(mlp(), Assumptions(
            broadcast_means=(("missing", BroadcastMean(Mono())),))),
              lambda: solve._check_assumed_names(*_assumed_mean()), raises=DerivationError)),
    "tensor_engine.solve:_check_coherent_tensors": tuple(
        Plant(lambda fault=fault: _coherent(_two_summed, fault),
              lambda: _coherent(_two_summed, lambda g, y: (y, ("a", "b"))), raises=DerivationError)
        for fault in COHERENT_FAULTS) + (
        Plant(lambda: _coherent(_two_summed, lambda g, y: (y, ("a",))),
              lambda: _coherent(_two_summed, lambda g, y: (y, ("a", "b"))), raises=DerivationError),
        Plant(lambda: _coherent(_two_summed, lambda g, y: (y, ("a",))),
              lambda: _coherent(_two_contracted, lambda g, y: (y, ("a",))), raises=DerivationError),
        Plant(lambda: _coherent(_two_copies, lambda g, y: (y, ("c1",))),
              lambda: _coherent(_two_copies, lambda g, y: (y, ("c1", "c2"))), raises=DerivationError)),
    "tensor_engine.solve:_check_copy_sums": Plant(lambda: _copy_sums(False), lambda: _copy_sums(True),
                                                  raises=DerivationError),
    "tensor_engine.solve:_check_averages": Plant(lambda: _averages(False), lambda: _averages(True),
                                                 raises=DerivationError),
    "tensor_engine.solve:_check_solved_streams": (
        Plant(lambda: solve._check_solved_streams(LEAST, {"s": {"a": Mono(), "b": Mono()}}, False),
              lambda: solve._check_solved_streams(LEAST, LEAST, False), raises=RuntimeError),
        Plant(lambda: solve._check_solved_streams(LEAST, {"s": {"a": Mono.of(width=1), "b": Mono.of(width=-1)}}, True),
              lambda: solve._check_solved_streams(LEAST, {"s": {"a": Mono.of(width=-1), "b": Mono.of(width=-1)}},
                                                  True), raises=RuntimeError)),
    "tensor_engine.solve:eps_mismatch": (
        Plant(lambda: solve.eps_mismatch(_adam_transformer(), SHAMPOO2),
              lambda: solve.eps_mismatch(_adam_transformer(), SOAP)),
        Plant(_onset_claimed, lambda: solve.eps_mismatch(_adam_transformer(), SOAP))),
    "tensor_engine.solve:under_read": Plant(lambda: _under_read(True), lambda: _under_read(False), fired=_bounded,
                                            silent=lambda v: bool(v) and not _bounded(v)),
}


# ----- calculus -------------------------------------------------------------------------------------------------------

RANK_ONE = Chain(Orthogonal(rank="one")).transform


def _rank_one(graph: Graph, name: str, first_step: bool = False):
    return check_rank_one(RANK_ONE, param_geometry(graph)[name], first_step)


def _growing_counted() -> Graph:
    """One use per step growing like width^1/2, W_in frozen: W reads that growing count in the limit."""
    graph = _counted(1, Mono.of(width=Fraction(1, 2)))
    graph.freeze("W_in")
    return graph


@cache
def _hidden(optimizer):
    return derive_for(mlp(2), optimizer).params["W_h1"]


CALCULUS = {
    "tensor_engine.calculus:check_rank_one": (
        Plant(lambda: _rank_one(_counted(FEW), "W_in"), lambda: _rank_one(_counted(1), "W"), raises=DerivationError),
        Plant(lambda: _rank_one(_counted(1, Mono.of(batch=1)), "W_in"), lambda: _rank_one(_counted(1), "W"),
              raises=DerivationError),
        Plant(lambda: _rank_one(_growing_counted(), "W"), lambda: _rank_one(_growing_counted(), "W", first_step=True),
              raises=DerivationError)),
    "tensor_engine.calculus:_checked_rank": tuple(
        Plant(lambda rank=rank, block=block: _checked_rank("Kronecker", rank, block),
              lambda: _checked_rank("Kronecker", Mono.of(width=1)), raises=ValueError)
        for rank, block in (("auto", 2), (Mono.of(width=-1), None), ("half", None))),
    "tensor_engine.calculus:_check_spectral_cap": (
        Plant(lambda: _check_spectral_cap(replace(_hidden(ADAM), mu=Mono.of(width=Fraction(-1, 2))), None),
              lambda: _check_spectral_cap(_hidden(ADAM), None), raises=DerivationError),
        Plant(lambda: _check_spectral_cap(replace(_hidden(MUON), mu=ONE), None),
              lambda: _check_spectral_cap(_hidden(MUON), None), raises=DerivationError)),
    "tensor_engine.calculus:clip_binds": (
        Plant(lambda: clip_binds(Clipped(Identity()), Mono.of(width=1)),
              lambda: clip_binds(Clipped(Identity()), Mono.of(width=-1))),
        Plant(lambda: clip_binds(Clipped(Identity()), Undetermined("not derived here")),
              lambda: clip_binds(Clipped(Elementwise()), Mono.of(width=1)))),
}


# ----- parts ----------------------------------------------------------------------------------------------------------

def _row_steps(n: int):
    """Two slices' (gradient, rows) at fan-out n, the second's gradient below the first's by width^-1 if ``n`` > 0, or
    with rows growing unlike the fan-out if ``n`` < 0."""
    fan_out = Mono.of(width=1)
    second = (Mono.of(width=-1) if n > 0 else ONE, fan_out if n >= 0 else ONE)
    return fan_out, {"q": (ONE, fan_out), "k": second}


@cache
def _sliced(build):
    return derived(build)[1]


def _infeasible_check():
    def infeasible(*args, **kwargs):
        raise solve.Infeasible("stale pin")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(solve, "maxima_alone", infeasible)
        return parts.check(_sliced(_attention_without_output))


def _attention_without_output(width):
    return Attention(width, out_proj=False)


@cache
def _tied_muon():
    return derive_for(tied_halves(), MUON)


def _spanned(optimizer):
    d = _tied_muon()
    return _last(parts, "_spanned", lambda: parts.row_block_steps(d, optimizer, parts.slices_of(d.graph)))


PARTS = {
    "tensor_engine.parts:check": (
        Plant(lambda: parts.check(_sliced(_attention_without_output)), lambda: parts.check(_sliced(SwiGLU)),
              fired=lambda v: bool(v[0]), silent=lambda v: v == ([], ())),
        Plant(_infeasible_check, lambda: parts.check(_sliced(SwiGLU)), fired=lambda v: bool(v[0]),
              silent=lambda v: v == ([], ()))),
    "tensor_engine.parts:_accepted": Plant(
        lambda: parts._accepted(parts.RowBlockSteps(), "W", {"q": ONE, "k": Mono.of(width=1)}),
        lambda: parts._accepted(parts.RowBlockSteps(), "W", {"q": ONE, "k": Mono.of(width=-1)})),
    "tensor_engine.parts:_threshold": (
        Plant(lambda: parts._threshold(*_row_steps(1)), lambda: parts._threshold(*_row_steps(0))),
        Plant(lambda: parts._threshold(*_row_steps(-1)), lambda: parts._threshold(*_row_steps(0)))),
    "tensor_engine.parts:_spanned": Plant(
        lambda: _spanned(Chain(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR))),
        lambda: _spanned(Chain(Orthogonal(branch="linear")))),
    "tensor_engine.contract:describe": guards(lambda extra: contract.describe(_with_extra(extra)), (1,),
                                              [(1j,), (b"x",), (_loop(),)], contract.UndeclaredContract),
    "tensor_engine.contract:_identity": guards(
        contract.describe, (_Keyed(ADAM.transform),),
        [(_Undeclared(ADAM.transform),), (_with_extra(lambda: 1),), (_with_extra(torch.zeros(1)),)],
        contract.UndeclaredContract),
    "tensor_engine.contract:describes": Plant(
        lambda: contract.describes(_adam_contract(), "transform", MUON.transform),
        lambda: contract.describes(_adam_contract(), "transform", ADAM.transform)),
    "tensor_engine.contract:stock_mismatch": (
        Plant(lambda: contract.stock_mismatch(contract.Contract("adam", _adam_contract()), "SGD"),
              lambda: contract.stock_mismatch(contract.Contract("adam", _adam_contract()), "AdamW")),
        Plant(lambda: contract.stock_mismatch(None, "AdamW"),
              lambda: contract.stock_mismatch(contract.Contract("adam", _adam_contract()), "AdamW"))),
    "tensor_engine.contract:mismatch": (
        Plant(lambda: _contract_mismatch(True, MUON), lambda: _contract_mismatch(True, Chain(Elementwise(), "adam2"))),
        Plant(lambda: _contract_mismatch(False, ADAM), lambda: _contract_mismatch(True, ADAM))),
    "tensor_engine.solve:structure_mismatch": Plant(
        lambda: solve.structure_mismatch(_adam_transformer(), MUON),
        lambda: solve.structure_mismatch(_adam_transformer(), Chain(Elementwise(), "adam_rebuilt"))),
    "tensor_engine.parts:row_steps_mismatch": Plant(
        lambda: parts.row_steps_mismatch(_sliced(_attention_without_output), MUON),
        lambda: parts.row_steps_mismatch(_sliced(_attention_without_output), ADAM)),
}


# ----- primitives -----------------------------------------------------------------------------------------------------

def _stream_op():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("vocab")), d, "W_e"), "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(h, g.dim("out"), "head"))
    return h.producer


def _homogeneity(patched: str | None):
    """`forward_homogeneity_theorem` of a stream op, its primitive's linkage (``"stale"``) or regime reads
    (``"regime"``) corrupted."""
    op = _stream_op()
    stream = PRIMITIVES["stream"]
    with pytest.MonkeyPatch.context() as patch:
        if patched == "stale":
            patch.setattr(stream, "rule_set", replace(stream.rule_set, forward_homogeneity="stale_theorem"))
        elif patched == "regime":
            patch.setattr(stream, "regime_reads", lambda op: ("a read",))
        return forward_homogeneity_theorem(op)


def _linear_op():
    return mlp().tensors["h0"].producer


def _own_forward(kind: str, attribute: bool):
    """The registry with ``kind``'s forward replaced by its own Python: a method of a subclass, or an instance
    ``attribute``."""
    if attribute:
        primitive = copy.copy(PRIMITIVES[kind])
        primitive.forward = lambda *args: []
    else:
        primitive = type("OwnForward", (type(PRIMITIVES[kind]),), {"forward": lambda self, *args: []})()
    return check_rule_sets({**PRIMITIVES, kind: primitive})


def _norm_over(**options):
    g = Graph()
    d = g.dim("d", width=1)
    y = g.norm(g.input("x", (d,), encoding="dense"), "ln", over=Reduction.of(g, (d,), "ln", **options))
    g.loss(y)
    return _not_feature_statistics(y.producer)


def _executed_axes():
    g = Graph()
    d = g.dim("d", width=1)
    y = g.norm(g.input("x", (d,), encoding="dense"), "ln", over=Reduction.of(g, (d,), "ln", executed=((0,), 1)))
    g.loss(y)
    return _not_feature_statistics(y.producer)


def _support(edit=lambda op: None):
    """`per_entry_support` of chain()'s W, every attribute it holds declared, its use edited by ``edit``."""
    op = _use(chain(), "W")
    declared = frozenset(op.attrs)
    edit(op)
    return per_entry_support(op, declared)


def _stacked_support():
    """`per_entry_support` of a broadcast stack's member matrices, every attribute declared: a slice of a larger
    stored parameter."""
    g = Graph()
    y = g.grouped(g.input("x", g.dim("hidden", width=1), encoding="dense"), g.dim("experts", base_size=4),
                  g.dim("rows"), "W")
    g.loss(y)
    return per_entry_support(y.producer, frozenset(y.producer.attrs))


def _unproved(count, fact: str):
    """``count`` of causal rows with claims.SOFTMAX_ROW_COUNT missing its executed map's ``fact``."""
    facts = {k: v for k, v in softmax.SOFTMAX_ROW_COUNT.facts.items() if k != fact}
    with mock.patch.object(softmax, "SOFTMAX_ROW_COUNT", replace(softmax.SOFTMAX_ROW_COUNT, facts=facts)):
        return count("causal", Mono.of(seq=1), ONE)


def _rows_on_ray(rate: Fraction):
    """`check_rows` on a causal attention of four fixed queries over ``seq`` keys (`_shaped`), along seq at ``rate``."""
    return check_rows(_shaped(ONE).along({"seq": rate}))


def _rows_recorded(queries: tuple[int, Mono]):
    """`check_rows` on square causal attention (`_shaped`) with its queries' extent recorded again after build."""
    graph = _shaped(Mono.of(seq=1))
    graph.position_extents[("query", 1)] = queries
    return check_rows(graph)


def _rows_traced_along(axes: frozenset):
    """`check_rows` on square causal attention (`_shaped`) whose extents a trace established along ``axes`` only
    (`Graph.extent_axes`)."""
    graph = _shaped(Mono.of(seq=1))
    graph.extent_scopes = dict.fromkeys(axes, frozenset())
    return check_rows(graph)


def _rows_failed(failure: str | None):
    """`check_rows` on square causal attention (`_shaped`) traced along seq whose certificate failed on ``failure``
    (`Graph.extent_failure`)."""
    graph = _shaped(Mono.of(seq=1))
    graph.extent_scopes = {"seq": frozenset()}
    graph.extent_failure = failure
    return check_rows(graph)


def _stated_over(count):
    """A linear use's input, read under an assumption about a sum over ``count``."""
    g = Graph()
    op = g.linear(g.input("x", g.dim("d")), g.dim("out"), "w").producer
    rule = RuleSet("t", Under((BACKWARD_ALIGNMENT,), Input(0), over=count), NOTHING, ())
    return semantics.forward(rule, op, [ONE], None, SimpleNamespace(assumptions=Assumptions()))


def _causal_narrows(graph: Graph):
    """`causal_narrows` of ``graph``'s softmax over its contraction's own counts (`base.consume` reads it only at
    counts equal to the softmax's, so keys outgrowing their queries reach it only here)."""
    return causal_narrows(_op(graph, "softmax"), own_counts(_op(graph, "contract")))


def _underived(build):
    """``build()`` with no extent derived (`base.pair_scale`), as through layout reshapes the index maps do not follow."""
    with mock.patch.object(softmax, "pair_scale", lambda *args: None):
        return build()


def _narrowed(build, facts: dict = softmax.SOFTMAX_ROW_COUNT.facts) -> bool:
    """Whether ``build()``'s contraction is marked narrowed with claims.SOFTMAX_ROW_COUNT's ``facts``."""
    with mock.patch.object(softmax, "SOFTMAX_ROW_COUNT", replace(softmax.SOFTMAX_ROW_COUNT, facts=facts)):
        return bool(_op(build(), "contract").attrs.get("narrowed"))


PRIMITIVE_CHECKS = {
    # rows over keys and queries growing apart: min(keys, queries) differs by ray
    "tensor_engine.primitives.softmax:_causal_min": Plant(
        lambda: row_count("causal", Mono.of(seq=1), Mono.of(heads=1)), lambda: row_count("causal", Mono.of(seq=1), ONE),
        raises=DerivationError),
    # the claim with only the any-prefix aggregate, not the executed map's
    "tensor_engine.primitives.softmax:row_count": Plant(
        lambda: _unproved(row_count, "causal_rows"), lambda: row_count("causal", Mono.of(seq=1), ONE),
        raises=DerivationError),
    # each sink aggregate's fact missing
    "tensor_engine.primitives.softmax:_proved_min": tuple(
        Plant(lambda fact=fact: _unproved(lambda mask, keys, queries: _proved_min(fact, keys, queries), fact),
              lambda fact=fact: _proved_min(fact, Mono.of(seq=1), ONE), raises=DerivationError)
        for fact in ("causal_sink_rows", "causal_sink_noise", "causal_sink_mean")),
    # fixed queries over shrinking keys: the build's count ONE becomes the keys' t^-1 on the ray (clean: over growing
    # keys, the count ONE on both); two queries recorded
    # after a build over T of them; extents traced along another axis than the sequence's; a failed certificate
    "tensor_engine.primitives.softmax:check_rows": (
        Plant(lambda: _rows_on_ray(Fraction(-1)), lambda: _rows_on_ray(Fraction(1)), raises=DerivationError),
        Plant(lambda: _rows_recorded((2, ONE)), lambda: _rows_recorded((4, Mono.of(seq=1))), raises=DerivationError),
        Plant(lambda: _rows_traced_along(frozenset({"width"})), lambda: _rows_traced_along(frozenset({"seq"})),
              raises=DerivationError),
        Plant(lambda: _rows_failed("the graph executed at twice the batch differs"), lambda: _rows_failed(None),
              raises=DerivationError)),
    # extents neither derived nor declared; a declaration other than the executed queries
    "tensor_engine.primitives.softmax:executed_pairs": (
        Plant(lambda: _underived(lambda: _shaped(ONE)), lambda: _underived(lambda: _shaped(ONE, declared_keys=Mono.of(seq=1))),
              raises=DerivationError),
        Plant(lambda: _shaped(ONE, declared=Mono.of(seq=1)), lambda: _shaped(ONE), raises=DerivationError)),
    # square causal rows without the proved coverage of their contraction's pairs; keys outgrowing two queries
    "tensor_engine.primitives.softmax:causal_narrows": (
        Plant(lambda: _narrowed(lambda: _sequence_attention(mask="causal"),
                                {k: v for k, v in softmax.SOFTMAX_ROW_COUNT.facts.items() if k != "causal_coverage"}),
              lambda: _narrowed(lambda: _sequence_attention(mask="causal"))),
        Plant(lambda: _causal_narrows(_rectangular()), lambda: _causal_narrows(_rectangular("none")))),
    # an attend broadcasting its values over the weights' keys, or its weights over the values'; an attend's values
    # and a contraction's keys with positions beyond their contracted axis
    "tensor_engine.primitives.base:contracted_axes": (
        Plant(lambda: _sequence_attention(values="split"), _sequence_attention, raises=DerivationError),
        Plant(_one_key_attention, _sequence_attention, raises=DerivationError),
        Plant(lambda: _sequence_attention(values="grid"), lambda: _sequence_attention(values="fixed"),
              raises=DerivationError),
        Plant(lambda: _sequence_attention(queries="thin", keys="grid"),
              lambda: _sequence_attention(queries="thin", keys="fixed"), raises=DerivationError)),
    # a buffer added to the keys along an axis they lack
    "tensor_engine.primitives.offset:within": Plant(
        lambda: _executed(_thin_attention(keys=_tabled((1, 1, "T", 1))), 5),
        lambda: _executed(_thin_attention(keys=_tabled((1, "T", 1, 1))), 5), raises=UnsupportedMeasurementError),
    # a buffer declared, and a table recorded, with more axes than the keys it is added to or multiplies; a recorded
    # extent of 5 on the keys' axis of one entry
    "tensor_engine.primitives.offset:table_within": tuple(
        Plant(lambda beyond=beyond: derive_for(_thin_attention(keys=beyond), SGD),
              lambda within=within: derive_for(_thin_attention(keys=within), SGD), raises=DerivationError)
        for beyond, within in ((_tabled((1,) * 5), _tabled((1,) * 4)), (_multiplied((1,) * 5), _multiplied((1,) * 4)),
                               (_multiplied((1, 1, 5, 1)), _multiplied((1,) * 4)))),
    # a count Lean never reads that needs an attribute the reading does not
    "tensor_engine.rulelang.semantics:_python_only": Plant(
        lambda: _stated_over(Need(Attr("support"), "support")), lambda: _stated_over(ONE_), raises=RuntimeError),
    "tensor_engine.primitives.base:per_entry_support": (
        Plant(lambda: _support(lambda op: op.attrs.update(kernel=(3,))), _support, fired=lambda v: v is None,
              silent=lambda v: v == "full"),
        Plant(_stacked_support, _support, fired=lambda v: v is None, silent=lambda v: v == "full")),
    "tensor_engine.primitives:check_rule_sets": (
        Plant(lambda: _own_forward("act", False), lambda: check_rule_sets(PRIMITIVES), raises=TypeError),
        Plant(lambda: _own_forward("act", True), lambda: check_rule_sets(PRIMITIVES), raises=TypeError)),
    "tensor_engine.primitives:forward_homogeneity_theorem": (
        Plant(lambda: _homogeneity(None), lambda: forward_homogeneity_theorem(_linear_op())),
        Plant(lambda: _homogeneity("stale"), lambda: _homogeneity(None), raises=RuntimeError),
        Plant(lambda: _homogeneity("regime"), lambda: _homogeneity(None), raises=RuntimeError)),
    "tensor_engine.primitives:check_forward_homogeneity": Plant(
        lambda: check_forward_homogeneity(_stream_op(), [ONE], [ONE, Mono.of(width=1)]),
        lambda: check_forward_homogeneity(_stream_op(), [ONE], [ONE]), raises=RuntimeError),
    "tensor_engine.primitives.norm:_not_feature_statistics": (
        Plant(lambda: _norm_over(groups=2), lambda: _norm_over()),
        Plant(_executed_axes, lambda: _norm_over())),
    "tensor_engine.primitives.position_reduce:_checked_table": tuple(
        Plant(lambda table=table, axes=axes: _checked_table("pr", table, axes),
              lambda: _checked_table("pr", ((1.0, 0.0), (0.5, 0.5)), ("seq",)), raises=raises)
        for table, axes, raises in ((((1.0, 0.0), (0.5,)), ("seq",), ValueError),
                                    (((1.0, 0.0), (0.5, 0.5)), ("seq", "pos"), ValueError),
                                    ((), ("seq",), ValueError),
                                    (((0.0, 0.0), (0.0, 0.0)), ("seq",), ValueError),
                                    (((1.0, float("inf")), (0.5, 0.5)), ("seq",), ValueError),
                                    (((1.0, -1.0), (0.5, 0.5)), ("seq",), DerivationError))),
}


# ----- onset, fixpoint, along -----------------------------------------------------------------------------------------

def _saddle(second_zero: bool = True) -> Graph:
    """Two consecutive matrices, the first zero at init and the second too if ``second_zero``: an exact saddle."""
    g = Graph()
    hidden = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W1", zero_init=True), "tanh")
    g.loss(g.linear(hidden, g.dim("out"), "W2", zero_init=second_zero))
    return g


def _copied_ranking(copied: bool, zero: bool = False) -> Graph:
    """`test_routing`'s route whose one score per position is broadcast to every member (``copied``), or whose scores'
    map is ``zero`` at init: it ties."""
    g = Graph()
    members = g.dim("members", base_size=4, experts=1)
    source = g.input("source", g.dim("in", width=1), encoding="dense")
    logits = (g.expand(g.linear(source, (), "W_s"), (members,), "copies", new=(0,)) if copied
              else g.linear(source, members, "W_s", zero_init=zero))
    values = g.linear(source, (members, g.dim("hidden", width=1)), "W_values")
    routed = g.route(g.act(logits, "sigmoid", "scores"), values, members, g.dim("top", base_size=1), "routed")
    g.loss(g.linear(routed, g.dim("classes"), "W_out"))
    return g


STRUCTURE = {
    "tensor_engine.onset:Onset.check": (
        Plant(lambda: onset(_saddle()), lambda: onset(_saddle(False)), raises=DegenerateInit),
        Plant(lambda: onset(_copied_ranking(True)), lambda: onset(_copied_ranking(False)), raises=DegenerateInit),
        Plant(lambda: onset(_copied_ranking(False, zero=True)), lambda: onset(_copied_ranking(False)),
              raises=DegenerateInit)),
    "tensor_engine.fixpoint:check_monotone": (
        Plant(lambda: check_monotone({"v": Mono.of(v=-1)}), lambda: check_monotone({"v": Mono.of(v=1)}),
              raises=Unsolved),
        Plant(lambda: check_monotone({"v": Mono.of(width=-1)}), lambda: check_monotone({"v": Mono.of(width=1)}),
              raises=Unsolved)),
    "tensor_engine.along:checked_entries": Plant(lambda: checked_entries(ALONG_ENTRIES + 1),
                                                 lambda: checked_entries(ALONG_ENTRIES)),
}


# ----- structural -----------------------------------------------------------------------------------------------------

DEMANDED = torch.ones(4, dtype=torch.bool)
SPECS = [((4,), None), ((4,), None)]


def _zeroed(xs, w):
    """x0's gradient is zero on its first two entries: a proved zero."""
    return torch.cat([xs[0][2:] * 0 + xs[1][2:], xs[0][2:]]) * xs[1]


def product(xs, w):
    return xs[0] * xs[1]


def vjp(run, specs=SPECS):
    return structural._vjp(run, specs, list(range(len(specs))), False, DEMANDED, 0, True)


def _proved_zero(verdicts) -> bool:
    return any(v.zero.any() for v in verdicts)


def _rerouted(fake):
    """`gradients` of the product, its interpreter pass (`_vjp`) replaced by ``fake``."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(structural, "_vjp", fake)
        return structural.gradients(product, SPECS, None, DEMANDED)


def _two_verdicts(run, specs, numbers, has_param, demanded, seed, cut):
    """A table rule proving each entry both zero and cancelled, in both passes."""
    every = torch.ones(4, dtype=torch.bool)
    return [structural.Verdict(every, every, ~every) for _ in specs]


def _hooked(run, specs, numbers, has_param, demanded, seed, cut):
    """The interpreter pass claiming zeros the plain pass (autograd as executed) witnesses nonzero."""
    every = torch.ones(4, dtype=torch.bool)
    return [structural.Verdict(every if cut else ~every, ~every, ~every if cut else every) for _ in specs]


STRUCTURAL = {
    "tensor_engine.structural:gradients": (
        Plant(lambda: structural.gradients(_zeroed, SPECS, None, DEMANDED),
              lambda: structural.gradients(product, SPECS, None, DEMANDED),
              fired=lambda v: _proved_zero(v[0]), silent=lambda v: not _proved_zero(v[0])),
        Plant(lambda: _rerouted(_hooked), lambda: structural.gradients(product, SPECS, None, DEMANDED),
              raises=structural.Refused),
        Plant(lambda: _rerouted(_two_verdicts), lambda: structural.gradients(product, SPECS, None, DEMANDED),
              raises=AssertionError)),
    "tensor_engine.structural:_vjp": (
        Plant(lambda: vjp(_zeroed), lambda: vjp(product), fired=_proved_zero,
              silent=lambda v: not _proved_zero(v)),
        Plant(lambda: vjp(lambda xs, w: (xs[0] * xs[1]).to(torch.complex128)), lambda: vjp(product),
              raises=structural.Refused),
        Plant(lambda: vjp(lambda xs, w: checkpoint(torch.mul, xs[0], xs[1], use_reentrant=True)),
              lambda: vjp(product), raises=structural.Refused)),
}


# ----- sde, bounds, backward_scale ------------------------------------------------------------------------------------

def _run_clock(p1, p2):
    clocks = MemoryClocks(H * p1, H * p2)
    data = transform_rule_data(Elementwise(damped=False, memory_class="slow"), memory_clocks=clocks)
    return _run_clock_carrier(data, (clocks.first, clocks.second), None)


def _stays(law):
    return _last(sde, "_response_stays_stated", lambda: schedule(FIXED_ADAM, with_innovations(GAUSSIAN_SCALE, law),
                                                                 betas=(0.9, 0.99)))


@cache
def _one_use_hidden(optimizer):
    """W_h1 of `test_bounds_rank`'s one-use MLP derived under ``optimizer``, and its rank-one control."""
    r = derive_for(_one_use(mlp(biases=False)), optimizer).params["W_h1"]
    return r, optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="one").first_step_probe()


def _damping(optimizer):
    r, one = _one_use_hidden(optimizer)
    return _damping_change("W_h1", r, optimizer, one, "width")


OFF_PATH = Mono.of(batch=-1)     # a clock not a power of B/D


def _product_tail(beta1, beta2):
    return beta1 * beta2


POST_SECOND_MOMENT = Chain(PostSecondMoment(Orthogonal(), SecondMoment.ENTRY, beta=None), "post second moment")


def _weight_read(optimizer):
    graph = chain()
    return weight_read(optimizer, graph.params["W"], param_geometry(graph)["W"])


def _source(edit=lambda graph, op: None):
    """`_refusal` of chain()'s W, its graph or use edited by ``edit``."""
    graph = chain()
    edit(graph, _use(graph, "W"))
    return _refusal(graph.params["W"], _uses_of(graph, "W"))


def _counted_uses(tied: bool = False, detached: bool = False):
    graph = chain()
    _use(graph, "W").attrs["parameter_detached"] = detached
    return _uncounted(_uses_of(graph, "W"), tied)


CERTIFICATES = {
    "tensor_engine.sde:_memory_error": (
        Plant(lambda: _memory_refusal(_probe, MemoryClocks(OFF_PATH, OFF_PATH), (0.5, 0.9)),
              lambda: _memory_refusal(lambda beta1, beta2: beta1, MemoryClocks(OFF_PATH, OFF_PATH), (0.5, 0.9))),
        Plant(lambda: _memory_refusal(_product_tail, MemoryClocks(DRIFT, Mono()), (0.9, 0.99)),     # a fixed tail
              lambda: _memory_refusal(_product_tail, MemoryClocks(DRIFT, DRIFT), (0.9, 0.99))),
        Plant(lambda: _memory_refusal(lambda beta1, beta2: beta2, MemoryClocks(Mono(), DRIFT), (0.9, 0.99)),
              lambda: _memory_refusal(_product_tail, MemoryClocks(Mono(), DRIFT), (0.9, 0.99)))),
    "tensor_engine.sde:_run_clock_carrier": Plant(lambda: _run_clock(Fraction(1, 4), 1),
                                                  lambda: _run_clock(Fraction(1, 4), Fraction(1, 2))),
    "tensor_engine.sde:_response_stays_stated": Plant(lambda: _stays(Innovations.SIGN_SYMMETRIC),
                                                      lambda: _stays(Innovations.GAUSSIAN)),
    "tensor_engine.bounds:_damping_change": (
        Plant(lambda: _damping(POST_SECOND_MOMENT), lambda: _damping(ADAM)),
        Plant(lambda: _damping(POST_SECOND_MOMENT), lambda: _damping(NORMUON))),
    "tensor_engine.backward_scale:weight_read": (
        Plant(lambda: _weight_read(Sphere(ADAM)), lambda: _weight_read(ADAM)),
        Plant(lambda: _weight_read(LAMB), lambda: _weight_read(ADAM)),
        Plant(lambda: _weight_read(Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True)),
              lambda: _weight_read(Chain(Identity(), "sgd_l2", gradient_coupled_l2=True)))),
    "tensor_engine.backward_scale:_tall": (
        Plant(lambda: _tall(_use(chain(), "R")), lambda: _tall(_use(chain(), "W"))),
        Plant(lambda: _tall(_use(chain(), "R")),
              lambda: _tall(_use(_square(lambda g: g.dim("narrow", base_size=16), grows=False), "W")))),
    "tensor_engine.backward_scale:_refusal": tuple(
        Plant(lambda edit=edit: _source(edit), _source) for edit in (
            lambda graph, op: graph.freeze("W", pretrained=True),
            lambda graph, op: op.attrs.update(parameter_map="a map"),
            lambda graph, op: op.attrs.update(kernel=(3,)))),
    "tensor_engine.backward_scale:_uncounted": (
        Plant(lambda: _counted_uses(tied=True), _counted_uses),
        Plant(lambda: _counted_uses(detached=True), _counted_uses)),
    # fault: the last iteration or a scheduled one (must check); clean: an off-schedule one before the last (skips)
    "tensor_engine.tangent:_checked": tuple(
        Plant(lambda must=must: _checked(*must), lambda may=may: _checked(*may)) for must, may in (
            ((5, 5), (5, 6)), ((17, 17), (17, 100)), ((1, 100), (3, 100)), ((8, 100), (12, 100)),
            ((32, 100), (40, 100)))),
}


@cache
def _moe():
    return derive_for(moe_block(), ADAM)


def _moving_w_down(width: int):
    d = _moe()
    return finite_width.moving(d, "width", {})(d.params["W_down"].mu, {"width": width, "granularity": 1},
                                               "W_down.lr")


def _counted_reads(exposures: tuple | None, ratios: dict | None = None) -> dict:
    """A traced MoE's counted reads (`finite_width.counted`, at the build ``ratios``) with its down experts' uses at
    ``exposures`` (None: its own)."""
    from tests.test_frontend_moe import _trace
    d = derive_for(_trace(dispatch="scattered", normalize=False, softmax=True).graph, ADAM)
    if exposures is not None:
        result = d.params["down"]
        routed = tuple(Share(ONE, Fraction(e)) for e in exposures)
        d = replace(d, params={**d.params, "down": replace(result, geometry=replace(result.geometry, routed=routed))})
    return finite_width.counted(d, ratios)


def _unlocated(positions) -> str | None:
    """What a row across W_down's read's step-one sign crossover rests on, at ``positions`` declared."""
    d = finite_width.declare(_moe(), ADAM, positions, damping=0.0)
    (read,) = (op.output.name for op in d.graph.ops if op.param is not None and op.param.name == "W_down")
    (first, *_) = (c for cs in d.crossovers.values() for c in cs if c.tensor == read and c.span is not None)
    return finite_width.unlocated(first, d)


# W_down's lr envelope at the base build (every branch moves alike), then a width move with no P_eff declared
FINITE_WIDTH = {"tensor_engine.finite_width:moving.<locals>.read": guards(_moving_w_down, (1,), [(2,)],
                                                                         OpenBranchConstants),
                # faults: the down experts' uses at two exposures (one read, one P_eff), a build along no axis of
                # the graph; clean: their own, at the base
                "tensor_engine.finite_width:counted": guards(_counted_reads, (None,),
                                                             [(("1/2", "1/4"),), (None, {"deph": 2})], DerivationError),
                # fault: no read's P_eff declared, its crossover unlocated; clean: one P_eff declared for every read
                "tensor_engine.finite_width:unlocated": Plant(
                    lambda: _unlocated({}),
                    lambda: _unlocated(effective_positions.declared(16.0, "a plant's declared P_eff"))),
                # a routed read of 128 positions at exposure 1/2, then no position, exposure 0, above 1
                "tensor_engine.effective_positions:routed": guards(effective_positions.routed, (128, 0.5),
                                                                   [(0, 0.5), (128, 0.0), (128, 1.25)]),
                # a mixture of 16 uses of 3 sources, then one source (no gradient), no use
                "tensor_engine.effective_positions:mixture": guards(effective_positions.mixture, (16, 3),
                                                                    [(16, 1), (0, 3)]),
                # a build's whole count, then half a block, none
                "tensor_engine.primitives.depth_read:_whole": guards(_whole, (2.0, "blocks"),
                                                                     [(1.5, "blocks"), (0.0, "blocks")],
                                                                     DerivationError)}

PLANTS = SOLVE | CALCULUS | PARTS | PRIMITIVE_CHECKS | STRUCTURE | STRUCTURAL | CERTIFICATES | FINITE_WIDTH

NOT_CHECKS = {
    "tensor_engine.solve:_read_by_every_rule": "rewrites a verdict's owners to every rule, the reason given; its "
                                               "caller decides when",
    "tensor_engine.solve:_sampled_readers": "attributes the sampled joint-ray verdicts `_couplings` made to the rules "
                                            "that read them: ownership, no verdict of its own",
    "tensor_engine.solve:_near_identity_checks": "the near-identity requirement labels of an op's change rule, a "
                                                 "lookup; `_bounds_grown_response` decides",
    "tensor_engine.primitives:_declared_homogeneity": "the theorem a primitive's rule set attaches to its forward",
    "tensor_engine.primitives.base:Primitive.added_table": "the default: no fixed table added",
    "tensor_engine.primitives.base:Primitive.coherence_sign": "the conservative base default, constant: an op "
                                                              "without its own sign rule is read as able to flip signs",
    "tensor_engine.primitives.base:Primitive.entry_floor": "the default: no entry floor derived",
    "tensor_engine.primitives.base:Primitive.entry_ceiling": "the default: no entry ceiling derived",
    "tensor_engine.primitives.base:Primitive.gradient_support": "the default: support undeclared",
    "tensor_engine.primitives.base:Primitive.hidden_after": "the default: what the op does to held entries unknown",
    "tensor_engine.primitives.base:Primitive.law": "an output's init law label (gaussian, steady, or none known)",
    "tensor_engine.primitives.base:Primitive.role_path": "an operand's structural path label",
    "tensor_engine.primitives.base:Primitive.variant": "the default: no variant",
    "tensor_engine.primitives.base:entry_floor": "a tensor's entry floor label (positive, nonnegative or none)",
    "tensor_engine.primitives.base:entry_ceiling": "a tensor's entry ceiling label (nonpositive or none)",
    "tensor_engine.primitives.base:multiplied_ceiling": "the entry ceiling label of a one-signed multiple",
    "tensor_engine.primitives.base:unknown_value": "what leaves a parameter's value unknown at init, as a label",
    "tensor_engine.primitives.base:weaker": "the weakest of entry floor labels",
    "tensor_engine.primitives.norm:_feature_group": "a norm statistic's feature group label (fixed or growing)",
}
