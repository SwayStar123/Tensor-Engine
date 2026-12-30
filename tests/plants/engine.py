"""Plants of the engine's own derivation refusals: the solver's graph and assumption checks, the optimizer calculus's
rank and cap checks, the slice, primitive, onset, fixed-point, SDE and certificate guards, each on a small graph or a
corrupted input the refusal exists to catch."""
from __future__ import annotations

import copy
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tensor_engine import (ADAM, MUON, SGD, Assumptions, BroadcastMean, Graph, Mono, Propagation, derive_for,
                           effective_positions, finite_width, parts, provenance, solve, structural)
from tensor_engine.along import ALONG_ENTRIES, checked_entries
from tensor_engine.assumptions import EPS_DAMPED_ONSET, Checked, Verdict
from tensor_engine.backward_scale import _loss_refusal, _outgrown, _refusal, _sides, _uncounted, weight_read
from tensor_engine.bounds import _damping_change
from tensor_engine.calculus import (SHAMPOO, SHAMPOO2, SOAP, Chain, Elementwise, Grafted, Identity, Kronecker, Orthogonal,
                                    Orthogonaliser, Sphere,
                                    _check_spectral_cap, _checked_rank, check_betas, check_rank_one, clip_binds)
from tensor_engine import contract, core
from tensor_engine.defn.memo import term_for
from tensor_engine.defn.structure import support
from tensor_engine.desiderata import Desideratum
from tensor_engine.errors import CertificateValidationError, CoherentCopySum, DerivationError, OpenBranchConstants
from tensor_engine.claims.core import BetaPowerStep
from tensor_engine.exponents import ONE
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.fixpoint import Unsolved, check_monotone
from tensor_engine.graph import AVERAGED, SUMMED, Reduction
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.onset import DegenerateInit, onset, rows_recur, zero_at_init
from tensor_engine.param_geometry import Share, param_geometry
from tensor_engine.primitives import (PRIMITIVES, check_forward_homogeneity, check_rule_sets, of,
                                      forward_homogeneity_theorem)
from tensor_engine.primitives.depth_read import _whole
from tensor_engine.primitives.norm import not_feature_statistics
from tensor_engine.primitives.position_reduce import _checked_table
from tensor_engine.primitives.route import moe_block
from tensor_engine.provenance import _routed_members, broadcast_parameter_means
from tensor_engine.relative import LAMB
from tensor_engine.sde import Undetermined
from tensor_engine.tangent import _checked
from tensor_engine.update_norms import NORMUON, Clipped, PostSecondMoment, SecondMoment, UnitRMS
from tests.plants import Plant, guards
from tests.plants.engine_rest import V, alternative
from tests.test_backward_scale import _square, chain, separated
from tests.test_bounds_rank import _one_use
from tests.test_eps_gated import conditioned
from tests.test_fused_slices import Attention, SwiGLU, derived, tied_halves
from tests.test_frozen_reads import _final
from tests.test_lineage import _weighted_read
from tests.test_nondegeneracy import (_delayed_input, _draw_on_motion, _mixed_stream, _moved_action, _moved_sum,
                                      _simultaneous_motion)
from tests.test_provenance import _copy_bias_graph, _tanh_feature_sum, undecided_reductions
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
    d, inputs = _final(transformer)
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
    """An expand's copies along two growing dims, read out by a random W_out: one sum over (c1, c2)."""
    g = Graph()
    c1, c2, features = g.dim("c1", width=1), g.dim("c2", width=1), g.dim("features")
    hidden = g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (features,), "W1")
    output = g.expand(hidden, (c1, c2, features), "shifted", new=(0, 1))
    g.loss(g.linear(output, g.dim("out"), "W_out"))
    return g, output


def _two_summed():
    """A linear map summing over two growing dims (a, b)."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    y = g.linear(g.input("x", (a, b), encoding="dense"), g.dim("out"), "W")
    g.loss(y)
    return g, y


def routed_group() -> tuple:
    """tok -> E -> a broadcast group of G members (growing), routed to k = 2 of them by its own router -> a readout;
    with its grouped use."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", base_size=8)
    members, h = g.dim("G", width=1, base_size=8), g.dim("h", base_size=8)
    e = g.linear(g.input("tok", (vocab,), "one_hot"), (d,), "E")
    y = g.grouped(e, members, (h,), "W_g")
    scores = g.act(g.linear(e, members, "router"), "sigmoid", "scores")
    g.loss(g.linear(g.route(scores, y, members, g.dim("top", base_size=2), "routed"),
                    (g.dim("classes", base_size=8),), "W_out"), CROSS_ENTROPY)
    return g, y.producer


def read_mean_zero(monkeypatch, chosen) -> None:
    """Plants an under-read: each sum over copies ``chosen(graph, c)`` picks read mean zero (`provenance.copy_sums`'
    verdict, its ``bound`` dropped)."""
    memo = provenance.cached

    def cached(kind, graph, compute):
        out = memo(kind, graph, compute)
        return [replace(c, bound=None) if chosen(graph, c) else c for c in out] if kind == ("copy sums",) else out
    monkeypatch.setattr(provenance, "cached", cached)


def _unrouted_group():
    """A broadcast group of G members every gradient reaches: its grouped use."""
    g = Graph()
    y = g.grouped(g.input("x", (g.dim("d", base_size=8),), "dense"), g.dim("G", width=1), (g.dim("h"),), "W_g")
    g.loss(y)
    return y.producer


def _coherent(build, entry):
    graph, output = build()
    return solve._check_coherent_tensors(graph, Assumptions(init_coherent=(entry(graph, output),)))


def _bias_coherence(sliced: bool):
    g = Graph()
    d = g.dim("n", base_size=4)
    x = g.input("x", d, encoding="dense")
    if sliced:
        stored = g.dim("stored", base_size=8)
        y = g.bias(x, "b", param_dims=(stored,), param_slice=(Fraction(0), Fraction(1, 2)))
    else:
        y = g.bias(x, "b")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (y.producer.param.out_dims[0].name,)),)))


def _depth_coherence():
    g = Graph()
    hidden = g.dim("hidden", width=1, base_size=4)
    x = g.input("x", hidden, encoding="dense")
    y = g.depth_read(g.depth_stack(x, "stack"), "read", zero_init=False)
    g.loss(y)
    dims = provenance.coherent_at_init(g, every=True)[y.name]
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, dims),)))


def _conv_coherence(dim: str):
    g = Graph()
    n, taps = g.dim("n", base_size=4), g.dim("taps", base_size=2)
    y = g.shortconv(g.input("x", n, encoding="dense"), taps, "conv")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (dim,)),)))


def _reshape_coherence():
    g = Graph()
    a, b = g.dim("a", base_size=2), g.dim("b", base_size=3)
    x = g.input("x", (a, b), encoding="dense")
    y = g.reshape(x, (g.dim("flat", base_size=6),), "flat")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (a.name,)),)))


def _ambiguous_reduce_coherence(both: bool, names: tuple[str, ...], retain_repeated: bool = False):
    from tests.plants.refusals_6 import reordered_feature_reduce
    from tensor_engine.rules import summed_dims, summed_links

    g, y = reordered_feature_reduce(True, both, retain_repeated)
    op = y.producer
    v = torch.arange(36.).reshape(1, 1, 3, 4, 3)
    ctx = SimpleNamespace(numel=lambda dims: math.prod(d.base_size for d in dims),
                          factor=lambda op: 1., ratios={"width": 1})
    torch.testing.assert_close(of(op).run(op, [v], None, ctx), v.sum(dim=op.attrs["reduce_axes"]))
    assert summed_dims(op) == op.attrs["over"]
    if retain_repeated:
        assert summed_links(op) == ((("in", 0, 2),),)
        read = provenance.init_provenance(g).lineage[y.name]["x"]
        assert read and all(piece.diluted == g.dims["unique"].size.get("width") for piece in read)
    else:
        assert not summed_links(op)
    solve.resolve_assumptions(g, Assumptions())
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, names),)))


def _score_bias_coherence():
    g = Graph()
    n, rows = g.dim("n", base_size=2), g.dim("rows", base_size=1)
    x = g.input("x", n, encoding="dense")
    y = g.score_bias(g.contract(x, x, over=n, name="scores"), "b", rows, ((0,),))
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (rows.name,)),)))


def _pool_coherence(dim: str):
    g = Graph(seq=Mono.of(seq=1))
    n, block = g.dim("n", base_size=4), g.dim("block", seq=1, base_size=2)
    x = g.input("x", n, encoding="dense")
    y = g.pool(x, x, block, "pooled")
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (dim,)),)))


def _ambiguous_norm_coherence(dims: tuple[str, ...]):
    g = Graph()
    d, a, n = g.dim("repeated", base_size=3), g.dim("unique", base_size=2), g.dim("n", width=1, base_size=2)
    x = g.input("x", (d, d, a, n), encoding="dense")
    x.layout = ("batch", g.counts.seq, d, a, d, n)
    over = Reduction.of(g, (d, a), "norm", executed=((2, 3), 6))
    y = g.norm(x, "norm", gain=False, over=over, eps=0.)
    z = g.feature_softmax(y, n, "softmax")
    v = torch.arange(1., 37.).reshape(1, 1, 3, 2, 3, 2)
    logits = of(y.producer).run(y.producer, [v], None, None)
    got = of(z.producer).run(z.producer, [logits], None, None)
    torch.testing.assert_close(got, torch.softmax(v / v.square().mean((2, 3), keepdim=True).sqrt(), -1))
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, dims),)))


def _stream_init_coherence(mapped: bool):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=2), encoding="dense")
    start = g.stream(x, "stream", Mono.of(depth=1))
    y = g.stream_map(start, start, "mapped") if mapped else start
    v = torch.ones(1, 1, 2)
    assert of(y.producer).run(y.producer, [v] * len(y.producer.inputs), None, None) is v
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((y, (SUMMED,)),)))


def _route_coherence(full: bool, names: tuple[str, ...]):
    g = moe_block(every_member=full)
    return solve._check_coherent_tensors(g, Assumptions(init_coherent=((g.tensors["routed"], names),)))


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


def _identical_copies(site: str) -> Graph:
    """Copies along a growing d (an expand's, or a bias's over dense x) averaged over d: identical."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    if site == "expand":
        copies = g.expand(g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1"), (d, f),
                          "copies", new=(0,))
    else:
        copies = g.bias(g.input("x", (d, f), "dense"), "b", dims=(f,))
    copies.layout = ("batch", ONE, d, f)
    g.loss(g.linear(g.feature_reduce(copies, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    return g


def _identical_sums(site: str, **given):
    """`_check_copy_sums` on `_identical_copies`' resolved assumptions with ``given`` in their place."""
    g = _identical_copies(site)
    return solve._check_copy_sums(g, replace(solve.resolve_assumptions(g, Assumptions()), **given))


def _lerp_sums(tied: bool):
    """`_check_copy_sums` given a below-coherent init mean of a lerp factor's copies over n, read by a matrix tied to
    the one feeding the site (its operand moves with it: a bound) or by its own, which the site does not read
    (`provenance.separated`: neither the site's value nor its Jacobian moves, so each copy is odd in it)."""
    g = Graph()
    n, k = g.dim("n", width=1), g.dim("classes", base_size=8)
    h = g.linear(g.input("x", (n,), encoding="dense"), (n,), "W")
    s = g.lerp(h, g.linear(g.act(h, "relu"), (n,), "W_mix"), "skip", "fac")
    read = g.linear(s, (n,), "W_tied", shared="W") if tied else g.linear(s, (n,), "W_read")
    g.loss(g.linear(g.act(read, "tanh"), (k,), "W_out"), CROSS_ENTROPY)
    given = (("skip", BroadcastMean(Mono.of(width=-1))),)
    return solve._check_copy_sums(g, replace(solve.resolve_assumptions(g, Assumptions()), broadcast_means=given))


def _incomparable_span() -> Graph:
    """W's inputs confined to U's span of rank n (`linear.span_rank`) at P_eff seq: incomparable."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    r, f, o, k = g.dim("r", width=1), g.dim("f", width=2), g.dim("o", width=1), g.dim("classes", base_size=8)
    y = g.linear(g.linear(g.input("x", (r,), encoding="dense"), (f,), "U"), (o,), "W")
    g.loss(g.linear(g.act(y, "tanh"), (k,), "W_out"), CROSS_ENTROPY)
    return g


def _undecided(resolved: bool):
    """`_check_undecided` on a feature sum the sweep decides nothing for: its records-only reading (the old CLT
    default) or the resolved one."""
    with undecided_reductions():
        g = _tanh_feature_sum()
        return solve._check_undecided(g, solve.resolve_assumptions(g, Assumptions()) if resolved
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


W_HALF = Mono.of(width=Fraction(-1, 2))


def _at_shares(share):
    """A derivation stand-in at u's built share ``share``."""
    return SimpleNamespace(assumptions=Assumptions(propagation=Propagation((("u", share),))))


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
        verdict = Verdict(Checked.SAMPLED, (coupled,), "certified point")
        derivation = SimpleNamespace(params={"weight": rule}, factors={}, coupled={f"mu[{coupled}]": verdict})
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


def _entry_rows(role: str, direction: str = "delta") -> list:
    """`solve._entry_rows` of a linear's ``direction`` entry naming operand ``role`` (its one operand is 0)."""
    g = Graph()
    g.loss(g.linear(g.input("tokens", g.dim("vocab")), g.dim("out"), "W"))
    return solve._entry_rows(derive_for(g, ADAM), ("linear", direction, "", 0, role), g.tensors["W"].producer)


SOLVE = {
    # a positional operand the op lacks is a mistag, not an absent slot; an entry's direction is one of the four
    "tensor_engine.solve:_entry_rows": (
        Plant(lambda: _entry_rows("x5", "forward"), lambda: _entry_rows("x0", "forward"), raises=ValueError),
        Plant(lambda: _entry_rows("x0", "sideways"), lambda: _entry_rows("x0", "forward"), raises=ValueError)),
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
        Plant(lambda: _bias_coherence(False), lambda: _conv_coherence("taps"), raises=DerivationError),
        Plant(lambda: _bias_coherence(True), _depth_coherence, raises=DerivationError),
        Plant(_reshape_coherence, _depth_coherence, raises=DerivationError),
        Plant(lambda: _ambiguous_reduce_coherence(False, ("repeated", "repeated")),
              lambda: _ambiguous_reduce_coherence(True, ("repeated", "repeated")), raises=DerivationError),
        Plant(lambda: _ambiguous_reduce_coherence(False, ("repeated",), retain_repeated=True),
              lambda: _ambiguous_reduce_coherence(False, ("unique",), retain_repeated=True), raises=DerivationError),
        Plant(_score_bias_coherence, lambda: _pool_coherence(AVERAGED), raises=DerivationError),
        Plant(lambda: _pool_coherence("block"), lambda: _pool_coherence(AVERAGED), raises=DerivationError),
        Plant(lambda: _ambiguous_norm_coherence(("n",)),
              lambda: _ambiguous_norm_coherence(("repeated", "unique")), raises=DerivationError),
        Plant(lambda: _stream_init_coherence(False), _depth_coherence, raises=DerivationError),
        Plant(lambda: _stream_init_coherence(True), _depth_coherence, raises=DerivationError),
        Plant(lambda: _route_coherence(False, ("experts",)), lambda: _route_coherence(False, (AVERAGED,)),
              raises=DerivationError),
        Plant(lambda: _route_coherence(True, ("experts", AVERAGED)), lambda: _route_coherence(True, ("experts",)),
              raises=DerivationError),
        Plant(lambda: _conv_coherence("n"), lambda: _conv_coherence("taps"), raises=DerivationError),
        Plant(lambda: _coherent(_two_copies, lambda g, y: (y, ("c1",))),
              lambda: _coherent(_two_copies, lambda g, y: (y, ("c1", "c2"))), raises=DerivationError),),
    "tensor_engine.provenance:_routed_members": Plant(lambda: _routed_members(routed_group()[1]),
                                                        lambda: _routed_members(_unrouted_group())),
    "tensor_engine.solve:_check_copy_sums": (
        Plant(lambda: _copy_sums(False), lambda: _copy_sums(True), raises=CoherentCopySum),
        Plant(lambda: _identical_sums("expand", init_coherent=()), lambda: _identical_sums("expand"),
              raises=CoherentCopySum),
        Plant(lambda: _identical_sums("bias", broadcast_means=(("b", BroadcastMean(Mono.of(width=-1))),)),
              lambda: _identical_sums("bias"), raises=CoherentCopySum),
        Plant(lambda: _lerp_sums(True), lambda: _lerp_sums(False), raises=CoherentCopySum)),
    "tensor_engine.solve:_check_sign_positions": Plant(lambda: derive_for(_incomparable_span(), ADAM),
                                                       lambda: derive_for(_incomparable_span(), SGD),
                                                       raises=DerivationError),
    "tensor_engine.solve:_check_averages": Plant(lambda: _averages(False), lambda: _averages(True),
                                                 raises=DerivationError),
    "tensor_engine.solve:_check_undecided": Plant(lambda: _undecided(False), lambda: _undecided(True),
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
    "tensor_engine.solve:start_independent": Plant(
        lambda: solve.start_independent(_at_shares(W_HALF), _at_shares(Mono.of(width=Fraction(-3, 4)))),
        lambda: solve.start_independent(_at_shares(W_HALF), _at_shares(W_HALF))),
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


def _unbuilt(check, *args):
    """``check`` with no compiled core."""
    with mock.patch.object(core, "_LIB", None):
        return check(*args)


CALCULUS = {
    "tensor_engine.calculus:check_betas": (
        *guards(check_betas, (Elementwise(), (0.9, 0.99), "W"),
                [(t, betas, "W") for betas in ((0.9, 0.0), (0.9, 0.5), (0.75, 0.5625))
                 for t in (Elementwise(), SOAP.transform, SHAMPOO.transform, SHAMPOO2.transform)]),
        # total exponent 1/4: b1 < b2^(1/4) admits (0.5, 0.1), outside Adam's b1^2 < b2; (0.9, 0.5) grows
        *guards(check_betas, (Kronecker("1/8", "1/8"), (0.5, 0.1), "W"), [(Kronecker("1/8", "1/8"), (0.9, 0.5), "W")]),
        # memory 1000 at b1 = 0.9: beta3 = 0.9999, so the paper's b2 = 0.999 lets the slow term grow
        *guards(check_betas, (AdEMAMix(), (0.9, 0.9999), "W"), [(AdEMAMix(), (0.9, 0.999), "W")]),
        # a held transform's claims read its own settings, not the outer one's (Identity's e = 0 would admit these)
        *guards(check_betas, (Grafted(Identity(), Kronecker("1/2", "1/2")), (0.9, 0.99), "W"),
                [(Grafted(Identity(), Kronecker("1/2", "1/2")), (0.99, 0.9), "W"),
                 (UnitRMS(AdEMAMix()), (0.9, 0.999), "W")]),
        Plant(lambda: _unbuilt(check_betas, Elementwise(), (0.9, 0.99), "W"),
              lambda: check_betas(Elementwise(), (0.9, 0.99), "W"), raises=DerivationError, core=True)),
    "tensor_engine.claims.core:BetaPowerStep._exponent": guards(
        lambda h: h.holds((0.9, 0.99)), (BetaPowerStep(Fraction(1, 2)),), [(BetaPowerStep(),)]),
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
            patch.setitem(vars(stream), "rule_set", replace(stream.rule_set, forward_homogeneity="stale_theorem"))
        elif patched == "regime":
            patch.setitem(vars(stream), "regime_reads", lambda op: ("a read",))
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
    x = g.input("x", (d,), encoding="dense")
    x.layout = None
    y = g.norm(x, "ln", over=Reduction.of(g, (d,), "ln", **options))
    g.loss(y)
    return not_feature_statistics(y.producer)


def _executed_axes():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", (d,), encoding="dense")
    x.layout = None
    y = g.norm(x, "ln", over=Reduction.of(g, (d,), "ln", executed=((2,), 3)))
    g.loss(y)
    return not_feature_statistics(y.producer)


def _support(edit=lambda op: None):
    """`structure.support` of chain()'s W, its use edited by ``edit``."""
    op = _use(chain(), "W")
    defn = term_for(of(op), op)
    edit(op)
    return support(op, defn)


def _stacked_support():
    """`structure.support` of a broadcast stack's member matrices: a slice of a larger stored parameter."""
    g = Graph()
    y = g.grouped(g.input("x", g.dim("hidden", width=1), encoding="dense"), g.dim("experts", base_size=4),
                  g.dim("rows"), "W")
    g.loss(y)
    return support(y.producer, term_for(of(y.producer), y.producer))


def _activation_sign(fn):
    graph = Graph()
    op = graph.act(graph.input("x", graph.dim("d"), encoding="dense"), fn, name="y").producer
    return of(op).coherence_sign(op, own=True)


def _missing_slots():
    with mock.patch.object(core, "_LIB", None):
        op = _linear_op()
        return of(op).bilinear_score(op)


PRIMITIVE_CHECKS = {
    "tensor_engine.primitives.base:Primitive.coherence_sign": Plant(
        lambda: _activation_sign("tanh"), lambda: _activation_sign("relu"), core=True),
    "tensor_engine.primitives.base:Primitive.bilinear_score": Plant(
        _missing_slots, lambda: of(_linear_op()).bilinear_score(_linear_op()), raises=core.CoreError, core=True),
    "tensor_engine.defn.structure:support": (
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
    "tensor_engine.primitives.norm:not_feature_statistics": (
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


def _normed_rows(encoding: str = "one_hot", growing: bool = False) -> bool:
    """`rows_recur` at M of u -> M -> norm -> loss (Model C's norm input; u over a growing dim where ``growing``)."""
    g = Graph()
    u = g.input("u", g.dim("u", width=int(growing)), encoding=encoding)
    g.loss(g.norm(g.linear(u, g.dim("d", width=1), "M"), "norm", gain=False), CROSS_ENTROPY)
    return rows_recur(g, "M")


def _unevaluated(cancels: bool = True) -> Graph:
    """b * b - 1 of b = sigmoid(h + 1), a constant at init the engine does not evaluate (``cancels``), or b * W x."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    b = g.act(g.offset(g.linear(x, d, "Z", zero_init=True), "a", value=1.0), "sigmoid", "b")
    g.loss(g.mul(g.offset(g.mul(b, b, "m"), "q", value=-1.0) if cancels else b, g.linear(x, d, "W"), "out"))
    return g


def _normed_constant(kind: str) -> Graph:
    """U norm(h + 1) at h = 0: LayerNorm centres the constant to an exact 0; RMS norm keeps it 1."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    b = g.norm(g.offset(g.linear(x, d, "Z", zero_init=True), "a", value=1.0), "b", gain=False, kind=kind)
    g.loss(g.linear(g.linear(b, d, "U"), g.dim("out"), "V"))
    return g


def _constant_stream(constant: bool = True) -> Graph:
    """A zero-init stream whose blocks write c + 1 (``constant``): summed over depth, a constant at init it does not
    evaluate; or W x."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    s = g.stream(g.linear(x, d, "Z", zero_init=True), "s", depth=Mono.of(depth=1))
    write = (g.offset(g.linear(x, d, "Y", zero_init=True), "c", value=1.0) if constant else g.linear(x, d, "W"))
    g.loss(g.linear(g.residual(s, write, "res"), g.dim("out"), "V"))
    return g


def _stepping_gain() -> Graph:
    """With a stopped gradient, only a step independent of it can invalidate the gain's initial sign."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.zero(g.input("x", d, encoding="dense"), "zeros")
    a = g.gain(g.offset(h, "one", value=1.), "gain", (d,))
    g.loss(g.stop_gradient(g.mul(a, a, "product"), "out"))
    return g


def _moved_bias(moved: bool = True) -> Graph:
    """norm(Z x + b) over d, Z frozen at zero: b zero-init (``moved``), its step-1 gradient one value along d (the
    loss reads s and n only through their mean over d, and the norm passes none), so n stays an exact 0; or drawn."""
    g = Graph()
    x, p, d, out = g.input("x", g.dim("in")), g.dim("p", base_size=2), g.dim("d", width=1), g.dim("out")
    h = g.linear(x, (p, d), "Z", zero_init=True)
    g.freeze("Z")
    s = g.bias(h, "b", dims=(p, d), zero_init=moved)
    n = g.norm(s, "n", gain=False, kind="layer")
    mean = (lambda t, name: g.feature_reduce(t, (d,), (p,), name, "mean", (-1,), False))
    g.loss(g.add(g.linear(mean(s, "ms"), out, "V"), g.linear(mean(n, "mn"), out, "U"), "o"))
    return g


def _padded(overlap: bool = True) -> Graph:
    """a = Z x + 1 on a one-wide spatial axis, zero-padded on the left and on the right: their product [0, a] [a, 0]
    is exactly 0 (``overlap``); one padding alone keeps a."""
    g = Graph()
    w = g.dim("width", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    s = g.reshape(g.offset(g.linear(x, w, "Z", zero_init=True), "a", value=1.0), (w,), "s")
    s.producer.attrs.update(physical_shape=("batch", w, 1, 1), source_batch_axis=0)
    shape = {"input_shape": ("batch", w, 1, 1), "input_sizes": (2, 32, 1, 1)}
    left = g.spatial_transform(s, "left", ("pad", (1, 0), 0.0), **shape)
    m = g.mul(left, g.spatial_transform(s, "right", ("pad", (0, 1), 0.0), **shape), "m") if overlap else left
    t = g.reshape(m, m.dims, "t")
    t.producer.attrs.update(physical_shape=("batch", 2, w), source_batch_axis=0)
    out = g.dim("out")
    g.loss(g.add(g.linear(t, out, "U"), g.linear(x, out, "V"), "o"))
    return g


def _zeroed_draw() -> Graph:
    """(r + b)^2 - r^2 of r = sigmoid(Z x + 1) and a drawn bias b: exactly 0 where b is zeroed at init (``zero=``)."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    r = g.act(g.offset(g.linear(x, d, "Z", zero_init=True), "a", value=1.0), "sigmoid", "r")
    b = g.bias(r, "b", zero_init=False)
    q = g.add(g.mul(b, b, "m"), g.scale(g.mul(r, r, "r2"), Mono(), "minus", base_factor=-1.0), "q")
    g.loss(g.mul(q, g.linear(x, d, "V"), "out"))
    return g


def _centred_copy(mixed=False) -> Graph:
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", g.dim("source", base_size=4 if mixed else 1), encoding="dense")
    y = g.expand(x, (g.dim("joint", base_size=32),), "copies", new=())
    z = g.reshape(y, (g.dim("major", base_size=8), d), "digits")
    g.loss(g.norm(z, "centre", over=(d,), gain=False, kind="layer"))
    return g


def _rejoined_mean(copied=True, opposite=None):
    g = Graph()
    d, one = g.dim("d", base_size=4), g.dim("one", base_size=1)
    x = g.input("x", one if copied else d, encoding="dense")
    y = g.expand(x, (d,), "copies", new=()) if copied else x
    other = y
    if opposite is not None:
        arg = g.scale(y, Mono(), "neg", base_factor=-1.) if opposite else y
        y, other = g.act(y, "sigmoid", "a"), g.act(arg, "sigmoid", "b")
    mean = g.feature_reduce(other, d, one, "mean", "mean", (2,), True)
    minus = g.scale(mean, Mono(), "minus", base_factor=-1.)
    g.loss(g.add(y, g.expand(minus, (d,), "broadcast", new=()), "difference"))
    return g


def _contrast_product(second):
    g = Graph()
    d, k = g.dim("d", base_size=2), g.dim("one", base_size=1)
    x = g.input("x", d, encoding="dense")

    def read(i, name):
        t = g.slice(x, (k,), name + "pick", {0: (Fraction(i, 2), Fraction(i + 1, 2))})
        copies = g.expand(t, (d,), name + "copies", new=())
        m = g.feature_reduce(copies, d, k, name + "mean", "mean", (2,), True)
        neg = g.scale(m, ONE, name + "minus", base_factor=-1.)
        return g.add(x, g.expand(neg, (d,), name + "shift", new=()), name)

    g.loss(g.mul(read(0, "a"), read(second, "b"), "product"))
    return zero_at_init(g)


def _first_contrast(through_mean, alone=False):
    from tensor_engine.onset import changed_alone
    g = Graph()
    d, one, out = g.dim("d", base_size=4), g.dim("one", base_size=1), g.dim("out")
    x = g.input("x", one, encoding="dense")
    delta = g.linear(x, d, "delta", zero_init=True)
    y = g.add(g.expand(x, (d,), "copies", new=()), delta, "sum")
    h = g.norm(y, "centre", gain=False, kind="layer")
    if through_mean:
        h = g.mul(h, h, "square")
        mean = g.feature_reduce(delta, d, one, "mean", "mean", (2,), True)
        g.loss(g.linear(mean, out, "aux"), CROSS_ENTROPY)
    g.loss(g.linear(h, out, "head"), CROSS_ENTROPY)
    return changed_alone(g, "delta") if alone else onset(g, strict=False)


STRUCTURE = {
    "tensor_engine.defn.copy:guard_release": (
        Plant(lambda: _first_contrast(True), lambda: _first_contrast(False), raises=DerivationError, core=True),
        Plant(lambda: _first_contrast(True, True), lambda: _first_contrast(False, True),
              raises=DerivationError, core=True)),
    "tensor_engine.defn.copy:guard_reductions": (
        Plant(lambda: _contrast_product(1), lambda: _contrast_product(0), raises=DerivationError, core=True),
        Plant(lambda: zero_at_init(_rejoined_mean(opposite=False)), lambda: zero_at_init(_rejoined_mean(opposite=True)),
              raises=DerivationError, core=True),
        Plant(lambda: _unbuilt(zero_at_init, _rejoined_mean()), lambda: zero_at_init(_rejoined_mean(False)),
              raises=DerivationError, core=True),
        Plant(lambda: zero_at_init(_rejoined_mean()), lambda: zero_at_init(_rejoined_mean(False)),
              raises=DerivationError, core=True)),
    "tensor_engine.index_maps:centred_copies": (
        Plant(lambda: _unbuilt(zero_at_init, _centred_copy()), lambda: zero_at_init(_centred_copy()),
              raises=DerivationError, core=True),
        Plant(lambda: zero_at_init(_centred_copy(True)), lambda: zero_at_init(_centred_copy()),
              raises=DerivationError, core=True)),
    "tensor_engine.onset:onset": (
        Plant(lambda: onset(_unevaluated()), lambda: onset(_unevaluated(False)), raises=DerivationError),
        Plant(lambda: onset(_simultaneous_motion(True)), lambda: onset(_simultaneous_motion(False)),
              raises=DerivationError),
        Plant(lambda: onset(_delayed_input(True)), lambda: onset(_delayed_input(False)), raises=DerivationError),
        Plant(lambda: onset(_draw_on_motion(True)), lambda: onset(_draw_on_motion(False)), raises=DerivationError),
        Plant(lambda: onset(_mixed_stream(True)), lambda: onset(_mixed_stream(False)), raises=DerivationError),
        Plant(lambda: onset(_moved_sum(True)), lambda: onset(_moved_sum(False)), raises=DerivationError),
        Plant(lambda: onset(_moved_action(False)), lambda: onset(_moved_action(True)), raises=DerivationError),
        Plant(lambda: onset(_stepping_gain(), stepping=("gain",)), lambda: onset(_stepping_gain()),
              raises=DerivationError),
        Plant(lambda: onset(_moved_bias()), lambda: onset(_moved_bias(False)), raises=DerivationError)),
    "tensor_engine.onset:_values.<locals>.rule": (
        Plant(lambda: zero_at_init(_unevaluated()), lambda: zero_at_init(_unevaluated(False)), raises=DerivationError),
        Plant(lambda: zero_at_init(_normed_constant("layer")), lambda: zero_at_init(_normed_constant("rms")),
              raises=DerivationError),
        Plant(lambda: zero_at_init(_padded()), lambda: zero_at_init(_padded(False)), raises=DerivationError),
        Plant(lambda: zero_at_init(_zeroed_draw(), ("b",)), lambda: zero_at_init(_zeroed_draw()),
              raises=DerivationError)),
    "tensor_engine.onset:_values.<locals>.combine": Plant(lambda: zero_at_init(_constant_stream()),
                                                          lambda: zero_at_init(_constant_stream(False)),
                                                          raises=DerivationError),
    "tensor_engine.onset:rows_recur": (Plant(lambda: _normed_rows("dense"), _normed_rows),
                                       Plant(lambda: _normed_rows(growing=True), _normed_rows)),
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


# ----- bounds, backward_scale ------------------------------------------------------------------------------------

@cache
def _one_use_hidden(optimizer):
    """W_h1 of `test_bounds_rank`'s one-use MLP derived under ``optimizer``, and its rank-one control."""
    r = derive_for(_one_use(mlp(biases=False)), optimizer).params["W_h1"]
    return r, optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="one").first_step_probe()


def _damping(optimizer):
    r, one = _one_use_hidden(optimizer)
    return _damping_change("W_h1", r, optimizer, one, "width")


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


def _outgrowing(tokens: Mono, fan: Mono = Mono.of(width=1)):
    """`_outgrown` at u = 2 for ``tokens`` per example against fans ``fan``."""
    op = _use(chain(), "W")
    op.attrs["uses"] = tokens
    return _outgrown(op, 2.0, fan, fan)


def _spectral(graph: Graph, name: str, reply: str | None = None):
    """`core.spectral` of ``name``'s stacked matrix in ``graph`` on its scaling axes, the core's reply replaced by
    ``reply`` when given."""
    sides, axes = _sides(_use(graph, name), True), sorted(graph.scaling_axes)
    if reply is None:
        return core.spectral(*sides, axes)
    with mock.patch.object(core, "available", lambda: True), mock.patch.object(core, "ask", return_value=reply):
        return core.spectral(*sides, axes)


def _tall(reply) -> bool:
    return reply == "tall"


CERTIFICATES = {
    "tensor_engine.bounds:_damping_change": (
        Plant(lambda: _damping(POST_SECOND_MOMENT), lambda: _damping(ADAM)),
        Plant(lambda: _damping(POST_SECOND_MOMENT), lambda: _damping(NORMUON))),
    "tensor_engine.backward_scale:weight_read": (
        Plant(lambda: _weight_read(Sphere(ADAM)), lambda: _weight_read(ADAM)),
        Plant(lambda: _weight_read(LAMB), lambda: _weight_read(ADAM)),
        Plant(lambda: _weight_read(Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True)),
              lambda: _weight_read(Chain(Identity(), "sgd_l2", gradient_coupled_l2=True)))),
    "tensor_engine.backward_scale:_refusal": tuple(
        Plant(lambda edit=edit: _source(edit), _source) for edit in (
            lambda graph, op: graph.freeze("W", pretrained=True),
            lambda graph, op: op.attrs.update(parameter_map="a map"),
            lambda graph, op: op.attrs.update(kernel=(3,)))),
    # fault: tokens outgrowing u times the fans' exponent, or a shrinking fan; clean: within it
    "tensor_engine.backward_scale:_outgrown": (
        Plant(lambda: _outgrowing(Mono.of(width=3)), lambda: _outgrowing(Mono.of(width=2))),
        Plant(lambda: _outgrowing(ONE, Mono.of(width=-1)), lambda: _outgrowing(ONE))),
    # a supplied cotangent law or an undeclared one may mix tokens; clean: cross-entropy, declared per entry
    "tensor_engine.backward_scale:_loss_refusal": (
        Plant(lambda: _loss_refusal(separated(objective=Objective())), lambda: _loss_refusal(separated())),
        Plant(lambda: _loss_refusal(separated(objective=Objective(lambda y, t: y.softmax(0) - t, "sum", "mean",
                                                                  "mean"))),
              lambda: _loss_refusal(separated()))),
    # the tall decision (`Core/Spectral.lean`) as the engine's sides reach it: a fixed readout below the growing
    # width is tall; a square growing matrix, or a wide-to-narrow one whose fan-in does not grow, is not
    "tensor_engine.core:spectral": (
        Plant(lambda: _spectral(chain(), "R"), lambda: _spectral(chain(), "W"), fired=_tall,
              silent=lambda reply: reply == "other", core=True),
        Plant(lambda: _spectral(chain(), "R"),
              lambda: _spectral(_square(lambda g: g.dim("narrow", base_size=16), grows=False), "W"), fired=_tall,
              silent=lambda reply: reply == "other", core=True),
        Plant(lambda: _spectral(chain(), "R", "maybe"), lambda: _spectral(chain(), "R", "tall"),
              raises=core.CoreError, silent=_tall)),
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
    "tensor_engine.primitives.base:Primitive.added_table": "the external name on the added fixed leaf",
    "tensor_engine.primitives.base:Primitive.centred_mean": "a claim name read off the Defn (`bounds.centred_mean`)",
    "tensor_engine.primitives.base:Primitive.entry_floor": "the default: no entry floor derived",
    "tensor_engine.primitives.base:Primitive.entry_ceiling": "the default: no entry ceiling derived",
    "tensor_engine.primitives.base:Primitive.gradient_support": "the default: support undeclared",
    "tensor_engine.primitives.base:Primitive.hidden_after": "the action on held entries the core derives from the "
                                                            "term (`defn.keys`), relayed as a label",
    "tensor_engine.primitives.base:Primitive.law": "an output's init law label (gaussian, steady, or none known)",
    "tensor_engine.primitives.base:Primitive.role_path": "an operand's structural path label",
    "tensor_engine.primitives.base:Primitive.variant": "a variant label read off the Defn (`bounds.variant`)",
    "tensor_engine.primitives.base:entry_floor": "a tensor's entry floor label (positive, nonnegative or none)",
    "tensor_engine.primitives.base:entry_ceiling": "a tensor's entry ceiling label (nonpositive or none)",
    "tensor_engine.primitives.base:unknown_value": "what leaves a parameter's value unknown at init, as a label",
}
