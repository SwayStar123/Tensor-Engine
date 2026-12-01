"""Kappa's first-step estimates, refusal paths, and statistical controls."""
from tensor_engine.objectives import CROSS_ENTROPY
import gc
import math
import weakref
from collections import Counter
from itertools import product
import sys
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import (FIXED_EPS_PARTICLES, KAPPA_ROUNDING_ESTIMATE, KAPPA_LIMIT_READOUT,
                                      KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL, KAPPA_STEP_EXPANSION, DataLaw)
from tensor_engine.errors import LimitRefusal, UnsupportedMeasurementError
from tensor_engine.graph import POSITION_INDEX, Dim, Reduction
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import _degenerate, _reach
from tensor_engine.sde import Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa, program
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.select import UNTRACKED
from tensor_engine.tp import series
from tensor_engine.tp import slices as slices_module
from tensor_engine.tp.series import Floor, Series, Term
from tensor_engine.tp.tape import Tape
from tensor_engine.validate import _ratios_of, expected_loss, mean_loss
from tests import bands
from tests.known_misses import listed

from .tp_kappa_helpers import (BATCH, CONSTANT_BASE, CONSTANT_PROBE, MLP_BASE, PROBE, REPLICAS, SEQ,
                               _constant_layer_norm, _model, limit, mlp, readout, refused)
from .tp_models import mlp_zero_readout


def _estimate(replicas: torch.Tensor) -> FirstStep:
    """A `FirstStep` carrying only ``replicas`` (columns a, b at h, h/2, at V then 2V) and no controls."""
    n = len(replicas)
    return FirstStep(kappa=1.0, se=0.0, a=1.0, a_se=0.0, a_error=0.0, b=1.0, b_se=0.0, b_error=0.0, bias=0.0,
                     step_error=0.0, error=2.0, stated=(), reach=0.0, seeds=tuple(range(n)), virtual=8,
                     replicas=replicas, controls=torch.zeros(n, 3, dtype=torch.float64),
                     rounding=torch.zeros_like(replicas), limits={})


def test_a_ratio_pairs_kappas_unbounded_by_their_own_bounds():
    """Each side's b at V/2, V, 2V is 5/2, 3/2, 1 times a common value (a 1/V particle bias, b = b_inf (1 + 16 / V)) on
    draws shared across the sides (a common factor per replica, sd 0.3) plus each side's own noise (sd 0.02): the
    paired ratio at 2V of a target scaled by 2 is 1/2, its interval under 0.15 wide (the particle bias uncertified,
    outside it). Negative controls: a target drawing its own common factor (no pairing: an interval over 2 times as
    wide), and a target whose kappa the Monte Carlo alone does not bound away from 0 (a's mean 0.6 against its sd 1):
    undetermined."""
    gen = torch.Generator().manual_seed(0)
    shared, own = (1 + 0.3 * torch.randn(32, 1, generator=gen, dtype=torch.float64) for _ in range(2))

    def side(scale_b: float, noise_a: float = 0.02, mean_a: float = 1.0, common=shared) -> torch.Tensor:
        blocks = []
        for factor in (2.5, 1.5, 1.0):
            a = mean_a + noise_a * torch.randn(32, 2, generator=gen, dtype=torch.float64)
            b = common * scale_b * factor * (1 + 0.02 * torch.randn(32, 2, generator=gen, dtype=torch.float64))
            blocks.append(torch.stack((a[:, 0], b[:, 0], a[:, 1], b[:, 1]), 1) * common)
        return torch.cat(blocks, 1)
    source = kappa.Unbounded("own bound", _estimate(side(1.0)))
    paired = kappa.ratio(source, kappa.Unbounded("own bound", _estimate(side(2.0))))
    assert paired.value == pytest.approx(0.5, abs=bands.t(32 - 1) * paired.se), paired       # 32 replicas
    assert paired.bounds[0] <= 0.5 <= paired.bounds[1] and paired.bounds[1] - paired.bounds[0] < 0.15, paired
    unpaired = kappa.ratio(source, _estimate(side(2.0, common=own)))
    assert unpaired.bounds[1] - unpaired.bounds[0] > 2 * (paired.bounds[1] - paired.bounds[0]), (unpaired, paired)
    vanishing = _estimate(side(2.0, noise_a=1.0, mean_a=0.6))
    assert "not bounded away from 0" in kappa.ratio(source, vanishing).reason
    tailed = replace(source.estimate, doubling=2.0)    # its detector fired (`FIXED_EPS_PARTICLES`)
    assert "does not halve per doubling" in kappa.ratio(tailed, _estimate(side(2.0))).reason
    assert "does not halve per doubling" in kappa.ratio(source, kappa.Unbounded("detector", tailed)).reason


def test_an_unrecorded_pass_keeping_its_logits_frees_every_other_value_and_changes_none(monkeypatch):
    """A pass with ``keep`` (as `kappa._Line`'s): kept logits equal to the bit, every other value's arrays freed (its
    noise resolved, so no consumer's closure holds it), a gradient refusal of a released value recorded as a message;
    a recorded pass refuses ``keep`` before it clears anything."""
    import gc
    import weakref
    g = Graph()
    vocab, classes, d_model = g.dim("vocab"), g.dim("classes"), g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", vocab), d_model, "embed"), "tanh", name="h")
    g.loss(g.linear(g.linear(h, d_model, "W"), classes, "unembed"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    tokens = torch.tensor([[3, 7], [7, 20]])
    limits = [LimitModel(g, d, rules, ADAM, {"vocab": 32, "classes": 8, "d_model": 8}, virtual=16) for _ in range(2)]
    keep = {("unembed", 0)}
    for limit in limits:
        limit.forward(tokens)       # the init pass, whose values a stepped pass reads (`LimitModel.init_values`)
    values, entries = limits[0].values, list(limits[0].tape.entries)
    with pytest.raises(ValueError, match="recorded pass"):
        limits[0].forward(tokens, step=1, keep=keep)
    assert limits[0].values is values and limits[0].tape.entries == entries     # refused before it clears the pass
    for limit in limits:
        limit.tape.recording = False
    full = limits[0].forward(tokens, step=1)
    arrays, run = [], LimitModel._run

    def tracked(self, op, values, layer, block):
        run(self, op, values, layer, block)
        arrays.extend(((op.output.name, layer), weakref.ref(t.coef))
                      for t in values[(op.output.name, layer)].value.terms.values())
    monkeypatch.setattr(LimitModel, "_run", tracked)
    kept = limits[1].forward(tokens, step=1, keep=keep)
    gc.collect()
    assert kept.keys() == keep
    a, b = full[("unembed", 0)].value.terms, kept[("unembed", 0)].value.terms
    assert a.keys() == b.keys() and all(torch.equal(a[e].coef, b[e].coef) for e in a)
    assert [key for key, ref in arrays if key not in keep and ref() is not None] == []
    assert {key for key, _ in arrays} == {(op.output.name, 0) for op in g.ops}
    h_reader = next(op for op in g.ops if op.inputs and op.inputs[0].name == "h")      # h is released: the message only
    limits[1].refuse_gradient_of(h_reader.inputs[0], h_reader, 0, "a normaliser's eps-dominated gradient")
    assert "a normaliser's eps-dominated gradient" in limits[1].tape.refusals


def test_a_pass_keeping_its_logits_resolves_a_deep_chain_without_recursion():
    """600 maps in a chain, each read again by a skip add in reverse order (so each stays live to the end): a pass with
    ``keep`` resolves each value's noise as it is produced, never walking the chain (it raised `RecursionError`)."""
    g = Graph()
    xs = [g.linear(g.input("tokens", g.dim("vocab")), g.dim("d_model", width=1), "embed")]
    for i in range(600):
        xs.append(g.act(xs[-1], "identity", name=f"s{i}"))
    y = xs[-1]
    for i, x in enumerate(reversed(xs[:-1])):
        y = g.add(y, x, name=f"skip{i}")
    g.loss(g.linear(y, g.dim("classes"), "unembed"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    limit = LimitModel(g, d, parameterize(d, ADAM), ADAM, {"vocab": 8, "classes": 4, "d_model": 4}, virtual=4)
    tokens = torch.tensor([[1, 2]])
    limit.forward(tokens)
    limit.tape.recording = False
    assert limit.forward(tokens, step=1, keep={("unembed", 0)}).keys() == {("unembed", 0)}


def test_a_replica_row_is_the_same_bytes_with_its_stencil_passes_pruned(monkeypatch):
    """`kappa._run` on a short convolution under a norm, at one seed: the replica's rows, radial differences, step and
    reach equal to the bit with each stencil forward keeping every value."""
    g = Graph()
    d_model = g.dim("d_model", width=1)
    h = g.shortconv(g.linear(g.input("tokens", g.dim("vocab")), d_model, "W_in"), g.dim("kernel"), "conv")
    # on a fixed sphere
    g.loss(g.linear(g.norm(g.act(h, "silu"), "norm", eps=0.0), g.dim("classes"), "out"), CROSS_ENTROPY)
    m = _model(g, ADAM, {"vocab": 8, "d_model": 4, "kernel": 3, "classes": 8})
    group = "W_in"
    rules = {name: r if name == group else replace(r, lr=None) for name, r in m.rules.items()}
    data = PROBE["data"]

    def replica():
        gen = torch.Generator().manual_seed(0)
        batches = [kappa.probe(m.graph, m.shape.base, 2, SEQ, data, gen) for _ in range(2)]
        r = kappa._run(m, group, rules, ADAM, DEFAULT_BETAS, 8, 0, data, batches, None)
        return [*r.row, *r.radial, r.step, r.reach]
    forward, kept = LimitModel.forward, []

    def counted(self, tokens, step=0, inputs=None, keep=None):
        kept.append(keep is not None)
        return forward(self, tokens, step=step, inputs=inputs, keep=keep)
    monkeypatch.setattr(LimitModel, "forward", counted)
    pruned = replica()
    assert kept.count(True) >= 4         # the pilot's and the stencil's forwards pruned
    monkeypatch.setattr(LimitModel, "forward", lambda self, tokens, step=0, inputs=None, keep=None:
                        forward(self, tokens, step=step, inputs=inputs))
    assert replica() == pruned


def _conv_embedding(optimizer, vocab: int = 64):
    """A token embedding under a short convolution and a norm (`test_a_replica_row_is_the_same_bytes_...`'s), its vocab
    wider than a probe batch reads."""
    g = Graph()
    d_model = g.dim("d_model", width=1)
    h = g.shortconv(g.linear(g.input("tokens", g.dim("vocab")), d_model, "W_in"), g.dim("kernel"), "conv")
    g.loss(g.linear(g.norm(g.act(h, "silu"), "norm", eps=0.0), g.dim("classes"), "out"), CROSS_ENTROPY)
    return _model(g, optimizer, {"vocab": vocab, "d_model": 4, "kernel": 3, "classes": 8})


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("shape", [(37, 48), (40, 5), (33, 5), (6, 7)])
def test_a_row_held_draw_is_the_one_shot_draws_rows_with_every_rows_peak(monkeypatch, shape, axis):
    """`LimitModel._held_draw` in blocks of 16 or more entries (the last one too) on its first axis: the one-shot
    `_draw`'s rows along ``axis``, bit for bit, with each row's peak |entry| and liveness."""
    monkeypatch.setattr(program, "DRAW_BLOCK", 16)
    m = _conv_embedding(ADAM)
    limit = LimitModel(m.graph, m.derivation, m.rules, ADAM, dict(m.shape.base), rows=torch.tensor([4, 1, 2, 1]))
    op = next(o for o in limit.graph.ops if o.param is not None and o.param.name == "W_in")
    full = limit._draw(op, shape, 0.5, 7)
    value, (peaks, live) = limit._held_draw(op, shape, 0.5, 7, axis)
    assert torch.equal(value, full.index_select(axis, torch.tensor([1, 2, 4])))
    assert torch.equal(peaks, full.abs().amax(1 - axis)) and torch.equal(live, (full != 0).any(1 - axis))


@pytest.mark.parametrize("virtual", [4, 8, 16])
@pytest.mark.parametrize("optimizer", [SGD, ADAM])
def test_a_run_holding_its_embedding_on_the_probes_rows_is_the_dense_runs_bytes(monkeypatch, optimizer, virtual):
    """`kappa._stepped` with its embedding held on the rows its batches read (`LimitModel.rows`) and dense, at one seed:
    each group's logits along its step, every step's sizes (`LimitModel.step`'s RMS), the embedding's moves (zero off
    the rows) and the conv group's replica row (`kappa._run`) equal to the bit."""
    m = _conv_embedding(optimizer)
    data, init = PROBE["data"], LimitModel.__init__
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(m.graph, m.shape.base, 2, SEQ, data, gen) for _ in range(2)]

    def runs(group):
        rules = {name: r if name == group else replace(r, lr=None) for name, r in m.rules.items()}
        out = []
        for dense in (True, False):
            monkeypatch.setattr(LimitModel, "__init__", lambda self, *a, rows=None, **k: init(
                self, *a, rows=None if dense else rows, **k))
            sizes = []
            monkeypatch.setattr(LimitModel, "step", lambda self, t, f=step: sizes.append(f(self, t)) or sizes[-1])
            out.append((kappa._stepped(m, group, rules, optimizer, DEFAULT_BETAS, virtual, 0, data, *batches),
                        kappa._run(m, group, rules, optimizer, DEFAULT_BETAS, virtual, 0, data, batches, None)
                        if group == "conv" else None, sizes))
        monkeypatch.setattr(LimitModel, "__init__", init)
        monkeypatch.setattr(LimitModel, "step", step)
        return out
    step = LimitModel.step
    for group in ("W_in", "conv"):
        (dense, dense_run, dense_sizes), (held, held_run, held_sizes) = runs(group)
        (axis,) = [k for k, d in enumerate(held.limit.params["W_in__0"].axes) if d.name == "vocab"]
        assert held.limit.row_held == {"W_in": (axis, 64)} and not dense.limit.row_held
        assert any(s is not None for s in held_sizes[0].values())
        assert held_sizes == dense_sizes
        assert all(torch.equal(dense.forward(c), held.forward(c)) for c in (1.0, 0.5, -0.25, 0.0))
        if group == "conv":
            assert [*dense_run.row, *dense_run.radial, dense_run.step] == [*held_run.row, *held_run.radial,
                                                                           held_run.step]
            continue
        rows, moves = held.limit.rows, held.limit.moves["W_in__0"].terms
        off = torch.tensor([i for i in range(64) if i not in rows.tolist()])
        for e, term in dense.limit.moves["W_in__0"].terms.items():
            assert torch.equal(term.coef.index_select(axis, rows), moves[e].coef)
            assert not term.coef.index_select(axis, off).any()
        assert dense.limit.moves["W_in__0"].terms.keys() == moves.keys()


def test_what_would_read_a_row_held_inits_unheld_rows_refuses(monkeypatch):
    """A held embedding's init views refuse a map beyond gathers and permutations (a pointwise one, a float sum, a
    slice index), a merge adding them to another part (its peak would miss the unheld slices), and a step whose
    unknown part has a support (which orders are decided would read the unheld rows)."""
    m = _conv_embedding(ADAM)
    limit = LimitModel(m.graph, m.derivation, m.rules, ADAM, dict(m.shape.base), rows=torch.tensor([0, 3]))
    (term,) = limit.param_init["W_in__0"].terms.values()
    view = term.parts()[0][0]
    for read in (lambda: view * 2.0, lambda: view.sum(), lambda: view.slices.index_on((), ()),
                 lambda: series._merged([view, torch.ones(view.shape, dtype=view.dtype)])):
        with pytest.raises(LimitRefusal, match="reads rows it does not hold"):
            read()
    node = limit.params["W_in__0"]
    floor = Floor(Fraction(0), support=torch.ones(node.shape, dtype=torch.bool))
    monkeypatch.setattr(type(limit.hyper["W_in"].transform.limit_rule()), "explicit_step",
                        lambda *a: Series(floor=floor))
    with pytest.raises(LimitRefusal, match="unknown part on some coordinates"):
        limit._step_explicit("W_in__0", node, 1)


@pytest.mark.parametrize("tokens", [[5, 5], [5, 9]])
@pytest.mark.parametrize("optimizer", [SGD, ADAM])
def test_a_row_held_steps_rms_is_the_dense_runs_bytes(optimizer, tokens):
    """An embedding held on one token's row (its compact update's strides then say nothing of the dense layout) or
    two: `LimitModel.step`'s sizes equal the dense run's to the bit."""
    m = _model(_embedding(False), optimizer, {"vocab": 64, "d_model": 128, "classes": 8})
    tokens = torch.tensor([tokens])

    def sizes(limit):
        limit.forward(tokens, step=0)
        limit.backward(torch.zeros_like(tokens))
        return limit.step(1)
    dense = LimitModel(m.graph, m.derivation, m.rules, optimizer, dict(m.shape.base))
    held = LimitModel(m.graph, m.derivation, m.rules, optimizer, dict(m.shape.base), rows=tokens)
    assert held.row_held.keys() == {"embed"}
    held_sizes = sizes(held)
    assert held_sizes["embed__0"] is not None
    assert held_sizes == sizes(dense)


@pytest.mark.parametrize("ids, unread", [([1], False), ([2], True)])
def test_unread_reads_a_row_held_tables_moves_at_each_ids_row(ids, unread):
    """`kappa._unread` over an embedding held on ids 1 and 2 whose step moved id 1's row alone: held-out id 1 reads a
    moved row, id 2 an unmoved one (each at its place in `LimitModel.rows`, not at the raw id). Its move is set, not
    stepped."""
    m = _conv_embedding(ADAM)
    limit = LimitModel(m.graph, m.derivation, m.rules, ADAM, dict(m.shape.base), rows=torch.tensor([1, 2]))
    node = limit.params["W_in__0"]
    (axis,) = [k for k, d in enumerate(node.axes) if d.name == "vocab"]
    coef = torch.zeros(node.shape, dtype=limit.dtype)
    coef.select(axis, 0).fill_(1.0)
    limit.moves["W_in__0"] = Series.of(coef, 1)
    assert kappa._unread(limit, ["W_in__0"], torch.tensor(ids), {}) is unread


def test_muon_holds_no_embedding_on_rows():
    """Muon's explicit step couples a weight's rows (`limits.Orthogonal`): its embedding stays dense, Adam's is held."""
    for optimizer, held in ((MUON, set()), (ADAM, {"W_in"})):
        m = _conv_embedding(optimizer)
        rows = torch.tensor([0, 3])
        limit = LimitModel(m.graph, m.derivation, m.rules, optimizer, dict(m.shape.base), rows=rows)
        assert limit.row_held.keys() == held


def _frozen_embedding(mixer: str) -> tuple[Graph, dict]:
    """A token embedding read by an MLP layer or by a delta-rule mixer (its scan a `Tape.checkpoint`), and its base."""
    g = Graph()
    vocab, classes, d_model = g.dim("vocab"), g.dim("classes"), g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", vocab), d_model, "embed"), "tanh", name="h")
    if mixer == "mlp":
        g.loss(g.linear(g.linear(h, d_model, "W"), classes, "unembed"), CROSS_ENTROPY)
        return g, {"vocab": 32, "classes": 8, "d_model": 8}
    heads, dk, dv, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("hv", width=1)
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads,), "a_proj"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), decay, beta, "o")
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), classes, "unembed"), CROSS_ENTROPY)
    return g, {"vocab": 32, "classes": 8, "d_model": 8, "heads": 2, "dk": 8, "dv": 8, "hv": 16}


@pytest.mark.parametrize("mixer", ["mlp", "delta_rule"])
@pytest.mark.parametrize("release", [False, True])
def test_a_backward_skips_what_only_frozen_parameters_feed_and_changes_nothing(monkeypatch, release, mixer):
    """A frozen embedding (lr None, as `kappa._stepped`'s other groups), with or without a checkpoint (the delta
    rule's scan): the backward does not pull its lookup into the table (`Tape.backward`'s ``unread``: pure maps of
    frozen parameters alone). Against a run where nothing is pure (never skipped): the other pulls, the update, the
    stepped forward, the refusals, the statements and the null tests' accounting (`nulltest.Resolution`) are equal."""
    from tensor_engine.tp.tape import Tape
    g, base = _frozen_embedding(mixer)
    d = derive_for(g, ADAM)
    rules = {name: replace(rule, lr=None) if name == "embed" else rule for name, rule in parameterize(d, ADAM).items()}
    tokens, targets = torch.tensor([[3, 7, 1], [7, 20, 5]]), torch.tensor([[1, 5, 2], [0, 2, 7]])
    pulled, pull, record = [], Tape._pull, Tape.record

    def tracked(self, entry, g):
        pulled.append(entry.out.name)
        return pull(self, entry, g)

    def run():
        pulled.clear()
        limit = LimitModel(g, d, rules, ADAM, base, virtual=16, test_updates=True)     # the step's sums are tested
        limit.forward(tokens)
        limit.backward(targets, release=release)
        table = limit.params["embed__0"].cotangent()
        update = limit.step(1)
        stepped = {k: v.value for k, v in limit.forward(tokens, step=1).items()}
        tests = {k: v for k, v in vars(limit.resolution).items() if k != "step"}
        return Counter(pulled), table, update, stepped, list(limit.refusals), list(limit.stated), tests
    monkeypatch.setattr(Tape, "_pull", tracked)
    with monkeypatch.context() as unpruned:      # nothing is pure: no entry is ever skipped
        unpruned.setattr(Tape, "record", lambda self, *args, pure=False, **kwargs: record(self, *args, **kwargs))
        full = run()
    pruned = run()
    assert full[1] is not None and pruned[1] is None
    assert full[0] - pruned[0] == Counter({"embed@0": 2}) and not pruned[0] - full[0]   # the lookup, its multiplier
    assert pruned[2] == full[2] and pruned[4:] == full[4:]
    assert full[6]["tested"] > 0 and pruned[3].keys() == full[3].keys()
    for key, series in pruned[3].items():
        assert series.terms.keys() == full[3][key].terms.keys(), key
        assert all(torch.equal(t.coef, full[3][key].terms[e].coef) for e, t in series.terms.items()), key


def test_a_checkpoints_replay_reads_no_unread_id():
    """The replay allocates fresh nodes, which may take a released node's id: it runs with no unread ids."""
    from tensor_engine.tp.series import Scalar
    from tensor_engine.tp.tape import Layout, Node, Tape
    tape = Tape(Layout(Graph(), {}, 1))
    x = Node.leaf(Series.of(torch.ones(3, dtype=torch.float64)), ("F",), (3,), "x")
    seen = []

    def fn(a):
        if tape.recording:
            seen.append(tape.unread)
        return tape.scale(a, Scalar(2.0))
    y = tape.checkpoint(fn, [x])
    tape.backward([(y, Series.of(torch.ones(3, dtype=torch.float64)))], unread=frozenset({id(x)}))
    assert seen == [frozenset()]


_TINY = _model(mlp(), ADAM, MLP_BASE)    # the synthetic tests' models: only the guards read them


def _synthetic_rows(calls, shift=0.0, live=True, rounding=0.0):
    """A `kappa._seed_row` stand-in: per seed three controls of mean 0, the same on both sides (so the target's copies
    are deduplicated): the first scales the source's b (sd 0.3), the second the target's, the third pure noise;
    all reported 0 unless ``live``. Each side's a and b at h and h/2 with means 1 and ``scale``, independent noise sd
    0.05 and estimated rounding ``rounding``; ``calls`` records (group, seed, step); a pilot replica's step depends on
    its seed."""
    def seed_row(model, group, optimizer, betas, batch, seq_len, data, virtual, seed, step):
        scale = {"g": 1.0, "h": 2.0}[group]
        rng = np.random.default_rng([seed, int(scale)])
        c = np.random.default_rng(seed).normal(size=3)
        common = 1 + 0.3 * c[0 if group == "g" else 1]
        row = [m + 0.05 * rng.normal() + shift for m in (1.0, scale * common, 1.0, scale * common)]
        calls.append((group, seed, step))
        picked = 0.01 * (1 + seed % 7) if step is None else step
        return SimpleNamespace(row=row, rounding=[rounding] * 4, step=picked, stated=()), torch.tensor(c * live)
    return seed_row


def test_the_ratio_estimate_fixes_step_and_controls_on_an_independent_pilot(monkeypatch):
    """`estimate` at R = 12 with active controls: the pilot's seeds (0..11) precede the production seeds (12..23), each
    side's first pilot replica picks the step every later run uses, and the production rows are adjusted by
    coefficients fitted on the pilot only (recomputed here); the value is the 2V ratio of Richardson means."""
    calls = []
    shifted = []
    monkeypatch.setattr(kappa, "_seed_row", _synthetic_rows(shifted))
    kappa.estimate(_TINY, _TINY, "g", "h", ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=4, data=DataLaw(), replicas=12,
                   pilot=12, virtual=8, seed=3)
    assert [step for _, _, step in shifted] == [None, None] + [0.04] * 46    # seed 3's pilot step, 0.01 · (1 + 3)
    monkeypatch.setattr(kappa, "_seed_row", _synthetic_rows(calls))
    found = kappa.estimate(_TINY, _TINY, "g", "h", ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=4, data=DataLaw(),
                           replicas=12, pilot=12, virtual=8)
    assert [seed for _, seed, _ in calls] == [s for s in range(24) for _ in "gh"]
    assert [step for _, _, step in calls] == [None, None] + [0.01] * 46    # seed 0's step, 0.01 · (1 + 0)
    rows, controls = [], []
    for seed in range(24):
        a, ca = _synthetic_rows([])(None, "g", None, None, None, None, None, None, seed, 0.01)
        b, cb = _synthetic_rows([])(None, "h", None, None, None, None, None, None, seed, 0.01)
        rows.append(a.row + b.row)
        controls.append(torch.cat((ca, cb)))
    x, c = torch.tensor(rows, dtype=torch.float64), torch.stack(controls)
    kept, beta = kappa._coefficients(x[:12], c[:12])
    assert kept == [0, 1, 2]    # the target's copies of the source's controls are dropped
    y = (x[12:] - c[12:, kept] @ beta).mean(0)
    expected = ((4 * y[3] / y[2] - y[1] / y[0]) / 3) / ((4 * y[7] / y[6] - y[5] / y[4]) / 3)
    assert found.value == pytest.approx(expected.item(), rel=1e-12)
    assert found.controls == 3 and found.rounding == 0
    assert {KAPPA_LIMIT_READOUT, KAPPA_SAMPLING_NORMAL, KAPPA_ROUNDING_ESTIMATE} <= set(found.stated)


@pytest.mark.parametrize("zeros", [2, 12], ids=["pilot-moves", "all-zero-pilot"])
def test_zero_stratum_replicas_leave_the_step_to_the_first_moving_pilot_replica(monkeypatch, zeros):
    """The first ``zeros`` seeds the exact zero stratum (`_unread`: a zero row, no step read) on both sides. Seed 2 of
    the 12 pilot seeds pilots (its step 0.01 · (1 + 2)) and every later run uses that step; a pilot all zero (about
    0.98^24 = 62% at a 2% coincidence rate) leaves the step unfixed apart from production: undetermined, no production
    row run."""
    calls, rows = [], _synthetic_rows([])

    def seed_row(*args):
        calls.append(args[9])
        if args[8] < zeros:
            return SimpleNamespace(row=[0.0] * 4, rounding=[0.0] * 4, step=args[9], stated=()), torch.zeros(3)
        return rows(*args)
    monkeypatch.setattr(kappa, "_seed_row", seed_row)
    found = kappa.estimate(_TINY, _TINY, "g", "h", ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=4, data=DataLaw(),
                           replicas=12, pilot=12, virtual=8)
    if zeros == 2:
        assert calls == [None] * 6 + [0.03] * 42 and isinstance(found, kappa.Estimate), (calls, found)
    else:
        assert calls == [None] * 24 and "no pilot replica of g moves" in found.reason, (calls, found)


def test_the_ratio_estimate_carries_its_stencils_rounding_and_refuses_where_it_reaches_a_kappa(monkeypatch):
    """Every replica column's estimated rounding r: the estimate reports the ratio's shift over that box (`_enclosed`,
    linear in r for small r); r of the source's kappa's size leaves it undetermined, naming the rounding."""
    found = []
    for rounding in (1e-6, 2e-6, 0.5):
        monkeypatch.setattr(kappa, "_seed_row", _synthetic_rows([], rounding=rounding))
        found.append(kappa.estimate(_TINY, _TINY, "g", "h", ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=4,
                                    data=DataLaw(), replicas=12, pilot=12, virtual=8))
    assert 0 < found[0].rounding and found[1].rounding == pytest.approx(2 * found[0].rounding, rel=1e-4), found
    assert isinstance(found[2], Undetermined) and "Monte Carlo and rounding terms" in found[2].reason, found[2]


def _embedding(zero_readout: bool) -> Graph:
    """Token embedding (a row lookup) -> tanh -> a spherical readout (``zero_readout``: zero-initialised, so the
    embedding's gradient and step are 0)."""
    g = Graph()
    d_model = g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", g.dim("vocab")), d_model, "embed"), "tanh", name="h")
    g.loss(g.linear(g.norm(h, "sphere", gain=False, eps=0.0), g.dim("classes"), "W", zero_init=zero_readout),
           CROSS_ENTROPY)
    return g


def test_held_out_rows_reading_no_moved_embedding_row_are_the_exact_zero_stratum():
    """The embedding stepped alone at one sequence of 2 tokens over 512: a seed whose held-out ids miss the step's
    gives the exact zero row (a = b = 0 at every width, no step read, `_unread`), one sharing an id pilots and moves;
    W (read densely) always moves. Behind a zero readout the step moves no row: not that stratum but a non-move, which
    the pilot refuses at either seed. `first_steps` from the unread seed: its first replica is the zero row at every
    width and a later one pilots the shared step."""
    base = {"vocab": 512, "d_model": 4, "classes": 8}
    settings = (DEFAULT_BETAS, 1, 2, PROBE["data"], 8)

    def shares(seed):
        gen = torch.Generator().manual_seed(seed)
        step, held = (kappa.probe(_embedding(False), base, 1, 2, PROBE["data"], gen)[0] for _ in range(2))
        return bool(set(step.flatten().tolist()) & set(held.flatten().tolist()))
    disjoint = next(s for s in range(1000) if not shares(s) and shares(s + 1))
    shared = disjoint + 1
    model = _model(_embedding(False), ADAM, base)
    zero, _ = kappa._seed_row(model, "embed", ADAM, *settings, disjoint, None)
    assert zero.row == [0.0] * 4 and zero.rounding == [0.0] * 4 and zero.step is None, zero
    moving, _ = kappa._seed_row(model, "embed", ADAM, *settings, shared, None)
    assert moving.step is not None and moving.row[0] != 0, moving
    dense, _ = kappa._seed_row(model, "W", ADAM, *settings, disjoint, None)
    assert dense.step is not None, dense
    still = _model(_embedding(True), ADAM, base)
    for seed in (disjoint, shared):
        with pytest.raises(LimitRefusal, match="does not move the logits at leading order"):
            kappa._seed_row(still, "embed", ADAM, *settings, seed, None)
    found = first_steps(model, ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=2, data=PROBE["data"], replicas=2,
                        virtual=8, seed=disjoint, groups={"embed"})["embed"]      # replica 0 unread: replica 1 pilots
    first = found.estimate if isinstance(found, kappa.Unbounded) else found
    assert first.replicas[0].abs().sum() == 0 and first.replicas[1:].abs().sum() > 0, found


def _gpt(n_layers: int) -> Graph:
    """`model_zoo.models.gpt` without biases."""
    g = Graph()
    vocab, ctx = g.dim("vocab"), g.dim("ctx")
    d, heads, head_dim = g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    d_ff = g.dim("d_ff", width=1)
    x = g.add(g.linear(g.input("tokens", vocab), d, "wte"),
              g.linear(g.input("positions", ctx, encoding=POSITION_INDEX), d, "wpe"), "embed")
    for i in range(n_layers):
        a = g.norm(x, f"ln1_{i}")
        q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}{i}") for c in "qkv")
        scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        o = g.attend(g.softmax(scores, f"probs{i}"), v, f"attn{i}")
        x = g.add(x, g.linear(g.reshape(o, (d,), f"merge{i}"), d, f"W_o{i}"), f"res_attn{i}")
        u = g.act(g.linear(g.norm(x, f"ln2_{i}"), d_ff, f"W_up{i}"), "gelu", name=f"act{i}")
        x = g.add(x, g.linear(u, d, f"W_down{i}"), f"res_mlp{i}")
    g.loss(g.linear(g.norm(x, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def test_an_attention_models_embedding_off_the_shared_id_event_is_the_zero_row():
    """`_unread` over a one-layer GPT (contractions, softmax, norms per token): the token embedding stepped alone at a
    seed whose held-out ids miss the step's gives the zero row."""
    base = {"vocab": 512, "ctx": 2, "d_model": 4, "heads": 1, "head_dim": 4, "d_ff": 8}
    model, law = _model(_gpt(1), ADAM, base), DataLaw.zipf(512)

    def shares(seed):
        gen = torch.Generator().manual_seed(seed)
        step, held = (kappa.probe(model.graph, base, 1, 2, law, gen)[0] for _ in range(2))
        return bool(set(step.flatten().tolist()) & set(held.flatten().tolist()))
    seed = next(s for s in range(100) if not shares(s))
    replica, _ = kappa._seed_row(model, "wte", ADAM, DEFAULT_BETAS, 1, 2, law, 8, seed, None)
    assert replica.row == [0.0] * 4 and replica.step is None, replica


def test_an_unusable_step_is_refused():
    """A step that is not finite, not positive, whose half is below the normal floats or whose double overflows (the
    stencil divides by 2c at c and c / 2) refuses, at the pilot (logits that do not move at its step), at `_within`'s
    rescaling (an underflow) and at the replica; a tiny normal step passes."""
    for step in (0.0, -1.0, math.inf, math.nan, sys.float_info.min, 1e308):
        with pytest.raises(LimitRefusal, match="no usable step"):
            kappa._checked(step)
    assert kappa._checked(1e-300) == 1e-300
    with pytest.raises(LimitRefusal, match="its logits do not move at c"):
        kappa._pilot(lambda c: torch.full((4,), float(c == 1.0), dtype=torch.float64))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kappa, "_stencil_rho", lambda line, c: 1e308)
        with pytest.raises(LimitRefusal, match="no usable step"):
            kappa._within(None, 1.0)
    with pytest.raises(LimitRefusal, match="no usable step"):
        kappa._replica(SimpleNamespace(limit=None, readout=SimpleNamespace(classes=None)), 0.0, False)


def test_a_stencil_whose_estimated_rounding_does_not_resolve_its_signal_is_refused():
    """`_resolved`: an estimate at `RESOLUTION` of the signal's RMS passes, above it (or not finite) refuses."""
    x = torch.ones(4, dtype=torch.float64)
    kappa._resolved(x, kappa.RESOLUTION * x, 1e-3, "logits")
    for e in (2 * kappa.RESOLUTION * x, math.inf * x):
        with pytest.raises(LimitRefusal, match="does not resolve the logits' change"):
            kappa._resolved(x, e, 1e-3, "logits")


def _cancelling(offset: float | None) -> Graph:
    """The spherical-readout MLP with W's output passed through relu(u + offset) - offset: one coefficient array holds
    u + offset, so float64 rounds u to the ulp of the offset (an upstream cancellation)."""
    g = Graph()
    n = g.dim("hidden", width=1)
    u = g.linear(g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh", name="h"), n, "W")
    if offset is not None:
        u = g.offset(g.act(g.offset(u, "up", value=offset), "relu", name="r"), "down", value=-offset)
    g.loss(readout(g, g.act(u, "tanh", name="t"), g.dim("out"), "R"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("offset", [1e8, 1e10, 1e12, 1e13, 1e14, 1e16])
def test_the_rounding_estimate_sees_an_upstream_cancellation_or_refuses_it(offset):
    """`KAPPA_ROUNDING_ESTIMATE` sees the whole forward: through relu(u + offset) - offset the replica at the clean
    model's step moves a and b off the clean ones, and each estimate covers that move within 100 sqrt(N) times
    (measured 64-1040 at N ~ 290: sqrt(N) from the running error's per-entry reading of row-local rounding,
    `_Line.running`, the 100 from first-order worst-case sums over a node's entries; the final
    readout's 1e-10 share alone was 70-170 times below it at 1e8); from 1e12 the stencil no longer resolves the logits'
    change (the noise against `RESOLUTION`, or from 1e14 a window held in one rounding cell, ECnoise's blind spot) and
    refuses. Control: the clean model passes with estimates below 1e-8 of a and b."""
    probe = (ADAM, *(PROBE[k] for k in ("betas", "batch", "seq_len", "data")), 8, 0)
    clean, _ = kappa._seed_row(_model(_cancelling(None), ADAM, MLP_BASE), "W", *probe, None)
    assert all(0 < r < 1e-8 * abs(x) for r, x in zip(clean.rounding, clean.row)), clean
    if offset >= 1e12:      # the noise against `RESOLUTION`, or from 1e14 the frozen window
        with pytest.raises(LimitRefusal, match="constant over" if offset >= 1e14 else "estimated rounding"):
            kappa._seed_row(_model(_cancelling(offset), ADAM, MLP_BASE), "W", *probe, clean.step)
        return
    lossy, _ = kappa._seed_row(_model(_cancelling(offset), ADAM, MLP_BASE), "W", *probe, clean.step)
    gen = torch.Generator().manual_seed(0)
    model = _model(_cancelling(offset), ADAM, MLP_BASE)
    line = kappa._stepped(model, "W", kappa._alone(model, "W"), ADAM, DEFAULT_BETAS, 8, 0, PROBE["data"],
                          *(kappa.probe(model.graph, MLP_BASE, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)))
    entries = line.joint[0][line.held:].numel() * len(line.readout.classes.scales)
    moved = [abs(x - y) for x, y in zip(clean.row, lossy.row)]
    assert all(0 < m <= r <= 100 * math.sqrt(entries) * m for m, r in zip(moved, lossy.rounding)), (moved, lossy)


def test_a_branch_rounded_away_behind_a_skip_is_seen_by_the_running_error_and_refused(monkeypatch):
    """u + (relu(u + 2^48) - 2^48): the branch rounds to 0 at every c the stencil and ECnoise read, so the logits' slope
    is half the true one; the running error (`_Line.running`) reads the branch's own |u + 2^48| (alone above
    `RESOLUTION` of the stencil's change, below 1e-9 of it without the branch) and the stencil refuses, by the running
    error alone where ECnoise is silenced (here the sum's 2^-4 steps also freeze its window). Control: without the
    branch it passes."""
    def skip(offset):
        g = Graph()
        n = g.dim("hidden", width=1)
        u = g.linear(g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh", name="h"), n, "W")
        if offset is not None:
            u = g.add(u, g.offset(g.act(g.offset(u, "up", value=offset), "relu", name="r"), "down", value=-offset), "s")
        g.loss(readout(g, g.act(u, "tanh", name="t"), g.dim("out"), "R"), CROSS_ENTROPY)
        return g
    probe = (ADAM, *(PROBE[k] for k in ("betas", "batch", "seq_len", "data")), 8, 0)
    clean, _ = kappa._seed_row(_model(skip(None), ADAM, MLP_BASE), "W", *probe, None)
    assert all(0 < r < 1e-8 * abs(x) for r, x in zip(clean.rounding, clean.row)), clean
    with pytest.raises(LimitRefusal, match="does not resolve the logits' change"):
        kappa._seed_row(_model(skip(2.0 ** 48), ADAM, MLP_BASE), "W", *probe, clean.step)
    with monkeypatch.context() as patch:
        patch.setattr(kappa, "_noise", lambda *args: (0.0, 0.0))
        with pytest.raises(LimitRefusal, match="estimated rounding"):
            kappa._seed_row(_model(skip(2.0 ** 48), ADAM, MLP_BASE), "W", *probe, clean.step)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(skip(None), MLP_BASE, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
    for offset, alone in ((None, 1e-9), (2.0 ** 48, None)):      # the running error alone, against the signal 2c f
        model = _model(skip(offset), ADAM, MLP_BASE)
        line = kappa._stepped(model, "W", kappa._alone(model, "W"), ADAM, DEFAULT_BETAS, 8, 0, PROBE["data"], *batches)
        change = kappa._rms(line.forward(clean.step) - line.forward(-clean.step))
        running = line.running(clean.step)
        assert running < alone * change if alone else running > kappa.RESOLUTION * change, (offset, running, change)


def test_a_straight_through_branch_rounded_away_is_seen_through_its_detach_and_refused(monkeypatch):
    """Z's update z through z + stop_gradient(relu(z + 2^60) - 2^60) (`_zero_branch`'s Z, a straight-through
    estimator): exactly 2z, the correction rounds to 0 at every c the stencil and ECnoise read, and the detach cuts the
    training gradient before its large operands; the running error carries the cotangent through it
    (`Tape.through_detach`), so with ECnoise enabled the stencil refuses. With the detach cutting the rounding pass too,
    nothing refuses and the row is the clean model's to the bit, though the true slope along Z is twice it. Control:
    without the branch it passes, its running error below 1e-9 of the stencil's change."""
    def straight_through(offset):
        g = Graph()
        x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
        h = g.act(g.linear(x, n, "W_in"), "tanh")
        z = g.linear(h, n, "Z", zero_init=True)
        if offset is not None:
            q = g.offset(g.act(g.offset(z, "up", value=offset), "relu", name="r"), "down", value=-offset)
            z = g.add(z, g.stop_gradient(q, "q_detached"), "st")
        g.loss(readout(g, g.add(g.linear(h, n, "W"), z, "sum"), g.dim("out"), "R"), CROSS_ENTROPY)
        return g
    probe = (ADAM, *(PROBE[k] for k in ("betas", "batch", "seq_len", "data")), 8, 0)
    clean, _ = kappa._seed_row(_model(straight_through(None), ADAM, MLP_BASE), "Z", *probe, None)
    assert all(0 < r < 1e-8 * abs(x) for r, x in zip(clean.rounding, clean.row)), clean
    with pytest.raises(LimitRefusal, match="estimated rounding"):
        kappa._seed_row(_model(straight_through(2.0 ** 60), ADAM, MLP_BASE), "Z", *probe, clean.step)
    cut = Tape.detach

    def cutting(self, x, name=""):
        self.through_detach = False
        return cut(self, x, name)
    with monkeypatch.context() as patch:
        patch.setattr(Tape, "detach", cutting)
        blind, _ = kappa._seed_row(_model(straight_through(2.0 ** 60), ADAM, MLP_BASE), "Z", *probe, clean.step)
    assert blind.row == clean.row, (blind, clean)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(straight_through(None), MLP_BASE, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
    for offset in (None, 2.0 ** 60):
        model = _model(straight_through(offset), ADAM, MLP_BASE)
        line = kappa._stepped(model, "Z", kappa._alone(model, "Z"), ADAM, DEFAULT_BETAS, 8, 0, PROBE["data"], *batches)
        change = kappa._rms(line.forward(clean.step) - line.forward(-clean.step))
        running = line.running(clean.step)
        assert running < 1e-9 * change if offset is None else running > kappa.RESOLUTION * change, (offset, running)


def test_the_estimators_rational_maps_are_enclosed_over_their_error_box():
    """All four means 1 and a_(h/2) within 0.1: the Richardson value's largest shift is 4 / 0.9 / 3 - 1 / 3 - 1 =
    0.148148 (a second-order expansion reads 0.146667); `_enclosed` covers it and every corner, and refuses a box
    reaching a zero denominator. A replica's b (`_first_order` plus `_Classes.cross`, exact for a bilinear map) covers
    the curvature's shift at random corners of its f, g and beta deviations, sampled and integrated targets."""
    m = torch.ones(4, dtype=torch.float64)
    r = torch.tensor([0.0, 0.0, 0.1, 0.0], dtype=torch.float64)
    shift = kappa._enclosed(kappa._richardson, m, r)
    assert shift >= 4 / 0.9 / 3 - 1 / 3 - 1 == pytest.approx(0.148148, abs=1e-6), shift
    assert all(shift >= abs(kappa._richardson(m + d) - 1).item()
               for d in (torch.tensor(c, dtype=torch.float64) * r for c in product((-1, 1), repeat=4)))
    with pytest.raises(LimitRefusal, match="zero denominator"):
        kappa._enclosed(kappa._richardson, m, torch.tensor([0.0, 0.0, 1.5, 0.0], dtype=torch.float64))
    assert kappa._enclosed(kappa._richardson, m, torch.zeros(4, dtype=torch.float64)) == 0.0     # no box, no shift
    gen = torch.Generator().manual_seed(0)
    for labels in (torch.tensor([0, 2]), None):
        classes = kappa._Classes(None, None, 0.3, 6, labels, None if labels is None else torch.tensor([0.5, 0.2]),
                                 labels is not None)
        f0, g0 = (torch.randn(4, 3, generator=gen, dtype=torch.float64) for _ in range(2))
        b0, c0 = (torch.randn(4, generator=gen, dtype=torch.float64) for _ in range(2))
        rf, rg, rb, rc = (1e-2 * torch.rand(t.shape, generator=gen, dtype=torch.float64) for t in (f0, g0, b0, c0))
        bound = (kappa._first_order(classes.curvature, (f0, g0, b0, c0), (rf, rg, rb, rc))
                 + classes.cross(rf, rg, rb, rc).item())
        base = classes.curvature(f0, g0, b0, c0)
        for _ in range(2000):
            signs = [torch.randint(0, 2, t.shape, generator=gen).double() * 2 - 1 for t in (f0, g0, b0, c0)]
            shifted = [t + sign * e for t, sign, e in zip((f0, g0, b0, c0), signs, (rf, rg, rb, rc))]
            assert abs(classes.curvature(*shifted) - base).item() <= bound * (1 + 1e-12)


def test_the_leave_one_out_adjustment_carries_each_replicas_rounding_exactly():
    """`_adjusted`'s mean is linear in the replicas: `_adjusted_rounding` equals its largest shift over the replicas'
    box (attained at the sign corner of its weights) and exceeds the raw mean of the radii there."""
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(12, 2, generator=gen, dtype=torch.float64)
    controls = torch.randn(12, 2, generator=gen, dtype=torch.float64)
    rounding = 0.01 * torch.rand(12, 2, generator=gen, dtype=torch.float64)
    radius = kappa._adjusted_rounding(x, controls, rounding)
    weights = torch.autograd.functional.jacobian(lambda v: kappa._adjusted(v, controls).mean(0), x)
    for j in range(2):
        corner = x + torch.sign(weights[j]) * rounding
        attained = (kappa._adjusted(corner, controls).mean(0) - kappa._adjusted(x, controls).mean(0))[j]
        assert attained.item() == pytest.approx(radius[j].item(), rel=1e-9)
    assert (radius > rounding.mean(0)).all(), (radius, rounding.mean(0))


def _regrouped(mixed: bool) -> Graph:
    """Embedding -> its executed (batch, position, H) permuted to (position, batch, H) -> reshaped to (batch, position,
    H) without un-permuting (``mixed``: rows mix examples), else permuted back -> tanh -> a spherical readout."""
    from tensor_engine.primitives.reshape import Reshape
    g = Graph()
    d = g.dim("d_model", width=1)
    p = g.reshape(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), (d,), "perm", order=(1, 0, 2))
    p = (g._op(Reshape.kind, (p,), (d,), "back", physical_shape=("batch", ("input", "tokens", 1), d),
               source_batch_axis=1) if mixed else g.reshape(p, (d,), "back", order=(1, 0, 2)))
    g.loss(g.linear(g.norm(g.act(p, "tanh", name="h"), "sphere", gain=False, eps=0.0), g.dim("classes"), "W"),
           CROSS_ENTROPY)
    return g


def test_a_regroup_mixing_examples_is_not_batch_local_and_its_replica_is_no_zero_row():
    """Locality is proved from the graph (`_batch_local`), not from the ids: permuting and permuting back keeps each
    example's rows (the zero stratum at held-out ids disjoint from the step's); reshaping the permuted (position, batch,
    H) storage back to (batch, position, H) mixes the step row's tokens into the held-out row, so at the same ids
    `_unread` does not claim it."""
    assert kappa._batch_local(_regrouped(False)) and not kappa._batch_local(_regrouped(True))
    base = {"vocab": 512, "d_model": 4, "classes": 8}
    model = _model(_regrouped(True), ADAM, base)

    def ids(seed):
        gen = torch.Generator().manual_seed(seed)
        return [set(kappa.probe(model.graph, base, 1, 2, PROBE["data"], gen)[0].flatten().tolist()) for _ in range(2)]
    seed = next(s for s in range(100) if not ids(s)[0] & ids(s)[1])
    unread = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kappa, "_unread", lambda *args, f=kappa._unread: unread.append(f(*args)) or unread[-1])
        for mixed in (False, True):         # the permutation alone is the positive control
            try:
                kappa._seed_row(_model(_regrouped(mixed), ADAM, base), "embed", ADAM, DEFAULT_BETAS, 1, 2,
                                PROBE["data"], 8, seed, None)
            except LimitRefusal:
                pass
    assert unread == [True, False], unread


def test_the_ratio_estimates_se_is_calibrated_with_active_controls_at_r_12(monkeypatch):
    """Over 1000 independent pilot + production draws at R = 12 with controls explaining most of the variance, the mean
    reported se^2 equals the values' mean square error about the true ratio 1/2 (the paired contrast's bootstrap band,
    its squared errors being skewed), and the values centre on 1/2; the controls shrink the se below an unadjusted
    run's (controls all 0). Negative control: production rows that reuse the pilot's draws (an in-sample fit)
    understate the se, below the same band."""
    def run(offset, live=True, reuse=False):
        rows = _synthetic_rows([], live=live)
        def seed_row(*args):
            return rows(*args[:8], offset + (args[8] - offset) % 12 if reuse else args[8], args[9])
        monkeypatch.setattr(kappa, "_seed_row", seed_row)
        return kappa.estimate(_TINY, _TINY, "g", "h", ADAM, betas=DEFAULT_BETAS, batch=1, seq_len=4, data=DataLaw(),
                              replicas=12, pilot=12, virtual=8, seed=offset)
    draws = 1000

    def calibration(reuse):
        found = [run(24 * i, reuse=reuse) for i in range(draws)]
        return np.array([f.value for f in found]), np.array([f.se ** 2 for f in found])
    values, se2 = calibration(False)
    squared = (values - 0.5) ** 2
    lo, hi = bands.ratio_bootstrap(se2, squared, 1.0, 2)
    assert lo < se2.mean() / squared.mean() < hi, (lo, hi, se2.mean() / squared.mean())
    reused, reused_se2 = calibration(True)
    assert reused_se2.mean() / ((reused - 0.5) ** 2).mean() < lo
    assert abs(values.mean() - 0.5) < bands.mean(values, 2)
    assert np.mean([run(24 * i, live=False).se for i in range(50)]) > 2 * np.sqrt(se2.mean())


def test_the_ratio_estimate_runs_the_limit_and_pairs_a_model_with_itself_to_one():
    """The real path (`_run` at 2V): a group against itself on the same seeds is the ratio 1 with se 0 (every row
    paired exactly); against another group it is a positive ratio with a positive se and the readout's statement."""
    model = _model(mlp(), ADAM, MLP_BASE)
    settings = {**PROBE, "replicas": 8, "pilot": 8, "virtual": 8}
    same = kappa.estimate(model, model, "W_h", "W_h", ADAM, **settings)
    assert same.value == pytest.approx(1.0, abs=1e-12) and same.se == pytest.approx(0.0, abs=1e-12)
    other = kappa.estimate(model, model, "W_in", "W_h", ADAM, **settings)
    assert other.value > 0 and other.se > 0 and KAPPA_LIMIT_READOUT in other.stated


def test_the_ratio_estimate_refuses_what_it_reads_and_nothing_it_does_not(monkeypatch):
    """A model the limit does not run (no derivation) is refused before any run; a refusal raised by a run is the
    estimate's reason; non-positive stencil means are undetermined; the estimate does not apply the step-remainder
    refusal (a run whose stencil reach is 0.7, which `_step_bound` refuses, still estimates)."""
    def refusing(*args):
        raise LimitRefusal("the init forward saturates a bounded map: x")
    monkeypatch.setattr(kappa, "_seed_row", refusing)
    underived = _model(mlp(), ADAM, MLP_BASE)
    underived.derivation = None
    settings = dict(betas=DEFAULT_BETAS, batch=1, seq_len=4, data=DataLaw(), replicas=12, pilot=12, virtual=8)
    assert kappa.estimate(underived, _TINY, "g", "h", ADAM, **settings).reason == (
        "the limit does not run this model: the model carries no derivation")
    assert kappa.estimate(_TINY, _TINY, "g", "h", ADAM, **settings).reason == "the init forward saturates a bounded map: x"
    monkeypatch.setattr(kappa, "_seed_row", _synthetic_rows([], shift=-3.0))
    assert "no quadratic optimum" in kappa.estimate(_TINY, _TINY, "g", "h", ADAM, **settings).reason
    with pytest.raises(LimitRefusal, match=r"at rho\^2 >= 3/7"):
        kappa._step_bound(1.0, 0.7)
    def far(*args):
        replica, c = _synthetic_rows([])(*args)
        replica.reach = 0.7
        return replica, c
    monkeypatch.setattr(kappa, "_seed_row", far)
    assert isinstance(kappa.estimate(_TINY, _TINY, "g", "h", ADAM, **settings), kappa.Estimate)


def test_a_keyed_stream_draws_a_shared_parameter_alike_whatever_precedes_it():
    """Common random numbers: a parameter's init is drawn from its own stream at the run's seed, so a model with an
    extra parameter traced before it draws it identically; another seed does not."""
    def graph(extra: bool) -> Graph:
        g = Graph()
        x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
        h = g.act(g.linear(x, n, "W_in"), "tanh")
        if extra:
            h = g.add(h, g.linear(x, n, "E"), "plus")
        g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
        return g

    def draws(extra: bool, seed: int) -> dict:
        m = _model(graph(extra), ADAM, MLP_BASE)
        limit = LimitModel(m.graph, m.derivation, m.rules, ADAM, MLP_BASE, seed=seed)
        return {k: v.coef(v.lead) for k, v in limit.param_init.items() if k.startswith(("W_in", "W_out"))}
    plain, extra, other = draws(False, 0), draws(True, 0), draws(False, 1)
    assert plain.keys() == extra.keys() and plain
    assert all(torch.equal(plain[k], extra[k]) for k in plain)
    assert not any(torch.equal(plain[k], other[k]) for k in plain)


@pytest.mark.parametrize("law", [DataLaw(), DataLaw(targets=(1 / 8,) * 8)], ids=["undeclared", "explicit"])
def test_uniform_targets_with_class_constant_init_logits_refuse_every_group_saying_why(law):
    """The zero readout makes the init logits class-constant: under uniform targets the population gradient vanishes at
    init, so every group is refused for that reason at its first run; `executed` refuses too."""
    model = _model(mlp_zero_readout(), SGD, MLP_BASE)
    probe = {**PROBE, "data": law}
    found = first_steps(model, SGD, **probe, replicas=2)
    assert set(found) == {"W_in", "W_h1", "W_out"}
    for group in found.values():
        assert isinstance(group, Undetermined)
        assert "targets' law is uniform and the init logits are class-constant" in group.reason
        assert "skewed target law" in group.reason
    with pytest.raises(UnsupportedMeasurementError, match="init logits are class-constant"):
        executed(model, SGD, "W_out", **probe, seeds=range(2))


def test_uniform_targets_with_an_input_dependent_init_prediction_reach_the_executed_probe(monkeypatch):
    """A frozen linear path gives input-dependent init logits. The executed probe passes the uniform-target guard;
    the reduced limit refuses the sum because its class contractions require a plain readout."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "tanh")
    g.loss(g.add(g.linear(h, out, "Z", zero_init=True), g.linear(x, out, "F"), "sum"), CROSS_ENTROPY)
    g.freeze("F")
    model = _model(g, SGD, MLP_BASE)
    found = first_steps(model, SGD, **PROBE, replicas=2)
    assert set(found) == {"W_in", "Z"}
    assert all("not a plain linear readout's output" in group.reason for group in found.values()), found

    def stop_at_pilot(change):
        raise LimitRefusal("reached the pilot")

    monkeypatch.setattr(kappa, "_pilot", stop_at_pilot)
    with pytest.raises(UnsupportedMeasurementError, match="reached the pilot"):
        executed(model, SGD, "Z", **{**PROBE, "data": DataLaw()}, seeds=range(2))


def test_the_first_order_gain_matches_the_step_constants_across_groups(monkeypatch):
    """E[a] is exact to first order in the step constants (`StepConstants.function_space` gain, at width ratio 64 where
    its finite-width terms are small): the groups' ratios agree within their standard errors. The MLP has no norm
    before its readout (the step constants read a norm's statistic at its mean, `NORM_STATISTIC_AT_MEAN`), so its
    hidden groups' b_perp is underived; a does not read b_perp (it adds to b only), so `_perp` is stubbed to 0 and
    only a is asserted."""
    monkeypatch.setattr(kappa, "_perp", lambda *args: 0.0)
    model = _model(mlp(sphere=False), SGD, MLP_BASE)
    found = first_steps(model, SGD, **PROBE, replicas=REPLICAS)
    constants = step_constants(_model(mlp(sphere=False), SGD, MLP_BASE, width=64.0), SGD, **PROBE)
    gain = {name: constants.function_space({name})["gain"] for name in found}
    known, missed = listed("kappa first-order gain"), {}
    for name in ("W_in", "W_h"):
        ratio = found[name].a / found["W_out"].a
        se = ratio * math.hypot(found[name].a_se / found[name].a, found["W_out"].a_se / found["W_out"].a)
        predicted = gain[name] / gain["W_out"]
        if not abs(ratio - predicted) <= bands.t(REPLICAS - 1, tests=2) * se:
            missed[name] = (ratio, predicted, se)
    assert missed.keys() <= known.keys(), missed
    assert known.keys() <= missed.keys(), ("closed gaps", known.keys() - missed.keys())


def test_a_step_that_does_not_move_the_logits_at_leading_order_is_refused():
    """muP's zero-init readout: the hidden layers get no gradient at the first step, so their steps leave the logits."""
    found = first_steps(_model(mlp_zero_readout(), SGD, MLP_BASE), SGD, **PROBE, replicas=2, groups={"W_in", "W_h1"})
    assert found == dict.fromkeys(("W_in", "W_h1"), Undetermined(
        "its first step does not move the logits at leading order (a -> 0 in the limit)"))


def test_a_normaliser_of_a_vanishing_input_is_refused():
    """An RMS norm after a zero-initialised map: its input is exactly zero at init, so the loss along the map's step
    is eps-dominated (b ~ 1 / eps), not quadratic at any step the logits resolve."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh")
    g.loss(g.linear(g.norm(g.linear(h, n, "Z", zero_init=True), "nz"), d_out, "W_out"), CROSS_ENTROPY)
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, groups={"Z"})
    assert refused(found["Z"]) == ("nz@0: its mean square is zero at init (its input is exactly zero): along a step its "
                                   "singularity in c sits at the eps scale, below what the logits resolve, and the step "
                                   "moves it")


def test_a_layer_norm_of_a_constant_refuses_a_step_moving_it():
    """The exploit: the statistic, not the raw input, is zero at init, so the loss along Z's step is smooth only below
    c ~ sqrt(eps / m): refused as a cancellation."""
    found = first_steps(_model(_constant_layer_norm(None), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=REPLICAS, groups={"Z"})
    assert refused(found["Z"]).startswith("ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]


def test_a_layer_norm_of_a_large_constant_refuses_a_step_moving_its_statistic():
    """The constant at 1e6: Z's step at c = 1 moves the centred input by ~10, ~1e-5 of its ~1e6 entries (above
    rounding's 1e-12), taking the centred mean square off 0: movement is read in the statistic, so refused."""
    found = first_steps(_model(_constant_layer_norm(None, 1e6), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=2, groups={"Z"})
    assert refused(found["Z"]).startswith("ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]
    assert found["Z"].reason.endswith("below what the logits resolve, and the step moves it"), found["Z"]


def test_a_step_shifting_a_large_near_constant_equally_is_not_refused_for_moving_it():
    """LayerNorm of 1e6 S x copied over the hidden entries (a cancellation), S also read by R: S's Adam eps is
    n^(1/2) (the copy sum read as coherent), so its step leaves r^0 unmoved; S has no growing dim, so its Adam step on
    particle-averaged gradient entries is refused before any forward (`_averaged`), not for moving the statistic; the
    shift's rounding is tested at `_reach` (`test_a_uniform_shift_of_a_large_row_is_rounding_not_movement`)."""
    g = Graph()
    x, n, one, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one"), g.dim("out")
    s = g.linear(x, one, "S")
    e = g.scale(g.reshape(g.expand(s, (n, one), "copies", new=(0,)), (n,), "e"), Mono.of(), base_factor=1e6)
    g.loss(readout(g, g.add(g.linear(g.norm(e, "ln", gain=False, kind="layer", eps=1e-12), n, "W"),
                            g.linear(s, n, "R"), "sum"), out, "W_out"), CROSS_ENTROPY)
    found = first_steps(_model(g, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=2, groups={"S"})["S"]
    assert isinstance(found, Undetermined) and found.reason.startswith("a step not linear in the gradient on a "
                                                                       "parameter of no growing dim"), found


def test_a_stencil_inside_the_smooth_region_widens_the_step_error_by_its_remainder(monkeypatch):
    """The control with h scaled by 1e-3: the pilot's step would reach rho ~ 0.5 of the way to the normaliser's
    singularity; `_within` shrinks it to rho <= `RHO` on the first replica, the other replicas and widths stay inside
    rho^2 < 3/7, and the step term in E[a]'s and E[b]'s bounds (`_bounded`, in that order) is each one's removed h^2
    term times 3 / (3 - 4 q), q = rho^2 / (1 - rho^2)."""
    seen = []

    def spy(term, reach):
        seen.append((term, reach, step_bound(term, reach)))
        return seen[-1][2]
    step_bound = kappa._step_bound
    monkeypatch.setattr(kappa, "_step_bound", spy)
    found = first_steps(_model(_constant_layer_norm(1e-3), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=8,
                        groups={"Z"})["Z"]
    assert isinstance(found, FirstStep), found
    assert len(seen) == 2, seen
    for term, reach, bound in seen:
        q = reach ** 2 / (1 - reach ** 2)
        assert reach == found.reach and 0 < reach < math.sqrt(3 / 7), found
        assert math.isclose(bound, 3 * term / (3 - 4 * q))
    assert found.a_error >= seen[0][2] and found.b_error >= seen[1][2]


def test_a_replica_reaching_past_rho2_3_7_leaves_first_steps_undetermined(monkeypatch):
    """The control with h scaled by 1e-3, every replica's stencil read as reaching rho 0.7 (the shared step on a later
    replica or width): inside the smooth region but past rho^2 = 3/7, where the removed h^2 term no longer bounds the
    remainder (`_step_bound`)."""
    run = kappa._run

    def far(*args):
        replica = run(*args)
        replica.reach = 0.7
        return replica
    monkeypatch.setattr(kappa, "_run", far)
    found = first_steps(_model(_constant_layer_norm(1e-3), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=8,
                        groups={"Z"})["Z"]
    assert isinstance(found, Undetermined), found
    assert "at rho^2 >= 3/7 the removed h^2 term no longer bounds the step's remainder" in found.reason, found


def test_a_stencil_whose_rho_does_not_shrink_with_the_step_is_refused(monkeypatch):
    """`_within` rescales `PASSES` times toward rho = RHO / 2; a rho that stays put refuses."""
    steps = []

    def stuck(line, c):
        steps.append(c)
        return 1.0
    monkeypatch.setattr(kappa, "_stencil_rho", stuck)
    with pytest.raises(LimitRefusal, match="its stencil's rho does not shrink with the step"):
        kappa._within(None, 1.0)
    assert len(steps) == kappa.PASSES and steps[1] == kappa.RHO / 2, steps
    monkeypatch.setattr(kappa, "_stencil_rho", lambda line, c: math.inf)
    assert kappa._within(None, 1.0) == 1.0      # left to `_admissible`


def _not_crossing(found) -> bool:
    """Determined, or refused only by the estimate (too few replicas here, a sign-like step on particle averages, or
    an underived b_perp: read after every crossing), not for a crossed backward."""
    return isinstance(found, FirstStep) or found.reason.startswith(("kappa ", "no quadratic optimum",
                                                                     "a step not linear in the gradient",
                                                                     "its readout's input"))


def _delta_readout(eps: float = 1e-12) -> Graph:
    """Token embedding -> per-head delta rule (l2-normalised q, k) -> RMS norm over dv (``eps``) -> readout."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,),
               eps=eps)
    g.loss(readout(g, g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


SEEDS = 64    # executed seeds per delta-readout run (the replicates of its kappa and standard error)
DELTA_BASE = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}


def test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_off_its_radial_inputs_is_refused():
    """The delta rule's output vanishes with order t + 1 at position t: its per-head RMS norm at eps 0 (eps-free) has a
    backward reading E ||o||^-2 there, which the particles do not sample. Along v a change moves o by O(|o|)
    (`DeltaRule.radial_inputs`), so W_v's gradient is not refused; q, k and what feeds them are, naming the input; the
    readout is not. 16 particles per unit: at 8 the particle bound's smallest count (half of it) saturates W_q's, W_k's
    and W_v's Gaussian bases (`program.SATURATED`), refusals that would precede W_in's asserted one."""
    found = first_steps(_model(_delta_readout(0.0), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=16)
    for name, via in (("W_in", "q"), ("W_q", "q"), ("W_k", "k")):
        why = refused(found[name])
        assert why.startswith("on@0: its input o: it vanishes with order 1: the gradient through it (via ") \
            and f"(via {via})" in why, (name, why)
    assert _not_crossing(found["W_v"]) and _not_crossing(found["W_out"]), (found["W_v"], found["W_out"])


def test_the_radial_value_path_matches_the_executed_step_and_the_refused_query_path_is_eps_dominated():
    """Positive control: W_v's limit kappa bounds the executed one at width ratios 1 and 4, which does not move with
    the norm's eps (1e-12, 1e-3). Negative control: W_q's executed kappa, refused in the limit, scatters over 10 times
    as widely at eps 1e-12 as at 1e-3 (its b reads the eps-scale rows: 1250 +- 1180 against 13 +- 52)."""
    found = limit(_delta_readout(), ADAM, DELTA_BASE, "W_v", 16)
    for width in (1.0, 4.0):
        runs = [executed(_model(_delta_readout(eps), ADAM, DELTA_BASE, width), ADAM, "W_v", **PROBE, seeds=range(SEEDS))
                for eps in (1e-12, 1e-3)]
        for run in runs:
            assert abs(run.kappa - found.kappa) - bands.t(SEEDS - 1, tests=6) * run.se <= found.error, (width, run, found)
        gap = bands.t(SEEDS - 1, tests=6) * math.hypot(runs[0].se, runs[1].se)
        assert abs(runs[0].kappa - runs[1].kappa) <= gap, (width, runs)
    tail, smooth = (executed(_model(_delta_readout(eps), ADAM, DELTA_BASE), ADAM, "W_q", **PROBE, seeds=range(SEEDS))
                    for eps in (1e-12, 1e-3))
    assert tail.se > 10 * smooth.se, (tail, smooth)


def test_under_a_step_linear_in_the_gradient_the_value_path_is_refused_too():
    """SGD's b reads the gradient through the eps-free norm twice: the threshold doubles to 8 = min(dk, dv), past which
    the delta rule's positions have no derived order, so W_v's gradient is refused as well."""
    found = first_steps(_model(_delta_readout(0.0), SGD, DELTA_BASE), SGD, **PROBE, replicas=2, virtual=8,
                        groups={"W_v"})
    why = refused(found["W_v"])
    assert why.startswith("on@0: its input o: it vanishes with order 1: the gradient through it reads"), why
    assert "at order 8 or below" in why


def test_sampled_rows_below_eps_are_draws_at_order_0_and_tail_draws_above_it():
    """Rows over 16 particles (axis 1) of an RMS statistic over 4 features, one slice with one particle below eps and
    one with two: at order 0 neither is marked (eps is in the limit, a sub-eps particle a draw of its law); at order
    r^1 the one is a tail draw and the two read a sub-population at eps (negative control, marked on those rows);
    without particles every row below eps is (negative control, on each of a row's 4 entries)."""
    op = _over_rows({"norm_kind": "rms"})
    a = torch.ones(2, 16, 4, dtype=torch.float64)
    a[0, 3] = 1e-5
    a[1, 5:7] = 1e-5
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None, (1,)) is None
    found = _degenerate(op, Series.of(a, Fraction(1, 2)), a.shape, 1.0, 0, 1e-6, None, (1,))
    assert found[1] and found[2][0].sum() == 0 and found[2][1].sum() == 2 * 4
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None)[2].sum() == 3 * 4


SUB_EPS = 1e-2     # P(mean(o_0^2) <= eps) ~ 0.13 at the delta readout's first position (executed, 4000 rows)


@pytest.mark.parametrize("virtual", [2, 8, 32])
def test_a_step_moving_sub_eps_particles_at_order_0_is_not_refused_for_them(virtual):
    """The delta readout at eps `SUB_EPS`: ~13% of the first position's heads sit below eps, so a slice of 4 V heads
    has two or more of them with probability -> 1 in V; at order 0 they are draws of the eps-regularised law, so
    W_v's radial step is not refused for moving them."""
    found = first_steps(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=virtual,
                        groups={"W_v"})["W_v"]
    assert _not_crossing(found), found


def test_the_value_path_over_sub_eps_particles_matches_the_executed_step():
    """At eps `SUB_EPS` (order 0: the limit keeps it) W_v's limit kappa is determined under `FIXED_EPS_PARTICLES`, passes
    the doubling screen and bounds the executed one at width ratios 1 and 4. W_q is no longer refused by the tail guard,
    but its kappa stays undetermined: its step takes sub-eps heads past their singularity (reach 1.04 at 16 replicas),
    or its Monte Carlo and step bound reaches kappa (2 replicas)."""
    found = limit(_delta_readout(SUB_EPS), ADAM, DELTA_BASE, "W_v", 16)
    assert FIXED_EPS_PARTICLES in found.stated and found.doubling <= 1, found
    for width in (1.0, 4.0):
        run = executed(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE, width), ADAM, "W_v", **PROBE, seeds=range(SEEDS))
        assert abs(run.kappa - found.kappa) - bands.t(SEEDS - 1, tests=2) * run.se <= found.error, (width, run, found)
    query = first_steps(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=16,
                        groups={"W_q"})["W_q"]
    assert not isinstance(query, FirstStep) and "E ||x||^-2" not in query.reason, query


def _doubling_replicas(draw, trials: int, nested: bool, rng, bias: float = 0.0, spread: float = 0.0) -> torch.Tensor:
    """``trials`` sets of `kappa.REPLICAS` replicas laid out as `FirstStep.replicas` (a, b at h and h / 2 equal, per
    V/2, V, 2V): per replica and quantity a data draw shared across the widths, plus its particle scale
    exp(``spread`` N(0, 1)) times the mean of ``draw``'s particles (32, 64, 128 of them: nested, or drawn afresh per
    width) and a particle bias ``bias`` c / n, c standard normal (`KAPPA_PARTICLE_BIAS`'s series varying with the
    data)."""
    shape, sizes = (trials, kappa.REPLICAS, 2), (32, 64, 128)
    data, c, scale = rng.standard_normal(shape), rng.standard_normal(shape), np.exp(spread * rng.standard_normal(shape))
    z = draw(rng, (*shape, 128))
    means = [z[..., :n].mean(-1) if nested else draw(rng, (*shape, n)).mean(-1) for n in sizes]
    widths = [data + scale * m + bias * c / n for m, n in zip(means, sizes)]
    return torch.from_numpy(np.stack([np.stack([w[..., j] for j in (0, 1, 0, 1)], -1) for w in widths], -2)
                            ).flatten(-2)


def _eps_free_order_1(rng, shape):
    """1 / u^2, u = q . k of independent unit vectors in R^8 (2 Beta(7/2, 7/2) - 1, a density at 0): an eps-free
    order-1 normaliser's E ||x||^-2, infinite."""
    return (rng.beta(3.5, 3.5, shape) * 2 - 1) ** -2


@pytest.mark.parametrize("nested", [True, False], ids=["nested", "fresh"])
def test_the_particle_doubling_detector_is_calibrated_and_fires_on_eps_free_tails(nested):
    """`kappa._doubling` on 2000 null sets each (Gaussian particles; alone, with a dominant particle bias, with
    replica scales spread by a factor e) fires at most at its nominal rate (two-sided `TAIL` on a and b: 0.54%, plus
    3 binomial sds); on 400 sets of an eps-free order-1 tail it fires on at least 20% (observed ~29% nested, ~33%
    fresh)."""
    rng = np.random.default_rng(1)
    nominal = 4 * kappa.TAIL
    for null in ({}, {"bias": 30.0}, {"spread": 1.0}):
        x = _doubling_replicas(lambda r, shape: r.standard_normal(shape), 2000, nested, rng, **null)
        rate = sum(kappa._doubling(r) > 1 for r in x) / len(x)
        assert rate <= nominal + 3 * math.sqrt(nominal / len(x)), (null, rate)
    x = _doubling_replicas(_eps_free_order_1, 400, nested, rng)
    assert sum(kappa._doubling(r) > 1 for r in x) / len(x) >= 0.2


@pytest.mark.parametrize("decay, beta, erase, threshold, radial", [
    ("head", True, True, 4, {"v", "decay", "beta"}),
    ("channel", True, True, 4, {"v", "beta"}),
    ("head", True, False, 4, {"v", "decay", "beta"}),
    ("head", True, True, 8, set()),
], ids=["head-decay", "channel-decay", "no-erase", "threshold-at-dv"])
def test_the_delta_rules_radial_inputs(decay, beta, erase, threshold, radial):
    """v, a per-head decay and beta (erasing or not) scale o_t's coefficients on the degenerate positions
    t < threshold; a per-channel decay does not; nothing once the threshold reaches min(dk, dv) = 8, where those
    positions' orders are not derived."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k, v = (g.linear(h, (heads, d), f"W_{n}") for n, d in (("q", dk), ("k", dk), ("v", dv)))
    rates = g.act(g.linear(h, (heads, dk) if decay == "channel" else (heads,), "W_a"), "sigmoid", name="a")
    b = g.act(g.linear(h, (heads,), "W_b"), "sigmoid", name="b") if beta else None
    o = g.delta_rule(q, k, v, rates, b, "o", erase=erase)
    op = o.producer
    orders = SimpleNamespace(numel=lambda dims: {"dk": 8, "dv": 8}[dims[0].name])
    slots = op.attrs["slots"]
    assert {slots[i] for i in of(op).radial_inputs(op, orders, threshold)} == radial


def test_in_a_repeated_block_a_parameter_after_the_refused_norm_is_refused_too():
    """Two layers of one block: W_m sits after the delta rule's output norm in its layer, but feeds the next layer's
    copy of it through the stream, so its gradient crosses it; the readout after the blocks does not. 16 particles per
    unit, as `test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_off_its_radial_inputs_is_refused`."""
    g = Graph()
    heads, dk, dv, d = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,),
               eps=0.0)
    h = g.residual(h, g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), d, "W_m"), "res",
                   scale=Mono.of(depth=-1))
    g.loss(readout(g, h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    base = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1.0}),
                                                                             {"stream": 2}))
    found = first_steps(model, ADAM, **PROBE, replicas=2, virtual=16, groups={"W_m", "W_out"})
    assert "the gradient through it " in refused(found["W_m"]) and "E ||x||^-2" in refused(found["W_m"]), found["W_m"]
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_the_pilot_shrinks_a_step_leaving_a_normalisers_smooth_region_and_a_step_left_there_is_refused(monkeypatch):
    """The control with h scaled by 1e-4: the statistic is 1e-8, above eps, but the logits' pilot step moves Z's input
    past sqrt((s + eps) / m), where its normalisation stops being analytic in c. `_within` shrinks it to a stencil of
    rho <= `RHO` (rho linear in c: one rescaling to RHO / 2, at most one more); that step taken 4 / rho times larger
    leaves the region: no admissible step."""
    model = _model(_constant_layer_norm(1e-4), ADAM, CONSTANT_BASE)
    piloted, passes, pilot, reach = [], [], kappa._pilot, kappa._stencil_rho

    def spy_pilot(change):
        piloted.append(pilot(change))
        return piloted[-1]

    def spy_reach(line, c):
        passes.append(reach(line, c))
        return passes[-1]
    monkeypatch.setattr(kappa, "_pilot", spy_pilot)
    monkeypatch.setattr(kappa, "_stencil_rho", spy_reach)
    probe = (ADAM, *(CONSTANT_PROBE[k] for k in ("betas", "batch", "seq_len", "data")), kappa.VIRTUAL // 2, 0)
    replica, _ = kappa._seed_row(model, "Z", *probe, None)
    assert passes[0] > 1 and len(passes) <= 3 and passes[-1] <= kappa.RHO, passes
    assert replica.step < piloted[0] and 0 < replica.reach <= kappa.RHO, (replica.step, piloted, replica.reach)
    with pytest.raises(LimitRefusal, match=r"no admissible step: at c = .* the smooth region of ln@0 \(reach "):
        kappa._seed_row(model, "Z", *probe, replica.step * 4 / replica.reach)


def test_a_width_coordinate_on_a_kink_at_init_is_refused_and_a_relu_hidden_layer_is_not():
    """hardswish(3 + Z h), Z zero-initialised: every width coordinate sits on the kink at 3 (an atom of their law, which
    averaging does not smooth: b ~ 1 / h), so Z's step is refused; a relu MLP's hidden kinks are averaged."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    y = g.act(g.offset(g.linear(h, n, "Z", zero_init=True), "z3", value=3.0), "hardswish", name="y")
    g.loss(readout(g, g.add(g.linear(y, n, "W"), g.linear(h, n, "W_h"), "sum"), out, "W_out"), CROSS_ENTROPY)
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"Z"})
    assert found["Z"].reason.startswith("no admissible step: at c = "), found["Z"]
    assert "the smooth region of y@0 (reach inf)" in found["Z"].reason, found["Z"]
    relu = Graph()
    d_in, n, d_out = relu.dim("in"), relu.dim("hidden", width=1), relu.dim("out")
    h = relu.act(relu.linear(relu.input("x", d_in), n, "W_in"), "relu", name="h0")
    relu.loss(readout(relu, relu.act(relu.linear(h, n, "W_h"), "relu", name="h1"), d_out, "W_out"), CROSS_ENTROPY)
    found = first_steps(_model(relu, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"W_in", "W_h"})
    assert all(_not_crossing(f) for f in found.values()), found


def test_a_top_k_selection_the_step_moves_is_refused_and_a_step_leaving_the_scores_is_not():
    """Top-2 of 4 sigmoid(A h) scores per token routing V x into the readout's input: A's step makes the selector's noise
    untracked (`select.UNTRACKED`: a stepped weight's sampled moments), so the selection along it is refused; V's step
    leaves the scores."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    experts, top = g.dim("experts", base_size=4), g.dim("topk", base_size=2)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    scores = g.act(g.linear(h, experts, "A"), "sigmoid", name="s")
    routed = g.route(scores, g.linear(x, (experts, n), "V"), experts, top, "routed")
    routed = g.scale(routed, Mono.of(), base_factor=0.01)
    g.loss(readout(g, g.add(h, routed, "sum"), out, "W_out"), CROSS_ENTROPY)
    found = first_steps(_model(g, ADAM, {**MLP_BASE, "experts": 4, "topk": 2}), ADAM, **CONSTANT_PROBE, replicas=2,
                        groups={"A", "V"})
    assert refused(found["A"]).startswith(f"routed: {UNTRACKED} A__0 (updated)"), found["A"]
    assert _not_crossing(found["V"]), found["V"]


def _tanh_norm(kind: str, eps: float, factor: float = 1.0, clamp: bool = False) -> Graph:
    """A ``kind`` norm (eps ``eps``) over the hidden features of ``factor`` tanh(W_in x), read by W."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "tanh")
    h = h if factor == 1 else g.scale(h, Mono.of(), base_factor=factor)
    g.loss(readout(g, g.norm(h, "n", gain=False, kind=kind, eps=eps, clamp=clamp), g.dim("out"), "W"), CROSS_ENTROPY)
    return g


def test_an_rms_norm_whose_statistic_sits_below_eps_refuses_a_step_moving_it():
    """tanh's mean square (below 1) against eps 10: nonzero but eps-dominated at init, so W_in's step is refused."""
    found = first_steps(_model(_tanh_norm("rms", 10.0), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W_in"})
    assert refused(found["W_in"]).startswith("n@0: its mean square is "
                                           "eps-dominated at init (order r^0"), found["W_in"]
    assert found["W_in"].reason.endswith("the loss along a step is eps-dominated, and the step moves it"), found["W_in"]


@pytest.mark.parametrize("eps, clamp, what", [(1e-12, False, "sum of squares"), (1e-7, True, "norm")],
                         ids=["l2", "clamp"])
def test_an_l2_norm_eps_dominated_at_the_base_shape_refuses_even_a_group_not_moving_it(eps, clamp, what):
    """1e-10 tanh's sum of squares over the growing hidden features (~1e-19 at the base shape) against eps 1e-12 (a
    clamp's eps^2 1e-14): the limit drops eps (the sum grows like r), the base shape's output is set by it, so even
    the readout, whose step leaves the norm's input, is refused."""
    found = first_steps(_model(_tanh_norm("l2", eps, 1e-10, clamp), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W"})
    assert refused(found["W"]).startswith(f"n@0: its {what} is eps-dominated at init (order r^1, "
                                        "smallest value at the base shape "), found["W"]
    assert found["W"].reason.endswith("which the limit (where the statistic outgrows eps) does not describe"), found


def test_an_l2_norm_with_a_zero_row_no_step_moves_refuses_no_group_for_it():
    """An l2 norm over the growing hidden features of rope(h) - h, exactly zero at position 0 for every step: its
    statistic is zero there at init and its order is r^1, but it is not eps-dominated, so no group is refused for it:
    W and W_h leave the norm's input, and W_in moves only the other rows."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    d = g.add(g.rope(h, "r", over=n), g.scale(h, Mono.of(), base_factor=-1.0), "d")
    g.loss(readout(g, g.add(g.linear(g.norm(d, "n", gain=False, kind="l2"), n, "W"), g.linear(h, n, "W_h"), "sum"),
                   out, "W_out"), CROSS_ENTROPY)
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2)
    assert all(_not_crossing(f) for f in found.values()), found


def test_a_clamped_l2_norm_above_its_clamp_at_the_base_shape_is_not_refused_for_eps():
    """The clamp at eps 1e-12 (eps^2 1e-24, below the ~1e-19 sum): the limit's dropped eps is negligible already."""
    found = first_steps(_model(_tanh_norm("l2", 1e-12, 1e-10, True), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W"})
    assert _not_crossing(found["W"]), found["W"]


def _over_rows(attrs: dict) -> SimpleNamespace:
    """A stand-in norm op with ``attrs``, its statistic over the trailing dim."""
    return SimpleNamespace(attrs={**attrs, "over": Reduction((Dim("d", Mono.of()),))})


def test_a_uniform_shift_of_a_large_row_is_rounding_not_movement(monkeypatch):
    """A LayerNorm row of entries ~1e6 across binades, shifted equally by 0.3: the centred change is float64 rounding
    (~1e-11, within `MOVED_TOL` of the row's largest entry) and reaches 0; with no tolerance the rounding reads as
    movement; a non-uniform change of 1e-3 is movement."""
    x0 = Series.of(torch.tensor([[1e6 + 0.1, -1e6 + 0.7, 5e5 + 1.3, 2e6 - 0.37]], dtype=torch.float64))
    layer = _over_rows({"norm_kind": "layer"})
    shifted = Series.of(x0.coef(0) + 0.3)
    assert not _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).any()
    moved = Series.of(x0.coef(0) + torch.tensor([[1e-3, 0.0, -1e-3, 0.0]], dtype=torch.float64))
    assert _reach(layer, moved, x0, (1, 4), 1.0, 0, 1e-12).gt(0).all()
    monkeypatch.setattr(norm_module, "MOVED_TOL", 0.0)
    assert _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).gt(0).any()


def test_the_reach_is_the_distance_ratio_to_the_nearest_singularity():
    """Rows x0 of norms 5 and 2, a change of norm 0.5 on each, eps 1, per row: a clamp's rho = |dx| / (|x0| - eps),
    0.5 / 4 and 0.5 / 1; an l2 norm's sqrt(s(dx) / (s(x0) + eps)), sqrt(0.25 / 26) and sqrt(0.25 / 5); no change
    reaches 0."""
    x0 = Series.of(torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float64))
    x = Series.of(x0.coef(0) + torch.tensor([[0.3, 0.4], [0.0, 0.5]], dtype=torch.float64))
    clamp, l2 = (_over_rows({"norm_kind": "l2", "clamp": c}) for c in (True, False))
    assert torch.allclose(_reach(clamp, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.125] * 2, [0.5] * 2], dtype=torch.float64))
    assert torch.allclose(_reach(l2, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.25 / 26] * 2, [0.25 / 5] * 2], dtype=torch.float64).sqrt())
    assert not _reach(clamp, x0, x0, (2, 2), 1.0, 0, 1.0).any()


def test_a_zero_row_does_not_hide_an_eps_dominated_one():
    """RMS rows over 4 entries at eps 1e-2: one exactly zero (a cancellation), one of mean square 1e-8
    (eps-dominated), one O(1): both degenerate rows are marked, the O(1) one is not."""
    x = Series.of(torch.tensor([[0.0] * 4, [1e-4] * 4, [1.0, -1.0, 2.0, 0.5]], dtype=torch.float64))
    why, dominated, rows = _degenerate(_over_rows({"norm_kind": "rms"}), x, (3, 4), 1.0, 0, 1e-2, None)
    assert "a cancellation" in why and "eps-dominated" in why and dominated, why
    assert rows.tolist() == [[True] * 4, [True] * 4, [False] * 4]


def _growing(*names: str) -> SimpleNamespace:
    """A stand-in `LimitModel` carrying `crossing_reach`: the dims named grow."""
    model = SimpleNamespace(layout=SimpleNamespace(grows=lambda d: d.name in names))
    model.crossing_reach = lambda *args, **kwargs: LimitModel.crossing_reach(model, *args, **kwargs)
    return model


def test_a_kink_on_fixed_dims_the_step_crosses_is_refused_naming_the_op():
    """The stencil gate reads the activation's reach on a fixed-size row. A step across abs's kink is refused and a
    step leaving the row fixed (as a readout step does) is admissible."""
    g = Graph()
    d = g.dim("d")
    op = g.act(g.input("x", d, encoding="dense"), "abs", name="k").producer
    init = Series.of(torch.tensor([1.0, -2.0], dtype=torch.float64))
    model = _growing()
    model.at_init = False
    model.init_input = lambda *_: init
    model.smooth_reach = {}
    model._degenerate = {}
    model.record_reach = lambda name, reach: LimitModel.record_reach(model, name, reach)
    model.fn = lambda _: torch.abs
    model.act_axes = lambda _: (d,)
    model.smooth = lambda fn, op, x, axes, name: fn(x.value.coef(0))

    def forward(c):
        value = Series.of((1 - c) * init.coef(0))
        x = SimpleNamespace(axes=(d,), shape=(2,), value=value)
        return of(op).limit(op, model, [x], 0, "k@0")

    with pytest.raises(LimitRefusal, match=r"^no admissible step: at c = .*smooth region of k@0 \(reach "):
        kappa._admissible(SimpleNamespace(limit=model, forward=forward), 2.0)
    unchanged = SimpleNamespace(limit=model, forward=lambda _: forward(0))
    logits, reach = kappa._admissible(unchanged, 2.0)
    assert torch.equal(logits, init.coef(0).abs()) and reach == 0.0


def test_a_crossing_entry_is_averaged_only_where_its_deciding_order_varies_along_a_growing_dim():
    """Rows over a fixed axis, columns a growing dim: row 0's leading gap is constant along it, row 1's varies; a
    subleading term varies on both. Row 0 keeps its finite rho, row 1 is averaged to 0."""
    hidden = Graph().dim("hidden", width=1)
    lead0 = torch.tensor([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    sub = torch.tensor([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]], dtype=torch.float64)
    gap0 = Series({Fraction(0): Term(lead0, {}), Fraction(-1, 2): Term(sub, {})})
    gap = Series({Fraction(0): Term(lead0 - 0.5, {}), Fraction(-1, 2): Term(sub, {})})
    reach = _growing("hidden").crossing_reach(("row", hidden), (2, 3), gap0, gap)
    assert reach.tolist() == [[0.25, 0.25, 0.25], [0.0, 0.0, 0.0]]


def _inverse_power_moment(power: int, var: float, orders: int = 4) -> float:
    """E[(1 + d)^-power] for d ~ N(0, var), as the asymptotic series sum_j C(2j + power - 1, 2j) (2j - 1)!! var^j."""
    return sum(math.comb(2 * j + power - 1, power - 1) * math.prod(range(1, 2 * j, 2)) * var ** j for j in range(orders))


def test_the_ratio_bias_is_the_ratio_of_means_second_order_bias():
    """Independent a, b ~ N(1, 0.2^2) over R = 8 replicas: E[b-bar / a-bar] - 1 = E[a-bar^-1] - 1 = Var a / R + ...; the
    mean of `_delta`'s second-order bias of b / a over 20000 replica sets is Var a / R E[a-bar^-3] (a-bar^-3 weights the
    unbiased sample variance of a), so the paired differences centre on the third-order terms the estimate omits."""
    gen = torch.Generator().manual_seed(0)
    sd, replicas = 0.2, 8
    a, b = (1 + sd * torch.randn(20000, replicas, generator=gen, dtype=torch.float64) for _ in range(2))
    realised = b.mean(1) / a.mean(1) - 1
    estimated = torch.tensor([kappa._delta(lambda m: m[1] / m[0], torch.stack((x, y), 1))[2] for x, y in zip(a, b)])
    var = sd ** 2 / replicas
    gap = _inverse_power_moment(1, var) - 1 - var * _inverse_power_moment(3, var)
    assert abs((realised - estimated).mean().item() - gap) <= bands.mean((realised - estimated).tolist(), tests=2)
    assert abs(estimated.mean().item() - var * _inverse_power_moment(3, var)) <= bands.mean(estimated.tolist(), tests=2)


def test_a_nonlinear_step_on_particle_averaged_gradient_entries_is_refused():
    """A gain over a fixed dim read through a growing hidden layer: each of its gradient entries is a particle average,
    whose sign has a V^-1/2 bias. Flagged and refused under Adam (before any run), not under SGD (linear) nor for
    W_in (a growing dim), nor where no growing dim lies on its way to the loss (its entries not averaged)."""
    def graph(width: int) -> Graph:
        g = Graph()
        d_in = g.dim("in")
        hidden = g.dim("hidden", width=width)
        h = g.act(g.linear(g.gain(g.input("x", d_in), "A", (d_in,)), hidden, "W_in"), "tanh")
        g.loss(readout(g, h, g.dim("out"), "W_out"), CROSS_ENTROPY)
        return g
    g = graph(1)
    assert kappa._averaged(_model(g, ADAM, MLP_BASE), "A", ADAM)
    assert not kappa._averaged(_model(g, SGD, MLP_BASE), "A", SGD)
    assert not kappa._averaged(_model(g, ADAM, MLP_BASE), "W_in", ADAM)
    assert not kappa._averaged(_model(graph(0), ADAM, MLP_BASE), "A", ADAM)
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, virtual=4, groups={"A"})["A"]
    assert "particle averages" in found.reason, found


def test_leave_one_out_controls_keep_the_mean_unbiased_and_cut_its_variance():
    """x = 2 + 3 c + noise (sd 1), c of mean exactly 0 and sd 1, R = 16, 4000 replica sets: the adjusted mean is
    unbiased (within z standard errors of 2) and its variance near the noise's (1 / R, not 10 / R); a control
    uncorrelated with x (negative control) inflates the variance by at most the leave-one-out fit's p / (R - p - 2)."""
    gen = torch.Generator().manual_seed(0)
    c, noise = (torch.randn(4000, 16, 1, generator=gen, dtype=torch.float64) for _ in range(2))
    x = 2 + 3 * c + noise
    adjusted = torch.stack([kappa._adjusted(xs, cs).mean() for xs, cs in zip(x, c)])
    raw = x.mean((1, 2))
    assert abs(adjusted.mean().item() - 2) <= bands.mean(adjusted.numpy())
    assert adjusted.var().item() <= 1.25 / 16 < raw.var().item() / 4
    unrelated = torch.stack([kappa._adjusted(xs, cs).mean() for xs, cs in zip(noise, c)])
    assert unrelated.var().item() <= noise.mean((1, 2)).var().item() * (1 + 1 / 13) * 1.1


def test_the_held_out_loss_integrates_its_target_exactly():
    """`validate.expected_loss` is the target law's mixture of `mean_loss` over every constant target, for a class
    loss, and the uniform mixture over the visible keys for a pairwise one."""
    gen = torch.Generator().manual_seed(0)
    g = mlp()
    logits = [torch.randn(3, 4, 8, generator=gen, dtype=torch.float64)]
    law = torch.softmax(torch.randn(5, generator=gen, dtype=torch.float64), 0)
    mixture = sum(p * mean_loss(g, logits, torch.full((3, 4), k), 3) for k, p in enumerate(law))
    assert torch.allclose(expected_loss(g, logits, law, 3), mixture)
    scores = Graph()
    pair = scores.input("s", scores.dim("keys"), encoding="dense")
    scores.loss(pair, CROSS_ENTROPY)
    y = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64).unsqueeze(-1)
    y[0, 1, 2] = -math.inf
    rows = y.squeeze(-1).reshape(-1, 4)
    visible = [torch.isfinite(r) for r in rows]
    exact = sum(-(torch.log_softmax(r, 0)[v]).mean() for r, v in zip(rows, visible)) / (2 * 3)
    assert torch.allclose(expected_loss(scores, [y], law, 2), exact)


@pytest.mark.parametrize("doubling_score", [None, 0.5, 2.0], ids=["no-premise", "passes-screen", "fires"])
def test_a_group_bounds_kappa_by_its_extrapolated_means_from_the_same_seeds_at_every_width(monkeypatch, doubling_score):
    """`kappa._run` replaced by replicas of known a_h = a + 3 h^2, b_h = b + 5 h^2 (a, b by seed and width): the seeds
    run at V/2, V and 2V are the same; E[a] and E[b] are the 2V replicas' means Richardson-extrapolated in h (exact
    here), kappa their ratio, its error P115 (92)'s (e_b + kappa e_a) / (E[a] - e_a) of their error estimates; the limit
    readout, step-expansion, particle-bias and sampling assumptions are stated. The fixed-eps screen reads the raw
    replicas only under its premise and vetoes the estimate when it fires."""
    seen, screened = [], []
    stated = () if doubling_score is None else (FIXED_EPS_PARTICLES,)

    def run(model, group, rules, optimizer, betas, virtual, seed, data, batches, step):
        seen.append((virtual, seed))
        u, w = torch.rand(2, generator=torch.Generator().manual_seed(seed + virtual), dtype=torch.float64).tolist()
        a, b, h = 1 + 0.3 * u, 2 + 0.5 * w, 0.3
        return kappa._Replica([a + 3 * h * h, b + 5 * h * h, a + 0.75 * h * h, b + 1.25 * h * h], [0.0] * 4, stated,
                              h, 0.0, (0.0, 0.0), (0.0, 0.0))

    def screen(x):
        screened.append(x)
        return doubling_score

    monkeypatch.setattr(kappa, "_run", run)
    monkeypatch.setattr(kappa, "_controls", lambda *args: torch.zeros(3, dtype=torch.float64))
    monkeypatch.setattr(kappa, "_doubling", screen)
    found = kappa._group(_model(mlp(), SGD, MLP_BASE), "W_h", SGD, DEFAULT_BETAS, BATCH, SEQ, PROBE["data"], 6, 8, 3,
                         {})
    assert seen == [(v, s) for v in (4, 8, 16) for s in range(3, 9)]
    if doubling_score == 2.0:
        assert isinstance(found, kappa.Unbounded) and "does not halve per doubling" in found.reason, found
    found = found.estimate if isinstance(found, kappa.Unbounded) else found
    assert found.doubling == doubling_score
    if doubling_score is None:
        assert not screened
    else:
        (raw,) = screened
        assert raw is found.replicas and FIXED_EPS_PARTICLES in found.stated
    ab = [torch.rand(2, generator=torch.Generator().manual_seed(s + 16), dtype=torch.float64) for s in range(3, 9)]
    a = math.fsum(1 + 0.3 * x[0].item() for x in ab) / 6
    b = math.fsum(2 + 0.5 * x[1].item() for x in ab) / 6
    assert (found.a, found.b) == (pytest.approx(a), pytest.approx(b)) and found.kappa == pytest.approx(b / a)
    assert found.error == pytest.approx((found.b_error + found.kappa * found.a_error) / (found.a - found.a_error))
    assert {KAPPA_LIMIT_READOUT, KAPPA_STEP_EXPANSION, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL} <= set(found.stated)


def test_the_limit_readout_reduces_classes_across_the_old_particle_cutoff():
    """At V/2 = 2 the old K/N was 1/4 at K = 8 and 1/2 at K = 16. Both plain readouts reduce to two rows under
    SGD. A scaled output or a fixed fan-in falls outside the reduced readout's structural premise."""
    def graph(scaled=False, width=1):
        g = Graph()
        h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=width), "W_in"), "tanh")
        logits = readout(g, h, g.dim("out"), "W_out")
        g.loss(g.scale(logits, Mono.of(), base_factor=2.0) if scaled else logits, CROSS_ENTROPY)
        return g

    for classes in (8, 16):
        model = _model(graph(), SGD, {**MLP_BASE, "out": classes})
        data = DataLaw.zipf(classes)
        gen = torch.Generator().manual_seed(0)
        batches = [kappa.probe(model.graph, model.shape.base, 2, 2, data, gen) for _ in range(2)]
        rules = {n: r if n == "W_out" else replace(r, lr=None) for n, r in model.rules.items()}
        line = kappa._stepped(model, "W_out", rules, SGD, DEFAULT_BETAS, 2, 0, data, *batches)
        assert line.readout.classes.classes == classes
        assert line.forward(0.0).shape == (2, 4, 2)
    with pytest.raises(LimitRefusal, match="not a plain linear readout's output"):
        kappa._readout(graph(scaled=True))
    with pytest.raises(LimitRefusal, match="not an untied map from growing to fixed dims"):
        kappa._readout(graph(width=0))


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_run_at_a_full_vocabulary_holds_no_class_sized_array(optimizer):
    """K = 50304 classes on the MLP: a stepped run's readout writes the reduced class space (2 rows integrated under
    SGD, the step's D <= 32 target classes plus the rest under Adam), so no parameter, activation or reduced logit has
    an axis of K entries."""
    k = 50304
    model = _model(mlp(), optimizer, {**MLP_BASE, "out": k})
    data = DataLaw.zipf(k)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, data, gen) for _ in range(2)]
    rules = {n: r if n == "W_h" else replace(r, lr=None) for n, r in model.rules.items()}
    line = kappa._stepped(model, "W_h", rules, optimizer, DEFAULT_BETAS, 4, 0, data, *batches)
    classes = 2 if optimizer is SGD else len(torch.unique(batches[0][1])) + 1
    shapes = [n.shape for n in line.limit.params.values() if hasattr(n, "shape")]
    shapes += [n.shape for n in line.limit.values.values()]
    assert shapes and max(max(s, default=0) for s in shapes) < k
    assert line.forward(0.0).shape == (2, BATCH * SEQ, classes)


def test_the_integrated_curvature_matches_the_exact_kernels_over_replicas():
    """SGD on W_out (targets integrated): per replica the per-row kernel k is read off a run seeding each step row on
    its own reduced class (`kappa.kernel_step` then gives B exactly); the integrated run's b, whose Rademacher signs must
    be independent of the probe batch, matches the mean of those B within z standard errors (a sign stream shared with
    the batch's tokens gave 3.5 B)."""
    model = _model(mlp(), SGD, MLP_BASE)
    rules = {n: r if n == "W_out" else replace(r, lr=None) for n, r in model.rules.items()}
    law = torch.tensor(PROBE["data"].targets, dtype=torch.float64)
    rows = BATCH * SEQ
    weights = torch.full((rows,), 1 / rows, dtype=torch.float64)
    exact, found = [], []
    for seed in range(24):
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
        lines = []
        for unit in (True, False):
            classes = kappa._classes

            def reduced(*args, unit=unit, classes=classes):
                c = classes(*args)
                return replace(c, seeds=torch.eye(rows, dtype=torch.float64) / rows,
                               scales=torch.ones(rows, dtype=torch.float64)) if unit else c
            kappa._classes = reduced
            try:
                lines.append(kappa._stepped(model, "W_out", rules, SGD, DEFAULT_BETAS, 64, seed, PROBE["data"], *batches))
            finally:
                kappa._classes = classes
        f_unit, f = ((line.forward(1e-3) - line.forward(-1e-3)) / 2e-3 for line in lines)
        exact.append(kappa.kernel_step(-f_unit.mean(0) * rows, 1.0, weights, weights, law)[1])
        found.append(lines[1].readout.classes.curvature(f[0], f[1], 0, 0).item())
    gap = torch.tensor(found) - torch.tensor(exact)
    assert abs(gap.mean().item()) <= bands.mean(gap.numpy()), (found, exact)


class _RunObjects:
    """Weak references to what each run allocates that a reference cycle could keep: its LimitModel, every `Slices`
    (with its value) and every normaliser's radial callback (the covered gradient's, `Tape._radial`)."""

    def __init__(self, monkeypatch):
        self.runs, self.radials = [[]], 0
        built, radial, init = kappa.LimitModel, Tape._radial, slices_module.Slices.__init__

        def build(*args, **kwargs):
            limit = built(*args, **kwargs)
            self.runs[-1].append(weakref.ref(limit))
            return limit

        def held_radial(tape, *args):
            pulls = radial(tape, *args)
            self.runs[-1].extend(weakref.ref(f) for pull in pulls for f in pull.rad)
            self.radials += sum(len(pull.rad) for pull in pulls)
            return pulls

        def held_slices(slices, value, *args, **kwargs):
            init(slices, value, *args, **kwargs)
            self.runs[-1].extend((weakref.ref(slices), weakref.ref(value)))
        monkeypatch.setattr(kappa, "LimitModel", build)
        monkeypatch.setattr(Tape, "_radial", held_radial)
        monkeypatch.setattr(slices_module.Slices, "__init__", held_slices)

    def next_run(self) -> int:
        """Start recording a new run; how many of the earlier runs' objects are alive."""
        alive = sum(ref() is not None for run in self.runs for ref in run)
        self.runs.append([])
        return alive


@pytest.mark.parametrize("graph, optimizer, base, group", [
    (mlp, SGD, MLP_BASE, "W_h"),
    (mlp, ADAM, MLP_BASE, "W_h"),
    (_delta_readout, ADAM, DELTA_BASE, "W_v"),
], ids=["mlp-sgd", "mlp-adam", "delta-adam"])
def test_a_replica_run_is_freed_by_refcount_when_its_replica_returns(monkeypatch, graph, optimizer, base, group):
    """No two runs are alive at once without a collection: with the collector off, everything a run allocated that a
    cycle could keep (`_RunObjects`, its rounding pass's radial callbacks included) is dead as soon as `kappa._run`
    returns, and nothing is collected."""
    model = _model(graph(), optimizer, base)
    first_steps(model, optimizer, **PROBE, replicas=2, groups={group}, virtual=16)    # first use builds caches (cycles)
    objects, alive, run = _RunObjects(monkeypatch), [], kappa._run

    def check(*args):
        replica = run(*args)
        alive.append(objects.next_run())
        return replica

    monkeypatch.setattr(kappa, "_run", check)
    monkeypatch.setattr(kappa, "gc", SimpleNamespace(collect=lambda: pytest.fail("a returning run was collected")))
    gc.collect()
    gc.disable()
    try:
        first_steps(model, optimizer, **PROBE, replicas=2, groups={group}, virtual=16)
    finally:
        gc.enable()
    assert alive and not any(alive) and objects.radials, (alive, objects.radials)


@pytest.mark.parametrize("site, collects", [("build", True), ("build", False), ("stencil", True)],
                         ids=["build", "build-planted-no-collection", "stencil"])
def test_a_raising_run_is_collected_once_before_the_next_run_is_built(monkeypatch, site, collects):
    """A run refused after its build (``site``: in `kappa._stepped`, held in cycles by its context; or in the stencil
    after its rounding pass's backward) is dead before the next run is built (W_in's refused run, then W_h's): none of
    its objects (`_RunObjects`) is alive, the next `kappa._run` having collected once. The plant skips that collection
    and the build-site run survives."""
    model = _model(mlp(), SGD, MLP_BASE)
    first_steps(model, SGD, **PROBE, replicas=2, groups={"W_h"}, virtual=16)    # first use builds caches (cycles)
    objects, alive, collected = _RunObjects(monkeypatch), [], []
    built = kappa.LimitModel

    def build(*args, **kwargs):
        alive.append(objects.next_run())
        return built(*args, **kwargs)

    def refuse(*args):
        raise LimitRefusal("planted refusal")

    def collect():
        collected.append(len(alive))
        return gc.collect() if collects else 0

    monkeypatch.setattr(kappa, "LimitModel", build)
    monkeypatch.setattr(kappa, {"build": "take_unreached", "stencil": "_resolved"}[site], refuse)
    monkeypatch.setattr(kappa, "gc", SimpleNamespace(collect=collect))
    gc.collect()
    gc.disable()
    try:
        found = first_steps(model, SGD, **PROBE, replicas=2, groups={"W_in", "W_h"}, virtual=16)
    finally:
        gc.enable()
    assert all(isinstance(x, Undetermined) and "planted refusal" in x.reason for x in found.values()), found
    assert collected == [1] and alive[0] == 0 and (alive[1] == 0) == collects, (collected, alive)


def test_the_executed_probe_folds_its_held_out_draw_to_every_input(monkeypatch):
    """Token tables of 12 and 4 rows: the step and the held-out batches (drawn over 12 ids) both read the 4-row input
    folded, so the held-out pass reaches the pilot rather than failing on an id above 3."""
    g = Graph()
    hidden, out = g.dim("hidden", width=1), g.dim("out")
    h = g.add(g.linear(g.input("a", g.dim("va")), hidden, "W_a"), g.linear(g.input("b", g.dim("vb")), hidden, "W_b"),
              "h")
    g.loss(g.linear(g.act(h, "tanh"), out, "Z"), CROSS_ENTROPY)
    model = _model(g, SGD, {"va": 12, "vb": 4, "hidden": 16, "out": 8})

    def stop_at_pilot(change):
        raise LimitRefusal("reached the pilot")
    monkeypatch.setattr(kappa, "_pilot", stop_at_pilot)
    with pytest.raises(UnsupportedMeasurementError, match="reached the pilot"):
        executed(model, SGD, "Z", **{**PROBE, "data": DataLaw.zipf(8)}, seeds=range(1))
