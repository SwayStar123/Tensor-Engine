"""`limit_reference`: the caller's derivation against the Tensor Programs limit, its rows those of `tp.compare`, what is
out of its reach, and a planted fault it must catch."""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from dataclasses import replace
from fractions import Fraction

import pytest

from experiments.tp_engine_check import GRAPHS
from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, derive_for, derive_in_limit_regime
from tensor_engine import onset, solve
from tensor_engine.assumptions import EXACT_CANCELLATION
from tensor_engine.errors import ScaleTooComplex
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.model_zoo.models import mlp, parallel_block, readout_into_stack
from tensor_engine.onset import (REFUSED_RECURRENCE, TRAINED_ALIGNMENT, NoLimit, Orders, common_parts, init_forward,
                                 orders)
from tensor_engine.solve import BROADCAST_MEAN_PREFIX, COPY_COMMON_PREFIX, InvalidState, Violation, evaluate
from tensor_engine.tp.compare import (ParticleNoise, Row, _first_steps, _nondegeneracy, _past_crossovers,
                                      rank_regime_mismatches, scalar_exp, verdicts)
from tensor_engine.errors import DerivationError
from tests.tp_models import diluted_tied_head, mlp_zero_readout


def test_muon_reads_the_limits_rank_regime_of_a_growing_by_fixed_grid_linear():
    """At the limit's counts the grid linear W_grid (fan-in growing, fan-out a fixed state) reads the limit's fixed
    rank, which the limit's fixed batch realises: no rank regime mismatch (the reading at the base sizes grew)."""
    from tensor_engine.primitives.scan import conformance_graph

    base = {"in": 4, "width": 4, "state": 3, "out": 3}
    d = derive_in_limit_regime(conformance_graph(), MUON, base)
    assert "W_grid" in d.params and rank_regime_mismatches(d) == {}


def test_verdicts_set_each_rows_kind():
    """`verdicts` and `_first_steps` set the kind with the verdict: one row of each of their branches."""
    engine = {("update", name): Fraction(claim) if claim is not None else None
              for name, claim in (("larger", 0), ("none", None), ("agree", 0), ("smaller", 0), ("zero", 0),
                                  ("tied", 0))}
    tp = {"larger": 1, "none": 1, "agree": 0, "smaller": -1, "zero": None, "tied": -1}
    raw = [("update", name, 1, None if e is None else Fraction(e), 1.0) for name, e in tp.items()]
    assert {r.name: r.kind for r in verdicts(raw, engine)} == {
        "larger": "real", "none": "real", "agree": "agree", "smaller": "real", "zero": "real", "tied": "real"}
    # flagged: uncalibrated particle-noise diagnostic; seen at a larger order by a replica: real above the engine's order, unresolved at it,
    # judged at the replica's order below it (every seed is below the engine's: still TP smaller)
    noisy = ParticleNoise(seeds=2, family=1, flagged={("update", "larger", 1)},
                          larger={("update", "smaller", 1): Fraction(-1, 2), ("update", "none", 1): 2,
                                  ("update", "tied", 1): 0})
    judged = {r.name: r for r in verdicts(raw, engine, noisy)}
    assert {name: r.kind for name, r in judged.items()} == {
        "larger": "unresolved", "none": "real", "agree": "agree", "smaller": "real", "zero": "real", "tied": "unresolved"}
    assert judged["smaller"].tp == Fraction(-1, 2) and judged["smaller"].verdict == "TP smaller"

    def first_steps(steps, tp=Fraction(-1), stated=()):
        """The kind `_first_steps` gives a step-1 row read at ``tp`` where the engine's update orders are ``steps``
        (the last one held), its steady order r^0, its parameter stating ``stated``."""
        ahead = Orders([], [{"x": m} for m in steps], [], [], {"update": {"x": Mono.of(width=0)}}, ())
        (row,) = _first_steps([Row("update", "x", 1, Fraction(0), tp, 1.0, "TP smaller", kind="real")], ahead,
                              {"depth": 2.0}, {"x": stated})
        return row.kind
    assert first_steps([Mono.of(width=Fraction(-1, 2))]) == "real"         # the engine predicts another order here
    assert first_steps([Mono.of(width=-1)]) == "onset"                     # its order at no fixed step
    assert first_steps([Mono.of(width=-1), Mono.of(width=-1), Mono.of(width=0)]) == "onset"     # from step 3
    # exactly zero at every step against the steady r^0: onset only under the stated cancellation
    assert first_steps([None], tp=None, stated=(EXACT_CANCELLATION,)) == "onset"
    assert first_steps([None], tp=None) == "real"
    # zero at step 1, then the steady width order with another depth order: reached from step 2 in what rows compare
    assert first_steps([None, Mono.of(width=0, depth=-1)], tp=None) == "onset"
    assert first_steps([Mono.of(width=0)], tp=None) == "real"              # the engine predicts r^0 here


def test_the_fixed_point_is_the_first_step_every_order_holds():
    """`Orders.fixed_point`: the first step from which every quantity's orders are the last step's, not the length of
    the recorded steps (`orders` records one step past it)."""
    zero, small = Mono.of(width=0), Mono.of(width=Fraction(-1, 2))

    def fixed(delta, update):
        steps = [{} for _ in delta]
        return Orders(steps, [{"x": m} for m in update], steps, [{"x": m} for m in delta], {}, ()).fixed_point()
    assert fixed([zero, zero], [zero, zero]) == 1
    assert fixed([small, zero], [zero, zero]) == 2
    assert fixed([zero, zero, zero], [small, small, zero]) == 3
    assert fixed([None, zero, zero], [zero, zero, zero]) == 2


def test_no_order_of_an_mlp_rests_on_the_training_alignment():
    """The statement is derived, not blanket: an MLP's orders reach their fixed point under the init-scale coherence
    too, so neither the orders nor any parameter carry it."""
    build, _, _ = GRAPHS["mlp"]
    for optimizer in (SGD, ADAM):
        d = derive_for(build(), optimizer)
        ahead = orders(d, optimizer)
        assert ahead.trained_alignment == {} and TRAINED_ALIGNMENT.name not in {s.name for s in ahead.stated}
        assert not any(s.name == TRAINED_ALIGNMENT.name for stated in d.param_stated.values() for s in stated)


def test_a_gradient_alone_on_the_alignment_is_stated_only_where_a_rule_reads_it():
    """Adam's step is scale-invariant and its eps sits at the smallest reading of both brackets, so the transformer's
    W_q / W_k, whose gradients alone rest on the training-built alignment (not their updates), state nothing; a
    gradient-coupled L2 decay, sized against that gradient, states it on exactly them (negative control)."""
    from tensor_engine.calculus import Chain, Elementwise
    from tests.derivation_grid import GRAPHS as GRID

    coupled = Chain(Elementwise(), gradient_coupled_l2=True)
    for optimizer, stated in ((ADAM, False), (coupled, True)):
        d = derive_for(GRID["transformer"](), optimizer)
        rests = orders(d, optimizer).trained_alignment
        alone = rests["grad"] - rests.get("update", frozenset())
        assert alone == {"W_q0", "W_k0", "W_q1", "W_k1"} and not rests.get("delta")
        assert {n for n, s in d.param_stated.items() if TRAINED_ALIGNMENT in s} == (alone if stated else set())


@pytest.mark.parametrize("refusal", [InvalidState, NoLimit])
def test_a_refused_unaligned_recurrence_leaves_every_fixed_point_order_on_the_alignment(monkeypatch, refusal):
    """Where only the init-scale recurrence (``aligned`` false) refuses a state, no fixed-point order is shown free of
    the training-built alignment: every nonzero one rests on it (stated with the refusal's message), and the orders
    themselves are the aligned recurrence's (Adam). SGD's steps are sized at the peak over both brackets
    (`onset.peak_gradients`): without the lower one no peak is derived, so the derivation is unsettled with that
    refusal and its orders are refused, not read off the aligned bracket alone."""
    import tensor_engine.onset as onset_module

    clean = orders(derive_for(mlp(), ADAM), ADAM)
    recurrence = onset_module._recurrence

    def refusing(derivation, optimizer, damping, reading, peak, aligned):
        if not aligned:
            raise refusal("refused")
        return recurrence(derivation, optimizer, damping, reading, peak, aligned)
    monkeypatch.setattr(onset_module, "_recurrence", refusing)
    d = derive_for(mlp(), SGD)
    assert not d.settled and any("the onset recurrence the steps are sized by was refused" in u for u in d.unsettled)
    with pytest.raises(DerivationError, match="peak_gradients: a recurrence is refused"):
        orders(d, SGD)
    ahead = orders(derive_for(mlp(), ADAM), ADAM)
    assert ahead.update == clean.update and TRAINED_ALIGNMENT.refused_by(refusal("refused")) in ahead.stated
    assert all(ahead.rests_on_alignment("update", p) for p in clean.update[-1])
    zero = [n for n, v in ahead.delta[-1].items() if v is None]       # an exactly-zero order rests on nothing
    assert zero and not any(ahead.rests_on_alignment("delta", n) for n in zero)


def test_orders_are_memoised_on_what_they_read():
    """`derive_for`'s orders (`onset.alignment_params`) are the ones `orders` returns after; a copy with other scales,
    or another damping, reads anew."""
    d = getattr(solve.derive_for, "__wrapped__", solve.derive_for)(mlp(), SGD)    # fresh: a shared one's memo is empty
    ahead = orders(d, SGD)
    assert orders(d, SGD) is ahead and orders(d, SGD, damping=False) is ahead     # SGD damps nothing: one recurrence
    assert {id(out) for _, out in d.orders_memo.values()} == {id(ahead)}
    assert orders(d, SGD, peak={}) is not ahead                 # sized otherwise: read anew
    moved = replace(d, scales={**d.scales})
    assert orders(moved, SGD) is not ahead and orders(moved, SGD).update == ahead.update


def _keys_joined_from_a_zero_part() -> Graph:
    """Two windowed score parts joined along the keys, the second's keys and values zero at init: at a state where they
    are still zero, the second part's scores vanish though its window is nonzero (no zeta limit)."""
    g = Graph()
    positions, width, head, classes = g.dim("positions"), g.dim("width", width=1), g.dim("head"), g.dim("classes")
    h = g.linear(g.input("x", positions, encoding="dense"), width, "W_in")
    q = g.linear(h, head, "W_q")
    parts = [g.keymask(g.contract(q, g.linear(h, head, f"W_k{i}", zero_init=i == 1), over=head, name=f"s{i}"),
                       f"near{i}", "window", count=2) for i in range(2)]
    probs = g.softmax(g.concat(parts, (), "scores", along="positions"), "probs", mask="none")
    values = g.concat([g.linear(h, head, f"W_v{i}", zero_init=i == 1) for i in range(2)], (head,), "values",
                      along="positions")
    g.loss(g.linear(g.attend(probs, values, "attended"), classes, "W_out"), CROSS_ENTROPY)
    return g


def test_a_forced_start_sized_at_the_recurrences_peak_settles():
    """SGD with the stream forced to its start's change: sized at the init-scale reading (every parameter at its grown
    part, a state at no one time) its stream gradient did not settle, so the derivation was unsettled and the
    recurrence refused that state; sized at the recurrence's peak (`onset.peak_gradients`) it settles, every step
    derived."""
    d = derive_for(readout_into_stack(), SGD, Assumptions(grown_starts=("mid",)))
    assert d.settled and not d.issues
    out = orders(d, SGD)
    assert out.converged and out.lower is not None
    assert all(r.grad_peak is not None for r in d.params.values() if r.mu is not None)


def test_a_recurrence_refusing_a_state_leaves_every_attainment_undetermined():
    """Where onset's recurrence refuses a state (a forward with no limit as a zero-init part vanishes), no order is
    shown attained at a fixed step: every trained parameter states that refusal, with its message, not the
    training-built alignment. No settled zoo derivation whose recurrence raises `InvalidState` is known."""
    d = derive_for(_keys_joined_from_a_zero_part(), ADAM)
    assert d.settled
    with pytest.raises(NoLimit, match="forward vanishes") as refused:
        orders(d, ADAM)
    trained = [name for name, r in d.params.items() if r.mu is not None]
    stated = REFUSED_RECURRENCE.refused_by(refused.value)
    assert str(refused.value) in stated.reasons[-1]
    assert trained and all(stated in d.param_stated[name] for name in trained)
    assert not any(s.name == TRAINED_ALIGNMENT.name for stated in d.param_stated.values() for s in stated)


_CAP = ScaleTooComplex("a reduced scale of 4 monomials (more than 3)")


def test_a_recurrence_state_outgrowing_the_scale_cap_leaves_every_attainment_undetermined(monkeypatch):
    """A recurrence state outgrowing the scale cap is refused as an unsettled one is (`InvalidState`): every trained
    parameter states `REFUSED_RECURRENCE` with the cap's message; the derivation is not refused."""
    def capped(*args, **kwargs):
        raise _CAP
    monkeypatch.setattr(onset, "state", capped)
    d = derive_for(mlp(2), ADAM)
    trained = [name for name, r in d.params.items() if r.mu is not None]
    stated = REFUSED_RECURRENCE.refused_by(_CAP)
    assert str(_CAP) in stated.reasons[-1] and REFUSED_RECURRENCE not in d.stated
    assert trained and all(stated in d.param_stated[name] for name in trained)


@pytest.mark.parametrize("refusal", [InvalidState("invalid training state"), _CAP])
def test_an_unaligned_recurrence_outgrowing_the_scale_cap_has_no_order_to_compare_with(monkeypatch, refusal):
    """The init-coherence recurrence outgrowing the scale cap leaves every order resting on the alignment, as its
    refusing a state does: the trained alignment is every order the aligned recurrence derives, stated with the
    refusal's message."""
    d = derive_for(mlp(2), ADAM)
    real = onset._recurrence

    def recurrence(derivation, optimizer, damping, reading, peak, aligned):
        if not aligned:
            raise refusal
        return real(derivation, optimizer, damping, reading, peak, aligned)
    monkeypatch.setattr(onset, "_recurrence", recurrence)
    out = onset._orders(d, ADAM, True, None, {})
    assert out.trained_alignment and TRAINED_ALIGNMENT.refused_by(refusal) in out.stated
    assert str(refusal) in out.stated[-1].reasons[-1] and TRAINED_ALIGNMENT not in out.stated
    assert out.trained_alignment["update"] == {n for n, v in out.update[-1].items() if v is not None}


_ZETA, _WIDTH = Mono.from_dict({"zero[W_out]": 1}), Mono.of(hidden=1)


@pytest.fixture(scope="module")
def clean_init_forward():
    """A separate memo from every planted forward requirement."""
    return init_forward(derive_for(mlp_zero_readout(), ADAM))


@pytest.mark.parametrize("excess, tensor, refused", [
    (_ZETA, "h1", True),                                    # grows as W_out vanishes: fails, not "no limit"
    (_WIDTH - _ZETA, "h1", False),                          # vanishes with W_out on a tensor nonzero at init
    (_WIDTH - _ZETA, "W_out", True),                        # W_out's output still zero: read at its bound, n^1
    (mono_max([_WIDTH - _ZETA, -_WIDTH]), "h1", False),     # an envelope: its zeta-free part is below 1
    (mono_min([_WIDTH + _ZETA, _WIDTH / 2]), "h1", True)])  # its rising monomial is dropped (an over-read): n^1/2
def test_a_forward_requirement_is_read_at_the_state(monkeypatch, excess, tensor, refused, clean_init_forward):
    """A failed forward requirement (planted) at init, where zero-init W_out is exactly zero: read as W_out vanishes,
    and on a tensor still zero also at the bound its forward is reported at; refused as an invalid state. The planted
    reading runs on its own derivation: `init_forward` is memoised on the one it reads."""
    d = derive_for(mlp_zero_readout(), ADAM)
    real = onset.forward_scales

    calls = []

    def planted(*args):
        calls.append(args)
        return real(*args)[0], [Violation(tensor, "forward", "violated: planted", excess)]
    monkeypatch.setattr(onset, "forward_scales", planted)
    if refused:
        with pytest.raises(InvalidState, match="invalid forward state: violated: planted"):
            init_forward(d)
    else:
        assert init_forward(d) == clean_init_forward
    assert calls


def scalar_gate(broadcast: bool = True, final_norm: bool = True) -> Graph:
    """h + sigmoid(W_gate h) W_f h read through a final norm (unless not ``final_norm``): one gate copied over the
    features (``broadcast``) or one per feature."""
    g = Graph()
    d_in, d, one, out = g.dim("in"), g.dim("d", width=1), g.dim("one"), g.dim("out")
    h = g.linear(g.input("x", d_in), d, "embed")
    gate = g.act(g.linear(h, one if broadcast else d, "W_gate"), "sigmoid", name="gate")
    if broadcast:
        gate = g.expand(g.reshape(gate, (), "scalar"), (d,), "gate_d", new=(0,))
    res = g.add(h, g.mul(gate, g.linear(h, d, "W_f"), "gated"), "res")
    g.loss(g.linear(g.norm(res, "ln_f") if final_norm else res, out, "head"), CROSS_ENTROPY)
    return g


def test_a_copy_sums_common_part_is_stated_on_the_parameters_it_sets():
    """`solve._copy_param_stated`: the scalar gate's weight, whose training-scale gradient is coherent only through the
    common part of the gate's copies, rests on it; no other parameter does, and a per-feature gate has no copy sum."""
    def resting(d):
        return {name for name, items in d.param_stated.items()
                if any(s.name == f"{COPY_COMMON_PREFIX}gate_d" for s in items)}
    assert resting(derive_for(scalar_gate(), SGD)) == {"W_gate"}
    assert resting(derive_for(scalar_gate(broadcast=False), SGD)) == set()


def test_nondegeneracy_needs_a_stated_part_a_test_at_that_step_and_the_engines_order_without_it():
    """`_nondegeneracy` on one TP-smaller row of the scalar gate's gradient at theta_1: open ("nondegeneracy") only at
    the order the engine predicts with the gate's common part zero (n^-1/2, `onset.orders` ``reading``), only where the
    limit tested the gate's sum against zero at theta_1 (a parity zero, an unrelated tensor or another step does not
    count), only where it told no entry of that sum from zero at the engine's order of the sum (a mean told only at a
    lower order, or at another step, does not count), and only where the engine states the part on a parameter."""
    d = derive_for(scalar_gate(), SGD)
    engine = scalar_exp(orders(d, SGD).at("tensor_grad", "scalar", 2))      # the sum's order at theta_1

    def judged(tp, floors, derivation=d, told=None):
        row = Row("grad", "scalar", 1, Fraction(0), tp, 1.0, "TP smaller", kind="real")
        return _nondegeneracy([row], derivation, SGD, True, floors, told or {})[0]
    tested = {("tensor", "scalar@0", 1): 0.26}
    assert judged(Fraction(-1, 2), tested).kind == "nondegeneracy"
    assert judged(Fraction(-1, 2), tested, told={("tensor", "scalar@0", 1): engine}).kind == "real"
    assert judged(Fraction(-1, 2), tested, told={("tensor", "scalar@0", 1): engine - Fraction(1, 2)}).kind == \
        "nondegeneracy"
    assert judged(Fraction(-1, 2), tested, told={("tensor", "scalar@0", 2): engine}).kind == "nondegeneracy"
    part = next(p for p in common_parts(d) if p.stated == f"{COPY_COMMON_PREFIX}gate_d")
    without = orders(d, SGD, True, reading=part.without)        # what the mean-zero reading adds, each cited
    added = "".join(f"; {s.line}" for s in without.stated[1:] if s.name != TRAINED_ALIGNMENT.name)
    assert judged(Fraction(-1, 2), tested).note == (f"open: rests on '{COPY_COMMON_PREFIX}gate_d'; the limit does not "
                                                     f"tell its mean from zero below 0.26 sd at this step{added}")
    assert "cannot resolve any mean" in judged(Fraction(-1, 2), {("tensor", "scalar@0", 1): math.inf}).note
    assert judged(Fraction(-1, 2), {}).kind == "real"
    assert judged(Fraction(-1, 2), {("tensor", "gate@0", 1): 0.26}).kind == "real"
    assert judged(Fraction(-1, 2), {("tensor", "scalar@0", 0): 0.26, ("tensor", "scalar@0", 2): 0.26}).kind == "real"
    assert judged(Fraction(-1), tested).kind == "real"
    assert judged(Fraction(-1, 2), {("tensor", "scalar@0", 0): 0.26, ("tensor", "scalar@0", 2): 0.26}).kind == "real"
    unstated = derive_for(scalar_gate(), SGD, Assumptions(copy_common=()))
    assert judged(Fraction(-1, 2), tested, unstated).kind == "real"


def test_a_broadcast_gains_floor_is_its_tape_sum_and_nothing_else():
    """The q-norm gain's stated broadcast mean is tested where the tape sums the gain's gradient over the heads: a
    tensor-kind node ``q_norm__layer`` (`LimitModel._param_key`; ``.map`` appended through a parameter map). That floor
    makes its update, TP-smaller at the mean-zero reading's order (SGD: linear in the gradient), open; the norm's output
    tensor of the same name, another gain's sum or another step leaves it real. Under Adam the mean-zero gradient is
    above its eps (sized at the smallest reading, `solve.size_eps`): the update keeps its order, so that floor
    explains no smaller update and the row stays real."""
    def read(optimizer):
        d = derive_for(GRAPHS["transformer"][0](), optimizer)
        (part,) = [p for p in common_parts(d) if p.stated == f"{BROADCAST_MEAN_PREFIX}q_norm"]
        steady, zero_mean = (scalar_exp(o.at("update", "q_norm", 2))
                             for o in (orders(d, optimizer), orders(d, optimizer, reading=part.without)))

        def judged(floors, tp):
            row = Row("update", "q_norm", 2, steady, tp, 1.0, "TP smaller", kind="real")
            return _nondegeneracy([row], d, optimizer, True, floors, {})[0]
        return steady, zero_mean, judged
    engine, tp, judged = read(SGD)
    assert tp < engine
    hit = judged({("tensor", "q_norm__0", 1): 0.81}, tp)
    assert hit.kind == "nondegeneracy" and f"rests on '{BROADCAST_MEAN_PREFIX}" in hit.note
    assert judged({("tensor", "q_norm__0.map", 1): 0.81}, tp).kind == "nondegeneracy"     # through a parameter map
    assert judged({("tensor", "q_norm@0", 1): 0.81}, tp).kind == "real"
    assert judged({("tensor", "k_norm__0", 1): 0.81}, tp).kind == "real"
    assert judged({("tensor", "q_norm__0", 2): 0.81}, tp).kind == "real"
    adam, adam_zero_mean, judged = read(ADAM)
    assert adam_zero_mean == adam == engine
    assert judged({("tensor", "q_norm__0", 1): 0.81}, tp).kind == "real"


def test_reading_the_derivations_own_assumptions_reproduces_its_orders():
    """`onset.orders` re-derives the built shares a ``reading`` implies at the derivation's scales: reading the
    derivation's own assumptions gives its own shares, so the same orders."""
    for graph in (parallel_block(), GRAPHS["transformer"][0]()):
        d = derive_for(graph, ADAM)
        ahead, again = orders(d, ADAM), orders(d, ADAM, reading=d.assumptions)
        assert [getattr(again, q) for q in ("grad", "update", "tensor_grad", "delta")] == \
            [getattr(ahead, q) for q in ("grad", "update", "tensor_grad", "delta")]
        assert again.stated == ahead.stated


def _tied_norm(eps: float):
    """Gemma's shape: a tied embedding with a sqrt(d) input factor into a fixed-eps RMSNorm, at the tied readout's init
    n^-1, so the norm reads an n^-1/2 input; ADAM's derivation."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed", scale=Mono.of(width=Fraction(1, 2)))
    y = g.act(g.linear(g.norm(h, "ln", gain=False, eps=eps), d, "W"), "relu", name="y")
    g.loss(g.linear(g.norm(y, "ln_f", gain=False, eps=eps), vocab, "head", shared="embed", scale=None,
                    free_axes=("width",)), CROSS_ENTROPY)
    return derive_for(g, ADAM, init={"embed": Mono.of(width=-1)})


def test_only_rows_recorded_past_an_unheld_crossover_are_crossover_rows():
    """With the norm's eps not held, W's forward and the embedding's gradient (the norm's backward), both recorded on
    ln's eps crossover (`Derivation.crossovers`), read past it: "crossover". The embedding's forward (upstream) and
    its update row (none is recorded) stay real, as every row does where the run held the eps."""
    d = _tied_norm(1e-6)

    def kinds(held):
        rows = [Row(quantity, name, step, Fraction(0), Fraction(-1), 1.0, "TP smaller", kind="real")
                for quantity, name, step in (("forward", "W", 0), ("forward", "embed", 0), ("grad", "embed", 0),
                                             ("update", "embed", 1))]
        return [r.kind for r in _past_crossovers(rows, d, held)]
    assert kinds(set()) == ["crossover", "real", "crossover", "real"]
    assert kinds({"ln"}) == ["real"] * 4


def test_the_lp_reads_the_own_fraction_so_the_embedding_init_is_the_largest_stable_one():
    """At stability alone the derived embedding init is the largest one whose evaluation keeps the head O(1): one
    eighth above it the head's coherent own-row term outgrows O(1) (the LP holds the final norm's divisor at the term it
    attains, `_LPContext._proved`)."""
    g, a = diluted_tied_head(), Assumptions(desiderata=())
    d = derive_for(g, ADAM, a)
    s = d.scales["embed"]
    above = {**d.scales, "embed": replace(s, sigma=s.sigma + Mono.of(width=Fraction(1, 8)))}
    issues = evaluate(g, above, d.assumptions, d.evaluated_factors).issues
    assert any(i.startswith("violated: head is O(1) at init") for i in issues), issues


def test_a_norm_divisor_inside_an_own_row_term_is_held_at_the_term_it_attains():
    """With the block scaled down the final norm's input can sit below O(1): the LP must read that divisor at the term
    it attains (`_LPContext._proved` does not prove a term row through its own variable), so the derived
    parameterization's evaluation violates nothing."""
    d = derive_for(diluted_tied_head(Mono.of(width=Fraction(-1, 4))), ADAM, Assumptions(desiderata=()))
    assert "head" in d.own_fractions
    assert not [i for i in d.issues if i.startswith("violated:")], d.issues
