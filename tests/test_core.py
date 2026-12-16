"""The verified core (`tensor_engine/core.py`): the axioms its soundness proofs rest on, its protocol, its answers
against `exponents` on scales of every form, and the call log's replay."""
from __future__ import annotations

import re
import subprocess
import sys
import warnings
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from tensor_engine import (ADAM, MUON, CoreUnavailableWarning, constants, copies, core, derive_for, gauss_quad, index_maps,
                           lint, measurable, mehler_tail, ray_domain, rule_memo, separable, solve, vanish)
from tensor_engine.assumptions import CONTRACT_FORWARD_PRODUCT_LAW, Assumptions, ExactRank, Structure
from tensor_engine.calculus import SHAMPOO, SOAP, Chain, Elementwise, Identity, Orthogonal, check_betas, read_rank
from tensor_engine.claims import BALANCED_RANK_ONE_SIGN
from tensor_engine.defn import reads as defn_reads
from tensor_engine.defn import scalar as defn_scalar
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono, mono_max, mono_min
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo.models import transformer
from tensor_engine.param_geometry import ParamGeometry, param_geometry
from tensor_engine.primitives import of
from tensor_engine.sde import Exposure, TrainingScale, Undetermined, schedule
from tensor_engine.update_norms import Balanced
from tests import copy_deviation_audit as audit
from tests.derivation_grid import GRAPHS
from tests.lean_runner import FORMAL, lake, lean_file, requires_lean

STANDARD = {"propext", "Classical.choice", "Quot.sound"}


@requires_lean
def test_soundness_rests_on_the_standard_axioms_only():
    printed = {}
    for name in ("Axioms", "CertAxioms"):
        module = FORMAL / "TensorEngine" / "Proofs" / "Core" / f"{name}.lean"
        done = lake("env", "lean", str(module.relative_to(FORMAL)))
        assert done.returncode == 0, done.stdout + done.stderr
        own = dict(re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", done.stdout))
        own |= dict.fromkeys(re.findall(r"'([^']+)' does not depend on any axioms", done.stdout), "")
        expected = re.findall(r"^#print axioms (\S+)$", module.read_text(encoding="utf-8"), re.M)
        assert sorted(n.rsplit(".", 1)[-1] for n in own) == sorted(n.rsplit(".", 1)[-1] for n in expected), name
        printed |= own
    assert all(set(axioms.split(", ")) - {""} <= STANDARD for axioms in printed.values()), printed
    proving = {theorem for theorems in core.proved().values() for theorem in theorems}      # `test_plants.proved`
    assert proving and proving <= printed.keys(), sorted(proving - printed.keys())


def _scales():
    n, L, odd = Mono.of(width=1), Mono.of(depth=1), Mono.of(**{":free x%": Fraction(1, 3), "ä": -2})
    monos = [Mono(), n, L, odd, n * Fraction(1, 2) - L, L * 2 - n]
    return monos + [mono_max([n, L]), mono_min([n, L]), mono_max([mono_min([n, L * 2]), n * Fraction(1, 2)]),
                    mono_max([odd, n - L]), mono_min([mono_max([n, L]), n * 2 - L])]


@pytest.mark.parametrize("x, y", list(product(_scales(), repeat=2)), ids=lambda s: str(s))
def test_answers_agree_with_exponents(x, y):
    """`le` as `exponents` decides it; a witness ray exactly where it fails, on which x exceeds y; max and sum equal to
    `exponents`' by meaning."""
    assert core.le(x, y) == x.le(y)
    ray = core.witness(x, y)
    assert (ray is None) == x.le(y)
    if ray is not None:
        assert all(rate >= 0 for rate in ray.values()) and x.at(ray) > y.at(ray)
    assert core.scale_max(x, y) == x.max(y) or core.scale_max(x, y).le(x.max(y)) and x.max(y).le(core.scale_max(x, y))
    total = core.scale_add(x, y)
    assert total.le(x + y) and (x + y).le(total)


def test_product_comparisons_at_large_exact_endpoints():
    n = 4 * 10 ** 6
    delta = Fraction(1, 10 ** 55)
    for k in (-1, 0, 1):
        assert core.sign_of_product([(Fraction(1, 1 << n), Fraction(1)),
                                     (Fraction(np.int64(2)), n + k * delta)]) == k
    assert core.sign_of_product([(Fraction(3 ** 2001), Fraction(1, 2001)), (Fraction(3), Fraction(-1))]) == 0
    assert core.sign_of_product([(Fraction(3 ** 2003), Fraction(2001, 2003)),
                                 (Fraction(3 ** 2001), Fraction(-1))]) == 0


def test_axis_names_round_trip():
    odd = Mono.of(**{"a b%c\tä": 1})
    assert core.witness(odd, Mono()) == {"a b%c\tä": 1}
    with pytest.raises(core.CoreError):
        core.le(Mono.from_dict({"": 1}), Mono())


def test_malformed_requests_are_refused():
    for text in ("sign-log 200000", "unit-shift 200000", "unit-shift 0 200000", "unit-shift 0 1 200000"):
        assert core.request(text) == "error count exceeds 256"
    assert core.request("le 1 0 1 0").startswith("error ")
    for query in ("point 0 0", "cone 1 0 0", "signs 0"):
        assert core.request(f"exclusion {query}").startswith("error ")
    assert core.request("le 1 1 2 w 1 1 w 1 1 1 1 0").startswith("error ")      # a repeated axis
    assert core.request("le 1 1 1 w 1 0 1 1 0").startswith("error ")            # a zero denominator
    with pytest.raises(core.CoreError, match="^nope:"):
        core._reply("nope", ((Mono(),),), ((Mono(),),))
    for op, descriptor in product(("structure", "rank"), ("spectral", "rotated 1 1 0 0 0", "balanced 2 3",
                                                          "balanced 1 -1", "spectral width", "sign")):
        assert core.request(f"{op} {descriptor}").startswith("error "), (op, descriptor)


HEAP_PROBE = """
import ctypes, threading
from tensor_engine import core
for _ in range(8):
    thread = threading.Thread(target=core.request, args=("proved",))
    thread.start()
    thread.join()
kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetProcessHeap.restype = ctypes.c_void_p
kernel32.HeapValidate.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
print("intact" if kernel32.HeapValidate(kernel32.GetProcessHeap(), 0, None) else "corrupted")
"""


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows failure: only there does a runtime with "
                                                    "local-exec TLS link into a shared library")
def test_the_cores_thread_state_leaves_the_process_heap_intact():
    """Threads that call the core and exit, in a fresh process: the runtime's thread-locals stay in the core's own TLS
    block (`tools/build_core.py`)."""
    done = subprocess.run([sys.executable, "-c", HEAP_PROBE], cwd=FORMAL.parent, capture_output=True, text=True)
    assert (done.returncode, done.stdout.strip()) == (0, "intact"), done.stderr


def test_every_transforms_rank_is_its_cap_when_flat():
    """The Python-to-core boundary: on mlp2_relu, each descriptor a transform emits (Adam, Muon, SOAP, Shampoo, a
    balanced chain, each at its default rank, rank one, a width^1/2 cap and an exact width rank, where its constructor
    takes it) gets back ``rank_for`` = the transform's cap when flat, else none; rotated, balanced and non-flat capped
    steps occur."""
    graph = GRAPHS["mlp2_relu"]()
    geometry = param_geometry(graph)
    seen = set()
    for base, rank in product((ADAM, MUON, SOAP, SHAMPOO, Chain(Balanced(), "balanced")),
                              (None, "one", Mono.of(width="1/2"), ExactRank(Mono.of(width=1)))):
        try:
            optimizer = base if rank is None else base.with_settings(rank=rank)
        except ValueError:
            continue
        for name, p in graph.params.items():
            transform = optimizer.transform_for(p, geometry[name])
            flat = optimizer.structure_for(p, geometry[name]) == Structure.FLAT
            assert optimizer.rank_for(p, geometry[name]) == (transform.cap if flat else None), transform.descriptor
            seen.add((transform.descriptor.split()[0], flat, transform.cap is not None))
    assert {("rotated", True, True), ("balanced", False, False), ("spectral", False, True)} <= seen, seen


def test_the_cores_sign_iterations_are_the_claims():
    """`Core/Structure.lean`'s `signIterations` is `BALANCED_RANK_ONE_SIGN`'s, whose fact statement (generated
    Lean, `k + _SIGN_PAIRS` pairs) is written from that number."""
    source = (FORMAL / "TensorEngine/Core/Structure.lean").read_text(encoding="utf-8")
    assert int(re.search(r"def signIterations : Nat := (\d+)", source).group(1)) == \
        BALANCED_RANK_ONE_SIGN.value("sign_iterations")


def test_count_expressions_outside_the_class_reach_the_core():
    """A spatial pool's extent holds a bool (``ceil_mode``) and a slice its bounds by position: each is an expression
    the core reads (no lower bound proven outside the class), and slices differing only in which bound they set
    differ."""
    seq = ("input", "x", 1)
    pool = ("pool", seq, 2, 2, 0, 1, False)
    assert index_maps.at_least(pool, 1) is False
    assert index_maps.at_least(("mul", True, seq), 1) is True       # a bool constant in the class
    e = index_maps._Encoder()
    starts, stops = e.expr(("slice", seq, seq, None, None)), e.expr(("slice", seq, None, seq, None))
    assert starts != stops and "False" not in e.expr(pool)


def test_replay_reruns_a_log_and_flags_a_tampered_reply(tmp_path, monkeypatch):
    log = tmp_path / "core.log"
    core.clear_cache()                  # every call below reaches the library, so the log holds it
    monkeypatch.setenv("TE_CORE_LOG", str(log))
    scales = _scales()
    for x, y in product(scales[:4], scales[6:8]):
        core.le(x, y)
        core.witness(y, x)
        core.scale_max(x, y)
    core.unit_shift(Mono.of(batch=1), scales[1])
    # Compare (a^3 + k)^(2/3) with a^2, including a hex operand past the decimal digit limit.
    a = (1 << 5633) + 1
    for k in (0, -1):
        left, right = (a ** 3 + k) ** 2, a ** 6
        assert core.sign_of_product([(Fraction(a ** 3 + k), Fraction(2, 3)),
                                     (Fraction(a ** 2), Fraction(-1))]) == (left > right) - (left < right)
    b, d, u, v = (Fraction(1, 2 ** k - 1) for k in (4095, 4094, 4093, 4091))
    original = Mono.of(batch=b, tokens=d, experts=u)
    shifted = core.unit_shift(original, Mono.of(experts=-v))
    assert shifted.get("experts").denominator.bit_length() > 16000
    assert core.unit_shift(shifted, Mono.of(experts=v)) == original
    core.lag_ends(0.2, -1.0, 0.8, (1.0, 1.0), 1, 0, 2 ** -40)
    monkeypatch.delenv("TE_CORE_LOG")
    assert core.replay(log) == 0
    lines = log.read_text(encoding="utf-8").splitlines()
    request, reply = lines[0].split("\t")
    tampered = reply.replace("true", "false") if "true" in reply else reply.replace("false", "true")
    log.write_text("\n".join([f"{request}\t{tampered}", *lines[1:]]) + "\n", encoding="utf-8")
    assert core.replay(log) == 1


def test_every_core_function_falls_back_conservatively(monkeypatch):
    """Without the core an order is `UNKNOWN`, which no caller can read as proven or refuted (it has no truth value),
    a max or sum is exact, a box's lower corner its init order, read operations make no new certainty claims, a zero
    set is undecided, a parity unknown, no use is token-separable, an update structure is the largest-gain
    `ALIGNED`, which reads no rank, a Mehler enclosure is Cauchy-Schwarz's [-M_0, M_0] and no op is affine."""
    assert set(core.FALLBACKS) == {
        "le", "witness", "scale_max", "scale_add", "transfer", "join", "_seed", "at_least", "mask_lag", "_combined",
        "ties", "zero_set", "parities", "separable", "structure", "update_rank", "time_class", "time_round",
        "half_line_moments", "lineage", "lineage_energy", "lineage_opposed", "exclusion", "lag_ends", "clock_reading",
        "filter_report", "step_bound", "reads", "box_corner", "overlaps", "product_laws", "passes", "mehler_enclose",
        "normalizers", "scalar", "covers_members", "affine",
    }
    pairs = list(product(_scales()[4:], repeat=2))
    built = [(core.scale_max(x, y), core.scale_add(x, y)) for x, y in pairs]
    separated, derived = transformer(), transformer()      # attention's key views need the core to build
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(ValueError, match=core.UNAVAILABLE.name):
        transformer()
    batch = Mono.of(batch=1)
    assert Exposure().seen(batch) is batch
    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        Exposure(Mono.of(experts=-1)).seen(batch)
    source = core.lineage_source(0, 0, Mono(), False)
    assert core.lineage(False, Mono(), source) == {"share": None, "mean": None}
    assert core.lineage(True, Mono(), source) == {"write": None}
    assert core.lineage_energy(source, [0])
    assert core.lineage_opposed(core.lineage_source(0, 0, Mono(), False), core.lineage_source(0, 0, Mono(), False))
    assert core.clock_reading(Mono()) == ("unavailable", core.UNAVAILABLE.name)
    assert core.filter_report((Mono(), Mono()), None, None) == core.UNAVAILABLE.name
    assert core.step_bound((0.9, 0.99), None, None) == core.StepBound("unavailable")
    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        check_betas(Elementwise(), (0.9, 0.99), "W")
    refused = schedule(Identity(), TrainingScale.noise_dominated(duration_exponent=None))
    assert refused.assumes == (core.UNAVAILABLE,)
    assert all(getattr(refused, field) == Undetermined(core.UNAVAILABLE.statement)
               for field in ("lr", "steps", "gain", "update", "eps", "weight_decay", "weight_decay_decoupled",
                             "weight_decay_gradient_coupled", "one_minus_beta1", "one_minus_beta2", "step_diffusion",
                             "unit"))
    for x, y in pairs:
        assert core.le(x, y) is core.UNKNOWN and core.witness(x, y) is core.UNKNOWN
        assert core.box_corner(True, x, y) is x
        with pytest.raises(TypeError):
            bool(core.le(x, y))
    for (x, y), answers in zip(pairs, built):
        fell = core.scale_max(x, y), core.scale_add(x, y)
        assert fell[0].le(x.max(y)) and x.max(y).le(fell[0]) and fell[1].le(x + y) and (x + y).le(fell[1])
        assert all(a.le(b) and b.le(a) for a, b in zip(answers, fell))

    im = index_maps
    inputs = [im.Input(im.Map(), 1, im._Bound(1), ())]
    for at in (1, im.EVENTUALLY):
        assert im.transfer(inputs, 1, (), im.ALL, at) == ([im.TOP], ())
        assert im._seed(im._Bound(1), at) == (im.TOP, ())
    assert im.join(im.ALL, im.TOP) == im.TOP
    assert im.join(im.NONE, im.ALL) == im.ALL
    assert im.join(im.ALL, im.NONE) == im.ALL
    assert not im.at_least(1, 1)
    assert im.mask_lag(4, 2, 1, 2, 2, 1, 1) == (None, False)
    assert im._combined(im.TOP, im.ALL) == im.TOP
    assert copies.ties(audit.tied_copies(), "n") is False
    assert vanish.zero_set(("x",), 0) == vanish.UNDECIDED
    assert gauss_quad.parities(("x",), (0, 0)) == (gauss_quad.UNKNOWN,) * 2
    assert separable.separable(separated, "W_up1") is False
    assert core.half_line_moments("pow relu 2") is None
    x = Mono.of(width=1, depth=-1)
    limit = ray_domain.RayLimit("p", x, "grows")
    assert ray_domain.intersection((x,), x.axes) is core.UNKNOWN
    verdict = ray_domain.violations((limit,), {"width": 1, "depth": 2})  # no cancellation
    assert verdict.excluded is core.UNKNOWN and verdict.limits == (limit,)
    assert core.UNAVAILABLE.name in verdict.explain()
    assert ray_domain.intersection((mono_min((x, -x)),), x.axes) is None
    assert core.lag_ends(1, 1, 0.5, (1, 1), 1, 0, 0.5) is None
    assert core.overlaps("op 0") == {}
    assert core.product_laws("op 0") == frozenset()
    unit, slope = [(Fraction(1), Fraction(1))], [(Fraction(1), Fraction(2))]
    assert mehler_tail.mehler_enclose(unit, slope, Fraction(1, 2)) == (-2, 2)
    scores_graph = Graph()
    d, hd = scores_graph.dim("d", width=1), scores_graph.dim("hd", width=1)
    x = scores_graph.input("x", d, encoding=DENSE)
    q, k = scores_graph.linear(x, hd, "Wq"), scores_graph.linear(x, hd, "Wk")
    scores = scores_graph.contract(q, k, over=hd, name="scores", scale=None)
    scores_graph.loss(scores)
    assert CONTRACT_FORWARD_PRODUCT_LAW in measurable.stated(scores.producer, measurable.analyse(scores_graph))
    with pytest.raises(DerivationError, match=f"{core.UNAVAILABLE.name}: the score-value overlap"):
        derive_for(derived, ADAM)
    assert {core.structure(d) for d in ("elementwise", "spectral _", "balanced 1 1")} == {Structure.ALIGNED}
    assert {core.update_rank(d) for d in ("spectral 1:1", "spectral exact", "balanced 1 2")} == {None}
    g = Graph()
    op = g.act(g.input("x", g.dim("d"), encoding=DENSE), "relu", "y").producer
    assert defn_reads.normalizers(op, of(op).defn(op), []) == {}
    add = g.add(op.output, op.inputs[0], "z").producer
    assert defn_scalar.affine(add, of(add).defn(add)) == (False, False)
    term_reads = defn_reads.reads(op, of(op).defn(op))
    assert term_reads.index_map == im.unknown(op) and term_reads.key_consumed == ()
    assert term_reads.local_along(op, op.inputs[0].dims[0], 0) is None
    params, readings = _time_params(), {("a", 0): Mono.of(width=1)}
    assert core.time_class(params, 1, [readings, readings]) is core.UNKNOWN
    assert core.time_round(params, 1, readings, (), core.TimeState()) is core.UNKNOWN


@pytest.mark.parametrize("fan", [-1, 0], ids=["cancels", "excluded"])
def test_one_diagonal_cannot_waive_the_joint_ray_midpoint_check(monkeypatch, fan):
    from tensor_engine import DerivationError, trace
    from tests.frontend_cases_heads import Scores, example
    from tests.joint_router import joint_router

    graph = trace(Scores, example, None, {"x": "BTF"}, axes={"width": (32, 64), "heads": (2, 4)}).graph
    joint_router(fan, graph=graph, axis="heads")
    # For fan=0 even a *decided* hit at 1:1 leaves the signed build (width ×4, heads ×½).
    limits = solve._growth_limits(graph)
    assert ray_domain.violations(limits, {"width": 1, "heads": 1}).excluded is (fan == 0)
    assert ray_domain.violations(limits, {"width": 4, "heads": 0.5}, build=True).excluded is False
    with pytest.raises(DerivationError, match="joint-ray midpoint not derived"):
        derive_for(graph, ADAM)
    monkeypatch.setattr(core, "_LIB", None)
    # stated empty overlaps skip the no-core score-value overlap refusal, so the midpoint check is reached
    with pytest.warns(CoreUnavailableWarning), pytest.raises(DerivationError, match="joint-ray midpoint not derived"):
        derive_for(graph, ADAM, Assumptions(across_overlaps=(), mean_collisions=()))


def test_only_covering_every_joint_direction_waives_the_midpoint_check():
    from tensor_engine import DerivationError, parameterize, trace
    from tensor_engine.parameterization import require_branch
    from tests.frontend_cases_heads import Scores, example
    from tests.joint_router import joint_router

    graph = trace(Scores, example, None, {"x": "BTF"}, axes={"width": (32, 64), "heads": (2, 4)}).graph
    joint_router(graph=graph, axis="heads")
    # Three auxiliary outputs complete the four open quadrants. Even outputs outside the loss restrict the graph.
    for i, (w, h) in enumerate(((1, -1), (-1, 1), (-1, -1))):
        source = graph.dim(f"source{i}", width=w)
        members = graph.dim(f"members{i}", heads=h)
        x = graph.input(f"x{i}", source, encoding="dense")
        graph.feature_softmax(graph.linear(x, members, f"W{i}"), members, f"p{i}")
    d = derive_for(graph, ADAM)
    assert solve.EXCHANGE_MIDPOINT in {item.name for item in d.stated}
    rule = parameterize(d, ADAM)["q.weight"]
    require_branch(rule, {"width": 4}, ("lr",))
    require_branch(rule, {"heads": 2}, ("lr",))
    for w, h in product((4, 0.5), repeat=2):
        with pytest.raises(DerivationError, match="outside the rule domain"):
            require_branch(rule, {"width": w, "heads": h}, ("lr",))


def test_a_joint_domain_can_consist_of_just_a_wall():
    from tensor_engine.exponents import Envelope

    w, h = Mono.of(width=1), Mono.of(heads=1)
    # Leave only width = heads² in the positive quadrant. Replacing ≤ by < would lose this direction.
    groups = ((w, -h), (-w, h), (-w, -h), (w, h, w - h * 2), (w, h, h * 2 - w))
    limits = (ray_domain.RayLimit("scores", Envelope(groups), "outside the stated domain"),)
    assert ray_domain.joint_remaining(limits, "width", "heads", ()) is True


def test_without_the_core_only_a_nonconstant_lift_loses_its_crossing(monkeypatch):
    width = Mono.of(width=1)
    geometry = ParamGeometry(width, width, uses=Mono(), base_fan_in=64, base_fan_out=64, base_uses=4)
    monkeypatch.setattr(core, "_LIB", None)
    (past,) = read_rank(geometry, Orthogonal()).crossovers_at("W")
    assert past.regime == "past step one" and past.crossover is None and past.constant is None
    assert core.UNAVAILABLE in past.under
    one = read_rank(geometry, Orthogonal(momentum=0))
    assert not one.crossovers_at("W") and core.UNAVAILABLE not in one.stated


def _time_params():
    """A stepping parameter moved at step 1 before its onset 2 and a zero-init one, both damped by an eps."""
    sized, eps = mono_max([Mono.of(width=1), Mono.of(depth=2)]), Mono.of(width=Fraction(1, 2))
    step = lambda mu: core.TimeStep(Fraction(0), Fraction(1), False, mu, sized, eps)
    return {"a": core.TimeParam(step(Mono.of(depth=-1)), 2, True, 1),
            "b ä%": core.TimeParam(step(Mono.of(width=Fraction(-1, 2))), 2, False, None)}


def test_a_time_round_is_the_hand_computed_recurrence_step():
    """Lean's `round` on two parameters against the staircase by hand: the stepping one moves at step 1, both step `mu`
    from their onset 2, the history is the max of the readings, a reading above its history is an upper one only where
    marked or the history was, and the orders read back in `exponents`' normal form."""
    params, low, high = _time_params(), Mono.of(width=1), mono_max([Mono.of(width=1), Mono.of(width=2)])
    mu = {"a": Mono.of(depth=-1), "b ä%": Mono.of(width=Fraction(-1, 2))}
    keys = [(n, c) for n in params for c in (0, 1)]
    read = lambda g: {q: g for q in keys}
    first = core.time_round(params, 1, {}, (), core.TimeState())
    assert first.grown == first.update == first.attained == {("a", 0): mu["a"], ("a", 1): mu["a"]}
    assert not first.history and not first.history_upper and not first.bounded
    second = core.time_round(params, 2, read(low), (), first)
    assert second.grown == second.update == {q: mu[q[0]] for q in keys}
    assert second.history == read(low) and second.attained == second.grown and not second.bounded
    third = core.time_round(params, 3, read(low), (), second)
    assert third.bounded == frozenset() and third.history_upper == frozenset()
    fourth = core.time_round(params, 4, read(high), ["a"], third)
    assert fourth.grown == second.grown and fourth.update == second.update
    assert all(g.le(high) and high.le(g) for g in fourth.history.values()) and fourth.history.keys() == set(keys)
    assert fourth.history_upper == fourth.bounded == {("a", 0), ("a", 1)}
    assert fourth.attained == third.attained
    assert core.time_class(params, 2, [{}, read(low), read(high)]) is True
    assert core.time_class(params, 2, [{}, read(Mono.of(width=Fraction(1, 4))), read(high)]) is False
    assert core.time_class(params, 2, [{}, read(low), {}]) is False         # a read copy with no reading


def _assert_compact(state):
    """No more monomials on the wire than after the Python decoder's reduction."""
    tokens = iter(state.text.split())
    for orders in (state.grown, state.history, state.update, state.attained):
        assert int(next(tokens)) == len(orders)
        for _ in orders:
            key = core._unname(next(tokens)), int(next(tokens))
            raw = core.read_groups(tokens)
            assert sum(map(len, raw)) == sum(map(len, core.representation(orders[key])))


@pytest.mark.parametrize("eps", [Mono.of(w=1), None])
def test_time_round_compacts_adjacent_gradient_pieces(eps):
    """The intervals [(k-1)d, kd] cover [0, kd]: the echoed maximum needs just two monomials, even with damping."""
    step = core.TimeStep(Fraction(0), Fraction(1), False, Mono(), Mono(), eps)
    params = {"p": core.TimeParam(step, 1, False, None)}
    state = core.TimeState()
    for k in range(1, 13):
        falling = Mono.of(d=k, w=-1)
        reading = mono_min([Mono(), Mono.of(w=1, d=1 - k), falling])
        state = core.time_round(params, k, {("p", 0): reading}, (), state)
        _assert_compact(state)
        history = mono_min([Mono(), falling])
        assert state.history == {("p", 0): history}
        assert state.update == {("p", 0): Mono() if eps is None else history - eps}


def test_time_round_damps_a_max_of_minima():
    step = core.TimeStep(Fraction(0), Fraction(1), False, Mono(), Mono(), Mono())
    params = {"p": core.TimeParam(step, 1, False, None)}
    state = core.TimeState()
    readings = [mono_min([Mono.of(a=i, b=-i*i, c=-j, d=j*j) for j in (1, 2)]) for i in (1, 2)]
    for k, g in enumerate(readings, 1):
        state = core.time_round(params, k, {("p", 0): g}, (), state)
        _assert_compact(state)
    history = mono_max(readings)
    assert state.history == {("p", 0): history}
    assert state.update == {("p", 0): mono_min([Mono(), history])}


def test_time_round_echoes_large_fractions_and_refuses_unreadable_results():
    q = Fraction(-(1 << 18000) - 7, (1 << 15001) + 3)
    mu = Mono.of(d=q)
    params = {"p": core.TimeParam(core.TimeStep(Fraction(0), None, False, mu, Mono(), None), 1, False, None)}
    reading = {("p", 0): mu}
    state = core.time_round(params, 1, reading, (), core.TimeState())
    assert state.update == reading
    assert core.time_round(params, 2, reading, (), state).text == state.text

    # Both inputs fit, but their sum has one more axis than the parser accepts.
    full = Mono.from_dict({str(i): -1 for i in range(256)})
    step = core.TimeStep(Fraction(1), None, False, full, Mono(), None)
    with pytest.raises(core.CoreError, match="count exceeds 256"):
        core.time_round({"p": core.TimeParam(step, 1, False, None)}, 1, {("p", 0): Mono.of(extra=-1)}, (),
                        core.TimeState())


def test_time_orders_round_trip_through_the_core_and_an_overstep_is_refused():
    """Orders with names the protocol escapes come back from a round that reads nothing unchanged; an update above
    `mu` (a step growing with its gradient, read above its sizing) is the core's refusal, naming the update."""
    names = {("a b%", 0): Mono.of(width=1), ("ä", 1): Mono.of(depth=Fraction(1, 3))}
    assert core._read_orders(iter(core._orders(names).split())) == names
    params = {n: core.TimeParam(core.TimeStep(Fraction(0), None, False, Mono(), Mono(), None), None, False, None)
              for n in ("a b%", "ä")}
    encoded = core._orders(names)
    state = core.time_round(params, 1, {}, (), core.TimeState(f"{encoded} {encoded} 0 0 0 0 0"))
    assert state.grown == state.history == names and not state.update
    # Echo even a redundant group verbatim, but ignore that difference for the convergence test.
    raw = core.encode(((Mono(),), (Mono.of(width=1),)))
    redundant = state.text.replace(core._scale(Mono.of(width=1)), raw)
    assert redundant != state.text
    echoed = core.time_round(params, 2, {}, (), core.TimeState(redundant))
    assert echoed == state and echoed.text == redundant
    rising = {"w": core.TimeParam(core.TimeStep(Fraction(1), None, False, Mono(), Mono(), None), 1, False, None)}
    with pytest.raises(core.TimeOverstep) as refused:
        core.time_round(rising, 1, {("w", 0): Mono.of(width=1), ("w", 1): Mono.of(width=1)}, (), core.TimeState())
    assert refused.value.updates == {("w", 0): Mono.of(width=1), ("w", 1): Mono.of(width=1)}


@requires_lean
def test_moment_request_matches_lean_encoding(tmp_path, monkeypatch):
    """The request from the activation family through `exact_second_moment` matches `MomentApi.encode`."""
    log = tmp_path / "core.log"
    monkeypatch.setenv("TE_CORE_LOG", str(log))
    core.half_line_moments.__wrapped__.cache_clear()
    assert constants.exact_second_moment("leaky_relu@0.375") == Fraction(73, 128)
    probe = tmp_path / "Encode.lean"
    probe.write_text('import TensorEngine.Core.MomentApi\n'
                     '#eval IO.println (" ".intercalate (TensorEngine.Core.MomentApi.encode (.pow (.leaky (3/8)) 2)))\n',
                     encoding="utf-8")
    result = lean_file(probe)
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text(encoding="utf-8").split("\t")[0] == result.stdout.strip()


@pytest.mark.parametrize("term, executed", [
    ("pow relu 2", lambda z: torch.relu(z) ** 2),
    ("abs", torch.abs),
    ("pow leaky 1 5 2", lambda z: torch.nn.functional.leaky_relu(z, 0.2) ** 2),
    ("mul var sign", lambda z: z * torch.sign(z)),
    ("add relu neg var", lambda z: torch.relu(z) - z),
    ("pow reluD 2", lambda z: (z > 0).to(z.dtype)),
])
def test_half_line_moments_match_the_executed_function(term, executed):
    """A differential spot check of `Moment.sound` against torch: the decided moments, summed at tau, equal the
    quadrature of the executed function against the density (each half-line separately: both are smooth)."""
    tau = 1.3

    def f(z):
        return executed(torch.tensor(z, dtype=torch.float64)).item()

    def density(z):
        return np.exp(-z * z / (2 * tau * tau)) / (tau * np.sqrt(2 * np.pi))
    reference = sum(quad(lambda z: f(z) * density(z), lo, hi, epsabs=1e-14, epsrel=1e-13)[0]
                    for lo, hi in ((-np.inf, 0.0), (0.0, np.inf)))
    holds_at_zero, moments = core.half_line_moments(term)
    assert holds_at_zero == (not term.startswith("pow reluD"))
    kappa = lambda k: 1.0 if k % 2 == 0 else 1 / np.sqrt(2 * np.pi)       # noqa: E731
    decided = sum(float(m) * tau ** k * kappa(k) for k, m in enumerate(moments))
    assert decided == pytest.approx(reference, rel=1e-10)


def _certain_positions(read, n):
    if read.must is None:
        return set(range(n)) - read.missing
    return {k % n for k in read.must if -n <= k < n}


def _assert_read_overstates(fallback, verified, start):
    assert fallback.may is None or verified.may is not None and verified.may <= fallback.may
    assert not fallback.some or verified.some
    for n in (start, start + 1, start + 4):
        assert _certain_positions(fallback, n) <= _certain_positions(verified, n)
    got, expected = dict(fallback.features), dict(verified.features)
    whole = ((0, 1),)
    for dim in got.keys() | expected.keys():
        assert all(any(a <= lo <= hi <= b for a, b in got.get(dim, whole))
                   for lo, hi in expected.get(dim, whole))


@pytest.mark.parametrize("name", GRAPHS)
def test_without_the_core_reads_only_over_state(name, monkeypatch):
    """The fallback widens possible reads and never adds certain ones, including across branch cuts."""
    graph = GRAPHS[name]()
    for cut in dict.fromkeys((frozenset(), solve._branched(graph))):
        with rule_memo.scope(fresh=True):
            verified = index_maps.reads(graph, cut)
            start = index_maps.certified_from(graph, cut)
        index_maps.ask.cache_clear()
        with monkeypatch.context() as patch, rule_memo.scope(fresh=True):
            patch.setattr(core, "_LIB", None)
            fallback = index_maps.reads(graph, cut)
            assert index_maps.certified_from(graph, cut) == 1
            assert not index_maps.uncertified_builds(graph, cut)
        tensors, edges = verified
        assert tensors.keys() == set(graph.tensors.values())
        assert edges.keys() == {(id(op), i) for op in graph.ops for i in range(len(op.inputs))}
        for got, expected in zip(fallback, verified, strict=True):
            assert got.keys() == expected.keys()
            for key, read in expected.items():
                _assert_read_overstates(got[key], read, start)


def test_a_derivation_without_the_core_refuses_the_recurrence_and_states_fewer_assumptions(monkeypatch):
    """The MLP keeps its init, step and gradient scales but loses epsilon sizing: its onset recurrence, which only
    the core steps, is refused (what it states of the regimes it reads goes with it), and some reads are unproven; it
    states the rest of what an aligned-update derivation does (the structure fallback reads every update aligned)."""
    graph = GRAPHS["mlp2_relu"]()
    with warnings.catch_warnings(), rule_memo.scope(fresh=True):
        warnings.simplefilter("error", CoreUnavailableWarning)      # the built core warns of nothing
        verified = derive_for(graph, ADAM)
    with monkeypatch.context() as m, rule_memo.scope(fresh=True):
        m.setattr(core, "structure", lambda _: Structure.ALIGNED)
        aligned = derive_for(graph, ADAM)
    core.clear_cache()
    index_maps.ask.cache_clear()
    monkeypatch.setattr(core, "_LIB", None)
    with warnings.catch_warnings(record=True) as caught, rule_memo.scope(fresh=True):
        fallback = derive_for(graph, ADAM)
        for _ in range(2):      # a repeated call site warns again
            derive_for(graph, ADAM)
    assert [type(w.message) for w in caught] == [CoreUnavailableWarning] * 3      # one per call
    with warnings.catch_warnings(record=True) as linted, rule_memo.scope(fresh=True):
        lint(graph, ADAM)       # a public function deriving inside the engine warns at its own caller
    linted = [w for w in linted if w.category is CoreUnavailableWarning]
    assert len(linted) == 1 and {w.filename for w in caught + linted} == {__file__}
    assert fallback.stated.count(core.UNAVAILABLE) == 1
    names = lambda d: {s.name for s in d.stated}
    assert names(aligned) - names(fallback) == {"random backward independence"}      # a regime the recurrence reads
    assert {"eps-damped onset", "attainment unknown: recurrence refused"} <= names(fallback) - names(aligned)
    assert fallback.factors == verified.factors
    assert fallback.params.keys() == verified.params.keys()
    lost = {"W_in", "b_in", "W_h1", "b_h1", "W_out"}
    for name, p in verified.params.items():
        f = fallback.params[name]
        assert (f.sigma, f.mu, f.grad) == (p.sigma, p.mu, p.grad), name
        assert f.proven_grad is None and f.eps_gradient is None and p.eps_gradient is not None, name
        assert (f.unproven, p.unproven) == (name in lost, False), name


def test_without_the_core_a_term_that_is_no_norm_has_no_floor_question(monkeypatch):
    """Without the core `Norm` keeps its eps floor and an op whose term is no radial one (an act) answers no norm
    (None), so a stream map through an act is refused as with the core, instead of reading the act as a normaliser
    (and its missing ``over``)."""
    def build():
        g = Graph()
        start = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d_model", width=1), "W_e"),
                         "stream", depth=Mono.of(depth=1))
        return g, start, g.act(start, "relu"), g.norm(start, "ln")

    def floors(activated, normed):
        return of(normed.producer).floored(normed.producer), of(activated.producer).floored(activated.producer)

    g, start, activated, normed = build()
    with_core = floors(activated, normed)
    with pytest.raises(ValueError, match="is not the stream"):
        g.stream_map(start, activated, "map")
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True):
        g, start, activated, normed = build()
        assert floors(activated, normed) == with_core == (True, None)
        with pytest.raises(ValueError, match="is not the stream"):
            g.stream_map(start, activated, "map")


def test_without_the_core_a_non_norm_kind_with_a_radial_term_keeps_its_floor(monkeypatch):
    """The base `Primitive.floored` keeps a floor where the core decides nothing, for a normalising term of a kind
    outside `norm`: True (only a proven False reads as scale-free; None says no norm)."""
    from tensor_engine.primitives import PRIMITIVES
    g = Graph()
    start = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d_model", width=1), "W_e"),
                     "stream", depth=Mono.of(depth=1))
    normed, activated = g.norm(start, "ln"), g.act(start, "relu")
    radial = of(normed.producer).defn(normed.producer)
    core.clear_cache()
    index_maps.ask.cache_clear()
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True), monkeypatch.context() as patch:
        patch.setattr(PRIMITIVES["act"], "defn", lambda op: radial)
        assert of(activated.producer).floored(activated.producer) is True


def test_without_the_core_a_flat_update_reads_aligned_and_says_so(monkeypatch):
    """Without the core Muon's flat matrices read aligned, the largest gain (`rules.update_gains`): an lr moves, only
    down and only on a flat matrix whose smaller fan grows (the gains' ratio); init and gradient scales stay; the
    derivation states the aligned reading."""
    graph = GRAPHS["mlp2_relu"]()
    with rule_memo.scope(fresh=True):
        verified = derive_for(graph, MUON)
    core.clear_cache()
    index_maps.ask.cache_clear()
    monkeypatch.setattr(core, "_LIB", None)
    with warnings.catch_warnings(), rule_memo.scope(fresh=True):
        warnings.simplefilter("ignore", CoreUnavailableWarning)
        fallback = derive_for(graph, MUON)
    assert core.UNAVAILABLE in fallback.stated and "every update structure as aligned" in core.UNAVAILABLE.statement
    flat = {name for name, how in verified.assumptions.structures if how == Structure.FLAT}
    moved = {name for name, p in verified.params.items() if p.mu != fallback.params[name].mu}
    assert moved and moved <= flat
    for name, p in verified.params.items():
        f = fallback.params[name]
        assert (f.sigma, f.grad) == (p.sigma, p.grad), name
    for name in moved:
        assert fallback.params[name].mu.get("width") < verified.params[name].mu.get("width"), name


def _c2(prog, a, b) -> str:
    """The core's C2 reply on a program (instructions as `Core/SupportApi.lean` spells them)."""
    return core.request(" ".join(["support", str(len(prog)), *prog, str(a), str(b)]))


def _flip_average(prog, a, b, n=5, seed=0):
    """The average over every generator flip of ⟨value a, value b⟩, the program run in ℝ^n (entrywise ring ops, a fixed
    matmul for `b`, tanh for `o`, cos for `e`, exp for `f`), as `Proofs/Core/Support.lean`'s `values` reads it."""
    rng = np.random.default_rng(seed)
    gens = {int(p.split()[1]) for p in prog if p.startswith("g ")}
    inits, consts = ([rng.standard_normal(n) for _ in prog] for _ in range(2))
    mats = [rng.standard_normal((n, n)) for _ in prog]
    total = 0.0
    for signs in product((1, -1), repeat=len(gens)):
        flip = dict(zip(sorted(gens), signs))
        vs = []
        for k, ins in enumerate(prog):
            op, *t = ins.split()
            arg = list(map(int, t))
            value = {"g": lambda: flip[arg[0]] * inits[k], "k": lambda: consts[k],
                     "q": lambda: np.full(n, arg[0] / arg[1]),
                     "l": lambda: sum(arg[i] / arg[i + 1] * vs[arg[i + 2]] for i in range(1, len(arg), 3)),
                     "m": lambda: vs[arg[0]] * vs[arg[1]], "b": lambda: mats[k] @ vs[arg[0]] * vs[arg[1]],
                     "o": lambda: np.tanh(sum(vs[i] for i in arg[2:])),
                     "e": lambda: np.cos(sum(vs[i] for i in arg[2:])),
                     "f": lambda: np.exp(sum(vs[i] for i in arg[1:])), "w": lambda: vs[arg[0]]}[op]()
            vs.append(value)
        total += vs[a] @ vs[b]
    return total / 2 ** len(gens)


# CX0 (P450 T2 §4(d)): h, h' two generators, x = (1 + h)(1 + h') - 1 against a constant: C2 certifies it only through
# constant folding (each side alone carries the trivial character)
CX0 = ["g 0", "g 1", "q 1 1", "l 2 1 1 2 1 1 0", "l 2 1 1 2 1 1 1", "m 3 4", "l 2 1 1 5 -1 1 2", "k"]
# P450 R2-E §1.1's D2 at an even phi: <W h, W phi(h) - (W h) phi'(h)>, h = U xi; phi(h) carries 0 and phi'(h) e_U, so
# W h carries e_W + e_U and the other side e_W
D2_EVEN = ["g 0", "g 1", "k", "b 1 2", "e 2 1 3", "o 2 1 3", "b 0 3", "b 0 4", "m 6 5", "l 2 1 1 7 -1 1 8"]
# T2 §4(d): C2 misses a = x + y, b = x y^2 - x^2 y (a zero inside one character); it must certify nothing
INSIDE_ONE_CHARACTER = ["g 0", "g 1", "l 2 1 1 0 1 1 1", "m 0 1", "m 3 1", "m 3 0", "l 2 1 1 4 -1 1 5"]
# a wrapped bilinear value against a generator, and a map of a generator against it (a span holds 0)
WRAPPED = ["g 0", "g 1", "b 0 1", "w 2", "k"]
MAPPED = ["g 0", "f 1 0"]


@pytest.mark.parametrize("prog, a, b", [(CX0, 6, 7), (D2_EVEN, 6, 9), (WRAPPED, 3, 0)],
                         ids=["cx0", "d2_even", "wrapped"])
def test_c2_certifies_a_flip_odd_sum(prog, a, b):
    """Clean: certified, and the sum's average over the flips is zero when run (`check_average`)."""
    assert _c2(prog, a, b) == "ok true"
    assert _flip_average(prog, a, b) == pytest.approx(0, abs=1e-9)


def test_c2_refuses_a_zero_inside_one_character():
    """C2 is incomplete (T2 §4(d)): this sum averages to zero over the flips, yet nothing is certified."""
    assert _flip_average(INSIDE_ONE_CHARACTER, 2, 6) == pytest.approx(0, abs=1e-9)
    assert _c2(INSIDE_ONE_CHARACTER, 2, 6) == "ok false"


def test_c2_refuses_a_mapped_generator_against_itself():
    """The one spot check of the map instruction `f`: a span holding 0, whose flip average is not zero."""
    assert _c2(MAPPED, 0, 1) == "ok false"
    assert abs(_flip_average(MAPPED, 0, 1)) > 1e-3


@pytest.mark.parametrize("request_, reply", [
    # C2 (`Core/Support.lean`): an odd map's flip must negate every input; malformed requests and supports past the
    # cap are refused
    ("support 3 g 0 g 1 o 1 1 1 2 1", "error flip 1 keeps input character 2"),
    ("support 1 q 1 0 0 0", "error a zero denominator"),
    ("support 1 k 0 0 7", "error trailing input"),
    ("support 1 x 0 0", "error expected an instruction, got 'x'"),
    ("support 1 k 0 1", "error the sum reads 1, past the program's 1 values"),
    ("support 31 " + " ".join(f"g {p}" for p in range(30)) + " f 30 " + " ".join(map(str, range(30))) + " 0 30",
     "error a span past 4096: undetermined"),
    # `Core/TiesApi.lean`, `Core/SeparableApi.lean`: malformed requests are refused
    ("ties 0 0 0 1 0 0 2 0 0", "error expected a flag 0 or 1, got '2'"),
    ("ties 0 0 0 0 7", "error trailing input"),
    ("ties 1 1 1", "error unexpected end of input"),
    # `separable`'s fixed point (completeness, which `run_agrees` does not pin): 4 reads 2 at its own token, listed
    # before 2's writer
    ("separable 0 3 4 1 2 1 1 1 0 1 2 1 1 1", "ok true"),
    ("separable 0 1 1 1 0 2", "error expected a flag 0 or 1, got '2'"),
    ("separable 0 0 7", "error trailing input"),
    ("separable 0 1 1 1", "error unexpected end of input"),
], ids=["c2_kept_input", "c2_zero_denominator", "c2_trailing", "c2_malformed", "c2_past_the_program",
        "c2_past_the_cap", "tie_bad_flag", "tie_trailing", "tie_truncated", "separable_feedback_own",
        "separable_bad_flag", "separable_trailing", "separable_truncated"])
def test_the_core_replies_where_no_theorem_pins_the_reply(request_, reply):
    """The core's refusals of malformed C2, `tie` and `separable` requests, and `separable`'s fixed point."""
    assert core.request(request_) == reply


def test_lineage_tie_requires_a_nonunit_joint_ray():
    skew, depth = Mono.of(width=2, heads=-1), Mono.of(depth=-1)
    noise = core.lineage_source(2, 0, mono_max((skew, -skew)), True)
    stream = core.lineage_source(1, 0, Mono(), False)
    unit = core.lineage_source(0, 0, Mono(), False)
    assert core.lineage(True, Mono(), core.lineage_add(stream, noise)) == {"write": "heads=2, width=1"}
    shifted = core.lineage_mul(Fraction(1), depth, core.lineage_add(unit, noise))
    assert core.lineage(False, Mono.of(width=1), shifted) == {"mean": "heads=2, width=1"}


@pytest.mark.parametrize("order", [Mono(), Mono.of(width=2)])
def test_lineage_collects_even_opaque_summands_before_comparing_orders(order):
    stream = core.lineage_source(1, 0, Mono(), False)
    noise = core.lineage_source(2, 0, order, False)
    cancel = core.lineage_add(noise, core.lineage_mul(Fraction(-1), Mono(), noise))
    assert core.lineage(True, Mono(), core.lineage_add(cancel, stream)) == {"write": None}


def test_a_refutation_reason_without_the_core_says_nothing_was_checked(monkeypatch):
    from types import SimpleNamespace
    from tensor_engine import affine_lineage
    x = SimpleNamespace(name="x")
    assert affine_lineage.reason(x, "found") == "found"
    monkeypatch.setattr(core, "_LIB", None)
    assert affine_lineage.reason(x, "found") == f"x: init lineage unchecked ({core.UNAVAILABLE.name})"


@pytest.mark.parametrize("request_", [
    "0 0 1 in 0 1 77 0 1 0 0",
    "1 p 0 0 _ 0 2 in 0 1 0 co 1 0 add 2 0 1 1 1 0 0",
    "1 p 0 0 _ 0 3 in 0 1 0 co 1 0 add 2 0 2 stop 1 0 0 1 1 0 0",
    "1 p 0 0 _ 0 3 in 0 1 0 in 0 1 0 co 1 0 add 2 0 1 2 1 0 0",
], ids=["missing_label", "self_edge", "forward_edge", "duplicate_input"])
def test_malformed_term_reads_never_return_a_map(request_):
    assert core.request("reads.term " + request_) == "error malformed term DAG"
