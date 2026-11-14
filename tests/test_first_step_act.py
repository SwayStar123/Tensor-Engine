"""`Act.first_step` against the executed path (`validate.measure_first_step`, float64, hashed seeds): a sigmoid gate
sigmoid(W_a x + c) multiplying values, read out. The gate's moments and backward factor are read over its input's law
N(mean, var), the mean the offset derives (`Stat.along`); where none is derived, or where the gate reads a parameter
product's own entries, the rule states what it misses, and the measurement shows the miss."""
import functools
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for
from tensor_engine.graph import DENSE
from tensor_engine.primitives import act
from tensor_engine.step_constants import Stat, StepContext
from tensor_engine.along import Along
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

GATE_BASE = {"d": 128, "heads": 8, "dv": 8, "hv": 64, "classes": 16, "kern": 4}
ATTENTION_BASE = {"d": 64, "heads": 4, "head_dim": 16, "hv": 64, "classes": 16}
BATCH, SEQ = 4, 16
SEED_BLOCK = 21                     # `hashed_seeds` block of this file
# the model error of a gain: the readout's logit-following share of the output gradient, which gradient independence
# drops (measured 4% low under Adam, 7% under SGD on the readout; the gate's map within 5%); unit scaling raises the
# logits and with them that share (the gate's map 11% low under Adam, 22% under SGD at an offset of 4)
GAIN_BUDGET, UNIT_BUDGET = 0.10, 0.25
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}


def source(g, name):
    return g.norm(g.input(f"x_{name}", g.dims["d"], encoding=DENSE), f"n_{name}", gain=False)


def gate(offset=4.0, before=None):
    """v times sigmoid(``before``(W_a x) + offset) per head, each map of its own pre-normed input."""
    g = Graph()
    heads, dv = g.dim("heads", width=1), g.dim("dv")
    g.dim("d", width=1)
    z = g.offset(g.linear(source(g, "a"), (heads,), "W_a"), "o", value=offset)
    a = g.act(z if before is None else before(g, z), "sigmoid", "decay")
    y = g.mul(g.expand(a, (heads, dv), "ea", new=(1,)), g.linear(source(g, "v"), (heads, dv), "W_v"), "gated")
    g.loss(g.linear(g.reshape(y, (g.dim("hv", width=1),), "merge"), g.dim("classes"), "W_out"))
    return g


def attention():
    """softmax(q k^T / d) v of independent pre-normed sources, read out."""
    g = Graph()
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    g.dim("d", width=1)
    q, k, v = (g.linear(source(g, c), (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("classes"), "W_out"))
    return g


GRAPHS = {"gate": (gate, GATE_BASE), "gain gate": (lambda: gate(0.0, gained), GATE_BASE),
          "dropout gate": (lambda: gate(4.0, dropped), GATE_BASE), "attention": (attention, ATTENTION_BASE)}


def gained(g, z):
    return g.gain(z, "ga", (g.dims["heads"],))


def dropped(g, z):
    return g.dropout(z, 0.25, "drop")


@functools.cache
def measured(name, optimizer, unit=False, seeds=48):
    build, base = GRAPHS[name]
    g = build()
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], base, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation,
                               unit=unit)
            for s in hashed_seeds(seeds, SEED_BLOCK)]


def check(name, optimizer, budget=GAIN_BUDGET, unit=False, seeds=48, gaps=()):
    build, base = GRAPHS[name]
    sc = predict(build(), OPTIMIZERS[optimizer], base, {}, BATCH, SEQ, unit=unit)
    assert_gains_within(sc, measured(name, optimizer, unit, seeds), lambda key: True, lambda key: budget, gaps)
    return sc


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_shifted_gate_matches_the_executed_first_step(optimizer):
    assert check("gate", optimizer).rules_stated == ()


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_gain_gate_catches_the_gate_read_at_a_zero_mean_input(optimizer, monkeypatch):
    """Mutant: the gate's input read as zero-mean of its RMS (the rule before it read the mean): W_a's gain 3.3x
    (Adam) and 10x (SGD) the measurement, the others' 0.4-0.6x."""
    monkeypatch.setattr(act, "_input_mean", lambda x, sc: 0.0)
    with pytest.raises(AssertionError, match="off"):
        check("gate", optimizer)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_an_underived_mean_is_stated_where_its_zero_reading_misses(optimizer):
    """Dropout derives no mean (`Stat.along`), so the gate reads its shifted input as zero-mean and says so; the
    measurement shows the miss (the readout's and the values' gains 0.5x the executed ones)."""
    build, base = GRAPHS["dropout gate"]
    assert act.ACT_INPUT_CENTRED in predict(build(), OPTIMIZERS[optimizer], base, {}, BATCH, SEQ).rules_stated
    with pytest.raises(AssertionError, match="off"):
        check("dropout gate", optimizer)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_gate_on_a_gain_states_and_misses_the_gains_signal_law(optimizer):
    """A per-head gain read by the gate: its gradient's fn'(x) and x are read independent, which is stated; the gain's
    measured gain is 0.67 (SGD) / 0.83 (Adam) of the prediction (192 seeds), the others within the budget."""
    sc = check("gain gate", optimizer, seeds=192, gaps={("ga", 0)})
    assert act.ENTRYWISE_PARAMETER_SIGNAL in sc.rules_stated


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("name", ["gate", "attention"])
def test_unit_scaling_first_step_matches_the_executed_one(name, optimizer):
    """Under unit scaling each act and attend output is divided by its predicted RMS (`GraphModel.op_scale`); a rule's
    own output RMS (`StepRule.rms`: the act's at a shifted input, attend's at its positions) is scaled with it."""
    sc = check(name, optimizer, UNIT_BUDGET, unit=True)
    assert (act.UNIT_CONSTANT_AT_ZERO_MEAN in sc.rules_stated) == (name == "gate")


@pytest.mark.parametrize("name", ["gate", "attention"])
def test_unit_scaling_control_a_rule_rms_left_unscaled(name, monkeypatch):
    """Mutant: a rule's own output RMS not scaled by the op constant (the composition before): the readout's gain
    misses (0.6x)."""
    from dataclasses import replace

    from tensor_engine import step_constants
    scaled = step_constants.scaled_rule
    monkeypatch.setattr(step_constants, "scaled_rule", lambda rule, factor: replace(scaled(rule, factor), rms=rule.rms))
    with pytest.raises(AssertionError, match="off"):
        check(name, "sgd", UNIT_BUDGET, unit=True)


def _gate_on(build):
    """A sigmoid of ``build``(g, W x) with its first step's statements."""
    g = Graph()
    d, heads = g.dim("d", width=1), g.dim("heads", width=1)
    g.dim("kern")
    op = g.act(build(g, g.linear(source(g, "a"), (heads,), "W")), "sigmoid", "y").producer
    sc = StepContext(SimpleNamespace(unit=False), batch=1, seq_len=1)
    act.Act().first_step(op, [Stat(1.0, along=Along(0.0))], None, sc)
    return act.ENTRYWISE_PARAMETER_SIGNAL in sc.stated


READS = {"gain": (lambda g, z: g.gain(z, "ga", (g.dims["heads"],)), True),
         "scalar gain": (lambda g, z: g.gain(z, "ga", ()), True),
         "norm gain": (lambda g, z: g.norm(z, "na", gain=True, over=(g.dims["heads"],)), True),
         "gain, bias": (lambda g, z: g.bias(g.gain(z, "ga", (g.dims["heads"],)), "b"), True),
         "gain, offset": (lambda g, z: g.offset(g.gain(z, "ga", (g.dims["heads"],)), "o", value=1.0), True),
         "depthwise conv": (lambda g, z: g.shortconv(z, g.dims["kern"], "c"), True),
         "linear": (lambda g, z: z, False),
         "linear, bias": (lambda g, z: g.bias(z, "b"), False),
         "gain behind a stop_gradient": (lambda g, z: g.stop_gradient(g.gain(z, "ga", (g.dims["heads"],)), "sg"), False)}


@pytest.mark.parametrize("case", READS)
def test_the_entrywise_parameter_signal_is_stated_where_the_gate_reads_a_parameter_product(case):
    """Stated through entry-keeping ops to a trained product of fixed fan-in (a gain, a norm's gain, a depthwise
    convolution); not for a map over the growing width, nor through a stop_gradient."""
    build, stated = READS[case]
    assert _gate_on(build) == stated
