"""Next-token streams (`DataLaw.stream`): the targets are the inputs shifted, and the first step reads that dependence."""
import math

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.validate import draw_targets

from .tp_kappa_helpers import PROBE, REPLICAS, Z, _model, readout

BASE = {"vocab": 8, "d_model": 16}
PERIODIC = DataLaw(stream=(0, 1, 2) * 20, vocab=8)      # each token determines the next
WALK = DataLaw(stream=tuple(torch.randint(0, 8, (40,), generator=torch.Generator().manual_seed(1)).tolist()), vocab=8)


def _lookup_net() -> Graph:
    """Token ids -> embedding -> tanh -> W -> tanh -> a spherical readout onto the vocabulary (b_perp 0)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", vocab), d, "embed"), "tanh", name="h")
    g.loss(readout(g, g.act(g.linear(h, d, "W"), "tanh", name="h1"), vocab, "unembed"))
    return g


def _a(data: DataLaw, group: str) -> FirstStep:
    (found,) = first_steps(_model(_lookup_net(), ADAM, BASE), ADAM, **{**PROBE, "data": data}, replicas=REPLICAS,
                           groups={group}).values()
    assert isinstance(found, FirstStep), found
    return found


def _independent(data: DataLaw) -> DataLaw:
    """The stream's own unigram laws with the targets drawn independently of the inputs."""
    return DataLaw(tokens=data.tokens, targets=data.targets)


def test_a_stream_batch_is_windows_whose_targets_are_the_inputs_shifted():
    stream = torch.tensor(WALK.stream)
    windows = torch.stack([stream[(s + torch.arange(PROBE["seq_len"] + 1)) % len(stream)] for s in range(len(stream))])
    tokens, targets, _ = kappa.probe(_lookup_net(), BASE, 64, PROBE["seq_len"], WALK, torch.Generator().manual_seed(0))
    assert torch.equal(targets[:, :-1], tokens[:, 1:])
    rows = torch.cat((tokens, targets[:, -1:]), 1)
    assert all(bool((windows == row).all(1).any()) for row in rows)        # each row a window of the circular stream
    assert len(kappa._controls(_lookup_net(), BASE, WALK, [(tokens, targets, {})] * 2)) == 2   # no dispersion
    with pytest.raises(ValueError, match="not the probe's"):
        kappa.probe(_lookup_net(), {**BASE, "vocab": 16}, 2, 2, WALK, torch.Generator())
    with pytest.raises(UnsupportedMeasurementError, match="stream"):
        draw_targets(WALK, 2, 2, 8)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_the_limit_kappa_bounds_the_executed_one_on_a_stream_at_width_16(optimizer):
    """The executed first step on the stream's windows (held-out loss on the drawn next tokens) at width ratio 16 lies
    within the limit's error bound plus Z of its own standard errors."""
    for group in ("W", "unembed"):
        (found,) = first_steps(_model(_lookup_net(), optimizer, BASE), optimizer, **{**PROBE, "data": WALK},
                               replicas=REPLICAS, groups={group}).values()
        assert isinstance(found, FirstStep), found
        run = executed(_model(_lookup_net(), optimizer, BASE, 16.0), optimizer, group, **{**PROBE, "data": WALK},
                       seeds=range(64))
        assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (group, run, found)


def test_a_stream_whose_tokens_determine_the_next_moves_the_held_out_gain_and_an_iid_one_does_not():
    """Witness: on the periodic stream the held-out a (its targets the actual next tokens) is beyond Z joint standard
    errors of the a under the same unigram laws drawn independently; on a stream drawn i.i.d. from a law the two agree
    within them."""
    drawn = torch.multinomial(torch.tensor([0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05]), 20000, True,
                              generator=torch.Generator().manual_seed(2))
    iid = DataLaw(stream=tuple(drawn.tolist()), vocab=8)
    for data, apart in ((PERIODIC, True), (iid, False)):
        stream, law = _a(data, "unembed"), _a(_independent(data), "unembed")
        assert (abs(stream.a - law.a) > Z * math.hypot(stream.a_se, law.a_se)) is apart, (stream, law)
