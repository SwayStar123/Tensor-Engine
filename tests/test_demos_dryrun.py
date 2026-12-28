"""`tiny`, the demos' run config at CPU sizes, and the demo predictions' plateau reading (experiments/demos)."""
import math

import pytest

from experiments.demos import plan, predictions
from experiments.release import sweep
from experiments.release.config import RunConfig

pytestmark = pytest.mark.usefixtures("one_thread")


def tiny(variant, arm="engine", depth=None):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one layer pattern of blocks unless ``depth``,
    sequence 32."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 8 * 32
    c.update(width=32, depth=depth or len(c["mixers"]), vocab=64, seq=32, head_dim=8, batch_seqs=4,
             micro_seqs=4, tokens=tokens, reference={"width": 32, "batch_seqs": 4, "tokens": tokens}, mup_base_width=32,
             compile=False, trace_axes={**c["trace_axes"], "width": [32, 64]})
    return RunConfig(**c)


def test_a_sign_stepped_arm_has_no_none_and_its_plateau_is_read_at_the_runs_shape():
    """`predictions.plateau` enumerates the stepped sign reads from the graph, not from the trace's crossovers: traced at
    one use per step (no crossover recorded, P_eff = 1) both reads (fans 32, 64) are listed and past the slope onset
    5 (pi / 2 - 1); run at 200 times the trace's tokens (T = 200, onset 5 (100 pi - 1) = 1566) both are off it. A
    "none" is "undetermined", with no slope interval, for any sign-stepped arm, on its plateau too (P_eff does not fix
    the optimum's drift); it stands for an arm with no sign read (SGD), and a "falls" is kept. Uses that are not per
    traced token are refused."""
    from tensor_engine import ADAM, SGD, derive_for
    from tensor_engine.claims import SIGN_UPDATE_COHERENCE
    from tests.test_finite_width import head
    none = {"direction": "none", "interval": ["0", "0"], "update": {}, "init": {}, "factors": {}}
    undetermined = {**none, "direction": "undetermined", "interval": None}
    d = derive_for(head(base_uses=1), ADAM)
    assert not [c for cs in d.crossovers.values() for c in cs if c.claim == SIGN_UPDATE_COHERENCE.name]
    at_trace, at_run = (predictions.plateau(d, ADAM, "width", scale, 1) for scale in (1, 200))
    assert at_trace == {"off": [], "of": 2, "fans": [32, 64], "onsets": [pytest.approx(5 * (math.pi / 2 - 1))] * 2}
    assert at_run["off"] == ["W1", "head"] and at_run["onsets"][0] == pytest.approx(5 * (100 * math.pi - 1))
    assert predictions._undetermined(none, at_trace) == predictions._undetermined(none, at_run) == undetermined
    unsigned = predictions.plateau(derive_for(head(base_uses=1), SGD), SGD, "width", 200, 1)
    assert unsigned == {"off": [], "of": 0, "fans": None, "onsets": None}
    assert predictions._undetermined(none, unsigned) == none
    falls = {**none, "direction": "falls", "interval": ["-1", "0"]}
    assert predictions._undetermined(falls, at_run) == falls
    with pytest.raises(ValueError, match="not per token"):
        predictions.plateau(derive_for(head(base_uses=2), ADAM), ADAM, "width", 1, 4)
