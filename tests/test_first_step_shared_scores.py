"""First step through attention whose keys share a random bias beside a zero key (`softmax.classified`: the shared score
part is its own Gaussian against constant mass) against the executed step."""
from tensor_engine import ADAM
from tests.step_constants_cases import ATTENTION_BASE, _attention_graph, assert_gains_within, measure, predict

BASE = {**ATTENTION_BASE, "width": 16, "head": 16}      # head 8 leaves the scores visibly non-Gaussian (W_k 3x off)
SEEDS = 8


def test_zero_slot_attention_with_a_shared_key_bias_matches_the_executed_gains():
    """W_out and W_v read the weights' moments (`RowLaw`) at the row's two Gaussians; the key-side parameters' standard
    errors at this many seeds exceed any band the test could assert, so they are not compared."""
    graph = _attention_graph(mask="none", zero_slot=True, key_bias=True)
    assert_gains_within(predict(graph, ADAM, BASE, {}, 3, 3), measure(graph, ADAM, BASE, {}, 3, 3, SEEDS),
                        lambda key: key[0] in ("W_out", "W_v"), lambda key: 0.25)
