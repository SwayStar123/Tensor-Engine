"""Constructs the frontend once crashed on (`tests/frontend_cases.py`) trace to the rules of an equivalent form it already
traced, or are refused with their reason."""
import pickle

import pytest

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import canonical_graph, node_block, stack_stream, stream_inputs, stream_positions
from tensor_engine.exponents import ONE, mono_min
from tensor_engine.parts import below_maximum, sliced, slices_of
from tensor_engine.validate import _ModuleRecorder
from tests.cached import cache
from tests.frontend_cases import (AXES, T5, T5_LAYOUTS, Carried, Mamba, NeoX, carried_example, mamba_example,
                                  neox_example, t5_example)

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def block_of(n):
    """The (stack, block) of a node of `Carried`."""
    return node_block(n, {"blocks": frozenset()})


def derivation_inputs(graph):
    """Everything a derivation reads of a graph, its tensors named by order of first use (parameters by their names);
    a contraction's ``base_factor`` of 1 is its default."""
    order = {}

    def of(t):
        return t.name if t.name in graph.params else order.setdefault(t.name, len(order))

    ops = [(op.kind, [of(t) for t in op.inputs], of(op.output), [d.name for d in op.output.dims],
            op.param and op.param.name,
            sorted((k, repr(v)) for k, v in op.attrs.items() if (k, v) != ("base_factor", 1.0))) for op in graph.ops]
    fields = ("counts", "positions", "uses", "batch", "step_batch", "blind_axes", "dims", "stated", "least_built",
              "base_uses", "base_depths", "init_laws", "init_constants")
    return (ops, repr(list(graph.params.values())), [of(t) for t in graph.loss_inputs],
            [(of(t), repr(o)) for t, o in graph.objectives.items()], [of(t) for t in graph.return_inputs],
            [of(t) for t in graph.unit_tensors], graph.depth_tied, [pickle.dumps(getattr(graph, f)) for f in fields])


def derived(build, example, layouts):
    return derive_for(trace(build, example, None, layouts, axes=AXES).graph, ADAM)


def rendered(d, rename=lambda name: name):
    """Every parameter's rendered coefficients and the derived factors (residual multipliers among them)."""
    rules = {rename(name): {c: getattr(rule, c) for c in COEFFICIENTS} for name, rule in parameterize(d, ADAM).items()}
    return rules, d.factors


@cache
def mamba(conv="unfold", drive="expanded"):
    return derived(lambda width, depth: Mamba(width, depth, conv, drive), mamba_example, {"tokens": "BT"})


@cache
def neox(qkv):
    return derived(lambda width, depth: NeoX(width, depth, qkv), neox_example, {"idx": "BT"})


def test_a_stack_level_score_bias_is_not_taken_for_the_residual_stream():
    """The bias the stack adds to every block's scores is outside the block but not what the blocks carry: the graph,
    and so its rules, is that of the same bias passed as SDPA's mask."""
    manual, sdpa = (trace(lambda width, depth: T5(width, depth, causal=False, manual=manual), t5_example, None,
                          T5_LAYOUTS, axes=AXES).graph for manual in (True, False))
    assert derivation_inputs(manual) == derivation_inputs(sdpa)


def test_a_stack_level_table_read_by_every_block_is_one_tensor_along_depth():
    """A parameter no block owns but every block reads (T5's relative bias) is shared across depth; the embedding and the
    final norm, outside the blocks' ops, are not. Its L uses' gradients reach the writes through each layer's own output
    projection: mean zero at init (a CLT sum), with a common part the trained weights after them build (coherent at
    the training scale; `provenance.depth_copy_sums`)."""
    from tensor_engine.provenance import depth_copy_sums
    traced = trace(lambda width, depth: T5(width, depth, causal=False), t5_example, None, T5_LAYOUTS, axes=AXES)
    assert traced.graph.depth_tied == {"encoder.relative_attention_bias.weight", "decoder.relative_attention_bias.weight"}
    assert {traced.graph.tensors[c.site].producer.param.name: (c.identical, c.common, c.bound)
            for c, _ in depth_copy_sums(traced.graph)} == dict.fromkeys(traced.graph.depth_tied, (False, True, None))


def test_a_causal_mask_filled_into_the_scores_is_sdpas_mask():
    """``scores.masked_fill(~tril, -inf).softmax(-1)`` is SDPA's softmax under the same fixed mask."""
    manual = derived(lambda width, depth: T5(width, depth, manual=True), t5_example, T5_LAYOUTS)
    sdpa = derived(lambda width, depth: T5(width, depth), t5_example, T5_LAYOUTS)
    assert rendered(manual) == rendered(sdpa)


@pytest.mark.parametrize("memory_first", [False, True])
def test_the_stream_is_the_value_a_deeper_build_carries_from_block_to_block(memory_first):
    """Both ``x`` and ``memory`` enter an add from outside the block, in either order; the next block reads the previous
    one's output where the first reads ``x``, so the stream starts on ``x``'s embedding. With no deeper build, the
    choice is refused."""
    traced = trace(lambda width, depth: Carried(width, depth, memory_first), carried_example, None, {"idx": "BT"},
                   axes=AXES)
    (stream,) = [op for op in traced.graph.ops if op.output.name == stack_stream("blocks")]
    assert [t.name for t in stream.inputs] == ["embed.weight"]
    with pytest.raises(FrontendError, match=r"updates add \['embed', 'memory'\]; no deeper build shows"):
        trace(lambda width: Carried(width, 1, memory_first), carried_example, AXES["width"], {"idx": "BT"},
              stacks={"blocks": "depth"})


def test_where_blocks_of_another_structure_carry_the_stream_does_not_apply():
    def nodes(model):
        return canonical_graph(model, carried_example(model))[0].graph.nodes

    carried = stream_positions(nodes(Carried(32, 2, memory_first=True)), block_of)
    with pytest.raises(FrontendError, match="block '0' differs in structure from the deeper build's blocks"):
        stream_inputs(nodes(Carried(32, 1)), block_of, carried)


def test_measuring_a_users_stack_reads_its_stream_where_a_deeper_build_carries_it():
    """The recorder of the user's module places its stream where the trace's deeper build carries it: at the base
    depth, whose one block cannot show it, as at a deeper one, whose blocks also show it themselves."""
    traced = trace(Carried, carried_example, None, {"idx": "BT"}, axes=AXES)
    for depth in (1, 2):
        model = Carried(32, depth)
        recorder = _ModuleRecorder(canonical_graph(model, carried_example(model))[0], traced)
        nodes = {node.name: node for node in recorder.module.graph.nodes}
        found = recorder.stream_inputs
        assert found[("blocks", "0")] == "embed"
        assert all([block_of(user) for user in nodes[found[key]].users] == [key] for key in found)


def test_a_product_of_two_broadcasting_operands_is_the_product_of_their_expansions():
    assert rendered(mamba(drive="broadcast")) == rendered(mamba())


def test_a_depthwise_conv1d_on_transposed_tokens_is_the_unfolded_convolution():
    names = {"conv1d.weight": "conv_weight", "conv1d.bias": "conv_bias"}

    def rename(name):
        return next((name.replace(k, v) for k, v in names.items() if name.endswith(k)), name)

    assert rendered(mamba(conv="conv1d"), rename) == rendered(mamba())


def test_a_crop_to_a_literal_stop_of_a_covering_convolution_keeps_a_position():
    """The conv1d form's ``[..., :SEQ]`` is F.pad by (0, SEQ - extent): the literal slice it keeps (the stop's extent
    terms cancel), at least one position where the convolution's padding covers its window, none certified otherwise."""
    from tensor_engine import Graph
    from tensor_engine.counts import positive_count_scale
    from tensor_engine.frontend import padded_extent
    g = Graph()
    length = g.dim("length", base_size=6, seq=1)
    covering, short = ("conv", length, 4, 1, 3, 1), ("conv", length, 4, 1, 1, 1)
    crop = padded_extent(covering, 0, ("add", 6, ("mul", covering, -1)))
    assert crop == ("slice", covering, 0, 6, None)
    assert padded_extent(covering, 0, ("add", 6, ("mul", short, -1)))[0] == "add"
    assert positive_count_scale(g.counts, crop) == (ONE,)
    assert positive_count_scale(g.counts, covering) is not None
    assert positive_count_scale(g.counts, short) is None
    assert positive_count_scale(g.counts, ("slice", covering, 0, 0, None)) is None


def test_neox_interleaved_fused_qkv_is_the_blocked_one_and_its_slices_cover_its_rows():
    """The per-head interleaved layout derives the blocked layout's rules; in both the fused weight and bias are split
    into three row slices tiling their rows, none below its maximum."""
    interleaved, blocked = neox("interleaved"), neox("blocked")
    assert rendered(interleaved) == rendered(blocked)
    for d in (interleaved, blocked):
        found = sliced(d.graph)
        assert [(s.param, s.reason) for s in found] == [("layers.0.attention.query_key_value.weight", None)]
        assert not below_maximum(d, found)
        ops = {op.output.name: op for op in d.graph.ops}
        readers = {}
        for part in slices_of(d.graph).parts.values():
            readers.setdefault(part.param, []).append(part.reader)
        assert set(readers) == {"layers.0.attention.query_key_value.weight", "layers.0.attention.query_key_value.bias"}
        for names in readers.values():
            spans = sorted(span for name in names for span in ops[name].attrs["select"].values())
            assert [span[0] for span in spans] == [0, *(span[1] for span in spans[:-1])] and spans[-1][1] == 1
            assert len(spans) == 3


def test_the_fused_qkv_rule_is_each_projections_rule_moved_by_the_optimizers_rescaling():
    """Rescaling a parameter by c (its gradient by 1/c) keeps its step c times as large under an update ~ g^e with eps
    on a quantity ~ g^p (`Optimizer.noise_powers`): init times c, lr c^(1+e), eps c^-p, weight decay c^-(1+e). Each
    slice of the one fused rule is its separate projection's rule so moved (c: fused init over its own), `dense`,
    linear in the value slice, by the value's 1/c, and nothing else moves. The one eps is the least of the moved eps:
    the value slice, moved above q / k's, is damped less relative to its gradient than as its own tensor."""
    alone, d = neox("separate"), neox("blocked")
    (separate, separate_factors), (fused, factors) = rendered(alone), rendered(d)
    assert factors == separate_factors

    def moved(name, c):
        e, p = ADAM.noise_powers(alone.params[name].param, alone.params[name].geometry)
        rule = separate[name]
        return {**rule, "init_std": rule["init_std"] + c, "lr": rule["lr"] + c * (1 + e), "eps": rule["eps"] - c * p,
                "weight_decay": rule["weight_decay"] - c * (1 + e)}

    layer, value = "layers.0.attention.", {}
    for kind in ("weight", "bias"):
        shared = fused[f"{layer}query_key_value.{kind}"]
        names = [f"{layer}{projection}.{kind}" for projection in ("query", "key", "value")]
        slices = [moved(name, shared["init_std"] - separate[name]["init_std"]) for name in names]
        assert all({**rule, "eps": shared["eps"]} == shared for rule in slices)
        assert shared["eps"] == mono_min([rule["eps"] for rule in slices]) != slices[2]["eps"]
        value[kind] = shared["init_std"] - separate[names[2]]["init_std"]
    assert value["bias"] == value["weight"]
    dense = f"{layer}dense.weight"
    assert fused[dense] == moved(dense, -value["weight"])
    projections = {f"{layer}{p}.{k}" for p in ("query", "key", "value") for k in ("weight", "bias")}
    unmoved = set(separate) - projections - {dense}
    assert set(fused) == unmoved | {dense, f"{layer}query_key_value.weight", f"{layer}query_key_value.bias"}
    assert {name: fused[name] for name in unmoved} == {name: separate[name] for name in unmoved}
