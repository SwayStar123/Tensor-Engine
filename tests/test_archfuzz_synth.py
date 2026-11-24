"""The architecture synthesizer (`experiments.archfuzz.synth`): specs are data, build plain modules, reduce, and
rewrite to the same function."""
import hashlib

import pytest
import torch

from experiments.archfuzz import metamorphic, synth

SEEDS = range(1, 4)


def _forward(spec):
    case = synth.case(spec)
    model = case.build(**{axis: values[0] for axis, values in case.axes.items()})
    return model(*case.example(model))


@pytest.mark.parametrize("seed", SEEDS)
def test_a_sampled_spec_is_deterministic_data_that_round_trips(seed):
    spec = synth.sample(seed)
    assert synth.sample(seed) == spec
    assert synth.from_json(synth.to_json(spec)) == spec
    assert synth.restricted(spec, set(synth.removable(spec))) == spec


@pytest.mark.parametrize("seed", SEEDS)
def test_the_built_module_runs_at_every_traced_and_measured_size(seed):
    """Head and group counts divide at each axis's traced values and at twice its largest measured ratio."""
    case = synth.case(synth.sample(seed))
    base = {axis: values[0] for axis, values in case.axes.items()}
    for axis, (low, high) in case.axes.items():
        for size in (high, 2 * low * max(case.ratios[axis])):
            model = case.build(**base | {axis: size})
            assert torch.isfinite(model(*case.example(model))).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_every_reduction_builds_and_runs(seed):
    spec = synth.sample(seed)
    keys = synth.removable(spec)
    reductions = [synth.restricted(spec, set(keys) - {key}) for key in keys] + list(synth.simplified(spec))
    assert reductions and spec not in reductions
    for reduced in reductions:
        assert torch.isfinite(_forward(reduced)).all()
        assert synth.constructs(reduced) and synth.describe(reduced)


def test_dropping_everything_leaves_the_stem_and_readout_on_the_width_axis():
    spec = synth.restricted(synth.sample(3), set())
    assert (spec.pre, spec.block, spec.post, spec.final_norm) == ((), (), (), None)
    assert spec.axes == ("width",) and not spec.stacked
    assert _forward(spec).shape[0] == synth.M.BATCH


def test_an_ill_typed_spec_is_refused():
    spec = synth.sample(0)
    attention = synth.Piece("attn", tuple((k, v[0]) for k, v in synth.OPTIONS["attn"][1].items()))
    stem = spec.stem.having(kind="image", positions=False, segments=False)
    head = spec.head.having(pool="gap", tied=False)
    image = synth.replace(spec, stem=stem, mid=None, block=(synth.Layer("res", None, (attention,)),), head=head)
    with pytest.raises(synth.SpecError, match="'attn' on 'i'"):
        synth.case(image)


# sha256 of `to_json(sample(seed))` at commit d18ddeb, whose calibration run the later ones must reproduce
SAMPLED = {0: "160bf10f7b4d2a47", 7: "836b13004146e4f2", 42: "f2e97b1f773f709e", 199: "a82ff2b321598245",
           1199: "73d18caa4a310087"}
REWRITES = {"qkv:fused->separate", "qkv:separate->fused", "attn:mha->handwritten", "attn:handwritten->mha",
            "linear->conv1d", "conv1d->linear", "conv2d1x1->linear", "linear->matmul",
            "heads:view+transpose->reshape+permute", "scores:matmul->einsum", "concat+linear->sum",
            "stack:loop->sequential", "norm:module->functional", "gain:w*x->x*w", "gate:x*g->g*x", "glu:chunk->split"}


def test_sampling_is_unchanged():
    assert {seed: hashlib.sha256(synth.to_json(synth.sample(seed)).encode()).hexdigest()[:16]
            for seed in SAMPLED} == SAMPLED


def test_every_rewrite_class_is_produced():
    assert {r.name for seed in range(200) for r in synth.rewrites(synth.sample(seed))} == REWRITES


COVERING = (16, 46, 41, 0, 64)      # seeds whose rewrites hold every class


def test_the_covering_seeds_hold_every_rewrite_class():
    assert {r.name for seed in COVERING for r in synth.rewrites(synth.sample(seed))} == REWRITES


@pytest.mark.parametrize("seed", COVERING)
def test_a_rewrite_is_the_same_function_of_the_transferred_parameters(seed):
    spec = synth.sample(seed)
    case = synth.case(spec)
    base = case.build(**{axis: values[0] for axis, values in case.axes.items()})
    for rewrite in synth.rewrites(spec):
        assert synth.from_json(synth.to_json(rewrite.spec)) == rewrite.spec != spec
        same, mapping = metamorphic.same_function(case, synth.case(rewrite.spec), rewrite.transfer)
        assert same, rewrite.name
        assert set(mapping) == {name for name, _ in base.named_parameters()}
