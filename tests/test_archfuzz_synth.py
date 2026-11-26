"""The architecture synthesizer (`experiments.archfuzz.synth`): specs are data, build plain modules, reduce, and
rewrite to the same function."""
import pytest
import torch

from experiments.archfuzz import gate, metamorphic, synth

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_every_class_of_rewrite_is_established_as_the_same_function"})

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


def _first_with(axis: str) -> int:
    return next(seed for seed in range(500) if axis in synth.sample(seed).axes)


@pytest.mark.parametrize("axis", synth.AXES)
def test_the_built_module_runs_at_every_size_it_is_traced_and_measured_at(axis):
    """Along each of its axes: the three traced sizes, every measured ratio of the base and its scale-up."""
    case = synth.case(synth.sample(_first_with(axis)))
    base = {name: low for name, (low, _) in case.axes.items()}
    measured = {base[name] * ratio * scale for name in case.axes for ratio in case.ratios[name]
                for scale in (1, gate.SCALE_UP) if name == axis}
    assert axis in case.axes
    for size in sorted({s[axis] for s in metamorphic.sizes(case)} | measured):
        model = case.build(**base | {axis: size})
        assert torch.isfinite(model(*case.example(model))).all(), size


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


def _rewrites(seeds) -> dict:
    """The first rewrite of each class over ``seeds``: class -> (seed, rewrite)."""
    first = {}
    for seed in seeds:
        for rewrite in synth.rewrites(synth.sample(seed)):
            first.setdefault(rewrite.name, (seed, rewrite))
    return first


def test_a_rewrite_is_another_spec_of_its_class_that_round_trips():
    for seed in range(40):
        spec = synth.sample(seed)
        for rewrite in synth.rewrites(spec):
            assert synth.from_json(synth.to_json(rewrite.spec)) == rewrite.spec != spec
            assert "->" in rewrite.name and synth.case(rewrite.spec).axes == synth.case(spec).axes


def test_every_class_of_rewrite_is_established_as_the_same_function():
    found = _rewrites(range(120))
    assert len(found) > 8
    for name, (seed, rewrite) in found.items():
        case = synth.case(synth.sample(seed))
        assert metamorphic.established(case, synth.case(rewrite.spec), rewrite.transfer)[0] is None, name
