"""Every reader of a regime claim states its regime (split from `tests/test_claims.py`: its own unit)."""
import pytest
from tensor_engine.claims import CLAIMS
from tests.test_claims import (
    BACKWARD_RUNS,
    FORWARD_RUNS,
    _inputs_reading,
    _read_run,
    _regime_reaches,
    _trained_upstream,
)


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_every_reader_of_a_regime_claim_states_the_regime(gradient_scale):
    """A claim whose exponent reading is conditional on a `Stated` regime (`Claim.regime`) is reported with it: for
    each primitive that reads the claim (`claim_readers.readers`), every op of its kinds (of a variant reading it) in
    graphs where the derivation reads the claim states the regime (a backward reading: per input whose gradient reads
    it, on a trained parameter upstream of that input; some reader has one). A reader outside the primitives, or one
    without such an op here, fails: extend the graphs or this test."""
    import inspect

    from tensor_engine.assumptions import GradientScale
    from tensor_engine.claim_readers import readers
    from tensor_engine.claims.attainment import role_prefix
    from tensor_engine.claims.positivity import ATTAINS
    from tensor_engine.primitives import PRIMITIVES, of

    read_in = [_read_run(name, gradient_scale) for name in BACKWARD_RUNS]
    regime_claims = [claim for claim in CLAIMS.values() if claim.regime is not None]
    assert regime_claims
    for claim in regime_claims:
        for label in readers().get(claim.name, ()):
            area, module = label.split(".")[:2]
            assert area == "primitives", \
                f"{claim.name} is read by {label}, outside the primitives: state its regime there"
            home = f"tensor_engine.primitives.{module}"
            kinds = {p.kind for p in PRIMITIVES.values() if inspect.getmodule(type(p)).__name__ == home}
            ops = [(graph, op, derivation, scales) for graph, derivation, scales, read in read_in if claim.name in read
                   for op in graph.ops if op.kind in kinds]
            assert ops, f"no op of {sorted(kinds)} in the graphs reads {claim.name} ({label})"
            if label.rsplit(".", 1)[1] in ("backward", "copy_backward"):
                readers_ = [(graph, op, derivation, scale, _inputs_reading(claim, op, derivation, scale))
                            for graph, op, derivation, scales in ops for scale in scales]
                readers_ = [reader for reader in readers_ if reader[4]]
                assert readers_, f"no op of {sorted(kinds)} reads {claim.name} in its backward ({label})"
                checked = 0
                for graph, op, derivation, scale, inputs in readers_:
                    regime = (claim.regime.trained or claim.regime) if scale == GradientScale.TRAINING else claim.regime
                    for i in inputs:
                        upstream = _trained_upstream(op.inputs[i], op)
                        checked += bool(upstream)
                        assert not upstream or _regime_reaches(regime, upstream, graph, derivation), \
                            f"{op.output.name} reads {claim.name} for input {i} but no trained parameter upstream " \
                            f"of it states `{regime.name}`"
                assert checked, f"no reader of {claim.name} has a trained parameter upstream ({label})"
            else:               # where the rule's rows name variants (`positivity.ATTAINS`): the ops of a variant
                rule = label.rsplit(".", 1)[1]                                          # reading the claim
                rows = [key for key in ATTAINS if key[1:3] == (rule, claim.name)]
                # no ATTAINS row names a variant (an EXACT claim's rule lists none): every op of the kind reads it
                ops = [entry for entry in ops if not rows or any(
                    key[0] == entry[1].kind and key[4].startswith(role_prefix(entry[1])) for key in rows)]
                assert ops, f"no op of {sorted(kinds)} reads {claim.name} in its {rule} rows ({label})"
                for _, op, derivation, _ in ops:
                    stated = (*of(op).stated(op, derivation.assumptions), *derivation.op_stated.get(op.output.name, ()))
                    assert claim.regime in stated, \
                        f"{op.output.name} ({label}) reads {claim.name} but states no `{claim.regime.name}`"


def test_every_derivation_that_reads_a_regime_claim_states_its_regime():
    """On the pre-norm, normalised-stream, hierarchical-DiT, softplus MLP, MoE and attention test graphs under Adam and
    SGD, each derivation that reads a claim with a `Claim.regime` (`claims_used`) lists that regime in
    `Derivation.stated`; every such claim read by an engine function (`claim_readers.readers`) is read by one of these
    derivations (none has no reader). Only claims read by forward readers only: a backward
    regime is stated only when a trained parameter is upstream
    (`test_every_reader_of_a_regime_claim_states_the_regime`)."""
    from tensor_engine.claim_readers import readers

    runs = [_read_run(name, "training") for name in FORWARD_RUNS]   # the default gradient scale
    read_in = [(derivation, read) for _, derivation, _, read in runs]
    regime_claims = [claim for claim in CLAIMS.values() if claim.regime is not None]
    unread = {claim.name for claim in regime_claims if claim.name not in readers()}
    assert not unread
    forward_only = [claim for claim in regime_claims if claim.name not in unread
                    and not any(label.endswith(".backward") for label in readers()[claim.name])]
    assert forward_only
    for claim in forward_only:
        reading = [derivation for derivation, read in read_in if claim.name in read]
        assert reading, f"no graph here reads {claim.name} ({readers()[claim.name]}): extend the graphs"
        for derivation in reading:
            assert claim.regime in derivation.stated, \
                f"a derivation reads {claim.name} without stating `{claim.regime.name}`"
