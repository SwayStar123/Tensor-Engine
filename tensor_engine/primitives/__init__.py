"""The primitive registry: one `Primitive` per op kind (`base.py` holds the contract, one module per primitive).

Adding a primitive means writing its module and listing it here; nothing else in the engine names op kinds. Its
builders (the `Graph` methods that add its ops) are installed on `Graph` by `install`, which graph.py calls once.
"""
from __future__ import annotations

from .. import claims, rules
from ..claims import positivity
from ..defn import slots
from ..rulelang import Claim, UpdateGains, walk
from .act import Act
from .add import Add
from .attend import Attend
from .base import Primitive
from .bias import Bias
from .concat import Concat
from .contract import Contract
from .delta_rule import DeltaRule
from .depth_push import DepthPush
from .depth_read import DepthRead
from .depth_stack import DepthStack
from .dropout import Dropout
from .expand import Expand
from .feature_reduce import FeatureReduce
from .feature_softmax import FeatureSoftmax
from .gain import Gain
from .grouped import Grouped
from .hyper_residual import HyperResidual
from .keymask import Keymask
from .lerp import Lerp
from .linear import Linear
from .mix import Mix
from .mul import Mul
from .norm import Norm
from .offset import Offset
from .pool import Pool
from .pointwise import Pointwise
from .position_reduce import PositionReduce
from .reshape import Reshape
from .residual import Residual
from .rope import Rope
from .route import Route
from .scan import Scan
from .scale import Scale
from .score_bias import ScoreBias
from .shortconv import ShortConv
from .sink_softmax import SinkSoftmax
from .sinkhorn import Sinkhorn
from .softmax import Softmax
from .spatial_pool import SpatialPool
from .spatial_transform import SpatialTransform
from .stop_gradient import StopGradient
from .stream import Stream
from .stream_map import StreamMap
from .unfold import Unfold
from .zero import Zero

PRIMITIVES: dict[str, Primitive] = {p.kind: p for p in (
    Linear(), Bias(), Act(), Norm(), Add(), Gain(), Lerp(), Offset(), Mul(), Scale(), Rope(), Stream(), Reshape(),
    Expand(), Concat(), Contract(), Softmax(), Attend(), Residual(), Dropout(), DeltaRule(), ShortConv(),
    Mix(), Sinkhorn(), HyperResidual(), Grouped(), Route(), Pool(), Keymask(), SinkSoftmax(), StopGradient(),
    DepthStack(), DepthPush(), DepthRead(), SpatialPool(), SpatialTransform(), Unfold(), PositionReduce(),
    FeatureReduce(), FeatureSoftmax(), Zero(), ScoreBias(), Scan(), StreamMap(), Pointwise())}
KINDS = frozenset(PRIMITIVES)


def check_rule_sets(primitives: dict[str, Primitive]) -> None:
    """Every kind's forward, delta and backward run its rule set, and its copy rule (`copy_backward`) is defined in this
    package: the sweeps' free passes (`exponents.free`) are certified only through these, so a kind's own Python is
    refused. The shipped copy rules' reading scales only through `exponents`' guarded API is reviewed, not checked."""
    directions = ("forward", "delta", "backward")
    if own := sorted(kind for kind, p in primitives.items() if not all(map(p.runs_rule_set, directions))):
        raise TypeError(f"{', '.join(own)}: forward, delta and backward must run the kind's rule set "
                        f"(`Primitive.runs_rule_set`)")
    def overridden(p) -> bool:      # an instance attribute other than the class's own method
        return any(getattr(getattr(p, name), "__func__", None) is not getattr(type(p), name)
                   for name in (*directions, "copy_backward"))
    if own := sorted(kind for kind, p in primitives.items()
                     if overridden(p) or not type(p).copy_backward.__module__.startswith(f"{__name__}.")):
        raise TypeError(f"{', '.join(own)}: copy_backward must be a shipped copy rule, and no rule an instance attribute")


check_rule_sets(PRIMITIVES)
positivity.ATTAINS.update(positivity.parameterized_readings(PRIMITIVES))
# the kinds with a parameter-gradient rule (`Primitive.param_activation`): those whose ops can carry a parameter
PARAM_KINDS = frozenset(kind for kind, p in PRIMITIVES.items() if p.defines("param_activation"))
# the names of every claim the rules read: the primitives' and the shared helpers' (`rules.HELPER_CLAIMS`)
CLAIMS_USED = frozenset(rules.HELPER_CLAIMS).union(slots.CLAIMS, *(p.claims for p in PRIMITIVES.values()))
# the claims an update gain's P_eff is read from (`rulelang.UpdateGains.positions`): a count whose dropped term can move
# the lr resting on that gain (`finite_width.count_law`)
POSITIONS_CLAIMS = frozenset(getattr(claims, n.name).name for p in PRIMITIVES.values() if p.rule_set is not None
                             for _, roots in p.rule_set.roots() for root in roots for gain in walk(root)
                             if isinstance(gain, UpdateGains) for n in walk(gain.positions) if isinstance(n, Claim))
rules.bind_claims(CLAIMS_USED)      # each readable from rules by name (tests patch claims there)


def of(op) -> Primitive:
    """The primitive of an op (by its kind)."""
    try:
        return PRIMITIVES[op.kind]
    except KeyError:
        raise AssertionError(f"no primitive for op kind {op.kind!r}") from None


def differs_at_init(op) -> bool:
    """May the parameter differ between copies at init (including a pretrained or kept value)?"""
    return not of(op).constant_param(op)


def _declared_homogeneity(primitive) -> str | None:
    """The theorem attached to a primitive's forward: its rule set's."""
    return primitive.rule_set.forward_homogeneity if primitive.runs_rule_set("forward") else None


FORWARD_HOMOGENEITY_CERTIFICATES = tuple(
    (kind, theorem) for kind, primitive in PRIMITIVES.items()
    if (theorem := _declared_homogeneity(primitive)) is not None)


def forward_homogeneity_certificates() -> tuple[tuple[str, str], ...]:
    return FORWARD_HOMOGENEITY_CERTIFICATES


def forward_homogeneity_theorem(op) -> str | None:
    """Return and validate the Lean theorem attached to a shipped forward rule (linked, and reading no regime)."""
    certificates = dict(forward_homogeneity_certificates())
    if op.kind not in certificates:
        return None
    declared = _declared_homogeneity(PRIMITIVES[op.kind])
    if declared != certificates[op.kind]:
        raise RuntimeError(
            f"{op.kind} {op.output.name}: forward homogeneity linkage is stale; "
            f"expected {certificates[op.kind]}, found {declared}")
    if PRIMITIVES[op.kind].regime_reads(op):
        raise RuntimeError(f"{op.kind} {op.output.name}: certified forward rule declares regime reads, "
                           f"inconsistent with {declared}")
    return declared


def check_forward_homogeneity(op, inputs, terms) -> None:
    """Reject a certified Python rule that no longer has the identity shape proved in Lean."""
    theorem = forward_homogeneity_theorem(op)
    if theorem is None:
        return
    if len(inputs) != 1 or terms != [inputs[0]]:
        raise RuntimeError(
            f"{op.kind} {op.output.name}: forward rule is inconsistent with {theorem}")


def stream_kinds() -> tuple[str, ...]:
    """The kinds that are part of a residual stream (start or update), in registry order."""
    return tuple(kind for kind, p in PRIMITIVES.items() if p.stream_role is not None)


def traced_functions() -> dict:
    """torch-level function -> the primitive it traces to (`Primitive.traced`; the frontend's autowrapped leaves)."""
    out = {}
    for primitive in PRIMITIVES.values():
        for fn in primitive.traced():
            if fn in out:
                raise RuntimeError(f"{fn} traces to two primitives ({out[fn].kind}, {primitive.kind})")
            out[fn] = primitive
    return out


def conformance_cases() -> dict:
    """Primitive kind -> its conformance case (`Primitive.conformance_case`), for the primitives that define one."""
    return {kind: case for kind, p in PRIMITIVES.items() if (case := p.conformance_case()) is not None}


def install(graph_class: type) -> None:
    """Install every primitive's builders (`Primitive.builders`: names of static methods taking the graph first) as
    methods of ``graph_class``, so ``graph.linear(...)`` calls `Linear.linear(graph, ...)`."""
    from ..claims import attainment, positivity
    for kind, primitive in PRIMITIVES.items():
        for row, (status, premise) in attainment.Symbolic().arithmetic_entries(primitive.rule_set).items():
            key = (kind, *row)
            positivity.ATTAINS.setdefault(key, status)
            if premise is not None:
                positivity.add_readings({key: premise})
        for name in primitive.builders:
            if name in vars(graph_class):
                raise RuntimeError(f"Graph.{name} is defined twice (by {primitive.kind} and before it)")
            setattr(graph_class, name, getattr(type(primitive), name))
