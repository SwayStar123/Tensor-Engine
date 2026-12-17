"""Slot facts of the executed Defn, from Core/Slots. Keep raw storage maps distinct from coordinate views."""
from dataclasses import dataclass
from functools import lru_cache

from .. import core
from ..activations import ACTIVATIONS
from . import scalar, term
from .memo import dependent, fact, term_for

CLAIMS = ("NORM_SIGN_EQUIVARIANT",)


@dataclass(frozen=True)
class Facts:
    linear: tuple = ()
    odd: tuple = ()
    even: tuple = ()
    joint: bool = False
    adds: bool = False
    score: bool = False
    swap: bool = False
    plain: bool = False
    shift: bool = False
    keeps: bool = False
    own: bool = False
    gates: tuple = ()
    pairs: tuple = ()


@fact
def _odd(nodes):
    return [i for i, t in enumerate(nodes) if isinstance(t, term.Co) and t.fn.partition("@")[0] in ACTIVATIONS
            and scalar._function(t) != "?" and ACTIVATIONS[t.fn].odd]


@lru_cache(maxsize=16384)
def _reply(request):
    from ..primitives.base import PARAM
    degrees, flags, gates, pairs = core.ask(request).split(" ")
    slots = (*range(len(degrees) - 1), PARAM)

    def matching(chars):
        return tuple(i for i, d in zip(slots, degrees) if d in chars)

    return Facts(matching("l"), matching("lo"), matching("e"), *(b == "1" for b in flags),
                 tuple(i for i, b in enumerate(gates) if b == "1"),
                 tuple(tuple(slots[int(i)] for i in pair.split(":")) for pair in pairs.split(",") if pair))


@dependent
def read(op, out):
    if out is None or not core.available():
        return Facts()
    from .structure import activation, matrix
    nodes, wire, labels = scalar.program(op, term.Defn(out))
    ids = [t.index for t in nodes if isinstance(t, term.Input) and t.one_hot and "embedding" in op.attrs]
    axes = [scalar._list(i for l, i in labels.items() if l.sort == sort)
            for sort in (term.FEATURE, term.KEY, term.POSITION)]
    single = scalar._list(i for l, i in labels.items() if getattr(l.extent, "extent", l.extent) == 1)
    act = activation(out)
    # The PSD action is the contraction itself (up to packing and the global factor), not a table in a sum.
    action = out
    if isinstance(action, term.Co) and action.fn == "mul" and isinstance(action.args[1], term.Fac):
        action = action.args[0]
    while isinstance(action, term.Move) and isinstance(action.ix, term.Radix):
        action, = action.args
    laws = (bool(act and act.monotone), bool(act and act.one_signed), action is matrix(out))
    return _reply(" ".join(["slots", wire, str(int(op.value_mapped)), scalar._list(ids), scalar._list(_odd(nodes)),
                            *axes, single, *(str(int(b)) for b in laws)]))


def facts(prim, op):
    definition = term_for(prim, op)
    return read(op, definition.out if definition else None)


def equivariant(prim, op):
    from ..claims import NORM_SIGN_EQUIVARIANT
    from .normalise import parts
    definition = term_for(prim, op)
    if definition is not None and 0 in facts(prim, op).odd and (projection := parts(definition.out)):
        source, kind, square, _, _, _, clamped = projection
        if (not clamped and isinstance(source, term.Input) and source.index == 0 and square.groups == 1
                and all(l.sort == term.FEATURE and l.dim is not None for l in square.over)
                and f"{kind}_sign_equivariant" in NORM_SIGN_EQUIVARIANT.facts):
            return frozenset(l.dim for l in square.over)
    return frozenset()


def exchange(prim, op):
    """The local symmetry and the action on the output; Graph must also admit the latter."""
    result = facts(prim, op)
    if result.swap:
        return "identity"
    if result.score:
        pairs = op.own_pairs
        if (op.attrs["keys"] == op.attrs["queries"] and "position_count" not in op.attrs
                and (pairs is None or pairs.keys == pairs.queries)):
            return "transpose"
    definition = term_for(prim, op)
    if definition is not None and result.joint:
        out = definition.out
        if (isinstance(out, term.Move) and isinstance(out.ix, term.Cat) and out.ix.out.sort == term.FEATURE
                and len(out.args) == len(op.inputs) and len({x.dims for x in op.inputs}) == 1
                and all(isinstance(t, term.Input) and t.index == i for i, t in enumerate(out.args))):
            return "blocks"
    return None


def coherence(prim, op, own):
    from .structure import activation
    result = facts(prim, op)
    if (own and result.own) or (not own and result.keeps):
        return None
    if result.shift:
        return f"{op.output.name} feeds a trained matrix and has no sign rule"
    definition = term_for(prim, op)
    if definition is not None and activation(definition.out) and core.available():
        fn = definition.out.fn.partition("@")[0]
        if not result.keeps:
            return f"{fn} is not monotone"
        return f"{fn} feeds a trained matrix and is neither odd nor of one sign"
    return f"{prim.kind} has no sign rule"


def permits(graph, op):
    """A local multiset symmetry need not be a symmetry of the solve's subsequent reads."""
    from ..primitives import of
    from ..primitives.base import key_axis
    from ..primitives.concat import contracts_joined_axis
    action = exchange(of(op), op)
    if action == "identity":
        return True
    if action == "blocks":
        readers = [r for r in graph.ops if op.output in r.inputs]
        # Independent dense columns absorb a block permutation, not a slice or a shared matrix.
        return (all(r.param is not None and not r.param.tied and r.param.pretrained is None
                    and "parameter_map" not in r.attrs and of(r).applies_matrix(r) for r in readers)
                and contracts_joined_axis(op, readers))
    if action != "transpose":
        return False
    # The scale rules for pointwise maps and sums read neither position count directionally.
    reached = {id(op.output)}
    for reader in graph.ops:
        if any(id(t) in reached for t in reader.inputs):
            # A second pair layout must transform too; equal counts alone do not prove that.
            if (of(reader).scalar_function(reader) is None or
                    any(id(t) not in reached and key_axis(t) is not False for t in reader.inputs)):
                return False
            reached.add(id(reader.output))
    return True
