"""The named sums of a primitive's term against its accumulation rule."""
import pytest

from tensor_engine import derive
from tensor_engine.defn import term
from tensor_engine.primitives import of
from tensor_engine.primitives.base import gradient_formed
from tests.derivation_grid import GRAPHS


def sum_names(op, defn: term.Defn, formed, trained: bool) -> frozenset[tuple[str, bool]]:
    """`Primitive.sum_rule`'s structure: the sums its term names, each with whether it is a forward one; a gradient's
    only where it reaches an input whose gradient is formed (``formed(index)``) or a trained parameter."""
    nodes = term.walk(defn.out)
    live = {}
    reaches = _live(live, formed, trained)
    for t in nodes:         # a recurrence's slots: its operands', its state any operand's
        if isinstance(t, term.Rec):
            live |= {id(s): reaches(a) for s, a in zip(t.at, t.args)}
            live[id(t.state)] = any(map(reaches, t.args))
    names = {(s.what, True) for s in of(op).forward_sums(op)}
    for t in nodes:
        if isinstance(t, term.Fold) and isinstance(t.step, term.Input):
            # A stream start or a continued value names the depth but executes no sum.
            names.discard((t.name, True))
        if isinstance(t, term.Rec):
            names |= {(t.grad, False)} if t.grad and any(map(reaches, t.args)) else set()
        else:
            names |= {(g, False) for a, g in zip(t.operands, getattr(t, "grads", ())) if g and reaches(a)}
    return frozenset(names)


def _live(live: dict, formed, trained: bool):
    def reaches(t: term.Term) -> bool:
        if id(t) not in live:
            live[id(t)] = (formed(t.index) if isinstance(t, term.Input) else trained if isinstance(t, term.Param)
                           else any(map(reaches, t.operands)))
        return live[id(t)]
    return reaches


# Its accumulations refuse it: P_eff exceeds the graph's declared uses (`weight_gradient`).
UNDECLARED_USES = {"deep_modern_tied_pos"}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_term_names_the_sum_rule_sums(graph):
    d = derive(GRAPHS[graph]())
    ops = [op for op in d.graph.ops if of(op).defn(op) is not None]
    if graph in UNDECLARED_USES:
        with pytest.raises(ValueError, match="declare the graph's uses"):
            [of(op).accumulations(op, d) for op in ops]
        return
    for op in ops:
        p = of(op)
        trained = op.param is not None and op.param.trainable
        named = sum_names(op, p.defn(op), lambda i: gradient_formed(op, d, i), trained)
        assert {(a.what, a.forward) for a in p.accumulations(op, d)} == named, f"{graph} {op.output.name}"
