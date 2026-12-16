"""An inserted op that changes no coefficient: its rules differ only by the op's own premises the engine places."""
from dataclasses import replace

from tensor_engine import measurable, primitives, solve
from tensor_engine.provenance import scoped, zero_set


def own_premises(d, kind) -> set[str]:
    """The names of the ``kind`` ops' own premises: both channels of `solve._premises_by_rule` (the readings their
    entries charge, `InitStructure.charged`, and those their certificates leave undischarged, `measurable.stated`) and
    those their index maps declare for a certain read through them (`IndexMap.assumes`)."""
    facts = measurable.analyse(d.graph)
    with scoped(zero_set(d)):
        structure = solve._init_structure(d.graph, {name for name, s in d.scales.items() if s.sigma is None},
                                           d.assumptions)
        charged = {s.name for s, charging in structure.charged().items() if any(op.kind == kind for _, op in charging)}
    reads = {s.name for op in d.graph.ops if op.kind == kind for m in primitives.of(op).index_map(op).inputs
             for s in m.assumes}
    return charged | reads | {s.name for op in d.graph.ops if op.kind == kind
                              for s in measurable.stated(op, facts, d.assumptions)}


def assert_only_inserted_premises_added(with_, kind, rules_with, rules_without, also=()):
    """Every rule is its rule without the ``kind`` ops but for its ``assumes``, which add exactly those ops' own
    premises (`own_premises`) the engine's read analysis places on its parameter (`Derivation.param_stated`), and any
    of the ``also`` statements; some rule reads them."""
    own = own_premises(with_, kind)
    placed = {name: {s.name for s in found} & own for name, found in with_.param_stated.items()}
    assert rules_with.keys() == rules_without.keys() and own and any(placed.values())
    for name, rule in rules_with.items():
        before = rules_without[name]
        assert replace(rule, assumes=()) == replace(before, assumes=()), name
        names, previous = {s.name for s in rule.assumes}, {s.name for s in before.assumes}
        assert previous <= names and names - previous - set(also) == placed.get(name, set()), name
