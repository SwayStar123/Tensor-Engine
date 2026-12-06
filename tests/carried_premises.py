"""Rules compared across inserted ops that carry a tensor (a ReLU, a dropout): equal but for the premises the inserted
ops change, which every rule reading their rows states (`solve._export_premises`, over-inclusive)."""
from dataclasses import replace


def assert_equal_but_carried(with_rules: dict, without_rules: dict, with_ops, without_ops) -> None:
    """Every rule's coefficients and fields equal. Its premises (and its verification's, by name) differ from those
    without the ops only by the derivations' own difference: the premises stated only with the ops (``added``) and
    those stated only without them (``removed``: e.g. the readout coherence a mask makes generic); its uncredited
    claims gain only the added premises'. The verification's level, issues and misses are equal."""
    with_names, without_names = ({s.name for s in d.stated} for d in (with_ops, without_ops))
    added, removed = with_names - without_names, without_names - with_names
    claims = {c for s in with_ops.stated if s.name in added for c in (*s.consequence, *s.special_cases)}

    def differs_only_so(bare, carried, where):
        assert carried - bare <= added and bare - carried <= removed, (where, carried - bare, bare - carried)
    assert with_rules.keys() == without_rules.keys()
    for name, r in without_rules.items():
        w = with_rules[name]
        assert replace(w, assumes=(), verification={}) == replace(r, assumes=(), verification={}), name
        differs_only_so({s.name for s in r.assumes}, {s.name for s in w.assumes}, name)
        assert w.verification.keys() == r.verification.keys(), name
        for field, v in r.verification.items():
            u = w.verification[field]
            assert (u.level, u.issues, u.misses, u.conformance) == (v.level, v.issues, v.misses, v.conformance)
            differs_only_so(set(v.stated), set(u.stated), (name, field))
            assert set(v.uncredited) <= set(u.uncredited) <= set(v.uncredited) | claims, (name, field)
