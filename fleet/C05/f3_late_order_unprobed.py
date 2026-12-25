"""F3: `_order_choices` probes only the first read-count-lowered op of a depth (`late[:1]`, solve.py:2842).

Two independent trades at one depth: U/W (exact rescaling: no statement due) and V/Z (through a floored norm: an
`order selection` is due, and is stated when that pair stands alone). Together, the selection is stated only if the
V/Z pair happens to be probed first."""
import warnings

from tensor_engine import ADAM, Graph, derive_for

warnings.simplefilter("ignore")


def trades(pairs):
    """Each (u, w, normed): u and w project h and trade in a score; w is read again, through a norm if normed."""
    g = Graph()
    d, k = g.dim("d", width=1), g.dim("k")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
    y = None
    for u, w, normed in pairs:
        wt = g.linear(h, (k, d), w)
        s = g.contract(g.linear(h, (k, d), u), wt, over=d, name=f"s_{u}")
        r = g.linear(g.norm(wt, f"n_{w}") if normed else wt, k, f"R_{w}")
        for term in (s, r):
            y = term if y is None else g.add(y, term, f"y_{term.name}")
    g.loss(y)
    return g


def selections(pairs):
    d = derive_for(trades(pairs), ADAM)
    return sorted(s.at for s in d.stated if s.name == "order selection"), d.issues


alone, _ = selections([("V", "Z", True)])
print("V/Z alone             got:", alone, "(the selection that is due)")
for pairs in ([("U", "W", False), ("V", "Z", True)], [("V", "Z", True), ("U", "W", False)]):
    got, issues = selections(pairs)
    print(f"pairs {[p[:2] for p in pairs]} got: {got} issues: {issues}\n"
          f"   expected: a selection naming V and Z (as alone), or `order choice unchecked`")
