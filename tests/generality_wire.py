"""Decode the one-axis gate's actual solver wire against the independently captured request."""
from fractions import Fraction


def numbers(token):
    return () if token == "-" else tuple(map(int, token.split(",")))


def form(token):
    pairs = [part.split(":") for part in token.split(",") if part != "-"]
    result = {int(i): Fraction(value) for i, value in pairs}
    assert len(result) == len(pairs)
    return result


def same_form(token, expected):
    assert form(token) == {i: q for i, q in expected.items() if q}


def check_bundle(payload, proof, searches, base):
    lines = iter(payload.splitlines())

    def read(label):
        kind, *args = next(lines).split()
        assert kind == label, f"solver block {kind} instead of {label}"
        return args

    def rows(tokens, expected):
        assert len(tokens) == 2 * len(expected)
        for i, (coefficients, bound) in enumerate(expected):
            assert Fraction(tokens[2 * i]) == bound
            same_form(tokens[2 * i + 1], coefficients)

    def array(label, values):
        token, = read(label)
        assert numbers(token) == tuple(values)

    def constraints(items):
        for row in items:
            rows(read("row"), [row])

    def lp(cert, count):
        constraints(cert.rows)
        assert read("base") == [str(count)]
        for index in cert.pins:
            assert read("pin") == [str(index)]
        if cert.frozen:
            array("frozen", cert.frozen)
        if cert.loss:
            array("loss", cert.loss)
        assert list(map(Fraction, read("point"))) == cert.point
        for index, dual in cert.steps:
            i, entries = read("step")
            assert int(i) == index
            same_form(entries, dual)
        if cert.infeasible:
            entries, = read("infeasible")
            same_form(entries, cert.infeasible)

    assert not read("solver") and not read("solve")
    lp(proof.lp, base)
    assert read("union") == [str(proof.lp.base_row_count)]
    for alternatives in proof.lp.disjunctions:
        rows(read("disj"), alternatives)
    for label, bounds in (("lex", proof.lex), ("bound", proof.bounds)):
        for bound in bounds:
            entries, extra, *data = read(label)
            same_form(entries, bound.form)
            assert numbers(extra) == tuple(bound.extra)
            tokens = iter(data)
            pending = [bound.proof]
            while pending:
                node = pending.pop()
                if node[0] == "split":
                    assert next(tokens) == "S" and int(next(tokens)) == node[1]
                    assert int(next(tokens)) == len(node[2])
                    pending.extend(reversed(node[2]))
                else:
                    assert next(tokens) == ("L" if node[0] == "leaf" else "E")
                    same_form(next(tokens), node[1])
            assert not list(tokens)
    array("pivots", proof.pivots)
    for gauge in proof.gauge:
        pivot, entries = read("gauge")
        assert int(pivot) == gauge.pivot
        same_form(entries, dict(enumerate(gauge.dir)))
    for item in proof.tradeoffs:
        pivot, partner, entries = read("tradeoff")
        assert int(pivot) == item.pivot and int(partner) == item.partner
        same_form(entries, dict(enumerate(item.point)))
    for coefficients, dual in proof.face:
        a, b = read("face")
        same_form(a, coefficients)
        same_form(b, dual)
    # Pruning inputs are checked against the captured requirements separately.
    rest = list(reversed(list(lines)))
    while rest and rest[-1].startswith(("before ", "after ", "prune ")):
        rest.pop()
    lines = reversed(rest)
    for search in searches:
        assert not read("search")
        constraints(search.rows)
        for i, value in sorted(search.pin_values.items()):
            index, q = read("pin")
            assert int(index) == i and Fraction(q) == value
        array("obj", search.objectives)
        for alternatives in search.disjunctions:
            rows(read("disj"), alternatives)
        assert list(map(Fraction, read("result"))) == search.result
        tokens = iter(read("tree"))
        pending = [search.tree]
        while pending:
            node = pending.pop()
            if node.leaf is not None:
                assert next(tokens) == "L" and not read("leaf")
                lp(node.leaf, len(search.rows))
            else:
                assert next(tokens) == "S" and numbers(next(tokens)) == node.split
                assert int(next(tokens)) == len(node.children)
                pending.extend(reversed(node.children))
        assert not list(tokens)
    assert not list(lines), "unexpected solver block"
