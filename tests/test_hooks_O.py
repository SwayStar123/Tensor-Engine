"""O first-pass differential boundary. Link the packet in isolation until Queries imports it."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from tensor_engine import core, provenance as prov
from tensor_engine.defn import init_actions as ia
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph
from tests.test_defn import KINDS
from tools import build_core

OWNED = frozenset("""
concat contract delta_rule depth_push depth_read depth_stack expand feature_reduce feature_softmax grouped
hyper_residual keymask linear mix pool position_reduce rope scan score_bias shortconv sink_softmax sinkhorn
softmax spatial_pool spatial_transform unfold
""".split())


@contextmanager
def _standalone(tmp):
    """Use lean_cache's C output, not emulated answers or a modified shared dispatch."""
    tag = (build_core.FORMAL / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    tc = Path.home() / ".elan/toolchains" / tag
    ir = build_core.FORMAL / ".lake/build/ir"
    with patch.object(build_core, "ROOT_MODULE", "TensorEngine.Core.InitActionsApi"):
        sources = [ir / (name.replace(".", "/") + ".c") for name in build_core.modules()]
    shim = build_core.SHIM.read_text().replace("te_core_call", "te_init_actions").replace("_Core_Api", "_Core_InitActionsApi")
    main = tmp / "main.c"
    main.write_text(shim + r"""
#include <stdio.h>
int main(void) {
    if (te_core_init()) return 1;
    char *s = NULL;
    size_t n = 0;
    ssize_t m;
    while ((m = getline(&s, &n, stdin)) > 0) {
        lean_object *reply = te_core_request(s, m-1);
        puts(te_core_text(reply));
        fflush(stdout);
        te_core_release(reply);
    }
    return 0;
}
""")
    lib = tc / "lib/lean"
    exe = tmp / "actions"
    subprocess.run(["cc", f"-I{tc}/include", "-o", exe, main, *sources, f"-L{lib}", f"-Wl,-rpath,{lib}",
                    "-lleanshared"], check=True)
    with subprocess.Popen([exe], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def ask(request):
            print(request, file=proc.stdin, flush=True)
            return core.decode_reply(request, proc.stdout.readline().rstrip("\n"))
        try:
            yield ask
        finally:
            proc.stdin.close()
            assert proc.wait() == 0


@pytest.fixture(scope="session")
def ask(tmp_path_factory):
    with _standalone(tmp_path_factory.mktemp("init")) as call:
        yield call


def _compare(op, xs, sweep, original, ask):
    """Call the override in the actual sweep, before layers are joined, including the data shadow."""
    from dataclasses import replace
    fresh = replace(sweep, out=replace(sweep.out, zdot=[]), fed={}, hist=set(sweep.hist))
    before = {k: len(v) for k, v in sweep.fed.items()}
    at = len(sweep.out.contractions)
    z = len(sweep.out.zdot)
    got = ia.read(op, xs, sweep, ask)
    with patch.object(core, "_LIB", None), pytest.raises(ia.DerivationError, match=core.UNAVAILABLE.name):
        ia.read(op, xs, sweep, ask)
    got.record(op, fresh)
    shipped = original(op, xs, sweep)
    added = {k: v[before.get(k, 0):] for k, v in sweep.fed.items() if len(v) > before.get(k, 0)}
    assert fresh.fed == added
    assert fresh.hist == sweep.hist
    assert fresh.out.zdot == sweep.out.zdot[z:]
    for key in got.parity.keys() | shipped.keys():
        if got.parity.get(key) != shipped.get(key):
            assert got.parity.get(key) == 0 or (
                op.kind == "unfold" and shipped[key] == 0 and got.parity[key] == -1), (op, key)
    for record in sweep.out.contractions[at:]:
        assert any(tuple(l.dim for l in s.growing) == record.over for s in got.sums), (op, record, got.sums)
    for k in set(got.finite) | {k for k in shipped if not k.endswith(prov.OWN)}:
        old = {-1: ia.Sign.ODD, 0: ia.Sign.MIXED, None: ia.Sign.EVEN}[shipped.get(k)]
        new = got.finite.get(k, ia.Sign.EVEN)
        if new in (old, ia.Sign.MIXED, ia.Sign.ZERO):
            continue
        assert (old, new) == (ia.Sign.MIXED, ia.Sign.ODD), (op, k, old, new)
        assert op.kind == "unfold" or op.kind == "linear" and k == op.param.name, (op, k)
    return shipped


def test_corpus(ask, monkeypatch):
    from tensor_engine.primitives import PRIMITIVES
    seen = set()

    def compare(real):
        def probe(op, xs, sweep):
            seen.add((op.kind, sweep.data))
            return _compare(op, xs, sweep, real, ask)
        return probe

    for kind in OWNED:
        primitive = PRIMITIVES[kind]
        monkeypatch.setitem(vars(primitive), "init_parity", compare(primitive.init_parity))
    for make, _, _ in corpus(KINDS).values():
        prov.init_provenance(graph(make))
    assert seen == {(kind, data) for kind in OWNED for data in (True, False)}


def _sweep(*zero):
    return prov.Sweep(prov.InitProvenance(zero=frozenset(zero)))


def test_taps(ask):
    import torch
    from tensor_engine import Graph

    g = Graph()
    d, taps = g.dim("d"), g.dim("taps")
    x = g.input("x", d, encoding="dense")
    values = torch.tensor([[[1., 2.], [3., -4.]]])
    for zero in (True, False):
        name = "zero" if zero else "random"
        op = g.shortconv(x, taps, name, zero_init=zero).producer
        sweep = _sweep(name) if zero else _sweep()
        xs = [prov.source("x")]
        a = ia.read(op, xs, sweep, ask)
        run = of(op).defn(op).executes_as
        w = torch.zeros(2, 2) if zero else torch.eye(2)
        y = run([values], w, None)
        if zero:
            assert of(op).init_parity(op, xs, sweep) == xs[0]
            assert a.finite == {"x": ia.Sign.ZERO, name: ia.Sign.ZERO}
            assert torch.equal(y, torch.zeros_like(y))
        else:
            assert a.finite == {"x": ia.Sign.ODD, name: ia.Sign.ODD}
            assert torch.equal(run([-values], w, None), -y)
            assert torch.equal(run([values], -w, None), -y)


def test_scan_prefixes(ask):
    import torch
    from tensor_engine import Graph
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", g.counts.seq, d)
    t = torch.tensor([[[1., 2., 3.]]])
    for fn, action, flipped in (("prod", ia.Sign.MIXED, [-1., 2., -6.]), ("sum", ia.Sign.ODD, [-1., -3., -6.])):
        op = g.scan(x, fn, fn, -1).producer
        assert ia.read(op, [prov.source("x")], _sweep(), ask).finite == {"x": action}
        assert of(op).defn(op).executes_as([-t], None, None).flatten().tolist() == flipped


def test_transpose_history(ask):
    from tensor_engine import Graph
    for tied in (False, True):
        g = Graph()
        d, e = g.dim("d", width=1), g.dim("e", width=1)
        x = g.input("x", d, encoding="dense")
        y = g.linear(x, e, "W")
        z = g.linear(y, d, "back", shared="W" if tied else None)
        sweep = _sweep()
        for op in (y.producer, z.producer):
            ia.read(op, [{}], sweep, ask).record(op, sweep)
        assert sweep.out.zdot == (["back"] if tied else [])
        assert sweep.fed == {("W", False): [x], ("W", True) if tied else ("back", False): [y]}
        assert sweep.hist == sweep.fed.keys()


def test_recurrence(ask):
    from tensor_engine import Graph
    from tests.test_recurrence import _across_graph

    g = Graph()
    dk, dv = g.dim("k", width=1), g.dim("v")
    q, k, v = (g.input(n, d, encoding="dense") for n, d in zip("qkv", (dk, dk, dv)))
    for erase in (True, False):
        op = g.delta_rule(q, k, v, None, None, str(erase), erase=erase).producer
        a = ia.read(op, [prov.source(n) for n in "qkv"], _sweep(), ask)
        assert a.finite == dict.fromkeys("qkv", ia.Sign.ODD)
        assert len({s.clt_if[0].name for s in a.sums}) == 1 + erase
        assert [tuple(l.dim for l in s.growing) for s in a.sums] == [(dk,)] * (1 + erase)
    out = prov.init_provenance(_across_graph("zero"))
    assert set(out.lineage["h"]) == {"W_x", "x"}
    assert "x" not in out.lineage["v"]
    assert not prov.correlated_operands(_across_graph("zero"))[0]
    assert "W_z" in out.zero
    assert any(c.op == "o" and not c.of_output for c in out.contractions)


def test_absent_and_unknown(ask, monkeypatch):
    from tensor_engine import Graph
    from tensor_engine.defn.memo import scope
    from tensor_engine.errors import DerivationError

    def build():
        g = Graph()
        return g.linear(g.input("x", g.dim("d"), encoding="dense"), g.dim("e"), "W").producer

    with scope():
        op = build()
        assert ia.read(op, [{}], _sweep(), ask).feed.port == 0
        with pytest.raises(DerivationError, match="unsupported"):
            ia.read(op, [{}], _sweep(), lambda _: "?")
        monkeypatch.setattr(core, "_LIB", None)
        for target in (op, build()):
            with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                ia.read(target, [{}], _sweep(), ask)


def test_unfold_is_odd_even_with_zero_padding(ask):
    import torch
    from tensor_engine import Graph

    g = Graph()
    d, taps = g.dim("d"), g.dim("taps")
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", d, 4, 4)
    op = g.unfold(x, (d, taps), "patches", {"kind": "spatial", "kernel_size": 2, "padding": 1,
                                             "split_taps": True}).producer
    xs = [prov.source("x")]
    assert of(op).init_parity(op, xs, _sweep())["x"] == 0
    assert ia.read(op, xs, _sweep(), ask).finite["x"] is ia.Sign.ODD
    run = of(op).defn(op).executes_as
    values = torch.arange(16.).reshape(1, 1, 4, 4)
    assert torch.equal(run([-values], None, None), -run([values], None, None))


def test_permuted_aliases(ask):
    from dataclasses import replace
    from tensor_engine import Graph
    from tensor_engine.defn import term as t

    g = Graph()
    d, joined = g.dim("d", base_size=2), g.dim("joined", base_size=6)
    x, y = (g.input(k, d, encoding="dense") for k in "xy")
    x.layout = y.layout = ("batch", 3, d)  # fixed, not an inferred broadcast
    axis = t.feature(joined)
    parts = tuple(t.feature(d, str(i)) for i in range(3))
    args = [t.Input((t.B, t.P, l), i) for l, i in zip(parts, (2, 0, 1))]
    definition = t.Defn(t.move((t.B, t.P, axis), t.Cat(axis, parts), *args))
    ports = (x, y, x)
    op = g.define(definition, ports, "renamed").producer
    assert op.inputs == (x, x, y)
    assert prov.init_provenance(g).data_parity["renamed"] == prov.par_generic(prov.source("x"), prov.source("y"))
    with patch.object(of(op), "defn", return_value=definition):
        a = ia.read(replace(op, inputs=ports, attrs={}), [prov.source(v.name) for v in ports], _sweep(), ask,
                    ((ia.Sign.ODD, ia.Sign.ODD, ia.Sign.ODD, ia.Sign.EVEN),))
        assert a.finite == dict.fromkeys("xy", ia.Sign.MIXED)
        assert a.simultaneous == (ia.Sign.ODD,)


def test_one_wire_node_per_instruction(ask):
    from tensor_engine import Graph
    from tensor_engine.defn import memo, scalar, term as t

    g = Graph()
    r, c = g.dim("r"), g.dim("c")
    op = g.sinkhorn(g.input("x", (r, c), encoding="dense"), r, c, "balanced", iters=20).producer
    diamond = t.Input((t.B, t.P, *t.features((r, c))), 0)
    for _ in range(1024):
        diamond = t.co("add", diamond, diamond)
    for definition, n, expected in ((of(op).defn(op), 126, ia.Sign.MIXED), (t.Defn(diamond), 1025, ia.Sign.ODD)):
        req = []

        def observe(request):
            req.append(request)
            return ask(request)

        with patch.object(of(op), "defn", return_value=definition), memo.scope(), patch.object(
                scalar, "program", wraps=scalar.program) as spy:
            for _ in range(2):
                result = ia.read(op, [prov.source("x")], _sweep(), observe)
                assert result.finite["x"] is expected
            assert spy.call_count == 1
        assert req[0] == req[1]
        assert int(req[0].split()[2]) == n == len(t.walk(definition.out, auxiliary=True))
        assert len(req[0].split()) < 50 * n
