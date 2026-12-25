import warnings; warnings.simplefilter("ignore")
import tensor_engine as te
from tensor_engine import Graph, measurable
def build(freeze):
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in, encoding="dense")
    h = g.act(g.linear(h, n, "W_in"), "relu", name="h0")
    h = g.act(g.linear(g.norm(h, "ln"), n, "W_h1"), "relu", name="h1")
    g.loss(g.linear(h, d_out, "W_out"))
    g.freeze(*freeze)
    return g
for fr in [("W_h1",), ("W_in", "ln", "W_h1", "W_out")]:
    g = build(fr)
    d = te.derive_for(g, te.ADAM)
    facts = measurable.analyse(d.graph)
    op = next(o for o in d.graph.ops if o.output.name == "W_h1")
    need = measurable.stated(op, facts, d.assumptions)
    rules = te.parameterize(d, te.ADAM)
    out = te.export_rules(d, rules, optimizer=te.ADAM, base_sizes={"width": 64})
    p = out["parameters"]["W_h1"]
    whole = {s["name"] for s in out["derivation_rests_on"]}
    print("frozen", fr)
    print("  W_h1 status", p["status"], "init_std", p["entries"]["init_std"]["expression"] if "entries" in p else None)
    print("  op premises of W_h1:", [s.name for s in need])
    print("  Rule.assumes:", [s.name for s in rules["W_h1"].assumes], "| export rests_on:", [s["name"] for s in p["rests_on"]])
    print("  Derivation.param_stated has W_h1:", "W_h1" in d.param_stated)
    print("  missing from derivation_rests_on:", [s.name for s in need if s.name not in whole])
    print("  init_std level:", p["entries"]["init_std"]["level"], "| len(derivation_rests_on) =", len(whole))
