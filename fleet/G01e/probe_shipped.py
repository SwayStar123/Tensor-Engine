import traceback
from tensor_engine import core
print("core available:", core.available())
from tensor_engine.defn import rules
from tensor_engine.primitives import of
from tensor_engine.primitives import scan, shortconv, delta_rule, unfold
def probe(tag, g, kinds):
    for op in g.ops:
        if op.kind in kinds:
            try:
                d = of(op).defn(op)
                r = rules.read(d.out)
                print("OK  ", tag, op.kind, op.output.name, type(d.out).__name__, "transfer" if r.transfer is not None else "build")
            except Exception as e:
                print("FAIL", tag, op.kind, op.output.name, type(e).__name__, str(e).replace("\n"," | ")[:300])
probe("scan", scan.conformance_graph(), {"scan"})
for mod, kinds in ((shortconv, {"shortconv"}), (delta_rule, {"delta_rule"}), (unfold, {"unfold","linear"})):
    case = of_kind = None
    try:
        import inspect
        fns = [f for n, f in vars(mod).items() if n.startswith("conformance_graph") and callable(f)]
        for f in fns:
            try:
                g = f()
            except TypeError as e:
                print("builder needs args", mod.__name__, e); continue
            probe(mod.__name__.split(".")[-1], g, kinds)
    except Exception:
        traceback.print_exc()
