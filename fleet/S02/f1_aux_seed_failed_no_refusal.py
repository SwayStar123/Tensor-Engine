"""F1 (W): AUXILIARY_SELECTOR_OBJECTIVE decided FAILED (unit seed fails as the visible key count grows) yet the
selector weights' gradient-read coefficients are returned at the unit seed with no issue naming them."""
import warnings
from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.exponents import Mono
from tensor_engine.objectives import CROSS_ENTROPY

warnings.simplefilter("ignore")
T = Mono.from_dict({"seq": 1})
g = Graph(seq=T)
f, h, i = g.dim("features", width=1), g.dim("head"), g.dim("selector")
x = g.input("x", f, encoding="dense")
q, v = g.linear(x, h, "W_q"), g.linear(x, h, "W_v")
iq = g.linear(g.stop_gradient(q, "q_detached"), i, "W_iq")
ik = g.linear(g.stop_gradient(v, "v_detached"), i, "W_ik")
index = g.contract(iq, ik, over=i, name="index")
g.loss(index, CROSS_ENTROPY)                    # auxiliary pairwise cross-entropy over seq keys
scores = g.contract(q, v, over=h, name="scores")
selected = g.keymask(scores, "selected", "topk", count=2, selector=index)
out = g.attend(g.sink_softmax(selected, "probs", sink="sink", zero_init=True), v, "attended")
g.loss(out, CROSS_ENTROPY)
g.return_inputs.append(out)

d = derive_for(g, ADAM)
failed = [o for o in d.decided if o.outcome.value == "failed" and "auxiliary" in o.name]
print("decided FAILED:", [o.reason[:110] for o in failed])
named = [f"{type(x).__name__}: {str(x)[:70]}" for x in d.issues if "W_iq" in getattr(x, "params", ())]
print("issues naming W_iq:", named, "| unsettled:", d.unsettled)
print("auxiliary premise stated on W_iq:", any("auxiliary" in s.name for s in d.param_stated["W_iq"]))
print("grad[W_iq] returned:", d.params["W_iq"].grad, "| eps gradient:", d.params["W_iq"].eps_gradient)
try:
    rules = parameterize(d, ADAM)
    rule = rules["W_iq"]
    print("got: parameterize returned W_iq's rule: lr", rule.lr, "| eps", rule.eps, "| refused:", rule.refused)
except Exception as error:
    print("got refusal:", type(error).__name__, str(error)[:200])
print("expected: a refusal (NotDerived on W_iq, W_ik) or the seed read at seq^-1/2 as the FAILED reason says")
print("unit-seed premise still on W_iq:", [s.name for s in d.param_stated["W_iq"] if "loss gradient" in s.name])
