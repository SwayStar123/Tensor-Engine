"""F2-F5 and the checked-and-clean edges: prints what each edge derives."""
import torch
from moe import moe, stated
from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.primitives import of

ROUTED = ("balanced exposure", "routed member selected every step", "spread routing weights",
          "selected-mean centering", "router's own maximality", "two-scale selection", "boundary avoidance",
          "ordered score range", "selection bias")


def show(label, **kw):
    try:
        g = moe(**kw)
        d = derive_for(g, ADAM)
        rules = parameterize(d, ADAM)
        route = next(o for o in g.ops if o.kind == "route")
        print(f"{label}: selects_all={route.attrs['selects_all']}",
              {n: f"{r.exposure.scale} x {r.exposure.constant}" for n, r in rules.items() if n in ("W_router", "W_down")},
              f"router lr={rules['W_router'].lr} eps={rules['W_router'].eps} issues={len(d.issues)}",
              "stated:", [s for s in ROUTED if s in stated(d)])
    except Exception as error:
        print(f"{label}: RAISED {type(error).__name__}: {str(error)[:200]}")


x = torch.tensor([[17.0, 25.0, 40.0, 0.0]])       # F2: float32 sigmoid ties
g = moe()
scores = next(o for o in g.ops if o.output.name == "scores")
print("F2 sigmoid(17, 25, 40) =", torch.sigmoid(x)[0, :3].tolist(), "top-1 index", int(torch.sigmoid(x).topk(1).indices),
      "(largest logit: 2); ordered_below =", of(scores).ordered_below(scores))
show("F2 sigmoid baseline (expected 'ordered score range' stated)")
show("F3 k=1 normalised (expected no centering / spread premise)", k=1)
show("F4 k=N every size (expected no exposure / selection premise)", k=4, k_axes={"experts": 1})
show("F5 k=N at the reference only (expected a reference notice)", k=4)
show("clean k=1 eps", k=1, eps=1e-6)
show("clean k=1 unnormalised", k=1, normalize=False)
show("clean k grows from 1", k=1, k_axes={"experts": 1})
show("clean zero-init router", router_zero=True)
show("clean k=N with bias", k=4, k_axes={"experts": 1}, selection_bias=True)
show("clean bias", selection_bias=True)
show("clean softmax normalised", router="softmax")
show("clean softmax unnormalised", router="softmax", normalize=False)
show("clean softmax eps", router="softmax", eps=1e-6)
show("clean Mono k = experts^1/2", top_mono=Mono.of(experts="1/2"), k=2)
show("clean N fixed", n_axes={})
show("clean two layers", layers=2)
