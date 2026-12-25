"""End to end: the composed certificate's bound on the logits' directional derivative along the engine's first Adam
step (sum over parameter uses of L_W ||dW||), against the measured one (central differences, float64), and the
curvature of the mean cross-entropy along that step: measured d2L/dt2, its Gauss-Newton part, and the bound the
certificate gives the Gauss-Newton part (CE's Hessian on the logits has top eigenvalue <= 1/2:
GN <= V/2 (sum L_W ||dW||)^2). The engine certifies no second-order (smoothness) constant, so the residual term
<dL/dz, d2z/dt2> has no certified bound. Usage: python -m fleet.V22.e2e [model ...]"""
import json
import math
import sys

import torch
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, lipschitz as L, parameterize
from tensor_engine.model_zoo import models
from tensor_engine.torch_model import param_groups
from tensor_engine.validate import draw_inputs
from tests.lipschitz_harness import build

SEQ, BATCH, H = 8, 4, 1e-4
MODELS = {
    "mlp": (lambda: models.mlp(depth=3, act="gelu"), {"hidden": 64, "in": 16, "out": 10}, 1),
    "prenorm_stack": (lambda: models.prenorm_mlp_stack(gain=True, final_gain=True),
                      {"d_model": 64, "d_ff": 128, "in": 16, "out": 10}, 3),
    "gpt": (lambda: models.gpt(n_layers=2), {"d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128, "vocab": 32,
                                              "ctx": SEQ}, 1),
}


def run(name, seed=0):
    graph, base, blocks = MODELS[name]
    g = graph()
    d = derive_for(g, ADAM)
    model = build(g, base, blocks=blocks, seed=seed, derivation=d, rules=parameterize(d, ADAM)).train(False)
    torch.manual_seed(seed)
    inputs = draw_inputs(model, BATCH, SEQ)
    (z0,), _ = model(None, inputs=inputs)
    targets = torch.randint(0, z0.shape[-1], z0.shape[:-1])
    loss = F.cross_entropy(z0.reshape(-1, z0.shape[-1]), targets.reshape(-1))
    params = dict(model.params)
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    groups = param_groups(model, 1e-2, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.999))
    lr = {id(p): grp["lr"] for grp in groups for p in grp["params"]}
    step = {k: (torch.zeros_like(p) if gr is None else -lr.get(id(p), 0.0) * gr.sign()) for (k, p), gr in zip(params.items(), grads)}
    missing = [k for k, p in params.items() if id(p) not in lr]
    base_values = {k: p.detach().clone() for k, p in params.items()}

    def at(t, only=None):
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(base_values[k] + (t if only is None or k == only else 0.0) * step[k])
            (z,), _ = model(None, inputs=inputs)
            return z.clone(), F.cross_entropy(z.reshape(-1, z.shape[-1]), targets.reshape(-1)).item()

    (zp, lp), (zm, lm), (z, l0) = at(H), at(-H), at(0.0)
    dz = (zp - zm) / (2 * H)
    curvature = (lp - 2 * l0 + lm) / H ** 2
    p = z.softmax(-1)
    gn = ((p * dz ** 2).sum(-1) - (p * dz).sum(-1) ** 2).mean().item()
    measured = dz.pow(2).mean(-1).sqrt().max().item()           # the certificate's norm: max over slots of RMS
    vocab = z.shape[-1]
    alone = {}          # each parameter's step alone: its measured directional derivative (sum: no cancellation)
    for k in params:
        if torch.any(step[k] != 0):
            alone[k] = ((at(H, k)[0] - at(-H, k)[0]) / (2 * H)).pow(2).mean(-1).sqrt().max().item()
    at(0.0)

    dense = {t.name: inputs[t.name].double().pow(2).mean(-1).sqrt().max().item()
             for t in g.tensors.values() if t.producer is None and t.name in inputs and t.encoding == "dense"}
    cert = L.certify(model, SEQ, dense)
    (out,) = cert.outputs
    lips = cert.weight_lipschitz(out)
    norms = L.weight_norms(cert, model)
    floors = L.measured_floors(cert, model, inputs) if any(s.startswith(L.FLOOR) for s in cert.premises) else {}
    spreads_point = L.spread_operands(cert, model, inputs)
    spreads = L.measured_spreads(cert, model, spreads_point, spreads_point) if spreads_point else {}
    rows = {}
    for variant, values in (("unstated", norms), ("floors+spreads measured", {**norms, **floors, **spreads})):
        bound, per = 0.0, {}
        for sym, lip in lips.items():
            key, op, layer = cert.weights[sym]
            if not torch.any(step[key] != 0):
                continue
            with torch.no_grad():
                used = model.used_parameter(op, layer).double()
                params[key].add_(step[key])
                delta = model.used_parameter(op, layer).double() - used
                params[key].sub_(step[key])
            from tensor_engine.primitives import of
            size = of(op).weight_norm(op, delta, model.ctx)
            value = lip.evaluate(values) * size
            per[sym] = value
            bound += value
        top = sorted(per.items(), key=lambda kv: -kv[1])[:3]
        by_key = {}
        for sym in lips:
            key = cert.weights[sym][0]
            if sym in per:
                by_key[key] = by_key.get(key, 0.0) + per[sym]
        rows[variant] = dict(sum_alone_ratio=sum(alone.values()) / bound if bound else math.nan,
                             per_param_ratio={k: alone[k] / b for k, b in by_key.items() if b},directional_bound=bound, directional_ratio=measured / bound if bound else math.nan,
                             gn_bound=0.5 * vocab * bound ** 2,
                             gn_ratio=gn / (0.5 * vocab * bound ** 2) if bound else math.nan,
                             curvature_over_gn_bound=curvature / (0.5 * vocab * bound ** 2) if bound else math.nan,
                             top_terms=top)
    result = dict(model=name, seed=seed, premises=sorted(cert.premises), measured_directional=measured,
                  measured_curvature=curvature, no_lr_group=missing, measured_gn=gn, residual_term=curvature - gn, vocab=vocab, **rows)
    print(json.dumps(result, indent=1, default=str), flush=True)
    return result


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    results = [run(n, s) for n in names for s in range(3)]
    json.dump(results, open(f"fleet/V22/e2e_{'_'.join(names)}.json", "w"), indent=1, default=str)
