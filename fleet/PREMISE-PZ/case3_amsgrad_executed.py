"""Case 3, executed through the shipped setup (README workflow): the traced module of `case3_amsgrad_peak.py` trained
with `EngineOptimizer` on the AMSGrad descriptor's param groups at growing `outer`. Per parameter: the gradient RMS at
step 1 and at the end, and the AMSGrad step's shortfall against Adam's on the same gradients,
rms(sqrt(V_t)) / rms(sqrt(max_s V_s)) (both read off the optimizer's own state)."""
import math
import sys

import torch
import torch.nn.functional as F

from tensor_engine import CROSS_ENTROPY, EngineOptimizer, derive_for, factor_branches, parameterize, trace, validate
from case3_amsgrad_peak import AMSGRAD, Net
from common import rms

STEPS, DEPTH = 80, 2      # inner is fixed at 16: the ray the init-scale gradient exceeds the trained one on
torch.manual_seed(0)
x, y = torch.randn(64, 8), torch.randint(0, 4, (64,))
traced = trace(Net, lambda m: (x,), None, {"x": "BF"}, axes={"outer": (16, 32), "depth": (1, 2)},
               objective=CROSS_ENTROPY)
derivation = derive_for(traced.graph, AMSGRAD)
rules = parameterize(derivation, AMSGRAD)
print("stated:", [s.name for s in derivation.stated if "run-max" in s.name], "| issues:", derivation.issues)
example = lambda m: (x,)


def read(at):       # README: the model at build `at`, read on the training batch
    return validate.UserModule(Net, example, traced, derivation, rules, scale=at, inputs_are_data=True)


base = read(None)


def held(at):       # README: the premised sites read as holding at init on the build at `at`
    return frozenset().union(*(reading.held for reading in validate.premise_readings(read(at), base).values()))


teacher = torch.randn(8, 4, generator=torch.Generator().manual_seed(3))
reference = {"outer": 16, "depth": DEPTH}
reference_confirmed = held(reference)
rows = {}
for outer in (64, 256, 1024, 4096):
    torch.manual_seed(1)
    scale = {"outer": outer, "depth": DEPTH}
    model = Net(**scale)
    confirmed = held(scale)
    print("confirmed sites:", sorted(confirmed))
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation),
                             confirmed=confirmed)
    traced.init_(model, rules, scale, confirmed=confirmed)
    optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=0.02, base_eps=1e-12,
                                                    base_betas=(0.9, 0.9), optimizer=AMSGRAD, reference=reference,
                                                    confirmed=confirmed, reference_confirmed=reference_confirmed))
    names = {p: n for n, p in model.named_parameters()}
    first, stream = {}, []
    data = torch.Generator().manual_seed(2)
    for step in range(STEPS):
        optimizer.zero_grad()
        # a fresh batch per step, labels from a fixed linear teacher with 30% label noise: the loss gradient stays O(1)
        xb = torch.randn(64, 8, generator=data)
        noisy = torch.rand(64, generator=data) < 0.3
        yb = torch.where(noisy, torch.randint(0, 4, (64,), generator=data), (xb @ teacher).argmax(1))
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        if step == 0:
            first = {n: rms(p.grad) for n, p in model.named_parameters()}
        if step in (0, STEPS - 1):
            with torch.no_grad():
                stream.append(rms(model.merge(torch.tanh(model.w_a(torch.tanh(model.w_in(x)))))))
        optimizer.step()
    print(f"outer {outer}: stream start rms {stream[0]:.4f} at init -> {stream[1]:.4f} trained; loss {loss.item():.4f}")
    for p, name in names.items():
        state = optimizer.state[p]
        short = rms(state["v"].sqrt()) / rms(state["v_max"].sqrt())
        rows.setdefault(name, []).append((outer, first[name], rms(p.grad), short))
for name, values in rows.items():
    print(name)
    for outer, g1, gT, short in values:
        print(f"  outer {outer:5d}: grad rms step 1 {g1:.3e}, step {STEPS} {gT:.3e} (ratio {gT / g1 if g1 else float('nan'):.3f}); "
              f"AMSGrad step / Adam step {short:.3f}")
    (o1, *_, s1), (o2, *_, s2) = values[0], values[-1]
    print(f"  log-slope of the shortfall along outer: {math.log(s2 / s1) / math.log(o2 / o1):+.2f}")
