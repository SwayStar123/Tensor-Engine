"""Per-block pre-gate gradients of the V4.1 CPU release model at init, on `_module_measure`'s gradient pass (same build,
init, held selections, recorder and loss), with the stream deviation and norm-input cotangent each pre gate reads.

    python blocks.py SEEDS OUT.pkl DEPTH ...
"""
import pickle
import sys

import numpy as np
import torch

from experiments.release_models import release
from tensor_engine.validate import (HeldSelection, _ModuleRecorder, _initialised, _node_positions, _symbolic_trace,
                                    _structural_position)

seeds, out = int(sys.argv[1]), sys.argv[2]
depths = [int(x) for x in sys.argv[3:]]
r = release("deepseek_v41", cpu=True)
t, d = r.traced, r.derivation
base = {name: t.bases[name] for name in t.build_axes}
fixed = {name: v for name, v in t.bases.items() if name not in t.build_axes}
base_model = r.build(**base)
base_positions = _node_positions(_symbolic_trace(base_model, r.example(base_model)), t.stack_outside)
roles_at = {base_positions[node]: roles for node, roles in t.loss_roles.items()}
SUB = [(s, k) for s in ("enc", "dec") for k in ("attn", "moe")]


def run(depth, seed):
    values = {**base, "depth": depth}
    with HeldSelection() as held:
        torch.manual_seed(seed)
        model, inputs = _initialised(r.build(**values), r.example, t, d, r.rules, {**fixed, **values}, "cpu",
                                     "gaussian")
        t.hold_modes(model.eval())
        rec = _ModuleRecorder(model, inputs, t.stack_outside)
        rec.run(*inputs)
        rec.loss(roles_at).backward()
        model.zero_grad()
        held.rewind()
        taps = {}

        def tap(key):
            def fn_hook(mod, args, out_):
                x = args[0].detach()
                n = x.shape[-1] // 4
                X = x.unflatten(-1, (4, n))
                taps[key + ("dev",)] = (X - X.mean(-2, keepdim=True)).pow(2).mean().sqrt().item()
                taps[key + ("mixes",)] = out_[..., :4].detach().pow(2).mean().sqrt().item()

            def norm_hook(mod, args, out_):
                u = args[0]
                u.register_hook(lambda g: taps.__setitem__(key + ("gu",), g.pow(2).mean().sqrt().item()))
            return fn_hook, norm_hook
        handles = []
        for s, k in SUB:
            for i, block in enumerate(getattr(model, s)):
                sub = getattr(block, k)
                f, nh = tap((s, k, i))
                handles += [sub.hc.fn.register_forward_hook(f), sub.norm.register_forward_hook(nh)]
        t.hold_modes(model.train())
        rec = _ModuleRecorder(model, inputs, t.stack_outside)
        rec.run(*inputs)
        rec.loss(roles_at).backward()
        for h in handles:
            h.remove()
    rows = {}
    for s, k in SUB:
        for i, block in enumerate(getattr(model, s)):
            hc = getattr(block, k).hc
            rows[(s, k, i)] = {"alpha_pre": hc.alpha_pre.grad.item(),
                               "base_pre": hc.base_pre.grad.pow(2).mean().item(),
                               "fn_pre": hc.fn.weight.grad[:4].pow(2).mean().item(),
                               "fn_all": hc.fn.weight.grad.pow(2).mean().item(),
                               "dev": taps[(s, k, i, "dev")], "mixes": taps[(s, k, i, "mixes")],
                               "gu": taps.get((s, k, i, "gu"), float("nan"))}
    return rows


data = {}
for depth in depths:
    data[depth] = [run(depth, seed) for seed in range(seeds)]
    print("depth", depth, "done", flush=True)
    pickle.dump(data, open(out, "wb"))
