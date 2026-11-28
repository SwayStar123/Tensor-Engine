"""Per-block profile of the mixing gradient dL/dB = <X_j, g_k> on the shipped DeepSeek-V4.1 release model (CPU sizes),
initialised and recorded as `validate._module_measure` does; its four (mean / deviation) x (mean / centred) parts.

    python block_profile.py FIRST_SEED SEEDS OUT.pkl RATIO ...
"""
import pickle
import sys

import torch

from experiments.release_models import release
from tensor_engine.torch_ops import hyper_residual
from tensor_engine.validate import (HeldSelection, _initialised, _ModuleRecorder, _node_positions, _recorded_nodes,
                                    _structural_position, _symbolic_trace)

first, seeds, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ratios = tuple(float(x) for x in sys.argv[4:])
r = release("deepseek_v41", cpu=True)
t, d = r.traced, r.derivation
base = {name: t.bases[name] for name in t.build_axes}
fixed = {name: value for name, value in t.bases.items() if name not in t.build_axes}
base_model = r.build(**base)
base_positions = _node_positions(_symbolic_trace(base_model, r.example(base_model)), t.stack_outside)
names = sorted(n for n in d.graph.tensors if n.startswith("sinkhorn"))
positions = {n: _structural_position(t, base_positions, n) for n in names}
roles_at = {base_positions[node]: roles for node, roles in t.loss_roles.items()}


def ms(x):
    return x.double().pow(2).mean().item()


rows = []
for ratio in ratios:
    values = {name: round(value * (ratio if name == "depth" else 1)) for name, value in base.items()}
    for seed in range(first, first + seeds):
        with HeldSelection():
            torch.manual_seed(seed)
            model, inputs = _initialised(r.build(**values), r.example, t, d, r.rules, {**fixed, **values}, "cpu",
                                         "gaussian")
            t.hold_modes(model.eval())
            rec = _ModuleRecorder(model, inputs, t.stack_outside)
            rec.run(*inputs)
            rec.loss(roles_at).backward()
            batch, T = rec.rows(roles_at)
            nodes = {n.name: n for n in rec.module.graph.nodes}
            per = {name: _recorded_nodes(rec, name, positions[name][0]) for name in names}
            writes, made = [], []       # the write alignments w = <c F, g'> per position, in execution order
            for stack in (names[:2], names[2:]):
              for block in range(values["depth"]):
                for name in stack:
                    node = per[name][block]
                    (user,) = [u for u in nodes[node].users if u.target is hyper_residual]
                    X = rec.values[user.args[0].name].detach().double()          # (batch, T, n, d)
                    g = rec.values[user.name].grad.double() * batch * T         # the output's cotangent
                    G = rec.values[node].grad.double() * batch * T              # (batch, T, n, n): [j, k]
                    m, gbar = X.mean(-2, keepdim=True), g.mean(-2, keepdim=True)
                    dev, c = X - m, g - gbar
                    parts = {"mm": (m, gbar), "mc": (m, c), "dm": (dev, gbar), "dc": (dev, c)}
                    row = {"depth": values["depth"], "seed": seed, "name": name, "block": block, "G": ms(G),
                           "identity": ms(G - torch.einsum("btjd,btkd->btjk", X, g)), "X": ms(X), "g": ms(g),
                           "dev": ms(dev), "c": ms(c),
                           "radial_out": ms((rec.values[user.name].detach().double() * g).sum((-1, -2)))}
                    row.update({key: ms(torch.einsum("btjd,btkd->btjk", a.expand_as(X), b.expand_as(g)))
                                for key, (a, b) in parts.items()})
                    out_value = rec.values[user.name].detach().double()
                    mixed = torch.einsum("btjk,btjd->btkd", rec.values[node].detach().double(), X)
                    writes.append(((out_value - mixed) * g).sum((-1, -2)))
                    row["_BG"] = (rec.values[node].detach().double() * G).sum((-1, -2))
                    row["BG"] = ms((rec.values[node].detach().double() * G).sum((-1, -2)))
                    row["mixed_identity"] = ms((rec.values[node].detach().double() * G).sum((-1, -2))
                                               - (mixed * g).sum((-1, -2)))
                    made.append(row)
            for i, row in enumerate(made):
                later = torch.stack(writes[i:]).sum(0)
                row.update(w=ms(writes[i]), later=ms(later), later_independent=sum(ms(w) for w in writes[i:]),
                           walk_identity=ms((torch.stack(writes[i:]).sum(0)) + row.pop("_BG")), order=i,
                           sublayers=len(made))
            rows.extend(made)
        print(ratio, seed, flush=True)
    pickle.dump(rows, open(out, "wb"))
