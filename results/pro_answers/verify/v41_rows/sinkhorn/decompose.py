"""DeepSeek-V4.1 (CPU release model, the shipped rules, `module_conformance`'s initialisation and recorder): every
mHC sublayer's Sinkhorn-output cotangent G_jk = <X_j, g_k> along depth, split into its part constant over (j, k), its
source part, its target part and the doubly-centred rest, with the radial identity that predicts the constant part
from the later writes. One JSON row per (depth, seed, sublayer).

    python decompose.py OUT.jsonl DEPTHS SEEDS [STEPS [BASE_LR [DTYPE [FIRST_SEED]]]]

STEPS: optimizer steps (EngineOptimizer, the released rules, the same batch) before the measured pass (default 0).
DTYPE: float32 (default, as the check runs) or float64 (the same float32 draws, cast).
"""
import gc
import json
import sys
import time

import torch

from experiments.release_models import release
from tensor_engine import ADAM, torch_ops
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, DEFAULT_BETAS, HeldSelection, _initialised, _ModuleRecorder

torch.set_num_threads(2)
out, depths, seeds = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 0
base_lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
dtype = getattr(torch, sys.argv[6]) if len(sys.argv) > 6 else torch.float32
first_seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
r = release("deepseek_v41", cpu=True)
traced, d, rules = r.traced, r.derivation, r.rules
base = {name: traced.bases[name] for name in traced.build_axes}
fixed = {name: value for name, value in traced.bases.items() if name not in traced.build_axes}
start = time.time()


def ms(x):
    return x.double().pow(2).mean().item()


def passed(model, inputs, held):
    """One recorded forward and backward pass (the conformance recorder; no reference positions are needed for the
    mixing's nodes)."""
    if held.calls:
        held.rewind()               # ends the pass before (the block's exit ends the last)
    recorder = _ModuleRecorder(model, inputs, traced.stack_outside)
    recorder.run(*inputs)
    x = recorder.values[recorder.returned[0]]
    rows = x.shape[0] * x.shape[1]
    (sum(recorder.values[name].sum() for name in recorder.returned)
     + sum((v := recorder.values[name])[~torch.isneginf(v)].sum() for name in recorder.objectives)).div(rows).backward()
    return recorder, rows


with open(out, "a") as f:
    for depth in depths:
        for seed in range(first_seed, first_seed + seeds):
            with HeldSelection() as held:
                torch.manual_seed(seed)
                values = {**base, "depth": depth}
                scale = {**fixed, **values}
                model, inputs = _initialised(r.build(**values), r.example, traced, d, rules, scale, "cpu", "gaussian")
                traced.hold_modes(model.to(dtype).eval())
                if steps:
                    recorder, rows = passed(model, inputs, held)
                    T = recorder.values[recorder.returned[0]].shape[1]
                    opt = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr, BASE_EPS / T,
                                                              optimizer=ADAM, base_betas=DEFAULT_BETAS))
                    for _ in range(steps):
                        opt.zero_grad()
                        traced.hold_modes(model.train())
                        recorder, rows = passed(model, inputs, held)
                        opt.step()
                    traced.hold_modes(model.eval())
                recorder, rows = passed(model, inputs, held)
                nodes = [n for n in recorder.module.graph.nodes if n.target is torch_ops.hyper_residual]
                mixers = [sub.hc for stack in (model.enc, model.dec) for block in stack for sub in (block.attn, block.moe)]
                found = []
                for node, hc in zip(nodes, mixers, strict=True):
                    X, B, C, F = (recorder.values[a.name] for a in node.args[:4])
                    Y = recorder.values[node.name]
                    G, gy = B.grad.double() * rows, Y.grad.double() * rows
                    Xd, Bd = X.detach().double(), B.detach().double()
                    n = Xd.shape[-2]
                    direct = torch.einsum("btjf,btkf->btjk", Xd, gy)
                    w = Y.detach().double() - torch_ops.mix_streams(Bd, Xd)
                    a = G.mean((-1, -2), keepdim=True)
                    source = G.mean(-1, keepdim=True) - a
                    target = G.mean(-2, keepdim=True) - a
                    rest = G - a - source - target
                    m = Xd.mean(-2, keepdim=True)
                    gbar = gy.mean(-2, keepdim=True)
                    found.append({
                        "node": node.name, "G": ms(G), "identity_error": ms(G - direct) / ms(G),
                        "constant": ms(a), "source": ms(source), "target": ms(target), "rest": ms(rest),
                        "X": ms(Xd), "dev": ms(Xd - m), "g": ms(gy), "g_centred": ms(gy - gbar), "F": ms(F.detach()),
                        "base_res": ms(hc.base_res.grad), "alpha_res": ms(hc.alpha_res.grad),
                        "constant_mean": a.mean().item(), "write": ms(w), "column_defect": ms(Bd.sum(-2) - 1), "B_spread": ms(Bd - 1 / n),
                        "_BG": (Bd * G).sum((-1, -2)), "_W": (w * gy).sum((-1, -2)),
                        "_YG": (Y.detach().double() * gy).sum((-1, -2)), "_a": a[..., 0, 0]})
                # the radial identity per position: <B, G> = <Y, g_Y> - <w, g_Y>, and <Y, g_Y> = -(later writes' <w, g>)
                later, later_squares = 0.0, 0.0
                for row in reversed(found):
                    bg, wg, yg, a = (row.pop(k) for k in ("_BG", "_W", "_YG", "_a"))
                    row["radial_out"] = ms(yg)                              # <Y, g_Y>
                    row["radial_out_error"] = ms(yg + later) / max(ms(yg), 1e-300)    # against -(later writes)
                    later, later_squares = later + wg, later_squares + wg.pow(2)
                    row["BG"] = ms(bg)
                    row["BG_error"] = ms(bg + later) / ms(bg)               # <B, G> against -(this and later writes)
                    row["a_from_writes_error"] = ms(a + later / n) / ms(a)   # a = -(writes) / n for constant G
                    row["writes_sum"] = ms(later / n)                  # the constant part predicted, coherent as is
                    row["writes_orthogonal"] = (later_squares / n ** 2).mean().item()   # as independent blocks
                    row["own_write"] = ms(wg / n)
                    row["own_write_mean"] = (wg / n).mean().item()
                for index, row in enumerate(found):
                    f.write(json.dumps({"depth": depth, "seed": seed, "steps": steps, "index": index, **row}) + "\n")
                f.flush()
            del recorder, model, nodes, found      # the recorded graphs are cyclic: collected here, not at leisure
            gc.collect()
            print("done", depth, seed, round(time.time() - start), flush=True)
