"""Path decomposition of the first-step change of a tensor (shipped GraphModel / EngineOptimizer, as validate.measure
does step 1): total = rec(P1) - rec(P0); per path, rec with only the named parameter sets stepped.
Usage: diag2_paths.py MUTANT RATIOS SEEDS SEQ [BATCH]"""
import inspect
import sys
import numpy as np
import torch

sys.path.insert(0, "audit")
from mut_graphs import gptm, MUTANTS  # noqa: E402
from tensor_engine import ADAM, derive_for, parameterize  # noqa: E402
from tensor_engine import validate as V  # noqa: E402
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups  # noqa: E402
from tensor_engine.torch_optim import EngineOptimizer  # noqa: E402

BASES = {"dff_w2": {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32},
         "hd_grows_free": {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}}
BETAS = inspect.signature(V.measure).parameters["base_betas"].default
name, ratios, seeds, seq = sys.argv[1], tuple(int(x) for x in sys.argv[2].split(",")), int(sys.argv[3]), int(sys.argv[4])
batch = int(sys.argv[5]) if len(sys.argv) > 5 else 1
base = dict(BASES[name], ctx=max(8, seq))
g = V.at_measurement(gptm(**MUTANTS[name]), base, {}, batch=batch, seq=seq)
d = derive_for(g, ADAM, init_independent_of=("depth",))
g = d.graph
rules = V._unrefused(parameterize(d, ADAM))

if name == "dff_w2":
    TARGETS = {f"W_down{i}": {"own W_down": {f"W_down{i}"},
                              "via W_up,b_up": {f"W_up{i}", f"b_up{i}"},
                              "via upstream(not up/down)": "ALL-" + f"W_down{i},b_down{i},W_up{i},b_up{i}",
                              "input (all but W_down,b_down)": "ALL-" + f"W_down{i},b_down{i}"} for i in (0, 1)}
    TARGETS.update({f"act{i}": {"own W_up,b_up": {f"W_up{i}", f"b_up{i}"}} for i in (0, 1)})
else:
    TARGETS = {f"scores{i}": {"q own": {f"W_q{i}", f"b_q{i}"}, "k own": {f"W_k{i}", f"b_k{i}"},
                              "q+k own": {f"W_q{i}", f"b_q{i}", f"W_k{i}", f"b_k{i}"},
                              "input (all but q,k)": "ALL-" + f"W_q{i},b_q{i},W_k{i},b_k{i}"} for i in (0, 1)}
    TARGETS.update({f"q{i}" if False else f"probs{i}": {"q+k own": {f"W_q{i}", f"b_q{i}", f"W_k{i}", f"b_k{i}"}}
                    for i in (0, 1)})


def rms(xs):
    v = torch.cat([x.reshape(-1) for x in xs]).double()
    v = v[torch.isfinite(v)]
    return float(v.pow(2).mean().sqrt())


res = {}   # (target, path) -> ratio -> list over seeds
for ratio in ratios:
    shape = Shape(base, V._ratios("width", ratio), {})
    T = V._positions(seq, V.ONE if hasattr(V, "ONE") else None, shape.ratios) if False else seq
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, shape)
        groups = _measuring_param_groups(model, 1e-3, V.BASE_EPS / seq, optimizer=ADAM, base_weight_decay=None,
                                         base_betas=BETAS)
        opt = EngineOptimizer(groups, record_damping=True)
        inputs = V._inputs(g, shape, batch, T)
        targets = torch.randint(0, V._classes(g, shape), (batch, T))
        opt.zero_grad()
        logits, _ = model(None, inputs=inputs)
        V.mean_loss(g, logits, targets, batch, shape.ratios).backward()
        P0 = {k: p.detach().clone() for k, p in model.params.items()}
        opt.step()
        P1 = {k: p.detach().clone() for k, p in model.params.items()}
        base_of = {k: k.rsplit("__", 1)[0] for k in P0}

        def run(stepped):
            with torch.no_grad():
                for k, p in model.params.items():
                    p.copy_(P1[k] if base_of[k] in stepped else P0[k])
                _, rec = model(None, record=True, inputs=inputs)
            return {n: [x.detach().clone() for x in xs] for n, xs in rec.items()}
        names = set(base_of.values())
        r0, r1 = run(set()), run(names)
        for tgt, paths in TARGETS.items():
            def delta(r):
                return [torch.where(torch.isinf(a) | torch.isinf(b), torch.zeros_like(a), a - b)
                        for a, b in zip(r[tgt], r0[tgt])]
            tot = delta(r1)
            res.setdefault((tgt, "TOTAL"), {}).setdefault(ratio, []).append(rms(tot))
            res.setdefault((tgt, "init fwd"), {}).setdefault(ratio, []).append(rms(r0[tgt]))
            parts = {}
            for pname, spec in paths.items():
                st = names - set(spec[4:].split(",")) if isinstance(spec, str) else spec
                parts[pname] = delta(run(st))
                res.setdefault((tgt, pname), {}).setdefault(ratio, []).append(rms(parts[pname]))
            ks = list(paths)
            if ks[0].startswith("own W_down") or ks[0] == "q own":
                own = parts[ks[0]] if ks[0].startswith("own W_down") else parts["q+k own"]
                inp = parts[[k for k in ks if k.startswith("input")][0]]
                cross = [t - o - i for t, o, i in zip(tot, own, inp)]
                res.setdefault((tgt, "cross=TOT-own-input"), {}).setdefault(ratio, []).append(rms(cross))
    print(f"ratio {ratio} done", flush=True)

xs = np.log2(ratios)
print(f"##### {name} seq {seq} batch {batch} seeds {seeds} ratios {ratios}")
print("sigma/mu:", {p: (str(s.sigma), str(s.mu)) for p, s in d.scales.items() if any(w in p for w in ("W_down", "W_up", "W_q", "W_k"))})
for (tgt, path), byr in res.items():
    per = np.array([byr[r] for r in ratios])      # ratio x seed
    sl = np.array([np.polyfit(xs, np.log2(per[:, s]), 1)[0] for s in range(per.shape[1])])
    se = sl.std(ddof=1) / np.sqrt(len(sl)) if len(sl) > 1 else float("nan")
    loc = [np.polyfit(xs[i:i + 2], np.log2(per[i:i + 2].mean(1)), 1)[0] for i in range(len(xs) - 1)]
    print(f"{tgt:9s} {path:30s} slope {sl.mean():+.3f}±{se:.3f}  local " + " ".join(f"{v:+.2f}" for v in loc)
          + "  rms " + " ".join(f"{per[i].mean():.3g}" for i in range(len(ratios))))
