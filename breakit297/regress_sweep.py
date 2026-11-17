"""Sweep: zoo models x optimizer presets x (batch, seq) x data law -> step_constants per-parameter numbers or the error.
Usage: PYTHONPATH=<tree> python regress_sweep.py OUT.json"""
import sys, json, inspect, importlib, pkgutil, itertools, traceback, math
import tensor_engine as te
print(te.__file__, file=sys.stderr)
from tensor_engine import *
from tensor_engine.calculus import Chain, Assignment, executed_transforms
from tensor_engine.assumptions import DataLaw
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tensor_engine.relative import started_matrices
from tensor_engine.update_norms import Balanced
from tensor_engine.dual import Dual
from tensor_engine.model_zoo import models as zoo
import torch
torch.manual_seed(0)

def optimizers():
    out = {}
    for m in pkgutil.walk_packages(te.__path__, 'tensor_engine.'):
        if 'claims' in m.name or m.name.startswith('tensor_engine.tp'): continue
        try: mod = importlib.import_module(m.name)
        except Exception: continue
        for k, v in vars(mod).items():
            if isinstance(v, (Chain, Assignment)) and k.isupper() and not k.startswith('_'):
                out.setdefault(v.name, v)
    keep = {"adam_factored", "adam_mini_rows", "adam_mini_columns", "balanced", "sign_muon_entry_moment_rms",
            "muon_rows_moment_rms", "adam_factored_clipped", "mars_muon", "adam_trust", "adam_factored_clipped_relative"}
    for t in executed_transforms():
        if t.name in keep:
            out.setdefault("exec:" + t.name, Chain(t, "x_" + t.name))
    for tau in (0.0, 0.9):
        for it in (1, 11):
            out[f"balanced_tau{tau}_it{it}"] = Chain(Balanced(tau=tau, iterations=it))
    out["balanced_side_out"] = Chain(Balanced(side="out"))
    out["lamb_started"] = started_matrices(LAMB)
    out["lars_started"] = started_matrices(LARS)
    return out

def models():
    out = {}
    for n in ["mlp", "mlp_with_positions", "transformer", "deep_transformer", "completep_transformer", "attention_block",
              "hdit_graph", "cat_norm", "parallel_block", "dropout_mlp", "lookup_mlp", "prenorm_mlp_stack", "two_heads",
              "tied_roundtrip", "gpt", "multi_stream", "gated_residual", "hourglass", "readout_into_stack",
              "two_stage_stack", "prenorm_attention_block", "copy_sum"]:
        f = getattr(zoo, n, None)
        if f is None: continue
        try: out[n] = f()
        except Exception as e: out[n] = e
    for n, f in [("deep_modern", lambda: zoo.deep_transformer(modern=True)), ("transformer_glu", lambda: zoo.transformer(glu=True)),
                 ("transformer_qknorm", lambda: zoo.transformer(qk_norm=True)), ("mlp_tanh_nobias", lambda: zoo.mlp(act="tanh", biases=False)),
                 ("mlp3", lambda: zoo.mlp(depth=3)), ("lookup_tied", lambda: zoo.lookup_mlp(tied=True)),
                 ("lookup_pos", lambda: zoo.lookup_mlp(positions=True)), ("moe", lambda: zoo.topk_moe(True)),
                 ("moe_norm", lambda: zoo.topk_moe(False, normalize=True, top=2))]:
        try: out[n] = f()
        except Exception as e: out[n] = e
    return out

def base_of(g):
    dims = {d.name for t in g.tensors.values() for d in t.dims}
    sizes = {"heads": 2, "head_dim": 4, "vocab": 8, "ctx": 4}
    return {d: sizes.get(d, 8) for d in dims}

SKEW = tuple(float(x) for x in (lambda p: p / p.sum())(__import__("numpy").arange(1, 9, dtype=float) ** -1.0))
def data_laws(vocab):
    import numpy as np
    p = np.arange(1, vocab + 1, dtype=float) ** -1.0; p /= p.sum()
    p = [float(x) for x in p]; p[-1] = 1.0 - math.fsum(p[:-1])
    return {"uniform": None, "skewed": DataLaw(targets=tuple(p))}

def ser(r):
    out = {}
    for (name, layer), s in r.params.items():
        rs = s.response
        out[f"{name}#{layer}"] = dict(transform=s.transform, gain=rs.gain, fro=rs.fro, shared=getattr(rs, "shared", None),
                                      action_ratio=s.action_ratio, lr=s.lr)
    return out, sorted(str(x.name if hasattr(x, "name") else x) for x in r.stated)

def run(mname, g, oname, o, bs, dname):
    try:
        base = base_of(g)
        d = derive_for(g, o, init_independent_of=("depth",))
        rules = parameterize(d, o)
        torch.manual_seed(0)
        model = GraphModel(g, d, rules, Shape(base, _ratios_of({"width": 1.0}), {"stream": 2}))
        data = data_laws(base.get("vocab", 8))[dname]
        r = step_constants(model, o, batch=bs[0], seq_len=bs[1], data=data, betas=DEFAULT_BETAS)
        params, stated = ser(r)
        return dict(ok=True, params=params, stated=stated)
    except BaseException as e:
        return dict(ok=False, err=type(e).__name__, msg=str(e)[:400])

if __name__ == "__main__":
    out_path = sys.argv[1]
    only = sys.argv[2:] 
    M, O = models(), optimizers()
    res = {}
    for mname, g in M.items():
        if isinstance(g, Exception):
            res[f"{mname}|*"] = dict(ok=False, err="BUILD", msg=str(g)[:200]); continue
        for oname, o in O.items():
            for bs, dname in (((1, 1), "uniform"), ((2, 4), "uniform"), ((2, 4), "skewed")):
                if True:
                    key = f"{mname}|{oname}|b{bs[0]}s{bs[1]}|{dname}"
                    res[key] = run(mname, g, oname, o, bs, dname)
        print(mname, "done", file=sys.stderr, flush=True)
        json.dump(res, open(out_path, "w"))
    json.dump(res, open(out_path, "w"))
    print("DONE", len(res), file=sys.stderr)
