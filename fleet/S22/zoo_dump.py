"""Derive zoo models and dump coefficients, stated names and refusals as JSON (run once per core state).
usage: python zoo_dump.py OUT.json   (core state = whichever tensor_engine is first on sys.path)"""
import json
import sys
import traceback
import warnings

import tensor_engine
from tensor_engine import ADAM, MUON, SGD, CoreUnavailableWarning, core, derive_for, parameterize
from tensor_engine.model_zoo import models as M

ZOO = {
    "mlp2": lambda: M.mlp(2),
    "mlp3_tanh": lambda: M.mlp(3, "tanh", biases=False),
    "mlp_positions": M.mlp_with_positions,
    "transformer": M.transformer,
    "deep_transformer": M.deep_transformer,
    "completep": M.completep_transformer,
    "attention_block": M.attention_block,
    "cat_norm": M.cat_norm,
    "parallel_block": M.parallel_block,
    "dropout_mlp": M.dropout_mlp,
    "lookup_mlp": M.lookup_mlp,
    "prenorm_mlp_stack": M.prenorm_mlp_stack,
    "two_heads": M.two_heads,
    "tied_roundtrip": M.tied_roundtrip,
    "gpt": M.gpt,
    "copy_sum": M.copy_sum,
    "gated_residual": M.gated_residual,
    "hourglass": M.hourglass,
    "two_stage_stack": M.two_stage_stack,
    "prenorm_tanh_stack": lambda: M.prenorm_tanh_stack(1),
}
OPTS = {"ADAM": ADAM, "SGD": SGD, "MUON": MUON}


def refusal(e):
    return {"refused": f"{type(e).__name__}: {str(e)[:400]}"}


def one(build, opt):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            g = build()
        except Exception as e:
            return {"build": refusal(e)}
        try:
            d = derive_for(g, opt)
        except Exception as e:
            return {"derive": refusal(e), "warned": sum(w.category is CoreUnavailableWarning for w in caught)}
        out = {
            "warned": sum(w.category is CoreUnavailableWarning for w in caught),
            "params": {n: {k: str(getattr(p, k)) for k in
                           ("sigma", "mu", "grad", "structure", "grad_peak", "eps_gradient", "unproven", "proven_grad")}
                       for n, p in d.params.items()},
            "factors": {n: str(f) for n, f in d.factors.items()},
            "forward": {n: str(f) for n, f in d.forward.items()},
            "stated": sorted({s.name for s in d.stated}),
            "unavailable_stated": core.UNAVAILABLE in d.stated,
            "issues": list(d.issues),
            "unsettled": str(getattr(d, "unsettled", None)),
        }
        try:
            rules = parameterize(d, opt)
            out["rules"] = {n: {k: str(v) for k, v in vars(r).items()
                                if k in ("init", "multiplier", "lr", "eps", "weight_decay")} for n, r in rules.items()}
            out["rule_assumes"] = {n: sorted({getattr(s, "name", str(s)) for s in getattr(r, "assumes", ())})
                                   for n, r in rules.items()}
        except Exception as e:
            out["rules"] = refusal(e)
        return out


result = {"file": tensor_engine.__file__, "core": core.available()}
for name, build in ZOO.items():
    for oname, opt in OPTS.items():
        if oname == "MUON" and name not in ("mlp2", "transformer", "gpt", "lookup_mlp"):
            continue
        try:
            result[f"{name}/{oname}"] = one(build, opt)
        except Exception:
            result[f"{name}/{oname}"] = {"crash": traceback.format_exc()[-800:]}
        print(name, oname, list(result[f"{name}/{oname}"])[:2], flush=True)
json.dump(result, open(sys.argv[1], "w"), indent=1, sort_keys=True)
