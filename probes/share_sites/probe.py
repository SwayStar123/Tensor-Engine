"""Diagnostic probe (no engine change): which evaluation in `provenance.built_parts` raises ScaleTooComplex for the capped
uses of task 131's routed Llama, and the router's non-converging residual-stream-gradient step.

usage: python probes/share_sites/probe.py <llama.py of origin/cl-131-demos> [granularity ...]
Everything is monkeypatched here; nothing in tensor_engine is edited."""
import importlib.util
import re
import sys
import time
import traceback

import torch

from tensor_engine import ADAM, derive_for, exponents, provenance, solve
from tensor_engine.frontend import trace

spec = importlib.util.spec_from_file_location("llama131", sys.argv[1])
llama131 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llama131)

EVENTS = []          # in order: site raises, uses' end markers
NORMAL_RAISES = {}   # id(exception) -> where `exponents.normal` raised it
UNSETTLE = []        # every full `_EvalContext.unsettle` message


def frames(limit=14):
    return [f"{f.filename.split('Tensor-Engine/')[-1]}:{f.lineno} {f.name}" for f in traceback.extract_stack()[:-2]
            if "tensor_engine" in f.filename][-limit:]


_normal = exponents.normal


def normal(groups):
    try:
        return _normal(groups)
    except exponents.ScaleTooComplex as error:
        gs = [tuple(g) for g in groups]
        NORMAL_RAISES.setdefault(id(error), {
            "error": error, "n_groups_in": len(gs), "n_monos_in": sum(len(g) for g in gs),
            "budget": exponents._BUDGET.get(),
            "stack": frames(),      # innermost last: the operation that formed the oversized scale
        })
        raise


exponents.normal = normal


def site(name, fn, owner):
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except exponents.ScaleTooComplex as error:
            EVENTS.append({"site": name, "message": str(error), "budget": exponents._BUDGET.get(),
                           "seeded": kwargs.get("seeds") is not None or len(args) > 5 and args[5] is not None,
                           "stack": frames(), "normal": NORMAL_RAISES.get(id(error))})
            raise
    setattr(owner, fn.__name__, wrapped)


site("(1) solve._backward (seeded)", solve._backward, solve)
site("(2) solve._sweep", solve._sweep, solve)
site("(3) _built_through_opposite_uses", provenance._built_through_opposite_uses, provenance)

_unsettle = solve._EvalContext.unsettle


def unsettle(self, why):
    UNSETTLE.append(why)
    return _unsettle(self, why)


solve._EvalContext.unsettle = unsettle

BYPASSED = []       # DIAGNOSTIC BYPASS: derive_for on this branch raises here for g=1 and g=4 (also with no probe patches)
_verify = solve._verify_sampled_rules


def verify(derivation, certificates):
    try:
        _verify(derivation, certificates)
    except solve.CertificateValidationError as error:
        BYPASSED.append(str(error))


solve._verify_sampled_rules = verify
_verify_grad = solve._verify_gradients


def verify_gradients(derivation, certificates):
    try:
        _verify_grad(derivation, certificates)
    except solve.CertificateValidationError as error:
        BYPASSED.append(str(error))


solve._verify_gradients = verify_gradients

_BuiltPart = provenance.BuiltPart


def built_part(*args, **kwargs):
    part = _BuiltPart(*args, **kwargs)
    EVENTS.append({"use_done": part.use, "param": part.param, "capped": part.capped})
    return part


provenance.BuiltPart = built_part

for g in (int(a) for a in sys.argv[2:]) or (1, 4):
    EVENTS.clear()
    NORMAL_RAISES.clear()
    UNSETTLE.clear()
    print(f"\n================ granularity {g} ================", flush=True)
    start = time.time()
    traced = trace(lambda width, depth, granularity=g: llama131.Llama(width, depth, 64, 32, 8, True, "attention",
                                                                       granularity=granularity),
                   lambda model: (torch.randint(0, 64, (8, 32)),), None, {"idx": "BT"},
                   axes={"width": [32, 64], "depth": [1, 2], "granularity": [1, 2]},
                   scale_bases={"batch": 4, "tokens": 256})
    BYPASSED.clear()
    d = derive_for(traced.graph, ADAM)
    print("sampled-rule CertificateValidationErrors swallowed by the probe:", BYPASSED)
    wall = time.time() - start
    print(f"wall time (trace + derive_for): {wall:.1f} s")
    print("unresolved:", d.unresolved)
    print("issues:", d.issues)
    print("capped_shares:", d.capped_shares)
    print("joint_optimality_unchecked:", d.joint_optimality_unchecked)

    print("\n--- (1) sites that raised ScaleTooComplex, per use (events before each use's marker) ---")
    pending = []
    for e in EVENTS:
        if "use_done" not in e:
            pending.append(e)
            continue
        print(f"\nuse {e['use_done']} (param {e['param']}); capped={e['capped']}")
        for p in pending:
            print(f"  RAISED at site {p['site']} (budget {p['budget']}, seeded={p['seeded']}): {p['message']}")
            print("    traceback through the engine (outer -> inner):")
            for f in p["stack"]:
                print("      " + f)
            n = p["normal"]
            if n:
                m = re.search(r"of (\d+) monomials", n["message"] if "message" in n else str(n["error"]))
                print(f"    offending scale: {n['error']}; the operation's input had {n['n_groups_in']} groups / "
                      f"{n['n_monos_in']} monomials; formed in (outer -> inner, last = the sum/max/min/neg op):")
                for f in n["stack"]:
                    print("      " + f)
        pending = []

    print("\n--- (2) every unsettle message with 'residual stream gradients change by' (full, unelided) ---")
    for u in UNSETTLE:
        if "residual stream gradients change by" in u:
            print(u, "\n")
