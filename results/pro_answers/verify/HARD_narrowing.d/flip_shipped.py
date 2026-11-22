"""Knob flips on Llama dense through the SHIPPED path (arms._cached_engine: trace -> derive_for -> parameterize), at the
configured vocabulary. Per world: rendered coefficients in both gauges, and what else in the derivation changed."""
import sys, os, json, time, itertools
from dataclasses import replace
sys.path.insert(0, os.environ.get("ENGINE", "/home/user/v43"))
import torch
torch.set_num_threads(2)
from tensor_engine import ADAM, Assumptions, MultiplierFree, derive_for, parameterize, rules_data, trace
from tensor_engine.parameterization import COEFFICIENTS, UnitInit
from experiments.demos.predictions import TRACE_SEQ, proxy_config
from experiments.release import arms

variant = sys.argv[1] if len(sys.argv) > 1 else "dense"
KNOBS = ("activation_alignment", "gradient_scale", "value_independence", "depth_coherence", "capture_joint_law",
         "broadcast_means", "update_alignment")
cfg = proxy_config(variant, seq=TRACE_SEQ)
key = arms._engine_key(cfg)
builder, example = arms._builders(key)
batch, tokens = key[8]
traced = trace(builder, example, None, {"idx": "BT"}, axes=dict(key[7]), scale_bases={"batch": batch, "tokens": tokens})
GAUGES = (("mup", MultiplierFree()), ("unit", UnitInit()))


def world(a):
    t = time.time()
    try:
        d = derive_for(traced.graph, ADAM, a)
        out = {g: {f"{n}.{c}": str(getattr(r, c)) for n, r in
                   parameterize(d, ADAM, gauge, training=arms.engine_training(d)).items() for c in COEFFICIENTS}
               for g, gauge in GAUGES}
    except Exception as e:
        return dict(refused=f"{type(e).__name__}: {str(e)[:200]}", seconds=round(time.time() - t, 1))
    return dict(coeffs=out, resolved=repr(d.assumptions), stated=sorted({s.name for s in d.stated}),
                forward={k: str(v) for k, v in d.forward.items()}, delta={k: str(v) for k, v in d.delta.items()},
                grad={k: str(v) for k, v in d.grad.items()},
                sigma_mu={n: (str(p.sigma), str(p.mu)) for n, p in d.params.items()},
                seconds=round(time.time() - t, 1))


def diff(a, b):
    return sum(1 for k in a if b.get(k) != a[k])

nominal = world(Assumptions())
shipped = arms.derived(cfg)[2]
shipped_r = {f"{n}.{c}": str(getattr(r, c)) for n, r in shipped.items() for c in COEFFICIENTS}
res = dict(variant=variant, vocab=cfg.vocab, coefficients=len(nominal["coeffs"]["mup"]),
           nominal_equals_shipped_rules=nominal["coeffs"]["mup"] == shipped_r, nominal_seconds=nominal["seconds"], worlds={})
print("vocab", cfg.vocab, "coefficients", res["coefficients"], "nominal == arms.derived rules:",
      res["nominal_equals_shipped_rules"], nominal["seconds"], "s", flush=True)


def report(label, w):
    if "refused" in w:
        r = dict(refused=w["refused"])
    else:
        r = dict(moved={g: diff(nominal["coeffs"][g], w["coeffs"][g]) for g, _ in GAUGES},
                 resolved_changed=w["resolved"] != nominal["resolved"],
                 stated_added=sorted(set(w["stated"]) - set(nominal["stated"])),
                 stated_removed=sorted(set(nominal["stated"]) - set(w["stated"])),
                 forward=diff(nominal["forward"], w["forward"]), delta=diff(nominal["delta"], w["delta"]),
                 grad=diff(nominal["grad"], w["grad"]), sigma_mu=diff(nominal["sigma_mu"], w["sigma_mu"]),
                 moved_names=sorted(k for k in nominal["coeffs"]["mup"] if w["coeffs"]["mup"].get(k) != nominal["coeffs"]["mup"][k])[:40])
    r["seconds"] = w["seconds"]
    res["worlds"][label] = r
    print(label, {k: v for k, v in r.items() if k != "moved_names"}, flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"flip_shipped_{variant}.json"), "w"), indent=1)

first = {}
for knob in KNOBS:
    for i, (value, changed) in enumerate(rules_data._alternatives(Assumptions(), knob)):
        if i == 0:
            first[knob] = {knob: value}
        report(f"{knob}={value}", world(changed))
keep = [k for k in KNOBS if k in first]
for r in range(2, len(keep) + 1):
    for combo in itertools.combinations(keep, r):
        fields = {}
        for k in combo:
            fields.update(first[k])
        try:
            a = replace(Assumptions(), **fields)
        except ValueError as e:
            print("+".join(combo), "invalid", e)
            continue
        report("+".join(combo), world(a))
print("DONE worlds", len(res["worlds"]) + 1)
