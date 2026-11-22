"""Exact enumeration on the real engine: re-derive under every joint combination of the global assumption knobs that have
a written other value (`rules_data._vocabulary`), render, and tabulate per rendered coefficient which flips move it.
Read-only import of the engine; nothing here uses an LP model. Usage: flip_enum.py MODEL [max_knobs]"""
import sys, time, json, itertools, os
from dataclasses import replace
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch
torch.set_num_threads(1)
from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, rules_data
from tensor_engine.parameterization import COEFFICIENTS, UnitInit
from tensor_engine.solve import derive, resolve_assumptions
from experiments.release import arms

HERE = os.path.dirname(os.path.abspath(__file__))
KNOBS = ("activation_alignment", "gradient_scale", "value_independence", "depth_coherence", "capture_joint_law",
         "broadcast_means", "structures")


def base(model):
    if model == "mlp":
        from tensor_engine.model_zoo.models import mlp
        return derive_for(mlp(), ADAM)
    if model == "transformer":
        from tensor_engine.model_zoo.models import transformer
        return derive_for(transformer(), ADAM)
    if model == "deep_transformer":
        from tensor_engine.model_zoo.models import deep_transformer
        return derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    if model == "llama_dense":
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        cfg = replace(proxy_config("dense", seq=TRACE_SEQ), vocab=1024)      # vocab is not a traced axis (memory cap)
        return arms.derived(cfg)[1]
    raise SystemExit(model)


def alternative(d, knob):
    """(label, {field: value}) of the knob's first other value; `structures`: every parameter's structure jointly."""
    a = d.assumptions
    if knob == "structures":
        params = tuple(dict.fromkeys(op.param.name for op in d.graph.ops if op.param is not None))
        current = dict(a.structures)
        for alt in rules_data._vocabulary("update_alignment"):
            changed = tuple((p, alt) for p in params)
            if any(current.get(p, a.update_alignment) != alt for p in params):
                try:
                    replace(a, structures=changed)
                except ValueError:
                    continue
                return f"structures:all:{alt}", dict(structures=changed)
        return None
    for value, _ in rules_data._alternatives(a, knob):
        return f"{knob}:{value}", {knob: value}
    return None


_derived = {}


def render(d, source, assumptions, gauge):
    independent, init = d.derived_with
    try:
        if assumptions not in _derived:        # one re-derivation per world, rendered under both gauges
            try:
                _derived[assumptions] = derive(source, assumptions, independent, init, ADAM)
            except Exception as e:
                _derived[assumptions] = e
        dd = _derived[assumptions]
        if isinstance(dd, Exception):
            raise dd
        rules = parameterize(dd, ADAM, gauge, training=arms.engine_training(dd))
    except Exception as e:      # a refusal is an outcome: every coefficient moves
        return "REFUSED:" + type(e).__name__
    return {f"{name}.{c}": str(getattr(rule, c)) for name, rule in rules.items() for c in COEFFICIENTS}


def main(model, max_knobs):
    t0 = time.time()
    d = base(model)
    t_base = time.time() - t0
    knobs = {}
    for k in KNOBS:
        alt = alternative(d, k)
        if alt is None:
            continue
        if resolve_assumptions(d.graph, replace(d.assumptions, **alt[1])) == d.assumptions:
            print("no-op knob (resolves to the nominal assumptions):", alt[0], flush=True)
            continue
        knobs[k] = alt
    out = dict(model=model, base_seconds=round(t_base, 1), knobs={k: v[0] for k, v in knobs.items()}, gauges={})
    for gname, gauge in (("mup", MultiplierFree()), ("unit", UnitInit())):
        t = time.time()
        nominal = render(d, d.source, d.assumptions, gauge)
        single = {k: render(d, d.source, replace(d.assumptions, **knobs[k][1]), gauge) for k in knobs}
        moved1 = {k: (sorted(nominal) if isinstance(v, str) else sorted(c for c in nominal if v.get(c) != nominal[c]))
                  for k, v in single.items()}
        keep = list(knobs)
        if len(keep) > max_knobs:        # joint enumeration over the knobs whose single flip moves the most
            keep = sorted(keep, key=lambda k: -len(moved1[k]))[:max_knobs]
            keep = [k for k in knobs if k in keep]
        worlds = {}
        for combo in itertools.product((0, 1), repeat=len(keep)):
            on = tuple(k for k, bit in zip(keep, combo) if bit)
            fields = {}
            for k in on:
                fields.update(knobs[k][1])
            worlds[on] = nominal if not on else (single[on[0]] if len(on) == 1 else render(d, d.source, replace(d.assumptions, **fields), gauge))
        bad = {c: [] for c in nominal}
        refused = [on for on, v in worlds.items() if isinstance(v, str)]
        for on, v in worlds.items():
            for c in nominal:
                if isinstance(v, str) or v.get(c) != nominal[c]:
                    bad[c].append(frozenset(on))
        def supports(c):
            subsets = [frozenset(s) for r in range(len(keep) + 1) for s in itertools.combinations(keep, r)]
            ok = [R for R in subsets if all(R & b for b in bad[c])]
            return [sorted(R) for R in ok if not any(S < R for S in ok)]
        sup = {c: supports(c) for c in nominal}
        relevant = {k: sorted(c for c in nominal if any(k in R for R in sup[c])) for k in keep}
        joint_only = {k: sorted(set(relevant[k]) - set(moved1[k])) for k in keep}
        by_field = {f: dict(total=sum(1 for c in nominal if c.endswith("." + f)),
                            none=sum(1 for c in nominal if c.endswith("." + f) and sup[c] == [[]]),
                            **{k: sum(1 for c in relevant[k] if c.endswith("." + f)) for k in keep}) for f in COEFFICIENTS}
        out["gauges"][gname] = dict(
            coefficients=len(nominal), enumerated=keep, worlds=len(worlds), refused=[list(r) for r in refused],
            single_flip_moves={k: len(v) for k, v in moved1.items()}, in_some_minimal_support={k: len(v) for k, v in relevant.items()},
            joint_only={k: v for k, v in joint_only.items() if v}, depend_on_none=sum(1 for c in nominal if sup[c] == [[]]),
            non_unique_support=sum(1 for c in nominal if len(sup[c]) > 1), by_field=by_field, supports=sup,
            seconds=round(time.time() - t, 1))
        g = out["gauges"][gname]
        print(model, gname, "coefficients", g["coefficients"], "worlds", g["worlds"], "refused", len(refused), "single", g["single_flip_moves"],
              "in support", g["in_some_minimal_support"], "none", g["depend_on_none"], "joint-only", {k: len(v) for k, v in g["joint_only"].items()},
              "non-unique", g["non_unique_support"], g["seconds"], "s", flush=True)
    json.dump(out, open(os.path.join(HERE, "out", f"flip_{model}.json"), "w"), indent=1)


main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7)
