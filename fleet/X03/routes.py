"""F200-X03: every public route to coefficients agrees, cold or warm, in either call order.

  python fleet/X03/routes.py one NAME          # cold fingerprint of one model (fresh process), JSON on stdout
  python fleet/X03/routes.py order NAME...     # fingerprints of the models derived in that order, then again (warm)
  python fleet/X03/routes.py all               # drives the above in subprocesses and prints every mismatch
"""
import hashlib
import json
import subprocess
import sys
import time
import warnings

import torch

import tensor_engine as te
from tensor_engine import (ADAM, EngineOptimizer, coefficient_premises, derive, derive_for, export_rules,
                           factor_branches, format_stated, format_table, load_rules, parameterize, trace)
from tensor_engine import codegen
from tensor_engine.model_zoo import models as zoo
from tensor_engine.model_zoo import torch_models as tz
from tensor_engine.parameterization import COEFFICIENTS

TOKENS = lambda m: (torch.randint(0, 64, (2, 8)),)  # noqa: E731
BASE = dict(base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99))

# name -> (traced builder | None, graph builder | None, target model builder, target scale)
TORCH = {
    "t_mlp": (lambda: trace(tz.MLP, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"}),
              lambda: tz.MLP(128), {"width": 128}),
    "t_gpt": (lambda: trace(lambda width, depth: tz.GPT(width, n_layer=depth), TOKENS, None, {"idx": "BT"},
                            axes={"width": (32, 64), "depth": (1, 2)}),
              lambda: tz.GPT(128, n_layer=3), {"width": 128, "depth": 3}),
    "t_llama": (lambda: trace(lambda width, depth: tz.Llama(width, n_layer=depth, block_size=8), TOKENS, None,
                              {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)}),
                lambda: tz.Llama(128, n_layer=3, block_size=8), {"width": 128, "depth": 3}),
    "t_cnn": (lambda: trace(tz.CNN, lambda m: (torch.randn(4, 3, 8, 8),), (8, 16), {"x": "BCHW"}),
              lambda: tz.CNN(32), {"width": 32}),
}
GRAPH = {
    "g_deep_transformer": zoo.deep_transformer,
    "g_hdit": zoo.hdit_graph,
    "g_multi_stream": zoo.multi_stream,
    "g_topk_moe": lambda: zoo.topk_moe(True),
}
NAMES = [*TORCH, *GRAPH]


def _groups(groups):
    """Every scalar a group hands the optimizer, by parameter order (tensors dropped)."""
    out = []
    for g in groups:
        out.append({k: repr(v) for k, v in sorted(g.items()) if k != "params"})
    return out


def _try(f):
    try:
        return f()
    except Exception as error:      # a refusal is a route's answer too: compared like a value
        return f"RAISED {type(error).__name__}: {str(error)[:300]}"


def fingerprint(name, built=None):
    """Each route's coefficients and premises for one model, as comparable text."""
    out, timing = {}, {}
    start = time.time()
    traced = built if built is not None else (TORCH[name][0]() if name in TORCH else None)
    graph = traced.graph if traced is not None else GRAPH[name]()
    timing["trace"] = time.time() - start
    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d = derive_for(graph, ADAM)
    out["warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught})
    timing["derive_for"] = time.time() - start
    rules = parameterize(d, ADAM)
    premises = coefficient_premises(d)
    # route 1: derive_for + parameterize
    out["table"] = format_table(rules)
    out["rules"] = {n: {c: repr(getattr(r, c)) for c in COEFFICIENTS} for n, r in rules.items()}
    out["rule_assumes"] = {n: sorted(repr(s) for s in r.assumes) for n, r in rules.items()}
    out["rule_qualified"] = {n: [repr(s) for s in r.qualified_by] for n, r in rules.items()}
    out["stated"] = format_stated(d.stated)
    out["stated_order"] = [repr(s) for s in d.stated]
    out["conventions"] = format_stated(d.conventions)
    out["premises"] = {n: [repr(s) for s in v] for n, v in premises.items()}
    out["factors"] = {n: repr(v) for n, v in d.factors.items()}
    out["branches"] = _try(lambda: {n: repr(v) for n, v in factor_branches(d).items()})
    out["issues"] = [str(i) for i in d.issues]
    # route 2: a second parameterize of the same derivation (warm rule memo)
    out["parameterize_again"] = format_table(parameterize(d, ADAM))
    out["parameterize_again_equal"] = parameterize(d, ADAM) == rules
    # route 3: derive(graph, optimizer=ADAM) + parameterize
    start = time.time()
    out["derive_route"] = _try(lambda: _derive_route(graph))
    timing["derive"] = time.time() - start
    # route 4: rules_data JSON
    sizes = traced.bases if traced is not None else {a: 16 for a in _axes(rules, d)}
    document = _try(lambda: export_rules(d, rules, optimizer=ADAM, base_sizes=sizes))
    if isinstance(document, str):
        out["json"] = document
    else:
        text = json.dumps(document, sort_keys=True)
        out["json"] = text
        loaded = load_rules(json.loads(text))
        out["json_table"] = format_table(loaded.rules)
        out["json_rules"] = {n: {c: repr(getattr(r, c)) for c in COEFFICIENTS} for n, r in loaded.rules.items()}
        out["json_rules_equal"] = sorted(n for n in rules if loaded.rules.get(n) != rules[n])
        out["json_rule_assumes"] = {n: sorted(repr(s) for s in r.assumes) for n, r in loaded.rules.items()}
        out["json_rule_qualified"] = {n: [repr(s) for s in r.qualified_by] for n, r in loaded.rules.items()}
        out["json_premises"] = {n: [repr(s) for s in v] for n, v in loaded.premises.items()}
        out["json_stated"] = format_stated(loaded.derivation_rests_on)
        out["json_conventions"] = format_stated(loaded.derivation_conventions)
        out["json_factors"] = {n: repr(v) for n, v in loaded.factors.items()}
    # route 5: setup (param_groups, codegen.generate, EngineOptimizer), from the rendered and the loaded rules
    if traced is not None:
        _, target, scale = TORCH[name]
        out["setup"] = _try(lambda: _setup(traced, target, scale, rules, d.factors, factor_branches(d), premises, d))
        if not isinstance(document, str):
            out["setup_loaded"] = _try(lambda: _setup(traced, target, scale, loaded.rules, loaded.factors,
                                                      loaded.factor_branches, loaded.premises, None))
    out["_timing"] = timing
    return out


def _axes(rules, d):
    from tensor_engine.rules_data import _axes as axes_of
    used = {a for r in rules.values() for c in COEFFICIENTS for a in axes_of(getattr(r, c))}
    used |= {a for r in rules.values() for a in r.exposure.scale.axes}
    used |= {a for s, _ in d.numeric_scales.values() for a in s.axes}
    used |= {a for f in d.factors.values() for a in axes_of(f)}
    used |= {a for limit in d.ray_limits for a in limit.growth.axes}
    return sorted(used)


def _derive_route(graph):
    d = derive(graph, optimizer=ADAM)
    rules = parameterize(d, ADAM)
    return {"table": format_table(rules),
            "rules": {n: {c: repr(getattr(r, c)) for c in COEFFICIENTS} for n, r in rules.items()},
            "stated": format_stated(d.stated),
            "premises": {n: [repr(s) for s in v] for n, v in coefficient_premises(d).items()}}


def _setup(traced, target, scale, rules, factors, branches, premises, derivation):
    out = {}
    torch.manual_seed(0)
    model = target()
    traced.apply_multipliers(model, rules, scale, factors=factors, branches=branches)
    plan = traced.init_(model, rules, scale)
    out["init"] = repr(plan)
    groups = traced.param_groups(model, rules, scale, optimizer=ADAM, reference=traced.bases, **BASE)
    out["groups"] = _groups(groups)
    optimizer = EngineOptimizer(groups)
    out["engine_groups"] = _groups(optimizer.param_groups)
    stock = _try(lambda: _groups(traced.param_groups(model, rules, scale, reference=traced.bases, stock=True,
                                                     **BASE)))
    out["stock_groups"] = stock
    torch.manual_seed(0)
    fresh = target()
    generated = _try(lambda: codegen.generate(traced, fresh, rules, scale, factors=factors, branches=branches,
                                              premises=premises, reference=traced.bases, derivation=derivation,
                                              **BASE))
    if isinstance(generated, str):
        out["generated"] = generated
    else:
        out["generated_groups"] = [{k: repr(v) for k, v in sorted(g.items())} for g in generated.groups]
        out["generated_init"] = repr(generated.init)
        out["generated_factors"] = repr(sorted(generated.factors.items()))
        out["generated_multipliers"] = repr(sorted(generated.multipliers.items()))
        out["generated_qualified"] = repr(sorted(generated.qualified_by.items()))
        out["generated_stated"] = format_stated(generated.stated)
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def differences(a, b, path=""):
    """Paths at which two fingerprints differ (timings aside)."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = []
        for key in sorted(set(a) | set(b)):
            if key == "_timing":
                continue
            found += differences(a.get(key), b.get(key), f"{path}/{key}")
        return found
    return [] if a == b else [path]


def run(args):
    done = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{args}: {done.stderr[-3000:]}")
    return json.loads(done.stdout.splitlines()[-1])


if __name__ == "__main__":
    mode, names = sys.argv[1], sys.argv[2:]
    if mode == "one":
        print(json.dumps(fingerprint(names[0])))
    elif mode == "order":     # first pass in the order given, then a second pass (warm), then a shared trace re-derived
        first = {n: fingerprint(n) for n in names}
        second = {n: fingerprint(n) for n in names}
        print(json.dumps({"first": first, "second": second}))
