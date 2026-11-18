"""The engine arm of the ratio test's variants, with per-group base constants from the engine's first-step kappa.

As `experiments/release/arms.py` (cl-131-demos): trace -> `derive_for(graph, ADAM)` -> `parameterize(..., MultiplierFree(),
training=arms.engine_training)`; the model gets `traced.init_` and `traced.apply_multipliers` at the target scale and one
AdamW group per parameter from `traced.param_groups`: lr = base x rule.lr(ratios) (`torch_bridge.param_groups`).
Here the base differs per group: c_g = D / kappa_g ("kappa") or D ("rules"). kappa_g is
`StepConstants.function_space({g})["aligned"]` (`KAPPA_AT_INIT`): the group's first-step output change along -dL/df per
unit BASE lr (its `ParamStep.lr` is rule.lr(ratios)), so c_g kappa_g = D is the same output step for every group.
kappa is read on the engine-init `GraphModel` with the base init std the trace recorded (as `min_width` builds it), so it
describes the model `build` trains; `architecture_part.graph_model` leaves base_std unset (CLT base gains): `kappas(...,
traced_std=False)` gives that reading.

Each family is traced with a width axis (base 128, as arms.py's `trace_axes`), so dense_w32 / gdn_w32 are their family's
rules at width 32 (ratio 1/4). Batch and tokens are carried at the run's values (ratios 1).

    PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare> python engine_arm.py    # the table and the sanity steps
"""
import contextlib
import functools
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import demo_common as dc  # noqa: E402

from experiments.models import llama  # noqa: E402
from experiments.release import arms  # noqa: E402
from tensor_engine import ADAM, derive_for, parameterize, trace, MultiplierFree, Undetermined  # noqa: E402
from tensor_engine.assumptions import KAPPA_AT_INIT  # noqa: E402
from tensor_engine.errors import FirstStepRefused  # noqa: E402
from tensor_engine.parameterization import Status  # noqa: E402
from tensor_engine.step_constants import step_constants  # noqa: E402
from tensor_engine.torch_model import GraphModel, Shape  # noqa: E402

CACHE = os.path.join(HERE, "cache")
TABLE = os.path.join(HERE, "results", "engine_table.json")
BASE_WIDTH = 128
TRACE_WIDTHS = (BASE_WIDTH, 2 * BASE_WIDTH)
TOKENS = dc.STEPS * dc.BATCH * dc.SEQ
SCALE_BASES = {"batch": dc.BATCH, "tokens": TOKENS}      # the run's own values: batch / duration ratios are 1
BASE_EPS = 1e-8                                         # the engine arm's base eps (arms: cfg.eps), scaled by rule.eps
REFERENCE = "dense"


def family(variant):
    """The traced variant whose graph ``variant`` is at another width: its spec without the width."""
    s = {k: v for k, v in common.VARIANTS[variant].items() if k != "width"}
    return next(name for name, other in common.VARIANTS.items() if other == s)


def scale(variant):
    return {"width": common.spec(variant)["width"], **SCALE_BASES}


def _builder(name):
    """``common.make_model``'s variant at any width (reference path), for the trace."""
    s = common.spec(name)

    def build(width):
        swiglu = type("SwiGLUx", (common.WideSwiGLU,), {"mult": s["ffn"]}) if s["ffn"] != 1 else llama.SwiGLU
        with common._patched(DECAY_BIAS=s["decay_bias"], SwiGLU=swiglu):
            model = llama.Llama(width, dc.DEPTH, dc.VOCAB, dc.SEQ, head_dim=dc.HEAD_DIM, qk_norm=s["qk_norm"],
                                mixers=s["mixers"], fast=False)
        if s["res"] != 1.0:
            cls = type("Block", (common.ScaledBlock,), {"res": s["res"]})
            for block in model.blocks:
                block.__class__ = cls
        if s["out"] != 1.0:
            model.__class__ = type("Llama", (common.ScaledLlama,), {"out_mult": s["out"]})
        return model
    return build


@contextlib.contextmanager
def _torch_sdpa():
    """torch's SDPA for the trace: demo_common's math SDPA (the same function) does not FX-trace, and the frontend
    lowers torch's."""
    patched = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = torch._C._nn.scaled_dot_product_attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = patched


@functools.lru_cache(maxsize=None)
def engine(name):
    """(traced, derivation, rules) of a family as arms.`_cached_engine` derives them, issues included (a few seconds)."""
    with torch.random.fork_rng(devices=[]), _torch_sdpa():
        traced = trace(_builder(name), lambda model: (torch.randint(0, dc.VOCAB, (dc.BATCH, dc.SEQ)),), None,
                       {"idx": "BT"}, axes={"width": TRACE_WIDTHS}, scale_bases=SCALE_BASES)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM, MultiplierFree(),
                                            training=arms.engine_training(traced, derivation))


def refusal(name):
    """Why arms.`engine` would refuse the family (an unresolved issue or an undetermined coefficient), or None."""
    _, derivation, rules = engine(name)
    if derivation.unresolved:
        return f"engine derivation issues: {derivation.unresolved}"
    for param, rule in rules.items():
        for coefficient in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"):
            if isinstance(getattr(rule, coefficient), Undetermined):
                return f"{param}: {coefficient} is undetermined: {getattr(rule, coefficient).reason}"
    return None


def graph_model(variant, traced_std=True):
    traced, derivation, rules = engine(family(variant))
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    shape = Shape(base, traced.ratios(scale(variant)), dict(traced.graph.base_depths))
    base_std = {n: v for n, (kind, v) in traced.base_init.items() if kind == "normal"} if traced_std else None
    return GraphModel(traced.graph, derivation, rules, shape, base_std)


def _first_step(variant, traced_std):
    """The variant's `StepConstants` at the run's first step (uniform tokens, `DataLaw()`), or the refusal's text."""
    try:
        return step_constants(graph_model(variant, traced_std), ADAM, betas=dc.BETAS, batch=dc.BATCH, seq_len=dc.SEQ)
    except FirstStepRefused as error:
        return f"first-step constants refused: {error}"


def _engine_commit():
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(arms.__file__)))
    return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


@functools.lru_cache(maxsize=None)
def readings(variant, traced_std=True):
    """{"kappa": {stepped group: kappa or why undetermined}, "stated", "global" (`function_space` of every group at one
    base, or None), "seconds"}; cached as JSON under cache/ per engine commit (the first step takes ~20 s)."""
    path = os.path.join(CACHE, f"first_step_{variant}_{'traced' if traced_std else 'clt'}_std.json")
    commit = _engine_commit()
    if os.path.exists(path):
        with open(path) as f:
            found = json.load(f)
        if found["commit"] == commit:
            return found
    start = time.time()
    constants = _first_step(variant, traced_std)
    _, _, rules = engine(family(variant))
    stepped = [name for name, rule in rules.items() if rule.status is Status.STEPPED]
    if isinstance(constants, str):
        out = {"kappa": dict.fromkeys(stepped, constants), "stated": [[KAPPA_AT_INIT.name, KAPPA_AT_INIT.statement]],
               "global": None}
    else:
        have = {name for name, _ in constants.params}
        whole = constants.function_space()
        out = {"kappa": {name: constants.function_space({name})["aligned"] if name in have
                         else "no first step at init (zero gradient there, or not stepped)" for name in stepped},
               "stated": [[s.name, s.statement] for s in dict.fromkeys((KAPPA_AT_INIT, *constants.stated))],
               "global": {k: whole[k] for k in ("gain", "aligned", "rms", "curvature", "greedy")}}
    out.update(seconds=round(time.time() - start, 1), commit=commit)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def kappas(variant, traced_std=True):
    """{stepped engine group: kappa (float) or why it is undetermined}."""
    return readings(variant, traced_std)["kappa"]


def lr_factors(variant):
    """{stepped engine group: rule.lr at the variant's ratios} (the lr per unit base constant)."""
    traced, _, rules = engine(family(variant))
    ratios = traced.ratios(scale(variant))
    return {name: rule.lr.value(ratios) if not isinstance(rule.lr, Undetermined) else rule.lr.reason
            for name, rule in rules.items() if rule.status is Status.STEPPED}


def constants(variant, D, mode):
    """{engine group: c_g}: D / kappa_g ("kappa") or D ("rules")."""
    if mode == "rules":
        return dict.fromkeys(lr_factors(variant), D)
    if mode != "kappa":
        raise ValueError(f"mode must be 'kappa' or 'rules', got {mode!r}")
    found = kappas(variant)
    bad = {g: k for g, k in found.items() if not isinstance(k, float) or not math.isfinite(k) or k <= 0}
    if bad:
        raise ValueError(f"{variant}: kappa undetermined for {sorted(bad)}: {next(iter(bad.values()))}")
    return {g: D / k for g, k in found.items()}


def build(variant, seed, D, mode, fast=True):
    """(model, AdamW param groups): ``common.make_model`` with the engine arm's init and multipliers at the variant's
    scale, one group per parameter with lr = c_g x rule.lr(ratios), betas and eps rendered by the rules from (0.9, 0.95)
    and 1e-8, weight decay 0.1 x rule.weight_decay (0 where none)."""
    name = family(variant)
    why = refusal(name)
    if why:
        raise arms.EngineRefusal(why)
    c = constants(variant, D, mode)
    traced, derivation, rules = engine(name)
    model = common.make_model(variant, seed, fast=fast)
    at = scale(variant)
    traced.init_(model, rules, at)
    traced.apply_multipliers(model, rules, at, factors=derivation.factors)
    groups = traced.param_groups(model, rules, at, 1.0, BASE_EPS, base_weight_decay=common.WD, base_betas=common.BETAS)
    arms._require_adamw_executes_rules(rules, model, groups)
    for group in groups:
        group["engine"] = traced.engine_name(group["name"])
        group["lr"] *= c[group["engine"]]
    ids = [id(p) for group in groups for p in group["params"]]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != trainable:
        raise RuntimeError(f"{variant}: groups do not hold every trainable parameter exactly once")
    return model, groups


def _number(x):
    return x if isinstance(x, str) else float(f"{x:.6g}")


def table():
    """{variant: its engine arm's refusal, per stepped group the lr rule factor, kappa (traced and CLT base std) and the
    kappa-mode relative lr; the global readings; what kappa rests on}."""
    out = {}
    for variant in common.VARIANTS:
        name = family(variant)
        start = time.time()
        engine(name)
        traced_seconds = time.time() - start
        found, clt, factors = readings(variant), readings(variant, traced_std=False), lr_factors(variant)
        out[variant] = {
            "family": name, "width": common.spec(variant)["width"], "engine_arm_refusal": refusal(name),
            "groups": {g: {"lr_factor": _number(factors[g]), "kappa": _number(found["kappa"][g]),
                           "kappa_clt_std": _number(clt["kappa"][g])} for g in factors},
            "global": found["global"] and {k: _number(v) for k, v in found["global"].items()},
            "stated": [n for n, _ in found["stated"]], "stated_text": dict(found["stated"]),
            "seconds": {"trace_and_derive": round(traced_seconds, 1), "first_step": found["seconds"],
                        "first_step_clt_std": clt["seconds"]}}
    ref = out[REFERENCE]
    tok = ref["groups"]["tok.weight"]
    ref_lr = tok["lr_factor"] / tok["kappa"]
    for entry in out.values():
        if all(isinstance(g["kappa"], float) for g in entry["groups"].values()):
            for g in entry["groups"].values():
                g["kappa_rel_lr"] = _number(g["lr_factor"] / g["kappa"] / ref_lr)
        if entry["global"]:
            entry["global"]["shift_aligned_log2"] = _number(-math.log2(entry["global"]["aligned"] / ref["global"]["aligned"]))
            entry["global"]["shift_greedy_log2"] = _number(math.log2(entry["global"]["greedy"] / ref["global"]["greedy"]))
    return out


def _cell(x):
    return x if isinstance(x, str) else f"{x:.4g}"


def render(data):
    lines = []
    for variant, entry in data.items():
        sec = entry["seconds"]
        head = (f"== {variant} (family {entry['family']}, width {entry['width']}; trace+derive {sec['trace_and_derive']} s, "
                f"first step {sec['first_step']} s)")
        lines.append(head + (f"\n   ENGINE ARM REFUSES: {entry['engine_arm_refusal']}" if entry["engine_arm_refusal"] else ""))
        g = entry["global"]
        if g:
            lines.append(f"   all groups at one base: aligned {g['aligned']:.4g} (shift {g['shift_aligned_log2']:+.3f} oct), "
                         f"greedy {g['greedy']:.4g} (shift {g['shift_greedy_log2']:+.3f} oct)")
        lines.append(f"   {'group':34s} {'lr rule':>8s} {'kappa':>9s} {'kappa CLT':>9s} {'rel lr':>9s}")
        reasons = set()
        for name, row in entry["groups"].items():
            k, kc = row["kappa"], row["kappa_clt_std"]
            reasons |= {x for x in (k, kc) if isinstance(x, str)}
            lines.append(f"   {name:34s} {_cell(row['lr_factor']):>8s} {(_cell(k) if isinstance(k, float) else 'undet.'):>9s} "
                         f"{(_cell(kc) if isinstance(kc, float) else 'undet.'):>9s} {_cell(row.get('kappa_rel_lr', '-')):>9s}")
        lines += [f"   undetermined: {r}" for r in sorted(reasons)]
        lines.append(f"   stated: {'; '.join(entry['stated'])}")
    return "\n".join(lines)


def sanity():
    """3 AdamW steps of every variant and mode it supports at D = 2^-8; the loss after each step."""
    x, y = common.batch(torch.Generator().manual_seed(0), 16)
    out = {}
    for variant in common.VARIANTS:
        for mode in ("kappa", "rules"):
            try:
                model, groups = build(variant, 1, 2**-8, mode)
            except (ValueError, arms.EngineRefusal) as error:
                out[f"{variant}/{mode}"] = f"refused: {error}"
                continue
            opt = torch.optim.AdamW([{k: v for k, v in g.items() if k not in {"engine", "gradient_coupled_l2"}}
                                     for g in groups])
            losses = []
            for _ in range(3):
                loss = common.ce(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
            out[f"{variant}/{mode}"] = losses
            print(f"{variant}/{mode}: {losses}", flush=True)
            if not all(map(math.isfinite, losses)):
                raise RuntimeError(f"{variant}/{mode}: non-finite loss {losses}")
    return out


if __name__ == "__main__":
    data = table()
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    with open(TABLE, "w") as f:
        json.dump(data, f, indent=1)
    print(render(data))
    print(json.dumps(sanity(), indent=1))
