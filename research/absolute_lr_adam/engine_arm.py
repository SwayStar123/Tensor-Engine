"""The engine arm of the ratio test's variants, with per-group base constants from the engine's first-step kappa.

As `experiments/release/arms.py` (cl-131-demos): trace -> `derive_for(graph, ADAM)` -> `parameterize(..., MultiplierFree(),
training=arms.engine_training)`; the model gets the engine init and multipliers at its scale and one AdamW group per
parameter: lr = base x rule.lr(ratios), eps = 1e-8 x rule.eps(ratios), weight decay 0.1 x rule.weight_decay(ratios),
betas (0.9, 0.95) rendered by the clock rules (`torch_bridge.param_groups`). Here the base differs per group:
c_g = D / kappa_g ("kappa") or D ("rules"). kappa_g is `StepConstants.function_space({g})["aligned"]` (`KAPPA_AT_INIT`):
the group's first-step output change along -dL/df per unit BASE lr (its `ParamStep.lr` is the rule's lr factor), so
c_g kappa_g = D is one output step for every group. kappa is read on the engine-init `GraphModel` with the base init std
the trace recorded (as `min_width` builds it), i.e. the model `build` trains; `architecture_part.graph_model` leaves
base_std unset (CLT base gains): `kappas(..., traced_std=False)` gives that reading.

Width: each family is traced once at widths 128 and 256 (third build 512), as arms.py traces a width axis; a variant's
coefficients are its rules at ratio width / 128 (Monos are pure power laws, 1 at the base). Width 32 lies outside the
traced family: GQA's kv heads, max(1, heads / 4), stay 1 below width 128, so wk / wv are (32, 32), not the rule's
(8, 32), and the engine cannot trace the family at base 32 (one head, one kv head: rope "requires exactly one verified
position axis, got [1, 2]"). So the width-32 arm is the base-128 rules extrapolated (`Arm.mismatched` names the off-trace
shapes; Adam's lr / init / eps exponents here read fan-in, which is the width for wk / wv too); its kappa is undetermined
(the first-step constants refuse the reshape the trace's kv width cannot execute).

    PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare> python engine_arm.py    # the table and the sanity steps
"""
import contextlib
import functools
import json
import math
import os
import subprocess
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
REFERENCE_WIDTH = 128
TOKENS = dc.STEPS * dc.BATCH * dc.SEQ
SCALE_BASES = {"batch": dc.BATCH, "tokens": TOKENS}      # the reference run's values: its batch / duration ratios are 1
TRAINING_KEYS = ("batch", "steps", "lr_unit", "bias_correction")   # spec keys that leave the graph unchanged
BASE_EPS = 1e-8                                         # the engine arm's base eps (arms: cfg.eps), scaled by rule.eps
REFERENCE = "dense"
TRANSFERRED = ("lr", "eps", "weight_decay", "init_std")


def family(variant):
    """(the width-128 variant whose trace ``variant`` uses, whether that trace has a depth axis): the spec without
    width, depth and the training keys."""
    s = {k: v for k, v in common.VARIANTS[variant].items() if k not in ("width", "depth", *TRAINING_KEYS)}
    return next(name for name, other in common.VARIANTS.items() if other == s), "depth" in common.VARIANTS[variant]


def width(variant):
    return common.spec(variant)["width"]


def scale(variant):
    """The variant's sizes on every traced axis: width, depth (blocks; traced at base 1), batch and tokens."""
    s = common.spec(variant)
    return {"width": s["width"], "depth": s["depth"], "batch": s["batch"], "tokens": s["steps"] * s["batch"] * dc.SEQ}


def _builder(name):
    """``common.make_model``'s variant at any width and depth (reference path), for the trace."""
    s = common.spec(name)

    def build(width, depth=s["depth"]):
        return common.finish(s, common.build_llama(s, width, depth, fast=False))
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
def engine(name, depth_axis=False):
    """(traced, derivation, rules) of a width-128 variant traced at widths 128 and 256 (and the trace's third build,
    512), and at depths 1 and 2 with ``depth_axis``, as arms.`_cached_engine` derives them, issues included."""
    axes = {"width": (REFERENCE_WIDTH, 2 * REFERENCE_WIDTH), **({"depth": (1, 2)} if depth_axis else {})}
    build = _builder(name)
    with torch.random.fork_rng(devices=[]), _torch_sdpa():
        traced = trace(lambda **kw: build(**kw), lambda model: (torch.randint(0, dc.VOCAB, (dc.BATCH, dc.SEQ)),),
                       None, {"idx": "BT"}, axes=axes, scale_bases=SCALE_BASES)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM, MultiplierFree(),
                                            training=arms.engine_training(traced, derivation))


def refusal(key):
    """Why arms.`engine` would refuse the trace ``engine(*key)`` (an unresolved issue or an undetermined coefficient),
    or None."""
    _, derivation, rules = engine(*key)
    if derivation.unresolved:
        return f"engine derivation issues: {derivation.unresolved}"
    for param, rule in rules.items():
        for coefficient in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"):
            if isinstance(getattr(rule, coefficient), Undetermined):
                return f"{param}: {coefficient} is undetermined: {getattr(rule, coefficient).reason}"
    return None


class Arm:
    """A variant's engine arm on its family's base-128 trace, every coefficient at ``rel`` (the ratios to width 128).
    At width 128 (``rel`` 1) it is arms.py's arm. At another width ``mismatched`` lists the parameters whose stored shape
    is not the trace's at ``rel`` (module docstring): their coefficients are the rule's extrapolation."""

    def __init__(self, variant):
        self.variant, self.key, self.width = variant, family(variant), width(variant)
        self.name, self.depth = self.key[0], common.spec(variant)["depth"]
        self.lr_unit = common.spec(variant)["lr_unit"]
        self.traced, self.derivation, self.rules = engine(*self.key)
        self.scale = {k: v for k, v in scale(variant).items() if k != "depth" or self.key[1]}
        self.rel = self.traced.ratios(self.scale)
        if self.derivation.factors:
            raise RuntimeError(f"{variant}: derived module factors {sorted(self.derivation.factors)}")
        self.factor = {(param, c): x if x is None or isinstance(x, Undetermined) else x.value(self.rel)
                       for param, rule in self.rules.items() for c in TRANSFERRED for x in (getattr(rule, c),)}
        model = _builder(self.name)(self.width, self.depth)
        self.mismatched = {}
        for name, p in model.named_parameters():
            param = self.traced.graph.params[self.traced.engine_name(name)]
            dims = (*param.group_dims, *param.out_dims, *param.in_dims)
            want = sorted(round(self.traced.base_sizes[d.name] * d.size.value(self.rel)) for d in dims)
            if want != sorted(p.shape):
                self.mismatched[name] = f"stored {tuple(p.shape)}, the trace's at width {self.width}: {want}"

    def stepped(self):
        return [n for n, rule in self.rules.items() if rule.status is Status.STEPPED]

    @torch.no_grad()
    def init_(self, model):
        """`Traced.init_` at width 128; elsewhere its plan by hand: the recorded base init x rule.init_std(rel), random
        ones Gaussian."""
        if self.width == REFERENCE_WIDTH:
            self.traced.init_(model, self.rules, self.scale)
            return
        for name, p in model.named_parameters():
            engine_name = self.traced.engine_name(name)
            rule = self.rules[engine_name]
            if rule.status is Status.UNREACHED or self.traced.graph.params[engine_name].pretrained:
                continue
            kind, value = self.traced.base_init[engine_name]
            if rule.init_std is None or (kind == "const" and value == 0):
                p.zero_()
            elif kind == "const":
                p.fill_(value * rule.init_std.value(self.rel))
            elif kind == "normal":
                p.normal_(0.0, value * rule.init_std.value(self.rel))
            else:
                raise RuntimeError(f"{name}: base init kind {kind!r}")

    def groups(self, model, c):
        """One AdamW group per trainable parameter, as `torch_bridge.param_groups` renders them at ``rel`` with base
        lr ``c[engine name]`` x the spec's lr_unit, eps 1e-8, decay 0.1, betas (0.9, 0.95)."""
        groups = []
        for name, p in model.named_parameters():
            g = self.traced.engine_name(name)
            rule = self.rules[g]
            if not p.requires_grad or rule.lr is None:
                continue
            for coefficient in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"):
                if isinstance(getattr(rule, coefficient), Undetermined):
                    raise arms.EngineRefusal(f"{g}: {coefficient} is undetermined")
            betas = tuple(1 - (1 - b) * f.value(self.rel)
                          for b, f in zip(common.BETAS, (rule.one_minus_beta1, rule.one_minus_beta2)))
            groups.append({"params": [p], "name": name, "lr": c[g] * rule.lr.value(self.rel) * self.lr_unit, "betas": betas,
                           "eps": BASE_EPS * rule.eps.value(self.rel),
                           "weight_decay": 0.0 if rule.weight_decay is None else common.WD * rule.weight_decay.value(self.rel),
                           "engine": g})
        return groups

    def graph_model(self, traced_std=True):
        """The engine-init `GraphModel` at ``rel`` (base_std: the trace's recorded base init std)."""
        traced = self.traced
        base = {n: size for n, size in traced.base_sizes.items() if n in traced.graph.dims}
        base_std = ({p: value for p, (kind, value) in traced.base_init.items() if kind == "normal"}
                    if traced_std else None)
        return GraphModel(traced.graph, self.derivation, self.rules, Shape(base, self.rel, dict(traced.graph.base_depths)),
                          base_std)


@functools.lru_cache(maxsize=None)
def arm(variant):
    return Arm(variant)


def _engine_commit():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(arms.__file__))))
    return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


@functools.lru_cache(maxsize=None)
def readings(variant, traced_std=True):
    """{"kappa": {stepped group: kappa or why undetermined}, "stated": [[name, statement]], "global" (`function_space` of
    every group at one base constant, or None), "seconds"}; cached as JSON under cache/ per engine commit (~20 s)."""
    path = os.path.join(CACHE, f"first_step_{variant}_{'traced' if traced_std else 'clt'}_std.json")
    commit = _engine_commit()
    if os.path.exists(path):
        with open(path) as f:
            found = json.load(f)
        if found["commit"] == commit:
            return found
    start = time.time()
    a = arm(variant)
    try:
        constants = step_constants(a.graph_model(traced_std), ADAM, betas=dc.BETAS, batch=dc.BATCH, seq_len=dc.SEQ)
    except FirstStepRefused as error:
        constants = f"first-step constants refused: {error}"
    if isinstance(constants, str):
        out = {"kappa": dict.fromkeys(a.stepped(), constants), "stated": [[KAPPA_AT_INIT.name, KAPPA_AT_INIT.statement]],
               "global": None}
    else:
        have = {name for name, _ in constants.params}
        whole = constants.function_space()
        out = {"kappa": {name: constants.function_space({name})["aligned"] if name in have
                         else "no first step at init (zero gradient there, or not stepped)" for name in a.stepped()},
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
    """{stepped engine group: its lr per unit base constant at the variant's width}."""
    a = arm(variant)
    return {n: (a.factor[n, "lr"] if not isinstance(a.factor[n, "lr"], Undetermined) else a.factor[n, "lr"].reason)
            for n in a.stepped()}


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
    """(model, AdamW param groups): ``common.make_model`` with the engine arm's init and multipliers (none: the
    multiplier-free gauge) at the variant's width, one group per parameter (`Arm.groups`); at width 128 checked equal to
    `Traced.param_groups`' (the engine arm's) up to the per-group base."""
    a = arm(variant)
    if why := refusal(a.key):
        raise arms.EngineRefusal(why)
    c = constants(variant, D, mode)
    model = common.make_model(variant, seed, fast=fast)
    a.init_(model)
    if a.traced.parameter_multipliers(model, a.rules, a.rel):
        raise RuntimeError(f"{variant}: the engine arm has multipliers")
    groups = a.groups(model, c)
    arms._require_adamw_executes_rules(a.rules, model, groups)
    if a.width == REFERENCE_WIDTH:
        engine_groups = a.traced.param_groups(model, a.rules, a.scale, a.lr_unit, BASE_EPS,
                                              base_weight_decay=common.WD, base_betas=common.BETAS)
        for mine, theirs in zip(groups, engine_groups, strict=True):
            same = (mine["params"][0] is theirs["params"][0] and mine["name"] == theirs["name"]
                    and math.isclose(mine["lr"], c[mine["engine"]] * theirs["lr"])
                    and all(mine[k] == theirs[k] for k in ("eps", "weight_decay", "betas")))
            if not same:
                raise RuntimeError(f"{variant}: group {mine['name']} differs from the engine arm's")
    ids = [id(p) for group in groups for p in group["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError(f"{variant}: groups do not hold every trainable parameter exactly once")
    return model, groups


def _number(x):
    return x if isinstance(x, str) else float(f"{x:.6g}")


def table():
    """{variant: its engine arm's refusal, per stepped group the lr factor, kappa (traced and CLT base std) and the
    kappa-mode relative lr; the global readings; what kappa rests on}."""
    out = {}
    for variant in common.VARIANTS:
        start = time.time()
        a = arm(variant)
        traced_seconds = time.time() - start
        found, clt, factors = readings(variant), readings(variant, traced_std=False), lr_factors(variant)
        out[variant] = {
            "family": a.name, "width": a.width, "shape_mismatch": a.mismatched,
            "engine_arm_refusal": refusal(a.key),
            "groups": {g: {"lr_factor": _number(factors[g]), "eps": _number(BASE_EPS * a.factor[g, "eps"]),
                           "weight_decay": _number(common.WD * (a.factor[g, "weight_decay"] or 0.0)),
                           "kappa": _number(found["kappa"][g]), "kappa_clt_std": _number(clt["kappa"][g])}
                       for g in factors},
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
        lines += [f"   SHAPE OFF THE TRACE: {n}: {why}" for n, why in entry["shape_mismatch"].items()]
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
            opt = torch.optim.AdamW(groups)
            losses = []
            for _ in range(3):
                loss = common.ce(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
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
