"""Behaviour dump: golden outputs that behaviour-preserving refactors must reproduce byte for byte.

Two sections, each compared with its golden file by `tests/test_behaviour_dump.py`:

* ``derivation`` (tests/golden/derivation.txt): derived exponents and rendered rules for many graphs x
  optimizers x assumption sets x gauges x training scales, the optimizer calculus on its own, the
  batch / duration schedules and the rule helpers. Changes whenever a rule changes (rules.py,
  calculus.py, solve.py): regenerate it after an intended change.
* ``execution`` (tests/golden/execution.txt): what the torch side executes. Traced graphs (frontend)
  and their stream sides, param-group configs, fixed-seed optimizer steps (`EngineOptimizer`:
  every direction x sphere x per / side x step combination, every kind's settings), the transforms' momentum
  filters and correlation maps, `GraphModel` forward and predicted RMS. It does not
  depend on the rules: models and groups are built from rule tables frozen in
  tests/golden/execution_rules.json (rewritten only by ``--freeze-rules``), so a rule change does not
  move it.

    python tools/behaviour_dump.py derivation [--update]
    python tools/behaviour_dump.py execution [--update] [--freeze-rules]
    python tools/behaviour_dump.py execution --format-rules

Without --update the dump is written to stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

GOLDEN = REPO / "tests" / "golden"
FROZEN_RULES = GOLDEN / "execution_rules.json"


# ======================================================================================================
# derivation
# ======================================================================================================

def derivation() -> str:
    from tensor_engine import Mono, MultiplierFree, TrainingScale, UnitInit, derive_for, format_table, parameterize
    from tensor_engine import rules, sde
    from tensor_engine.assumptions import NORM_EPS_DOMINANCE
    from tensor_engine.calculus import (ADAM, MUON, SGD, Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated,
                                        Sphere)
    from tensor_engine.update_norms import Clipped
    from tests.derivation_grid import ASSUMPTIONS, FULL_ASSUMPTIONS, GRAPHS, OPTIMIZERS

    def show(d):
        out = []
        for n, r in d.params.items():
            out.append(f"  param {n}: sigma={r.sigma} mu={r.mu} grad_out={r.grad_out} act={r.activation} "
                       f"struct={r.structure}")
        for name in ("forward", "delta", "own", "grad"):
            for t, v in getattr(d, name).items():
                out.append(f"  {name} {t}: {v}")
        out.append(f"  issues={d.issues}")
        out.append(f"  stated={[s.name for s in d.stated]}")
        if d.assumed:
            out.append(f"  assumed={d.assumed}")
        out += [f"  own_fraction {t}: {f}" for t, f in d.own_fractions.items()]
        out += [f"  crossover {c}" for tensor, _ in sorted(d.eps_crossovers()) for c in d.crossovers["forward", tensor]
                if c.tensor == tensor and c.claim == NORM_EPS_DOMINANCE.name]
        out.append(f"  factors={dict(d.factors)}")
        out.append(f"  coupled={[v.text() for v in d.coupled.values()]}")
        out.append(f"  joint_optimality_unchecked={[v.text() for v in d.joint_optimality_unchecked]}")
        return "\n".join(out)

    buf = []
    for gname, make in GRAPHS.items():
        for aname, a in ASSUMPTIONS.items():
            if aname != "default" and gname not in FULL_ASSUMPTIONS:
                continue
            for oname, opt in OPTIMIZERS.items():
                head = f"=== {gname} / {oname} / {aname}"
                try:
                    d = derive_for(make(), opt, a)
                except Exception as e:
                    buf.append(head + f"\n  ERROR {type(e).__name__}: {e}")
                    continue
                buf.append(head + "\n" + show(d))
                for gauge in (MultiplierFree(), UnitInit()):
                    # weak force (noise denominator), its centred fixed-memory statement, and signal denominator (on
                    # the iso-horizon family: A / sigma_step = 100 (B/D)^1/2 >= 3.1 over the range)
                    for ts in (None, TrainingScale.weak_force(),
                               replace(TrainingScale.weak_force(), stationary_response="centred"),
                               TrainingScale(Mono.of(tokens="-1/2"),
                                             axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                             mean_noise_ratio=100)):
                        try:
                            t = format_table(parameterize(d, opt, gauge, ts))
                        except Exception as e:
                            t = f"ERROR {type(e).__name__}: {e}"
                        buf.append(f"--- rules {gauge.name} {ts}\n{t}")
    # the optimizer calculus on its own
    g, fi, fo = Mono.of(gradient=1, width=-1), Mono.of(width=1), Mono.of(width=1, depth=1)
    transforms = {"id": Identity(), "adam": Elementwise(), "lion": Elementwise(damped=False),
                  "adafactor": Clipped(Elementwise(power=2, moment="factored")),
                  "adam_mini": Elementwise(moment="block"), "muon": Orthogonal(), "muon1": Orthogonal("one"),
                  "sh": Kronecker(0.25, 0.25), "sh2": Kronecker(0.5, 0.5), "shfull": Kronecker(0.25, 0.25, rank="full"),
                  "sh1": Kronecker(0.25, 0.25, rank="one"),
                  "shblock": Kronecker(0.25, 0.25, block=(Mono.of(block=1), Mono.of(block=1))),
                  "soap": Rotated(True, True), "soapL": Rotated(True, False, rank="one"),
                  "soapfull": Rotated(True, True, rank="full"), "soap1": Rotated(True, True, rank="one"),
                  "soapspread": Rotated(True, True, rank="one", spread=(rules.frac("3/4"), 0)),
                  "graft": Grafted(Elementwise(), Elementwise())}
    for n, t in transforms.items():
        buf.append(f"calc {n}: entry={t.entry(g, fi, fo)} eps={t.eps(g, fi, fo)} struct={t.structure}")
    schedule_scale = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64),
                                                                    ("tokens", 4096, 16384)),
                                   mean_noise_ratio=1)
    for label, transform in transforms.items():
        buf.append(f"sde {label}: {sde.schedule(transform, schedule_scale)}")
    fixed_force = TrainingScale(axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)), mean_noise_ratio=4)  # no family
    for label in ("id", "adam", "lion"):
        buf.append(f"sde fixed force {label}: {sde.schedule(transforms[label], fixed_force).lr}")
    # the weak force, where the readout's filter sets alpha: fixed and intermediate certificates, hybrid readouts
    from tensor_engine import ADAMUON, NORMUON
    from tensor_engine.calculus import MemoryClocks, transform_rule_data
    from tensor_engine.dual import Dual
    from tensor_engine.filter_transforms import Corrected
    weak_transforms = {
        "lion": Elementwise(damped=False), "mars_lion": Corrected(Elementwise(damped=False)),
        "muon_polar": Orthogonal(orthogonaliser="exact_polar"), "muon": Orthogonal(), "dual_rows": Dual(kind="rows"),
        "sign_ema_half": transform_rule_data(Elementwise(damped=False, memory_class="slow"),
                                             memory_clocks=MemoryClocks(sde.H / 2, sde.H / 2)),
        "normuon_hybrid": transform_rule_data(NORMUON.transform, memory_class="hybrid"),
        "adamuon_hybrid": transform_rule_data(ADAMUON.transform, memory_class="hybrid")}
    for label, transform in weak_transforms.items():
        buf.append(f"sde weak {label}: {sde.schedule(transform, TrainingScale.weak_force())}")
    displaced = replace(TrainingScale.weak_force(), displacement=Mono.of(tokens="-1/2"))     # the offset quadratic's
    for label in ("id", "adam", "lion"):
        for zero_init in (False, True):
            buf.append(f"sde displaced {label} zero_init={zero_init}: "
                       f"{sde.schedule(transforms[label], displaced, zero_init=zero_init)}")
    n = Mono.of(width=1)
    P = Mono.of(positions=1)
    for how in ("aligned", "independent", "1/2", "1/3"):
        buf.append(f"sum_gains {how}: {rules.sum_gains(n, how)}")
    for how in ("aligned", "independent", "sign", "flat"):
        buf.append(f"update_gains {how}: {rules.update_gains(n, n * 2, how, P)}")
    buf.append(f"init_gain: {rules.init_gain(n)}")
    buf += _rank_auto_lines()
    return "\n".join(buf) + "\n"


def _rank_graph(inputs: str, base_uses: int, uses):
    """input (dense 8, or a one-hot vocab of 16 / 256) -> W_in -> W (64 x 64, width) -> head (8), every use counted
    ``base_uses`` at the base, growing like ``uses``."""
    from tensor_engine import Graph
    g = Graph(uses=uses)
    d = g.dim("d", width=1, base_size=64)
    if inputs == "dense":
        x = g.input("x", g.dim("in", base_size=8), encoding="dense")
    else:
        x = g.input("tokens", g.dim("vocab", base_size=int(inputs.removeprefix("vocab"))))
    h = g.act(g.linear(x, d, "W_in", base_uses=base_uses), "tanh", name="h0")
    h = g.act(g.linear(h, d, "W", base_uses=base_uses), "tanh", name="h1")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=base_uses))
    return g


def _rank_auto_lines() -> list[str]:
    """rank="auto" (`calculus.read_rank`) at declared base counts: each matrix's reading, the derivation's update ranks
    and rank crossovers, and the lr / eps they give, for Muon (determined lag lift) and Shampoo (undetermined)."""
    from tensor_engine import Mono, derive_for, format_table, parameterize
    from tensor_engine.calculus import RANK_READING, Chain, Kronecker, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    batch, seq = Mono.of(batch=1), Mono.of(seq=1)
    cases = {"dense R=16 (batch)": ("dense", 16, batch), "dense R=256 (batch)": ("dense", 256, batch),
             "dense R=8 (seq)": ("dense", 8, seq), "vocab16 R=1024 (batch)": ("vocab16", 1024, batch),
             "vocab256 R=1024 (batch)": ("vocab256", 1024, batch)}
    out = []
    for label, case in cases.items():
        for oname, opt in (("muon", Chain(Orthogonal(rank="auto"))), ("shampoo", Chain(Kronecker(rank="auto")))):
            graph = _rank_graph(*case)
            geometry = param_geometry(graph)
            out.append(f"=== rank auto {label} / {oname}")
            d = derive_for(graph, opt)
            for name, p in graph.params.items():
                if (reading := opt.rank_reading(p, geometry[name])) is not None:
                    out.append(f"  read {name}: rank={reading.rank} base={reading.base} term={reading.chosen.input} "
                               f"derived={Mono.from_dict(dict(reading.derived))} mu={d.params[name].mu} "
                               f"stated={[s.name for s in reading.stated]}")
            out.append(f"  update_ranks={[(name, str(r)) for name, r in d.assumptions.update_ranks]}")
            # each at its own use's change row (`Derivation.crossovers` also carries it at the rows resting on it)
            out += [f"  crossover {c}" for (_, tensor), found in d.crossovers.items() for c in found
                    if c.claim == RANK_READING.name and c.tensor == tensor]
            out.append(format_table(parameterize(d, opt)))
    return out


# ======================================================================================================
# execution
# ======================================================================================================

UNIT_GAUGE_OPTIMIZERS = ("adam", "hyperp", "synthesis")
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}


def _model_cases():
    """GraphModel cases: name -> (graph builder, base sizes, base depth per stream)."""
    from tensor_engine.model_zoo import models as M
    return {
        "deep_modern": (lambda: M.deep_transformer(modern=True), BASE, {"stream": 2}),
        "deep_pos_bias": (lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
                          BASE, {"stream": 2}),
        "deep_normalized": (lambda: M.deep_transformer(stream="normalized", logit_scale=True, modern=True),
                            BASE, {"stream": 2}),
        "deep_tied": (lambda: M.deep_transformer(tied=True), BASE, {"stream": 2}),
        "mlp": (lambda: M.mlp(2), {"in": 16, "hidden": 16, "out": 8}, {}),
        "attn_unit": (lambda: M.attention_block("norm", unit=True), BASE, {}),
    }


def _optimizers():
    from tensor_engine.calculus import ADAM, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Kronecker, Sphere
    from tensor_engine.update_norms import ADAFACTOR
    return {
        "sgd": SGD, "adam": ADAM, "lion": LION, "muon": MUON, "shampoo": SHAMPOO, "shampoo2": SHAMPOO2,
        "shampoo_asym": Chain(Kronecker(0.5, 0.25), "shampoo_asym"), "soap": SOAP, "adafactor": ADAFACTOR,
        "hyperp": Sphere(MUON, edge=ADAM, exclude_input=True),
        "ngpt": Sphere(ADAM, per="row", step="raw"),
        "synthesis": Sphere(MUON, edge=ADAM),
        "sphere_lion_rows": Sphere(LION, per="row"),
        "sphere_shampoo": Sphere(SHAMPOO),
    }


# ----- frozen rules ------------------------------------------------------------------------------------

def _mono_json(m):
    if m is None:
        return None
    from tensor_engine.exponents import Mono
    if not isinstance(m, Mono):
        raise TypeError(f"cannot freeze {type(m).__name__} {m}")
    return {axis: str(p) for axis, p in m.powers}


def _mono(d):
    from tensor_engine.exponents import Mono
    return None if d is None else Mono.from_dict({a: Fraction(p) for a, p in d.items()})


RULE_FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def _role_json(role) -> dict:
    return {"key": list(role.role_key), "gates": list(role.gates)}


def _write_frozen_rules(frozen) -> None:
    """Write frozen rule data with one parameter rule per line."""
    GOLDEN.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(frozen, indent=1, sort_keys=True)
    for name, entry in frozen.items():
        for rule_name, rule in entry.get("rules", {}).items():
            start = rendered.index(f'   {json.dumps(rule_name)}: {{', rendered.index(json.dumps(name)))
            depth = 0
            end = start
            for end in range(rendered.index("{", start), len(rendered)):
                depth += rendered[end] == "{"
                depth -= rendered[end] == "}"
                if depth == 0:
                    break
            prefix = f'   {json.dumps(rule_name)}: '
            rendered = rendered[:start] + prefix + json.dumps(rule, sort_keys=True) + rendered[end + 1:]
    FROZEN_RULES.write_text(rendered + "\n", encoding="utf-8")


def freeze_rules() -> None:
    """Derive and render the rules of every execution case and write them to `FROZEN_RULES`."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.parameterization import UnitInit
    frozen = {}
    for case, (make, _, _) in _model_cases().items():
        for oname, opt in _optimizers().items():
            for gauge_name in ("mup", "unit"):
                key = f"{case}/{oname}/{gauge_name}"
                try:
                    d = derive_for(make(), opt, init_independent_of=("depth",))
                    rules = parameterize(d, opt, UnitInit()) if gauge_name == "unit" else parameterize(d, opt)
                except Exception as e:        # recorded: the execution dump reports it
                    frozen[key] = {"error": f"{type(e).__name__}: {e}"}
                    continue
                frozen[key] = {
                    "factors": {n: _mono_json(m) for n, m in d.factors.items()},
                    "numeric_scales": [[op, attribute, _mono_json(scale), reason]
                                       for (op, attribute), (scale, reason) in sorted(d.numeric_scales.items())],
                    "rules": {n: {"shape": r.shape, "plain_step": r.plain_step, "role": _role_json(r.role),
                                  **{f: _mono_json(getattr(r, f)) for f in RULE_FIELDS}}
                              for n, r in rules.items()},
                }
    _write_frozen_rules(frozen)


def format_frozen_rules() -> None:
    """Reformat the frozen table without re-deriving or changing its data."""
    _write_frozen_rules(json.loads(FROZEN_RULES.read_text(encoding="utf-8")))


def _load_frozen():
    from tensor_engine.parameterization import Rule, Status
    from tensor_engine.roles import ParamRole
    raw = json.loads(FROZEN_RULES.read_text(encoding="utf-8"))
    out = {}
    for key, entry in raw.items():
        if "error" in entry:
            out[key] = entry["error"]
            continue
        rules = {n: Rule(n, r["shape"], role=ParamRole(tuple(r["role"]["key"]), tuple(r["role"]["gates"])),
                         plain_step=r["plain_step"], **{f: _mono(r[f]) for f in RULE_FIELDS},
                         status=Status.STEPPED if r["lr"] is not None else Status.FROZEN)  # unrecorded; unread
                 for n, r in entry["rules"].items()}
        scales = {(op, attribute): (_mono(scale), reason) for op, attribute, scale, reason in entry["numeric_scales"]}
        out[key] = (SimpleNamespace(factors={n: _mono(m) for n, m in entry["factors"].items()},
                                    numeric_scales=scales, derived_with=(("depth",), {})), rules)   # as frozen
    return out


# ----- formatting ----------------------------------------------------------------------------------------

def _fl(x) -> str:
    return repr(float(x))


def _vals(t, limit: int | None = None) -> str:
    xs = t.detach().flatten().tolist()
    if limit is not None:
        xs = xs[:limit]
    return " ".join(repr(float(x)) for x in xs)


def _summary(t, head: bool = True) -> str:
    """Exact summary of a tensor: sum, sum of |x| (float64) and its first 6 entries."""
    d = t.detach().double()
    text = f"sum={_fl(d.sum().item())} abs={_fl(d.abs().sum().item())}"
    return text + f" head=[{_vals(t, 6)}]" if head else text


GROUP_KEYS = ("name", "lr", "eps", "transform", "sphere", "per", "step", "side", "out_ndim")


def _group_line(g) -> str:
    parts = []
    for k in GROUP_KEYS:
        if k in g:
            v = g[k]
            parts.append(f"{k}={_fl(v) if isinstance(v, float) else v!r}")
    return "  group " + " ".join(parts)


# ----- traced graphs -----------------------------------------------------------------------------------

def _attr(v) -> str:
    from tensor_engine.graph import Dim
    if isinstance(v, Dim):
        return v.name
    if isinstance(v, tuple) and v and all(isinstance(x, Dim) for x in v):
        return "(" + ",".join(x.name for x in v) + ")"
    return str(v)


def graph_lines(graph) -> list[str]:
    import torch

    from tensor_engine.torch_bridge import stream_sides
    out = [f"  axes seq={graph.seq} positions={graph.positions}"]
    out += [f"  dim {d.name}: {d.size}" for d in graph.dims.values()]
    out += [f"  param {p.name}: out=({','.join(d.name for d in p.out_dims)}) in=({','.join(d.name for d in p.in_dims)})"
            f" zero={p.zero_init}" + ("" if p.trainable else " frozen") for p in graph.params.values()]
    out += [f"  input {t.name}: ({','.join(d.name for d in t.dims)}) {t.encoding}"
            for t in graph.tensors.values() if t.producer is None]
    for op in graph.ops:
        attributes = dict(op.attrs)
        if "table_value" in attributes:
            table = torch.tensor(attributes.pop("table_value"), dtype=getattr(torch, attributes.pop("table_dtype")))
            digest = hashlib.sha256(table.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
            attributes["table_contents"] = f"{tuple(table.shape)}:{table.dtype}:{digest}"
        attrs = " ".join(f"{k}={_attr(v)}" for k, v in sorted(attributes.items()))
        out.append(f"  op {op.kind} ({', '.join(t.name for t in op.inputs)}) -> {op.output.name}"
                   f"[{','.join(d.name for d in op.output.dims)}] param={op.param.name if op.param else None} {attrs}")
    out.append(f"  loss {[t.name for t in graph.loss_inputs]} unit {[t.name for t in graph.unit_tensors]}")
    out.append(f"  sides {sorted(stream_sides(graph).items())}")
    return out


def traced_section() -> list[str]:
    import torch

    from experiments.models import ResNet, ViT, lora_gpt
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.hdit import HDiT
    from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP, Llama
    tokens = lambda m: (torch.randint(0, 64, (2, 16)),)                    # noqa: E731
    llama_tokens = lambda m: (torch.randint(0, 64, (2, 32)),)              # noqa: E731
    images = lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1))      # noqa: E731
    cifar = lambda m: (torch.randn(2, 3, 32, 32),)                         # noqa: E731
    lora_tokens = lambda m: (torch.randint(0, 256, (2, 32)),)              # noqa: E731
    cases = {
        "mlp": lambda: trace(MLP, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"}),
        "gpt": lambda: trace(GPT, tokens, (32, 64), {"idx": "BT"}),
        "gpt_tied_free": lambda: trace(lambda w: GPT(w, tied=True), tokens, (32, 64), {"idx": "BT"},
                                       {"lm_head": ("width",)}),
        "gpt_stack": lambda: trace(lambda w: GPT(w, n_layer=1), tokens, (32, 64), {"idx": "BT"}, stacks={"h": "depth"}),
        "cnn": lambda: trace(CNN, lambda m: (torch.randn(2, 3, 8, 8),), (32, 64), {"x": "BCHW"}),
        "llama_gqa": lambda: trace(lambda w: Llama(w, kv_heads=max(1, w // 32)), llama_tokens, (32, 64),
                                    {"idx": "BT"}),
        "llama": lambda: trace(Llama, llama_tokens, (32, 64), {"idx": "BT"}),
        # check=False (all three hdit entries): HDiT's sliced-feature physical reshape has no executable rule (todo P0.10.1).
        "hdit": lambda: trace(HDiT, images, (32, 64), {"x": "BCHW", "c_noise": "BF"}, check=False),
        "hdit_stacks": lambda: trace(HDiT, images, (32, 64), {"x": "BCHW", "c_noise": "BF"},
                                     stacks={"down": "depth_outer", "up": "depth_outer", "mid": "depth_mid"}, check=False),
        "hdit_axes": lambda: trace(HDiT, images, None, {"x": "BCHW", "c_noise": "BF"},
                                   axes={"width_outer": (32, 64), "width_mid": (64, 128)}, check=False),
        # the cross-architecture suite's models (experiments/models), one block per stack
        "vit": lambda: trace(lambda w: ViT(w, n_layer=1), cifar, (64, 128), {"x": "BCHW"},
                             stacks={"blocks": "depth"}),
        "resnet": lambda: trace(lambda w: ResNet(w, n_layer=1), cifar, (16, 32), {"x": "BCHW"},
                                stacks={"blocks": "depth"}),
        "lora": lambda: trace(lambda w: lora_gpt(w, 8, n_layer=1, block_size=32, head_dim=32), lora_tokens, (64, 128),
                              {"idx": "BT"}, stacks={"h": "depth"}),
    }
    out = []
    for name, make in cases.items():
        torch.manual_seed(0)
        out.append(f"=== traced {name}")
        try:
            t = make()
        except Exception as e:
            out.append(f"  ERROR {type(e).__name__}: {e}")
            continue
        out += graph_lines(t.graph)
        out.append(f"  bases {t.bases} stacks {t.stacks} transposed {sorted(t.transposed)}")
        out.append(f"  multipliers {t.multiplier_names} aliases {sorted(t.aliases.items())}")
        out += [f"  init {k}: {v[0]} {_fl(v[1])}" for k, v in sorted(t.base_init.items())]
    # engine names of a deeper model's parameters (every block maps to the representative block)
    torch.manual_seed(0)
    t = cases["gpt_stack"]()
    deep = GPT(32, n_layer=3)
    out.append("=== engine names gpt_stack, 3 layers")
    out += [f"  {k} -> {t.engine_name(k)}" for k, _ in deep.named_parameters()]
    return out


# ----- param groups, models ------------------------------------------------------------------------------

def model_section(frozen) -> list[str]:
    import torch

    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    out = []
    cases = _model_cases()
    for case, (make, base, base_depth) in cases.items():
        graph = make()
        out.append(f"=== graph {case}")
        out += graph_lines(graph)
        for oname, opt in _optimizers().items():
            for gauge_name in ("mup", "unit") if oname in UNIT_GAUGE_OPTIMIZERS else ("mup",):
                key = f"{case}/{oname}/{gauge_name}"
                entry = frozen[key]
                out.append(f"--- {key}")
                if isinstance(entry, str):
                    out.append(f"  derivation ERROR {entry}")
                    continue
                d, rules = entry
                shape = Shape(base, {"width": 2.0, "depth": 1.5}, base_depth)
                unit = gauge_name == "unit"
                torch.manual_seed(0)
                try:
                    model = GraphModel(graph, d, rules, shape, unit=unit, seq_len=8 if unit else None)
                    groups = param_groups(model, 0.01, 1e-8, optimizer=opt, base_betas=(0.9, 0.99))
                except Exception as e:
                    out.append(f"  model ERROR {type(e).__name__}: {e}")
                    continue
                out += [_group_line(g) for g in groups]
                out += [f"  op_scale {op.output.name}@{layer} {_fl(v)}" for (op, layer), v in model.op_scale.items()]
                token_dim = next(t.dims[0] for t in graph.tensors.values() if t.encoding == "one_hot")
                vocab = shape.size(graph, token_dim.name)
                gen = torch.Generator().manual_seed(1)
                tokens = torch.randint(0, vocab, (2, 8), generator=gen)
                (logits,), rec = model(tokens, record=True)
                out.append(f"  logits {_summary(logits)}")
                if oname == "adam":
                    for name, xs in rec.items():
                        out.append(f"  rec {name} " + " | ".join(_summary(x) for x in xs))
                    try:
                        predicted = model.predicted_rms(8, with_rho=True)
                    except NotImplementedError as e:        # a constant with no rule (correlated operands)
                        predicted = {}
                        out.append(f"  rms ERROR {e}")
                    for name, vals in predicted.items():
                        out.append(f"  rms {name} " + " ".join(f"({_fl(r)},{_fl(p)})" for r, p in vals))
                try:
                    eopt = EngineOptimizer(groups)
                    losses = []
                    for _ in range(3):
                        (logits,), _ = model(tokens)
                        loss = loss_fn([logits], tokens % logits.shape[-1])
                        eopt.zero_grad()
                        loss.backward()
                        eopt.step()
                        losses.append(loss.item())
                    out.append(f"  train losses {' '.join(_fl(x) for x in losses)}")
                    out += [f"  param {k} {_summary(p, head=False)}" for k, p in model.params.items()]
                except Exception as e:
                    out.append(f"  train ERROR {type(e).__name__}: {e}")
    return out


# ----- optimizer steps on fixed tensors --------------------------------------------------------------------

def _params():
    import torch
    gen = torch.Generator().manual_seed(0)
    w = torch.nn.Parameter(torch.randn(6, 4, generator=gen) * 0.5)
    w3 = torch.nn.Parameter(torch.randn(2, 3, 4, generator=gen) * 0.5)
    b = torch.nn.Parameter(torch.randn(5, generator=gen) * 0.1)
    return w, w3, b


def _grads(params, step: int):
    """Deterministic gradients with a steady signal (so momentum matters) plus noise."""
    import torch
    gen = torch.Generator().manual_seed(100 + step)
    for k, p in enumerate(params):
        signal = torch.linspace(-1.0, 1.0, p.numel()).reshape(p.shape) * (k + 1)
        p.grad = 0.5 * signal + torch.randn(p.shape, generator=gen)


def _engine_groups(cfg, betas=(0.9, 0.99)):
    """The matrices updated as ``cfg`` says, the vector by its transform's vector rule."""
    w, w3, b = _params()
    groups = [{"betas": betas, "params": [w], "lr": 0.05, "eps": 1e-8, "out_ndim": 1, **cfg},
              {"betas": betas, "params": [w3], "lr": 0.03, "eps": 1e-8, "out_ndim": 2, **cfg},
              {"betas": betas, "params": [b], "lr": 0.02, "eps": 1e-8, "out_ndim": 1,
               "transform": cfg["transform"].vectors(),
               "sphere": False, "per": "matrix", "step": "raw"}]
    return (w, w3, b), groups


def _transforms():
    """The executed transforms (`calculus.executed_transforms`) by their `Transform.name`."""
    from tensor_engine.calculus import executed_transforms
    return {t.name: t for t in executed_transforms()}


def optimizer_section() -> list[str]:
    import torch

    from tensor_engine.torch_optim import EngineOptimizer
    from tensor_engine.calculus import Kronecker, transform_named
    out = []
    transforms = _transforms()
    directions = {**transforms, "shampoo_asym": Kronecker(0.5, 0.25)}
    spheres = {
        "free": {"sphere": False, "per": "matrix", "step": "raw"},
        "matrix_norm": {"sphere": True, "per": "matrix", "step": "normalized"},
        "matrix_raw": {"sphere": True, "per": "matrix", "step": "raw"},
        "row_in_norm": {"sphere": True, "per": "row", "side": "in", "step": "normalized"},
        "row_out_norm": {"sphere": True, "per": "row", "side": "out", "step": "normalized"},
        "row_in_raw": {"sphere": True, "per": "row", "side": "in", "step": "raw"},
        "row_out_raw": {"sphere": True, "per": "row", "side": "out", "step": "raw"},
    }

    def run(label, cfg, steps=5, betas=(0.9, 0.99), **kwargs):
        torch.manual_seed(0)
        params, groups = _engine_groups(cfg, betas)
        try:
            opt = EngineOptimizer(groups, **kwargs)
            for s in range(steps):
                _grads(params, s)
                opt.step()
        except Exception as e:
            out.append(f"{label}: ERROR {type(e).__name__}: {e}")
            return None
        out.append(f"{label}:")
        out.extend(f"  p{k} {_vals(p)}" for k, p in enumerate(params))
        return opt

    for dname, transform in directions.items():
        for sname, scfg in spheres.items():
            run(f"engine {dname} {sname}", {"transform": transform, **scfg})
    run("engine adam free betas", {"transform": transforms["adam"], **spheres["free"]}, betas=(0.8, 0.9))
    run("engine muon free momentum", {"transform": transforms["muon"], **spheres["free"]}, momentum=0.5)

    # every kind with default and non-default transform settings on free groups (the matrices the transform, the
    # vector its vector rule). The numbers are those the removed ChainOptimizer produced for the same runs.
    default_settings = dict(momentum=0.95, e_left=0.25, e_right=0.25, every=10)
    for kind in ("sgd", "adam", "lion", "muon", "shampoo", "soap"):
        for settings, betas in (({}, (0.9, 0.99)),
                                ({"momentum": 0.5, "e_left": 0.5, "e_right": 0.25, "every": 2},
                                 (0.8, 0.95))):
            torch.manual_seed(0)
            w, w3, b = _params()
            transform = transform_named(kind, **{**default_settings, **settings})
            groups = [{"betas": betas, "params": [w], "lr": 0.05, "eps": 1e-8, "transform": transform, "out_ndim": 1},
                      {"betas": betas, "params": [w3], "lr": 0.03, "eps": 1e-6, "transform": transform, "out_ndim": 2},
                      {"betas": betas, "params": [b], "lr": 0.02, "eps": 1e-8, "transform": transform.vectors()}]
            opt = EngineOptimizer(groups, momentum=None)
            for s in range(5):
                _grads((w, w3, b), s)
                opt.step()
            out.append(f"engine {kind} settings {sorted(settings)} betas={betas}:")
            out += [f"  p{k} {_vals(p)}" for k, p in enumerate((w, w3, b))]
    return out


# ----- step correlation ------------------------------------------------------------------------------------

def correlation_section() -> list[str]:
    import numpy as np

    from tensor_engine import newton_schulz
    out = []
    rhos = np.array([-0.5, 0.0, 0.1, 0.5, 0.9, 0.99])
    for direction, transform in _transforms().items():
        f = transform.momentum_filter((0.9, 0.99))
        rho = f.autocorrelation()
        tails = [x for tail in f.tails for x in tail]
        lags = [*rho.taps[1:], *(x for tail in rho.tails for x in tail)]        # rho_0 = 1
        out.append(f"filter {direction}: {' '.join(_fl(x) for x in (*f.taps, *tails))} "
                   f"lag={' '.join(_fl(x) for x in lags)}")
        for shape in ((16, 16), (8, 32)):
            out.append(f"map {direction} {shape}: {' '.join(_fl(x) for x in transform.correlation_map(*shape)(rhos))}")
    for shape in ((16, 16), (8, 32), (64, 16)):
        out.append(f"linear fraction {shape}: {_fl(newton_schulz.orthogonal_linear_fraction(*shape))}")
    return out


def execution() -> str:
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        frozen = _load_frozen()
        lines = []
        lines += traced_section()
        lines += model_section(frozen)
        lines += optimizer_section()
        lines += correlation_section()
    finally:
        torch.set_num_threads(threads)
    return "\n".join(lines) + "\n"


SECTIONS = {"derivation": derivation, "execution": execution}


def golden_path(section: str) -> Path:
    return GOLDEN / f"{section}.txt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=sorted(SECTIONS))
    ap.add_argument("--update", action="store_true", help="rewrite the golden file")
    ap.add_argument("--freeze-rules", action="store_true", help="(execution) re-derive the frozen rule tables first")
    ap.add_argument("--format-rules", action="store_true", help="(execution) reformat frozen rules without deriving")
    args = ap.parse_args()
    if args.freeze_rules:
        freeze_rules()
    if args.format_rules:
        format_frozen_rules()
        if not args.update and not args.freeze_rules:
            return
    text = SECTIONS[args.section]()
    if args.update:
        GOLDEN.mkdir(parents=True, exist_ok=True)
        golden_path(args.section).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
