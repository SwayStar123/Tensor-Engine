"""Behaviour dump: golden outputs that behaviour-preserving refactors must reproduce byte for byte.

Two sections, each compared with its golden file by `tests/test_behaviour_dump.py`:

* ``derivation`` (tests/golden/derivation.txt): derived exponents and rendered rules for many graphs x
  optimizers x assumption sets x gauges x training scales, the optimizer calculus on its own, the
  batch / duration schedules and the rule helpers. Changes whenever a rule changes (rules.py,
  calculus.py, solve.py): regenerate it after an intended change.
* ``execution`` (tests/golden/execution.txt): what the torch side executes. Traced graphs (frontend)
  and their stream sides, param-group configs, fixed-seed optimizer steps (`EngineOptimizer`:
  every direction x sphere x per / side x step combination, every kind's settings), lr-free
  angles, derived and simulated noise walks, `GraphModel` forward and predicted RMS. It does not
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
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

GOLDEN = REPO / "tests" / "golden"
FROZEN_RULES = GOLDEN / "execution_rules.json"


# ======================================================================================================
# derivation
# ======================================================================================================

def derivation() -> str:
    from tensor_engine import Assumptions, Mono, MultiplierFree, Propagation, TrainingScale, UnitInit, derive_for, format_table, parameterize
    from tensor_engine import rules, sde
    from tensor_engine.calculus import (ADAM, MUON, SGD, Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated,
                                        Sphere)
    from tests import models as M
    from tests.models_pretrained import pretrained_deep, pretrained_mlp, pretrained_ngpt

    graphs = {
        "mlp2_relu": lambda: M.mlp(2),
        "mlp3_tanh_nobias": lambda: M.mlp(3, "tanh", biases=False),
        "mlp2_unitbias": lambda: M.mlp(2, zero_bias=False),
        "transformer": lambda: M.transformer(),
        "transformer_heads_qk_glu": lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True),
        "deep": lambda: M.deep_transformer(),
        "deep_alpha_half": lambda: M.deep_transformer(branch_scale=Mono.of(depth="-1/2")),
        "deep_modern_tied_pos": lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1),
                                                           depth_dilution=Mono.of(positions=1)),
        "deep_normalized_logit": lambda: M.deep_transformer(stream="normalized", logit_scale=True),
        "deep_biases_posembed": lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False,
                                                           scale_heads=False),
        "attn_plain": lambda: M.attention_block(),
        "attn_scaled": lambda: M.attention_block("scaled"),
        "attn_norm_unit": lambda: M.attention_block("norm", unit=True),
        "hdit": lambda: M.hdit_graph(),
        # pretrained frozen weights (a random part and a grown part, no update): rules.forward adds the grown part
        "pretrained_mlp": pretrained_mlp,
        "pretrained_deep": pretrained_deep,
        "pretrained_ngpt": pretrained_ngpt,
    }
    optimizers = {"sgd": SGD, "adam": ADAM, "muon": MUON, "hyperp": Sphere(MUON, edge=ADAM, exclude_input=True),
                  "ngpt": Sphere(ADAM, per="row", step="raw")}
    assumption_sets = {
        "default": Assumptions(),
        "init_grads": Assumptions(gradient_scale="init", propagation=Propagation(default=None)),
        "indep_act_beta_half": Assumptions(activation_alignment="independent", value_independence="1/2"),
        "aligned_depth_indep_update": Assumptions(depth_alignment="aligned", local_depth_alignment="independent"),
    }
    full = {"deep", "transformer", "attn_plain", "mlp2_relu"}     # graphs also run with every assumption set

    def show(d):
        out = []
        for n, r in d.params.items():
            out.append(f"  param {n}: sigma={r.sigma} mu={r.mu} grad_out={r.grad_out} act={r.activation} "
                       f"struct={r.structure}")
        for name in ("forward", "delta", "own", "grad"):
            for t, v in getattr(d, name).items():
                if t in {op.output.name for op in d.graph.losses.values()}:
                    continue
                out.append(f"  {name} {t}: {v}")
        out.append(f"  issues={d.issues}")
        out.append(f"  factors={dict(d.factors)}")
        out.append(f"  coupled={d.coupled}")
        return "\n".join(out)

    buf = []
    for gname, make in graphs.items():
        for aname, a in assumption_sets.items():
            if aname != "default" and gname not in full:
                continue
            for oname, opt in optimizers.items():
                head = f"=== {gname} / {oname} / {aname}"
                try:
                    d = derive_for(make(), opt, a)
                except Exception as e:
                    buf.append(head + f"\n  ERROR {type(e).__name__}: {e}")
                    continue
                buf.append(head + "\n" + show(d))
                for gauge in (MultiplierFree(), UnitInit()):
                    for ts in (None, TrainingScale(), TrainingScale("signal")):
                        try:
                            t = format_table(parameterize(d, opt, gauge, ts))
                        except Exception as e:
                            t = f"ERROR {type(e).__name__}: {e}"
                        buf.append(f"--- rules {gauge.name} {ts}\n{t}")
    # the optimizer calculus on its own
    g, fi, fo = Mono.of(gradient=1, width=-1), Mono.of(width=1), Mono.of(width=1, depth=1)
    transforms = {"id": Identity(), "adam": Elementwise(), "lion": Elementwise(damped=False),
                  "adafactor": Elementwise(power=2), "muon": Orthogonal(), "muon1": Orthogonal("one"),
                  "sh": Kronecker(0.25, 0.25), "sh2": Kronecker(0.5, 0.5), "shfull": Kronecker(0.25, 0.25, rank="full"),
                  "shblock": Kronecker(0.25, 0.25, block=(Mono.of(block=1), Mono.of(block=1))),
                  "soap": Rotated(True, True), "soapL": Rotated(True, False),
                  "soapfull": Rotated(True, True, rank="full"),
                  "soapspread": Rotated(True, True, spread=(rules.frac("3/4"), 0)),
                  "graft": Grafted(Elementwise(), Kronecker(0.25, 0.25))}
    for n, t in transforms.items():
        buf.append(f"calc {n}: entry={t.entry(g, fi, fo)} eps={t.eps(g, fi, fo)} struct={t.structure}")
    for e in (0, 1, -1):
        for p in (None, 1, 2):
            for reg in ("noise", "signal"):
                buf.append(f"sde e={e} p={p} {reg}: {sde.schedule(scale=TrainingScale(reg), update_power=e, eps_power=p)}")
    buf.append(f"sde legacy: {sde.schedule(True)} {sde.schedule(False)}")
    buf.append(f"anytime: {sde.anytime(sde.schedule(True), 4e9, 1e9)}")
    n = Mono.of(width=1)
    P = Mono.of(positions=1)
    for how in ("aligned", "independent", "diluted", "1/2", "1/3"):
        buf.append(f"sum_gains {how}: {rules.sum_gains(n, how, P)}")
    for how in ("aligned", "independent", "sign", "flat"):
        buf.append(f"update_gains {how}: {rules.update_gains(n, n * 2, how, P)}")
    buf.append(f"init_gain: {rules.init_gain(n)}")
    return "\n".join(buf) + "\n"


# ======================================================================================================
# execution
# ======================================================================================================

UNIT_GAUGE_OPTIMIZERS = ("adam", "hyperp", "synthesis")
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}


def _model_cases():
    """GraphModel cases: name -> (graph builder, base sizes, base depth per stream)."""
    from tests import models as M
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
    from tensor_engine.calculus import (ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Kronecker,
                                        Sphere)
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


RULE_FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta")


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
    from tensor_engine.parameterize import UnitInit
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
                    "rules": {n: {"shape": r.shape, "plain_step": r.plain_step,
                                  **{f: _mono_json(getattr(r, f)) for f in RULE_FIELDS}}
                              for n, r in rules.items()},
                }
    _write_frozen_rules(frozen)


def format_frozen_rules() -> None:
    """Reformat the frozen table without re-deriving or changing its data."""
    _write_frozen_rules(json.loads(FROZEN_RULES.read_text(encoding="utf-8")))


def _load_frozen():
    from tensor_engine.parameterize import Rule
    raw = json.loads(FROZEN_RULES.read_text(encoding="utf-8"))
    out = {}
    for key, entry in raw.items():
        if "error" in entry:
            out[key] = entry["error"]
            continue
        rules = {n: Rule(n, r["shape"], plain_step=r["plain_step"], **{f: _mono(r[f]) for f in RULE_FIELDS})
                 for n, r in entry["rules"].items()}
        out[key] = (SimpleNamespace(factors={n: _mono(m) for n, m in entry["factors"].items()}), rules)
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
    out = [f"  axes seq={graph.seq} positions={graph.positions} depth_dilution={graph.depth_dilution}"]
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
    from tests.hdit import HDiT
    from tests.torch_models import CNN, GPT, MLP, Llama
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
        # BatchNorm and pooling lack execution.
        "cnn": lambda: trace(CNN, lambda m: (torch.randn(2, 3, 8, 8),), (32, 64), {"x": "BCHW"}, check=False),
        "llama_gqa": lambda: trace(lambda w: Llama(w, kv_heads=max(1, w // 32)), llama_tokens, (32, 64),
                                    {"idx": "BT"}),
        "llama": lambda: trace(Llama, llama_tokens, (32, 64), {"idx": "BT"}),
        "hdit": lambda: trace(HDiT, images, (32, 64), {"x": "BCHW", "c_noise": "BF"}, check=False),
        "hdit_stacks": lambda: trace(HDiT, images, (32, 64), {"x": "BCHW", "c_noise": "BF"},
                                     stacks={"down": "depth_outer", "up": "depth_outer", "mid": "depth_mid"}, check=False),
        "hdit_axes": lambda: trace(HDiT, images, None, {"x": "BCHW", "c_noise": "BF"},
                                   axes={"width_outer": (32, 64), "width_mid": (64, 128)}, check=False),
        # the cross-architecture suite's models (experiments/models), one block per stack
        # ViT requires mean-pool execution; ResNet requires BatchNorm execution.
        "vit": lambda: trace(lambda w: ViT(w, n_layer=1), cifar, (64, 128), {"x": "BCHW"},
                             stacks={"blocks": "depth"}, check=False),
        "resnet": lambda: trace(lambda w: ResNet(w, n_layer=1), cifar, (16, 32), {"x": "BCHW"},
                                stacks={"blocks": "depth"}, check=False),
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

    from tensor_engine.torch_model import GraphModel, Shape, param_groups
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
                    groups = param_groups(model, 0.01, 1e-8, optimizer=opt)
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
                    for name, vals in model.predicted_rms(8, with_rho=True).items():
                        out.append(f"  rms {name} " + " ".join(f"({_fl(r)},{_fl(p)})" for r, p in vals))
                try:
                    eopt = EngineOptimizer(groups)
                    losses = []
                    for _ in range(3):
                        outputs, _ = model(tokens)
                        loss = model.objective(outputs, tokens % outputs[0].shape[-1])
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


def _engine_groups(cfg):
    """The matrices updated as ``cfg`` says, the vector by its transform's vector rule."""
    w, w3, b = _params()
    groups = [{"params": [w], "lr": 0.05, "eps": 1e-8, "out_ndim": 1, **cfg},
              {"params": [w3], "lr": 0.03, "eps": 1e-8, "out_ndim": 2, **cfg},
              {"params": [b], "lr": 0.02, "eps": 1e-8, "out_ndim": 1, "transform": cfg["transform"].vectors(),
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

    def run(label, cfg, steps=5, **kwargs):
        torch.manual_seed(0)
        params, groups = _engine_groups(cfg)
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
            # (the `sf=False` suffix of these labels, here and in the walk section, is from the days when
            # schedule-free runs were dumped too; kept so the golden file's lines do not change)
            run(f"engine {dname} {sname} sf=False", {"transform": transform, **scfg})
    run("engine adam free betas/momentum/eps", {"transform": transforms["adam"], **spheres["free"]},
        betas=(0.8, 0.9), eps=1e-6)
    run("engine muon free momentum", {"transform": transforms["muon"], **spheres["free"]}, momentum=0.5)

    # lr-free: DoG angles, anytime confinement
    muon, adam, lion, soap = (transforms[k] for k in ("muon", "adam", "lion", "soap"))
    for label, cfgs, kwargs in (
            ("muon+adam", ({"transform": muon, **spheres["matrix_norm"]}, {"transform": adam, **spheres["row_out_norm"]}),
             {}),
            ("adam", ({"transform": adam, **spheres["matrix_norm"]},) * 2, {}),
            ("lion+soap", ({"transform": lion, **spheres["matrix_norm"]}, {"transform": soap, **spheres["row_in_norm"]}),
             {"measure_every": 2}),
            ("anytime muon+adam", ({"transform": muon, **spheres["matrix_norm"]},
                                   {"transform": adam, **spheres["matrix_norm"]}),
             {"anytime": True, "window": 10, "check_every": 5, "average_power": (8.0, 2.0)}),
    ):
        torch.manual_seed(0)
        w, w3, b = _params()
        groups = [{"params": [w], "lr": 1.0, "eps": 1e-8, "out_ndim": 1, **cfgs[0]},
                  {"params": [w3], "lr": 0.5, "eps": 1e-8, "out_ndim": 2, **cfgs[1]},
                  {"params": [b], "lr": 2.0, "eps": 1e-8, "out_ndim": 1, "transform": adam, "sphere": False,
                   "per": "matrix", "step": "raw"}]
        try:
            opt = EngineOptimizer(groups, lr_free=True, **kwargs)
            line = [f"walk(1,10,100)={' '.join(_fl(opt.walk(t)) for t in (1, 10, 100))} window={opt.window} check_every={opt.check_every}",
                    "windows=" + " ".join(_fl(x) for x in opt.walk_window)]
            angles = []
            for s in range(40 if opt.anytime else 12):
                _grads((w, w3, b), s)
                angles.append(opt.angle)
                opt.step()
            out.append(f"lrfree {label}: " + " ".join(line))
            out.append("  angles " + " ".join(_fl(a) for a in angles))
            out.append(f"  r_max={_fl(opt.r_max)} displacement={_fl(opt.displacement())}")
            if opt.anytime:
                out.append(f"  t0={opt.t0} eta0={opt.eta0!r}")
                for r in opt.average_powers:
                    with opt.use_average(r):
                        out.append(f"  avg{r} {_vals(w)}")
            out += [f"  p{k} {_vals(p)}" for k, p in enumerate((w, w3, b))]
        except Exception as e:
            out.append(f"lrfree {label}: ERROR {type(e).__name__}: {e}")

    # every kind with default and non-default transform settings on free groups (the matrices the transform, the
    # vector its vector rule). The numbers are those the removed ChainOptimizer produced for the same runs.
    default_settings = dict(stat_beta=0.99, momentum=0.95, e_left=0.25, e_right=0.25, every=10)
    for kind in ("sgd", "adam", "lion", "muon", "shampoo", "soap"):
        for settings, betas in (({}, (0.9, 0.99)),
                                ({"momentum": 0.5, "e_left": 0.5, "e_right": 0.25, "every": 2, "stat_beta": 0.9},
                                 (0.8, 0.95))):
            torch.manual_seed(0)
            w, w3, b = _params()
            transform = transform_named(kind, **{**default_settings, **settings})
            groups = [{"params": [w], "lr": 0.05, "eps": 1e-8, "transform": transform, "out_ndim": 1},
                      {"params": [w3], "lr": 0.03, "eps": 1e-6, "transform": transform, "out_ndim": 2},
                      {"params": [b], "lr": 0.02, "eps": 1e-8, "transform": transform.vectors()}]
            opt = EngineOptimizer(groups, betas=betas, momentum=None)
            for s in range(5):
                _grads((w, w3, b), s)
                opt.step()
            out.append(f"engine {kind} settings {sorted(settings)} betas={betas}:")
            out += [f"  p{k} {_vals(p)}" for k, p in enumerate((w, w3, b))]
    return out


# ----- noise walks -------------------------------------------------------------------------------------

def walk_section() -> list[str]:
    import numpy as np

    from tensor_engine import newton_schulz, walk
    from tensor_engine.torch_optim import momentum_walk
    from tests.walk_simulation import noise_walk as simulate
    out = []
    rhos = np.array([-0.5, 0.0, 0.1, 0.5, 0.9, 0.99])
    transforms = _transforms()
    for direction, transform in transforms.items():
        f = walk.momentum_filter(transform, (0.9, 0.99))
        out.append(f"filter {direction} sf=False: {' '.join(_fl(x) for x in f)} "
                   f"lag={' '.join(_fl(x) for x in walk.lag_correlation(*f))}")
        for shape in ((16, 16), (8, 32)):
            out.append(f"map {direction} {shape}: {' '.join(_fl(x) for x in transform.correlation_map(*shape)(rhos))}")
            for per, side in (("matrix", "in"), ("row", "in"), ("row", "out")):
                group = {"transform": transform, "sphere": True, "per": per, "side": side, "step": "normalized"}
                w = walk.noise_walk(*shape, group, (1, 2, 10, 100), betas=(0.9, 0.99))
                out.append(f"walk {direction} {shape} {per}/{side} sf=False: "
                           + " ".join(f"{k}:{_fl(v)}" for k, v in w.items()))
    for shape in ((16, 16), (8, 32), (64, 16)):
        out.append(f"linear fraction {shape}: {_fl(newton_schulz.orthogonal_linear_fraction(*shape))}")
    out.append("momentum_walk " + " ".join(_fl(momentum_walk(t, b)) for t in (1, 3, 100) for b in (0.0, 0.9, 0.95)))
    for direction in ("adam", "muon", "lion"):
        group = {"transform": transforms[direction], "sphere": True, "per": "matrix", "step": "normalized"}
        sim = simulate((8, 8), group, (1, 5, 10), steps=60)
        out.append(f"simulated {direction} sf=False: " + " ".join(f"{k}:{_fl(v)}" for k, v in sim.items()))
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
        lines += walk_section()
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
