"""P420 blind case `unit`: pre-norm GPT (RMSNorm, GELU MLP, learned positions, untied head) under the unit gauge
(`PRESETS["unit"]`), AdamW, width (heads grow at fixed head dim) x depth.

The model is traced with every knob `m_*` at 1, so the traced graph is the bare network; the unit gauge then puts each
use's whole multiplier (rule multiplier x unit factor) on its weight. model.py's knob `<path>.m_<x>` multiplies
`<path>.<x>.weight`; its base value is that parameter's engine multiplier at the base size (`knobs.txt` checks it)."""
import re
from pathlib import Path

import torch

import json

from tensor_engine import PRESETS, derive_for, export_rules, parameterize, trace

from model import SEQ, VOCAB, Model

AXES = {"width": (32, 64), "depth": (1, 2)}
BASE = {"width": 32, "depth": 1}
UNIT = PRESETS["unit"]
OPT = UNIT.optimizer
OUT = Path(__file__).resolve().parent / "engine"
SCALES = ({"width": 32, "depth": 1}, {"width": 64, "depth": 1}, {"width": 128, "depth": 1},
          {"width": 32, "depth": 2}, {"width": 32, "depth": 4}, {"width": 64, "depth": 2})


def knob(name: str) -> tuple[str, str]:
    """The module path and knob attribute multiplying parameter ``name`` (`<path>.<x>.weight` -> `<path>`, `m_<x>`)."""
    path, layer, _ = ("." + name).rsplit(".", 2)
    return path.lstrip("."), f"m_{layer}"


def bare(model: Model) -> Model:
    """``model`` with every knob at 1."""
    for name, _ in model.named_parameters():
        path, attr = knob(name)
        setattr(model.get_submodule(path), attr, 1.0)
    return model


def with_knobs(model: Model, values: dict[str, float]) -> Model:
    for name, value in values.items():
        path, attr = knob(name)
        setattr(model.get_submodule(path), attr, value)
    return model


def example(_model):
    return (torch.randint(0, VOCAB, (2, SEQ)),)


def diagnostics(traced, derivation, rules) -> str:
    """Per scale and parameter: the rule multiplier, the unit factor, their product (what the knob must be); then
    model.py as written against the engine-executed module at the base, and model.py with knobs at base x ratio^exponent
    against the engine-executed module at each scale (the unit factors' drift with size)."""
    lines = []
    base_knobs = None
    for scale in SCALES:
        ratios = traced.ratios(scale)
        model = bare(Model(**scale))
        unit = traced.unit_factors(model, rules, ratios, derivation, SEQ)
        total = {}
        lines.append(f"== scale {scale}")
        for name, _ in model.named_parameters():
            rule = rules[traced.engine_name(name)]
            mult = rule.multiplier.value(ratios)
            total[name] = mult * unit[name]
            lines.append(f"{name:28s} knob {'.'.join(filter(None, knob(name))):22s} exponent {str(rule.multiplier):16s}"
                         f" rule {mult:.6g}  unit {unit[name]!r}  total {total[name]!r}")
        if scale == BASE:
            base_knobs = total
        torch.manual_seed(0)
        stored = Model(**scale).state_dict()
        engine = bare(Model(**scale))
        engine.load_state_dict(stored)
        traced.apply_multipliers(engine, rules, scale, derivation.factors, derivation=derivation, seq_len=SEQ)
        predicted = {name: base_knobs[re.sub(r"^blocks\.\d+\.", "blocks.0.", name)]
                     * rules[traced.engine_name(name)].multiplier.value(ratios) for name in total}
        written = with_knobs(Model(**scale), predicted)
        written.load_state_dict(stored)
        idx = example(None)[0]
        with torch.no_grad():
            a, b = written(idx), engine(idx)
        lines.append(f"logits: model.py(knobs = base x ratio^exponent) vs engine-executed: max rel gap "
                     f"{float((a - b).abs().max() / b.abs().max()):.3g}; knob ratio total/predicted per param: "
                     + ", ".join(f"{n}={total[n] / predicted[n]:.6g}" for n in total if abs(total[n] / predicted[n] - 1) > 1e-9))
    written_base = {name: getattr(Model(**BASE).get_submodule(knob(name)[0]), knob(name)[1]) for name in base_knobs}
    lines.append("== model.py's written base knobs against the engine's base multipliers")
    lines += [f"{name:28s} written {written_base[name]!r} engine {base_knobs[name]!r}" for name in base_knobs]
    lines.append(f"init plan at base: {traced.init_plan(Model(**BASE), rules, BASE)}")
    return "\n".join(lines) + "\n"


def freeze():
    traced = trace(lambda width, depth: bare(Model(width=width, depth=depth)), example, None, {"idx": "BT"},
                   axes=AXES)
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT, UNIT.gauge)
    OUT.mkdir(exist_ok=True)
    (OUT / "knobs.txt").write_text(diagnostics(traced, derivation, rules))
    # freeze.py's export renders with the default gauge (`rules.json.error`): export under the unit gauge here
    base_dims = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    try:
        document = export_rules(derivation, rules, optimizer=OPT, base_sizes=traced.bases, gauge=UNIT.gauge,
                                base_dims=base_dims)
        (OUT / "rules_unit.json").write_text(json.dumps(document, indent=1, default=str))
    except Exception as error:
        (OUT / "rules_unit.json.error").write_text(repr(error))
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT, model=Model(**BASE))
