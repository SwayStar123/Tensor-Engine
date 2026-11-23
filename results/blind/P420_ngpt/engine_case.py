"""P420 case ngpt: trace model.py under the engine's nGPT geometry; if the trace or its derivation is refused, freeze
the zoo graph `deep_transformer(stream="normalized", logit_scale=True, scale_heads=False)`, which model.py mirrors op
for op. The zoo answer is always written to engine/zoo/ for comparison."""
import json
import traceback
from pathlib import Path

import torch

from model import BATCH, SEQ, VOCAB, Model
from tensor_engine import PRESETS, derive_for, export_rules, format_table, lint, parameterize, trace
from tensor_engine.model_zoo import models as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "engine"
AXES = {"width": (32, 64), "depth": (1, 2)}
GEOMETRY = PRESETS["ngpt"]
OPT = GEOMETRY.optimizer
ZOO_NAMES = {"embed.weight": "embed", "head.weight": "unembed", "s_z": "logit_scale",
             **{f"blocks.0.{t}": z for t, z in (("q.weight", "W_q"), ("k.weight", "W_k"), ("v.weight", "W_v"),
                                                 ("o.weight", "W_o"), ("s_q", "q_norm"), ("s_k", "k_norm"),
                                                 ("alpha_attn", "step_attn"), ("up.weight", "W_up"),
                                                 ("down.weight", "W_down"), ("alpha_mlp", "step_mlp"))}}


def example(model):
    return (torch.randint(0, VOCAB, (BATCH, SEQ)),)


def write(out: Path, derivation, rules):
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.txt").write_text(format_table(rules) + "\n")
    (out / "stated.txt").write_text("".join(f"{a.name}: {a.statement}\n" for a in derivation.stated))
    (out / "names.json").write_text(json.dumps(ZOO_NAMES, indent=1))
    document = export_rules(derivation, rules, optimizer=OPT, base_sizes={"width": 32, "depth": 1},
                            gauge=GEOMETRY.gauge, include_provenance=False)
    (out / "rules.json").write_text(json.dumps(document, indent=1, default=str))
    for key in ("factors", "issues", "undetermined"):
        value = getattr(derivation, key, None)
        value = value() if callable(value) else value
        if value:
            (out / f"{key}.txt").write_text(f"{value}\n")


def probe_lerp():
    """Whether the torch.lerp form of the update (variant_lerp.py) traces and derives; outcome to engine/."""
    import variant_lerp
    try:
        traced = trace(lambda width, depth: variant_lerp.Model(width=width, depth=depth), example, None, {"idx": "BT"},
                       axes=AXES)
        report = format_table(parameterize(derive_for(traced.graph, OPT), OPT, GEOMETRY.gauge)) + "\n"
    except Exception:
        report = traceback.format_exc()
    (OUT / "variant_lerp.txt").write_text(report)


def freeze():
    OUT.mkdir(exist_ok=True)
    probe_lerp()
    zoo = M.deep_transformer(stream="normalized", logit_scale=True, scale_heads=False)
    zoo_derivation = derive_for(zoo, OPT)
    zoo_rules = parameterize(zoo_derivation, OPT, GEOMETRY.gauge)
    write(OUT / "zoo", zoo_derivation, zoo_rules)
    try:
        traced = trace(lambda width, depth: Model(width=width, depth=depth), example, None, {"idx": "BT"}, axes=AXES)
        derivation = derive_for(traced.graph, OPT)
        rules = parameterize(derivation, OPT, GEOMETRY.gauge)
    except Exception:
        (OUT / "trace_refusal.txt").write_text(traceback.format_exc())
        write(OUT, zoo_derivation, zoo_rules)
        try:
            findings = "".join(f"{finding}\n" for finding in lint(zoo, OPT, derivation=zoo_derivation))
        except Exception as error:
            findings = f"lint failed: {error!r}\n"
        (OUT / "lint.txt").write_text(f"(lint of the zoo graph)\n{findings}")
        print("FROZEN P420_ngpt (zoo graph; trace refused)")
        raise SystemExit(0)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT, model=Model(width=32, depth=1))
