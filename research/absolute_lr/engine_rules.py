"""Engine-derived Adam lr / init rules for the three Llama-skeleton models, at two choices of trace bases."""
import json
import traceback
from pathlib import Path

import torch

from llama import Llama
from tensor_engine import ADAM, MultiplierFree, TrainingScale, derive_for, format_table, parameterize, trace
from tensor_engine.sde import parameter_exposures

torch.set_num_threads(1)
WIDTH, DEPTH, VOCAB, SEQ, HEAD_DIM = 64, 4, 64, 32, 16
BATCH, TOKENS = 16, 16 * 32 * 1000
ARCHS = {"dense": ("attention",), "gdn": ("gdn",) * 3 + ("attention",), "kda": ("kda",) * 3 + ("attention",)}
BASES = {"arms": (256, 512), "minimal": (64, 128)}    # arms.py traces (256, 512); smaller pairs fail: kv_heads = max(1, heads // 4) clamps
OUT = Path(__file__).parent / "logs"


def derive(mixers, widths, trace_depth):
    held = {} if trace_depth else {"depth": DEPTH}    # hybrids hold depth: it must be whole layer patterns
    build = lambda **sizes: Llama(**held, **sizes, vocab=VOCAB, seq=SEQ, head_dim=HEAD_DIM, mixers=mixers)
    example = lambda model: (torch.randint(0, VOCAB, (8, SEQ)),)
    axes = {"width": widths, **({"depth": (1, 2)} if trace_depth else {})}
    traced = trace(build, example, None, {"idx": "BT"}, axes=axes, scale_bases={"batch": BATCH, "tokens": TOKENS})
    derivation = derive_for(traced.graph, ADAM)
    exposures = parameter_exposures(traced.graph, derivation.trained_uses)
    training = TrainingScale.weak_force(*sorted({a for e in exposures.values() for a in e.scale.axes}))
    rules = parameterize(derivation, ADAM, MultiplierFree(), training=training)
    return traced, derivation, rules, axes


def run(mixers, widths, trace_depth, tables):
    traced, derivation, rules, axes = derive(mixers, widths, trace_depth)
    scale = {"width": WIDTH, "batch": BATCH, "tokens": TOKENS, **({"depth": DEPTH} if trace_depth else {})}
    torch.manual_seed(0)
    model = Llama(WIDTH, DEPTH, VOCAB, SEQ, HEAD_DIM, mixers=mixers)
    groups = {g["name"]: g for g in traced.param_groups(model, rules, scale, 1.0, 1e-8, base_betas=(0.9, 0.99))}
    tables.append(f"== traced axes {axes}\n{format_table(rules)}\n")
    params = {}
    for name, _ in model.named_parameters():
        rule = rules[traced.engine_name(name)]
        params[name] = {"lr_rule": str(rule.lr), "lr_multiplier": groups[name]["lr"], "init_std_rule": str(rule.init_std),
                        "multiplier_rule": str(rule.multiplier), "eps_rule": str(rule.eps)}
    return {"axes": {k: list(v) for k, v in axes.items()}, "params": params,
            "unresolved": [str(u) for u in derivation.unresolved], "stated": [str(s) for s in derivation.stated]}


def main():
    result, tables = {}, {}
    for arch, mixers in ARCHS.items():
        tables[arch] = []
        for base, widths in BASES.items():
            try:
                result.setdefault(arch, {})[base] = run(mixers, widths, arch == "dense", tables[arch])
            except Exception:
                result.setdefault(arch, {})[base] = {"error": traceback.format_exc()}
    (OUT / "engine_rules.json").write_text(json.dumps(result, indent=1))
    (OUT / "engine_rules_tables.txt").write_text("".join(f"##### {a}\n" + "\n".join(t) for a, t in tables.items()))


if __name__ == "__main__":
    main()
