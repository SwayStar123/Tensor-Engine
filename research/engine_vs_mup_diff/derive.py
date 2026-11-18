"""Derive the engine's rules for the demo hybrids and the Kimi MoE and dump them as JSON (exponent per axis).

    python research/engine_vs_mup_diff/derive.py llama OUT_DIR     # dense / gdn / kda x adam, muon, soap
    python research/engine_vs_mup_diff/derive.py kimi CASE OUT_DIR  # CASE A..E: axis subsets, see CASES

The hybrid layers are `experiments/models/llama.py` of branch cl-131-demos (not on master): pass it as DEMO_LLAMA
(`git show origin/cl-131-demos:experiments/models/llama.py > $DEMO_LLAMA`, a file named demo_llama.py in a directory
on PYTHONPATH). Derivation only: no training, no engine change.
"""
import json
import sys
import time

import torch
import torch.nn as nn

from demo_llama import LlamaBlock
from tensor_engine import (ADAM, MUON, Assignment, Chain, MemoryClass, Mono, MultiplierFree, Rotated, TrainingScale,
                           derive_for, parameterize, trace)
from tensor_engine.geometry import both_fans_grow, is_matrix, is_vector
from tensor_engine.roles import stream_contacts
from tensor_engine.sde import parameter_exposures

AXES = ("width", "depth", "batch", "tokens", "experts", "granularity")
SEQ, VOCAB, HEAD_DIM = 32, 256, 16
OPTIMIZERS = {
    "adam": ADAM,
    "muon_assign": Assignment([(is_vector, ADAM, None), (both_fans_grow, MUON, None), (is_matrix, ADAM, None)],
                              "muon_hidden_adam_rest"),
    "muon_all": MUON,
    "soap_fixed": Chain(Rotated(True, True, memory_class=MemoryClass.FIXED), "soap_fixed"),
}


class Group(nn.Module):
    """One repeated block of the pattern: depth counts groups (one stack per trace)."""

    def __init__(self, width, mixers):
        super().__init__()
        self.layers = nn.ModuleList([LlamaBlock(width, HEAD_DIM, True, m) for m in mixers])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class GroupedLlama(nn.Module):
    def __init__(self, width, groups, mixers):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([Group(width, mixers) for _ in range(groups)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))


def cell(value):
    if value is None:
        return None
    if isinstance(value, Mono):
        return {a: str(value.get(a)) for a in AXES if value.get(a) != 0}
    return "TXT:" + str(value)[:160]


def derive(builder, axes, optimizer, training):
    torch.manual_seed(0)
    traced = trace(builder, lambda m: (torch.randint(0, VOCAB, (8, SEQ)),), None, {"idx": "BT"}, axes=axes,
                   scale_bases={"batch": 256, "tokens": 2**27})
    t0 = time.time()
    try:
        d = derive_for(traced.graph, optimizer)
    except Exception as error:
        return {"refused": str(error)[:400]}
    if d.unresolved:
        return {"unresolved": [str(u)[:300] for u in d.unresolved]}
    kwargs = {}
    if training:
        used = {a for e in parameter_exposures(d.graph, d.trained_uses).values() for a in e.scale.axes}
        kwargs["training"] = TrainingScale.weak_force(*sorted(used))
    rules = parameterize(d, optimizer, MultiplierFree(), **kwargs)
    contacts = stream_contacts(traced.graph)
    params = {}
    for name, r in rules.items():
        p = traced.graph.params[traced.engine_name(name)]
        params[name] = {
            **{c: cell(getattr(r, f)) for c, f in (("init", "init_std"), ("lr", "lr"), ("eps", "eps"),
                                                    ("wd", "weight_decay"), ("b1", "one_minus_beta1"),
                                                    ("b2", "one_minus_beta2"))},
            "shape": r.shape, "plain": r.plain_step, "fan_in_w": str(p.fan_in.get("width")),
            "fan_out_w": str(p.fan_out.get("width")), "matrix": p.is_matrix,
            "contacts": sorted(contacts.get(traced.engine_name(name), [])), "trainable": p.trainable}
    return {"stated": sorted({s.name for s in d.stated}), "params": params, "secs": round(time.time() - t0, 1)}


MIXERS = {"dense": ("attention",), "gdn": ("gdn",) * 3 + ("attention",), "kda": ("kda",) * 3 + ("attention",)}
KIMI = {"A": (dict(kda_layers=1), ("width", "depth", "experts", "granularity")), "B": (dict(), ("width", "depth")),
        "C": (dict(), ("width", "experts")), "D": (dict(), ("width", "granularity")),
        "E": (dict(kda_layers=1), ("width", "depth"))}
KIMI_DEFAULTS = {"width": 64, "depth": 2, "experts": 4, "granularity": 1}

if __name__ == "__main__":
    which, out = sys.argv[1], {}
    if which == "llama":
        for model, mixers in MIXERS.items():
            for opt, training in (("adam", True), ("muon_assign", False), ("muon_all", False), ("soap_fixed", False)):
                out[f"{model}/{opt}"] = derive(lambda width, depth: GroupedLlama(width, depth, mixers),
                                               {"width": (64, 128), "depth": (1, 2)}, OPTIMIZERS[opt], training)
        path = f"{sys.argv[2]}/llama.json"
    else:
        from experiments.models.kimi import KimiK3
        case = sys.argv[2]
        options, axes = KIMI[case]
        ranges = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}
        for opt, training in (("adam", True), ("muon_assign", False)):
            out[f"kimi{case}/{opt}"] = derive(lambda **sizes: KimiK3(**{**KIMI_DEFAULTS, **sizes}, **options),
                                              {a: ranges[a] for a in axes}, OPTIMIZERS[opt], training)
        path = f"{sys.argv[3]}/kimi_{case}.json"
    json.dump(out, open(path, "w"), indent=1)
