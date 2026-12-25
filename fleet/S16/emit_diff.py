"""F200-S16: build the optimizer every public way on five models at two widths and diff every per-parameter
lr / eps / weight decay / betas / init std / multiplier against the derivation's coefficient at the user's size.

Usage: python fleet/S16/emit_diff.py [case ...]   (writes fleet/S16/out/<case>.json, prints disagreements)
"""
import copy
import json
import math
import sys
import traceback
import warnings
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import (ADAM, CROSS_ENTROPY, MSE, PRESETS, EngineOptimizer, Undetermined, codegen,
                           coefficient_premises, derive_for, export_rules, factor_branches, load_rules, parameterize,
                           read_optimizer, trace)
from tensor_engine.model_zoo.torch_models import GPT

warnings.simplefilter("ignore")
LR, EPS, BETAS, WD = 3e-3, 1e-8, (0.9, 0.99), 0.01
OUT = Path(__file__).parent / "out"


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width)
        self.fc2 = nn.Linear(width, width)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


class Block(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width), nn.RMSNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(width, 4 * width, bias=False), nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        batch, seq, _ = x.shape
        z = self.attn_norm(x)
        q, k, v = (proj(z).view(batch, seq, self.heads, -1).transpose(1, 2) for proj in (self.q, self.k, self.v))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape))
        return x + self.down(F.gelu(self.up(self.mlp_norm(x))))


class Decoder(nn.Module):
    def __init__(self, width, depth, vocab=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class MoE(nn.Module):
    """Embedding -> sigmoid router -> top-k -> gathered expert matrices by bmm -> residual -> head."""

    def __init__(self, width, members=4, k=2):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, members, bias=False)
        self.up = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)
        self.k = k

    def forward(self, tokens):
        h = self.embed(tokens)
        b, t, d = h.shape
        x = h.reshape(-1, d)
        weights, members = torch.topk(torch.sigmoid(self.router(x)), self.k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        ids = members.reshape(-1)
        rows = x.repeat_interleave(self.k, dim=0)
        y = torch.bmm(self.up[ids], rows.unsqueeze(-1)).squeeze(-1)
        y = torch.bmm(self.down[ids], F.gelu(y).unsqueeze(-1)).squeeze(-1) * weights.reshape(-1).unsqueeze(-1)
        return self.head(h + y.view(-1, self.k, d).sum(1).reshape(b, t, d))


X = torch.randn(32, 8)
IDS = torch.randint(0, 32, (8, 16))
TOK = torch.randint(0, 64, (2, 16))

# name -> (build(**scale), example, layouts, trace kwargs, optimizer, gauge, the two target scales, reference)
CASES = {
    "mlp": (MLP, lambda m: (X,), {"x": "BF"}, dict(widths=(8, 16), objective=MSE), ADAM, None,
            ({"width": 32}, {"width": 128}), {"width": 16}),
    "decoder": (Decoder, lambda m: (IDS,), {"ids": "BT"},
                dict(widths=None, axes={"width": (16, 32), "depth": (1, 2)}, objective=CROSS_ENTROPY), ADAM, None,
                ({"width": 64, "depth": 2}, {"width": 128, "depth": 4}), {"width": 32, "depth": 2}),
    "moe": (MoE, lambda m: (IDS,), {"tokens": "BT"}, dict(widths=(8, 16), objective=CROSS_ENTROPY), ADAM, None,
            ({"width": 32}, {"width": 64}), {"width": 16}),
    "tied": (lambda width: GPT(width, n_layer=1, tied=True), lambda m: (TOK,), {"idx": "BT"},
             dict(widths=(32, 64), objective=CROSS_ENTROPY), ADAM, None, ({"width": 96}, {"width": 128}),
             {"width": 64}),
    "tied_unit": (lambda width: GPT(width, n_layer=1, tied=True), lambda m: (TOK,), {"idx": "BT"},
                  dict(widths=(32, 64), objective=CROSS_ENTROPY), ADAM, PRESETS["unit"].gauge,
                  ({"width": 96}, {"width": 128}), {"width": 64}),
    "hyperp": (MLP, lambda m: (X,), {"x": "BF"}, dict(widths=(8, 16), objective=MSE), PRESETS["hyperp"].optimizer,
               None, ({"width": 32}, {"width": 128}), {"width": 16}),
    "ngpt": (lambda width: GPT(width, n_layer=1), lambda m: (TOK,), {"idx": "BT"},
             dict(widths=(32, 64), objective=CROSS_ENTROPY), PRESETS["ngpt"].optimizer, None,
             ({"width": 96}, {"width": 128}), {"width": 64}),
}


def scalars(groups):
    """name -> the scalars an optimizer reads of each group."""
    out = {}
    for g in groups:
        betas = g.get("betas")
        out[g["name"]] = {"lr": g["lr"], "eps": g.get("eps"), "weight_decay": g.get("weight_decay"),
                          "betas": None if betas is None else tuple(betas)}
    return out


def by_tensor(optimizer, model):
    """An optimizer's groups read back by the tensor each steps (a way that loses the ``name`` key)."""
    names = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(p), name)
    groups = []
    for g in optimizer.param_groups:
        for p in g["params"]:
            groups.append({**g, "name": names[id(p)]})
    return scalars(groups)


def render(value, ratios, base):
    """A rule coefficient at ``ratios`` times ``base``: the derivation's value at the user's size."""
    if value is None or isinstance(value, Undetermined):
        return value if value is None else f"undetermined: {value.reason}"
    return value.value(ratios, base)


class Case:
    def __init__(self, name):
        self.name = name
        (self.build, self.example, self.layouts, kwargs, self.optimizer, self.gauge, self.scales,
         self.reference) = CASES[name]
        kwargs = dict(kwargs)
        widths = kwargs.pop("widths")
        self.traced = trace(self.build, self.example, widths, self.layouts, **kwargs)
        self.derivation = derive_for(self.traced.graph, self.optimizer)
        self.rules = (parameterize(self.derivation, self.optimizer) if self.gauge is None
                      else parameterize(self.derivation, self.optimizer, self.gauge))
        document = json.loads(json.dumps(export_rules(self.derivation, self.rules, optimizer=self.optimizer,
                                                      base_sizes=self.traced.bases,
                                                      **({} if self.gauge is None else {
                                                          "gauge": self.gauge,
                                                          "base_dims": self.traced.base_sizes}))))
        self.loaded = load_rules(document)
        self.unit = {} if self.gauge is None else {"derivation": self.derivation, "seq_len": 16}

    def model(self, scale, rules=None, apply=True):
        torch.manual_seed(0)
        model = self.build(**scale)
        if apply:
            self.traced.apply_multipliers(model, rules or self.rules, scale, factors=self.derivation.factors,
                                          branches=factor_branches(self.derivation), **self.unit)
        return model

    def groups(self, scale, rules=None, model=None, reference=None, **kwargs):
        model = model or self.model(scale, rules)
        kwargs = {"base_lr": LR, "base_eps": EPS, "base_betas": BETAS, "base_weight_decay": WD, **kwargs}
        return self.traced.param_groups(model, rules or self.rules, scale, reference=reference or self.reference,
                                        **kwargs), model

    # the ways -----------------------------------------------------------------------------------------------------
    def way_engine(self, scale):
        groups, _ = self.groups(scale, optimizer=self.optimizer)
        return scalars(EngineOptimizer(groups).param_groups)

    def way_stock(self, scale):
        groups, model = self.groups(scale, stock=True)
        return by_tensor(getattr(torch.optim, groups[0]["stock"])(groups), model)

    def way_stock_descriptor(self, scale):
        groups, model = self.groups(scale, stock=True, optimizer=self.optimizer)
        return by_tensor(getattr(torch.optim, groups[0]["stock"])(groups), model)

    def way_loaded_engine(self, scale):
        groups, _ = self.groups(scale, self.loaded.rules, optimizer=self.optimizer)
        return scalars(EngineOptimizer(groups).param_groups)

    def way_loaded_stock(self, scale):
        groups, model = self.groups(scale, self.loaded.rules, stock=True)
        return by_tensor(getattr(torch.optim, groups[0]["stock"])(groups), model)

    def _generated(self, scale, rules, premises):
        model = self.model(scale, apply=False)
        code = codegen.generate(self.traced, model, rules, scale, LR, EPS, factors=self.derivation.factors,
                                base_weight_decay=WD, reference=self.reference, base_betas=BETAS, premises=premises,
                                branches=factor_branches(self.derivation), **self.unit)
        namespace = code.load()
        namespace["set_multipliers"]({})
        namespace["apply_multipliers"](model)
        namespace["init_"](model)
        return code, namespace, model

    def way_codegen(self, scale):
        _, namespace, model = self._generated(scale, self.rules, coefficient_premises(self.derivation))
        return by_tensor(namespace["optimizer"](model), model)

    def way_codegen_loaded(self, scale):
        _, namespace, model = self._generated(scale, self.loaded.rules, self.loaded.premises)
        return by_tensor(namespace["optimizer"](model), model)

    def way_read_optimizer(self, scale):
        """The user's own AdamW read back as bases (`read_optimizer`), then the groups of its descriptor."""
        if self.optimizer is not ADAM:
            raise NotImplementedError("not applicable: torch.optim has no class for this descriptor")
        model = self.model(scale)
        reading = read_optimizer(torch.optim.AdamW(model.parameters(), lr=LR, eps=EPS, betas=BETAS, weight_decay=WD),
                                 self.traced, model)
        derivation = derive_for(self.traced.graph, reading.optimizer)
        rules = parameterize(derivation, reading.optimizer)
        groups = self.traced.param_groups(model, rules, scale, reference=self.reference, stock=True, **reading.bases)
        return by_tensor(torch.optim.AdamW(groups), model)

    def way_base_mappings(self, scale):
        """Every base value as a mapping from engine name (the per-name form) to the same value."""
        names = list(self.rules)
        groups, _ = self.groups(scale, optimizer=self.optimizer, base_lr=dict.fromkeys(names, LR),
                                base_eps=dict.fromkeys(names, EPS), base_betas=dict.fromkeys(names, BETAS),
                                base_weight_decay=dict.fromkeys(names, WD))
        return scalars(EngineOptimizer(groups).param_groups)

    def way_two_hop(self, scale):
        """Transfer reference -> the other target -> this target: must equal the direct transfer (one anchor)."""
        middle = next(s for s in self.scales if s != scale)
        first, _ = self.groups(middle, optimizer=self.optimizer)
        base = {key: {} for key in ("base_lr", "base_eps", "base_betas", "base_weight_decay")}
        for g in first:
            name = self.traced.engine_name(g["name"])
            base["base_lr"][name] = g["lr"]
            base["base_eps"][name] = g.get("eps")
            base["base_betas"][name] = tuple(g["betas"])
            base["base_weight_decay"][name] = g["weight_decay"]
        for name in self.rules:         # parameters without a group still need an entry
            base["base_lr"].setdefault(name, LR)
            base["base_eps"].setdefault(name, EPS)
            base["base_betas"].setdefault(name, BETAS)
            base["base_weight_decay"].setdefault(name, WD)
        groups, _ = self.groups(scale, optimizer=self.optimizer, reference=middle, **base)
        return scalars(EngineOptimizer(groups).param_groups)

    WAYS = ("engine", "stock", "stock_descriptor", "loaded_engine", "loaded_stock", "codegen", "codegen_loaded",
            "read_optimizer", "base_mappings", "two_hop")

    # the derivation's values --------------------------------------------------------------------------------------
    def expected(self, scale):
        model = self.model(scale, apply=False)
        at, tuned = self.traced.ratios(scale, set()), self.traced.ratios(self.reference, set())
        ratios = {axis: at[axis] / tuned[axis] for axis in at}
        out = {}
        for key, p in model.named_parameters():
            rule = self.rules[self.traced.engine_name(key)]
            if not p.requires_grad or rule.lr is None:
                continue
            complements = [render(getattr(rule, f"one_minus_beta{i}"), ratios, 1 - Fraction(b))
                           for i, b in enumerate(BETAS, 1)]
            out[key] = {"lr": render(rule.lr, ratios, LR), "eps": render(rule.eps, ratios, EPS),
                        "weight_decay": 0.0 if rule.weight_decay is None else render(rule.weight_decay, ratios, WD),
                        "betas": tuple(c if isinstance(c, str) else float(1 - Fraction(c)) for c in complements)}
        return out

    def init_and_multipliers(self, scale):
        """Per way: each stored parameter's executed init RMS and each parameter multiplier, against the rule at the
        trace's base (init: the base build's recorded std; multipliers: 1)."""
        at = self.traced.ratios(scale, set())
        out = {}
        model = self.model(scale)
        self.traced.init_(model, self.rules, scale)
        plan = self.traced.init_plan(model, self.rules, scale)
        out["traced"] = self._read_setup(model, plan, self.traced.parameter_multipliers(
            self.model(scale, apply=False), self.rules, at, **self.unit) if not self.unit else None)
        model = self.model(scale, self.loaded.rules)
        self.traced.init_(model, self.loaded.rules, scale)
        out["loaded"] = self._read_setup(model, self.traced.init_plan(model, self.loaded.rules, scale), None)
        try:
            code, _, model = self._generated(scale, self.rules, coefficient_premises(self.derivation))
            out["codegen"] = self._read_setup(model, code.init, code.parameter_multipliers)
        except Exception as error:      # codegen renders stock groups only: refused for a sphere (documented)
            self.setup_refused = f"{type(error).__name__}: {str(error)[:200]}"
        expected = {}
        for name, kind, value in plan:
            rule = self.rules[self.traced.engine_name(name)]
            base_kind, base = self.traced.base_init[self.traced.engine_name(name)]
            expected[name] = {"kind": kind, "init": 0.0 if rule.init_std is None or kind == "zero" else
                              render(rule.init_std, at, 1.0 if self.unit else base),
                              "multiplier": render(rule.multiplier, at, 1.0)}
        return out, expected

    @staticmethod
    def _read_setup(model, plan, multipliers):
        from tensor_engine.setup_runtime import parameters, unique
        stored = unique(parameters(model))
        result = {}
        for name, kind, value in plan:
            p = stored[name]
            result[name] = {"kind": kind, "planned": value if not isinstance(value, tuple) else value[0],
                            "executed_rms": float(p.detach().double().pow(2).mean().sqrt()), "numel": p.numel()}
        applied = {}
        for module_name, module in model.named_modules():
            for tensor_name, chain in getattr(module, "parametrizations", {}).items():
                key = f"{module_name}.{tensor_name}".lstrip(".")
                applied[key] = [float(s.value) for s in chain if hasattr(s, "value")]
        return {"init": result, "applied_multipliers": applied,
                "planned_multipliers": None if multipliers is None else {k: float(v) for k, v in multipliers.items()}}


def close(a, b, tolerance=1e-12):
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=tolerance, abs_tol=0.0)
    return a == b


def run(name):
    case = Case(name)
    report = {"case": name, "scales": [], "rules": {n: {c: str(getattr(r, c)) for c in (
        "multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")}
        for n, r in case.rules.items()}}
    problems = []
    for scale in case.scales:
        entry = {"scale": scale, "reference": case.reference, "ways": {}, "refused": {}}
        expected = entry["expected"] = case.expected(scale)
        for way in Case.WAYS:
            try:
                entry["ways"][way] = got = getattr(case, f"way_{way}")(scale)
            except Exception as error:      # a refusal is recorded with its reason, and judged in the report
                entry["refused"][way] = f"{type(error).__name__}: {str(error)[:400]}"
                continue
            if got.keys() != expected.keys():
                problems.append((name, scale, way, "parameter set", sorted(got.keys() ^ expected.keys())))
            for key in got.keys() & expected.keys():
                for field, value in got[key].items():
                    want = expected[key][field]
                    if field == "eps" and value is None and way.startswith(("stock", "loaded_stock", "codegen")):
                        continue
                    tolerance = 1e-9 if way == "two_hop" else 1e-12
                    if not close(value, want, tolerance):
                        problems.append((name, scale, way, f"{key}.{field}", {"got": value, "expected": want}))
        try:
            setups, wanted = case.init_and_multipliers(scale)
            entry["setup"], entry["setup_expected"] = setups, wanted
            for way, setup in setups.items():
                for key, cell in setup["init"].items():
                    want = wanted[key]["init"]
                    if not close(cell["planned"], want, 1e-12):
                        problems.append((name, scale, f"init/{way}", f"{key}.planned", {"got": cell["planned"],
                                                                                         "expected": want}))
                    # the executed draw: its RMS within 6 standard errors of the planned std (Gaussian entries)
                    if cell["kind"] in ("normal", "rescaled") and isinstance(want, float) and want > 0:
                        slack = 6 / math.sqrt(2 * cell["numel"]) if cell["kind"] == "normal" else 1e-6
                        if abs(cell["executed_rms"] / want - 1) > slack:
                            problems.append((name, scale, f"init/{way}", f"{key}.executed", {
                                "got": cell["executed_rms"], "expected": want}))
                    if cell["kind"] == "zero" and cell["executed_rms"] != 0:
                        problems.append((name, scale, f"init/{way}", f"{key}.executed", {"got": cell["executed_rms"],
                                                                                          "expected": 0.0}))
                for key, values in setup["applied_multipliers"].items():
                    want = wanted[key.replace(".parametrizations", "")]["multiplier"] if not case.unit else None
                    product = math.prod(values)
                    if want is not None and not close(product, want, 1e-12):
                        problems.append((name, scale, f"multiplier/{way}", key, {"got": product, "expected": want}))
        except Exception as error:
            entry["refused"]["setup"] = f"{type(error).__name__}: {str(error)[:400]}"
            traceback.print_exc()
        report["scales"].append(entry)
    report["problems"] = problems
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"== {name}: {len(problems)} disagreement(s)")
    for problem in problems[:40]:
        print("  ", problem)
    for entry in report["scales"]:
        for way, why in entry["refused"].items():
            print(f"   refused {entry['scale']} {way}: {why[:260]}")
    return problems


if __name__ == "__main__":
    for chosen in sys.argv[1:] or CASES:
        try:
            run(chosen)
        except Exception:
            print(f"== {chosen}: case failed")
            traceback.print_exc()
