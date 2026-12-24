"""Behaviour dump: golden outputs that behaviour-preserving refactors must reproduce byte for byte.

Two sections, compared with their golden files by `tests/test_behaviour_dump.py`:

* ``derivation`` (tests/golden/derivation/, one file per shard): per derivation-grid graph
  (`tests/derivation_grid.py`, ``<graph>.txt``), derived exponents and rendered rules for its optimizers x
  assumption sets x gauges x training scales; ``calculus.txt``, the optimizer calculus on its own, the
  batch / duration schedules and the rule helpers; ``rank_auto.txt``, the rank="auto" cases; ``preconditioners.txt``,
  a grid graph under the execution cases' preconditioning optimizers; ``traced_hdit.txt``, HDiT through the frontend.
  Changes whenever a rule changes (rules.py,
  calculus.py, solve.py): regenerate it after an intended change. A change shows which models moved, and changes to
  different models never conflict.
* ``execution`` (tests/golden/execution.txt): what the torch side executes. Traced graphs (frontend)
  and their stream sides, param-group configs, fixed-seed optimizer steps (`EngineOptimizer`:
  every direction x sphere x per / side x step combination, every kind's settings), the transforms' momentum
  filters and correlation maps, `GraphModel` forward and predicted RMS. It does not
  depend on the rules: models and groups are built from rule tables frozen in
  tests/golden/execution_rules.json (rewritten only by ``--freeze-rules``), so a rule change does not
  move it.

    python tools/behaviour_dump.py derivation [--update] [--only SHARD ...]
    python tools/behaviour_dump.py execution [--update] [--freeze-rules]
    python tools/behaviour_dump.py execution --format-rules

Without --update the dump is written to stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

GOLDEN = REPO / "tests" / "golden"
DERIVATION = GOLDEN / "derivation"
FROZEN_RULES = GOLDEN / "execution_rules.json"


# ======================================================================================================
# derivation
# ======================================================================================================

# The release models (`tests.known_misses.RELEASE_MODELS`): the demos' dense Llama as the release traces it, and each
# frontier replica at the reduced form the release gates measure (`experiments.models.frontier.REDUCED`: every sublayer
# kind of a block once), with the optimizers (`experiments.frontier_rules.OPTIMIZERS`) their rules are shipped for; the
# head-wise V4.1 carries V4.1's own.
REPLICA_GOLDENS = (("llama_dense", "adam"), ("llama_dense", "muon"), ("llama_dense", "dual"),
                   ("deepseek_v41", "adam"), ("deepseek_v41", "muon"), ("deepseek_v41", "dual"),
                   ("deepseek_v41_headwise", "deepseek_v41"),
                   ("kimi_k3", "adam"), ("kimi_k3", "muon"), ("kimi_k3", "dual"), ("kimi_k3", "hyperp"),
                   ("kimi_k3", "moonlight"))


def derivation_shards() -> dict:
    """Shard name -> its dump: one per derivation-grid graph and per release replica x optimizer, the optimizer
    calculus on its own, the rank cases."""
    from functools import partial
    from tests.derivation_grid import GRAPHS
    shards = {name: partial(_graph_dump, name) for name in GRAPHS}
    replicas = {f"replica_{model}_{optimizer}": partial(_replica_dump, model, optimizer)
                for model, optimizer in REPLICA_GOLDENS}
    extra = {"calculus": _calculus_dump, "rank_auto": _rank_auto_dump, "preconditioners": _preconditioner_dump,
             "traced_hdit": _traced_hdit_dump}
    assert not (shards.keys() | replicas.keys()) & extra.keys() and not shards.keys() & replicas.keys(), (
        "a grid graph or replica shadows another shard")
    return {**shards, **replicas, **extra}


def _graph_dump(graph: str, default_case=None) -> str:
    """``default_case(graph, optimizer)``: the text of a default-assumption case built elsewhere (the test run's shared
    clean build); without it every case is derived here."""
    from tensor_engine import derive_for, parameterize
    from tests.derivation_grid import RULE_SETTINGS, derivation_cases, format_derivation_case
    buf = []
    for label, make, opt, a, _ in derivation_cases():
        name, optimizer, assumptions = label.split(" / ")
        if name != graph:
            continue
        if default_case is not None and assumptions == "default":
            buf.append(default_case(name, optimizer))
            continue
        d = derive_for(make(), opt, a)
        buf.append(format_derivation_case(label, d, (parameterize(d, opt, gauge, ts) for gauge, ts in RULE_SETTINGS)))
    return "\n".join(buf) + "\n"


def _replica_trace(model: str):
    """``model`` traced under its language-model loss."""
    import torch

    torch.manual_seed(0)
    if model == "llama_dense":      # the release's own trace (`tools.formalization_map.release_rules`)
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        from experiments.release import arms
        return arms.traced_engine(arms._engine_key(proxy_config("dense", seq=TRACE_SEQ)))
    from experiments.models.frontier import REDUCED
    from tensor_engine import trace
    from tensor_engine.objectives import CROSS_ENTROPY
    replica = REDUCED[model]
    return trace(replica.build, lambda m: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
                 axes=replica.trace_axes, objective=CROSS_ENTROPY)


def _replica_dump(model: str, optimizer: str) -> str:
    """The replica traced (`_replica_trace`), derived under default assumptions: the grid's case text plus
    the exposure each parameter's clocks read (`Rule.exposure`), which the rule table does not show."""
    from experiments.frontier_rules import OPTIMIZERS
    from tensor_engine import Exposure, derive_for, parameterize
    from tests.derivation_grid import RULE_SETTINGS, format_derivation_case
    opt = OPTIMIZERS[optimizer]
    d = derive_for(_replica_trace(model).graph, opt)
    rules = [parameterize(d, opt, gauge, ts) for gauge, ts in RULE_SETTINGS]
    exposures = [f"  exposure {name}: scale={rule.exposure.scale} constant={rule.exposure.constant}"
                 for name, rule in rules[0].items() if rule.exposure != Exposure()]
    return "\n".join([format_derivation_case(f"{model} / {optimizer} / default", d, rules), *exposures]) + "\n"


def _traced_hdit_dump() -> str:
    """HDiT through the frontend (its physical reshapes and qkv / GEGLU feature selections, which the hand-written
    `hdit` graph has not), stacks declared, under a mean-squared-error loss and Adam."""
    import torch

    from tensor_engine import ADAM, derive_for, parameterize, trace
    from tensor_engine.model_zoo.hdit import HDiT
    from tensor_engine.objectives import MSE
    from tests.derivation_grid import RULE_SETTINGS, format_derivation_case
    torch.manual_seed(0)
    # check=False: HDiT's sliced-feature physical reshape has no executable rule (todo P0.10.1)
    traced = trace(lambda w: HDiT(w, image=16), lambda m: (torch.randn(1, 3, 16, 16), torch.randn(1, 1)), (32, 64),
                   {"x": "BCHW", "c_noise": "BF"}, stacks={"down": "depth_outer", "up": "depth_outer",
                                                          "mid": "depth_mid"}, check=False, objective=MSE)
    d = derive_for(traced.graph, ADAM)
    rules = (parameterize(d, ADAM, gauge, ts) for gauge, ts in RULE_SETTINGS)
    return format_derivation_case("traced hdit / adam / default", d, rules) + "\n"


def _calculus_dump() -> str:
    """The optimizer calculus alone: transforms' entries and eps, their batch / duration schedules, rule helpers."""
    from tensor_engine import Mono, TrainingScale
    from tensor_engine import rules, sde
    from tensor_engine.calculus import Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated
    from tensor_engine.update_norms import Clipped

    buf = []
    g, fi, fo = Mono.of(gradient=1, width=-1), Mono.of(width=1), Mono.of(width=1, depth=1)
    transforms = {"id": Identity(), "adam": Elementwise(), "lion": Elementwise(damped=False),
                  "adafactor": Clipped(Elementwise(power=2, moment="factored")),
                  "adam_mini": Elementwise(moment="block"), "muon": Orthogonal(), "muon1": Orthogonal("one"),
                  "sh": Kronecker("1/4", "1/4"), "sh2": Kronecker("1/2", "1/2"), "shfull": Kronecker("1/4", "1/4", rank="full"),
                  "sh1": Kronecker("1/4", "1/4", rank="one"),
                  "shblock": Kronecker("1/4", "1/4", block=(Mono.of(block=1), Mono.of(block=1))),
                  "soap": Rotated(True, True), "soapL": Rotated(True, False, rank="one"),
                  "soapfull": Rotated(True, True, rank="full"), "soap1": Rotated(True, True, rank="one"),
                  "soapspread": Rotated(True, True, rank="one", spread=(rules.frac("3/4"), 0)),
                  "graft": Grafted(Elementwise(), Elementwise())}
    for n, t in transforms.items():
        buf.append(f"calc {n}: entry={t.entry(g, fi, fo)} eps={t.eps(g, fi, fo)} struct={t.structure}")
    schedule_scale = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64),
                                                                    ("tokens", 4096, 16384)),
                                   mean_noise_ratio=1, duration_exponent=Fraction(-1, 2))
    for label, transform in transforms.items():
        buf.append(f"sde {label}: {sde.schedule(transform, schedule_scale)}")
    for gamma in (None, Fraction(-1, 4)):       # unasserted, and off the matched horizon
        for label in ("id", "adam", "lion"):
            scale = replace(schedule_scale, duration_exponent=gamma)
            buf.append(f"sde gamma_D={gamma} {label}: {sde.schedule(transforms[label], scale)}")
    fixed_force = TrainingScale(axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)), mean_noise_ratio=4)  # no family
    for label in ("id", "adam", "lion"):
        buf.append(f"sde fixed force {label}: {sde.schedule(transforms[label], fixed_force).lr}")
    # the weak force, where the readout's filter sets alpha: fixed and intermediate certificates, hybrid readouts
    from tensor_engine import ADAMUON, NORMUON
    from tensor_engine.calculus import H, MemoryClocks, transform_rule_data
    from tensor_engine.dual import Dual
    from tensor_engine.filter_transforms import Corrected
    weak_transforms = {
        "lion": Elementwise(damped=False), "mars_lion": Corrected(Elementwise(damped=False)),
        "muon_polar": Orthogonal(orthogonaliser="exact_polar"), "muon": Orthogonal(), "dual_rows": Dual(kind="rows"),
        "sign_ema_half": transform_rule_data(Elementwise(damped=False, memory_class="slow"),
                                             memory_clocks=MemoryClocks(H / 2, H / 2)),
        "normuon_hybrid": transform_rule_data(NORMUON.transform, memory_class="hybrid"),
        "adamuon_hybrid": transform_rule_data(ADAMUON.transform, memory_class="hybrid")}
    weak = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    for label, transform in weak_transforms.items():
        buf.append(f"sde weak {label}: {sde.schedule(transform, weak)}")
    displaced = replace(weak, displacement=Mono.of(tokens="-1/2"))     # the offset quadratic's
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
    return "\n".join(buf) + "\n"


def _rank_auto_dump() -> str:
    """rank="auto" (`calculus.read_rank`) at declared base counts: each matrix's reading, the derivation's update ranks
    and rank crossovers, and the lr / eps they give, for Muon (determined lag lift) and Shampoo (undetermined)."""
    from tensor_engine import Mono, derive_for, format_table, parameterize
    from tensor_engine.calculus import RANK_READING
    from tensor_engine.param_geometry import param_geometry
    from tests.derivation_grid import rank_cases
    out = []
    for label, make, opt in rank_cases():
        graph = make()
        geometry = param_geometry(graph)
        out.append(f"=== {label}")
        d = derive_for(graph, opt)
        for name, p in graph.params.items():
            if (reading := opt.rank_reading(p, geometry[name])) is not None:
                limits = {axis: term.input for axis, term in reading.limits}
                out.append(f"  read {name}: rank={reading.rank} base={reading.base} limits={limits} "
                           f"derived={Mono.from_dict(dict(reading.derived))} mu={d.params[name].mu} "
                           f"stated={[s.name for s in reading.stated]}")
        out.append(f"  update_ranks={[(name, str(r)) for name, r in d.assumptions.update_ranks]}")
        # each at its own use's change row (`Derivation.crossovers` also carries it at the rows resting on it)
        out += [f"  crossover {c}" for (_, tensor), found in d.crossovers.items() for c in found
                if c.claim == RANK_READING.name and c.tensor == tensor]
        out.append(format_table(parameterize(d, opt)))
    return "\n".join(out) + "\n"


# the execution cases' preconditioning optimizers (`_optimizers`), which no default-rank grid case derives
PRECONDITIONERS = ("shampoo", "shampoo2", "shampoo_asym", "sphere_shampoo", "soap", "adafactor")
PRECONDITIONED_GRAPH = "attn_norm_unit"


def _preconditioner_dump() -> str:
    """The grid's `PRECONDITIONED_GRAPH` under each of `PRECONDITIONERS`, default assumptions, as a grid case."""
    from tensor_engine import derive_for, parameterize
    from tests.derivation_grid import GRAPHS, RULE_SETTINGS, format_derivation_case
    optimizers, buf = _optimizers(), []
    for oname in PRECONDITIONERS:
        opt = optimizers[oname]
        d = derive_for(GRAPHS[PRECONDITIONED_GRAPH](), opt)
        buf.append(format_derivation_case(f"{PRECONDITIONED_GRAPH} / {oname} / default", d,
                                          (parameterize(d, opt, gauge, ts) for gauge, ts in RULE_SETTINGS)))
    return "\n".join(buf) + "\n"


# ======================================================================================================
# execution
# ======================================================================================================

UNIT_GAUGE_OPTIMIZERS = ("adam", "hyperp", "synthesis")


def _model_cases():
    """GraphModel cases: name -> (graph builder, base sizes, base depth per stream)."""
    from tensor_engine.model_zoo import models as M
    from tests.derivation_grid import BASE, MLP_BASE
    return {
        "deep_modern": (lambda: M.deep_transformer(modern=True), BASE, {"stream": 2}),
        "deep_pos_bias": (lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
                          BASE, {"stream": 2}),
        "deep_normalized": (lambda: M.deep_transformer(stream="normalized", logit_scale=True, modern=True),
                            BASE, {"stream": 2}),
        "deep_tied": (lambda: M.deep_transformer(tied=True), BASE, {"stream": 2}),
        "mlp": (lambda: M.mlp(2), MLP_BASE, {}),
        "attn_unit": (lambda: M.attention_block("norm", unit=True), BASE, {}),
    }


def _optimizers():
    from tensor_engine.calculus import ADAM, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Kronecker, Sphere
    from tensor_engine.update_norms import ADAFACTOR
    return {
        "sgd": SGD, "adam": ADAM, "lion": LION, "muon": MUON, "shampoo": SHAMPOO, "shampoo2": SHAMPOO2,
        "shampoo_asym": Chain(Kronecker("1/2", "1/4"), "shampoo_asym"), "soap": SOAP, "adafactor": ADAFACTOR,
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
INIT_INDEPENDENT_OF = ("depth",)    # what the frozen rules were derived with


def _limits_json(limits) -> list:
    return [{"output": limit.output, "growth": _mono_json(limit.growth), "reason": limit.reason} for limit in limits]


def _limits(raw) -> tuple:
    from tensor_engine.solve import RayLimit
    return tuple(RayLimit(limit["output"], _mono(limit["growth"]), limit["reason"]) for limit in raw)


def _refusal_json(refusal) -> dict | None:
    if refusal is not None and refusal.matched_horizon is not None:
        raise TypeError(f"cannot freeze {refusal}'s matched horizon")
    return None if refusal is None else {"reason": refusal.reason}


def _refusal(raw):
    from tensor_engine.sde import Undetermined
    return None if raw is None else Undetermined(raw["reason"])


def _none_json(found) -> list:
    if found:
        raise TypeError(f"cannot freeze {found}: only an empty one is recorded")
    return []


def _role(raw):
    from tensor_engine.roles import ParamRole
    return ParamRole(tuple(raw["key"]), tuple(raw["gates"]))


def _decided(raw) -> tuple:
    from tensor_engine.assumptions import Decided
    return tuple(Decided(**d) for d in raw)


def _verification(raw):
    from tensor_engine.verification import Level, Verification
    return None if raw is None else {c: Verification(Level(level)) for c, level in raw.items()}


def _assumes(raw) -> tuple:
    from tensor_engine.assumptions import Stated
    return tuple(Stated(**s) for s in raw)


def _same(x):
    return x


# what execution reads of a derivation and of its rules, each field by its (freeze, load) codec: no more, else the
# frozen run reads a default (`test_the_frozen_record_holds_every_field_the_model_section_reads`); records frozen
# before verification was recorded hold none
DERIVATION_RECORD = {
    "factors": (lambda fs: {n: _mono_json(m) for n, m in fs.items()}, lambda fs: {n: _mono(m) for n, m in fs.items()}),
    "numeric_scales": (lambda scales: [[op, attribute, _mono_json(scale), reason]
                                       for (op, attribute), (scale, reason) in sorted(scales.items())],
                       lambda scales: {(op, attribute): (_mono(scale), reason)
                                       for op, attribute, scale, reason in scales}),
    "copy_sites": (lambda sites: [sorted(s) for s in sites], lambda sites: tuple(frozenset(s) for s in sites)),
    "ray_limits": (_limits_json, _limits),
    "outside_domain": (_refusal_json, _refusal),
}
RULE_RECORD = {
    "shape": (_same, _same),
    "stock": (_same, _same),
    "role": (lambda role: {"key": list(role.role_key), "gates": list(role.gates)}, _role),
    **{f: (_mono_json, _mono) for f in RULE_FIELDS},
    "ray_limits": (_limits_json, _limits),
    "refused": (list, tuple),
    "decided": (lambda found: [{"name": d.name, "outcome": d.outcome.value, "reason": d.reason, "ray": d.ray}
                               for d in found], _decided),
    "past_crossover": (_none_json, tuple),
    "verification": (lambda found: None if found is None else {c: v.level.value for c, v in found.items()},
                     _verification),
    "assumes": (lambda found: [{"name": s.name, "statement": s.statement} for s in found], _assumes),    # names read
    "memory_class": (_same, _same),
}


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


def derived_cases(make, optimizer) -> dict:
    """An execution case's derivation and rules by gauge, as `freeze_rules` freezes them."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.parameterization import UnitInit
    d = derive_for(make(), optimizer, init_independent_of=INIT_INDEPENDENT_OF)
    return {"mup": (d, parameterize(d, optimizer)), "unit": (d, parameterize(d, optimizer, UnitInit()))}


def freeze_rules() -> None:
    """Derive and render the rules of every execution case and write them to `FROZEN_RULES`."""
    frozen = {}
    for case, (make, _, _) in _model_cases().items():
        for oname, opt in _optimizers().items():
            for gauge_name, (d, rules) in derived_cases(make, opt).items():
                frozen[f"{case}/{oname}/{gauge_name}"] = {
                    **{f: freeze(getattr(d, f)) for f, (freeze, _) in DERIVATION_RECORD.items()},
                    "rules": {n: {f: freeze(getattr(r, f)) for f, (freeze, _) in RULE_RECORD.items()}
                              for n, r in rules.items()},
                }
    _write_frozen_rules(frozen)


def format_frozen_rules() -> None:
    """Reformat the frozen table without re-deriving or changing its data."""
    _write_frozen_rules(json.loads(FROZEN_RULES.read_text(encoding="utf-8")))


def _load_frozen():
    from tensor_engine.parameterization import Rule, Status
    raw = json.loads(FROZEN_RULES.read_text(encoding="utf-8"))
    out = {}
    for key, entry in raw.items():
        rules = {n: Rule(n, **{f: load(r[f]) for f, (_, load) in RULE_RECORD.items()},
                         status=Status.STEPPED if r["lr"] is not None else Status.FROZEN)  # unrecorded; unread
                 for n, r in entry["rules"].items()}
        d = SimpleNamespace(**{f: load(entry[f]) for f, (_, load) in DERIVATION_RECORD.items()},
                            derived_with=(INIT_INDEPENDENT_OF, {}))
        out[key] = (d, rules)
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
    out = [f"  axes seq={graph.counts.seq} positions={graph.positions}"]
    out += [f"  dim {d.name}: {d.size}" for d in graph.dims.values()]
    out += [f"  param {p.name}: out=({','.join(d.name for d in p.out_dims)}) in=({','.join(d.name for d in p.in_dims)})"
            f" zero={p.zero_init}" + ("" if p.trainable else " frozen") for p in graph.params.values()]
    out += [f"  input {t.name}: ({','.join(d.name for d in t.dims)}) {t.encoding}"
            + ("" if t.ids is None else f" ids={t.ids.count} at {t.ids.rows} of {t.ids.domain.name}")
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
        t = make()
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

def model_ratios():
    """The scaling point the model cases run at; axes not listed (seq, ...) stay at base."""
    from tensor_engine.torch_model import AxisRatios
    return AxisRatios({"width": 2.0, "depth": 1.5})


def model_section(frozen) -> list[str]:
    import torch

    from tensor_engine.contract import update_contract
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine import Assumptions
    from tensor_engine.solve import resolve_assumptions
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
                d, rules = entry
                d.assumptions = resolve_assumptions(graph, Assumptions())     # the defaults it was frozen under
                geometry = param_geometry(graph)     # frozen rules record no contract: the optimizer they were derived for
                rules = {n: replace(r, contract=update_contract(opt, graph.params[n], geometry[n]))
                         for n, r in rules.items()}
                shape = Shape(base, model_ratios(), base_depth)
                unit = gauge_name == "unit"
                torch.manual_seed(0)
                model = GraphModel(graph, d, rules, shape, unit=unit, seq_len=8 if unit else None)
                groups = param_groups(model, 0.01, 1e-8, optimizer=opt, base_betas=(0.9, 0.99))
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
    from tensor_engine.calculus import Chain
    w, w3, b = _params()
    descriptor = Chain(cfg["transform"])
    groups = [{"optimizer": descriptor, "betas": betas, "params": [w], "lr": 0.05, "eps": 1e-8, "out_ndim": 1, **cfg},
              {"optimizer": descriptor, "betas": betas, "params": [w3], "lr": 0.03, "eps": 1e-8, "out_ndim": 2, **cfg},
              {"optimizer": descriptor, "betas": betas, "params": [b], "lr": 0.02, "eps": 1e-8, "out_ndim": 1,
               "transform": cfg["transform"].vectors(),
               "sphere": False, "per": "matrix", "step": "raw"}]
    return (w, w3, b), groups


def _transforms():
    """The executed transforms (`calculus.executed_transforms`) by their `Transform.name`."""
    from tensor_engine.calculus import executed_transforms
    return {t.name: t for t in executed_transforms()}


def optimizer_section() -> list[str]:
    import torch

    from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
    from tensor_engine.calculus import Chain, Kronecker, transform_named
    from tests.beta_domains import domain_betas
    out = []
    transforms = _transforms()
    directions = {**transforms, "shampoo_asym": Kronecker("1/2", "1/4")}
    spheres = {
        "free": {"sphere": False, "per": "matrix", "step": "raw"},
        "matrix_norm": {"sphere": True, "per": "matrix", "step": "normalized"},
        "matrix_raw": {"sphere": True, "per": "matrix", "step": "raw"},
        "row_in_norm": {"sphere": True, "per": "row", "side": "in", "step": "normalized"},
        "row_out_norm": {"sphere": True, "per": "row", "side": "out", "step": "normalized"},
        "row_in_raw": {"sphere": True, "per": "row", "side": "in", "step": "raw"},
        "row_out_raw": {"sphere": True, "per": "row", "side": "out", "step": "raw"},
    }

    def run(label, cfg, steps=5, betas=None, **kwargs):
        torch.manual_seed(0)
        params, groups = _engine_groups(cfg, betas or domain_betas(cfg["transform"]))
        opt = EngineOptimizer(groups, **kwargs)
        for s in range(steps):
            _grads(params, s)
            opt.step()
        out.append(f"{label}:")
        out.extend(f"  p{k} {_vals(p)}" for k, p in enumerate(params))

    def refused(label, cfg, betas):
        """Betas outside the transform's domain are pinned as their refusal; accepting them fails the dump."""
        try:
            EngineOptimizer(_engine_groups(cfg, betas)[1])
        except ValueError as refusal:
            out.append(f"{label} betas={betas}: refused: {refusal}")
            return
        raise AssertionError(f"{label}: betas {betas} accepted outside {cfg['transform'].name}'s beta domain")

    for dname, transform in directions.items():
        if domain_betas(transform) != DEFAULT_BETAS:
            refused(f"engine {dname} free", {"transform": transform, **spheres["free"]}, DEFAULT_BETAS)
        for sname, scfg in spheres.items():
            run(f"engine {dname} {sname}", {"transform": transform, **scfg})
    run("engine adam free betas", {"transform": transforms["adam"], **spheres["free"]}, betas=(0.8, 0.9))
    run("engine muon free momentum", {"transform": transforms["muon"], **spheres["free"]}, momentum=0.5)

    # every kind with default and non-default transform settings on free groups (the matrices the transform, the
    # vector its vector rule). The numbers are those the removed ChainOptimizer produced for the same runs.
    default_settings = dict(momentum=0.95, e_left="1/4", e_right="1/4", every=10)
    for kind in ("sgd", "adam", "lion", "muon", "shampoo", "soap"):
        for settings, betas in (({}, (0.9, 0.99)),
                                ({"momentum": 0.5, "e_left": "1/2", "e_right": "1/4", "every": 2},
                                 (0.8, 0.95))):
            torch.manual_seed(0)
            w, w3, b = _params()
            transform = transform_named(kind, **{**default_settings, **settings})
            descriptor = Chain(transform)
            groups = [{"optimizer": descriptor, "betas": betas, "params": [w], "lr": 0.05, "eps": 1e-8, "transform": transform, "out_ndim": 1},
                      {"optimizer": descriptor, "betas": betas, "params": [w3], "lr": 0.03, "eps": 1e-6, "transform": transform, "out_ndim": 2},
                      {"optimizer": descriptor, "betas": betas, "params": [b], "lr": 0.02, "eps": 1e-8, "transform": transform.vectors()}]
            opt = EngineOptimizer(groups, momentum=None)
            for s in range(5):
                _grads((w, w3, b), s)
                opt.step()
            out.append(f"engine {kind} settings {sorted(settings)} betas={betas}:")
            out += [f"  p{k} {_vals(p)}" for k, p in enumerate((w, w3, b))]
    return out


# ----- step correlation ------------------------------------------------------------------------------------

def correlation_section() -> list[str]:
    """Library momentum filters and their lag autocorrelations (no experiment maps)."""
    out = []
    for direction, transform in _transforms().items():
        f = transform.momentum_filter((0.9, 0.99))
        rho = f.autocorrelation()
        tails = [x for tail in f.tails for x in tail]
        lags = [*rho.taps[1:], *(x for tail in rho.tails for x in tail)]        # rho_0 = 1
        out.append(f"filter {direction}: {' '.join(_fl(x) for x in (*f.taps, *tails))} "
                   f"lag={' '.join(_fl(x) for x in lags)}")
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


def golden_files(section: str) -> dict:
    """Each golden file of ``section`` -> the dump it pins."""
    if section == "execution":
        return {GOLDEN / "execution.txt": execution}
    return {DERIVATION / f"{name}.txt": dump for name, dump in derivation_shards().items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=("derivation", "execution"))
    ap.add_argument("--update", action="store_true", help="rewrite the golden files")
    ap.add_argument("--only", nargs="+", metavar="SHARD", help="(derivation) only these shards")
    ap.add_argument("--freeze-rules", action="store_true", help="(execution) re-derive the frozen rule tables first")
    ap.add_argument("--format-rules", action="store_true", help="(execution) reformat frozen rules without deriving")
    args = ap.parse_args()
    if args.freeze_rules:
        freeze_rules()
    if args.format_rules:
        format_frozen_rules()
        if not args.update and not args.freeze_rules:
            return
    files = golden_files(args.section)
    if args.only:
        if args.section != "derivation":
            ap.error("--only selects derivation shards")
        if unknown := set(args.only) - {path.stem for path in files}:
            ap.error(f"unknown shards: {sorted(unknown)}")
        files = {path: dump for path, dump in files.items() if path.stem in args.only}
    elif args.update and args.section == "derivation":     # a full update drops the shards of removed graphs
        for orphan in set(DERIVATION.glob("*.txt")) - set(files):
            orphan.unlink()
    for path, dump in files.items():
        text = dump()
        if args.update:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(text)


if __name__ == "__main__":
    main()
