"""Phase S of the width-transfer demos (PROTOCOL "Statistics", step conformance): each stepped read's own-output change
along width against the engine's derived exponent.

`gate`: `validate.module_conformance`'s own rows after one update on a `PROBE_TOKENS`-token probe (the update's batch;
its objective's targets are `module_conformance`'s, uniform classes), each slope less its derived exponent and the sign
law's finite-size term (`finite_width.report` at the ends of the stated bracket 1 <= P_eff <= the read's uses, read at
their midpoint), TOST within ±τ, with the planted controls.
`in_run`: the same reads' change across updates `UPDATES` themselves of the Engine's run configuration (the trainer's
build and step: `arms`' init, groups and autocast, `train`'s loss, batch order and schedule, one process; no premise
read, no checkpoint), reported only.

    python -m experiments.demos.step_gate gate [--data DIR] [--out FILE]
    python -m experiments.demos.step_gate in-run --log2-lr C [--data DIR] [--device cuda] [--out FILE]

Without --data the tokens are uniform random, and any shape option makes the run a dry run, not the registered one.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.demos import plan
from experiments.release import arms, sweep
from experiments.release.config import RunConfig
from experiments.release.coord import _record
from experiments.release.data import Order, Shards
from experiments.release.train import _batch, _schedule, training_loss
from experiments.step_conformance import planted_param
from tensor_engine import ADAM, Mono, finite_width, primitives
from tensor_engine.assumptions import Stated
from tensor_engine.effective_positions import SIGN_LAW, EffectivePositions
from tensor_engine.frontend import canonical_graph
from tensor_engine.validate import (HeldSelection, _change, _class_uses, _node_positions, _rms,
                                    _structural_position, module_conformance)

PROBE_TOKENS = 16                   # the gate's probe: one sequence, so every dense read has 16 uses
SEEDS = (8, 80)                     # the first look's seeds; the extension's
SPREAD = 0.07                       # a tested read's seed-slope sd above which the gate extends to SEEDS[1]
BRACKET = plan.TAU / 4              # a read is tested where its finite-size term's bracket is at most this wide
CONTROLS = {Fraction(1, 4): plan.TAU, Fraction(1, 8): plan.TAU / 2}    # planted |lr exponent error|: shown beyond
UPDATES = (1, 8, 16, 32)            # the in-run reads' updates
STATED = Stated("probe positions bracket", "1/P_eff of a read lies in [1/T, 1] at its T uses on the probe: P_eff <= T "
                "is stated, not derived (correlated uses can exceed it); Adam's first step read at its sign limit")


def config(variant, width, log2_lr, seed, shape) -> RunConfig:
    """The variant's Engine run at ``width``, ``shape`` (a dry run's sizes) replacing the plan's."""
    c = plan.config(variant, "engine", width, log2_lr, seed)
    c.update(shape)
    return RunConfig(**c)


def probe_config(variant, widths, log2_lr, shape, tokens) -> RunConfig:
    """The gate's trace: the run at the first width on the probe's shape (one sequence of ``tokens``, one update)."""
    c = config(variant, widths[0], log2_lr, 1, shape)
    return replace(c, seq=tokens, batch_seqs=1, micro_seqs=1, tokens=tokens,
                   trace_axes={"width": [widths[0], widths[1]]},
                   reference={"width": widths[0], "batch_seqs": 1, "tokens": tokens, "trace_seqs": 1})


def windows(cfg, data, split):
    """``draw(generator, sequences)``: that many windows of ``cfg.seq`` + 1 tokens, of ``data``'s ``split`` (None:
    uniform random tokens, a dry run)."""
    if data is None:
        return lambda generator, sequences: torch.randint(0, cfg.vocab, (sequences, cfg.seq + 1), generator=generator)
    shards = Shards(data, split)
    count = shards.windows(cfg.seq)

    def draw(generator, sequences):
        chosen = torch.randint(0, count, (sequences,), generator=generator)
        return torch.from_numpy(np.stack([shards.window(int(j), cfg.seq) for j in chosen]))
    return draw


def batches(cfg, data):
    """``batch(step)``: the trainer's batch of ``cfg``'s run at ``step`` (inputs, targets), its seed's window order
    over ``data``'s train split (None: uniform random tokens seeded by the run's seed and the step)."""
    if data is None:
        def batch(step):
            tokens = torch.randint(0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1),
                                   generator=torch.Generator().manual_seed(cfg.seed * 2 ** 20 + step))
            return tokens[:, :-1], tokens[:, 1:]
        return batch
    shards = Shards(data, "train")
    order = Order(shards.windows(cfg.seq), cfg.seed)
    return lambda step: _batch(shards, order, order.global_batch(step, cfg.batch_seqs), cfg.seq, "cpu")


def planted(rules, name, error) -> dict:
    """``rules`` with ``name``'s lr exponent along width moved by ``error``."""
    return {**rules, name: replace(rules[name], lr=rules[name].lr + Mono.of(width=error))} if error else dict(rules)


def bracket(uses) -> EffectivePositions:
    """`STATED`'s bracket at a read's ``uses``, its midpoint deciding nothing (`EffectivePositions.span`)."""
    ends = (1 / uses, 1.0)
    return EffectivePositions(sum(ends) / 2, (STATED, SIGN_LAW), (ends[1] - ends[0]) / 2, ends, certified=False)


def finite_size(derivation, ratios) -> dict:
    """{parameter: the (low, high) slope along width of the delivered step over ``ratios`` at the ends of its read's
    bracket, or why it has none (str)}; a parameter with no read whose fan-in grows along width is absent (no
    term)."""
    declared = {}
    for op in derivation.graph.ops:
        if op.param is None or op.param.name not in derivation.params:
            continue
        uses = next((b.base for b in primitives.of(op).base_counts(op, derivation.graph) if b.input == "positions"),
                    None)
        if uses:
            declared[op.output.name] = bracket(uses)
    axis = np.log2([float(r) for r in ratios])
    out = {}
    for read in finite_width.report(derivation, ADAM, declared, "width", ratios, damping=0.0):
        if read.undetermined is not None:
            out[read.param] = read.undetermined
            continue
        ends = [float(np.polyfit(axis, np.log2([w.step[end] for w in read.widths]), 1)[0]) for end in (0, 1)]
        out[read.param] = (min(ends), max(ends))
    return out


def corrected(check, term):
    """``check`` with its derived exponent moved by its finite-size ``term``'s midpoint (None: no term)."""
    return check if term is None else replace(check, engine=check.engine + sum(term) / 2)


def untested(check, term) -> str | None:
    """Why the gate reports ``check`` without testing it (None: tested)."""
    if isinstance(term, str):
        return term
    if term is not None and term[1] - term[0] > BRACKET:
        return f"its finite-size bracket [{term[0]:.4f}, {term[1]:.4f}] is wider than τ/4 = {BRACKET:.4f}"
    if check.undetermined is not None or check.uncalibrated is not None:
        return check.undetermined or check.uncalibrated
    return None if check.bound is None else f"its derived exponent is only a bound ({check.bound.side})"


def own_rows(cfg, example, widths, seeds, error=0) -> dict:
    """{parameter: `validate.Check` of its own-output change along width} over ``seeds`` seeds from 1, the planted
    read's lr exponent moved by ``error`` (`planted_param`)."""
    builder, _ = arms._builders(arms._engine_key(cfg))
    traced, derivation, rules = arms.engine(cfg)
    result = module_conformance(builder, example, traced, derivation,
                                planted(rules, planted_param(derivation.graph), error), ADAM,
                                tuple(Fraction(width, widths[0]) for width in widths), base_lr=2 ** cfg.log2_lr,
                                base_eps=cfg.eps * cfg.seq,     # per position: the run's eps on the probe's tokens
                                base_betas=tuple(cfg.betas), seeds=seeds, first_seed=1, axes=["width"])
    return {check.name: check for check in result["width"] if check.quantity == "own"}


def verdict(rows, terms, controls, name, stepped) -> dict:
    """The gate on ``rows`` (as derived) and ``controls`` ({planted error: the planted read ``name``'s check}): every
    tested read shown within ±τ and every control fired beyond its margin, the planted read itself tested (else no
    control is read and the gate fails); every one of the ``stepped`` classes is tested or reported."""
    reported = {read: why for read, check in rows.items() if (why := untested(check, terms.get(read))) is not None}
    reported.update({read: "module conformance gives it no own row" for read in stepped if read not in rows})
    tested = [corrected(check, terms.get(read)) for read, check in rows.items() if read not in reported]
    shown = verdicts.step_conformance(tested, margin=plan.TAU)
    controls = {} if name in reported else {error: corrected(check, terms.get(name))
                                            for error, check in controls.items()}
    fired = {str(error): bool(verdicts.step_control(check, error, margin=CONTROLS[abs(error)]))
             for error, check in controls.items()}
    return {"pass": shown["shown"] and bool(fired) and all(fired.values()), "shown": shown["shown"],
            "failing": shown["failing"], "controls": fired, "planted": name, "planted tested": name not in reported,
            "seeds": max(check.seeds for check in rows.values()),
            "slope sd": max((spread(check) for check in tested), default=math.nan),
            "reads": {check.name: {"error": check.error, "se": check.se, "slope sd": spread(check)}
                      for check in tested},
            "control errors": {str(error): check.error for error, check in controls.items()},
            "reported": reported, "terms": {read: term for read, term in terms.items() if not isinstance(term, str)}}


def spread(check) -> float:
    """The seeds' slope sd of ``check``."""
    return check.se * math.sqrt(check.seeds)


def gate(variant, widths, log2_lr, shape, data, tokens=PROBE_TOKENS, looks=SEEDS) -> dict:
    """Phase S's verdict: the first look's seeds, extended once where a tested read's slope sd exceeds `SPREAD` (the
    extension reads the scatter only, and the verdict is read once, at the final seeds)."""
    cfg = probe_config(variant, widths, log2_lr, shape, tokens)
    draw = windows(cfg, data, "val")
    example = lambda model: (draw(torch.default_generator, 1)[:, :-1],)
    traced, derivation, rules = arms.engine(cfg)
    terms = finite_size(derivation, tuple(Fraction(width, widths[0]) for width in widths))
    name = planted_param(derivation.graph)
    rows = own_rows(cfg, example, widths, looks[0])
    wide = [read for read, check in rows.items()
            if untested(check, terms.get(read)) is None and spread(check) > SPREAD]
    seeds = looks[1] if wide else looks[0]
    if wide:
        rows = own_rows(cfg, example, widths, seeds)
    controls = {side * error: own_rows(cfg, example, widths, seeds, side * error)[name]
                for error in CONTROLS for side in (1, -1)} if name in rows else {}
    return {**verdict(rows, terms, controls, name, _class_uses(derivation, rules)), "extended for": wide,
            "probe tokens": tokens, "data": "uniform random tokens" if data is None else str(data)}


def _step(cfg, model, optimizer, initial, batch, step, steps, device) -> float:
    """Update ``step`` (0-based) of the trainer on ``batch`` (inputs, targets); the schedule's factor it ran at."""
    scale = _schedule(step, steps, cfg.warmup_frac, cfg.final_lr_frac)
    for group, lr in zip(optimizer.param_groups, initial):
        group["lr"] = lr * scale
    optimizer.zero_grad(set_to_none=True)
    model.train()
    accumulation = cfg.batch_seqs // cfg.micro_seqs
    for inputs, targets in zip(*(part.to(device).split(cfg.micro_seqs) for part in batch)):
        with arms.autocast(device):
            loss, indexer = training_loss(model, model(inputs), targets)
        ((loss + sum(indexer)) / accumulation).backward()
    optimizer.step()
    return scale


def own_changes(cfg, batch, probe, updates=UPDATES, error=0, device="cpu") -> dict:
    """{update: {parameter: the RMS change of its use outputs on ``probe`` from its own part of that update alone (the
    other parameters as before it), per unit of the scheduled base lr; None: no node records its uses}} of ``cfg``'s
    run on ``batch`` (`batches`), the planted read's lr exponent moved by ``error``."""
    model = arms.construct(cfg).to(device)
    probe = probe.to(device)
    info = arms.initialize(cfg, model)
    traced, derivation = info["traced"], info["derivation"]
    info["rules"] = planted(info["rules"], planted_param(derivation.graph), error)
    optimizer = torch.optim.AdamW(arms.make_groups(cfg, model, info))
    initial = [group["lr"] for group in optimizer.param_groups]
    uses = _class_uses(derivation, info["rules"])
    builder, example = arms._builders(arms._engine_key(cfg))
    with torch.random.fork_rng():
        base = builder(**{axis: traced.bases[axis] for axis in traced.build_axes})
        at = _node_positions(canonical_graph(base, example(base), use_export=traced.use_export)[0],
                             traced.stack_outside)
    recorded = {*traced.layout_nodes, *traced.tensor_nodes, *traced.internal_nodes}
    positions = {t: _structural_position(traced, at, t) for ts in uses.values() for t in ts if t in recorded}
    classes = {}
    for torch_name, p in model.named_parameters():
        classes.setdefault(traced.engine_name(torch_name), []).append(p)
    graph = canonical_graph(model.eval(), (probe,), use_export=traced.use_export)[0]
    steps = arms.EXECUTED(Fraction(cfg.tokens, cfg.batch_seqs * cfg.seq))
    out = {}
    with HeldSelection() as held:
        def read():
            held.rewind()
            with arms.autocast(device):
                return _record(model, graph, probe, traced, positions)[0]

        for step in range(max(updates)):
            before = [p.detach().clone() for p in model.parameters()]
            start = read() if step + 1 in updates else None
            scale = _step(cfg, model, optimizer, initial, batch(step), step, steps, device)
            if start is None:
                continue
            after = [p.detach().clone() for p in model.parameters()]
            moved = {id(p): value for p, value in zip(model.parameters(), after)}
            out[step + 1] = {name: None for name in uses}
            for name, tensors in uses.items():
                if any(t not in positions for t in tensors):
                    continue
                with torch.no_grad():
                    for p, value in zip(model.parameters(), before):
                        p.copy_(value)
                    for p in classes[name]:
                        p.copy_(moved[id(p)])
                found = read()
                out[step + 1][name] = _rms([_change(x, y) for t in tensors for x, y in zip(found[t], start[t])]) / (
                    2 ** cfg.log2_lr * scale)
            with torch.no_grad():
                for p, value in zip(model.parameters(), after):
                    p.copy_(value)
    return out


def in_run(variant, widths, log2_lr, shape, data, seeds, error=0, device="cpu") -> dict:
    """{update: {parameter: {"slope": the seeds' mean log-log slope of `own_changes` along width, "sd", "se"}, or
    "unread" where a build records no use of it or its change is zero}}: reported, not gated (the run's P_eff is not
    bracketed; the probe, one val sequence per seed, is no part of the update's batch)."""
    axis = np.log2(widths)
    slopes = {update: {} for update in UPDATES}
    for seed in seeds:
        found = {}
        for width in widths:
            cfg = config(variant, width, log2_lr, seed, shape)
            probe = windows(cfg, data, "val")(torch.Generator().manual_seed(seed), 1)[:, :-1]
            found[width] = own_changes(cfg, batches(cfg, data), probe, error=error, device=device)
        for update in UPDATES:
            for name in found[widths[0]][update]:
                values = [found[width][update][name] for width in widths]
                slopes[update].setdefault(name, []).append(
                    float(np.polyfit(axis, np.log2(values), 1)[0]) if all(values) else None)
    return {update: {name: "unread" if None in found else
                     {"slope": statistics.mean(found), "sd": statistics.stdev(found),
                      "se": statistics.stdev(found) / math.sqrt(len(found))} for name, found in by.items()}
            for update, by in slopes.items()}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("gate", "in-run"))
    parser.add_argument("--variant", default="dense")
    parser.add_argument("--widths", type=int, nargs="+", default=list(plan.WIDTHS))
    parser.add_argument("--log2-lr", type=float, default=sweep.PROTOCOL["centres"]["llama"]["engine"],
                        help="the base lr: in-run, the proxy optimum (default: the Engine's release centre)")
    parser.add_argument("--device", default="cpu", help="in-run's device")
    parser.add_argument("--data", help="the preprocessed corpus (default: uniform random tokens, a dry run)")
    parser.add_argument("--shape", type=json.loads, default={}, help="a dry run's RunConfig fields, as JSON")
    parser.add_argument("--probe-tokens", type=int, default=PROBE_TOKENS)
    parser.add_argument("--seeds", type=int, nargs="+", help="gate: the two looks' seeds; in-run: the seeds")
    parser.add_argument("--plant", type=Fraction, default=0, help="in-run: the planted read's lr exponent error")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.phase == "gate":
        found = gate(args.variant, args.widths, args.log2_lr, args.shape, args.data, args.probe_tokens,
                     tuple(args.seeds or SEEDS))
    else:
        found = in_run(args.variant, args.widths, args.log2_lr, args.shape, args.data, args.seeds or range(2, 10),
                       args.plant, args.device)
    shape = {"widths": args.widths, "shape": args.shape, "data": args.data, "log2_lr": args.log2_lr}
    text = json.dumps({"run": shape, **found}, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
