"""Gate 1a.1: measured width slopes of every arm against the exponents derived for that arm, on random token batches."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from functools import cache
from heapq import heappop, heappush
from itertools import product
import json
import math
import os
from pathlib import Path
import numpy as np
from mpmath import iv, libmp, mp
from scipy import stats
import sys
from typing import NamedTuple
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import ADAM, Mono, crossover
from tensor_engine.assumptions import GAUSSIAN_GATE_SEEDS, Stated
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.checks import Fired, Passed, Record
from tensor_engine.claims import SPENT_LEVEL
from tensor_engine.errors import ScaleTooComplex, UnsupportedMeasurementError
from tensor_engine.frontend import canonical_graph
from tensor_engine.onset import loss_upstream
from tensor_engine.solve import Unsettled
from tensor_engine.validate import (STACK_RATIOS, Check, Executed, HeldSelection, _change,
                                    _ModuleRecorder, _node_positions, _recorded_values, _rms,
                                    _structural_position, compare, gate, held_reading, n_tests)

from ..looks import look_level, look_schedule
from ..quantiles import f_isf, iv_precision, t_isf
from . import design
from .arms import _builders, _engine_key, build, engine, engine_conformance, predicted, reference_executors
from .config import RunConfig
from .train import _sync, _write_durable, git_commit, git_edits, training_loss


TOLERANCE = 0.4    # PROTOCOL 1a.1: the engine arm's module_conformance slopes
# PROTOCOL 1a.1: the finite-size allowance of every gated width slope, before its seed margin. A stated, hand-set,
# uncalibrated number: rows without a crossover have no derived finite-size term, and the crossover terms of the
# others (`Derivation.crossover_reach`) bound only the side they move (their law is fitted instead)
SLOPE_TOLERANCE = 0.15
# PROTOCOL 1a.1: the level's two shares (`claims.SPENT_LEVEL`, summing to 0.05). fail: the tests whose rejection fails
# the engine (slope checks, lack-of-fit tests, module_conformance checks, floors included), Bonferroni over a model
# run's tests and both models (`test_level`); pass: the tests whose rejection is needed to pass (each row's decay
# bound, each fit's a > 0 t-test and its `decay_exclusion`), each at the look's whole share (`pass_level`; intersection-union). Each look k
# spends `look_level` of each share.
FAIL_SHARE, PASS_SHARE = SPENT_LEVEL.value("fail"), SPENT_LEVEL.value("pass")
# PROTOCOL 1a.1, per model: a mixed row of one gap reads to the highest order its widths leave one lack-of-fit df
# (`law_drops`: fourth at Llama's six, change log 2026-11-09; third at DeepSeek's five); other widths, or a CPU run: a
# check, not the gate
WIDTHS = {"llama": (128, 256, 512, 1024, 2048, 4096), "deepseek": (128, 256, 512, 1024, 2048)}
STEPS = 10    # PROTOCOL 1a.1
# PROTOCOL 1a.1: disjoint seed ranges (model construction reseeds the same init from a seed; `main` refuses runs where
# they meet): the gate's 1..n below SELECTOR_FIRST_SEED, the selector pilot that plans LOOKS from it (`--selector`),
# then the diagnostics' (`--seeds`) from DIAGNOSTIC_FIRST_SEED, so no diagnostic reads a seed the gate or the selector reads
SELECTOR_FIRST_SEED = 10 ** 6
DIAGNOSTIC_FIRST_SEED = 3 * 10 ** 6
# PROTOCOL 1a.1, per model: the registered looks' first size n0 and cap (`look_schedule`). A model in LOOKS_PENDING
# holds a stand-in until its selector pilot registers them (PROTOCOL 1a.1, selector pilot): `--gate` refuses it
LOOKS = {"llama": (8, 256), "deepseek": (8, 256)}
LOOKS_PENDING = ("llama", "deepseek")
# PROTOCOL 1a.1: the decay the low side must exclude, RMS ~ its law times n^-DECAY (`decay_exclusion`)
DECAY = Fraction(3, 10)
# the decay bound's two contrasts (`decay_contrast`): past the registered rate on the side the slope check leaves open,
# and on the closed side
SIDES = ("open", "closed")
BETA_POINTS = 1025    # `beta_grid`'s points per atom: a product grid over its factors' betas, both ends included
SUPPORT_TOLERANCE = 1e-10    # `polar_support` stops within this of the max, relative to its terms' size at beta = 0
SUPPORT_ORDER = 4    # `polar_support`'s Taylor models: the total degree whose monomials join the remainder
SUPPORT_SPLITS = 1000    # `polar_support`'s guard on its splits per atom: past it, its bound is the leaves' largest
# `mix_atoms`' most factors per atom: halving each of an atom's d betas once takes `polar_support` 2^d − 1 splits
MAX_FACTORS = (SUPPORT_SPLITS + 1).bit_length() - 1
# the float memory one copy of `family_atoms`' columns (widths x grid points, 8 bytes each) may take: the pipeline holds
# about three (the columns, their concatenation, the mapped generators), so ~200 MB; it admits six distinct reaches
FAMILY_BYTES = 2 ** 26
HOTELLING_BITS = (128, 512, 2048, 8192)    # `exact_hotelling`'s interval precisions, tried in turn
ARMS = ("sp", "mup", "engine")
LOG2_LR = {"sp": -10, "mup": -10, "engine": -8}    # PROTOCOL 1a.1: each arm's base lr
ARCHS = tuple(WIDTHS)
# PROTOCOL 1a.1: arms outside the theory's domain, whose rows resting on violated requirements are reported, not gated
UNSOUND_REPORTED = ("sp",)
QUANTITIES = ("forward", "delta")
REGISTERED = "registered"     # the registered design's rows (`design.DESIGN`), beside the probes' (`probes`)
# PROTOCOL 1a.1, probes (change log 2026-12-05): the premises a probe row rests on (P415, refereed, not formalised)
NORM_FLOOR = Stated("norm floor", "each norm's floor (eps) is negligible against its input's mean square at the "
                    "probe's step, so its reads lie on the sphere (P415 claim 1)")
PREACTIVATION_VARIANCE = Stated("W_2 preactivation variance", "W_2 reads i.i.d. SwiGLU coordinates of preactivation "
                                "variance 1, where the T = 1 doubling slope is within 0.1 of coherent from fan-in 8 "
                                "(P415 claim 4)")
SCALAR_GAINS = Stated("scalar gains", "every vector parameter (the norm gains) is constant at the probe's step, as "
                      "P415 claim 1's rotation invariance needs (`probe_refusal` checks it)")
UNTIED = Stated("untied weights", "no parameter is used under two names (the embedding and the head untied), as "
                "P415 claim 1's rotation invariance needs (`probe_refusal` checks it)")
DISTINCT_IDS = Stated("distinct ids", "the step's token ids are distinct, so its T = 2 reads are two distinct rows "
                      "(P415 claim 1; `probe_tokens` draws them so)")


def own_reads(graph) -> tuple[str, ...]:
    """Each parameter's own read: the output of the op reading it, followed through reshapes and parameter-free norms
    (before any residual add)."""
    consumers = {}
    for op in graph.ops:
        for tensor in op.inputs:
            consumers.setdefault(tensor.name, []).append(op)
    reads = []
    for op in graph.ops:
        if op.param is None:
            continue
        read = op.output
        while len(after := consumers.get(read.name, [])) == 1 and after[0].param is None and after[0].kind in (
                "reshape", "norm"):
            read = after[0].output
        reads.append(read.name)
    return tuple(dict.fromkeys(reads))


def attention_scores(graph) -> tuple[str, ...]:
    """The softmaxes' inputs."""
    return tuple(op.inputs[0].name for op in graph.ops if op.kind == "softmax")


def through_scores(graph) -> frozenset[str]:
    """Tensors reaching the loss, every forward path through an attention score: at one position (a softmax over one
    key) they get no gradient."""
    cut = set(attention_scores(graph))
    avoiding = {t.name for t in graph.loss_inputs}
    for op in reversed(graph.ops):
        if op.output.name in avoiding and op.output.name not in cut:
            avoiding.update(t.name for t in op.inputs)
    return loss_upstream(graph) - avoiding - cut


class Probe(NamedTuple):
    """A probe design: the registered arm's model and coefficients run ``steps`` steps on ``layout``'s batch (token ids
    distinct where ``distinct``), its derivation the trace at ``layout``; ``gates`` maps its graph and the registered
    gated tensors to {tensor: quantities} it gates, each row resting on ``stated``."""
    layout: design.Design
    steps: int
    distinct: bool
    gates: Callable
    stated: tuple[Stated, ...]


def _t1_gates(graph, registered) -> dict[str, tuple[str, ...]]:
    """The change of the registered tensors and of the own reads that reach the loss other than through a score."""
    reached = loss_upstream(graph) - through_scores(graph)
    return dict.fromkeys([*registered, *(t for t in own_reads(graph) if t in reached)], ("delta",))


def _t2_gates(graph, registered) -> dict[str, tuple[str, ...]]:
    """The scores at init and their change, and the change of the own reads reaching the loss only through them."""
    scored = through_scores(graph)
    return {**dict.fromkeys(attention_scores(graph), QUANTITIES),
            **dict.fromkeys((t for t in own_reads(graph) if t in scored), ("delta",))}


def probes(arch) -> dict[str, Probe]:
    """PROTOCOL 1a.1, probes (change log 2026-12-05): T1 reads the change rows and the parameters' own reads at one use
    per step, where no sign crossover reaches them; T2 the attention scores and the reads behind them (W_q, W_k) at
    two distinct ids."""
    if arch != "llama":
        return {}
    rotation = (NORM_FLOOR, SCALAR_GAINS, UNTIED)
    return {"T1": Probe(design.Design(1, 1, design.DESIGN[arch].vocab), 1, False, _t1_gates,
                        (*rotation, PREACTIVATION_VARIANCE)),
            "T2": Probe(design.Design(1, 2, design.DESIGN[arch].vocab), 1, True, _t2_gates,
                        (*rotation, DISTINCT_IDS))}


def registered_reads(traced) -> list[str]:
    """Every stack's stream and loss input."""
    return [*(f"{prefix}.stream" for prefix in traced.stacks), *(t.name for t in traced.graph.loss_inputs)]


def design_gates(arch, name, traced) -> dict[str, tuple[str, ...]]:
    """{tensor: quantities} the design ``name`` gates on its trace: the registered design both quantities of every
    stack's stream and loss input, a probe what its ``gates`` say."""
    registered = registered_reads(traced)
    probe = probes(arch).get(name)
    return dict.fromkeys(registered, QUANTITIES) if probe is None else probe.gates(traced.graph, registered)


def selector_seeds(widths) -> range:
    """PROTOCOL 1a.1: the selector pilot's seeds (`--selector`, rows and module_conformance; `seeds.py` plans LOOKS
    from it): p_max + 3 from SELECTOR_FIRST_SEED, p_max = widths − 2 the most lack-of-fit df a gated law has (two
    terms), so every row's Hotelling test has at least 3 denominator df (its F's mean finite)."""
    return range(SELECTOR_FIRST_SEED, SELECTOR_FIRST_SEED + widths - 2 + 3)


def _config(args, arch, arm, width, seed, widths, layout=None) -> RunConfig:
    """One run's `RunConfig`; ``layout``: a `design.Design` (default: the model's registered one)."""
    layout = layout or design.DESIGN[arch]
    dims = (
        {
            "head_dim": 32,
            "rotary_dim": 8,
            "index_dim": 16,
            "index_heads": 2,
            "window": 16,
            "groups": 2,
            "topk_encoder": 8,
            "topk_decoder": 8,
        }
        if arch == "deepseek"
        else {}
    )
    return RunConfig(
        "coord",
        "smoke",
        arch,
        arm,
        width,
        1,
        4 if arch == "deepseek" else 0,
        dims,
        layout.vocab,
        layout.positions,
        32,
        True,
        args.log2_lr,
        seed,
        layout.sequences,        # one step's sequences: the engine traces them (`Graph.base_uses`, the crossovers' counts)
        layout.uses * args.steps,
        layout.sequences,
        0.02,
        0.1,
        [0.9, 0.95],
        1e-8,
        0.1,
        None if arm == "engine" else 1.0,
        0.006 if arch == "deepseek" else 0.02,
        widths[0],
        {
            "width": widths[:2],
            "depth": [1, 2],
            **({"experts": [4, 8]} if arch == "deepseek" else {}),
        },
        {    # the base constants hold at the trace base
            "width": widths[0],
            "depth": 1,
            **({"experts": 4} if arch == "deepseek" else {}),
            "batch_seqs": layout.sequences,
            "tokens": layout.uses * args.steps,
            "trace_seqs": layout.sequences,
        },
        0,
        128,
        128,
        "",
        False,
        False,
        "ddp",
        30,
        True,
        False,
        1,
    )


def conformance_checks(args, widths, seeds) -> tuple[list, str | None]:
    """(the engine arm's module_conformance checks over ``seeds``, each named with its axis; the error that stopped the
    measurement, its type and message, instead). PROTOCOL 1a.1 gates the error."""
    cfg = _config(args, args.arch, "engine", widths[0], 1, widths)
    try:
        traced, _ = predicted(cfg)
        checks = engine_conformance(
            cfg, ratios={axis: STACK_RATIOS for axis in set(traced.stacks.values())}, seeds=len(seeds),
            first_seed=seeds.start, steps=1, device=args.device
        )
    except Exception as error:  # broad on purpose: any measurement error fails the gate with its cause
        return [], f"{type(error).__name__}: {error}"
    return [replace(check, name=f"{axis}:{check.name}") for axis, axis_checks in checks.items()
            for check in axis_checks], None


def conformance_record(checks, error, level) -> dict:
    """The selector pilot's module_conformance record for `seeds.py`: each check's slope, spread and side, and whether
    it fails at TOLERANCE plus its margin at ``level`` (`Check.failure`) in the pilot, and the tests they run
    (`n_tests`)."""
    rows = [{"quantity": check.quantity, "name": check.name, "engine": check.engine, "measured": check.measured,
             "se": check.se, "seeds": check.seeds, "one_sided": check.side is not None,
             "failure": check.failure(TOLERANCE, level) if math.isfinite(check.se) else None} for check in checks]
    return {"error": error, "checks": rows, "tests": n_tests(checks)}


def gated_positions(cfg, traced, names=None) -> dict:
    """{engine tensor: (structural position, reference-path role or None)} of the tensors ``names`` (default: every
    stack's stream and loss input), mapped from the trace's base build as `validate._module_measure` maps them."""
    builder, example = _builders(_engine_key(cfg))
    base = {axis: traced.bases[axis] for axis in traced.build_axes}
    with torch.random.fork_rng():
        model = builder(**base) if traced.build_with_keywords else builder(base["width"])
        inputs = example(model)
    at = _node_positions(canonical_graph(model, inputs, use_export=traced.use_export)[0], traced.stack_outside)
    for prefix in traced.stacks:
        if f"{prefix}.stream" not in traced.graph.tensors:
            raise UnsupportedMeasurementError(f"stack {prefix!r} has no stream tensor in the graph")
    if names is None:
        names = registered_reads(traced)
    return {name: _structural_position(traced, at, name) for name in names}


@contextmanager
def _without_indexer_kl(model) -> Iterator[None]:
    """The indexer KL off: a side term of the training loss whose data-dependent branch FX cannot trace; it changes no
    value of the forward."""
    computing = [module for module in model.modules() if getattr(module, "compute_indexer_loss", False)]
    for module in computing:
        module.compute_indexer_loss = False
    try:
        yield
    finally:
        for module in computing:
            module.compute_indexer_loss = True


def _record(model, graph, inputs, traced, positions) -> tuple[dict, int]:
    """(the values at ``positions`` of one eval-mode pass of ``model``'s canonical ``graph``, the number of
    `objective` values it executed)."""
    model.eval()
    with torch.no_grad(), reference_executors(model):
        recorder = _ModuleRecorder(graph, traced, frozenset(at for at, role in positions.values() if role is not None))
        recorder.run(inputs)
    values = {name: [x.detach().clone() for x in _recorded_values(recorder, name, *position)]
              for name, position in positions.items()}
    return values, len(recorder.objectives)


def measure(model, groups, tokens, steps, traced, positions) -> dict:
    """{(quantity, tensor): RMS}: forward at init, delta after ``steps`` AdamW steps on the arms' training loss
    (`train.training_loss`, next-token targets as train.py's batches), which must train every `objective` the forward
    executes; top-k selections held fixed through every pass (`validate.HeldSelection`, as module_conformance holds
    them)."""
    optimizer = torch.optim.AdamW(groups)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    model.eval()
    with _without_indexer_kl(model):
        graph = canonical_graph(model, (inputs,), use_export=traced.use_export)[0]      # its record runs: unheld
    with HeldSelection() as held:
        before, objectives = _record(model, graph, inputs, traced, positions)
        for _ in range(steps):
            held.rewind()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, indexer_terms = training_loss(model, model(inputs), targets)
            if len(indexer_terms) != objectives:
                raise ValueError(f"the training loss has {len(indexer_terms)} indexer terms for the forward's "
                                 f"{objectives} objectives: a loss input of the graph would go untrained")
            (loss + sum(indexer_terms)).backward()
            optimizer.step()
        held.rewind()
        after, _ = _record(model, graph, inputs, traced, positions)
    values = {}
    for name, xs in before.items():
        if len(after[name]) != len(xs):
            raise ValueError(f"{name}: recording changed across the optimizer steps")
        values["forward", name] = _rms(xs)
        values["delta", name] = _rms([_change(x, y) for x, y in zip(after[name], xs)])
    return values


def draw_tokens(cfg, device) -> torch.Tensor:
    """The batch of ``cfg``'s seed: uniform tokens, one step's sequences plus the next-token target."""
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    return torch.randint(0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1), generator=generator, device=device)


def probe_tokens(cfg, probe, device) -> torch.Tensor:
    """``probe``'s batch of ``cfg``'s seed: its layout's sequences, each its positions plus the next-token target,
    uniform tokens, or distinct ids within each sequence where ``probe.distinct``."""
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    layout = probe.layout
    if not probe.distinct:
        return torch.randint(0, layout.vocab, (layout.sequences, layout.positions + 1), generator=generator,
                             device=device)
    return torch.stack([torch.randperm(layout.vocab, generator=generator, device=device)[: layout.positions + 1]
                        for _ in range(layout.sequences)])


def probe_refusal(model) -> str | None:
    """Why ``model`` breaks a probe's checkable premises (`SCALAR_GAINS`, `UNTIED`), or None."""
    named = list(model.named_parameters(remove_duplicate=False))
    if tied := sorted(name for name, p in named if sum(q is p for _, q in named) > 1):
        return f"{UNTIED.name}: {tied} are one parameter"
    if varying := [name for name, p in named if p.dim() == 1 and p.detach().unique().numel() > 1]:
        return f"{SCALAR_GAINS.name}: the vector parameters {varying} are not constant"
    return None


def run_sample(args, cfg, traced, positions, probe=None) -> dict:
    """`measure` of one freshly built model of ``cfg`` on the tokens its seed draws, or on ``probe``'s batch for its
    steps (one model in memory at a time)."""
    # the traced dense MoE (train checks sparse equals it), with the indexer loss train.py builds
    model, groups, _ = build(cfg, fast=False, indexer_loss=cfg.arch == "deepseek")
    model.to(args.device)
    if probe is None:
        return measure(model, groups, draw_tokens(cfg, args.device), args.steps, traced, positions)
    if refused := probe_refusal(model):
        raise UnsupportedMeasurementError(f"a probe's premise fails: {refused}")
    return measure(model, groups, probe_tokens(cfg, probe, args.device), probe.steps, traced, positions)


REFUSALS = (Unsettled, ScaleTooComplex)     # an arm's evaluation not settling, or outgrowing the scale cap


def refusal_reasons(refusal) -> list[str]:
    """A `REFUSALS` refusal's reasons: an unsettled evaluation's each, the cap's message."""
    return list(refusal.unsettled) if isinstance(refusal, Unsettled) else [str(refusal)]


def reading(cfg) -> tuple:
    """(traced, ``cfg``'s arm's derivation as `measure` executes it, `held_reading`, its crossovers along width probed;
    or the refusal of the arm's evaluation (`REFUSALS`), which leaves every row of `criteria` undetermined)."""
    try:
        traced, derivation = predicted(cfg)
    except REFUSALS as refusal:
        return engine(cfg)[0], refusal
    derivation = held_reading(derivation)
    derivation.crossover_reach("width")     # the probes before the measurement: a failing derivation stops here
    return traced, derivation


def _violations(unsound) -> list[dict]:
    return [{"tensor": v.tensor, "quantity": v.quantity, "issue": v.issue} for v in unsound]


def _unsound_reason(quantity, unsound) -> str:
    ops = {}
    for v in unsound:
        ops.setdefault(v.tensor, []).append(v.quantity)
    listed = ", ".join(f"{tensor} ({', '.join(dict.fromkeys(quantities))})" for tensor, quantities in ops.items())
    return (f"the derivation's {quantity} exponent rests on violated requirements at {listed}; "
            f"first: {unsound[0].tensor} {unsound[0].quantity}: {unsound[0].issue}")


def lack_of_fit_basis(exponents, ratios, mean) -> np.ndarray:
    """Q: an orthonormal basis of the complement of the law's term columns r^x relative to ``mean`` (`low_side`'s; x
    numbers or exact strings), so Qᵀ(y / mean) is a seed's lack-of-fit residual."""
    r = np.asarray(ratios, dtype=float)
    terms = np.stack([r ** float(Fraction(x)) for x in exponents], axis=1) / np.asarray(mean, dtype=float)[:, None]
    return np.linalg.qr(terms, mode="complete")[0][:, len(exponents):]


def lack_map(q, normaliser, mixed) -> np.ndarray:
    """M = diag(1 / v) Q (an exact law's lack-of-fit coordinates), diag(1 / v) [e_W, Q] for a ``mixed`` row (the
    amplitude beside them), v the ``normaliser``, Q `lack_of_fit_basis`."""
    return (np.column_stack([np.eye(len(q))[-1], q]) if mixed else q) / normaliser[:, None]


def family_refusal(atoms_by_factors, widths) -> str | None:
    """Why a family of ``atoms_by_factors`` ({factor count: atoms}, at ``widths`` widths) is refused (a string), or
    None: its `beta_grid` columns (at least one per atom, so this bounds the atoms too) would take more than
    FAMILY_BYTES. Closed form, so nothing is allocated before the check."""
    columns = sum(count * (max(2, round(BETA_POINTS ** (1 / d))) ** d if d else 1)
                  for d, count in atoms_by_factors.items())
    if columns * widths * 8 > FAMILY_BYTES:
        return (f"its null family has up to {sum(atoms_by_factors.values())} atoms and {columns} grid columns at "
                f"{widths} widths, past the {FAMILY_BYTES} bytes of floats one copy of them may take")


def mix_atoms(reached) -> dict | str:
    """A one-gap mix's null family (`crossover.PATH_MIX`; p37 Theorems 8, 12): {"rate": p (leading − dropped),
    "atoms": [[(s_k kappa_k / p, ratio_k) per factor]]} as exact strings, one factor per ``reached`` crossover read
    s_k = 1 or 2 times (a path reads each at most once), every subset of them, as multisets (the constant: no factor).
    An atom is f = r^lead prod_k (1 + beta_k u)^(s_k kappa_k / p), u = r^-rate, each 0 ≤ beta_k ≤ ratio_k^rate on its
    own (`low_side` adds lead = power e). Equal factors are combined first: per distinct factor, how many of its
    copies are read once and twice. Why the family is refused instead (a string): a reaching crossover's ratio is
    unknown, an atom reading every reach has more than MAX_FACTORS factors (`polar_support` could not halve each
    beta once within SUPPORT_SPLITS), or its grid columns, counted before any is built (`family_refusal`, at the
    most registered widths), pass FAMILY_BYTES."""
    if any(r.crossover.crossover is None for r in reached):
        return ("a reaching crossover's ratio is unknown, so its path mix's null family has no bound "
                "(`crossover.PATH_MIX`)")
    if len(reached) > MAX_FACTORS:
        return (f"its path mix reads {len(reached)} crossovers: an atom reading each has {len(reached)} betas, past "
                f"the {MAX_FACTORS} whose box `polar_support` can halve once each within its {SUPPORT_SPLITS} splits")
    (rate,) = {Fraction(r.crossover.power) * (r.crossover.leading - r.crossover.dropped) for r in reached}
    copies = Counter((Fraction(r.coefficient) / r.crossover.power, float(r.crossover.crossover)) for r in reached)
    choices = [[((str(kappa), ratio),) * once + ((str(2 * kappa), ratio),) * twice
                for once in range(m + 1) for twice in range(m + 1 - once)] for (kappa, ratio), m in copies.items()]
    sizes = Counter({0: 1})
    for options in choices:
        sizes = sum((Counter({d + len(option): n for d, n in sizes.items()}) for option in options), Counter())
    if refusal := family_refusal(sizes, max(map(len, WIDTHS.values()))):
        return refusal
    atoms = {tuple(sorted(sum(picked, ()))) for picked in product(*choices)}
    return {"rate": str(rate), "atoms": [[list(factor) for factor in atom] for atom in sorted(atoms, key=str)]}


def _family(fit) -> tuple[np.ndarray, list]:
    """(u per width, per atom [(exponent, beta bound)] per factor) of a mixed ``fit``'s family in floats."""
    rate = float(Fraction(fit["mix"]["rate"]))
    return (np.asarray(fit["ratios"], dtype=float) ** -rate,
            [[(float(Fraction(a)), ratio ** rate) for a, ratio in atom] for atom in fit["mix"]["atoms"]])


def beta_grid(factors) -> np.ndarray:
    """`family_atoms`' betas (points x ``factors``) over [0, 1] of each factor's bound: a product grid of about
    BETA_POINTS points, at least both ends of each factor's range."""
    if not factors:
        return np.zeros((1, 0))
    side = np.linspace(0, 1, max(2, round(BETA_POINTS ** (1 / factors))))
    return np.stack(np.meshgrid(*[side] * factors, indexing="ij"), axis=-1).reshape(-1, factors)


def check_family(fit) -> None:
    """Raise `family_refusal`'s reason if a mixed ``fit``'s family is too large to build (before building any of it)."""
    sizes = Counter(len(atom) for atom in fit["mix"]["atoms"])
    if refusal := family_refusal(sizes, len(fit["ratios"])):
        raise ValueError(refusal)


def family_atoms(fit) -> np.ndarray:
    """The y-space atoms (widths x J) of a mixed ``fit``'s family at `beta_grid` times each factor's bound (floats)."""
    check_family(fit)
    r = np.asarray(fit["ratios"], dtype=float)
    u, atoms = _family(fit)
    lead = r[:, None] ** float(Fraction(fit["mix"]["lead"]))
    columns = []
    for atom in atoms:
        exponents = np.array([a for a, _ in atom], dtype=float)
        betas = beta_grid(len(atom)) * np.array([bound for _, bound in atom], dtype=float)     # points x factors
        columns.append(lead * np.prod((1 + u[:, None, None] * betas) ** exponents, axis=-1))
    return np.concatenate(columns, axis=1)


def cone_generators(fit, mapping) -> np.ndarray:
    """The numerical null cone of a mixed ``fit`` in Z = ``mapping``ᵀ y: Mᵀ f over `family_atoms`, scaled to amplitude
    1 (an inner approximation of K)."""
    found = np.asarray(mapping, dtype=float).T @ family_atoms(fit)
    return found / found[0]


def cone_distance(centre, cov, generators) -> tuple[np.ndarray, np.ndarray]:
    """(d², w) per leading index of ``centre`` (..., 2) and ``cov`` (..., 2, 2) or (2, 2): the squared S⁻¹-distance to
    the wedge of ``generators``' extreme slopes (amplitude 1; None: K = {0}, any dimension) and w = S⁻¹(centre − P),
    P the nearest point (w = 0 inside): wᵀg ≤ 0 on the wedge."""
    centre = np.asarray(centre, dtype=float)
    cov = np.broadcast_to(np.asarray(cov, dtype=float), centre.shape + centre.shape[-1:])
    near = np.zeros_like(centre) if generators is None else _wedge_nearest(centre, cov, *cross_section(generators))
    gap = centre - near
    w = np.linalg.solve(cov, gap[..., None])[..., 0]
    return (w * gap).sum(axis=-1), w


def _wedge_nearest(centre, cov, low, high) -> np.ndarray:
    """The S⁻¹-nearest point to each centre of the wedge {a (1, low) + b (1, high) : a, b ≥ 0}: the centre inside it,
    else the nearer of its projections on the two rays (the apex where both clip)."""
    inverse = np.linalg.inv(cov)
    inside = (centre[..., 0] >= 0) & (centre[..., 1] >= low * centre[..., 0]) & (centre[..., 1] <= high * centre[..., 0])
    gains, points = [], []
    for slope in (low, high):
        ray = np.array([1.0, slope])
        metric = inverse @ ray
        along = np.maximum((metric * centre).sum(axis=-1), 0)
        length = (metric * ray).sum(axis=-1)
        gains.append(along ** 2 / length)
        points.append((along / length)[..., None] * ray)
    near = np.where((gains[0] >= gains[1])[..., None], *points)
    return np.where(inside[..., None], centre, near)


def two_cone_distance(centre, cov, generators) -> np.ndarray:
    """p37's T± per seed: min(d²(centre, K), d²(−centre, K)) (`cone_distance`)."""
    centre = np.asarray(centre, dtype=float)
    return np.minimum(cone_distance(centre, cov, generators)[0], cone_distance(-centre, cov, generators)[0])


def cross_section(generators) -> tuple[float, float]:
    """(low, high): the numerical cone's cross-section at amplitude 1, an interval (p = 1)."""
    return generators[1].min(), generators[1].max()


def _fraction(x) -> Fraction:
    """The exact value of an mpmath number (an interval's endpoint)."""
    return Fraction(*libmp.to_rational(x))


def _interval(value) -> iv.mpf:
    """An mpmath interval holding the Fraction ``value``."""
    value = Fraction(value)
    return iv.mpf(value.numerator) / value.denominator


def _float_above(value) -> float:
    """The least float at least the Fraction ``value``."""
    found = float(value)
    return found if Fraction(found) >= value else math.nextafter(found, math.inf)


def polar_support(c, fit, budget, limit) -> tuple[Fraction, bool]:
    """(a certified upper bound (a Fraction) on max c·f / f_W over ``fit``'s atoms and their betas, each in [0, its
    bound] (p37 (24)), c per width as Fractions, for the stated family: rate, exponents, lead and ratios exact, u and
    each bound in outward interval arithmetic (mpmath.iv; beta up to the bound's upper end). Branch and bound on each
    atom's box of betas: a term c_w (r_w / r_W)^lead prod_k ((1 + beta_k u_w) / (1 + beta_k u_W))^(s_k) multiplies
    positive factors each monotone in its own beta, so on a box it lies in the product of their end hulls, and a Taylor
    model (`taylor`) bounds the sum where its terms cancel; a box splits its widest beta relative to its bound. Atoms
    run from the largest root bound down; each stops once its largest bound is within ``budget``, the atoms' bound so
    far or SUPPORT_TOLERANCE of the best value found on any atom, or that best exceeds ``limit`` (SUPPORT_SPLITS splits
    per atom at most); whether it decided: False where an atom stopped on its splits, or a box too narrow to split,
    before either (the bound may then exceed ``limit`` while the max does not)."""
    rate = _interval(Fraction(fit["mix"]["rate"]))
    logs = [iv.log(_interval(Fraction(r))) for r in fit["ratios"]]
    u = [iv.exp(-rate * x) for x in logs]
    lead = _interval(Fraction(fit["mix"]["lead"]))
    used = [w for w in range(len(logs) - 1) if c[w]]
    scale = [_interval(c[w]) * iv.exp(lead * (logs[w] - logs[-1])) for w in used]
    constant = _interval(c[-1])
    tolerance = SUPPORT_TOLERANCE * sum(abs(_fraction(k._mpi_[1])) for k in [constant, *scale])

    def ends(per_factor) -> tuple[Fraction, Fraction]:
        """(lower, upper) of c·f / f_W from each factor's per-width enclosures, each term's ends summed exactly."""
        terms = [constant]
        for i, k in enumerate(scale):
            for factor in per_factor:
                k = k * factor[i]
            terms.append(k)
        return sum(_fraction(x._mpi_[0]) for x in terms), sum(_fraction(x._mpi_[1]) for x in terms)

    def box_bound(atom) -> tuple:
        """(``upper``: a box's bound, its midpoint's lower end and the factor to split; the atom's root box)."""
        exponents = [_interval(Fraction(a)) for a, _ in atom]
        values, coefficients = {}, {}

        def at(k, beta) -> list:
            """Per used width, ((1 + beta u_w) / (1 + beta u_W))^s_k at ``beta`` (a float) for factor k."""
            if (k, beta) not in values:
                point = iv.mpf(beta)
                top = iv.log(1 + point * u[-1])
                values[k, beta] = [iv.exp(exponents[k] * (iv.log(1 + point * u[w]) - top)) for w in used]
            return values[k, beta]

        def series(k, w, b1, b2) -> list:
            """((1 + (centre + t) u_w) / (1 + (centre + t) u_W))^s_k's Taylor coefficients in t to SUPPORT_ORDER,
            centre the interval [b1, b2] (each coefficient enclosed over it): e^(s L), L's series from log(1 + t u /
            (1 + centre u))."""
            if (k, w, b1, b2) in coefficients:
                return coefficients[k, w, b1, b2]
            centre = iv.mpf([b1, b2])
            x, y = u[w] / (1 + centre * u[w]), u[-1] / (1 + centre * u[-1])
            logs = [iv.log(1 + centre * u[w]) - iv.log(1 + centre * u[-1]),
                    *((-1) ** (j + 1) * (x ** j - y ** j) / j for j in range(1, SUPPORT_ORDER + 1))]
            powers = [iv.exp(exponents[k] * logs[0])]
            for n in range(1, SUPPORT_ORDER + 1):
                powers.append(sum((j * exponents[k] * logs[j] * powers[n - j] for j in range(1, n + 1)), iv.mpf(0)) / n)
            coefficients[k, w, b1, b2] = powers
            return powers

        def taylor(box) -> Fraction:
            """The upper end of c·f / f_W's Taylor model on ``box``: per term the product of its factors' series at
            the midpoint (thin, so the terms cancel in their sum), its monomials of total degree SUPPORT_ORDER and each
            series' last coefficient (enclosed on the box) bounded over the box as a remainder."""
            mids = [(b1 + b2) / 2 for b1, b2 in box]
            steps = [iv.mpf([b1, b2]) - mid for (b1, b2), mid in zip(box, mids)]

            powers = [[iv.mpf(1), t] for t in steps]

            def step_power(k, j) -> iv.mpf:
                """steps[k] ** j (each computed once per box)."""
                while len(powers[k]) <= j:
                    powers[k].append(powers[k][1] ** len(powers[k]))
                return powers[k][j]

            monomials = {(): iv.mpf(1)}

            def monomial(key) -> iv.mpf:
                """steps[k] ** key[k] over k (prefixes computed once per box)."""
                if key not in monomials:
                    monomials[key] = monomial(key[:-1]) * step_power(len(key) - 1, key[-1])
                return monomials[key]

            def extent(poly) -> iv.mpf:
                """An enclosure over the box of the polynomial ``poly`` ({degrees per factor: coefficient})."""
                return sum((c * monomial(key) for key, c in poly.items()), iv.mpf(0))

            total, rest = {}, constant
            for scaled, w in zip(scale, used):
                poly, remainder = {(0,) * len(box): scaled}, iv.mpf(0)
                for k, ((b1, b2), mid) in enumerate(zip(box, mids)):
                    head = series(k, w, mid, mid)[:-1]
                    tail = series(k, w, b1, b2)[-1] * steps[k] ** SUPPORT_ORDER
                    reach = sum((x * steps[k] ** j for j, x in enumerate(head)), iv.mpf(0)) + tail
                    remainder = extent(poly) * tail + remainder * reach      # (P + R)(Q + S) less P Q
                    poly = {(*key[:k], j, *key[k + 1:]): c * x for key, c in poly.items() for j, x in enumerate(head)}
                    remainder += extent({key: c for key, c in poly.items() if sum(key) >= SUPPORT_ORDER})
                    poly = {key: c for key, c in poly.items() if sum(key) < SUPPORT_ORDER}
                for key, c in poly.items():
                    total[key] = total.get(key, iv.mpf(0)) + c
                rest += remainder
            return _fraction((extent(total) + rest)._mpi_[1])

        def upper(box, level) -> tuple:
            """(a bound on c·f / f_W over ``box``, (b1, b2) per factor: its hull, or where that exceeds ``level`` the
            smaller of it and the Taylor model; its midpoint's lower end; the factor to split, its widest relative to
            its bound, None where none splits)."""
            mids = [(b1 + b2) / 2 for b1, b2 in box]
            hulls = [[iv.mpf([min(_endpoint(x, 0), _endpoint(y, 0)), max(_endpoint(x, 1), _endpoint(y, 1))])
                      for x, y in zip(at(k, b1), at(k, b2))] for k, (b1, b2) in enumerate(box)]
            split = max((k for k, ((b1, b2), mid) in enumerate(zip(box, mids)) if b1 < mid < b2),
                        key=lambda k: (box[k][1] - box[k][0]) / root[k][1], default=None)
            hull = ends(hulls)[1]
            return (hull if hull <= level else min(hull, taylor(box)), ends([at(k, mid) for k, mid in enumerate(mids)])[0],
                    split)

        root = tuple((0.0, _float_above(_fraction(iv.exp(rate * iv.log(_interval(Fraction(ratio))))._mpi_[1])))
                     for _, ratio in atom)
        return upper, root

    searches = [(upper, root, upper(root, budget)) for upper, root in map(box_bound, fit["mix"]["atoms"])]
    best = max(low for _, _, (_, low, _) in searches)
    bounds, settled = [], True
    for upper, root, (bound, _, split) in sorted(searches, key=lambda search: -search[2][0]):
        heap = [(-bound, root, split)]
        for _ in range(SUPPORT_SPLITS):
            top, box, split = heap[0]
            level = max([budget, *bounds, best + tolerance])
            if -top <= level or best > limit or split is None:
                break
            heappop(heap)
            b1, b2 = box[split]
            mid = (b1 + b2) / 2
            for half in ((b1, mid), (mid, b2)):
                part = (*box[:split], half, *box[split + 1:])
                bound, low, at_split = upper(part, level)
                best = max(best, low)
                heappush(heap, (-bound, part, at_split))
        settled &= -heap[0][0] <= max([budget, *bounds, best + tolerance])
        bounds.append(-heap[0][0])
    return max(bounds), settled or best > limit


def _endpoint(x, end) -> mp.mpf:
    """An mpmath interval's lower (``end`` 0) or upper (1) end, as an exact mpf."""
    return mp.make_mpf(x._mpi_[end])


def family_slopes(fit) -> tuple:
    """((lo⁺, decided), (hi⁺, decided)): certified bounds a lo⁺ ≤ min g and max g ≤ a hi⁺ (exact Fractions of floats)
    on g(f) = M[:, 1]·f / f_W over a mixed ``fit``'s atoms, M ``fit["map"]`` with amplitude column a e_W (a > 0, else
    ValueError): `polar_support` on c = M w for w = (−high, 1) and (low, −1) (the numerical cross-section,
    `cross_section`) bounds c·f / f_W = a w0 + w1 g, widened outward; decided: that search's. Data-free (map, family,
    ratios), cached."""
    return _family_slopes(json.dumps([fit["map"], fit["mix"], fit["ratios"], SUPPORT_SPLITS]))


@cache
def _family_slopes(key) -> tuple:
    """`family_slopes` on its fields as JSON."""
    mapping, mix, ratios, _ = json.loads(key)
    amplitude = Fraction(mapping[-1][0])
    if any(len(row) != 2 for row in mapping) or amplitude <= 0 or any(row[0] for row in mapping[:-1]):
        raise ValueError("a mixed fit's map needs two columns, the first a e_W with a > 0")
    fit = {"map": mapping, "mix": mix, "ratios": ratios}
    low, high = cross_section(cone_generators(fit, mapping))
    above, below = (polar_support([sum(Fraction(m) * Fraction(float(x)) for m, x in zip(row, w)) for row in mapping],
                                  fit, 0, math.inf) for w in ((-high, 1.0), (low, -1.0)))
    return ((Fraction(-_float_above(max(below[0], 0) / amplitude - Fraction(float(low)))), below[1]),
            (Fraction(_float_above(Fraction(float(high)) + max(above[0], 0) / amplitude)), above[1]))


def outer_section(fit) -> np.ndarray:
    """Generators (amplitude 1) of a mixed ``fit``'s certified outer wedge K⁺ ⊇ K: slopes [lo⁺, hi⁺]
    (`family_slopes`); an undecided support search only widens K⁺."""
    (low, _), (high, _) = family_slopes(fit)
    return np.array([[1.0, 1.0], [float(low), float(high)]])


def polar_direction(fit, direction) -> tuple[list[Fraction], bool]:
    """(c − s e_W polar to K, whether decided) for c = M w (exact; M ``fit["map"]`` as its floats, w ``direction``):
    c·f / f_W = a w0 + w1 g ≤ s = a max(w0 + w1 (hi⁺ if w1 > 0 else lo⁺), 0) on K (`family_slopes`: one data-free
    certificate for every draw, decided where the end used is), so the shifted c is polar (`claims.POLAR_SHIFT`) and
    in M's span."""
    w = [Fraction(float(x)) for x in direction]
    c = [sum(Fraction(m) * x for m, x in zip(row, w)) for row in fit["map"]]
    end, decided = family_slopes(fit)[w[1] > 0]
    shift = Fraction(fit["map"][-1][0]) * max(w[0] + w[1] * end, 0)
    return [*c[:-1], c[-1] - shift], decided or not w[1]


def certified_distance(fit, samples, direction, sign) -> tuple[Fraction, bool]:
    """(an exact lower bound (a Fraction) on d²(sign Z̄, K) per seed from ``direction`` w in Z, whether it is decided):
    `directional` of `polar_direction` (`claims.CERTIFIED_DISTANCE`, `claims.TWO_CONE_LEVEL`)."""
    c, decided = polar_direction(fit, direction)
    return directional(c, samples, sign), decided


def directional(c, samples, sign=1) -> Fraction:
    """mean(x)² / var(x) (ddof 1) over the seeds' x = sign c·y (``samples``, Fractions; c exact) where the mean is
    positive, else 0: for c = M w polar to K, a lower bound on d²(sign Z̄, K) per seed (Mahalanobis
    Cauchy–Schwarz)."""
    xs = [sign * sum(k * y for k, y in zip(c, seed)) for seed in samples]
    n, total = len(xs), sum(xs)
    spread = sum(x * x for x in xs) - total * total / n
    return total * total * (n - 1) / (n * n * spread) if total > 0 and spread > 0 else Fraction(0)


def certified_threshold(level, p, seeds) -> Fraction:
    """A Fraction at least Hotelling's T²(p, seeds − 1) quantile at ``level`` (`lack_of_fit_threshold`): the outward
    certified F(p, seeds − p) quantile (`quantiles.f_isf`, cached) times p (seeds − 1) / (seeds − p)."""
    return f_isf(level, p, seeds - p) * Fraction(p * (seeds - 1), seeds - p)


def low_side(e, power, drops, ratios, seeds, mix=None) -> dict:
    """The law a row's crossovers declare (`row_law`, `law_drops`), RMS^power = a r^(power e) + sum_i b_i
    r^(power (e − drops_i)), r the width over the base width, fitted per seed (``seeds``: per seed, the RMS at each
    ratio) by least squares relative to the law's leading power v = r^(power e): fixed by design, so each seed's a is
    a fixed linear map of its y = RMS^power and a's t is exact. Records a's mean, standard error and df; the largest
    cosine between the leading term and another; ``curve``, the law at the seed means; ``sigma``, the seeds'
    covariance of y / v (``sigma_df`` its df); the seeds' y (``samples``); and the lack-of-fit coordinates Z = Mᵀy
    (``map``; their mean ``centre``, covariance ``cov``, ddof 1) for `lack_of_fit`: M = diag(1/v) Q (Q
    `lack_of_fit_basis` at v, p columns) for an exact law, diag(1/v) [e_W, Q] for a mix (``mix``, `mix_atoms`, with
    lead = power e added; p = 1 only, as `law_drops` reads a one-gap mix: other orders are refused). Unidentifiable (a
    reason, not a fit) without more widths than terms, with no more seeds than Z's dimension, seeds all alike (or a
    with no spread at all), or, for an exact law, a covariance `exact_hotelling` cannot certify nonsingular: no float
    rank test, which would refuse well-posed rows the gate powers; ``seed_limited`` marks the reasons more seeds can
    lift (one seed, Z's dimension, `exact_hotelling`). A term the law
    omits biases a with its own sign (not derived). The exponents are recorded exactly (fraction strings: e, power and
    drops read as exact, a float as its binary value), so `exact_hotelling`'s X is the law's own."""
    exact = [Fraction(power) * Fraction(e), *(Fraction(power) * (Fraction(e) - Fraction(drop)) for drop in drops)]
    exponents = [float(x) for x in exact]
    names = ["b"] if len(drops) == 1 else [f"b{i}" for i in range(1, len(drops) + 1)]
    law = f"RMS^{float(power):g} = a n^{exponents[0] + 0.0:g}" + "".join(f" + {b} n^{x + 0.0:g}"     # + 0.0: no -0
                                                                 for b, x in zip(names, exponents[1:]))
    if len(set(ratios)) <= len(exponents):
        return {"law": law, "unidentifiable": f"{law}: {len(exponents)} coefficients leave no fit to test at "
                                              f"{len(set(ratios))} widths"}
    if mix is not None and len(set(ratios)) != len(exponents) + 1:
        raise ValueError(f"{law}: a path mix's null cone is derived at one lack-of-fit df (`law_drops` reads a one-gap "
                         f"mix to the order leaving one), not {len(set(ratios)) - len(exponents)}")
    if len(seeds) < 2:
        return {"law": law, "unidentifiable": f"{law}: a single seed gives no standard error", "seed_limited": True}
    r = np.asarray(ratios, dtype=float)
    ys = np.asarray(seeds, dtype=float) ** float(power)                # seeds x widths
    if not (np.isfinite(ys).all() and (ys > 0).all()):
        return {"law": law, "unidentifiable": f"{law}: an RMS is zero or not finite"}
    mean = ys.mean(axis=0)
    normaliser = r ** exponents[0]
    terms = np.stack([r ** x for x in exponents], axis=1) / normaliser[:, None]
    relative = ys / normaliser
    a = np.linalg.lstsq(terms, relative.T, rcond=None)[0][0]
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    if not (se > 0 and math.isfinite(se)) or not np.ptp(ys, axis=0).any():
        return {"law": law, "unidentifiable": f"{law}: the seeds do not vary, so a has no standard error"}
    q = lack_of_fit_basis(exponents, r, normaliser)
    mapping = lack_map(q, normaliser, mix is not None)
    dims = mapping.shape[1]
    if len(a) <= dims:
        return {"law": law, "unidentifiable": f"{law}: {len(a)} seeds leave the covariance of the {dims} lack-of-fit "
                                              "coordinates singular", "seed_limited": True}
    z = ys @ mapping
    cov = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
    if mix is None and exact_hotelling({"samples": ys.tolist(), "exponents": [str(x) for x in exact],
                                        "ratios": list(ratios)}) is None:
        return {"law": law, "unidentifiable": f"{law}: the seeds' lack-of-fit covariance is not certified nonsingular "
                                              "(`exact_hotelling`)", "seed_limited": True}
    fitted = terms @ np.linalg.lstsq(terms, mean / normaliser, rcond=None)[0]     # the law at the seed means
    unit = terms / np.linalg.norm(terms, axis=0)
    return {"law": law, "power": float(power), "exponents": [str(x) for x in exact], "ratios": list(ratios),
            "curve": (fitted * normaliser).tolist(), "a": float(a.mean()), "se": se, "df": len(a) - 1,
            "p": q.shape[1], "sigma": np.cov(relative, rowvar=False, ddof=1).tolist(), "sigma_df": len(a) - 1,
            "centre": z.mean(axis=0).tolist(), "cov": cov.tolist(),
            "cosine": float(max(unit[:, 0] @ unit[:, i] for i in range(1, len(exponents)))),
            "map": mapping.tolist(), "samples": ys.tolist(),
            **({} if mix is None else {"mix": {**mix, "lead": str(exact[0])}})}


def _gauss_jordan(matrix, columns) -> list | None:
    """The solutions X of ``matrix`` X = ``columns`` (lists of `iv` intervals), pivoting on the first entry of each
    column that excludes 0; None where none does."""
    rows = [list(row) + [column[i] for column in columns] for i, row in enumerate(matrix)]
    size = len(rows)
    for i in range(size):
        pivot = next((j for j in range(i, size) if 0 not in rows[j][i]), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for other in range(size):
            if other != i:
                rows[other] = [x - rows[other][i] * y for x, y in zip(rows[other], rows[i])]
    return [[row[size + k] for row in rows] for k in range(len(columns))]


def _integers(samples) -> list[list[int]]:
    """The float ``samples`` (seeds × widths) times one power of two that makes every one an exact integer."""
    ratios = [[float(y).as_integer_ratio() for y in seed] for seed in samples]
    scale = max(d for seed in ratios for _, d in seed)
    return [[m * (scale // d) for m, d in seed] for seed in ratios]


@cache
def _annihilator(ratios, exponents, bits) -> tuple | None:
    """`exact_hotelling`'s B (rows of Bᵀ) enclosed at ``bits``, None where X₁'s enclosure is singular."""
    with iv_precision(bits):
        k = len(exponents)
        logs = [iv.log(_interval(Fraction(r))) for r in ratios]
        rows = [[iv.exp(_interval(Fraction(x)) * log) for x in exponents] for log in logs]
        lead = _gauss_jordan([list(column) for column in zip(*rows[:k])], rows[k:])
        if lead is None:
            return None
        return tuple(tuple([-c for c in solved] + [iv.mpf(int(i == j)) for j in range(len(lead))])
                     for i, solved in enumerate(lead))


def exact_hotelling(fit) -> Fraction | None:
    """A lower bound (a Fraction) on Hotelling's T² of an exact-law ``fit``'s null E y ∈ span(X) (X's rows r^x at its
    ratios and exponents, each recorded value read as exact), or None where its covariance's enclosure stays singular
    (`lack_of_fit`: undetermined). The annihilator is enclosed, not rounded: Bᵀ = [−X₂X₁⁻¹, I] (X₁ the first k widths'
    rows) annihilates X exactly, and T² is the same for every exact annihilator and unchanged by a fixed per-width
    normaliser or a common scale of y; the seeds' sums and scatter are exact from the recorded floats, B in `iv`,
    raised through HOTELLING_BITS until the bound is within 2⁻⁴⁰ of the upper one."""
    ints = _integers(fit["samples"])
    n = len(ints)
    total = [sum(column) for column in zip(*ints)]
    scatter = [[n * sum(x[i] * x[j] for x in ints) - total[i] * total[j] for j in range(len(total))]
               for i in range(len(total))]                                        # n (n − 1) S
    bound = None
    for bits in HOTELLING_BITS:
        with iv_precision(bits):
            annihilator = _annihilator(tuple(fit["ratios"]), tuple(fit["exponents"]), bits)
            if annihilator is None:
                continue
            moment = [_dot(b, [iv.mpf(t) for t in total]) for b in annihilator]
            spread = [[iv.mpf(c) for c in row] for row in scatter]
            gram = [[_dot(b, [_dot(row, other) for row in spread]) for other in annihilator] for b in annihilator]
            solved = _gauss_jordan(gram, [moment])
            if solved is None:
                continue
            statistic = ((n - 1) * _dot(moment, solved[0]))._mpi_     # n z̄ᵀS_z⁻¹z̄ = (n − 1) mᵀ(BᵀCB)⁻¹m
            low, high = _fraction(statistic[0]), _fraction(statistic[1])
            bound = max(low, Fraction(0))
            if high - low <= Fraction(1, 2 ** 40) * abs(high):
                break
    return bound


def _dot(a, b) -> iv.mpf:
    """Σ aᵢbᵢ of two `iv` vectors."""
    return sum((x * y for x, y in zip(a, b)), iv.mpf(0))


def law_arguments(fit) -> tuple[Fraction, list[Fraction]]:
    """(e, drops) `low_side` was called with to give ``fit``, exact (Fractions) from its exact exponents."""
    power = Fraction(fit["power"])
    e = Fraction(fit["exponents"][0]) / power
    return e, [e - Fraction(x) / power for x in fit["exponents"][1:]]


def lack_of_fit(fit, level) -> Record:
    """{"D2", "D2_threshold", "D2_reading", "D2_rejects", "D2_undetermined"} of ``fit``'s lack-of-fit test at ``level``
    (threshold `lack_of_fit_threshold` at p). An exact law: Hotelling's T², decided by `exact_hotelling`'s certified
    lower bound against `certified_threshold`. A mix: p37's two-cone T± = n min(d²(Z̄, K), d²(−Z̄, K)) (Theorem 9),
    rejected only on a certified lower bound past `certified_threshold`. Levels: `claims.CERTIFIED_REJECTION_LEVEL`, an
    exact law's `claims.EXACT_LAW_LEVEL`, given `assumptions.GAUSSIAN_GATE_SEEDS`. T± against the certified outer
    wedge K⁺ ⊇ K (`outer_section`; at most K's T±, floats) within the threshold passes ("numerical"), where its float
    covariance is well conditioned (else the screen is skipped): so a failure, a certificate run out included, needs
    K's T± past the threshold, level ≤ α (Theorem 9) up to the screen's rounding and a skipped screen; else each
    side's `certified_distance` (from −e₀, polar to K as it stands, else from its numerical direction) ("certified
    lower bound", their smaller); no certified rejection passes where each certificate decided (`family_slopes`) and
    is undetermined where one ran out undecided."""
    n = fit["df"] + 1
    threshold = lack_of_fit_threshold(level, fit["p"], n)
    if "mix" not in fit:
        exact = exact_hotelling(fit)
        if exact is None:
            raise ValueError("an exact law's lack-of-fit covariance is not certified nonsingular: `low_side` refuses it")
        return {"D2": float(exact), "D2_threshold": threshold, "D2_reading": "Hotelling's T², exact",
                "D2_rejects": exact > certified_threshold(level, fit["p"], n), "D2_undetermined": False}
    target = certified_threshold(level, fit["p"], n)
    samples = [[Fraction(y) for y in seed] for seed in fit["samples"]]
    cov = np.asarray(fit["cov"], dtype=float)
    numerical, ws = math.nan, [None, None]
    if np.linalg.eigvalsh(cov)[0] > len(cov) * np.finfo(float).eps * np.trace(cov):    # the float screen is trusted
        sides = [cone_distance(sign * np.asarray(fit["centre"]), cov, outer_section(fit)) for sign in (1, -1)]
        numerical, ws = n * min(float(d2) for d2, _ in sides), [w for _, w in sides]
        if numerical <= threshold:
            return {"D2": numerical, "D2_threshold": threshold, "D2_reading": "numerical", "D2_rejects": False,
                    "D2_undetermined": False}
    bounds = []
    for sign, w in zip((1, -1), ws):
        undecided = False
        for direction in (-np.eye(len(cov))[0], *([] if w is None else [w])):     # −e₀ first: shift 0
            bound, decided = certified_distance(fit, samples, direction, sign)
            if n * bound > target:
                bounds.append(n * bound)
                break
            undecided |= not decided
        else:
            if undecided:
                reading = "undetermined: a certificate's support search ran out (`family_slopes`)"
            elif ws[0] is None:
                reading = "no certified rejection (an ill-conditioned covariance skips the float screen)"
            else:
                reading = "outer wedge's T± past the threshold, its rejection not certified"
            return {"D2": numerical, "D2_threshold": threshold, "D2_reading": reading, "D2_rejects": False,
                    "D2_undetermined": undecided}
    return {"D2": float(min(bounds)), "D2_threshold": threshold, "D2_reading": "certified lower bound",
            "D2_rejects": True, "D2_undetermined": False}


def row_law(reached) -> tuple:
    """(direction, power, gaps, None, mixed) of a row the crossovers ``reached`` (`Derivation.crossover_reach`) reach,
    or (None, None, (), why it is undetermined, False). No crossover: direction None (two-sided). All lowering it:
    "lowers" (the slope is one-sided above the derived exponent), all raising it: "raises" (one-sided below); the law
    is their `Reach.law` terms joined, each a power-q sum, which they must share; ``mixed``: some reach is tied or a
    gain-1 cycle (`Reach.mixed`), so the row's law is its RMS^2, gaps p (leading - dropped) / 2, read to the order its
    widths identify (`law_drops`, `crossover.PATH_MIX`). A crossover of a claim that is not an identity, one moving it
    both ways, one whose coefficient is not derived (each with its `Reach.why`), both directions, or (unmixed) laws of
    different powers leave it undetermined."""
    if not reached:
        return None, None, (), None, False
    not_identity = [str(r.crossover) for r in reached if r.crossover.kind != "identity"]
    if not_identity:
        return None, None, (), ("it rests on crossovers of claims that are not identities, whose one-sided reading is "
                                "not derived: " + "; ".join(not_identity)), False
    both_ways = [f"{r.crossover} ({r.why})" for r in reached if r.direction == crossover.MIXED]
    if both_ways:
        return (None, None, (), "crossovers give its slope no one-sided reading along width: " + "; ".join(both_ways),
                False)
    underived = [f"{r.crossover} ({r.why})" for r in reached if r.coefficient is None]
    if underived:
        return None, None, (), ("its coefficient on these crossovers' claims is not derived, so neither is its law: "
                                + "; ".join(underived)), False
    directions = {r.direction for r in reached}
    if len(directions) > 1:
        return None, None, (), ("its crossovers lower and raise its slope: " + "; ".join(
            f"{r.crossover} ({r.direction})" for r in reached)), False
    if any(r.mixed for r in reached):     # the path mix's RMS^2 (`crossover.PATH_MIX`): u = n^(-p gap) per order
        gaps = dict.fromkeys(Fraction(r.crossover.power) * (r.crossover.leading - r.crossover.dropped) / 2
                             for r in reached)
        return directions.pop(), Fraction(2), tuple(sorted(gaps)), None, True
    laws = dict.fromkeys(r.law() for r in reached)
    powers = {q for q, _ in laws}
    if len(powers) > 1:
        return None, None, (), "its crossovers' laws are sums of different powers: " + "; ".join(
            f"{r.crossover} (power {r.law()[0]})" for r in reached), False
    return directions.pop(), powers.pop(), tuple(sorted(dict.fromkeys(g for _, g in laws))), None, False


def law_drops(gaps, mixed, widths) -> tuple:
    """(the drops of a row's `low_side` law, its order, why it is undetermined or None): ``gaps`` (`row_law`), order 1;
    for a ``mixed`` row (`crossover.PATH_MIX`) the nonnegative integer combinations of the gaps of orders 1..K, by order
    then value, K the highest order whose whole term set leaves one lack-of-fit df at ``widths`` widths; K < 2 is
    undetermined. Approximation: a row not mixed omits the cross terms g_i + g_j of crossovers acting on it
    multiplicatively; an omitted term biases a with its own sign, which is not derived (`low_side`)."""
    if not mixed:
        return tuple(gaps), 1, None
    drops, layer, order = [], {0}, 0
    while True:
        layer = {d + g for d in layer for g in gaps}
        new = sorted(layer - set(drops))
        if len(drops) + len(new) + 2 > widths:
            break
        drops += new
        order += 1
    if order < 2:
        return (), order, (f"its {widths} widths do not identify the second order of its path mix, where a mix first "
                           "departs from a pure power (`crossover.PATH_MIX`)")
    return tuple(drops), order, None


def law_terms(reached, widths) -> tuple:
    """(why the low side is undetermined, else None; the law's leading power, its drops, their order, a mix's null
    family (`mix_atoms`)) of a row the crossovers ``reached`` reach one-sidedly (`row_law`) at ``widths`` widths: the
    law to the order `law_drops` reads; a mix of several gaps or an unknown crossover is undetermined."""
    _, power, gaps, why, mixed = row_law(reached)
    if why:
        return why, None, (), 0, None
    drops, order, unidentified = law_drops(gaps, mixed, widths)
    if unidentified:
        return unidentified, None, (), 0, None
    if mixed and len(gaps) > 1:
        return ("its path mix has several gaps; the null set its lack-of-fit test rests on is derived for one gap "
                "(`crossover.PATH_MIX`)"), None, (), 0, None
    mix = mix_atoms(reached) if mixed else None
    if isinstance(mix, str):
        return mix, None, (), 0, None
    return None, power, drops, order, mix


def decay_shift(direction) -> Fraction:
    """The shift of e under H_dec, on the side the one-sided slope check leaves open (`slope_check`): −DECAY where the
    crossovers lower the row (RMS times n^−DECAY), +DECAY where they raise it (RMS times n^+DECAY)."""
    return {crossover.LOWERS: -DECAY, crossover.RAISES: DECAY}[direction]


def closed_starts_least(direction, power) -> Fired:
    """Fires where the closed side's ρ is K's least end ratio (else its greatest): where the open side's deviation
    lowers y (q · `decay_shift` < 0) the closed side's does not, and its null needs ρ ≤ every law's end ratio."""
    return Fraction(power) * decay_shift(direction) < 0


MAX_VERTICES = 4096    # `family_end_ratio`'s box vertices for an unmixed row (2 per reach of known ratio)


def family_end_ratio(power, e, reached, mix, ratios, least) -> Fraction | str:
    """An outward bound (a Fraction) on the end ratio f_W / f_1 of a row's null family K at its least (``least``) or
    greatest, or why there is none (a string). A mix: `polar_support` on ±f_1 / f_W over its atoms (lead power·e), inverted. An
    unmixed row: f = a r^(q e) (1 + Σ_k β_k r^−rate_k), q = ``power``, one term per reach, 0 ≤ β_k ≤ ratio_k^rate_k
    (the mix's one-factor atom, rate_k = p (leading − dropped); unbounded where the ratio is unknown); f_W / f_1 is
    linear-fractional in β, so its extreme is at a vertex of the box or, along an unbounded β_k, its limit
    r^(q e − rate_k) (r the last width over the first), each bounded outward in interval arithmetic."""
    q = Fraction(power)
    if mix is not None:
        sign = 1 if least else -1
        bound, _ = polar_support([Fraction(sign), *[Fraction(0)] * (len(ratios) - 1)],
                                 {"ratios": list(ratios), "mix": {**mix, "lead": str(q * e)}}, 0, math.inf)
        if sign * bound <= 0:     # greatest: −f_1 / f_W ≤ bound must be negative
            return "the polar bound on the family's first-width share is not positive"
        return 1 / (sign * bound)
    first, last = (iv.log(_interval(Fraction(r))) for r in (ratios[0], ratios[-1]))
    lead = iv.exp(_interval(q * e) * (last - first))
    terms, limits = [], []
    for r in reached:
        rate = _interval(Fraction(r.crossover.power) * (r.crossover.leading - r.crossover.dropped))
        if r.crossover.crossover is None:
            limits.append(lead * iv.exp(-rate * (last - first)))
            continue
        beta = iv.exp(rate * iv.log(_interval(Fraction(r.crossover.crossover))))
        terms.append((beta * iv.exp(-rate * last), beta * iv.exp(-rate * first)))
    if 2 ** len(terms) > MAX_VERTICES:
        return f"{len(terms)} reaches of known ratio: more than {MAX_VERTICES} box vertices"
    vertices = [lead * (1 + sum(t[0] for t in picked)) / (1 + sum(t[1] for t in picked))
                for picked in (tuple(t for t, on in zip(terms, vertex) if on)
                               for vertex in product((False, True), repeat=len(terms)))]
    return (min if least else max)(_fraction(x._mpi_[0 if least else 1]) for x in vertices + limits)


def law_fit(reached, engine, ratios, seeds) -> tuple:
    """(why the low side is undetermined, else None; its fits; whether more seeds can lift it) of a row of derived width
    exponent ``engine`` (a Fraction: a mix's atoms carry it exactly) that the crossovers ``reached`` reach one-sidedly
    (`law_terms`), its RMS per seed at ``ratios`` (``seeds``; `low_side`), and as ``decayed`` the same law with e
    shifted by `decay_shift` on the same seeds (H_dec's fit, `decay_exclusion`); a law the widths and seeds cannot
    identify is undetermined (seed-limited where `low_side` says so)."""
    why, power, drops, order, mix = law_terms(reached, len(ratios))
    if why:
        return why, [], False
    shift = decay_shift(row_law(reached)[0])
    fit, decayed = (low_side(lead, power, list(drops), ratios, seeds, mix) for lead in (engine, engine + shift))
    for found in (fit, decayed):
        if "unidentifiable" in found:
            return (f"the low-side law is unidentifiable at the measured widths and seeds: {found['unidentifiable']}", [],
                    found.get("seed_limited", False))
    return None, [{**fit, "order": order, "decayed": decayed}], False


def decay_exclusion(fit, level) -> Record:
    """PROTOCOL 1a.1's decay exclusion of a low-side ``fit`` at ``level`` (`lack_of_fit`'s record): reject H_dec: E y
    ∈ d⊙K, the row's null family times d = r^(power·s) per width (s = `decay_shift`: RMS times n^∓DECAY on the open
    side), by the shipped lack-of-fit test of its ``decayed`` fit, `low_side(e + s, power, drops, ratios, seeds, mix)`
    (`law_fit`; exponents and a mix's lead power·(e + s) exact). Exactly H_dec: the shifted normaliser is v·d and the
    law's columns relative to it are the unshifted ones, so M' = diag(1/(v·d))[e_W, Q] gives M'ᵀ(d⊙f) = Mᵀf, and T± and
    Hotelling's T² are invariant under a fixed per-width normaliser; an exact law's null is span(d⊙X); a mix's two-cone
    null also holds −d⊙K (conservative for passing). Only a certified rejection counts: "numerical, not certified" or
    "undetermined" does not reject. Its power needs M'ᵀK ∩ M'ᵀ(d⊙K) = {0} (`design.certificate`)."""
    return lack_of_fit(fit["decayed"], level)


def contrast_constant(direction, power, e, ratios, side, end) -> tuple:
    """(q, c, whether the deviation lowers y's end ratio) of a row's decay bound on ``side`` (`decay_contrast`): y =
    RMS^q, q the row's law power (``power``, `row_law`; 1 for a row no crossover reaches, ``direction`` None); c = ρ κ,
    κ = r^(q s) the registered rate's move (s `decay_shift` on the open side, −DECAY for a row no crossover reaches, its
    negative on the closed side; r the last width over the first) and ρ the end ratio the side's null starts from: the
    derived power law's r^(q e) on the open side and wherever no crossover reaches the row, else ``end``, K's extreme
    end ratio, its least where the open side's deviation lowers y (`closed_starts_least`), else its greatest
    (`family_end_ratio`); moved outward by a relative 1e-12 so the null holds its own boundary whatever the float
    power's rounding."""
    q = Fraction(1) if direction is None else Fraction(power)
    shift = (-DECAY if direction is None else decay_shift(direction)) * {"open": 1, "closed": -1}[side]
    lowers = q * shift < 0
    r = ratios[-1] / ratios[0]
    rho = r ** float(q * Fraction(e)) if side == "open" or direction is None else float(end)
    c = rho * r ** float(q * shift)
    return q, c * (1 + 1e-12 if lowers else 1 - 1e-12), lowers


def decay_contrast(direction, power, e, ratios, seeds, side, end) -> dict | None:
    """PROTOCOL 1a.1's decay bound on ``side`` of a row of derived exponent ``e``: {"side", "power", "constant",
    "mean", "se", "df"} of the per-seed contrast x = y_W / c − y_1 (its negative where the deviation raises y's end
    ratio), y = RMS^q at the last and first widths (`contrast_constant`, ``end`` K's extreme end ratio; ``seeds``: per
    seed, the RMS at each of ``ratios``), or None (fewer than two seeds, an RMS zero or not finite).
    `decay_bound_rejects` rejects H_slow: E x ≤ 0 by a one-sided t. Coverage (`claims.DECAY_CONTRAST_NULL`), c = ρ κ:
    a law with f_W ≤ ρ f_1 moved by τ ≤ κ, or f_W ≥ ρ f_1 moved by τ ≥ κ, has E x ≤ 0 (x's sign taken). The open side
    (ρ = r^(q e)) holds every law the crossovers move toward their side, inside K or not, moved past the registered
    rate the way the slope check leaves open; the closed side (ρ an outward bound on K's least end
    ratio where the open side's deviation lowers y, else its greatest; `closed_starts_least`) holds every law of K
    moved past it the other way (growth or vanishing on a row no crossover reaches: K is
    its power law). x is linear in y, so under `assumptions.GAUSSIAN_GATE_SEEDS` its t is exactly Student's at E x =
    0 and smaller below: level ≤ the look's pass level on all of H_slow; a row passes only where both sides reject
    (intersection-union)."""
    q, c, lowers = contrast_constant(direction, power, e, ratios, side, end)
    ys = np.asarray(seeds, dtype=float) ** float(q)
    if len(ys) < 2 or not (np.isfinite(ys).all() and (ys > 0).all()):
        return None
    x = (ys[:, -1] / c - ys[:, 0]) * (1 if lowers else -1)
    return {"side": side, "power": str(q), "constant": c, "mean": float(x.mean()),
            "se": float(x.std(ddof=1) / math.sqrt(len(x))), "df": len(x) - 1}


def decay_bound_rejects(bound, level) -> Passed:
    """Whether a row's decay bound (`decay_contrast`; None: no) rejects H_slow at ``level``: mean / se reaches the
    one-sided Student-t quantile (outward certified, `quantiles.t_isf`, rounded up); recorded on ``bound``."""
    if bound is None:
        return False
    bound["level"], bound["threshold"] = level, _float_above(t_isf(level, bound["df"]))
    spread_free = math.inf if bound["mean"] > 0 else -math.inf      # seeds all alike: the mean's sign decides
    bound["t"] = bound["mean"] / bound["se"] if bound["se"] > 0 else spread_free
    bound["rejects"] = bound["t"] >= bound["threshold"]
    return bound["rejects"]


def criteria(arm, derivation, widths, rms, steps, of_design=REGISTERED) -> list[dict]:
    """One row per measured quantity of the design ``of_design`` (``rms``: width -> quantity -> its RMS per seed): the
    derived width exponent e (forward: `Derivation.forward`, delta: the one-step `Derivation.delta`, read by
    `validate.compare`) and the measured slope over all widths, the mean of per-seed slopes with its standard error
    (``slope``; an undetermined row reports the slope of the seeds' mean RMS) (the delta measured is the cumulative
    change after ``--steps`` steps, compared with the one-step prediction). The crossovers along width that bound a
    change through ``steps`` steps (`Crossover.applies`) and move the row's slope (`Derivation.crossover_reach`, resting
    on `crossover.CROSSOVER_PROBE`, which a reached row records in ``stated``) set its check (`row_law`, `slope_check`):
    none, two-sided within SLOPE_TOLERANCE plus its margin of e; lowering it, at most that above e and, below, their law
    fitted (`low_side`, to the order `law_drops` reads, recorded as the fit's ``order``; a mix of one gap with its null
    family, `mix_atoms`, one of several gaps undetermined) with its leading coefficient significantly positive and the
    decay excluded (`judge_at`, `decay_exclusion`); raising it, the mirror (at least SLOPE_TOLERANCE plus its margin
    below e; the law's power is negative). A quantity without a single derived exponent (missing, an Envelope,
    Undetermined, its evaluation refused, resting on a rule requirement violated along width,
    `Derivation.unsound_along`), measured across a crossover of its exponent (`Derivation.crossed_along`: past a "below"
    one, the rank reading's, or before an "above" one of alternatives), whose crossovers leave it undetermined
    (`row_law`), whose mix its widths do not identify (`law_drops`), or whose law is unidentifiable, is undetermined: it
    does not pass, and its measured slope is still reported (None only where the RMS is zero); ``seed_limited`` where
    more seeds can lift it (`law_fit`, a slope without a standard error). Rows of a `UNSOUND_REPORTED` arm undetermined
    only by violated requirements are reported, not gated. Each "above" crossover's own minimum width
    (`Crossover.min_ratio` at SLOPE_TOLERANCE times ``widths[0]``, the traced base width) and each "below" one's maximum
    (`Crossover.max_ratio`) are reported, not gated: they bound nothing about the row. Every row with a derived
    exponent, reached or not, carries its decay bounds (``decay_bounds``: side -> `decay_contrast`). ``passed`` is set
    by `judge`. ``derivation``: `reading`'s (its `held_reading`, as `measure` holds the selections), or its refusal:
    every row is undetermined with it."""
    ratios = tuple(width / widths[0] for width in widths)
    keys = list(rms[widths[0]])
    mean = {width: {key: float(np.mean(seeds)) for key, seeds in by.items()} for width, by in rms.items()}
    reasons, comparable, violations, laws = {}, [], {}, {}
    refused = isinstance(derivation, REFUSALS)
    if refused:
        unsound_along_width, reach, past, below = {}, {}, {}, {}
    else:
        unsound_along_width = derivation.unsound_along({"width": Fraction(1)})
        reach = {key: applying for key, found in derivation.crossover_reach("width").items()
                 if (applying := tuple(r for r in found if r.crossover.applies(steps)))}
        past = derivation.crossed_along("width", ratios, step=steps)
        below = {key: tuple(c for c in found if c.holds == "below")
                 for key, found in derivation.crossovers_along("width", step=steps).items()}
    for quantity, name in keys:
        direction, power, gaps, undetermined, _ = laws[quantity, name] = row_law(reach.get((quantity, name), ()))
        if refused:
            reasons[quantity, name] = str(derivation)
            continue
        exponent = (derivation.forward if quantity == "forward" else derivation.delta).get(name)
        unsound = unsound_along_width.get((quantity, name))
        if unsound:
            violations[quantity, name] = _violations(unsound)
            reasons[quantity, name] = _unsound_reason(quantity, unsound)
        elif not isinstance(exponent, Mono):
            reasons[quantity, name] = f"the derivation's {quantity} exponent is {exponent}"
        elif past.get((quantity, name)):
            reasons[quantity, name] = ("it is measured across a crossover of its exponent: "
                                       + "; ".join(map(str, past[quantity, name])))
        elif undetermined:
            reasons[quantity, name] = undetermined
        else:
            comparable.append((quantity, name))
    data = {ratio: {key: rms[width][key] for key in comparable} for ratio, width in zip(ratios, widths)}
    checks = {(check.quantity, check.name): check
              for check in compare(derivation.graph, derivation, "width", ratios, data, executed=Executed(
                  tuple(np.log(np.array(ratios, dtype=float))), ADAM if steps == 1 else None,  # AdamW, as `measure` runs
                  True, steps=steps))     # the forward rows are read before any step (`measure`)     # width at a fixed depth: no pooled copy count varies
              } if comparable else {}
    rows = []
    for key in keys:
        check = checks.get(key)
        reason = reasons.get(key)
        if reason is None and check is None:
            reason = "no slope measured"
        if reason is None and not math.isfinite(check.engine):
            reason = f"the derived exponent's slope is {check.engine}"
        seed_limited = False
        if reason is None and not math.isfinite(check.se):
            reason, seed_limited = "fewer than two seeds give its slope no standard error", True
        ys = [mean[width][key] for width in widths]
        # a gated slope is `compare`'s mean of per-seed slopes, the estimator its standard error belongs to
        if reason is None:
            measured = check.measured
        else:
            measured = float(np.polyfit(np.log(ratios), np.log(ys), 1)[0]) if all(y > 0 for y in ys) else None
        direction, mixed = laws[key][0], laws[key][4]
        reached = reach.get(key, ())
        seeds = [[rms[width][key][seed] for width in widths] for seed in range(len(rms[widths[0]][key]))]
        fits, bound = [], None
        if reason is None:
            engine = (derivation.forward if key[0] == "forward" else derivation.delta)[key[1]].at({"width": Fraction(1)})
            end = None
            if direction is not None:
                reason, fits, seed_limited = law_fit(reached, engine, ratios, seeds)
            if reason is None and direction is not None:
                end = family_end_ratio(laws[key][1], engine, reached, mix_atoms(reached) if mixed else None, ratios,
                                       closed_starts_least(direction, laws[key][1]))
                if isinstance(end, str):
                    reason = f"its closed decay bound has no constant: {end}"
        if reason is None:
            bound = {side: decay_contrast(direction, laws[key][1], engine, ratios, seeds, side, end) for side in SIDES}
            bound = None if None in bound.values() else bound
        rows.append({
            "arm": arm,
            "design": of_design,
            "quantity": key[0],
            "tensor": key[1],
            "predicted": None if reason else check.engine,
            "direction": direction,
            "measured": measured,
            "rms": {str(width): rms[width][key] for width in widths},
            "crossovers": [f"{r.crossover} ({r.direction})" for r in reached] + [str(c) for c in below.get(key, ())],
            "stated": [s.name for s in crossover.stated([r.crossover for r in reached] + list(below.get(key, ())))]
                      + ([crossover.CROSSOVER_PROBE.name] if reached else [])
                      + ([crossover.CYCLE_RATE.name] if any(r.cycle for r in reached) else [])
                      + ([crossover.PATH_MIX.name] if mixed else []),
            "local_min_widths": [None if (low := r.crossover.min_ratio(SLOPE_TOLERANCE)) is None else low * widths[0]
                                 for r in reached],
            "local_max_widths": [None if (high := c.max_ratio()) is None else high * widths[0]
                                 for c in below.get(key, ())],
            "low_side": [] if reason else fits,
            "decay_bounds": None if reason else bound,
            "violations": violations.get(key, []),
            "undetermined": reason,
            "seed_limited": seed_limited,
            "reported": arm in UNSOUND_REPORTED and key in violations,
            "slope": None if reason else {"se": check.se, "seeds": len(rms[widths[0]][key])},
        })
    return rows


def test_level(tests, look) -> float:
    """Each fail-class test's level at ``look`` in a model run of ``tests`` such tests (its slope checks and lack-of-fit
    tests, `n_row_tests`, and its conformance tests, `n_tests`): the look's `look_level` of FAIL_SHARE over both
    models and the tests (Bonferroni), rounded down to a float."""
    return _float_below(look_level(FAIL_SHARE, look) / (len(ARCHS) * max(tests, 1)))


def pass_level(look) -> float:
    """Each pass-class test's level at ``look`` (a row's decay bound, a fit's t-test, its `decay_exclusion`): the
    look's whole `look_level` of PASS_SHARE (passing needs every one to reject, so one true null bounds the pass),
    rounded down to a float."""
    return _float_below(look_level(PASS_SHARE, look))


def _float_below(value) -> float:
    """The greatest float at most the Fraction ``value``."""
    found = float(value)
    return found if Fraction(found) <= value else math.nextafter(found, -math.inf)


def n_row_tests(rows) -> int:
    """The tests of a model run's ``rows``: each slope check and each low-side fit."""
    return sum((row["slope"] is not None) + len(row["low_side"]) for row in rows)


@cache
def lack_of_fit_threshold(level, p, seeds) -> float:
    """The lack-of-fit D²'s rejection threshold at ``level`` (`lack_of_fit`): Hotelling's T²(p, seeds − 1) quantile,
    p (seeds − 1) / (seeds − p) times the F(p, seeds − p) quantile."""
    return p * (seeds - 1) / (seeds - p) * float(stats.f.isf(level, p, seeds - p))


def lack_of_fit_fails(found) -> Fired:
    """Whether a `lack_of_fit` result fails its fit's pass (`fit_passes`): a certified rejection or undetermined."""
    return found["D2_rejects"] or found["D2_undetermined"]


def fit_passes(fit, fail_level, pass_level) -> Passed:
    """Whether a low-side fit's law holds: a / se reaches the one-sided Student-t quantile at ``pass_level`` (outward
    certified, `quantiles.t_isf`, rounded up to a float) and the lack-of-fit test at ``fail_level`` neither rejects nor
    is undetermined (`lack_of_fit`; each recorded on ``fit``)."""
    fit["level"], fit["pass_level"] = fail_level, pass_level
    fit["threshold"] = _float_above(t_isf(pass_level, fit["df"]))
    fit.update(lack_of_fit(fit, fail_level))
    fit["t"] = fit["a"] / fit["se"]
    fit["passed"] = fit["t"] >= fit["threshold"] and not lack_of_fit_fails(fit)
    return fit["passed"]


def slope_check(row) -> Check:
    """``row``'s slope (measured, predicted, ``slope``'s se and seeds) as a `validate.Check`, one-sided where its
    crossovers bound it (lowering: open below)."""
    side = {crossover.LOWERS: UPPER, crossover.RAISES: LOWER}.get(row["direction"])
    bound = None if side is None else Bound(side, "its crossovers along width")
    return Check(row["quantity"], row["tensor"], row["predicted"], row["measured"], **row["slope"], bound=bound)


def judge(rows, check_tests, look) -> list[dict]:
    """`judge_at` look ``look``'s levels (``rows``: one model's run, with ``check_tests`` conformance tests)."""
    return judge_at(rows, test_level(n_row_tests(rows) + check_tests, look), pass_level(look))


def judge_at(rows, fail_level, pass_level) -> Record:
    """Set each row's ``passed``: its slope is within SLOPE_TOLERANCE plus its margin at ``fail_level`` of the derived
    exponent (``slope_failure``: why not, `Check.failure`) and powered (`Check.seeds_needed`: a margin above
    SLOPE_TOLERANCE hides a deviation the allowance admits), both its decay bounds reject at ``pass_level``
    (`decay_bound_rejects`), and every low-side fit's law holds (`fit_passes`) and its decay is excluded at
    ``pass_level`` (``decay``, `decay_exclusion`)."""
    for row in rows:
        for fit in row["low_side"]:
            fit_passes(fit, fail_level, pass_level)
            fit["decay"] = decay_exclusion(fit, pass_level)
        row["slope_failure"], row["slope_seeds_needed"] = None, None
        if row["slope"] is not None:
            check = slope_check(row)
            row["slope_margin"] = check.margin(fail_level)
            row["slope_failure"] = check.failure(SLOPE_TOLERANCE, fail_level)
            row["slope_seeds_needed"] = check.seeds_needed(SLOPE_TOLERANCE, fail_level)
        row["slope_powered"] = row["slope"] is not None and row["slope_seeds_needed"] is None
        bounds = row["decay_bounds"]
        bounded = bounds is not None and all([decay_bound_rejects(bound, pass_level) for bound in bounds.values()])
        row["passed"] = (row["slope_powered"] and row["slope_failure"] is None and bounded
                         and all(f["passed"] and f["decay"]["D2_rejects"] for f in row["low_side"]))
    return rows


def decide(rows, gated, missing, conformance, last) -> Record:
    """(verdict, reasons) of one look (PROTOCOL 1a.1, registered looks) of a model's judged ``rows``: "FAIL" on any
    fail-class rejection (a slope check, a lack-of-fit test, a ``conformance`` failure or measurement error), an
    undetermined row (not reported), a ``missing`` row or an arm without ``gated`` tensors; "PASS" where every row
    passes (`judge_at`) and ``conformance`` has nothing underpowered; else "continue", which at the ``last`` look is
    "FAIL" as underpowered at the cap. ``conformance``: (failures, underpowered), None where not run (rows only). A
    lack-of-fit test left undetermined is no decision, and neither is a row undetermined only for want of seeds
    (``seed_limited``: a fit or slope the look's seeds cannot identify); a structural undetermined row fails."""
    failing = [f"{arm}: no gated tensors" for arm, tensors in gated.items() if not tensors]
    failing += [f"{' '.join(map(str, entry))}: missing" for entry in missing]
    pending = []
    for row in rows:
        if row["reported"]:
            continue
        name = f"{row['arm']} {row['design']} {row['quantity']} {row['tensor']}"
        if row["undetermined"]:
            (pending if row["seed_limited"] else failing).append(f"{name}: undetermined ({row['undetermined']})")
            continue
        if row["slope_failure"]:
            failing.append(f"{name}: slope {row['slope_failure']}")
        failing += [f"{name}: lack of fit rejects {fit['law']}" for fit in row["low_side"] if fit["D2_rejects"]]
        if not row["passed"]:
            pending.append(name)
    if conformance is not None:
        failing += conformance[0]
        pending += conformance[1]
    if failing:
        return "FAIL", failing
    if not pending:
        return "PASS", []
    return ("FAIL", [f"underpowered at the cap: {name}" for name in pending]) if last else ("continue", pending)


def on_gpu(device) -> Passed:
    """Whether ``device`` is a GPU: PROTOCOL 1a.1 never uses a CPU number for the gate."""
    return torch.device(device).type == "cuda"


def _publish(path, text) -> None:
    """Replace the file ``path`` by ``text`` atomically and durably."""
    partial = path.with_name(path.name + ".tmp")
    _write_durable(partial, text)
    os.replace(partial, path)
    _sync(path.parent)


def load_checkpoint(path, run, parser) -> tuple[dict, dict]:
    """(the samples {key (`append_sample`'s): {(quantity, tensor): RMS}}, the looks {look: record} (`append_look`)) a
    killed run left in ``path`` (a JSONL: ``run``, then one line per sample or decided look), starting the file if
    absent or cut off before its run line is complete. Refused if they belong to another run (its code included: the
    commit and the uncommitted edits), or where git cannot tell the code; a corrupt line raises."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and None in (run["commit"], run["edits"]):
        parser.error(f"{path}: git cannot tell this run's code, so its checkpoint may come from other code; delete it")
    *lines, tail = path.read_text().split("\n") if path.exists() else [""]    # tail: a line the kill cut short
    if not lines:
        _publish(path, json.dumps(run) + "\n")
        return {}, {}
    if tail:
        _publish(path, "".join(line + "\n" for line in lines))
    if json.loads(lines[0]) != run:
        parser.error(f"{path} holds the run {json.loads(lines[0])}, not this run's {run}: delete it to start over")
    entries = [json.loads(line) for line in lines[1:]]
    samples = {tuple(key): {(quantity, tensor): value for quantity, tensor, value in sample}
               for *key, sample in (entry for entry in entries if isinstance(entry, list))}
    return samples, {entry["look"]: entry for entry in entries if isinstance(entry, dict)}


def _append(path, entry) -> None:
    """Append ``entry`` as one JSON line to the checkpoint ``path``, durably."""
    with path.open("a") as file:
        file.write(json.dumps(entry) + "\n")
        file.flush()
        os.fsync(file.fileno())


def append_sample(path, key, sample) -> None:
    """Append the ``sample`` of ``key`` to the checkpoint ``path``, durably."""
    _append(path, [*key, [[*item, value] for item, value in sample.items()]])


def append_look(path, record) -> None:
    """Append a decided look's ``record`` (its look, verdict and module_conformance result) to the checkpoint ``path``
    before the decision is reported, so a resumed run replays it instead of measuring conformance again."""
    _append(path, record)


EXECUTED_COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def probe_rules_refusal(args, widths) -> str | None:
    """Why a probe would not test the registered arm's coefficients: the engine derives, at its layout, an executed
    coefficient other than the registered one (a probe runs the registered model and coefficients, `run_sample`, and
    reads its rows off its own trace at its layout and steps)."""
    def rules(layout, steps) -> dict:
        engine_args = argparse.Namespace(**{**vars(args), "log2_lr": LOG2_LR["engine"], "steps": steps})
        return engine(_config(engine_args, args.arch, "engine", widths[0], 1, widths, layout))[2]
    registered = rules(None, args.steps)
    for name, probe in probes(args.arch).items():
        found = rules(probe.layout, probe.steps)
        both = registered.keys() & found.keys()
        if differing := sorted((registered.keys() ^ found.keys()) | {param for param in both if any(
                getattr(registered[param], c) != getattr(found[param], c) for c in EXECUTED_COEFFICIENTS)}):
            return f"probe {name}: its trace derives executed coefficients of {differing} other than the registered"
    return None


def design_rows(arch, name, traced, rows) -> list[dict]:
    """The rows of ``rows`` (`criteria`'s) the design ``name`` gates (`design_gates`), a probe's premises stated on
    each."""
    gates = design_gates(arch, name, traced)
    stated = [s.name for s in probes(arch)[name].stated] if name in probes(arch) else []
    return [{**row, "stated": row["stated"] + stated} for row in rows
            if row["quantity"] in gates.get(row["tensor"], ())]


def gated_keys(arch, name, traced) -> list[tuple]:
    """The (design, quantity, tensor) rows the design ``name`` gates (`design_gates`)."""
    return [(name, quantity, tensor) for tensor, quantities in design_gates(arch, name, traced).items()
            for quantity in quantities]


def measured(args, name, arm, widths, seeds, traced, positions, done, checkpoint) -> dict:
    """{width: {(quantity, tensor): RMS per seed}} of ``arm`` on the design ``name`` (`REGISTERED` or a probe's) over
    ``seeds``, measuring (and checkpointing) only the samples ``done`` lacks, so a later look extends the earlier
    ones. A probe runs the registered run's model and coefficients (`run_sample`)."""
    args.log2_lr = LOG2_LR[arm]
    probe = probes(args.arch).get(name)
    rms = {}
    for width in widths:
        for seed in seeds:
            key = (name, arm, width, seed)
            if key not in done:
                done[key] = run_sample(args, _config(args, args.arch, arm, width, seed, widths), traced, positions,
                                       probe)
                append_sample(checkpoint, key, done[key])
        samples = [done[name, arm, width, seed] for seed in seeds]
        rms[width] = {key: [sample[key] for sample in samples] for key in samples[0]}
    return rms


def report(rows, tag) -> None:
    """Print each judged row and its low-side fits."""
    for row in rows:
        if row["passed"]:
            verdict = "PASS"
        elif row["reported"]:
            verdict = f"REPORTED ({row['undetermined']})"
        elif row["undetermined"]:
            verdict = f"UNDETERMINED ({row['undetermined']})"
        elif row["slope_failure"] or any(fit["D2_rejects"] for fit in row["low_side"]):
            verdict = "FAIL"
        elif row["slope_seeds_needed"] is not None:
            verdict = (f"OPEN (slope underpowered: margin {row['slope_margin']:.3f} > {SLOPE_TOLERANCE}, "
                       f"needs ~{row['slope_seeds_needed']} seeds)")
        else:
            verdict = "OPEN"
        allowed = SLOPE_TOLERANCE + row.get("slope_margin", 0)
        bound = {crossover.LOWERS: f" (one-sided: ≤ {(row['predicted'] or 0) + allowed:+.3f})",
                 crossover.RAISES: f" (one-sided: ≥ {(row['predicted'] or 0) - allowed:+.3f})"}
        predicted_slope = ("n/a" if row["predicted"] is None
                           else f"{row['predicted']:+.3f}" + bound.get(row["direction"], ""))
        measured_slope = "n/a" if row["measured"] is None else f"{row['measured']:+.3f}"
        print(f"{tag}{row['arm']:6s} {row['design']:10s} {row['quantity']:7s} {row['tensor']:24s} derived "
              f"{predicted_slope} measured {measured_slope} {verdict}")
        for bound in (row["decay_bounds"] or {}).values():
            print(f"{tag}       decay bound, {bound['side']} side (RMS^{float(Fraction(bound['power'])):g} end "
                  f"contrast, n^±{float(DECAY)} or faster): t = {bound['t']:.2f} vs ≥ {bound['threshold']:.2f} (df "
                  f"{bound['df']}, level {bound['level']:.2g}): {'excluded' if bound['rejects'] else 'not excluded'}")
        for fit in row["low_side"]:
            decay = fit["decay"]
            print(f"{tag}       low side {fit['law']}: a = {fit['a']:.4g} ± {fit['se']:.2g}, t = {fit['t']:.2f} "
                  f"vs ≥ {fit['threshold']:.2f} (df {fit['df']}, level {fit['pass_level']:.2g}); lack-of-fit D² = "
                  f"{fit['D2']:.3g} ({fit['D2_reading']}) vs ≤ {fit['D2_threshold']:.3g} "
                  f"({'two-cone T±' if 'mix' in fit else 'Hotelling T²'}, p {fit['p']}, level {fit['level']:.2g}); "
                  f"decay n^-{DECAY} excluded: D² = {decay['D2']:.3g} ({decay['D2_reading']}) vs > "
                  f"{decay['D2_threshold']:.3g} (level {fit['pass_level']:.2g}): "
                  f"{'yes' if decay['D2_rejects'] else 'no'}; resting on {GAUSSIAN_GATE_SEEDS.name} "
                  f"(`assumptions.GAUSSIAN_GATE_SEEDS`), term cosine {fit['cosine']:.3f}")


def _light(row) -> dict:
    """``row`` without its per-seed data, as an earlier look records it (the last look's rows keep it)."""
    heavy = ("samples", "map", "sigma", "decayed")
    return {**{key: value for key, value in row.items() if key != "rms"},
            "low_side": [{key: value for key, value in fit.items() if key not in heavy} for fit in row["low_side"]]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--widths", help="comma-separated (default: the model's registered `WIDTHS`)")
    seeding = parser.add_mutually_exclusive_group(required=True)
    seeding.add_argument("--gate", action="store_true", help="the model's registered looks (`LOOKS`, `look_schedule`), "
                         "stopping at the first decision")
    seeding.add_argument("--selector", action="store_true", help="run `selector_seeds`: the pilot `seeds.py` plans "
                         "`LOOKS` from")
    seeding.add_argument("--seeds", type=int, help="a diagnostic at N seeds from DIAGNOSTIC_FIRST_SEED at the first "
                         "look's levels: no verdict")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--skip-conformance", action="store_true",
                        help="a check without module_conformance (it outgrows a small box): never the gate")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():     # published atomically (`_publish`): an existing output is complete, never looked at again
        published = json.loads(output.read_text())
        return _exit_code(published["verdict"], published["skip_conformance"])
    widths = list(WIDTHS[args.arch]) if args.widths is None else [int(value) for value in args.widths.split(",")]
    if args.gate and args.arch in LOOKS_PENDING:
        parser.error(f"{args.arch}'s looks are not registered: its selector pilot sets `LOOKS` first (PROTOCOL 1a.1, "
                     "selector pilot)")
    steps = {REGISTERED: args.steps, **{name: probe.steps for name, probe in probes(args.arch).items()}}
    derived = {REGISTERED: design.trace_arms(args, args.arch, widths)}
    for name, probe in probes(args.arch).items():
        derived[name] = design.trace_arms(argparse.Namespace(**{**vars(args), "steps": probe.steps}), args.arch,
                                          widths, probe.layout, name)
    # before any seed runs, whatever the run; a diagnostic still measures beside an arm whose evaluation is refused
    for name, found in derived.items():
        if reason := design.refusal(found, widths, steps[name], refused_arms=args.seeds is None):
            parser.error(f"the measurement design {name} is refused: {reason}")
    if reason := probe_rules_refusal(args, widths):
        parser.error(reason)
    kind = ("selector" if args.selector else "diagnostic" if args.seeds is not None
            else "gate" if (tuple(widths), args.steps) == (WIDTHS[args.arch], STEPS) and on_gpu(args.device)
            else "check")
    if kind == "gate" and args.skip_conformance:
        parser.error("the gate runs module_conformance: --skip-conformance is for a check only")
    selector = selector_seeds(len(widths))
    if args.gate:
        n0, cap = LOOKS[args.arch]
        if cap >= selector.start:
            parser.error(f"the registered cap {cap} reaches the selector's seeds, from {selector.start}: the gate's "
                         "seeds stay below them")
        try:
            looks = look_schedule(n0, cap)
        except ValueError as error:
            parser.error(str(error))
    elif args.selector:
        looks = [len(selector)]
    else:
        looks = [args.seeds]
    if not args.skip_conformance and looks[0] < 2:
        parser.error(f"module_conformance needs a standard error, so at least two seeds: --seeds {args.seeds}")
    first = selector.start if args.selector else 1 if args.gate else DIAGNOSTIC_FIRST_SEED
    checkpoint = output.with_name(output.name + ".partial.jsonl")
    identity = {"arch": args.arch, "widths": widths, "steps": args.steps, "first_seed": first, "looks": looks,
                "kind": kind, "device": args.device, "skip_conformance": args.skip_conformance, "commit": git_commit(),
                "edits": git_edits()}
    done, recorded = load_checkpoint(checkpoint, identity, parser)
    # an arm's issues are reported (a refused evaluation's: its reasons)
    prepared = {(name, arm): (traced, derivation, refusal_reasons(derivation) if isinstance(derivation, REFUSALS)
                              else [str(issue) for issue in derivation.issues], positions)
                for name, found in derived.items() for arm, (traced, derivation, _, positions) in found.items()}
    gated = {arm: [key for (name, at), (traced, *_) in prepared.items() if at == arm
                   for key in gated_keys(args.arch, name, traced)] for arm in ARMS}
    tag = "" if kind == "gate" else f"[{kind}] "     # a line read out of context still says it is not the gate
    evaluations, record = [], None
    for look, n in enumerate(looks):
        seeds = range(first, first + n)
        rows = []
        for (name, arm), (traced, derivation, _, positions) in prepared.items():
            rms = measured(args, name, arm, widths, seeds, traced, positions, done, checkpoint)
            rows += design_rows(args.arch, name, traced, criteria(arm, derivation, widths, rms, steps[name], name))
        missing = sorted({(arm, *key) for arm in ARMS for key in gated[arm]}
                         - {(row["arm"], row["design"], row["quantity"], row["tensor"]) for row in rows})
        if look in recorded:      # decided before a kill: its module_conformance result replayed, never re-measured
            tests, failures, underpowered, record = (recorded[look][key] for key in ("tests", "failures",
                                                                                   "underpowered", "record"))
            judge(rows, tests, look)
            levels = test_level(n_row_tests(rows) + tests, look), pass_level(look)
        else:
            checks, error = ([], None) if args.skip_conformance else conformance_checks(args, widths, seeds)
            tests = n_tests(checks)
            judge(rows, tests, look)
            levels = test_level(n_row_tests(rows) + tests, look), pass_level(look)
            failures = underpowered = None        # None: not run
            if not args.skip_conformance:
                failing, underpowered = gate(checks, TOLERANCE, levels[0])
                failures = ([] if error is None else [error]) + ([] if checks or error else ["ran no checks"]) + failing
                if args.selector:
                    record = conformance_record(checks, error, levels[0])
        verdict, reasons = decide(rows, gated, missing, None if args.skip_conformance else (failures, underpowered),
                                  look == len(looks) - 1)
        if look in recorded and recorded[look]["verdict"] != verdict:
            parser.error(f"look {look} replays to {verdict}, not its recorded {recorded[look]['verdict']}: the "
                         f"checkpoint {checkpoint} does not reproduce; delete it to start over")
        if look not in recorded:
            append_look(checkpoint, {"look": look, "verdict": verdict, "tests": tests, "failures": failures,
                                     "underpowered": underpowered, "record": record})
        print(f"{tag}look {look}: seeds {seeds.start}..{seeds.stop - 1}, widths {widths}, {args.steps} steps; levels "
              f"{levels[0]:.3g} per fail-class test, {levels[1]:.3g} per pass-class test")
        for failure in failures or []:
            print(f"{tag}conformance FAIL {failure}")
        for note in underpowered or []:
            print(f"{tag}conformance UNDERPOWERED {note}")
        report(rows, tag)
        for arm, name, quantity, tensor in missing:
            print(f"{tag}{arm:6s} {name:10s} {quantity:7s} {tensor:24s} MISSING")
        print(f"{tag}look {look}: {verdict}" + "".join(f"\n{tag}  {reason}" for reason in reasons))
        evaluations.append({"look": look, "n": n, "fail_level": levels[0], "pass_level": levels[1], "verdict": verdict,
                            "reasons": reasons, "criteria": [_light(row) for row in rows], "missing": missing,
                            "conformance_failures": failures, "conformance_underpowered": underpowered})
        if verdict != "continue":
            break
    if kind in ("selector", "diagnostic"):
        print(f"{tag}{kind}: no verdict (seeds {seeds.start}..{seeds.stop - 1})")
    elif args.skip_conformance:
        print(f"{kind}: NO RESULT, module conformance NOT run (--skip-conformance); the rows alone: {verdict} at look "
              f"{look}, seeds 1..{n} (not the registered gate: no verdict)")
    else:
        print(f"{kind}: {verdict} at look {look}, seeds 1..{n}, widths {widths}, {args.steps} steps"
              + ("" if kind == "gate" else " (not the registered gate: no verdict)"))
    final = None if kind in ("selector", "diagnostic") else verdict
    output.parent.mkdir(parents=True, exist_ok=True)
    _publish(
        output,
        json.dumps(
            {
                "arch": args.arch,
                "widths": widths,
                "steps": args.steps,
                "kind": kind,
                "device": args.device,
                "commit": identity["commit"],
                "edits": identity["edits"],
                "schedule": looks,
                "looks": evaluations,
                "seeds": list(seeds),
                "gated": gated,
                "missing": missing,
                "criteria": rows,
                "issues": {f"{name} {arm}": issues for (name, arm), (_, _, issues, _) in prepared.items()},
                "conformance": record,
                "conformance_seeds": None if args.skip_conformance else n,
                "conformance_failures": failures,
                "conformance_underpowered": underpowered,
                "skip_conformance": args.skip_conformance,
                "verdict": final,
                "passed": final == "PASS" if kind == "gate" else None,
            },
            indent=2,
        )
        + "\n"
    )
    checkpoint.unlink()
    return _exit_code(final, args.skip_conformance)


def _exit_code(verdict, skip_conformance) -> int:
    """1 for a verdict other than PASS, or one without module_conformance; 0 for PASS or no verdict."""
    return int(verdict is not None and (verdict != "PASS" or skip_conformance))


if __name__ == "__main__":
    raise SystemExit(main())
