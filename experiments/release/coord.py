"""Gate 1a.1: measured width slopes of every arm against the exponents derived for that arm, on random token batches."""

import argparse
from collections import Counter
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import ADAM, Mono, crossover
from tensor_engine.assumptions import GAUSSIAN_GATE_SEEDS
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.errors import ScaleTooComplex, UnsupportedMeasurementError
from tensor_engine.frontend import _symbolic_trace
from tensor_engine.solve import Unsettled
from tensor_engine.validate import (STACK_RATIOS, Check, HeldSelection, _change,
                                    _ModuleRecorder, _node_positions, _recorded_values, _rms,
                                    _structural_position, compare, gate, held_reading, n_tests, t_isf)

from ..quantiles import f_isf, iv_precision
from .arms import TRACE_BATCH, _builders, _engine, _engine_key, build, engine_conformance, predicted
from .config import RunConfig
from .train import _sync, _write_durable, git_commit, git_edits, training_loss


TOLERANCE = 0.4    # PROTOCOL 1a.1: the engine arm's module_conformance slopes
# PROTOCOL 1a.1: the finite-size allowance of every gated width slope, before its seed margin. A stated, hand-set,
# uncalibrated number: rows without a crossover have no derived finite-size term, and the crossover terms of the
# others (`Derivation.crossover_reach`) bound only the side they move (their law is fitted instead)
SLOPE_TOLERANCE = 0.15
# PROTOCOL 1a.1: bounds the rate of failing a correct engine through a test rejecting (slope checks, low-side fits of an
# arm whose law holds, module_conformance checks, floors included), all tests over both models, split equally between
# the models' runs, then over a run's tests (`test_level`). It does not cover failing to reject (power, 1 - POWER per
# test) or a check failing as underpowered.
ERROR_RATE = 0.05
# PROTOCOL 1a.1, per model: a mixed row of one gap reads to the highest order its widths leave one lack-of-fit df
# (`law_drops`: fourth at Llama's six, change log 2026-11-09; third at DeepSeek's five); other widths, or a CPU run: a
# CPU check, not the gate
WIDTHS = {"llama": (128, 256, 512, 1024, 2048, 4096), "deepseek": (128, 256, 512, 1024, 2048)}
STEPS = 10    # PROTOCOL 1a.1
# PROTOCOL 1a.1: disjoint seed ranges (model construction reseeds the same init from a seed; `main` refuses runs where
# they meet): the gate's 1..n below SELECTOR_FIRST_SEED, the pilot that chose PILOT_SIZES from it (`selector_seeds`,
# `--selector`), the confidence pilot the count is read from at PILOT_FIRST_SEED (`--pilot`)
SELECTOR_FIRST_SEED = 10 ** 6
PILOT_FIRST_SEED = 2 * 10 ** 6
# PROTOCOL 1a.1, per model at its registered widths: the rows' pilot size (`rows_pilot_seeds`; other widths and
# module_conformance keep `pilot_seeds`), the size minimising pilot + count read from the model's CPU pilot
# (`seeds.pilot_size`, `seed_options.py --pilot-size`); a row still unresolved at it leaves no count (`seeds.bounded`)
PILOT_SIZES = {"llama": 46, "deepseek": 55920}
POWER = 0.95    # PROTOCOL 1a.1: the power each low-side test and slope margin must reach at the count its pilot derives
# PROTOCOL 1a.1: the slowest vanishing the low side must detect at that count, RMS ~ its law times n^-DECAY
DECAY = 0.3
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
CERTIFY_SHARE = 0.5    # `certified_distance`'s budget: this share of the shift that would bring its bound to the target
ARMS = ("sp", "mup", "engine")
ARCHS = tuple(WIDTHS)
# PROTOCOL 1a.1: arms outside the theory's domain, whose rows resting on violated requirements are reported, not gated
UNSOUND_REPORTED = ("sp",)
QUANTITIES = ("forward", "delta")


def pilot_seeds(widths, first=None):
    """PROTOCOL 1a.1: module_conformance's pilot seeds at ``widths`` widths (and by default the rows',
    `rows_pilot_seeds`), p_max + 3 of them from ``first`` (default PILOT_FIRST_SEED), p_max = widths − 2 the most
    lack-of-fit df a gated law has (two terms), so every row's Hotelling test has at least 3 denominator df (its F's
    mean finite)."""
    first = PILOT_FIRST_SEED if first is None else first
    return range(first, first + widths - 2 + 3)


def selector_seeds(widths):
    """PROTOCOL 1a.1: the pilot-size selector's seeds (`--selector`, rows and module_conformance; what registered
    PILOT_SIZES ran): `pilot_seeds` from SELECTOR_FIRST_SEED."""
    return pilot_seeds(widths, SELECTOR_FIRST_SEED)


def rows_pilot_seeds(arch, widths):
    """PROTOCOL 1a.1: the slope and low-side rows' pilot seeds of ``arch`` at ``widths``: from PILOT_FIRST_SEED, its
    PILOT_SIZES entry at its registered widths where larger than `pilot_seeds` (module_conformance's pilot), else
    `pilot_seeds`."""
    base = pilot_seeds(len(widths))
    size = PILOT_SIZES.get(arch, 0) if tuple(widths) == WIDTHS[arch] else 0
    return base if size <= len(base) else range(base.start, base.start + size)


def _config(args, arch, arm, width, seed, widths):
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
        320,
        128,
        32,
        True,
        args.log2_lr,
        seed,
        TRACE_BATCH,        # one step's sequences: the engine traces them (`Graph.base_uses`, the crossovers' counts)
        TRACE_BATCH * 128 * args.steps,
        TRACE_BATCH,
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
        {"batch_seqs": TRACE_BATCH, "tokens": TRACE_BATCH * 128 * args.steps},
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


def conformance_checks(args, widths, seeds):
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


def conformance_record(checks, error, level):
    """The pilot's module_conformance record for `seeds.py`: each check's slope, spread and side, and whether it fails
    at TOLERANCE plus its margin at ``level`` (`Check.failure`) in the pilot, and the tests they run (`n_tests`)."""
    rows = [{"quantity": check.quantity, "name": check.name, "engine": check.engine, "measured": check.measured,
             "se": check.se, "seeds": check.seeds, "one_sided": check.side is not None,
             "failure": check.failure(TOLERANCE, level) if math.isfinite(check.se) else None} for check in checks]
    return {"error": error, "checks": rows, "tests": n_tests(checks)}


def gated_positions(cfg, traced):
    """{engine tensor: (structural position, reference-path role or None)} of every stack's stream and every loss
    input, mapped from the trace's base build as `validate._module_measure` maps them."""
    builder, example = _builders(_engine_key(cfg))
    base = {axis: traced.bases[axis] for axis in traced.build_axes}
    with torch.random.fork_rng():
        model = builder(**base) if traced.build_with_keywords else builder(base["width"])
        inputs = example(model)
    at = _node_positions(_symbolic_trace(model, inputs), traced.stacks)
    for prefix in traced.stacks:
        if f"{prefix}.stream" not in traced.graph.tensors:
            raise UnsupportedMeasurementError(f"stack {prefix!r} has no stream tensor in the graph")
    names = [*(f"{prefix}.stream" for prefix in traced.stacks), *(tensor.name for tensor in traced.graph.loss_inputs)]
    return {name: _structural_position(traced, at, name) for name in names}


@contextmanager
def _without_indexer_kl(model):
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


def _record(model, inputs, stacks, positions):
    """(the values at ``positions`` of one eval-mode pass, the number of `objective` values it executed)."""
    model.eval()
    with torch.no_grad(), _without_indexer_kl(model):
        recorder = _ModuleRecorder(model, (inputs,), stacks,
                                   frozenset(at for at, role in positions.values() if role is not None))
        recorder.run(inputs)
    values = {name: [x.detach().clone() for x in _recorded_values(recorder, name, *position)]
              for name, position in positions.items()}
    return values, len(recorder.objectives)


def measure(model, groups, tokens, steps, stacks, positions):
    """{(quantity, tensor): RMS}: forward at init, delta after ``steps`` AdamW steps on the arms' training loss
    (`train.training_loss`, next-token targets as train.py's batches), which must train every `objective` the forward
    executes; top-k selections held fixed through every pass (`validate.HeldSelection`, as module_conformance holds
    them)."""
    optimizer = torch.optim.AdamW(groups)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    with HeldSelection() as held:
        before, objectives = _record(model, inputs, stacks, positions)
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
        after, _ = _record(model, inputs, stacks, positions)
    values = {}
    for name, xs in before.items():
        if len(after[name]) != len(xs):
            raise ValueError(f"{name}: recording changed across the optimizer steps")
        values["forward", name] = _rms(xs)
        values["delta", name] = _rms([_change(x, y) for x, y in zip(after[name], xs)])
    return values


def draw_tokens(cfg, device):
    """The batch of ``cfg``'s seed: uniform tokens, one step's sequences plus the next-token target."""
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    return torch.randint(0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1), generator=generator, device=device)


def run_sample(args, cfg, traced, positions):
    """`measure` of one freshly built model of ``cfg`` on the tokens its seed draws (one model in memory at a time)."""
    # the traced dense MoE (train checks sparse equals it), with the indexer loss train.py builds
    model, groups, _ = build(cfg, sparse_moe=False, indexer_loss=cfg.arch == "deepseek")
    model.to(args.device)
    return measure(model, groups, draw_tokens(cfg, args.device), args.steps, traced.stacks, positions)


REFUSALS = (Unsettled, ScaleTooComplex)     # an arm's evaluation not settling, or outgrowing the scale cap


def refusal_reasons(refusal) -> list[str]:
    """A `REFUSALS` refusal's reasons: an unsettled evaluation's each, the cap's message."""
    return list(refusal.unsettled) if isinstance(refusal, Unsettled) else [str(refusal)]


def reading(cfg):
    """(traced, ``cfg``'s arm's derivation as `measure` executes it, `held_reading`, its crossovers along width probed;
    or the refusal of the arm's evaluation (`REFUSALS`), which leaves every row of `criteria` undetermined)."""
    try:
        traced, derivation = predicted(cfg)
    except REFUSALS as refusal:
        return _engine(cfg)[0], refusal
    derivation = held_reading(derivation)
    derivation.crossover_reach("width")     # the probes before the measurement: a failing derivation stops here
    return traced, derivation


def _violations(unsound):
    return [{"tensor": v.tensor, "quantity": v.quantity, "issue": v.issue} for v in unsound]


def _unsound_reason(quantity, unsound):
    ops = {}
    for v in unsound:
        ops.setdefault(v.tensor, []).append(v.quantity)
    listed = ", ".join(f"{tensor} ({', '.join(dict.fromkeys(quantities))})" for tensor, quantities in ops.items())
    return (f"the derivation's {quantity} exponent rests on violated requirements at {listed}; "
            f"first: {unsound[0].tensor} {unsound[0].quantity}: {unsound[0].issue}")


def lack_of_fit_basis(exponents, ratios, mean):
    """Q: an orthonormal basis of the complement of the law's term columns r^x relative to ``mean`` (`low_side`'s; x
    numbers or exact strings), so Qᵀ(y / mean) is a seed's lack-of-fit residual."""
    r = np.asarray(ratios, dtype=float)
    terms = np.stack([r ** float(Fraction(x)) for x in exponents], axis=1) / np.asarray(mean, dtype=float)[:, None]
    return np.linalg.qr(terms, mode="complete")[0][:, len(exponents):]


def family_refusal(atoms_by_factors, widths):
    """Why a family of ``atoms_by_factors`` ({factor count: atoms}, at ``widths`` widths) is refused (a string), or
    None: its `beta_grid` columns (at least one per atom, so this bounds the atoms too) would take more than
    FAMILY_BYTES. Closed form, so nothing is allocated before the check."""
    columns = sum(count * (max(2, round(BETA_POINTS ** (1 / d))) ** d if d else 1)
                  for d, count in atoms_by_factors.items())
    if columns * widths * 8 > FAMILY_BYTES:
        return (f"its null family has up to {sum(atoms_by_factors.values())} atoms and {columns} grid columns at "
                f"{widths} widths, past the {FAMILY_BYTES} bytes of floats one copy of them may take")


def mix_atoms(reached):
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


def _family(fit):
    """(u per width, per atom [(exponent, beta bound)] per factor) of a mixed ``fit``'s family in floats."""
    rate = float(Fraction(fit["mix"]["rate"]))
    return (np.asarray(fit["ratios"], dtype=float) ** -rate,
            [[(float(Fraction(a)), ratio ** rate) for a, ratio in atom] for atom in fit["mix"]["atoms"]])


def beta_grid(factors):
    """`family_atoms`' betas (points x ``factors``) over [0, 1] of each factor's bound: a product grid of about
    BETA_POINTS points, at least both ends of each factor's range."""
    if not factors:
        return np.zeros((1, 0))
    side = np.linspace(0, 1, max(2, round(BETA_POINTS ** (1 / factors))))
    return np.stack(np.meshgrid(*[side] * factors, indexing="ij"), axis=-1).reshape(-1, factors)


def check_family(fit):
    """Raise `family_refusal`'s reason if a mixed ``fit``'s family is too large to build (before building any of it)."""
    sizes = Counter(len(atom) for atom in fit["mix"]["atoms"])
    if refusal := family_refusal(sizes, len(fit["ratios"])):
        raise ValueError(refusal)


def family_atoms(fit):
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


def cone_generators(fit, mapping):
    """The numerical null cone of a mixed ``fit`` in Z = ``mapping``ᵀ y: Mᵀ f over `family_atoms`, scaled to amplitude
    1 (an inner approximation of K)."""
    found = np.asarray(mapping, dtype=float).T @ family_atoms(fit)
    return found / found[0]


def cone_distance(centre, cov, generators):
    """(d², w) per leading index of ``centre`` (..., 2) and ``cov`` (..., 2, 2) or (2, 2): the squared S⁻¹-distance to
    the wedge of ``generators``' extreme slopes (amplitude 1; None: K = {0}, any dimension) and w = S⁻¹(centre − P),
    P the nearest point (w = 0 inside): wᵀg ≤ 0 on the wedge."""
    centre = np.asarray(centre, dtype=float)
    cov = np.broadcast_to(np.asarray(cov, dtype=float), centre.shape + centre.shape[-1:])
    near = np.zeros_like(centre) if generators is None else _wedge_nearest(centre, cov, *cross_section(generators))
    gap = centre - near
    w = np.linalg.solve(cov, gap[..., None])[..., 0]
    return (w * gap).sum(axis=-1), w


def _wedge_nearest(centre, cov, low, high):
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


def two_cone_distance(centre, cov, generators):
    """p37's T± per seed: min(d²(centre, K), d²(−centre, K)) (`cone_distance`)."""
    centre = np.asarray(centre, dtype=float)
    return np.minimum(cone_distance(centre, cov, generators)[0], cone_distance(-centre, cov, generators)[0])


def cross_section(generators):
    """(low, high): the numerical cone's cross-section at amplitude 1, an interval (p = 1)."""
    return generators[1].min(), generators[1].max()


def _fraction(x):
    """The exact value of an mpmath number (an interval's endpoint)."""
    return Fraction(*libmp.to_rational(x))


def _interval(value):
    """An mpmath interval holding the Fraction ``value``."""
    value = Fraction(value)
    return iv.mpf(value.numerator) / value.denominator


def _float_above(value):
    """The least float at least the Fraction ``value``."""
    found = float(value)
    return found if Fraction(found) >= value else math.nextafter(found, math.inf)


def polar_support(c, fit, budget, limit):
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

    def ends(per_factor):
        """(lower, upper) of c·f / f_W from each factor's per-width enclosures, each term's ends summed exactly."""
        terms = [constant]
        for i, k in enumerate(scale):
            for factor in per_factor:
                k = k * factor[i]
            terms.append(k)
        return sum(_fraction(x._mpi_[0]) for x in terms), sum(_fraction(x._mpi_[1]) for x in terms)

    def box_bound(atom):
        """(``upper``: a box's bound, its midpoint's lower end and the factor to split; the atom's root box)."""
        exponents = [_interval(Fraction(a)) for a, _ in atom]
        values, coefficients = {}, {}

        def at(k, beta):
            """Per used width, ((1 + beta u_w) / (1 + beta u_W))^s_k at ``beta`` (a float) for factor k."""
            if (k, beta) not in values:
                point = iv.mpf(beta)
                top = iv.log(1 + point * u[-1])
                values[k, beta] = [iv.exp(exponents[k] * (iv.log(1 + point * u[w]) - top)) for w in used]
            return values[k, beta]

        def series(k, w, b1, b2):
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

        def taylor(box):
            """The upper end of c·f / f_W's Taylor model on ``box``: per term the product of its factors' series at
            the midpoint (thin, so the terms cancel in their sum), its monomials of total degree SUPPORT_ORDER and each
            series' last coefficient (enclosed on the box) bounded over the box as a remainder."""
            mids = [(b1 + b2) / 2 for b1, b2 in box]
            steps = [iv.mpf([b1, b2]) - mid for (b1, b2), mid in zip(box, mids)]

            powers = [[iv.mpf(1), t] for t in steps]

            def step_power(k, j):
                """steps[k] ** j (each computed once per box)."""
                while len(powers[k]) <= j:
                    powers[k].append(powers[k][1] ** len(powers[k]))
                return powers[k][j]

            def extent(poly):
                """An enclosure over the box of the polynomial ``poly`` ({degrees per factor: coefficient})."""
                return sum((c * math.prod((step_power(k, j) for k, j in enumerate(key)), start=iv.mpf(1))
                            for key, c in poly.items()), iv.mpf(0))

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

        def upper(box, level):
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


def _endpoint(x, end):
    """An mpmath interval's lower (``end`` 0) or upper (1) end, as an exact mpf."""
    return mp.make_mpf(x._mpi_[end])


def outer_section(fit):
    """Generators (amplitude 1) of a mixed ``fit``'s certified outer wedge K⁺ ⊇ K: the numerical cross-section
    (`cross_section`) widened on each side by `polar_support`'s certified bound on how far K's slopes pass it, c = M w
    for w = (−high, 1) and (low, −1) giving c·f / f_W = M_W0 (slope − high) (M's amplitude column is e_W / v_W).
    Data-free (map, family, ratios), cached; an undecided support search only widens K⁺."""
    return _outer_section(json.dumps([fit["map"], fit["mix"], fit["ratios"], SUPPORT_SPLITS]))


@cache
def _outer_section(key):
    """`outer_section` on its fields as JSON."""
    mapping, mix, ratios, _ = json.loads(key)
    fit = {"map": mapping, "mix": mix, "ratios": ratios}
    low, high = cross_section(cone_generators(fit, mapping))
    amplitude = Fraction(mapping[-1][0])
    excess = [max(polar_support([sum(Fraction(m) * Fraction(float(x)) for m, x in zip(row, w)) for row in mapping],
                                fit, 0, math.inf)[0], 0) / amplitude for w in ((-high, 1.0), (low, -1.0))]
    ends = [-_float_above(excess[1] - Fraction(float(low))), _float_above(Fraction(float(high)) + excess[0])]
    return np.array([[1.0, 1.0], ends])


def polar(c, fit, budget, limit):
    """(``c`` (Fractions per width) with its last width lowered by `polar_support`'s bound where positive: c·f ≤ 0 on
    every atom, so c is polar to K (`claims.POLAR_SHIFT`; still in M's span: M's amplitude column is e_W / v_W);
    whether the support search decided)."""
    bound, decided = polar_support(c, fit, budget, limit)
    return [*c[:-1], c[-1] - max(bound, 0)], decided


def certified_distance(fit, samples, direction, sign, target):
    """(an exact lower bound (a Fraction) on d²(sign Z̄, K) per seed from ``direction`` w in Z, whether it is decided:
    `polar`'s). c = `polar` of M w
    (exact; M ``fit["map"]`` as its floats) is M w' with w'ᵀm ≤ 0 on K, so by Mahalanobis Cauchy–Schwarz d² ≥
    mean(c·x)² / var(c·x) over the seeds' x = sign y (``samples``, Fractions) where the mean is positive; else 0
    (`claims.CERTIFIED_DISTANCE`, `claims.TWO_CONE_LEVEL`).
    `polar` may spend CERTIFY_SHARE of the shift h_max that would bring the bound to ``target`` (floats: a guide) and
    gives up past h_max; 0 where the unshifted bound misses ``target``."""
    w = [Fraction(float(x)) for x in direction]
    c = [sum(Fraction(m) * x for m, x in zip(row, w)) for row in fit["map"]]
    most = _shift_room(np.array([float(x) for x in c]), np.asarray(fit["samples"], dtype=float), sign, target)
    if most is None:
        return Fraction(0), True
    shifted, decided = polar(c, fit, CERTIFY_SHARE * most, most)
    return directional(shifted, samples, sign), decided


def directional(c, samples, sign=1):
    """mean(x)² / var(x) (ddof 1) over the seeds' x = sign c·y (``samples``, Fractions; c exact) where the mean is
    positive, else 0: for c = M w polar to K, a lower bound on d²(sign Z̄, K) per seed (Mahalanobis
    Cauchy–Schwarz)."""
    xs = [sign * sum(k * y for k, y in zip(c, seed)) for seed in samples]
    n, total = len(xs), sum(xs)
    spread = sum(x * x for x in xs) - total * total / n
    return total * total * (n - 1) / (n * n * spread) if total > 0 and spread > 0 else Fraction(0)


def _shift_room(c, ys, sign, target):
    """The largest h ≥ 0 (by bisection, floats) at which x = sign (c − h e_W)·y keeps a positive mean and mean(x)² /
    var(x) above ``target``; None where h = 0 does not."""
    x, top = sign * ys @ c, sign * ys[:, -1]

    def reaches(h):
        shifted = x - h * top
        return shifted.mean() > 0 and shifted.mean() ** 2 > target * shifted.var(ddof=1)

    if not reaches(0.0):
        return None
    high, ceiling = 1.0, 1e15 * np.abs(c).max()     # past the ceiling: any shift the support needs is affordable
    while reaches(high):
        if high > ceiling:
            return high
        high *= 2
    low = 0.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if reaches(mid) else (low, mid)
    return low


def certified_threshold(level, p, seeds):
    """A Fraction at least Hotelling's T²(p, seeds − 1) quantile at ``level`` (`lack_of_fit_threshold`): the outward
    certified F(p, seeds − p) quantile (`quantiles.f_isf`, cached) times p (seeds − 1) / (seeds − p)."""
    return f_isf(level, p, seeds - p) * Fraction(p * (seeds - 1), seeds - p)


def low_side(e, power, drops, ratios, seeds, mix=None, recorded=None):
    """The law a row's crossovers declare (`row_law`, `law_drops`), RMS^power = a r^(power e) + sum_i b_i
    r^(power (e − drops_i)), r the width over the base width, fitted per seed (``seeds``: per seed, the RMS at each
    ratio) by least squares relative to the law's leading power v = r^(power e): fixed by design, so each seed's a is
    a fixed linear map of its y = RMS^power and a's t is exact. Records a's mean, standard error and df; the largest
    cosine between the leading term and another; ``curve``, the law at the seed means; ``sigma``, the seeds'
    covariance of y / v (``sigma_df`` its df); the seeds' y (``samples``); and the lack-of-fit coordinates Z = Mᵀy
    (``map``; their mean ``centre``, covariance ``cov``, ddof 1) for `lack_of_fit`: M = diag(1/v) Q (Q
    `lack_of_fit_basis` at v, p columns) for an exact law, diag(1/v) [e_W, Q] for a mix (``mix``, `mix_atoms`, with
    lead = power e added; p = 1 only, as `law_drops` reads a one-gap mix: other orders are refused), or the count's
    ``recorded`` map with its chosen polar ``functionals`` (`seeds.record`). Unidentifiable (a reason, not a fit)
    without more widths than terms, with no more seeds than Z's dimension, seeds all alike (or a with no spread at
    all), or, for an exact law, a covariance `exact_hotelling` cannot certify nonsingular: no float rank test, which
    would refuse well-posed rows the count powers. A term the law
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
        return {"law": law, "unidentifiable": f"{law}: a single seed gives no standard error"}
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
    mapping = (np.asarray(recorded["map"], dtype=float) if recorded and "map" in recorded
               else (q if mix is None else np.column_stack([np.eye(len(r))[-1], q])) / normaliser[:, None])
    dims = mapping.shape[1]
    if len(a) <= dims:
        return {"law": law, "unidentifiable": f"{law}: {len(a)} seeds leave the covariance of the {dims} lack-of-fit "
                                              "coordinates singular"}
    z = ys @ mapping
    cov = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
    if mix is None and exact_hotelling({"samples": ys.tolist(), "exponents": [str(x) for x in exact],
                                        "ratios": list(ratios)}) is None:
        return {"law": law, "unidentifiable": f"{law}: the seeds' lack-of-fit covariance is not certified nonsingular "
                                              "(`exact_hotelling`)"}
    fitted = terms @ np.linalg.lstsq(terms, mean / normaliser, rcond=None)[0]     # the law at the seed means
    unit = terms / np.linalg.norm(terms, axis=0)
    return {"law": law, "power": float(power), "exponents": [str(x) for x in exact], "ratios": list(ratios),
            "curve": (fitted * normaliser).tolist(), "a": float(a.mean()), "se": se, "df": len(a) - 1,
            "p": q.shape[1], "sigma": np.cov(relative, rowvar=False, ddof=1).tolist(), "sigma_df": len(a) - 1,
            "centre": z.mean(axis=0).tolist(), "cov": cov.tolist(),
            "cosine": float(max(unit[:, 0] @ unit[:, i] for i in range(1, len(exponents)))),
            "map": mapping.tolist(), "samples": ys.tolist(),
            **({} if mix is None else {"mix": {**mix, "lead": str(exact[0])}}),
            **({"functionals": recorded["functionals"]} if recorded and "functionals" in recorded else {})}


def _gauss_jordan(matrix, columns):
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


def _integers(samples):
    """The float ``samples`` (seeds × widths) times one power of two that makes every one an exact integer."""
    ratios = [[float(y).as_integer_ratio() for y in seed] for seed in samples]
    scale = max(d for seed in ratios for _, d in seed)
    return [[m * (scale // d) for m, d in seed] for seed in ratios]


def exact_hotelling(fit):
    """A lower bound (a Fraction) on Hotelling's T² of an exact-law ``fit``'s null E y ∈ span(X) (X's rows r^x at its
    ratios and exponents, each recorded value read as exact), or None where its covariance's enclosure stays singular
    (`lack_of_fit`: undetermined). The annihilator is enclosed, not rounded: Bᵀ = [−X₂X₁⁻¹, I] (X₁ the first k widths'
    rows) annihilates X exactly, and T² is the same for every exact annihilator and unchanged by a fixed per-width
    normaliser or a common scale of y; the seeds' sums and scatter are exact from the recorded floats, B in `iv`,
    raised through HOTELLING_BITS until the bound is within 2⁻⁴⁰ of the upper one."""
    ints = _integers(fit["samples"])
    n, k = len(ints), len(fit["exponents"])
    total = [sum(column) for column in zip(*ints)]
    scatter = [[n * sum(x[i] * x[j] for x in ints) - total[i] * total[j] for j in range(len(total))]
               for i in range(len(total))]                                        # n (n − 1) S
    bound = None
    for bits in HOTELLING_BITS:
        with iv_precision(bits):
            logs = [iv.log(_interval(Fraction(r))) for r in fit["ratios"]]
            rows = [[iv.exp(_interval(Fraction(x)) * log) for x in fit["exponents"]] for log in logs]
            lead = _gauss_jordan([list(column) for column in zip(*rows[:k])], rows[k:])
            if lead is None:
                continue
            annihilator = [[-c for c in solved] + [iv.mpf(int(i == j)) for j in range(len(lead))]
                           for i, solved in enumerate(lead)]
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


def _dot(a, b):
    """Σ aᵢbᵢ of two `iv` vectors."""
    return sum((x * y for x, y in zip(a, b)), iv.mpf(0))


def law_arguments(fit):
    """(e, drops) `low_side` was called with to give ``fit``, exact (Fractions) from its exact exponents."""
    power = Fraction(fit["power"])
    e = Fraction(fit["exponents"][0]) / power
    return e, [e - Fraction(x) / power for x in fit["exponents"][1:]]


def _recorded(fit):
    """The recorded functionals c = M w (exact; M ``fit["map"]`` as its floats, w ``fit["functionals"]``), K's side
    first."""
    mapping = [[Fraction(m) for m in row] for row in fit["map"]]
    return [[sum(m * Fraction(x) for m, x in zip(row, w)) for row in mapping] for w in fit["functionals"]]


def recorded_polar(fit):
    """Whether the recorded functionals are certified polar at the gate (`polar_support` ≤ 0 for the first and for
    minus the second, the −K side's): a count file is data, so its functionals are checked, not trusted."""
    return _polar_check(json.dumps([fit["functionals"], fit["map"], fit["mix"], fit["ratios"], fit["exponents"][0]]))


@cache
def _polar_check(key):
    """`recorded_polar` on its fields as JSON (cached: a gate's simulations reuse one count's functionals)."""
    functionals, mapping, mix, ratios, lead = json.loads(key)
    fit = {"functionals": functionals, "map": mapping, "mix": mix, "ratios": ratios, "exponents": [lead]}
    k_side, other = _recorded(fit)
    return all(polar_support(c, fit, 0, 0)[0] <= 0 for c in (k_side, [-x for x in other]))


def lack_of_fit(fit, level):
    """{"D2", "D2_threshold", "D2_reading", "D2_rejects", "D2_undetermined"} of ``fit``'s lack-of-fit test at ``level``
    (threshold `lack_of_fit_threshold` at p). An exact law: Hotelling's T², decided by `exact_hotelling`'s certified
    lower bound against `certified_threshold`. A mix: p37's two-cone T± = n min(d²(Z̄, K), d²(−Z̄, K)) (Theorem 9),
    rejected only on a certified lower bound past `certified_threshold`. Levels: `claims.CERTIFIED_REJECTION_LEVEL`, an
    exact law's `claims.EXACT_LAW_LEVEL`, given `assumptions.GAUSSIAN_GATE_SEEDS`. First, where the count recorded two
    functionals (``functionals``: c = M w, fixed before the gate's seeds) that `recorded_polar` certifies, both sides'
    n `directional` statistics ("certified lower bound, the count's functionals": each at most its side's part of T±;
    the rejection the count's power rests on, `seeds.directional_power`). Else T± against the certified outer wedge
    K⁺ ⊇ K (`outer_section`; at most K's T±, floats) within the threshold passes ("numerical"), where its float
    covariance is well conditioned (else the screen is skipped): so a failure, a certificate run out included, needs
    K's T± past the threshold, level ≤ α (Theorem 9) up to the screen's rounding and a skipped screen; else each
    side's `certified_distance` (from −e₀, polar to K as it stands, else from its numerical direction) ("certified
    lower bound", their smaller); no certified rejection passes where each certificate decided (`polar_support`) and
    is undetermined where one ran out undecided, as is an exact law whose `exact_hotelling` stays singular."""
    n = fit["df"] + 1
    threshold = lack_of_fit_threshold(level, fit["p"], n)
    if "mix" not in fit:
        exact = exact_hotelling(fit)
        if exact is None:
            return {"D2": float(n * cone_distance(fit["centre"], fit["cov"], None)[0]), "D2_threshold": threshold,
                    "D2_rejects": False, "D2_undetermined": True,
                    "D2_reading": "undetermined: `exact_hotelling`'s covariance enclosure is singular"}
        return {"D2": float(exact), "D2_threshold": threshold, "D2_reading": "Hotelling's T², exact",
                "D2_rejects": exact > certified_threshold(level, fit["p"], n), "D2_undetermined": False}
    target = certified_threshold(level, fit["p"], n)
    samples = [[Fraction(y) for y in seed] for seed in fit["samples"]]
    if "functionals" in fit and recorded_polar(fit):
        recorded = [n * directional(c, samples) for c in _recorded(fit)]
        if min(recorded) > target:
            return {"D2": float(min(recorded)), "D2_threshold": threshold,
                    "D2_reading": "certified lower bound, the count's functionals", "D2_rejects": True,
                    "D2_undetermined": False}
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
        for direction in (-np.eye(len(cov))[0], *([] if w is None else [w])):     # −e₀ first: no support search
            bound, decided = certified_distance(fit, samples, direction, sign, float(target) / n)
            if n * bound > target:
                bounds.append(n * bound)
                break
            undecided |= not decided
        else:
            if undecided:
                reading = "undetermined: a certificate's support search ran out (`polar_support`)"
            elif ws[0] is None:
                reading = "no certified rejection (an ill-conditioned covariance skips the float screen)"
            else:
                reading = "outer wedge's T± past the threshold, its rejection not certified"
            return {"D2": numerical, "D2_threshold": threshold, "D2_reading": reading, "D2_rejects": False,
                    "D2_undetermined": undecided}
    return {"D2": float(min(bounds)), "D2_threshold": threshold, "D2_reading": "certified lower bound",
            "D2_rejects": True, "D2_undetermined": False}


def row_law(reached):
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


def law_drops(gaps, mixed, widths):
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


def law_fit(reached, engine, ratios, seeds, recorded):
    """(why the low side is undetermined, else None; its fits) of a row of derived width exponent ``engine`` (a
    Fraction: a mix's atoms carry it exactly) that the crossovers ``reached`` reach one-sidedly (`row_law`), its RMS
    per seed at ``ratios`` (``seeds``), with the count's ``recorded`` fit (`low_side`): the law to the order
    `law_drops` reads, a mix's with its null family (`mix_atoms`); a mix of several gaps or an unknown crossover, or a
    law the widths and seeds cannot identify, is undetermined."""
    _, power, gaps, _, mixed = row_law(reached)
    drops, order, unidentified = law_drops(gaps, mixed, len(ratios))
    if unidentified:
        return unidentified, []
    if mixed and len(gaps) > 1:
        return ("its path mix has several gaps; the null set its lack-of-fit test rests on is derived for one gap "
                "(`crossover.PATH_MIX`)"), []
    mix = mix_atoms(reached) if mixed else None
    if isinstance(mix, str):
        return mix, []
    fit = low_side(engine, power, list(drops), ratios, seeds, mix, recorded)
    if "unidentifiable" in fit:
        return f"the low-side law is unidentifiable at the measured widths and seeds: {fit['unidentifiable']}", []
    return None, [{**fit, "order": order}]


def criteria(arm, derivation, widths, rms, steps, recorded=None):
    """One row per measured quantity (``rms``: width -> quantity -> its RMS per seed): the derived width exponent e
    (forward: `Derivation.forward`, delta: the one-step `Derivation.delta`, read by `validate.compare`) and the
    measured slope over all widths, the mean of per-seed slopes with its standard error (``slope``; an undetermined
    row reports the slope of the seeds' mean RMS) (the delta measured is the cumulative change after ``--steps``
    steps, compared with the one-step prediction). The crossovers along width that bound a change through ``steps``
    steps (`Crossover.applies`) and move the row's slope (`Derivation.crossover_reach`, resting on
    `crossover.CROSSOVER_PROBE`, which a reached row records in ``stated``) set its check (`row_law`, `slope_check`):
    none, two-sided within SLOPE_TOLERANCE plus its margin of e; lowering it, at most that above e and, below, their
    law fitted (`low_side`, to the order `law_drops` reads, recorded as the fit's ``order``; a mix of one gap with its
    null family, `mix_atoms`, one of several gaps undetermined) with its leading coefficient significantly positive
    (`judge`);
    raising it, the mirror (at least SLOPE_TOLERANCE plus its margin below e; the law's power is negative). A quantity
    without a single derived exponent (missing, an Envelope, Undetermined, its evaluation refused,
    resting on a rule requirement violated along width, `Derivation.unsound_along`), measured across a
    crossover of its exponent (`Derivation.crossed_along`: past a "below" one, the rank reading's, or before an "above"
    one of alternatives), whose crossovers leave it undetermined (`row_law`), whose mix its widths do not identify
    (`law_drops`), or whose law is unidentifiable, is undetermined: it does not pass, and its measured slope is still
    reported (None only where the RMS is zero). Rows of a `UNSOUND_REPORTED` arm undetermined only by violated
    requirements are reported, not gated. Each "above" crossover's own minimum width (`Crossover.min_ratio` at
    SLOPE_TOLERANCE times ``widths[0]``, the traced base width) and each "below" one's maximum (`Crossover.max_ratio`)
    are reported, not gated: they bound nothing about the row. ``recorded``: {(quantity, tensor): the count's
    record of the row's fit (`seeds.record`: a mix's map and chosen functionals)}, a gate's; a fitted row missing from
    it is undetermined. None: no record (a pilot or a diagnostic). ``passed`` is set by `judge`. ``derivation``:
    `reading`'s (its `held_reading`, as `measure` holds the selections), or its refusal: every row is undetermined with
    it."""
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
              for check in compare(derivation.graph, derivation, "width", ratios, data, step=steps,
                                   first_step=ADAM if steps == 1 else None)     # AdamW, as `measure` runs
              } if comparable else {}
    rows = []
    for key in keys:
        check = checks.get(key)
        reason = reasons.get(key)
        if reason is None and check is None:
            reason = "no slope measured"
        if reason is None and not math.isfinite(check.engine):
            reason = f"the derived exponent's slope is {check.engine}"
        if reason is None and not math.isfinite(check.se):
            reason = "fewer than two seeds give its slope no standard error"
        ys = [mean[width][key] for width in widths]
        # a gated slope is `compare`'s mean of per-seed slopes, the estimator its standard error belongs to
        if reason is None:
            measured = check.measured
        else:
            measured = float(np.polyfit(np.log(ratios), np.log(ys), 1)[0]) if all(y > 0 for y in ys) else None
        direction, mixed = laws[key][0], laws[key][4]
        reached = reach.get(key, ())
        seeds = [[rms[width][key][seed] for width in widths] for seed in range(len(rms[widths[0]][key]))]
        if reason is None and direction is not None and recorded is not None and key not in recorded:
            reason = "the count has no record of its low-side fit (`seeds.record`)"
        if reason is None and direction is not None:
            exponent = (derivation.forward if key[0] == "forward" else derivation.delta)[key[1]]
            reason, fits = law_fit(reached, exponent.at({"width": Fraction(1)}), ratios, seeds,
                                   None if recorded is None else recorded[key])
        else:
            fits = []
        rows.append({
            "arm": arm,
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
            "violations": violations.get(key, []),
            "undetermined": reason,
            "reported": arm in UNSOUND_REPORTED and key in violations,
            "slope": None if reason else {"se": check.se, "seeds": len(rms[widths[0]][key])},
        })
    return rows


def test_level(tests):
    """Each test's level in a model run of ``tests`` tests: its slope checks and low-side fits (`n_row_tests`) and its
    conformance tests (`n_tests`)."""
    return ERROR_RATE / (len(ARCHS) * max(tests, 1))


def n_row_tests(rows):
    """The tests of a model run's ``rows``: each slope check and each low-side fit."""
    return sum((row["slope"] is not None) + len(row["low_side"]) for row in rows)


@cache
def lack_of_fit_threshold(level, p, seeds):
    """The lack-of-fit D²'s rejection threshold at ``level`` (`lack_of_fit`): Hotelling's T²(p, seeds − 1) quantile,
    p (seeds − 1) / (seeds − p) times the F(p, seeds − p) quantile."""
    return p * (seeds - 1) / (seeds - p) * float(stats.f.isf(level, p, seeds - p))


def lack_of_fit_fails(found):
    """Whether a `lack_of_fit` result fails the gate: a certified rejection or undetermined."""
    return found["D2_rejects"] or found["D2_undetermined"]


def fit_passes(fit, level):
    """Whether a low-side fit passes at ``level``: a / se reaches the one-sided Student-t quantile and the lack-of-fit
    test rejects nor is undetermined (`lack_of_fit`; each recorded on ``fit``)."""
    fit["level"] = level
    fit["threshold"] = t_isf(level, fit["df"])
    fit.update(lack_of_fit(fit, level))
    fit["t"] = fit["a"] / fit["se"]
    fit["passed"] = fit["t"] >= fit["threshold"] and not lack_of_fit_fails(fit)
    return fit["passed"]


def slope_check(row):
    """``row``'s slope (measured, predicted, ``slope``'s se and seeds) as a `validate.Check`, one-sided where its
    crossovers bound it (lowering: open below)."""
    side = {crossover.LOWERS: UPPER, crossover.RAISES: LOWER}.get(row["direction"])
    bound = None if side is None else Bound(side, "its crossovers along width")
    return Check(row["quantity"], row["tensor"], row["predicted"], row["measured"], **row["slope"], bound=bound)


def judge(rows, check_tests):
    """`judge_at` the run's `test_level` (``rows``: one model's run, with ``check_tests`` conformance tests)."""
    return judge_at(rows, test_level(n_row_tests(rows) + check_tests))


def judge_at(rows, level):
    """Set each row's ``passed`` at ``level``: its slope is within SLOPE_TOLERANCE plus its margin of the derived
    exponent and powered (`Check.failure`, `Check.seeds_needed`: a margin above SLOPE_TOLERANCE hides a deviation the
    allowance admits, and fails, as `validate.gate`'s underpowered list does), and every low-side fit passes
    (`fit_passes`)."""
    for row in rows:
        for fit in row["low_side"]:
            fit_passes(fit, level)
    for row in rows:
        row["slope_holds"], row["slope_seeds_needed"] = False, None
        if row["slope"] is not None:
            check = slope_check(row)
            row["slope_margin"] = check.margin(level)
            row["slope_holds"] = check.failure(SLOPE_TOLERANCE, level) is None
            row["slope_seeds_needed"] = check.seeds_needed(SLOPE_TOLERANCE, level)
        row["slope_powered"] = row["slope"] is not None and row["slope_seeds_needed"] is None
        row["passed"] = row["slope_holds"] and row["slope_powered"] and all(f["passed"] for f in row["low_side"])
    return rows


def on_gpu(device):
    """Whether ``device`` is a GPU: PROTOCOL 1a.1 never uses a CPU number for the gate."""
    return torch.device(device).type == "cuda"


def _publish(path, text):
    """Replace the file ``path`` by ``text`` atomically and durably."""
    partial = path.with_name(path.name + ".tmp")
    _write_durable(partial, text)
    os.replace(partial, path)
    _sync(path.parent)


def load_checkpoint(path, run, parser):
    """The samples {(arm, width, seed): {(quantity, tensor): RMS}} a killed run left in ``path`` (a JSONL: ``run``,
    then one line per sample), starting the file if absent or cut off before its run line is complete. Refused if
    they belong to another run (its code included: the commit and the uncommitted edits), or where git cannot tell
    the code; a corrupt line raises."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and None in (run["commit"], run["edits"]):
        parser.error(f"{path}: git cannot tell this run's code, so its checkpoint may come from other code; delete it")
    *lines, tail = path.read_text().split("\n") if path.exists() else [""]    # tail: a line the kill cut short
    if not lines:
        _publish(path, json.dumps(run) + "\n")
        return {}
    if tail:
        _publish(path, "".join(line + "\n" for line in lines))
    if json.loads(lines[0]) != run:
        parser.error(f"{path} holds the run {json.loads(lines[0])}, not this run's {run}: delete it to start over")
    return {(arm, width, seed): {(quantity, tensor): value for quantity, tensor, value in sample}
            for arm, width, seed, sample in map(json.loads, lines[1:])}


def append_sample(path, key, sample):
    """Append the ``sample`` of ``key`` to the checkpoint ``path``, durably."""
    with path.open("a") as file:
        file.write(json.dumps([*key, [[*item, value] for item, value in sample.items()]]) + "\n")
        file.flush()
        os.fsync(file.fileno())


def decay_unpowered(count):
    """The low-side fits a ``count`` sets no decay power for (`seeds.decay_bound`), each with its reason (None where
    the count gives none): the gate cannot detect their registered decay, so `undetectable` fails their rows."""
    return [{"arm": e["arm"], "quantity": e["quantity"], "tensor": e["tensor"], "law": e["law"],
             "reason": e.get("decay_unpowered_reason")} for e in count["effects"] if e["decay_unpowered"]]


def undetectable(rows, unpowered):
    """Mark undetermined, so failing, each of ``rows`` with a fit in ``unpowered`` (`decay_unpowered`): a row whose
    test cannot detect a vanishing update never passes (PROTOCOL change log 2026-11-11)."""
    for item in unpowered:
        for row in rows:
            if (row["arm"], row["quantity"], row["tensor"]) == (item["arm"], item["quantity"], item["tensor"]):
                reason = f"its low side {item['law']}'s decay is undetectable: {item['reason']}"
                row["undetermined"] = reason if row["undetermined"] is None else f"{row['undetermined']}; {reason}"
                row["passed"] = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--widths", help="comma-separated (default: the model's registered `WIDTHS`)")
    seeding = parser.add_mutually_exclusive_group(required=True)
    seeding.add_argument("--pilot", action="store_true", help="run `rows_pilot_seeds` (module_conformance at "
                         "`pilot_seeds`): the power rule's input")
    seeding.add_argument("--selector", action="store_true", help="run `selector_seeds`: the pilot that sizes "
                         "`PILOT_SIZES` (`seed_options.py --pilot-size`), disjoint from --pilot's")
    seeding.add_argument("--count", type=Path, help="the seed count `seeds.py` derived from this run's pilot")
    seeding.add_argument("--seeds", type=int, help="a diagnostic at seeds 1..N: no gate verdict")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--skip-conformance", action="store_true",
                        help="a CPU check without module_conformance (it outgrows a small box): never the gate")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():     # published atomically (`_publish`): an existing output is complete
        return 0
    widths = list(WIDTHS[args.arch]) if args.widths is None else [int(value) for value in args.widths.split(",")]
    run = (args.arch, widths, args.steps)
    if args.count is not None:
        count = json.loads(args.count.read_text())
        if not isinstance(count["seeds"], int) or count["seeds"] < 2:
            parser.error(f"{args.count} supports no seed count: {count.get('reasons')}")
        if (count["arch"], count["widths"], count["steps"]) != run:
            parser.error(f"{args.count} was derived for (arch, widths, steps) "
                         f"{(count['arch'], count['widths'], count['steps'])}, not this run's {run}")
        if any("recorded" not in effect for effect in count["effects"]):
            parser.error(f"{args.count} records no functionals for some low-side fit: a mix's lack-of-fit test needs "
                         "them (`seeds.record`)")
        records = {(e["arm"], e["quantity"], e["tensor"]): e["recorded"] for e in count["effects"]}
        if any("decay_unpowered" not in effect for effect in count["effects"]):
            parser.error(f"{args.count} does not say whether each low-side fit's decay is powered (`seeds.seed_count`)")
        unpowered = decay_unpowered(count)
        if any(item["reason"] is None for item in unpowered):
            parser.error(f"{args.count} sets no decay power for some low-side fit without its reason "
                         "(`seeds.decay_bound`)")
    piloting = args.pilot or args.selector
    kind = ("pilot" if args.pilot else "selector" if args.selector else "diagnostic" if args.seeds is not None
            else "gate" if (tuple(widths), args.steps) == (WIDTHS[args.arch], STEPS) and on_gpu(args.device)
            else "CPU check")
    if kind == "gate" and args.skip_conformance:
        parser.error("the gate runs module_conformance: --skip-conformance is for a CPU check only")
    if kind == "gate" and (count.get("device") is None or not on_gpu(count["device"])):
        parser.error(f"{args.count} was derived from a pilot on {count.get('device')}: a CPU count supports no gate")
    selector = selector_seeds(len(widths))
    pilot = range(PILOT_FIRST_SEED, max(rows_pilot_seeds(args.arch, widths).stop, pilot_seeds(len(widths)).stop))
    if selector.start < pilot.stop and pilot.start < selector.stop:
        parser.error(f"the selector's seeds {selector.start}..{selector.stop - 1} meet the pilot's "
                     f"{pilot.start}..{pilot.stop - 1}: the pilots' seed ranges are disjoint")
    seeds = (rows_pilot_seeds(args.arch, widths) if args.pilot else selector if args.selector
             else range(1, (args.seeds if args.seeds is not None else count["seeds"]) + 1))
    conformance_seeds = (pilot_seeds(len(widths)) if args.pilot else selector if args.selector
                         else range(1, args.seeds + 1) if args.seeds is not None
                         else range(1, (count.get("conformance_seeds") or 0) + 1))
    lowest = min(selector.start, pilot.start)
    if not piloting and max(seeds.stop, conformance_seeds.stop) > lowest:
        parser.error(f"seeds 1..{max(seeds.stop, conformance_seeds.stop) - 1} reach the pilots', from {lowest}: the "
                     "gate's seeds stay below them")
    if not args.skip_conformance and len(conformance_seeds) < 2:
        parser.error("module_conformance needs a standard error, so at least two seeds: " + (
            f"--seeds {args.seeds}" if args.seeds is not None
            else f"{args.count} has no conformance_seeds (its pilot skipped module_conformance)"))
    checkpoint = output.with_name(output.name + ".partial.jsonl")
    identity = {"arch": args.arch, "widths": widths, "steps": args.steps, "seeds": list(seeds), "kind": kind,
                "device": args.device, "skip_conformance": args.skip_conformance, "commit": git_commit(),
                "edits": git_edits()}
    done = load_checkpoint(checkpoint, identity, parser)
    rows, issues, gated = [], {}, {}
    for arm in ARMS:
        args.log2_lr = -8 if arm == "engine" else -10
        traced, derivation = reading(_config(args, args.arch, arm, widths[0], 1, widths))
        # reported: an arm's issues do not block its exponents (a refused evaluation's: its reasons)
        issues[arm] = (refusal_reasons(derivation) if isinstance(derivation, REFUSALS) else
                       [str(issue) for issue in derivation.issues])
        positions = gated_positions(_config(args, args.arch, arm, widths[0], 1, widths), traced)
        gated[arm] = list(positions)
        rms = {}
        for width in widths:
            samples = []
            for seed in seeds:
                if (arm, width, seed) in done:
                    samples.append(done[arm, width, seed])
                    continue
                samples.append(run_sample(args, _config(args, args.arch, arm, width, seed, widths), traced, positions))
                append_sample(checkpoint, (arm, width, seed), samples[-1])
            rms[width] = {key: [sample[key] for sample in samples] for key in samples[0]}
        rows += criteria(arm, derivation, widths, rms, args.steps, None if args.count is None else
                         {(quantity, tensor): found for (by, quantity, tensor), found in records.items() if by == arm})
    # module_conformance reruns on resume: one call, its checks are not trivially serialisable
    record = failures = underpowered = None        # None: not run, or (failures) not judged by a pilot
    checks = []
    if not args.skip_conformance:
        checks, error = conformance_checks(args, widths, conformance_seeds)
    judge(rows, n_tests(checks))
    undetectable(rows, [] if args.count is None else unpowered)
    level = test_level(n_row_tests(rows) + n_tests(checks))
    if not args.skip_conformance:
        if piloting:
            record = conformance_record(checks, error, level)
        else:
            failing, underpowered = gate(checks, TOLERANCE, level)
            failures = ([] if error is None else [error]) + ([] if checks or error else ["ran no checks"]) + failing
    tag = "" if kind == "gate" else f"[{kind}] "     # a line read out of context still says it is not the gate
    for failure in failures or []:
        print(f"{tag}conformance FAIL {failure}")
    for note in underpowered or []:
        print(f"{tag}conformance UNDERPOWERED {note}")
    for row in rows:
        if row["passed"]:
            verdict = "PASS"
        elif row["reported"]:
            verdict = f"REPORTED ({row['undetermined']})"
        elif row["undetermined"]:
            verdict = f"UNDETERMINED ({row['undetermined']})"
        elif row["slope_seeds_needed"] is not None:
            verdict = (f"FAIL (slope underpowered: margin {row['slope_margin']:.3f} > {SLOPE_TOLERANCE}, "
                       f"needs ~{row['slope_seeds_needed']} seeds)")
        else:
            verdict = "FAIL"
        allowed = SLOPE_TOLERANCE + row.get("slope_margin", 0)
        bound = {crossover.LOWERS: f" (one-sided: ≤ {(row['predicted'] or 0) + allowed:+.3f})",
                 crossover.RAISES: f" (one-sided: ≥ {(row['predicted'] or 0) - allowed:+.3f})"}
        predicted_slope = ("n/a" if row["predicted"] is None
                           else f"{row['predicted']:+.3f}" + bound.get(row["direction"], ""))
        measured_slope = "n/a" if row["measured"] is None else f"{row['measured']:+.3f}"
        print(f"{tag}{row['arm']:6s} {row['quantity']:7s} {row['tensor']:24s} derived {predicted_slope} "
              f"measured {measured_slope} {verdict}")
        for fit in row["low_side"]:
            print(f"{tag}       low side {fit['law']}: a = {fit['a']:.4g} ± {fit['se']:.2g}, t = {fit['t']:.2f} "
                  f"vs ≥ {fit['threshold']:.2f} (df {fit['df']}); lack-of-fit D² = {fit['D2']:.3g} "
                  f"({fit['D2_reading']}) vs ≤ {fit['D2_threshold']:.3g} "
                  f"({'two-cone T±' if 'mix' in fit else 'Hotelling T²'}, p {fit['p']}, df {fit['df']}); level "
                  f"{fit['level']:.2g} (resting on {GAUSSIAN_GATE_SEEDS.name}, `assumptions.GAUSSIAN_GATE_SEEDS`), term "
                  f"cosine {fit['cosine']:.3f}: {'PASS' if fit['passed'] else 'FAIL'}")
    for item in [] if args.count is None else unpowered:
        print(f"{tag}{item['arm']:6s} {item['quantity']:7s} {item['tensor']:24s} low side {item['law']}: DECAY "
              f"UNDETECTABLE ({item['reason']}): UNDETERMINED")
    missing = sorted({(arm, quantity, tensor) for arm in ARMS for quantity in QUANTITIES for tensor in gated[arm]}
                     - {(row["arm"], row["quantity"], row["tensor"]) for row in rows})
    for arm, quantity, tensor in missing:
        print(f"{tag}{arm:6s} {quantity:7s} {tensor:24s} MISSING")
    rows_passed = (all(gated.values()) and not missing and all(row["passed"] or row["reported"] for row in rows)
                   and not (args.count and unpowered))
    # without module_conformance a run has no check result, only its rows'
    checks_passed = None if piloting or args.skip_conformance else rows_passed and not failures and not underpowered
    if args.skip_conformance:
        print(f"{kind}: NO RESULT, module conformance NOT run (--skip-conformance); the slope and low-side rows "
              f"{'all pass' if rows_passed else 'do not all pass'} at seeds 1..{len(seeds)}, widths {widths}, "
              f"{args.steps} steps (not the registered gate: no verdict)")
    elif not piloting:
        print(f"{kind}: {'PASS' if checks_passed else 'FAIL'} at seeds 1..{len(seeds)}, widths {widths}, "
              f"{args.steps} steps" + ("" if kind == "gate" else " (not the registered gate: no verdict)"))
    output.parent.mkdir(parents=True, exist_ok=True)
    _publish(
        output,
        json.dumps(
            {
                "arch": args.arch,
                "widths": widths,
                "steps": args.steps,
                "seeds": list(seeds),
                "kind": kind,
                "device": args.device,
                "gated": gated,
                "missing": missing,
                "criteria": rows,
                "decay_unpowered": None if args.count is None else unpowered,
                "issues": issues,
                "conformance": record,
                "conformance_seeds": None if args.skip_conformance else len(conformance_seeds),
                "conformance_failures": failures,
                "conformance_underpowered": underpowered,
                "skip_conformance": args.skip_conformance,
                "checks_passed": checks_passed,
                "passed": checks_passed if kind == "gate" else None,
            },
            indent=2,
        )
        + "\n"
    )
    checkpoint.unlink()
    return 0 if piloting else int(not checks_passed)    # a run without module_conformance exits 1


if __name__ == "__main__":
    raise SystemExit(main())
