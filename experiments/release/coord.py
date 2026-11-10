"""Gate 1a.1: measured width slopes of every arm against the exponents derived for that arm, on random token batches."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from functools import cache
import json
import math
import os
from pathlib import Path
import numpy as np
from scipy import optimize, stats
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import Mono, crossover
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.frontend import _symbolic_trace
from tensor_engine.errors import ScaleTooComplex
from tensor_engine.solve import Unsettled
from tensor_engine.validate import (STACK_RATIOS, Check, HeldSelection, UnsupportedMeasurementError, _change,
                                    _ModuleRecorder, _node_positions, _recorded_values, _rms,
                                    _structural_position, compare, gate, held_reading, n_tests, t_isf)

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
PILOT_FIRST_SEED = 10 ** 6    # PROTOCOL 1a.1: the pilot's first seed (`pilot_seeds`); `main` keeps the gate's 1..n below
# PROTOCOL 1a.1, per model at its registered widths: the rows' pilot size (`rows_pilot_seeds`) where `pilot_seeds`
# left a row's count bound straddling its null set: the largest `seeds.pilot_needed` over those rows in the model's CPU
# pilot, rounded up to two significant figures (change log 2026-11-09, DeepSeek's pilot: 2730); a row still
# straddling at that size leaves no count (`seeds.bounded`)
PILOT_SIZES = {"deepseek": 2800}
POWER = 0.95    # PROTOCOL 1a.1: the power each low-side test and slope margin must reach at the count its pilot derives
# PROTOCOL 1a.1: the slowest vanishing the low side must detect at that count, RMS ~ its law times n^-DECAY
DECAY = 0.3
BETAS = np.linspace(1 / 64, 1, 64)    # `mix_null`'s grid of beta over its bound, the bound included
ARMS = ("sp", "mup", "engine")
ARCHS = tuple(WIDTHS)
# PROTOCOL 1a.1: arms outside the theory's domain, whose rows resting on violated requirements are reported, not gated
UNSOUND_REPORTED = ("sp",)
QUANTITIES = ("forward", "delta")


def pilot_seeds(widths):
    """PROTOCOL 1a.1: module_conformance's pilot seeds at ``widths`` widths (and by default the rows',
    `rows_pilot_seeds`), p_max + 3 of them, p_max = widths − 2 the most lack-of-fit df a gated law has (two terms), so
    every row's Hotelling test has at least 3 denominator df (its F's mean finite)."""
    return range(PILOT_FIRST_SEED, PILOT_FIRST_SEED + widths - 2 + 3)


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
    """Q: an orthonormal basis of the complement of the law's term columns r^x relative to ``mean`` (`low_side`'s), so
    Qᵀ(y / mean) is a seed's lack-of-fit residual."""
    r = np.asarray(ratios, dtype=float)
    terms = np.stack([r ** x for x in exponents], axis=1) / np.asarray(mean, dtype=float)[:, None]
    return np.linalg.qr(terms, mode="complete")[0][:, len(exponents):]


def null_distance(centre, cov, basis, null, seeds):
    """D² = min over m in K = {Qᵀρ : lo ≤ ρ ≤ hi} of ``seeds`` (centre − m)ᵀ cov⁻¹ (centre − m), Q = ``basis`` (W × p),
    ``null`` {"lo", "hi"} per width, over the leading axes of ``centre`` (..., p) and ``cov`` (..., p, p): K is an
    interval at p = 1 (closed form), else a bounded least squares in ρ (BVLS on C⁻¹Qᵀ, C cov's Cholesky factor)."""
    q = np.asarray(basis, dtype=float)
    lo, hi = np.asarray(null["lo"], dtype=float), np.asarray(null["hi"], dtype=float)
    centre, cov = np.asarray(centre, dtype=float), np.asarray(cov, dtype=float)
    if q.shape[1] == 1:
        ends = np.sort(np.stack([q[:, 0] * lo, q[:, 0] * hi]), axis=0).sum(axis=1)
        gap = np.maximum(ends[0] - centre[..., 0], 0) + np.maximum(centre[..., 0] - ends[1], 0)
        return seeds * gap ** 2 / cov[..., 0, 0]
    free = lo < hi
    chol = np.linalg.cholesky(cov)
    a = np.linalg.solve(chol, np.broadcast_to(q.T, cov.shape[:-1] + q.shape[:1]))      # C⁻¹Qᵀ
    b = np.linalg.solve(chol, (centre - q[~free].T @ lo[~free])[..., None])[..., 0]
    if not free.any():
        return seeds * (b ** 2).sum(axis=-1)
    flat = zip(a.reshape(-1, *a.shape[-2:]), b.reshape(-1, b.shape[-1]))
    cost = [optimize.lsq_linear(ai[:, free], bi, bounds=(lo[free], hi[free]), method="bvls").cost for ai, bi in flat]
    return seeds * 2 * np.reshape(cost, b.shape[:-1])


def beyond_null(centre, cov, basis, null, seeds, threshold):
    """Whether D² (`null_distance`, over the same leading axes) exceeds ``threshold``. Bounds decide it where they clear
    ``threshold`` by a relative 10⁻⁶ plus their rounding (absolute, ∝ seeds |C⁻¹centre|²: the residual and the gap carry
    rounding of the centre's size, whatever the threshold): D² is at most its value at the point m₀ = Qᵀclip(Q centre)
    of K and at least seeds (uᵀcentre − h(u))² / uᵀ cov u, the gap to K's supporting hyperplane of normal u = cov⁻¹(centre
    − m₀) (h K's support function, a valid bound at any u; u is scaled to unit max, which the bound does not see);
    `null_distance` decides the rest."""
    q = np.asarray(basis, dtype=float)
    lo, hi = np.asarray(null["lo"], dtype=float), np.asarray(null["hi"], dtype=float)
    centre, cov = np.asarray(centre, dtype=float), np.asarray(cov, dtype=float)
    residual = centre - np.clip(centre @ q.T, lo, hi) @ q
    chol = np.linalg.cholesky(cov)
    white = np.linalg.solve(chol, residual[..., None])
    u = np.linalg.solve(np.swapaxes(chol, -1, -2), white)[..., 0]
    u = u / np.maximum(np.abs(u).max(axis=-1, keepdims=True), np.finfo(float).tiny)
    gap = np.maximum((u * centre).sum(axis=-1) - np.maximum(u @ q.T * lo, u @ q.T * hi).sum(axis=-1), 0)
    with np.errstate(invalid="ignore"):    # u = 0 (centre in K): 0 / 0, no lower bound
        low = seeds * gap ** 2 / np.einsum("...i,...ij,...j->...", u, cov, u)
    scale = seeds * (np.linalg.solve(chol, centre[..., None])[..., 0] ** 2).sum(axis=-1)
    tol = 1e-6 * threshold + 64 * np.finfo(float).eps * scale
    beyond = np.asarray(low > threshold + tol)
    open_ = ~beyond & (seeds * (white[..., 0] ** 2).sum(axis=-1) >= threshold - tol)
    beyond[open_] = null_distance(centre[open_], cov[open_], q, null, seeds) > threshold
    return beyond


def in_null(centre, basis, null):
    """Whether ``centre`` (p) lies in K = {Qᵀρ : lo ≤ ρ ≤ hi} (`null_distance`), decided in the identity metric, where
    the bounded least squares is well conditioned (Q orthonormal): squared distance ≤ √eps |centre|² + (W eps)², the
    floor reading a centre within rounding of 0 (which K always holds) as 0."""
    centre = np.asarray(centre, dtype=float)
    width = len(basis)
    distance = null_distance(centre, np.eye(len(centre)), basis, null, 1)
    eps = np.finfo(float).eps
    return bool(distance <= math.sqrt(eps) * centre @ centre + (width * eps) ** 2)


def low_side(e, power, drops, ratios, seeds, null=None, scale=None):
    """The law a row's crossovers declare (`row_law`, `law_drops`), RMS^power = a r^(power e) + sum_i b_i
    r^(power (e - drops_i)) with r the width over the base width, fitted per seed (``seeds``: per seed, the RMS at each
    ratio) by least squares relative to a per-width normaliser v (seed noise is multiplicative): ``scale``'s "mean", the
    seed mean of RMS^power of a disjoint pilot of the row (`pilot_seeds`; with its per-width "sd" and "seeds"), or None:
    these seeds' own mean ȳ (a pilot or a diagnostic). Records a's mean, its standard error over the seeds and their
    degrees of freedom; the largest cosine between the leading term and another over the ratios (near 1: barely
    separable, which the standard error carries); and the per-seed lack-of-fit residuals z_s = Qᵀ(y_s / v)
    (`lack_of_fit_basis` at v, p columns): their mean ``centre``, sample covariance ``cov`` (ddof 1), tested by
    `lack_of_fit` against the null set K = {Qᵀρ : ρ in ``null``} (`mix_null`; None: {0}, an exact law).
    Exactness. With v fixed by the pilot, a_s and z_s are fixed linear maps of y_s, so a's t and Hotelling's T² are exact
    for Gaussian seeds at any cross-width covariance. With m the true mean of RMS^power, m = Tc + ρ ⊙ m (T the law's
    columns, |ρ_w| ≤ b_w on the mix family, ρ = 0 on an exact law) and Qᵀ(T / v) = 0, so E z = Qᵀ(ρ ⊙ m / v): 0 exactly
    on an exact law whatever v, and in K' = {Qᵀρ' : |ρ'_w| ≤ b_w (1 + e_w)} wherever m_w / v_w ≤ 1 + e_w, which
    `tested_null` bounds from the pilot with probability ≥ 1 − γ; then D² ≤ n (z̄ − E z)ᵀ S⁻¹ (z̄ − E z) ~ T²(p, n − 1),
    so the test's level is ≤ α_T + γ (`tested_null` splits α). With ȳ (``scale`` None) the normaliser moves with the
    seeds and S omits that variance: no level is claimed (a mixed row's rejection reached 0.5 at nominal 0.05 on a
    strongly correlated covariance), and the record is the power rule's input, not a verdict. ``sigma``: the seeds'
    covariance of y_s / v (ddof 1); ``mean`` and ``sd``: these seeds' per-width mean and sd of RMS^power, the
    normaliser a later gate takes from them as a pilot. Unidentifiable (a reason, not a fit) without more widths than
    terms (no fit to test), with fewer than two seeds or no more seeds than p (S singular), or seeds that do not vary
    (S singular relative to its trace). ``sigma_df``: the degrees of freedom of ``sigma`` and of a's spread (the seeds'
    − 1; `seed_options.plug_in` takes both from a larger record). A term the law omits (`law_drops`) biases a with its
    own sign, which is not derived, and enters the lack of fit as far as the law cannot carry it."""
    exponents = [power * e, *(power * (e - drop) for drop in drops)]
    names = ["b"] if len(drops) == 1 else [f"b{i}" for i in range(1, len(drops) + 1)]
    law = f"RMS^{power:g} = a n^{exponents[0] + 0.0:g}" + "".join(f" + {b} n^{x + 0.0:g}"     # + 0.0: no -0
                                                                 for b, x in zip(names, exponents[1:]))
    if len(set(ratios)) <= len(exponents):
        return {"law": law, "unidentifiable": f"{law}: {len(exponents)} coefficients leave no fit to test at "
                                              f"{len(set(ratios))} widths"}
    if len(seeds) < 2:
        return {"law": law, "unidentifiable": f"{law}: a single seed gives no standard error"}
    r = np.asarray(ratios, dtype=float)
    ys = np.asarray(seeds, dtype=float) ** power                # seeds x widths
    if not (np.isfinite(ys).all() and (ys > 0).all()):
        return {"law": law, "unidentifiable": f"{law}: an RMS is zero or not finite"}
    mean = ys.mean(axis=0)
    normaliser = mean if scale is None else np.asarray(scale["mean"], dtype=float)
    terms = np.stack([r ** x for x in exponents], axis=1) / normaliser[:, None]
    relative = ys / normaliser
    a = np.linalg.lstsq(terms, relative.T, rcond=None)[0][0]
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    if not (se > 0 and math.isfinite(se)):
        return {"law": law, "unidentifiable": f"{law}: the seeds do not vary, so a has no standard error"}
    q = lack_of_fit_basis(exponents, r, normaliser)
    p = q.shape[1]
    if len(a) <= p:
        return {"law": law, "unidentifiable": f"{law}: {len(a)} seeds leave the covariance of {p} lack-of-fit "
                                              "residuals singular"}
    z = relative @ q
    cov = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
    if np.linalg.eigvalsh(cov)[0] <= p * np.finfo(float).eps * np.trace(cov):
        return {"law": law, "unidentifiable": f"{law}: the seeds' lack-of-fit residuals do not vary"}
    null = null or {"lo": [0.0] * len(r), "hi": [0.0] * len(r)}
    fitted = terms @ np.linalg.lstsq(terms, mean / normaliser, rcond=None)[0]     # the law at the seed means
    unit = terms / np.linalg.norm(terms, axis=0)
    return {"law": law, "power": power, "exponents": exponents, "ratios": list(ratios),
            "curve": (fitted * normaliser).tolist(), "a": float(a.mean()), "se": se, "df": len(a) - 1, "p": p,
            "null": null, "scale": scale, "normaliser": normaliser.tolist(), "mean": mean.tolist(),
            "sd": ys.std(axis=0, ddof=1).tolist(), "sigma": np.cov(relative, rowvar=False, ddof=1).tolist(),
            "sigma_df": len(a) - 1, "centre": z.mean(axis=0).tolist(), "cov": cov.tolist(),
            "cosine": float(max(unit[:, 0] @ unit[:, i] for i in range(1, len(exponents))))}


def tested_null(fit, level):
    """(the box ρ ranges over in the null set `lack_of_fit` tests ``fit`` against at ``level``, Hotelling's level
    there). An exact law (box {0}), or ``fit`` normalised by its own seeds: ``fit["null"]`` at ``level``. A mixed row
    normalised by a pilot (``fit["scale"]``: mean m_p, sd s, n seeds): ρ' = ρ m / m_p with m / m_p > 0, and γ = level / 2
    bounds it above, m_w / m_p,w ≤ 1 + e_w, e_w = t_{n−1}(1 − γ / W) s_w / (√n m_p,w), at every width with probability
    ≥ 1 − γ (one-sided Student t per width, Bonferroni over the W widths); the box scaled by [0, 1 + e] is tested at
    level / 2, so the level is ≤ level (`low_side`)."""
    lo, hi = np.asarray(fit["null"]["lo"], dtype=float), np.asarray(fit["null"]["hi"], dtype=float)
    if fit["scale"] is None or not (lo.any() or hi.any()):
        return fit["null"], level
    n = fit["scale"]["seeds"]
    grow = 1 + (t_isf(level / (2 * len(lo)), n - 1) * np.asarray(fit["scale"]["sd"], dtype=float)
                / (math.sqrt(n) * np.asarray(fit["scale"]["mean"], dtype=float)))
    return {"lo": np.minimum(lo * grow, 0).tolist(), "hi": np.maximum(hi * grow, 0).tolist()}, level / 2


def lack_of_fit(fit, level):
    """(D², its rejection threshold) of ``fit``'s lack-of-fit test at ``level``: D² = min over m in K of
    n (z̄ − m)ᵀ S⁻¹ (z̄ − m) (`null_distance`) to `tested_null`'s set K, against `lack_of_fit_threshold` at its level."""
    box, at = tested_null(fit, level)
    seeds = fit["df"] + 1
    q = lack_of_fit_basis(fit["exponents"], fit["ratios"], fit["normaliser"])
    return (float(null_distance(fit["centre"], fit["cov"], q, box, seeds)),
            lack_of_fit_threshold(at, fit["p"], seeds))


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


def mix_null(reached, drops, ratios):
    """{"lo": -b, "hi": b}: per width at ``ratios``, the bound b on a mixed row's relative residual ρ off its law
    (``drops``, `law_drops`) under `crossover.PATH_MIX`'s family, the null set of `low_side`'s lack-of-fit test. The
    family's RMS² is m = sum_k α_k g_k, α ≥ 0, over factors g = (1 + beta u)^(s kappa / p) of the ``reached``
    crossovers (u = r^(-p (leading - dropped)), kappa the reach's coefficient), s = 1..2 max(1, M) (M: the distinct
    tensors of its cycle reaches), beta on BETAS times its bound, the crossover's ratio^(p (leading - dropped)) (where
    the unit-constant crossover puts the dropped term equal to the leading one). With r_k g_k's own relative
    least-squares residual off the law (coefficients c_k), the law at c = sum_k α_k c_k leaves
    ρ_w = sum_k (α_k g_k,w / m_w) r_k,w, weights nonnegative and summing to 1 at each width, so |ρ_w| ≤ max_k |r_k,w|
    = b_w. Products of several claims' factors are within b on the grid (stated, `crossover.PATH_MIX`), not within the
    signed range [min_k r_k,w, max_k r_k,w], so the bound is symmetric. None where a reaching crossover is unknown (no
    beta bound)."""
    if any(r.crossover.crossover is None for r in reached):
        return None
    passes = max(1, len({r.crossover.tensor for r in reached if r.cycle}))
    r = np.asarray(ratios, dtype=float)
    law = np.stack([r ** (-2.0 * d) for d in (0, *drops)], axis=1)
    factors = {(Fraction(c.power) * (c.leading - c.dropped), s * reach.coefficient / c.power,
                c.crossover ** float(Fraction(c.power) * (c.leading - c.dropped)))
               for reach in reached for c in (reach.crossover,) for s in range(1, 2 * passes + 1)}
    bound = np.zeros(len(r))
    for rate, exponent, beta in factors:
        for g in ((1 + r[:, None] ** -float(rate) * beta * BETAS) ** float(exponent)).T:
            shape = law / g[:, None]
            bound = np.maximum(bound, np.abs(1 - shape @ np.linalg.lstsq(shape, np.ones(len(r)), rcond=None)[0]))
    return {"lo": (-bound).tolist(), "hi": bound.tolist()}


def law_fit(reached, engine, ratios, seeds, scale):
    """(why the low side is undetermined, else None; its fits) of a row of derived exponent ``engine`` that the
    crossovers ``reached`` reach one-sidedly (`row_law`), its RMS per seed at ``ratios`` (``seeds``), normalised by
    ``scale`` (`low_side`): the law to the order `law_drops` reads, a mix's with its `mix_null`; a mix of several gaps
    or an unknown crossover, or a law the widths and seeds cannot identify, is undetermined."""
    _, power, gaps, _, mixed = row_law(reached)
    drops, order, unidentified = law_drops(gaps, mixed, len(ratios))
    if unidentified:
        return unidentified, []
    if mixed and len(gaps) > 1:
        return ("its path mix has several gaps; the null set its lack-of-fit test rests on is derived for one gap "
                "(`crossover.PATH_MIX`)"), []
    null = mix_null(reached, drops, ratios) if mixed else None
    if mixed and null is None:
        return ("a reaching crossover's ratio is unknown, so its path mix's residual has no bound "
                "(`crossover.PATH_MIX`)"), []
    fit = low_side(engine, float(power), [float(g) for g in drops], ratios, seeds, null, scale)
    if "unidentifiable" in fit:
        return f"the low-side law is unidentifiable at the measured widths and seeds: {fit['unidentifiable']}", []
    return None, [{**fit, "order": order}]


def criteria(arm, derivation, widths, rms, steps, scales=None):
    """One row per measured quantity (``rms``: width -> quantity -> its RMS per seed): the derived width exponent e
    (forward: `Derivation.forward`, delta: the one-step `Derivation.delta`, read by `validate.compare`) and the
    measured slope over all widths, the mean of per-seed slopes with its standard error (``slope``; an undetermined
    row reports the slope of the seeds' mean RMS) (the delta measured is the cumulative change after ``--steps``
    steps, compared with the one-step prediction). The crossovers along width that bound a change through ``steps``
    steps (`Crossover.applies`) and move the row's slope (`Derivation.crossover_reach`, resting on
    `crossover.CROSSOVER_PROBE`, which a reached row records in ``stated``) set its check (`row_law`, `slope_check`):
    none, two-sided within SLOPE_TOLERANCE plus its margin of e; lowering it, at most that above e and, below, their
    law fitted (`low_side`, to the order `law_drops` reads, recorded as the fit's ``order``; a mix of one gap with its
    `mix_null`, one of several gaps undetermined) with its leading coefficient significantly positive (`judge`);
    raising it, the mirror (at least SLOPE_TOLERANCE plus its margin below e; the law's power is negative). A quantity
    without a single derived exponent (missing, an Envelope, Undetermined, its evaluation refused,
    resting on a rule requirement violated along width, `Derivation.unsound_along`), measured across a
    crossover of its exponent (`Derivation.crossed_along`: past a "below" one, the rank reading's, or before an "above"
    one of alternatives), whose crossovers leave it undetermined (`row_law`), whose mix its widths do not identify
    (`law_drops`), or whose law is unidentifiable, is undetermined: it does not pass, and its measured slope is still
    reported (None only where the RMS is zero). Rows of a `UNSOUND_REPORTED` arm undetermined only by violated
    requirements are reported, not gated. Each "above" crossover's own minimum width (`Crossover.min_ratio` at
    SLOPE_TOLERANCE times ``widths[0]``, the traced base width) and each "below" one's maximum (`Crossover.max_ratio`)
    are reported, not gated: they bound nothing about the row. ``scales``: {(quantity, tensor): the pilot's normaliser
    of the row's fit (`low_side`)}, a gate's; a fitted row missing from it is undetermined. None: each fit normalised by
    its own seeds (a pilot or a diagnostic). ``passed`` is set by `judge`. ``derivation``: `reading`'s (its
    `held_reading`, as `measure` holds the selections), or its refusal: every row is undetermined with it."""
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
                                   first_one_use_step=False)        # every step has batch x positions > 1 uses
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
        if reason is None and direction is not None and scales is not None and key not in scales:
            reason = "the count's pilot has no normaliser for its low-side fit (`low_side`)"
        reason, fits = (law_fit(reached, check.engine, ratios, seeds, None if scales is None else scales[key])
                        if reason is None and direction is not None else (reason, []))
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
    """The lack-of-fit D²'s rejection threshold at ``level`` (`low_side`): Hotelling's T²(p, seeds − 1) quantile,
    p (seeds − 1) / (seeds − p) times the F(p, seeds − p) quantile."""
    return p * (seeds - 1) / (seeds - p) * float(stats.f.isf(level, p, seeds - p))


def fit_passes(fit, level):
    """Whether a low-side fit passes at ``level``: a / se reaches the one-sided Student-t quantile and the lack-of-fit
    D² stays within its threshold (`lack_of_fit`; each recorded on ``fit``)."""
    fit["level"] = level
    fit["threshold"] = t_isf(level, fit["df"])
    fit["D2"], fit["D2_threshold"] = lack_of_fit(fit, level)
    fit["t"] = fit["a"] / fit["se"]
    fit["passed"] = fit["t"] >= fit["threshold"] and fit["D2"] <= fit["D2_threshold"]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--widths", help="comma-separated (default: the model's registered `WIDTHS`)")
    seeding = parser.add_mutually_exclusive_group(required=True)
    seeding.add_argument("--pilot", action="store_true", help="run `rows_pilot_seeds` (module_conformance at "
                         "`pilot_seeds`): the power rule's input")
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
        if any("scale" not in effect for effect in count["effects"]):
            parser.error(f"{args.count} records no pilot normaliser for some low-side fit: the gate's lack-of-fit "
                         "test needs it (`low_side`)")
        scales = {(e["arm"], e["quantity"], e["tensor"]): e["scale"] for e in count["effects"]}
    kind = ("pilot" if args.pilot else "diagnostic" if args.seeds is not None
            else "gate" if (tuple(widths), args.steps) == (WIDTHS[args.arch], STEPS) and on_gpu(args.device)
            else "CPU check")
    if kind == "gate" and args.skip_conformance:
        parser.error("the gate runs module_conformance: --skip-conformance is for a CPU check only")
    if kind == "gate" and (count.get("device") is None or not on_gpu(count["device"])):
        parser.error(f"{args.count} was derived from a pilot on {count.get('device')}: a CPU count supports no gate")
    seeds = (rows_pilot_seeds(args.arch, widths) if args.pilot
             else range(1, (args.seeds if args.seeds is not None else count["seeds"]) + 1))
    conformance_seeds = (pilot_seeds(len(widths)) if args.pilot else range(1, args.seeds + 1) if args.seeds is not None
                         else range(1, (count.get("conformance_seeds") or 0) + 1))
    if not args.pilot and max(seeds.stop, conformance_seeds.stop) > PILOT_FIRST_SEED:
        parser.error(f"seeds 1..{max(seeds.stop, conformance_seeds.stop) - 1} reach the pilot's, from "
                     f"{PILOT_FIRST_SEED}: the gate's seeds stay below them")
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
                         {(quantity, tensor): scale for (by, quantity, tensor), scale in scales.items() if by == arm})
    # module_conformance reruns on resume: one call, its checks are not trivially serialisable
    record = failures = underpowered = None        # None: not run, or (failures) not judged by a pilot
    checks = []
    if not args.skip_conformance:
        checks, error = conformance_checks(args, widths, conformance_seeds)
    judge(rows, n_tests(checks))
    level = test_level(n_row_tests(rows) + n_tests(checks))
    if not args.skip_conformance:
        if args.pilot:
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
                  f"vs ≤ {fit['D2_threshold']:.3g} (Hotelling T², p {fit['p']}, df {fit['df']}, normalised by "
                  f"{'the pilot' if fit['scale'] else 'these seeds: no level'}); level "
                  f"{fit['level']:.2g}, term cosine {fit['cosine']:.3f}: {'PASS' if fit['passed'] else 'FAIL'}")
    missing = sorted({(arm, quantity, tensor) for arm in ARMS for quantity in QUANTITIES for tensor in gated[arm]}
                     - {(row["arm"], row["quantity"], row["tensor"]) for row in rows})
    for arm, quantity, tensor in missing:
        print(f"{tag}{arm:6s} {quantity:7s} {tensor:24s} MISSING")
    rows_passed = all(gated.values()) and not missing and all(row["passed"] or row["reported"] for row in rows)
    # without module_conformance a run has no check result, only its rows'
    checks_passed = None if args.pilot or args.skip_conformance else rows_passed and not failures and not underpowered
    if args.skip_conformance:
        print(f"{kind}: NO RESULT, module conformance NOT run (--skip-conformance); the slope and low-side rows "
              f"{'all pass' if rows_passed else 'do not all pass'} at seeds 1..{len(seeds)}, widths {widths}, "
              f"{args.steps} steps (not the registered gate: no verdict)")
    elif not args.pilot:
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
    return 0 if args.pilot else int(not checks_passed)    # a run without module_conformance exits 1


if __name__ == "__main__":
    raise SystemExit(main())
