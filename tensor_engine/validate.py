"""Conformance: measure the scales the engine derives, in torch, and compare exponents.

The engine's exponents are claims about a real computation. This runs a graph through `GraphModel`
at several sizes along one scaling axis and fits, for every tensor and parameter, the log-log slope
of
  * forward:  RMS of each tensor at init (`Derivation.forward`);
  * grad:     RMS of the loss gradient w.r.t. each tensor (`Derivation.grad`);
  * param:    RMS of the gradient w.r.t. each *stored* parameter (multiplier + `ParamResult.grad`);
  * delta:    RMS change of each tensor after one optimizer step with the engine's rules
              (`Derivation.delta`);
and reports where the measured slope and the engine's exponent disagree. It is a validation of the
theory (an experiment), never an input to a derivation.

Conventions matching the engine's: the step is the mean loss's (over the batch and the loss's positions,
`torch_model.loss_fn`; on a user's module, `_ModuleRecorder.loss`), the mean over a parameter's uses the rules assume
(`rules.param_activation`) wherever a parameter is used once per loss position; tensor gradients are reported on the
loss summed over the batch and positions (`Derivation.grad`, O(1) per output entry); base_eps is relative to the
position-summed loss's gradient at the run's base seq (`BASE_EPS`, held as positions grow), so the step runs
base_eps / seq; block tensors are averaged over layers.
Finite sizes bias slopes towards zero; compare with a tolerance.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .assumptions import GradientScale
from .damping import Damping, damping
from .exponents import ONE, Mono, mono_max
from .init_law import InitLaw
from .onset import first_block_null, first_block_null_tensors, forward_sweep, onset
from .primitives import of
from .primitives.keymask import objective
from .roles import blocks as stream_blocks
from .rules import COUNT, count
# _evaluate: the shipped scales under another gradient scale
from .solve import Derivation, _derived_propagation, _evaluate, attained_grads, derive_for, first_block_change
from .torch_model import GraphModel, Shape, param_groups
from .torch_ops import selection_chooser
from .torch_optim import EngineOptimizer
from .frontend import _MULTIPLIERS, _symbolic_trace, set_multiplier_values
from .fused_reference import REFERENCES


class UnsupportedMeasurementError(RuntimeError):
    """A module executor cannot observe a quantity required by the traced graph."""


@dataclass(frozen=True)
class Unobservable:
    """A quantity of a fused op's internals (``Traced.unobservable``) that ``allow_unobservable`` reports, not
    raises."""
    axis: str
    quantity: str
    name: str
    op: str              # the engine op producing the tensor
    reason: str


class HeldSelection:
    """While active, the i-th top-k selection (`torch_ops.select`: keymask, route) of a pass reuses the one the first
    pass drew for it (call order), so the measured passes hold selections fixed as `keymask.SELECTION_FIXED` and
    `route.FIXED_SELECTION` assume. `rewind` ends a pass,
    as does leaving the block; a pass whose call count differs from the first pass's (data-dependent control flow,
    recomputation) raises."""

    def __init__(self):
        self.masks, self.calls, self.first_pass, self.scope = [], 0, None, None

    def __enter__(self):
        self.scope = selection_chooser(self.mask)
        self.scope.__enter__()
        return self

    def __exit__(self, *exc):
        self.scope.__exit__(*exc)
        if exc[0] is None:
            self.rewind()

    def rewind(self):
        if self.first_pass is None:
            self.first_pass = self.calls
        elif self.calls != self.first_pass:
            raise RuntimeError(f"a pass made {self.calls} top-k selections, the first pass {self.first_pass}")
        self.calls = 0

    def mask(self, draw):
        if self.calls == len(self.masks):
            if self.first_pass is not None:
                raise RuntimeError("a pass made more top-k selections than the first pass")
            self.masks.append(draw())
        self.calls += 1
        return self.masks[self.calls - 1]


class ModuleConformance(dict):
    """``{axis: [Check]}`` of `module_conformance`, plus the `Unobservable` quantities it listed."""

    def __init__(self):
        super().__init__()
        self.unobservable: list[Unobservable] = []


@dataclass
class Check:
    quantity: str        # forward / grad / param / delta
    name: str            # tensor or parameter name
    engine: float        # the engine's exponent along the axis
    measured: float      # fitted log-log slope
    se: float            # standard error of the slope from the seeds (`_slope_se`); NaN: one seed, not estimable
    # the engine's upper-bound slope when ``engine`` is its low reading below it (`solve.attained_grads`,
    # `_step_changes`): anything in [engine, bound] conforms
    bound: float | None = None

    def __post_init__(self):
        if self.bound is not None and self.engine > self.bound:
            raise ValueError(f"{self.quantity} {self.name}: the engine's low end {self.engine:+.3f} is above its upper "
                             f"end {self.bound:+.3f}")

    @property
    def error(self) -> float:
        if self.bound is not None and self.measured > self.bound:
            return self.measured - self.bound
        if self.bound is not None and self.engine <= self.measured:
            return 0.0
        return self.measured - self.engine

    def exceeds(self, tol: float) -> bool:
        """Whether the measured slope is off the engine's by more than ``tol``. A NaN error exceeds every tolerance
        (a plain ``abs(error) > tol`` passes it)."""
        return not abs(self.error) <= tol

    def __str__(self) -> str:
        engine = f"{self.engine:+.2f}" if self.bound is None else f"[{self.engine:+.2f}, {self.bound:+.2f}]"
        return f"{self.quantity:7s} {self.name:16s} engine {engine} measured {self.measured:+.2f} ± {self.se:.2f}"


@dataclass(frozen=True)
class ConformanceCase:
    """How to measure one primitive (`Primitive.conformance_case`): a small graph using it, measured by `conformance`
    along each of ``axes`` under each optimizer of ``optimizers`` (names from `calculus.transform_named`, so the case
    holds no torch objects), with a tolerance on |measured - engine| and the known, explained deviations
    (``expected``: {(quantity, tensor or parameter name): reason}, or {(axis, quantity, name): reason} for a deviation
    along one axis only). ``kwargs`` go to `conformance` (base sizes, ratios, batch, seq, seeds, step, ...)."""
    graph: object                                   # () -> Graph
    axes: tuple[str, ...] = ("width",)
    optimizers: tuple[str, ...] = ("adam", "muon")
    tol: float = 0.25
    kwargs: tuple = ()                              # ((key, value), ...) for `conformance`
    expected: tuple = ()                            # (((quantity, name) or (axis, quantity, name), reason), ...)

    def run(self, axis: str, optimizer) -> list[str]:
        """The checks off by more than the tolerance and not expected (empty: the case conforms)."""
        graph = self.graph()
        checks = conformance(graph, optimizer, axis, **dict(self.kwargs))
        got, expected = measured(checks), expected_quantities(graph)
        if not expected:
            raise ValueError("a conformance case must have at least one expected quantity")
        if got != expected:
            raise ValueError(f"missing {expected - got}, unexpected {got - expected}")
        known = {key for key, _ in self.expected}
        return [str(c) for c in checks if c.exceeds(self.tol) and (c.quantity, c.name) not in known
                and (axis, c.quantity, c.name) not in known]


class _Ones(dict):
    def __missing__(self, key):
        return 1.0


def _ratios(axis: str, ratio: float) -> dict:
    """Every scaling axis at 1 except ``axis``."""
    return _Ones({axis: float(ratio)})


# The base eps relative to the position-summed loss's gradient at the run's base seq (calibrated at batch 1 x 1
# position, findings 2026-10-02), i.e. base_eps / seq on the mean loss, times each rule's eps exponent. Small enough to
# leave every rule's damped quantity alone, but well above float32's unit roundoff (1.2e-7) relative to it: a damping
# below the arithmetic's noise is not resolved. SOAP at a rank-one gradient needs it: the float32 gradient is rank one
# only to ~1e-7 relative and the rotation adds ~1e-7 ||G||_F per coordinate; Adam in the rotated basis makes every such
# noise coordinate above eps O(1) or larger, so at eps / ||G||_F ~ 1e-13 the step is dense and huge.
BASE_EPS = 1e-4
DEFAULT_RATIOS = (1, 2, 4)


def _rms(xs, likes=None) -> float:
    """RMS over a tensor's entries (block tensors: averaged over layers), leaving out the entries that are -inf in
    ``likes`` (default: the tensors themselves): a key mask's masked scores are not part of its scale (`keymask`)."""
    def ms(x, like) -> float:
        x = x.detach().double()[~torch.isneginf(like.detach())]
        return x.pow(2).mean().item() if x.numel() else 0.0
    return math.sqrt(float(np.mean([ms(x, y) for x, y in zip(xs, xs if likes is None else likes)])))


def _change(after, before):
    """``after - before`` with -inf where either is -inf (`_rms` leaves those out): a key mask's masked scores do not
    move, and ``-inf - -inf`` would be NaN. (Other -inf tensors are left out the same way.)"""
    masked = torch.isneginf(after) | torch.isneginf(before)
    return torch.where(masked, after.new_tensor(-math.inf), after - before)


def _positions(seq: int, positions: Mono, ratios) -> int:
    """The number of positions executed: ``seq`` scaled by how the positions grow."""
    return int(round(seq * positions.value(ratios)))


def _inputs(graph, shape: Shape, batch: int, T: int) -> dict:
    """A random value of every graph input, drawn from its encoding (`torch_ops.ENCODINGS`) in graph order: ids
    uniform over the first dim of an input built from ids (one-hot), the position index, unit Gaussian dense
    features."""
    from .torch_ops import ENCODINGS
    values = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        build = ENCODINGS[t.encoding].build
        if build is None:
            values[t.name] = torch.randn(batch, T, *(shape.size(graph, d.name) for d in t.dims))
            continue
        size = shape.size(graph, t.dims[0].name)
        from_ids = ENCODINGS[t.encoding].from_ids
        ids = torch.randint(0, size, (batch, T)) if from_ids else torch.zeros(batch, T, dtype=torch.long)
        values[t.name] = build(ids, size)
    return values


def _classes(graph, shape: Shape) -> int:
    """The number of classes of the cross-entropy loss: the size of the loss input's (single) feature dim."""
    (logits,) = graph.loss_inputs
    if len(logits.dims) != 1:
        raise NotImplementedError(f"cross-entropy over {logits.name}'s {len(logits.dims)} feature dims")
    return shape.size(graph, logits.dims[0].name)


def _objective(t, y, targets, batch: int):
    """The loss of one loss input ``t`` (executed value ``y``), summed over positions and averaged over the batch:
    cross-entropy over its classes (its one feature dim) against ``targets`` (uniform random classes, drawn now if
    None; the first positions if ``y`` has fewer, e.g. after a `pool`), or, for a pairwise (batch, queries, keys,
    *dims) tensor such as a top-k selector's scores (`keymask.objective`), cross-entropy over the keys against a
    uniform random visible (finite) key per row (rows without one are left out)."""
    if y.dim() == 3 + len(t.dims):
        rows = y.movedim(2, -1).reshape(-1, y.shape[2])
        finite = torch.isfinite(rows)
        keep = finite.any(dim=1)
        rows, finite = rows[keep], finite[keep]
        chosen = torch.multinomial(finite.double(), 1).squeeze(1)
        return F.cross_entropy(rows, chosen, reduction="sum") / batch
    if len(t.dims) != 1:
        raise NotImplementedError(f"cross-entropy over {t.name}'s {len(t.dims)} feature dims")
    if targets is None:
        targets = torch.randint(0, y.shape[-1], y.shape[:2])
    expected = y.shape[:-1]
    if targets.ndim != len(expected) or any(have < want for have, want in zip(targets.shape, expected)):
        raise ValueError(f"targets shape {tuple(targets.shape)} cannot label logits prefix {tuple(expected)}")
    targets = targets[tuple(slice(0, size) for size in expected)]
    return F.cross_entropy(y.reshape(-1, y.shape[-1]), targets.reshape(-1), reduction="sum") / batch


def _loss_positions(t, y, batch: int) -> int:
    """The positions T of loss input ``t`` (executed value ``y``) the mean runs over: a pairwise input's queries, else
    its lead (non-feature) entries per sequence (1 without a position axis, e.g. after a `position_reduce`)."""
    lead = y.dim() - len(t.dims)
    return y.shape[1] if lead == 3 else math.prod(y.shape[:lead]) // batch


def _mean_loss(graph, logits, targets, batch: int):
    """The mean loss: the sum of every loss input's `_objective` over the loss inputs' common position count T
    (`_loss_positions`), so the step averages each parameter's uses (`rules.param_activation`). Loss inputs of different
    position counts raise: the T that rescales tensor gradients to the summed loss's would be ambiguous."""
    counts = {_loss_positions(t, y, batch) for t, y in zip(graph.loss_inputs, logits)}
    if len(counts) != 1:
        raise NotImplementedError(f"a mean loss over loss inputs of different position counts {sorted(counts)}: "
                                  "the count rescaling tensor gradients to the summed loss is ambiguous")
    return sum(_objective(t, y, targets, batch) for t, y in zip(graph.loss_inputs, logits)) / counts.pop()


def _aggregate(key: tuple[str, str], values: Sequence[float]) -> float:
    """The seeds' values of one quantity as the measurement: RMS over seeds for a parameter gradient (values are mean
    squares), the mean of the per-seed RMS otherwise."""
    return math.sqrt(np.mean(values)) if key[0] == "param" else float(np.mean(values))


def _slope_se(key: tuple[str, str], per_ratio: Sequence[Sequence[float]], x) -> float:
    """Standard error of the log-log slope of `_aggregate` against ``x``, from the spread over seeds (delta method:
    var(log mean) = s^2 / (k mean^2), a quarter of that for the root of a mean square). The relative variance is
    pooled over the sizes, so k seeds at n sizes give n (k - 1) degrees of freedom. NaN with one seed."""
    if any(len(v) < 2 for v in per_ratio):
        return math.nan
    relative = float(np.mean([np.var(v, ddof=1) / np.mean(v) ** 2 for v in per_ratio]))
    scale = 0.25 if key[0] == "param" else 1.0
    w = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    return math.sqrt(sum(wi ** 2 * scale * relative / len(v) for wi, v in zip(w, per_ratio)))


def _record_param_squares(acc: dict, grads) -> None:
    """Each parameter's gradient mean square (``grads``: (engine name, gradient or None) per stored tensor) into
    ``acc``: one value per seed, the mean over a parameter's layers, so `_slope_se` counts seeds."""
    squares: dict[str, list[float]] = {}
    for name, grad in grads:
        if grad is not None:
            squares.setdefault(name, []).append(grad.pow(2).mean().item())
    for name, layers in squares.items():
        acc.setdefault(("param", name), []).append(float(np.mean(layers)))


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, **options):
    """`measure_seeds` (``options`` are its keywords) with each quantity aggregated over seeds (`_aggregate`):
    (derivation, rules, {ratio: {(quantity, name): value}})."""
    d, rules, per_seed = measure_seeds(graph, optimizer, axis, ratios, base, base_depth, **options)
    return d, rules, {ratio: {key: _aggregate(key, v) for key, v in values.items()}
                      for ratio, values in per_seed.items()}


def measure_seeds(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = 16, batch: int = 4,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, seeds: int = 3, assumptions=None,
            init_independent_of=("depth",), derivation: Derivation | None = None, positions: Mono = ONE,
            rules: dict | None = None, step: int = 1, seed_offset: int = 0, init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """Per ratio along ``axis``: RMS of every quantity for each seed. Returns
    (derivation, rules, {ratio: {(quantity, name): [value per seed]}}); a parameter's value is its mean square.

    ``rules``: the rendered parameterization to run instead of the derivation's own (e.g. one weight's init changed to
    test a rule against the derived one).

    ``positions``: how the number of positions executed grows with the axes (``seq`` at the base), e.g.
    ``Mono.of(seq=1)`` along a sequence-length axis; default fixed. Every graph input is drawn from its encoding
    (`_inputs`) and the loss is cross-entropy against uniform random classes of the loss input (`_classes`), averaged
    over the batch and positions; with several loss inputs (an auxiliary objective, `Graph.loss`), the sum of each
    one's (`_mean_loss`). ``step`` selects the optimizer update to measure: preceding updates use deterministic fresh
    batches, and the reported forward, gradients and delta use one fresh batch immediately before and after the
    selected update. ``init_law``: how the random parameters are drawn (`init_law`). ``base_eps``: as the module
    docstring's."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("measurement requires a positive integer selected step")
    from .parameterize import parameterize
    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs)
    rules = rules or parameterize(d, optimizer)
    out = {}
    for ratio in ratios:
        shape = Shape(base, _ratios(axis, ratio), base_depth)
        T = _positions(seq, positions, shape.ratios)
        acc: dict[tuple[str, str], list[float]] = {}
        for seed in range(seed_offset, seed_offset + seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape, init_law=init_law)
            single = len(graph.loss_inputs) == 1 and len(graph.loss_inputs[0].dims) == 1
            opt = EngineOptimizer(param_groups(model, base_lr, base_eps / seq, optimizer=optimizer))

            def batch_and_targets():
                inputs = _inputs(graph, shape, batch, T)
                targets = torch.randint(0, _classes(graph, shape), (batch, T)) if single else None
                return inputs, targets

            for _ in range(1, step):
                inputs, targets = batch_and_targets()
                opt.zero_grad()
                logits, _ = model(None, inputs=inputs)
                _mean_loss(graph, logits, targets, batch).backward()
                opt.step()

            inputs, targets = batch_and_targets()
            # the passes before and after the step reuse one top-k selection; the preceding updates do not
            with HeldSelection() as held:
                opt.zero_grad()
                logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
                _mean_loss(graph, logits, targets, batch).backward()
                # the mean's batch x T, rescaling tensor gradients to the summed loss's
                count = batch * _loss_positions(graph.loss_inputs[0], logits[0], batch)
                for name, xs in rec.items():
                    acc.setdefault(("forward", name), []).append(_rms(xs))
                    if all(x.grad is not None for x in xs):
                        acc.setdefault(("grad", name), []).append(count * _rms([x.grad for x in xs], xs))
                _record_param_squares(acc, ((key.rsplit("__", 1)[0], p.grad) for key, p in model.params.items()))
                before = {n: [x.detach().clone() for x in xs] for n, xs in rec.items()}
                opt.step()
                held.rewind()
                with torch.no_grad():
                    _, rec2 = model(None, record=True, inputs=inputs)
            for name, xs in rec2.items():
                # entries masked (-inf) before or after the step are left out of the change
                diffs = [torch.where(torch.isneginf(a) | torch.isneginf(b), float("-inf"), a - b)
                         for a, b in zip(xs, before[name])]
                acc.setdefault(("delta", name), []).append(_rms(diffs))
        out[ratio] = acc
    return d, rules, out


def conformance(graph, optimizer, axis: str, ratios=DEFAULT_RATIOS, base: dict | None = None,
                base_depth: dict | None = None, **kwargs) -> list[Check]:
    """Compare engine exponents with measured GraphModel slopes along one axis.

    Args:
        graph: Hand-built structural graph to execute.
        optimizer: Descriptor used for derivation and executed updates.
        axis: Scaling axis varied by ``ratios``.
        ratios: At least three scale ratios used for slope fitting.
        base: Base sizes for width-like dimensions.
        base_depth: Base sizes for depth axes.
        **kwargs: CPU measurement options accepted by :func:`measure`.

    Returns:
        A check for every measured tensor and parameter quantity.

    Assumptions:
        Measurements execute :class:`torch_model.GraphModel`; comparison uses the graph's primitive rules, each
        quantity read at the step it is measured at (`_reading`).

    Stream starts are recorded literally, whereas onset models a typical layer including earlier residual updates:
    freezing the stream input can raise unexpected zero RMS for its delta (see ``expected_quantities``)."""
    d, rules, data = measure_seeds(graph, optimizer, axis, ratios, base, base_depth or {}, **kwargs)
    step = kwargs.get("step", 1)
    return _checks(graph, d, rules, optimizer, axis, ratios, data, before=step - 1, through=step,
                   positions=kwargs.get("positions", ONE), seq=kwargs.get("seq", 16),
                   blocks=_graph_blocks(graph, axis, base, base_depth or {}))


def _graph_blocks(graph, axis: str, base: dict, base_depth: dict) -> dict:
    """`_checks`' ``blocks`` of a `GraphModel` measurement: a block's quantities are recorded in each of its layers."""
    tensors, params = _block_members(graph)

    def count(stream):
        return lambda ratio: Shape(base, _ratios(axis, ratio), base_depth).blocks(graph, stream)
    return {**{("tensor", t): count(s) for t, s in tensors.items()},
            **{("param", p): count(s) for p, s in params.items()}}


def _reading(graph, d: Derivation, step: int) -> Derivation:
    """The engine's reading of optimizer step ``step``: its gradients (taken at theta_{step-1}) and the change it makes.
    Before any update a gradient's sums over independent terms add like independent ones (`GradientScale.INIT`, CLT);
    that training correlates them (`GradientScale.TRAINING`) needs an update to have happened, so it is read from step
    2 on. The update's size is each rule's mu in either reading: the step is sign-like (its eps-damped end is
    `_step_readings`'). The derivation's `assumptions.propagation` fixed point is kept."""
    scale = GradientScale.INIT if step == 1 else GradientScale.TRAINING
    if scale == d.assumptions.gradient_scale:
        return d
    return _evaluate(graph, d.scales, replace(d.assumptions, gradient_scale=scale), d.evaluated_factors)


def _step_readings(graph, d: Derivation, optimizer, before: int, through: int) -> tuple[list[Derivation], Damping]:
    """The engine's readings of optimizer steps ``before`` + 1 .. ``through`` at the two ends of the readings whose
    O(1) constants the exponents do not carry (a measured change lies between them): the upper end's per step, and the
    damping whose readings are the lower end's.

    Upper: every update its sign-like mu (`_reading`), every built share derived (`provenance.derive_propagation`; step
    1's at the init-scale gradients it is built from, later steps the derivation's). Lower: an update whose init-scale
    gradient's exponent sits below its eps's eps-damped by their difference (`damping`; which end a size sits at is set
    by the gradient's constant against eps's), and only the built parts whose constants the structure fixes
    (`provenance.built_parts`' structural reading). A built share is an alignment: W0 dx = W0 dx_built + W0 dx_rest,
    and with a built part whose constant c is a ratio of gradient parts, the sum's local log-slope is the average of the
    coherent and the CLT terms' slopes weighted by their shares of the sum, from the CLT one (c n^(coherent - CLT) << 1)
    to the coherent one; the exponents fix only the limit (wkv in PROTOCOL 1a.1, 2026-11-01). A source whose whole
    gradient comes through W builds a Gram form W0 J J^T W0^T g, coherent at a constant the network fixes: kept."""
    upper = []
    for step in range(before + 1, through + 1):
        reading = _reading(graph, d, step)
        if step == 1:
            reading = _derived_propagation(
                replace(reading.assumptions, propagation=None),
                lambda a: _evaluate(graph, d.scales, a, d.evaluated_factors))
        upper.append(reading)
    return upper, damping(d, optimizer, through, structural=True)


def _step_changes(readings: list[Derivation], damped: Damping, before: int, read) -> tuple[dict, dict]:
    """By tensor name, the change over the steps of `_step_readings` at its upper and lower ends, as ``read`` takes it
    from a reading (its delta, or `solve.first_block_change`), the largest of the steps'."""
    undamped = [read(reading) for reading in readings]
    names = {t for change in undamped for t, v in change.items() if v is not None}
    upper = {t: mono_max(v for change in undamped if (v := change.get(t)) is not None) for t in names}
    # no damped change: onset starts it after the last step (measured zero, which `_checks` leaves out), or its only
    # updates have an undetermined damping and no earlier deficit (`damping`): compared with the upper end alone
    damped_steps = damped.changes(read)[before:]
    lower = {t: mono_max(v for change in damped_steps if (v := change.get(t)) is not None) for t in names}
    return upper, {t: upper[t] if v is None else v for t, v in lower.items()}


def _counted(graph, d: Derivation, positions: int, base_sizes: Mapping[str, int]) -> tuple:
    """(graph, derivation) at a run's counts: each op's positions (P_eff relative to the graph's count) times the run's
    ``positions``, re-evaluated at the derivation's scales with the axes' ``base_sizes`` (`Assumptions.base_sizes`). A
    sign gain's terms then meet where P_eff equals the fan-in as counts, not at the base (`rules.update_gains`)."""
    counted = copy.deepcopy(graph)
    for op in counted.ops:
        if isinstance(op.attrs.get("positions"), Mono):
            op.attrs["positions"] += count(positions)
    a = replace(d.assumptions, base_sizes=tuple(sorted(base_sizes.items())))
    return counted, _evaluate(counted, d.scales, a, d.evaluated_factors)


def _checks(graph, d, rules, optimizer, axis, ratios, data, *, before: int, through: int, positions, seq,
            blocks, counts: tuple[int, Mapping[str, int]] | None = None) -> list[Check]:
    """Fit measurements (``data``: {ratio: {key: [value per seed]}}) and compare them with a derivation (shared by
    both torch executors). Forward, grad and param are measured at theta_``before`` and read at step ``before`` + 1;
    delta is the change made by steps ``before`` + 1 .. ``through``, the largest of their readings' (`_reading`).
    ``blocks``: ("tensor" | "param", name) -> its number of blocks at a ratio, for the quantities of a stream's
    repeated block, measured as an RMS over its blocks and compared with the engine's RMS over them
    (`_block_average`): the first block has no earlier block's write upstream and may read identical copies, the
    others are typical. The stream tensor itself is compared with the typical prediction: the executors record it
    differently (`GraphModel` once at the first block's input, a module at each block's end) and a history stack's
    tensor is not what either records. ``counts``: the run's (positions, base sizes), at which the readings are taken
    (`_counted`); None: P_eff read Theta(1), a sign gain's terms equal at the base."""
    keys = set(data[ratios[0]])
    if counts is not None:
        graph, d = _counted(graph, d, *counts)

    def at(r):
        return _Ones({COUNT: math.e, axis: float(r)})
    for ratio in ratios:
        if set(data[ratio]) != keys:
            raise ValueError(f"quantities not measured at every ratio {tuple(ratios)} along {axis}: "
                             f"ratio {ratio}, missing {keys - set(data[ratio])}, extra {set(data[ratio]) - keys}")
    grads = _reading(graph, d, before + 1)
    attained = attained_grads(grads)
    readings, damped = _step_readings(graph, d, optimizer, before, through)
    changes, low = _step_changes(readings, damped, before, lambda reading: reading.delta)
    x = np.log(np.array(ratios, dtype=float))
    if positions.get(axis) != 0:   # the executed (rounded) positions, in units of the axis
        x = np.log(np.array([_positions(seq, positions, _ratios(axis, r)) for r in ratios],
                            dtype=float)) / float(positions.get(axis))
    structural_zero = _structural_zeros(graph)
    first = None
    checks = []
    for key in data[ratios[0]]:
        quantity, name = key
        ys = [_aggregate(key, data[r][key]) for r in ratios]
        if not all(math.isfinite(y) and y >= 0 for y in ys):
            raise ValueError(f"{quantity} {name}: non-finite or negative RMS {ys} along {axis}")
        if any(y == 0 for y in ys):
            # only a zero the engine predicts (`onset`: zero-initialised parameters) is left out, and only if it is
            # exactly zero at every ratio
            if all(y == 0 for y in ys) and structural_zero(quantity, name):
                continue
            raise ValueError(f"{quantity} {name}: unexpected zero RMS {ys} along {axis}")
        slope = float(np.polyfit(x, np.log(ys), 1)[0])
        if not math.isfinite(slope):
            raise ValueError(f"{quantity} {name}: non-finite slope from {ys} along {axis}")
        if quantity == "forward":
            producer = graph.tensors[name].producer if name in graph.tensors else None
            if producer is not None and producer.param is not None and producer.param.zero_init:
                continue        # by convention the engine reports a zero-init parameter's grown size
            m = d.forward.get(name)
        elif quantity == "grad":
            m = grads.grad.get(name)
        elif quantity == "delta":
            m = changes.get(name)
        else:
            r = grads.params.get(name)
            m = None if r is None else rules[name].multiplier + r.grad
        if m is None:
            raise ValueError(f"{quantity} {name}: the derivation has no exponent to compare with")
        count = blocks.get(("param" if quantity == "param" else "tensor", name))
        if count is not None and first is None:     # (upper end's, lower end's): their first blocks' changes
            first = [_first_block(graph, d, grads, rules, change)
                     for change in _step_changes(readings, damped, before, first_block_change)]

        def engine_slope(m, first_block):
            reference = ([m.value(at(r)) for r in ratios] if count is None else
                         _block_average(m, first_block, count, at, ratios))
            if not all(v > 0 for v in reference):
                raise ValueError(f"{quantity} {name}: the engine predicts zero {reference} along {axis}, measured {ys}")
            # the engine's slope over the same range (an envelope's slope can vary along the axis)
            return float(np.polyfit(np.log(np.array(ratios, dtype=float)), np.log(reference), 1)[0])
        typical_first = None if count is None else first[0](quantity, name)
        engine, bound = engine_slope(m, typical_first), None
        if quantity == "delta":     # the readings whose constants exponents lack (`_step_changes`)
            low_first = None if count is None else first[1](quantity, name)
            if (low[name], low_first) != (m, typical_first):
                engine, bound = engine_slope(low[name], low_first), engine
        if key in attained:
            # the attained end reads the first block as a typical one unless the first block is predicted zero
            m = attained[key] + (rules[name].multiplier if quantity == "param" else ONE)
            engine, bound = engine_slope(m, None if typical_first is None else m), engine
        checks.append(Check(quantity, name, engine, slope, _slope_se(key, [data[r][key] for r in ratios], x), bound))
    return checks


def _block_members(graph) -> tuple[dict[str, str], dict[str, str]]:
    """The stream whose repeated block each block tensor (an op of the block) and each per-layer parameter (every use in
    one block, not depth-tied) belongs to, by name."""
    tensors = {op.output.name: stream for stream, block in stream_blocks(graph).items() for op in block.ops}
    uses: dict[str, set] = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, set()).add(tensors.get(op.output.name))
    params = {p: next(iter(streams)) for p, streams in uses.items()
              if len(streams) == 1 and None not in streams and p not in graph.depth_tied}
    return tensors, params


def _first_block(graph, d: Derivation, grads: Derivation, rules, change: dict) -> Callable:
    """(quantity, name) -> the engine's exponent of that quantity in its stream's first block (None: zero): its change
    ``change`` (`solve.first_block_change` at the compared end's reading: no earlier block's write upstream); its
    gradients flow back from every later block as a typical block's do, except those onset predicts zero there by copy
    symmetry (`onset.first_block_null`)."""
    null_tensors, null_params = first_block_null_tensors(graph), first_block_null(graph)

    def exponent(quantity, name):
        if quantity == "forward":
            return d.forward.get(name)          # init scales do not read the stream's accumulated change
        if quantity == "delta":
            return change.get(name)
        if quantity == "grad":
            return None if name in null_tensors else grads.grad.get(name)
        return None if name in null_params else rules[name].multiplier + grads.params[name].grad
    return exponent


def _block_average(typical: Mono, first: Mono | None, count: Callable[[float], int], at: Callable[[float], Mapping],
                   ratios) -> list[float]:
    """The engine's RMS over the recorded blocks at each ratio (evaluated at ``at(ratio)``): the first block's
    prediction and the typical one for the others (``count(ratio)`` blocks in all), their O(1) constants taken equal (a
    first-block zero is exact)."""
    out = []
    for r in ratios:
        blocks, t = count(r), typical.value(at(r))
        f = 0.0 if first is None else first.value(at(r))
        out.append(math.sqrt((f * f + (blocks - 1) * t * t) / blocks))
    return out


class _ModuleRecorder(torch.fx.Interpreter):
    """Execute the user's FX graph, retaining every node's value. Nodes at ``reference_positions`` execute their reference
    path (forward and backward; `fused_reference`), checked equal to the fused op in float64 at each pass, and their
    intermediates are retained under ``(node, role)``."""

    def __init__(self, model, stacks, reference_positions=frozenset()):
        super().__init__(_symbolic_trace(model))
        self.reference_positions = reference_positions
        self.values = {}
        self.objectives = []        # nodes marked `objective`: auxiliary loss terms (the graph's loss inputs)
        self.returned = []          # the nodes the module returns
        self.positions = _node_positions(self.module, stacks)
        self.streams = {prefix: [] for prefix in stacks}
        self.stream_ends = {prefix: max(position[2] for position in self.positions.values()
                                       if position[0] == "stack" and position[1] == prefix)
                            for prefix in stacks}

    def rows(self, roles_at) -> tuple[int, int]:
        """(batch, positions) of the loss values (``roles_at``: a structural position's `Traced.loss_roles`); a
        pairwise input's positions are its queries."""
        rows = set()
        for name in self.returned + self.objectives:
            roles = roles_at.get(self.positions[name])
            x = self.values[name]
            if roles is None or len(roles) != x.dim():
                raise ValueError(f"{name}: no traced axis roles for its {x.dim()} axes (pairwise scores in a recorded "
                                 "executor order or with flattened keys, or a tuple / duplicate return)")
            rows.add(tuple(math.prod(size for size, r in zip(x.shape, roles) if r == role)
                           for role in ("batch", "pos")))
        if len(rows) != 1:
            raise NotImplementedError(f"a mean loss over loss values of different (batch, positions) {sorted(rows)}: "
                                      "the count rescaling tensor gradients to the summed loss is ambiguous")
        return rows.pop()

    def loss(self, roles_at):
        """The mean loss (`_mean_loss`'s convention) over the batch and positions (`rows`) of the summed returned values
        plus every auxiliary objective's visible entries (O(1) sensitivity each, as the graph puts them among its loss
        inputs); a mask's -inf scores carry no loss."""
        batch, positions = self.rows(roles_at)
        total = (sum(self.values[name].sum() for name in self.returned)
                 + sum((x := self.values[name])[~torch.isneginf(x)].sum() for name in self.objectives))
        return total / (batch * positions)

    def run_reference(self, node):
        run = REFERENCES[node.op, node.target].run
        args, kwargs = self.fetch_args_kwargs_from_env(node)
        self.check_reference(node, run, args, kwargs)
        value, internals = run(*args, **kwargs)
        for role, x in internals.items():
            if x.requires_grad:
                x.retain_grad()
            self.values[node.name, role] = x
        return value

    def check_reference(self, node, run, args, kwargs):
        """Check the reference equals the fused op in value and in one random-cotangent vector-Jacobian product, on
        float64 copies."""
        leaves = []

        def double(x):
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                leaves.append(x.detach().double().requires_grad_())
                return leaves[-1]
            return x

        args, kwargs = torch.utils._pytree.tree_map(double, (args, kwargs))
        with torch.enable_grad():
            fused = getattr(self, node.op)(node.target, args, kwargs)
            value = run(*args, **kwargs)[0]
            cotangent = torch.randn(fused.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
            fused_grads, grads = (torch.autograd.grad(out, leaves, cotangent.to(out.device), materialize_grads=True)
                                  for out in (fused, value))
        for what, got, want in [("value", value, fused), *(("vector-Jacobian product", g, f)
                                                           for g, f in zip(grads, fused_grads))]:
            torch.testing.assert_close(got, want, msg=lambda message, what=what: (
                f"{node.name}: the reference path's {what} differs from the fused op's: {message}"))

    def run_node(self, node):
        value = (self.run_reference(node) if self.positions[node.name] in self.reference_positions
                 else super().run_node(node))
        if node.target is objective:
            self.objectives.append(node.name)
        if node.op == "output":
            out = node.args[0]
            items = list(out) if isinstance(out, (tuple, list)) else [out]
            if not items or not all(isinstance(n, torch.fx.Node) and n.name in self.values for n in items):
                raise ValueError("the user's module must return a tensor or a sequence of tensors")
            self.returned = [n.name for n in items]
            return value
        position = self.positions[node.name]
        if (position[0] == "stack" and position[2] == self.stream_ends[position[1]]
                and isinstance(value, torch.Tensor) and value.is_floating_point()):
            if value.requires_grad:
                value.retain_grad()
            self.streams[position[1]].append(value)
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if value.requires_grad:
                value.retain_grad()
            self.values[node.name] = value
        return value


def _node_positions(gm, stacks):
    """Structural FX positions: outside-stack order, or order within each repeated block."""
    positions, outside, block_counts, block_ops = {}, 0, {}, {}
    prefixes = sorted(stacks, key=len, reverse=True)
    for node in gm.graph.nodes:
        paths = node.meta.get("nn_module_stack", {})
        found = None
        for prefix in prefixes:
            for path in paths:
                rest = path.removeprefix(prefix + ".")
                block = rest.split(".", 1)[0]
                if rest != path and block.isdigit():
                    found = (prefix, int(block))
                    break
            if found:
                break
        if found is None:
            positions[node.name] = ("outside", outside)
            outside += 1
        else:
            index = block_counts.get(found, 0)
            positions[node.name] = ("stack", found[0], index)
            block_counts[found] = index + 1
            prefix, block = found
            target = str(node.target).replace(f"{prefix}.{block}.", f"{prefix}.*.")
            block_ops.setdefault(found, []).append((node.op, target))
    for prefix in stacks:
        blocks = sorted((block, ops) for (candidate, block), ops in block_ops.items() if candidate == prefix)
        if blocks and any(ops != blocks[0][1] for _, ops in blocks[1:]):
            summary = {block: [op for op, _ in ops] for block, ops in blocks}
            raise ValueError(f"stack {prefix!r}: blocks differ in node count or op sequence: {summary}")
    return positions


def _recorded_values(recorder, name, position, role=None):
    """Floating values at one structural position, across every repeated block: the nodes' values, or with ``role``
    their reference path's intermediate of that role."""
    if position[0] == "stream":
        return recorder.streams[position[1]]
    selected = [node for node, candidate in recorder.positions.items() if candidate == position]
    if not selected:
        raise ValueError(f"{name}: traced tensor has no FX node at structural position {position}")
    if role is not None:
        if missing := [node for node in selected if (node, role) not in recorder.values]:
            raise ValueError(f"reference path for {missing[0]} produced no role {role}")
        return [recorder.values[node, role] for node in selected]
    non_tensors = [node for node in selected if node not in recorder.values]
    if non_tensors:
        raise ValueError(f"{name}: FX nodes {non_tensors} did not produce floating tensors")
    return [recorder.values[node] for node in selected]


def _module_measure(build: Callable, example: Callable, traced, d: Derivation, rules, optimizer, axis: str,
                    ratios, *, base_lr: float, base_eps: float, seeds: int, steps: int, device,
                    stack_sizes: Mapping[str, int], init_law: InitLaw | str = InitLaw.GAUSSIAN, dtype=None):
    """Measure one scaling axis on fresh instances of the user's module, the other stack axes at ``stack_sizes``:
    ({ratio: {(quantity, name): [value per seed]}}, {ratio: the loss rows, batch x positions: `_ModuleRecorder.rows`})."""
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed_scale = {name: value for name, value in traced.bases.items() if name not in traced.build_axes}

    def build_at(values):
        return build(**values) if traced.build_with_keywords else build(values["width"])

    base_model = build_at(base)
    base_positions = _node_positions(_symbolic_trace(base_model), traced.stacks)
    positions = {}      # engine tensor -> (structural position, role on its node's reference path or None)
    for name, (node, role) in {**{name: (node, None) for name, node in
                                  {**traced.layout_nodes, **traced.tensor_nodes}.items()},
                               **traced.internal_nodes}.items():
        if node not in base_positions:
            raise ValueError(f"{name}: traced FX node {node!r} is absent from the base build")
        positions[name] = base_positions[node], role
    for prefix in traced.stacks:
        stream = f"{prefix}.stream"
        if stream in traced.graph.tensors:
            positions[stream] = ("stream", prefix), None
    reference_positions = frozenset(position for position, role in positions.values() if role is not None)
    roles_at = {base_positions[node]: roles for node, roles in traced.loss_roles.items()}
    eps = None                  # base_eps / T at the first ratio's build, then held (as `measure`'s base seq)
    out, rows = {}, {}
    previous_multipliers = dict(_MULTIPLIERS)
    try:
        for ratio in ratios:
            values = {name: value * (ratio if name == axis else 1) for name, value in base.items()}
            values.update({name: size for name, size in stack_sizes.items() if name != axis})
            values[axis] = round(values[axis])
            acc: dict[tuple[str, str], list[float]] = {}
            for seed in range(seeds):
                # every pass of this model reuses the first pass's top-k selections
                with HeldSelection() as held:
                    torch.manual_seed(seed)
                    model = build_at(values).to(device=device, dtype=dtype)
                    scale = {**fixed_scale, **values}
                    marker_ratios = traced.ratios(scale)
                    set_multiplier_values({name: d.factors[name].value(marker_ratios)
                                           for name in traced.multiplier_names})
                    traced.init_(model, rules, scale, init_law=init_law)
                    traced.apply_multipliers(model, rules, scale, d.factors)
                    inputs = tuple(x.to(device=device, dtype=dtype if x.is_floating_point() else None)
                                   if isinstance(x, torch.Tensor) else x for x in example(model))
                    model.eval()
                    recorder = _ModuleRecorder(model, traced.stacks, reference_positions)
                    recorder.run(*inputs)
                    recorder.loss(roles_at).backward()
                    batch, T = recorder.rows(roles_at)
                    rows[ratio] = batch * T
                    eps = base_eps / T if eps is None else eps
                    recorded = {}
                    for name, (position, role) in positions.items():
                        xs = _recorded_values(recorder, name, position, role)
                        recorded[name] = xs
                        if ("forward", name) not in traced.unobservable:
                            acc.setdefault(("forward", name), []).append(_rms(xs))
                        if ("grad", name) not in traced.unobservable and all(x.grad is not None for x in xs):
                            acc.setdefault(("grad", name), []).append(batch * T * _rms([x.grad for x in xs], xs))
                    before = {name: [x.detach().clone() for x in xs] for name, xs in recorded.items()}
                    groups = traced.param_groups(model, rules, scale, base_lr, eps, optimizer=optimizer)
                    opt = EngineOptimizer(groups)
                    for step in range(steps):
                        opt.zero_grad()
                        held.rewind()
                        model.train()
                        stepper = _ModuleRecorder(model, traced.stacks, reference_positions)
                        stepper.run(*inputs)
                        stepper.loss(roles_at).backward()
                        if step == 0:
                            _record_param_squares(acc, ((traced.engine_name(name), p.grad)
                                                        for name, p in model.named_parameters()))
                        opt.step()
                    held.rewind()
                    model.eval()
                    with torch.no_grad():
                        after = _ModuleRecorder(model, traced.stacks, reference_positions)
                        after.run(*inputs)
                    for name, (position, role) in positions.items():
                        xs = _recorded_values(after, name, position, role)
                        if len(xs) != len(before[name]):
                            raise ValueError(f"{name}: depth-stack recording changed across the optimizer step")
                        if ("delta", name) not in traced.unobservable:
                            change = _rms([_change(x, y) for x, y in zip(xs, before[name])])
                            acc.setdefault(("delta", name), []).append(change)
            out[ratio] = acc
    finally:
        _MULTIPLIERS.clear()
        _MULTIPLIERS.update(previous_multipliers)
    return out, rows


def module_conformance(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping,
                       optimizer, ratios: Sequence[float] | Mapping[str, Sequence[float]] = DEFAULT_RATIOS, *,
                       base_lr: float = 1e-3, base_eps: float = BASE_EPS, seeds: int = 3, steps: int = 1, device="cpu",
                       allow_unobservable: bool = False,
                       init_law: InitLaw | str = InitLaw.GAUSSIAN, dtype=None) -> ModuleConformance:
    """Measure forward, gradient, and update slopes across traced axes.

    ``ratios``: size ratios of every axis, or a mapping of the axes that differ (the rest use ``DEFAULT_RATIOS``);
    a stack needs at least 2 blocks, e.g. ``{"depth": (2, 4, 8)}``, and sits at its smallest size while another axis is
    measured. The first block of any stack has no in-stack update upstream: an O(1/L) share of the layer average
    (L = 2, 4, 8), up to about half of the 0.4 tolerance, which the engine's block-averaged reference includes.
    Probes run in eval mode; steps run in training mode. Forward, gradients and parameter gradients are measured
    before the first step and delta after all ``steps`` (cumulative), each compared with the engine's reading of the
    steps it spans (`_checks`). Top-k selections (keys, routes) are held fixed through the measured passes
    (`HeldSelection`). A stack's quantities are averaged over its blocks and compared with the engine's average over
    them, whose first block has no earlier block's write upstream. A fused op's internals (SDPA scores, a
    broadcast matmul operand) are measured on its reference path (`fused_reference`): the measured passes execute
    it, forward and backward, checked equal to the fused op in float64 at each pass (value and one random-cotangent
    vector-Jacobian product). P_eff is read at the run's count, its loss rows (`_counted`). Quantities neither an FX
    node nor a reference observes (``Traced.unobservable``: SDPA with dropout, nn.MultiheadAttention's scores) fail
    explicitly, or with ``allow_unobservable`` are listed in the result's ``unobservable``; any other missing quantity
    always fails. ``init_law``: how `Traced.init_` draws the random parameters. ``dtype``: the precision the module
    runs in (None: as built); a quantity cancelled in exact arithmetic (a copy-symmetric part) is measured at its
    rounding floor in float32 (findings 2026-10-31).
    """
    if steps < 1:
        raise ValueError("module conformance requires at least one optimizer step")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("module conformance requires a positive integer seed count")
    axes = list(traced.build_axes)
    if not axes:
        raise ValueError("the trace has no scaling axes")
    if isinstance(ratios, Mapping) and set(ratios) - set(axes):
        raise ValueError(f"ratios for unknown axes {sorted(set(ratios) - set(axes))}; the trace's axes: {axes}")
    executed_sizes = {}
    for axis in axes:
        axis_ratios = ratios.get(axis, DEFAULT_RATIOS) if isinstance(ratios, Mapping) else ratios
        if len(axis_ratios) < 3:
            raise ValueError(f"{axis}: module conformance requires at least three size ratios")
        base_size = traced.bases[axis]
        sizes = [base_size * ratio for ratio in axis_ratios]
        if any(not math.isfinite(size) or size <= 0 for size in sizes):
            raise ValueError(f"{axis}: ratios produce non-finite or non-positive dimensions {sizes}")
        rounded = [round(size) for size in sizes]
        if any(not math.isclose(size, integer, rel_tol=1e-12, abs_tol=1e-12) for size, integer in zip(sizes, rounded)):
            raise ValueError(f"{axis}: ratios produce fractional dimensions {sizes}")
        # any discrete block sampling carries an O(1/L) within-block phase bias, so every block is averaged; but a
        # one-block stack has no in-stack update upstream of its first block, so its scale is not a layer's
        if axis in traced.stacks.values() and min(rounded) < 2:
            raise ValueError(f"{axis}: the smallest stack has {min(rounded)} block: a one-block stack has no in-stack "
                             f"update upstream of its first block; measure stacks from 2 blocks, "
                             f"e.g. ratios={{{axis!r}: (2, 4, 8)}}")
        executed_sizes[axis] = rounded
    stack_sizes = {axis: min(executed_sizes[axis]) for axis in set(traced.stacks.values()) & set(axes)}
    result = ModuleConformance()
    for axis in axes:
        base_size = traced.bases[axis]
        executed = tuple(size / base_size for size in executed_sizes[axis])
        data, rows = _module_measure(build, example, traced, derivation, rules, optimizer, axis, executed,
                                     base_lr=base_lr, base_eps=base_eps, seeds=seeds, steps=steps, device=device,
                                     stack_sizes=stack_sizes, init_law=init_law, dtype=dtype)
        result[axis] = _checks(traced.graph, derivation, rules, optimizer, axis, executed, data, before=0,
                               through=steps, positions=ONE, seq=16, blocks=_module_blocks(traced, axis, stack_sizes),
                               counts=(_loss_rows(rows), traced.bases))
        got, expected = measured(result[axis]), expected_quantities(traced.graph)
        missing = expected - got
        hidden = missing & set(traced.unobservable)
        if missing - hidden or (hidden and not allow_unobservable):
            raise UnsupportedMeasurementError(f"{axis}: module measurement missing {sorted(missing)}")
        result.unobservable += [
            Unobservable(axis, quantity, name, traced.graph.tensors[name].producer.kind,
                         traced.unobservable[quantity, name])
            for quantity, name in sorted(hidden)]
        if not result[axis]:
            raise ValueError(f"{axis}: module conformance produced no checks")
    return result


def _loss_rows(rows: Mapping[float, int]) -> int:
    """The positions count of a module run: its loss rows, at the base size where they vary along the axis (how they
    grow is the graph's positions')."""
    if len(set(rows.values())) == 1:
        return next(iter(rows.values()))
    if 1.0 not in rows:
        raise ValueError(f"loss rows {rows} vary along the axis and miss its base size: no positions count to read")
    return rows[1.0]


def _module_blocks(traced, axis: str, stack_sizes: Mapping[str, int]) -> dict:
    """`_checks`' ``blocks`` of a module measurement: a stack's quantities are recorded in each of its blocks; the stack
    along ``axis`` has ``base * ratio`` blocks, the others their ``stack_sizes``."""
    tensors, params = _block_members(traced.graph)
    prefix = {f"{p}.stream": p for p in traced.stacks}

    def count(stream):
        stack_axis = traced.stacks[prefix[stream]]
        return lambda ratio: round(traced.bases[axis] * ratio) if stack_axis == axis else stack_sizes[stack_axis]
    return {**{("tensor", t): count(s) for t, s in tensors.items()},
            **{("param", p): count(s) for p, s in params.items()}}


def expected_quantities(graph) -> set[tuple[str, str]]:
    """Measurable outputs and trainable parameter gradients, excluding first-step structural zeros.

    Autograd tracks an output only if a differentiable path connects it to a trainable parameter.
    Primitive backward-zero rules with nonzero inputs identify those paths without naming op kinds.
    ``tracks`` is forward requires_grad reachability from trainable parameters, distinct from onset's loss-side
    ``grad``.
    Stream starts stand for a typical layer in onset, but are recorded literally: a frozen stream input
    can therefore be expected to change yet have zero measured delta, making conformance fail loudly.
    """
    def tracked(op, flags):
        cuts, param_zero = of(op).backward_zero(op, [False] * len(op.inputs), False if op.param else None)
        return (any(flags[t.name] and not cut for t, cut in zip(op.inputs, cuts))
                or (op.param is not None and op.param.trainable and param_zero is False))

    tracks = forward_sweep(
        graph, tracked, lambda name: False,
        lambda x, previous, start, ops: x or any(previous[r.output.name] for r in ops))
    outputs = [t for t in graph.tensors.values() if t.producer is not None]
    forward = {t.name for t in outputs if t.producer.param is None or not t.producer.param.zero_init}
    candidates = ({("forward", name) for name in forward}
                  | {("grad", t.name) for t in outputs if tracks[t.name]}
                  | {("delta", t.name) for t in outputs}
                  | {("param", name) for name, p in graph.params.items() if p.trainable})
    zero = _structural_zeros(graph)
    return {key for key in candidates if not zero(*key)}


def measured(checks: list[Check]) -> set[tuple[str, str]]:
    """The quantities represented by conformance checks."""
    return {(c.quantity, c.name) for c in checks}


def _structural_zeros(graph):
    """Whether onset predicts a measurement identically zero at the first step."""
    o = onset(graph, strict=False)
    first = {"forward": lambda n: o.nonzero[n] != 0, "grad": lambda n: o.grad[n] != 1,
             "delta": lambda n: o.change[n] != 1, "param": lambda n: o.update[n] != 1}
    return lambda quantity, name: first[quantity](name)


def measure_noise_layers(model: GraphModel, inputs: dict, names=None,
                         pairs: int = 2) -> dict[str, list[tuple[float, float]]]:
    """Mask noise and signal of every recorded tensor, per layer (a block's tensors have one entry per layer, any other
    tensor one): ``{name: [(noise_rms, signal_rms), ...]}``.

    Signal: the RMS of the eval-mode (no dropout) forward at the model's current parameters. Noise: the RMS of the
    difference of two training-mode forwards (independent fresh masks) at the same parameters and inputs, divided by
    sqrt(2) (so it is the RMS of one forward's deviation from the other's mean if the two deviate independently),
    over ``pairs`` independent pairs (mean squares averaged). No gradients, no training; the model's training flag is
    restored. ``names``: restrict to these tensors. With no dropout op the noise is exactly 0 (the null)."""
    was_training = model.training
    try:
        with torch.no_grad():
            model.eval()
            _, rec = model(None, record=True, inputs=inputs)
            names = list(rec) if names is None else list(names)
            signal = {n: [x.double().pow(2).mean().item() for x in rec[n]] for n in names}
            model.train()
            noise = {n: [0.0] * len(rec[n]) for n in names}
            for _ in range(pairs):
                _, a = model(None, record=True, inputs=inputs)
                _, b = model(None, record=True, inputs=inputs)
                for n in names:
                    for layer, (x, y) in enumerate(zip(a[n], b[n])):
                        noise[n][layer] += (x - y).double().pow(2).mean().item() / 2 / pairs
    finally:
        model.train(was_training)
    return {n: [(math.sqrt(v), math.sqrt(s)) for v, s in zip(noise[n], signal[n])] for n in names}


def measure_noise(model: GraphModel, inputs: dict, names=None, pairs: int = 2,
                  layers: str = "mean") -> dict[str, tuple[float, float]]:
    """`measure_noise_layers` reduced to one ``(noise_rms, signal_rms)`` per tensor. ``layers``: "mean" (the RMS over
    a block tensor's layers, as `measure` averages them) or "last" (the last layer's: for a residual stream, the final
    stream)."""
    out = {}
    for name, per_layer in measure_noise_layers(model, inputs, names, pairs).items():
        if layers == "last":
            out[name] = per_layer[-1]
        elif layers == "mean":
            out[name] = tuple(math.sqrt(np.mean([v[i] ** 2 for v in per_layer])) for i in (0, 1))
        else:
            raise ValueError(f"layers must be 'mean' or 'last', not {layers!r}")
    return out


# ----- first-step response: the measured counterpart of `step_constants` ---------------------------------------------

@dataclass
class StepMeasure:
    """One seed's first step, measured: per parameter use (name, layer) the first-order loss decrease per unit base lr
    (``gain`` = <G, -dW> / eta, exact), the gradient's l1 norm and squared Frobenius norm, the step's Frobenius norm
    per unit lr; per group of parameters the function-space change of the logits for a step of that group alone:
    ``aligned`` (the part along -dL/df, per unit lr, divided by |dL/df|), ``rms`` (RMS of the whole change over
    positions and logits, per unit lr); and the loss gradient's mean square per logit."""
    gain: dict
    grad_l1: dict
    grad_f2: dict
    step_fro: dict
    aligned: dict
    rms: dict
    loss_gradient_ms: float


def _draw_inputs(model, batch: int, T: int, data=None) -> dict:
    """A random batch of ``model``'s graph inputs (float64) at its shape: dense inputs standard normal, token inputs
    i.i.d. from ``data.tokens`` (uniform by default), position indices as the encoding builds them; one position axis
    each, of its recorded extent at the shape (`Context.input_extents`), else ``T``."""
    from .torch_ops import ENCODINGS
    graph, shape, ctx = model.graph, model.shape, model.ctx
    inputs = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        enc = ENCODINGS[t.encoding]
        size = shape.size(graph, t.dims[0].name)
        extents = ctx.input_extents(t.name)
        if len(extents) > 1:
            raise ValueError(f"{t.name}: drawn inputs have one position axis, not {len(extents)} ({extents})")
        positions = extents[0] if extents else T
        if enc.build is None:
            inputs[t.name] = torch.randn(batch, positions, *(shape.size(graph, dim.name) for dim in t.dims),
                                         dtype=torch.float64)
        elif enc.from_ids:
            p = None if data is None or data.tokens is None else torch.as_tensor(data.tokens, dtype=torch.float64)
            ids = (torch.randint(0, size, (batch, positions)) if p is None else
                   torch.multinomial(p, batch * positions, True).view(batch, positions))
            inputs[t.name] = enc.build(ids, size).double()
        else:
            inputs[t.name] = enc.build(torch.zeros(batch, positions, dtype=torch.long), size).double()
    return inputs


def _backward_pass(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int,
                   base_depth: dict | None, data, derivation: Derivation | None, init_independent_of,
                   init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """One forward and backward pass of the shipped model (`GraphModel`, float64) on a random batch against random
    targets (``data``'s laws; the mean loss, `_mean_loss`): (model, inputs, logits, recording, loss input), the
    recording holding every activation with its gradient."""
    from .parameterize import parameterize
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of)
    shape = Shape(base, _ratios_of(ratios), base_depth or {})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, optimizer), shape, init_law=init_law).double()
    inputs = _draw_inputs(model, batch, seq, data)
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
    (t_out,) = graph.loss_inputs
    if data is None or data.targets is None:
        targets = torch.randint(0, logits.shape[-1], (batch, seq))
    else:
        law = torch.as_tensor(data.targets, dtype=torch.float64)
        targets = torch.multinomial(law, batch * seq, True).view(batch, seq)
    _mean_loss(graph, [logits], targets, batch).backward()
    return model, inputs, logits, rec, t_out


def measure_signals(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                    base_depth: dict | None = None, data=None, derivation: Derivation | None = None,
                    init_independent_of=("depth",)) -> dict[str, list[np.ndarray]]:
    """The backward signals of one pass (`_backward_pass`): for every tensor with a position axis, per layer, the loss
    gradient with respect to it as a (batch, positions, features) array."""
    _, _, _, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                     base_depth=base_depth, data=data, derivation=derivation,
                                     init_independent_of=init_independent_of)
    return {name: [x.grad.detach().numpy() for x in values
                   if x.grad is not None and x.dim() == 2 + len(graph.tensors[name].dims)]
            for name, values in rec.items()}


def measure_spectra(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                    base_depth: dict | None = None, data=None, derivation: Derivation | None = None,
                    init_independent_of=("depth",)):
    """The probe of `assumptions.SpectralProbe`: one forward and backward pass of the shipped model (`GraphModel`,
    float64, the loss of `measure_first_step`), recording for every tensor with a position axis the eigenvalues of the
    second-moment matrix of its feature vectors over the batch's uses (activations, and loss gradients with respect to
    them), for the tensors with at most as many features as the batch has uses."""
    from .assumptions import SpectralProbe
    _, _, _, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                     base_depth=base_depth, data=data, derivation=derivation,
                                     init_independent_of=init_independent_of)

    def eigenvalues(x):
        """None when the batch has fewer uses than features: the sample covariance then has zero eigenvalues that the
        population's need not (the spectrum is not identified), and the engine keeps the flat default."""
        flat = x.detach().reshape(batch * seq, -1)
        if flat.shape[0] < flat.shape[1]:
            return None
        return (torch.linalg.svdvals(flat) ** 2 / flat.shape[0]).numpy()
    forward, backward = {}, {}
    for name, values in rec.items():
        tensor = graph.tensors[name]
        for layer, x in enumerate(values):
            if x.dim() != 2 + len(tensor.dims):          # not (batch, positions, *features): a pairwise tensor
                continue
            for table, tensor_ in ((forward, x), (backward, x.grad)):
                spectrum = None if tensor_ is None else eigenvalues(tensor_)
                if spectrum is not None:
                    table[(name, layer)] = spectrum
    return SpectralProbe(forward, backward)


def measure_first_step(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                       base_depth: dict | None = None, groups: Mapping[str, Sequence[str]] | None = None,
                       eta: float = 1e-6, data=None, derivation: Derivation | None = None,
                       init_independent_of=("depth",), init_law: InitLaw | str = InitLaw.GAUSSIAN) -> StepMeasure:
    """Measure the first optimizer step of a graph at one shape with the shipped path (`GraphModel`,
    `EngineOptimizer`), in float64 on the mean loss (as `measure`'s step). ``data``: the data's laws
    (`assumptions.DataLaw`: the tokens' unigram law and the targets' law, default uniform); ``groups``: group name ->
    engine parameter names, whose function-space steps are measured (one group stepped at a time). ``eta``: the base
    lr of the measured steps, small enough that the loss is linear in it (the gains are then its first-order
    coefficients). ``init_law``: as `measure`'s."""
    model, inputs, logits, rec, t_out = _backward_pass(
        graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed, base_depth=base_depth, data=data,
        derivation=derivation, init_independent_of=init_independent_of, init_law=init_law)
    dl = rec[t_out.name][0].grad.detach()
    keys = {key: p for key, p in model.params.items() if p.grad is not None}
    grads = {key: p.grad.detach().clone() for key, p in keys.items()}

    def step(active):
        saved = {key: p.detach().clone() for key, p in keys.items()}
        pgroups = param_groups(model, eta, None, optimizer=optimizer)
        for g in pgroups:
            if g["name"] not in active:
                g["lr"] = 0.0
        EngineOptimizer(pgroups).step()
        with torch.no_grad():
            (after,), _ = model(None, inputs=inputs)
        moved = {key: saved[key] - p.detach() for key, p in keys.items()}
        with torch.no_grad():
            for key, p in keys.items():
                p.copy_(saved[key])
        return moved, after.detach()
    moved, _ = step(set(keys))
    split = lambda key: tuple([key.rsplit("__", 1)[0], int(key.rsplit("__", 1)[1])])  # noqa: E731
    gain = {split(k): float((grads[k] * moved[k]).sum()) / eta for k in keys}
    l1 = {split(k): float(grads[k].abs().sum()) for k in keys}
    f2 = {split(k): float(grads[k].pow(2).sum()) for k in keys}
    fro = {split(k): float(moved[k].norm()) / eta for k in keys}
    aligned, rms = {}, {}
    before = logits.detach()
    dl_norm = float(dl.norm())
    for name, params in (groups or {}).items():
        active = {k for k in keys if k.rsplit("__", 1)[0] in set(params)}
        _, after = step(active)
        df = (after - before) / eta
        aligned[name] = float(-(df * dl).sum()) / dl_norm
        rms[name] = float(df.pow(2).mean().sqrt())
    return StepMeasure(gain, l1, f2, fro, aligned, rms, float(dl.pow(2).mean()))


def _ratios_of(ratios: Mapping) -> dict:
    out = _Ones()
    out.update(ratios)
    return out
