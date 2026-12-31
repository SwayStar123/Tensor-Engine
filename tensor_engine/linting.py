"""Architecture lint: what the engine derives about a model, as ranked findings (`lint`).

Sources, most severe first: a graph liveness could not execute, parameters (or slices of them) that never reach the
loss, get no gradient from it, or whose changes it cancels (`liveness`; a traced module's parameters its forward never
reads), desiderata that stability makes infeasible (`Derivation.desiderata_conflicts`), a trace's forward numbers
the graph holds at their base value (`Traced.unscaled`), reads that vanish along a ray
(`Derivation.regimes`: the degenerate reads and the diagnostic ones, e.g. head collapse), per stream update, blocks
whose summed writes vanish from the trained stream (`Primitive.depth_share`), tensors that do not learn
(`Derivation.lazy`), symmetric factor pairs that only rounding seeds out of their saddle (`seeded.symmetric_pairs`),
parameters whose data exposure vanishes with scale (`starved`: routed experts), coefficients read from a gradient that
is only an upper bound (`one_sided`: `Derivation.unattained_grads`), the saturated Gaussian bases of a given limit run
(`rank_saturation`), coefficients held below their maximum
(`Derivation.issues`, carried as `NotMaximal`: a row slice under its parameter's one rule, a peak-sized step, a crossed
fan's held init, a concat part's over-read gradient), rescalings of parameters the loss is invariant to, which nothing
restores (`rescaling.gauges`), fixed multipliers whose difference from the derived ones the rules carry in
other parameters (`rescaling.placements`), the order choices the derivation states (`_order_choices`: a selection among
orders no rescaling or automorphism relates, an order not checked), and coefficients the theory leaves undetermined
(`parameterize`; the structures it does not derive, which `Derivation.issues` carries as `NotDerived`: a norm ball
against a weight manifold or a binding radius, a tied use the step overdrives); then, given a run's number formats, the
precision analyses' findings (`precision.lint`).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, replace

import torch

from . import solve
from .assumptions import (EXACT_CANCELLATION, ONE_SIDED, Assumptions, NotDerived, NotMaximal,
                          one_sided_gradient_coefficients)
from .calculus import ADAM
from .errors import DerivationError
from .exponents import ONE, mono_max, ray_label, witness
from .findings import KINDS, Finding, NearestParams
from .finite_width import SignAction, fan_in
from .graph import Graph
from .precision.lint import Precision, precision_findings
from .primitives import of
from .rescaling import LAYER, STREAM, NoPlacement, gauges, placements
from .roles import blocks
from .sde import MixedExposure, Undetermined
from .verification import Level, failed


def lint(model, optimizer=ADAM, assumptions: Assumptions = Assumptions(), training=None, sizes=None,
         seq: int | None = None, derivation=None, precision: Precision | None = None,
         conformance=(), scale: Mapping[str, float] | None = None, limit=None) -> list[Finding]:
    """Ranked findings for ``model`` (a `Graph`, or a `Traced` from `trace`) under ``optimizer`` (``derivation``: its
    `derive_for` result under that optimizer if already at hand, which ``assumptions`` then do not change; else
    derived here with them). Liveness runs the graph once at
    small executed sizes (`liveness.executed`: a trace's base sizes, else exact extents, concat sums,
    else 4; ``sizes`` per-dim overrides, which a hand-built graph with reshapes needs; ``seq`` positions; two
    blocks per stream); its dead findings hold at those sizes. ``precision``: the run's number formats, checked
    against the exponents (`precision.lint`). ``conformance``: an executed conformance run's misses
    (`validate.misses`), charged to the coefficients (`verification.failed`). ``scale``: the target's axis values, as
    `generate` takes them (a trace only; an axis left out is read at its base): findings that depend on the target are
    read at it. ``limit``: a Tensor Programs limit run's `tp.program.Trace`, whose saturated Gaussian bases
    (`Trace.rank_saturated`) it reports (the run is never made here)."""
    from .parameterization import parameterize
    from .solve import derive_for
    graph = model if isinstance(model, Graph) else model.graph
    if scale and isinstance(model, Graph):
        raise ValueError("lint: scale= needs a trace's axis bases")
    ratios = {} if not scale else model.ratios(scale, required=set(scale))
    if derivation is None:
        derivation = derive_for(graph, optimizer, assumptions)
    elif derivation.source is not graph:
        raise ValueError("lint: the derivation is of another graph")
    if limit is not None and limit.source is not graph:
        raise ValueError("lint: the limit run is of another graph")
    rules = failed(parameterize(derivation, optimizer, training=training), conformance)
    found, whole = dead(model, optimizer, rules, sizes, seq)
    ran = not any(f.kind == "unchecked" for f in found)
    unstepped = _unstepped(derivation, {p for f in found for p in f.params}, ran)
    found += unstepped
    whole |= {p for f in unstepped for p in f.params}     # no step, no drift: nothing to say of them but that
    nearest = NearestParams(graph)
    found += [*_conflicts(derivation), *_vanishing(graph, derivation, nearest), *_fading(derivation.graph, derivation),
              *_lazy(graph, derivation, nearest), *_seeded(derivation, optimizer, rules), *_starved(derivation.graph, rules, training),
              *_one_sided(derivation, optimizer),
              *_rank_saturated(limit),
              *_not_maximal(derivation), *_gauges(graph, optimizer, derivation, rules, whole),
              *_placements(derivation, optimizer, whole), *_order_choices(derivation), *_undetermined(rules),
              *_not_derived(derivation), *_conformance(rules), *_finite_width(derivation.graph, derivation, ratios)]
    # a parameter dead whole is reported as dead, and named by no other finding; one naming only such is dropped
    live = [(f, f if f.kind in ("dead", "redundant") else
             replace(f, params=tuple(p for p in f.params if p not in whole))) for f in found]
    found = [kept for f, kept in live if kept.params or not f.params]
    # a size_scalar is of the forward, not of its parameters: kept when every parameter it names is dead
    found += [replace(f, params=tuple(p for p in f.params if p not in whole)) for f in _size_scalars(model, graph, nearest)]
    if precision is not None:
        found += precision_findings(derivation, optimizer, training, precision)
    return sorted(found, key=lambda f: (KINDS.index(f.kind), f.params, f.reason, f.scaling, f.fix,
                                       tuple(a.name for a in f.assumes)))


FIXES = {       # `liveness.Cut.kind` -> the design change that removes it
    "blocks": "let {op} pass a gradient, or give what feeds it an objective of its own",
    "drops": "make {op} read the entries it drops, or remove the part that only feeds them",
    "unread": "read {op}'s output, or remove what only it feeds",
    "detached": "remove the detach at {op}, or freeze the parameter",
    "parameter": "remove what {op} never reads of it (where it reads none: the parameter at that use)",
    "zeroed": "check whether {op}'s forward reads them (the interpreter refused it); drop them if it does not",
    "local": "freeze it: a finite change of it changes {op}'s output (removing it changes the model)",
    "carried": "freeze it: a finite change of it reaches the loss through {op}, which passes it no gradient (removing "
               "it changes the model)",
    "unproved": "check whether {op} carries a finite change of it to the loss with no gradient (the interpreter "
                "refused it): if it does, freeze it; if not, those entries are redundant",
    "stops": "deliberate in {op}'s own definition (e.g. an embedding's padding_idx stops that row's lookup gradient; "
             "weight decay still moves a nonzero row): accept it, or drop that option to train those entries"}
# how a `liveness.Cut.kind` leaves the gradient zero; a blocked, stopped or detached value still reaches the loss
EFFECTS = {"drops": "never reaches the loss", "unread": "never reaches the loss", "parameter": "never reaches the loss",
           "blocks": "gets no gradient from the loss", "detached": "gets no gradient from the loss",
           "stops": "gets no gradient from the loss", "zeroed": "gets no gradient from the loss",
           "local": "gets no gradient from the loss", "carried": "gets no gradient from the loss",
           "unproved": "gets no gradient from the loss"}
SCHEDULED = ("lr", "eps", "weight_decay")     # the coefficients `sde.schedule` sets from B*E and D*E


def _unused(model) -> list[Finding]:
    """A trace's module parameters its forward never reads (a `Graph` has none outside it)."""
    unused = () if isinstance(model, Graph) else model.unused
    return [Finding("dead", (name,), "the traced forward never reads it", "no gradient at all",
                    "remove it, or use it in forward") for name in unused]


def dead(model, optimizer, rules, sizes=None, seq: int | None = None) -> tuple[list[Finding], set[str]]:
    """`lint`'s dead findings for ``model`` (``optimizer``, ``rules``: what a cancellation's rounding residue does under
    them; ``sizes``, ``seq``: as for `lint`), and the parameters dead whole in every layer, which `lint` projects out of
    the gauge directions (`rescaling.gauges`, ``ignored``)."""
    from .liveness import CUTS, Unexecuted, executed, liveness, ranges
    from .param_geometry import param_geometry
    graph, base = (model, {}) if isinstance(model, Graph) else (model.graph, model.base_sizes)
    unused = _unused(model)
    # a buffer with a declared width family is sampled by the executor; a loaded one's values are a trace's to hold
    kept, layouts = ({}, None) if isinstance(model, Graph) else (model.buffers, model.executed_layouts)
    missing = sorted({op.attrs["buffer"] for op in graph.ops
                      if "buffer" in op.attrs and "buffer_family" not in op.attrs} - set(kept))
    if missing:
        return [*unused, Finding("unchecked", (), f"liveness: the graph loads module buffers {missing}, whose values "
                                 "it does not hold", "dead parameters not checked", "lint the trace, which keeps the "
                                 "buffers outside its stacks (a block's buffer has a value per layer, a trace one "
                                 "block's)")], set()
    try:
        executable, inputs = executed(graph, {**base, **(sizes or {})}, seq=seq, buffers=kept, layouts=layouts)
        live = liveness(executable, inputs=inputs)
    except Unexecuted as error:
        return [*unused, Finding("unchecked", (), f"liveness: {error}", "dead parameters not checked",
                                 "pass sizes= consistent with its reshapes (a trace records them); else the op that "
                                 "follows fails to execute")], set()
    dead_where: dict[str, dict[int, str]] = {}      # parameter -> layer -> what of its copy is dead by structure
    redundant_where: dict[str, dict[int, str]] = {}     # ... and what only a loss invariance zeroes
    cuts: dict[str, set] = {}                       # parameter -> why, the dead entries' cuts
    redundant_cuts: dict[str, set] = {}
    copies: dict[str, int] = {}
    alive: dict[str, bool] = {}                     # parameter -> whether some copy has a live entry
    for key, mask in live.params.items():
        name, layer = key.rsplit("__", 1)
        copies[name] = copies.get(name, 0) + 1
        alive[name] = alive.get(name, False) or bool(mask.any())
        # an entry the loss is invariant to under small changes only (a finite change matters) is dead, never redundant
        invariant = live.invariant.get(key, torch.zeros_like(mask))
        local = live.local.get(key, torch.zeros_like(mask))      # a part of ``invariant``
        for where, dead_mask, kinds, into in ((dead_where, ~mask & ~invariant | local, set(CUTS) - {"invariant"}, cuts),
                                              (redundant_where, invariant & ~local, {"invariant"}, redundant_cuts)):
            if not dead_mask.any():
                continue
            slices = "; ".join(f"{dim} {ranges(idx)}" for dim, idx in live.dead_slices(key, dead_mask).items())
            where.setdefault(name, {})[int(layer)] = ("all of it" if dead_mask.all() else
                                                      slices or f"{int(dead_mask.sum())} of {mask.numel()} entries")
            into.setdefault(name, set()).update(c for c in live.reasons[key] if c.kind in kinds)
    found, geometry = unused, param_geometry(solve.refreshed(graph))

    def locate(name: str, per_layer: dict[int, str]) -> str:
        return (next(iter(per_layer.values())) if copies[name] == 1 else
                ", ".join(f"layer {layer}: {what}" for layer, what in sorted(per_layer.items())))

    for name, per_layer in dead_where.items():
        ordered = sorted(cuts[name], key=str)
        fix = "; ".join(dict.fromkeys(FIXES[cut.kind].format(op=cut.op) for cut in ordered))
        effects = [e for e in dict.fromkeys(EFFECTS.values()) if e in {EFFECTS[cut.kind] for cut in ordered}]
        # a declared invariance's zero is one up to rounding
        kinds = {cut.kind in ("local", "carried", "unproved") for cut in ordered}
        why = " or ".join(w for w, k in (("an exact zero gradient by structure", False),
                                         ("a zero gradient by a declared invariance (up to rounding)", True))
                          if k in kinds)
        found.append(Finding("dead", (name,), f"{' or '.join(effects)} ({locate(name, per_layer)}): "
                             f"{'; '.join(map(str, ordered))}", f"{why} at the executed sizes", fix,
                             (EXACT_CANCELLATION,) if True in kinds else ()))
    for name, per_layer in redundant_where.items():
        part = " (a slice of a fused parameter: unfuse it and drop that slice)" if alive[name] else ""
        found.append(Finding(
            "redundant", (name,), f"the loss is invariant to every change of it ({locate(name, per_layer)}): "
            f"{'; '.join(map(str, sorted(redundant_cuts[name], key=str)))}",
            "harmless to the loss in exact arithmetic; its rounding residue ~u times its terms becomes "
            f"{_residue(name, graph, optimizer, rules, geometry)}", f"none needed; remove it to save its memory and "
            f"step{part}", (EXACT_CANCELLATION,)))
    return found, {name for name, live_entry in alive.items() if not live_entry}


def _unstepped(derivation, named: set[str], ran: bool) -> list[Finding]:
    """The parameters the derivation does not step that no dead or redundant finding names (`Derivation.unstepped`;
    e.g. a router before normalised top-1 weights: the loss is invariant to it only locally, a finite move
    re-selects). Where liveness did not run (``ran``), one the loss ignores whatever its values is redundant
    (`onset.invariant_params`, ``every``), not dead."""
    from .onset import invariant_params
    finite = frozenset() if ran else invariant_params(derivation.source, finite=True, every=True)
    return [Finding("redundant" if name in finite else "dead", (name,),
                    "the derivation does not step it: " + "; ".join(s.name for s in why),
                    "no optimizer step: it keeps its init",
                    "remove it" if name in finite else
                    "freeze it (it moves the loss where the stated reasons fail: removing it changes the model)",
                    why)
            for name, why in sorted(derivation.unstepped.items()) if name not in named]


def _residue(name, graph, optimizer, rules, geometry) -> str:
    """What a cancellation's rounding residue in ``name``'s gradient becomes under ``optimizer``'s update."""
    if rules[name].lr is None:
        return "nothing: the parameter has no optimizer step (frozen, or not stepped by the derivation)"
    if optimizer.gradient_linear(graph.params[name], geometry[name]):
        return "a ~u lr step under this optimizer"
    if rules[name].eps is None:
        return "a full-size step (`exact cancellation`: the update is not linear in the gradient)"
    return ("a step ~lr residue / eps (`exact cancellation`: the update is not linear in the gradient), a full-size one "
            "only where eps is below the residue (~u times the terms)")


def _conflicts(derivation) -> list[Finding]:
    rays: dict[str, list[str]] = {}
    for ray, conflict in derivation.desiderata_conflicts.items():
        rays.setdefault(str(conflict), []).append(ray)
    return [Finding("conflict", (), reason, f"on the rays {'; '.join(found)}",
                    "change the structure (a multiplier, a norm or the depth scaling) so that stability and the stated "
                    "desiderata agree, or drop a desideratum (`Assumptions.desiderata`)")
            for reason, found in rays.items()]


def _vanishing(graph, derivation, nearest=None) -> list[Finding]:
    nearest = nearest or NearestParams(graph)
    found = []
    for read, ray in derivation.regimes().items():
        if ray in (None, "unknown"):
            continue
        params = (read.tensor,) if read.parameter else nearest(read.tensor)
        if read.ratio:      # a diagnostic: the tensor's init part against its trained part (e.g. head collapse)
            reason = f"{read.kind} {read.op!r} reads its {read.what} {read.tensor!r} below its trained scale"
            fix = (f"a diagnostic, not a failure: training dominates the init part of {read.tensor!r}; grow the axes "
                   "that keep it Theta(1) along with this ray if that regime is unwanted")
        else:
            reason = f"{read.kind} {read.op!r} reads its {read.what} {read.tensor!r} below its own O(1) scale"
            fix = (f"keep {read.tensor!r} Theta(1) where {read.op!r} reads it: a norm or a derived multiplier "
                   "(graph.scale) in front of it")
        found.append(Finding("vanishing", params, reason,
                             f"the read is {derivation._read(read)}, vanishing on the ray {ray_label(ray)}", fix))
    return found


def _fading(graph, derivation) -> list[Finding]:
    """Stream updates whose L blocks' writes, the larger of their sums at init and per step (`Primitive.depth_share`),
    vanish against the stream's trained scale on some ray, relative to the engine's per-block exponents. The trained
    share is the one that counts: at the derived alpha = 1 the init sum vanishes by design. Where the init sum is not
    derived and the change sum alone vanishes, the update is reported unchecked."""
    found, block = [], blocks(graph)
    for op in graph.ops:
        if op.stream_role != "update":
            continue
        start = graph.stream_of(op.output).producer
        out, name = op.output.name, start.output.name
        share = of(op).depth_share(op, derivation)
        sums = [s for s in (share.init, share.change) if s is not None]
        if not sums and not share.writes:
            continue                    # a map without parameters: its blocks write nothing of their own
        summed = mono_max(sums) - derivation.trained(out) if sums else None
        ray = None if summed is None else witness(ONE, summed)
        if summed is not None and ray is None:
            continue
        depth = of(start).stream_depth(start)
        forward, delta = derivation.forward, derivation.delta
        step_sum = "no change per step" if share.change is None else \
            f"{share.change - delta[out]} per step ({share.change_reading})"
        if share.init is None:
            found.append(Finding(
                "unchecked", (), f"the blocks' share of stream {name!r} at {out!r}: the init sum is {share.init_reading}",
                "blocks' share of the stream not checked: summed over the blocks " + (
                    step_sum if summed is None else
                    f"{step_sum}: {summed} of the trained stream, vanishing on the ray {ray_label(ray)}"),
                f"none in the model; the engine needs an init depth sum for {op.kind} (`Primitive.depth_share`)"))
            continue
        step = "no change" if share.each_change is None else str(share.each_change - delta[out])
        within = {id(o) for o in block[name].ops}
        params = solve.upstream_params(list(share.writes), within) - solve.upstream_params([share.stream], within)
        writing = ", ".join(repr(t.name) for t in share.writes)
        found.append(Finding(
            "fading", tuple(sorted(params)),
            f"the {depth} blocks of {op.kind} {out!r} (writing {writing}) vanish from the trained stream {name!r}",
            f"per block {share.each - forward[out]} of the stream at init and {step} per step; "
            f"summed over the {depth} blocks {share.init - forward[out]} at init ({share.init_reading}) and "
            f"{step_sum}: {summed} of the trained stream, vanishing on the ray {ray_label(ray)}", _fading_fix(op, depth)))
    return found


def _fading_fix(op, depth) -> str:
    out = op.output.name
    if not op.has_factor:
        return (f"nothing in {op.kind} {out!r} scales its writes: keep what it writes at the stream's scale (let the "
                "engine derive the multipliers upstream of it, scale=None)")
    if op.factor is not None:
        return (f"let the engine derive the factor of {out!r} (scale=None), or fix one at which each block's change is "
                f"Theta(1/{depth}) of the stream's (the depth budget)")
    return (f"the factor of {out!r} is free: use the value derive gives it; at that value the fading is structural "
            "(something else sets the stream's trained scale)")


def _lazy(graph, derivation, nearest=None) -> list[Finding]:
    """Distinguish a proved shortfall from a missing or insufficient witness."""
    derivation._require_comparison_point()
    nearest = nearest or NearestParams(graph)
    derivation._structure()
    by_change, open_changes = {}, {}
    for tensor in derivation._learning():
        name = tensor.name
        if derivation.delta[name] is None:
            continue
        if short := next(derivation._change_shortages(name), None):
            by_change.setdefault(short, []).append(name)
            continue
        # A wholly unwitnessed member not compared as attained remains a premise. A partial witness,
        # or the absence of a witness on an actual attained comparison, is a lint finding.
        if (name not in derivation.attained_compared
                and all(w is None for _, _, w, _ in derivation._change_bounds(name))):
            continue
        for short in derivation._change_shortages(name, attained=True):
            open_changes.setdefault(short, []).append(name)
            if short[1] is None and short[0] == "total":
                break
    found = []
    for (part, change, gain), tensors in by_change.items():
        total = part == "total"
        what = "per-step change" if total else "budgeted own update"
        scale = f"changes like {change} per step" if total else f"own update {change} per step with budget {gain}"
        found.append(Finding("lazy", nearest(*tensors),
                             f"{', '.join(sorted(tensors))} do not learn: their {what} is below their scale "
                             "(init, at most 1)", scale,
                             "let the engine derive the fixed multipliers on their path (graph.scale, a residual's "
                             "scale=None) so the desiderata can raise their change, or accept the lazy regime"))
    for (part, change, gain), tensors in open_changes.items():
        what = "no part of their per-step change is attained" if change is None and part == "total" else (
            f"the attained {part} change does not reach their scale")
        scaling = "no attained change per step" if change is None else f"attained change {change} per step"
        if gain != ONE:
            scaling += f" with budget {gain}"
        found.append(Finding("undetermined", nearest(*tensors),
                             f"{', '.join(sorted(tensors))} are not shown to learn: {what}", scaling,
                             "the comparison is open; check the stated change assumptions"))
    return found


def _gauges(graph, optimizer, derivation, rules, dead: set[str]) -> list[Finding]:
    return [Finding("gauge", gauge.params, _invariance(gauge), _drift(gauge, optimizer, derivation),
                    _gauge_fix(gauge, rules)) for gauge in gauges(graph, optimizer, ignored=dead)]


def _placements(derivation, optimizer, dead: set[str]) -> list[Finding]:
    """Fixed multipliers whose difference from the derived ones the rules carry (`rescaling.placements`); where the
    analysis cannot tell, an unchecked finding (also for the held-use choices it could not decide beside placements
    found)."""
    found = placements(derivation, optimizer, ignored=dead)
    refused = [Finding("unchecked", (), f"multiplier placements: {no.reason}", "placements not checked",
                       "none in the model") for no in ([found] if isinstance(found, NoPlacement) else found.undecided)
               if not no.decided]
    if isinstance(found, NoPlacement):
        return refused
    return refused + [Finding(
        "gauge", tuple(sorted(placement.moved)),
        "fixed multipliers " + ", ".join(f"{name!r} = {fixed} (derived {derived})"
                                         for name, (fixed, derived) in placement.sites.items())
        + " carried by " + ", ".join(f"{p} by {m}" for p, m in placement.moved.items()) + ", rules included",
        "an exact rescaling: the derived multipliers' dynamics" + "".join(
            f"; returned {t!r} rescaled by {m}" for t, m in placement.returned.items()),
        "none needed; or derive the multipliers (`free=` on a tied use; else pass the derived multiplier as the op's "
        "own scale)", placement.stated)
        for placement in found.placements]


# `rescaling.Gauge.scopes`; a stream direction under normed reads: a branch-output scale lambda is a start scale 1 / lambda
SCOPES = {LAYER: " [in each layer]",
          STREAM: " [moves the stream: the (init, lr) base constants of its start and of its writes are one degree of "
                  "freedom; under normed reads L^-alpha on the writes is L^+alpha on the start]", None: ""}


def _invariance(gauge) -> str:
    """The directions, one per entry: each with its scope."""
    directions = [", ".join(f"{p} by c" + ("" if k == 1 else f"^{k}") for p, k in vector.items()) + SCOPES[scope]
                  for vector, scope in zip(gauge.basis, gauge.scopes)]
    text = ("the loss is invariant to rescaling " + directions[0] if len(directions) == 1 else
            f"the loss is invariant to {len(directions)} independent rescalings: " +
            "; ".join(f"({i}) {d}" for i, d in enumerate(directions, 1)))
    return text + (f" (resting on: {', '.join(s.name for s in gauge.stated)})" if gauge.stated else "")


def _drift(gauge, optimizer, derivation) -> str:
    """What holds of Q_v = sum_p v_p ||theta_p||^2 / eta_p: gradient flow (theta_p -= eta_p g_p, the `Identity`
    transform) conserves it and a momentum-free gradient step moves it by exactly sum_p v_p eta_p ||g_p||^2 (its cross
    term vanishes); any other update has no such identity, only the first-order bound from the relative update
    mu - sigma. Nothing restores Q."""
    from .calculus import Identity
    results = [derivation.params[p] for p in gauge.params]
    flow = all(isinstance(optimizer.transform_for(r.param, r.geometry), Identity) for r in results)
    text = ("sum_p v_p ||theta_p||^2 / eta_p (eta_p its lr) is " + (
        "conserved by gradient flow, restored by nothing: it drifts with the steps" if flow else
        "not conserved by this update (it is not gradient flow), restored by nothing: it drifts with the steps"))
    ratios = [r.mu - r.sigma for r in results if r.sigma is not None]
    if ratios:
        step = mono_max(ratios)
        text += f", each moving it by O({step}) relative to the init scale"
        if flow:
            text += (f" (O({step * 2}) without momentum, beta1 = 0: a gradient step moves it by exactly "
                     "sum_p v_p eta_p ||g_p||^2, its cross term vanishes)")
    zero = [r.param.name for r in results if r.sigma is None]
    start = "starts" if len(zero) == 1 else "start"
    return text + (f"; {', '.join(zero)} {start} at zero: no init scale to measure it against" if zero else "")


def _gauge_fix(gauge, rules) -> str:
    missing = [p for p in gauge.params
               if rules[p].weight_decay is None or isinstance(rules[p].weight_decay, Undetermined)]
    return ("weight decay on each (the rules' weight_decay, base > 0), or a fixed-radius manifold (`Sphere`, an "
            "`Assignment`)" + (f"; the rules derive no weight decay for {', '.join(missing)}" if missing else ""))


def _starved(graph, rules, training) -> list[Finding]:
    """Trainable parameters whose data exposure (`Rule.exposure`) vanishes on some ray: ``starved`` where the rules do
    not follow it (no ``training``, or a schedule that leaves the parameter's lr, eps or weight decay undetermined), the
    informational ``exposure`` where the resolved schedule reads it. A constant exposure below 1 is silent: the rules
    carry it as an O(1) constant. A mixed exposure's uses sum to the largest candidate's order on every ray."""
    from .primitives.route import support_stated
    groups: dict = {}
    for name, rule in rules.items():
        if rule.lr is not None and (isinstance(rule.exposure, MixedExposure)
                                    or not isinstance(rule.exposure, Undetermined)):     # stepped, data known
            open_ = tuple(f for f in SCHEDULED if isinstance(getattr(rule, f), Undetermined))
            groups.setdefault((rule.exposure, training is not None and not open_, open_), []).append(name)
    found = []
    for (exposure, follows, open_), names in groups.items():
        scale = (mono_max(e.scale for e in exposure.exposures) if isinstance(exposure, MixedExposure)
                 else exposure.scale)
        ray = witness(ONE, scale)
        if ray is None:
            continue
        stated = tuple({a.name: a for op in graph.ops if op.param is not None and op.param.name in names
                        for a in support_stated(op)}.values())
        falls = (f"their uses' summed data exposure falls as {scale}" if isinstance(exposure, MixedExposure) else
                 f"their data exposure E = {exposure.constant} at the base sizes falls as {scale}")
        axes = ", ".join(repr(axis) for axis in sorted(scale.axes))
        if follows:
            found.append(Finding(
                "exposure", tuple(sorted(names)), f"{falls}: fine-grained sparsity, by design, often beneficial",
                f"the batch and duration rules read B*E and D*E, vanishing on the ray {ray_label(ray)}. "
                "On the matched noise-dominated family with fixed displacement and token noise, exposure leaves "
                "lr unchanged in the rule's gradient units",
                "none needed; more total tokens (D*E per member) may be needed if per-member sample efficiency matters",
                stated))
            continue
        why = ("without `training=` they hold at fixed batch and tokens" if training is None else
               f"`training=` leaves their {', '.join(open_)} undetermined")
        found.append(Finding(
            "starved", tuple(sorted(names)),
            f"{falls}, and these rules do not follow it: {why}, E entering only the derived gradient sizes",
            f"each member's batch B*E and tokens D*E vanish on the ray {ray_label(ray)}; "
            + ("lr, eps and weight decay keep their fixed-B, D values" if training is None else
               f"their {', '.join(open_)} have no value there"),
            (f"pass `training=` (e.g. `TrainingScale.noise_dominated({axes}, duration_exponent=...)`, the exposure's "
             "axes) so `sde.schedule` reads B*E and D*E" if training is None else
             "state what the schedule needs (the `undetermined` findings name it) so `sde.schedule` reads B*E and D*E")
            + "; or keep E fixed (grow the number selected with the group)",
            stated))
    return found


def _finite_width(graph, derivation, ratios) -> list[Finding]:
    """Sign-like reads whose hard-count coherence crossover (`SignAction`) may lie past the base or the joint target
    (every axis in ``ratios`` scaled at once) in fan-in: before the meeting the derived lr exponent does not hold.
    Silent without a target (``ratios`` empty: `lint`'s ``scale`` unset), even where the base end alone would report;
    a target whose every ratio is 1 reports the base ends. A meeting whose counts (its P_eff bound) move along another
    scaled axis is placed at the base only: the target end is then at most "may". A law's meeting is placed at the
    build its counts were read at (`Crossover.held`): an end at another build is unplaced, at most "may" too."""
    if not ratios:
        return []
    reads = {}
    for c in dict.fromkeys(c for cs in derivation.crossovers.values() for c in cs):
        op = graph.tensors[c.tensor].producer
        count = None if op is None or op.param is None else fan_in(op, graph)
        rate = None if count is None else count.size.at({c.axis: 1})
        not_a_sign_read = c.claim != SignAction.claim or c.holds != "above" or c.regime == "past step one"
        if not_a_sign_read or not rate:      # rate 0: a fixed fan-in never meets it; an omitted axis is at its base
            continue
        # the meeting is surely after r below `low`, may be after it up to `high`; a hard count only bounds it above
        low = 0 if c.crossover is None or c.conservative and c.span is None else c.crossover
        high = math.inf if c.crossover is None else c.crossover
        if c.span:
            low, high = c.span
        # the meeting is read in fan-in terms, at the target over every axis: only its other counts can move it (the
        # claim's fan-in count is `fan_in`'s, of the same size); a law's build decides the axes it names
        held = dict(c.held)
        moved = {a for b in c.located_by if b.size != count.size for a in b.size.axes
                 if a not in held and ratios.get(a, 1) != 1 and a != c.axis}
        off = ({"base"} if any(r != 1 for r in held.values()) else set()) | (
            {"target"} if any(ratios.get(a, 1) != r for a, r in held.items()) else set())
        read = reads.setdefault(c.tensor, (op, count, [], set(), set()))
        read[2].append((c, count.base * low ** rate, count.base * high ** rate))
        read[3].update(moved)
        read[4].update(off)
    found = []
    for op, count, meetings, moved, off in reads.values():
        target = count.base * math.exp(count.size.at({a: math.log(r) for a, r in ratios.items()}))
        low, high = min(m[1] for m in meetings), max(m[2] for m in meetings)
        ends = {"base": count.base, "target": target}
        unplaced = off | ({"target"} if moved else set())       # never cleared, never surely before
        sure = [end for end, n in ends.items() if n < low and end not in unplaced]
        maybe = [end for end, n in ends.items() if end in unplaced or low <= n < high]
        if sure or maybe:
            scaled = ", ".join(f"{a} {ratios.get(a, 1):g}x" for a in sorted(count.size.axes))
            found.append(_finite_width_finding(op.param.name, count, meetings, target, scaled, sure, maybe, moved,
                                               off))
    return found


def _finite_width_finding(param: str, count, meetings, target: float, scaled: str, sure: list[str],
                          maybe: list[str], moved: set[str], off: set[str]) -> Finding:
    """One read's finding: ``sure`` names the ends (base, target) that lie before the meeting, ``maybe`` those that
    may; ``meetings`` its (crossover, fan-in low, fan-in high) per scaled axis, whose span is the band; ``moved`` the
    other scaled axes its counts move along; ``off`` the ends not at the build its law's meeting was read at."""
    c = meetings[0][0]
    built = ", ".join(sorted({f"{a} {r:g}x" for m in meetings for a, r in m[0].held}))
    axes = ", ".join(m[0].axis for m in meetings)
    bound = (f", at most: P_eff <= {next(b for b in c.base if b.input == SignAction.reads).base:g}"
             if c.conservative and c.span is None else
             f", between {c.span[0]:.3g}x and {c.span[1]:.3g}x" if c.span and c.span[0] < c.span[1] else "")
    ends = sorted({m[2] for m in meetings})
    if any(m[0].crossover is None for m in meetings):
        meeting = "from an undetermined fan-in"
    elif len(ends) > 1:
        meeting = f"from fan-in between {ends[0]:.4g} and {ends[-1]:.4g} (the band of the per-axis meetings along {axes})"
    else:
        meeting = (f"from fan-in ~{ends[0]:.4g} ({c.crossover:.3g}x the base {c.axis}{bound}"
                   + (", the constants read at 1" if c.unit else "") + ")")
    step_one = "; a conditional step-one prediction: it moves no exponent or coefficient" if c.span else ""
    where = "" if c.tensor == param else f" ({c.tensor})"
    verdict = []
    if sure:
        verdict.append(f"the {' and the '.join(sure)} {'lie' if len(sure) > 1 else 'lies'} before it")
    if maybe:
        verdict.append(f"the {' and the '.join(maybe)} may lie before it")
    return Finding(
        "finite_width", (param,),
        f"{param} lr{where}: its update's coherent term overtakes its own term {meeting}; "
        f"fan-in {count.base:g} at the base and {target:g} at the target ({scaled} the base): "
        f"{' and '.join(verdict)}" + (f" (its counts move along {', '.join(sorted(moved))} too: the meeting is placed "
                                      "at the base only)" if moved else "")
        + (f" (its meeting was read at {built}, not at the {' or the '.join(sorted(off))}'s build: unplaced there)"
           if off else ""),
        f"the derived lr exponent in {axes} holds from the meeting on; before it the step is a finite-size "
        f"departure from it{step_one}",
        "tune the base at or past the meeting (base fan-in at least the meeting's); or declare the input law "
        "(`finite_width.declare`, its P_eff and damping) and pass it as derivation= to place the meeting exactly"
        + (" (the hard count only bounds it)" if c.conservative and c.span is None else ""), c.under)


def _seeded(derivation, optimizer, rules) -> list[Finding]:
    from .seeded import escape_scaling, symmetric_pairs
    found = []
    for left, right, axis in symmetric_pairs(derivation):
        # the base weight decay is the user's constant: where only the decay leaves lambda undetermined, say both
        try:
            when = _escape(escape_scaling(derivation, optimizer, left, right, rules, decayed=False))
            try:
                when = _escape(escape_scaling(derivation, optimizer, left, right, rules))
            except DerivationError as error:
                when = f"at base weight decay 0 {when}; under a nonzero one undetermined ({error})"
        except DerivationError as error:
            when = f"escape time undetermined ({error})"
        found.append(Finding("seeded", (left, right), f"a symmetric pair saddle along the copies {axis!r}: "
                             "exact arithmetic, or one permutation-equivariant summation order, never leaves it; "
                             "reordered reductions (atomics) and stochastic rounding seed its escape where it is "
                             "unstable (`seeded`, `assumptions.EXACT_COPIES`)", when,
                             f"break the copies' symmetry at init (distinct slices of {right} along {axis!r}), or "
                             "accept a rounding-timed escape"))
    return found


def _escape(scaling) -> str:
    decay = "" if scaling.decay is None else f", decay lr wd ~ {scaling.decay}"
    curvature = "" if scaling.curvature is None else f", path curvature ~ {scaling.curvature}"
    return (f"escapes after ln(c / s) / lambda steps, lambda ~ {scaling.growth} (heavy ball: coupling x ~ "
            f"{scaling.coupling}{curvature}, 1 - beta1 ~ {scaling.momentum}{decay}), seed s ~ u {scaling.seed} (u the "
            f"unit roundoff); assumes {', '.join(item.name for item in scaling.stated)}")


def _order_choices(derivation) -> list[Finding]:
    """The tie-break statements of `solve._order_choices`: a selection (its own kind) or an order not checked, each
    naming the parameters it rests on. A symmetric point is omitted: the automorphism makes the equal rules the
    canonical choice, not a model defect; an exchange midpoint is an exact rescaling, so nothing is chosen."""
    kinds = {solve.ORDER_SELECTION: "selection", solve.ORDER_UNCHECKED: "unchecked"}
    scaling = {solve.ORDER_SELECTION: "the rules hold at the walk's order; another order gives other rules",
               solve.ORDER_UNCHECKED: "whether the order changes the rules is not checked"}
    fix = {solve.ORDER_SELECTION: "break the tie in the structure (distinct depths or scales for the members), or "
                                  "accept the stated selection",
           solve.ORDER_UNCHECKED: "none in the model; raise the budget (`solve.MAX_ORDERS`) or accept it"}
    by_statement: dict = {}
    for name, items in derivation.param_stated.items():
        for item in items:
            if item.name in kinds:
                by_statement.setdefault(item, []).append(name)
    return [Finding(kinds[item.name], tuple(sorted(names)), item.line, scaling[item.name],
                    fix[item.name], (item,)) for item, names in by_statement.items()]


def _undetermined(rules) -> list[Finding]:
    by_reason: dict[tuple[str, str], list[str]] = {}
    for name, rule in rules.items():
        for f in fields(rule):
            value = getattr(rule, f.name)
            if isinstance(value, Undetermined):
                by_reason.setdefault((f.name, value.reason), []).append(name)
    return [Finding("undetermined", tuple(sorted(names)), f"{coefficient}: {reason}", "not determined by the theory",
                    "state the assumption the reason names (`Assumptions`, `TrainingScale`)")
            for (coefficient, reason), names in by_reason.items()]


def _conformance(rules) -> list[Finding]:
    """The parameters whose coefficients executed conformance checks fail (`verification.failed`)."""
    failed = sorted(name for name, rule in rules.items()
                    if any(v.level is Level.CONFORMANCE_FAILED for v in rule.verification.values()))
    misses = tuple(dict.fromkeys(m for rule in rules.values() for v in rule.verification.values() for m in v.misses))
    return [Finding("conformance", tuple(failed), "; ".join(misses), "the executed coefficients miss their derived "
                    "scaling", "diagnose the miss, then fix the rule or list it (tests/known_misses.py)")] if failed         else []


ONE_SIDED_SCALING = {       # the clause each gradient-read coefficient adds to a one-sided finding's scaling
    "lr": "a gradient-scaled lr is off by the shortfall", "weight_decay": "the decay derived from that lr (or coupled "
    "to the gradient) is off with it", "eps": "eps is above the gradient it tracks"}


def _one_sided(derivation, optimizer) -> list[Finding]:
    """Parameters whose gradient is only an upper bound (`Derivation.unattained_grads`), grouped by the coefficients
    read from it (`solve.gradient_coefficients`), naming the cut backward edges (`Derivation.unattained_cuts`) on their
    paths to the loss."""
    d = derivation
    geometry = {n: r.geometry for n, r in d.params.items()}
    groups: dict[tuple, list[str]] = {}
    for name in sorted(d.unattained_grads[0]):
        if coefficients := solve.gradient_coefficients(d, optimizer, geometry, name):
            groups.setdefault(coefficients, []).append(name)
    ops = {op.output.name: op for op in d.graph.ops}
    to_loss = set(d.graph.loss_inputs)
    for op in reversed(d.graph.ops):
        if op.output in to_loss:
            to_loss.update(op.inputs)
    found = []
    for coefficients, names in groups.items():
        cuts = sorted({f"{ops[o].kind} {o!r}" for o, i in d.unattained_cuts
                       if ops[o].output in to_loss and set(names) & solve.upstream_params([ops[o].inputs[i]])})
        where = (f"cut at {', '.join(cuts)}" if cuts else
                 "no single cut edge: the attained paths are of lower order than the bounded ones")
        stated = next((s for n in names for s in d.param_stated.get(n, ()) if s.name == ONE_SIDED), None)
        found.append(Finding(
            "one_sided", tuple(names),
            f"no attained backward path reaches their gradients' order ({where}): the gradient is an upper bound and "
            f"their {', '.join(coefficients)} are read from it",
            "where a gradient falls below its bound (a reading along an axis may be no bound at all), "
            + ", ".join(ONE_SIDED_SCALING[c] for c in coefficients),
            "none needed where the bound is attained (a coordinate check of these gradients, `validate`, shows it); "
            "else make the path's backward attained at the cut: an op whose claim is a lower bound there "
            "(`claims.attainment`), or a nonzero init for a zero-init weight on it",
            (stated or one_sided_gradient_coefficients(dict.fromkeys(names, coefficients)),)))
    return found


def _rank_saturated(limit) -> list[Finding]:
    """The bases of a limit run (`tp.program.Trace`) that span all their side's particles, so its rows reading them are
    refused (`tp.program.SATURATED`); a property of the run's particle count, not of the model."""
    from .tp.program import SATURATED
    if limit is None:
        return []

    def refused(matrix):
        steps = [k[1] for k, r in limit.refused.items() if f"{matrix}: {SATURATED}" in r]
        return (f"the run refused {len(steps)} rows reading {matrix}, from step {min(steps)}" if steps else
                f"the run refused no row reading {matrix} yet")

    return [Finding(
        "rank_saturation", (s.param,),
        f"the limit run's {s.basis} basis of {s.matrix} ({s.side}) holds rank {s.rank}, all {s.particles} particles of "
        f"that side, by step {s.step}: the side's Z-dot regressions fit any input in-sample (`program.SATURATED`)",
        f"{refused(s.matrix)} (its saturated bases' rows are refused, not checked)",
        "increase virtual" if limit.saturated is not None else
        f"rerun the limit with virtual >= {s.clearing}: its particles then exceed the {s.bound} columns the run could "
        "span")
        for s in limit.rank_saturated.values()]


def _size_scalars(model, graph, nearest=None) -> list[Finding]:
    """A trace's `Traced.unscaled`."""
    nearest = nearest or NearestParams(graph)
    found = []
    for u in () if isinstance(model, Graph) else model.unscaled:
        law = " * ".join(f"{axis}^{e}" for axis, e in u.law.exponents.items())
        values = ", ".join(map(repr, u.law.values))
        found.append(Finding(
            "size_scalar", nearest(*u.tensors),
            f"the forward reads {u.where} = {values} over the probe builds, a power law {law}, but the graph holds "
            f"{u.law.values[0]!r} at every size",
            "the derivation holds the base value while the forward (and setup's target check) follows the law: off "
            "the base, the coefficients are for a different function",
            "hold it fixed across builds (e.g. a constant eps or slope), or write its size dependence as an operation "
            "the trace reads in every build (a multiplier on a tensor)"))
    return found


def _not_maximal(derivation) -> list[Finding]:
    return [Finding("not_maximal", issue.params, str(issue),
                    "held below their maximum, they change less, at init or per step, than the theory allows",
                    issue.fix)
            for issue in derivation.issues if isinstance(issue, NotMaximal)]


def _not_derived(derivation) -> list[Finding]:
    return [Finding("undetermined", issue.params, str(issue), "not determined by the theory",
                    "change the structure the reason names, or treat these parameters' coefficients as not derived")
            for issue in derivation.issues if isinstance(issue, NotDerived)]
