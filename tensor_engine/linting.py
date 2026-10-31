"""Architecture lint: what the engine derives about a model, as ranked findings (`lint`).

Sources, most severe first: a graph liveness could not execute, parameters (or slices of them) that never reach the
loss (`liveness`; a traced module's parameters its forward never reads), desiderata that
stability makes infeasible (`Derivation.unmet()["conflict"]`), reads that vanish along a ray (`Derivation.regimes`: the
degenerate reads and the diagnostic ones, e.g. head collapse), residual blocks that together vanish from the trained
stream (`_fading`), tensors that do not learn (`Derivation.lazy`), and coefficients the theory leaves undetermined
(`parameterize`).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from .assumptions import Assumptions, Coherence
from .calculus import ADAM
from .exponents import ONE, mono_max, ray_label, witness
from .primitives.residual import Residual
from .roles import blocks
from .rules import aligned_gain, stream_depth_tied
from .sde import Undetermined

KINDS = ("unchecked", "dead", "conflict", "vanishing", "fading", "lazy", "undetermined")      # by severity


@dataclass(frozen=True)
class Finding:
    kind: str                       # one of `KINDS`
    params: tuple[str, ...]         # the affected parameters
    reason: str                     # the structural reason
    scaling: str                    # how it behaves along the scaling axes
    fix: str                        # the design change that removes it

    def __str__(self) -> str:
        return (f"[{self.kind}] {', '.join(self.params) or '-'}: {self.reason}; scaling: {self.scaling}; "
                f"fix: {self.fix}")


def lint(model, optimizer=ADAM, assumptions: Assumptions = Assumptions(), training=None, sizes=None,
         seq: int | None = None, derivation=None) -> list[Finding]:
    """Ranked findings for ``model`` (a `Graph`, or a `Traced` from `trace`) under ``optimizer`` (``derivation``: its
    `derive_for` result under that optimizer if already at hand, which ``assumptions`` then do not change; else
    derived here with them). Liveness runs the graph once at
    small executed sizes (`liveness.executed`: a trace's base sizes, else every dim 4, ``sizes`` per-dim overrides,
    which a hand-built graph with reshapes needs; ``seq`` positions; two blocks per stream); its dead findings hold at
    those sizes."""
    from .parameterize import parameterize
    from .solve import derive_for
    graph = getattr(model, "graph", model)
    sizes = {**getattr(model, "base_sizes", {}), **(sizes or {})}
    if derivation is None:
        derivation = derive_for(graph, optimizer, assumptions)
    elif derivation.graph is not graph:
        raise ValueError("lint: the derivation is of another graph")
    rules = parameterize(derivation, optimizer, training=training)
    found = [*_unused(model), *_dead(graph, sizes, seq), *_conflicts(derivation), *_vanishing(graph, derivation),
             *_fading(graph, derivation), *_lazy(graph, derivation), *_undetermined(rules)]
    return sorted(found, key=lambda f: (KINDS.index(f.kind), f.params, f.reason))


FIXES = {       # `liveness.Cut.kind` -> the design change that removes it
    "blocks": "let {op} pass a gradient, or give what feeds it an objective of its own (or remove it)",
    "drops": "make {op} read the entries it drops, or remove the part that only feeds them",
    "unread": "read {op}'s output, or remove what only it feeds",
    "detached": "remove the detach at {op}, or freeze the parameter",
    "parameter": "remove what {op} never reads of it (where it reads none: the parameter at that use)",
    "invariant": "remove it: the loss is invariant to it whatever its value"}


def _unused(model) -> list[Finding]:
    return [Finding("dead", (name,), "the traced forward never reads it", "no gradient at all",
                    "remove it, or use it in forward") for name in getattr(model, "unused", ())]


def _dead(graph, sizes, seq: int | None) -> list[Finding]:
    from .liveness import Unexecuted, executed, liveness, ranges
    model, inputs = executed(graph, sizes, seq=seq)
    try:
        live = liveness(model, inputs=inputs)
    except Unexecuted as error:
        return [Finding("unchecked", (), f"liveness: {error}", "dead parameters not checked",
                        "pass sizes= consistent with its reshapes (a trace records them); else the op that follows "
                        "fails to execute")]
    layers: dict[str, dict[int, str]] = {}          # parameter -> layer -> what of its copy is dead
    reasons: dict[str, set] = {}
    copies: dict[str, int] = {}
    for key, mask in live.params.items():
        name, layer = key.rsplit("__", 1)
        copies[name] = copies.get(name, 0) + 1
        if mask.all():
            continue
        slices = "; ".join(f"{dim} {ranges(idx)}" for dim, idx in live.dead_slices(key).items())
        layers.setdefault(name, {})[int(layer)] = ("all of it" if not mask.any() else
                                                   slices or f"{int((~mask).sum())} of {mask.numel()} entries")
        reasons.setdefault(name, set()).update(live.reasons[key])
    found = []
    for name, dead in layers.items():
        where = (next(iter(dead.values())) if copies[name] == 1 else
                 ", ".join(f"layer {layer}: {what}" for layer, what in sorted(dead.items())))
        cuts = sorted(reasons[name], key=str)
        fix = "; ".join(dict.fromkeys(FIXES[cut.kind].format(op=cut.op) for cut in cuts))
        found.append(Finding("dead", (name,), f"never reaches the loss ({where}): {'; '.join(map(str, cuts))}",
                             "an exact zero gradient by structure at the executed sizes", fix))
    return found


def _conflicts(derivation) -> list[Finding]:
    rays: dict[str, list[str]] = {}
    for ray, reason in derivation.unmet().get("conflict", {}).items():
        rays.setdefault(reason, []).append(ray)
    return [Finding("conflict", (), reason, f"on the rays {'; '.join(found)}",
                    "change the structure (a multiplier, a norm or the depth scaling) so that stability and the stated "
                    "desiderata agree, or drop a desideratum (`Assumptions.desiderata`)")
            for reason, found in rays.items()]


def _vanishing(graph, derivation) -> list[Finding]:
    found = []
    for read, ray in derivation.regimes().items():
        if ray in (None, "unknown"):
            continue
        params = (read.tensor,) if read.parameter else _upstream_params(graph, read.tensor)
        if read.ratio:      # a diagnostic: the tensor's init part against its trained part (e.g. head collapse)
            reason = f"{read.kind} {read.op!r} reads its {read.what} {read.tensor!r} below its trained scale"
            fix = (f"a diagnostic, not a failure: training dominates the init part of {read.tensor!r}; grow the axes "
                   "that keep it Theta(1) along with this ray if that regime is unwanted")
        else:
            reason = f"{read.kind} {read.op!r} reads its {read.what} {read.tensor!r} below its own O(1) scale"
            fix = (f"keep {read.tensor!r} Theta(1) where {read.op!r} reads it: a norm or a derived multiplier "
                   "(graph.scale) in front of it")
        found.append(Finding("vanishing", params, reason,
                             f"the read is {read.scale(derivation)}, vanishing on the ray {ray_label(ray)}", fix))
    return found


def _fading(graph, derivation) -> list[Finding]:
    """Residual adds whose L blocks together vanish from the trained stream, on any ray. A block writes factor *
    branch, a share factor + branch - stream at init (forward) and per step (change). The L blocks sum as the
    residual's rules sum them: at init as a CLT sum (claims.RESIDUAL_FORWARD; coherent if depth-tied), per step
    coherently: exact for their own updates (`rules.depth_coherence`), the Cauchy-Schwarz bound
    (claims.RESIDUAL_DEPTH_SUMS (2)) for the part propagated from the stream, which the derivation does not split off,
    so no finding rests on the independence reading. Only the trained share counts: at the derived alpha = 1 the init
    share vanishes by design while the updates make up the stream. Normalised (nGPT) residuals are not checked: their
    rule renormalises each block and derives no depth sum of the writes (claims.NORMALIZED_RESIDUAL_FORWARD)."""
    found, block = [], blocks(graph)
    forward, delta = derivation.forward, derivation.delta
    for op in graph.ops:
        if op.kind != Residual.kind or op.attrs["normalized"]:
            continue
        branch, out, depth = op.inputs[1].name, op.output.name, op.attrs["depth"]
        factor = op.factor if op.factor is not None else derivation.factors[out]
        tied = stream_depth_tied(op, derivation.assumptions)
        init_sum = factor + forward[branch] + aligned_gain(depth, Coherence.ALIGNED if tied else Coherence.INDEPENDENT)
        sums, step, step_sum = [init_sum], "no change", "no change"
        if delta[branch] is not None:
            sums.append(factor + delta[branch] + aligned_gain(depth, Coherence.ALIGNED))
            step, step_sum = str(factor + delta[branch] - delta[out]), f"at most {sums[1] - delta[out]}"
        share = mono_max(sums) - derivation.trained(out)
        ray = witness(ONE, share)
        if ray is None:
            continue
        name = graph.stream_of(op.output).name
        found.append(Finding(
            "fading", _branch_params(op, block[name]),
            f"the {depth} blocks of residual {out!r} (branch {branch!r}) vanish from the trained stream {name!r}",
            f"per block {factor + forward[branch] - forward[out]} of the stream at init and {step} per step; summed "
            f"over the {depth} blocks {init_sum - forward[out]} at init and {step_sum} per step: at most {share} of "
            f"the trained stream, vanishing on the ray {ray_label(ray)}",
            f"let the engine derive the factor of {out!r} (scale=None in Graph.residual), or fix one at which each "
            f"block's change is Theta(1/{depth}) of the stream's (the depth budget)"))
    return found


def _branch_params(op, block) -> tuple[str, ...]:
    """The parameters of the ops of the repeated ``block`` that feed ``op``'s branch but not the stream it updates."""
    inside = {id(o) for o in block.ops}
    stream = _producers(op.inputs[0])
    return tuple(sorted({o.param.name for i, o in _producers(op.inputs[1]).items()
                         if i in inside and i not in stream and o.param is not None}))


def _producers(tensor) -> dict:
    """The ops ``tensor`` is computed from, by id."""
    found, stack = {}, [tensor]
    while stack:
        op = stack.pop().producer
        if op is not None and id(op) not in found:
            found[id(op)] = op
            stack.extend(op.inputs)
    return found


def _lazy(graph, derivation) -> list[Finding]:
    by_change: dict[str, list[str]] = {}
    for tensor, change in derivation.lazy().items():
        by_change.setdefault(str(change), []).append(tensor)
    return [Finding("lazy", tuple(sorted(set().union(*(_upstream_params(graph, t) for t in tensors)))),
                    f"{', '.join(sorted(tensors))} do not learn: their per-step change is below their scale "
                    "(init, at most 1)",
                    f"changes like {change} per step",
                    "let the engine derive the fixed multipliers on their path (graph.scale, a residual's scale=None) "
                    "so the desiderata can raise their change, or accept the lazy regime")
            for change, tensors in by_change.items()]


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


def _upstream_params(graph, tensor: str) -> tuple[str, ...]:
    """The parameters of the nearest parameterised ops upstream of ``tensor`` (its own producer's, if it has one)."""
    found, stack, seen = set(), [graph.tensors[tensor]], set()
    while stack:
        t = stack.pop()
        if t.producer is None or t.name in seen:
            continue
        seen.add(t.name)
        if t.producer.param is not None:
            found.add(t.producer.param.name)
        else:
            stack.extend(t.producer.inputs)
    return tuple(sorted(found))
