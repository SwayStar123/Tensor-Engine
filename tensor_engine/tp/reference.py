"""The Tensor Programs limit as the reference a derivation's width exponents are checked against, per tensor.

`limit_reference` trains the derivation's graph in the infinite-width limit under its rules (`compare`) and reports
each row's verdict kind, and what is outside the limit's reach: every op and trained parameter without a limit rule
or whose rules read an update rank the limit's fixed batch does not realise (before running), else the refusal the run
raised. `derive_in_limit_regime` derives a graph in the limit's rank regime.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..model_zoo.models import mlp
from ..param_geometry import param_geometry
from ..parameterization import parameterize
from ..primitives import KINDS, PRIMITIVES, Primitive
from ..solve import derive_for
from ..torch_ops import ENCODINGS
from ..validate import at_measurement
from . import BASE_EPS
from .compare import Row, compare, rank_regime_mismatches
from .program import transform_of

BATCH, POSITIONS = 2, 4
UNSUPPORTED, UNSUPPORTED_OR_ERROR = "unsupported", "unsupported-or-error"
DIVERGES = "LIMIT DIVERGES"     # this module's verdict for logits the rules make grow
SATURATES = "LIMIT SATURATES"   # `compare`'s verdict for a limit whose values saturate


@dataclass(frozen=True)
class OutOfReach:
    name: str       # op output, parameter, or "run" (a refusal raised while running)
    kind: str       # op kind, the parameter's transform, or the refusal's exception type
    reason: str
    triage: str = UNSUPPORTED   # UNSUPPORTED: a declared gap; UNSUPPORTED_OR_ERROR: a ValueError (maybe a limit bug)
    where: str = ""             # a refusal's file:line


@dataclass
class Reference:
    rows: list[Row] = field(default_factory=list)
    out_of_reach: list[OutOfReach] = field(default_factory=list)

    @property
    def applicable(self) -> bool:
        return not self.out_of_reach

    @property
    def agreement(self) -> dict[tuple[str, str], dict[int, str]]:
        """{(quantity, name): {step: `kind_of` its row}}."""
        out: dict[tuple[str, str], dict[int, str]] = {}
        for r in self.rows:
            out.setdefault((r.quantity, r.name), {})[r.step] = kind_of(r)
        return out

    @property
    def real(self) -> list[Row]:
        return [r for r in self.rows if kind_of(r) == "real"]


def kind_of(row: Row) -> str:
    """agree, real, noise, unresolved or onset (TP smaller where the engine's own onset prediction says its order is
    reached at a later step), from `compare`'s verdict text. ValueError for a verdict family it does not know."""
    verdict = row.verdict
    if verdict in ("agree", ""):
        return "agree"
    if verdict.startswith("noise"):
        return "noise"
    if verdict.startswith(("unresolved", "unavailable")):
        return "unresolved"
    if verdict.startswith((DIVERGES, SATURATES)):
        return "real"
    if verdict.startswith(("TP LARGER", "TP larger", "TP smaller")):
        if "engine's order from step" in verdict or "as the engine predicts at this step" in verdict:
            return "onset"
        return "real"
    raise ValueError(f"unknown tp.compare verdict {verdict!r}")


def has_limit_rule(kind: str) -> bool:
    return type(PRIMITIVES[kind]).limit is not Primitive.limit


def declared_gaps(graph, optimizer) -> list[OutOfReach]:
    """Every op without a limit rule and every trained parameter whose transform the limit does not run."""
    gaps = [OutOfReach(op.output.name, op.kind, f"op kind {op.kind!r} has no limit rule")
            for op in graph.ops if not has_limit_rule(op.kind)]
    geometry = param_geometry(graph)
    for name, p in graph.params.items():
        if p.trainable:
            try:
                transform_of(optimizer, p, geometry[name])
            except NotImplementedError as e:
                gaps.append(OutOfReach(name, str(optimizer.transform_for(p, geometry[name])), str(e)))
    return gaps


def rank_gaps(derivation, ratios: dict | None = None) -> list[OutOfReach]:
    """Every trained parameter whose rules read a flat update's rank the limit does not realise
    (`rank_regime_mismatches`)."""
    return [OutOfReach(name, "rank regime", f"{why}; `derive_in_limit_regime` derives at the limit's counted rank")
            for name, why in rank_regime_mismatches(derivation, ratios).items()]


def derive_in_limit_regime(graph, optimizer, base: dict, base_depth: dict | None = None, **derive_kwargs):
    """(derivation, optimizer) comparable with the limit: ``graph`` at the limit's base counts (`validate.at_measurement`
    at its batch and positions) derived (``derive_kwargs`` go to `derive_for`) under ``optimizer`` with its rank read
    there (``rank="auto"``)."""
    counted = at_measurement(graph, base, base_depth or {}, batch=BATCH, seq=POSITIONS)
    optimizer = optimizer.with_settings(rank="auto")
    return derive_for(counted, optimizer, **derive_kwargs), optimizer


def data(graph, base: dict):
    """(tokens, targets, inputs): one ids tensor below every id-encoded input's own size, normal draws for the dense
    inputs, one targets tensor labelling every loss input."""
    gen = torch.Generator().manual_seed(0)
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    ids = [base[t.dims[0].name] for t in inputs if ENCODINGS[t.encoding].from_ids]
    tokens = torch.randint(0, min(ids, default=1), (BATCH, POSITIONS), generator=gen)
    dense = {t.name: torch.randn(BATCH, POSITIONS, *(base[d.name] for d in t.dims), generator=gen)
             for t in inputs if ENCODINGS[t.encoding].build is None}
    classes = min(base[t.dims[-1].name] for t in graph.loss_inputs if t.dims)
    # Stated data law: labels from the lower half of the smallest loss input's classes, avoiding a balanced batch (it
    # makes the readout bias's init gradient exactly zero).
    return tokens, torch.randint(0, (classes + 1) // 2, (BATCH, POSITIONS), generator=gen), dense


def _where(e: Exception) -> str:
    frame = traceback.extract_tb(e.__traceback__)[-1]
    return f"{Path(frame.filename).name}:{frame.lineno}"


def limit_reference(derivation, optimizer, base: dict, *, lr: float, base_depth: dict | None = None, rules=None,
                    steps: int = 3, robust: int = 2, virtual: int = 128, sample: int = 512,
                    **compare_kwargs) -> Reference:
    """``derivation``'s exponents against the limit at ``base`` (and ``base_depth`` blocks per stream), trained at base
    learning rate ``lr`` on `data`. ``rules``: in place of ``parameterize(derivation, optimizer)`` (a planted fault);
    ``compare_kwargs`` go to `compare`. A derivation not derived for ``optimizer`` (`derive_for`) is refused
    (ValueError); one in another rank regime than the limit's has its parameters out of reach (`rank_gaps`). A NotImplementedError while running is a declared gap (UNSUPPORTED), a ValueError is kept with its
    frame (UNSUPPORTED_OR_ERROR: it may be a limit bug); logits the rules make grow (the limit's one RuntimeError) are
    a real row, "LIMIT DIVERGES"."""
    if derivation.row_steps is None or derivation.row_steps[0] is not optimizer:
        by = "no optimizer (`derive`)" if derivation.row_steps is None else derivation.row_steps[0].name
        raise ValueError(f"limit_reference: the derivation was derived for {by}, not {optimizer.name}: the limit "
                         "trains it under the optimizer its rules were derived for (`derive_for`)")
    graph = derivation.graph
    gaps = declared_gaps(graph, optimizer) + rank_gaps(derivation, compare_kwargs.get("ratios"))
    if gaps:
        return Reference(out_of_reach=gaps)
    try:
        tokens, targets, inputs = data(graph, base)
        rules = parameterize(derivation, optimizer) if rules is None else rules
        rows = compare(graph, derivation, rules, optimizer, base, tokens, targets, steps, base_depth=base_depth,
                       robust=robust, inputs=inputs, base_lr=lr, base_eps=BASE_EPS, virtual=virtual, sample=sample,
                       **compare_kwargs)
    except (NotImplementedError, ValueError) as e:
        triage = UNSUPPORTED if isinstance(e, NotImplementedError) else UNSUPPORTED_OR_ERROR
        return Reference(out_of_reach=[OutOfReach("run", type(e).__name__, str(e) or repr(e), triage, _where(e))])
    except RuntimeError as e:   # after NotImplementedError, its subclass
        if not str(e).startswith("logits ") or "grow like" not in str(e):
            raise
        return Reference([Row("limit", "logits", 0, None, None, 0.0, f"{DIVERGES}: {e}")])
    return Reference(rows)


def supported_kinds(optimizers) -> dict:
    """What the limit runs today: the primitive kinds with a limit rule and which of ``optimizers`` have one for every
    parameter of a one-hidden-layer MLP."""
    with_rule = sorted(filter(has_limit_rule, KINDS))
    probe = mlp(depth=1)
    return {"kinds": with_rule,
            "missing_kinds": sorted(set(KINDS) - set(with_rule)),
            "optimizers": sorted(o.name for o in optimizers if not declared_gaps(probe, o)),
            "unsupported_optimizers": sorted(o.name for o in optimizers if declared_gaps(probe, o))}
