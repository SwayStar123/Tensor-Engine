"""The fuzzer's second prediction: the Tensor Programs infinite-width limit (`tensor_engine.tp`) against the engine.

A graph the limit calculator cannot run is `TPResult.not_applicable`, with the full message, the exception type and
where it was raised; one that runs gives `tp.compare`'s rows and its disagreements, real ones kept apart from particle
noise and unresolved rows.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch

from experiments.fuzz.graphs import SWEEP_OPTIMIZERS
from tensor_engine import SGD, Graph, derive_for, parameterize
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import KINDS, PRIMITIVES, Primitive
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import Row, compare
from tensor_engine.torch_ops import ENCODINGS

BATCH, POSITIONS = 2, 4
UNSUPPORTED, UNSUPPORTED_OR_ERROR = "unsupported", "unsupported-or-error"
DIVERGES = "LIMIT DIVERGES"     # the adapter's own verdict for logits the rules make grow
SATURATES = "LIMIT SATURATES"   # `compare`'s verdict for a limit whose values saturate


@dataclass
class Disagreement:
    quantity: str
    name: str
    step: int
    kind: str       # real | noise | unresolved | onset
    verdict: str
    row: Row


@dataclass
class TPResult:
    rows: list[Row] = field(default_factory=list)
    disagreements: list[Disagreement] = field(default_factory=list)
    applicable: bool = True
    reason: str = ""        # the full message
    error_type: str = ""
    triage: str = ""        # UNSUPPORTED (a declared gap) or UNSUPPORTED_OR_ERROR (the lead decides)
    where: str = ""         # file:line of the last frame of the exception

    @classmethod
    def not_applicable(cls, reason: str, error_type: str, triage: str, where: str = "") -> TPResult:
        return cls(applicable=False, reason=reason, error_type=error_type, triage=triage, where=where)

    @property
    def real(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "real"]


def kind_of(row: Row) -> str | None:
    """None for an agreeing row; else real, noise, unresolved or onset (TP smaller where the engine's own onset
    prediction says its order is reached at a later step), from `compare`'s verdict text. ValueError for a verdict
    family it does not know."""
    verdict = row.verdict
    if verdict in ("agree", ""):
        return None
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


def disagreements(rows: list[Row]) -> list[Disagreement]:
    return [Disagreement(r.quantity, r.name, r.step, k, r.verdict, r) for r in rows if (k := kind_of(r))]


def has_limit_rule(kind: str) -> bool:
    return type(PRIMITIVES[kind]).limit is not Primitive.limit


def data(graph: Graph, base: dict):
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


def unsupported_up_front(graph: Graph, optimizer) -> str | None:
    """The limit's declared gaps, read from the primitives' and the optimizer's own tables."""
    for op in graph.ops:
        if not has_limit_rule(op.kind):
            return f"op kind {op.kind!r} has no limit rule"
    geometry = param_geometry(graph)
    for name, p in graph.params.items():
        if p.trainable:
            try:
                optimizer.transform_for(p, geometry[name]).limit_rule()
            except NotImplementedError as e:
                return str(e)
    return None


def _where(e: Exception) -> str:
    frame = traceback.extract_tb(e.__traceback__)[-1]
    return f"{Path(frame.filename).name}:{frame.lineno}"


def limit_rows(graph: Graph, optimizer, base: dict, *, base_depth: dict | None = None, steps: int = 3,
               robust: int = 2, virtual: int = 128, sample: int = 512, lr: float | None = None, rules=None,
               **kwargs) -> TPResult:
    """Derive ``graph`` under ``optimizer``, run `tp.compare` at ``base`` and normalise its disagreements. ``rules``:
    replaces the derived parameterisation (a planted fault); ``kwargs`` go to `compare`. NotImplementedError and
    ValueError are the limit's refusals, DerivationError the engine's (a ValueError may be a limit bug, so it is kept
    with its message and frame): a declared gap or NotImplementedError is UNSUPPORTED, a ValueError or DerivationError
    UNSUPPORTED_OR_ERROR. Logits the rules make grow (the limit's one RuntimeError) are a real disagreement, "LIMIT
    DIVERGES"."""
    declared = unsupported_up_front(graph, optimizer)
    if declared is not None:
        return TPResult.not_applicable(declared, "NotImplementedError", UNSUPPORTED)
    if lr is None:
        lr = 0.5 if optimizer is SGD else 0.02
    try:
        d = derive_for(graph, optimizer, init_independent_of=("depth",))
        tokens, targets, inputs = data(graph, base)
        rules = parameterize(d, optimizer) if rules is None else rules
        rows = compare(graph, d, rules, optimizer, base, tokens, targets, steps, base_depth=base_depth,
                       robust=robust, inputs=inputs, base_lr=lr, base_eps=BASE_EPS, virtual=virtual, sample=sample,
                       **kwargs)
    except (NotImplementedError, ValueError, DerivationError) as e:
        triage = UNSUPPORTED if isinstance(e, NotImplementedError) else UNSUPPORTED_OR_ERROR
        return TPResult.not_applicable(str(e) or repr(e), type(e).__name__, triage, _where(e))
    except RuntimeError as e:   # after NotImplementedError, its subclass
        if not str(e).startswith("logits ") or "grow like" not in str(e):
            raise
        row = Row("limit", "logits", 0, None, None, 0.0, f"{DIVERGES}: {e}")
        return TPResult([row], disagreements([row]))
    return TPResult(rows, disagreements(rows))


def supported_kinds() -> dict:
    """What the limit runs today: the primitive kinds with a limit rule and the optimizers whose transforms have one."""
    with_rule = sorted(filter(has_limit_rule, KINDS))
    probe = mlp(depth=1)
    return {"kinds": with_rule,
            "missing_kinds": sorted(set(KINDS) - set(with_rule)),
            "optimizers": sorted(o.name for o in SWEEP_OPTIMIZERS if unsupported_up_front(probe, o) is None),
            "unsupported_optimizers": sorted(o.name for o in SWEEP_OPTIMIZERS if unsupported_up_front(probe, o))}
