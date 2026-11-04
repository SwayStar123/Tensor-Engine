"""The fuzzer's second prediction: the Tensor Programs infinite-width limit (`tensor_engine.tp`) against the engine.

A graph the limit calculator cannot run is `TPResult.not_applicable`, with the reason and the exception type; one that
runs gives `tp.compare`'s rows and its disagreements, real ones kept apart from particle noise and unresolved rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from tensor_engine import ADAM, LION, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import KINDS, PRIMITIVES, Primitive
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import Row, compare
from tensor_engine.torch_ops import ENCODINGS

OPTIMIZERS = {o.name: o for o in (SGD, ADAM, MUON, LION)}
BATCH, POSITIONS = 2, 4
UNSUPPORTED, UNSUPPORTED_OR_ERROR = "unsupported", "unsupported-or-error"
NOT_REAL = ("agree", "noise", "unresolved")     # verdict prefixes that are not a real disagreement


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
    reason: str = ""
    error_type: str = ""
    triage: str = ""        # UNSUPPORTED (a declared gap) or UNSUPPORTED_OR_ERROR (the lead decides)

    @classmethod
    def not_applicable(cls, reason: str, error_type: str, triage: str) -> TPResult:
        return cls(applicable=False, reason=reason, error_type=error_type, triage=triage)

    @property
    def real(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "real"]

    @property
    def noise(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "noise"]

    @property
    def onset(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "onset"]

    @property
    def unresolved(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "unresolved"]


def kind_of(row: Row) -> str | None:
    """None for an agreeing row; else real, noise, unresolved or onset (TP smaller where the engine's own onset
    prediction says its order is reached at a later step), from `compare`'s verdict text."""
    if row.verdict == "agree" or row.verdict == "":
        return None
    if row.verdict.startswith("noise"):
        return "noise"
    if row.verdict.startswith(("unresolved", "unavailable")):
        return "unresolved"
    if "engine's order from step" in row.verdict or "as the engine predicts at this step" in row.verdict:
        return "onset"
    return "real"


def disagreements(rows: list[Row]) -> list[Disagreement]:
    return [Disagreement(r.quantity, r.name, r.step, k, r.verdict, r) for r in rows if (k := kind_of(r))]


def data(graph: Graph, base: dict):
    """(tokens, targets, inputs): ids for the id-encoded input, normal draws for dense inputs, targets over the loss
    input's last dim."""
    gen = torch.Generator().manual_seed(0)
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    ids = [t for t in inputs if ENCODINGS[t.encoding].from_ids]
    size = base[ids[0].dims[0].name] if ids else 1
    tokens = torch.randint(0, size, (BATCH, POSITIONS), generator=gen)
    dense = {t.name: torch.randn(BATCH, POSITIONS, *(base[d.name] for d in t.dims), generator=gen)
             for t in inputs if ENCODINGS[t.encoding].build is None}
    out = base[graph.loss_inputs[0].dims[-1].name]
    # labels from the lower half of the classes: a balanced batch makes the readout bias's init gradient exactly zero
    return tokens, torch.randint(0, (out + 1) // 2, (BATCH, POSITIONS), generator=gen), dense


def unsupported_up_front(graph: Graph, optimizer) -> str | None:
    """The limit's declared gaps, read from the primitives' and the optimizer's own tables."""
    for op in graph.ops:
        if type(PRIMITIVES[op.kind]).limit is Primitive.limit:
            return f"op kind {op.kind!r} has no limit rule"
    geometry = param_geometry(graph)
    for name, p in graph.params.items():
        if p.trainable:
            try:
                optimizer.transform_for(p, geometry[name]).limit_rule()
            except NotImplementedError as e:
                return str(e)
    return None


def limit_rows(graph: Graph, optimizer, base: dict, *, base_depth: dict | None = None, steps: int = 3, robust: int = 2,
               virtual: int = 128, sample: int = 512, lr: float | None = None, rules=None, **kwargs) -> TPResult:
    """Derive ``graph`` under ``optimizer``, run `tp.compare` at ``base`` and normalise its disagreements. ``rules``:
    replaces the derived parameterisation (a planted fault); ``kwargs`` go to `compare`. NotImplementedError and
    ValueError are the limit's refusals: a declared gap is UNSUPPORTED, anything else UNSUPPORTED_OR_ERROR. Logits the
    rules make grow (the limit's one RuntimeError) are a real disagreement, "LIMIT DIVERGES"."""
    declared = unsupported_up_front(graph, optimizer)
    if declared is not None:
        return TPResult.not_applicable(declared, "NotImplementedError", UNSUPPORTED)
    try:
        d = derive_for(graph, optimizer, init_independent_of=("depth",))
        tokens, targets, inputs = data(graph, base)
        rows = compare(graph, d, rules or parameterize(d, optimizer), optimizer, base, tokens, targets, steps,
                       base_depth=base_depth, robust=robust, inputs=inputs, base_lr=lr or (0.5 if optimizer is SGD else 0.02),
                       base_eps=BASE_EPS, virtual=virtual, sample=sample, **kwargs)
    except RuntimeError as e:
        if not str(e).startswith("logits ") or "grow like" not in str(e):
            raise
        row = Row("limit", "logits", 0, None, None, 0.0, f"LIMIT DIVERGES: {e}")
        return TPResult([row], disagreements([row]))
    except (NotImplementedError, ValueError) as e:
        triage = UNSUPPORTED if isinstance(e, NotImplementedError) else UNSUPPORTED_OR_ERROR
        return TPResult.not_applicable(str(e), type(e).__name__, triage)
    return TPResult(rows, disagreements(rows))


def supported_kinds() -> dict:
    """What the limit runs today: the primitive kinds with a limit rule and the optimizers whose transforms have one."""
    with_rule = sorted(k for k in KINDS if type(PRIMITIVES[k]).limit is not Primitive.limit)
    probe = mlp(depth=1)
    return {"kinds": with_rule,
            "missing_kinds": sorted(set(KINDS) - set(with_rule)),
            "optimizers": sorted(n for n, o in OPTIMIZERS.items() if unsupported_up_front(probe, o) is None),
            "unsupported_optimizers": sorted(n for n, o in OPTIMIZERS.items() if unsupported_up_front(probe, o))}
