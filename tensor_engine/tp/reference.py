"""The Tensor Programs limit as the reference a derivation's width exponents are checked against, per tensor.

`limit_reference` trains the derivation's graph in the limit under its rules (`compare`) and gives each row's kind,
or what is out of the limit's reach. An op or transform without a limit rule stops the whole run (the program cannot
execute past it); a rank-regime gap refuses the whole derivation (its rules read another regime than the one the
limit realises, so no row would be a verdict). `derive_in_limit_regime` gives a derivation in the limit's regime.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..errors import LimitRefusal
from ..param_geometry import param_geometry
from ..parameterization import parameterize, rule_for
from ..primitives import PRIMITIVES, Primitive
from ..solve import derive_for
from ..torch_ops import ENCODINGS, shared_range, token_range
from ..validate import at_measurement
from . import BASE_EPS
from .compare import OPEN_KINDS, Row, check_robust, compare, rank_regime_mismatches
from .program import LogitsGrow, transform_of
from .tape import check_regroups

BATCH, POSITIONS = 2, 4     # the limit's fixed batch: its updates' rank is at most steps * BATCH * POSITIONS
UNSUPPORTED = "unsupported"
DERIVABLE = "derivable"     # a rank-regime gap: `derive_in_limit_regime` gives a comparable derivation
DIVERGES = "LIMIT DIVERGES"     # the row for logits the rules make grow


@dataclass(frozen=True)
class OutOfReach:
    name: str       # op output, parameter, or "run"
    category: str   # op / transform / rank regime / run refusal
    kind: str       # op kind, the parameter's transform, or the refusal's exception type
    reason: str
    triage: str = UNSUPPORTED   # UNSUPPORTED or DERIVABLE
    where: str = ""             # a run refusal's file:line


@dataclass
class Reference:
    rows: list[Row] = field(default_factory=list)
    out_of_reach: list[OutOfReach] = field(default_factory=list)

    @property
    def applicable(self) -> bool:
        return not self.out_of_reach

    @property
    def kinds(self) -> dict[tuple[str, str], dict[int, str]]:
        """{(quantity, name): {step: its row's kind}}."""
        out: dict[tuple[str, str], dict[int, str]] = {}
        for r in self.rows:
            out.setdefault((r.quantity, r.name), {})[r.step] = r.kind
        return out

    @property
    def real(self) -> list[Row]:
        """The rows the limit refutes; a reference with refusals has no verdict, so reading it raises."""
        if not self.applicable:
            raise ValueError(f"no verdict: the limit refused ({self.out_of_reach[0].reason})")
        return [r for r in self.rows if r.kind == "real"]

    @property
    def open(self) -> list[Row]:
        """Rows neither confirmed nor refuted (`compare.OPEN_KINDS`)."""
        return [r for r in self.rows if r.kind in OPEN_KINDS]


def has_limit_rule(kind: str) -> bool:
    return type(PRIMITIVES[kind]).limit is not Primitive.limit


def op_gaps(graph) -> list[OutOfReach]:
    """Every op without a limit rule."""
    return [OutOfReach(op.output.name, "op", op.kind, f"op kind {op.kind!r} has no limit rule")
            for op in graph.ops if not has_limit_rule(op.kind)]


def transform_gaps(graph, optimizer, rules) -> list[OutOfReach]:
    """Every stepped parameter (its rule has a learning rate) whose transform the limit does not run."""
    gaps = []
    geometry = param_geometry(graph)
    for name, p in graph.params.items():
        if rule_for(rules, name, p.trainable).lr is not None:
            try:
                transform_of(optimizer, p, geometry[name])
            except LimitRefusal as e:
                gaps.append(OutOfReach(name, "transform", str(optimizer.transform_for(p, geometry[name])), str(e)))
    return gaps


def rank_gaps(derivation, ratios: dict | None = None) -> list[OutOfReach]:
    """Every parameter `rank_regime_mismatches` names."""
    graph, optimizer = derivation.graph, derivation.row_steps[0]
    geometry = param_geometry(graph)
    return [OutOfReach(name, "rank regime", str(optimizer.transform_for(graph.params[name], geometry[name])),
                       f"{why}; `derive_in_limit_regime` derives at the limit's counted rank", DERIVABLE)
            for name, why in rank_regime_mismatches(derivation, ratios).items()]


def derive_in_limit_regime(graph, optimizer, base: dict, base_depth: dict | None = None, **derive_kwargs):
    """``graph`` at the limit's counts (`validate.at_measurement` at BATCH, POSITIONS) derived (``derive_kwargs``: to
    `derive_for`) under ``optimizer`` with its rank read there (``rank="auto"``)."""
    counted = at_measurement(graph, base, base_depth or {}, batch=BATCH, seq=POSITIONS)
    return derive_for(counted, optimizer.with_settings(rank="auto"), **derive_kwargs)


def limit_data(graph, base: dict):
    """(tokens, targets, inputs): one token ids tensor below the largest id-encoded input's token range
    (`torch_ops.token_range`; each input reads it folded to its own, `input_ids`), normal draws for the dense inputs,
    one targets tensor labelling every loss input."""
    gen = torch.Generator().manual_seed(0)
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    ids = [token_range(t, lambda d: base[d.name]) for t in inputs if ENCODINGS[t.encoding].from_ids]
    tokens = torch.randint(0, shared_range(ids), (BATCH, POSITIONS), generator=gen)
    dense = {t.name: torch.randn(BATCH, POSITIONS, *(base[d.name] for d in t.dims), generator=gen)
             for t in inputs if ENCODINGS[t.encoding].build is None}
    classes = min(base[t.dims[-1].name] for t in graph.loss_inputs if t.dims)
    # Stated data law: labels from the lower half of the smallest loss input's classes, avoiding a balanced batch (it
    # makes the readout bias's init gradient exactly zero).
    return tokens, torch.randint(0, (classes + 1) // 2, (BATCH, POSITIONS), generator=gen), dense


def _where(e: Exception) -> str:
    frame = traceback.extract_tb(e.__traceback__)[-1]
    return f"{Path(frame.filename).name}:{frame.lineno}"


def _refusal(e: Exception) -> OutOfReach:
    return OutOfReach("run", "run refusal", type(e).__name__, str(e) or repr(e), UNSUPPORTED, _where(e))


def limit_reference(derivation, base: dict, *, lr: float, base_depth: dict | None = None, rules=None,
                    steps: int = 3, robust: int = 2, virtual: int = 128, sample: int = 512,
                    buffers: dict | None = None, **compare_kwargs) -> Reference:
    """``derivation`` against the limit at ``base`` (``base_depth`` blocks per stream), at base learning rate ``lr``
    under the optimizer it was derived for. ``rules`` replace its parameterisation (a planted fault). Refusals while
    running: a `LimitRefusal`, or an unsettled derivation (no rules), are out of reach; any other error is a bug and
    propagates. Growing logits are a real row. ``buffers`` supplies fixed arrays or declared joint width families
    (`LimitModel`) by graph buffer name."""
    if derivation.row_steps is None:
        raise ValueError("limit_reference: a derivation without an optimizer (`derive`): the limit trains under the "
                         "one its rules were derived for (`derive_for`)")
    check_robust(robust, {"virtual": virtual, "sample": sample})     # a caller's error, not a limit refusal
    optimizer, graph = derivation.row_steps[0], derivation.graph
    check_regroups(graph, base)
    gaps = op_gaps(graph) + rank_gaps(derivation, compare_kwargs.get("ratios"))
    if rules is None and not derivation.settled:    # `parameterize` refuses it: no rules to run (the op gaps stand)
        unsettled = OutOfReach("run", "run refusal", "unsettled", "; ".join(derivation.unsettled))
        return Reference(out_of_reach=gaps or [unsettled])
    rules = parameterize(derivation, optimizer) if rules is None else rules
    if not gaps or graph.params.keys() <= rules.keys():    # planted rules missing a parameter: the op gaps stand
        gaps += transform_gaps(graph, optimizer, rules)
    if gaps:
        return Reference(out_of_reach=gaps)
    try:
        tokens, targets, inputs = limit_data(graph, base)
        rows = compare(graph, derivation, rules, optimizer, base, tokens, targets, steps, base_depth=base_depth,
                       robust=robust, inputs=inputs, base_lr=lr, base_eps=BASE_EPS, virtual=virtual, sample=sample,
                       buffers=buffers, **compare_kwargs)
    except LimitRefusal as e:
        return Reference(out_of_reach=[_refusal(e)])
    except LogitsGrow as e:
        return Reference([Row("limit", "logits", 0, None, None, 0.0, f"{DIVERGES}: {e}", kind="real")])
    return Reference(rows)
