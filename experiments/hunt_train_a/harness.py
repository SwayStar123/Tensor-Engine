"""Probe harness of the train-A soundness hunt: a body between two projections, traced through the public API with
the verified core, classified as refused, derived (its coefficients) and, where derived, checked against the module
at other batch / position extents and other input content (`other_extents`)."""
from __future__ import annotations

import warnings

import torch
from torch import nn

from tensor_engine import ADAM, core, derive_for, parameterize, trace, validate
from tensor_engine.verification import summary
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import _check_graph, _exact_record, _symbolic_trace
from tensor_engine.objectives import CROSS_ENTROPY

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


class Net(nn.Module):
    """``body`` of one or two projections of the input, read out."""

    def __init__(self, width, body, inputs=None):
        super().__init__()
        self.body = body
        count = body.__code__.co_argcount if inputs is None else inputs
        self.inputs = nn.ModuleList(nn.Linear(8, width) for _ in range(count))
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        return self.out(self.body(*(linear(x) for linear in self.inputs)))


def table(derivation, optimizer=ADAM):
    return {name: tuple(str(getattr(r, c)) for c in COEFFICIENTS)
            for name, r in parameterize(derivation, optimizer).items()}


def other_extents(build, traced, shapes, make=torch.randn, width=8):
    """None, or the first failure of the graph-equals-model check at another input shape / content."""
    for shape in shapes:
        torch.manual_seed(len(shape) + sum(shape))
        model, inputs = build(width), (make(*shape),)
        try:
            gm = _symbolic_trace(model, inputs)
            _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), None)
        except Exception as error:      # noqa: BLE001
            return f"{shape}: {type(error).__name__}: {str(error)[:300]}"
    return None


def sweep(build, example, traced, derivation, optimizer):
    """The engine's own width-sweep conformance of the module (`validate.verify_traced`): its failed checks."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            verified = validate.verify_traced(build, example, traced, derivation, parameterize(derivation, optimizer),
                                              optimizer, pilot_seeds=3, max_seeds=6)
        text = summary(verified.rules)
    except Exception as error:      # noqa: BLE001
        return [f"sweep could not run: {type(error).__name__}: {str(error)[:200]}"]
    return [line[:420] for line in text.splitlines() if line.startswith(("conformance failed", "conformance refused"))]


SWEEP = False


def probe(build, example=lambda m: (torch.randn(3, 5, 8),), layouts=None, widths=(8, 16), objective=CROSS_ENTROPY,
          shapes=((2, 5, 8), (5, 5, 8), (3, 9, 8), (3, 5, 8)), optimizer=ADAM, make=torch.randn, **kw):
    """("refused" | "crash" | "flagged", reason) | ("derived", coefficients, stated names, other-extent failure or None)."""
    assert core.available()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = trace(build, example, widths, layouts or {"x": "BTF"}, objective=objective, **kw)
            d = derive_for(traced.graph, optimizer)
            rules = table(d, optimizer)
    except Exception as error:   # noqa: BLE001
        kind = "refused" if isinstance(error, FrontendError) or "Error" in type(error).__name__ else "crash"
        return (kind, f"{type(error).__name__}: {str(error)[:400]}")
    if d.issues or d.unsound:        # reported as not derived: a refusal of the affected coefficients
        return ("flagged", "; ".join(str(i)[:160] for i in [*d.issues, *d.unsound][:3]))
    return ("derived", rules, sorted({s.name for s in d.stated}),
            other_extents(build, traced, shapes, make) if shapes else None,
            sweep(build, example, traced, d, optimizer) if SWEEP and shapes else [])


def body_probe(body, **kw):
    return probe(lambda width: Net(width, body), **kw)


def report(name, result, reference=None):
    if result[0] != "derived":
        print(f"[{name}] {result[0].upper()}: {result[1]}")
        return
    _, rules, stated, other, failed = result
    verdict = "" if reference is None else (" SAME-AS-REF" if reference[0] == "derived" and reference[1] == rules
                                            else " DIFFERS-FROM-REF")
    print(f"[{name}] DERIVED{verdict}" + (f" | OTHER-EXTENT MISMATCH {other}" if other else ""))
    for line in failed:
        print(f"    SWEEP {line}")
    if reference is None or verdict == " DIFFERS-FROM-REF":
        for p, r in rules.items():
            print(f"    {p}: {r}")
        if reference is not None and reference[0] == "derived":
            for p, r in reference[1].items():
                print(f"  ref {p}: {r}")
