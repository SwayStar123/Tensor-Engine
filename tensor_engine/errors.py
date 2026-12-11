"""Errors shared across the engine, in a module of their own so low-level modules can raise them."""
from typing import NoReturn


class CoreUnavailableWarning(UserWarning):
    """A derivation ran without the verified core: its fallbacks answered, so coefficients can differ from the
    documented ones."""


class DerivationError(RuntimeError):
    """A derivation (or a rule evaluated on its result) that the engine's assumptions cannot carry out."""


class CertificateValidationError(DerivationError):
    """A solver result failed its exact certificate check and must never be used as a fallback."""


class CaseSplitLimitError(DerivationError):
    """The explicitly bounded desiderata search exhausted its case budget."""


class ScaleTooComplex(DerivationError):
    """A scale whose max-of-mins form exceeds `exponents.MAX_MONOMIALS`: no piecewise power law of tractable size
    (until O14, also the only stop of a non-terminating built-share iteration)."""


class CoherentCopySum(DerivationError):
    """Assumptions reading as a CLT sum, or below Theta(1), a sum over copies derived coherent (identical, or a bound:
    `provenance.CopySum`): refused; ``params``: the parameters whose gradient reads it."""

    def __init__(self, message: str, params: frozenset[str]):
        super().__init__(message)
        self.params = params


class TermCount(ValueError):
    """A rule read a term count (one term, term i of n, a scale or argument of several) its inputs do not have."""


class UnlinkedAxes(DerivationError):
    """An op whose axis links (`Primitive.axis_links`) are not derived: its executed layout is not recorded, or does
    not relate its input's axes to its output's."""


class SearchExhausted(Exception):
    """A normal-form search past its step budget (`exponents.search_budget`). Not a `DerivationError`: no derivation
    step reads it as a refusal of its own; only the reader that set the budget catches it."""


class LimitRefusal(Exception):
    """The TP limit deliberately refuses a graph, op or optimizer it cannot reach (a bug raises another error)."""


class FrontendError(RuntimeError):
    """A model the frontend cannot turn into an engine graph."""


class UnprovedJoinRoles(ValueError):
    """The graph cannot establish compatible query/key roles for an identity join."""


class UnprovedJoinExtents(ValueError):
    """The graph cannot prove equal symbolic extents for an identity join."""


class UnsupportedSelector(ValueError):
    """The graph cannot assign a shared layout and execution meaning to a selector."""


class UnsupportedMeasurementError(RuntimeError):
    """An executor cannot run the graph or an optimizer, or observe a quantity the traced graph requires."""


def reraise_prefixed(error: Exception, prefix: str) -> NoReturn:
    """Raise ``error`` under ``prefix``: a plain `ValueError` or `DerivationError` is rebuilt, a subclass (callers catch
    some by name) or any other error propagates unchanged."""
    if type(error) in (ValueError, DerivationError):
        raise type(error)(f"{prefix}{error}") from error
    raise error


class OpenBranchConstants(DerivationError):
    """A min/max envelope whose branches move by different factors between two builds: its factor rests on their
    relative O(1) constants, which the theory leaves open (`exponents.moved`)."""


class StraddledCrossover(OpenBranchConstants):
    """An open envelope whose builds straddle the located crossover its branches meet at (`finite_width.branch`)."""


class FirstStepRefused(DerivationError):
    """A graph, op, parameter use or transform the first-step constants (`step_constants`) do not compose."""


# What the library raises where the theory or engine does not reach, one per layer: a refusal carries its reason; any
# other error escaping a public call is a bug.
REFUSALS = (DerivationError, LimitRefusal, FrontendError, UnsupportedMeasurementError)
