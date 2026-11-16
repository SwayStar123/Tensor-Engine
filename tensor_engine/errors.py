"""Errors shared across the engine, in a module of their own so low-level modules can raise them."""


class DerivationError(RuntimeError):
    """A derivation (or a rule evaluated on its result) that the engine's assumptions cannot carry out."""


class CertificateValidationError(DerivationError):
    """A solver result failed its exact certificate check and must never be used as a fallback."""


class CaseSplitLimitError(DerivationError):
    """The explicitly bounded desiderata search exhausted its case budget."""


class ScaleTooComplex(DerivationError):
    """A scale whose max-of-mins form exceeds `exponents.MAX_MONOMIALS`: no piecewise power law of tractable size."""


class SearchExhausted(Exception):
    """A normal-form search past its step budget (`exponents.search_budget`). Not a `DerivationError`: no derivation
    step reads it as a refusal of its own; only the reader that set the budget catches it."""


class LimitRefusal(Exception):
    """The TP limit deliberately refuses a graph, op or optimizer it cannot reach (a bug raises another error)."""


class FrontendError(RuntimeError):
    """A model the frontend cannot turn into an engine graph."""


class UnsupportedMeasurementError(RuntimeError):
    """An executor cannot observe a quantity required by the traced graph."""
