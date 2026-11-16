"""Errors shared across the engine, in a module of their own so low-level modules can raise them."""


class DerivationError(RuntimeError):
    """A derivation (or a rule evaluated on its result) that the engine's assumptions cannot carry out."""


class CertificateValidationError(DerivationError):
    """A solver result failed its exact certificate check and must never be used as a fallback."""


class CaseSplitLimitError(DerivationError):
    """The explicitly bounded desiderata search exhausted its case budget."""


class ScaleTooComplex(DerivationError):
    """A scale whose max-of-mins form exceeds `exponents.MAX_MONOMIALS`: no piecewise power law of tractable size."""


class BoundedCopySum(DerivationError):
    """Assumptions reading as a CLT sum a sum over copies derived only as bounded coherent (`provenance.CopySum.bound`):
    refused; ``params``: the parameters whose gradient reads it."""

    def __init__(self, message: str, params: frozenset[str]):
        super().__init__(message)
        self.params = params


class LimitRefusal(Exception):
    """The TP limit deliberately refuses a graph, op or optimizer it cannot reach (a bug raises another error)."""


class FrontendError(RuntimeError):
    """A model the frontend cannot turn into an engine graph."""


class UnsupportedMeasurementError(RuntimeError):
    """An executor cannot observe a quantity required by the traced graph."""
