"""Errors shared across the engine, in a module of their own so low-level modules can raise them."""


class DerivationError(RuntimeError):
    """A derivation (or a rule evaluated on its result) that the engine's assumptions cannot carry out."""


class CertificateValidationError(DerivationError):
    """A solver result failed its exact certificate check and must never be used as a fallback."""


class CaseSplitLimitError(DerivationError):
    """The explicitly bounded desiderata search exhausted its case budget."""


class NoUpperReading(DerivationError):
    """A reading asked for without an assumption (`Assumptions.without`) that has no upper bound free of it."""


class ScaleTooComplex(DerivationError):
    """A scale whose max-of-mins form exceeds `exponents.MAX_MONOMIALS`: no piecewise power law of tractable size."""


class FrontendError(RuntimeError):
    """A model the frontend cannot turn into an engine graph."""


class UnsupportedMeasurementError(RuntimeError):
    """An executor cannot observe a quantity required by the traced graph."""
