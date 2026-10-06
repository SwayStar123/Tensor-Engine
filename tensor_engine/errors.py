"""Errors shared across the engine, in a module of their own so low-level modules can raise them."""


class DerivationError(RuntimeError):
    """A derivation (or a rule evaluated on its result) that the engine's assumptions cannot carry out."""
