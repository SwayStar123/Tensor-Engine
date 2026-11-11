"""Tensor Programs infinite-width limit of engine graphs (validation of the engine, never an input).

It shares code with the engine (`provenance`, `onset`, `roles`, claims, `parameterization.rule_for`): where it does, a
comparison is a consistency check of two engine paths, not an independent reference.

series    width series of per-coordinate random variables (orders in r, parity bookkeeping)
gaussian  NETSOR-transpose Gaussian matrices (Z-hat by conditioning, Z-dot by Stein regression)
tape      reverse-mode differentiation of series; array layout (virtual widths)
updates   SGD / Muon (finite rank) and Adam (entrywise) updates in the limit
program   `LimitModel`: a graph trained in the limit under the engine's rules
finite    the same run at finite width (GraphModel + EngineOptimizer)
compare   engine exponents vs the limit's leading orders
reference the limit as a derivation's per-tensor reference, with what is outside its reach
subleading RMS truncations from represented CLT-order terms
"""

BASE_EPS = 1.0


class LimitRefusal(Exception):
    """The limit deliberately refuses a graph, op or optimizer it cannot reach (a bug raises another error)."""

