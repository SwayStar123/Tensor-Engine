"""Lipschitz certificates: the composition rule `lipschitz.certify` combines per-op bounds with.

Every op states an l1-combined bound: ||f(x) - f(x')|| <= sum_i L_i ||x_i - x'_i|| on the product of balls its inputs
stay in (`Primitive.lipschitz`). Each of its inputs is in turn bounded by the perturbation sources (graph inputs and
parameters): ||u_i(z) - u_i(z')|| <= sum_s K_is ||z_s - z'_s||. Then the op's output is bounded by sum_s (sum_i L_i K_is)
||z_s - z'_s||: sequential composition multiplies, parallel branches add. The certificate applies this once per op, in
graph order, over the unrolled network.

Lean: statement generated into `formal/TensorEngine/Generated/Lipschitz.lean`; proof in
`formal/TensorEngine/Proofs/Lipschitz.lean`."""
from __future__ import annotations

from .core import claim_exports
from .step_constants import ConstClaim

AREA = "Lipschitz"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Topology.MetricSpace.Pseudo.Defs", "Mathlib.Algebra.Order.BigOperators.Group.Finset")
LEAN_OPENS: tuple[str, ...] = ()


def _compose(terms):
    """sum_i L_i K_i: ``terms`` holds (L_i, {source: K_is}) per input; returns {source: sum_i L_i K_is}."""
    out = {}
    for lipschitz, sources in terms:
        for source, k in sources.items():
            term = lipschitz * k
            out[source] = out[source] + term if source in out else term
    return out


LIPSCHITZ_COMPOSITION = ConstClaim(
    name="lipschitz_composition",
    used_by="lipschitz.certify (every op's output bound from its inputs' bounds over the perturbation sources)",
    statement=("Composition of l1-combined Lipschitz bounds in any pseudometric spaces. An op f of inputs x = (x_i)_i "
               "satisfies dist(f x, f x') <= sum_i L_i dist(x_i, x'_i) for x, x' in a set S (L_i >= 0). Its inputs are "
               "functions u_i of the sources z = (z_s)_s with dist(u_i z, u_i z') <= sum_s K_is dist(z_s, z'_s) for z, "
               "z' in T, and u maps T into S. Then dist(f (u z), f (u z')) <= sum_s (sum_i L_i K_is) dist(z_s, z'_s) "
               "on T. One input and one source is sequential composition (constants multiply); several inputs reading "
               "the same source are parallel branches (their products add)."),
    terms=(),
    formula=_compose,
    lean_identity="""
∀ {ι σ : Type} [Fintype ι] [Fintype σ] {X : ι → Type} [∀ i, PseudoMetricSpace (X i)]
  {Z : σ → Type} [∀ s, PseudoMetricSpace (Z s)] {Y : Type} [PseudoMetricSpace Y]
  (f : (∀ i, X i) → Y) (u : ∀ i, (∀ s, Z s) → X i) (L : ι → ℝ) (K : ι → σ → ℝ)
  (S : Set (∀ i, X i)) (T : Set (∀ s, Z s)),
  (∀ i, 0 ≤ L i) →
  (∀ x ∈ S, ∀ x' ∈ S, dist (f x) (f x') ≤ ∑ i, L i * dist (x i) (x' i)) →
  (∀ i, ∀ z ∈ T, ∀ z' ∈ T, dist (u i z) (u i z') ≤ ∑ s, K i s * dist (z s) (z' s)) →
  (∀ z ∈ T, (fun i => u i z) ∈ S) →
  ∀ z ∈ T, ∀ z' ∈ T,
    dist (f (fun i => u i z)) (f (fun i => u i z')) ≤ ∑ s, (∑ i, L i * K i s) * dist (z s) (z' s)
""",
)

CLAIMS = (LIPSCHITZ_COMPOSITION,)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
