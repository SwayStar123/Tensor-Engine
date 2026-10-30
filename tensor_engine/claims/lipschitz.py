"""Lipschitz certificates: the composition rule `lipschitz.certify` combines per-op bounds with.

Every op states an l1-combined bound: ||f(x) - f(x')|| <= sum_i L_i ||x_i - x'_i|| on the product of balls its inputs
stay in (`Primitive.lipschitz`). Each of its inputs is in turn bounded by the perturbation sources (graph inputs and
parameters): ||u_i(z) - u_i(z')|| <= sum_s K_is ||z_s - z'_s||. Then the op's output is bounded by sum_s (sum_i L_i K_is)
||z_s - z'_s||: sequential composition multiplies, parallel branches add. The certificate applies this once per op, in
graph order, over the unrolled network.

How the certified constants grow (`lipschitz.Certificate.exponents`): along one scaling axis n, a positive function's
exponent is the limit of log f(n) / log n (+inf: faster than every power). The exponents of a product, sum, min and max
are the sum, max, min and max of the factors' (`GROWTH_ALGEBRA`), so they compose over an expression fixed along n. A
stream's L blocks multiply the constants they carry by one factor 1 + c_l each, between 1 + sum c and exp(sum c), and at
least exp(sum min(c, 1) / 2) (`RESIDUAL_PRODUCT`): Theta(1) when sum c is O(1), faster than every power when it grows.

Lean: statement generated into `formal/TensorEngine/Generated/Lipschitz.lean`; proof in
`formal/TensorEngine/Proofs/Lipschitz.lean`."""
from __future__ import annotations

from .core import claim_exports
from .step_constants import ConstClaim

AREA = "Lipschitz"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Topology.MetricSpace.Pseudo.Defs", "Mathlib.Algebra.Order.BigOperators.Group.Finset",
                                 "Mathlib.Analysis.SpecialFunctions.Log.Basic")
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

_GROWTH = {"product": sum, "sum": max, "max": max, "min": min}


def _growth(kind, exponents):
    """The exponent of a ``kind`` of positive functions with these (finite) exponents."""
    return _GROWTH[kind](exponents)


def _ratio(f: str) -> str:
    """The Lean function n -> log f(n) / log n."""
    return f"(fun n => Real.log ({f}) / Real.log (n : ℝ))"


GROWTH_ALGEBRA = ConstClaim(
    name="lipschitz_growth_algebra",
    used_by="lipschitz.growth (the exponent of every certified constant along a scaling axis, from its leaves')",
    statement=("Exponent algebra of positive functions. For f, g : N -> R eventually positive, let the exponent of f be "
               "the limit of log f(n) / log n. If f and g have exponents a and b, then f g, f + g, min(f, g) and "
               "max(f, g) have exponents a + b, max(a, b), min(a, b) and max(a, b). If f's ratio tends to +inf (f grows "
               "faster than every power) and g has exponent b, then f g, f + g and max(f, g) grow faster than every "
               "power and min(f, g) has exponent b; if both grow faster than every power, so do all four."),
    terms=(),
    formula=_growth,
    lean_identity=f"""
(∀ (f g : ℕ → ℝ) (a b : ℝ), (∀ᶠ n in Filter.atTop, 0 < f n) → (∀ᶠ n in Filter.atTop, 0 < g n) →
  Filter.Tendsto {_ratio("f n")} Filter.atTop (nhds a) →
  Filter.Tendsto {_ratio("g n")} Filter.atTop (nhds b) →
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop (nhds (a + b)) ∧
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop (nhds (max a b)) ∧
  Filter.Tendsto {_ratio("min (f n) (g n)")} Filter.atTop (nhds (min a b)) ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop (nhds (max a b))) ∧
(∀ (f g : ℕ → ℝ) (b : ℝ), (∀ᶠ n in Filter.atTop, 0 < f n) → (∀ᶠ n in Filter.atTop, 0 < g n) →
  Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop →
  Filter.Tendsto {_ratio("g n")} Filter.atTop (nhds b) →
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("min (f n) (g n)")} Filter.atTop (nhds b) ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop Filter.atTop) ∧
(∀ (f g : ℕ → ℝ), (∀ᶠ n in Filter.atTop, 0 < f n) → (∀ᶠ n in Filter.atTop, 0 < g n) →
  Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop →
  Filter.Tendsto {_ratio("g n")} Filter.atTop Filter.atTop →
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("min (f n) (g n)")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop Filter.atTop)
""",
)


def _residual_product(exponent):
    """The exponent of the product of the blocks' factors 1 + c_l from that of sum_l c_l: 0 if it is at most 0, None
    (faster than every power) if it grows."""
    return 0 if exponent <= 0 else None


RESIDUAL_PRODUCT = ConstClaim(
    name="lipschitz_residual_product",
    used_by="lipschitz.Certificate.exponents (the growth along depth of the constants a stream's blocks carry)",
    statement=("Products of residual factors. For finitely many c_i >= 0: 1 + sum_i c_i <= prod_i (1 + c_i) <= "
               "exp(sum_i c_i), and exp(sum_i min(c_i, 1) / 2) <= prod_i (1 + c_i). So L blocks multiplying by "
               "1 + c_l give a product between 1 and e^C when sum_l c_l <= C, and one faster than every power of n "
               "when sum_l min(c_l, 1) grows like a positive power of n."),
    terms=(),
    formula=_residual_product,
    lean_identity="""
∀ (s : Finset ℕ) (c : ℕ → ℝ), (∀ i ∈ s, 0 ≤ c i) →
  1 + ∑ i ∈ s, c i ≤ ∏ i ∈ s, (1 + c i) ∧ ∏ i ∈ s, (1 + c i) ≤ Real.exp (∑ i ∈ s, c i) ∧
  Real.exp ((∑ i ∈ s, min (c i) 1) / 2) ≤ ∏ i ∈ s, (1 + c i)
""",
)

CLAIMS = (LIPSCHITZ_COMPOSITION, GROWTH_ALGEBRA, RESIDUAL_PRODUCT)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
