"""Lipschitz certificates: the composition rule `lipschitz.certify` combines per-op bounds with.

Every op states an l1-combined bound: ||f(x) - f(x')|| <= sum_i L_i ||x_i - x'_i|| on the product of balls its inputs
stay in (`Primitive.lipschitz`). Each of its inputs is in turn bounded by the perturbation sources (graph inputs and
parameters): ||u_i(z) - u_i(z')|| <= sum_s K_is ||z_s - z'_s||. Then the op's output is bounded by sum_s (sum_i L_i K_is)
||z_s - z'_s||: sequential composition multiplies, parallel branches add. The certificate applies this once per op, in
graph order, over the unrolled network.

How the certified constants grow (`lipschitz_growth.exponents`): along one scaling axis n, f has upper exponent a when
f(n) <= n^(a + eps) eventually for every eps > 0; products, sums, minima and maxima of such functions have upper
exponents a + b, max, min, max (`GROWTH_ALGEBRA`). That form is monotone (a smaller function inherits it), so it holds
for the certificate's bounds evaluated at upper bounds of the weight norms. With exact exponents (limits of
log f / log n) the same algebra is exact, and carries "faster than every power" (ratio to +inf). A stream's L blocks
multiply their constants by factors 1 + c_l: between 1 + sum c and exp(sum c), and at least exp(sum min(c, 1) / 2), which
exceeds every power of n once sum min(c, 1) >= 2 a n^eps (`RESIDUAL_PRODUCT`); the recurrence reads its exponents as
exact.

Lean: statement generated into `formal/TensorEngine/Generated/Lipschitz.lean`; proof in
`formal/TensorEngine/Proofs/Lipschitz.lean`."""
from __future__ import annotations

from .core import claim_exports
from .step_constants import ConstClaim

AREA = "Lipschitz"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real",)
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


def _upper(f: str, a: str) -> str:
    """The Lean statement that f has upper exponent a."""
    return f"(∀ ε > 0, ∀ᶠ n : ℕ in Filter.atTop, {f} ≤ (n : ℝ) ^ ({a} + ε))"


GROWTH_ALGEBRA = ConstClaim(
    name="lipschitz_growth_algebra",
    used_by="lipschitz_growth.growth (the exponent of every certified constant along a scaling axis, from its leaves')",
    statement=("Exponent algebra. For f, g : N -> R eventually nonnegative with upper exponents a and b (f(n) <= "
               "n^(a + eps) eventually, for every eps > 0), f g, f + g, min(f, g) and max(f, g) have upper exponents "
               "a + b, max(a, b), min(a, b) and max(a, b). For f, g eventually positive with exponents a and b (limits "
               "of log f(n) / log n), the same four have exponents a + b, max(a, b), min(a, b), max(a, b). If f's ratio "
               "tends to +inf (faster than every power) and g has exponent b, then f g, f + g and max(f, g) grow faster "
               "than every power and min(f, g) has exponent b; if both grow faster than every power, so do all four."),
    terms=(),
    formula=_growth,
    lean_identity=f"""
(∀ (f g : ℕ → ℝ) (a b : ℝ), (∀ᶠ n in Filter.atTop, 0 ≤ f n) → (∀ᶠ n in Filter.atTop, 0 ≤ g n) →
  {_upper("f n", "a")} → {_upper("g n", "b")} →
  {_upper("f n * g n", "(a + b)")} ∧ {_upper("(f n + g n)", "max a b")} ∧
  {_upper("min (f n) (g n)", "min a b")} ∧ {_upper("max (f n) (g n)", "max a b")}) ∧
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
    """The exponent of the product of the blocks' factors 1 + c_l from that of sum_l c_l, read as exact (two-sided): 0 if
    it is at most 0 (at 0, sum c bounded: no log factors), None (faster than every power) if it is positive (sum
    min(c, 1) at least a positive power: the implication proved)."""
    return 0 if exponent <= 0 else None


RESIDUAL_PRODUCT = ConstClaim(
    name="lipschitz_residual_product",
    used_by=("lipschitz_growth.blocks_product (the product along depth of a stream's blocks' factors, its "
             "per-block exponents read as exact, two-sided)"),
    statement=("Products of residual factors. For finitely many c_i >= 0: 1 + sum_i c_i <= prod_i (1 + c_i) <= "
               "exp(sum_i c_i), and exp(sum_i min(c_i, 1) / 2) <= prod_i (1 + c_i). For families of such products "
               "indexed by n: if sum_i min(c_i, 1) >= 2 a n^eps eventually (a, eps > 0), then the product exceeds n^k "
               "eventually, for every k. So L blocks multiplying by 1 + c_l give a product between 1 and e^C when "
               "sum_l c_l <= C, and one faster than every power when sum_l min(c_l, 1) grows like a positive power."),
    terms=(),
    formula=_residual_product,
    lean_identity="""
(∀ (s : Finset ℕ) (c : ℕ → ℝ), (∀ i ∈ s, 0 ≤ c i) →
  1 + ∑ i ∈ s, c i ≤ ∏ i ∈ s, (1 + c i) ∧ ∏ i ∈ s, (1 + c i) ≤ Real.exp (∑ i ∈ s, c i) ∧
  Real.exp ((∑ i ∈ s, min (c i) 1) / 2) ≤ ∏ i ∈ s, (1 + c i)) ∧
(∀ (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (ε a k : ℝ), 0 < ε → 0 < a → (∀ n, ∀ i ∈ s n, 0 ≤ c n i) →
  (∀ᶠ n : ℕ in Filter.atTop, 2 * a * (n : ℝ) ^ ε ≤ ∑ i ∈ s n, min (c n i) 1) →
  ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ k ≤ ∏ i ∈ s n, (1 + c n i))
""",
)

CLAIMS = (LIPSCHITZ_COMPOSITION, GROWTH_ALGEBRA, RESIDUAL_PRODUCT)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
