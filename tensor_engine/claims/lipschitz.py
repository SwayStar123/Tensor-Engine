"""Lipschitz certificates: the composition rule `lipschitz.certify` combines per-op bounds with.

Every op states an l1-combined bound: ||f(x) - f(x')|| <= sum_i L_i ||x_i - x'_i|| on the product of balls its inputs
stay in (`Primitive.lipschitz`). Each of its inputs is in turn bounded by the perturbation sources (graph inputs and
parameters): ||u_i(z) - u_i(z')|| <= sum_s K_is ||z_s - z'_s||. Then the op's output is bounded by sum_s (sum_i L_i K_is)
||z_s - z'_s||: sequential composition multiplies, parallel branches add. The certificate applies this once per op, in
graph order, over the unrolled network.

How the certified constants grow (`lipschitz_growth.exponents`): along one scaling axis or ray, a function of one n, f
has upper exponent a when f(n) <= n^(a + eps) eventually for every eps > 0; products, sums, minima and maxima of such
functions have upper exponents a + b, max, min, max (`GROWTH_ALGEBRA`). That form is monotone (a smaller function
inherits it), so it holds for the certificate's bounds evaluated at upper bounds of the weight norms. With exact
exponents (limits of log f / log n) the same algebra is exact, and carries "faster than every power" (ratio to +inf),
which a sum or max takes from one term whatever the others are and a product from one term when the others have lower
exponents. A stream's L blocks multiply their constants by factors 1 + c_l: between 1 + sum c and exp(sum c), and at
least exp(sum min(c, 1) / 2) (`RESIDUAL_PRODUCT`); with the blocks' exponents read as exact and uniform over blocks,
the product is bounded when the total exponent (block count + per-block) is below 0 (at 0 only if sum c is bounded,
assumed) and faster than every power when it is positive. The magnitude and constants after the blocks solve x_(l+1) =
a_l x_l + b_l (`STACK_RECURRENCE`).

Lean: statement generated into `formal/TensorEngine/Generated/Lipschitz.lean`; proof in
`formal/TensorEngine/Proofs/Lipschitz.lean`."""
from __future__ import annotations

from .core import Bounds, claim_exports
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
    bounds=Bounds.UPPER,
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
  ∀ (hf_nonnegative_bound : ∀ i, 0 ≤ L i),
  ∀ (hf_op_lipschitz : ∀ x ∈ S, ∀ x' ∈ S, dist (f x) (f x') ≤ ∑ i, L i * dist (x i) (x' i)),
  ∀ (hf_composed_bounds : ∀ i, ∀ z ∈ T, ∀ z' ∈ T, dist (u i z) (u i z') ≤ ∑ s, K i s * dist (z s) (z' s)),
  ∀ (hf_composed_bounds : ∀ z ∈ T, (fun i => u i z) ∈ S),
  ∀ z, ∀ (hd_source_domain : z ∈ T), ∀ z', ∀ (hd_source_domain : z' ∈ T),
    dist (f (fun i => u i z)) (f (fun i => u i z')) ≤ ∑ s, (∑ i, L i * K i s) * dist (z s) (z' s)
""",
)

# the certified constants' leaves positive and growing at their read exponents (exact and uniform over blocks where
# read so): `lipschitz_growth.ASSUMED`, which `lipschitz_growth.exponents` returns with every growth
LEAF_GROWTH = "assumed leaf growth"
_GROWTH = {"product": sum, "sum": max, "max": max, "min": min}


def _growth(kind, exponents):
    """The exponent of a ``kind`` of positive functions with these (finite) exponents; of "exp" of one: 0 (bounded) for
    an upper exponent below 0, None (faster than every power) for an exponent above 0, not derived at 0 (a log factor
    decides; the caller reads a bound by constants there)."""
    if kind == "exp":
        (a,) = exponents
        if a == 0:
            raise ValueError("e^f of exponent 0 is not derived from the exponent: a log factor decides")
        return 0 if a < 0 else None
    return _GROWTH[kind](exponents)


def _ratio(f: str) -> str:
    """The Lean function n -> log f(n) / log n."""
    return f"(fun n => Real.log ({f}) / Real.log (n : ℝ))"


def _upper(f: str, a: str) -> str:
    """The Lean statement that f has upper exponent a."""
    return f"(∀ ε, ∀ (hd_positive_tolerance : ε > 0), ∀ᶠ n : ℕ in Filter.atTop, {f} ≤ (n : ℝ) ^ ({a} + ε))"


GROWTH_ALGEBRA = ConstClaim(
    name="lipschitz_growth_algebra",
    used_by=("lipschitz_growth.growth (the exponent of every certified constant along a scaling axis, from its "
             "leaves'; "
             "e^b of an on-range activation's bound, `lipschitz_growth._exp_growth`)"),
    conditional_on=(LEAF_GROWTH,),
    statement=("Exponent algebra. For f, g : N -> R eventually nonnegative with upper exponents a and b (f(n) <= "
               "n^(a + eps) eventually, for every eps > 0), f g, f + g, min(f, g) and max(f, g) have upper exponents "
               "a + b, max(a, b), min(a, b) and max(a, b). For f, g eventually positive with exponents a and b (limits "
               "of log f(n) / log n), the same four have exponents a + b, max(a, b), min(a, b), max(a, b). If f's ratio "
               "tends to +inf (faster than every power) and g has exponent b, then f g, f + g and max(f, g) grow faster "
               "than every power and min(f, g) has exponent b; if both grow faster than every power, so do all four. A "
               "term faster than every power also absorbs any eventually nonnegative g (zero, unknown, or bounded above "
               "by a power) in f + g and max(f, g), and a g with only a lower exponent b (g(n) >= n^(b - eps) "
               "eventually, every eps > 0) in f g. Faster than every power (ratio to +inf) is the same as f(n) >= n^k "
               "eventually for every k. An exponent a gives both one-sided forms: n^(a - eps) <= f(n) <= n^(a + eps) eventually, "
               "for every eps > 0 (how `blocks_product` reads an exact per-block exponent as `RESIDUAL_PRODUCT`'s "
               "bounds). A sum, product, min or max of finitely many functions folds these rules. exp: e^f is bounded "
               "where f is "
               "bounded above (by constants), so where f has an upper exponent below 0 (f <= 1 eventually), and grows "
               "faster than every power where f has a lower exponent a > 0 (f(n) >= n^(a - eps) eventually, every eps "
               "> "
               "0); at exponent 0 the exponents alone leave it open (f = c log n gives e^f = n^c)."),
    terms=(),
    formula=_growth,
    lean_identity=f"""
(∀ (f g : ℕ → ℝ) (a b : ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 ≤ f n),
  ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 ≤ g n),
  ∀ (hp_assumed_leaf_growth : {_upper("f n", "a")}), ∀ (hp_assumed_leaf_growth : {_upper("g n", "b")}),
  {_upper("f n * g n", "(a + b)")} ∧ {_upper("(f n + g n)", "max a b")} ∧
  {_upper("min (f n) (g n)", "min a b")} ∧ {_upper("max (f n) (g n)", "max a b")}) ∧
(∀ (f g : ℕ → ℝ) (a b : ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < g n),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("f n")} Filter.atTop (nhds a)),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("g n")} Filter.atTop (nhds b)),
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop (nhds (a + b)) ∧
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop (nhds (max a b)) ∧
  Filter.Tendsto {_ratio("min (f n) (g n)")} Filter.atTop (nhds (min a b)) ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop (nhds (max a b))) ∧
(∀ (f g : ℕ → ℝ) (b : ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < g n),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("g n")} Filter.atTop (nhds b)),
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("min (f n) (g n)")} Filter.atTop (nhds b) ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop Filter.atTop) ∧
(∀ (f g : ℕ → ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < g n),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("g n")} Filter.atTop Filter.atTop),
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("min (f n) (g n)")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop Filter.atTop) ∧
(∀ (f g : ℕ → ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 ≤ g n),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop),
  Filter.Tendsto {_ratio("f n + g n")} Filter.atTop Filter.atTop ∧
  Filter.Tendsto {_ratio("max (f n) (g n)")} Filter.atTop Filter.atTop) ∧
(∀ (f g : ℕ → ℝ) (b : ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop),
  ∀ (hp_assumed_leaf_growth : ∀ δ > 0, ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ (b - δ) ≤ g n),
  Filter.Tendsto {_ratio("f n * g n")} Filter.atTop Filter.atTop) ∧
(∀ f : ℕ → ℝ, ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ((∀ k : ℝ, ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ k ≤ f n) ↔ Filter.Tendsto {_ratio("f n")} Filter.atTop Filter.atTop)) ∧
(∀ (f : ℕ → ℝ) (a : ℝ), ∀ (hp_assumed_leaf_growth : ∀ᶠ n in Filter.atTop, 0 < f n),
  ∀ (hp_assumed_leaf_growth : Filter.Tendsto {_ratio("f n")} Filter.atTop (nhds a)),
  ∀ ε, ∀ (hd_positive_tolerance : ε > 0), ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ (a - ε) ≤ f n ∧ f n ≤ (n : ℝ) ^ (a + ε)) ∧
(∀ (f : ℕ → ℝ) (C : ℝ),
  ∀ (hf_capped_bound : ∀ᶠ n in Filter.atTop, f n ≤ C), ∀ᶠ n in Filter.atTop, Real.exp (f n) ≤ Real.exp C) ∧
(∀ (f : ℕ → ℝ) (a : ℝ),
  ∀ (hf_exp_exponent_sign : a < 0),
  ∀ (hp_assumed_leaf_growth : {_upper("f n", "a")}), ∀ᶠ n in Filter.atTop, Real.exp (f n) ≤ Real.exp 1) ∧
(∀ (f : ℕ → ℝ) (a : ℝ), ∀ (hf_exp_exponent_sign : 0 < a),
  ∀ (hp_assumed_leaf_growth : ∀ δ > 0, ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ (a - δ) ≤ f n),
  ∀ k : ℝ, ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ k ≤ Real.exp (f n))
""",
)


def _residual_product(exponent):
    """The exponent of the product of the blocks' factors 1 + c_l from the total exponent (blocks' count + per-block c,
    uniform over blocks, read as exact): 0 if at most 0 (below 0 derived; at 0 it assumes sum c bounded: no log
    factors), None (faster than every power) if positive."""
    return 0 if exponent <= 0 else None


_PRODUCT = "∏ i ∈ s n, (1 + c n i)"
_BLOCKS = "∀ (hf_nonnegative_bound : ∀ n, ∀ i ∈ s n, 0 ≤ c n i),"

RESIDUAL_PRODUCT = ConstClaim(
    name="lipschitz_residual_product",
    conditional_on=("the blocks' constants summing to O(1) (total exponent 0)", LEAF_GROWTH),
    bounds=Bounds.UPPER,
    used_by=("lipschitz_growth.blocks_product (the product along depth of a stream's blocks' factors 1 + c_l, from the "
             "block count's exponent d > 0 and the per-block exponent, read as exact and uniform over blocks)"),
    statement=("Products of residual factors. For finitely many c_i >= 0: 1 + sum_i c_i <= prod_i (1 + c_i) <= "
               "exp(sum_i c_i), and exp(sum_i min(c_i, 1) / 2) <= prod_i (1 + c_i). For families indexed by n over "
               "block sets s_n (all blocks, or all but the first): if sum_i min(c_i, 1) >= 2 a n^eps eventually "
               "(a, eps > 0), the product exceeds n^k eventually, for every k. With a count |s_n| >= A n^d (A, d > 0) "
               "and c_i >= n^(e - delta) on every block, for every delta > 0 eventually, and d + e > 0 (any e: a "
               "per-block factor faster than every power is e = 1), the product is faster than every power; so it is "
               "when every c_i >= gamma > 0 (the factor's constant part above 1). With |s_n| <= B n^d, c_i <= "
               "n^(e + delta) on every block and d + e < 0, the product tends to 1 in the sense log(prod) / log n -> 0; "
               "so it does when sum_i c_i is bounded, which is how total exponent 0 is read (an assumption: the exponents "
               "alone leave it open, as c_i ~ log L / L gives sum c ~ log L and product ~ L). The exponents of the "
               "blocks must be uniform over blocks: c_1 = n and c_i = 0 else gives sum c = n but product 1 + n, "
               "polynomial."),
    terms=(),
    formula=_residual_product,
    lean_identity=f"""
(∀ (s : Finset ℕ) (c : ℕ → ℝ), ∀ (hf_nonnegative_bound : ∀ i ∈ s, 0 ≤ c i),
  1 + ∑ i ∈ s, c i ≤ ∏ i ∈ s, (1 + c i) ∧ ∏ i ∈ s, (1 + c i) ≤ Real.exp (∑ i ∈ s, c i) ∧
  Real.exp ((∑ i ∈ s, min (c i) 1) / 2) ≤ ∏ i ∈ s, (1 + c i)) ∧
(∀ (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (ε a k : ℝ), 0 < ε → 0 < a → {_BLOCKS}
  (∀ᶠ n : ℕ in Filter.atTop, 2 * a * (n : ℝ) ^ ε ≤ ∑ i ∈ s n, min (c n i) 1) →
  ∀ᶠ n : ℕ in Filter.atTop, (n : ℝ) ^ k ≤ {_PRODUCT}) ∧
(∀ (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (A d e : ℝ), ∀ (hd_count_exponent : 0 < A), ∀ (hf_growing_stack : 0 < d),
  ∀ (hf_positive_total_exponent : 0 < d + e), {_BLOCKS}
  ∀ (hd_count_exponent : ∀ᶠ n : ℕ in Filter.atTop, A * (n : ℝ) ^ d ≤ (s n).card),
  ∀ (hp_assumed_leaf_growth : ∀ δ > 0, ∀ᶠ n : ℕ in Filter.atTop, ∀ i ∈ s n, (n : ℝ) ^ (e - δ) ≤ c n i),
  Filter.Tendsto {_ratio(_PRODUCT)} Filter.atTop Filter.atTop) ∧
(∀ (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (A d γ : ℝ), ∀ (hd_count_exponent : 0 < A), ∀ (hf_growing_stack : 0 < d),
  ∀ (hf_constant_part : 0 < γ), {_BLOCKS}
  ∀ (hd_count_exponent : ∀ᶠ n : ℕ in Filter.atTop, A * (n : ℝ) ^ d ≤ (s n).card),
  ∀ (hf_constant_part : ∀ n, ∀ i ∈ s n, γ ≤ c n i),
  Filter.Tendsto {_ratio(_PRODUCT)} Filter.atTop Filter.atTop) ∧
(∀ (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (B d e : ℝ), ∀ (hf_negative_total_exponent : d + e < 0), {_BLOCKS}
  ∀ (hd_count_exponent : ∀ᶠ n : ℕ in Filter.atTop, ((s n).card : ℝ) ≤ B * (n : ℝ) ^ d),
  ∀ (hp_assumed_leaf_growth : ∀ δ > 0, ∀ᶠ n : ℕ in Filter.atTop, ∀ i ∈ s n, c n i ≤ (n : ℝ) ^ (e + δ)),
  Filter.Tendsto {_ratio(_PRODUCT)} Filter.atTop (nhds 0)) ∧
(∀ (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (C : ℝ), {_BLOCKS}
  ∀ (hp_the_blocks_constants_summing_to_o_1_total_exponent_0_ : ∀ᶠ n : ℕ in Filter.atTop, ∑ i ∈ s n, c n i ≤ C),
  Filter.Tendsto {_ratio(_PRODUCT)} Filter.atTop (nhds 0))
""",
)


def _solution(x0: str) -> str:
    """The Lean solution of x_(l+1) = a_l x_l + b_l from x_0 = ``x0`` at L."""
    return f"(∏ l ∈ Finset.range L, a l) * {x0} + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l"


_SOLUTION = _solution("x0")

STACK_RECURRENCE = ConstClaim(
    name="lipschitz_stack_recurrence",
    bounds=Bounds.EXACT,
    used_by=("lipschitz_growth._stack_growths (a stream's magnitude, and its constants in each source, after L blocks, "
             "from one block's affine bound)"),
    statement=("Linear recurrences with nonnegative coefficients. If x_(l+1) <= a_l x_l + b_l (a_l >= 0), then x_L <= "
               "(prod_(l<L) a_l) x_0 + sum_(j<L) b_j prod_(j<l<L) a_l, the solution of the equality; if x_(l+1) >= "
               "a_l x_l + b_l, then x_L is at least that. With a_l >= 1, b_l >= 0 and x_0 >= 0 the solution lies "
               "between prod a x_0, x_0 + sum b and each term b_j prod_(j<l<L) a_l, and prod a (x_0 + sum b); each "
               "term b_j prod_(j<l<L) a_l is between b_j and (prod a) b_j. So a stream's magnitude after the blocks is "
               "at most (prod a)(x_0 + sum b) and at least the larger of prod a x_0 and x_0 + sum b (not within a "
               "constant of the upper bound when prod a is large and x_0 = 0), and a block parameter's constant, the "
               "largest of the terms, is at least its first layer's b_0 prod_(0<l<L) a_l."),
    terms=(),
    lean_identity=f"""
(∀ (x a b : ℕ → ℝ), (∀ l, 0 ≤ a l) →
  ((∀ l, x (l + 1) ≤ a l * x l + b l) → ∀ L : ℕ, x L ≤ {_solution('x 0')}) ∧
  ((∀ l, a l * x l + b l ≤ x (l + 1)) → ∀ L : ℕ, {_solution('x 0')} ≤ x L)) ∧
(∀ (a b : ℕ → ℝ) (x0 : ℝ) (L : ℕ), (∀ l, 1 ≤ a l) → (∀ l, 0 ≤ b l) → 0 ≤ x0 →
  (∏ l ∈ Finset.range L, a l) * x0 ≤ {_SOLUTION} ∧ x0 + ∑ j ∈ Finset.range L, b j ≤ {_SOLUTION} ∧
  {_SOLUTION} ≤ (∏ l ∈ Finset.range L, a l) * (x0 + ∑ j ∈ Finset.range L, b j) ∧
  ∀ j, ∀ (hd_block_index : j < L), b j ≤ b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ∧
    b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤ {_SOLUTION} ∧
    b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤ (∏ l ∈ Finset.range L, a l) * b j)
""",
)

CLAIMS = (LIPSCHITZ_COMPOSITION, GROWTH_ALGEBRA, RESIDUAL_PRODUCT, STACK_RECURRENCE)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
