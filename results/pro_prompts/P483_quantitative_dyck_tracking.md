# P481: Theorem 1′ (quantitative Dyck-region tracking), formalisation-ready

Goal: a complete, formalisation-ready proof of P479's Theorem 1′ (quantitative Theorem 1), written against the invariant
structure below, with every constant's dependence on Λ and 1/π made explicit (a polynomial with exponent fixed by the
program). The referee accepted Theorem 1′ "with fixes, constant-tracking sketch"; the sketch is not enough to formalise.
Where an invariant below cannot be made polynomial, say so and give the weakest true replacement, or a counterexample.

## Setting (as formalised)

A *usage* is a finite Tensor Program with classes C, widths n : C → ℕ_{>0}, K instructions; instruction k multiplies a
fixed iid N(0,1) matrix (or its transpose) by the gate φ_k of earlier coordinates, divided by √(fan-in). Moment-free:
no scalar averages are fed back. Gates φ_k are Borel and polynomially bounded; the usage graph is simple on the executed
prefix (each class pair is used by at most one matrix/orientation before K, up to transposes) and each gate depends only
on the coordinates it reads. Convention II: scales σ = 1, and the Stein factor on the edge of instruction k is the
profile ratio γ_k(n) = √(n_{target}/n_{source}).

Population recursion (Gaussian conditioning): coordinate z_k given the past is N(m_k(z_{<k}), q_k), with pivot q_k(n) =
residual second moment of φ_k after regressing on the opposite class's earlier gates, Stein coefficients d_{k,t}(n), and
mean m_k = Σ_t γ·d_{k,t}·(earlier coordinate). A refocusing tree T ending at k has monomial M_T(n) (a product of edge
ratios); D_R := {n : M_T(n) ≤ R for every tree T ending before K}. Theorem 1 (formalised): for each Borel polynomially
bounded test f, ε > 0 and s, there is B with P(|Ave_c f − E_{μ(n)} f| ≥ ε) ≤ B ν(n)^{-s} for all n ∈ D_R, ν = min_c n_c.

The Lean proof carries, for an index set I of profiles (I = D_R) and each prefix length k, these invariants, each with an
existential constant uniform over I:
1. `RegularLaws`: the population laws μ_i (i ∈ I) of z_{<k} have uniformly bounded polynomial moments
   ∫(1+|u|)^p dμ_i ≤ B_p; and **lower**: for every Borel polynomially bounded f ≥ 0, if ∫f dμ_i > 0 for some i then
   ∫ f dμ_i ≥ δ > 0 for all i (non-quantitative δ).
2. `PivotBounds`: either q_k(n) ≥ l > 0 on all of I, or q_k ≡ 0 on I; and q_k ≤ S.
3. `SteinBound`: |d_{k,t}(n)| ≤ B·(refocusing sum of k,t)(n).
4. `Osc A p w f` (a function class): |f(u)| ≤ A(1+|u|)^p and |f(u) − f(v)| ≤ A·w_j·(1+|(u,v)|)^p when u, v differ only in
   coordinate j. `Transition`: μ_{k+1} = law of (z_{<k}, m(z_{<k}) + √q·ξ), ξ ~ N(0,1), with m in an Osc class of degree
   d, l ≤ √q ≤ S or q ≡ 0.
5. `Backward`: integrating f ∈ Osc(A, p, w) on prefix k against μ_k equals integrating some g ∈ Osc(A·B, q, v) on prefix
   t+1, with v_t ≤ Σ_j pathWeight(t, j)·w_j.
6. `Cancellation`: for an unread coordinate t (no opposite partner), |∫ z_t f dμ_k| ≤ B·A·Σ_j pathWeight(t, j)·w_j.
Then a sampling step (Lemma 3, fluctuations on a cube; Mehler variance bound; leverage condition max_i P_ii ≤ J₀ n^{-1/2}
≤ ½) and an induction over the K instructions give the rate.

Λ_n := 1 + max_T M_T(n); π_n := min over positive pivots s of min(q_s(n), D_s(n)) with D_s the Gram diagonal floor.

## What to prove

(A) The explicit form, with quantifier order as in P479 round 6: there are c, c₀, C₀ depending only on the program and
f, such that for every κ ∈ (0, 1/8) and every s there is K with
P_n(|Ave_c f − E_{μ(n)} f| ≥ ν^{-κ}(Λ_n/π_n)^c) ≤ K ν^{-s} for all n with ν ≥ 2 and (Λ_n/π_n)^{c₀} ≤ ν^{1/2}/C₀.

(B) For each invariant 1–6 and the sampling step, its quantitative replacement over an arbitrary profile set I: the
constant as an explicit polynomial in sup_I Λ and sup_I 1/π (degree depending only on the program, p and the step), and
the proof. In particular:
- (1, lower) is non-quantitative; give the quantitative statement actually needed downstream (which f it is applied to;
  whether a bound by π suffices, or a Gram/λ_min floor must be added to π), and prove it.
- the moment bounds B_p as a polynomial in Λ (transposes make row moments grow; check whether this stays polynomial in
  Λ, not in the widths).
- the leverage constant J₀ = poly(Λ, 1/π) explicitly, and why J₀ ≤ √ν/2 is exactly the restriction in (A).
- the induction: how errors compound over K steps (finite K, so a product of K polynomials).

(C) Say which of P479's Lemma 2 constants (pivot separation, relative Stein bounds, path-weighted cancellation) change,
and confirm the corollary: along profiles with ν → ∞, Λ_n = ν^{o(1)} and 1/π_n = ν^{o(1)}, every order tracking holds.

Output: statements first, then proofs, each step at the level of a Lean lemma (no "similarly", every exponent explicit
or bounded by a named program constant).
