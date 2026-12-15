# P486: uniform nondegeneracy on the Dyck region under arbitrary reuse (Corollary 2*(2))

Goal: a complete, formalisable proof of P479 Corollary 2*(2), which P479 only sketches. Give full proofs; where a claim
below is false, give a counterexample and the corrected statement. Prefer a quantitative bound to compactness.

## Setting (as formalised)

Moment-free Tensor Program (no scalar feedback), K vector instructions, arbitrary reuse of the matrices, Convention II
scales, profile n of width ratios. All population pivots at n are positive on the prefix ("no zero pivots").
D_R = {n : max_T M_T(n) ≤ R} is the Dyck region (M_T the refocusing-tree monomials). The following are proved and
formalised (P479 Lemma 2*, Corollary 2*(1)):
- Hat representation: the population row law at step k is hatLaw_n.map(rowOf_n), where hatLaw is a product of
  centred Gaussians whose variances are the earlier pivots q_j(n), and rowOf_n is unit-triangular: row_t = hat_t +
  (Yang shift) γ_t Σ_{r<t opposite} κ_{t,r}(n)·x_r + regression part, the coefficients being functions of earlier rows.
- Pivot: q_k(n) = ∫ (g_k − Σ_{a retained earlier} c_{k,a}(n) g_a)² d(lawAt_n k), the squared residual of the gate
  input after regression on earlier retained inputs; g_t are fixed Borel gates of polynomial growth with polynomially
  bounded coordinate oscillation (the class `Osc`), reading declared coordinates.
- Corollary 2*(1): with ρ(n) ≥ size(n) = Λ(n)/π(n) (Λ = 1 + refocusing monomials, π = smallest pivot, capped at 1),
  every coefficient (κ, c, Yang links) and every moment of hats and rows is ≤ B ρ^c, constants depending on the
  program only.

P479 Corollary 2*(2) asserts that on D_R the pivots have a uniform positive floor (and λ_min of the retained Gram
blocks is uniformly positive), "by Lemma 2(2)'s compactness: the row density is everywhere positive and pointwise
continuous in the bounded parameters; the zero-pivot pattern is ratio-independent".

## Questions

(Q1) **Is the corollary true as stated?** Pointwise positivity of every pivot at every n ∈ D_R, plus boundedness of
the parameters, does not by itself give a uniform floor: the floor could degrade along a sequence n_h ∈ D_R whose
parameters converge to a limit not realised by any n. Either prove that every limit point of the parameters
(q, c, κ, γ) along D_R gives a positive limit pivot, or give a program and sequence where pivots → 0 on D_R with no
zero pivot anywhere, and state the corrected corollary (e.g. under which structural condition it holds).

(Q2) **Proof route.** If true, give the proof in lemmas a formaliser can follow:
- (a) the variational form q_k = inf_c ∫ (g_k − Σ c_a g_a)² dν (or what replaces it with the Yang shift present);
- (b) that rowOf at a limit parameter preserves null sets of the Gaussian hat law (unit-triangular map with Borel
  coefficients; is this enough, or must the coefficients be continuous?), so a gate nonzero on a Lebesgue-positive set
  keeps a positive pivot at the limit;
- (c) continuity of n ↦ pivot in the parameters, uniformly on D_R, using only the `Osc` regularity of the gates (they
  are Borel, not continuous), or an alternative that avoids continuity.

(Q3) **Quantitative alternative.** Is there a direct lower bound q_k(n) ≥ f(R, earlier floors) > 0 on D_R, by
induction over k: from floors q_j ≥ ℓ_j (j < k) and parameters ≤ B(R), show the row law dominates a fixed
Gaussian-type minorant on a ball, and the residual is bounded below by its ∫ over that minorant? Under what condition
on the gates (they need not be polynomial; e.g. "g_k is not a.e. equal on the active coordinates to a combination of
earlier retained inputs, uniformly in the coefficients over a compact set")? Such a route (a parametrised minorant)
is preferred for Lean.

(Q4) State exactly the hypothesis on the program under which the uniform floor holds, in a form checkable from the
gates and the reuse pattern, and say whether "every pivot positive at every n ∈ D_R" is implied by it.
