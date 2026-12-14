# P482: Theorem 3 (θ-smooth feedback on the Dyck region), formalisation-ready

Goal: a complete, formalisation-ready proof of P479's Theorem 3 and Lemma 3.1 (θ-smooth scalar feedback on simple usage
graphs), written as an extension of the invariant structure of the formalised Theorem 1 (described in P481, "Setting (as
formalised)"; reproduced below in brief). The referee accepted Theorem 3 "with fixes (sketch)": the (T_k) induction, the
three extra error terms and the derivative-weight bound w_v(∂_θH) are informal. Where a step needs a different
invariant than the ones below, give the replacement and its proof; where a claim is false as stated, give a
counterexample and the corrected statement.

## Setting

Simple usage graph, interleaved scalars in program order. Moments θ_ℓ = Ave_{c_ℓ} ψ_ℓ(u_i; θ_{<ℓ}) read rows of steps
before ℓ; scalar maps θ_ℓ = Φ_ℓ(θ_{<ℓ}); gates φ_k(z; θ_{<k}). Convention II scales (σ = 1, Stein factor = profile ratio
on each edge). The centre θ*(n) is the sequential population recursion at the ratios of n. L scalars. Hypotheses (F0)
locally bounded Φ; (F1) φ, ψ jointly Borel, C^{L+1} in θ, all θ-derivatives of order ≤ L+1 polynomially bounded in z
locally uniformly in θ; (F2) Φ_ℓ continuous near the compact closure of the limiting inputs; (Z) each step is a.e. zero
for θ near the centres or has positive-measure support at every centre (F3′). Theorem 3: Theorem 1's every-order
tracking holds on D_R for every (F1) test f(u; θ̂), and θ̂_ℓ − θ*_ℓ(n) → 0 w.h.p. (every order) on D_R. Lemma 3.1:
inf_{D_R} q*_s > 0 iff (F3′) at s.

## Formalised invariants of Theorem 1 (θ-free, uniform over an index set I = D_R of profiles)

RegularLaws (uniform polynomial moments; non-quantitative positivity floor for Borel f ≥ 0), PivotBounds (q_k ≥ l > 0
on I or q_k ≡ 0; q_k ≤ S), SteinBound (|d_{k,t}| ≤ B · refocusing sum), Osc A p w (growth A(1+|u|)^p and coordinate-j
oscillation A·w_j·(1+|(u,v)|)^p), Transition (Gaussian extension with mean in an Osc class), Backward (integrating an
Osc(A,p,w) function on prefix k equals integrating an Osc(AB,q,v) function on prefix t+1 with v_t ≤ Σ pathWeight·w),
Cancellation (|∫ z_t f dμ_k| ≤ B·A·Σ pathWeight·w for unread t), the cube fluctuation lemma (already uniform in a
C^{p₀} parameter), then the §1.5 induction over instructions.

## What to deliver

(A) The θ-parametrised invariants: the family predicate replacing Osc (θ in a compact set, derivative weights for every
∂^α_θ of order ≤ L+1), the parametrised Transition/Backward/Cancellation, each with its proof, stated so that L = 0
recovers the θ-free version verbatim.
(B) Lemma 3.1 as a standalone compactness lemma over the parametrised population (subsequence, pointwise density
convergence, Scheffé, uniform integrability), with every limit and measurability step explicit.
(C) The (T_k) induction and the three extra error terms (gate inputs at θ̂, Stein input at θ̂, tests and gates at θ̂),
including the precise uniform-in-θ-ball statement of (A_k), (R_k) and how θ̂ is substituted on the event E; the bound
w_v(∂_θH) ≤ C|a|(w_v + w_k(1+|a|)1{v∈in(t′)}) proved.
(D) The final rate: every-order tracking B/ν^s for fixed ε, and θ̂ → θ* at every order, on D_R.

Statements first, then proofs at the level of Lean lemmas (no "similarly"; every constant named and its dependence
stated). Say explicitly which parts of Theorem 1's proof are reused unchanged.
