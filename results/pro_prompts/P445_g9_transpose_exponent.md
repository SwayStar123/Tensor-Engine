# P445: G9, the sharp concentration exponent of VarDim NETSOR⊤ PL programs with transposes

You are a research mathematician. The problem below is open in a Lean formalization of Greg Yang's Tensor Programs
master theorems. I want complete proofs (or counterexamples) that a formalizer can follow lemma by lemma. Work in plain
mathematics; no Lean is needed. You may read the repository in your working directory with read-only commands
(`git show`, `rg`, `cat`); never modify a file. Background (optional): on branch `origin/pro-answers`,
`results/pro_answers/P444-neon.md` (Theorems 1.3 and 1.7 and Lemmas 0.1–0.7, 1.5, 1.6) and on `origin/cl-p444-referee`,
`results/pro_answers/P444-referee.md`. Everything you need is restated below.

## Setup

- **Classes and widths.** A finite set C of classes; a profile n : C → ℕ; ν := min_c n_c. Balanced box
  𝓑_R = {n : n_c ≤ R ν for all c}, R ≥ 1 fixed.
- **Matrices.** Each matrix A maps class c to class c′, entries i.i.d. N(0, σ_A²/n_c), independent across matrices.
  Instructions may use A or Aᵀ and may reuse a matrix any number of times.
- **Initial vectors** are constant vectors (no random inputs).
- **Program.** Instructions are MatMuls g = A h or g = Aᵀ h, and Nonlins h = φ(g¹, …, g^k; μ) applied row-wise in one
  class, where μ collects earlier scalar moments μ_j = (1/n_c) Σ_α f_j(row α of earlier vectors in class c). Every φ and
  f_j is jointly pseudo-Lipschitz of degree p: |φ(x) − φ(y)| ≤ L‖x − y‖(1 + ‖x‖^p + ‖y‖^p). D = number of MatMuls.
- **Test.** ψ reads the class-c row of G-vars (and possibly broadcast moments); PL of degree p_ψ.
  p_out := max(p_ψ, p) if ψ reads a terminal moment depending on g^D, else p_ψ.
- **Limit.** ℓ_c(ρ; ψ) = E ψ(Z_c(ρ)) from Yang's Z recursion (with Ż for transposes) at ratios ρ, continuous in ρ.
  Ave_c(n; ψ) = (1/n_c) Σ_α ψ(row α). dev(n) := Ave_c(n; ψ) − ℓ_c(n/ν; ψ).
- **The exponent.** For a class 𝒦 of (program, test) pairs, β*(𝒦) is the supremum of β such that for every member and
  every ε ∈ (0, 1] there are C, c > 0, N₀ with P(|dev(n)| ≥ ε) ≤ C exp(−c ν^β) for all n ∈ 𝓑_R with ν ≥ N₀.
  The parameters of the class are (p, p_ψ or p_out, D, transposes allowed, feedback allowed or not).

## Givens (refereed; use them, do not re-derive)

- **(G1) Every-order balanced-box tails.** For every R, s there is K with P(|dev(n)| ≥ ε) ≤ K ν^{−s} on 𝓑_R.
- **(L) Proved lower bound (P444-A Thm 1.3, refereed correct after a fixable gap).** With transposes and PL feedback,
  p ≥ 1: β* ≥ min(1, 2/(p_out+1)) · (p+1)^{−(D−1)}. Proof: a Lipschitz surrogate of the program in the raw Gaussian seed
  Z: projection Π_K onto the operator-norm ball, coordinate clips at thresholds U_t, radial RMS-ball projection of each
  h^t, McShane–Whitney extensions of the feedback moments on ℓ_{2p}-balls; the surrogate's Lipschitz constant is
  Λ_t = C_t Π_{r<t} U_r^p; choosing U_s = Y^{(p+1)^{s−1}/2} balances all bad events at exp(−cY) with
  Y = ν^{(p+1)^{−(D−1)}}; Gaussian concentration (Borell–TIS) plus a median-anchor lemma tied to (G1) finishes. The loss
  is that **every** MatMul multiplies the Lipschitz constant by U^p, whether or not it can refocus a spike.
- **(F) Forward programs (no transposes), sharp.** β_fwd = min(1, 2/(p_out+1)) at D = 1, and min(1, 1/(p+1), 2/(p_ψ+1))
  for D ≥ 2, on all positive profiles. Proof: exact Gaussian conditioning (Cholesky resampling: given the past,
  W x for a new input x is Gaussian with explicit mean and covariance), so coordinate tails stay Gaussian at every layer
  and only Gram fluctuations of |u|^{2(p+1)} integrands matter. Witnesses: |x|^{p_ψ+1}; and g¹ = A1,
  h¹ = |g¹|^{p+1}, g² = B h¹ with test min(|x|, 1).
- **(W1) Refocusing witness (P444-A Thm 1.7, rigorous).** D = 2k, p ≥ 1, test min(|x|, 1):
  g¹ = A₀1, h¹ = ReLU(g¹)^{p+1}; for r = 1..k−1: g^{2r} = A_rᵀ h^{2r−1}, g^{2r+1} = A_r g^{2r},
  h^{2r+1} = ReLU(g^{2r+1})^{p+1}; g^{2k} = B h^{2k−1}. Key identity: (A Aᵀ h)₁ = ‖v‖² h₁ + ⟨v, w⟩ with v = row 1 of A
  independent of (h, rows 2..n), and the reflection v ↦ −v gives P(g₁ ≥ h₁/2) ≥ 1/4 with no bulk control. A spike
  g¹₁ = M (cost e^{−M²}) becomes h^{2k−1}₁ ≳ M^{(p+1)^k}; at M^{(p+1)^k} ≈ √n the readout B moves the empirical
  variance of g^{2k} by Θ(1). Hence β* ≤ (p+1)^{−⌊D/2⌋}.
- **(W2) Polynomial-test witness (P444-B Witness 4; fixed ε proved).** β* ≤ 2/((p_ψ+1)(p+1)^{⌊(D−1)/2⌋}): refocus k−1
  times, then read a single coordinate of size n^{1/(p_ψ+1)} through ψ. The same idea with a terminal moment of degree p
  gives p_out in place of p_ψ.
- **Current state.** (p+1)^{−(D−1)} · min(1, 2/(p_out+1)) ≤ β* ≤ min((p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋}),
  β_fwd). Equal at D = 1, and at D = 2 when p_out ≤ 1. Open for D ≥ 3. At p = 0 the answer is known and
  depth-independent: β* = min(1, 2/(p_out+1)).
- **(S) Schedule calculus (refereed).** If P(|dev| ≥ ε) ≤ C exp(−c ν^β ε^γ) on 𝓑_R, then on ratio schedules
  n_c(m)/w_m → ρ_c > 0 (w_m not monotone), Σ_m exp(−c w_m^β) < ∞ for every c > 0 implies complete convergence, hence
  a.s. under every coupling; "a.s. under every coupling" ⇔ "a.s. under the product coupling" ⇔ complete convergence; and
  Σ exp(−c w_m^β) < ∞ ∀c ⇔ t^{−β} log₊ #{m : w_m ≤ t} → 0. Witnesses with P(|dev| ≥ ε) ≥ c exp(−C ν^β) refute a.s.
  under the product coupling via the second Borel–Cantelli lemma whenever Σ exp(−C w_m^β) = ∞.

## A heuristic spike calculus (mine, unverified: prove it or break it)

Track a single large coordinate ("spike") through the program.
- A fresh MatMul creates a spike M in one coordinate at cost M² (Gaussian tail).
- A Nonlin of degree p maps a localized spike x to ≈ x^{p+1}.
- A MatMul applied to a vector with a localized spike x spreads it into a delocalized perturbation of size x/√n per
  coordinate along a row/column of the matrix. A delocalized perturbation of size s ≪ 1 passes a Nonlin only linearly
  (φ(b + s z) − φ(b) ≈ φ′(b) s z), and its first-order effect on any class average is O(s/√n); the average moves by
  Θ(1) only when s ≳ 1, i.e. once some localized spike reaches ≈ √n before a MatMul.
- The transpose of the matrix that spread the spike refocuses it: (A Aᵀ h)₁ ≈ ‖v‖² h₁. This takes two MatMuls per
  amplification. A A (no transpose) does not refocus ((A²)₁₁ = O(1/√n)).
- A moment or test reads a localized spike x of a G-var as x^{q}/n with q = p+1 (moment) or p_ψ+1 (test).
- Bulk alternatives seem costlier: k spikes cost k M²; an outlier singular value or row norm costs Θ(n); a large entry
  A₁₁ = a/√n costs a² but multiplies a spike by a/√n.
- The referee of P444 noted: when the spike exceeds √n, a Nonlin between Aᵀ and A amplifies again,
  (A φ(Aᵀ h))₁ ~ h^{p+1}/n^{p/2}. My reading is that this regime does not matter, because a spike of size √n already
  moves the average; check this.
- Also check the coherent mean channel: if g¹ = A1 has g¹₁ = M, row 1 of A has mean M/n, so (Aᵀφ(A1))_j has a mean
  shift ≈ M^{p+2}/n in every coordinate (cost n^{2/(p+2)} for a Θ(1) shift: worse than spreading, but check whether such
  coherent channels can compound with refocusing at larger D).

Under this calculus the conjecture is

  **β*(D, p, p_out) = min( (p+1)^{−⌊D/2⌋},  2/((p_out+1)(p+1)^{⌊(D−1)/2⌋}),  β_fwd )**  for p ≥ 1, transposes allowed,

i.e. the current upper bound is sharp and the loss is in the proof of (L). The smallest open case is D = 3, p_out ≤ 1:
lower (p+1)^{−2}, upper (p+1)^{−1} = β_fwd(D ≥ 2).

## Targets, in priority order

### T1. D = 3 exactly (most important first step)
Determine β* for D = 3 (p ≥ 1, transposes, with and without feedback, bounded Lipschitz tests and polynomial tests).
Either prove β* = min(1/(p+1), 2/((p_out+1)(p+1)), β_fwd) with a complete concentration proof, or exhibit a witness
program beating it (with a rigorous lower bound P(|dev| ≥ ε) ≥ c exp(−C ν^{β′})).

### T2. Every D: the exact β*, with matching witnesses
Prove the conjecture (or the corrected truth) for every D ≥ 3, with and without moment feedback. The proof must work
uniformly on balanced boxes, for every program in the class (arbitrary matrix reuse, both orientations, multiple classes,
jointly PL Nonlins reading several G-vars and moments). Suggested routes, your choice:
- **Conditioning (Bolthausen / Bayati–Montanari).** Condition each matrix on the linear constraints already revealed
  (A x^a = y^a, Aᵀ u^b = z^b); the conditional law is a projection-corrected fresh Gaussian. Show that coordinate tails of
  g^t are exp(−c U^{2/(p+1)^{r(t)}}) where r(t) counts refocusings, and that the Gram/empirical-law fluctuations have the
  forward exponents. This is the natural extension of the forward proof (F).
- **Refined surrogate.** Keep the Lipschitz-surrogate route of (L) but charge U^p only where refocusing can occur, e.g.
  separate the delocalized part (controlled by RMS norms) from the localized part (controlled by ℓ_∞ with a refocusing
  depth).
- Any other route (chaos tails, Latała, decoupling) is welcome.
If the exact class exponent is out of reach, prove the sharpest lower bound you can (e.g. β* ≥ (p+1)^{−⌈D/2⌉} or
anything strictly better than (L) at D = 3), and say exactly where the argument stops.

### T3. The iff schedule condition
With β* from T1/T2, state and prove: on every ratio schedule, a.s. convergence for the whole class (D, p, p_out,
transposes) under every coupling ⇔ Σ_m exp(−c w_m^{β*}) < ∞ for every c > 0 (using (S)). Make each witness explicit,
with its probability lower bound valid for ε in an explicit range, and note which witness attains which term of the min.

### T4 (going further). A per-program exponent
Define a graph invariant of a single program (e.g. the maximal refocusing depth along spike paths, with readout
costs) and prove that the program's own concentration exponent equals a formula in it. This is what an engine would
compute for a user's network. Also say whether p_ψ, p_out and feedback enter only through the final readout.

## What to deliver

- For each target, a clearly stated theorem or counterexample with every hypothesis explicit.
- A lemma-by-lemma proof: precise statements, explicit or traceable constants; cite each known inequality by name in its
  exact form (Borell–TIS, Gaussian conditioning lemma, Hanson–Wright, hypercontractivity, Latała, Borel–Cantelli).
- Mark any uncertain step. An honest "this step is open, here is why" beats a false proof. No mid-proof "wait" repairs
  in the final text: redo the statement instead.
- Then go further: if you see the most valuable generalisation (e.g. T4, or a single theorem subsuming (F), (L) and the
  witnesses), pursue it and say what it would buy.
