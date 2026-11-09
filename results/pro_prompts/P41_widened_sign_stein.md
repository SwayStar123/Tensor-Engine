# Widened Stein identity for sign updates: bounded-kurtosis inputs and log-concave remainders

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need, and give every constant explicitly in terms of
the parameters named (κ, C, …), not "some constant".

## Setting

A sign-like optimizer (Adam at its first step, sign descent, Lion) updates a weight W ∈ ℝ^{m × n} by
ΔW_ij = sign(G_ij) (sign 0 = 0), where G = Σ_p g_p x_pᵀ is the gradient summed over positions. The update acts on a
tested input x ∈ ℝ^n, one of the positions' inputs. Split off that input's own contribution in row i:
G_ij = c_i x_j + R_ij, where c_i is the row's coefficient on x (normalised so that E x_j² = 1) and R_ij collects the
other positions. The output change in row i is

  y_i = Σ_{j=1}^{n} x_j sign(c_i x_j + R_ij),

and its size relative to the "diluted" prediction is what the engine reads. Fix a row and drop the index i.

**Effective positions.** Define P_eff ≥ 1 by c²/(c² + v) = 1/P_eff, where v is the conditional variance scale of R
introduced below.

## Given results (you may use them)

- **Gaussian Stein identity (proved in Lean, `sign_stein_identity`, claim `sign_update_coherence`).** If x ~ N(0, 1),
  R ~ N(0, v) independent of x, v > 0, then μ := E[x sign(cx + R)] = √(2/π) c/√(c² + v). If moreover the pairs
  (x_j, R_j) are iid over j, then exactly E y² = n² μ² + n(1 − μ²), so (2/π)(n²/P_eff) + (1 − 2/π)n ≤ E y² ≤
  n²/P_eff + n: E y² ≍ n + n²/P_eff, the RMS gain exponent max(f − p/2, f/2) for n = N^f, P_eff = N^p.
- **Covariance-based P_eff is not a law of the covariance alone (engine finding).** Non-Gaussian coordinates can have a
  coherent covariance while the sign action is incoherent; the general quantity is the actual-transform response
  fraction μ itself.

## Questions

1. **Scalar two-sided bound.** Let x be a real random variable with E x² = 1 and E x⁴ ≤ κ, and let R be such that,
   conditionally on x, R is symmetric and log-concave with Var(R | x) ∈ [v/C, Cv] almost surely (v > 0, C ≥ 1).
   Prove that for every c ∈ ℝ

     a(κ, C) · |c|/√(c² + v) ≤ |μ| ≤ b(C) · |c|/√(c² + v),  μ = E[x sign(cx + R)],

   with explicit a, b > 0, and that sign μ = sign c. (Possible route: μ = E[|x| · P(|R| < |c x| | x)] sign c, two-sided
   small-ball bounds for symmetric log-concave laws, Paley–Zygmund for |x|.) Show the dependence on κ is necessary
   (a sequence of laws with E x⁴ → ∞ and μ√(c² + v)/|c| → 0) and that log-concavity cannot be dropped (a symmetric R
   with the stated variance for which the ratio is unbounded, e.g. an atom at 0).

2. **Weakest hypothesis on R.** Show that the proof of 1 only needs the two-sided conditional small-ball bound
   q_1 min(1, t/√v) ≤ P(|R| ≤ t | x) ≤ q_2 min(1, t/√v) for all t > 0 (plus symmetry of R given x), and give a and b in
   terms of q_1, q_2, κ. Is symmetry needed, or does a bound on the conditional median |med(R | x)| ≤ θ√v suffice
   (with what loss)?

3. **The sum.** Assume the pairs (x_j, R_j) are independent across j, each satisfying 1's (or 2's) hypotheses with the
   same constants. Prove two-sided bounds

     A (n + n²/P_eff) ≤ E y² ≤ B (n + n²/P_eff)

   with explicit A, B depending only on (κ, C), and the concentration statement y² ≥ A′(n + n²/P_eff) with probability
   ≥ 1 − δ for an explicit (A′, δ) (a small-ball bound for y, not just its second moment: the engine needs the action
   not to cancel).

4. **The engine's model in this language.** Let (x_{1,j}, …, x_{P,j}) be iid over j, jointly centred Gaussian across
   positions with covariance Σ (P × P), x = x_1 the tested input, and g ∈ ℝ^P fixed. Then G_j = Σ_p g_p x_{p,j}. Show
   that with x normalised to E x² = 1, c = (Σ g)_1/√Σ_11 and v = gᵀ(Σ − Σ e_1 e_1ᵀ Σ / Σ_11) g the remainder R is
   centred Gaussian and independent of x (the regression residual), so 1–3 apply with κ = 3, C = 1, and P_eff =
   (c² + v)/c². Express P_eff through Σ and g (we expect P_eff = (gᵀΣg) Σ_11 / (Σg)_1², unbounded as (Σg)_1 → 0), and
   give conditions on (Σ, g) under which P_eff = Θ(P) (e.g. positions uncorrelated, |g_p| comparable) and under which
   P_eff = O(1) uniformly in P (e.g. equicorrelated positions with correlation bounded below and g_p of one sign).

5. **Beyond log-concavity (research; OPEN acceptable).** Let instead x_{p,j} = φ(h_{p,j}) with h jointly Gaussian as
   in 4 and φ ∈ {relu, tanh, gelu}. Then R | x is in general neither symmetric nor log-concave (relu: an atom). Does
   |μ| ≍ |c|/√(c² + v) still hold, with c, v the covariance-based quantities, uniformly in P and g? Prove it, or give an
   explicit (φ, Σ, g) family along which the ratio of μ to the covariance prediction tends to 0 or ∞, and give the
   correct response fraction for that family. (Rows (x_j, R_j) dependent across j, as in a real network where features
   share inputs, are a further open case; say what you can.)

## What it discharges

- **Engine assumptions** (`tensor_engine/assumptions.py`): `CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE` ("conditionally
  Gaussian update coherence": the covariance-based P_eff reading for sign-like updates), on its Gaussian-input part and
  on every law covered by 1–2; `TESTED_USE_NONCANCELLATION` ("tested-use noncancellation": the action is at least a
  fixed fraction of rms(U) rms(x) √(n + n²/P_eff)) for direct uses, from 3's small-ball bound. `declared P_eff` stays a
  declaration; 4 says what it is in terms of the covariances.
- **Shipped rule / claim tied:** `sign_update_coherence` (read by `rules.update_gains`, structure `sign`): its Lean
  statement would widen from Gaussian x and R to the hypotheses of 1–3, with explicit term constants in place of
  2/π and 1 − 2/π.
- **Reach:** conditionally Gaussian update coherence 146 models, tested-use noncancellation 119.
