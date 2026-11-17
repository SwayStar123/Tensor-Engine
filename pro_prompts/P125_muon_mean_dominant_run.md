# The orthogonalised momentum step with a dominant mean: spiked random-matrix theory and the batch / duration rule

You are asked for mathematics that will be implemented in a theory-only engine and then checked numerically and, where
possible, formalised. State every result as a theorem or proposition with explicit hypotheses, explicit constants or
explicit error terms, and mark anything heuristic as such. Proofs or proof sketches with the key estimates are wanted;
cite the random-matrix results you use precisely (author, year, theorem number, and the exact hypotheses).

## 1. The executed step

A parameter is an n × m real matrix W (write N = min(n, m), M = max(n, m), aspect ratio c = N / M ∈ (0, 1]). At step t
the optimizer receives a minibatch gradient

    g_t = G(W_t) + ξ_t / √B,      ξ_t iid, E ξ_t = 0, Cov(vec ξ_t) = Σ,

with B the batch size. Muon forms a Nesterov momentum with fixed μ ∈ (0, 1) (default μ = 0.95, the "fixed memory"
class: μ does not move with B or D):

    M_t = μ M_{t-1} + g_t,     X_t = g_t + μ M_t = Σ_{j≥0} h_j g_{t-j},   h_0 = 1 + μ,  h_j = μ^{j+1} (j ≥ 1),

so Σ h_j = 1 / (1 - μ) and Σ h_j² = (1 + μ)² + μ⁴ / (1 - μ²). It then steps

    W_{t+1} = W_t - η · Φ(X_t),

with Φ one of
- (P) the polar factor: Φ(X) = U Vᵀ for X = U S Vᵀ (thin SVD), the steepest-descent direction for the spectral norm;
- (Q) the executed Newton–Schulz quintic: Y_0 = X / (‖X‖_F + ε), then 5 times Y ← a Y + (b Y Yᵀ + c (Y Yᵀ)²) Y with
  (a, b, c) = (3.4445, −4.7750, 2.0315), Φ(X) = Y_5. On singular values this is s ↦ q(s / ‖X‖_F) with
  q = p∘p∘p∘p∘p, p(s) = a s + b s³ + c s⁵ (q is not monotone: q′(1/160) < 0; q(s) ∈ roughly [0.68, 1.13] on its
  converged band; q′(0) = a⁵ ≈ 487).

Both are scale invariant (degree 0 in X), and both act on singular values with the singular vectors of X unchanged.

## 2. The filtered state: a mean plus noise

Over a window shorter than the parameter's drift (the stationary, slowly moving reading), X_t = Μ + Z_t with

- the filtered mean Μ = (Σ h_j) Ḡ, Ḡ the mean gradient over the window (deterministic at this order);
- the filtered noise Z_t = B^{-1/2} Σ_j h_j ξ_{t-j}: centred, Cov(vec Z) = (Σ h_j²) Σ / B, and Z_t, Z_{t+k} correlated
  with lag covariance (Σ_j h_j h_{j+k}) Σ / B.

The base model for the noise law, in increasing generality:

- (N0) iid Gaussian entries: Σ = σ² I, so Z has iid N(0, s²) entries, s² = σ² Σh_j² / B.
- (N1) separable (Kronecker) Gaussian: Σ = Σ_R ⊗ Σ_C with bounded spectra.
- (N2) Gaussian with a variance profile, or a finite-rank-plus-floor covariance ("spikes over a per-entry floor",
  the law the engine fits from minibatch gradients).
- (N3) non-Gaussian entries with finite fourth (or higher) moments: universality.

Write the mean's SVD as Μ = Σ_{k=1}^{r} θ_k u_k v_kᵀ (r ≤ N may equal N), with the mean's spectrum either
(S1) a fixed number r of spikes, θ_k = θ̂_k s (n m)^{1/4} with θ̂_k fixed as n, m grow, or (S2) a full-rank mean
whose empirical singular-value law converges (e.g. a power-law spectrum θ_k ∝ k^{-α}, the shape real gradients have).

The mean-to-noise ratio is measured in two ways that differ, and the difference is the point of this problem:
- RMS ratio: ρ_RMS = ‖Μ‖_F / (s √(n m)) (the per-entry ratio; the engine currently decides "mean dominant" by
  ρ_RMS > 1 after the filter multiplies the per-step ratio by Σh / √(Σh²) ≈ 5.7 at μ = 0.95);
- spectral ratio: each θ_k against the noise's BBP threshold θ_c = s (n m)^{1/4} (iid case), with bulk edge
  s(√n + √m).

## 3. What is wanted

### 3.1 The step's law at a dominant mean (the main result)

For Φ = (P) and Φ = (Q), with X = Μ + Z under (N0) first, then (N1)–(N3):

(a) **Expected step.** By bi-orthogonal equivariance under (N0), E Φ(Μ + Z) = Σ_k φ_k u_k v_kᵀ (spectral directions of
Μ; φ_k = 0 on Μ's null directions). Give φ_k in closed form or as an explicitly computable deterministic equivalent
(fixed-point equations plus a one-dimensional integral), as a function of θ_k, the rest of Μ's spectrum, s, n, m.
  - For spikes above threshold: the outlier singular value (Benaych-Georges–Nadakuditi 2012 type formula), the
    overlaps |⟨û_k, u_k⟩|², |⟨v̂_k, v_k⟩|², and — essential for polar — the contribution of the **bulk** singular
    pairs to u_kᵀ Φ(X) v_k (n of them, each O(1/n), summing to O(1): this does not vanish and must be included).
  - Below threshold: the linear-response regime φ_k ≈ χ θ_k with the susceptibility χ (the noise-dominant regime the
    engine already treats; give χ for (P) and (Q) in closed form: it should match E⟨Φ(Z), Z⟩ / (s² n m) · (·)).
  - For a full-rank mean (S2): the deterministic equivalent of E Φ(Μ + Z) = U_Μ f(S_Μ) V_Μᵀ via the
    information-plus-noise resolvent (Dozier–Silverstein 2007; Hachem–Loubaton–Najim 2007) and an integral
    representation of the matrix function (for (P): X (XᵀX)^{-1/2} = (2/π) ∫_0^∞ X (XᵀX + t²)^{-1} dt). Give f.
  - For (Q): the Frobenius normalisation concentrates; reduce E Φ_Q to the scalar map q applied through the same
    deterministic equivalent and state the error, including what happens to singular values that land in q's
    non-monotone region near 0.

(b) **Alignment and size.** cos∠(E Φ, Μ) = ⟨E Φ, Μ⟩ / (‖E Φ‖_F ‖Μ‖_F), the descent rate ⟨E Φ, Ḡ⟩, and the split
‖Φ‖_F² = ‖E Φ‖_F² + E‖Φ − E Φ‖_F² (for (P) the total is exactly rank(X) = N a.s.). Give each term's leading order and
first correction in s² / θ².

(c) **Fluctuation.** The covariance of Φ(X) − E Φ(X) projected on Ḡ (the quantity the SDE's diffusion reads), and its
lag correlation across steps t, t + k (X_t and X_{t+k} share the filter window: correlation Σ_j h_j h_{j+k} / Σ_j h_j²).
In the dominant regime the delta method Φ(Μ + Z) ≈ Φ(Μ) + DΦ(Μ)[Z] should apply in Μ's strong directions; say exactly
where it fails (rank-deficient Μ: the N − r null directions of Μ are pure noise, and Φ maps them to O(1) singular
values that do not shrink with B).

(d) **The crossover.** One formula (or one deterministic equivalent) for φ_k that is uniform across the three regimes —
noise-dominant (all θ_k ≪ θ_c), crossover (θ_k ≈ θ_c), mean-dominant (θ_k ≫ θ_c) — so that a rule built on it has no
gap between the regimes. Give the crossover's width in θ / θ_c at finite n, m, and whether a sharp BBP phase transition
in E Φ exists (the outlier's overlap has a kink at θ_c; does φ_k, which also collects bulk contributions, stay smooth?).

### 3.2 Finite-size errors

For every deterministic equivalent: an explicit bound on |φ_k − φ_k^{det}| (and on the alignment, fluctuation) in terms
of n, m, s / θ, r and the noise law's moments — e.g. O(1 / N) for smooth functionals, O(N^{-1/3}) or worse near the
edge or at θ ≈ θ_c — with constants where you can, and the hypotheses (Gaussian vs. universality, spike multiplicity,
separation from the edge). The engine reads these at shapes as small as 32 × 32 and as large as 8192 × 32768; say for
which shapes the leading term is reliable to 5 %.

### 3.3 Batch and duration

Along the iso-horizon family the user scales B and the token count D, with D / B steps, the mean force scaling as
Ḡ ~ σ D^{-1/2} relative to the per-sample noise σ (so the per-step ratio is ~ √(B/D) up to a base constant ρ_0), the
displacement O(1), μ fixed. The noise enters only through s² = σ² Σh_j² / B (and the lag kernel), the mean through
Ḡ Σh_j.

(a) Using 3.1, write the drift m(B, D) = −⟨E Φ, ∇L⟩ per step and the diffusion per step, and derive the lr rule η*(B, D)
that keeps the trained trajectory's law fixed: in the noise-dominant regime the engine's existing rule
η* = √(B/D) · G(B/D); in the mean-dominant regime the drift is O(1) and B-independent at leading order, which suggests
η* ∝ B / D. Prove or correct this, with the first correction in s² / θ² and its exponent shift
Δ = d log(η* / (B/D)) / d log(B/D).
(b) Give the unified rule η*(B, D) = (B / D) / Φ̄(ρ(B/D)) (or the correct replacement), with Φ̄ the weighted response
of 3.1(d) and ρ the filtered ratio, covering the crossover, and its local exponent at any base point.
(c) A checkable premise: from the momentum (Σh, Σh², the lag kernel) and a declared mean spectrum and noise law
(spikes over a floor, per (N2)), decide which regime holds over declared ranges of B and D, with a certified
margin. Give the decision rule and its error.
(d) Rank deficiency: if Μ has rank r < N the null directions carry an O(1) pure-noise step every step. Show whether this
changes η*'s exponent (I expect not: at η ∝ B/D its accumulated displacement is O(√(B/D)) against an O(1) drift) and give
its constant-level effect on the loss.
(e) The normalised-sphere analogue: Φ_S(X) = R · T(X) / ‖T(X)‖_F with T an entrywise map (Adam at fixed betas, or
sign), projected to the tangent space of the sphere of radius R. Show that per-entry mean dominance plus the
concentration of ‖T(X)‖_F (relative fluctuation O(1/√(n m))) linearises it at the mean, and state the error.

### 3.4 Sanity anchors

- Pure noise, (N0), square n = m: E⟨Φ_P(Z), Z⟩ = E‖Z‖_* = s n^{3/2} · 8/(3π) + o(·) (the quarter-circle mean).
- Rank-one Μ = θ u vᵀ, (N0), square: above θ_c = s √n, the outlier σ̂ = s√n (θ/θ_c + θ_c/θ) and
  |⟨û, u⟩|² = 1 − (θ_c/θ)⁴ / (1 + (θ_c/θ)²)… (check and correct these against Benaych-Georges–Nadakuditi; I
  recall the form only roughly).
- Muon at μ = 0.95: Σh = 20, Σh² ≈ 12.16, Σh / √Σh² ≈ 5.74.

## 4. Beyond

You are invited to go further where it helps the engine: non-Gaussian heavy-tailed gradient noise; the NS quintic's
partially converged small singular values as a separate regime; time-correlated filtered states (the bulk's singular
vectors rotate slowly over the filter window — what does that do to the fluctuation's lag correlation?); a sharper
statement than the delta method for the Fréchet derivative of the polar factor (the Sylvester / Daleckii–Krein form,
(DΦ_P(Μ)[Z])_{ij} in Μ's singular basis = (Z_{ij} − Z_{ji} … ) / (θ_i + θ_j)…); weight decay or a spectral-norm ball
on top; and anything showing the problem as posed is wrong (say so plainly — a correct "the premise fails because…"
beats a forced answer).

## 5. Addendum: the regime moves within one run (measured)

The shipped Muon (μ = 0.95, quintic) on a quadratic g = h D^{-1/2}(W − W*) + σξ/√B (32 × 32, 32 × 96; W₀ − W* with a
flat, rank-one or k^{-1} spectrum; per-entry per-step ratio 0.5 at the base, filtered ratio 2.87) along the iso-horizon
family, D/B × 1 … 16: the optimal lr depends on B/D only (fixed batch and fixed tokens agree to 0.01 octave), but its
local exponent per halving of B/D is 0.84, 0.55, 0.53, 0.51 (flat), 0.75, 0.69, 0.74, 0.93 (k^{-1}), 1.07, 0.95, 0.73,
0.74 (rank one). The base-point response Φ̄(ρ) of §3.1 alone predicts 0.94, 0.93, 0.81, 0.62 for flat: the force
H(W_t − W*) decays as the iterate relaxes, so a run that starts mean-dominant ends noise-dominant. Wanted: the rule
η*(B, D) when the filtered ratio is a function of time along the deterministic trajectory (ρ_t = ρ₀ e^{−∫ rate}, the
rate itself set by η Φ̄(ρ_t)), i.e. the optimum of the final loss over η for the coupled ODE of the drift with the noise
floor, its local exponent in B/D, and a condition, readable from (ρ₀, the contraction over the run, the spectrum), for
the run to stay in one regime. Note also that the quintic's Φ̄ is not monotone in ρ for a rank-one mean
(q(θ/‖X‖_F) → q(1) ≈ 0.70 as ρ → ∞, above 1 at moderate ρ).

## The same rule on the sphere (HyperP)

On the sphere the step is retracted: W ← r·(W − ηU)/‖W − ηU‖_F, with U the orthogonalised step and r the fixed radius.
At a small angle to the target, the retraction is the identity to first order and the tangent projection removes the
radial direction. The flat model then applies on an (nm − 1)-dimensional space, with the curvature rescaled by the
radius. From a large starting angle θ₀, the force goes like sin θ, so the mean-and-covariance recursion does not close
as it does on the flat quadratic. The noise floor that sets the arrival point is also reached under the retraction's
own curvature. Wanted:
- the large-angle theory: a deterministic angle ODE with a fluctuation expansion and an explicit error bound, or a new
  closure;
- the batch / duration rule it implies for the learning rate at which the run first reaches the minimum;
- the crossover between the small-angle and large-angle readings, as a function of θ₀, B, D, μ and the declared spectra.

## Scope

Give the complete theory, as far as it goes. Be ambitious: prove general theorems and go beyond these targets wherever the mathematics leads, including the in-run crossover from mean-dominant to noise-dominant as the iterate converges. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.
