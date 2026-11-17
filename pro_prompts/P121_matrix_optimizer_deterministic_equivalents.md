# Deterministic equivalents for first optimizer steps on a structured Gaussian gradient

You have no access to the code this is for. Everything you need is defined below. I want **complete, implementable
theory**: formulas (fixed-point equations, integrals), the numerical scheme that evaluates them reliably, and
**finite-size error statements**. Where you can prove a non-asymptotic bound, prove it (explicit constants, or a
constant you name and say how to compute); where you cannot, give the rate, the exact assumptions it rests on, and the
leading correction term if it is computable. Mark every step that is heuristic (e.g. a universality claim) as such.
Do not use simulation as an input anywhere: everything must be computable from the parameters below.

## 1. The gradient law

A weight matrix of shape m x n is used at K = B T positions ("uses": B sequences of T positions, sequence-major). Its
summed first-step gradient is

    G = k Δ Xᵀ   (m x n),   Δ ∈ R^{m x K} (backward signals),   X ∈ R^{n x K} (inputs),

with Δ and X independent, centred Gaussian, **separable covariance**:

    Cov(Δ_iu, Δ_jv) = σ_δ² r_i 1[i=j] Γ_uv,        Cov(X_ju, X_lv) = σ_x² c_j 1[j=l] S_uv.

* r ∈ R^m_{≥0}, c ∈ R^n_{≥0}: row / column variance profiles, each normalised to mean 1 (the eigenvalues of the
  feature covariances; often all ones, "flat"; otherwise arbitrary measured vectors, possibly with a few large values).
* Γ, S ∈ R^{K x K}: positive semidefinite use covariances with unit mean diagonal, of **block form**
  `I_B ⊗ E + 1_B 1_Bᵀ ⊗ F` with E, F ∈ R^{T x T} (within-sequence part E + F on diagonal blocks, between-sequence
  part F off them). Typical: S = equicorrelated within a sequence (ρ), a smaller constant ρ' across sequences;
  Γ = I_K, or structured (causal attention makes Γ, S Toeplitz-like within a sequence). F may be rank one (a part
  shared by all uses: a spike).
* Only the **shape** of G's law matters for most functionals below; G is rescaled so that ‖G‖_F² equals its
  predicted mean E‖G‖_F² = k² σ_δ² σ_x² (Σ_i r_i)(Σ_j c_j) tr(ΓS) (treat the target ‖G‖_F as a known number F;
  say where rescaling by the realised versus the expected norm changes a functional at the order you track).
* Since Δ = R^{1/2} Z₁ Γ^{1/2}, X = C^{1/2} Z₂ S^{1/2} (Z i.i.d. N(0,1)), and Z₁, Z₂ are rotation invariant on the
  K side, the singular values of G have the law of those of `R^{1/2} Z₁ Σ Z₂ᵀ C^{1/2}` with Σ² = diag(eig(ΓS))
  (a "double-scattering" product). Functionals involving X itself (sections 3, 5) do **not** reduce this way.
* Regimes that all occur, at finite sizes: m, n ∈ [8, 16384]; K ∈ {1, 2, …, 10⁵}; aspect ratios m/n from 1/8 to 64;
  K ≪ min(m, n) (G has rank ≤ K: its K nonzero singular values are what matter), K ~ m, n, and K ≫ max(m, n)
  (G close to a Gaussian matrix with variance profile r_i c_j; the current code switches to that at K > 8 max(m, n)).
* Lookup (embedding) case: no X; G has independent Gaussian columns, column j with variance proportional to a given
  energy e_j (counts of a token, possibly zero: inactive columns), rows profile r.
* Population mean: optionally G ← G_noise + μ 1_m 1_nᵀ + μ_sd W, W i.i.d. N(0,1) independent (a rank-one all-ones
  spike plus independent entry noise), with G_noise rescaled to a given Frobenius norm first.
* K = 1 is exactly rank one and has closed forms already; you can assume K ≥ 2 where useful, but your formulas must
  remain correct (or say how they degenerate) as K → 1.

## 2. Spectral steps (functions of the singular values)

Write s_1 ≥ … ≥ s_r (r = min(m, n)) for G's singular values and t_j = s_j / ‖G‖_F. Needed, each as an expectation
over the law of §1 at the given finite m, n, K, r, c, Γ, S:

1. **Muon (Newton–Schulz⁵).** p(t) = q∘q∘q∘q∘q(t), q(t) = a t + b t³ + c t⁵, (a, b, c) = (3.4445, −4.7750, 2.0315).
   p is not monotone (oscillates between ≈0.6 and 1.2 on its plateau; p'(0) = a⁵ ≈ 487). Needed:
   gain Σ_j s_j p(t_j), size² Σ_j p(t_j)². The executed iteration normalises by ‖G‖_F + ε (ε = 1e-7), negligible here.
2. **Rank cap bracket.** #{j : (s_j / (‖G‖_F + ε))² ≥ δ²} for a given δ (≈ a fixed constant like 0.1–0.3), and the
   numerical rank #{s_j > 10⁻¹² s_1}.
3. **Polar** (U Vᵀ): gain Σ s_j, size² = rank.
4. **Shampoo / SOAP's first step** L^{−e_L} G R^{−e_R} with L = G Gᵀ, R = GᵀG: maps s ↦ s^p, p = 1 − 2(e_L + e_R)
   (e.g. p = 0 for e = 1/4 each, p = −1 possible): gain Σ s_j^{1+p}, size² Σ s_j^{2p} over the nonzero s_j.
   Note the hard-edge behaviour when m = n or K ≈ min(m, n) (singular values near 0, negative powers).

Give the limiting singular-value law of G for the full model (r, c arbitrary discrete profiles, ΓS arbitrary
spectrum, finite aspect ratios m/K, n/K), as fixed-point equations for its Stieltjes transform (I believe the
double-scattering / free multiplicative convolution μ_{Z₁ᵀRZ₁} ⊠ μ_{ΓS} ⊠ μ_{Z₂ᵀCZ₂} on R^K is right; confirm or
correct, with the S-transform conventions and the zero-atom bookkeeping when K > m or K > n), a **robust numerical
scheme** (which branch, how to reach the real axis, how to locate the support and edges, how to integrate a
non-monotone degree-3¹⁰-ish polynomial and negative powers against the density with a certified quadrature error),
and the **finite-size error** of E Σ f(s_j) versus K ∫ f dμ_K for: smooth f (p, powers away from 0), the counting
function in item 2 (a discontinuous f), and s^p with p < 0 near a hard edge. Special cases worth closed forms:
r = c = 1 with Γ = S = I (product of two Wisharts: a cubic for the Stieltjes transform?), K → ∞ (Marchenko–Pastur
with ratio min/max), rank-one F (a spike above the bulk: BBP threshold, its outlier location).

## 3. The Stein coherence ratio of a spectral step

For a spectral map F(G) = U f(Σ) Vᵀ (G = U Σ Vᵀ full SVD; optionally normalised: F(G) = U f(Σ/‖G‖_F) Vᵀ), define the
partial divergence D ∈ R^{n x n}, D_jl = Σ_i ∂F_ij/∂G_il. It is D = V diag(c) Vᵀ with (Daleckii–Krein), for k ≤ r,

    c_k = f'(s_k) + Σ_{l≠k, l≤r} (s_l f(s_l) − s_k f(s_k)) / (s_l² − s_k²) + (m − r) f(s_k) / s_k,

c_k = Σ_l f(s_l)/s_l on the n − r null directions of a wide G; with the normalisation, f is evaluated at t = s/‖G‖_F
(derivatives in s) and c_k gets an extra −t_k² f'(t_k)/‖G‖_F. For Muon the divided differences of p are taken
exactly (p's composed divided difference), not by the quotient. Then with S_D = Xᵀ D X (K x K, X the inputs of §1,
**correlated with D through G**) and M a given K x K PSD block-form matrix (the Gram matrix of the Jacobians to the
logits across uses; often M = Γ),

    R = K tr((S_D M)²) / tr(S_D M)²       (used as max(R, 1))

and the "template" P(S_D M), the projection of S_D M on block form (mean of diagonal T x T blocks, mean of
off-diagonal blocks). I need deterministic equivalents of E tr(S_D M), E tr((S_D M)²) and E P(S_D M) at finite sizes
(note tr((S_D M)²) has a fluctuation term of the same order as its mean term when K ~ n: Xᵀ X has diagonal ~ n,
off-diagonal ~ √n), and whether E[R] may be replaced by the ratio of expectations (with the error). For f = p (Muon)
and f(s) = s^p (Shampoo / polar). Intuition: D ≈ f(s)/s along strong singular directions, so a direction all uses
share (a spike from F) is suppressed.

## 4. Non-spectral first steps (each: gain ⟨G, U⟩ and size ‖U‖_F, expectation over §1)

1. **Row normalisation**: U_ij = G_ij / RMS_j(G_i·) (row RMS over the n entries); **column** likewise. Gain is
   √n Σ_i ‖G_i·‖₂. Row i of G given X is N(0, k² σ_δ² r_i X Γ Xᵀ). Need E‖G_i·‖ (a Gaussian quadratic form's square
   root, then over X's law), with the regime K ≪ n (‖G_i·‖ fluctuates like a χ with ~K degrees of freedom; the
   ratio E‖a‖/√(E‖a‖²) of a row's K-use vector matters) through K ≫ n.
2. **Factored (Adafactor)**: R_i = Σ_j G_ij², C_j = Σ_i G_ij², V_ij = R_i C_j / Σ_i R_i, U = G / √V, then clipped:
   U ← U / max(1, RMS(U)). Gain Σ G_ij² √(ΣR) / √(R_i C_j), and E‖U‖_F (for the clip). Joint law of the row and
   column sums matters when K is small (both are driven by the same K use vectors).
3. **Sinkhorn balance**: G' = G (positive multiple); rows with ‖row‖₂ ≤ τ · mean row norm zeroed (τ = 1e-3); then
   L (odd, default 11) alternating l2 normalisations: rows to unit norm, columns to unit norm, …, rows last; times √n.
   (Mirror version: columns last.) What is the deterministic equivalent of the fixed point (or the L-step iterate)
   D₁ G D₂ for G of §1, and of its gain ⟨G, U⟩ and its spectrum? For i.i.d.-like G the balancing is nearly scalar
   (O(1/m + 1/n) off); for low rank K ≪ m, n it is not.
4. **Newton–Schulz of Sign(G)** (AdaMuon): U = NS5(Sign(G)) with NS5 as in §2.1 (normalised by ‖Sign G‖_F = √(mn)).
   Need gain ⟨G, U⟩ and size ‖U‖_F. Sign(G) of a low-rank Gaussian-structured G: a Gaussian-equivalence / spiked
   information-plus-noise decomposition Sign(G) ≈ α G/σ_ij + noise? Give the deterministic equivalent of its spectrum
   and of the overlaps of G with Sign(G)'s singular vectors, with what is heuristic stated.
5. **Post-step second moment** (NorMuon / AdaMuon) on an inner step Q (Q = NS5(G) or Q = NS5(Sign G)):
   *entry*: U = sign(Q)/√(1−β): need the sign agreement a = ⟨G, sign Q⟩ / ‖G‖₁ (I expect, by joint Gaussianity of
   (G_ij, Q_ij) for an orthogonally equivariant spectral Q, a = ρ = E⟨G,Q⟩/√(E‖G‖² E‖Q‖²) — the bivariate-Gaussian /
   arcsine identity; confirm, give the error, and say when entries of Q are not asymptotically Gaussian (spikes,
   K small)) and the nonzero count of Q;
   *rows*: U_i· = Q_i· / RMS(Q_i·), gain Σ_i ⟨G_i·, Q_i·⟩ √n / ‖Q_i·‖; *columns* likewise.
6. **Action ratio** of each step U above: E_u ‖U x_u‖² / (‖U‖_F² E‖x‖²/n) where x_u ∈ Rⁿ is use u's input (column u
   of X) — i.e. the step's action on the very inputs that formed the gradient (correlated with U). For SGD (U = G)
   and Muon this has known forms; I need it for 4.1–4.5.

## 5. The routed mixture-of-experts law (a separate law, same programme)

N members (experts); per position, a ranking vector z ∈ R^N with i.i.d. N(0, σ²) entries is mapped entrywise by an
order-preserving smooth chain h (identity, softplus, sqrt∘softplus, sigmoid, …) to scores s = h(z); the top-k scores
are selected (S = the k largest); weights w_e = s_e / Σ_{e'∈S} s_{e'} (normalised) or w_e = s_e (unnormalised), times a
scale c; output y = c Σ_{e∈S} w_e Y_e with Y_e i.i.d. N(0, 1). Needed exactly (not on a draw of 2¹⁴ positions):
* the moments E y², E|y|, E y⁴ of the routed sum;
* for each factor f ∈ {∂y/∂Y_e = c w_e 1[e ∈ S]; ∂y/∂s_e; ∂y/∂z_e (through h') and at each intermediate tensor of
  the chain}: E f², E|f|, E f⁴ over (member, position), and whether f vanishes off S;
* each factor's correlation between two positions whose ranking vectors have correlation ρ ∈ [−1, 1] (entrywise,
  independent across members), as a function of ρ: E f(z) f(z') / E f².
These are order-statistic integrals of i.i.d. Gaussians (top-k of N); give 1-D / 2-D integral forms with certified
quadrature, and how the selection's piecewise constancy enters the derivatives (the derivative of the selected
weights only, the selection held fixed).

## 6. What else

* For every functional: is E[functional] the right target, or should it be the functional of the deterministic
  equivalent (they differ at O(1/N))? Which converges faster, and with which constant?
* A single statement of the **finite-size assumption** that the whole set rests on, as narrow and honest as possible
  (e.g. "the relative error of each deterministic equivalent is at most C/min(m, n, K) with C computed as …", or a
  proved bound), replacing the current blanket "read on one seeded draw, within O(1/√(mn)) by random matrix theory
  (not proved)".
* Anything I have mis-specified, and any functional above that does **not** have a deterministic equivalent (then:
  the best certified bracket).

## Scope

Give the complete theory, as far as it goes. Be ambitious: prove general theorems, reduce as far as the symmetries allow, and go beyond these targets wherever the mathematics leads (sharper bounds, more general laws, exact forms I did not ask for). Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.
