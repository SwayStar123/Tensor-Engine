# P36 check (task 105): attention init read RMS(o) ≍ sqrt(m + λP)·RMS(v)

Checker: independent re-derivation of every step listed below plus numerics. No repo edits, no pytest/lake.
Scripts (scratchpad): `p36_quad.py` (deterministic quadrature), `p36_mc.py` (MC), `p36_misc.py` (geometry checks).

Notation as in p36: x_s = h_s/√n unit, μ = Σ w_s x_s, Q = Σ w_s x_s x_sᵀ, S = Q − μμᵀ, m = |μ|² = wᵀCw,
P = tr Q² = wᵀ(C∘C)w, A = tr S², H_0 = P − 4μᵀQμ + 3m², λ = c²nσ_q²σ_k², F = E[o_j²]/σ_v².

## 1. Lemma 1 and Theorem A — VERIFIED

- Lemma 1. q = W_q u has iid N(0, σ_q²) coordinates (|u|² = n). Given q, c√n W_kᵀq ~ N(0, c²σ_k²|q|² I_n) and
  |q|² = σ_q² Σ H_i², so z_s = bᵀx_s with b = √(λU) G, U = χ²_n/n, λ = c²nσ_q²σ_k² (E z_s² = λ since |x_s| = 1).
  Row j of √n W_v is σ_v g, independent. E_g (gᵀf)² = |f|², f a convex combination of unit vectors ⇒ 0 ≤ F ≤ 1.
  Only |u| enters, so the query may be one of the h_t (self-attention). Numerical: raw attention MC with explicit
  W_q, W_k, W_v (n = 4, T = 3, rank 3, σ's = 1.3/0.8/1.7, 4·10⁶ draws, seed 36) vs quadrature of (6):
  λ = 0.270: 0.21483 ± 0.00012 vs 0.21469 (z = +1.1); λ = 1.558: 0.41212 ± 0.00022 vs 0.41244 (z = −1.4).
  Generalisation the engine needs (my derivation, same proof): head dim d_h ≠ n gives λ = c² d_h σ_q²σ_k² and
  U = χ²_{d_h}/d_h; nothing else changes.
- Theorem A. Σ w_s(z_s − z̄)v_s[j] = σ_v gᵀ[Σ w_s x_s(x_s − μ)ᵀ] b = σ_v gᵀSb; E|μ + Sb|² = m + λ tr S² (E U = 1,
  cross term odd in b). Σ w_s w_r C̃_sr C_sr = tr(S·S) = A = P − 2μᵀQμ + m². All re-derived.

## 2. Relative-error bound (2)/(3) — VERIFIED (proof and constants), numerically confirmed

Re-derived line by line:
- B2.1: ∇f = S_b; Δf_k = Σ_s p_s (x_s − f)_k |x_s − f|² = −2(S_b f)_k (uses |x_s| = 1); ΔS_b = ∇Δf =
  −2(𝒯_b[f] + S_b²). Bounds: 0 ⪯ S_b ⪯ Q_b ⇒ tr S_b² ≤ tr Q_b² = P_b; |f|² ≤ √P_b (Cauchy–Schwarz);
  ‖𝒯_b‖ ≤ 1 + 3 + 2 = 6 √P_b (raw third moment, three Q_b⊗f permutations, 2f^{⊗3}); ‖ΔS_b‖ ≤ 2(6 + 1)√P_b.
- Δ tr S_b² ≤ 2·36P_b + 2·14P_b = 100P_b. ΔK expansion (four terms) re-derived; bounds 4, 2 (tr S³ ≤ ‖S‖_op tr S²,
  ‖S‖_op ≤ tr Q_b = 1), 24, 14 (uses |f|² ≤ √P_b). |ΔH| ≤ 100 + 2·44 = 188 P_b.
- B2.2: D ≥ e^{bᵀμ} (Jensen) ⇒ p_s p_r ≤ w_s w_r e^{bᵀ(x_s + x_r − 2μ)}, |·| ≤ 4 ⇒ E P_b ≤ e^{8v}P.
- B2.3: d/dv E φ(√vG) = ½ E Δφ (Stein); Δ|f|² = 2 tr S_b² + 2fᵀΔf ⇒ F_0' = E H, H(0) = A − 2μᵀSμ = H_0;
  F_0'' = ½ E ΔH ⇒ |F_0 − m − vH_0| ≤ 47 v² e^{8v} P.
- B2.4: interpolation I'(t) = E⟨∇φ(G), ∇φ(G_t)⟩/(2√t) re-derived (the Δφ terms cancel); ∫dt/(2√t) = 1 ⇒
  Poincaré. Var S_b ≤ 36v e^{8v}P, ‖E S_b − S‖ ≤ 7v e^{4v}√P, ‖E f − μ‖ ≤ v e^{4v}√P ⇒ (24).
- Mixing: E[(λχ²_n/n)^k e^{8λχ²_n/n}] = J_k(λ) exactly (tilted χ² moments). (1 − x/n)^{−n/2} decreases in n, so
  J_k ≤ (2k−1)!! λ^k (8/7)^{k+1/2} for λ ≤ 1/128: J_2 ≤ 4.19λ² ≤ 4.5λ², J_3 ≤ 23.9λ³ ≤ 26λ³; 47·4.5 = 211.5 ≤ 256,
  37·4.5 + 49·26/128 = 176.5 ≤ 256. (Calling this "Bernoulli" is a misnomer; the step is correct.)
- (2): H_0 − P = −(4μᵀQμ − 3m²), m² ≤ μᵀQμ ≤ m ⇒ 0 ≤ 4μᵀQμ − 3m² ≤ 4m. (3): ε ≤ max(4λ, 256λ).

Numerics (all pass):
- Deterministic quadrature (`p36_quad.py`): Gauss–Hermite in the input span (r ≤ 3; 120/70/34 nodes per dim) ×
  generalized Gauss–Laguerre (80 nodes) over U; n ∈ {1, 2, 8, 64, ∞}; λ ∈ {1/128, 1/512, 1/4096}; 36 geometries:
  the p36 T = 5 example, exact/near antipodal (m ≈ 0), near-identical (angle 1e-3, A ≈ 1e-12), tight cluster,
  orthonormal, ±e_i, an E3-type configuration, random unit vectors r = 2, 3, T = 2..6 with uniform and Dirichlet(½)
  weights (seed 20261110). Quadrature discrepancy between two node counts ≤ 1e-15, so the check is conclusive for these
  cases. max |F − m − λP| / (4λm + 256λ²P) = 0.79; max |F − m − λH_0| / (47 P J_2) = 0.042.
  (F − m − λH_0)/λ² stays O(1) (|·| ≤ 2.5) in every case: H_0 is the true linear coefficient (T = 5 example:
  (F − m)/λ = −0.0489 at λ = 1/512 vs H_0 = −32/625 = −0.0512).
- The 4λm term is nearly tight (ratio 0.79 is reached by the m-dominated cases, e.g. T = 5): it cannot be dropped.
- MC (`p36_mc.py`, seed 36, 4·10⁶ antithetic draws each, control variate |μ + Sb|² with known mean m + λA):
  r = 4..6, T ∈ {r, 6, 8}, random / near-antipodal / cluster-plus-outlier, n ∈ {1, 8}, λ = 1/128:
  max (|F − m − λP| + 4 s.e.)/bound = 0.21. Conclusive at 4 s.e. for these cases (not a proof over all geometries;
  the proof is).

## 3. E1, E2, E3 and the three input classes

E1 (50) — VERIFIED. Lower: E[D f] = e^{v/2}μ, E D² ≤ e^{2v} ⇒ F_0 ≥ e^{−v}m; E[f bᵀ] = v E S_b and
0 ≤ E|f − (E S_b)b|² ⇒ F_0 ≥ v‖E S_b‖²; E[p_s p_r]/(w_s w_r) ≥ e^{−v} (Jensen twice) ⇒ E S_b ⪰ e^{−v}S ⇒
F_0 ≥ v e^{−2v}A; mixing gives (1 + 2λ/n)^{−n/2} ≥ e^{−s_0} and (1 + 4λ/n)^{−n/2−1} ≥ e^{−6s_0}; P ≤ A + 2m closes.
Upper: F_0' ≤ E tr S_b² ≤ e^{8v}P; for n ≥ 32λ the derivative (1 − 16y/n)^{−n/2−1} ≤ 2e^{16y}; for n < 32λ use
P ≥ 1/rank ≥ 1/n and F ≤ 1. Quadrature check at λ ∈ {¼, 1}: constants hold with large slack (they are loose:
c_+(1) = 2e^16; irrelevant for exponents, unusable as numeric constants).
Caveat (my finding): with head dim d_h ≠ n the n < 32λ branch uses the χ² dof d_h but needs P ≥ 1/d_h, which fails;
for d_h ≤ 16λ the e^{8V} moment is infinite. So the upper constant needs d_h > 32 s_0 (true for d_h ∝ N, or for
ζ < 0 eventually). Lower bound unaffected.

E2 — VERIFIED. (55) is E1. (56): E1 is pointwise with input-free constants, so E_x F ≍ E_x(m + λP) with no
concentration step; C3 formulas (28)–(30) re-derived and MC-checked (r = 3, T = 4 and r = 8, T = 5, 2·10⁵ draws:
E m, E P, E A, E H_0 match to 3–4 digits). Deterministic version: rank ≤ r gives P ≥ 1/r; hypothesis 3
P ≤ K(m + 1/r) gives the reverse. Exponent max(−βt/2, ζ − ρ/2).
Exact hypotheses the engine needs: (H1) |h_s|² = n exactly (normed stream; Δf = −2S_b f and |f| ≤ 1 use it);
(H2) W_q, W_k, W_v independent iid Gaussian, independent of the inputs and query (rotation invariance is used);
(H3) λ ≤ s_0, i.e. ζ ≤ 0 (nothing is proved for ζ > 0); (H4) m and P have power-law exponents along the ray,
with ρ defined by P ≍ N^{−ρ} (effective rank), or algebraic rank r plus the spectral-spread hypothesis 3.
Note P ≥ Σw_s² = 1/T and P ≥ 1/n force ρ ≤ min(t, 1); for ζ ≤ 0, β ≤ 1 clamping ρ to t never changes the max.

E3 — VERIFIED (counterexample re-checked for r = 16, 64, 256: rank r, mT → 1, P → ¼). Engine consequence: ρ must
be the effective-rank exponent of P, never algebraic rank alone.

(a) Fixed-size dense input, features fixed, positions iid: covered. C_sr → kernel k(ξ_s, ξ_r) of the fixed
features, E P = 1/T + (1 − 1/T) E k(ξ,ξ')² ≍ 1 ⇒ ρ = 0; E m = 1/T + (1 − 1/T)‖E φ(ξ)‖² ⇒ β = 0 if the features
have nonzero mean, β = 1 if centred. Read: max(−βt/2, ζ). Covered only after a norm (H1).
(b) Token ids through a random embedding of width d, then normalised: correct up to a wording fix.
Exactly, E_emb m = π and E_emb P = π + (1 − π)/d, π = Σ_{s,r} w_s w_r 1[id_s = id_r] (diagonal included, π ≥ 1/T),
because distinct normalised Gaussian rows have E C = 0, E C² = 1/d (checked: d = 64/256, 400 draws, e.g.
0.06341 vs 0.06348). So it is the total P that is ≍ max(π, 1/d); the off-id part alone has mean (1 − π)/d ≤ 1/d.
Deterministically P ≥ max(π, 1/d) (rank ≤ d); per draw P ≤ π + max_{a≠b} C_ab² = π + O(log #ids / d) whp, and
sd(m)/π ≤ √(2/d) (exact variance). The comparison is uniform: E1's constants do not depend on the inputs, so
E_emb F ≍ π(1 + λ) + λ(1 − π)/d. Consequence: m ≍ π, not 1/T — for natural token streams π → Σ_a p_a² > 0, so
β = 0 in T (the mean term never decays below the collision probability); β is a data assumption to state.
If the embedding is not followed by a norm, |e|²/d ~ χ²_d/d ≠ 1 and the proof does not apply (H1).
(c) Features growing with width: covered when isotropic (C3 with r = N^ρ) or under hypothesis 3; not covered by
algebraic rank alone (E3). Hidden-state inputs: C → NNGP kernel with O(n^{−½}) fluctuations, so P → Σww K² + O(1/n)
(ρ = 0 unless the kernel is near-diagonal) and m usually does not decay (nonzero off-diagonal mean kernel).

## 4. B3 / C1 mean (centering) correction — VERIFIED: no exponent change

H_0 = A − 2μᵀSμ (T = 5 example re-derived: tanh(b_1 + log 2), H_0 = ½(tanh²)''(log 2) = −32/625; quadrature agrees).
But |λ(H_0 − P)| ≤ 4λm and P − A ≤ 2m, so m + λH_0, m + λA, m + λP are all within constant factors of each other
for λ ≤ s_0, and (3) gives relative error ≤ 256λ → 0 for ζ < 0. The engine reads m + λP; no exponent anywhere
changes. Where it matters: coefficients. At ζ = 0 (c = 1/√d_h) F is not a function of (m, P) — C4 gives
F_∞ < λ/r strictly, matching the measured 0.15–0.2 vs 0.25–0.29 — so a unit-scaling gauge must take its constant
from the integral (6) over the assumed input law, never from m + λP.

## Conditions the engine rule must carry

ζ ≤ 0 (bounded score variance); normed shared input (|h|² = n) for q, k, v; fresh iid Gaussian W_q, W_k, W_v
independent of the stream; ρ = exponent of 1/P (effective rank, ≤ min(t, 1)), or algebraic rank plus a stated
spectral-spread assumption; β = decay exponent of m = wᵀCw stated per input (token streams: collision probability,
β = 0 for natural text at large T); head dim d_h > 32 s_0 for the upper constant when ζ = 0; exponents only (no
numeric constants from m + λP at ζ = 0). Values from an independent input (cross-attention) are outside this result.
