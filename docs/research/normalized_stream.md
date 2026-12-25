# Normalised-stream transport and the α = ½ rules

This repo's own work on the nGPT-style normalised stream h_{l+1} = Norm(h_l + c a_l ⊙ (Norm(F_l(h_l)) − h_l)),
c = L^−½, with the engine's α = ½ rules. The external source it started from is transcribed, unverified, in
`hdepth_one_step.md` (ninth follow-up). Status words: **Lean** (theorem named), **proof** (on paper, here),
**numerical bound** (float64 scipy sums and quadrature of an on-paper bound; no interval arithmetic), **asymptotic**
(an argument whose O(·) or n_0 constants are not computed), **heuristic**, **measured** (seeds stated), **open**.
Experiments run in float64 on the shipped path (`GraphModel` / `EngineOptimizer`) unless stated. Measured tables and
seed-level numbers are in `findings_log.md` (2026-10-29 entries); every command below regenerates them.

The engine's clause is `assumptions.NORMALIZED_STREAM_TRANSPORT`: along the interpolation of a fixed number of steps,
init included, evaluated at the streams the training inputs execute, every stream tangent Jacobian D h_m / D h_l has
operator norm ≤ K, the block average of the inverse branch RMS is ≤ K and every pre-normalisation sum has RMS ≥ 1/K; K
free of depth at each width, subpolynomial in width. It is a stated hypothesis. Below: what holds at init, what blocks
the trained case, and the drift.

## The α = ½ rules

- **Checked at exponent level.** With δ_F ~ nη_W per block and a coherent own channel, a bounded, lr-linear stream
  response needs Lc(a0 nη_W + η_a) = Θ(1): the engine's α = ½ rates (η_a ~ L^(α−1), η_W ~ L^(α−1)/n); matched ε is the
  gradient size c/n of both groups. Imposed α = 1 reproduces the α = 1 column, and the source's C2, d* and λ bound.
- **The external skew-orthogonal Adam theorem** stays unverified (its one-step bounds are not approached, measured,
  `--structured`); missing: the parameter-to-block estimate ‖Φ(h) − Qh‖ ≤ C c k_L λ uniformly on the sphere.
- **Shipped MLP stack (measured, 3 seeds; `python -m experiments.normalized_stream_depth`):** own-change slopes
  −0.49 / −0.50; its residual L-dependence is the drift below.

## Init transport

Shipped α = ½ MLP stack at init, one sample: a = 1, W_a, W_b ~ N(0, 1/n) i.i.d., c = L^−½ < ½, branch-norm ε_b > 0.
Items 1–3 take stream and embedding renormalisation ε = 0 (states on the radius-√n sphere); "Stream ε > 0" extends
them. A_j is block j's tangent map, T_{m←l} = A_{m−1}…A_l. Result: E sup_{l<m} ‖T_{m←l}‖² is bounded uniformly in L at
each fixed n ≥ 4 (proof; its constants are numerical bounds). Width-uniformity up to n^o(1) for n ≥ n_0(ε_b), at
stream ε = 0 and in the small-ε range at ε > 0, is asymptotic (below) and numerically useless (w = n − 1 at every width
evaluated). Recompute every constant: `python -m experiments.normalized_stream_constants`.

### Moving frame (item 1)

**Proof.** The block law is O(n)-equivariant (tested; a non-constant a breaks it). With Q_{j+1} = R_j Q_j, R_j the
minimal rotation from h_j to h_{j+1}, the maps Ã_j = Q_{j+1}^T A_j Q_j on e_1^⊥ are i.i.d., ‖T_{m←l}‖ =
‖Ã_{m−1}…Ã_l‖ and Schur over O(n−1) gives E Ã = λI. So E ‖T_{L←0}‖_F² = (n−1)(E|Ãe|²)^L.

**Lean** (`Proofs/StreamTransport/{MovingFrame,FrameLaw,BlockFrame,HouseholderBlock}.lean`, generic): the norm
identity for isometric frames (`stream_transport_frame_change`); the scalar mean from invariance under line reflections
(`stream_transport_scalar_mean`); a past-driven reframing keeps i.i.d. weights i.i.d. (`iIndepFun_reframe`); and
`stream_transport_moving_frame`: on an abstract block model with an O(E)-invariant weight law, the Ã_j are i.i.d. with
mean λI (both in the conclusion) and Doob over intervals holds. Its hypotheses (O(E)-equivariance of block, J and R; the
sphere identity R h (F h w) h = F h w; a fixed h_0) are only tested for the shipped block. They are jointly satisfiable,
with 0 < λ < 1, by a nontrivial block (`householder_block_transport`: reflection in a Gaussian weight, i.i.d. frame
maps, the one at j = 0 a.s. c(w_0)I with c(w_0) < 1 a.s. and c(w_0) not a.s. constant (all in its conclusion), so each
has that law by identical distribution, F linear in h, J not F's derivative), which is not the shipped one. R must also
be extended to antipodal pairs and zero vectors, F to a zero pre-normalisation state (NaN in the code at ε = 0); a
random embedding needs conditioning; stream ε = 0.

### Doob over intervals (item 2)

**Lean.** For independent integrable A_j with E A_j = λ1 ≠ 0 in a second-countable Banach algebra, f(l,m) =
|λ|^−(m−l) ‖A_{m−1}…A_l‖: E sup_{l≤m≤L} f(l,m)^p ≤ (p/(p−1))^{2p} E f(0,L)^p for every real p > 1. Depth enters only
through the endpoint. `TensorEngine.StreamTransport.lintegral_sup_interval_rpow_le_of_iIndep` (claim
`stream_transport_doob_intervals`).

### Per-block moments (item 3)

**Proof**, constants as numerical bounds (`experiments/normalized_stream_constants.py`). One block in its frame:
|h|² = n, unit e ⊥ h, c' = c/(1−c), branch output b (|b|² = nβ² ≤ n), g = Db e, a = ⟨e,g⟩, ρ = ⟨h,b⟩/n,
σ = ⟨b,e⟩, τ = ⟨h,g⟩, ν = ⟨b,g⟩, N' = 1 + 2c'ρ + c'²β² ≥ (1−c')², G_p = E|g|^p, μ_2 = E|Ãe|².

1. *Exact forms* (tested to 1e-12 on the shipped block): |Ãe|² = (|e + c'g|² − c'²ζ²/(nN'))/N', ζ = σ + τ + c'ν; and
   ⟨Re, Ae⟩, affine in the unbounded scalars a, ⟨d,g⟩, ⟨h,g⟩/√n (each ≤ |g|; d the unit normal to h in span(h, b),
   p = ⟨d,e⟩).
2. *Flip and Haar* (tested on the shipped block). W_b → −W_b keeps the law and maps c' → −c', so μ_2 and λ are even
   in c'. Averaging W_b → QW_b gives E[ρ² | β, |g|] = β²/n, E[ρ⁴ | β] = 3β⁴/(n(n+2)), Eσ² = Eβ², Eτ² = G_2,
   E[p² | ρ] = 1/(n−1), and mean 0 for every term odd under the reflection across e^⊥.
3. *Upper (c' < 1):* μ_2 ≤ 1 + c'²(M_2 + c'M_3 + c'²M_4), M_2 = G_2(1−1/n) − Eβ²(1−3/n) the exact c'² coefficient,
   c'M_3 = O(G_2/n), M_4 the c'⁴ remainder bound (n ≥ 4) (`per_block_bounds`).
4. *Lower (c' < 1):* λ ≥ 1 − c'²(Λ_2 + c'²Λ_4), Λ_2 = ½ − 1/n, Λ_4 = O(1/n), free of g (the window never enters λ;
   `per_block_bounds`, `frame_function_bounds`).
5. *Moments (numerical upper bound, float64):* given k active units, R = |relu(W_a h)|² ~ χ²_k, V ~ χ²_n,
   E[|g|² | k,R,V] = (k−1)(n−1)/(n²s²) + ε²(V+k−1)/(n²s⁶), s² = RV/n² + ε. Every integrand is decreasing in (R, V)
   times 1 or V, so left-edge Riemann sums with χ² cell masses and partial means (scipy cdf/sf, float64) bound it
   from above with no truncation; right-edge lower sums are within 1.5% (3% for the k = 2 part). Every moment is
   finite for ε > 0 and G_1 is bounded uniformly in ε. G_2 is not: its k = 1 part (one active unit within ~√(nε) of
   0, the *window*) → 2^−n E√V (3π/8)/√(2πε); the k = 2 part is O(n² 2^−n log 1/ε).
6. *Assembly:* E sup_{l<m} ‖T_{m←l}‖² ≤ 16 w μ_2^L max(1, λ^−2L) ≤
   16 w exp(Lc'²(M_2 + c'M_3 + c'²M_4) + 2Lx/(1−x)), x = c'²(Λ_2 + c'²Λ_4) < 1, Lc'² = (1−c)^−2; w = n − 1
   (Frobenius) or the product-bound factor below (`width_factor`). Where loose, use (n−1) Σ_{l<m} μ_2^(m−l); the minimum
   is finite for every L ≥ 5 and tends to K_∞ = 16 w e^{M_2 + 2Λ_2}.
7. *Operator norm (P_op).* Minkowski over the four terms of Ã − λI (rotation, radius, mean, branch), the branch
   Jacobian split into an exact rank-one part and a product of two independent Gaussian blocks bounded by conditional
   Sudakov–Fernique, Poincaré and Gordon (`operator_variance`): E‖Ã − λI‖² ≤ κ c² λ² (`operator_constant`), a numerical
   bound at each n evaluated, κ → (n^−½ + √H_2)² as L → ∞. *Asymptotic:* H_2 ≤ 9 + O(1/n) away from the window, so κ
   bounded uniformly in n ≥ n_0(ε_b); neither the O(1/n) nor n_0(ε_b) is computed.

**Window truncation (proof).** B_j = {block j has one active unit, pre-activation < ε_b^{1/4}} is a W_a event,
flip- and frame-invariant, so conditioning on ∩B_j^c keeps items 1–2; P(B_j) ≤ √(2/π) n 2^−n ε_b^{1/4}, and off B_j
the window contributes ≤ n 2^−n √ε_b n⁴/((n−2)(n−4)). Then P(sup > t) ≤ K^trunc/t² + L √(2/π) n 2^−n ε_b^{1/4}
(n ≥ 5); the k = 2 part's log 1/ε_b stays.

**Values (numerical upper bounds, float64), branch ε_b = 1e-12.** L_0 = first L with bound ≤ 2K_∞; sup_L over L ≥ 16
(every L ≤ 1e5 evaluated; beyond, the bound is non-increasing in L since Lc'² = (1−c)^−2 and every per-block bound
falls with c):

| n | G_2 (window) | G_1 | H_2 | M_2 | M_3, M_4, Λ_4 at c' = 1/3 | K_∞ | L_0 | sup_L bound |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 29.7 (28.4) | 1.060 | 624 | 27.1 | 3.94, 33.6, .278 | 3.3e14 | 8667 | 8.6e27 |
| 16, truncated | 1.309 (9.5e-8) | 1.060 | 19.5 | 0.415 | .296, 8.33, .278 | 872 | 49 | 1.8e4 |
| 32 | 1.115 (6.2e-4) | 1.027 | 15.1 | 0.174 | .136, 8.08, .128 | 1.5e3 | 40 | 2.2e4 |
| 64 | 1.053 (2.0e-13) | 1.013 | 12.7 | 0.083 | .066, 7.99, .061 | 2.9e3 | 37 | 3.7e4 |
| 128 | 1.026 (1.6e-32) | 1.007 | 12.2 | 0.041 | .032, 7.95, .030 | 5.7e3 | 35 | 6.9e4 |

K_∞ grows like 16(n−1) (Frobenius). The window enters μ_2 − 1 at order c'² (sketch), so at n = 16 the untruncated
constant carries e^{27} from an event of probability ~1e-9 per block; the truncated statement is the useful one there.
**Tightness (measured; `--per-block`, `--operator` of `python -m experiments.normalized_stream_transport`):** at
L = 256 the bounds are within 1.2–1.3× (μ_2 − 1) and 1.004× (1 − λ) for n ≥ 32; (P_op) is 1.7–3.7× loose for
n = 32–128.

### Stream ε > 0

Stream and embedding renormalisation ε > 0 (shipped 1e-12). h_j = r_j d_j, |d_j|² = n, r_{j+1}² = m_j/(m_j + ε), m_j
the pre-normalisation mean square.

1. **Factorisation (proof; tested to 1e-12 at ε = .05).** A_j = (r_{j+1}/r_j) Ψ_j, Ψ_j the ε = 0 block's tangent map at
   d_j with step γ_j = ca/((1−ca) r_j + ca) and branch-norm ε_b/r_j². The radius factors telescope; in the moving
   frame Ψ_j = Ψ(r_j, ω_j) with i.i.d. ω_j and r_{j+1} = g(r_j, ω_j): the scalar radius chain is the only coupling,
   and it breaks item 2's reversed step.
2. **Radius (proof).** For L ≥ 16, ε ≤ 10^−3, r_0 ≥ ½: r_j ∈ [1−η, 1] for j ≥ 1 (η = 64ε), an invariant interval on
   which g is ℓ-Lipschitz (ℓ = 40ε), so chains driven by the same ω merge: |r_j − r'_j| ≤ ℓ^(j−a) η.
3. **Suffix bound (proof given (P)).** Frozen suffixes (radius reset to 1 at a, same ω) are σ(ω_[a,m))-measurable;
   Cairoli's two-parameter Doob gives X ≤ C_Λ S + X η Z* (1 + B), E S² ≤ 16(n−1) Π_j sup_r μ_2(r), with C_Λ and B
   bounded by mean products Λ (peeling one block at a time, once the budget L sup_r |λ(r) − λ(1)| B_0 ≤ ¼).
4. **(P), the per-block bounds (proof, numerical constants; `stream_eps_bounds`).** On r ∈ [1−η, 1], Ψ(r) is item 3's
   block with step γ' = c'/(1−η) and branch ε' ∈ [ε_b, ε_b(1−η)^−2]: only the ε²-parts of the moments widen
   (`widened`); |λ(r) − λ(1)| = O(c²η) (`drift_bounds`), linear in G_1, so the window does not enter. The start block
   uses η_0 = √ε (r_0 ≥ 1 − √ε).

**Theorem (proof).** For n ≥ 4 (n ≥ 5 truncated), L ≥ L_*(n, ε_b), ε ≤ ε_0(n, ε_b) (free of L), conditionally on
r_0 ≥ 1 − √ε, with G = {η Z*(1+B) ≤ ½}: P(G^c) ≤ C_1 ε² and E[sup_{l<m} ‖T_{m←l}‖²; G] ≤ C_2 =
256 C_Λ² w μ_0 μ̄^(L−1) (μ̄ = sup_r μ_2(r), μ_0 the start block's). So P(sup > t) ≤ C_2/t² + C_1ε² + P(r_0 < 1 − √ε), uniformly in L. For the shipped
one-sample embedding P(r_0 < 1 − √ε) = O(ε^{n/4}) (`embedding_probability`). At ε = 0, G = Ω and this is item 2.
Window truncation carries over: P(sup > t) ≤ C_2^trunc/t² + C_1^trunc ε² + L p_w, p_w = 1.95e-7 per block at n = 16.

**Values (numerical upper bounds, float64; `stream_eps_scan`, every L ≤ 2000 evaluated, the rest by `stream_eps_tail`,
every L-weighted factor being non-increasing in L).** L_* = 16 throughout. ε_0 over L ≥ 16 is 1.9e-6 (n = 16
truncated), 2.1e-6 / 1.9e-6 / 1.6e-6 (n = 32 / 64 / 128), but 8.8e-12 at n = 16 untruncated (P(G^c) bound 0.79,
useless). At ε = 1e-12, P(G^c) ≤ 1.1–3.3e-12 and C_2 ≤ 7.2e5–3.1e6 over L ≥ 16 (5.5e4–3.3e5 over L ≥ 256) in the
other rows. So the shipped 1e-12 meets the hypotheses for every L ≥ 16 at n ≥ 32, and at n = 16 with window truncation. **Open:**
an expectation bound on G^c (needs E|Ãe|⁴ ≤ 1 + O(c'²), bringing in G_4, window ∝ ε_b^{−3/2}); ε of order one.

### Width-uniform constant

**Asymptotic, stream ε = 0.** Item 2 needs only E f(0,L)², which the product bound of Huang, Niles-Weed, Tropp and Ward
(`docs/papers/products_random_matrices.md`, Theorem 5.1, q = 2) gives without the Frobenius factor: given (P_op) with κ
free of L and bounded uniformly in n ≥ n_0(ε_b) (item 7, asymptotic), v = Σσ_i² ≤ κ and
E sup_{l<m} ‖T_{m←l}‖² ≤ 16 max(1, λ^2L) exp(2 max((2v log n)^½, 2v)) = exp(O((κ log n)^½)): subpolynomial in n,
which is all an exponent sees.

**Asymptotic, stream ε > 0.** The Ψ_j are adapted, not independent (E[Ψ_j | F_j] = λ(r_j)I); the same paper's
Theorem 7.4 holds under these conditional moments (our extension, `docs/papers/products_random_matrices.md` 9b), so
w = min(n−1, e^(2(2v log n)^½)) in C_2, C_1 and the budget, on the same asymptotic premise.

**Numerically useless.** Sampled v (`--init-only`) is 10–16 at n = 16–256, so the bound beats 16(n−1) only once
log n > 8v: w = n − 1 at every width evaluated. A usable constant needs strong convergence to the free multiplicative
walk, which no result covers for ReLU factors.

### Scope and finite width

- No n(L) is needed at fixed n. Explicit constants need n ≥ 4, the truncated statement n ≥ 5 (E V^−2 needs n > 4).
- **Branch RMS (proof).** ρ_u² = (|relu(x)|²/n)(χ²_n/n) is i.i.d. over blocks and 0 with probability 2^−n, so a
  lower bound with probability 1 − δ needs n ≥ log₂(L/δ'), δ' = −log(1−δ). It fails at fixed n as L → ∞, and so does
  the raw block average of 1/ρ (infinite with probability 1 − (1 − 2^−n)^L; p27). The floor saves it:
  1/sqrt(ms + ε_b) ≤ 1/sqrt(ε_b) deterministically. The clause is on the floored normaliser ending each branch
  (`defn.premises.issues` reports a branch with none: without one the bound holds only if the branch RMS is bounded below,
  which the engine does not establish).
- **Discharge (p27, unverified until formalised).** α = ½ at fixed n needs C³ activations, ε_b > 0, finite-step Adam
  (Thm 1); α = 1 jointly in (n, L) needs globally Lipschitz activations and ε_b > 0 (Thm 8, generalised Jacobians
  where ReLU kinks are crossed). Still stated: ReLU at α = ½, attention / GLU branches, SGD, the width part at α = ½.
- **Degenerate ReLU patterns** (scaling sketch): one active unit gives G_2 ∝ ε^−½, with tails P(‖A_j‖ > t) ~ t^−1/3
  up to ~c/√ε; two give P(‖Db‖ > t) ~ t^−2 and log 1/ε.
- **Batch:** the MLP Jacobian is block-diagonal over per-sample spheres, so the norm is a max of B single-sample laws
  (union bound with item 2).
- Leading terms (sketch, n → ∞): λ^L → e^−½, cancelled in mean square (|Ãe| → 1): the O(1) operator norm is the
  singular-value spread of a Ginibre multiplicative walk at time Lc² = 1.

**Measured at init** (`python -m experiments.normalized_stream_transport --init-only | --stream-eps ... |
--suffixes`; findings_log 2026-10-29 init transport): the sup over intervals is flat in L = 16–256 while the α = 0
`fixed_step` null grows; stream ε up to 0.1 changes it by O(ε) with no detected √L growth (not excluded at n = 16);
the endpoint has no n trend at L = 64, but over n ≥ 128 a drift of about 20% is not excluded.

## Trained transport

`NORMALIZED_STREAM_TRANSPORT` is stated for every normalised residual; no activation or loss scope is enforced.
P32's unverified gpt-pro answer gives polynomial-in-width failures over the whole sphere and after one Adam step
with an auxiliary loss for polynomially growing derivatives (Thms 4.1, 5.1). Section 9 only argues plausibility
in a depth-first limit with bounded φ' and φ'' and a final-output loss; it proves no transport bound and gives
no plausibility argument for ReLU or joint width-depth limits. These remain risks to the stated assumption.

### What the clause gives

- **Exponents.** The α = ½ exponents enter through |h'_m − h_m| ≤ K Σ_l |own_l| along the interpolation (Duhamel),
  K free of depth at each width. A K subpolynomial in width changes no exponent, and the width exponent at fixed depth
  is a Tensor Programs vector statement needing no operator norm, so no log-free width-first concentration is needed.
- **The clause at trained points** gives the depth-uniform O(λ) upper bound on the response at Θ(1) λ. A Θ(1), linear
  response at Θ(1) λ also needs a second-order bound or the engine's non-cancellation assumptions: open. Init
  transport alone justifies only the λ → 0 slope at fixed L; the o(λ) remainder need not be uniform in L.
- **Pre-normalisation RMS (lemma, proof; a sufficient condition the engine does not check).** Normalised branch,
  stream ε = 0, step a from 1 without decay, Adam lr λc on a: one Adam step moves a coordinate by at most C_A(s) lr,
  C_A(s) = (1−β1)/(1−β1^s) ((1−β2^s)/(1−β2))^½ Σ_(k<s) (β1/β2^½)^k, so rms(y) ≥ ½ once
  c(1 + λc Σ_{s≤t} C_A(s)) ≤ ¼. It fails for L ≤ 16 or large λ, and stream ε > 0 needs the radius bound at trained
  points (not done), so the clause stays in the assumption.
- Normalisation alone cannot give the clause (the external source's fixed-point example), and the linear
  skew-orthogonal O(1/L) perturbation argument does not transfer: D_h Φ_l moves by O(L^−½) per block when its input
  moves by O(1).

### Obstructions

- **The coherent route fails (measured).** Write the trained product as Π_j(A_j + E_j), A_j the initial tangent maps
  with every contiguous initial product ≤ K; then ‖Π_j(A_j + E_j)‖ ≤ K exp(K Σ_j ‖E_j‖) (proof, submultiplicativity),
  which needs Σ‖E_j‖ ≤ M. One flipped ReLU unit changes D F_j by ±b_i a_iᵀ (norm ≈ 1), so ‖E_j‖ ≈ c√k_j with k_j ≈ nδ/π
  moved-input flips per block (Sheppard; δ the stream displacement RMS), and Σ‖E_j‖ grows like √L (L^0.45, n = 32,
  lr .05, L = 64 → 4096). So the bound is never uniform in L at fixed λ; with nδ ≪ 1 it holds only for
  λ = O(n^−1 L^−½) (assuming δ = Θ(λ)). The incoherent route needs ‖Π(A_j + E_j)‖ ≤ K + Σ_{r≥1} B_r, B_r the norm of
  the ordered r-insertion part.
- **Decoupling is refuted (measured; `--flip-coupling [--control]`, lr .05, n = 32 / 64, 3 seeds).** Flipping W_b at
  j = L/2 moves the init suffix, the cotangent and the earlier Adam updates by more than O(c): L-slopes −.15 to −.40
  against a smooth GELU control's −.47 to −.63 (3.2–4.8 SE). ReLU patterns and Adam's sign-like step are Hölder-½ in
  their inputs, so the insertion terms linear in W_b^j are not centred: their sign average is O(c^(3/2)) per block and
  its triangle-inequality sum grows like L^(1/4). It is odd in the downstream signs, so it may still cancel.
- **Norm-based second-order bounds do not close it (analysis; `--second-order`).** A threshold membership changes on a
  window as wide as the input change, so the Walsh pair sum is √L nδ; matrix Efron–Stein fails by the same factor;
  decoupling inequalities need kernels in two blocks only; martingale inequalities and the adapted product bound need a
  filtration, which the insertion series lacks (backprop makes every trained factor depend on later blocks).
- **Exchangeable pair.** *Rotation coupling (proof):* T_j, flipping W_b^j and rotating every later block by the minimal
  rotation R between the two block-(j+1) states, is a law-preserving involution making every later init state,
  cotangent and tangent map exactly R-conjugated; trained points are not (Adam is coordinatewise). *Bootstrap (proof):*
  with X_j the insertion terms, S = ΣX_j, T_j mapping X_j to −X_j + Δ_j and the rest by G_j, the pair identity gives
  m = (E‖S‖²)^½ ≤ C(β, γ)√D (D = ΣE‖X_j‖²) uniformly in L if ‖Δ_j‖ ≤ βc x_j and ‖G_j‖ ≤ γc(m + √D) per block.
  *Measured (`--rotation-coupling [--linear-adam]`, n = 32, 6 seeds):* the rest of G_j falls like L^−.34 ± .04 with
  ReLU against L^−.61 with GELU under either Adam, so the ReLU flip sets bind, not Adam. Heuristic: ‖G_j‖ ∝ c^½, so the
  bootstrap loses L^(1/4); the asymptotic exponent is not pinned down.

### Measured and open

`python -m experiments.normalized_stream_transport` (default grid; `--insertion`, `--second-order`, `--series`;
findings_log 2026-10-29 trained transport). No counterexample: products over the full L ≤ 256 grid (n = 32–128,
lr .05 / .5, init and two Adam steps) are flat in L; B_1 is flat in L (to L = 4096 at n = 32) while Σ‖E_j‖ grows, and
its trained / null ratios do not move with n = 32–256 (n = 256 at L ≤ 64; consistent with, not evidence for, a
width-first limit); B_2/B_1 < 1 below lr ≈ .31 / .23 / .18 at steps 2 / 3 / 4
(n = 64, L = 16). Open:

- The clause at trained points, at fixed n uniformly in L. Needed: a signed bound (the flips changed by T_j correlate
  with X_j only at O(c x_j m) per block), or *robust transport*: init Jacobian products bounded along every
  pseudo-orbit whose weights stay in Adam's step box (|ΔW|_max ≤ C_t lr), a property of the init alone that meets the
  same moved-input flips, placed adversarially.
- Convergence of ΣB_r; r > 4, more than four steps, L = 256 and n > 128 for the series, n > 256 for insertions.

## α = ½ drift

The first-step movement m(L) of the final stream at base lr λ = 0.05 falls with L. **Verdict:** a finite-depth
correction to a positive, depth-independent limit; the α = ½ rules miss no exponent or log. It rests on a heuristic
width-first calculation (sign and the ReLU mask are not pseudo-Lipschitz, so the TP master theorems of
`docs/papers/tp3.md` do not cover the step), batch 1, single token, and the numerical agreement below. Code:
`experiments/normalized_stream_drift_theory.py` (recursion, closed forms, depth limits, width-limit evaluator),
`experiments/normalized_stream_sign_step.py` (the sign step by hand), `experiments/normalized_stream_depth.py`
(shipped-path measurements and fits). Numbers: findings_log 2026-10-29 alpha-half drift.

### Closed form (heuristic)

m = |λ|·slope·(1 + k|λ| + jλ² + O(|λ|³)), and to first order `m(L)/λ = 2.4111 + 3.1767 L^−½ + 2.90 L^−1 + O(L^−3/2)`.

- **Width-first (Z-dot).** `BASE_EPS = 1e-12` makes the first `EngineOptimizer` step −lr·sign(g) (exact at finite n;
  batch 1 makes every matrix gradient rank one). At init H_{l+1} = A H_l + B Z_l, G_l = A G_{l+1} + B X_l (A = (1−s)/ρ, B = s/ρ,
  ρ² = (1−s)² + s², s = L^−½); the first-order movement recursion carries both Z-dot terms (dropping them lowers m(4)
  by 57%); `movement_slope_recursion` evaluates it exactly in O(L²).
- **Depth limit** (`movement_slope_depth_limit`). The L^−½ coefficient is its s-derivative (3.17665; recursion fit
  3.17662); the 1/L coefficient is a fit to the recursion. Every L^−½ term comes from the normalisation
  ρ = 1 − s + O(s²) (`corrections=`); C/m∞ = 1.32 puts L = 16 33% above the limit.
- **The |λ| kink k.** Flipping W_out maps λ → −λ, so E m² is even in λ and the leading non-linearity is |λ|³ in m²,
  from ReLU mask flips (`movement_kink_coefficient`; depth limit k∞ = −0.3238).
- **The O(λ²) term.** j = −(3/8)slope² + j_flip + j_x: the chord of the final normalisation dominates; j_flip
  (`movement_flip_curvature`) and the flip-free j_x (no closed form for L ≥ 2) nearly cancel; depth limit j∞ ≈ −2.30.
- **Exact-in-λ width limit (heuristic law, exact evaluation).** `width_limit_sign_step` evaluates the same law with no
  modelling code shared with the recursion; it reproduces k and j_flip at L = 1–256 and evaluates j_x
  (`width_limit_lr_coefficients`). An exact finite-width sign step (`sign_step_movements`) checks k at L = 2–4.

### Against the shipped path

- **Small lr (measured, `movement_profile`, base lr 0.005):** every cell L = 2–64, n = 256–2048 within 2.5 SE of the
  slope, per-layer profiles included.
- **Base lr 0.05 (measured; `--drift ... --seeds 128 --base-lr 0.05`, then `--analyse`; TP: `--tp-compare`).** The
  preregistered verdict is a finite-depth correction at n = 128 and 256; n = 64 is inconclusive. Calibrated wrong
  verdicts are 0–5% if the truth is one of the two laws; laws between them (a 1/L truth is called finite 23% of the
  time) are not excluded. The width change is at most .006 from n = 64 to 256; TP agrees with the measurements at
  every depth to L = 1024 (calculator seeds shared across depths, so the z are not independent) and with the closed
  form within 1.3 SE, but cannot separate λ·slope from λ·slope·r0.
- **lr non-linearity (measured, n = 128).** k = 0 is rejected, a depth-constant k only weakly disfavoured (p = .045);
  with j, r0 = m(.05)/(100 m(.0005)) agrees at every depth
  (`paired_movements`, `kink_fit`). This confirms k and the chord, not the j_flip / j_x split. **Open:** against the
  evaluator the n = 128 r0 sit coherently low (−.0017 ± .0006); untested candidate: an O(1/n) shift of k.
- **Finite-width offset (measured).** q − 1 = m/(λ·slope) − 1 at λ = 0.0005 fits a + b/n with a consistent with 0
  (pooled +0.2 ± 0.24%): the closed form is consistent with the width limit; a constant below 1% is not excluded. To
  O(1/n), q − 1 = (μ − v)/(2n); the two RMS normalisations carry about all of μ (`linear_movements`,
  `finite_width_offsets`, a heuristic layer-local delta method; tangent terms within 1.8 SE). **Open:** the gradient
  term misses +0.24 ± 0.035 n-units (about 10% of it), a genuine O(1/n) term sitting in the active units
  (`control_variate_drop`), cause unknown; the projections, overlaps and next order are not derived, so b is not.

## Attention blocks

**Measured** (`python -m experiments.normalized_stream_attention [--corner unit] [--nulls]`; findings_log 2026-10-29
normalised-stream attention): the MLP transport probe on `deep_transformer(stream="normalized", branch_scale=L^−½)`,
Adam, T = 4 random tokens, d_model 32 / 64, 2L blocks at init step c = ½ L^−½, Jacobians restricted to the product of
T spheres; `suffix max` is a lower bound within 1.28× of the sup; nulls ignore token structure. Log-log slopes for
L = 16–256 lie in [−.025, +.064] at both Q/K corners, init and two steps: growth beyond about L^.1 is ruled out, smaller
power laws are not. The α = 0 control fires at n = 64 (5.9 SE) but only weakly at n = 32 (2.3 SE). **Open:** n = 32
rises from L = 64 to 256 (+1.6 pooled SE); T > 4, batches, more than two steps. At the derived corner attention is
near-uniform for large L, so the score path barely enters the Jacobian; the unit corner gives the same picture.

## The score read

`deep_transformer(stream="normalized", branch_scale=L^−½)`, Adam: the derived gains (q init/lr 1, k L^−½) leave
`scores` at L^−½ and `probs` degenerate. That is one corner of a forced trade-off, not a gauge artifact.

1. *Split gauge, product not (proof; `tests/test_half_depth_scores.py`).* Scores see the gains only through g_q ⊙ g_k.
   By Adam's scaling identity (W = sV: lr × s, ε / s, weight decay / s) (g_q, g_k) → (c g_q, g_k/c) leaves training
   unchanged (the engine's L^−1/4 split matches the derived split to 1.8e-15; unit gains differ). The product sets the
   score scale and softmax is not scale-invariant. Without q/k norms the L^−½ lands on W_k.
2. *Input-independent bound (proof).* RMSNorm gives |q̂|, |k̂| ≤ √d_h, so |s| ≤ m d_h max_c |g_q,c g_k,c|, and Adam's
   bounded per-coordinate step gives max|g_q g_k| ≤ L^−½(1 + Cη₀t)²: scores reach Θ(1) only after t ~ L^1/4 steps.
3. *Forced trade-off (sketch; engine rows, not independently derived).* With the blocks' own changes coherent, each
   block's own change pre-multiplier is ≤ L^−½, and through the value path and the softmax Jacobian so are own Δprobs
   and Δscores. Nondegenerate scores are then Θ(1) by init (q/k lazy); non-lazy scores are ≲ L^−½, so degenerate.
   Both corners linearise the learned change.
4. *Choice.* `non_lazy` fails for the branch interior at both corners, so enforcement falls back to the upstream-first
   order (W_q's lr first, then the gain product): a convention, not a derived priority. `desiderata=("nondegenerate",)`
   alone attains the unit-gain corner (findings 2026-10-28).

**Measured** (`python -m experiments.half_depth_scores`; d_model 64, T 8, seeds 0–2, L = 4–256): init deviation is
within ~15% of its null at both corners; own Δscores and Δprobs halve per 4× depth at both corners (the L^−½ reading
rests on that, not a fit) and are linear for L ≥ 64; the drift Δprobs separates the corners (L^−½ derived, flat at unit
gains).

## Open (todo P0.1)

Findings 2026-10-14, 2026-10-28 to 2026-10-30. Each item says where the note above states it; only the detail the note
lacks is added.

- **Init transport (Stream ε > 0, moving frame).** An expectation bound on G^c at stream ε > 0 and ε of order one
  ("Stream ε > 0", Open). Tie the Lean moving-frame model to the shipped block: equivariance, antipodes, random h_0,
  stream ε > 0 ("Moving frame"). Also open: an instance with non-scalar frame maps (the Lean one,
  `householder_block_transport`, has scalar maps and a state-independent J).
- **Trained transport at fixed n, uniformly in L.** A signed bound on the flips the rotation coupling changes, or
  robust transport over Adam's step box; a second-order bound for a Θ(1) response at Θ(1) lr ("Trained transport",
  "What the clause gives", "Measured and open").
- **Attention transport.** n = 32 at large L, longer T, batches, more steps ("Attention blocks", Open). A P_eff that
  grows with the data: P_eff is declared fixed along seq, so the attention average of W_v's own change is seq^-1/4 by
  the rule (−0.13 measured), and Δattn/attn is 0 derived (−0.15 measured).
- **The external skew-orthogonal Adam theorem** stays unverified, missing the parameter-to-block estimate (16) ("The
  α = ½ rules").
- **α = ½ drift** ("α = ½ drift"): j_x in closed form (none for L ≥ 2); the n = 128 r0 offset (−.0017 ± .0006
  against the evaluator); the 1/n offset beyond its RMS terms (gradient term misses +0.24 ± 0.035 n-units); a
  non-heuristic width limit for a sign step (sign and the ReLU mask are not pseudo-Lipschitz).
- **Jointly infeasible desiderata** (decided 2026-10-29). `lint()` reports every maximal attainable subset as one
  conflict finding; the opt-in priority order is recorded in `Derivation.stated`; stability at init is never droppable.
  Not about the normalised stream; kept here from the old P0.1 list. Related, in done.md: "P0.10 infeasible LPs name a
  minimal conflicting row set (2026-10-23)"; findings 2026-10-28 "Desiderata split change bounds at their terms;
  infeasible solves name a canonical minimal conflict".
