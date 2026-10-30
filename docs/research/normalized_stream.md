# Normalised-stream transport and the α = ½ rules

This repo's own work on the nGPT-style normalised stream h_{l+1} = Norm(h_l + c a_l ⊙ (Norm(F_l(h_l)) − h_l)),
c = L^−½, with the engine's α = ½ rules. The external source it started from is transcribed, unverified, in
`hdepth_one_step.md` (ninth follow-up). Status words: **Lean** (theorem named), **proof** (on paper, here),
**certified** (rigorous numerical bound), **heuristic**, **measured** (observation, seeds stated), **open**.
Experiments run in float64 on the shipped path (`GraphModel` / `EngineOptimizer`) unless stated.

The engine's clause is `assumptions.NORMALIZED_STREAM_TRANSPORT`: along the interpolation of a fixed number of steps,
init included, every stream tangent Jacobian D h_m / D h_l has operator norm ≤ K, the block average of the inverse
branch RMS is ≤ K and every pre-normalisation sum has RMS ≥ 1/K; K free of depth at each width, subpolynomial in
width. It is a stated hypothesis. Below: what is proved at init, what blocks the trained case, and the measurements.

## The α = ½ rules

- **Exponent check (proof, exponent level).** Init overlap A^L = exp(−Ls²/2 + O(Ls³)) (a0 = 1: 0.597 at L = 4096
  against e^−½ = 0.607). With δ_F ~ nη_W per block and a coherent own channel, a bounded, lr-linear stream response
  needs Lc(a0 nη_W + η_a) = Θ(1): the engine's α = ½ rates (η_a ~ L^(α−1), η_W ~ L^(α−1)/n); matched ε is the gradient
  size c/n of both groups; a0 ~ L^−½ gives Θ(1) own change. Imposed α = 1 reproduces the α = 1 column.
- **The external skew-orthogonal Adam theorem** stays unverified. Structured check (measured, seed 0):
  `python -m experiments.normalized_stream_depth --structured` (first Adam direction g/(|g|+ε) by hand, source rates,
  skew-orthogonal blocks through `torch_ops.normalized_residual`, L ∈ {4, 16, 64}, n ∈ {16, 64}, both α, λ = 0.01):
  max ratios 0.1930 to the source's (11), 0.001897 to (12). Lean parked after three rounds; missing: the
  parameter-to-block estimate (16) (W = R + ΔW, a = a0 + Δa with ‖ΔW‖_op, ‖Δa‖_∞ ≤ λk_L gives
  ‖Φ(h) − Qh‖ ≤ C c k_L λ uniformly on the sphere).
- **Shipped MLP stack (measured, 3 seeds, n = 64 / 128, L = 16 / 64 / 256; `python -m
  experiments.normalized_stream_depth`).** Own-change slopes −0.49 / −0.50. At base lr 0.5 the movement saturates
  (≈ 0.8 on the unit sphere) and the halving ratio is 1.37–1.60, below the preregistered 1.8; at base lr 0.05 the α = ½
  arm gives 1.94–1.98 at every L, while depth-independent rates fall 1.72 → 1.32 from L = 16 to 256 (saturation). The
  L-dependence of the α = ½ movement is the drift below.

## Init transport

Shipped α = ½ MLP stack at init, one sample: a = 1, W_a, W_b ~ N(0, 1/n) i.i.d., c = L^−½ < ½, branch-norm ε_b > 0.
Items 1–3 take stream and embedding renormalisation ε = 0 (states on the radius-√n sphere); "Stream ε > 0" extends
them. A_j is block j's tangent map, T_{m←l} = A_{m−1}…A_l. The theorem: E sup_{l<m} ‖T_{m←l}‖² is bounded uniformly
in L at each fixed n ≥ 4, with explicit certified constants, and width-uniform up to an n^o(1) factor at every
stream ε. Recompute every constant here: `python -m experiments.normalized_stream_constants`.

### Moving frame (item 1)

**Proof.** The block law is O(n)-equivariant (tested; a non-constant a breaks it). With Q_{j+1} = R_j Q_j, R_j the
minimal rotation from h_j to h_{j+1}, the maps Ã_j = Q_{j+1}^T A_j Q_j on e_1^⊥ are i.i.d., ‖T_{m←l}‖ =
‖Ã_{m−1}…Ã_l‖ and Schur over O(n−1) gives E Ã = λI. So E ‖T_{L←0}‖_F² = (n−1)(E|Ãe|²)^L.

**Lean** (`Proofs/StreamTransport/{MovingFrame,FrameLaw,BlockFrame}.lean`, generic): the norm identity for isometric
frames (`stream_transport_frame_change`); the scalar mean from invariance under line reflections, no Haar measure
(`stream_transport_scalar_mean`); a past-driven reframing keeps i.i.d. weights i.i.d. (`iIndepFun_reframe`); and
`stream_transport_moving_frame`: on an abstract block model with an O(n)-invariant weight law and O(n)-equivariant
block map, tangent map and R, the Ã_j are i.i.d. with mean λI and Doob over intervals holds. **Not tied to the
shipped block:** equivariance of block, tangent map and R is tested, not proved; R must be extended to antipodal pairs
and zero vectors, F to a zero pre-normalisation state (NaN in the code at ε = 0); h_0 is fixed (a random embedding
needs conditioning); stream ε = 0.

### Doob over intervals (item 2)

**Lean.** For independent integrable A_j with E A_j = λ1 ≠ 0 in a second-countable Banach algebra, f(l,m) =
|λ|^−(m−l) ‖A_{m−1}…A_l‖: E sup_{l≤m≤L} f(l,m)^p ≤ (p/(p−1))^{2p} E f(0,L)^p for every real p > 1. Depth enters only
through the endpoint. `TensorEngine.StreamTransport.lintegral_sup_interval_rpow_le_of_iIndep` (claim
`stream_transport_doob_intervals`), via `lintegral_runMax_rpow_le` (Doob's Lᵖ inequality from Mathlib's weak one) and
`lintegral_sup_interval_rpow_le`.

### Per-block moments (item 3)

**Proof** (certified sums; `experiments/normalized_stream_constants.py`). One block in its frame: |h|² = n, unit
e ⊥ h, c' = c/(1−c), branch output b (|b|² = nβ² ≤ n), g = Db e, a = ⟨e,g⟩, ρ = ⟨h,b⟩/n, σ = ⟨b,e⟩, τ = ⟨h,g⟩,
ν = ⟨b,g⟩, N' = 1 + 2c'ρ + c'²β² ≥ (1−c')², G_p = E|g|^p, μ_2 = E|Ãe|².

1. *Exact forms* (tested to 1e-12 on the shipped block): |Ãe|² = (|e + c'g|² − c'²ζ²/(nN'))/N', ζ = σ + τ + c'ν.
   With d the unit normal to h in span(h, b), p = ⟨d,e⟩, C = cos θ = (1+c'ρ)/√N', S = sin θ = c'√(β²−ρ²)/√N':
   ⟨Re, Ae⟩ = (1 + c'a + (C−1)p(p + c'⟨d,g⟩) − S p c'⟨h,g⟩/√n)/√N', affine in the unbounded scalars a, ⟨d,g⟩,
   ⟨h,g⟩/√n (each ≤ |g|).
2. *Flip and Haar* (transformations tested on the shipped block). W_b → −W_b keeps the law and maps each form at c'
   to its value at −c', so μ_2 and λ are even in c'. W_b → QW_b keeps the law; averaging over Q, over the stabiliser of
   h, or over the reflection S across e^⊥ (negates a, σ, p) gives E[ρ² | β, |g|] = β²/n, E[ρ⁴ | β] = 3β⁴/(n(n+2)),
   Eσ² = Eβ², Eτ² = G_2, E[p² | ρ] = 1/(n−1), and mean 0 for every S-odd term.
3. *Upper (c' < 1):* μ_2 ≤ 1 + c'²(M_2 + c'M_3 + c'²M_4) with M_2 = G_2(1−1/n) − Eβ²(1−3/n) (exact c'² coefficient),
   c'M_3 = (Eβ² + G_2)(1 − (1+c')^−4)/n (the only odd term, from N' ≤ (1+c')²),
   M_4 = 1 + c'² + c'²(2+c'²)(3(G_2+1) + 4(2+c'²)(G_1+1))/(1−c'²)² (n ≥ 4). The even part of W/N' (W = |e + c'g|²)
   is 1 + c'²(m_2 + c'²(|g|²−β²)β²)/D with m_2 = |g|² − β² − 4ρ(a−ρ), D = N'(c')N'(−c') ≥ (1−c'²)²; the c'⁴
   remainder c'⁴E[Q/D], Q = (|g|²−β²)(4ρ²−β²−c'²β⁴) + 4ρ(ρ−a)(4ρ²−2β²−c'²β⁴), has E Q ≤ 1 + c'² (item 2) and
   |1/D − 1| ≤ c'²(2+c'²)/(1−c'²)².
4. *Lower (c' < 1):* ⟨Re, Ae⟩ = f P_1 + f² P_2, f = N'^−½, P_1 = 1 − p² + c'(a − p⟨d,g⟩),
   P_2 = (1+c'ρ)(p² + c'p⟨d,g⟩) − c'² q p t, q = √(β²−ρ²), t = ⟨h,g⟩/√n. Its even part is exact; the c'² coefficient
   (3ρ²−β²)/2 − aρ − σ²/(2n) − στ/n has mean −(½ − 1/n)Eβ², and the remainder T_A + T_B + T_C has T_A ≥
   −(15/4)c'⁴ρ²β², T_B S-odd (mean 0), the S-even part of T_C ≥ −c'⁴(8+2c'²)p²ρ²/(1−c'²)². So
   λ ≥ 1 − c'²(Λ_2 + c'²Λ_4), Λ_2 = ½ − 1/n, Λ_4 = 15/(4n) + (8+2c'²)/(n(n−1)(1−c'²)²), free of g (the window never
   enters λ). The even forms, the decomposition and its pointwise bounds are tested on shipped scalars.
5. *Moments:* given k active units, R = |relu(W_a h)|² ~ χ²_k, V ~ χ²_n,
   E[|g|² | k,R,V] = (k−1)(n−1)/(n²s²) + ε²(V+k−1)/(n²s⁶), s² = RV/n² + ε (matches shipped samples). Every integrand is
   decreasing in (R, V) times 1 or V, so left-edge Riemann sums with exact χ² cell masses and partial means are upper
   bounds, no truncation (floating point aside; right-edge lower sums within 1.5%, 3% for the k = 2 part). Every moment
   is finite for ε > 0 and G_1 is bounded uniformly in ε. G_2 is not: its k = 1 part (one active unit within ~√(nε) of
   0, the *window*) → 2^−n E√V (3π/8)/√(2πε); the k = 2 part is O(n² 2^−n log 1/ε).
6. *Assembly:* E sup_{l<m} ‖T_{m←l}‖² ≤ 16 w μ_2^L max(1, λ^−2L) ≤
   16 w exp(Lc'²(M_2 + c'M_3 + c'²M_4) + 2Lx/(1−x)), x = c'²(Λ_2 + c'²Λ_4) < 1, Lc'² = (1−c)^−2; w = n − 1
   (Frobenius) or the width-uniform factor below (`width_factor`). Where loose, use (n−1) Σ_{l<m} μ_2^(m−l); the minimum
   is finite for every L ≥ 5 and tends to K_∞ = 16 w e^{M_2 + 2Λ_2}.
7. *Operator norm (P_op), uniform in n ≥ n_0(ε).* Ã − λI = P(R^T − I)P/√N' + (1/√N' − 1)P + (1−λ)P +
   c' R^T P_{ĥ'} Db P/√N'; Minkowski over the four terms with ρ = βu, u a uniform sphere coordinate (`sphere_mean`),
   ‖P(R^T−I)P‖ ≤ c'²/N', |N'−1| ≤ c'(2|u| + c'), |1−λ| ≤ c'²Γ, Γ = max(Λ_2 + c'²Λ_4, (M_2 + c'M_3 + c'²M_4)/2), and
   E[X²/N'] ≤ H_2 E(1−c'|u|)^−2 for X = ‖Db P_h‖. Db P_h splits into an exact rank-one part
   (E[· | k,R,V] = ε²(n−1)V/(n²s⁶)) and a product of independent Gaussian blocks G_1 G_2, bounded by conditional
   Sudakov–Fernique, Poincaré and Gordon (`_product_operator`). So E‖Ã − λI‖² ≤ κ c² λ² (`operator_variance`,
   `operator_constant`), κ → (n^−½ + √H_2)² as L → ∞, and H_2 ≤ 9 + O(1/n) away from the window.

**Window truncation (proof).** B_j = {block j has one active unit, pre-activation < ε_b^{1/4}} is a W_a event,
flip- and frame-invariant, so conditioning on ∩B_j^c keeps items 1–2; P(B_j) ≤ √(2/π) n 2^−n ε_b^{1/4}, and off B_j
the window contributes ≤ n 2^−n √ε_b n⁴/((n−2)(n−4)). Then P(sup > t) ≤ K^trunc/t² + L √(2/π) n 2^−n ε_b^{1/4}
(n ≥ 5); the k = 2 part's log 1/ε_b stays.

**Values (certified), branch ε_b = 1e-12.** L_0 = first L with bound ≤ 2K_∞; sup_L over L ≥ 16 (every L ≤ 1e5
evaluated; beyond, the bound is non-increasing in L since Lc'² = (1−c)^−2 and every per-block bound falls with c):

| n | G_2 (window) | G_1 | H_2 | M_2 | M_3, M_4, Λ_4 at c' = 1/3 | K_∞ | L_0 | sup_L bound |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 29.7 (28.4) | 1.060 | 624 | 27.1 | 3.94, 33.6, .278 | 3.3e14 | 8667 | 8.6e27 |
| 16, truncated | 1.309 (9.5e-8) | 1.060 | 19.5 | 0.415 | .296, 8.33, .278 | 872 | 49 | 1.8e4 |
| 32 | 1.115 (6.2e-4) | 1.027 | 15.1 | 0.174 | .136, 8.08, .128 | 1.5e3 | 40 | 2.2e4 |
| 64 | 1.053 (2.0e-13) | 1.013 | 12.7 | 0.083 | .066, 7.99, .061 | 2.9e3 | 37 | 3.7e4 |
| 128 | 1.026 (1.6e-32) | 1.007 | 12.2 | 0.041 | .032, 7.95, .030 | 5.7e3 | 35 | 6.9e4 |

K_∞ grows like 16(n−1) (Frobenius). Any proof through the endpoint second moment pays μ_2^L ≤ E‖T_{L←0}‖², and the
window enters μ_2 − 1 at order c'² (sketch), so at n = 16 the untruncated constant carries e^{27} from an event of
probability ~1e-9 per block; the truncated statement is the useful one there.

**Tightness (measured, 3 seeds; `--per-block`, `--operator` of `python -m experiments.normalized_stream_transport`).**
The sampled c'² coefficients match the exact M_2 and −(½ − 1/n); remainders are O(c'²) (the flip makes μ_2 and λ even)
and fall about 20× from L = 16 to 256. The proved bounds hold everywhere: at L = 256 within 1.2–1.3× (μ_2 − 1) and
1.004× (1 − λ) for n ≥ 32; at L = 16 the c'⁴M_4 term leaves 7–25× on μ_2 − 1. Proved κ = 26 / 22 / 20 at L = 64 and
16.5 / 13.6 / 12.8 as L → ∞ (n = 32 / 64 / 128); measured E‖Ã − λI‖²/c'² is 6.7–8.4, flat in n = 16–128, so (P_op)
is 1.7–3.7× loose for n = 32–128 (about 5× at n = 16 truncated).

### Stream ε > 0

Stream and embedding renormalisation ε > 0 (shipped 1e-12). h_j = r_j d_j, |d_j|² = n, r_{j+1}² = m_j/(m_j + ε), m_j
the pre-normalisation mean square.

1. **Factorisation (proof; tested to 1e-12 at ε = .05).** A_j = (r_{j+1}/r_j) Ψ_j, Ψ_j the ε = 0 block's tangent map at
   d_j with step γ_j = ca/((1−ca) r_j + ca) and branch-norm ε_b/r_j². The radius factors telescope, so in the moving
   frame Ψ_j = Ψ(r_j, ω_j) with i.i.d. ω_j and r_{j+1} = g(r_j, ω_j): the scalar radius chain is the only coupling,
   and it breaks item 2's reversed step.
2. **Radius (proof).** For L ≥ 16, ε ≤ 10^−3, r_0 ≥ ½: r_j ∈ [1−η, 1] for j ≥ 1 (η = 64ε), an invariant interval on
   which g is ℓ-Lipschitz (ℓ = 40ε), so chains driven by the same ω merge: |r_j − r'_j| ≤ ℓ^(j−a) η.
3. **Suffix bound (proof given (P)).** Frozen suffixes (radius reset to 1 at a, same ω) are σ(ω_[a,m))-measurable;
   Cairoli's two-parameter Doob over these windows gives X ≤ C_Λ S + X η Z* (1 + B), with E S² ≤ 16(n−1) Π_j sup_r
   μ_2(r), C_Λ = sup 1/(Λ_a Λ_(m,L)) and B = sup_a E‖Ψ_(a←0)‖/Λ_a.
4. **(P), the per-block bounds (proof; `stream_eps_bounds`).** On r ∈ [1−η, 1], Ψ(r) is item 3's block with step
   γ' = c'/(1−η) and branch ε' ∈ [ε_b, ε_b(1−η)^−2]: only the ε²-parts of the moments widen, by (1−η)^−4 (`widened`).
   sup_r μ_2 ≤ 1 + γ'²(M_2 + γ'M_3 + γ'²M_4); |λ(r) − λ(1)| ≤ (γ'−c')γ' K_c + η γ'² K_ε = O(c²η) (`drift_bounds`,
   `drift_terms`; averaging over the sphere coordinate u cuts K_c from 242 to 11 at c' = 1/3, n = 32); K_c, K_ε are
   linear in G_1, so the window does not enter; E sup_r ‖Ψ‖² ≤ (1+γ√H_2)²/(1−2γ)², E sup_r ‖∂_r Ψ‖² = O(c²). The start
   block uses η_0 = √ε (r_0 ≥ 1 − √ε), giving μ_0 and λ_0.
5. **Mean products (proof).** Peeling one block at a time, Λ_a ≥ (3/4) λ(1)^(a−1) λ(r_0) and Λ_(m,L) ≥
   (3/4) λ(1)^(L−m) once the budget L sup_r |λ(r) − λ(1)| B_0 ≤ ¼, B_0 = √(n−1) max(1, (√μ̄/λ)^L) max(1, √μ_0/λ_0)/λ.
   Then C_Λ ≤ (16/9) max(1, 1/λ_0) max(1, λ^−(L−1)), B ≤ 2B_0 and P(η Z*(1+B) > ½) = O(L c² η²) = O(ε²).

**Theorem (proof).** For n ≥ 4 (n ≥ 5 truncated), L ≥ L_*(n, ε_b), ε ≤ ε_0(n, ε_b) (free of L), conditionally on
r_0 ≥ 1 − √ε, with G = {η Z*(1+B) ≤ ½}: P(G^c) ≤ C_1 ε² and E[sup_{l<m} ‖T_{m←l}‖²; G] ≤ C_2 =
256 C_Λ² w μ_0 μ̄^(L−1). So P(sup > t) ≤ C_2/t² + C_1ε² + P(r_0 < 1 − √ε), uniformly in L. For the shipped
one-sample embedding P(r_0 < 1 − √ε) = O(ε^{n/4}) (`embedding_probability`; 1.6e-48 at n = 16). At ε = 0, G = Ω and
this is item 2. Window truncation carries over (B_j is read at d_j, scale-free; every constant changes only through
`truncated_moments` and (1 − p_w)^−1): P(sup > t) ≤ C_2^trunc/t² + C_1^trunc ε² + L p_w, p_w = 1.95e-7 per block at
n = 16, 5.9e-12 at n = 32.

**Values (certified).** Conditions: ε ≤ 1e-3, λ, λ_0 > 0, ℓ√(E N²) ≤ ½, the budget. ε_0 by bisection
(`stream_eps_scan`); every L ≤ 2000 evaluated, the rest bounded at once by `stream_eps_tail` (every L-weighted factor
is non-increasing in L):

| n | L_* | ε_0 over L ≥ L_* | ε_0 over L ≥ 256 | P(G^c) bound at 1e-12 | C_2, L ≥ L_* / L ≥ 256 |
|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 8.8e-12 | 1.2e-11 | 0.79 (useless) | 2.6e17 / 2.2e17 |
| 16, truncated | 16 | 1.9e-6 | 2.5e-5 | 1.1e-12 | 7.2e5 / 5.5e4 |
| 32 | 16 | 2.1e-6 | 2.3e-5 | 1.2e-12 | 9.5e5 / 9.1e4 |
| 64 | 16 | 1.9e-6 | 1.8e-5 | 1.8e-12 | 1.6e6 / 1.7e5 |
| 128 | 16 | 1.6e-6 | 1.4e-5 | 3.3e-12 | 3.1e6 / 3.3e5 |

So the shipped 1e-12 meets the hypotheses for every L ≥ 16 at n ≥ 32, and at n = 16 with window truncation (margin
1.6–2.1e6×). The budget binds at small L (L = 16, n = 32: B_0 = 40, K_c, K_ε ≈ 11, 15). **Open:** an expectation bound
on G^c (needs E|Ãe|⁴ ≤ 1 + O(c'²), bringing in G_4, window ∝ ε_b^{−3/2}); ε of order one.

### Width-uniform constant

**Proof, stream ε = 0.** Item 2 needs only E f(0,L)², which the product bound of Huang, Niles-Weed, Tropp and Ward
(`docs/papers/products_random_matrices.md`, Theorem 5.1, q = 2) gives without the Frobenius factor: with (P_op)
(E‖Ã − λI‖² ≤ κc²λ², λ^L ≤ e^κ, κ free of L and bounded uniformly in n ≥ n_0(ε)), v = Σσ_i² ≤ κ and
E sup_{l<m} ‖T_{m←l}‖² ≤ 16 max(1, λ^2L) exp(2 max((2v log n)^½, 2v)) = exp(O((κ log n)^½)): subpolynomial in n,
which is all an exponent sees.

**Proof, stream ε > 0.** The Ψ_j are adapted, not independent: E[Ψ_j | F_j] = λ(r_j)I and
E[‖Ψ_j − λ(r_j)I‖² | F_j] ≤ sup_r E‖Ψ(r) − λ(r)I‖². The same paper's Theorem 7.4 holds under these conditional
moments (our extension, `docs/papers/products_random_matrices.md` 9b), giving E‖Ψ_(L←0)‖² ≤
e^((p−1)v)(n−1)^(2/p) μ_0 μ̄^(L−1), v ≤ σ_0² + Lσ², bounded in L. So w = min(n−1, e^(2(2v log n)^½)) in C_2, C_1 and
the budget: the stream ε > 0 theorem is width-uniform up to n^o(1) as well.

**Numerically useless.** Sampled v at stream ε = 0 (`--init-only`, seeds 0–2) is 13–16 at L = 16 and 10–11 at L = 64
for n = 16–256 (consistent with an n-uniform κ; 2–2.5× below the proved κ); at stream ε > 0, v = 40 / 26 / 20 at
L = 16 / 64 / 256 (n = 32). The bound beats 16(n−1) only once log n > 8v, so w = n − 1 at every width evaluated. A
usable constant needs strong convergence to the free multiplicative walk, which no result covers for ReLU factors.

### Scope and finite width

- No n(L) is needed at fixed n. Explicit constants need n ≥ 4, the truncated statement n ≥ 5 (E V^−2 needs n > 4).
- **Branch RMS (proof).** ρ_u² = (|relu(x)|²/n)(χ²_n/n) is i.i.d. over blocks and 0 with probability 2^−n, so a
  lower bound with probability 1 − δ needs n ≥ log₂(L/δ'), δ' = −log(1−δ); Chernoff gives ρ_u ≥ 1/8 for
  n ≥ 8.9 log(2L/δ). Both fail at fixed n as L → ∞; the assumption therefore asks only for the block average.
- **Degenerate ReLU patterns** (scaling sketch): one active unit gives G_2 ∝ ε^−½, with tails P(‖A_j‖ > t) ~ t^−1/3
  up to ~c/√ε; two give P(‖Db‖ > t) ~ t^−2 and log 1/ε.
- **Batch:** the MLP Jacobian is block-diagonal over per-sample spheres, so the norm is a max of B single-sample laws
  (union bound with item 2).
- Leading terms (sketch, n → ∞): λ = (1−c)/√(1−2c+2c²), λ^L → e^−½, cancelled in mean square (|Ãe| → 1): the O(1)
  operator norm is the singular-value spread of a Ginibre multiplicative walk at time Lc² = 1.

### Measured at init

`python -m experiments.normalized_stream_transport --init-only | --stream-eps 1e-12 1e-6 1e-2 1e-1 | --suffixes`
(3 seeds unless stated; nulls on R^(n−1): ((1−c+cξ)I + cG)/√(1−2c+2c²) at c = L^−½, `ginibre`, and at c = ¼,
`fixed_step`, an α = 0 control).

- The supremum over all intervals stays at 2.6–3.8 from L = 16 to 256 at n = 16–128 while `fixed_step` grows (n = 128:
  3.59 → 10.18); at n ≥ 64 it is within or below the `ginibre` seed spread, 29–40% above it at n = 32. λ̂^L tracks the
  closed form; the minimum branch RMS falls with L at fixed n as its per-block law predicts.
- Stream ε up to 0.1: the paired change of the sup is linear in ε (1e-12 and 1e-6 agree to two digits), O(ε) relative
  (up to 1.6ε in mean, seed sd ≈ ε), with no significant growth from L = 16 to 256 (a √L ε effect would grow 4×); at
  n = 16 the means rise and a √L alternative is not excluded with 3 seeds. The radius defect is ε/2m.
- Endpoint ‖T_{L←0}‖ over n = 32–1024 (6 seeds; 2 at n = 1024): no n trend at L = 64 (+.002 ± .060 per doubling of n,
  n = 32–512); over n ≥ 128 a slope up to about +.12 per doubling (≈20% over the range) is not excluded. Consistent
  with, not evidence for, an n-uniform bound.

## Trained transport

### What the clause gives

- **Exponents.** The α = ½ exponents enter through |h'_m − h_m| ≤ K Σ_l |own_l| along the interpolation (Duhamel),
  K free of depth at each width. A K subpolynomial in width changes no exponent, and the width exponent at fixed depth
  is a Tensor Programs vector statement needing no operator norm, so no log-free width-first concentration is needed.
- **The clause at trained points** gives the depth-uniform O(λ) upper bound on the response at Θ(1) λ. A Θ(1), linear response
  at Θ(1) λ also needs a second-order bound (B_2 > B_1 at lr .5, below) or the engine's non-cancellation assumptions:
  open. Init transport alone justifies only the λ → 0 slope at fixed L (Adam's direction is free of λ; ReLU gradients
  are continuous at a.s. every init); the o(λ) remainder need not be uniform in L.
- **Pre-normalisation RMS (lemma, proof; a sufficient condition the engine does not check).** Normalised branch,
  stream ε = 0, step a from 1 without decay, Adam lr λc on a: one Adam step moves a coordinate by at most C_A(s) lr,
  C_A(s) = (1−β1)/(1−β1^s) ((1−β2^s)/(1−β2))^½ Σ_(k<s) (β1/β2^½)^k (sum 2.414 at t = 2, β = (.9, .99)), so
  rms(y) ≥ ½ once c(1 + λc Σ_{s≤t} C_A(s)) ≤ ¼. It fails for L ≤ 16 or large λ, and stream ε > 0 needs the radius
  bound at trained points (not done), so the clause stays in the assumption.
- Normalisation alone cannot give the clause (the external source's fixed-point example), and the linear
  skew-orthogonal O(1/L) perturbation argument does not transfer: D_h Φ_l moves by O(L^−½) per block when its input
  moves by O(1).

### Perturbation reduction

**Lean** (any normed ring; `Proofs/StreamTransport/Insertion.lean`, claim `stream_transport_perturbation`). With A_j
the initial tangent maps (projection mismatches absorbed into E_j) and every contiguous initial product ≤ K:
‖Π_j(A_j + E_j)‖ ≤ K Π_j(1 + K‖E_j‖) ≤ K exp(K Σ_j ‖E_j‖) (`seg_add_eq_sum_powerset`, `norm_insertion_part_le`,
`norm_seg_add_le`, `norm_seg_add_le_exp`, `norm_seg_add_interval_le`), and ≤ K + Σ_{r≥1} B_r with B_r the norm of the
ordered r-insertion part (`norm_seg_add_le_insertion_parts`). The coherent route needs Σ‖E_j‖ ≤ M; the incoherent one
needs the B_r.

**Gauge.** E_j = R_{j+1}^T A'_j R_j − A_j, R_j the rotation of the plane of (h_j, h'_j); product norms are unchanged.
The rotation term T_j = P_{j+1}(R_{j+1}^T R_j − I)P_j(1 + O(c)) is O(cλ) per block; summation by parts telescopes
every ΔΩ_j into two O(λ) boundary terms plus a commutator odd in W_b (**Lean**,
`TensorEngine.StreamTransport.rotation_summation_by_parts`, claim `stream_transport_rotation_summation`).

### Obstructions

- **The coherent route fails (measured).** One flipped ReLU unit changes D F_j by ±b_i a_iᵀ (norm ≈ 1), so
  ‖E_j‖ ≈ c once any unit flips. Moved-input flips per block are within 8% of nδ/π (Sheppard; δ the stream
  displacement RMS; within 3.5% from L = 1024), ‖E_j‖ ≈ c√k_j, and Σ‖E_j‖ grows like √L (L^0.45, n = 32, lr .05,
  L = 64 → 4096). So K exp(K Σ‖E_j‖) is never uniform in L at fixed λ; with nδ ≪ 1 it holds only for
  λ = O(n^−1 L^−½) (assuming δ = Θ(λ)).
- **Decoupling (a) is refuted (measured; `--flip-coupling [--control]`, lr .05, 3 seeds).** Two copies differ only by
  W_b^j → −W_b^j at j = L/2. Log-slopes from L = 64 to 1024 (± SE; control: GELU and ε-dominated, linear-response Adam,
  which reads about −½):

  | n | statistic | shipped | control | difference |
  |--:|:--|--:|--:|--:|
  | 32 | init suffix change | −.40 ± .03 | −.63 ± .03 | 4.8 SE |
  | 32 | cotangent ratio | −.40 ± .03 | −.60 ± .05 | 3.2 SE |
  | 32 | earlier updates | −.27 ± .01 | −.52 ± .07 | 3.6 SE |
  | 32 | trained input | −.46 ± .03 | −.52 ± .09 | 0.7 SE |
  | 64 | init suffix change | −.28 ± .06 | −.53 ± .05 | 3.3 SE |
  | 64 | cotangent ratio | −.21 ± .05 | −.49 ± .04 | 4.6 SE |
  | 64 | earlier updates | −.15 ± .04 | −.47 ± .06 | 4.7 SE |
  | 64 | trained input | −.13 ± .09 | −.49 ± .07 | 3.1 SE |

  ReLU patterns and Adam's sign-like step (batch 1: rank-one gradient, whole rows flip) are Hölder-½ in their inputs,
  so the odd-in-W_b^j centring of the sketch's c O_j term fails; its triangle-inequality sum grows like L^(1/4).
- **Norm-based second-order bounds do not close it (analysis; `--second-order`).** With ξ_j the sign of W_b^j and
  X_j the full-interval insertion terms, E‖ΣX_j‖_F² = Σ E‖X_j‖² + Σ_{j≠k} E[D_j D_k ⟨Y_j, Y_k⟩] (Walsh). A threshold
  membership changes on a window as wide as the input change, so ‖D_k Y_j‖ ≈ c^½ ‖Y_j‖ at best and the pair sum is
  √L nδ; measured, the earlier blocks' ‖E⁺ − E⁻‖/‖E⁺‖ decays no faster (L-slopes −.17 ± .07, −.07 ± .08). Matrix
  Efron–Stein fails by the same factor; decoupling inequalities need kernels in two blocks only; martingale
  inequalities need a filtration, which the insertion series lacks (each term depends on prefix and suffix), as does
  the adapted product bound (backprop makes every trained factor depend on later blocks).
- **Exchangeable pair.** *Rotation coupling (proof):* T_j flips W_b^j and rotates every later block by the minimal
  rotation R between the two block-(j+1) states (W_a^m → W_a^m Rᵀ, W_b^m → R W_b^m, W_out → W_out Rᵀ); it is a
  law-preserving involution, the loss is unchanged and every later init state, cotangent and tangent map is exactly
  R-conjugated, so at init only block j's map changes. Trained points are not equivariant (Adam's coordinatewise
  operations do not commute with R). *Identity and bootstrap (proof):* with X̃_k = Rᵀ(X_k ∘ T_j), X̃_j = −X_j + Δ_j,
  G_j = Σ_{k≠j}(X̃_k − X_k), S = ΣX_k: E‖S‖² = Σ E‖X_j‖² − ½ Σ E⟨X_j, Δ_j + G_j⟩ + ½ Σ E⟨Δ_j, S̃⟩, so
  d_j ≤ βc x_j and g_j ≤ γc(m + √D) would give m ≤ C(β, γ)√D uniformly in L. *Measured (`--rotation-coupling`,
  one Adam step, n = 32, j = L/2, 6 seeds, slope of the rest of G_j from L = 64 to 1024, Welch SE):*

  | | ReLU | GELU | difference |
  |:--|--:|--:|--:|
  | shipped Adam | −.34 ± .04 | −.61 ± .07 | 3.2 SE |
  | linear Adam (`--linear-adam`) | −.29 ± .05 | −.61 ± .08 | 3.3 SE |

  Swapping Adam changes nothing; the binding root is the ReLU flip sets. The algebraic part, the trained input change
  and the flip-set change f fall like c in all four arms (−.52 to −.59). Heuristic: f ∝ c, each changed flip is an O(c)
  rank-one term of its own sign, so ‖G_j‖ ≈ √f ‖S‖ ∝ c^½ and the bootstrap loses L^(1/4); the measured −.34 is about
  2 SE steeper than −¼, so the asymptotic exponent is not pinned down.

### Measured

`python -m experiments.normalized_stream_transport` (default grid; `--insertion`, `--second-order`, `--series`).

- **Products.** Full grid (n = 32 / 64 / 128, L = 16 / 64 / 256, lr .05 / .5, init and two Adam steps, 3 seeds): the
  supremum over intervals is 1.7–3.7 (seed means) and does not grow in L (L = 64 → 256 differences of the max within
  1.83 pooled SE at init and at step 2, except one decrease of 4.1 SE); per-block growth falls like 1/L; lr .05 endpoints stay within init seed variation,
  lr .5 lowers the norms. n = 32, L = 1024: 2.85 ± .53 at init, 2.76 ± .50 and 1.76 ± .08 after two steps at lr .05 / .5.
- **Insertions (step 2, 3 seeds).** B_1 (max over intervals) does not grow from L = 16 to 256 (n = 64 lr .05: slope
  −0.24) while Σ‖E_j‖ grows like L^0.4 and a coherent control like L^0.41–0.55. At lr ≤ .05 trained exceeds the sign
  null slightly (trained / sign 1.02–1.15, matching the permuted null); at lr .5 it is about 2× the sign null and
  about the permuted null (a block-common component), not growing with L. Neither ratio moves with n = 32–256 (n = 256
  at L ≤ 64; B_1 at lr .5, L = 16 is 7.9 / 7.0 / 7.7 / 7.5 for n = 32–256) while Σ‖E_j‖ grows with n. The rotation term's
  B_1 is lr-linear at small lr and flat in L. B_1's lr exponent at n = 64, L = 64 is .43 (lr .005 → .05) and .66 (.05 → .5).
- **Full interval to L = 4096** (n = 32, `--second-order`): B_1 1.0–1.3 (lr .05), 4.6–6.1 (lr .5), the diagonal and the
  cross ratio Σ_{j≠k}⟨X_j, X_k⟩/Σ‖X_j‖² (lr .05: −.01 to .17, per-seed z −1.2 to 4.1 against block-sign nulls; lr .5: 1.8–2.5, the block-common
  component) flat in L while Σ‖E_j‖ grows 6.4× (7.1× at lr .5): no counterexample.
- **Series (`--series --series-order 4`, n = 64, 5 seeds, steps 1–4).** B_2/B_1 > B_3/B_2 > B_4/B_3 in all 40
  (L, step, lr) cells. B_2/B_1 < 1 below lr ≈ .31 / .23 / .18 at steps 2 / 3 / 4 (L = 16; .35 / .26 / .21 at L = 64;
  above .5 at step 1); the crossing falls like t^−0.74 to t^−0.80, as the displacement grows like λt (mean + 2 sd crossings are lower). At lr ≤ .09 and four steps
  every ratio is ≤ .70. At lr .05 (step 2, L = 16) B_2/B_1 is the sign null's (set by the norms ‖E_j‖). n = 128 is within about
  1 sd. ΣB_r beyond r = 4 is not measured (at lr .5, step 4, L = 64, B_1..B_4 = 9.3, 15.6, 19.1, 18.1).

### Open

- The clause at trained points, at fixed n uniformly in L. Needed: a signed bound (the flips changed by T_j correlate
  with X_j only at O(c x_j m) per block), or *robust transport*: init Jacobian products bounded along every
  pseudo-orbit whose weights stay in Adam's step box (|ΔW|_max ≤ C_t lr), a property of the init alone that meets the
  same moved-input flips, placed adversarially.
- Convergence of ΣB_r; r > 4, more than four steps, L = 256 and n > 128 for the series, n > 256 for insertions.

## α = ½ drift

The first-step movement m(L) of the final stream at base lr λ = 0.05 falls with L. **Verdict:** a finite-depth
correction to a positive, depth-independent limit; the α = ½ rules miss no exponent or log. It rests on a heuristic
width-first calculation (sign and the ReLU mask are not pseudo-Lipschitz, so the TP master theorems of
`docs/papers/tp3.md` do not cover the step), batch 1, single token, and numerical agreement below. Code:
`experiments/normalized_stream_drift_theory.py` (recursion, closed forms, depth limits, width-limit evaluator),
`experiments/normalized_stream_sign_step.py` (the sign step by hand, Monte-Carlo estimators),
`experiments/normalized_stream_depth.py` (shipped-path measurements and fits), `normalized_stream_common.py` (shared
helpers, `ratio_of_means`).

### Closed form (heuristic)

m = |λ|·slope·(1 + k|λ| + jλ² + O(|λ|³)), and to first order `m(L)/λ = 2.4111 + 3.1767 L^−½ + 2.90 L^−1 + O(L^−3/2)`.

- **Exact at finite n.** `BASE_EPS = 1e-12` makes the first `EngineOptimizer` step −lr·sign(g) (matched to 1e-13).
  With batch 1 every matrix gradient is rank one, so ΔW x' = −η⟨sign x, x'⟩ sign δ: ΔW_b r = −λs(2π)^−½ sign G_{l+1},
  ΔW_a h = −λs√(2/π) 1[U>0] sign Q (s = L^−½).
- **Width-first (Z-dot).** At init H_{l+1} = A H_l + B Z_l, G_l = A G_{l+1} + B X_l (A = (1−s)/ρ, B = s/ρ,
  ρ² = (1−s)² + s²), forward and backward independent; the input overlap is exactly A^L = exp(−½ − L^−½ + O(L^−1)).
  To first order δH_{l+1} = A δH_l + B(N_l + γ_l G_{l+1} − λs π^−½ S_l) − (λs²/ρ)|Z_l − H_l| S_l, S_l = sign G_{l+1},
  N_l fresh Gaussian noise of variance E δH_l² + 2γ_l² + (2/π − 4/π²)λ²s², γ_l = c_l − √2λs/π,
  c_l = E[δH_l X_l] = −4√2λs³l/(πρ²). Both Z-dot terms are leading order (dropping them lowers m(4) by 57%).
  `movement_slope_recursion` evaluates it exactly in O(L²).
- **Depth limit.** K(u,w) = (2/π²)(1+4u)(1+4w)r + (√2/π)(2+4u+4w)κr + (5/π + 2E|X||Y|_{r/2})(2/π)arcsin r,
  r = e^{−|u−w|/2}, κ = 3√2/π; coh(t) = ∫∫_{[0,t]²} e^{−(2t−u−w)/2} K; m∞²/λ² = coh(1) + ∫₀¹ coh
  (`movement_slope_depth_limit`). The L^−½ coefficient is the s-derivative of the continuum (3.17665; the recursion's
  fit 3.17662, tested to 2e-4); the 1/L coefficient is a fit to the recursion at L = 1024–8192. Every L^−½ term comes
  from the normalisation ρ = 1 − s + O(s²):

  | source of the L^−½ term (`corrections=`) | contribution |
  |---|---|
  | per-layer amplitudes B = s/ρ and s²/ρ (`amplitude`) | +2.411 |
  | Z-dot accumulation ∝ ρ^−2 (`zdot`) | +1.514 |
  | fresh-noise weight B² (`fresh`) | +0.593 |
  | init overlap A^L = e^{−½−s} (`overlap`) | −1.311 |
  | correlation of \|Z−H\| (`abs_correlation`) | −0.031 |

  C/m∞ = 1.32, which is why L = 16 sits 33% above the limit.
- **The |λ| kink k (heuristic).** Flipping W_out maps λ → −λ, so E m² is even in λ and every analytic O(λ²) term enters
  m² only at λ⁴: the leading non-linearity is |λ|³ in m², from ReLU mask flips. Flips are driven by N ~ N(0, m_l²/λ²),
  the W_a image of the movement so far; they lower the Stein coefficient of b' on G_{l+1} and shift the fresh-noise
  variance by 2φ(0)(E|N|³/6 − E|D|³/3)|λ|³ (`_kink_terms`). `movement_kink_coefficient` gives k exactly by central
  difference; depth limit k∞ = −0.3238 (Z-dot −0.2658, noise −0.0580; `movement_kink_depth_limit`).
- **The O(λ²) term (heuristic).** j = −(3/8)slope² + j_flip + j_x. Chord: h' = Norm(v'), so m² = 2 − 2/√(1 + x²)
  exactly, x the gnomonic displacement. j_flip (`movement_flip_curvature`): the flips' λ² terms with each layer's kink
  shifts at its kinked input moments, plus an even mean-relu shift λ² E D²/4 missed by the |λ| analysis. j_x: the
  flip-free λ² coefficient (intermediate norms, step × branch, overlap shifts), evaluated from the law, no closed form
  for L ≥ 2. Depth limit j∞ ≈ −2.180 + 0.21 − 0.33 = −2.30 (about 1%). L = 1: the exact one-layer step gives
  j = −2.2813 against −2.2811 from the closed forms (tested).
- **Exact-in-λ width limit (heuristic law, exact evaluation).** `width_limit_sign_step` evaluates the same Z-dot law
  exactly in λ with no modelling code shared with the recursion: every state is linear in independent Gaussians, the
  ReLU flips sit in four per-layer integrals done by split quadrature, the rest is sampled (M particles, eightfold
  antithetic). `width_limit_lr_coefficients` returns k, j, j_flip, j_x.

| L | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| j_flip, recursion | .0325 | .1040 | .3294 | .5231 | .6697 | .5441 | .4233 | .3458 | .2982 | .2683 | .2491 | .2363 |
| j_x, evaluator | −.1955 | −.1061 | −.40 | −.616 | −.685 | −.515 | −.407 | −.355 | −.341 | −.335 | −.334 | −.333 |
| j_x, measured | — | −.1±.07 | −.36±.07 | −.63±.05 | — | −.5±.1 | −.56±.09* | −.48±.07 | −.38±.06* | −.34±.07* | −.45±.13* | −.31±.12* |
| j | −2.281 | −4.558 | −5.845 | −6.124 | −5.290 | −4.200 | −3.490 | −3.061 | −2.805 | −2.643 | −2.537 | −2.466 |

  The evaluator's j_flip and k agree with the recursion at L = 1–128 within 1.2 SE except L = 3 on seeds 0..39 (+2.1,
  −2.6; a rerun at M = 2e5 gives +0.4, +0.1); L = 2: .10400 ± .00005 against .10397. L ≥ 256 carry an O(1/M) particle
  bias: at L = 256 the 1/M extrapolation gives .2682 and −.3839 (recursion .2683, −.3839); L = 512, 1024 ran only at
  M = 1e5 and are not counted (their j_x may be off by about 1%). Dropping the mean-relu term or using first-order
  input moments is excluded by the evaluator (tested). Measured j_x: `flip_free_remainder(kink_samples(n, L,
  range(N), [.0025], flips=False), .0025, L)`, width-extrapolated where possible (*: one width, O(1/n) bias); Σz² 7.9
  on 10 dof. Tests: `test_width_limit_sign_step_matches_the_one_layer_closed_forms`,
  `test_flip_curvature_matches_the_exact_in_lr_width_limit`.
- **Independent kink check with N ≠ 0 (measured).** `sign_step_movements` takes the exact first sign step of an
  n-wide model (equal to `movement_profile` to 1e-10, tested; no code shared with the recursion);
  `symmetric_kink_fit(kink_samples(n, L, range(N), lrs), lrs)` fits the ±λ-averaged movement as a quadratic over
  λ = .0025–.04:

  | L | 2 | 3 | 4 |
  |---|---|---|---|
  | k recursion | −.413 | −.662 | −.763 |
  | n = 256, 4000 seeds | −.405±.013 | −.656±.017 | −.817±.020 (−2.4 SE after the SE's 13% understatement) |
  | n = 512, 2000 seeds | −.409±.012 | — | −.764±.018 |
  | n = 1024, 1000 seeds | — | — | −.781±.017 |

  Dropping the noise or the Stein kink term moves k at least 15 SE off. Test:
  `test_kink_coefficient_matches_a_finite_width_monte_carlo`.

### Against the shipped path

**Small lr (measured, `movement_profile`, base lr 0.005).** m/λ against the slope at L = 2, 4, 16, 64 and
n = 256–2048 (3–8 seeds per cell): every cell within 2.5 SE; the per-layer profiles agree (L = 16, n = 512: first five
states 0.185, 0.356, 0.531, 0.718, 0.911 against 0.188, 0.353, 0.523, 0.701, 0.885).

**Base lr 0.05 (measured).** `python -m experiments.normalized_stream_depth --drift --n 64 128 256 --depths 16 32 64
128 256 512 1024 --seeds 128 --base-lr 0.05 --out <file>`, then `--analyse <file>`; TP: `--tp-compare` on records of
`width_limit_movement(depth, base_lr)` (virtual width 128, Adam sample 512). Mean ± sd (SE = sd/√N), r0 below:

| L | measured n = 128 (128 seeds) | TP (N seeds) | λ·slope | λ·slope·r0 |
|---:|---:|---:|---:|---:|
| 16 | .1629±.018 | .1652±.026 (32) | .1679 | .1609 |
| 32 | .1511±.014 | .1499±.023 (32) | .1529 | .1472 |
| 64 | .1403±.013 | .1409±.016 (32) | .1426 | .1382 |
| 128 | .1342±.012 | .1325±.014 (20) | .1357 | .1318 |
| 256 | .1297±.011 | .1297±.015 (20) | .1310 | .1278 |
| 512 | .1251±.010 | .1229±.016 (16) | .1279 | .1245 |
| 1024 | .1253±.011 | .1266±.014 (16) | .1257 | .1226 |
| ∞ | — | — | .1206 | .1175 |

- **Preregistered verdict** (fits m∞ + C/√L and a L^b on all depths but the largest, judged at the held-out one, 2000
  seed bootstraps): finite-depth correction at n = 128 (boot 1.000 / 0.000, m∞ .1178) and n = 256 (0.998 / 0.000,
  m∞ .1168); n = 64 inconclusive (0.692, m∞ .1195). Calibration (`verdict_calibration`, 150 synthetic trials per cell):
  wrong verdicts 0–5% conditional on one of the two laws; correct firing at 128 seeds 45 / 61 / 81% (n = 64 / 128 /
  256, finite null); a 1/L truth is called finite in 23% of trials (`inverse_depth_law`). Laws between the two are not
  excluded.
- **Width.** The 256/16 ratios are .790, .796, .787 for n = 64, 128, 256 (theory 0.780); the movement changes by at
  most .006 from n = 64 to 256; n = 256 means sit 0.1–1.1% below n = 128, the sign of the O(1/n) offset.
- **TP** agrees with the measurements at every depth (|z| ≤ 0.6; calculator seeds shared across depths, so the z are
  not independent) and with the closed form within 1.3 SE; it cannot separate λ·slope from λ·slope·r0. The trace's
  parities and dependency sets are bit masks (`provenance.Parity`, `tp.series.Families`): 3.75 GB at L = 1024.

**lr non-linearity (measured, n = 128, 128 seeds, 64 at L = 1024).** r0 = m(.05)/(100 m(.0005)) on the same models
(`paired_movements`, paired ratio of means); q = m(λ)/(λ·slope); `kink_fit(paired_movements(128, L, range(N), rates),
rates)` fits k by GLS over rates .0005–.05; the evaluator row is r0 = √(m²[2]/m²[1])/100 with m² =
`width_limit_sign_step(L, [0, .0005, .05], 100_000, seed)`:

| L | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| r0 | .9581±.0021 | .9629±.0019 | .9689±.0015 | .9710±.0015 | .9755±.0014 | .9734±.0014 | .9755±.0012 |
| q(.0005) − 1 (%) | +1.2±1.1 | +2.6±0.9 | +1.5±0.8 | +1.9±0.8 | +1.5±0.7 | +0.5±0.7 | +2.2±0.8 |
| k theory | −0.624 | −0.522 | −0.455 | −0.412 | −0.384 | −0.365 | −0.352 |
| k (GLS) | −0.61±0.08 | — | −0.44±0.05 | — | −0.37±0.06 | — | −0.37±0.07 |
| r0 z, k only | −5.2 | −5.9 | −5.7 | −5.7 | −3.9 | −6.1 | −5.9 |
| r0 z, k and j | −0.2 | −1.3 | −0.6 | −1.1 | +0.8 | −1.6 | −0.7 |
| r0 z, evaluator | −0.8 | −1.7 | −1.1 | −1.4 | +0.3 | −2.1 | −1.2 |

- k = 0 is rejected (χ² 203 on 4 dof); a depth-constant k is only weakly disfavoured (p = .045). The GLS z are
  under-dispersed (Σz² ≈ 0.3 on 4 dof), consistent with chance under a null calibration (coverage 92–96%).
- With j, r0 agrees within 1.6 SE at every depth (Σz² 6.9 on 7 dof); j_flip and j_x nearly cancel, so this confirms k
  and the chord, not their split. r0 is width-independent within SE (n = 256 at L = 16, 256).
- **Open:** against the evaluator the n = 128 r0 sit low (6 of 7 z negative, weighted offset −.0017 ± .0006, depths
  sharing seed indices). Untested candidate: an O(1/n) shift of k.

**Finite-width offset (measured).** q − 1 at λ = 0.0005 fits a + b/n (`inverse_width_fit`, n = 128–1024, 128–1000
seeds per cell): a = +0.48 ± 0.32% (L = 16), −0.08 ± 0.36% (L = 64), pooled +0.2 ± 0.24% (below +0.7% at 95%); a
constant fit is worse (p .02, .004). So the closed form is consistent with the width limit, the n = 128 offset with
O(1/n); a constant below 1% is not excluded. To O(1/n), q − 1 = (μ − v)/(2n), μ = n(E m²/m∞² − 1),
v = n Var m/(E m)². `linear_movements(128, L, range(N), cases)` (the lr → 0 movement by hand, tested against
`movement_profile`) replaces finite-n groups by their width limits (`REPLACEMENTS`; drops of E m²/m∞², n units):

| L | b | μ | v/2 | branch RMS | stream RMS | overlaps | all three |
|---|---|---|---|---|---|---|---|
| 16 | 1.74±0.24 | 5.3±0.5 | 0.86 | 5.6±0.3 | 2.6±0.3 | −0.73±0.04 | 6.6±0.4 |
| 64 | 2.02±0.27 | 5.2±0.6 | 0.55 | 4.3±0.2 | 2.0±0.4 | −0.75±0.03 | 5.1±0.4 |

The two RMS normalisations carry about all of μ (the groups need not add). `finite_width_offsets(L, n)` derives the RMS
drops by a layer-local delta method (heuristic Z-dot, batch 1; branch factor (XY)^−½ with X = 2χ²_K/n, Y = χ²_n/n,
its mask covariances; stream factor (1 + 2s(1−s)cos(h, u)/ρ²)^−½): the tangent terms agree within 1.8 SE (L = 4, 16;
tests `test_finite_width_offsets_match_the_tangent_rms_replacements`,
`test_branch_factor_moments_match_the_network_and_split_additively`). **Open:** the gradient term misses
+0.24 ± 0.035 n-units (about 10% of it, 4% of μ), the same at n = 128 and 512, so a genuine O(1/n) term; with
`control_variate_drop` (test `test_control_variate_drop_removes_the_branch_factor_noise`) it sits in X (the active
units), not in W_b's χ²; cause unknown. The projections, the overlaps and the next order are not derived, so b is not
derived.

## Attention blocks

`python -m experiments.normalized_stream_attention [--corner unit] [--nulls] [--summarise <file> --min-depth 16]`:
the transport probe on `deep_transformer(stream="normalized", branch_scale=L^−½)`, Adam (β .9/.99, `validate.BASE_EPS`),
all parameters trained, cross-entropy on one sequence of T = 4 random tokens, d_model 32 / 64 (head_dim 16). Each
residual (attention, MLP) is one block, 2L blocks at init step c = ½ L^−½ read from the model. The stream lives on a
product of T spheres, so each Jacobian is restricted by I − blockdiag_t(u_t u_tᵀ)
(`tests/test_normalized_stream_attention.py` checks the projection, the Jacobian against autograd and `sup` against
brute-force SVD). The derivation reports exactly its expected issues: the score read in the derived corner, none in
the unit corner. `sup` is the exact maximum over intervals; `suffix max` (max_l ‖T_{2L←l}‖) is a lower bound within
1.28× of it. Nulls: the MLP probe's `null_maps` at each residual's init step (`ginibre`) or held at ¼ (`fixed_step`,
the α = 0 positive control); a calibration scale that ignores token structure, not a model of attention.

**Measured (3 seeds, two steps).** Log-log slopes of suffix max in L for L = 16–256:

| n | init / step 1 / step 2 (derived, lr .01) | null ginibre | null fixed_step |
|--:|:--|--:|--:|
| 32 | +.014 ± .043 / +.002 ± .034 / +.013 ± .035 | −.014 ± .022 | +.265 ± .115 |
| 64 | −.020 ± .031 / −.001 ± .026 / +.008 ± .032 | −.011 ± .007 | +.472 ± .080 |

- The derived corner at lr .1 and the unit Q/K corner at lr .01 give slopes in [−.025, +.064] (SE .029–.099). Growth
  beyond about L^.1 is ruled out (|slope| ≲ .05–.09 at 2 SE); smaller power laws are not.
- The positive control fires at n = 64 (5.9 SE) but only weakly at n = 32 (2.3 SE, flat from L = 64 to 256), so n = 32
  cannot show growth over 64 → 256 either way.
- Level: 1.18–1.40× the ginibre null at init (not growing with L at n = 64), 0.97–1.16× after two steps; training
  lowers the supremum. Minimum pre-normalisation RMS rises toward 1 (1 − O(c)); minimum branch RMS has slope −.03 to
  −.12 in L at fixed n (the min-over-blocks decline; not calibrated against an attention extreme-value null), trained /
  init ≥ .71 with no depth trend.
- **Open:** n = 32 rises from L = 64 to 256 (`sup` 2.81 → 3.38, +1.6 pooled SE), unresolved; T > 4, batches, more than
  two steps. At the derived corner attention is near-uniform for large L, so the score path barely enters the
  Jacobian; the unit corner, with Θ(1) patterns, gives the same picture.

## The score read

`deep_transformer(stream="normalized", branch_scale=L^−½)`, Adam: the derived gains (q init/lr 1, k L^−½) leave
`scores` at L^−½ and `probs` degenerate. That is one corner of a forced trade-off, not a gauge artifact.

1. *Split gauge, product not (proof; `tests/test_half_depth_scores.py`).* Scores see the gains only through g_q ⊙ g_k.
   By Adam's scaling identity (W = sV: lr × s, ε / s, weight decay / s) (g_q, g_k) → (c g_q, g_k/c) leaves training
   unchanged; the engine's L^−1/4 split's logits after 3 steps (decay 0.1, d_model 16, L = 9) match the derived split
   to 1.8e-15 (unit gains: 0.51). The product sets the score scale and softmax is not scale-invariant. Without q/k
   norms the L^−½ lands on W_k.
2. *Input-independent bound (proof).* RMSNorm gives |q̂|, |k̂| ≤ √d_h, so |s| ≤ m d_h max_c |g_q,c g_k,c|, and Adam's
   bounded per-coordinate step gives max|g_q g_k| ≤ L^−½(1 + Cη₀t)²: scores reach Θ(1) only after t ~ L^1/4 steps
   (derived, not measured).
3. *Forced trade-off (sketch; engine rows, not independently derived).* With the blocks' own changes coherent, each
   block's own change pre-multiplier is ≤ L^−½, and through the value path and the softmax Jacobian so are own Δprobs
   and Δscores. Nondegenerate scores are then Θ(1) by init (q/k lazy); non-lazy scores are ≲ L^−½, so degenerate.
4. *Choice.* `non_lazy` fails for the branch interior at both corners, so enforcement falls back to the upstream-first
   order (W_q's lr first, then the gain product): a convention, not a derived priority. `desiderata=("nondegenerate",)`
   alone attains the unit-gain corner.

**Measured** (`python -m experiments.half_depth_scores`; d_model 64, T 8, base lr 0.01, seeds 0–2, seed sd ≤ 13%; L =
4 / 16 / 64 / 256; derived corner | unit gains):

| statistic | derived | unit gains |
|:--|:--|:--|
| RMS(probs − uniform), init / null | .080/.086, .040/.044, .021/.023, .011/.011 | .15/.16 at every L |
| own Δscores, 3 steps | .62, .31, .17, .081 | .68, .36, .20, .098 |
| own Δprobs, 3 steps | .13, .068, .037, .018 | .14, .082, .048, .024 |
| own Δprobs − J Δscores, relative | .30, .15, .076, .037 | .42, .21, .12, .061 |
| drift Δprobs (step-0 q/k params rerun − init) | .060, .030, .016, .0078 | .11, .11, .12, .12 |

Own Δscores and Δprobs halve per 4× depth at both corners (the L^−½ reading rests on that, not a fit) and are linear
for L ≥ 64; the drift separates the corners. At L = 256 the score RMS grows 1.49× in 3 steps against 1.06× for the
gain product: q̂·k̂ alignment, inside item 2's bound (~3× slack; not a tightness test).
