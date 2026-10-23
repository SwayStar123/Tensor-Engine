# The spectral view against the engine's open theory items

Internal (2026-10-22, S5 2026-10-23). Scope: the finite executed Sinkhorn response (S1–S5) and normalised-stream transport (N1), the
two open items where the spectral lineage's norm arguments (`docs/papers/spectral.md`, `modular_norm.md`) apply; the
other open items stay in `docs/todo.md` (P0.1, P0.3, P0.4, P0.5, P0.7.4). Labels: **proved** (complete here),
**conditional** (complete given the named hypothesis), **conjectured**, **checked** (`experiments/spectral_view.py`,
`tests/test_spectral_view.py`: CPU float64, seeds 0–2, the sampled iteration counts and depths only; every number
below is pinned by the test).

## 1. Sinkhorn: the log-response is projectively iteration-invariant

Executed map (`torch_ops.sinkhorn` = Lean `Ops.sinkhorn`): A = softmax_row(Z) + ε, then C_ε, then K − 1 rounds R_ε, C_ε,
with C_ε(X)_ij = X_ij/(Σ_k X_kj + ε), R_ε(X)_ij = X_ij/(Σ_k X_ik + ε); output M_K. V := {u1ᵀ + 1vᵀ};
Δ(W) := max_{i,k,j,l} |W_ij + W_kl − W_il − W_kj| (zero iff W ∈ V; Δ(W) ≤ 4‖W‖_∞).

**S1 (proved; every n, K ≥ 1, ε ≥ 0).** For logits Z, Z′ with outputs M, M′ and W_0 := log(softmax Z′ + ε) −
log(softmax Z + ε): log M′ − log M − W_0 ∈ V, hence Δ(log M′ − log M) = Δ(W_0), and Δ(W_0) = Δ(Z′ − Z) when ε = 0.
*Proof.* log R_ε(X′) − log R_ε(X) = (log X′ − log X) − log((r′_i + ε)/(r_i + ε))1ᵀ, a row constant; C_ε adds a column
constant; the softmax subtracts a row constant. Induct over the steps. ∎ The exp(4^{r+1}v) log-ratio bound of
`sinkhorn_executed` / `sinkhorn_column_defect_sensitivity` tracks the gauge part u1ᵀ + 1vᵀ, which carries no
cross-ratio content. Checked: defect ≤ 3e-15 (pinned ceiling) for K ∈ {1, 2, 5, 20, 200}, ε ∈ {0, 1e-6, 1e-2}.
The kernel of the finite map is *not* V: a row-constant logit shift gives zero response (softmax), a column-constant one
does not (its potential response survives finitely many normalisations); only the K → ∞, ε = 0 limit DS(A) is invariant
under both diagonal scalings.

**S2 (ε = 0, sup norm; conditional on kernel floors (F); uniform in K and n).** Let P_k be the row-normalised and Q_k the
column-normalised form of the iterate each step reads, and assume (F): all their entries are ≥ m/n. With
W_K := d log M_K[dZ] and W_0 := d log softmax(Z)[dZ] (‖W_0‖_∞ ≤ 2‖dZ‖_∞): ‖W_K‖_∞ ≤ (2 + 4/m)‖W_0‖_∞ ≤ (4 + 8/m)‖dZ‖_∞.
*Proof.* Linearised steps (`sinkhorn_step_derivative`): W ↦ W − P_k-row-mean(W), W ↦ W − Q_k-column-mean(W). Write
W = W_0 + u1ᵀ + 1vᵀ, a_k := P_k-row-mean(W_0), b_k := Q_k-column-mean(W_0); a row step sets u ← −a_k − P_k v, a column step
v ← −b_k − Q_kᵀu. After the final column step W_K,ij = W_0,ij − b_j + Σ_k Q_kj (u_i − u_k), so ‖W_K‖_∞ ≤ 2‖W_0‖_∞ + osc(u).
Over one round u ← −a + P b′ + P Q′ᵀ u_prev; P Q′ᵀ is row-stochastic with entries ≥ m/n, Dobrushin coefficient ≤ (1 − m)²,
so osc(u) ≤ 4‖W_0‖_∞ + (1 − m)² osc(u_prev), u_1 = −a_1, and osc(u) ≤ 4‖W_0‖_∞/(1 − (1 − m)²) ≤ 4‖W_0‖_∞/m. ∎
On (F): `sinkhorn_executed` bounds the executed *post-column* outputs in [1/(4e^{8H}n), 2e^{8H}/n] for |Z| ≤ H,
4e^{8H}ε ≤ 1, which gives the floor of every Q_k reading a post-column state; the P_k read the post-row states, whose
floor would follow from the post-column floor divided by a row-sum ceiling (≤ 2e^{8H}), but that bridge is not in the
Lean claims, so (F) is assumed here; the exact DS scaling has m = e^{−4H}. Checked (ε = 0): the sup-norm Jacobian of
log M is 3.486–3.489 at K = 1, 3.610–3.708 at K = 2, 3.631–3.729 at K = 5, and stable after K = 5 (K = 20, 200 within
1e-4 relative of K = 5).

**S2′ (weighted L2).** ‖W‖²_X := Σ_ij X_ij W_ij².
(a) *One-step contraction (proved, every ε ≥ 0).* At an iterate X with row sums r, the linearised row step is
W ↦ W − s ⊙ P-row-mean(W), s_i = r_i/(r_i + ε); it multiplies the ‖·‖_X-orthogonal row-constant component by 1 − s_i ∈ [0, 1)
and fixes its complement (Σ_j X_ij(W_ij − P-mean_i) = 0), so ‖·‖_X does not increase. Column steps likewise.
(b) *Weight change (assumed as stated; (H_osc)).* The next weight is X/(r + ε); with t the mean row sum and
osc_k := osc(log r), 1/(r_i + ε) ≤ e^{osc_k} t_{k+1}/t_k (t_{k+1} = mean of r/(r + ε)); the mass ratios telescope to
t_K/t_0 ≤ 1. Assume (H_osc): Σ_k osc_k ≤ D_∞ over all normalised marginals. For ε = 0 this is the Franklin–Lorenz
Hilbert-metric contraction (per round ≤ tanh²(H)); for 0 < ε < 1 the fixed point of a full round is exactly (1 − ε)·DS(A)
(constant marginals: (r_i + ε)(c′_j + ε) = 1 forces both constant; for ε ≥ 1 the mass instead decays to 0), so summability
is plausible for 0 < ε < 1 but not proved here.
(c) *Conditional corollary.* Under (a), (b): Σ_ij M_K,ij W_K,ij² ≤ e^{D_∞} Σ_ij A_ij W_0,ij² ≤ 4e^{D_∞} n(1 + nε)‖dZ‖²_∞;
with the output ceiling 2e^{8H}/n, ‖dM_K‖_F ≤ √(8e^{8H+D_∞}(1 + nε)) ‖dZ‖_∞: a root-mean-square entry of order
‖dZ‖_∞/n with a constant uniform in K and n when nε = O(1). This is a Frobenius statement; it permits O(1) entries of
size ‖dZ‖_∞ and gives no coordinatewise exponent without the sup-norm argument of S2. Checked: ‖dM/dZ‖_{2→2}·n is
1.652–1.826 at K = 1 (ε ∈ {0, 1e-6}), 1.516–1.670 at ε = 1e-2, and stable after K = 5 (within 1e-4 relative).

**S3 (conjectured).** ε > 0 sup-norm bound uniform in K (the levels of u, v are not gauge for ε > 0; for 0 < ε < 1 the mass t_k → 1 − ε is
attracting with multiplier ≈ ε and the level drift is driven by ā_k − b̄_k = O(osc_k)). Checked only: at ε = 1e-2 the
sup-norm Jacobian is 2.961–2.975 at K = 1, 3.153–3.254 at K = 5 and stable after K = 5.

**S4 (proved; from S1 and an output floor).** If every entry of M_K is ≥ f/n (f = 1/(4e^{8H}) from `sinkhorn_executed`
under its hypotheses), then ‖dM_K‖_∞ ≥ (f/n)‖W_K‖_∞ ≥ (f/(4n)) Δ(W_0), and Δ(W_0) = Δ(dZ) at ε = 0. This is a pointwise
lower bound, uniform in K. It yields the exponent v − size of `sinkhorn_step_derivative` only along a scaling family
with Δ(dZ) = Θ(‖dZ‖_∞) (a family dZ_n = u_n1ᵀ + n^{−100}E has Δ > 0 at every n but no such exponent), and says nothing
about directions in V (see the kernel remark under S1). Checked at K = 200 for the fixed checkerboard direction
E = e_{00} + e_{11} − e_{01} − e_{10} (Δ(E) = 4): n·max|dM| / ((e^{−4H}/4)Δ(E)) = 83.48, 71.54, 68.86 for seeds 0, 1, 2;
Δ(d log M)/Δ(E) = 1 to 1e-12. The adjoint on the mHC reads' cotangents (copied streams) is S5.

**Engine.** Exponents unchanged (v − size forward and backward). The composed constants C(κ, T) of
`SINKHORN_STEP_DERIVATIVE` and the 4^{r+1} of `SINKHORN_EXECUTED` could be replaced for ε = 0 after formalizing S2 with
its floor bridge (F); the ε > 0 path keeps its current bounds until S3 or (H_osc) is proved.

**Lean targets** (statements only; `Ops.sinkhorn` positivity from `sinkhorn_executed`):
```
-- S1 as a finite identity
theorem sinkhorn_cross_ratio_invariant {n : ℕ} (K : ℕ) (ε : ℝ) (hε : 0 ≤ ε) (Z Z' : Fin n → Fin n → ℝ) (i k j l : Fin n) :
  let M := Ops.sinkhorn K ε Z; let M' := Ops.sinkhorn K ε Z'
  let A := Ops.sinkhornSoftmax ε Z; let A' := Ops.sinkhornSoftmax ε Z'
  M' i j * M' k l * M i l * M k j * (A i j * A k l * A' i l * A' k j)
    = M i j * M k l * M' i l * M' k j * (A' i j * A' k l * A i l * A k j)
-- S2, one round of the potential recursion (pairwise form of the oscillation)
theorem sinkhorn_round_osc {n : ℕ} (hn : 1 ≤ n) (m W0 D : ℝ) (hm0 : 0 ≤ m) (hm1 : m ≤ 1) (hW : 0 ≤ W0) (hD : 0 ≤ D)
  (P Qt : Fin n → Fin n → ℝ) (a b u : Fin n → ℝ)
  (hP : ∀ i j, m / n ≤ P i j) (hQ : ∀ i j, m / n ≤ Qt i j) (hPs : ∀ i, ∑ j, P i j = 1) (hQs : ∀ i, ∑ j, Qt i j = 1)
  (ha : ∀ i, |a i| ≤ W0) (hb : ∀ j, |b j| ≤ W0) (hu : ∀ i k, |u i - u k| ≤ D) :
  ∀ i k, |(-a i + ∑ j, P i j * b j + ∑ j, P i j * ∑ l, Qt j l * u l)
          - (-a k + ∑ j, P k j * b j + ∑ j, P k j * ∑ l, Qt j l * u l)| ≤ 4 * W0 + (1 - m) ^ 2 * D
-- its instantiation on consecutive executed states (the bridge (F); `X` a post-column state, `Y := Ops.sinkhornRows ε X`)
theorem sinkhorn_round_osc_executed {n : ℕ} (hn : 1 ≤ n) (H : ℝ) (Z : Fin n → Fin n → ℝ) (hZ : ∀ i j, |Z i j| ≤ H) (r : ℕ) :
  let X := Ops.sinkhorn (r + 1) 0 Z; let Y := Ops.sinkhornRows 0 X
  let P := fun i j => X i j / ∑ l, X i l; let Qt := fun j i => Y i j / ∑ l, Y l j
  ∀ i j, 1 / (8 * Real.exp (16 * H) * n) ≤ P i j ∧ 1 / (8 * Real.exp (16 * H) * n) ≤ Qt i j
-- S2′ (a)
theorem sinkhorn_step_weighted_contraction {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (X W : Fin n → Fin n → ℝ) (hX : ∀ i j, 0 < X i j) :
  let r := fun i => ∑ j, X i j; let s := fun i => r i / (r i + ε); let μ := fun i => (∑ j, X i j * W i j) / r i
  ∑ i, ∑ j, X i j * (W i j - s i * μ i) ^ 2 ≤ ∑ i, ∑ j, X i j * W i j ^ 2
```
plus the HasDerivAt link of the executed ε row / column step to W ↦ W − s ⊙ P-mean (the ε-generalisation of
`sinkhorn_step_derivative`'s first conjunct) and, separately, (H_osc) for the executed map.

### 1.5 S5: the adjoint on copied streams (column-constant cotangents)

With n identical input copies x the mixing reads out_k = c_k(M) x, c_k := Σ_j M_jk, so the loss sees M only through the
column sums, with cotangent G_jk = h_k (column-constant; h_k := ⟨u_k, x⟩ from the downstream cotangent u_k) and
∇_Z L = Σ_k h_k ∇_Z c_k(Z).

**S5a (proved; ε = 0, every K, Z).** The last step is a column normalisation, so c ≡ 1 and ∇_Z L = 0 identically (the
engine: `Sinkhorn.fixed_sums`, `FIXED_SUM_ANNIHILATION`, `onset.first_block_null`; no symmetry used).

**S5b (proved on paper, modulo the R-block estimate of step 5 which is only sketched; ε > 0, finite differences).** For n ≥ 1, ε > 0, 4e^{8H}ε ≤ 1, |Z|, |Z′| ≤ H, |Z′ − Z| ≤ v:
|c_k(Z′) − c_k(Z)| ≤ ε C ρ^K v, with c_k := Σ_i `Ops.sinkhorn (K+1) ε Z` _{ik}, ρ < 1 and C depending on (n, H) only
(not on ε, K). Notation: X_t the post-column states (X_0 = cols(softmax + ε), X_{t+1} = cols(Y_t), Y_t := rows(X_t));
X_K = `Ops.sinkhorn (K+1)`; r_t, s_t the row sums of X_t and column sums of Y_t; m := 1/(4e^{8H}), ω_s := 1/(8e^{16H}n).
Proved facts used (`sinkhorn_entries_uniform`, `sinkhorn_prefinal_floor`, PostColumnInvariant): r_t, s_t ≥ m ≥ ε and
X_ij/r_i ≥ ω_s. θ(u) := log(max u/min u) over all comps of a positive vector; log-spreads add under products.

1. *Exact pair recursion.* X_t = x_t A y_t (x_0 = 1, y_0 = 1/(col A + ε), x_{t+1} = x_t/(r_t + ε), y_{t+1} = y_t/(s_t + ε));
   primed likewise with A′; α := A′/A ∈ e^{±2v} (`ratio_softmax`). From 1/x_{t+1} = A y_t + ε/x_t and
   1/y_{t+1} = Aᵀx_{t+1} + ε/y_t, the vector N_t := (x_t/x′_t ; y′_t/y_t) obeys N_{t+1} = F_t(N_t) with
   P⁺_i = Σ_j Y_ij α_ij R_j + (1 − g_i) P_i, R⁺_j = 1/(Σ_i X⁺_ij α_ij / P⁺_i + (1 − c_j)/R_j)
   (Y = Y_t, X⁺ = X_{t+1}, g, c its row, column sums). Each new comp is a mediant of the old comp (weight ν, the ε leak)
   and a kernel average; F_t is monotone and 1-homogeneous. Increments: N_{t+1}/N_t = (e^φ ; e^{−ψ}) with
   e^{φ_i} = (r′_i + ε)/(r_i + ε), e^{ψ_j} = (s′_j + ε)/(s_j + ε), and c_j(X_K) = s_j/(s_j + ε) at s = s_{K−1}, so
   c′ − c = (ε/σ)(1 − e^{−ψ}) with σ = s_{K−1} + ε ≥ m. (K = 0: `ratio_softmax` directly.) Checked to 1e-16.
2. *Lemma J (one round contracts).* If θ(N_b) ≤ Θ then θ(F N_a/F N_b) ≤ θ₀ − log(1 + γ(1 − e^{−θ₀})), θ₀ := θ(N_a/N_b),
   γ := (1 − w̄)(1 − w̄′)ω₀, w̄ = e^Θ/(e^{−2v} + e^Θ), w̄′ = 1/(e^{−Θ−4v} + 1), ω₀ = e^{−4v−Θ}ω_s. Proof: scale so the
   ratios N_a/N_b have min 1, max b = e^{θ₀}; s_*, S := min, max of the R-block ratios. Step 1: the P⁺ ratio is
   ν_i p_i + (1 − ν_i) κ_i, κ_i = Σ_j ω^i_j (R-ratio_j), ω^i_j ∝ Y_ij α_ij R_{b,j} ≥ ω₀, ν_i ≤ w̄ (d_i = 1 − g_i ≤ g_i as
   ε ≤ m). So κ_i ∈ [s_* + ω₀(S − s_*), S − ω₀(S − s_*)] and every P⁺ ratio lies in [ã, b̃], b̃ = b − (1 − w̄)ω₀(b − s_*),
   ã = 1 + (1 − w̄)ω₀(S − 1). Step 2 (inverse variables): 1/(R⁺ ratio) = ν′_j/s_j + (1 − ν′_j)κ′_j, κ′_j a mean of 1/ρ_i
   ∈ [1/b̃, 1/ã], ν′ ≤ w̄′, whence every R⁺ ratio lies in [1 + γ(S − 1)/b, b − γ(b − s_*)]. The new ratio is ≤
   b/(1 + γ(b − 1)/b) (use (1 − x)/(1 + y) ≤ 1/(1 + x + y) and (b − s_*) + (S − 1) ≥ b − 1). g(θ) := log(1 + γ(1 − e^{−θ}))
   is concave, so g(θ) ≥ θ g(Θ′)/Θ′ for θ ≤ Θ′.
3. *Single trajectory (v = 0).* The pair (X_t, X_{t+1}) has α ≡ 1 and F_t(1) = 1 for every kernel, so J with reference 1
   gives θ^s_{t+1} ≤ θ^s_t − g_s(θ^s_t) for N^s_t := (r_t + ε ; 1/(s_t + ε)), γ_s = ω_s/4, hence θ^s_t ≤ Θ_s μ^t, Θ_s = 2 log
   max(n + 1, 4e^{8H}), μ < 1. Total mass of Y gives Σ_j(σ_j − 1) = −ε Σ_i(1/ς_i − 1) (σ_j = s_j + ε, ς_i = r_i + ε); if
   all N^s comps exceeded 1 (or all fell below 1) the two sides would have opposite signs, so 1 lies inside their range:
   |log ς_i|, |log σ_j| ≤ θ^s_t, and X_{t+1}/X_t, Y_{t+1}/Y_t ∈ e^{±2θ^s_t}.
4. *A priori bound.* Let g_1(θ) := log(1 + γ_1(1 − e^{−θ})), γ_1 := γ at Θ = 1, v = 1/8 (γ decreases in v), g_1 := g_1(1).
   θ(N_0, 1) ≤ 2v and θ(F_t 1) ≤ 8v, so J (reference 1) gives θ(N_{t+1}, 1) ≤ θ(N_t, 1) − g_1(θ(N_t, 1)) + 8v, hence
   θ(N_t, 1) ≤ Θ_v := 9v/g_1 ≤ 1 for v ≤ v₀.
5. *Increments.* ϑ_t := θ(N_{t+1}/N_t) ≤ 16v at t = 0, and N_{t+2}/N_{t+1} = [F_{t+1}N_{t+1}/F_{t+1}N_t]·[F_{t+1}N_t/F_tN_t]:
   ϑ_{t+1} ≤ ϑ_t − g_1(ϑ_t) + ζ_t. The kernel change gives ζ_t ≤ 8(e^{2θ^s_t} − 1)(e^{4v+Θ_v} − 1): the P-block ratio is
   1 + Σ_j Δ_ij(α_ij R_j − P_i)/den_i with Δ = Y_{t+1} − Y_t, Σ_j Δ_ij = −(d_i^{t+1} − d_i^t) (the ε leak is exactly
   compensated), Σ_j|Δ_ij| ≤ g_i(e^{2θ^s_t} − 1) by step 3 and |αR − P| ≤ c(e^{2v+Θ_v} − 1) by step 4; the R block
   and the propagated P⁺ change are the same computation. The product with v is the cancellation that is exact at
   v = 0 (all kernels share the fixed point 1).
6. *Level.* Total mass of Y, primed minus unprimed, is exactly Σ_j σ_j(e^{ψ_j} − 1) = ε Σ_i ς_i^{−1}(1 − e^{−φ_i}). If
   all φ_i > 0 and all ψ_j < 0 (or the reverse) the signs disagree, so the interval of length ϑ_t containing every φ_i and
   −ψ_j contains 0: |ψ_j| ≤ ϑ_t. Hence |c′_k − c_k| ≤ (ε/m)(e^{ϑ_{K−1}} − 1).
7. *Rate.* With ϑ_t ≤ 1: ϑ_t ≤ (1 − g_1)ϑ_{t−1} + ζ_{t−1}, so ϑ_t ≤ C₁ v (t + 1) max(1 − g_1, μ)^t, and any
   ρ ∈ (max(1 − g_1, μ), 1) works after absorbing (t + 1). Requirements on v ≤ v₀ (v₀ = min(g_1/9, 1/(16 + 16(4 + 9/g_1)Σ_s(e^{2Θ_sμ^s} − 1)))) make
   all ϑ_t ≤ 1. For larger v subdivide the segment Z + (k/N)(Z′ − Z) (inside the box): the bound is additive in v.

*Numerics* (`experiments/spectral_view.py`, fp64 CPU, `column_sum_checks`; the same checks on 300 random instances with
n ≤ 7, H ≤ 2, ε ≤ m, v ≤ 0.3 were run once with a scratch variant): the recursion residual is 7e-16, J holds with positive
slack, the level lemma and the ζ bound with constant 8 hold in every instance. End to end the proved bound is valid but
very loose: at K = 1 it is 1e4–1e6 times the measured sup-Jacobian norm /ε, at K = 2..8 it is 1e15–1e42 times (n = 2..8,
H = 0.2..1.0, ε = m/2, v → 0 constants), and its rate is ρ ≈ 1 − g_1 ≈ 1 − 4e-5 (H = 0.2, n = 2) against measured
per-iteration ratios 0.03–0.1. The slack is the worst-case Doeblin constant ω_s in γ and the 1/g_1 in Θ_v; the shape
ε · v · ρ^K is the measured one.

**Permutation symmetry does not give exact zero for ε > 0.** The loss is symmetric under row permutations only (identical
sources; the h_k differ per output), so at symmetric Z the gradient is only constrained to be column-constant, which the
row softmax does not annihilate and ε > 0 has no column gauge for (S1). Zero comes from c ≡ 1 (S5a). The replicas'
first-block logits (α_res · random per-copy linear `fn` + base_res) are not symmetric at init anyway
(`tests/test_frontier_replicas.py`).

**Engine.** ε = 0: exactly zero, structural. ε > 0: the copy rule states the formula ε C ρ^(K−1) (C, ρ from S5b; far from sharp) and keeps
the gradient scale as the upper bound for a fixed K; under the declared iteration growth
`Assumptions.sinkhorn_defect_decay` it takes the ε scale minus γ (γ only matters as a boolean on the reachable fixed-size
path, where the centered part dominates).

**Lean** (`formal/TensorEngine/Proofs/StreamMix/ColumnSensitivity.lean`; unbuilt, not a claim). The target with the supremum
replaced by an explicit bound `v` (equivalent), proved from the single named hypothesis `PrefinalColumnDecay` (steps 1–7
for K ≥ 1, local in v: |Δ s_{K−1}| ≤ C ρ^{K−1} v for v ≤ v₀) by the scalar map s ↦ s/(s + ε) (ε/m² Lipschitz,
`sinkhorn_prefinal_floor`), the K = 0 case (`ratio_softmax`) and subdivision of the segment. Steps 1–7 are not formalised.
```
theorem sinkhorn_column_sum_sensitivity {n : ℕ} (hn : 1 ≤ n) (H ε : ℝ) (hε : 0 < ε) (hεH : 4 * Real.exp (8 * H) * ε ≤ 1)
    (hdecay : PrefinalColumnDecay n H ε) :
  ∃ C ρ : ℝ, 0 ≤ C ∧ ρ < 1 ∧ ∀ (K : ℕ) (Z Z' : Fin n → Fin n → ℝ), (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
    ∀ v, 0 ≤ v → (∀ i j, |Z' i j - Z i j| ≤ v) → ∀ k,
      |∑ i, Ops.sinkhorn (K + 1) ε Z' i k - ∑ i, Ops.sinkhorn (K + 1) ε Z i k| ≤ ε * C * ρ ^ K * v
```

## 2. Normalised stream: a pathwise operator-norm reduction of the transport hypothesis

Setting: the shipped maps `torch_ops.normalized_residual` (= Lean `Ops.normResidual`) and `torch_ops.norm` (kind
"rms", no gain; = `Ops.rmsnorm`), both with ε = 1e-12 inside the root: h_{l+1} = N_ε(y_l), y_l = h_l + c a_l ⊙ (u_l − h_l),
u_l = N_ε(F_l(h_l)), N_ε(x) = x/√(ms(x) + ε), with a per-channel step a_l ∈ ℝ^n, a_l ≥ 0, a_max := max_l max_i a_{l,i}, and
the residual factor c; RMS→RMS operator norms; ms(h_l) = 1 up to ε. Hypotheses, both clauses of
`NORMALIZED_STREAM_TRANSPORT`: (B) ms(F_l(h_l)) > 0, so Λ_l := ‖DN_ε(F_l(h_l)) DF_l(h_l)‖ is the normalised branch's
Jacobian norm; (P) ms(y_l) ≥ ρ² > 0 (the pre-normalisation sum is bounded away from zero; without it, e.g. c a_l = ½ and
u_l = −h_l give y_l = 0 and the ε = 0 map has no derivative there). cos_l := ⟨h_l, u_l⟩/n.
Facts: DN_ε(y) = (I − yyᵀ/(n(ms(y) + ε)))/√(ms(y) + ε), whose first factor has eigenvalues 1 and ε/(ms(y) + ε) ∈ [0, 1], so
‖DN_ε(y)‖ ≤ 1/√(ms(y) + ε) ≤ 1/rms(y).

**N1 (proved, deterministic, under (B), (P); s_l := c a_l ∈ ℝ^n).** (i) For an equal step s_l,i ≡ s: ms(y_l) =
(1 − s)² ms(h_l) + s² ms(u_l) + 2 s (1 − s) cos_l exactly (= 1 − 2s(1 − s)(1 − cos_l) when ms(h_l) = ms(u_l) = 1).
(ii) ‖D_h h_{l+1}‖ ≤ g_l := (max_i |1 − s_{l,i}| + max_i s_{l,i} · Λ_l) / √(ms(y_l) + ε) ≤ (max_i |1 − s_{l,i}| + c a_max Λ_l)/ρ,
since D y_l = diag(1 − s_l) + diag(s_l) DN_ε(F_l) DF_l (triangle inequality; Λ_l ≥ 0 by definition).
(iii) For equal steps s_{l,i} ≡ s_l = c a_l ≤ ½ with a_l ≤ a_max and ms(h_l) = ms(u_l) = 1 (ε = 0 in the stream's root):
‖T_{m←j}‖ ≤ Π_{l=j}^{m−1} g_l ≤ exp(c Σ_{l=j}^{m−1} a_l (Λ_l − cos_l) + 6 L c² a_max²/ρ²). Per-channel steps have only
(ii) with (P): log g_l ≤ log(1 − s_{l,min} + s̄_l Λ_l) − log ρ, no cancellation structure.
*Proof.* (i) expand. (ii) chain rule, the triangle inequality and the facts above. (iii) By (i), for s ≤ ½,
log g_l ≤ s(Λ − 1) − ½ log ms(y) ≤ s(Λ − 1) + s(1 − s)(1 − cos)/ms(y) = s(Λ − cos) + s(1 − cos)[(1 − s)/ms(y) − 1], and
(1 − s) − ms(y) = s(2(1 − s)(1 − cos) − 1) with |2(1 − s)(1 − cos) − 1| ≤ 3, so the remainder is at most 2s · 3s/ρ² = 6s²/ρ². ∎
**Consequence.** Transport is O(1) uniformly in depth if Σ_l (Λ_l − cos_l)⁺ = O(L^α) along the path (equal steps a_l = a);
a sufficient per-block condition is Λ_l ≤ cos_l. At α = 1 (c = 1/L) the exponent is at most a (max_l Λ_l + 1) + 6a²/(Lρ²)
(from Σ_l (Λ_l − cos_l)⁺ ≤ L (max_l Λ_l + 1), cos_l ≥ −1), so the bound closes under the explicit hypothesis (Λ):
max_l Λ_l ≤ Λ_max with Λ_max independent of L, a uniform Lipschitz bound on the normalised branches that neither (B),
(P) nor the inequality provides (Λ_l is a branch-Jacobian norm and may grow with L); (Λ) is the α = 1 content of the
transport hypothesis. At α = ½ even (Λ) gives only exp(O(a Λ_max √L)); O(1) transport needs Σ_l (Λ_l − cos_l) = O(√L),
cancellation across blocks, which is the open content of the hypothesis: the spectral route turns the stated hypothesis
into a measurable per-block sum but cannot certify it. Checked on the shipped maps (relu MLP branch, entries 1/√n,
n = 64, equal step a = 1 as a per-channel tensor, seeds 0–2, L ∈ {16, 64}; the per-channel bound (ii) also checked with
steps a_i ∈ [0.5, 1.5]; (i) checked with ms(h) = ms(u) = 1 − O(ε) under the shipped ε at roundoff tolerance, and the
ε = 0 form shown to miss by the O(ε) correction): numbers pinned in `tests/test_spectral_view.py` (§PINNED); summary:
Λ_l ≈ 2.5–2.9 against cos_l ∈ [−0.16, 0.07] at init,
so the per-block condition fails; ‖D step‖ ≤ g_l holds in every case; at L = 16 and 64 the actual ‖T_{L←0}‖ is 2.3–4.5
while the product of per-block norms is 8e2–1.2e3 and 1e6–1.5e6 (finite-depth observation only).
Lean targets (`ms` the engine's mean square; `Ops.rmsnorm`, `Ops.normResidual` the shipped maps): the RMS geometry made
concrete, the algebraic lemma, and its instantiation on the shipped map with the branch's derivative.
```
def opRMS {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) : ℝ := sSup {t | ∃ x : Fin n → ℝ, ms n x = 1 ∧ t = Real.sqrt (ms n (J.mulVec x))}
def dRmsnorm {n : ℕ} (ε : ℝ) (y : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=    -- the derivative of `Ops.rmsnorm ε` at y
  fun i j => ((if i = j then 1 else 0) - y i * y j / (n * (ms n y + ε))) / Real.sqrt (ms n y + ε)
theorem normalized_residual_block_bound {n : ℕ} (hn : 0 < n) (ε ρ Λ : ℝ) (hε : 0 ≤ ε) (hρ : 0 < ρ) (hΛ : 0 ≤ Λ)
  (s : Fin n → ℝ) (hs0 : ∀ i, 0 ≤ s i) (hs1 : ∀ i, s i ≤ 1) (h u : Fin n → ℝ) (hy : ρ ^ 2 ≤ ms n (Ops.normResidualMix 1 s h u)) :
  ∀ (J : Matrix (Fin n) (Fin n) ℝ), opRMS J ≤ Λ →
    opRMS (dRmsnorm ε (Ops.normResidualMix 1 s h u) * (Matrix.diagonal (fun i => 1 - s i) + Matrix.diagonal s * J))
      ≤ ((⨆ i, (1 - s i)) + (⨆ i, s i) * Λ) / ρ
theorem normalized_residual_block_bound_executed {n : ℕ} (hn : 0 < n) (ε ρ c : ℝ) (hε : 0 < ε) (hρ : 0 < ρ) (hc : 0 ≤ c)
  (a : Fin n → ℝ) (ha0 : ∀ i, 0 ≤ a i) (ha1 : ∀ i, c * a i ≤ 1) (h : Fin n → ℝ)
  (F : (Fin n → ℝ) → Fin n → ℝ) (JF : Matrix (Fin n) (Fin n) ℝ) (hF : HasFDerivAt F (Matrix.toLin' JF) h)
  (hy : ρ ^ 2 ≤ ms n (Ops.normResidualMix c a h (Ops.rmsnorm ε (F h)))) :
  let J := dRmsnorm ε (F h) * JF                                        -- the normalised branch's derivative
  let D := dRmsnorm ε (Ops.normResidualMix c a h (Ops.rmsnorm ε (F h)))
             * (Matrix.diagonal (fun i => 1 - c * a i) + Matrix.diagonal (fun i => c * a i) * J)
  HasFDerivAt (fun x => Ops.normResidual ε c a x (Ops.rmsnorm ε (F x))) (Matrix.toLin' D) h ∧
  opRMS D ≤ ((⨆ i, (1 - c * a i)) + (⨆ i, c * a i) * opRMS J) / ρ
```
(`Ops.normResidual ε c a x b = Ops.rmsnorm ε (Ops.normResidualMix c a x b)`; the mix is linear in x and b, so the
derivative statement is the chain rule once `Ops.rmsnorm`'s derivative is `dRmsnorm`.)
