# The spectral view against the engine's open theory items

Internal (2026-10-22). Scope: the finite executed Sinkhorn response (S1–S4) and normalised-stream transport (N1), the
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
cross-ratio content. Checked: defect ≤ 2e-15 for K ∈ {1, 2, 5, 20, 200}, ε ∈ {0, 1e-6, 1e-2}.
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
Hilbert-metric contraction (per round ≤ tanh²(H)); for ε > 0 the fixed point of a full round is exactly (1 − ε)·DS(A)
(constant marginals: (r_i + ε)(c′_j + ε) = 1 forces both constant), so summability is plausible but not proved here.
(c) *Conditional corollary.* Under (a), (b): Σ_ij M_K,ij W_K,ij² ≤ e^{D_∞} Σ_ij A_ij W_0,ij² ≤ 4e^{D_∞} n(1 + nε)‖dZ‖²_∞;
with the output ceiling 2e^{8H}/n, ‖dM_K‖_F ≤ √(8e^{8H+D_∞}(1 + nε)) ‖dZ‖_∞: a root-mean-square entry of order
‖dZ‖_∞/n with a constant uniform in K and n when nε = O(1). This is a Frobenius statement; it permits O(1) entries of
size ‖dZ‖_∞ and gives no coordinatewise exponent without the sup-norm argument of S2. Checked: ‖dM/dZ‖_{2→2}·n is
1.652–1.826 at K = 1 (ε ∈ {0, 1e-6}), 1.516–1.670 at ε = 1e-2, and stable after K = 5 (within 1e-4 relative).

**S3 (conjectured).** ε > 0 sup-norm bound uniform in K (the levels of u, v are not gauge for ε > 0; the mass t_k → 1 − ε is
attracting with multiplier ≈ ε and the level drift is driven by ā_k − b̄_k = O(osc_k)). Checked only: at ε = 1e-2 the
sup-norm Jacobian is 2.961–2.975 at K = 1, 3.153–3.254 at K = 5 and stable after K = 5.

**S4 (proved; from S1 and an output floor).** If every entry of M_K is ≥ f/n (f = 1/(4e^{8H}) from `sinkhorn_executed`
under its hypotheses), then ‖dM_K‖_∞ ≥ (f/n)‖W_K‖_∞ ≥ (f/(4n)) Δ(W_0), and Δ(W_0) = Δ(dZ) at ε = 0. This is a pointwise
lower bound, uniform in K. It yields the exponent v − size of `sinkhorn_step_derivative` only along a scaling family
with Δ(dZ) = Θ(‖dZ‖_∞) (a family dZ_n = u_n1ᵀ + n^{−100}E has Δ > 0 at every n but no such exponent), and says nothing
about directions in V (see the kernel remark under S1). Checked at K = 200 for the fixed checkerboard direction
E = e_{00} + e_{11} − e_{01} − e_{10} (Δ(E) = 4): n·max|dM| / ((e^{−4H}/4)Δ(E)) = 83.48, 71.54, 68.86 for seeds 0, 1, 2;
Δ(d log M)/Δ(E) = 1 to 1e-12.
Adjoint, ε = 0: after the final column step W_K ⊥_{M_K} {1vᵀ}, so a column-constant cotangent G = 1νᵀ gives ∇_Z = 0 exactly
at every K (`mhc_executed_sinkhorn.md`: exact column sums annihilate constant-input sensitivity); row-constant
cotangents are annihilated only up to the row defect. In the limit K → ∞ the alternating projections converge to the
S-orthogonal projection Π_S onto V^{⊥_S}, so ∇_Z ℒ = R_{P_0}^*(S ⊙ Π_S G): zero for G ∈ V, first order in dist_S(G, V)
otherwise. For the mHC reads with G = 1νᵀ + E this is O(‖E‖) (the copies' deviation) in the limit; the ε‖μ‖ term of the
external note is a finite-ε leak. Whether a limit read is nondegenerate is therefore decided by its downstream
cotangent's S-projection out of V (a graph computation); a finite-iteration read additionally carries the row-defect
terms.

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

## 2. Normalised stream: a pathwise operator-norm reduction of the transport hypothesis

Setting (`residual.py` normalized, `torch_ops.normalized_residual`): h_{l+1} = N(y_l), y_l = h_l + c a_l (u_l − h_l),
u_l = N(F_l(h_l)), N(x) = x/rms(x), rms(h_l) = rms(u_l) = 1, scalar step a_l > 0 (per-channel steps: replace a_l by its
maximum in the bounds); RMS→RMS operator norms. Hypotheses, both clauses of `NORMALIZED_STREAM_TRANSPORT`:
(B) rms(F_l(h_l)) > 0, so u_l and Λ_l := ‖(I − û_lû_lᵀ/n) DF_l(h_l)‖ / rms(F_l(h_l)) are defined; (P) rms(y_l) ≥ ρ > 0 (the
pre-normalisation sum is bounded away from zero; without it, e.g. c a_l = ½ and u_l = −h_l give y_l = 0 and N has no
derivative). cos_l := ⟨h_l, u_l⟩/n.

**N1 (proved, deterministic, under (B), (P); s_l := c a_l).** (i) rms(y_l)² = 1 − 2 s_l (1 − s_l)(1 − cos_l) exactly.
(ii) ‖D_h h_{l+1}‖ ≤ g_l := (|1 − s_l| + s_l Λ_l) / rms(y_l) ≤ (|1 − s_l| + s_l Λ_l)/ρ, since DN(y) = (I − ŷŷᵀ/n)/rms(y) has
norm 1/rms(y) and D y = (1 − s_l) I + s_l DN(F_l) DF_l (triangle inequality; Λ_l ≥ 0 by definition). (iii) If moreover
s_l ≤ ½ and a_l ≤ a_max for all l, then ‖T_{m←j}‖ ≤ Π_{l=j}^{m−1} g_l ≤ exp(c Σ_{l=j}^{m−1} a_l (Λ_l − cos_l) + 6 L c² a_max²/ρ²).
*Proof.* (i) expand with rms(h) = rms(u) = 1. (ii) chain rule and the triangle inequality. (iii) For s ≤ ½,
log g_l ≤ s(Λ − 1) − ½ log rms(y)² ≤ s(Λ − 1) + s(1 − s)(1 − cos)/rms(y)² = s(Λ − cos) + s(1 − cos)[(1 − s)/rms(y)² − 1],
and (1 − s) − rms(y)² = s(2(1 − s)(1 − cos) − 1) with |2(1 − s)(1 − cos) − 1| ≤ 3, so the remainder is at most
2s · 3s/ρ² = 6s²/ρ² per block. ∎
**Consequence.** Transport is O(1) uniformly in depth if Σ_l a_l(Λ_l − cos_l)⁺ = O(L^α) along the path; a sufficient
per-block condition is Λ_l ≤ cos_l. At α = 1 the bound closes with Σ ≤ L·a_max max_l Λ_l; at α = ½ it needs
Σ_l a_l(Λ_l − cos_l) = O(√L), cancellation across blocks, which is the open content of the hypothesis: the spectral route
turns the stated hypothesis into a measurable per-block sum but cannot certify it. Checked (relu MLP branch, entries
1/√n, n = 64, a = 1, seeds 0–2, L ∈ {16, 64}): (i) to 1e-10; ‖D step‖ = 1.549–1.597 ≤ g_l = 1.823–1.843 at L = 16 and
1.241–1.269 ≤ 1.372–1.388 at L = 64; Λ = 2.487, 2.886, 2.774 against cos = −0.158, +0.070, −0.030, so the per-block
condition fails at init; the actual ‖T_{L←0}‖ is 2.855, 4.521, 2.286 (L = 16) and 3.002, 3.161, 3.394 (L = 64) while the
product of per-block norms is 844, 1175, 822 and 9.68e5, 1.49e6, 1.04e6 (finite-depth observation only).
Lean targets (elementary; `ms` the engine's mean square): the RMS geometry made concrete, the algebraic lemma, and its
instantiation with the branch's executed derivative.
```
def rms (n : ℕ) (x : Fin n → ℝ) : ℝ := Real.sqrt (ms n x)
def opRMS {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) : ℝ := sSup {t | ∃ x : Fin n → ℝ, ms n x = 1 ∧ t = rms n (J.mulVec x)}
def dNorm {n : ℕ} (y : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=       -- the derivative of x ↦ x / rms x at y
  fun i j => ((if i = j then 1 else 0) - y i * y j / (n * ms n y)) / rms n y
theorem normalized_residual_block_bound {n : ℕ} (hn : 0 < n) (h u : Fin n → ℝ) (s ρ Λ : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
  (hΛ : 0 ≤ Λ) (hρ : 0 < ρ) (hh : ms n h = 1) (hu : ms n u = 1) (hy : ρ ^ 2 ≤ ms n (fun i => h i + s * (u i - h i))) :
  ms n (fun i => h i + s * (u i - h i)) = 1 - 2 * s * (1 - s) * (1 - (∑ i, h i * u i) / n) ∧
  ∀ (J : Matrix (Fin n) (Fin n) ℝ), opRMS J ≤ Λ →
    opRMS (dNorm (fun i => h i + s * (u i - h i)) * ((1 - s) • (1 : Matrix (Fin n) (Fin n) ℝ) + s • J)) ≤ (1 - s + s * Λ) / ρ
theorem normalized_residual_block_bound_executed {n : ℕ} (hn : 0 < n) (h : Fin n → ℝ) (s ρ : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
  (hρ : 0 < ρ) (F : (Fin n → ℝ) → Fin n → ℝ) (JF : Matrix (Fin n) (Fin n) ℝ) (hF : HasFDerivAt F (Matrix.toLin' JF) h)
  (hh : ms n h = 1) (hFh : 0 < ms n (F h))
  (hy : ρ ^ 2 ≤ ms n (fun i => h i + s * (F h i / rms n (F h) - h i))) :
  let y := fun i => h i + s * (F h i / rms n (F h) - h i)
  let J := dNorm (F h) * JF                                             -- the normalised branch's derivative
  HasFDerivAt (fun x => fun i => (x i + s * (F x i / rms n (F x) - x i)) / rms n (fun i => x i + s * (F x i / rms n (F x) - x i)))
    (Matrix.toLin' (dNorm y * ((1 - s) • (1 : Matrix (Fin n) (Fin n) ℝ) + s • J))) h ∧
  opRMS (dNorm y * ((1 - s) • (1 : Matrix (Fin n) (Fin n) ℝ) + s • J)) ≤ (1 - s + s * opRMS J) / ρ
```
(`torch_ops.normalized_residual` is this map with the per-channel step and ε = 1e-12 inside the root; the scalar-step,
ε = 0 form is what the lemma bounds.)
