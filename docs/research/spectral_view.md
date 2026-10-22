# The spectral view against the engine's open theory items

Internal audit (2026-10-22). The spectral lineage (`docs/papers/spectral.md`, `modular_norm.md`, `scion.md`,
`muon_scalable.md`; Zheng et al. 2026, arXiv 2603.00541, not in the repo) replaces distributional limits by norm
inequalities plus an explicit alignment assumption: upper bounds and stability come from submultiplicativity, lower
bounds from alignment (`spectral.md` §5: Claim 1 needs fan-out ≥ fan-in and random init, Claim 2 is the rank-one update
aligned with its own input, Assumptions 1–4 are non-cancellation). The engine already carries the view where it is a
theorem: the operator-norm reading of an init matrix acting on a trained change (`claims.PROPAGATION_SPLIT`,
`trained_opnorm_gain`, `transpose_reuse_spectral`), Muon's `muon_operator_norm`, the Gaussian operator-norm event, and
the deterministic attention / MLP sublayer bounds at α = 1. Labels below: **proved** (argument complete here),
**conditional** (complete given a named lemma), **conjectured**, **checked** (CPU numerics, scripts not kept).

## 1. Audit

| Open item | Spectral view helps? | Why |
|---|---|---|
| Normalised-stream transport (P0.1) | Reduces, does not close | Suffix transport is a product of per-block Jacobians; submultiplicativity gives exp(c Σ_l a_l(Λ_l − cos_l)) (§2.2). The exponent is Θ(L^{1−α}) unless the per-block terms cancel, which is a sign / second-moment statement. At init Λ ≈ 2.5 > cos ≈ 0 while the actual transport is ≈ 3 flat in L: the product is loose by 10^12 at L = 256. |
| α = ½ prefix bound, HDEPTH (P0.7.4) | No | Same obstruction: ‖Π(I + cJ_l)‖ ≤ exp(c Λ L) is the Lean bound that "grows like exp(c0 L^{1−α})" (`docs/formalization.md` L4). Equal J_l attain it, so no norm-only argument reaches α = ½; the prefix bound is a martingale / incoherence statement (`attention_prefix_bound.md`). |
| Depth coherence of zero-init outputs (P0.3, P0.7.4) | Explains, nothing new | Claim 2: a zero-init output's first update is rank one and exactly aligned with its input; the backward signal is shared across blocks up to O(c) transport, so own changes add coherently (κ_own = Θ(L)): the engine's `depth_coherence` SHARED = ALIGNED and the zero-init counterexample of `hdepth_one_step.md`. The view cannot say when coherence is *lost*. |
| 7 open attention init coefficients (P0.3) | No | Exact limiting constants (σ_K, τ_K) and lower bounds under attention's joint law; norms give Θ-upper bounds only. Modula's attention sharpness γ = 3 is an upper bound and needs the 1/d_Q logit scale. |
| Sinkhorn logit Jacobian, 4^iters (P0.9 mHC) | **Yes** | Each normalisation adds a row- or column-constant to the log-response: the Jacobian's cross-ratio content is exactly the logits' for every iteration count and ε (§2.1, proved); sup and weighted-L2 bounds are iteration-uniform. |
| Adam feature learning beyond step 1 (P0.3) | No | `spectral.md` Prop. 2–3 give stable rank Θ(1) of ΔW (a TP limit, not cheaper), and non-cancellation across steps is *assumed* (Assumption 1). The repo's refutations (no signed floor, decaying temporal floor) are exactly cancellations the view assumes away. |
| Muon's rank regime (P0.5) | Clarifies the default question | ‖UVᵀ‖_* = 1 in every rank regime, so the lr rule √(fan_out/fan_in) is regime-free (as `Orthogonal` states); the cap changes entry-level quantities only (RMS comparisons, ‖G‖_F damping). Not a theorem about the regime itself; (c), (d) unchanged. |
| TP master theorem pieces (P0.4) | No | Distributional by nature; the view's own Adam / uniqueness statements are proved via the Master Theorem (`spectral.md` §5, `assm:TP`). |
| Cross-architecture constant conversion (Modula masses) | Link only (another agent) | Modula's mass is an upper-bound share of the output change (`modular_norm.md` `prop:character`), a bookkeeping of sensitivities, not a derived constant. |

## 2. Results

### 2.1 Sinkhorn: the logit response is projectively iteration-invariant

Executed map (`torch_ops.sinkhorn`, Lean `Ops.sinkhorn`): A = softmax_row(Z) + ε, then C_ε, then K − 1 rounds of
R_ε ∘ … with C_ε(X)_ij = X_ij / (Σ_k X_kj + ε), R_ε(X)_ij = X_ij / (Σ_k X_ik + ε); M_K := output. Notation:
V := {u1ᵀ + 1vᵀ} (row plus column constants); Δ(W) := max_{i,k,j,l} |W_ij + W_kl − W_il − W_kj| (the cross-ratio
oscillation; Δ(W) = 0 iff W ∈ V, Δ(W) ≤ 4‖W‖_∞, and the double-centred part of W is bounded by Δ(W)).

**Theorem S1 (proved; every n, K ≥ 1, ε ≥ 0).** For logits Z, Z′ with outputs M, M′ and
W_0 := log(softmax(Z′) + ε) − log(softmax(Z) + ε): log M′ − log M − W_0 ∈ V. Hence Δ(log M′ − log M) = Δ(W_0), and
for ε = 0, Δ(W_0) = Δ(Z′ − Z). *Proof.* log R_ε(X′) − log R_ε(X) = (log X′ − log X) − log((r′_i + ε)/(r_i + ε)) 1ᵀ,
a row constant; C_ε likewise a column constant; softmax subtracts a row constant. Induct over the steps. ∎
The 4^{r+1} of `sinkhorn_executed` / `sinkhorn_column_defect_sensitivity` tracks the gauge part u1ᵀ + 1vᵀ, which S1 shows
is immaterial to the cross-ratio content. Checked: |Δ(log M′ − log M) − Δ(W_0)| ≤ 1.2e-15 for K ∈ {1, 2, 5, 20, 200},
ε ∈ {0, 1e-6, 1e-2, 0.3}, n = 8, |Z| ≤ 1.

**Entry floor (from `sinkhorn_executed`, uniform in K).** For |Z_ij| ≤ H and 4e^{8H}ε ≤ 1 every column-normalised iterate
has entries in [1/(4e^{8H}n), 2e^{8H}/n]; a row-normalised iterate divides by a row sum ≤ 2e^{8H}, so both the
row-stochastic P_k and column-stochastic Q_k forms of every iterate have entries ≥ m/n with m := 1/(8e^{16H}). (The
exact doubly stochastic scaling has m = e^{−4H}: S_ij · n = Σ_{k,l} S_ij S_kl ≥ e^{−Δ(log A)} Σ_{k,l} S_il S_kj = e^{−Δ(log A)}.)

**Theorem S2 (ε = 0, sup norm; proved; uniform in K and n).** Let W_K := d log M_K[dZ] (directional derivative) and
W_0 := d log softmax(Z)[dZ] = dZ − P_0-row-mean(dZ), ‖W_0‖_∞ ≤ 2‖dZ‖_∞. Then ‖W_K‖_∞ ≤ (2 + 4/m)‖W_0‖_∞ ≤
(4 + 8/m)‖dZ‖_∞. *Proof.* Linearised steps (`sinkhorn_step_derivative`): a row step maps W ↦ W − P_k-row-mean(W), a
column step W ↦ W − Q_k-column-mean(W). Write W = W_0 + u1ᵀ + 1vᵀ, a_k := P_k-row-mean(W_0), b_k := Q_k-column-mean(W_0).
A row step sets u ← −a_k − P_k v (v unchanged), a column step v ← −b_k − Q_kᵀu (u unchanged). After the final column
step W_K,ij = W_0,ij − b_j + Σ_k Q_kj (u_i − u_k), so ‖W_K‖_∞ ≤ 2‖W_0‖_∞ + osc(u). Across one round
u ← −a + P b′ + P Q′ᵀ u_prev with P Q′ᵀ row-stochastic of entries ≥ m/n, Dobrushin coefficient ≤ (1 − m)²:
osc(u) ≤ 4‖W_0‖_∞ + (1 − m)² osc(u_prev), u_1 = −a_1, so osc(u) ≤ 4‖W_0‖_∞ / (1 − (1 − m)²) ≤ 4‖W_0‖_∞/m. ∎
Checked (n = 8, H = 1): sup-norm Jacobian of log M 3.49, 3.65, 3.67, 3.675, 3.675 at K = 1, 2, 3, 5, …, 200.

**Theorem S2′ (weighted L2; conditional on (H_osc); every ε ≥ 0).** Let ‖W‖²_X := Σ_ij X_ij W_ij². (i) A linearised
ε-step at iterate X is a contraction in ‖·‖_X: the row step is W ↦ W − s ⊙ P-row-mean(W), s_i = r_i/(r_i + ε) ∈ (0, 1],
which multiplies the ‖·‖_X-orthogonal row-constant component by 1 − s_i and leaves its complement (an orthogonal
decomposition since Σ_j X_ij (W_ij − P-mean_i) = 0). (ii) The next weight is X/(r + ε): with t = mean row sum and
osc_k := osc(log r), 1/(r_i + ε) ≤ e^{osc_k} t_{k+1}/t_k, the mass ratios telescope to t_K/t_0 ≤ 1 (t_0 = 1 + nε).
Hence, if (H_osc) Σ_k osc_k ≤ D_∞ over all normalised marginals, then for every K
Σ_ij M_K,ij W_K,ij² ≤ e^{D_∞} Σ_ij A_ij W_0,ij² ≤ 4 e^{D_∞} n (1 + nε) ‖dZ‖²_∞, and with the entry ceiling
‖dM_K‖_F ≤ √(8 e^{8H + D_∞}(1 + nε)) ‖dZ‖_∞: entries of order ‖dZ‖_∞/n, the engine's exponent v − size of
`sinkhorn_step_derivative`, with a constant uniform in K and n when nε = O(1). (H_osc) is the Franklin–Lorenz
geometric contraction in Hilbert's projective metric for ε = 0 (per round tanh²(Δ(log A)/4) ≤ tanh²(H); the fixed point of
a full ε-round is exactly (1 − ε)·DS(A), whose marginals are constant, so (H_osc) is plausible for ε > 0 as the external
note claims with rate ρ, `mhc_executed_sinkhorn.md`; not re-proved here). Checked: the M-weighted RMS of d log M per
unit ‖dZ‖_∞ is 0.755 → 0.768 (K = 1 → 200) at ε ∈ {0, 1e-6} and 0.704 → 0.712 at ε = 1e-2; ‖dM/dZ‖_{2→2} · n = 1.82 →
1.79 flat in K, against 4^K.

**Conjecture S3 (ε > 0, sup norm).** The Dobrushin recursion acquires the terms (1 − s_i) u_i with 1 − s_i = ε/(r_i + ε),
which involve the level of u (not gauge for ε > 0); the mass t_k → 1 − ε is attracting with multiplier ≈ ε and the
drift of the levels is driven by ā_k − b̄_k = O(osc_k), so the level stays O(‖W_0‖_∞). Expected: ‖W_K‖_∞ ≤ C(H, ε)‖dZ‖_∞
uniformly in K. Checked only (3.20 flat in K at ε = 1e-2).

**Corollary S4 (nondegeneracy; proved from S1 and the floor).** For every K and 4e^{8H}ε ≤ 1,
‖dM_K‖_∞ ≥ (1/(4e^{8H}n)) · Δ(W_0)/4, and Δ(W_0) = Δ(dZ) at ε = 0. So the forward Jacobian attains the exponent
v − size on every logit direction outside V, iteration-uniformly; it vanishes exactly on V (row + column gauge shifts,
`sinkhorn_step_derivative`'s "invariant to row / column gauge shifts"). Checked: n·max|dM| = 1.48–1.53 for a cross-ratio
direction (Δ = 4) at K = 1, 5, 20, 200 (bound 0.018).
Adjoint, ε = 0: the final column step makes W_K ⊥_{M_K} {1vᵀ}, so a column-constant cotangent G = 1νᵀ gives ∇_Z = 0
exactly at every K (the note's "exact column sums annihilate constant-input sensitivity"); row-constant cotangents are
annihilated only up to the row defect (geometric in K). In the limit K → ∞ the alternating projections converge to the
S-orthogonal projection Π_S onto V^{⊥_S}, giving the exact formula ∇_Z ℒ = R_{P_0}^*(S ⊙ Π_S G): the gradient is zero for
every G ∈ V and otherwise first order in the S-distance of G from V. For the mHC reads this says: with G = 1νᵀ + E the
source-constant part is killed and the read is O(‖E‖) (the copies' deviation, O(c)); the ε‖μ‖ term of the external
note is the finite-ε leak, not a property of the limit map. Which reads are nondegenerate is therefore a question about
the downstream cotangent's S-projection out of V, a graph property, not about the Sinkhorn map.

**Engine.** Exponents unchanged (v − size forward and backward); `SINKHORN_STEP_DERIVATIVE`'s composed constant
C(κ, T) and `SINKHORN_EXECUTED`'s exp(4^{r+1}v) log-ratio bound are replaced by iteration-uniform constants, and the
`unattained` entry of the step derivative can be narrowed to directions in V. **Lean targets** (not built):
```
-- S1 as a finite identity (no logs; positivity from `sinkhorn_executed`)
theorem sinkhorn_cross_ratio_invariant {n : ℕ} (K : ℕ) (ε : ℝ) (hε : 0 ≤ ε) (Z Z' : Fin n → Fin n → ℝ) (i k j l : Fin n) :
  let M := Ops.sinkhorn K ε Z; let M' := Ops.sinkhorn K ε Z'
  let A := Ops.sinkhornSoftmax ε Z; let A' := Ops.sinkhornSoftmax ε Z'
  M' i j * M' k l * M i l * M k j * (A i j * A k l * A' i l * A' k j)
    = M i j * M k l * M' i l * M' k j * (A' i j * A' k l * A i l * A k j)
-- S2, the per-round Dobrushin step (row-stochastic P, Q^T with entries ≥ m / n)
theorem sinkhorn_round_osc {n : ℕ} (m : ℝ) (P Qt : Fin n → Fin n → ℝ) (a b u : Fin n → ℝ) (W0 : ℝ)
  (hP : ∀ i j, m / n ≤ P i j) (hQ : ∀ i j, m / n ≤ Qt i j) (hPs : ∀ i, ∑ j, P i j = 1) (hQs : ∀ i, ∑ j, Qt i j = 1)
  (ha : ∀ i, |a i| ≤ W0) (hb : ∀ j, |b j| ≤ W0) :
  osc (fun i => -a i + ∑ j, P i j * b j + ∑ j, P i j * ∑ k, Qt j k * u k) ≤ 4 * W0 + (1 - m) ^ 2 * osc u
-- S2′ (i): one ε-step is a contraction in the X-weighted norm
theorem sinkhorn_step_weighted_contraction {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (X W : Fin n → Fin n → ℝ) (hX : ∀ i j, 0 < X i j) :
  let r := fun i => ∑ j, X i j; let s := fun i => r i / (r i + ε); let μ := fun i => (∑ j, X i j * W i j) / r i
  ∑ i, ∑ j, X i j * (W i j - s i * μ i) ^ 2 ≤ ∑ i, ∑ j, X i j * W i j ^ 2
```
plus the HasDerivAt link of the executed row / column step to W ↦ W − s ⊙ P-mean (the ε-generalisation of
`sinkhorn_step_derivative`'s first conjunct) and, separately, (H_osc) for the executed map.

### 2.2 Normalised stream: a pathwise operator-norm reduction of the transport hypothesis

Setting (`residual.py` normalized, `torch_ops.normalized_residual`): h_{l+1} = N(y_l), y_l = h_l + c a_l ⊙ (u_l − h_l),
u_l = N(F_l(h_l)), N(x) = x/rms(x), rms(h_l) = rms(u_l) = 1, scalar step a_l ∈ (0, 1/c) for the statement (per-channel
steps replace a_l by its max in the bounds). RMS→RMS operator norms. Λ_l := ‖(I − û_lû_lᵀ/n) DF_l(h_l)‖ / rms(F_l(h_l))
(the normalised branch's Jacobian norm; finite iff rms(F_l(h_l)) > 0, the "branch output bounded away from zero" clause of
`NORMALIZED_STREAM_TRANSPORT`), cos_l := ⟨h_l, u_l⟩/n ∈ [−1, 1].

**Theorem N1 (proved, deterministic).** (i) rms(y_l)² = 1 − 2 c a_l (1 − c a_l)(1 − cos_l) exactly.
(ii) ‖D_h h_{l+1}‖ ≤ g_l := (1 − c a_l (1 − Λ_l))_+ / rms(y_l), since DN(y) = (I − ŷŷᵀ/n)/rms(y) has norm 1/rms(y) and
D y = (1 − c a_l) I + c a_l DN(F_l) DF_l. (iii) Suffix transport ‖T_{m←j}‖ ≤ Π_{l=j}^{m−1} g_l ≤
exp(c Σ_{l=j}^{m−1} a_l (Λ_l − cos_l) + O(L c²)). *Proof.* (i) expand with rms(h) = rms(u) = 1; (ii) chain rule and
the triangle inequality; (iii) log g_l ≤ −c a_l(1 − Λ_l) + c a_l (1 − c a_l)(1 − cos_l)/rms(y_l)². ∎
**Corollary.** Transport is O(1) uniformly in depth if Σ_l a_l (Λ_l − cos_l)⁺ = O(L^α) along the path; a sufficient
per-block condition is Λ_l ≤ cos_l (the normalised branch is no more sensitive to the stream than its output is aligned
with it). At α = 1 the bound closes unconditionally (Σ ≤ L · max a_l Λ_l); at α = ½ it needs Σ_l a_l(Λ_l − cos_l) =
O(√L), i.e. cancellation across blocks, exactly the open content of the hypothesis.
Checked (ReLU MLP branch, μP init, a = 1): rms identity to 1e-6; ‖D step‖ ≤ g_l holds (1.57 ≤ 1.82 at n = 64, L = 16;
1.10 ≤ 1.16 at L = 256); Λ ≈ 2.5, cos ≈ 0 at init, so the per-block condition fails; and over an L-block stack at
α = ½ the actual ‖T_{L←0}‖ is 3.18, 2.61, 2.83 at L = 16, 64, 256 while the product of per-block norms is 1.3e3, 9.5e5,
1.5e12. **Verdict:** the spectral route turns the stated transport hypothesis into a measurable per-block quantity and
a one-sided sum, but it cannot certify the hypothesis at α = ½; the numbers say the hypothesis holds at init for a
reason the norms do not see (sign cancellation between blocks). Lean target (elementary): (i) and (ii) over
`Fin n → ℝ` with the engine's `ms` / `rms`, as a per-block lemma feeding `Rules.TrainedDeep`-style suffix products.

### 2.3 Prefix bound and HDEPTH

No norm-only argument gives α = ½: with J_l ≡ J, ‖J‖ = Λ, Π(I + cJ_l) has norm (1 + cΛ)^L = exp(Θ(L^{1−α})). The
spectral papers' own depth statements are α = 1: GQA-μP's recursion ‖G_L‖ = Θ(1 + βL) ⇒ β = Θ(1/L) "implicitly assumes
worst-case coherent accumulation" (`docs/research/gqa_mup.md` §Depth), Modula's residual rule (L−1)/L · Id + (1/L) · M
with unit block sensitivity gives depth-independent sharpness (`modular_norm.md` `thm:sharpness_residual_modules`). This
matches the engine's coherent arm (own updates aligned ⇒ α = 1) and is silent on the incoherent arm (α = ½), which needs
the second-moment prefix bound. **Zheng et al. 2026**: the repo records only its title and that it "applies the spectral
framework to many optimizers" (`gqa_mup.md:123`, `docs/papers/gqa_mup.md:195`); whether its width-depth condition is a
norm recursion (then α = 1, matching the engine's coherent arm) or carries an incoherence assumption cannot be judged
from the notes. No comparison of its rules against the engine is possible until a `docs/papers/` file exists.

## 3. Where the view does not help, and why

- **Exact limiting coefficients** (attention σ_K, τ_K; O(1) constants, P0.7.6): Θ-inequalities never produce a number;
  the spectral papers' constants are "usually small" (`spectral.md` §4.1) and user-tuned masses (`modular_norm.md` §3).
- **Distributional nondegeneracy** (positivity through primitives, Adam beyond step 1, trained lower bounds in the rule
  model): the view's lower bounds are the alignment claims, which are either exact (rank-one update on its own input)
  or assumed (Assumptions 1–4); every open item here is about whether alignment survives training, which the view
  does not address and which the repo has counterexamples against (`adam_feature_learning.md`, `hdepth_one_step.md`).
- **Depth at α < 1** and growing heads: norms give worst-case coherent sums (exp(L^{1−α}), log n for H heads,
  `hdepth_one_step.md` eighth follow-up); the engine's α = ½ rules rest on incoherence, which norms cannot express.
- **Where it does help**: maps whose structure is a composition of normalisations or projections with an exact
  invariant (§2.1), and deterministic reductions of a stated hypothesis to per-block measurable quantities (§2.2).
