/- The exact attention output's second moment under deterministically bounded scores, on the executed ops (the
   pointwise remainder bound `attend_softmax_remainder` lifted to second moments). Setting of
   `attention_linearized_moment`, and the score perturbation z = `contract` c (W_q h) (W_k h) at row t0 satisfies
   |z_k| ≤ M on the attended keys for every draw. Then the exact output o_j = attend(causalSoftmaxRow t0 (s0 + z),
   W_v h) has E o_j² ≤ σv² (√(m + λA) + 2e^{2M}M² P^{1/4})² (`attention_exact_moment_le`), hence
   E o_j² ≤ σv² (2(m + λP) + 8e^{4M}M⁴√P). Route: o = o_lin + attend(r, v), o_lin the linearised output; the
   remainder bound at v = e_k gives |r_k| ≤ 2e^{2M}M² w_k; W_v ⊥ (W_q, W_k) gives
   E attend(r, v)² = σv² E rᵀCr ≤ σv² (2e^{2M}M²)² √P (Cauchy–Schwarz, Σ w = 1); Minkowski. The bound on z holds for
   bounded-entry weights (the Rademacher witness), not for Gaussian W_q, W_k, whose scores are unbounded. -/
import TensorEngine.Proofs.AttentionScale.Remainder
import TensorEngine.Proofs.AttentionScale.Witness

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.AttentionScale

open TensorEngine.Ops TensorEngine.DeltaMemory

/-! ### Deterministic bounds -/

section Deterministic

variable {T d : ℕ} {h : Fin T → Fin d → ℝ} {w : Fin T → ℝ}

lemma gram_self_nonneg (h : Fin T → Fin d → ℝ) (s : Fin T) : 0 ≤ gram h s s :=
  div_nonneg (sum_nonneg fun _ _ => mul_self_nonneg _) (Nat.cast_nonneg _)

lemma meanSq_nonneg (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) : 0 ≤ meanSq h w := by
  rw [meanSq_eq_mu]
  positivity

lemma gramQuad_nonneg (hw : ∀ s, 0 ≤ w s) : 0 ≤ gramQuad h w :=
  sum_nonneg fun s _ => sum_nonneg fun r _ => mul_nonneg (mul_nonneg (hw s) (hw r)) (sq_nonneg _)

/-- `A ≤ P − m² ≤ P` for probability weights and any inputs. -/
lemma linCoef_le_gramQuad (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) : linCoef h w ≤ gramQuad h w := by
  have := muQmu_ge hw h1 (h := h)
  rw [linCoef_eq]
  nlinarith [sq_nonneg (meanSq h w)]

/-- `uᵀCu ≤ K² √P` when `|u_s| ≤ K w_s` (Cauchy–Schwarz against the probability weights `w_s w_r`). -/
lemma quad_le_of_abs_le (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) {u : Fin T → ℝ} {K : ℝ}
    (hu : ∀ s, |u s| ≤ K * w s) : ∑ s, ∑ r, u s * u r * gram h s r ≤ K ^ 2 * Real.sqrt (gramQuad h w) := by
  have hX : (∑ s, ∑ r, w s * w r * |gram h s r|) ^ 2 ≤ gramQuad h w := by
    have hcs := sum_sq_le_sum_mul_sum_of_sq_le_mul (univ : Finset (Fin T × Fin T))
      (r := fun x => w x.1 * w x.2 * |gram h x.1 x.2|) (f := fun x => w x.1 * w x.2)
      (g := fun x => w x.1 * w x.2 * gram h x.1 x.2 ^ 2) (fun x _ => mul_nonneg (hw _) (hw _))
      (fun x _ => mul_nonneg (mul_nonneg (hw _) (hw _)) (sq_nonneg _))
      (fun x _ => le_of_eq (by rw [mul_pow, sq_abs]; ring))
    simp only [← univ_product_univ, sum_product] at hcs
    rw [← sum_mul_sum, h1, one_mul, one_mul] at hcs
    exact hcs
  calc ∑ s, ∑ r, u s * u r * gram h s r ≤ ∑ s, ∑ r, K ^ 2 * (w s * w r * |gram h s r|) :=
        sum_le_sum fun s _ => sum_le_sum fun r _ => by
          refine (le_abs_self _).trans ?_
          rw [abs_mul, abs_mul]
          calc |u s| * |u r| * |gram h s r| ≤ K * w s * (K * w r) * |gram h s r| :=
                mul_le_mul_of_nonneg_right (mul_le_mul (hu s) (hu r) (abs_nonneg _) ((abs_nonneg _).trans (hu s)))
                  (abs_nonneg _)
            _ = K ^ 2 * (w s * w r * |gram h s r|) := by ring
    _ = K ^ 2 * ∑ s, ∑ r, w s * w r * |gram h s r| := by simp only [mul_sum]
    _ ≤ K ^ 2 * Real.sqrt (gramQuad h w) :=
        mul_le_mul_of_nonneg_left ((le_abs_self _).trans (Real.abs_le_sqrt hX)) (sq_nonneg K)

end Deterministic

/-- The remainder bound at `v = e_k`: the exact weight is within `2e^{2M}M² w_k` of the linearised one. -/
lemma softmax_weight_remainder {T : ℕ} (t0 : Fin T) (s0 z : Fin T → ℝ) {M : ℝ} (hz : ∀ k, k ≤ t0 → |z k| ≤ M)
    (k : Fin T) :
    |causalSoftmaxRow t0 (fun j => s0 j + z j) k - causalSoftmaxRow t0 s0 k - causalSoftmaxBackRow t0 s0 z k|
      ≤ 2 * Real.exp (2 * M) * M ^ 2 * causalSoftmaxRow t0 s0 k := by
  simpa [attend_eq, apply_ite] using attend_softmax_remainder t0 s0 z (fun j => if j = k then 1 else 0) hz

/-- `(x + y)² ≤ (1 + ε) x² + (1 + ε⁻¹) y²`. -/
lemma sq_add_le_eps {x y ε : ℝ} (hε : 0 < ε) : (x + y) ^ 2 ≤ (1 + ε) * x ^ 2 + (1 + ε⁻¹) * y ^ 2 := by
  have e : (1 + ε) * x ^ 2 + (1 + ε⁻¹) * y ^ 2 - (x + y) ^ 2 = ε⁻¹ * (ε * x - y) ^ 2 := by
    field_simp
    ring
  nlinarith [mul_nonneg (inv_nonneg.2 hε.le) (sq_nonneg (ε * x - y))]

/-- Minkowski from its ε-family: `F ≤ (1 + ε) a² + (1 + ε⁻¹) b²` for all `ε > 0` gives `F ≤ (a + b)²`. -/
lemma le_add_sq_of_forall {F a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (H : ∀ ε > 0, F ≤ (1 + ε) * a ^ 2 + (1 + ε⁻¹) * b ^ 2) : F ≤ (a + b) ^ 2 := by
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  set η := δ / (a + b + 1)
  have hη : 0 < η := div_pos hδ (by linarith)
  have hF := H ((b + η) / (a + η)) (div_pos (by linarith) (by linarith))
  rw [inv_div] at hF
  have h1 : (b + η) / (a + η) * a ^ 2 ≤ (b + η) * a := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ b + η) (mul_nonneg ha hη.le)]
  have h2 : (a + η) / (b + η) * b ^ 2 ≤ (a + η) * b := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ a + η) (mul_nonneg hb hη.le)]
  have h3 : η * (a + b) ≤ δ := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
    nlinarith
  nlinarith

/-! ### Conditioning on the scores -/

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

lemma aemeasurable_of_memLp {n d : ℕ} {W : Ω → Fin n → Fin d → ℝ} (hW : ∀ i a, MemLp (fun ω => W ω i a) 2 μ) :
    AEMeasurable W μ :=
  AEMeasurable.of_eval fun i => AEMeasurable.of_eval fun a => (hW i a).aestronglyMeasurable.aemeasurable

/-- The exact weights at scores `s0 + z`, `z` the scores of row `t0` under the query and key maps `x = (W_q, W_k)`. -/
def exactWeight {T n d : ℕ} (h : Fin T → Fin d → ℝ) (t0 : Fin T) (c : ℝ) (s0 : Fin T → ℝ)
    (x : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ)) : Fin T → ℝ :=
  causalSoftmaxRow t0 fun k => s0 k + scoreOf h t0 c x k

lemma measurable_exactWeight {T n d : ℕ} (h : Fin T → Fin d → ℝ) (t0 : Fin T) (c : ℝ) (s0 : Fin T → ℝ)
    (k : Fin T) : Measurable fun x : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ) => exactWeight h t0 c s0 x k := by
  simp only [exactWeight, causalSoftmaxRow_eq, scoreOf]
  by_cases hk : k ≤ t0
  · simp only [hk, ↓reduceIte]
    refine Measurable.div (by fun_prop) (Finset.measurable_sum _ fun i _ => ?_)
    by_cases hi : i ≤ t0
    · simp only [hi, ↓reduceIte]
      fun_prop
    · simp only [hi, ↓reduceIte]
      exact measurable_const
  · simp only [hk, ↓reduceIte]
    exact measurable_const

/-- Conditioning on the scores: for weights `u = U(W_q, W_k)`, measurable and bounded, and values `W_v h` with
    `W_v ⊥ (W_q, W_k)` and row covariance `δ σv² / d`: `E (attend u (W_v h)_j)² = σv² E uᵀCu`. -/
lemma integral_attend_sq [IsProbabilityMeasure μ] {T n m d : ℕ} {Wq Wk : Ω → Fin n → Fin d → ℝ}
    {Wv : Ω → Fin m → Fin d → ℝ} (hv : IndepFun Wv (fun ω => (Wq ω, Wk ω)) μ)
    (hqk : AEMeasurable (fun ω => (Wq ω, Wk ω)) μ) {σv : ℝ} {j : Fin m} (hv2 : ∀ a, MemLp (fun ω => Wv ω j a) 2 μ)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂μ = if a = b then σv ^ 2 / d else 0) (h : Fin T → Fin d → ℝ)
    (U : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ) → Fin T → ℝ) (hU : ∀ s, Measurable fun x => U x s) {B : ℝ}
    (hB : ∀ ω s, |U (Wq ω, Wk ω) s| ≤ B) :
    Integrable (fun ω => attend (U (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2) μ ∧
      Integrable (fun ω => ∑ s, ∑ r, U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r * gram h s r) μ ∧
      ∫ ω, attend (U (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ
        = σv ^ 2 * ∫ ω, ∑ s, ∑ r, U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r * gram h s r ∂μ := by
  set V : Fin T → Ω → ℝ := fun s => proj Wv j (h s)
  have hUU : ∀ s r, Integrable (fun ω => U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r) μ := fun s r =>
    .of_bound (((hU s).mul (hU r)).comp_aemeasurable hqk).aestronglyMeasurable (B * B)
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul (hB ω s) (hB ω r) (abs_nonneg _) ((abs_nonneg _).trans (hB ω s)))
  have hindV : ∀ s r, IndepFun (fun ω => V s ω * V r ω) (fun ω => U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r) μ :=
    fun s r => hv.comp (measurable_proj_mul j j (h s) (h r)) ((hU s).mul (hU r))
  have hVV : ∀ s r, Integrable (fun ω => V s ω * V r ω) μ := fun s r =>
    (memLp_proj hv2 (h s)).integrable_mul (memLp_proj hv2 (h r))
  have hI : ∀ s r, Integrable (fun ω => (V s ω * V r ω) * (U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r)) μ :=
    fun s r => (hindV s r).integrable_mul (hVV s r) (hUU s r)
  have hout : ∀ ω, attend (U (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2
      = ∑ s, ∑ r, (V s ω * V r ω) * (U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r) := fun ω => by
    rw [attend_eq, sq, sum_mul_sum]
    refine sum_congr rfl fun s _ => sum_congr rfl fun r _ => ?_
    simp only [linear_apply, mul_one, V, proj]
    ring
  have hterm : ∀ s r, ∫ ω, (V s ω * V r ω) * (U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r) ∂μ
      = σv ^ 2 * ((∫ ω, U (Wq ω, Wk ω) s * U (Wq ω, Wk ω) r ∂μ) * gram h s r) := fun s r => by
    rw [(hindV s r).integral_fun_mul_eq_mul_integral (hVV s r).aestronglyMeasurable (hUU s r).aestronglyMeasurable]
    simp only [V]
    rw [integral_proj_mul_proj hv2 hv2 _ hvcov, gram]
    ring
  simp_rw [hout]
  refine ⟨integrable_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => hI s r,
    integrable_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => (hUU s r).mul_const _, ?_⟩
  rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => hI s r,
    integral_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => (hUU s r).mul_const _, mul_sum]
  refine sum_congr rfl fun s _ => ?_
  rw [integral_finsetSum _ fun r _ => hI s r, integral_finsetSum _ fun r _ => (hUU s r).mul_const _, mul_sum]
  exact sum_congr rfl fun r _ => by rw [hterm, integral_mul_const]

/-! ### The exact output -/

/-- **The exact output's second moment under bounded scores.** Setting of `attention_linearized_moment` (`W_q ⊥ W_k`,
    `W_v ⊥ (W_q, W_k)`, entry covariances `δ σ² / d`, `E W_k = 0`), and the executed scores `z` of row `t0` satisfy
    `|z_k| ≤ M` on the attended keys for every draw. The executed output `o_j` at scores `s0 + z` has
    `E o_j² ≤ σv² (√(m + λA) + 2e^{2M}M² P^{1/4})²`, `λ = c² n σq² σk² C_{t0 t0}`, `w = causalSoftmaxRow t0 s0`. -/
theorem attention_exact_moment_le [IsProbabilityMeasure μ] {T n m d : ℕ}
    (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ)
    (hqk : IndepFun Wq Wk μ) (hv : IndepFun Wv (fun ω => (Wq ω, Wk ω)) μ)
    (hq2 : ∀ i a, MemLp (fun ω => Wq ω i a) 2 μ) (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 μ)
    (σq σk σv : ℝ) (j : Fin m) (hv2 : ∀ a, MemLp (fun ω => Wv ω j a) 2 μ)
    (hqcov : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b ∂μ = if i = i' ∧ a = b then σq ^ 2 / d else 0)
    (hkcov : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b ∂μ = if a = b then σk ^ 2 / d else 0)
    (hkmean : ∀ i a, ∫ ω, Wk ω i a ∂μ = 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂μ = if a = b then σv ^ 2 / d else 0)
    (h : Fin T → Fin d → ℝ) (c : ℝ) (s0 : Fin T → ℝ) (t0 : Fin T) {M : ℝ}
    (hz : ∀ ω k, k ≤ t0 →
      |contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k| ≤ M) :
    ∫ ω, attend (causalSoftmaxRow t0 fun k =>
        s0 k + contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k)
        (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ
      ≤ σv ^ 2 * (Real.sqrt (meanSq h (causalSoftmaxRow t0 s0)
          + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * linCoef h (causalSoftmaxRow t0 s0))
        + 2 * Real.exp (2 * M) * M ^ 2 * Real.sqrt (Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0)))) ^ 2 := by
  set w := causalSoftmaxRow t0 s0 with hwdef
  set K := 2 * Real.exp (2 * M) * M ^ 2
  set X := meanSq h w + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * linCoef h w
  have hw : ∀ k, 0 ≤ w k := causalSoftmaxRow_nonneg t0 s0
  have h1 : ∑ k, w k = 1 := causalSoftmaxRow_sum t0 s0
  have hX : 0 ≤ X := add_nonneg (meanSq_nonneg h w)
    (mul_nonneg (mul_nonneg (by positivity) (gram_self_nonneg h t0)) (linCoef_nonneg h w))
  have hZ : ∀ ω, contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0
      = scoreOf h t0 c (Wq ω, Wk ω) := fun ω => funext fun s => by simp [scoreOf]
  have hqkm : AEMeasurable (fun ω => (Wq ω, Wk ω)) μ := (aemeasurable_of_memLp hq2).prodMk (aemeasurable_of_memLp hk2)
  -- the three weight vectors: exact, linearised and their difference
  set Ul := fun x : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ) => linWeight w (scoreOf h t0 c x)
  set Ur := fun x : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ) => fun k => exactWeight h t0 c s0 x k - Ul x k
  have hrem : ∀ ω k, |Ur (Wq ω, Wk ω) k| ≤ K * w k := fun ω k => by
    have hb := softmax_weight_remainder t0 s0 (scoreOf h t0 c (Wq ω, Wk ω))
      (fun k hk => hZ ω ▸ hz ω k hk) k
    rw [causalSoftmaxBackRow_apply, ← hwdef] at hb
    simp only [Ur, Ul, exactWeight, linWeight]
    convert hb using 2
    simp only [mul_comm (scoreOf h t0 c (Wq ω, Wk ω) _)]
    ring
  have hexact : ∀ (x : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ)) k, |exactWeight h t0 c s0 x k| ≤ 1 := fun x k => by
    unfold exactWeight
    rw [abs_of_nonneg (causalSoftmaxRow_nonneg _ _ _), ← causalSoftmaxRow_sum t0 (fun k => s0 k + scoreOf h t0 c x k)]
    exact single_le_sum (f := fun k => exactWeight h t0 c s0 x k) (fun k _ => causalSoftmaxRow_nonneg _ _ _)
      (mem_univ k)
  have hwle : ∀ k, w k ≤ 1 := fun k => h1 ▸ single_le_sum (fun k _ => hw k) (mem_univ k)
  have hK : 0 ≤ K := by positivity
  have hlin : ∀ ω k, |Ul (Wq ω, Wk ω) k| ≤ 1 + K := fun ω k => by
    have e : Ul (Wq ω, Wk ω) k = exactWeight h t0 c s0 (Wq ω, Wk ω) k - Ur (Wq ω, Wk ω) k := by
      simp only [Ur]
      ring
    rw [e]
    exact (abs_sub _ _).trans (add_le_add (hexact _ k)
      ((hrem ω k).trans (by nlinarith [hwle k, hw k])))
  have hmUl : ∀ s, Measurable fun x => Ul x s := fun s => by
    simp only [Ul, linWeight, scoreOf]
    fun_prop
  have hmUr : ∀ s, Measurable fun x => Ur x s := fun s => (measurable_exactWeight h t0 c s0 s).sub (hmUl s)
  obtain ⟨iE, -, -⟩ := integral_attend_sq hv hqkm hv2 hvcov h (exactWeight h t0 c s0) (measurable_exactWeight h t0 c s0)
    fun ω s => hexact _ s
  obtain ⟨iL, -, -⟩ := integral_attend_sq hv hqkm hv2 hvcov h Ul hmUl hlin
  obtain ⟨iR, iRq, eR⟩ := integral_attend_sq hv hqkm hv2 hvcov h Ur hmUr fun ω s => (hrem ω s).trans
    (mul_le_of_le_one_right hK (hwle s))
  -- the linearised part is `attention_linearized_moment`, the remainder is at most σv² K² √P
  have hA : ∫ ω, attend (Ul (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ = σv ^ 2 * X := by
    rw [← attention_linearized_moment Wq Wk Wv hqk hv hq2 hk2 σq σk σv j hv2 hqcov hkcov hkmean hvcov h c s0 t0]
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    simp only [Ul, hZ, attend_eq, causalSoftmaxBackRow_apply, linWeight, ← hwdef, ← sum_add_distrib]
    congr 1
    refine sum_congr rfl fun s _ => ?_
    simp only [mul_comm (scoreOf h t0 c (Wq ω, Wk ω) _)]
    ring
  have hR : ∫ ω, attend (Ur (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ
      ≤ σv ^ 2 * (K ^ 2 * Real.sqrt (gramQuad h w)) := by
    rw [eR]
    refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg σv)
    calc ∫ ω, ∑ s, ∑ r, Ur (Wq ω, Wk ω) s * Ur (Wq ω, Wk ω) r * gram h s r ∂μ
        ≤ ∫ _, K ^ 2 * Real.sqrt (gramQuad h w) ∂μ :=
          integral_mono iRq (integrable_const _) fun ω => quad_le_of_abs_le hw h1 (hrem ω)
      _ = K ^ 2 * Real.sqrt (gramQuad h w) := by simp
  have hsplit : ∀ ω, attend (exactWeight h t0 c s0 (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j)
      = attend (Ul (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j)
        + attend (Ur (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) := fun ω => by
    simp only [Ur, attend_eq, ← sum_add_distrib]
    exact sum_congr rfl fun s _ => by ring
  have hgoal : ∀ ω, causalSoftmaxRow t0 (fun k =>
      s0 k + contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k)
      = exactWeight h t0 c s0 (Wq ω, Wk ω) := fun ω => by rw [hZ, exactWeight]
  simp_rw [hgoal]
  -- Minkowski in L²
  have hP := Real.sqrt_nonneg (gramQuad h w)
  have key := le_add_sq_of_forall (a := |σv| * Real.sqrt X) (b := |σv| * (K * Real.sqrt (Real.sqrt (gramQuad h w))))
    (by positivity) (by positivity) fun ε hε => by
      rw [mul_pow, mul_pow, sq_abs, Real.sq_sqrt hX, mul_pow, Real.sq_sqrt hP]
      calc ∫ ω, attend (exactWeight h t0 c s0 (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ
          ≤ ∫ ω, ((1 + ε) * attend (Ul (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2
              + (1 + ε⁻¹) * attend (Ur (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2) ∂μ :=
            integral_mono iE ((iL.const_mul _).add (iR.const_mul _)) fun ω => by
              simp only [hsplit]
              exact sq_add_le_eps hε
        _ = (1 + ε) * (σv ^ 2 * X)
              + (1 + ε⁻¹) * ∫ ω, attend (Ur (Wq ω, Wk ω)) (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ := by
            rw [integral_add (iL.const_mul _) (iR.const_mul _), integral_const_mul, integral_const_mul, hA]
        _ ≤ (1 + ε) * (σv ^ 2 * X) + (1 + ε⁻¹) * (σv ^ 2 * (K ^ 2 * Real.sqrt (gramQuad h w))) :=
            add_le_add le_rfl (mul_le_mul_of_nonneg_left hR (by positivity))
  refine key.trans_eq ?_
  rw [← mul_add, mul_pow, sq_abs]

/-- **The target form.** `E o_j² ≤ σv² (2(m + λP) + 8e^{4M}M⁴√P)` (`(a + b)² ≤ 2a² + 2b²`, `A ≤ P`). -/
theorem attention_exact_moment_le_two [IsProbabilityMeasure μ] {T n m d : ℕ}
    (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ)
    (hqk : IndepFun Wq Wk μ) (hv : IndepFun Wv (fun ω => (Wq ω, Wk ω)) μ)
    (hq2 : ∀ i a, MemLp (fun ω => Wq ω i a) 2 μ) (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 μ)
    (σq σk σv : ℝ) (j : Fin m) (hv2 : ∀ a, MemLp (fun ω => Wv ω j a) 2 μ)
    (hqcov : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b ∂μ = if i = i' ∧ a = b then σq ^ 2 / d else 0)
    (hkcov : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b ∂μ = if a = b then σk ^ 2 / d else 0)
    (hkmean : ∀ i a, ∫ ω, Wk ω i a ∂μ = 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂μ = if a = b then σv ^ 2 / d else 0)
    (h : Fin T → Fin d → ℝ) (c : ℝ) (s0 : Fin T → ℝ) (t0 : Fin T) {M : ℝ}
    (hz : ∀ ω k, k ≤ t0 →
      |contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k| ≤ M) :
    ∫ ω, attend (causalSoftmaxRow t0 fun k =>
        s0 k + contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k)
        (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ
      ≤ σv ^ 2 * (2 * (meanSq h (causalSoftmaxRow t0 s0)
          + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * gramQuad h (causalSoftmaxRow t0 s0))
        + 8 * Real.exp (4 * M) * M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0))) := by
  set w := causalSoftmaxRow t0 s0
  have hw : ∀ k, 0 ≤ w k := causalSoftmaxRow_nonneg t0 s0
  have h1 : ∑ k, w k = 1 := causalSoftmaxRow_sum t0 s0
  have hlam : 0 ≤ c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 := mul_nonneg (by positivity) (gram_self_nonneg h t0)
  have hX : 0 ≤ meanSq h w + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * linCoef h w :=
    add_nonneg (meanSq_nonneg h w) (mul_nonneg hlam (linCoef_nonneg h w))
  refine (attention_exact_moment_le Wq Wk Wv hqk hv hq2 hk2 σq σk σv j hv2 hqcov hkcov hkmean hvcov h c s0 t0
    hz).trans (mul_le_mul_of_nonneg_left ?_ (sq_nonneg σv))
  set x := Real.sqrt (meanSq h w + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * linCoef h w)
  set y := 2 * Real.exp (2 * M) * M ^ 2 * Real.sqrt (Real.sqrt (gramQuad h w))
  have hx2 : x ^ 2 ≤ meanSq h w + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * gramQuad h w := by
    rw [Real.sq_sqrt hX]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (linCoef_le_gramQuad hw h1) hlam)
  have hy2 : y ^ 2 = 4 * Real.exp (4 * M) * M ^ 4 * Real.sqrt (gramQuad h w) := by
    rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt (Real.sqrt_nonneg _), sq (Real.exp _), ← Real.exp_add]
    ring_nf
  nlinarith [sq_nonneg (x - y)]

/-- **Rule-model form.** Query input of squared norm `d` (so `λ = c² n σq² σk²`), `M ≤ M₀` and `M⁴ √P ≤ K (m + λP)`:
    `E o_j² ≤ (2 + 8e^{4M₀}K) σv² (m + λP)`, an upper bound only. `hz` holds for every draw: entries `±σ/√d` give
    `|z_k| ≤ c n σq σk ‖h_t0‖₁ ‖h_k‖₁ / d`, a width-independent `M₀` when that is `≲ 1`. `hK` is informative only where
    `√P ≲ m + λP`: dense inputs (`P = Θ(1)`) with `M⁴ ≲ m + λ`; ids through a lookup at `Θ(1)` scores (`P ~ 1/d`) and
    Gaussian `W_q, W_k` rest on the Gaussian-score bound |E o_j²/σv² − (m + λP)| ≤ 4λm + 256λ²P (ζ ≤ 0, head dim
    > 32 s₀), which is not formalised. -/
theorem attention_exact_moment_dominated [IsProbabilityMeasure μ] {T n m d : ℕ}
    (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ)
    (hqk : IndepFun Wq Wk μ) (hv : IndepFun Wv (fun ω => (Wq ω, Wk ω)) μ)
    (hq2 : ∀ i a, MemLp (fun ω => Wq ω i a) 2 μ) (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 μ)
    (σq σk σv : ℝ) (j : Fin m) (hv2 : ∀ a, MemLp (fun ω => Wv ω j a) 2 μ)
    (hqcov : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b ∂μ = if i = i' ∧ a = b then σq ^ 2 / d else 0)
    (hkcov : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b ∂μ = if a = b then σk ^ 2 / d else 0)
    (hkmean : ∀ i a, ∫ ω, Wk ω i a ∂μ = 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂μ = if a = b then σv ^ 2 / d else 0)
    (h : Fin T → Fin d → ℝ) (hd : 0 < d) (c : ℝ) (s0 : Fin T → ℝ) (t0 : Fin T) (hx : ∑ a, h t0 a ^ 2 = d)
    {M M₀ K : ℝ} (hz : ∀ ω k, k ≤ t0 →
      |contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k| ≤ M)
    (hM : M ≤ M₀) (hK : M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0))
      ≤ K * (meanSq h (causalSoftmaxRow t0 s0) + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gramQuad h (causalSoftmaxRow t0 s0))) :
    ∫ ω, attend (causalSoftmaxRow t0 fun k =>
        s0 k + contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 k)
        (fun s => linear 1 (Wv ω) (h s) j) ^ 2 ∂μ
      ≤ (2 + 8 * Real.exp (4 * M₀) * K) * σv ^ 2
        * (meanSq h (causalSoftmaxRow t0 s0) + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gramQuad h (causalSoftmaxRow t0 s0)) := by
  have hg : gram h t0 t0 = 1 := by
    simp only [gram, ← sq, hx]
    exact div_self (Nat.cast_pos.2 hd).ne'
  have hb := attention_exact_moment_le_two Wq Wk Wv hqk hv hq2 hk2 σq σk σv j hv2 hqcov hkcov hkmean hvcov h c s0 t0
    hz
  rw [hg, mul_one] at hb
  refine hb.trans ?_
  set R := meanSq h (causalSoftmaxRow t0 s0) + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gramQuad h (causalSoftmaxRow t0 s0)
  have hE : Real.exp (4 * M) ≤ Real.exp (4 * M₀) := Real.exp_le_exp.2 (by linarith)
  have hpos : 0 ≤ M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0)) := by positivity
  have h8 : 8 * Real.exp (4 * M) * M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0))
      ≤ 8 * Real.exp (4 * M₀) * K * R := by
    calc 8 * Real.exp (4 * M) * M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0))
        = 8 * Real.exp (4 * M) * (M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0))) := by ring
      _ ≤ 8 * Real.exp (4 * M₀) * (K * R) :=
          mul_le_mul (by linarith) hK hpos (by positivity)
      _ = 8 * Real.exp (4 * M₀) * K * R := by ring
  calc σv ^ 2 * (2 * R + 8 * Real.exp (4 * M) * M ^ 4 * Real.sqrt (gramQuad h (causalSoftmaxRow t0 s0)))
      ≤ σv ^ 2 * (2 * R + 8 * Real.exp (4 * M₀) * K * R) :=
        mul_le_mul_of_nonneg_left (add_le_add le_rfl h8) (sq_nonneg σv)
    _ = (2 + 8 * Real.exp (4 * M₀) * K) * σv ^ 2 * R := by ring

/-! ### Witness -/

/-- The scores of `gramInputs` under Rademacher rows at factor `1/64` satisfy `|z_k| ≤ 1/16` for every draw. -/
lemma signScores_bound (ω : Coins 2) (k : Fin 3) :
    |contract (1 / 64) (fun t => linear 1 (signRow .beta ω) (gramInputs t))
      (fun s => linear 1 (signRow .key ω) (gramInputs s)) 2 k| ≤ 1 / 16 := by
  simp only [contract_apply, linear_apply, signRow, gramInputs, Fin.sum_univ_one, Fin.sum_univ_two, mul_one]
  cases ω (0, .beta) <;> cases ω (1, .beta) <;> cases ω (0, .key) <;> cases ω (1, .key) <;> fin_cases k <;>
    norm_num [coinSign, abs_le]

/-- Witness: Rademacher `W_q, W_k, W_v` (σ² = 2) on `gramInputs`, query position 2, base scores 0, factor 1/64
    (λ = 1/1024, M = 1/16). The exact output has E o² ≤ 6/5 (`attention_exact_moment_le`), below the trivial bound
    σv² max_s C_ss = 2; its linearisation has E o² = 2 (5/9 + 1/1024 · 16/81) ≈ 1.1115
    (`attention_linearized_moment`). -/
theorem attention_exact_witness :
    ∫ ω, attend (causalSoftmaxRow 2 fun k => (0 : ℝ) + contract (1 / 64)
        (fun t => linear 1 (signRow .beta ω) (gramInputs t)) (fun s => linear 1 (signRow .key ω) (gramInputs s)) 2 k)
        (fun s => linear 1 (signRow .value ω) (gramInputs s) 0) ^ 2 ∂coins 2 ≤ 6 / 5 ∧
    ∫ ω, (attend (causalSoftmaxRow 2 (fun _ => 0)) (fun s => linear 1 (signRow .value ω) (gramInputs s) 0)
        + attend (causalSoftmaxBackRow 2 (fun _ => 0)
            (contract (1 / 64) (fun t => linear 1 (signRow .beta ω) (gramInputs t))
              (fun s => linear 1 (signRow .key ω) (gramInputs s)) 2))
          (fun s => linear 1 (signRow .value ω) (gramInputs s) 0)) ^ 2 ∂coins 2
      = 2 * (5 / 9 + 1 / 1024 * (16 / 81)) := by
  obtain ⟨hm, hA, hP⟩ := witness_statistics
  have hg : gram gramInputs 2 2 = 1 := by simp [gram, gramInputs, Fin.sum_univ_two]
  have hqcov : ∀ (i i' : Fin 1) (a b : Fin 2), ∫ ω, signRow .beta ω i a * signRow .beta ω i' b ∂coins 2
      = if i = i' ∧ a = b then Real.sqrt 2 ^ 2 / (2 : ℕ) else 0 := fun i i' a b => by
    rw [signRow_cov]
    simp [Subsingleton.elim i i']
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  refine ⟨?_, ?_⟩
  · refine (attention_exact_moment_le (signRow .beta) (signRow .key) (signRow .value) signQuery_indep_signKeys
      signValues_indep (signRow_L2 .beta) (signRow_L2 .key) (Real.sqrt 2) (Real.sqrt 2) (Real.sqrt 2) 0
      (signRow_L2 .value 0) hqcov (fun i => signRow_cov .key i i) (signRow_mean .key) (signRow_cov .value 0 0)
      gramInputs (1 / 64) (fun _ => 0) 2 fun ω k _ => signScores_bound ω k).trans ?_
    rw [uniform_weights, hm, hA, hP, hg, h2]
    have ha : Real.sqrt (5 / 9 + (1 / 64) ^ 2 * ((1 : ℕ) : ℝ) * 2 * 2 * 1 * (16 / 81)) ≤ 3 / 4 :=
      Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
    have hr : Real.sqrt (Real.sqrt (5 / 9)) ≤ 1 := Real.sqrt_le_one.2 (Real.sqrt_le_one.2 (by norm_num))
    have he : Real.exp (2 * (1 / 16)) ≤ 3 :=
      (Real.exp_bound_div_one_sub_of_interval' (by norm_num) (by norm_num)).le.trans (by norm_num)
    have hb : 2 * Real.exp (2 * (1 / 16)) * (1 / 16) ^ 2 * Real.sqrt (Real.sqrt (5 / 9)) ≤ 3 / 128 := by
      have := mul_le_mul he hr (Real.sqrt_nonneg _) (by norm_num)
      nlinarith
    have hsum : Real.sqrt (5 / 9 + (1 / 64) ^ 2 * ((1 : ℕ) : ℝ) * 2 * 2 * 1 * (16 / 81))
        + 2 * Real.exp (2 * (1 / 16)) * (1 / 16) ^ 2 * Real.sqrt (Real.sqrt (5 / 9)) ≤ 3 / 4 + 3 / 128 :=
      add_le_add ha hb
    have h0 : 0 ≤ Real.sqrt (5 / 9 + (1 / 64) ^ 2 * ((1 : ℕ) : ℝ) * 2 * 2 * 1 * (16 / 81))
        + 2 * Real.exp (2 * (1 / 16)) * (1 / 16) ^ 2 * Real.sqrt (Real.sqrt (5 / 9)) := by positivity
    nlinarith [pow_le_pow_left₀ h0 hsum 2]
  · rw [attention_linearized_moment (signRow .beta) (signRow .key) (signRow .value) signQuery_indep_signKeys
      signValues_indep (signRow_L2 .beta) (signRow_L2 .key) (Real.sqrt 2) (Real.sqrt 2) (Real.sqrt 2) 0
      (signRow_L2 .value 0) hqcov (fun i => signRow_cov .key i i) (signRow_mean .key) (signRow_cov .value 0 0)
      gramInputs (1 / 64) (fun _ => 0) 2, uniform_weights, hm, hA, hg, h2]
    norm_num

end TensorEngine.AttentionScale
