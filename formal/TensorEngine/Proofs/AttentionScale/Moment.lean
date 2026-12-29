/- Attention's score scale (the linearised second moment and the algebraic step of the exact bound), on the executed
   ops: one query row of `contract` scores, the causal softmax `causalSoftmaxRow` linearised by its executed
   Jacobian-vector product `causalSoftmaxBackRow`, and `attend` over value projections. With base weights w (any base
   scores s0; s0 = 0 gives the uniform causal weights), C = Gram / d, m = wᵀCw, P = wᵀ(C∘C)w (`DeltaMemory.gramQuad`),
   and λ = c² n σq² σk² C_{t0 t0}, the linearised output has exactly E o_j² = σv² (m + λ A), A = tr S² of the weighted
   covariance S = Q − μμᵀ; A = P − 2 μᵀQμ + m² is within [P − 2m, P], so m + λA ≍ m + λP. The exact softmax output's
   bound |E o_j²/σv² − (m + λP)| ≤ 4λm + 256λ²P is not proved here: only its algebraic step
   0 ≤ P − H₀ ≤ 4m (`secondOrder_gap`) from the bound |F − m − λH₀| ≤ 256λ²P on the exact output's second moment F,
   whose Gaussian-calculus proof is not formalised. -/
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.Recurrence.SharedProjection

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.AttentionScale

open TensorEngine.Ops TensorEngine.DeltaMemory

/-! ### The input statistics -/

/-- `C_sr = h_s · h_r / d`. -/
def gram {T d : ℕ} (h : Fin T → Fin d → ℝ) (s r : Fin T) : ℝ := (∑ a, h s a * h r a) / d

/-- `(C w)_s = μ · h_s / d`. -/
def gramW {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) (s : Fin T) : ℝ := ∑ t, w t * gram h s t

/-- `m = wᵀ C w = ‖μ‖² / d`, `μ = Σ_s w_s h_s`. -/
def meanSq {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) : ℝ := ∑ s, ∑ r, w s * w r * gram h s r

/-- `μᵀ Q μ = Σ_s w_s ((C w)_s)²`. -/
def muQmu {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) : ℝ := ∑ s, w s * gramW h w s ^ 2

/-- `A = Σ_{s,r} w_s w_r C̃_sr C_sr = tr S²`, `C̃_sr = (h_s − μ)·(h_r − μ)/d`: the linearised output's coefficient. -/
def linCoef {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) : ℝ :=
  ∑ s, ∑ r, w s * w r * ((gram h s r - gramW h w s - gramW h w r + meanSq h w) * gram h s r)

/-- `H₀ = P − 4 μᵀQμ + 3 m²`, the exact output's second-order coefficient. -/
def secondOrder {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) : ℝ :=
  gramQuad h w - 4 * muQmu h w + 3 * meanSq h w ^ 2

section Algebra

variable {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ)

lemma gram_comm (s r : Fin T) : gram h s r = gram h r s := by
  simp only [gram, mul_comm (h s _)]

lemma sum_w_gram (r : Fin T) : ∑ s, w s * gram h s r = gramW h w r :=
  Finset.sum_congr rfl fun s _ => by rw [gram_comm]

lemma meanSq_eq : meanSq h w = ∑ s, w s * gramW h w s := by
  simp only [meanSq, gramW, Finset.mul_sum, mul_assoc]

/-- `μ = Σ_s w_s h_s`. -/
def wMean (a : Fin d) : ℝ := ∑ t, w t * h t a

lemma gramW_eq_mu (s : Fin T) : gramW h w s = (∑ a, h s a * wMean h w a) / d := by
  simp only [gramW, gram, wMean, Finset.mul_sum, Finset.sum_div]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun t _ => by ring

lemma meanSq_eq_mu : meanSq h w = (∑ a, wMean h w a ^ 2) / d := by
  have L : ∀ s, w s * gramW h w s = ∑ a, w s * h s a * wMean h w a / d := fun s => by
    rw [gramW_eq_mu, Finset.sum_div, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by ring
  have R : (∑ a, wMean h w a ^ 2) / d = ∑ a, ∑ s, w s * h s a * wMean h w a / d := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [sq, show wMean h w a * wMean h w a / d = (∑ s, w s * h s a) * wMean h w a / d from rfl, Finset.sum_mul,
      Finset.sum_div]
  rw [meanSq_eq, R, Finset.sum_comm]
  exact Finset.sum_congr rfl fun s _ => L s

/-- `A = P − 2 μᵀQμ + m²`, for any weights. -/
theorem linCoef_eq : linCoef h w = gramQuad h w - 2 * muQmu h w + meanSq h w ^ 2 := by
  have hpt : ∀ s r, w s * w r * ((gram h s r - gramW h w s - gramW h w r + meanSq h w) * gram h s r)
      = w s * w r * gram h s r ^ 2 - (w s * gramW h w s) * (w r * gram h s r)
        - (w r * gramW h w r) * (w s * gram h s r) + meanSq h w * (w s * (w r * gram h s r)) := fun s r => by
    ring
  have h2 : ∑ s, ∑ r, (w s * gramW h w s) * (w r * gram h s r) = muQmu h w := by
    simp only [← Finset.mul_sum, muQmu]
    exact Finset.sum_congr rfl fun s _ => by rw [← gramW]; ring
  have h3 : ∑ s, ∑ r, (w r * gramW h w r) * (w s * gram h s r) = muQmu h w := by
    rw [Finset.sum_comm]
    simp only [← Finset.mul_sum, muQmu, sum_w_gram]
    exact Finset.sum_congr rfl fun r _ => by ring
  have h4 : ∑ s, ∑ r, meanSq h w * (w s * (w r * gram h s r)) = meanSq h w ^ 2 := by
    have e : ∑ s, ∑ r, meanSq h w * (w s * (w r * gram h s r)) = meanSq h w * ∑ s, w s * gramW h w s := by
      simp only [gramW, Finset.mul_sum]
    rw [e, ← meanSq_eq, sq]
  simp only [linCoef, hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, h2, h3, h4]
  rw [show ∑ s, ∑ r, w s * w r * gram h s r ^ 2 = gramQuad h w from rfl]
  ring

/-- `A = Σ_{a,b} (Σ_s w_s (h_s − μ)_a h_s,b)² / d² ≥ 0` (`A = ‖S‖_F²`). -/
theorem linCoef_nonneg : 0 ≤ linCoef h w := by
  set μ := wMean h w
  have hG := gramW_eq_mu h w
  have hm : meanSq h w = (∑ a, μ a * μ a) / d := by simp only [meanSq_eq_mu, sq, μ]
  have hc : ∀ s r, gram h s r - gramW h w s - gramW h w r + meanSq h w
      = (∑ a, (h s a - μ a) * (h r a - μ a)) / d := fun s r => by
    rw [hG, hG, hm, gram, ← sub_div, ← sub_div, ← add_div, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib,
      ← Finset.sum_add_distrib]
    exact congrArg (· / (d : ℝ)) (Finset.sum_congr rfl fun a _ => by ring)
  set F := fun (p q : Fin T) (a b : Fin d) =>
    w p * w q * ((h p a - μ a) * (h q a - μ a)) * (h p b * h q b) / (d : ℝ) ^ 2
  have hL : ∀ a b, (∑ s, w s * (h s a - μ a) * h s b / d) ^ 2 = ∑ p, ∑ q, F p q a b := fun a b => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by simp only [F]; ring
  have hR : ∀ p q, w p * w q * ((gram h p q - gramW h w p - gramW h w q + meanSq h w) * gram h p q)
      = ∑ a, ∑ b, F p q a b := fun p q => by
    have e : ∀ a b, F p q a b
        = w p * w q / (d : ℝ) ^ 2 * (((h p a - μ a) * (h q a - μ a)) * (h p b * h q b)) := fun a b => by ring
    rw [hc, gram]
    simp_rw [e, ← Finset.mul_sum, ← Finset.sum_mul]
    ring
  have hA : linCoef h w = ∑ a, ∑ b, (∑ s, w s * (h s a - μ a) * h s b / d) ^ 2 := by
    simp_rw [linCoef, hR, hL]
    calc ∑ p, ∑ q, ∑ a, ∑ b, F p q a b = ∑ p, ∑ a, ∑ q, ∑ b, F p q a b :=
          Finset.sum_congr rfl fun p _ => Finset.sum_comm
      _ = ∑ p, ∑ a, ∑ b, ∑ q, F p q a b :=
          Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ a, ∑ p, ∑ b, ∑ q, F p q a b := Finset.sum_comm
      _ = ∑ a, ∑ b, ∑ p, ∑ q, F p q a b := Finset.sum_congr rfl fun a _ => Finset.sum_comm
  rw [hA]
  positivity

variable {h w}

/-- `m² ≤ μᵀQμ` for probability weights (`Σ_s w_s ((Cw)_s − m)² ≥ 0`). -/
theorem muQmu_ge (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) : meanSq h w ^ 2 ≤ muQmu h w := by
  have hvar : 0 ≤ ∑ s, w s * (gramW h w s - meanSq h w) ^ 2 :=
    Finset.sum_nonneg fun s _ => mul_nonneg (hw s) (sq_nonneg _)
  have hexp : ∑ s, w s * (gramW h w s - meanSq h w) ^ 2
      = muQmu h w - 2 * meanSq h w * ∑ s, w s * gramW h w s + meanSq h w ^ 2 * ∑ s, w s := by
    rw [muQmu, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun s _ => by ring
  rw [hexp, ← meanSq_eq, h1] at hvar
  nlinarith

/-- `((C w)_s)² ≤ m` for inputs of squared norm `d` (Cauchy–Schwarz on `μ · h_s`). -/
theorem gramW_sq_le (hx : ∀ s, ∑ a, h s a ^ 2 = d) (s : Fin T) : gramW h w s ^ 2 ≤ meanSq h w := by
  set μ := wMean h w
  have hG := gramW_eq_mu h w s
  have hm := meanSq_eq_mu h w
  rcases Nat.eq_zero_or_pos d with hd | hd
  · subst hd
    simp [hG, hm]
  have hdR : (0 : ℝ) < d := Nat.cast_pos.2 hd
  have hcs : (∑ a, h s a * μ a) ^ 2 ≤ (∑ a, h s a ^ 2) * ∑ a, μ a ^ 2 :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (h s) μ
  rw [hx s] at hcs
  rw [hG, hm, div_pow, div_le_div_iff₀ (by positivity) hdR]
  nlinarith [sq_nonneg (d : ℝ)]

/-- `μᵀQμ ≤ m` for probability weights and inputs of squared norm `d`. -/
theorem muQmu_le (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) (hx : ∀ s, ∑ a, h s a ^ 2 = d) :
    muQmu h w ≤ meanSq h w :=
  calc muQmu h w ≤ ∑ s, w s * meanSq h w :=
        Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (gramW_sq_le hx s) (hw s)
    _ = meanSq h w := by rw [← Finset.sum_mul, h1, one_mul]

/-- **Bounds on `A`.** For probability weights and inputs of squared norm `d`:
    `P − 2m ≤ A ≤ P − m²` and `0 ≤ A`. -/
theorem linCoef_bounds (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) (hx : ∀ s, ∑ a, h s a ^ 2 = d) :
    gramQuad h w - 2 * meanSq h w ≤ linCoef h w ∧ linCoef h w ≤ gramQuad h w - meanSq h w ^ 2 ∧
      0 ≤ linCoef h w := by
  have hge := muQmu_ge hw h1 (h := h)
  have hle := muQmu_le hw h1 hx
  rw [linCoef_eq]
  exact ⟨by nlinarith [sq_nonneg (meanSq h w)], by linarith, by rw [← linCoef_eq]; exact linCoef_nonneg h w⟩

/-- **m + λA ≍ m + λP.** For probability weights, inputs of squared norm `d` and `λ ≥ 0`:
    `(m + λP)/(1 + 2λ) ≤ m + λA ≤ m + λP`. -/
theorem linMoment_comparable (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) (hx : ∀ s, ∑ a, h s a ^ 2 = d)
    {lam : ℝ} (hlam : 0 ≤ lam) :
    (meanSq h w + lam * gramQuad h w) / (1 + 2 * lam) ≤ meanSq h w + lam * linCoef h w ∧
      meanSq h w + lam * linCoef h w ≤ meanSq h w + lam * gramQuad h w := by
  obtain ⟨hlo, hhi, hnn⟩ := linCoef_bounds hw h1 hx
  refine ⟨?_, by nlinarith [sq_nonneg (meanSq h w)]⟩
  rw [div_le_iff₀ (by linarith)]
  nlinarith [mul_nonneg hlam hnn, mul_nonneg hlam (mul_nonneg hlam hnn)]

/-- **The algebraic step of the exact bound.** `m² ≤ P − H₀ ≤ 4m − 3m²`, so `|H₀ − P| ≤ 4m`: a bound
    `|F − m − λH₀| ≤ 256λ²P` gives `|F − (m + λP)| ≤ 4λm + 256λ²P`. -/
theorem secondOrder_gap (hw : ∀ s, 0 ≤ w s) (h1 : ∑ s, w s = 1) (hx : ∀ s, ∑ a, h s a ^ 2 = d) :
    meanSq h w ^ 2 ≤ gramQuad h w - secondOrder h w ∧
      gramQuad h w - secondOrder h w ≤ 4 * meanSq h w - 3 * meanSq h w ^ 2 := by
  have hge := muQmu_ge hw h1 (h := h)
  have hle := muQmu_le hw h1 hx
  simp only [secondOrder]
  constructor <;> linarith

end Algebra

/-! ### The executed op, linearised in the scores -/

/-- The executed output at scores `s0 + t z` has derivative `attend (causalSoftmaxBackRow t0 s0 z) v` at `t = 0`:
    the linearised output `attend w v + attend (causalSoftmaxBackRow t0 s0 z) v` is its first-order Taylor term. -/
theorem attend_softmax_hasDerivAt {T : ℕ} (t0 : Fin T) (s0 z v : Fin T → ℝ) :
    HasDerivAt (fun t : ℝ => attend (causalSoftmaxRow t0 (fun k => s0 k + t * z k)) v)
      (attend (causalSoftmaxBackRow t0 s0 z) v) 0 := by
  simp only [attend_eq]
  exact HasDerivAt.fun_sum fun k _ => (causalSoftmaxRow_hasDerivAt t0 s0 z k).mul_const (v k)

/-- The linearised weight `w_s (1 + z_s − Σ_t z_t w_t)` (`w + causalSoftmaxBackRow`). -/
def linWeight {T : ℕ} (w z : Fin T → ℝ) (s : Fin T) : ℝ := w s + w s * (z s - ∑ t, z t * w t)

/-- The score `z_s = c Σ_i (M₁ h_{t0})_i (M₂ h_s)_i` of query position `t0` against key `s`, as a function of the
    query and key maps `M = (W_q, W_k)`. -/
def scoreOf {T n d : ℕ} (h : Fin T → Fin d → ℝ) (t0 : Fin T) (c : ℝ)
    (M : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ)) (s : Fin T) : ℝ :=
  (∑ i, (∑ a, M.1 i a * h t0 a) * ∑ a, M.2 i a * h s a) * c

lemma measurable_linWeight_mul {T n d : ℕ} (h : Fin T → Fin d → ℝ) (t0 : Fin T) (c : ℝ) (w : Fin T → ℝ)
    (s r : Fin T) :
    Measurable fun M : (Fin n → Fin d → ℝ) × (Fin n → Fin d → ℝ) =>
      linWeight w (scoreOf h t0 c M) s * linWeight w (scoreOf h t0 c M) r := by
  unfold linWeight scoreOf
  fun_prop

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- `E[(Σ_t α_t Z_t)(Σ_u β_u Z_u)] = Σ_{t,u} α_t β_u K_tu` when `E[Z_t Z_u] = K_tu`. -/
lemma integral_bilin {T : ℕ} (Z : Fin T → Ω → ℝ) (hZZ : ∀ t u, Integrable (fun ω => Z t ω * Z u ω) P)
    (K : Fin T → Fin T → ℝ) (hK : ∀ t u, ∫ ω, Z t ω * Z u ω ∂P = K t u) (α β : Fin T → ℝ) :
    Integrable (fun ω => (∑ t, α t * Z t ω) * ∑ u, β u * Z u ω) P ∧
      ∫ ω, (∑ t, α t * Z t ω) * (∑ u, β u * Z u ω) ∂P = ∑ t, ∑ u, α t * β u * K t u := by
  have hpt : ∀ ω, (∑ t, α t * Z t ω) * (∑ u, β u * Z u ω) = ∑ t, ∑ u, α t * β u * (Z t ω * Z u ω) := fun ω => by
    rw [Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun u _ => by ring
  simp_rw [hpt]
  refine ⟨integrable_finsetSum _ fun t _ => integrable_finsetSum _ fun u _ => (hZZ t u).const_mul _, ?_⟩
  rw [integral_finsetSum _ fun t _ => integrable_finsetSum _ fun u _ => (hZZ t u).const_mul _]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [integral_finsetSum _ fun u _ => (hZZ t u).const_mul _]
  exact Finset.sum_congr rfl fun u _ => by rw [integral_const_mul, hK]

/-- `z_s − Σ_t z_t w_t = Σ_t (δ_ts − w_t) z_t`. -/
lemma centred_eq_sum {T : ℕ} (w z : Fin T → ℝ) (s : Fin T) :
    z s - ∑ t, z t * w t = ∑ t, ((if t = s then 1 else 0) - w t) * z t := by
  simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
    ite_true, mul_comm (z _)]

/-- `Σ_{t,u} (δ_ts − w_t)(δ_ur − w_u) C_tu = C̃_sr`. -/
lemma centred_quad {T d : ℕ} (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) (s r : Fin T) :
    ∑ t, ∑ u, ((if t = s then 1 else 0) - w t) * ((if u = r then 1 else 0) - w u) * gram h t u
      = gram h s r - gramW h w s - gramW h w r + meanSq h w := by
  have inner : ∀ t, ∑ u, ((if u = r then (1 : ℝ) else 0) - w u) * gram h t u = gram h t r - gramW h w t :=
    fun t => by
      simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
        ite_true, gramW]
  have hpt : ∀ t, ∑ u, ((if t = s then (1 : ℝ) else 0) - w t) * ((if u = r then 1 else 0) - w u) * gram h t u
      = ((if t = s then (1 : ℝ) else 0) - w t) * (gram h t r - gramW h w t) := fun t => by
    rw [← inner, Finset.mul_sum]
    exact Finset.sum_congr rfl fun u _ => by ring
  rw [Finset.sum_congr rfl fun t _ => hpt t]
  simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
    ite_true, mul_sub, sum_w_gram, ← meanSq_eq]
  ring

/-- **The linearised output's second moment on the executed op.** Queries `W_q h_t`, keys `W_k h_s` and values `W_v h_s`
    of one input sequence `h` (executed `linear`, factor 1), scores of query row `t0` by the executed `contract` with
    factor `c`, the executed causal softmax at base scores `s0` linearised by its executed Jacobian-vector product
    (`attend_softmax_hasDerivAt`). For `W_q ⊥ W_k`, `W_v ⊥ (W_q, W_k)`, entry covariances `δ σ² / d`
    (`W_q` across rows too), `E W_k = 0`: the linearised output coordinate `j` has
    `E o_j² = σv² (m + λ A)`, `λ = c² n σq² σk² C_{t0 t0}`, `w = causalSoftmaxRow t0 s0`, `A = linCoef h w`. -/
theorem attention_linearized_moment [IsProbabilityMeasure P] {T n m d : ℕ}
    (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ)
    (hqk : IndepFun Wq Wk P) (hv : IndepFun Wv (fun ω => (Wq ω, Wk ω)) P)
    (hq2 : ∀ i a, MemLp (fun ω => Wq ω i a) 2 P) (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 P)
    (σq σk σv : ℝ) (j : Fin m) (hv2 : ∀ a, MemLp (fun ω => Wv ω j a) 2 P)
    (hqcov : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b ∂P = if i = i' ∧ a = b then σq ^ 2 / d else 0)
    (hkcov : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b ∂P = if a = b then σk ^ 2 / d else 0)
    (hkmean : ∀ i a, ∫ ω, Wk ω i a ∂P = 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂P = if a = b then σv ^ 2 / d else 0)
    (h : Fin T → Fin d → ℝ) (c : ℝ) (s0 : Fin T → ℝ) (t0 : Fin T) :
    ∫ ω, (attend (causalSoftmaxRow t0 s0) (fun s => linear 1 (Wv ω) (h s) j)
        + attend (causalSoftmaxBackRow t0 s0
            (contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0))
          (fun s => linear 1 (Wv ω) (h s) j)) ^ 2 ∂P
      = σv ^ 2 * (meanSq h (causalSoftmaxRow t0 s0)
          + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0 * linCoef h (causalSoftmaxRow t0 s0)) := by
  set w := causalSoftmaxRow t0 s0
  set lam := c ^ 2 * n * σq ^ 2 * σk ^ 2 * gram h t0 t0
  set Z : Fin T → Ω → ℝ := fun s ω => scoreOf h t0 c (Wq ω, Wk ω) s
  have hZ : ∀ s ω, Z s ω = ∑ i, proj Wq i (h t0) ω * proj Wk i (h s) ω * c := fun s ω => by
    simp only [Z, scoreOf, proj, Finset.sum_mul]
  have hindqk : ∀ i i' (x x' y y' : Fin d → ℝ), IndepFun (fun ω => proj Wq i x ω * proj Wq i' x' ω)
      (fun ω => proj Wk i y ω * proj Wk i' y' ω) P := fun i i' x x' y y' =>
    hqk.comp (measurable_proj_mul i i' x x') (measurable_proj_mul i i' y y')
  -- the scores' first and second moments
  have hqk_int : ∀ s i, Integrable (fun ω => proj Wq i (h t0) ω * proj Wk i (h s) ω * c) P := fun s i =>
    ((memLp_proj (hq2 i) (h t0)).integrable_mul (memLp_proj (hk2 i) (h s))).mul_const c
  have hZint : ∀ s, Integrable (Z s) P := fun s => by
    have e : Z s = fun ω => ∑ i, proj Wq i (h t0) ω * proj Wk i (h s) ω * c := funext (hZ s)
    rw [e]
    exact integrable_finsetSum _ fun i _ => hqk_int s i
  have hkm : ∀ i (y : Fin d → ℝ), ∫ ω, proj Wk i y ω ∂P = 0 := fun i y => by
    unfold proj
    rw [integral_finsetSum _ fun a _ => ((hk2 i a).integrable one_le_two).mul_const _]
    exact Finset.sum_eq_zero fun a _ => by rw [integral_mul_const, hkmean, zero_mul]
  have hZmean : ∀ s, ∫ ω, Z s ω ∂P = 0 := fun s => by
    simp_rw [hZ]
    rw [integral_finsetSum _ fun i _ => hqk_int s i]
    refine Finset.sum_eq_zero fun i _ => ?_
    have hi : IndepFun (proj Wq i (h t0)) (proj Wk i (h s)) P :=
      hqk.comp (show Measurable fun M : Fin n → Fin d → ℝ => ∑ a, M i a * h t0 a by fun_prop)
        (show Measurable fun M : Fin n → Fin d → ℝ => ∑ a, M i a * h s a by fun_prop)
    rw [integral_mul_const, hi.integral_fun_mul_eq_mul_integral (memLp_proj (hq2 i) (h t0)).aestronglyMeasurable
      (memLp_proj (hk2 i) (h s)).aestronglyMeasurable, hkm, mul_zero, zero_mul]
  have hZZpt : ∀ s r ω, Z s ω * Z r ω = ∑ i, ∑ i', c ^ 2 *
      ((proj Wq i (h t0) ω * proj Wq i' (h t0) ω) * (proj Wk i (h s) ω * proj Wk i' (h r) ω)) := fun s r ω => by
    rw [hZ, hZ, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun i' _ => by ring
  have hterm_int : ∀ s r i i', Integrable (fun ω =>
      (proj Wq i (h t0) ω * proj Wq i' (h t0) ω) * (proj Wk i (h s) ω * proj Wk i' (h r) ω)) P :=
    fun s r i i' => (hindqk i i' _ _ _ _).integrable_mul
      ((memLp_proj (hq2 i) _).integrable_mul (memLp_proj (hq2 i') _))
      ((memLp_proj (hk2 i) _).integrable_mul (memLp_proj (hk2 i') _))
  have hZZint : ∀ s r, Integrable (fun ω => Z s ω * Z r ω) P := fun s r => by
    simp_rw [hZZpt]
    exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => (hterm_int s r i i').const_mul _
  have hq : ∀ i i', ∫ ω, proj Wq i (h t0) ω * proj Wq i' (h t0) ω ∂P
      = (if i = i' then σq ^ 2 / d else 0) * ∑ a, h t0 a * h t0 a := fun i i' =>
    integral_proj_mul_proj (hq2 i) (hq2 i') _
      (fun a b => by rw [hqcov]; by_cases hi : i = i' <;> by_cases ha : a = b <;> simp [hi, ha]) _ _
  have hZcov : ∀ s r, ∫ ω, Z s ω * Z r ω ∂P = lam * gram h s r := fun s r => by
    have hk : ∀ i, ∫ ω, proj Wk i (h s) ω * proj Wk i (h r) ω ∂P = σk ^ 2 / d * ∑ a, h s a * h r a := fun i =>
      integral_proj_mul_proj (hk2 i) (hk2 i) _ (hkcov i) _ _
    have hterm : ∀ i i', ∫ ω, c ^ 2 * ((proj Wq i (h t0) ω * proj Wq i' (h t0) ω) *
        (proj Wk i (h s) ω * proj Wk i' (h r) ω)) ∂P
          = if i = i' then c ^ 2 * (σq ^ 2 / d * ∑ a, h t0 a * h t0 a) *
            ∫ ω, proj Wk i (h s) ω * proj Wk i' (h r) ω ∂P else 0 := fun i i' => by
      rw [integral_const_mul, (hindqk i i' _ _ _ _).integral_fun_mul_eq_mul_integral
        ((memLp_proj (hq2 i) _).integrable_mul (memLp_proj (hq2 i') _)).aestronglyMeasurable
        ((memLp_proj (hk2 i) _).integrable_mul (memLp_proj (hk2 i') _)).aestronglyMeasurable, hq]
      split_ifs <;> ring
    simp_rw [hZZpt]
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => (hterm_int s r i i').const_mul _]
    rw [Finset.sum_congr rfl fun i _ => (integral_finsetSum _ fun i' _ => (hterm_int s r i i').const_mul _).trans
      (Finset.sum_congr rfl fun i' _ => hterm i i')]
    simp only [Finset.sum_ite_eq, Finset.mem_univ, ite_true, hk, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, lam, gram]
    ring
  -- the linearised weights' second moments
  set α : Fin T → Fin T → ℝ := fun s t => (if t = s then 1 else 0) - w t
  have hD : ∀ s ω, Z s ω - ∑ t, Z t ω * w t = ∑ t, α s t * Z t ω := fun s ω => centred_eq_sum w (Z · ω) s
  have hDint : ∀ s, Integrable (fun ω => ∑ t, α s t * Z t ω) P := fun s =>
    integrable_finsetSum _ fun t _ => (hZint t).const_mul _
  have hDmean : ∀ s, ∫ ω, ∑ t, α s t * Z t ω ∂P = 0 := fun s => by
    rw [integral_finsetSum _ fun t _ => (hZint t).const_mul _]
    exact Finset.sum_eq_zero fun t _ => by rw [integral_const_mul, hZmean, mul_zero]
  have hDD := fun s r => integral_bilin Z hZZint (fun t u => lam * gram h t u) hZcov (α s) (α r)
  have hLpt : ∀ s r ω, linWeight w (Z · ω) s * linWeight w (Z · ω) r
      = w s * w r * (1 + (∑ t, α s t * Z t ω) + (∑ t, α r t * Z t ω)
        + (∑ t, α s t * Z t ω) * (∑ u, α r u * Z u ω)) := fun s r ω => by
    simp only [linWeight, hD]
    ring
  have hLint : ∀ s r, Integrable (fun ω => linWeight w (Z · ω) s * linWeight w (Z · ω) r) P := fun s r => by
    simp_rw [hLpt]
    exact ((((integrable_const 1).add (hDint s)).add (hDint r)).add (hDD s r).1).const_mul _
  have hL : ∀ s r, ∫ ω, linWeight w (Z · ω) s * linWeight w (Z · ω) r ∂P
      = w s * w r * (1 + lam * (gram h s r - gramW h w s - gramW h w r + meanSq h w)) := fun s r => by
    have i1 : Integrable (fun ω => (1 : ℝ) + ∑ t, α s t * Z t ω) P := (integrable_const 1).add (hDint s)
    have i2 : Integrable (fun ω => (1 : ℝ) + ∑ t, α s t * Z t ω + ∑ t, α r t * Z t ω) P := i1.add (hDint r)
    simp_rw [hLpt]
    rw [integral_const_mul, integral_add i2 (hDD s r).1, integral_add i1 (hDint r),
      integral_add (integrable_const 1) (hDint s),
      hDmean, hDmean, (hDD s r).2, ← centred_quad h w s r]
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul, Finset.mul_sum, α]
    congr 1
    rw [add_zero, add_zero]
    exact congrArg _ (Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun u _ => by ring)
  -- the values
  set V : Fin T → Ω → ℝ := fun s => proj Wv j (h s)
  have hout : ∀ ω, (attend w (fun s => linear 1 (Wv ω) (h s) j)
      + attend (causalSoftmaxBackRow t0 s0
          (contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0))
        (fun s => linear 1 (Wv ω) (h s) j)) ^ 2
      = ∑ s, ∑ r, (V s ω * V r ω) * (linWeight w (Z · ω) s * linWeight w (Z · ω) r) := fun ω => by
    have hz : contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0 = (Z · ω) :=
      funext fun s => by simp [Z, scoreOf]
    rw [hz, attend_eq, attend_eq, ← Finset.sum_add_distrib, sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => ?_
    simp only [causalSoftmaxBackRow_apply, linWeight, linear_apply, mul_one, V, proj, w]
    ring
  have hindV : ∀ s r, IndepFun (fun ω => V s ω * V r ω)
      (fun ω => linWeight w (Z · ω) s * linWeight w (Z · ω) r) P := fun s r =>
    hv.comp (measurable_proj_mul j j (h s) (h r)) (measurable_linWeight_mul h t0 c w s r)
  have hVV : ∀ s r, Integrable (fun ω => V s ω * V r ω) P := fun s r =>
    (memLp_proj hv2 (h s)).integrable_mul (memLp_proj hv2 (h r))
  have hI : ∀ s r, Integrable (fun ω => (V s ω * V r ω) * (linWeight w (Z · ω) s * linWeight w (Z · ω) r)) P :=
    fun s r => (hindV s r).integrable_mul (hVV s r) (hLint s r)
  have hterm : ∀ s r, ∫ ω, (V s ω * V r ω) * (linWeight w (Z · ω) s * linWeight w (Z · ω) r) ∂P
      = σv ^ 2 * gram h s r * (w s * w r * (1 + lam * (gram h s r - gramW h w s - gramW h w r + meanSq h w))) :=
    fun s r => by
      rw [(hindV s r).integral_fun_mul_eq_mul_integral (hVV s r).aestronglyMeasurable
        (hLint s r).aestronglyMeasurable, hL]
      simp only [V]
      rw [integral_proj_mul_proj hv2 hv2 _ hvcov, gram]
      ring
  simp_rw [hout]
  rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => hI s r]
  rw [Finset.sum_congr rfl fun s _ => (integral_finsetSum _ fun r _ => hI s r).trans
    (Finset.sum_congr rfl fun r _ => hterm s r)]
  simp only [meanSq, linCoef, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => ?_
  ring

/-- **The linearised output is ≍ m + λP** (inputs of squared norm `d`, so `λ = c² n σq² σk²`):
    `σv² (m + λP)/(1 + 2λ) ≤ E o_j² ≤ σv² (m + λP)`, P = `gramQuad h w` = wᵀ(C∘C)w. -/
theorem attention_linearized_comparable [IsProbabilityMeasure P] {T n m d : ℕ}
    (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ)
    (hqk : IndepFun Wq Wk P) (hv : IndepFun Wv (fun ω => (Wq ω, Wk ω)) P)
    (hq2 : ∀ i a, MemLp (fun ω => Wq ω i a) 2 P) (hk2 : ∀ i a, MemLp (fun ω => Wk ω i a) 2 P)
    (σq σk σv : ℝ) (j : Fin m) (hv2 : ∀ a, MemLp (fun ω => Wv ω j a) 2 P)
    (hqcov : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b ∂P = if i = i' ∧ a = b then σq ^ 2 / d else 0)
    (hkcov : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b ∂P = if a = b then σk ^ 2 / d else 0)
    (hkmean : ∀ i a, ∫ ω, Wk ω i a ∂P = 0)
    (hvcov : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b ∂P = if a = b then σv ^ 2 / d else 0)
    (h : Fin T → Fin d → ℝ) (hd : 0 < d) (hx : ∀ s, ∑ a, h s a ^ 2 = d) (c : ℝ) (s0 : Fin T → ℝ)
    (t0 : Fin T) :
    σv ^ 2 * ((meanSq h (causalSoftmaxRow t0 s0) + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gramQuad h (causalSoftmaxRow t0 s0))
        / (1 + 2 * (c ^ 2 * n * σq ^ 2 * σk ^ 2))) ≤
      ∫ ω, (attend (causalSoftmaxRow t0 s0) (fun s => linear 1 (Wv ω) (h s) j)
        + attend (causalSoftmaxBackRow t0 s0
            (contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0))
          (fun s => linear 1 (Wv ω) (h s) j)) ^ 2 ∂P ∧
    ∫ ω, (attend (causalSoftmaxRow t0 s0) (fun s => linear 1 (Wv ω) (h s) j)
        + attend (causalSoftmaxBackRow t0 s0
            (contract c (fun t => linear 1 (Wq ω) (h t)) (fun s => linear 1 (Wk ω) (h s)) t0))
          (fun s => linear 1 (Wv ω) (h s) j)) ^ 2 ∂P ≤
      σv ^ 2 * (meanSq h (causalSoftmaxRow t0 s0) + c ^ 2 * n * σq ^ 2 * σk ^ 2 * gramQuad h (causalSoftmaxRow t0 s0)) := by
  have hg : gram h t0 t0 = 1 := by
    simp only [gram, ← sq, hx t0]
    exact div_self (Nat.cast_pos.2 hd).ne'
  rw [attention_linearized_moment Wq Wk Wv hqk hv hq2 hk2 σq σk σv j hv2 hqcov hkcov hkmean hvcov h c s0 t0, hg,
    mul_one]
  obtain ⟨hlo, hhi⟩ := linMoment_comparable (fun k => causalSoftmaxRow_nonneg t0 s0 k) (causalSoftmaxRow_sum t0 s0)
    hx (lam := c ^ 2 * n * σq ^ 2 * σk ^ 2) (by positivity)
  exact ⟨mul_le_mul_of_nonneg_left hlo (sq_nonneg σv), mul_le_mul_of_nonneg_left hhi (sq_nonneg σv)⟩

end TensorEngine.AttentionScale
