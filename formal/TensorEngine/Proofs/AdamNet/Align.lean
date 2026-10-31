/- Adam's step-1 alignment (pure analysis).

   (1) Bias-corrected Adam of a constant gradient history g is g / (|g| + ε), whatever the number of steps: the
       shipped `AdamMlp.adS` of a frozen history equals its first step `adS₁ g`.
   (2) x · adS₁ x > 0 for x ≠ 0.
   (3) For two independent random vectors ξ ~ μ, ξ' ~ μ' and square-integrable L(ξ), R(ξ') ∈ ℝ^P with
       G = Σ_p L_p(ξ) R_p(ξ'):  E[adS₁(G) G] > 0 ↔ E[G²] > 0 ↔ Σ_pq E[L_p L_q] E[R_p R_q] > 0, and then the own-update
       vector D(ξ) = E_ξ'[adS₁(G) R(ξ')] satisfies E[⟨L, D⟩] = E[adS₁(G) G] > 0, so D is not a.e. zero.
   The laws are arbitrary probability spaces (the limit laws `stdPi k` are the instances). -/
import Mathlib.MeasureTheory.Integral.Prod
import TensorEngine.Proofs.Programs.Adam.Defs

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

/-! ### Adam's update of a constant history -/

/-- Adam's step-1 update of the single gradient x. -/
abbrev adS₁ (c : AdamMlp.Cfg) (x : ℝ) : ℝ := AdamMlp.adS c fun _ : Fin 1 => x

/-- The Adam hyperparameters of the alignment lemmas: β ∈ [0, 1), ε > 0. -/
structure StepReg (c : AdamMlp.Cfg) : Prop where
  β₁_nonneg : 0 ≤ c.β₁
  β₁_lt : c.β₁ < 1
  β₂_nonneg : 0 ≤ c.β₂
  β₂_lt : c.β₂ < 1
  ε_pos : 0 < c.ε

lemma ema_const (β : ℝ) (n : ℕ) (g : ℝ) : AdamMlp.ema β (fun _ : Fin n => g) = (1 - β ^ n) * g := by
  unfold AdamMlp.ema
  rw [← Finset.sum_mul, Fin.sum_univ_eq_sum_range (fun r => (1 - β) * β ^ (n - 1 - r)) n,
    Finset.sum_range_reflect (fun j => (1 - β) * β ^ j) n, ← Finset.mul_sum, mul_neg_geom_sum]

/-- **Adam of a constant history is its first step**: g/(|g| + ε) after any number t + 1 of equal gradients. -/
lemma adS_const_hist (c : AdamMlp.Cfg) (h : StepReg c) (t : ℕ) (g : ℝ) :
    AdamMlp.adS c (fun _ : Fin (t + 1) => g) = g / (|g| + c.ε) := by
  have h1 : 1 - c.β₁ ^ (t + 1) ≠ 0 := (sub_pos.2 (pow_lt_one₀ h.β₁_nonneg h.β₁_lt t.succ_ne_zero)).ne'
  have h2 : 1 - c.β₂ ^ (t + 1) ≠ 0 := (sub_pos.2 (pow_lt_one₀ h.β₂_nonneg h.β₂_lt t.succ_ne_zero)).ne'
  unfold AdamMlp.adS Training.adamUpd
  rw [ema_const c.β₁, show AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => g * g) = (1 - c.β₂ ^ (t + 1)) * (g * g) from
    ema_const c.β₂ (t + 1) (g * g), mul_div_cancel_left₀ _ h1, mul_div_cancel_left₀ _ h2,
    Real.sqrt_mul_self_eq_abs]

lemma adS₁_eq (c : AdamMlp.Cfg) (h : StepReg c) (x : ℝ) : adS₁ c x = x / (|x| + c.ε) :=
  adS_const_hist c h 0 x

lemma abs_adS₁_le (c : AdamMlp.Cfg) (h : StepReg c) (x : ℝ) : |adS₁ c x| ≤ 1 := by
  have hp : 0 < |x| + c.ε := add_pos_of_nonneg_of_pos (abs_nonneg x) h.ε_pos
  rw [adS₁_eq c h, abs_div, abs_of_pos hp, div_le_one hp]
  exact le_add_of_nonneg_right h.ε_pos.le

lemma continuous_adS₁ (c : AdamMlp.Cfg) (h : StepReg c) : Continuous (adS₁ c) := by
  have e : adS₁ c = fun x => x / (|x| + c.ε) := funext (adS₁_eq c h)
  rw [e]
  exact continuous_id.div (continuous_abs.add continuous_const) fun x =>
    (add_pos_of_nonneg_of_pos (abs_nonneg x) h.ε_pos).ne'

/-- **Adam's first step moves with the sign of the gradient**: x · adS₁ x > 0 for x ≠ 0. -/
lemma mul_adS₁_pos (c : AdamMlp.Cfg) (h : StepReg c) {x : ℝ} (hx : x ≠ 0) : 0 < x * adS₁ c x := by
  rw [adS₁_eq c h, mul_div_assoc', div_pos_iff_of_pos_right (add_pos_of_nonneg_of_pos (abs_nonneg x) h.ε_pos)]
  exact mul_self_pos.2 hx

lemma mul_adS₁_nonneg (c : AdamMlp.Cfg) (h : StepReg c) (x : ℝ) : 0 ≤ x * adS₁ c x := by
  rcases eq_or_ne x 0 with rfl | hx
  · rw [zero_mul]
  · exact (mul_adS₁_pos c h hx).le

lemma mul_adS₁_eq_zero_iff (c : AdamMlp.Cfg) (h : StepReg c) {x : ℝ} : x * adS₁ c x = 0 ↔ x = 0 := by
  refine ⟨fun h0 => by_contra fun hx => (mul_adS₁_pos c h hx).ne' h0, fun hx => by rw [hx, zero_mul]⟩

/-! ### The alignment identity on a product of two probability spaces -/

section Align

variable {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {P : ℕ}

/-- A measurable vector of square-integrable coordinates. -/
structure L2Vec (μ : Measure α) (L : α → Fin P → ℝ) : Prop where
  meas : Measurable L
  memLp : ∀ p, MemLp (fun ξ => L ξ p) 2 μ

/-- G(ξ, ξ') = Σ_p L_p(ξ) R_p(ξ'). -/
def pairing (L : α → Fin P → ℝ) (R : β → Fin P → ℝ) (z : α × β) : ℝ := ∑ p, L z.1 p * R z.2 p

/-- The own-update vector D(ξ) = E_ξ'[adS₁(G(ξ, ξ')) R(ξ')]. -/
def ownVec (c : AdamMlp.Cfg) (μ' : Measure β) (L : α → Fin P → ℝ) (R : β → Fin P → ℝ) (ξ : α) : Fin P → ℝ :=
  fun p => ∫ ξ', adS₁ c (pairing L R (ξ, ξ')) * R ξ' p ∂μ'

variable {μ : Measure α} {μ' : Measure β} [IsProbabilityMeasure μ] [IsProbabilityMeasure μ']
  {L : α → Fin P → ℝ} {R : β → Fin P → ℝ}

lemma L2Vec.integrable (hL : L2Vec μ L) (p : Fin P) : Integrable (fun ξ => L ξ p) μ :=
  (hL.memLp p).integrable one_le_two

omit [IsProbabilityMeasure μ] in
lemma L2Vec.integrable_mul (hL : L2Vec μ L) (p q : Fin P) : Integrable (fun ξ => L ξ p * L ξ q) μ :=
  (hL.memLp p).integrable_mul (hL.memLp q)

omit [IsProbabilityMeasure μ] in
lemma L2Vec.measurable_coord (hL : L2Vec μ L) (p : Fin P) : Measurable fun ξ => L ξ p :=
  (measurable_pi_apply p).comp hL.meas

omit [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'] in
lemma measurable_pairing (hL : L2Vec μ L) (hR : L2Vec μ' R) : Measurable (pairing L R) :=
  Finset.measurable_sum _ fun p _ =>
    ((hL.measurable_coord p).comp measurable_fst).mul ((hR.measurable_coord p).comp measurable_snd)

lemma integrable_pairing (hL : L2Vec μ L) (hR : L2Vec μ' R) : Integrable (pairing L R) (μ.prod μ') :=
  integrable_finsetSum _ fun p _ => (hL.integrable p).mul_prod (hR.integrable p)

omit [MeasurableSpace α] [MeasurableSpace β] in
lemma pairing_sq (z : α × β) :
    pairing L R z ^ 2 = ∑ p, ∑ q, (L z.1 p * L z.1 q) * (R z.2 p * R z.2 q) := by
  rw [sq, pairing, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by ring

omit [IsProbabilityMeasure μ] in
lemma integrable_pairing_sq (hL : L2Vec μ L) (hR : L2Vec μ' R) :
    Integrable (fun z => pairing L R z ^ 2) (μ.prod μ') := by
  simp_rw [pairing_sq]
  exact integrable_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ =>
    (hL.integrable_mul p q).mul_prod (hR.integrable_mul p q)

/-- **E[G²] = Σ_pq E[L_p L_q] E[R_p R_q]** (Fubini on the product of the two laws). -/
lemma integral_pairing_sq (hL : L2Vec μ L) (hR : L2Vec μ' R) :
    ∫ z, pairing L R z ^ 2 ∂μ.prod μ' = ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ', R ξ' p * R ξ' q ∂μ' := by
  simp_rw [pairing_sq]
  rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ =>
    (hL.integrable_mul p q).mul_prod (hR.integrable_mul p q)]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [integral_finsetSum _ fun q _ => (hL.integrable_mul p q).mul_prod (hR.integrable_mul p q)]
  exact Finset.sum_congr rfl fun q _ => integral_prod_mul (fun ξ => L ξ p * L ξ q) fun ξ' => R ξ' p * R ξ' q

variable {c : AdamMlp.Cfg}

lemma integrable_adS₁_mul (h : StepReg c) {γ : Type*} [MeasurableSpace γ] {ν : Measure γ} {G f : γ → ℝ}
    (hG : Measurable G) (hf : Integrable f ν) : Integrable (fun x => adS₁ c (G x) * f x) ν :=
  hf.bdd_mul ((continuous_adS₁ c h).measurable.comp hG).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => by simpa using abs_adS₁_le c h (G x))

/-- **E[adS₁(G) G] > 0 ↔ E[G²] > 0**: both say that G is not a.e. zero. -/
theorem integral_adS₁_mul_pairing_pos_iff (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R) :
    0 < ∫ z, adS₁ c (pairing L R z) * pairing L R z ∂μ.prod μ' ↔ 0 < ∫ z, pairing L R z ^ 2 ∂μ.prod μ' := by
  have hG := measurable_pairing hL hR
  have hsq : 0 ≤ fun z : α × β => pairing L R z ^ 2 := fun z => sq_nonneg _
  have hge : 0 ≤ fun z : α × β => adS₁ c (pairing L R z) * pairing L R z := fun z =>
    (mul_comm (pairing L R z) _ ▸ mul_adS₁_nonneg c h (pairing L R z) :)
  rw [integral_pos_iff_support_of_nonneg hge (integrable_adS₁_mul h hG (integrable_pairing hL hR)),
    integral_pos_iff_support_of_nonneg hsq (integrable_pairing_sq hL hR)]
  have e : Function.support (fun z : α × β => adS₁ c (pairing L R z) * pairing L R z)
      = Function.support fun z : α × β => pairing L R z ^ 2 := by
    ext z
    simp only [Function.mem_support, ne_eq, pow_eq_zero_iff two_ne_zero, mul_comm (adS₁ c _)]
    exact not_congr (mul_adS₁_eq_zero_iff c h)
  rw [e]

/-- **Positivity criterion** Σ_pq E[L_p L_q] E[R_p R_q] > 0 for E[adS₁(G) G] > 0. -/
theorem integral_adS₁_mul_pairing_pos_iff_gram (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R) :
    0 < ∫ z, adS₁ c (pairing L R z) * pairing L R z ∂μ.prod μ' ↔
      0 < ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ', R ξ' p * R ξ' q ∂μ' := by
  rw [integral_adS₁_mul_pairing_pos_iff h hL hR, integral_pairing_sq hL hR]

/-! ### The own-update vector -/

omit [IsProbabilityMeasure μ] in
lemma integrable_ownVec_integrand (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R) (ξ : α) (p : Fin P) :
    Integrable (fun ξ' => adS₁ c (pairing L R (ξ, ξ')) * R ξ' p) μ' :=
  integrable_adS₁_mul h (G := fun ξ' => pairing L R (ξ, ξ'))
    (measurable_pairing hL hR |>.comp measurable_prodMk_left) (hR.integrable p)

/-- **E[⟨L, D⟩] = E[adS₁(G) G]**: the own-update vector aligns with L exactly as much as adS₁(G) with G. -/
theorem integral_dot_ownVec (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R) :
    ∫ ξ, ∑ p, L ξ p * ownVec c μ' L R ξ p ∂μ = ∫ z, adS₁ c (pairing L R z) * pairing L R z ∂μ.prod μ' := by
  rw [integral_prod _ (integrable_adS₁_mul h (measurable_pairing hL hR) (integrable_pairing hL hR))]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [ownVec]
  simp_rw [← integral_const_mul]
  rw [← integral_finsetSum _ fun p _ => (integrable_ownVec_integrand h hL hR ξ p).const_mul _]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ' => ?_)
  simp only [pairing, Finset.mul_sum]
  exact Finset.sum_congr rfl fun p _ => by ring

omit [IsProbabilityMeasure μ] in
lemma measurable_ownVec (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R) (p : Fin P) :
    Measurable fun ξ => ownVec c μ' L R ξ p := by
  have hf : Measurable fun z : α × β => adS₁ c (pairing L R z) * R z.2 p :=
    ((continuous_adS₁ c h).measurable.comp (measurable_pairing hL hR)).mul
      ((hR.measurable_coord p).comp measurable_snd)
  exact (hf.stronglyMeasurable.integral_prod_right' (ν := μ')).measurable

omit [MeasurableSpace α] in
lemma abs_ownVec_le (h : StepReg c) (hR : L2Vec μ' R) (ξ : α) (p : Fin P) :
    |ownVec c μ' L R ξ p| ≤ ∫ ξ', |R ξ' p| ∂μ' := by
  refine (abs_integral_le_integral_abs).trans (integral_mono_of_nonneg
    (Filter.Eventually.of_forall fun _ => abs_nonneg _) (hR.integrable p).abs
    (Filter.Eventually.of_forall fun ξ' => ?_))
  change |adS₁ c (pairing L R (ξ, ξ')) * R ξ' p| ≤ |R ξ' p|
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) (abs_adS₁_le c h _)

/-- **The own-update vector is not a.e. zero** whenever Σ_pq E[L_p L_q] E[R_p R_q] > 0. -/
theorem ownVec_not_ae_zero (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R)
    (hpos : 0 < ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ', R ξ' p * R ξ' q ∂μ') :
    ¬ ∀ᵐ ξ ∂μ, ownVec c μ' L R ξ = 0 := by
  intro h0
  have := integral_dot_ownVec h hL hR
  rw [integral_congr_ae (g := fun _ => (0 : ℝ)) (h0.mono fun ξ hξ => by simp [hξ])] at this
  have hp := (integral_adS₁_mul_pairing_pos_iff_gram h hL hR).2 hpos
  rw [← this, integral_zero] at hp
  exact lt_irrefl _ hp

/-- **∫ ‖D‖² > 0**: the own-update vector has positive second moment. -/
theorem integral_ownVec_sq_pos (h : StepReg c) (hL : L2Vec μ L) (hR : L2Vec μ' R)
    (hpos : 0 < ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ', R ξ' p * R ξ' q ∂μ') :
    0 < ∫ ξ, ∑ p, ownVec c μ' L R ξ p ^ 2 ∂μ := by
  have hint : Integrable (fun ξ => ∑ p, ownVec c μ' L R ξ p ^ 2) μ := by
    refine integrable_finsetSum _ fun p _ => ?_
    refine Integrable.of_bound ((measurable_ownVec h hL hR p).pow_const 2).aestronglyMeasurable
      ((∫ ξ', |R ξ' p| ∂μ') ^ 2) (Filter.Eventually.of_forall fun ξ => ?_)
    rw [Real.norm_eq_abs, abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_ownVec_le h hR ξ p) 2
  rw [integral_pos_iff_support_of_nonneg (fun ξ => sum_nonneg fun p _ => sq_nonneg _) hint,
    pos_iff_ne_zero]
  intro h0
  refine ownVec_not_ae_zero h hL hR hpos ?_
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 h0] with ξ hξ
  have hs : ∑ p, ownVec c μ' L R ξ p ^ 2 = 0 := by simpa [Function.mem_support] using hξ
  funext p
  exact pow_eq_zero_iff two_ne_zero |>.1
    ((sum_eq_zero_iff_of_nonneg fun p _ => sq_nonneg _).1 hs p (mem_univ p))

end Align

end TensorEngine.Programs.AdamNet
