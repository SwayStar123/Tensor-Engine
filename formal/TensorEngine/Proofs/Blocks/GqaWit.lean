/- Grouped-query attention at fixed head_dim: two query heads share one key head inside a block (group size g = 2, H = m
   groups), the rows of a block being iid N(0, 1) (the witness `attnWit` with its value slot read as the second query
   head's queries). The head-pair statistic (w_1 - 1/2)^2 (w_2 - 1/2)^2 has a deterministic limit (the block master
   theorem) that is STRICTLY larger than the product of the single-head limits: the two heads are uncorrelated in their
   scores but conditionally independent only GIVEN the shared keys, and the conditional mean of one head's statistic
   given the keys is not constant. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.FixedKV

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Defs

variable {dh : ℕ}

/-- The executed head weight of position 1 on key 0: queries (rows qa, qb) against the keys (rows 2, 3). -/
def gqaW (τ : ℝ) (qa qb : Fin 6) (r : Fin 6 → Fin dh → ℝ) : ℝ :=
  Ops.causalSoftmax (Ops.contract τ ![r qa, r qb] ![r 2, r 3]) 1 0

/-- How far the weight is from uniform, squared. -/
def gqaStat (τ : ℝ) (qa qb : Fin 6) (r : Fin 6 → Fin dh → ℝ) : ℝ := (gqaW τ qa qb r - 1 / 2) ^ 2

lemma gqaStat_attnTest (τ : ℝ) : gqaStat (dh := dh) τ 0 1 = attnTest dh τ := rfl

/-- One head as a function of its position-1 query q and the keys κ. -/
def headStat (dh : ℕ) (τ : ℝ) (q : Fin dh → ℝ) (κ : Fin 2 × Fin dh → ℝ) : ℝ :=
  (Ops.causalSoftmaxRow (1 : Fin 2) (fun k => (∑ c, q c * κ (k, c)) * τ) 0 - 1 / 2) ^ 2

/-- The shared keys of a flat block. -/
def keyOf (ξ : Fin (6 * dh) → ℝ) : Fin 2 × Fin dh → ℝ :=
  fun i => ξ (finProdFinEquiv (if i.1 = 0 then (2 : Fin 6) else 3, i.2))

/-- The row a of a flat block. -/
def qOf (a : Fin 6) (ξ : Fin (6 * dh) → ℝ) : Fin dh → ℝ := fun c => ξ (finProdFinEquiv (a, c))

lemma gqaStat_flat (τ : ℝ) (qa qb : Fin 6) (ξ : Fin (6 * dh) → ℝ) :
    blockFlat (gqaStat τ qa qb) ξ = headStat dh τ (qOf qb ξ) (keyOf ξ) := by
  unfold blockFlat gqaStat gqaW headStat qOf keyOf
  have h : Ops.contract τ ![fun c => ξ (finProdFinEquiv (qa, c)), fun c => ξ (finProdFinEquiv (qb, c))]
      ![fun c => ξ (finProdFinEquiv ((2 : Fin 6), c)), fun c => ξ (finProdFinEquiv ((3 : Fin 6), c))] 1
      = fun k : Fin 2 => (∑ c, ξ (finProdFinEquiv (qb, c)) * ξ (finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, c))) * τ := by
    funext k
    rw [Ops.contract_apply]
    fin_cases k <;> rfl
  simp only [Ops.causalSoftmax]
  rw [h]

lemma plx_gqaStat (τ : ℝ) (qa qb : Fin 6) : PLx (blockFlat (gqaStat (dh := dh) τ qa qb)) := by
  have hs : ∀ k : Fin 2, PLx (fun v : Fin (6 * dh) → ℝ =>
      (∑ c : Fin dh, v (finProdFinEquiv (qb, c)) * v (finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, c))) * τ) :=
    fun k => PLx.mul_const (PLx.sum _ fun c _ => (PLx.coord _).mul (PLx.coord _)) τ
  have hw := PLx.comp_lip (g := fun s : Fin 2 → ℝ => Ops.causalSoftmaxRow (1 : Fin 2) s 0)
    (s := fun k v => (∑ c : Fin dh, v (finProdFinEquiv (qb, c)) * v (finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, c))) * τ)
    2 (fun u u' => AttnNet.softmaxRow_lip 1 0 u' u) hs
  have h2 := (hw.add (PLx.const (-(1 / 2)))).mul (hw.add (PLx.const (-(1 / 2))))
  convert h2 using 2
  rename_i v
  rw [gqaStat_flat]
  unfold headStat qOf keyOf
  ring

end Defs


section Triple

variable (dh : ℕ)

/-- The coordinates of a flat block that make up (query of head 1 | query of head 2) and the shared keys. -/
def gIdx : ((Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh)) → Fin (6 * dh)
  | .inl (.inl c) => finProdFinEquiv ((1 : Fin 6), c)
  | .inl (.inr c) => finProdFinEquiv ((5 : Fin 6), c)
  | .inr (k, c) => finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, c)

lemma gIdx_injective : Function.Injective (gIdx dh) := by
  intro a b h
  rcases a with (c | c) | ⟨k, c⟩ <;> rcases b with (c' | c') | ⟨k', c'⟩ <;>
    simp only [gIdx, EmbeddingLike.apply_eq_iff_eq, Prod.mk.injEq] at h
  · rw [h.2]
  · exact absurd h.1 (by decide)
  · exact absurd h.1 (by split_ifs <;> decide)
  · exact absurd h.1 (by decide)
  · rw [h.2]
  · exact absurd h.1 (by split_ifs <;> decide)
  · exact absurd h.1 (by split_ifs <;> decide)
  · exact absurd h.1 (by split_ifs <;> decide)
  · obtain ⟨h1, h2⟩ := h
    have : k = k' := by
      fin_cases k <;> fin_cases k' <;> simp_all
    rw [this, h2]

/-- The flat block split into the pair of queries and the keys. -/
def tripleMap : (Fin (6 * dh) → ℝ) → ((Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ)) :=
  fun x => (fun a => x (gIdx dh (.inl a)), fun b => x (gIdx dh (.inr b)))

lemma tripleMap_law :
    (stdPi (6 * dh)).map (tripleMap dh) = (stdG (Fin dh ⊕ Fin dh)).prod (stdG (Fin 2 × Fin dh)) := by
  have h1 : MeasurePreserving (fun (x : Fin (6 * dh) → ℝ) i => x (gIdx dh i)) (stdPi (6 * dh))
      (stdG ((Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh))) :=
    ⟨measurable_pi_iff.2 fun i => measurable_pi_apply _, stdG_map_comp (gIdx_injective dh)⟩
  have h2 := measurePreserving_sumPiEquivProdPi (X := fun _ : (Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh) => ℝ)
    (fun _ => gaussianReal 0 1)
  have h3 := h2.comp h1
  exact h3.map_eq


/-- **Conditional independence given the keys.** Two statistics of the two heads' queries and the SHARED keys: the
    expectation of the product is the key-average of the product of the conditional means. -/
theorem int_pair (G1 G2 : (Fin dh → ℝ) → (Fin 2 × Fin dh → ℝ) → ℝ)
    (h1 : Continuous fun x : (Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => G1 x.1 x.2)
    (h2 : Continuous fun x : (Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => G2 x.1 x.2) {B : ℝ}
    (hb1 : ∀ q κ, |G1 q κ| ≤ B) (hb2 : ∀ q κ, |G2 q κ| ≤ B) :
    ∫ ξ, G1 (qOf 1 ξ) (keyOf ξ) * G2 (qOf 5 ξ) (keyOf ξ) ∂(stdPi (6 * dh))
      = ∫ κ, (∫ q, G1 q κ ∂(stdPi dh)) * (∫ q, G2 q κ ∂(stdPi dh)) ∂(stdG (Fin 2 × Fin dh)) := by
  set H : (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) → ℝ :=
    fun z => G1 (fun c => z.1 (.inl c)) z.2 * G2 (fun c => z.1 (.inr c)) z.2 with hH
  have c1 : Continuous fun z : (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => ((fun c => z.1 (.inl c)), z.2) :=
    (continuous_pi fun c => (continuous_apply _).comp continuous_fst).prodMk continuous_snd
  have c2 : Continuous fun z : (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => ((fun c => z.1 (.inr c)), z.2) :=
    (continuous_pi fun c => (continuous_apply _).comp continuous_fst).prodMk continuous_snd
  have hHc : Continuous H := (h1.comp c1).mul (h2.comp c2)
  have hTm : Measurable (tripleMap dh) :=
    (measurable_pi_iff.2 fun a => measurable_pi_apply _).prodMk (measurable_pi_iff.2 fun a => measurable_pi_apply _)
  have hint : ∫ ξ, G1 (qOf 1 ξ) (keyOf ξ) * G2 (qOf 5 ξ) (keyOf ξ) ∂(stdPi (6 * dh))
      = ∫ z, H z ∂((stdG (Fin dh ⊕ Fin dh)).prod (stdG (Fin 2 × Fin dh))) := by
    rw [← tripleMap_law dh, integral_map hTm.aemeasurable hHc.aestronglyMeasurable]
    rfl
  rw [hint]
  haveI : IsProbabilityMeasure (stdG (Fin dh ⊕ Fin dh)) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin dh)) := by unfold stdG; infer_instance
  have hHi : Integrable H ((stdG (Fin dh ⊕ Fin dh)).prod (stdG (Fin 2 × Fin dh))) :=
    Integrable.of_bound hHc.aestronglyMeasurable (B * B) (Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, hH]
      simp only
      rw [abs_mul]
      exact mul_le_mul (hb1 _ _) (hb2 _ _) (abs_nonneg _) ((abs_nonneg _).trans (hb1 0 0)))
  rw [integral_prod_symm _ hHi]
  refine integral_congr_ae (Eventually.of_forall fun κ => ?_)
  show ∫ p, H (p, κ) ∂(stdG (Fin dh ⊕ Fin dh)) = _
  have hsplit : MeasurePreserving (MeasurableEquiv.sumPiEquivProdPi (fun _ : Fin dh ⊕ Fin dh => ℝ))
      (stdG (Fin dh ⊕ Fin dh)) ((stdPi dh).prod (stdPi dh)) :=
    measurePreserving_sumPiEquivProdPi (X := fun _ : Fin dh ⊕ Fin dh => ℝ) (fun _ => gaussianReal 0 1)
  have hHk : Continuous fun y : (Fin dh → ℝ) × (Fin dh → ℝ) => G1 y.1 κ * G2 y.2 κ :=
    Continuous.mul (h1.comp (continuous_fst.prodMk continuous_const)) (h2.comp (continuous_snd.prodMk continuous_const))
  have e1 : ∫ p, H (p, κ) ∂(stdG (Fin dh ⊕ Fin dh))
      = ∫ y, G1 y.1 κ * G2 y.2 κ ∂((stdPi dh).prod (stdPi dh)) := by
    rw [← hsplit.map_eq, integral_map hsplit.measurable.aemeasurable hHk.aestronglyMeasurable]
    rfl
  rw [e1]
  exact integral_prod_mul (fun a => G1 a κ) (fun b => G2 b κ)

end Triple

section Cond

variable {dh : ℕ} (τ : ℝ)

lemma headStat_bound (q : Fin dh → ℝ) (κ : Fin 2 × Fin dh → ℝ) : |headStat dh τ q κ| ≤ 1 := by
  unfold headStat
  obtain ⟨h0, h1⟩ := softmax2_mem (fun k => (∑ c, q c * κ (k, c)) * τ)
  rw [abs_of_nonneg (sq_nonneg _)]
  nlinarith

lemma continuous_headStat : Continuous fun x : (Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => headStat dh τ x.1 x.2 := by
  unfold headStat
  refine Continuous.pow (Continuous.sub (continuous_softmax2.comp ?_) continuous_const) 2
  refine continuous_pi fun k => ?_
  refine Continuous.mul (continuous_finset_sum _ fun c _ => Continuous.mul ?_ ?_) continuous_const
  · exact (continuous_apply _).comp continuous_fst
  · exact (continuous_apply _).comp continuous_snd

/-- The conditional mean of one head's statistic given the shared keys. -/
def hq (dh : ℕ) (τ : ℝ) (κ : Fin 2 × Fin dh → ℝ) : ℝ := ∫ q, headStat dh τ q κ ∂(stdPi dh)

lemma continuous_hq : Continuous (hq dh τ) := by
  unfold hq
  refine continuous_of_dominated (bound := fun _ => (1 : ℝ)) (fun κ => ?_) (fun κ => ?_) (integrable_const _)
    (Eventually.of_forall fun q => ?_)
  · have h := (continuous_headStat (dh := dh) τ).comp (continuous_id.prodMk (continuous_const (y := κ)))
    exact h.aestronglyMeasurable
  · exact Eventually.of_forall fun q => by rw [Real.norm_eq_abs]; exact headStat_bound τ q κ
  · have h := (continuous_headStat (dh := dh) τ).comp ((continuous_const (y := q)).prodMk continuous_id)
    exact h

lemma hq_zero : hq dh τ 0 = 0 := by
  unfold hq
  have : ∀ q : Fin dh → ℝ, headStat dh τ q 0 = 0 := by
    intro q
    unfold headStat
    rw [softmax2]
    simp only [Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_mul, Real.exp_zero]
    norm_num
  simp [this]

lemma hq_pos (hdh : 2 ≤ dh) (hτ : τ ≠ 0) : 0 < hq dh τ (mqaK0 dh hdh) := by
  unfold hq
  have := openPos_stdPi dh
  have hc : Continuous fun q : Fin dh → ℝ => headStat dh τ q (mqaK0 dh hdh) :=
    (continuous_headStat (dh := dh) τ).comp (f := fun q : Fin dh → ℝ => (q, mqaK0 dh hdh))
      (continuous_id.prodMk continuous_const)
  have hi : Integrable (fun q : Fin dh → ℝ => headStat dh τ q (mqaK0 dh hdh)) (stdPi dh) :=
    (MemLp.of_bound (p := 2) hc.aestronglyMeasurable 1 (Eventually.of_forall fun q => by
      rw [Real.norm_eq_abs]; exact headStat_bound τ q _)).integrable (by norm_num)
  let q0 : Fin dh → ℝ := fun c => if (c : ℕ) = 0 then 1 else 0
  have hsc : ∀ k : Fin 2, (∑ c, q0 c * mqaK0 dh hdh (k, c)) = if k = 0 then 1 else 0 := by
    intro k
    rw [Finset.sum_eq_single (⟨0, by omega⟩ : Fin dh)]
    · fin_cases k <;> simp [q0, mqaK0]
    · intro c _ hc
      have : (c : ℕ) ≠ 0 := fun h => hc (Fin.ext h)
      simp [q0, mqaK0, this]
    · intro h
      exact absurd (Finset.mem_univ _) h
  have hne : headStat dh τ q0 (mqaK0 dh hdh) ≠ 0 := by
    unfold headStat
    rw [softmax2]
    simp only [hsc]
    simpa using probe_ne τ hτ
  exact integral_pos_of_integrable_nonneg_nonzero (μ := stdPi dh) (x := q0) hc hi
    (fun q => sq_nonneg _) hne

/-- The conditional mean given the keys is not a.e. constant (τ ≠ 0). -/
theorem hq_not_ae_const (hdh : 2 ≤ dh) (hτ : τ ≠ 0) : ¬ ∃ c : ℝ, ∀ᵐ κ ∂(stdG (Fin 2 × Fin dh)), hq dh τ κ = c := by
  rintro ⟨c, hc⟩
  haveI := openPos_stdG (Fin 2 × Fin dh)
  have h := (Continuous.ae_eq_iff_eq (stdG (Fin 2 × Fin dh)) (continuous_hq (dh := dh) τ)
    (continuous_const (y := c))).1 hc
  have h0 := congrFun h 0
  have h1 := congrFun h (mqaK0 dh hdh)
  rw [hq_zero] at h0
  have := hq_pos τ hdh hτ
  rw [h1, ← h0] at this
  exact lt_irrefl _ this

/-- **Strict positivity of the key covariance**: the key-average of (hq)² exceeds the squared key-average of hq. -/
theorem hq_sq_gt (hdh : 2 ≤ dh) (hτ : τ ≠ 0) :
    (∫ κ, hq dh τ κ ∂(stdG (Fin 2 × Fin dh))) ^ 2 < ∫ κ, hq dh τ κ * hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) := by
  haveI := openPos_stdG (Fin 2 × Fin dh)
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin dh)) := by unfold stdG; infer_instance
  set μ := stdG (Fin 2 × Fin dh)
  set mm := ∫ κ, hq dh τ κ ∂μ with hmm
  have hc : Continuous (hq dh τ) := continuous_hq τ
  have hb : ∀ κ, |hq dh τ κ| ≤ 1 := fun κ => by
    unfold hq
    have := norm_integral_le_of_norm_le_const (μ := stdPi dh) (f := fun q => headStat dh τ q κ) (C := 1)
      (Eventually.of_forall fun q => by rw [Real.norm_eq_abs]; exact headStat_bound τ q κ)
    simpa using this
  have hi1 : Integrable (hq dh τ) μ :=
    Integrable.of_bound hc.aestronglyMeasurable 1 (Eventually.of_forall fun κ => by rw [Real.norm_eq_abs]; exact hb κ)
  have hi2 : Integrable (fun κ => hq dh τ κ * hq dh τ κ) μ :=
    Integrable.of_bound (hc.mul hc).aestronglyMeasurable 1 (Eventually.of_forall fun κ => by
      rw [Real.norm_eq_abs, abs_mul]
      nlinarith [hb κ, abs_nonneg (hq dh τ κ)])
  have hsq : Continuous fun κ => (hq dh τ κ - mm) ^ 2 := (hc.sub continuous_const).pow 2
  have hi3 : Integrable (fun κ => (hq dh τ κ - mm) ^ 2) μ := by
    have : (fun κ => (hq dh τ κ - mm) ^ 2) = fun κ => hq dh τ κ * hq dh τ κ + (-2 * mm * hq dh τ κ + mm ^ 2) := by
      funext κ
      ring
    rw [this]
    have hi5 : Integrable (fun κ => -2 * mm * hq dh τ κ) μ := hi1.const_mul _
    exact hi2.add (hi5.add (integrable_const _))
  have hne : ∃ κ, (hq dh τ κ - mm) ^ 2 ≠ 0 := by
    by_contra hall
    push_neg at hall
    refine hq_not_ae_const τ hdh hτ ⟨mm, Eventually.of_forall fun κ => ?_⟩
    have h2 : hq dh τ κ - mm = 0 := (pow_eq_zero_iff (n := 2) (by norm_num)).1 (hall κ)
    exact sub_eq_zero.1 h2
  obtain ⟨x, hx⟩ := hne
  have hpos := integral_pos_of_integrable_nonneg_nonzero (μ := μ) (x := x) hsq hi3 (fun κ => sq_nonneg _) hx
  have hexp : ∫ κ, (hq dh τ κ - mm) ^ 2 ∂μ = (∫ κ, hq dh τ κ * hq dh τ κ ∂μ) - mm ^ 2 := by
    have : (fun κ => (hq dh τ κ - mm) ^ 2) = fun κ => hq dh τ κ * hq dh τ κ + (-2 * mm * hq dh τ κ + mm ^ 2) := by
      funext κ
      ring
    have hi5 : Integrable (fun κ => -2 * mm * hq dh τ κ) μ := hi1.const_mul _
    have hi4 : Integrable (fun κ => -2 * mm * hq dh τ κ + mm ^ 2) μ := hi5.add (integrable_const _)
    rw [this, integral_add hi2 hi4, integral_add hi5 (integrable_const _), integral_const_mul, ← hmm]
    simp
    ring
  linarith

end Cond

section Main

variable {dh : ℕ}

lemma gqa_int_first (τ : ℝ) :
    ∫ ξ, blockFlat (gqaStat (dh := dh) τ 0 1) ξ ∂(stdPi (6 * dh)) = ∫ κ, hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) := by
  have h := int_pair dh (headStat dh τ) (fun _ _ => 1) (continuous_headStat τ) continuous_const (B := 1)
    (headStat_bound τ) (fun _ _ => by simp)
  haveI : IsProbabilityMeasure (stdPi dh) := by unfold stdPi; infer_instance
  have hp : (stdPi dh).real Set.univ = 1 := by simp [Measure.real]
  simp only [mul_one, integral_const, hp, smul_eq_mul] at h
  simp_rw [gqaStat_flat]
  exact h

lemma gqa_int_second (τ : ℝ) :
    ∫ ξ, blockFlat (gqaStat (dh := dh) τ 4 5) ξ ∂(stdPi (6 * dh)) = ∫ κ, hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) := by
  have h := int_pair dh (fun _ _ => 1) (headStat dh τ) continuous_const (continuous_headStat τ) (B := 1)
    (fun _ _ => by simp) (headStat_bound τ)
  haveI : IsProbabilityMeasure (stdPi dh) := by unfold stdPi; infer_instance
  have hp : (stdPi dh).real Set.univ = 1 := by simp [Measure.real]
  simp only [one_mul, integral_const, hp, smul_eq_mul] at h
  simp_rw [gqaStat_flat]
  exact h

lemma gqa_int_pair (τ : ℝ) :
    ∫ ξ, blockFlat (fun r => gqaStat (dh := dh) τ 0 1 r * gqaStat τ 4 5 r) ξ ∂(stdPi (6 * dh))
      = ∫ κ, hq dh τ κ * hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) := by
  have h := int_pair dh (headStat dh τ) (headStat dh τ) (continuous_headStat τ) (continuous_headStat τ) (B := 1)
    (headStat_bound τ) (headStat_bound τ)
  have e : ∀ ξ : Fin (6 * dh) → ℝ, blockFlat (fun r => gqaStat (dh := dh) τ 0 1 r * gqaStat τ 4 5 r) ξ
      = headStat dh τ (qOf 1 ξ) (keyOf ξ) * headStat dh τ (qOf 5 ξ) (keyOf ξ) := by
    intro ξ
    have := gqaStat_flat τ 0 1 ξ
    have h2 := gqaStat_flat τ 4 5 ξ
    unfold blockFlat at this h2 ⊢
    show gqaStat τ 0 1 _ * gqaStat τ 4 5 _ = _
    rw [this, h2]
  simp_rw [e]
  exact h

/-- **GQA witness at fixed head_dim, group size 2.** In the block program `attnWit` (m groups, each block = iid rows) read
    as grouped-query attention (the two query heads of a group = the queries of rows (0, 1) and (4, 5), the SHARED keys =
    rows (2, 3)): the head-pair statistic (w_1 - 1/2)² (w_2 - 1/2)² has a deterministic limit (every pseudo-Lipschitz
    block statistic does, `block_master_free`), and for τ ≠ 0 this limit is STRICTLY larger than the product of the two
    single-head limits, so the heads of a group are not independent in the limit (the independent-heads prediction, as
    for multi-head attention with separate keys, is wrong). -/
theorem gqa_witness (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun m => denseLaw (attnWit dh hdh) m
      {Wd | ε ≤ |(∑ j, (gqaStat τ 0 1 (bvars (attnWit dh hdh) m Wd 6 j) * gqaStat τ 4 5 (bvars (attnWit dh hdh) m Wd 6 j))) / m
          - blockLimit (attnWit dh hdh) 6 (fun r => gqaStat τ 0 1 r * gqaStat τ 4 5 r)|}) atTop (𝓝 0)) ∧
    blockLimit (attnWit dh hdh) 6 (gqaStat τ 0 1) * blockLimit (attnWit dh hdh) 6 (gqaStat τ 4 5)
      < blockLimit (attnWit dh hdh) 6 (fun r => gqaStat τ 0 1 r * gqaStat τ 4 5 r) := by
  have hP : PLx (blockFlat (fun r => gqaStat (dh := dh) τ 0 1 r * gqaStat τ 4 5 r)) :=
    (plx_gqaStat τ 0 1).mul (plx_gqaStat τ 4 5)
  refine ⟨fun ε hε => block_master_free (attnWit dh hdh) (attnWit_blockPL dh hdh) (attnWit_momentFree dh hdh) 6 _ hP ε hε, ?_⟩
  rw [attnWit_blockLimit dh hdh _ (plx_gqaStat τ 0 1), attnWit_blockLimit dh hdh _ (plx_gqaStat τ 4 5),
    attnWit_blockLimit dh hdh _ hP, gqa_int_first, gqa_int_second, gqa_int_pair]
  rw [← sq]
  exact hq_sq_gt τ hdh hτ

end Main

end TensorEngine.Blocks
