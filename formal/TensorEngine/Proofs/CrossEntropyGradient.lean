/- The cross-entropy gradient p - onehot(y) at any logit scale: when permuting the logits leaves the joint law of
   (logits, label) unchanged, E p_y = 1/V, so its l1 norm has mean 2 (V - 1)/V and its squared norm lies in
   [(V - 1)/V, 2 (V - 1)/V]. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.IntegrableOn
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.OpsReal.SinkhornFacts
import TensorEngine.Proofs.HyperFeedback.Sinkhorn

open MeasureTheory

namespace TensorEngine.Coefficients

variable {V : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- The softmax commutes with permuting its logits. -/
lemma softmaxRow_perm (s : Fin V → ℝ) (σ : Equiv.Perm (Fin V)) (j : Fin V) :
    Ops.softmaxRow (s ∘ σ) j = Ops.softmaxRow s (σ j) := by
  rw [HyperFeedback.softmaxRow_eq_exp_div, HyperFeedback.softmaxRow_eq_exp_div]
  simp only [Function.comp]
  rw [Equiv.sum_comp σ (fun i => Real.exp (s i))]

/-- `|p_i - [i = y]| = p_i + [i = y] (1 - 2 p_i)` and the same for its square, for `0 ≤ p_i ≤ 1`. -/
lemma gradient_entry {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (b : Prop) [Decidable b] :
    |p - if b then 1 else 0| = p + (if b then 1 - 2 * p else 0) ∧
      (p - if b then 1 else 0) ^ 2 = p ^ 2 + (if b then 1 - 2 * p else 0) := by
  split_ifs
  · exact ⟨by rw [abs_of_nonpos (by linarith)]; ring, by ring⟩
  · simp [abs_of_nonneg h0]

/-- Cauchy-Schwarz over the classes other than the label: `V (1 - p_y)^2 ≤ (V - 1) |p - onehot(y)|^2`. -/
lemma gradient_sq_lower {p : Fin V → ℝ} (h1 : ∑ i, p i = 1) (y : Fin V) :
    (V : ℝ) * (1 - p y) ^ 2 ≤ ((V : ℝ) - 1) * ∑ i, (p i - if i = y then 1 else 0) ^ 2 := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ y)] at h1 ⊢
  have he : ∀ i ∈ Finset.univ.erase y, (p i - if i = y then 1 else 0) ^ 2 = p i ^ 2 := fun i hi => by
    simp [Finset.ne_of_mem_erase hi]
  rw [Finset.sum_congr rfl he, ite_eq_left_iff.mpr fun h => absurd rfl h]
  have hcs := sq_sum_le_card_mul_sum_sq (s := Finset.univ.erase y) (f := p)
  rw [Finset.card_erase_of_mem (Finset.mem_univ y), Finset.card_univ, Fintype.card_fin,
    show ∑ i ∈ Finset.univ.erase y, p i = 1 - p y by linarith] at hcs
  push_cast [Nat.cast_sub (Nat.one_le_iff_ne_zero.mpr (Fin.pos y).ne')] at hcs
  nlinarith [hcs]

variable {s : Ω → Fin V → ℝ} {y : Ω → Fin V}

/-- Bounded measurable functions of (logits, label) are integrable. -/
lemma integrable_bounded {f : (Fin V → ℝ) × Fin V → ℝ} (hf : Measurable f) (hs : Measurable s)
    (hy : Measurable y) {C : ℝ} (hC : ∀ z, |f z| ≤ C) : Integrable (fun ω => f (s ω, y ω)) μ :=
  Integrable.of_bound (hf.comp (hs.prodMk hy)).aestronglyMeasurable C (ae_of_all _ fun _ => hC _)

/-- Under exchangeable logits given the label, the softmax mass on the label has mean 1/V. -/
theorem softmax_label_mean (hV : 0 < V) (hs : Measurable s) (hy : Measurable y)
    (hσ : ∀ σ : Equiv.Perm (Fin V), μ.map (fun ω => (s ω ∘ σ, y ω)) = μ.map (fun ω => (s ω, y ω))) :
    ∫ ω, Ops.softmaxRow (s ω) (y ω) ∂μ = 1 / V := by
  have hp := Ops.softmaxRow_prob hV
  have hm : ∀ j, Measurable fun x : Fin V → ℝ => Ops.softmaxRow x j :=
    fun j => Ops.measurable_softmaxRow measurable_id j
  -- the entry `[y = k] p_j` of the joint law
  let F : Fin V → Fin V → (Fin V → ℝ) × Fin V → ℝ := fun k j z =>
    if z.2 = k then Ops.softmaxRow z.1 j else 0
  have hF : ∀ k j, Measurable (F k j) := fun k j =>
    Measurable.ite (measurable_snd (measurableSet_singleton k)) ((hm j).comp measurable_fst) measurable_const
  have hFb : ∀ k j z, |F k j z| ≤ 1 := fun k j z => by
    simp only [F]
    split_ifs
    · rw [abs_of_nonneg ((hp z.1).1 j)]
      exact (Finset.single_le_sum (fun i _ => (hp z.1).1 i) (Finset.mem_univ j)).trans (hp z.1).2.le
    · simp
  have hint : ∀ k j, Integrable (fun ω => F k j (s ω, y ω)) μ := fun k j =>
    integrable_bounded (hF k j) hs hy (hFb k j)
  -- swapping j and k: E[[y = k] p_j] = E[[y = k] p_k]
  have hswap : ∀ k j, ∫ ω, F k j (s ω, y ω) ∂μ = ∫ ω, F k k (s ω, y ω) ∂μ := by
    intro k j
    have hmap := hσ (Equiv.swap j k)
    have hmeas : ∀ σ : Equiv.Perm (Fin V), Measurable fun ω => (s ω ∘ σ, y ω) := fun σ =>
      (measurable_pi_iff.mpr fun i => (measurable_pi_apply (σ i)).comp hs).prodMk hy
    have h1 := integral_map (μ := μ) (hmeas (Equiv.swap j k)).aemeasurable (hF k k).aestronglyMeasurable
    have h2 := integral_map (μ := μ) (hmeas (Equiv.refl _)).aemeasurable (hF k k).aestronglyMeasurable
    simp only [Equiv.coe_refl, Function.comp_id] at h2
    rw [hmap, h2] at h1
    rw [h1]
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    simp only [F, softmaxRow_perm, Equiv.swap_apply_right]
  -- summing over j: V E[[y = k] p_k] = P(y = k)
  have hk : ∀ k, (V : ℝ) * ∫ ω, F k k (s ω, y ω) ∂μ =
      ∫ ω, (if y ω = k then (1 : ℝ) else 0) ∂μ := by
    intro k
    have : ∑ j : Fin V, ∫ ω, F k j (s ω, y ω) ∂μ = ∫ ω, (if y ω = k then (1 : ℝ) else 0) ∂μ := by
      rw [← integral_finsetSum _ fun j _ => hint k j]
      refine integral_congr_ae (ae_of_all _ fun ω => ?_)
      simp only [F]
      split_ifs
      · exact (hp (s ω)).2
      · simp
    rw [← this, Finset.sum_congr rfl fun j _ => hswap k j]
    simp
  have hsum : ∫ ω, Ops.softmaxRow (s ω) (y ω) ∂μ = ∑ k : Fin V, ∫ ω, F k k (s ω, y ω) ∂μ := by
    rw [← integral_finsetSum _ fun k _ => hint k k]
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    simp [F]
  have hV' : (V : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hV.ne'
  have hone : ∑ k : Fin V, ∫ ω, (if y ω = k then (1 : ℝ) else 0) ∂μ = 1 := by
    have hI : ∀ k, Integrable (fun ω => if y ω = k then (1 : ℝ) else 0) μ := fun k =>
      integrable_bounded (f := fun z => if z.2 = k then (1 : ℝ) else 0)
        (Measurable.ite (measurable_snd (measurableSet_singleton k)) measurable_const measurable_const) hs hy
        (C := 1) (fun z => by split_ifs <;> simp)
    rw [← integral_finsetSum _ fun k _ => hI k]
    simp
  rw [hsum, ← mul_right_inj' hV', Finset.mul_sum, Finset.sum_congr rfl fun k _ => hk k, hone]
  field_simp

/-- The cross-entropy gradient `p - onehot(y)` under exchangeable logits given the label: its l1 norm has mean
    `2 (V - 1) / V`, its squared norm a mean in `[(V - 1) / V, 2 (V - 1) / V]`, its l2 norm a mean at least
    `sqrt ((V - 1) / V)`. -/
theorem cross_entropy_exchangeable (hV : 0 < V) (hs : Measurable s) (hy : Measurable y)
    (hσ : ∀ σ : Equiv.Perm (Fin V), μ.map (fun ω => (s ω ∘ σ, y ω)) = μ.map (fun ω => (s ω, y ω))) :
    ∫ ω, ∑ i, |Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0| ∂μ = 2 * ((V : ℝ) - 1) / V ∧
      ((V : ℝ) - 1) / V ≤ ∫ ω, ∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2 ∂μ ∧
      ∫ ω, ∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2 ∂μ ≤ 2 * ((V : ℝ) - 1) / V ∧
      Real.sqrt (((V : ℝ) - 1) / V) ≤
        ∫ ω, Real.sqrt (∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2) ∂μ := by
  have hp := Ops.softmaxRow_prob hV
  have hle : ∀ (x : Fin V → ℝ) i, Ops.softmaxRow x i ≤ 1 := fun x i =>
    (Finset.single_le_sum (fun j _ => (hp x).1 j) (Finset.mem_univ i)).trans (hp x).2.le
  have hmean := softmax_label_mean hV hs hy hσ
  have hpy : Measurable fun z : (Fin V → ℝ) × Fin V => Ops.softmaxRow z.1 z.2 :=
    measurable_from_prod_countable_left fun k => Ops.measurable_softmaxRow measurable_id k
  have hiy : Integrable (fun ω => Ops.softmaxRow (s ω) (y ω)) μ :=
    integrable_bounded hpy hs hy (C := 1) fun z => by rw [abs_of_nonneg ((hp z.1).1 z.2)]; exact hle _ _
  have hsq : Measurable fun x : Fin V → ℝ => ∑ i, Ops.softmaxRow x i ^ 2 :=
    Finset.measurable_sum _ fun i _ => (Ops.measurable_softmaxRow measurable_id i).pow_const 2
  have hiq : Integrable (fun ω => ∑ i, Ops.softmaxRow (s ω) i ^ 2) μ :=
    integrable_bounded (f := fun z => ∑ i, Ops.softmaxRow z.1 i ^ 2) (hsq.comp measurable_fst) hs hy (C := 1)
      fun z => by
        rw [abs_of_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _)]
        exact (Finset.sum_le_sum fun i _ => by nlinarith [(hp z.1).1 i, hle z.1 i]).trans (hp z.1).2.le
  -- pointwise: the l1 norm is 2 - 2 p_y, the squared norm sum p^2 + 1 - 2 p_y
  have habs : ∀ ω, ∑ i, |Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0| =
      2 - 2 * Ops.softmaxRow (s ω) (y ω) := fun ω => by
    simp only [fun i => (gradient_entry ((hp (s ω)).1 i) (hle (s ω) i) (i = y ω)).1, Finset.sum_add_distrib,
      (hp (s ω)).2, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring
  have hsq' : ∀ ω, ∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2 =
      ∑ i, Ops.softmaxRow (s ω) i ^ 2 + (1 - 2 * Ops.softmaxRow (s ω) (y ω)) := fun ω => by
    simp only [fun i => (gradient_entry ((hp (s ω)).1 i) (hle (s ω) i) (i = y ω)).2, Finset.sum_add_distrib,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have hV' : (0 : ℝ) < V := Nat.cast_pos.mpr hV
  -- 1/V ≤ sum p^2 ≤ 1 (Cauchy-Schwarz; p^2 ≤ p)
  have hlo : ∀ ω, 1 / (V : ℝ) ≤ ∑ i, Ops.softmaxRow (s ω) i ^ 2 := fun ω => by
    have hcs := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := Ops.softmaxRow (s ω))
    rw [(hp (s ω)).2, Finset.card_univ, Fintype.card_fin] at hcs
    rw [div_le_iff₀ hV']
    linarith
  have hhi : ∀ ω, ∑ i, Ops.softmaxRow (s ω) i ^ 2 ≤ 1 := fun ω =>
    (Finset.sum_le_sum fun i _ => by nlinarith [(hp (s ω)).1 i, hle (s ω) i]).trans (hp (s ω)).2.le
  have hrest : ∀ c : ℝ, ∫ ω, (c - 2 * Ops.softmaxRow (s ω) (y ω)) ∂μ = c - 2 / V := fun c => by
    rw [integral_sub (integrable_const c) (hiy.const_mul 2), integral_const, integral_const_mul, hmean]
    simp only [probReal_univ, smul_eq_mul, one_mul]
    ring
  have hint : ∫ ω, (∑ i, Ops.softmaxRow (s ω) i ^ 2 + (1 - 2 * Ops.softmaxRow (s ω) (y ω))) ∂μ =
      ∫ ω, ∑ i, Ops.softmaxRow (s ω) i ^ 2 ∂μ + (1 - 2 / V) := by
    have hr : Integrable (fun ω => 1 - 2 * Ops.softmaxRow (s ω) (y ω)) μ :=
      (integrable_const 1).sub (hiy.const_mul 2)
    rw [integral_add hiq hr, hrest]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [integral_congr_ae (ae_of_all _ habs), hrest]
    field_simp
  · rw [integral_congr_ae (ae_of_all _ hsq'), hint]
    have := integral_mono (integrable_const _) hiq hlo
    rw [integral_const] at this
    simp only [probReal_univ, smul_eq_mul, one_mul] at this
    have h1 : ((V : ℝ) - 1) / V = 1 / V + (1 - 2 / V) := by field_simp; ring
    linarith
  · rw [integral_congr_ae (ae_of_all _ hsq'), hint]
    have := integral_mono hiq (integrable_const _) hhi
    rw [integral_const] at this
    simp only [probReal_univ, smul_eq_mul, one_mul] at this
    have h1 : 2 * ((V : ℝ) - 1) / V = 1 + (1 - 2 / V) := by field_simp; ring
    linarith
  · -- sqrt |g|^2 ≥ c V / (V - 1) (1 - p_y), c = sqrt ((V - 1) / V), whose mean is c
    rcases Nat.lt_or_ge V 2 with h2 | h2
    · have hV1 : (V : ℝ) = 1 := by exact_mod_cast (by omega : V = 1)
      rw [hV1, sub_self, zero_div, Real.sqrt_zero]
      exact integral_nonneg fun ω => Real.sqrt_nonneg _
    have hV2 : (2 : ℝ) ≤ V := by exact_mod_cast h2
    set c := Real.sqrt (((V : ℝ) - 1) / V)
    have hc : c ^ 2 = ((V : ℝ) - 1) / V := Real.sq_sqrt (div_nonneg (by linarith) hV'.le)
    have hc0 : 0 ≤ c := Real.sqrt_nonneg _
    have hg : Measurable fun z : (Fin V → ℝ) × Fin V =>
        Real.sqrt (∑ i, (Ops.softmaxRow z.1 i - if i = z.2 then 1 else 0) ^ 2) :=
      (Finset.measurable_sum _ fun i _ => measurable_from_prod_countable_left fun k => by
        simpa using ((Ops.measurable_softmaxRow measurable_id i).sub
          (measurable_const (a := if i = k then (1 : ℝ) else 0))).pow_const 2).sqrt
    have hig : Integrable (fun ω => Real.sqrt
        (∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2)) μ :=
      integrable_bounded (f := fun z => Real.sqrt (∑ i, (Ops.softmaxRow z.1 i - if i = z.2 then 1 else 0) ^ 2))
        hg hs hy (C := 2) fun z => by
          rw [abs_of_nonneg (Real.sqrt_nonneg _), Real.sqrt_le_left (by norm_num)]
          have hq : ∑ i, Ops.softmaxRow z.1 i ^ 2 ≤ 1 :=
            (Finset.sum_le_sum fun i _ => by nlinarith [(hp z.1).1 i, hle z.1 i]).trans (hp z.1).2.le
          simp only [fun i => (gradient_entry ((hp z.1).1 i) (hle z.1 i) (i = z.2)).2, Finset.sum_add_distrib,
            Finset.sum_ite_eq', Finset.mem_univ, ite_true]
          linarith [(hp z.1).1 z.2]
    have hk : ((V : ℝ) - 1) ≠ 0 := by linarith
    have hpt : ∀ ω, c * (V / (V - 1)) * (1 - Ops.softmaxRow (s ω) (y ω)) ≤
        Real.sqrt (∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2) := fun ω => by
      have hq := gradient_sq_lower (hp (s ω)).2 (y ω)
      have h0 : 0 ≤ 1 - Ops.softmaxRow (s ω) (y ω) := by linarith [hle (s ω) (y ω)]
      apply Real.le_sqrt_of_sq_le
      rw [mul_pow, mul_pow, hc, div_pow]
      rw [div_mul_div_comm, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
      nlinarith [hq, sq_nonneg (1 - Ops.softmaxRow (s ω) (y ω))]
    have hl : Integrable (fun ω => c * (V / (V - 1)) * (1 - Ops.softmaxRow (s ω) (y ω))) μ :=
      ((integrable_const 1).sub hiy).const_mul _
    have hlint : ∫ ω, c * (V / (V - 1)) * (1 - Ops.softmaxRow (s ω) (y ω)) ∂μ = c := by
      rw [integral_const_mul, integral_sub (integrable_const 1) hiy, integral_const, hmean]
      simp only [probReal_univ, smul_eq_mul, one_mul]
      field_simp
    exact hlint ▸ integral_mono hl hig hpt

