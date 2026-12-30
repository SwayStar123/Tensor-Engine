import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.BorelFeedback.C1
import TensorEngine.Proofs.BorelFeedback.G4
import TensorEngine.Proofs.BorelFeedback.ProgramResampling

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- A discontinuous input scale breaks convergence of the second moment. -/
def c1b : Program 2 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + (if x.2 ⟨0,h⟩ ≠ 0 then 1 else 0) else 1

/-- A discontinuous scalar map separates empirical and population scalars. -/
def c1c : Program 2 2 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun j => if h : 0 < j.val then .map (fun t => if t ⟨0,h⟩ ≠ 0 then 1 else 0)
    else .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + x.2 ⟨1,h⟩ else 1

private lemma first_pop_probability {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1) :
    IsProbabilityMeasure (P.pop 1).law := by
  rw [first_pop_constant_law P h0]
  exact Programs.Measurable.isProbabilityMeasure_limLaw (fun _ => measurable_const) 1

private lemma fresh_second_empty {M L : ℕ} (P : Program M L)
    (hne : cls P.mat P.tr 0 ≠ cls P.mat P.tr 1) : P.same 1 = ∅ := by
  ext j
  unfold Program.same
  rw [Programs.Measurable.mem_retained_iff]
  constructor
  · rintro ⟨hj, hjc, _⟩
    have hj0 : j = 0 := by omega
    subst j
    exact (hne hjc).elim
  · simp

private lemma fresh_const_pivot {M L : ℕ} (P : Program M L) (k : ℕ)
    (hμ : IsProbabilityMeasure (P.pop k).law) (hS : P.same k = ∅)
    (hF : ∀ u, P.freeze k u = 1) : P.pivot k = 1 := by
  letI := hμ
  have hr (u : Row k) : Programs.Measurable.resStar P.mat P.tr 1 P.freeze (P.pop k).law u = 1 := by
    change inp 1 P.freeze k k u - ∑ j ∈ P.same k, P.coef k j * inp 1 P.freeze k j u = 1
    simp only [hS, Finset.sum_empty, sub_zero, inp, dite_eq_left le_rfl, Pi.one_apply, one_mul, hF]
  simp [Program.pivot, Programs.Measurable.qStar, hr]

private lemma c1c_theta_one : (c1c.pop 1).θ = 0 := by
  have h₀ : (c1c.pop 1).θ 0 = 0 := by
    rw [population_instruction (P := c1c) 0 (k := 1) rfl]
    change (∫ u, (GenX.restrRow (le_rfl : 1 ≤ 1) u) 0 ∂(c1c.pop 1).law) = 0
    exact first_pop_mean c1c rfl
  have h₁ : (c1c.pop 1).θ 1 = 0 := by
    rw [population_instruction (P := c1c) 1 (k := 1) rfl]
    change (if (c1c.pop 1).θ 0 ≠ 0 then (1:ℝ) else 0) = 0
    simp [h₀]
  funext j
  fin_cases j <;> assumption

private lemma c1c_eval_first {n : ℕ} (G : Fin n → Row 2) :
    c1c.evalScalars G 0 = avg fun i => G i 0 := by
  rw [evalScalars_instruction (P := c1c) G 0 (by decide)]
  rfl

private lemma column_square_rate {M : ℕ} (w : Fin M) {ε : ℝ} (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n {W | ε ≤
      |avg (fun i => ((1 / Real.sqrt n) * ∑ j, W (w,i,j))^2) - 1|} := by
  let φ (k : ℕ) (_ : Row k) := (1:ℝ)
  let ψ (u : Row 1) := u 0 ^ 2
  have hm : Measurable ψ := (measurable_pi_apply 0).pow_const 2
  have hψ : Programs.Measurable.PolyBounded ψ := by
    refine ⟨1, 2, fun u => ?_⟩
    dsimp [ψ]
    rw [abs_of_nonneg (sq_nonneg _), one_mul, ← sq_abs]
    have hu : |u 0| ≤ ‖u‖ := by
      simpa only [Real.norm_eq_abs] using norm_le_pi_norm u (0 : Fin 1)
    exact pow_le_pow_left₀ (abs_nonneg _) (hu.trans (le_add_of_nonneg_left zero_le_one)) _
  have hc : (∫ u, ψ u ∂Programs.Measurable.limLaw (fun _ => w) (fun _ => false) 1 φ 1 1) = 1 := by
    rw [Programs.Measurable.integral_limLaw_one (fun _ => measurable_const) (by simp [φ]) hm]
    exact integral_sq_std
  have hr := Programs.Measurable.netsor_measurable_master_rate
    (mat := fun _ => w) (tr := fun _ => false) (σ := 1) (φ := φ)
    (fun _ => measurable_const) (fun _ => Programs.Measurable.PolyBounded.const 1) hm hψ hε
  rw [hc] at hr
  have he (n : ℕ) (W : Idx M n → ℝ) (i : Fin n) :
      ψ (gvarsT (fun _ => w) (fun _ => false) 1 φ n 1 W i) =
        ((1 / Real.sqrt n) * ∑ j, W (w,i,j))^2 := by
    change (gvarsT (fun _ => w) (fun _ => false) 1 φ n 1 W i (Fin.last 0))^2 = _
    simp only [gvarsT, Fin.snoc_last, Bool.false_eq_true, ite_false, Pi.one_apply, φ, Ops.linear_apply, blk, mul_comm]
    simp only [one_mul]
  simpa only [he, Programs.Measurable.winAvg, Fin.isLt, ite_true, div_eq_inv_mul] using hr

private lemma c1b_standing : Standing c1b 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k _
    simp only [c1b]
    split_ifs
    · exact (Measurable.ite ((measurableSet_eq_fun ((measurable_pi_apply _).comp measurable_snd)
        measurable_const).compl) measurable_const measurable_const).const_add 1
    · exact measurable_const
  · intro k _
    unfold Program.freeze Program.input
    simp only [c1b]
    split_ifs <;> exact Programs.Measurable.PolyBounded.const _
  · intro j
    change 1 ≤ 2
    decide
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧
      Programs.Measurable.PolyBounded (fun u : Row 1 => u 0)
    refine ⟨(measurable_pi_apply _).comp measurable_fst, 1, 1, fun u => ?_⟩
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)

private lemma c1b_theta_one : (c1b.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := c1b) j (k := 1) rfl]
  change (∫ u, (GenX.restrRow (le_rfl : 1 ≤ 1) u) 0 ∂(c1b.pop 1).law) = _
  exact first_pop_mean c1b rfl

private lemma c1b_frozen_one (u : Row 1) : c1b.freeze 1 u = 1 := by
  unfold Program.freeze
  rw [c1b_theta_one]
  change 1 + (if (0 : ℝ) ≠ 0 then 1 else 0) = 1
  simp

private lemma fresh_second_square {M L : ℕ} {P : Program M L}
    (h : Standing P 2) (q : P.pivot 1 = 1)
    (hs : P.same 1 = ∅)
    (ho : Programs.Measurable.retained P.mat P.tr 1 P.freeze (P.pop 1).law
        (oppClass P.mat P.tr 1) = ∅) :
    (∫ u : Row 2, u 1 ^ 2 ∂(P.pop 2).law) = 1 := by
  let ν := (P.pop 1).law
  let F : Row 1 × ℝ → Row 2 := fun x => Fin.snoc x.1 x.2
  have hF : Measurable F := Programs.Measurable.measurable_snoc 1
  have hstep : Programs.Measurable.stepRow P.mat P.tr 1 P.freeze 1 ν = F := by
    funext x
    change Fin.snoc x.1 (Programs.Measurable.meanStar P.mat P.tr 1 P.freeze 1 ν x.1 +
      Real.sqrt (P.pivot 1) * x.2) = F x
    unfold Programs.Measurable.meanStar
    change Fin.snoc (α := fun _ : Fin 2 => ℝ) x.1 ((∑ j ∈ P.same 1, _) + (∑ j ∈
      Programs.Measurable.retained P.mat P.tr 1 P.freeze ν (oppClass P.mat P.tr 1), _) +
      Real.sqrt (P.pivot 1) * x.2) = _
    simp [q, hs, ho, ν, F]
  have hlaw : (P.pop 2).law = (ν.prod (gaussianReal 0 1)).map F := by
    rw [pop_eq_frozen _ 2]
    change (((Programs.Measurable.limLaw P.mat P.tr 1 P.freeze 1 1).prod (gaussianReal 0 1)).map _) = _
    rw [← pop_eq_frozen P 1, hstep]
  rw [hlaw, integral_map hF.aemeasurable (((measurable_pi_apply (1 : Fin 2)).pow_const 2).aestronglyMeasurable)]
  have hcomp (x : Row 1 × ℝ) : F x 1 = x.2 := Fin.snoc_last ..
  simp_rw [hcomp]
  letI : IsProbabilityMeasure ν := (probability_moments_pop h 1 (by decide)).1
  calc
    _ = ∫ z : ℝ, z^2 ∂((ν.prod (gaussianReal 0 1)).map Prod.snd) :=
      (integral_map (μ := ν.prod (gaussianReal 0 1)) (φ := Prod.snd)
        measurable_snd.aemeasurable (f := fun z : ℝ => z^2)
        ((measurable_id'.pow_const 2).aestronglyMeasurable)).symm
    _ = 1 := by
      rw [Measure.map_snd_prod, measure_univ, one_smul]
      exact integral_sq_std

theorem counterexample_c1b :
    Standing c1b 2 ∧ (∀ k < 2, 0 < c1b.pivot k) ∧
    ¬ H1 (c1b.pop 1).law (c1b.pop 1).θ (c1b.inputTest 1) ∧
    c1b.center (fun x : Row 2 × Row 1 => x.1 1 ^ 2) = 1 ∧
    Tendsto (fun n => matsLaw 2 n (c1b.run n 2 ⁻¹'
      {G | 2 ≤ |avg (fun i => G i 1 ^ 2) - 1|})) atTop (nhds 1) := by
  have hθ := c1b_theta_one
  have hS := fresh_second_empty c1b (by decide)
  have hp1 := fresh_const_pivot c1b 1 (first_pop_probability c1b rfl) hS c1b_frozen_one
  have hOpp : Programs.Measurable.retained c1b.mat c1b.tr 1 c1b.freeze (c1b.pop 1).law
      (oppClass c1b.mat c1b.tr 1) = ∅ := by
    ext j
    rw [Programs.Measurable.mem_retained_iff]
    constructor
    · rintro ⟨hj, hc, _⟩
      have h0 : j = 0 := by omega
      subst j
      exact ((by decide : cls c1b.mat c1b.tr 0 ≠ oppClass c1b.mat c1b.tr 1) hc).elim
    · simp
  refine ⟨c1b_standing, ?_, ?_, fresh_second_square c1b_standing hp1 hS hOpp, ?_⟩
  · intro k hk
    interval_cases k
    · rw [pivot_zero_of_const_one c1b (fun _ => rfl)]
      exact one_pos
    · rw [hp1]
      exact one_pos
  · letI := first_pop_probability c1b rfl
    rw [hθ]
    have ht : c1b.inputTest 1 = fun x : Row 1 × Row 1 => if x.2 0 ≠ 0 then 2 else 1 := by
      funext x
      change 1 + (if x.2 0 ≠ 0 then (1:ℝ) else 0) = _
      split_ifs <;> norm_num
    rw [ht]
    exact not_h1_jump_at_zero _ _ _ (by norm_num)
  · let good (n : ℕ) := c1b.run n 2 ⁻¹'
        {G | 2 ≤ |avg (fun i => G i 1 ^ 2) - 1|}
    let bad (n : ℕ) := {W : Idx 2 n → ℝ | 1/4 ≤
      |avg (fun i => ((1 / Real.sqrt n) * ∑ j, W (1,i,j))^2) - 1|}
    have hbad : Tendsto (fun n => matsLaw 2 n (bad n)) atTop (𝓝 0) :=
      Rate.rateIdeal_invSqRate.null (column_square_rate (1 : Fin 2) (by norm_num : 0 < (1:ℝ)/4)).invSqRate
    have hbound (n : ℕ) (hn : 0 < n) : matsLaw 2 n (good n)ᶜ ≤ matsLaw 2 n (bad n) := by
      apply measure_mono_ae
      have hmean : ∀ᵐ W ∂matsLaw 2 n, c1b.evalScalars (c1b.run n 1 W) 0 ≠ 0 :=
        first_sample_mean_ne_zero c1b hn rfl (fun _ _ => rfl) (fun W => by
          rw [evalScalars_instruction (P := c1b) _ 0 (by decide)]
          rfl)
      filter_upwards [hmean] with W hW hfail
      have hcol (i : Fin n) : c1b.run n 2 W i 1 =
          2 * ((1 / Real.sqrt n) * ∑ j, W (1,i,j)) := by
        have he := congrFun (ClipMom.gvarsT_last (mat := c1b.mat) (tr := c1b.tr) c1b.X (k := 1) W) i
        change c1b.run n 2 W i 1 = _ at he
        rw [he]
        have hx (j : Fin n) : c1b.X 1 (c1b.run n 1 W) j = 2 := by
          change 1 + (if c1b.evalScalars (c1b.run n 1 W) 0 ≠ 0 then (1:ℝ) else 0) = 2
          norm_num [hW]
        unfold ClipMom.act
        simp only [show c1b.tr 1 = false from rfl, Bool.false_eq_true, ite_false, Ops.linear_apply]
        change (∑ j, W (1,i,j) * c1b.X 1 (c1b.run n 1 W) j) * (1 / Real.sqrt n) = _
        simp_rw [hx]
        rw [← Finset.sum_mul]
        ring
      have havg : avg (fun i => c1b.run n 2 W i 1 ^ 2) =
          4 * avg (fun i => ((1 / Real.sqrt n) * ∑ j, W (1,i,j))^2) := by
        simp_rw [hcol, mul_pow, show (2:ℝ)^2 = 4 by norm_num, Programs.Measurable.winAvg,
          Fin.isLt, ite_true, ← Finset.mul_sum]
        ring
      have hlt : |avg (fun i => c1b.run n 2 W i 1 ^ 2) - 1| < 2 := not_le.mp hfail
      rw [havg] at hlt
      change 1/4 ≤ |avg (fun i => ((1 / Real.sqrt n) * ∑ j, W (1,i,j))^2) - 1|
      linarith [(abs_lt.mp hlt).2,
        neg_le_abs (avg (fun i => ((1 / Real.sqrt n) * ∑ j, W (1,i,j))^2) - 1)]
    have hzero : Tendsto (fun n => matsLaw 2 n (good n)ᶜ) atTop (𝓝 0) :=
      tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbad
        (Eventually.of_forall fun _ => bot_le)
        ((eventually_gt_atTop 0).mono fun n hn => hbound n hn)
    have hgood (n : ℕ) : MeasurableSet (good n) := by
      apply MeasurableSet.preimage _ (measurable_run_before c1b_standing n 2 le_rfl)
      exact measurableSet_le measurable_const
        ((Programs.Measurable.measurable_winAvg n (fun i =>
          (((measurable_pi_apply 1).comp (measurable_pi_apply i)).pow_const 2))).sub_const _).abs
    have hEq (n : ℕ) : matsLaw 2 n (good n) = 1 - matsLaw 2 n (good n)ᶜ := by
      simpa using prob_compl_eq_one_sub (hgood n).compl
    change Tendsto (fun n => matsLaw 2 n (good n)) atTop (𝓝 1)
    simp_rw [hEq]
    simpa only [tsub_zero, Function.comp_def] using
      ((ENNReal.continuous_sub_left (a := 1) (by simp)).tendsto 0).comp hzero

theorem counterexample_c1c :
    (∀ k < 2, 0 < c1c.pivot k) ∧
    c1c.integrands 2 (fun k F => H1 (c1c.pop k).law (c1c.pop k).θ F) ∧
    ¬ Standing c1c 2 ∧ (c1c.pop 2).θ 1 = 0 ∧
    ∀ n > 0, ∀ᵐ W ∂matsLaw 2 n, c1c.evalScalars (c1c.run n 2 W) 1 = 1 := by
  have hθ : (c1c.pop 1).θ = 0 := c1c_theta_one
  have hF1 (u : Row 1) : c1c.freeze 1 u = 1 := by
    unfold Program.freeze
    rw [hθ]
    change 1 + (0:ℝ) = 1
    simp
  have hp1 := fresh_const_pivot c1c 1 (first_pop_probability c1c rfl)
    (fresh_second_empty c1c (by decide)) hF1
  refine ⟨?_, ⟨?_, ?_⟩, ?_, ?_, ?_⟩
  · intro k hk
    interval_cases k
    · rw [pivot_zero_of_const_one c1c (fun _ => rfl)]
      exact one_pos
    · rw [hp1]
      exact one_pos
  · intro k hk
    interval_cases k
    · exact h1_const _ _ 1
    · letI := first_pop_probability c1c rfl
      change H1 (c1c.pop 1).law (c1c.pop 1).θ (fun x : Row 1 × Row 2 => 1 + x.2 1)
      simpa only [one_mul] using h1_linear (h1_const (c1c.pop 1).law (c1c.pop 1).θ 1)
        (h1_parameter_coord (c1c.pop 1).law (c1c.pop 1).θ 1) 1 1
  · intro j
    fin_cases j
    · change H1 (c1c.pop 1).law (c1c.pop 1).θ (fun x : Row 1 × Row 2 => x.1 0)
      refine h1_parameterFree (measurable_pi_apply 0) ⟨1, 1, fun u => ?_⟩ _ _
      rw [← Real.norm_eq_abs, pow_one, one_mul]
      exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)
    · trivial
  · intro hs
    let F (t : Row 1) : ℝ := if t 0 ≠ 0 then 1 else 0
    have hm := (hs.scalar (1 : Fin 2))
    change Measurable F ∧ ContinuousAt F (prior (1 : Fin 2) (c1c.pop 1).θ) at hm
    have hc : ContinuousAt F (0 : Row 1) := by
      rw [hθ] at hm
      exact hm.2
    obtain ⟨δ, hδ, hw⟩ := Metric.continuousAt_iff.1 hc (1/2) (by norm_num)
    let w : Row 1 := fun _ => δ/2
    have hwd : dist w (0 : Row 1) < δ := by
      rw [dist_zero_right]
      refine lt_of_le_of_lt ((pi_norm_le_iff_of_nonneg (by linarith : 0 ≤ δ/2)).2 fun _ => ?_) (by linarith)
      simp [w, Real.norm_eq_abs, abs_of_pos hδ]
    have hh := hw hwd
    have hh0 : (δ/2:ℝ) ≠ 0 := by positivity
    norm_num [F, w, hh0, Real.dist_eq] at hh
  · rw [population_scalar_preserved c1c (1 : Fin 2) (j := 1) (k := 2) le_rfl (by decide), hθ]
    rfl
  · intro n hn
    have hX : ∀ᵐ W ∂matsLaw 2 n, c1c.evalScalars (c1c.run n 2 W) 0 ≠ 0 :=
      first_sample_mean_ne_zero c1c hn rfl (fun _ _ => rfl)
        (fun W => by rw [c1c_eval_first] <;> rfl)
    filter_upwards [hX] with W hw
    rw [evalScalars_instruction (P := c1c) (c1c.run n 2 W) (1 : Fin 2) (by decide)]
    change (if c1c.evalScalars (c1c.run n 2 W) 0 ≠ 0 then (1:ℝ) else 0) = 1
    exact ite_eq_left hw

end TensorEngine.BorelFeedback
