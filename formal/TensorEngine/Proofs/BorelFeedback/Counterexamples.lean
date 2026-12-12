-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.BorelFeedback.Selector

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- G4: reuse one matrix on a vector scaled by 1+the sample mean of the first output. -/
def g4 : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + x.2 ⟨0,h⟩ else 1

/-- G4's exact but parameter-dependent coefficient. -/
def g4Coef : Coefficients 1 := fun k t _ => if k = 1 then 1 + t 0 else 0

private lemma pivot_zero_of_const_one {M L : ℕ} (P : Program M L)
    (h : ∀ u, P.freeze 0 u = 1) : P.pivot 0 = 1 := by
  have hempty : Programs.Measurable.retained P.mat P.tr 1 P.freeze (P.pop 0).law
      (cls P.mat P.tr 0) = ∅ := by
    simp only [Programs.Measurable.retained, Finset.range_zero, Finset.filter_empty]
  have hr (u : Row 0) : Programs.Measurable.resStar P.mat P.tr 1 P.freeze (P.pop 0).law u = 1 := by
    simp only [Programs.Measurable.resStar, hempty, Finset.sum_empty, sub_zero, inp,
      dite_eq_left le_rfl, Pi.one_apply, one_mul, h]
  unfold Program.pivot Programs.Measurable.qStar
  simp_rw [hr, one_pow]
  change (∫ _ : Row 0, (1 : ℝ) ∂Measure.dirac Fin.elim0) = 1
  simp

private lemma first_mean_zero {M L K : ℕ} {P : Program M L}
    (h : Standing P K) (hK : 1 ≤ K) (h0 : P.freeze 0 Fin.elim0 = 1) :
    (∫ u, u 0 ∂(P.pop 1).law) = 0 := by
  rw [pop_eq_frozen h 1 hK, ← limLaw_clipFrozen P K 1 hK]
  have h₀ : ((1 : ℕ → ℝ) 0 * clipFrozen P K 0 Fin.elim0)^2 = 1 := by
    simp [clipFrozen, show 0 < K by omega, h0]
  rw [Programs.Measurable.integral_limLaw_one (measurable_clipFrozen h) h₀ (measurable_pi_apply 0)]
  exact integral_id_gaussianReal

private lemma h1_parameter_coord {d l : ℕ} (ν : Measure (Row d)) [IsProbabilityMeasure ν]
    (t₀ : Row l) (i : Fin l) : H1 ν t₀ (fun x => x.2 i) := by
  have hnorm (t : Row l) : |t i - t₀ i| ≤ ‖t-t₀‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (t-t₀) i
  refine ⟨⟨(measurable_pi_apply i).comp measurable_snd, 1, zero_lt_one, |t₀ i|+1, 0, ?_⟩,
    1, (fun r _ => r), ⟨zero_lt_one, ⟨1, 0, ?_⟩, ?_, ?_⟩, ∅, MeasurableSet.empty, measure_empty, ?_⟩
  · intro u t ht
    have he : |t i| ≤ |t i - t₀ i| + |t₀ i| := by
      simpa only [sub_add_cancel] using abs_add_le (t i - t₀ i) (t₀ i)
    simp only [pow_zero, mul_one]
    linarith [hnorm t]
  · intro r hr hrs
    exact ⟨measurable_const, fun u => ⟨hr.le, by simpa using hrs⟩⟩
  · intro r _ _
    exact integrable_const r
  · simp only [integral_const, probReal_univ, one_smul]
    exact tendsto_id.mono_left nhdsWithin_le_nhds
  · intro r _ _ u _ t ht
    exact (hnorm t).trans ht

lemma g4_standing : Standing g4 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k _
    simp only [g4]
    split_ifs
    · exact ((measurable_pi_apply _).comp measurable_snd).const_add 1
    · exact measurable_const
  · intro k _
    unfold Program.freeze Program.input
    simp only [g4]
    split_ifs
    · exact Programs.Measurable.PolyBounded.const _
    · exact Programs.Measurable.PolyBounded.const 1
  · intro j
    change 1 ≤ 2
    decide
  · intro j
    change Measurable (fun x : Row 1 × Row j.val => x.1 0) ∧
      Programs.Measurable.PolyBounded (fun u : Row 1 => u 0)
    refine ⟨(measurable_pi_apply _).comp measurable_fst, 1, 1, fun u => ?_⟩
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)

lemma g4_theta_one : (g4.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := g4) j (k := 1) rfl]
  have hz := first_mean_zero g4_standing (by decide) rfl
  change (∫ u, (GenX.restrRow (le_rfl : 1 ≤ 1) u) 0 ∂(g4.pop 1).law) = _
  simpa [GenX.restrRow] using hz

lemma g4_pivot_zero : g4.pivot 0 = 1 := pivot_zero_of_const_one g4 fun _ => rfl

lemma g4_same_one : g4.same 1 = {0} := by
  ext a
  change a ∈ Programs.Measurable.retained g4.mat g4.tr 1 g4.freeze (g4.pop 1).law
    (cls g4.mat g4.tr 1) ↔ _
  rw [mem_retained_population g4_standing (by decide)]
  simp only [Finset.mem_singleton]
  constructor
  · intro h
    omega
  · rintro rfl
    exact ⟨by decide, rfl, by simp [g4_pivot_zero]⟩

private lemma g4_frozen_one (u : Row 1) : g4.freeze 1 u = 1 := by
  unfold Program.freeze
  rw [g4_theta_one]
  change 1 + (0:ℝ) = 1
  simp

lemma g4_coef_one : g4.coef 1 0 = 1 := by
  let Γ := Programs.Measurable.popGram 1 g4.freeze (g4.pop 1).law
  letI := (probability_moments_pop g4_standing 1 (by decide)).1
  have h₀ : inp 1 g4.freeze 1 0 = fun _ => 1 := by
    funext u
    change 1 * (1 : ℝ) = 1
    simp
  have h₁ : inp 1 g4.freeze 1 1 = fun _ => 1 := by
    funext u
    simp only [inp, dite_eq_left le_rfl, Pi.one_apply, one_mul, g4_frozen_one]
  have h00 : Γ 0 0 = 1 := by simp [Γ, Programs.Measurable.popGram, h₀]
  have h01 : Γ 0 1 = 1 := by simp [Γ, Programs.Measurable.popGram, h₀, h₁]
  have hDet : IsUnit (Programs.Measurable.gramMat Γ (g4.same 1)).det :=
    Programs.Measurable.isUnit_det_gramMat_retained
      (memLp_population_inp g4_standing 1 (by decide)) subset_rfl
  have hmem : 0 ∈ g4.same 1 := by simp [g4_same_one]
  have he := Programs.Measurable.sum_mul_solveMat hDet (fun i => Γ i 1) hmem
  change (∑ j ∈ g4.same 1, Γ 0 j * g4.coef 1 j) = Γ 0 1 at he
  simpa only [g4_same_one, Finset.sum_singleton, h00, h01, one_mul] using he

lemma g4_pivot_one : g4.pivot 1 = 0 := by
  have hr (u : Row 1) : Programs.Measurable.resStar g4.mat g4.tr 1 g4.freeze (g4.pop 1).law u = 0 := by
    change inp 1 g4.freeze 1 1 u - ∑ j ∈ g4.same 1, g4.coef 1 j * inp 1 g4.freeze 1 j u = 0
    simp only [g4_same_one, Finset.sum_singleton, g4_coef_one, one_mul,
      inp, dite_eq_left le_rfl, dite_eq_left (Nat.zero_le 1), Pi.one_apply]
    have hz (v : Row 0) : g4.freeze 0 v = 1 := rfl
    simp only [g4_frozen_one, hz, sub_self]
  simp only [Program.pivot, Programs.Measurable.qStar, hr, zero_pow (by decide : (2:ℕ) ≠ 0), integral_zero]

lemma g4_strict : HybridHyp g4 2 ∅ g4Coef ∧ ¬ ConstantHyp g4 2 := by
  refine ⟨⟨g4_standing, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · intro k _ t t' ht
    funext j
    by_cases hk : k = 1
    · subst k
      simp [g4Coef, ht 0 le_rfl]
    · simp [g4Coef, hk]
  · intro k _ j
    by_cases hk : k = 1
    · simpa only [g4Coef, ite_eq_left hk] using
        ((measurable_pi_apply (0 : Fin 1)).const_add 1)
    · simpa only [g4Coef, ite_eq_right hk] using measurable_const
  · simp
  · simp
  · intro k hk hq _
    have hk1 : k = 1 := by
      by_contra hne
      have hk0 : k = 0 := by omega
      subst k
      rw [g4_pivot_zero] at hq
      exact one_ne_zero hq
    subst k
    refine ⟨1, zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    intro u hu v t ht
    dsimp only
    rw [g4_same_one, Finset.sum_singleton]
    change 1 + t 0 = (1+t 0)*1
    ring
  · refine ⟨?_, ?_⟩
    · intro k hk
      apply (deadOsc_empty_iff g4 g4Coef _).2
      interval_cases k
      · exact h1_const _ _ 1
      · letI := (reduced_probability_moments g4_standing 1 (by decide)).1
        change H1 (g4.reducedLaw 1) (g4.pop 1).θ (fun x => 1 + x.2 0)
        simpa only [one_mul] using h1_linear
          (h1_const (g4.reducedLaw 1) (g4.pop 1).θ 1)
          (h1_parameter_coord (g4.reducedLaw 1) (g4.pop 1).θ 0) 1 1
    · intro j
      change g4.deadOsc ∅ g4Coef (fun x : Row 1 × Row 1 => x.1 0)
      apply (deadOsc_empty_iff g4 g4Coef _).2
      have hp : (0 : Fin 1) ∈ g4.pos 1 := by
        simp [Program.pos, g4_pivot_zero]
      have he : g4.comp g4Coef (fun x : Row 1 × Row 1 => x.1 0) =
          fun x => picked (g4.pos 1) x.1 0 := by
        funext x
        simp only [Program.comp, Program.embed, hp, ite_true, Fin.val_zero]
      rw [he]
      refine h1_parameterFree (F := fun u => picked (g4.pos 1) u 0) ?_ ?_ _ _
      · unfold picked
        split_ifs <;> fun_prop
      · refine ⟨1, 1, fun u => ?_⟩
        rw [pow_one, one_mul, ← Real.norm_eq_abs]
        exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_left zero_le_one)
  · intro h
    obtain ⟨r, hr, N, _, hN, he⟩ := h.exact 1 (by decide) g4_pivot_one
    letI := (probability_moments_pop g4_standing 1 (by decide)).1
    have hn : N ≠ Set.univ := by
      intro e
      rw [e, measure_univ] at hN
      exact one_ne_zero hN
    obtain ⟨u, hu⟩ := Set.nonempty_compl.2 hn
    let t : Row 1 := fun _ => r
    have ht : ‖t-(g4.pop 1).θ‖ ≤ r := by
      rw [g4_theta_one, sub_zero]
      exact (pi_norm_le_iff_of_nonneg hr.le).2 fun _ => by simp [t, Real.norm_eq_abs, abs_of_pos hr]
    have hcontra := he u hu t ht
    rw [g4_same_one, Finset.sum_singleton, g4_coef_one] at hcontra
    change 1+r = 1*1 at hcontra
    linarith

/-- C1: one initial Gaussian column and its empirical mean. -/
def c1 : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun _ _ => 1

/-- The bounded discontinuity which detects a nonzero sample mean. -/
def c1Test : Row 1 × Row 1 → ℝ := fun x => if x.2 0 ≠ 0 then 1 else 0

private lemma c1_standing : Standing c1 1 := by
  refine ⟨fun _ _ => measurable_const, fun _ _ => Programs.Measurable.PolyBounded.const 1,
    fun _ => le_rfl, ?_⟩
  intro j
  exact ⟨(measurable_pi_apply 0).comp measurable_fst,
    ⟨1, 1, fun u => by simpa [← Real.norm_eq_abs] using
      (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)⟩⟩

private lemma c1_theta_zero : (c1.pop 1).θ = 0 := by
  have he (j : Fin 1) : (c1.pop 1).θ j = ∫ u, u 0 ∂(c1.pop 1).law := by
    have hj : j = 0 := Subsingleton.elim _ _
    subst j
    change c1.popScalars (c1.pop 1).law (c1.pop 0).θ 0 = _
    simp [Program.popScalars, Fin.foldl_succ, c1, GenX.restrRow]
  funext j
  rw [he, pop_eq_frozen c1_standing 1 le_rfl]
  have hm : ∀ k, Measurable (c1.freeze k) := fun _ => measurable_const
  have h₀ : ((1 : ℕ → ℝ) 0 * c1.freeze 0 Fin.elim0)^2 = 1 := by
    change (1 * (1 : ℝ))^2 = 1
    norm_num
  rw [Programs.Measurable.integral_limLaw_one hm h₀ (measurable_pi_apply 0)]
  exact integral_id_gaussianReal

private lemma c1_eval_mean {n : ℕ} (G : Fin n → Row 1) (j : Fin 1) :
    c1.evalScalars G j = avg fun i => G i 0 := by
  have hj : j = 0 := Subsingleton.elim _ _
  subst j
  simp [Program.evalScalars, Fin.foldl_succ, c1, GenX.restrRow]

private lemma c1_mean_ne_zero {n : ℕ} (hn : 0 < n) :
    ∀ᵐ W ∂matsLaw 1 n, c1.evalScalars (c1.run n 1 W) 0 ≠ 0 := by
  let a := (n:ℝ)⁻¹ * (1 / Real.sqrt n)
  have ha : 0 < a := by
    have hnr : (0:ℝ) < n := by exact_mod_cast hn
    dsimp [a]
    positivity
  let F (W : Idx 1 n → ℝ) := ∑ e, W e * a
  have he (W : Idx 1 n → ℝ) : c1.evalScalars (c1.run n 1 W) 0 = F W := by
    rw [c1_eval_mean]
    have hg (i : Fin n) :
        c1.run n 1 W i 0 = (1 / Real.sqrt n) * ∑ j : Fin n, W (0,i,j) := by
      simpa [Program.run, ClipMom.act, c1, Program.X, Program.input, Ops.linear_apply, blk, mul_comm] using
        congrFun (ClipMom.gvarsT_last (mat := c1.mat) (tr := c1.tr) c1.X (k := 0) W) i
    simp_rw [Programs.Measurable.winAvg, Fin.isLt, if_true, hg]
    unfold F
    simp only [Fintype.sum_prod_type, Fin.sum_univ_one]
    simp_rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    dsimp [a]
    ring
  have hF : Measurable F := by
    dsimp [F]
    fun_prop
  have hvar : 0 < ∑ _ : Idx 1 n, a ^ 2 := by
    let i : Fin n := ⟨0, hn⟩
    exact (sq_pos_of_pos ha).trans_le
      (Finset.single_le_sum (f := fun _ : Idx 1 n => a^2) (fun _ _ => sq_nonneg a) (Finset.mem_univ (0,i,i)))
  letI : NullSingletonClass (gaussianReal 0 (∑ _ : Idx 1 n, a ^ 2).toNNReal) :=
    nullSingletonClass_gaussianReal (Real.toNNReal_pos.2 hvar).ne'
  rw [show (fun W => c1.evalScalars (c1.run n 1 W) 0 ≠ 0) = fun W => F W ≠ 0 from
    funext fun W => by rw [he]]
  apply ae_iff.2
  have hpre : {W | ¬ F W ≠ 0} = F ⁻¹' {0} := by
    ext W
    simp
  rw [hpre, ← Measure.map_apply hF (measurableSet_singleton (0 : ℝ)), matsLaw, Stab.map_sum_gaussian (fun _ => a),
    measure_singleton]

theorem counterexample_c1 : ConstantHyp c1 1 ∧ 0 < c1.pivot 0 ∧ Measurable c1Test ∧
    ¬ H1 (c1.pop 1).law (c1.pop 1).θ c1Test ∧ c1.center c1Test = 0 ∧
    ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n, c1.stat c1Test (c1.run n 1 W) = 1 := by
  have hp : 0 < c1.pivot 0 := by
    rw [pivot_zero_of_const_one c1 (fun _ => rfl)]
    exact one_pos
  have hset : MeasurableSet {x : Row 1 × Row 1 | x.2 0 ≠ 0} :=
    (measurableSet_eq_fun ((measurable_pi_apply 0).comp measurable_snd) measurable_const).compl
  have hm : Measurable c1Test := Measurable.ite hset measurable_const measurable_const
  refine ⟨⟨c1_standing, ⟨?_, ?_⟩, ?_⟩, hp, hm, ?_, ?_, ?_⟩
  · intro k hk
    exact h1_const _ _ 1
  · intro j
    change H1 (c1.pop 1).law (c1.pop 1).θ (fun x : Row 1 × Row 1 => x.1 0)
    refine h1_parameterFree (measurable_pi_apply 0) ⟨1, 1, fun u => ?_⟩ _ _
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)
  · intro k hk hz
    have hk0 : k = 0 := by omega
    subst k
    exact (hp.ne' hz).elim
  · intro h₁
    obtain ⟨_, r₀, D, hD, N, hNm, hN, hosc⟩ := h₁
    letI := (probability_moments_pop c1_standing 1 le_rfl).1
    have hr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
    have hrr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
      nhdsWithin_le_nhds (Iic_mem_nhds hD.positive)
    have hlt := (tendsto_order.1 hD.vanishes).2 1 zero_lt_one
    obtain ⟨r, ⟨hr', hrr'⟩, hlt'⟩ := ((hr.and hrr).and hlt).exists
    have he : ∀ᵐ u ∂(c1.pop 1).law, (1:ℝ) ≤ D r u := by
      filter_upwards [ae_iff.2 (show (c1.pop 1).law {u | ¬ u ∉ N} = 0 by simpa using hN)] with u hu
      have ht : ‖(fun _ : Fin 1 => r) - (c1.pop 1).θ‖ ≤ r := by
        rw [c1_theta_zero, sub_zero]
        exact (pi_norm_le_iff_of_nonneg hr'.le).2 fun _ => by simp [Real.norm_eq_abs, abs_of_pos hr']
      simpa [c1Test, c1_theta_zero, hr'.ne'] using hosc r hr' hrr' u hu _ ht
    have hlo := integral_mono_ae (integrable_const _) (hD.integrable r hr' hrr') he
    simp only [integral_const, probReal_univ, one_smul] at hlo
    exact (not_lt_of_ge hlo) hlt'
  · simp [Program.center, c1Test, c1_theta_zero]
  · intro n hn
    filter_upwards [c1_mean_ne_zero hn] with W hw
    simp [Program.stat, c1Test, hw, Programs.Measurable.winAvg, Fin.isLt, hn.ne']

/-- C1b: the second Gaussian column uses a discontinuous scalar-dependent scale. -/
def c1b : Program 2 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + (if x.2 ⟨0,h⟩ ≠ 0 then 1 else 0) else 1

/-- C1c: move the discontinuous scalar operation from the G-input to a scalar map. -/
def c1c : Program 2 2 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun j => if h : 0 < j.val then .map (fun t => if t ⟨0,h⟩ ≠ 0 then 1 else 0)
    else .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + x.2 ⟨1,h⟩ else 1

theorem counterexample_c1b :
    Standing c1b 2 ∧ (∀ k < 2, 0 < c1b.pivot k) ∧
    ¬ H1 (c1b.pop 1).law (c1b.pop 1).θ (c1b.inputTest 1) ∧
    c1b.center (fun x : Row 2 × Row 1 => x.1 1 ^ 2) = 1 ∧
    Tendsto (fun n => matsLaw 2 n (c1b.run n 2 ⁻¹'
      {G | 2 ≤ |avg (fun i => G i 1 ^ 2) - 1|})) atTop (nhds 1) := by
  sorry

/-- The first output is unaffected by future scalar maps, including discontinuous ones. -/
lemma first_pop_constant_law {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1) :
    (P.pop 1).law = Programs.Measurable.limLaw P.mat P.tr 1 (fun _ _ => 1) 1 1 := by
  change (((P.pop 0).law.prod (gaussianReal 0 1)).map
    (Programs.Measurable.stepRow P.mat P.tr 1 (P.pop 1).frozen 1 (P.pop 0).law)) = _
  rw [stepRow_congr_prefix _ P.mat P.tr (g := fun _ _ => 1) ?_]
  · rfl
  · intro a ha
    have ha₀ : a = 0 := by omega
    subst a
    rw [population_frozen_before P (by decide : 0 < 1)]
    funext u
    rw [Subsingleton.elim u Fin.elim0]
    exact h0

private lemma first_pop_probability {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1) :
    IsProbabilityMeasure (P.pop 1).law := by
  rw [first_pop_constant_law P h0]
  exact Programs.Measurable.isProbabilityMeasure_limLaw (fun _ => measurable_const) 1

private lemma first_pop_mean {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1) :
    (∫ u, u 0 ∂(P.pop 1).law) = 0 := by
  rw [first_pop_constant_law P h0,
    Programs.Measurable.integral_limLaw_one (fun _ => measurable_const) (by simp) (measurable_pi_apply 0)]
  exact integral_id_gaussianReal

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

private lemma first_run_const {M L n : ℕ} (P : Program M L) (htr : P.tr 0 = false)
    (hX : ∀ (G : Fin n → Row 0) i, P.X 0 G i = 1)
    (W : Idx M n → ℝ) (i : Fin n) :
    P.run n 1 W i 0 = (1 / Real.sqrt n) * ∑ j, W (P.mat 0,i,j) := by
  simpa [Program.run, ClipMom.act, htr, hX, Ops.linear_apply, blk, mul_comm] using
    congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.X (k := 0) W) i

/-- A program reading the first constant-input column has a nonzero sample mean a.s. -/
private lemma first_sample_mean_ne_zero {L n : ℕ} (P : Program 2 L) (hn : 0 < n)
    (hm : P.mat 0 = 0) (htr : P.tr 0 = false)
    (hX : ∀ (G : Fin n → Row 0) i, P.X 0 G i = 1)
    {R : (Idx 2 n → ℝ) → ℝ}
    (he : ∀ W, R W = avg fun i => P.run n 1 W i 0) :
    ∀ᵐ W ∂matsLaw 2 n, R W ≠ 0 := by
  let S : Set (Idx 1 n → ℝ) := {W | ¬ c1.evalScalars (c1.run n 1 W) 0 ≠ 0}
  have hW (W : Idx 2 n → ℝ) :
      R W = c1.evalScalars (c1.run n 1 (resWs (by decide : 1 ≤ 2) W)) 0 := by
    rw [he, c1_eval_mean]
    congr 1
    funext i
    rw [first_run_const P htr hX,
      first_run_const c1 (by rfl) (fun _ _ => rfl), hm]
    rfl
  apply ae_iff.2
  refine le_antisymm ?_ bot_le
  calc
    _ = matsLaw 2 n (resWs (by decide : 1 ≤ 2) ⁻¹' S) := by
      congr 1
      ext W
      simp only [Set.mem_setOf_eq, Set.mem_preimage, S, hW]
    _ ≤ matsLaw 1 n S := matsLaw_restrict_le (by decide) S
    _ = 0 := ae_iff.1 (c1_mean_ne_zero hn)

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
      first_sample_mean_ne_zero c1c hn rfl rfl (fun _ _ => rfl)
        (fun W => by rw [c1c_eval_first] <;> rfl)
    filter_upwards [hX] with W hw
    rw [evalScalars_instruction (P := c1c) (c1c.run n 2 W) (1 : Fin 2) (by decide)]
    change (if c1c.evalScalars (c1c.run n 2 W) 0 ≠ 0 then (1:ℝ) else 0) = 1
    exact ite_eq_left hw

/-- C3: the fourth scalar decodes the two multiset moments and steers a later use of A. -/
def c3 (Φ : Row 3 → ℝ) : Program 1 4 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun j => if j = 0 then 1 else 2
  ordered := by
    intro i j h
    by_cases hi : i = 0
    · by_cases hj : j = 0 <;> simp [hi,hj]
    · have hj : j ≠ 0 := fun hj => hi (Fin.le_zero_iff.1 (hj ▸ h))
      simp [hi,hj]
  scalar := fun j =>
    if j = 0 then .moment (fun x => eg x.1 0)
    else if j = 1 then .moment (fun x => independentMoment (eg x.1 0))
    else if j = 2 then .moment (fun x => independentMoment (eg x.1 1))
    else .map (fun t => Φ (fun i => eg t i.val))
  φ := fun k x =>
    if h : 2 ≤ k then (1 + x.2 ⟨3, by simpa using h⟩) * eg x.1 0
    else if h' : 1 ≤ k then 1 + x.2 ⟨0, by simpa using h'⟩ * eg x.1 0
    else 1

theorem counterexample_c3 :
    ∃ (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ),
      let P := c3 Φ
      let F := fun x : Row 3 × Row 4 => if x.1 2 ∈ selectorTarget q then 1 else 0
      Measurable Φ ∧ (∀ t, |Φ t| ≤ min (|t 0|) (1/2)) ∧ Standing P 3 ∧
      P.integrands 3 (fun _ F => P.osc F) ∧ P.osc F ∧
      ¬ (∃ c : Coefficients 4, HybridHyp P 3 ∅ c) ∧
      (∀ n ≥ 2, ∀ᵐ W ∂matsLaw 1 n, Module.finrank ℝ
        (Submodule.span ℝ {x | ∃ j < 3, x = GenX.xin P.X (P.run n 3 W) j}) = 2) ∧
      P.center F = 0 ∧ ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n, P.stat F (P.run n 3 W) = 1 := by
  sorry


/-- G4 is strict inclusion; C3 witnesses that oscillation alone does not imply reduced exactness. -/
lemma oscillation_relation_witnesses :
    (∃ (Q : Program 1 1) (c : Coefficients 1), HybridHyp Q 2 ∅ c ∧ ¬ ConstantHyp Q 2) ∧
    (∃ Q : Program 1 4, Standing Q 3 ∧ Q.integrands 3 (fun _ F => Q.osc F) ∧
      ¬ ∃ c : Coefficients 4, HybridHyp Q 3 ∅ c) := by
  obtain ⟨q, Φ, _, _, h, hi, _, hn, _, _, _⟩ := counterexample_c3
  exact ⟨⟨g4, _, g4_strict⟩, ⟨c3 Φ, h, hi, hn⟩⟩

end TensorEngine.BorelFeedback
