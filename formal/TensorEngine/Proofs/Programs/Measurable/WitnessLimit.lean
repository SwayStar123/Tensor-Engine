/- The witnesses' limits are nondegenerate (gap G5a).

   In both witnesses g⁰ ~ N(0, 1) in the limit (`integral_limLaw_one`). For `witness_rate`'s program (g¹ = Wᵀ𝟏{g⁰ > 0})
   the retained opposite-class input of g¹ is x⁰ = 1, and its Stein coefficient d_* = E[g⁰𝟏{g⁰ > 0}] > 0 is the
   limit mean of g¹ (`witness_stein`), which the gradient-independence reading sets to 0. For `witnessCtrl_rate`'s
   program (g¹ = We^{|g⁰|}) the innovation variance of g¹ is q_* = Var e^{|N|} > 0 (`witnessCtrl_innovation`). -/
import TensorEngine.Proofs.Programs.Measurable.Witness
import TensorEngine.Proofs.Programs.Measurable.WitnessCtrl

open Finset MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- With x⁰ = σ_0φ_0 = ±1, μ_1 is the law of g⁰ ~ N(0, 1). -/
lemma integral_limLaw_one (hφ : ∀ a, Measurable (φ a)) (h1 : (σ 0 * φ 0 Fin.elim0) ^ 2 = 1)
    {g : (Fin 1 → ℝ) → ℝ} (hg : Measurable g) :
    ∫ u, g u ∂(limLaw mat tr σ φ 1 1) = ∫ z, g (fun _ => z) ∂gaussianReal 0 1 := by
  have hstep : ∀ z, stepRow mat tr σ φ 1 (limLaw mat tr σ φ 1 0) (Fin.elim0, z) = fun _ => z := fun z => by
    funext i
    have hi : i = Fin.last 0 := Fin.fin_one_eq_zero i
    have hq : qStar mat tr σ φ (limLaw mat tr σ φ 1 0) = 1 := by
      rw [← h1, qStar, show limLaw mat tr σ φ 1 0 = Measure.dirac Fin.elim0 from rfl, integral_dirac]
      simp only [resStar, retained, range_zero, filter_empty, sum_empty, sub_zero]
      rw [inp, dite_eq_left le_rfl]
      exact congrArg (fun t => (σ 0 * φ 0 t) ^ 2) (funext fun i => i.elim0)
    simp only [hi, stepRow, Fin.snoc_last]
    simp [meanStar, retained, hq]
  rw [show limLaw mat tr σ φ 1 1 = ((Measure.dirac Fin.elim0).prod (gaussianReal 0 1)).map
    (stepRow mat tr σ φ 1 (limLaw mat tr σ φ 1 0)) from rfl, Measure.dirac_prod,
    Measure.map_map (measurable_stepRow hφ _) measurable_prodMk_left,
    integral_map ((measurable_stepRow hφ _).comp measurable_prodMk_left).aemeasurable hg.aestronglyMeasurable]
  simp only [Function.comp_apply, hstep]

/-- A set of infinite Lebesgue measure has positive N(0, 1) measure. -/
lemma gaussianReal_pos_of_volume {s : Set ℝ} (hs : MeasureTheory.volume s ≠ 0) : 0 < gaussianReal 0 1 s :=
  pos_iff_ne_zero.2 fun h => hs (gaussianReal_absolutelyContinuous' 0 one_ne_zero h)

private abbrev matW : ℕ → Fin 1 := fun _ => 0
private abbrev trW : ℕ → Bool := fun k => decide (k = 1)
private abbrev σW : ℕ → ℝ := fun _ => 1

lemma popGram_zero_zero {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφm : ∀ a, Measurable (φ a))
    (h0 : ∀ u : Fin 0 → ℝ, φ 0 u = 1) {tr : ℕ → Bool} :
    popGram σW φ (limLaw matW tr σW φ 1 1) 0 0 = 1 := by
  have := isProbabilityMeasure_limLaw (mat := matW) (tr := tr) (σ := σW) (θ := 1) hφm 1
  simp [popGram, inp, h0]

local notation "νW" => limLaw matW trW σW phiW 1 1

/-- **The witness's Stein term is live**: g¹'s only retained regressor is x⁰ = 1 (opposite class), its coefficient
    d_* = E[g⁰𝟏{g⁰ > 0}] is positive, and it is the limit mean E_μ₂ g¹. -/
theorem witness_stein :
    retained matW trW σW phiW νW (cls matW trW 1) = ∅ ∧
    retained matW trW σW phiW νW (oppClass matW trW 1) = {0} ∧
    0 < dStar matW trW σW phiW 1 νW 0 ∧
    ∫ u, u 1 ∂(limLaw matW trW σW phiW 1 2) = dStar matW trW σW phiW 1 νW 0 := by
  have hΓ : popGram σW phiW νW 0 0 = 1 := popGram_zero_zero measurable_phiW fun u => by simp [phiW]
  have hpiv : cholRec (cls matW trW) (popGram σW phiW νW) 0 0 = 1 := by
    rw [cholRec]
    simp [hΓ]
  have hX : retained matW trW σW phiW νW (cls matW trW 1) = ∅ := by
    ext j
    simp [retained, cls, Fin.ext_iff]
    omega
  have hU : retained matW trW σW phiW νW (oppClass matW trW 1) = {0} := by
    ext j
    simp only [retained, mem_filter, mem_range, mem_singleton]
    constructor
    · exact fun h => by omega
    · rintro rfl
      exact ⟨by norm_num, by simp [cls, oppClass, fClass], by simp [hpiv]⟩
  have hgram : gramMat (popGram σW phiW νW) {0} = 1 := by
    ext i j
    have hi := mem_singleton.1 i.2
    have hj := mem_singleton.1 j.2
    have hij : i = j := Subtype.ext (hi.trans hj.symm)
    subst hij
    simp [gramMat, hi, hΓ]
  have hd : dStar matW trW σW phiW 1 νW 0 = ∫ z, z * (if 0 < z then 1 else 0) ∂gaussianReal 0 1 := by
    rw [dStar, hU, solveMat, dite_eq_left (mem_singleton_self 0), hgram, inv_one, Matrix.one_mulVec]
    simp only [resStar, hX, sum_empty, sub_zero, Pi.one_apply, one_mul]
    refine (integral_limLaw_one (mat := matW) (tr := trW) (σ := σW) (g := fun u => eg u 0 * inp σW phiW 1 1 u)
      measurable_phiW (by simp [phiW]) ((measurable_eg 1 0).mul (measurable_inp measurable_phiW 1 1))).trans ?_
    simp [eg, inp, phiW]
  refine ⟨hX, hU, ?_, ?_⟩
  · rw [hd]
    have hint : Integrable (fun z : ℝ => z * (if 0 < z then 1 else 0)) (gaussianReal 0 1) :=
      ((memLp_id_gaussianReal 1).integrable le_rfl).mono (measurable_id.mul (Measurable.ite
        (measurableSet_lt measurable_const measurable_id) measurable_const measurable_const)).aestronglyMeasurable
        (Eventually.of_forall fun z => by split_ifs <;> simp)
    refine (integral_pos_iff_support_of_nonneg (fun z => ?_) hint).2 ?_
    · split_ifs with h
      · simpa using h.le
      · simp
    · refine (gaussianReal_pos_of_volume (s := Set.Ioi 0) (by simp)).trans_le (measure_mono fun z hz => ?_)
      simp [Function.mem_support, (Set.mem_Ioi.1 hz).ne', Set.mem_Ioi.1 hz]
  · have hφb : ∀ a, PolyBounded (phiW a) := witness_hyps.2.1
    have hf : Measurable fun u : Fin 2 → ℝ => u 1 := measurable_pi_apply 1
    rw [integral_limLaw_succ measurable_phiW hf ((polyMoments_limLaw measurable_phiW hφb 2).integrable
      hf.aestronglyMeasurable ⟨1, 1, fun u => by
        simpa using (norm_le_pi_norm u 1).trans (le_add_of_nonneg_left zero_le_one)⟩)]
    have hm : ∀ u : Fin 1 → ℝ, meanStar matW trW σW phiW 1 νW u = dStar matW trW σW phiW 1 νW 0 := fun u => by
      simp [meanStar, hX, hU, inp, phiW]
    have hrow : ∀ (u : Fin 1 → ℝ) (z : ℝ), stepRow matW trW σW phiW 1 νW (u, z) 1
        = dStar matW trW σW phiW 1 νW 0 + √(qStar matW trW σW phiW νW) * z := fun u z => by
      rw [← hm u]
      exact Fin.snoc_last (α := fun _ => ℝ) _ _
    have hin : ∀ c s : ℝ, ∫ z, c + s * z ∂gaussianReal 0 1 = c := fun c s => by
      have hi : Integrable (fun z : ℝ => s * z) (gaussianReal 0 1) :=
        ((memLp_id_gaussianReal 1).integrable le_rfl).const_mul s
      rw [integral_add (integrable_const _) hi, integral_const_mul, integral_id_gaussianReal]
      simp
    simp only [smoothStar_apply, hrow, hin]
    have := isProbabilityMeasure_limLaw (mat := matW) (tr := trW) (σ := σW) (θ := 1) measurable_phiW 1
    simp

private abbrev trC : ℕ → Bool := fun _ => false

local notation "νC" => limLaw matW trC σW phiE 1 1

/-- **The controlled witness's g¹ has a fresh Gaussian part**: g¹ regresses on its retained same-class input x⁰ = 1,
    with innovation variance q_* = Var e^{|N|} > 0, so g¹ = c_*g⁰ + √q_* N' in the limit. -/
theorem witnessCtrl_innovation :
    retained matW trC σW phiE νC (cls matW trC 1) = {0} ∧ 0 < qStar matW trC σW phiE νC := by
  have hφm := witnessCtrl_hyps.1
  have hΓ : popGram σW phiE νC 0 0 = 1 := popGram_zero_zero hφm fun u => by simp [phiE]
  have hpiv : cholRec (cls matW trC) (popGram σW phiE νC) 0 0 = 1 := by
    rw [cholRec]
    simp [hΓ]
  have hX : retained matW trC σW phiE νC (cls matW trC 1) = {0} := by
    ext j
    simp only [retained, mem_filter, mem_range, mem_singleton]
    constructor
    · exact fun h => by omega
    · rintro rfl
      exact ⟨by norm_num, rfl, by simp [hpiv]⟩
  refine ⟨hX, ?_⟩
  set c := cStar matW trC σW phiE νC 0
  have hres : ∀ u : Fin 1 → ℝ, resStar matW trC σW phiE νC u = exp |u 0| - c := fun u => by
    simp [resStar, hX, inp, phiE, c]
  have hm : Measurable fun z : ℝ => exp |z| := by fun_prop
  rw [qStar, integral_congr_ae (Eventually.of_forall fun u => congrArg (· ^ 2) (hres u)),
    integral_limLaw_one (g := fun u => (exp |u 0| - c) ^ 2) hφm (by simp [phiE])
      (((hm.comp (measurable_pi_apply 0)).sub_const c).pow_const 2)]
  have he : MemLp (fun z : ℝ => exp |z|) 2 (gaussianReal 0 1) := by
    exact_mod_cast memLp_of_ctrl hm zero_le_one one_pos one_lt_two 2 (C := 1) fun z => by
      simp [abs_of_pos (exp_pos _)]
  have hL2 : MemLp (fun z : ℝ => exp |z| - c) 2 (gaussianReal 0 1) := he.sub (memLp_const c)
  refine (integral_pos_iff_support_of_nonneg (fun z => sq_nonneg _) hL2.integrable_sq).2 ?_
  refine (gaussianReal_pos_of_volume (s := Set.Ioi (|c| + 1)) (by simp)).trans_le (measure_mono fun z hz => ?_)
  have hz : |c| + 1 < z := hz
  have hz0 : 0 < z := by linarith [abs_nonneg c]
  have : c < exp |z| := by
    rw [abs_of_pos hz0]
    linarith [add_one_le_exp z, le_abs_self c]
  exact pow_ne_zero 2 (sub_ne_zero.2 this.ne')

end TensorEngine.Programs.Measurable
