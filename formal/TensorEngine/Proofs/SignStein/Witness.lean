/- Non-vacuity of the SignStein claims (claim `sign_stein_witness`): two independent Gaussian positions on the
   AdamPositions noise space. -/
import TensorEngine.Proofs.AdamPositions.Witness
import TensorEngine.Proofs.Programs.Rate.Fourth

open MeasureTheory ProbabilityTheory

namespace TensorEngine.SignStein

/-- u³ (sign(u + v) + sign(u - v)) ≥ 0. -/
lemma cube_sign_pair_nonneg (u v : ℝ) : 0 ≤ u ^ 3 * (Real.sign (u + v) + Real.sign (u - v)) := by
  have hb : ∀ x : ℝ, -1 ≤ Real.sign x := fun x => by
    rcases Real.sign_apply_eq x with h | h | h <;> rw [h] <;> norm_num
  have ht : ∀ x : ℝ, Real.sign x ≤ 1 := fun x => by
    rcases Real.sign_apply_eq x with h | h | h <;> rw [h] <;> norm_num
  rcases lt_trichotomy u 0 with hu | hu | hu
  · have hs : Real.sign (u + v) + Real.sign (u - v) ≤ 0 := by
      rcases le_or_gt v 0 with hv | hv
      · rw [Real.sign_of_neg (show u + v < 0 by linarith)]; linarith [ht (u - v)]
      · rw [Real.sign_of_neg (show u - v < 0 by linarith)]; linarith [ht (u + v)]
    have : u ^ 3 < 0 := by
      have : 0 < (-u) ^ 3 := by positivity
      nlinarith
    nlinarith
  · simp [hu]
  · have hs : 0 ≤ Real.sign (u + v) + Real.sign (u - v) := by
      rcases le_or_gt v 0 with hv | hv
      · rw [Real.sign_of_pos (show 0 < u - v by linarith)]; linarith [hb (u + v)]
      · rw [Real.sign_of_pos (show 0 < u + v by linarith)]; linarith [hb (u - v)]
    positivity

/-- For independent standard Gaussians U, V: E U³ sign(U + V) ≥ 0 (by V ↦ -V). -/
lemma third_moment_nonneg {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (U V : Ω → ℝ) (hind : IndepFun U V) (hU : HasLaw U (gaussianReal 0 1)) (hV : HasLaw V (gaussianReal 0 1)) :
    0 ≤ ∫ ω, U ω ^ 3 * Real.sign (U ω + V ω) := by
  have hneg : HasLaw (fun x : ℝ => -x) (gaussianReal 0 1) (gaussianReal 0 1) :=
    ⟨measurable_neg.aemeasurable, by rw [gaussianReal_map_neg, neg_zero]⟩
  have hV' : HasLaw (fun ω => -V ω) (gaussianReal 0 1) := hneg.fun_comp hV
  have hind' : IndepFun U (fun ω => -V ω) := hind.comp measurable_id measurable_neg
  have e1 : volume.map (fun ω => (U ω, V ω)) = (gaussianReal 0 1).prod (gaussianReal 0 1) := by
    rw [hind.map_prod_eq_prod_map_map hU.aemeasurable hV.aemeasurable, hU.map_eq, hV.map_eq]
  have e2 : volume.map (fun ω => (U ω, -V ω)) = (gaussianReal 0 1).prod (gaussianReal 0 1) := by
    rw [hind'.map_prod_eq_prod_map_map hU.aemeasurable hV'.aemeasurable, hU.map_eq, hV'.map_eq]
  set f : ℝ × ℝ → ℝ := fun p => p.1 ^ 3 * Real.sign (p.1 + p.2)
  have hf : Measurable f := (measurable_fst.pow_const 3).mul (Updates.measurable_real_sign.comp
    (measurable_fst.add measurable_snd))
  have hpair : AEMeasurable (fun ω => (U ω, V ω)) := hU.aemeasurable.prodMk hV.aemeasurable
  have hpair' : AEMeasurable (fun ω => (U ω, -V ω)) := hU.aemeasurable.prodMk hV'.aemeasurable
  have hsame : ∫ ω, U ω ^ 3 * Real.sign (U ω + V ω) = ∫ ω, U ω ^ 3 * Real.sign (U ω - V ω) := by
    have a1 : ∫ ω, U ω ^ 3 * Real.sign (U ω + V ω) = ∫ p, f p ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
      rw [← e1, integral_map hpair hf.aestronglyMeasurable]
    have a2 : ∫ ω, U ω ^ 3 * Real.sign (U ω - V ω) = ∫ p, f p ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
      rw [← e2, integral_map hpair' hf.aestronglyMeasurable]
      rfl
    rw [a1, a2]
  have hU4 : MemLp U 4 := hU.memLp (memLp_id_gaussianReal' 4 (by norm_num))
  have hU3 : Integrable (fun ω => U ω ^ 3) := Rate.integrable_pow_of_memLp_four hU4 (by norm_num)
  have hint : ∀ W : Ω → ℝ, AEMeasurable W → Integrable (fun ω => U ω ^ 3 * Real.sign (W ω)) := fun W hW =>
    hU3.mono ((hU3.aestronglyMeasurable).mul (Updates.measurable_real_sign.comp_aemeasurable hW).aestronglyMeasurable)
      (ae_of_all _ fun ω => by
        rw [norm_mul]
        exact mul_le_of_le_one_right (norm_nonneg _) (by simpa using Updates.abs_real_sign_le_one (W ω)))
  have h2 : 0 ≤ ∫ ω, U ω ^ 3 * Real.sign (U ω + V ω) + U ω ^ 3 * Real.sign (U ω - V ω) :=
    integral_nonneg fun ω => by rw [← mul_add]; exact cube_sign_pair_nonneg _ _
  rw [integral_add (hint _ (hU.aemeasurable.add hV.aemeasurable)) (hint _ (hU.aemeasurable.sub hV.aemeasurable)),
    ← hsame] at h2
  linarith

theorem witness (n : ℕ) :
    let X : Fin n → AdamPositions.NoiseSpace n 2 → ℝ := fun j ω => AdamPositions.noise n 2 j 0 ω
    let G : Fin n → AdamPositions.NoiseSpace n 2 → ℝ :=
      fun j ω => AdamPositions.noise n 2 j 0 ω + AdamPositions.noise n 2 j 1 ω
    let Z : Fin n → AdamPositions.NoiseSpace n 2 → ℝ := fun j ω => X j ω * Real.sign (G j ω)
    (∀ j, MemLp (X j) 2) ∧ (∀ j, AEMeasurable (G j)) ∧
    (∀ j k, j ≠ k → IndepFun (fun ω => (X j ω, G j ω)) (fun ω => (X k ω, G k ω))) ∧
    (∀ j, ∫ ω, X j ω ^ 2 = 1) ∧ (∀ j, ∀ᵐ ω, G j ω ≠ 0) ∧
    (∀ j, ∫ ω, X j ω * Real.sign (G j ω) = 1 / Real.sqrt Real.pi) ∧
    iIndepFun Z ∧ (∀ j, MemLp (Z j) 4) ∧ (∀ j, ∫ ω, Z j ω ^ 2 = 1) ∧ (∀ j, ∫ ω, Z j ω ^ 4 = 3) ∧
    (∀ j, 0 ≤ (∫ ω, Z j ω) * ∫ ω, Z j ω ^ 3) ∧
    ∫ ω, (∑ j, Z j ω) ^ 2 = n + n * (n - 1) * (1 / Real.sqrt Real.pi) ^ 2 := by
  intro X G Z
  have hb : ∀ j ω, X j ω = AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω := fun j ω => by
    simp [X, AdamPositions.lin, Fin.sum_univ_two]
  have ha : ∀ j ω, G j ω = AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω := fun j ω => by
    simp [G, AdamPositions.lin, Fin.sum_univ_two]
  have hXe : X = fun j => AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) := funext fun j => funext (hb j)
  have hGe : G = fun j => AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) := funext fun j => funext (ha j)
  have hZe : Z = fun j ω => AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω
      * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω) := by
    funext j ω
    simp only [Z, hb, ha]
  rw [hZe, hXe, hGe]
  have hN := AdamPositions.noise_stdNoise n 2
  have hw : ∑ l : Fin 2, (![1, 1] : Fin 2 → ℝ) l * (![1, 1] : Fin 2 → ℝ) l ≠ 0 := by
    simp [Fin.sum_univ_two]; norm_num
  have hbb : ∑ l : Fin 2, (![1, 0] : Fin 2 → ℝ) l * (![1, 0] : Fin 2 → ℝ) l = 1 := by simp [Fin.sum_univ_two]
  have hab : ∑ l : Fin 2, (![1, 1] : Fin 2 → ℝ) l * (![1, 0] : Fin 2 → ℝ) l = 1 := by simp [Fin.sum_univ_two]
  have hlaw0 : ∀ j ω, AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω = AdamPositions.noise n 2 j 0 ω :=
    fun j ω => by simp [AdamPositions.lin, Fin.sum_univ_two]
  have hX0 : ∀ j, HasLaw (AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j)) (gaussianReal 0 1) := fun j => by
    rw [show AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) = AdamPositions.noise n 2 j 0 from
      funext (hlaw0 j)]
    exact (hN j).law 0
  have hX4 : ∀ j, MemLp (AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j)) 4 := fun j =>
    (hX0 j).memLp (memLp_id_gaussianReal' 4 (by norm_num))
  have hμ : ∀ j, ∫ ω, AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω
      * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω) = 1 / Real.sqrt Real.pi := fun j => by
    rw [AdamPositions.stein_sign (hN j) ![1, 1] ![1, 0] hw, hab]
    have h2 : ∑ l : Fin 2, (![1, 1] : Fin 2 → ℝ) l * (![1, 1] : Fin 2 → ℝ) l = 2 := by
      simp [Fin.sum_univ_two]; norm_num
    rw [h2, Real.sqrt_div' 2 Real.pi_pos.le]
    have : 0 < Real.sqrt 2 := by positivity
    have : 0 < Real.sqrt Real.pi := Real.sqrt_pos.2 Real.pi_pos
    field_simp
  have hne := fun j => (hN j).lin_ne_zero_ae ![1, 1] hw
  have hsq : ∀ j k, ∫ ω, (AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω
      * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω)) ^ k
      = ∫ ω, AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω ^ k
          * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω) ^ k := fun j k => by
    simp only [mul_pow]
  have h4 : ∀ j, ∫ ω, AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω ^ 4 = 3 := fun j => by
    have := (hN j).integral_sq_lin_mul_lin ![1, 0] ![1, 0]
    rw [hbb, hbb] at this
    rw [show (3 : ℝ) = 1 * 1 + 2 * 1 ^ 2 by norm_num, ← this]
    congr 1; funext ω; ring
  have hpair : iIndepFun (fun j ω => (AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω,
      AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω)) :=
    (AdamPositions.noise_indep n 2).comp
      (fun _ (v : Fin 2 → ℝ) => (∑ l, (![1, 0] : Fin 2 → ℝ) l * v l, ∑ l, (![1, 1] : Fin 2 → ℝ) l * v l))
      (fun _ => by fun_prop)
  have hterm : ∀ j, MemLp (fun ω => AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω
      * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω)) 4 := fun j =>
    (hX4 j).of_le ((hX4 j).aestronglyMeasurable.mul ((Updates.measurable_real_sign.comp_aemeasurable
      ((hN j).memLp_lin ![1, 1]).aemeasurable).aestronglyMeasurable)) (ae_of_all _ fun ω => by
        simp only [Real.norm_eq_abs, abs_mul]
        exact mul_le_of_le_one_right (abs_nonneg _) (Updates.abs_real_sign_le_one _))
  refine ⟨fun j => (hN j).memLp_lin _, fun j => ((hN j).memLp_lin _).aemeasurable,
    fun j k hjk => hpair.indepFun hjk, fun j => by rw [(hN j).integral_sq_lin, hbb], hne, hμ,
    (AdamPositions.noise_indep n 2).comp (fun _ (v : Fin 2 → ℝ) => (∑ l, (![1, 0] : Fin 2 → ℝ) l * v l)
      * Real.sign (∑ l, (![1, 1] : Fin 2 → ℝ) l * v l))
      (fun _ => Measurable.mul (by fun_prop) (Updates.measurable_real_sign.comp (by fun_prop))),
    hterm, fun j => ((hN j).sign_term ![1, 1] ![1, 0] hw).2.2.trans hbb, fun j => ?_, fun j => ?_, ?_⟩
  · rw [hsq, ← h4 j]
    refine integral_congr_ae ((hne j).mono fun ω h => ?_)
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul (Real.sign _), Updates.real_sign_sq_of_ne_zero h]
    simp
  · refine mul_nonneg (by rw [hμ]; positivity) ?_
    rw [hsq]
    have hind01 : IndepFun (AdamPositions.noise n 2 j 0) (AdamPositions.noise n 2 j 1) :=
      (hN j).indep.indepFun (by decide)
    have h := third_moment_nonneg _ _ hind01 ((hN j).law 0) ((hN j).law 1)
    refine h.trans_eq (integral_congr_ae ((hne j).mono fun ω hω => ?_))
    have hs3 : Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω) ^ 3
        = Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω) := by
      rw [pow_succ, Updates.real_sign_sq_of_ne_zero hω, one_mul]
    rw [hs3, hlaw0]
    simp [AdamPositions.lin, Fin.sum_univ_two]
  · have := AdamPositions.witness_two_positions n
    have hrw : (fun ω : AdamPositions.NoiseSpace n 2 => ∑ j, AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω
        * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω))
        = fun ω => ∑ j, AdamPositions.lin (AdamPositions.idMat 2 0) (AdamPositions.noise n 2 j) ω *
          Real.sign (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k
            * AdamPositions.lin (AdamPositions.idMat 2 k) (AdamPositions.noise n 2 j) ω) := by
      funext ω
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [AdamPositions.lin, AdamPositions.idMat, Fin.sum_univ_two]
    rw [show (∫ ω, (∑ j, AdamPositions.lin ![1, 0] (AdamPositions.noise n 2 j) ω
        * Real.sign (AdamPositions.lin ![1, 1] (AdamPositions.noise n 2 j) ω)) ^ 2)
        = ∫ ω, (∑ j, AdamPositions.lin (AdamPositions.idMat 2 0) (AdamPositions.noise n 2 j) ω *
          Real.sign (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k
            * AdamPositions.lin (AdamPositions.idMat 2 k) (AdamPositions.noise n 2 j) ω)) ^ 2 by
        rw [← hrw], this, div_pow, one_pow, Real.sq_sqrt Real.pi_pos.le]
    ring

end TensorEngine.SignStein
