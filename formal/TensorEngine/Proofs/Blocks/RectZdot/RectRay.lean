/- The class-level Ż coefficient under proportional growth (`rect_ray_witness`): the exact adjoint identity and the limit
   ρ E[ξ act(ξ)] for matrix sizes n_O(n) / n_I(n) → ρ ∈ (0, ∞) (irrational ρ included; fans growing at different rates
   are not covered). The hidden layer g1 = U 1/√n_I has iid N(0, 1) coordinates at every size
   (`Limits.map_linear_gaussian`), so its row average is an iid LLN (`Programs.lln_rows`) along n_O(n) → ∞. -/
import TensorEngine.Proofs.Blocks.ClassExp

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- The hidden layer g1 = U 1/√d as a one-column array. -/
def rayG1 (m d : ℕ) (U : Fin m → Fin d → ℝ) : Fin m → Fin 1 → ℝ :=
  fun i _ => Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i

/-- g1 has iid N(0, 1) coordinates at every size d ≥ 1. -/
lemma rayG1_law (m d : ℕ) (hd : 0 < d) : (Limits.weightLaw m d).map (rayG1 m d) = Limits.weightLaw m 1 := by
  have hv : (1 / Real.sqrt d) ^ 2 * ∑ _j : Fin d, ((fun _ => (1 : ℝ)) _j) ^ 2 = 1 := by
    have hd' : (0 : ℝ) < d := by exact_mod_cast hd
    simp [Real.sq_sqrt hd'.le]
    field_simp
  have h1 := Limits.map_linear_gaussian (m := m) (d := d) (1 / Real.sqrt d) (fun _ => (1 : ℝ))
  rw [hv, Real.toNNReal_one] at h1
  have hE : Measurable (fun (y : Fin m → ℝ) (i : Fin m) (_ : Fin 1) => y i) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => measurable_pi_apply i
  have hcomp : rayG1 m d = (fun (y : Fin m → ℝ) (i : Fin m) (_ : Fin 1) => y i) ∘
      (fun U : Fin m → Fin d → ℝ => Ops.linear (1 / Real.sqrt d) U (fun _ => 1)) := rfl
  have hlin : Measurable (fun U : Fin m → Fin d → ℝ => Ops.linear (1 / Real.sqrt d) U (fun _ => 1)) := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  rw [hcomp, ← Measure.map_map hE hlin, h1]
  have h2 := Measure.pi_map_pi (μ := fun _ : Fin m => gaussianReal 0 1)
    (f := fun _ (z : ℝ) (_ : Fin 1) => z) (fun _ => (measurable_pi_iff.2 fun _ => measurable_id).aemeasurable)
  have h3 : (gaussianReal 0 1).map (fun (z : ℝ) (_ : Fin 1) => z) = Measure.pi fun _ : Fin 1 => gaussianReal 0 1 := by
    have := (measurePreserving_funUnique (gaussianReal 0 1) (Fin 1)).symm
    exact this.map_eq
  simp only [h3] at h2
  exact h2

/-- The exact adjoint identity, for every size and every U. -/
lemma ray_adjoint (m d : ℕ) (act : ℝ → ℝ) (U : Fin m → Fin d → ℝ) :
    (∑ j, Ops.linearT (1 / Real.sqrt d) U (fun i => act (Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i)) j) / d
      = (m : ℝ) / d * ((∑ i, act (Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i)
          * Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i) / m) := by
  have hsum : ∑ j, Ops.linearT (1 / Real.sqrt d) U (fun i => act (Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i)) j
      = ∑ i, act (Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i) * Ops.linear (1 / Real.sqrt d) U (fun _ => 1) i := by
    simp only [Ops.linearT_apply, Ops.linear_apply, mul_one]
    rw [← Finset.sum_mul, Finset.sum_comm, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.mul_sum]
    ring
  rw [hsum]
  by_cases hm : m = 0
  · subst hm
    simp
  · have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm
    by_cases hd : (d : ℝ) = 0
    · simp [hd]
    · field_simp

/-- **The class-level Ż coefficient under proportional growth.** U an n_O × n_I matrix of iid N(0, 1), used forward
    on 1 and transposed on its output after `act`. Exactly, the mean of g2 over its n_I coordinates is (n_O / n_I) times
    the mean of act(g1) g1; for any sizes with n_I → ∞ and n_O / n_I → ρ ∈ (0, ∞) (irrational ρ included) it converges
    in probability to ρ E[ξ act(ξ)]. Rays where the fans grow at different rates are not covered. -/
theorem rect_ray_witness (nO nI : ℕ → ℕ) (ρ : ℝ) (hρ : 0 < ρ) (hI : Tendsto nI atTop atTop)
    (hr : Tendsto (fun n => (nO n : ℝ) / nI n) atTop (𝓝 ρ)) (act : ℝ → ℝ) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) :
    (∀ n (U : Fin (nO n) → Fin (nI n) → ℝ),
      (∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
          (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n
        = (nO n : ℝ) / nI n * ((∑ i, act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)
            * Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i) / nO n)) ∧
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Limits.weightLaw (nO n) (nI n)
      {U | ε ≤ |(∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
          (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n
        - ρ * ∫ x, act x * x ∂(gaussianReal 0 1)|}) atTop (𝓝 0) := by
  refine ⟨fun n U => ray_adjoint (nO n) (nI n) act U, fun ε hε => ?_⟩
  -- nO n → ∞
  have hnO : Tendsto nO atTop atTop := by
    rw [← tendsto_natCast_atTop_iff (R := ℝ)]
    have h1 : Tendsto (fun n => ((nO n : ℝ) / nI n) * (nI n : ℝ)) atTop atTop :=
      Tendsto.pos_mul_atTop hρ hr ((tendsto_natCast_atTop_iff (R := ℝ)).2 hI)
    refine h1.congr' ?_
    filter_upwards [hI.eventually_gt_atTop 0] with n hn
    have : (nI n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp
  -- the LLN for the one-column rows
  set c : ℝ := ∫ x, act x * x ∂(gaussianReal 0 1) with hc
  obtain ⟨L, p, hf⟩ := plx_ea_term 1 act Ca hCa ha 0
  have hact : Continuous act :=
    (LipschitzWith.of_dist_le_mul (K := ⟨Ca, hCa⟩) fun x y => by
      rw [Real.dist_eq, Real.dist_eq]
      exact ha x y).continuous
  have hint : ∫ ξ, act (ξ 0) * ξ 0 ∂(stdPi 1) = c :=
    integral_comp_eval (μ := fun _ : Fin 1 => gaussianReal 0 1) (i := 0) (f := fun z : ℝ => act z * z)
      (hact.mul continuous_id).aestronglyMeasurable
  have hcv : ∀ δ : ℝ, 0 < δ → Tendsto (fun n => Limits.weightLaw (nO n) 1
      {E | δ ≤ |(∑ i, act (E i 0) * E i 0) / (nO n : ℝ) - c|}) atTop (𝓝 0) := fun δ hδ => by
    have := lln_rows hf δ hδ
    rw [show (∫ ξ, (fun v : Fin 1 → ℝ => act (v 0) * v 0) ξ ∂(stdPi 1)) = c from hint] at this
    exact this.comp hnO
  -- constants
  set δ : ℝ := ε / (2 * (ρ + 1)) with hδdef
  have hδ : 0 < δ := by positivity
  have hev : ∀ᶠ n in atTop, |(nO n : ℝ) / nI n - ρ| * |c| < ε / 2 ∧ |(nO n : ℝ) / nI n - ρ| < 1 := by
    have h1 : Tendsto (fun n => |(nO n : ℝ) / nI n - ρ|) atTop (𝓝 0) := by
      simpa using (tendsto_sub_nhds_zero_iff.2 hr).abs
    have h2 : Tendsto (fun n => |(nO n : ℝ) / nI n - ρ| * |c|) atTop (𝓝 0) := by
      simpa using h1.mul_const |c|
    exact (h2.eventually (gt_mem_nhds (by linarith))).and (h1.eventually (gt_mem_nhds one_pos))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hcv δ hδ)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hev, hI.eventually_gt_atTop 0] with n ⟨hn1, hn2⟩ hnI
  set r : ℝ := (nO n : ℝ) / nI n with hrdef
  have hr1 : |r| ≤ ρ + 1 := by
    have := abs_sub_abs_le_abs_sub r ρ
    rw [abs_of_pos hρ] at this
    linarith
  have hlin : Measurable (rayG1 (nO n) (nI n)) := by
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => ?_
    simp only [rayG1, Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  have hB : MeasurableSet {E : Fin (nO n) → Fin 1 → ℝ | δ ≤ |(∑ i, act (E i 0) * E i 0) / (nO n : ℝ) - c|} :=
    measurableSet_le measurable_const (((Finset.measurable_sum _ fun i _ =>
      (hact.measurable.comp ((measurable_pi_apply 0).comp (measurable_pi_apply i))).mul
        ((measurable_pi_apply 0).comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have hsub : {U : Fin (nO n) → Fin (nI n) → ℝ | ε ≤ |(∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
          (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n - ρ * c|}
      ⊆ rayG1 (nO n) (nI n) ⁻¹' {E | δ ≤ |(∑ i, act (E i 0) * E i 0) / (nO n : ℝ) - c|} := by
    intro U hU
    simp only [Set.mem_ofPred_eq] at hU
    rw [ray_adjoint] at hU
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, rayG1]
    by_contra hcon
    rw [not_le] at hcon
    set A : ℝ := (∑ i, act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)
      * Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i) / nO n
    have hdec : r * A - ρ * c = r * (A - c) + (r - ρ) * c := by ring
    have h3 : |r * A - ρ * c| ≤ |r| * |A - c| + |r - ρ| * |c| := by
      rw [hdec]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
    have h4 : |r| * |A - c| < ε / 2 := by
      calc |r| * |A - c| ≤ (ρ + 1) * |A - c| := mul_le_mul_of_nonneg_right hr1 (abs_nonneg _)
        _ < (ρ + 1) * δ := mul_lt_mul_of_pos_left hcon (by linarith)
        _ = ε / 2 := by rw [hδdef]; field_simp
    linarith
  calc Limits.weightLaw (nO n) (nI n) _ ≤ Limits.weightLaw (nO n) (nI n)
        (rayG1 (nO n) (nI n) ⁻¹' {E | δ ≤ |(∑ i, act (E i 0) * E i 0) / (nO n : ℝ) - c|}) := measure_mono hsub
    _ = Limits.weightLaw (nO n) 1 {E | δ ≤ |(∑ i, act (E i 0) * E i 0) / (nO n : ℝ) - c|} := by
        rw [← Measure.map_apply hlin hB, rayG1_law _ _ hnI]

end TensorEngine.Blocks
