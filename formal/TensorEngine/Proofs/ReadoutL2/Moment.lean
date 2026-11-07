/- Exact second moment of the executed μP readout at init over the engine's init law (`Limits.weightLaw`).

   The output f = `out φ (1/n) (Ue E) (ve E) ξ` = (1/n) Σ_i v_i φ(h_i) is (1/n) times a sum of n iid row terms
   a(r) = v_r φ(h_r), with v_r ~ N(0, 1) independent of h_r ~ N(0, ‖ξ‖²/d) (`hinit_map`). So E f = 0
   (`readout_mean`) and E f² = (1/n) E_{Z ~ N(0, ‖ξ‖²/d)} φ(Z)² (`readout_second_moment`) for any φ ∈ L² of that
   Gaussian: exactly Θ(1/n) unless φ = 0 a.e., the engine's init output exponent −½ for the μP readout. -/
import TensorEngine.Proofs.ReadoutL2.Readout
import TensorEngine.Proofs.Programs.Training.Law

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.ReadoutL2

open Programs Programs.Training

variable {d : ℕ}

/-- The row term a(r) = v_r φ(h_r) of the readout sum. -/
def rowA (φ : ℝ → ℝ) (ξ : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := vrow r * φ (hrow ξ r)

lemma rowA_snoc (φ : ℝ → ℝ) (ξ : Fin d → ℝ) (q : (Fin d → ℝ) × ℝ) :
    rowA φ ξ (Fin.snoc (α := fun _ => ℝ) q.1 q.2) = φ (hinit ξ q.1) * q.2 := by
  simp [rowA, vrow, hrow, hinit, mul_comm]

lemma measurable_rowA {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ) : Measurable (rowA φ ξ) := by
  unfold rowA vrow hrow
  fun_prop

lemma measurable_hinit (ξ : Fin d → ℝ) : Measurable (hinit ξ) := by
  unfold hinit
  fun_prop

lemma memLp_hinit {φ : ℝ → ℝ} (ξ : Fin d → ℝ) (hφ : MemLp φ 2 (gaussianReal 0 (gram ξ ξ).toNNReal)) :
    MemLp (fun u => φ (hinit ξ u)) 2 (stdPi d) :=
  hφ.comp_measurePreserving ⟨measurable_hinit ξ, hinit_map ξ⟩

/-- Integrals over a row split as (U-part, readout entry) ~ N(0, I_d) ⊗ N(0, 1). -/
lemma integral_row {g : (Fin (d + 1) → ℝ) → ℝ} (hg : AEStronglyMeasurable g (stdPi (d + 1))) :
    ∫ r, g r ∂(stdPi (d + 1))
      = ∫ q, g (Fin.snoc (α := fun _ => ℝ) q.1 q.2) ∂((stdPi d).prod (gaussianReal 0 1)) := by
  rw [← (measurePreserving_snocRow d).map_eq] at hg ⊢
  exact integral_map (measurePreserving_snocRow d).measurable.aemeasurable hg

lemma integral_rowA {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ) :
    ∫ r, rowA φ ξ r ∂(stdPi (d + 1)) = 0 := by
  rw [integral_row (measurable_rowA hφm ξ).aestronglyMeasurable]
  simp only [rowA_snoc]
  rw [integral_prod_mul (fun u => φ (hinit ξ u)) (fun t => t), integral_id_gaussianReal, mul_zero]

lemma integral_rowA_sq {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ) :
    ∫ r, rowA φ ξ r ^ 2 ∂(stdPi (d + 1)) = ∫ u, φ (hinit ξ u) ^ 2 ∂(stdPi d) := by
  rw [integral_row ((measurable_rowA hφm ξ).pow_const 2).aestronglyMeasurable]
  simp only [rowA_snoc, mul_pow]
  rw [integral_prod_mul (fun u => φ (hinit ξ u) ^ 2) (fun t => t ^ 2),
    show (fun t : ℝ => t ^ 2) = fun t => t * t from funext fun t => sq t, gauss_m2, mul_one]

lemma memLp_rowA {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ)
    (hφ : MemLp φ 2 (gaussianReal 0 (gram ξ ξ).toNNReal)) : MemLp (rowA φ ξ) 2 (stdPi (d + 1)) := by
  have hm := measurable_rowA hφm ξ
  refine (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2 ?_
  have hmp := measurePreserving_snocRow d
  rw [← hmp.map_eq, integrable_map_measure (by rw [hmp.map_eq]; exact (hm.pow_const 2).aestronglyMeasurable)
    hmp.measurable.aemeasurable]
  have h := (memLp_hinit ξ hφ).integrable_sq.mul_prod ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq)
  refine h.congr (Filter.Eventually.of_forall fun q => ?_)
  simp only [Function.comp_apply, rowA_snoc, mul_pow, id]

/-- The executed readout is (1/n) times the sum of the row terms. -/
lemma out_eq_rowA {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) :
    out φ (1 / n) (Ue E) (ve E) ξ = 1 / n * ∑ i, rowA φ ξ (E i) := by
  rw [out_eq, mul_comm]
  simp [rowA, hid_apply, Ue, ve, vrow, hrow]

lemma memLp_eval_rowA {n : ℕ} {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ)
    (hφ : MemLp φ 2 (gaussianReal 0 (gram ξ ξ).toNNReal)) (i : Fin n) :
    MemLp (fun E : Fin n → Fin (d + 1) → ℝ => rowA φ ξ (E i)) 2 (Limits.weightLaw n (d + 1)) :=
  (memLp_rowA hφm ξ hφ).comp_measurePreserving (measurePreserving_eval (fun _ => stdPi (d + 1)) i)

/-- **Readout mean at init:** E f = 0. -/
theorem readout_mean {n : ℕ} {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ)
    (hφ : MemLp φ 2 (gaussianReal 0 (gram ξ ξ).toNNReal)) :
    ∫ E, out φ (1 / n) (Ue E) (ve E) ξ ∂(Limits.weightLaw n (d + 1)) = 0 := by
  simp only [out_eq_rowA]
  rw [integral_const_mul, integral_finsetSum _ fun i _ => (memLp_eval_rowA hφm ξ hφ i).integrable one_le_two]
  refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun i _ => ?_)
  rw [← integral_rowA hφm ξ, ← (measurePreserving_eval (fun _ => stdPi (d + 1)) i).map_eq,
    integral_map (measurable_pi_apply i).aemeasurable (measurable_rowA hφm ξ).aestronglyMeasurable]
  rfl

/-- **Exact second moment of the μP readout at init (output exponent −½):**
    E f² = (1/n) E_{Z ~ N(0, ‖ξ‖²/d)} φ(Z)². -/
theorem readout_second_moment {n : ℕ} {φ : ℝ → ℝ} (hφm : Measurable φ) (ξ : Fin d → ℝ)
    (hφ : MemLp φ 2 (gaussianReal 0 (gram ξ ξ).toNNReal)) :
    ∫ E, out φ (1 / n) (Ue E) (ve E) ξ ^ 2 ∂(Limits.weightLaw n (d + 1))
      = (∫ z, φ z ^ 2 ∂(gaussianReal 0 (gram ξ ξ).toNNReal)) / n := by
  set W := Limits.weightLaw n (d + 1)
  set X : Fin n → (Fin n → Fin (d + 1) → ℝ) → ℝ := fun i E => rowA φ ξ (E i)
  have hX : ∀ i ∈ (univ : Finset (Fin n)), MemLp (X i) 2 W := fun i _ => memLp_eval_rowA hφm ξ hφ i
  have hind : iIndepFun X W :=
    (iIndepFun_pi (X := fun _ (y : Fin (d + 1) → ℝ) => y) (fun _ => aemeasurable_id)).comp
      (fun _ => rowA φ ξ) (fun _ => measurable_rowA hφm ξ)
  have hsum : (fun E => ∑ i, X i E) = ∑ i, X i := by
    funext E
    rw [Finset.sum_apply]
  have hvar : Var[∑ i, X i; W] = n * ∫ u, φ (hinit ξ u) ^ 2 ∂(stdPi d) := by
    rw [IndepFun.variance_sum hX fun i _ j _ hij => hind.indepFun hij]
    have hvi : ∀ i, Var[X i; W] = ∫ u, φ (hinit ξ u) ^ 2 ∂(stdPi d) := by
      intro i
      have hmp : MeasurePreserving (fun E : Fin n → Fin (d + 1) → ℝ => E i) W (stdPi (d + 1)) :=
        measurePreserving_eval (fun _ : Fin n => stdPi (d + 1)) i
      have h := variance_map (μ := W) (X := rowA φ ξ) (Y := fun E => E i)
        (by rw [hmp.map_eq]; exact (measurable_rowA hφm ξ).aemeasurable) hmp.measurable.aemeasurable
      rw [hmp.map_eq] at h
      rw [show X i = rowA φ ξ ∘ fun E => E i from rfl, ← h, variance_eq_sub (memLp_rowA hφm ξ hφ)]
      simp only [Pi.pow_apply]
      rw [integral_rowA_sq hφm ξ, integral_rowA hφm ξ]
      ring
    simp [hvi]
  have hf : MemLp (fun E => out φ (1 / n) (Ue E) (ve E) ξ) 2 W := by
    simp only [out_eq_rowA]
    exact (memLp_finsetSum _ fun i _ => hX i (mem_univ i)).const_mul _
  have hv := variance_eq_sub hf
  rw [readout_mean hφm ξ hφ] at hv
  simp only [Pi.pow_apply] at hv
  rw [← integral_hinit_sq_eq hφm ξ, ← sub_zero (∫ E, _ ∂W), ← zero_pow two_ne_zero, ← hv]
  simp only [out_eq_rowA]
  rw [variance_const_mul, hsum, hvar]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp

/-- Witness: n = 2, d = 1, ξ = 1, φ = id: E f² = 1/2. -/
theorem readout_second_moment_witness :
    ∫ E, out id (1 / 2) (Ue E) (ve E) ![1] ^ 2 ∂(Limits.weightLaw 2 2) = 1 / 2 := by
  have hg : (gram (![1] : Fin 1 → ℝ) ![1]).toNNReal = 1 := by
    simp [gram]
  have h := readout_second_moment (n := 2) measurable_id (![1] : Fin 1 → ℝ)
    (by rw [hg]; exact memLp_id_gaussianReal 2)
  rw [hg] at h
  simp only [Nat.cast_ofNat] at h
  refine h.trans ?_
  rw [show (fun z : ℝ => id z ^ 2) = fun z => z * z from funext fun z => sq z, gauss_m2]

end TensorEngine.ReadoutL2
