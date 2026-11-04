/- Linear forms of a standard Gaussian vector: second moments, projection along a direction
   (`integral_proj_lin`, from `Blocks.integral_mul_perp`), and independence of a coordinate the form does not read. -/
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.OddGauss

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs

/-- E[(A·ξ_e)(B·ξ_e)] = A·B for an injective coordinate map e. -/
lemma integral_lin_mul_lin {N n : ℕ} {e : Fin n → Fin N} (he : Function.Injective e) (A B : Fin n → ℝ) :
    ∫ ξ, (∑ b, A b * ξ (e b)) * (∑ b, B b * ξ (e b)) ∂(stdPi N) = ∑ b, A b * B b := by
  have hint : ∀ b b', Integrable (fun ξ : Fin N → ℝ => A b * B b' * (ξ (e b) * ξ (e b'))) (stdPi N) := fun b b' =>
    (GenX.integrable_mul_plx (GenX.plx_coord _) (GenX.plx_coord _)).const_mul _
  have h : ∀ ξ : Fin N → ℝ, (∑ b, A b * ξ (e b)) * (∑ b, B b * ξ (e b))
      = ∑ b, ∑ b', A b * B b' * (ξ (e b) * ξ (e b')) := fun ξ => by
    rw [sum_mul_sum]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  simp_rw [h]
  rw [integral_finsetSum _ fun b _ => integrable_finsetSum _ fun b' _ => hint b b']
  refine sum_congr rfl fun b _ => ?_
  rw [integral_finsetSum _ fun b' _ => hint b b', sum_eq_single b (fun b' _ hb' => by
    rw [integral_const_mul, integral_coord_mul, ite_eq_right fun h => hb' (he h).symm, mul_zero]) (by simp)]
  rw [integral_const_mul, integral_coord_mul, ite_eq_left rfl, mul_one]

lemma sum_mul_sub_smul {n : ℕ} (M L : Fin n → ℝ) (l : ℝ) :
    ∑ b, M b * (L b - l * M b) = ∑ b, M b * L b - l * ∑ b, M b * M b := by
  rw [mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

/-- **Projecting w onto v**: E[f(k·ξ_e) w·ξ_e] = l E[f(k·ξ_e) v·ξ_e] when w − l v ⊥ every k_i (e injective). -/
lemma integral_proj_lin {N n t : ℕ} {e : Fin n → Fin N} (he : Function.Injective e) (k : Fin t → Fin n → ℝ)
    (f : (Fin t → ℝ) → ℝ) (hf : Measurable f) (hF : GenX.Plx fun ξ => f fun i => ∑ b, k i b * ξ (e b))
    {v w : Fin n → ℝ} (l : ℝ) (h : ∀ i, ∑ b, k i b * (w b - l * v b) = 0) :
    ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, w b * ξ (e b) ∂(stdPi N)
      = l * ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, v b * ξ (e b) ∂(stdPi N) := by
  have hlin : ∀ a : Fin n → ℝ, GenX.Plx fun ξ : Fin N → ℝ => ∑ b, a b * ξ (e b) := fun a =>
    LocPL.finset_sum (F := fun b _ ξ => a b * ξ (e b)) _ fun _ _ => (GenX.plx_const _).mul (GenX.plx_coord _)
  have hw : ∀ ξ : Fin N → ℝ, ∑ b, w b * ξ (e b) = l * ∑ b, v b * ξ (e b) + ∑ b, (w b - l * v b) * ξ (e b) :=
    fun ξ => by
      rw [mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
  simp only [hw, mul_add]
  rw [integral_add (by simpa only [mul_left_comm] using (GenX.integrable_mul_plx hF (hlin v)).const_mul l)
    (GenX.integrable_mul_plx hF (hlin _)), Blocks.integral_mul_perp e he k _ h f hf, add_zero, ← integral_const_mul]
  exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)

/-- A linear form without a j coefficient does not read ξ_j. -/
lemma lin_update {N : ℕ} (A : Fin N → ℝ) {j : Fin N} (hA : A j = 0) (ξ : Fin N → ℝ) (x : ℝ) :
    ∑ i, A i * Function.update ξ j x i = ∑ i, A i * ξ i :=
  sum_congr rfl fun i _ => by
    by_cases h : i = j
    · rw [h, hA, zero_mul, zero_mul]
    · rw [Function.update_of_ne h]

lemma plx_lin {N : ℕ} (A : Fin N → ℝ) : GenX.Plx fun ξ : Fin N → ℝ => ∑ i, A i * ξ i :=
  LocPL.finset_sum (F := fun i _ ξ => A i * ξ i) _ fun _ _ => (GenX.plx_const _).mul (GenX.plx_coord _)

/-- E[ξ_j F] = 0 for F linear without a j coefficient, or ψ of such a form. -/
lemma integral_coord_lin {N : ℕ} (A : Fin N → ℝ) {j : Fin N} (hA : A j = 0) (f : ℝ → ℝ)
    (hf : GenX.Plx fun ξ : Fin N → ℝ => f (∑ i, A i * ξ i)) :
    ∫ ξ, ξ j * f (∑ i, A i * ξ i) ∂(stdPi N) = 0 := by
  obtain ⟨_, _, hpl⟩ := hf.pl
  exact GenX.integral_coord_mul_eq_zero j hpl fun ξ x => by rw [lin_update A hA]

lemma flipA_single {N : ℕ} (j : Fin N) (ξ : Fin N → ℝ) : flipA {j} ξ = Function.update ξ j (-ξ j) := by
  funext i
  by_cases h : i = j
  · subst h
    simp [flipA]
  · simp [flipA, h]

/-- A linear form without a j coefficient does not see the sign of ξ_j. -/
lemma lin_flipA {N : ℕ} (A : Fin N → ℝ) {j : Fin N} (hA : A j = 0) (ξ : Fin N → ℝ) :
    ∑ i, A i * flipA {j} ξ i = ∑ i, A i * ξ i := by
  rw [flipA_single, lin_update A hA]

end TensorEngine.Programs
