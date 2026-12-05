import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Gaussian

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

/-- Root-mean-square size of a width-indexed vector. -/
def rms {n : ℕ} (a : Fin n → ℝ) : ℝ := Real.sqrt (energy a)

theorem rms_nonneg {n : ℕ} (a : Fin n → ℝ) : 0 ≤ rms a := Real.sqrt_nonneg _

theorem rms_mono {n : ℕ} {a b : Fin n → ℝ} (h : ∀ i, |a i| ≤ |b i|) :
    rms a ≤ rms b := by
  apply Real.sqrt_le_sqrt
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro i _
  rw [← sq_abs (a i), ← sq_abs (b i)]
  exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2

theorem rms_smul {n : ℕ} (c : ℝ) (a : Fin n → ℝ) :
    rms (fun i => c * a i) = |c| * rms a := by
  simp only [rms, energy, mul_pow, ← Finset.mul_sum, mul_div_assoc,
    Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

theorem rms_const {n : ℕ} (c : ℝ) (hn : 0 < n) :
    rms (fun _ : Fin n => c) = |c| := by
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp [rms, energy, mul_div_cancel_left₀ _ hnR, Real.sqrt_sq_eq_abs]

theorem abs_average_mul_le {n : ℕ} (a b : Fin n → ℝ) :
    |(∑ i, a i * b i) / (n : ℝ)| ≤ rms a * rms b := by
  have hc := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
  rw [← sq_le_sq₀ (abs_nonneg _) (mul_nonneg (rms_nonneg _) (rms_nonneg _)), sq_abs, mul_pow]
  simp only [rms, Real.sq_sqrt (energy_nonneg _)]
  simp only [energy, div_pow]
  rw [div_mul_div_comm, ← sq (n : ℝ)]
  exact div_le_div_of_nonneg_right hc (sq_nonneg _)

theorem rms_add_le {n : ℕ} (a b : Fin n → ℝ) :
    rms (fun i => a i + b i) ≤ rms a + rms b := by
  have he : energy (fun i => a i + b i) =
      energy a + energy b + 2 * ((∑ i, a i * b i) / (n : ℝ)) := by
    have hh : (∑ i, (a i + b i) ^ 2) =
        (∑ i, a i ^ 2) + (∑ i, b i ^ 2) + 2 * ∑ i, a i * b i := by
      calc
        _ = ∑ i, (a i ^ 2 + b i ^ 2 + 2 * (a i * b i)) :=
          Finset.sum_congr rfl fun _ _ => by ring
        _ = _ := by simp only [Finset.sum_add_distrib, Finset.mul_sum]
    simp only [energy, hh]
    ring
  have hc := (le_abs_self _).trans (abs_average_mul_le a b)
  rw [← sq_le_sq₀ (rms_nonneg _) (add_nonneg (rms_nonneg _) (rms_nonneg _))]
  have hs (c : Fin n → ℝ) : rms c ^ 2 = energy c := Real.sq_sqrt (energy_nonneg c)
  rw [hs, he, add_sq, hs, hs]
  linarith

theorem rms_sum_le {ι : Type*} {n : ℕ} (S : Finset ι) (a : ι → Fin n → ℝ) :
    rms (fun j => ∑ i ∈ S, a i j) ≤ ∑ i ∈ S, rms (a i) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp [rms, energy]
  | insert i S hi ih =>
    simp only [Finset.sum_insert hi]
    exact (rms_add_le _ _).trans (add_le_add (le_refl _) ih)

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}

theorem tight_rms {a : ∀ n, Ω n → Fin n → ℝ} (h : Tight P (fun n x => energy (a n x))) :
    Tight P (fun n x => rms (a n x)) := by
  apply Tight.mono (tight_add (tight_const 1) h)
  exact .of_forall fun n x => by
    have hh := energy_nonneg (a n x)
    rw [abs_of_nonneg (rms_nonneg _), abs_of_nonneg (by linarith : 0 ≤ 1 + energy (a n x))]
    have hs := Real.sq_sqrt hh
    dsimp [rms]
    nlinarith [sq_nonneg (Real.sqrt (energy (a n x)) - 1)]

end TensorEngine.TopKLimit.FirstStepTie
