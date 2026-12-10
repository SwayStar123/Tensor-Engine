import TensorEngine.Proofs.Programs.Outer.Master

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterAS

open Limits (PLn)

/-- Arguments of an OuterNonlin after fixing its initial scalars. -/
abbrev Slots (k r : ℕ) := (Fin (k + k) → ℝ) × (Fin r → Fin (k + k) → ℝ)

/-- Outer kernels can read the initial scalars at every instruction. -/
structure ScalarKernels (d : ℕ) where
  order : ℕ → ℕ
  kernel : (Fin d → ℝ) → Outer.Kern order
  regular : ∀ k, ∃ (L : ℝ) (p : ℕ),
    PLn (fun x : (Fin d → ℝ) × Slots k (order k) => kernel x.1 k x.2.1 x.2.2) L p

/-- Matrix encoding used by the Gaussian concentration estimates. -/
structure ScalarProgram (M d : ℕ) extends ScalarKernels d where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  scale : ℕ → ℝ

variable {M d : ℕ} (P : ScalarProgram M d)

/-- The same scalar draw is used for every read in this execution. -/
abbrev ScalarProgram.rows (K : ℕ) (c : Fin d → ℝ) :=
  Outer.exRows P.mat P.tr P.scale P.order (P.kernel c) K

/-- An empirical PL readout includes Avg of any vector by coordinate projection. -/
def ScalarProgram.avg {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ) (c : Fin d → ℝ) (n : ℕ)
    (W : Idx M n → ℝ) : ℝ := (∑ i, f (P.rows K c n W i)) / n

/-- The frozen prefix uses the same deterministic scalar tuple as its ket average. -/
abbrev ScalarProgram.ketRow (c : Fin d → ℝ) (K k : ℕ) :=
  Outer.ket P.mat P.tr P.scale P.order (P.kernel c) K k

/-- The G-var ket Z_k of line k (MatMul output, initial vector, 0 on a register line) at the latent row ξ. -/
abbrev ScalarProgram.ketZ (c : Fin d → ℝ) {K : ℕ} (ξ : Fin K → ℝ) (k : Fin K) : ℝ :=
  P.ketRow c K K ξ (Fin.castAdd K k)

/-- The ket x̃^k = σ_k H_k of the vector line k multiplies, H_k its register ket. -/
abbrev ScalarProgram.ketIn (c : Fin d → ℝ) {K : ℕ} (ξ : Fin K → ℝ) (k : Fin K) : ℝ :=
  P.scale k * P.ketRow c K K ξ (Fin.natAdd K k)

/-- The integration uses the ket of the program at the deterministic limiting scalars. -/
def ScalarProgram.ketAvg {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ) (c : Fin d → ℝ) : ℝ :=
  ∫ ξ, f (P.ketRow c K K ξ) ∂stdPi K

/-- Freezing a scalar in a cube gives common growth and PL constants at each line. -/
theorem kernel_bounds_on_cube (k : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ (A L : ℝ) (p : ℕ), 0 ≤ L ∧ ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      |P.kernel c k 0 0| ≤ A ∧
      PLn (fun x : Slots k (P.order k) => P.kernel c k x.1 x.2) L p := by
  obtain ⟨L, p, hK⟩ := P.regular k
  refine ⟨(|P.kernel 0 k 0 0| + |L|) * (1 + B) ^ (p + 1),
    |L| * (1 + 2 * B) ^ p, p, by positivity, ?_⟩
  intro c hc
  constructor
  · -- At zero slots, the scalar cube bounds the norm in the joint growth estimate.
    have h0 : ‖(c, (0 : Slots k (P.order k)))‖ ≤ B := by
      rw [Prod.norm_mk, norm_zero]
      exact max_le hc hB
    refine (hK.growth (c, (0 : Slots k (P.order k)))).trans ?_
    exact mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add (le_refl (1 : ℝ)) h0) (p + 1)) (by positivity)
  · intro x y
    -- The frozen scalar cancels in the product distance.
    have hd : ‖(c, x) - (c, y)‖ = ‖x - y‖ := by
      change max ‖c - c‖ ‖x - y‖ = ‖x - y‖
      rw [sub_self, norm_zero, max_eq_right (norm_nonneg _)]
    -- Factor the cube radius out of the joint PL weight before taking its power.
    have hpair (z : Slots k (P.order k)) : ‖(c, z)‖ ≤ B + ‖z‖ := by
      rw [Prod.norm_mk]
      exact max_le (by linarith only [hc, norm_nonneg z]) (by linarith only [hB])
    have hw : 1 + ‖(c, x)‖ + ‖(c, y)‖ ≤ (1 + 2 * B) * (1 + ‖x‖ + ‖y‖) := by
      nlinarith only [hpair x, hpair y, mul_nonneg hB (norm_nonneg x), mul_nonneg hB (norm_nonneg y)]
    have hpow := pow_le_pow_left₀ (by positivity) hw p
    rw [mul_pow] at hpow
    have h := hK.abs (c, x) (c, y)
    rw [hd] at h
    simpa only [mul_assoc] using h.trans
      (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow (abs_nonneg L)) (norm_nonneg (x - y)))

theorem kernPL_at (c : Fin d → ℝ) : Outer.KernPL P.order (P.kernel c) := by
  intro k
  obtain ⟨_, L, p, _, h⟩ := kernel_bounds_on_cube P k (norm_nonneg c)
  exact ⟨L, p, (h c le_rfl).2⟩

end TensorEngine.Programs.OuterAS
