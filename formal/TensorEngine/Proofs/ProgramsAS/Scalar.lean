/- Width-dependent scalars on the rank-free route at the claim level (`netsor_initial_scalars`; the proof is
   `scalar_master_I` in `Stable.lean`), and the witness class c_i · g(u) (`stableLipAt_coord_mul`). -/
import TensorEngine.Generated.ProgramsAS
import TensorEngine.Proofs.ProgramsAS.InvSq
import TensorEngine.Proofs.ProgramsAS.Stable

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate

open Limits (PseudoLipschitz)
open Programs (Idx matsLaw stdPi)

/-- **Witness.** A coefficient times a pseudo-Lipschitz function of degree q of the row, m_i · g(u), is
    Lipschitz-stable of degree q at every m0 (e.g. a scalar c → c₀ times act(h), q = 0, or times a moment summand,
    q = 1). -/
lemma stableLipAt_coord_mul {q a k : ℕ} (i : Fin a) {g : (Fin k → ℝ) → ℝ} {L : ℝ} (hg : PseudoLipschitz g L q)
    (m0 : Fin a → ℝ) : StableLipAt q (fun m u => m i * g u) m0 := by
  refine ⟨1, (‖m0‖ + 1) * |L| + (|g 0| + |L|), q + 1, one_pos, fun m u u' hm => ?_⟩
  set X := 1 + ‖u‖ + ‖u'‖
  set Y := 1 + ‖u'‖
  set δ := ‖m - m0‖
  have hX : 1 ≤ X := by linarith [norm_nonneg u, norm_nonneg u']
  have hY : 1 ≤ Y := by linarith [norm_nonneg u']
  have hXq : 1 ≤ X ^ q := one_le_pow₀ hX
  have hYq : 1 ≤ Y ^ (q + 1) := one_le_pow₀ hY
  have hd : 0 ≤ δ := norm_nonneg _
  have hmin : δ ≤ min 1 (δ + ‖u - u'‖) := le_min hm (le_add_of_nonneg_right (norm_nonneg _))
  have hmi : |m i| ≤ ‖m0‖ + 1 := by
    have h1 := norm_le_pi_norm m i
    have h2 : ‖m‖ ≤ ‖m0‖ + δ := by
      calc ‖m‖ = ‖m0 + (m - m0)‖ := by rw [add_sub_cancel]
        _ ≤ ‖m0‖ + δ := norm_add_le _ _
    rw [Real.norm_eq_abs] at h1
    linarith
  have hdi : |m i - m0 i| ≤ δ := by
    have := norm_le_pi_norm (m - m0) i
    rwa [Pi.sub_apply, Real.norm_eq_abs] at this
  have hgu : |g u - g u'| ≤ |L| * X ^ q * ‖u - u'‖ :=
    (hg u u').trans (by gcongr; exact le_abs_self L)
  have hg0 : |g u'| ≤ (|g 0| + |L|) * Y ^ (q + 1) := by
    have h1 := hg u' 0
    simp only [norm_zero, add_zero, sub_zero] at h1
    have h2 : (1 + ‖u'‖) ^ q * ‖u'‖ ≤ Y ^ (q + 1) := by
      rw [pow_succ]
      gcongr
      linarith
    have h3 : |g u'| ≤ |g 0| + |L| * ((1 + ‖u'‖) ^ q * ‖u'‖) := by
      have := abs_sub_abs_le_abs_sub (g u') (g 0)
      have h4 : L * (1 + ‖u'‖) ^ q * ‖u'‖ ≤ |L| * ((1 + ‖u'‖) ^ q * ‖u'‖) := by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity)
      linarith
    calc |g u'| ≤ |g 0| + |L| * Y ^ (q + 1) := h3.trans (by gcongr)
      _ ≤ |g 0| * Y ^ (q + 1) + |L| * Y ^ (q + 1) := by nlinarith [abs_nonneg (g 0)]
      _ = _ := by ring
  have hsplit : m i * g u - m0 i * g u' = m i * (g u - g u') + (m i - m0 i) * g u' := by ring
  rw [hsplit]
  have hA : |m i * (g u - g u')| ≤ (‖m0‖ + 1) * |L| * X ^ q * ‖u - u'‖ := by
    rw [abs_mul]
    calc |m i| * |g u - g u'| ≤ (‖m0‖ + 1) * (|L| * X ^ q * ‖u - u'‖) :=
          mul_le_mul hmi hgu (abs_nonneg _) (by positivity)
      _ = _ := by ring
  have hB : |(m i - m0 i) * g u'| ≤ (|g 0| + |L|) * X ^ q * (Y ^ (q + 1) * min 1 (δ + ‖u - u'‖)) := by
    rw [abs_mul]
    calc |m i - m0 i| * |g u'| ≤ min 1 (δ + ‖u - u'‖) * ((|g 0| + |L|) * Y ^ (q + 1)) :=
          mul_le_mul (hdi.trans hmin) hg0 (abs_nonneg _) (le_trans hd hmin)
      _ ≤ X ^ q * (min 1 (δ + ‖u - u'‖) * ((|g 0| + |L|) * Y ^ (q + 1))) :=
          le_mul_of_one_le_left (by positivity) hXq
      _ = _ := by ring
  have hC : 0 ≤ (‖m0‖ + 1) * |L| := by positivity
  have hD : 0 ≤ |g 0| + |L| := by positivity
  have hE : 0 ≤ X ^ q * ‖u - u'‖ := by positivity
  have hF : 0 ≤ X ^ q * (Y ^ (q + 1) * min 1 (δ + ‖u - u'‖)) :=
    mul_nonneg (by positivity) (mul_nonneg (by positivity) (le_trans hd hmin))
  calc |m i * (g u - g u') + (m i - m0 i) * g u'|
      ≤ |m i * (g u - g u')| + |(m i - m0 i) * g u'| := abs_add_le _ _
    _ ≤ (‖m0‖ + 1) * |L| * X ^ q * ‖u - u'‖ + (|g 0| + |L|) * X ^ q * (Y ^ (q + 1) * min 1 (δ + ‖u - u'‖)) :=
        add_le_add hA hB
    _ ≤ ((‖m0‖ + 1) * |L| + (|g 0| + |L|)) * X ^ q * (‖u - u'‖ + Y ^ (q + 1) * min 1 (δ + ‖u - u'‖)) := by
        nlinarith [mul_nonneg hC hF, mul_nonneg hD hE]

/-- **Master theorem with width-dependent scalars, no rank hypothesis, bad events in every rate ideal and a.s.** -/
theorem netsor_initial_scalars : TensorEngine.netsor_initial_scalars_identity := by
  refine ⟨fun i g k q L hg m0 => stableLipAt_coord_mul (Fin.castAdd k i) hg m0, ?_⟩
  intro M r mat tr σ φ ψ c c₀ K hc hφ hψ
  refine ⟨fun I hI => scalar_master_I mat tr σ hI hc hφ hψ, fun P W hW hlaw => ?_⟩
  obtain ⟨h1, h2⟩ := scalar_master_I mat tr σ rateIdeal_invSqRate hc hφ hψ
  exact ⟨fun f L hf => ae_tendsto_of_invSq (μ := fun n => matsLaw M n) (h1 f L hf) P W hW hlaw,
    ae_all_tendsto_of_invSq (K := K) (μ := fun n => matsLaw M n) h2 P W hW hlaw⟩

end TensorEngine.ProgramsAS
