/- At initialisation the limit of the norm input's mean square is the Gaussian second moment of the activation:
   μ*_0 = E act(Z)², Z ~ N(0, 1) (`momStarN_mu_zero`). The first-layer pre-activation h1_0 = g_0 is the first use of its matrix
   with constant input 1, so its limit coordinate is the standard Gaussian coordinate ξ_0. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Limit
import TensorEngine.Proofs.NormLimit.Prog
import TensorEngine.Proofs.Programs.NonSmooth.MlpInit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Init

variable (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ)

lemma phiN_lt_two {k : ℕ} (hk : k < 2) (m u : Fin k → ℝ) : phiN act dact dl s η γ T k m u = 1 := by
  unfold phiN
  rw [if_neg (fun h => by omega), if_neg (fun h => by omega)]

lemma gramN_one {K k : ℕ} (hk : k < 2) :
    GenX.gramG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) k
      (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T) K k) k k = 1 := by
  unfold GenX.gramG GenX.inpM
  simp only [dif_pos le_rfl, phiN_lt_two act dact dl s η γ T hk, mul_one]
  simp

lemma matN_zero_first : ∀ t < 0, matN T t ≠ matN T 0 := fun t ht => absurd ht (Nat.not_lt_zero t)

lemma clsN_zero_first : ∀ t < 0, cls (matN T) (trN T) t ≠ cls (matN T) (trN T) 0 :=
  fun t ht => absurd ht (Nat.not_lt_zero t)

/-- The first G-var, in the limit row map, is the standard Gaussian coordinate ξ_0, at every later stage. -/
lemma zG_N_first {K m : ℕ} (hm : 1 ≤ m) (ξ : Fin m → ℝ) :
    GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) m
      (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T) K m) ξ ⟨0, hm⟩
      = ξ ⟨0, hm⟩ := by
  rw [GenX.zG_first_use _ _ _ _ (matN_zero_first T) m hm,
    GenX.pivotStar_first _ _ _ _ _ hm (clsN_zero_first T), gramN_one act dact dl s η γ T (by omega), Real.sqrt_one, one_mul]

/-- **At initialisation the norm input's mean square tends to E act(Z)², Z ~ N(0, 1).** -/
theorem momStarN_mu_zero (ha : Lip act) :
    momStarN act dact dl s η γ T (muI T 0) = ∫ z, act z * act z ∂(gaussianReal 0 1) := by
  have hm : 1 ≤ muI T 0 := by unfold muI idxN; omega
  unfold momStarN GenX.momStar
  have hz : ∀ ξ : Fin (muI T 0) → ℝ,
      psiN act dact dl s η γ T (muI T 0)
        (fun c : Fin (muI T 0) => GenX.pg (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T)
          (psiN act dact dl s η γ T) (kN T) (muI T 0)) 4 c c)
        (GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (muI T 0)
          (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T)
            (kN T) (muI T 0)) ξ)
      = (fun x : ℝ => act x * act x) (ξ ⟨0, hm⟩) := by
    intro ξ
    rw [psiN_muI, h1N_zero]
    have hm' : 0 < muI T 0 := hm
    simp only [eg, dif_pos hm']
    rw [zG_N_first act dact dl s η γ T (K := kN T) hm ξ]
  simp_rw [hz]
  exact NonSmooth.integral_stdPi_coord ⟨0, hm⟩ (ha.continuous.mul ha.continuous).measurable

end Init

end TensorEngine.Programs.NormNet
