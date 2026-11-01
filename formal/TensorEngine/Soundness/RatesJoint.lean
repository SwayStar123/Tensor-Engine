/- Joint row LLNs in the `LocPoly` calculus: parameters depending on both row families, rows first or second, and a
   random function replaced by its limit. -/
import TensorEngine.Proofs.Programs.Training.LocPoly

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (LocPoly pd pd_self memLp_of_pow_bound)

/-! ## Joint row LLNs in the `LocPoly` calculus -/

section Joint

/-- A `Fin r` parameter as a sequence (0 beyond r). -/
def extN {r : ℕ} (θs : Fin r → ℝ) : ℕ → ℝ := fun s => if h : s < r then θs ⟨s, h⟩ else 0

/-- `LocPoly` for a `Fin r` parameter. -/
abbrev LocPolyF (r : ℕ) {q : ℕ} (Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ) (θs : Fin r → ℝ) : Prop :=
  LocPoly r (fun θ x => Ψ (fun c => θ c) x) (extN θs)

private lemma extN_fin {r : ℕ} (θ : Fin r → ℝ) : (fun c : Fin r => extN θ c) = θ := by
  funext c
  simp [extN, c.2]

private lemma pd_extN {r : ℕ} (θ θs : Fin r → ℝ) : pd r (extN θ) (extN θs) = ‖θ - θs‖ := by
  rw [pd]
  congr 1
  funext c
  simp [extN, c.2]

lemma LocPolyF.lip {r q : ℕ} {Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ} {θs : Fin r → ℝ} (h : LocPolyF r Ψ θs) :
    MemLp (Ψ θs) 2 (stdPi q) ∧ ∃ K, MemLp K 2 (stdPi q) ∧
      ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x := by
  obtain ⟨hm, C, hC, p, hb⟩ := h
  beta_reduce at hm hb
  have h0 : pd r (extN θs) (extN θs) ≤ 1 := by
    rw [pd_self]
    exact zero_le_one
  have hm0 : Measurable (Ψ θs) := by
    have := hm (extN θs)
    rwa [extN_fin] at this
  refine ⟨memLp_of_pow_bound hm0.aestronglyMeasurable hC p fun x => ?_,
    fun x => C * (1 + ‖x‖) ^ p, memLp_of_pow_bound (by fun_prop) hC p fun x => ?_, fun θ x hθ => ?_⟩
  · have := (hb _ _ x h0 h0).1
    rwa [extN_fin] at this
  · rw [abs_of_nonneg (by positivity)]
  · have hθ' : pd r (extN θ) (extN θs) ≤ 1 := by rwa [pd_extN]
    have := (hb (extN θ) (extN θs) x hθ' h0).2
    rwa [pd_extN, extN_fin, extN_fin, mul_comm] at this

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {q r : ℕ}

end Joint

end TensorEngine.Soundness
