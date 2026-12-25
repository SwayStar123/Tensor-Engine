/- `grouped_member_sum`'s reading two-sided at unequal member noise moments in [s_min², s_max²]. A corollary of the
   claim's identity; the moment bounds are hypotheses, not derived. -/
import TensorEngine.Proofs.Linear

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- `grouped_member_sum`'s reading G² μ² + G s², two-sided for member noise moments in [smin², smax²]. -/
theorem grouped_member_sum_two_sided {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (G m n : ℕ) (k μ smin smax : ℝ) (W : Fin G → Fin m → Fin n → Ω → ℝ) (g : Fin G → Fin m → Ω → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (fun ω => Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) 2 volume)
    (horth : ∀ c c', c ≠ c' →
      ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ)
        * (Ops.linearT k (fun i j' => W c' i j' ω) (fun i => g c' i ω) j - μ) = 0)
    (hmean : ∀ c, ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) = 0)
    (hlo : ∀ c, smin ^ 2 ≤ ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) ^ 2)
    (hhi : ∀ c, ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) ^ 2 ≤ smax ^ 2) :
    (G : ℝ) ^ 2 * μ ^ 2 + (G : ℝ) * smin ^ 2
        ≤ ∫ ω, (∑ c, Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j) ^ 2 ∧
      ∫ ω, (∑ c, Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j) ^ 2
        ≤ (G : ℝ) ^ 2 * μ ^ 2 + (G : ℝ) * smax ^ 2 := by
  have lo := Finset.card_nsmul_le_sum Finset.univ _ _ fun c _ => hlo c
  have hi := Finset.sum_le_card_nsmul Finset.univ _ _ fun c _ => hhi c
  simp only [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at lo hi
  rw [grouped_member_sum_identity_holds G m n k μ W g j hL2 horth hmean]
  exact ⟨by linarith, by linarith⟩

end TensorEngine
