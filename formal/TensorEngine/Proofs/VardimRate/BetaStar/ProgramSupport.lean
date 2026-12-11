-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning

open Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program
variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C)

theorem unit_supported (n : C → ℕ) (W : WIdx P.spec n → ℝ) (t : ℕ) (i : Coord n)
    (hi : i.1 ≠ P.spec.inputClass t) :
    ((P.queries n).unit (P.inputs n W) t).ofLp i = 0 := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    rw [(P.queries n).unit_eq_normalize]
    simp only [WithLp.ofLp_smul,Pi.smul_apply,WithLp.ofLp_sub,Pi.sub_apply,Queries.project,
      WithLp.ofLp_sum,Finset.sum_apply]
    have h₀ : (P.inputs n W t).ofLp i = 0 := by simp [inputs,embed,hi]
    have hp : (∑ s ∈ (P.queries n).prev t false,
        ⟪(P.queries n).unit (P.inputs n W) s, P.inputs n W t⟫_ℝ •
          ((P.queries n).unit (P.inputs n W) s).ofLp i) = 0 := by
      apply sum_eq_zero
      intro s hs
      obtain ⟨hst,hm,ht⟩ := (P.queries n).mem_prev_same.mp hs
      have he : P.spec.inputClass s = P.spec.inputClass t := by
        change P.spec.mat s = P.spec.mat t at hm
        change P.spec.tr s = P.spec.tr t at ht
        simp only [Spec.inputClass,hm,ht]
      rw [ih s hst (fun h => hi (h.trans he)),smul_zero]
    simp only [h₀,hp,sub_self,smul_zero]

end TensorEngine.VardimReal.BetaStar.Program
