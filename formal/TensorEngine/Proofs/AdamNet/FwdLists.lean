/- The adjoint moments of a generated network with the moment terms as a list (`FNet.momW_ad_list`): in place of the
   sum over the terms' indices, a sum over the terms themselves, each with its pair moment ⟨l, r⟩_n. -/
import TensorEngine.Proofs.AdamNet.FwdEval

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

variable {Tag Mat Vec : Type} [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec]
  [Fintype Mat] {F : FNet Tag Mat Vec} {n : ℕ} (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ)

/-- The adjoint of a moment: its loss partial plus the coefficients of its terms times their pair moments. -/
lemma FNet.momW_ad_list (hwf : F.WF) (hn : 0 < n) {b : Tag} {e e' : FE Tag Vec} (h : F.ins b = .mom e e') :
    F.net.momW W w (.inl (.ad b)) =
      (∑ q, if F.loss q = b then F.dℓ q (fun r => F.net.momW W w (F.fw (F.loss r))) else 0) +
        ∑ c, ((F.momTerms c).map fun t => if t.b = b then
          t.c (fun r => F.net.momW W w (F.fw (t.ms r))) *
            ((∑ i, F.net.reW W w (t.l.map Sum.inl) i * F.net.reW W w (t.r.map Sum.inl) i) / n) else 0).sum := by
  rw [FNet.momW_ad W w hwf hn h]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [← sum_get (F.momTerms c)]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [FNet.momW_pm W w hwf]
  rfl

end TensorEngine.Programs.AdamNet
