-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.SinglePivotDefs
import TensorEngine.Proofs.RankFree.ExecMoments

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma substituted_gate_reads {k n : ℕ} {t : ℕ} (ht : t < k) (E : Fin n → Row k) :
    P.checkInput ht E = fun i =>
      P.φ k (Function.update (P.resRows k n E i) ⟨t, ht⟩ (P.checkColumn t E i),
        fun l => P.emp (P.resRows k n E) l) := by
  sorry

/-- Erratum: omit the innovation only for the substituted input, not the entire scalar prefix. -/
lemma substituted_input_omits {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hs : P.SinglePivot S t k) (n : ℕ) :
    OmitsColumn t (P.checkInput (n := n) hs.opposite.1) := by
  sorry

lemma projection_data_omits {k t : ℕ} (ht : t < k)
    (hX : GenX.Meas P.input) (n : ℕ) :
    OmitsColumn t (fun E : Fin n → Row k => P.resPivot E t) ∧
    OmitsColumn t (fun E : Fin n → Row k => P.resDir E t) ∧
    OmitsColumn t (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t) := by
  sorry

end TensorEngine.Programs.RankFree
