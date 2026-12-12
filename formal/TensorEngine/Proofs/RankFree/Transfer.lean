import TensorEngine.Proofs.RankFree.ScalarTransfer
import TensorEngine.Proofs.RankFree.RowTransfer

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- A frozen-feedback prefix advances rows, an extra invariant, then the available scalars. -/
theorem frozen_feedback_prefix {I : RatePred} {K : ℕ}
    {rows scalars : RatePred → ℕ → Prop} {extra input : ℕ → Prop}
    (base : rows I 0 ∧ scalars I 0 ∧ extra 0)
    (rowStep : ∀ k < K, rows I k → scalars I k → extra k → rows I (k+1) ∧ input k)
    (extraStep : ∀ k < K, rows I k → scalars I k → extra k → rows I (k+1) → input k → extra (k+1))
    (scalarStep : ∀ k < K, rows I k → scalars I k → extra k → rows I (k+1) → extra (k+1) → scalars I (k+1)) :
    rows I K ∧ scalars I K ∧ extra K := by
  have go : ∀ k ≤ K, rows I k ∧ scalars I k ∧ extra k := by
    intro k
    induction k with
    | zero => exact fun _ => base
    | succ k ih =>
      intro hk
      obtain ⟨hr, hs, he⟩ := ih (Nat.le_of_lt hk)
      obtain ⟨hr', hi⟩ := rowStep k hk hr hs he
      have he' := extraStep k hk hr hs he hr' hi
      exact ⟨hr', scalarStep k hk hr hs he hr' he', he'⟩
  exact go K le_rfl

variable {M K L : ℕ} (P : Program M K L)

/-- Single shared prefix recursion: applications supply just the new column's moment argument. -/
theorem transfer_prefix (mode : Mode) (S : Set ℕ) (h : P.Mixed S)
    (hstep : ∀ k < K, P.prefix mode S k → P.frozenCv mode.rate (k + 1) →
      mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) →
        P.momBdd mode S (k + 1)) :
    P.prefix mode S K := by
  have hpoly := frozen_poly P S h
  refine frozen_feedback_prefix (rows := P.frozenCv) (scalars := P.scalarCv)
    (extra := P.momBdd mode S)
    (input := fun k => mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)))
    (prefix_zero P mode S) ?_ ?_ ?_
  · intro k hk hr hs hm
    have hclose := mixed_transfer P mode S (Nat.le_of_lt hk) (Or.inr rfl)
      (frozen_stats P hk.le hpoly) hr hm
      (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
      (fun l => hs l l.isLt) (P.φ k) (h.gate k hk)
    exact propagate_row P mode S hk fast_op_norm_eight h ⟨hr, hs, hm⟩ hclose
  · intro k hk hr hs hm hg hx
    exact hstep k hk ⟨hr, hs, hm⟩ hg hx
  · intro k hk hr hs he hg hm
    refine propagate_scalars P mode S hk h ⟨hr, hs, he⟩ hg hm ?_
    intro d θ θ₀ hθ f hf
    simpa only [pow_one] using
      mixed_transfer P mode S hk (Or.inl rfl) (frozen_stats P hk hpoly) hg hm θ θ₀ hθ f hf

theorem transfer_test (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K) (h : P.Mixed S)
    (hp : P.prefix mode S k) (f : Kernel k (count L P.stage k))
    (hf : Admissible S 1 f (P.law k) (fun l => P.star k l)) : P.testCv mode.rate k f := by
  apply transfer_readout P mode S hk (frozen_stats P hk (frozen_poly P S h)) f hf
  simpa only [pow_one] using
    mixed_transfer P mode S hk (Or.inl rfl) (frozen_stats P hk (frozen_poly P S h)) hp.1 hp.2.2
      (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
      (fun l => hp.2.1 l l.isLt) f hf

end TensorEngine.Programs.RankFree
