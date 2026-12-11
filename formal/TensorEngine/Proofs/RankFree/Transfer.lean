-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.ScalarTransfer
import TensorEngine.Proofs.RankFree.RowTransfer

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Single shared prefix recursion: applications supply just the new column's moment argument. -/
theorem transfer_prefix (mode : Mode) (S : Set ℕ) (h : P.Mixed S)
    (hstep : ∀ k < K, P.prefix mode S k → P.frozenCv mode.rate (k + 1) →
      mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) →
        P.momBdd mode S (k + 1)) :
    P.prefix mode S K := by
  have hpoly := frozen_poly P S h
  have go : ∀ k ≤ K, P.prefix mode S k := by
    intro k
    induction k with
    | zero => exact fun _ => prefix_zero P mode S
    | succ k ih =>
      intro hk
      have hlt : k < K := hk
      have hp := ih (Nat.le_of_lt hlt)
      have hclose := mixed_transfer P mode S (Nat.le_of_lt hlt) (Or.inr rfl) (frozen_stats P hlt.le hpoly) hp.1 hp.2.2
        (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
        (fun l => hp.2.1 l l.isLt) (P.φ k) (h.gate k hlt)
      obtain ⟨hg, hx⟩ := propagate_row P mode S hlt fast_op_norm_eight h hp hclose
      have hm := hstep k hlt hp hg hx
      refine ⟨hg, propagate_scalars P mode S hlt h hp hg hm ?_, hm⟩
      intro d θ θ₀ hθ f hf
      simpa only [pow_one] using
        mixed_transfer P mode S hk (Or.inl rfl) (frozen_stats P hk hpoly) hg hm θ θ₀ hθ f hf
  exact go K le_rfl

theorem transfer_test (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K) (h : P.Mixed S)
    (hp : P.prefix mode S k) (f : Kernel k (count L P.stage k))
    (hf : Admissible S 1 f (P.law k) (fun l => P.star k l)) : P.testCv mode.rate k f := by
  apply transfer_readout P mode S hk (frozen_stats P hk (frozen_poly P S h)) f hf
  simpa only [pow_one] using
    mixed_transfer P mode S hk (Or.inl rfl) (frozen_stats P hk (frozen_poly P S h)) hp.1 hp.2.2
      (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
      (fun l => hp.2.1 l l.isLt) f hf

end TensorEngine.Programs.RankFree
