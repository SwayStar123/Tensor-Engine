-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.OscTransfer

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma prefix_zero (mode : Mode) (S : Set ℕ) : P.prefix mode S 0 := by
  sorry

lemma propagate_scalars (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix mode S k) (hg : P.frozenCv mode.rate (k + 1))
    (hm : P.momBdd mode S (k + 1))
    (htransfer : ∀ d (θ : ∀ n, Draw M n → Row d) θ₀,
      (∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j)) →
      ∀ f, Admissible S 1 f (P.law (k + 1)) θ₀ →
        Conv mode.rate (fun n W => avg fun i =>
          |f (P.rows (k + 1) n W i, θ n W) - f (P.frozenRows (k + 1) n W i, θ₀)|) 0) :
    P.scalarCv mode.rate (k + 1) := by
  sorry

end TensorEngine.Programs.RankFree
