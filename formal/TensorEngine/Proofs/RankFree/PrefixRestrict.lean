import TensorEngine.Proofs.RankFree.ExecMoments
import TensorEngine.Proofs.RankFree.PrefixLaw

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- Restrict the invariant using the measurable population law of the mixed program. -/
lemma prefix_restrict (mode : Mode) (S : Set ℕ) {j k : ℕ} (hk : k ≤ j) (hj : j ≤ K) (hm : P.Mixed S)
    (h : P.prefix mode S j) : P.prefix mode S k := by
  have hfrozen (n : ℕ) (W : Draw M n) :
      (fun i => GenX.restrRow hk (P.frozenRows j n W i)) =
        P.frozenRows k n W := GenX.gvarsT_restrictD P.mat P.tr _ hk W
  refine ⟨?_, P.scalarCv_prefix_of_mixed hm hk hj h.2.1, moments_restrict P mode S hk h.2.2⟩
  · intro ε hε
    refine mode.rateClosed.mono (fun n => measure_mono fun W hW => ?_) (h.1 ε hε)
    have hnonneg {a : ℕ} (G H : Fin n → Row a) :
        0 ≤ avg (fun i => ∑ j, (G i j - H i j) ^ 2) := by
      unfold avg
      positivity
    have hle (i : Fin n) : (∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2) ≤
        ∑ b, (P.rows j n W i b - P.frozenRows j n W i b) ^ 2 := by
      have hrow : (fun i => GenX.restrRow hk (P.rows j n W i)) =
          P.rows k n W := GenX.gvarsT_restrictD P.mat P.tr P.input hk W
      let F (b : Fin j) := (P.rows j n W i b - P.frozenRows j n W i b) ^ 2
      have hs : (∑ b : Fin k, F (Fin.castLE hk b)) ≤ ∑ b : Fin j, F b := by
        have himage : (∑ b ∈ (Finset.univ : Finset (Fin k)).image (Fin.castLE hk), F b) =
            ∑ b : Fin k, F (Fin.castLE hk b) :=
          Finset.sum_image (fun _ _ _ _ he => Fin.castLE_injective hk he)
        rw [← himage]
        exact Finset.sum_le_sum_of_subset_of_nonneg (f := F) (Finset.subset_univ _) fun b _ _ => sq_nonneg _
      simpa only [← hrow, ← hfrozen n W, GenX.restrRow, F] using hs
    have havg : avg (fun i => ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2) ≤
        avg (fun i => ∑ b, (P.rows j n W i b - P.frozenRows j n W i b) ^ 2) :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum (fun i _ => hle i)) (Nat.cast_nonneg _)
    change ε ≤ |avg (fun i => ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2) - 0| at hW
    change ε ≤ |avg (fun i => ∑ b, (P.rows j n W i b - P.frozenRows j n W i b) ^ 2) - 0|
    rw [sub_zero, abs_of_nonneg (hnonneg _ _)] at hW ⊢
    exact hW.trans havg

lemma prefix_at (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K) (hm : P.Mixed S)
    (h : P.prefix mode S K) : P.prefix mode S k :=
  prefix_restrict P mode S hk le_rfl hm h

end TensorEngine.Programs.RankFree
