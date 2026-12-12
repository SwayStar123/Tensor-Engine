import Mathlib.GroupTheory.Perm.ViaEmbedding
import TensorEngine.Proofs.BorelFeedback.VarDim.Model

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (n : PosProfile C)
  (π : ∀ c : C, Equiv.Perm (Fin (n.1 c)))

/-- An active class permutation fixes the dummy rows of that class. -/
def padPerm (c : C) : Equiv.Perm (Fin (Width n)) :=
  (π c).viaEmbedding (Fin.castLEEmb (le_outerWidth n.1 c))

lemma padPerm_apply_active (c : C) (i : Fin (n.1 c)) :
    padPerm n π c (Fin.castLE (le_outerWidth n.1 c) i) =
      Fin.castLE (le_outerWidth n.1 c) (π c i) :=
  Equiv.Perm.viaEmbedding_apply _ _ _

lemma padPerm_mem_window (c : C) (i : Fin (Width n)) :
    (padPerm n π c i).val < n.1 c ↔ i.val < n.1 c := by
  by_cases hi : i.val < n.1 c
  · have he : i = Fin.castLE (le_outerWidth n.1 c) ⟨i.val,hi⟩ := Fin.ext rfl
    rw [he, padPerm_apply_active]
    exact ⟨fun _ => hi, fun _ => (π c ⟨i.val,hi⟩).isLt⟩
  · have he : i ∉ Set.range (Fin.castLEEmb (le_outerWidth n.1 c)) := by
      rintro ⟨j,rfl⟩
      exact hi j.isLt
    rw [padPerm, Equiv.Perm.viaEmbedding_apply_of_notMem _ _ _ he]

lemma winAvg_padPerm (c : C) (g : Fin (Width n) → ℝ) :
    winAvg (n.1 c) (fun i => g (padPerm n π c i)) = winAvg (n.1 c) g := by
  rw [winAvg_eq (le_outerWidth n.1 c), winAvg_eq (le_outerWidth n.1 c)]
  simp_rw [padPerm_apply_active]
  rw [Equiv.sum_comp (π c) (fun i => g (Fin.castLE (le_outerWidth n.1 c) i))]

/-- Permute each G-coordinate by its output class. -/
def permuteRows {k : ℕ} (G : Fin (Width n) → Row k) : Fin (Width n) → Row k :=
  fun i j => G (padPerm n π (P.outputClass j) i) j

lemma mask_permuteRows {k : ℕ} (G : Fin (Width n) → Row k) (c : C) (i : Fin (Width n)) :
    P.mask c (permuteRows P n π G i) = P.mask c (G (padPerm n π c i)) := by
  funext j
  by_cases h : P.outputClass j = c <;> simp [Program.mask, permuteRows, h]

/-- Interleaved moments average within their own permuted windows; scalar maps see the same prefix. -/
lemma scalars_permuteRows {k : ℕ} (G : Fin (Width n) → Row k) :
    P.scalars n (permuteRows P n π G) = P.scalars n G := by
  simp only [Program.scalars, Program.scalarsWith, BorelFeedback.Program.sampleFold]
  congr 1
  funext t j
  split_ifs with hj
  · cases P.scalar j with
    | map Φ => rfl
    | moment ψ =>
      simp only [mask_permuteRows]
      exact congrArg (Function.update t j) (winAvg_padPerm n π (P.momentClass j)
        (fun i => ψ (GenX.restrRow hj (P.mask (P.momentClass j) (G i)), prior j t)))
  · rfl

lemma padded_permuteRows {k : ℕ} (G : Fin (Width n) → Row k) (i : Fin (Width n)) :
    P.paddedWith v n (fun _ => none) k (permuteRows P n π G) i =
      P.paddedWith v n (fun _ => none) k G (padPerm n π (P.inputClass k) i) := by
  simp only [Program.paddedWith, padPerm_mem_window]
  split_ifs
  · rw [show P.scalarsWith n (fun _ => none) (permuteRows P n π G) =
        P.scalarsWith n (fun _ => none) G from scalars_permuteRows P n π G]
    simp only [Program.gate, mask_permuteRows]
  · rfl

/-- Relabel rows and columns of every padded matrix by the target and source permutations. -/
def permuteDrawEquiv : Equiv.Perm (Idx M (Width n)) where
  toFun x := ⟨x.1, padPerm n π (P.target x.1) x.2.1, padPerm n π (P.source x.1) x.2.2⟩
  invFun x := ⟨x.1, (padPerm n π (P.target x.1)).symm x.2.1,
    (padPerm n π (P.source x.1)).symm x.2.2⟩
  left_inv := by rintro ⟨w,i,j⟩; simp
  right_inv := by rintro ⟨w,i,j⟩; simp

/-- Gaussian iid draws are invariant under the simultaneous matrix coordinate relabeling. -/
lemma permuteDraw_law :
    MeasurePreserving (fun W : Draw M n => W ∘ permuteDrawEquiv P n π)
      (matsLaw M (Width n)) (matsLaw M (Width n)) := by
  let e := permuteDrawEquiv P n π
  have he : (fun W : Draw M n => W ∘ permuteDrawEquiv P n π) =
      MeasurableEquiv.piCongrLeft (fun _ : Idx M (Width n) => ℝ) e.symm := by
    funext W i
    change W (e i) = _
    simpa only [Equiv.symm_apply_apply] using
      (MeasurableEquiv.piCongrLeft_apply_apply e.symm (β := fun _ => ℝ) W (e i)).symm
  rw [he]
  exact measurePreserving_piCongrLeft (fun _ : Idx M (Width n) => ProbabilityTheory.gaussianReal 0 1) e.symm

/-- Execution commutes with class permutations, including shared transposes and scalar feedback. -/
lemma run_permuteDraw (W : Draw M n) (k : ℕ) :
    P.run v n k (W ∘ permuteDrawEquiv P n π) = permuteRows P n π (P.run v n k W) := by
  induction k with
  | zero =>
    funext i j
    exact Fin.elim0 j
  | succ k ih =>
    let G := P.run v n k W
    funext i j
    have hh : GenX.xin (P.paddedWith v n (fun _ => none)) (permuteRows P n π G) k =
        fun j => GenX.xin (P.paddedWith v n (fun _ => none)) G k
          (padPerm n π (P.inputClass k) j) := by
      funext j
      simp only [GenX.xin, dite_eq_left le_rfl]
      exact padded_permuteRows P v n π G j
    change (Fin.snoc (α := fun _ => ℝ) _ _) j = _
    refine Fin.lastCases ?_ (fun a => ?_) j
    · unfold permuteRows
      simp only [GenX.gvarsT, Program.run, Fin.snoc_last]
      -- Use the whole prefix equality before evaluating the active input.
      change GenX.gvarsT P.mat P.tr (P.paddedWith v n (fun _ => none)) (Width n) k
        (W ∘ permuteDrawEquiv P n π) =
          permuteRows P n π G at ih
      rw [ih, hh]
      cases ht : P.tr k
      · simp only [ht, Bool.false_eq_true, if_false, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, blk, Function.comp_apply,
          Program.inputClass, Program.outputClass, Fin.val_last, ht, permuteDrawEquiv]
        congr 1
        exact Equiv.sum_comp (padPerm n π (P.source (P.mat k)))
          (fun j : Fin (Width n) => W (P.mat k,(padPerm n π (P.target (P.mat k))) i,j) *
            GenX.xin (P.paddedWith v n (fun _ => none)) G k j)
      · simp only [ht, if_true, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, blk, Function.comp_apply,
          Program.inputClass, Program.outputClass, Fin.val_last, ht, permuteDrawEquiv]
        congr 1
        exact Equiv.sum_comp (padPerm n π (P.target (P.mat k)))
          (fun j : Fin (Width n) => GenX.xin (P.paddedWith v n (fun _ => none)) G k j *
            W (P.mat k,j,(padPerm n π (P.source (P.mat k))) i))
    · simpa only [Program.run, GenX.gvarsT, Fin.snoc_castSucc, permuteRows, Fin.val_castSucc]
        using congrFun (congrFun ih i) a

end TensorEngine.BorelFeedback.VarDim
