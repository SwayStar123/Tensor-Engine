import TensorEngine.Proofs.Blocks.UniversalRegularity
import TensorEngine.Proofs.Programs.OuterNG.Setup

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

/- A `ScalarHistory` is the compiled form of Def 2.6.1's interleaved program (`Nexort.hist`, proved by
   `Nexort.compile_exec`): each Avg reads a primitive prefix on the same draw, and `replayPrefix` lets a later
   prefix replay an earlier vector line by reading its original scalar slots, shifted past the newer averages. -/

/-- A finite sequence of Avg instructions, with the newest scalar in slot zero [TP4b:1020-1046]. -/
inductive ScalarHistory (M V d : ℕ) : ℕ → Type where
  | inputs : ScalarHistory M V d d
  | avg {r K : ℕ} (past : ScalarHistory M V d r) (P : PrimitiveProgram M V r)
      (i : Fin (K + K)) : ScalarHistory M V d (r + 1)

variable {M V d r K : ℕ}

/-- Each Avg evaluates its vector dependencies on the same draw and the scalars already written. -/
def ScalarHistory.eval {n : ℕ} (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
    {r : ℕ} → ScalarHistory M V d r → Fin r → ℝ
  | _, .inputs => c
  | _, .avg (K := k) H P i =>
    let v := ScalarHistory.eval x c H
    Fin.cons (P.avg (K := k) (fun u => u i) v x) v

/-- The ket recursion threads the expectations of the same vector coordinates [TP4b:1097-1130]. -/
def ScalarHistory.limit (c : Fin d → ℝ) : {r : ℕ} → ScalarHistory M V d r → Fin r → ℝ
  | _, .inputs => c
  | _, .avg (K := k) H P i =>
    let v := ScalarHistory.limit c H
    Fin.cons (P.encoded.ketAvg (K := k) (fun u => u i) v) v

/-- Only vector prefixes used to compute an Avg need the smoothness of Setup 2.6.4. -/
def ScalarHistory.Smooth : {r : ℕ} → ScalarHistory M V d r → Prop
  | _, .inputs => True
  | _, .avg (K := k) H P _ => ScalarHistory.Smooth H ∧ SmoothPrefix P.encoded k

/-- Replay the old vector instructions after pushing one scalar onto the register file. -/
def replayPrefix (P : PrimitiveProgram M V r) : PrimitiveProgram M V (r + 1) where
  step := P.step
  order := P.order
  kernel := fun c => P.kernel (Fin.tail c)
  regular k := by
    obtain ⟨L, p, hp⟩ := P.regular k
    let A : ((Fin (r + 1) → ℝ) × Slots k (P.order k)) →+ ((Fin r → ℝ) × Slots k (P.order k)) :=
      { toFun := fun z => (Fin.tail z.1, z.2)
        map_zero' := rfl
        map_add' := fun _ _ => rfl }
    refine ⟨|L|, p, hp.comp_hom A fun z => ?_⟩
    change max ‖Fin.tail z.1‖ ‖z.2‖ ≤ ‖z‖
    exact max_le ((pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j =>
      (norm_le_pi_norm z.1 j.succ).trans (norm_fst_le z)) (norm_snd_le z)

/-- Replaying dependencies preserves the old rows pathwise and the old ket at every latent row. -/
theorem replayPrefix_agrees (P : PrimitiveProgram M V r) (K : ℕ) (y : ℝ) (c : Fin r → ℝ) :
    (∀ n (x : PrimitiveDraw M V n), (replayPrefix P).rows K (Fin.cons y c) x = P.rows K c x) ∧
      (replayPrefix P).encoded.ketRow (Fin.cons y c) K K = P.encoded.ketRow c K K := by
  have hk : (replayPrefix P).lineKernel (Fin.cons y c) = P.lineKernel c := by
    funext k
    cases h : P.step k <;> simp [PrimitiveProgram.lineKernel, replayPrefix, h, Fin.tail_cons]
  constructor
  · intro n x
    obtain ⟨lift, _, hc⟩ := gaussian_completion M V n
    calc
      _ = (replayPrefix P).encoded.rows K (Fin.cons y c) n (lift (x, 0)) :=
        (rows_of_completion (replayPrefix P) (hc x 0) K (Fin.cons y c)).symm
      _ = P.encoded.rows K c n (lift (x, 0)) :=
        congrArg (fun ψ => Outer.exRows P.encoded.mat P.encoded.tr P.encoded.scale P.order ψ K n
          (lift (x, 0))) hk
      _ = _ := rows_of_completion P (hc x 0) K c
  · exact congrArg (fun ψ => Outer.ket P.encoded.mat P.encoded.tr P.encoded.scale P.order ψ K K) hk

/-- Reading the old scalar slots is a linear coordinate selection on the flattened kernel arguments. -/
theorem replayPrefix_smooth (P : PrimitiveProgram M V r) (h : SmoothPrefix P.encoded K) :
    SmoothPrefix (replayPrefix P).encoded K := by
  intro k hk
  let I := KernelIndex r k (P.order k)
  let J := KernelIndex (r + 1) k (P.order k)
  let includeSlot : I → J := Sum.map Fin.succ id
  let A : (Fin (Fintype.card J) → ℝ) →L[ℝ] (Fin (Fintype.card I) → ℝ) :=
    ContinuousLinearMap.pi fun j => ContinuousLinearMap.proj
      (Fintype.equivFin J (includeSlot ((Fintype.equivFin I).symm j)))
  have hA (u : Fin (Fintype.card J) → ℝ) (a : I) :
      A u (Fintype.equivFin I a) = u (Fintype.equivFin J (includeSlot a)) := by
    simp only [A, ContinuousLinearMap.pi_apply, ContinuousLinearMap.proj_apply, Equiv.symm_apply_apply]
  have heq : flatKernel (replayPrefix P).encoded.toScalarKernels k =
      fun u => flatKernel P.encoded.toScalarKernels k (A u) := by
    funext u
    cases hs : P.step k <;>
      simp only [flatKernel, PrimitiveProgram.encoded, PrimitiveProgram.lineKernel, stepKernel, replayPrefix, hs] <;>
      exact congr (congr (congrArg (fun a => P.kernel a k) (funext fun i => (hA u (.inl i)).symm))
        (funext fun j => (hA u (.inr (none, j))).symm))
        (funext fun t => funext fun j => (hA u (.inr (some t, j))).symm)
  rw [heq]
  exact Blocks.polySmooth_comp_linear (h k hk) A

end TensorEngine.Programs.OuterNG
