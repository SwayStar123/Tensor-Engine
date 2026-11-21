import TensorEngine.Proofs.Programs.ClipMom.Profile

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- The abstract square input map reads the transpose of the column-indexed prefix. -/
def squareRun (X : GenX.InMap) (n : ℕ) : ProfileRun (S0 mat tr) (wd n) where
  input := fun k G => eg (X k (fun (i : Fin n) b => G b i))
  col := fun W k => col mat tr X n W k

/-- The one-class adapter preserves the square evaluator at every seed and width. -/
theorem squareRun_executes {X : GenX.InMap} (hx : GenX.Meas X) (n T : ℕ) :
    (squareRun mat tr X n).Executes T := by
  sorry

/-- P71 Lemma 6 at one class has no loss from comparing source and target widths. -/
theorem squareRun_boundedLip {X : GenX.InMap} {T : ℕ} {A : ℝ} (h : BLip X T A A) (n : ℕ) :
    (squareRun mat tr X n).BoundedLip T A := by
  sorry

/-- The square defect budget is unchanged when its mean square is written using the class norm. -/
theorem squareRun_clipping {X : GenX.InMap} {Xc : ℝ → GenX.InMap} {T P : ℕ} {Λ : ℝ}
    (h : Clippable X Xc T Λ P) :
    ∃ D m, ∀ n, 1 ≤ n →
      (squareRun mat tr X n).Clipping (fun K => squareRun mat tr (Xc K) n) T Λ P D m := by
  sorry

end TensorEngine.Programs.ClipMom
