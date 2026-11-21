import TensorEngine.Proofs.Programs.ClipMom.Gap

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- The square defect budget is unchanged when its mean square is written using the class norm. -/
theorem squareRun_clipping {X : GenX.InMap} {Xc : ℝ → GenX.InMap} {T P : ℕ} {Λ : ℝ}
    (h : Clippable X Xc T Λ P) :
    ∃ D m, ∀ n, 1 ≤ n →
      (squareRun mat tr X n).Clipping (fun K => squareRun mat tr (Xc K) n) T Λ P D m := by
  sorry

end TensorEngine.Programs.ClipMom
