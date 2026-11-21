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
  -- Choose the defect constant and moment order once for all widths.
  choose D m hD using h.defect
  refine ⟨D, m, ?_⟩
  intro n _
  refine
    { toExecutes := squareRun_executes mat tr h.meas n T
      clipped := fun K hK => squareRun_boundedLip mat tr (h.clipped K hK) n
      defect := ?_ }
  intro s K hK k hk W
  -- Both input maps read the same prefix of the original run.
  let G : Fin n → Fin k → ℝ := fun i b => (squareRun mat tr X n).paddedHistory W k b i
  let v : Fin n → ℝ := fun i => eg (X k G) i - eg (Xc K k G) i
  -- The fourth power of the RMS is the square of the empirical mean square.
  calc
    (vn v / Real.sqrt n) ^ 4 = ((vn v / Real.sqrt n) ^ 2) ^ 2 := pow_mul _ 2 2
    _ = ((∑ i, v i ^ 2) / n) ^ 2 := by
      rw [div_pow (vn v) _ 2, vn_sq, Real.sq_sqrt (Nat.cast_nonneg n)]
    _ ≤ _ := by
      simpa only [v, G, ProfileRun.paddedHistory, squareRun, eg_of_lt, StableDeg.mom] using
        (hD s).2 K hK n k hk G

end TensorEngine.Programs.ClipMom
