/- The Gaussian events of P51 §4.5: under global consumer ordering the merged forward span of a consumer set C is read
   from table columns before every transposed use of C, so the concatenated transposed table of C keeps its Gram form
   against the span's complement (rank ≤ d) and against the span (rank ≤ cS), each outside probability
   2·9^r e^{-u}, r the number of transposed uses of C (`site_tail_perp`, `site_tail_span`; `table_tail`). -/
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.TransposeBounds.SumProj

open Finset MeasureTheory
open TensorEngine.Programs (cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- `IsProjLe` is monotone in the rank bound. -/
lemma IsProjLe.mono {D D' : ℕ} (h : D ≤ D') {P : Fin N → Fin N → ℝ} (hP : IsProjLe D P) : IsProjLe D' P := by
  obtain ⟨h1, h2, r, hr, htr⟩ := hP
  exact ⟨h1, h2, r, hr.trans h, htr⟩

/-- The merged forward directions of C in the resampled program depend only on the table columns before every
    transposed use of C.
    PLAN. The proof of `hqe` in `transpose_sandwich_program`: if `usesC mat tr C true K` is empty, E = E'. Otherwise
    k0 := its minimum; t < k0 by `hG`; `qd_restr (mmat mat tr C) mtr X` (generic in the class map), `Fprog_restr`,
    `ansS_restr` reduce both sides to the first k0 columns, equal by `hEE`. -/
lemma merged_qd_prefix {C : Finset (Fin M)} (hG : GOrdered mat tr C K) (E E' : Fin N → Fin K → ℝ)
    (hEE : ∀ i, ∀ k ∈ (univ.filter fun b : Fin K => ∀ s ∈ usesC mat tr C true K, b < s), E i k = E' i k) :
    ∀ t ∈ usesC mat tr C false K,
      qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t
        = qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E')) t := by
  sorry

/-- **The complement event of a site.** PLAN. `table_tail` with f E := `projC FS q̃(E) d`, A := the columns before every
    transposed use of C, σ := `enum TS` (injective, outside A as in `hb2` of `transpose_sandwich_program`); `hfA` from
    `merged_qd_prefix`; measurability as `hfm` there (`measurable_qd_of`, `measurable_Fprog`, `measurable_ansS`);
    `isProjLe_projC` with `merged_orthon`, `merged_support`. -/
theorem site_tail_perp (hX : Meas X) {C : Finset (Fin M)} (hG : GOrdered mat tr C K) {d : ℕ}
    (hpF : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(d * u) + 4 * u)
        (projC (usesC mat tr C false K)
          (fun t => qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
        (fun i l => E i (enum (usesC mat tr C true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (usesC mat tr C true K).card * Real.exp (-u)) := by
  sorry

/-- **The span event of a site.** PLAN. As `site_tail_perp` with f E := `projS FS q̃(E)`, a projection of rank
    ≤ |FS| ≤ cS (`isProjLe_projS`, `IsProjLe.mono`). -/
theorem site_tail_span (hX : Meas X) {C : Finset (Fin M)} (hG : GOrdered mat tr C K) {cS : ℕ}
    (hcS : (usesC mat tr C false K).card ≤ cS) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(cS * u) + 4 * u)
        (projS (usesC mat tr C false K)
          (fun t => qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t))
        (fun i l => E i (enum (usesC mat tr C true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (usesC mat tr C true K).card * Real.exp (-u)) := by
  sorry

end TensorEngine.TransposeBounds
