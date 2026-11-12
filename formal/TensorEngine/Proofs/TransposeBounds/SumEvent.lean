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
    transposed use of C. -/
lemma merged_qd_prefix {C : Finset (Fin M)} (hG : GOrdered mat tr C K) (E E' : Fin N → Fin K → ℝ)
    (hEE : ∀ i, ∀ k ∈ (univ.filter fun b : Fin K => ∀ s ∈ usesC mat tr C true K, b < s), E i k = E' i k) :
    ∀ t ∈ usesC mat tr C false K,
      qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t
        = qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E')) t := by
  intro t ht
  by_cases hne : (usesC mat tr C true K).Nonempty
  · set k0 := (usesC mat tr C true K).min' hne
    obtain ⟨hm0, ht0⟩ := (mem_filter.1 ((usesC mat tr C true K).min'_mem hne)).2
    obtain ⟨hmt, htt⟩ := (mem_filter.1 ht).2
    have htk0 : (t : ℕ) < k0 := hG t k0 t.isLt k0.isLt hmt hm0 htt ht0
    have hle : (k0 : ℕ) ≤ K := k0.isLt.le
    have hpre : (fun i (b : Fin k0) => E i (Fin.castLE hle b)) = fun i b => E' i (Fin.castLE hle b) := by
      funext i b
      refine hEE i _ (mem_filter.2 ⟨mem_univ _, fun s hs => ?_⟩)
      exact lt_of_lt_of_le (Fin.lt_def.2 b.isLt) ((usesC mat tr C true K).min'_le s hs)
    have key : ∀ E'' : Fin N → Fin K → ℝ,
        qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E'')) t
          = qd (cls (mmat mat tr C) mtr) X
            (Fprog mat tr X k0 (ansS mat tr X k0 fun i b => E'' i (Fin.castLE hle b))) t :=
      fun E'' => (qd_restr (mmat mat tr C) mtr X hle _ htk0.le).symm.trans (by
        rw [Fprog_restr mat tr X K hle, ansS_restr mat tr X K hle])
    rw [key E, key E', hpre]
  · have : E = E' := funext fun i => funext fun b =>
      hEE i b (mem_filter.2 ⟨mem_univ _, fun s hs => absurd ⟨s, hs⟩ hne⟩)
    rw [this]

/-- **The complement event of a site.** -/
theorem site_tail_perp (hX : Meas X) {C : Finset (Fin M)} (hG : GOrdered mat tr C K) {d : ℕ}
    (hpF : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t ∈ C → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(d * u) + 4 * u)
        (projC (usesC mat tr C false K)
          (fun t => qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
        (fun i l => E i (enum (usesC mat tr C true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (usesC mat tr C true K).card * Real.exp (-u)) := by
  have hq : ∀ (t : Fin K) (i : Fin N),
      Measurable fun E => qd (cls (mmat mat tr C) mtr) X
        (Fprog mat tr X K (ansS mat tr X K E)) t i := fun t i =>
    (measurable_pi_apply i).comp (measurable_qd_of (cls (mmat mat tr C) mtr) hX
      ((measurable_Fprog mat tr X hX K).comp (measurable_ansS mat tr X hX K)) t)
  have hfm : Measurable fun E : Fin N → Fin K → ℝ => projC (usesC mat tr C false K)
      (fun t => qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d := by
    refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
    unfold projC
    exact measurable_const.sub (Finset.measurable_sum _ fun t _ => (hq t i).mul (hq t j))
  refine table_tail _ hfm (univ.filter fun b : Fin K => ∀ s ∈ usesC mat tr C true K, b < s) ?_
    (enum (usesC mat tr C true K)) (enum_injective _)
    (fun l hl => lt_irrefl _ ((mem_filter.1 hl).2 _ (enum_mem _ l)))
    (fun E => isProjLe_projC (merged_orthon mat tr X _ C)
      (merged_support mat tr X _ C (hpF _))) hu
  intro E E' hEE
  have hqe := merged_qd_prefix mat tr X hG E E' hEE
  funext i j
  unfold projC
  congr 1
  exact sum_congr rfl fun t ht => by simp only [hqe t ht]

/-- **The span event of a site.** -/
theorem site_tail_span (hX : Meas X) {C : Finset (Fin M)} (hG : GOrdered mat tr C K) {cS : ℕ}
    (hcS : (usesC mat tr C false K).card ≤ cS) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(cS * u) + 4 * u)
        (projS (usesC mat tr C false K)
          (fun t => qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t))
        (fun i l => E i (enum (usesC mat tr C true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (usesC mat tr C true K).card * Real.exp (-u)) := by
  have hq : ∀ (t : Fin K) (i : Fin N),
      Measurable fun E => qd (cls (mmat mat tr C) mtr) X
        (Fprog mat tr X K (ansS mat tr X K E)) t i := fun t i =>
    (measurable_pi_apply i).comp (measurable_qd_of (cls (mmat mat tr C) mtr) hX
      ((measurable_Fprog mat tr X hX K).comp (measurable_ansS mat tr X hX K)) t)
  have hfm : Measurable fun E : Fin N → Fin K → ℝ => projS (usesC mat tr C false K)
      (fun t => qd (cls (mmat mat tr C) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t) := by
    refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
    unfold projS
    exact Finset.measurable_sum _ fun t _ => (hq t i).mul (hq t j)
  refine table_tail _ hfm (univ.filter fun b : Fin K => ∀ s ∈ usesC mat tr C true K, b < s) ?_
    (enum (usesC mat tr C true K)) (enum_injective _)
    (fun l hl => lt_irrefl _ ((mem_filter.1 hl).2 _ (enum_mem _ l)))
    (fun E => IsProjLe.mono hcS (isProjLe_projS (merged_orthon mat tr X _ C))) hu
  intro E E' hEE
  have hqe := merged_qd_prefix mat tr X hG E E' hEE
  funext i j
  unfold projS
  exact sum_congr rfl fun t ht => by simp only [hqe t ht]

end TensorEngine.TransposeBounds
