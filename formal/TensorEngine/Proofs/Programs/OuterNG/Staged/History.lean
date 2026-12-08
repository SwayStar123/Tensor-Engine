/- Line-by-line Õ(n^-1/2) between the rows of a staged program on two draws (`rows_otilde`, task 136, G10 S7 §2.4(4));
   leg R1 (§2.5): on one draw, rows at fed-back scalars c_n → c' stay at that Lᵖ root rate (`rows_scalar_lp_rate`). -/
import TensorEngine.Proofs.Programs.OuterNG.Staged.Moments
import TensorEngine.Proofs.Programs.OuterNG.Staged.Pathwise

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d n : ℕ}

variable {P : PrimitiveProgram M V d} {K : ℕ}

/-- Two draws of a staged program, the second distributed as a Setup 2.6.4 draw: with scalars c_n within Õ(n^-1/2)
    of c' and each line's G-var moving across the draws by Õ(n^-1/2) at the first draw's register, the rows at c_n
    on the first draw stay within Õ(n^-1/2) of the rows at c' on the second (pathwise line steps). -/
theorem rows_otilde (hP : Staged P K) {E : EntryLaws M} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {ν : ∀ n, Measure (Ω n)} {X X' : ∀ n, Ω n → PrimitiveDraw M V n} (hX : ∀ n, Measurable (X n))
    (hX' : ∀ n, MeasurePreserving (X' n) (ν n) (drawLaw E V n)) {c : ∀ n, Ω n → Fin d → ℝ} {c' : Fin d → ℝ}
    (hm : ∀ n, AEMeasurable (c n) (ν n)) (hc : OTilde ν (-(1 / 2)) fun n ω => ‖c n ω - c'‖)
    (hD : ∀ k < K, OTilde ν (-(1 / 2)) fun n ω => Real.sqrt (Stab.ms fun α =>
      stepValue (P.step k) (X n ω) ((P.line k).reg (c n ω) (P.rows k (c n ω) (X n ω))) α -
        stepValue (P.step k) (X' n ω) ((P.line k).reg (c n ω) (P.rows k (c n ω) (X n ω))) α)) :
    OTilde ν (-(1 / 2)) fun n ω => traceDistance (P.rows K (c n ω) (X n ω)) (P.rows K c' (X' n ω)) := by
  have : ∀ n, IsProbabilityMeasure (ν n) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hX' n).measurable.aemeasurable).1 ((hX' n).map_eq ▸ inferInstance)
  obtain ⟨m, hmE⟩ := E.moments
  have hdcm (n : ℕ) : AEStronglyMeasurable (fun ω => ‖c n ω - c'‖) (ν n) :=
    ((hm n).sub aemeasurable_const).norm.aestronglyMeasurable
  have hR (k n : ℕ) : AEMeasurable (fun ω => P.rows k (c n ω) (X n ω)) (ν n) :=
    (measurable_primitive_rows P k n).comp_aemeasurable ((hX n).aemeasurable.prodMk (hm n))
  have hR' (k n : ℕ) : Measurable fun ω => P.rows k c' (X' n ω) := (measurable_rows P k c' n).comp (hX' n).measurable
  have hΔ (k n : ℕ) : AEStronglyMeasurable
      (fun ω => traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω))) (ν n) :=
    (measurable_traceDistance.comp_aemeasurable ((hR k n).prodMk (hR' k n).aemeasurable)).aestronglyMeasurable
  suffices h : ∀ k ≤ K, OTilde ν (-(1 / 2))
      fun n ω => traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) from h K le_rfl
  intro k hk
  induction k with
  | zero =>
    have h0 : (fun n ω => traceDistance (P.rows 0 (c n ω) (X n ω)) (P.rows 0 c' (X' n ω))) = fun _ _ => 0 := by
      funext n ω
      rw [traceDistance, Finset.sum_eq_zero fun j _ => Fin.elim0 j, Real.sqrt_zero]
    rw [h0]
    exact OTilde.zero
  | succ k ih =>
    have hkK : k < K := hk
    have ih := ih hkK.le
    obtain ⟨L, hL, p, hstep⟩ := traceDistance_rows_succ_le P k
    have hM : OTilde ν 0 fun n ω => ‖P.rows k c' (X' n ω)‖ :=
      OTilde.comp hX' (fun n => (measurable_rows P k c' n).norm.aestronglyMeasurable) (staged_maxRow hP E c' hkK.le)
    have hsq : OTilde ν 0 fun n ω =>
        Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) := by
      have h := ih.width_mul (1 / 2)
      rw [neg_add_cancel] at h
      simpa only [← Real.sqrt_eq_rpow] using h
    have hop : OTilde ν 0 fun n ω => opFactor (P.step k) (X' n ω) := by
      cases P.step k with
      | register => simpa [opFactor] using OTilde.const (ν := ν) (0 : ℝ)
      | input v => simpa [opFactor] using OTilde.const (ν := ν) (0 : ℝ)
      | matMul w t σ =>
        have hW : OTilde (fun n => Univ.prodLaw (E.law n)) 0
            fun n Ws => Univ.opNorm fun i j => blk Ws w i j / Real.sqrt n := fun q hq ε hε => by
          obtain ⟨C, hC⟩ := Univ.opNorm_moments m hq hε
          exact ⟨C, (eventually_ge_atTop 1).mono fun n hn => by simpa only [zero_add] using hC hn _ (hmE n) w⟩
        have hsnd (n : ℕ) : MeasurePreserving (fun ω => (X' n ω).2) (ν n) (Univ.prodLaw (E.law n)) := by
          have : ∀ e, IsProbabilityMeasure (E.law n e) := fun e => (E.std n e).prob
          exact (measurePreserving_snd (μ := Measure.pi fun _ : Fin n => stdPi V)).comp (hX' n)
        exact (OTilde.comp hsnd (fun n => (Univ.continuous_opNorm.measurable.comp (measurable_pi_iff.2 fun i =>
          measurable_pi_iff.2 fun j => (measurable_pi_apply (w, i, j)).div_const _)).aestronglyMeasurable)
          hW).const_mul |σ|
    have hopm (n : ℕ) : AEStronglyMeasurable (fun ω => 1 + opFactor (P.step k) (X' n ω)) (ν n) :=
      aestronglyMeasurable_const.add ((measurable_opFactor _ n).comp (hX' n).measurable).aestronglyMeasurable
    -- The envelope's base 1 + 2‖c'‖ + ‖Δc‖ + 2‖rows at c'‖ + √nΔ_k is Õ(1).
    have hbase := (((OTilde.const (ν := ν) (1 + 2 * ‖c'‖)).add (hc.mono_exp (by norm_num))).add
      (hM.const_mul 2)).add hsq
    have hbasem (n : ℕ) : AEStronglyMeasurable (fun ω => 1 + 2 * ‖c'‖ + ‖c n ω - c'‖ +
        2 * ‖P.rows k c' (X' n ω)‖ + Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)))
        (ν n) :=
      ((aestronglyMeasurable_const.add (hdcm n)).add ((hR' k n).norm.aestronglyMeasurable.const_mul 2)).add
        ((hΔ k n).const_mul _)
    have hEnv := (hbase.pow hbasem (p + 1) p.succ_pos).const_mul L
    have hEnvm (n : ℕ) : AEStronglyMeasurable (fun ω => L * |1 + 2 * ‖c'‖ + ‖c n ω - c'‖ +
        2 * ‖P.rows k c' (X' n ω)‖ + Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω))
          (P.rows k c' (X' n ω))| ^ (p + 1)) (ν n) :=
      ((continuous_abs.comp_aestronglyMeasurable (hbasem n)).pow _).const_mul L
    have hF₁ := ((OTilde.const (ν := ν) 1).add hop).mul hEnv hopm hEnvm
    have hF₂ := hc.add (ih.const_mul (1 + (P.line k).order))
    have hF := hF₁.mul hF₂ (fun n => (hopm n).mul (hEnvm n)) fun n => (hdcm n).add ((hΔ k n).const_mul _)
    refine ((ih.add (hD k hkK)).add (hF.mono_exp (by simp))).mono (hΔ (k + 1)) fun n ω => ?_
    have hb : 0 ≤ 1 + 2 * ‖c'‖ + ‖c n ω - c'‖ + 2 * ‖P.rows k c' (X' n ω)‖ +
        Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) := by
      have := Real.sqrt_nonneg (n : ℝ)
      have : 0 ≤ traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) := Real.sqrt_nonneg _
      positivity
    rw [abs_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _), abs_of_nonneg hb]
    exact hstep (c n ω) c' (X n ω) (X' n ω)

/-- Leg R1 [s7 §2.5]: on Setup 2.6.4 draws of a staged program, rows at scalars c_n that converge to c' at an Lᵖ root
    rate stay at that rate from the rows at c', pathwise on the same draw (the scalars may read the draw). -/
theorem rows_scalar_lp_rate {S : Type*} [MeasurableSpace S] {μ : Measure S} (hP : Staged P K) {E : EntryLaws M}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    {c : ℕ → S → Fin d → ℝ} {c' : Fin d → ℝ} (hc : LpRootRate μ fun n ω => ‖c n ω - c'‖)
    (hm : ∀ n, AEMeasurable (c n) μ) :
    LpRootRate μ fun n ω => traceDistance (P.rows K (c n ω) (X n ω)) (P.rows K c' (X n ω)) :=
  lpRootRate_iff.2 (rows_otilde hP (fun n => (hX n).measurable) hX hm (lpRootRate_iff.1 hc) fun _ _ => by
    simpa only [sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero,
      zero_div, Real.sqrt_zero] using OTilde.zero (ν := fun _ : ℕ => μ) (a := -(1 / 2)))

end TensorEngine.Programs.OuterNG
