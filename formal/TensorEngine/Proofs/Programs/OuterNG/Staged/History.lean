/- Leg R1 of the staged vector rate (task 136, G10 S7 §2.5): on one draw, the rows at fed-back scalars c_n and at
   fixed scalars c' differ by an Lᵖ root rate when c_n → c' at that rate (`rows_scalar_lp_rate`). Pathwise, line by
   line, a register moves by at most Env·(‖Δc‖ + (1 + r)Δ) (pseudo-Lipschitz kernels) and a MatMul by
   |s|‖W/√n‖_op times its register's move. The envelope is Õ(1) through the rows at c' (`staged_maxRow`) and √nΔ,
   the operator norm through `opNorm_moments`, so Δ stays Õ(n^-1/2) line by line. -/
import TensorEngine.Proofs.Programs.OuterNG.Staged.Moments
import TensorEngine.Proofs.Programs.OuterNG.Staged.Pathwise

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d n : ℕ}

variable {P : PrimitiveProgram M V d} {K : ℕ}

/-- Leg R1 [s7 §2.5]: on Setup 2.6.4 draws of a staged program, rows at scalars c_n that converge to c' at an Lᵖ root
    rate stay at that rate from the rows at c', pathwise on the same draw (the scalars may read the draw). -/
theorem rows_scalar_lp_rate {S : Type*} [MeasurableSpace S] {μ : Measure S} (hP : Staged P K) {E : EntryLaws M}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    {c : ℕ → S → Fin d → ℝ} {c' : Fin d → ℝ} (hc : LpRootRate μ fun n ω => ‖c n ω - c'‖)
    (hm : ∀ n, AEMeasurable (c n) μ) :
    LpRootRate μ fun n ω => traceDistance (P.rows K (c n ω) (X n ω)) (P.rows K c' (X n ω)) := by
  have : IsProbabilityMeasure μ :=
    (Measure.isProbabilityMeasure_map_iff (hX 0).measurable.aemeasurable).1 ((hX 0).map_eq ▸ inferInstance)
  obtain ⟨m, hmE⟩ := E.moments
  have hdc : OTilde (fun _ => μ) (-(1 / 2)) fun n ω => ‖c n ω - c'‖ := lpRootRate_iff.1 hc
  have hdcm (n : ℕ) : AEStronglyMeasurable (fun ω => ‖c n ω - c'‖) μ :=
    ((hm n).sub aemeasurable_const).norm.aestronglyMeasurable
  have hR (k n : ℕ) : AEMeasurable (fun ω => P.rows k (c n ω) (X n ω)) μ :=
    (measurable_primitive_rows P k n).comp_aemeasurable ((hX n).measurable.aemeasurable.prodMk (hm n))
  have hR' (k n : ℕ) : Measurable fun ω => P.rows k c' (X n ω) := (measurable_rows P k c' n).comp (hX n).measurable
  have hΔ (k n : ℕ) : AEStronglyMeasurable
      (fun ω => traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X n ω))) μ :=
    (measurable_traceDistance.comp_aemeasurable ((hR k n).prodMk (hR' k n).aemeasurable)).aestronglyMeasurable
  rw [lpRootRate_iff]
  suffices h : ∀ k ≤ K, OTilde (fun _ => μ) (-(1 / 2))
      fun n ω => traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X n ω)) from h K le_rfl
  intro k hk
  induction k with
  | zero =>
    have h0 : (fun n ω => traceDistance (P.rows 0 (c n ω) (X n ω)) (P.rows 0 c' (X n ω))) = fun _ _ => 0 := by
      funext n ω
      rw [traceDistance, Finset.sum_eq_zero fun j _ => Fin.elim0 j, Real.sqrt_zero]
    rw [h0]
    exact fun p hp ε hε => ⟨0, Eventually.of_forall fun n => by simp⟩
  | succ k ih =>
    have hkK : k < K := hk
    have ih := ih hkK.le
    obtain ⟨L, hL, p, hstep⟩ := traceDistance_rows_succ_le P k
    have hM : OTilde (fun _ => μ) 0 fun n ω => ‖P.rows k c' (X n ω)‖ :=
      OTilde.comp hX (fun n => (measurable_rows P k c' n).norm.aestronglyMeasurable) (staged_maxRow hP E c' hkK.le)
    have hsq : OTilde (fun _ => μ) 0 fun n ω =>
        Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X n ω)) := by
      have h := ih.width_mul (1 / 2)
      rw [neg_add_cancel] at h
      simpa only [← Real.sqrt_eq_rpow] using h
    have hop : OTilde (fun _ => μ) 0 fun n ω => opFactor (P.step k) (X n ω) := by
      cases P.step k with
      | register => simpa [opFactor] using OTilde.const (ν := fun _ : ℕ => μ) (0 : ℝ)
      | input v => simpa [opFactor] using OTilde.const (ν := fun _ : ℕ => μ) (0 : ℝ)
      | matMul w t σ =>
        have hW : OTilde (fun n => Univ.prodLaw (E.law n)) 0
            fun n Ws => Univ.opNorm fun i j => blk Ws w i j / Real.sqrt n := fun q hq ε hε => by
          obtain ⟨C, hC⟩ := Univ.opNorm_moments m hq hε
          exact ⟨C, (eventually_ge_atTop 1).mono fun n hn => by simpa only [zero_add] using hC hn _ (hmE n) w⟩
        have hsnd (n : ℕ) : MeasurePreserving (fun ω => (X n ω).2) μ (Univ.prodLaw (E.law n)) := by
          have : ∀ e, IsProbabilityMeasure (E.law n e) := fun e => (E.std n e).prob
          have : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
            unfold Univ.prodLaw
            infer_instance
          exact (measurePreserving_snd (μ := Measure.pi fun _ : Fin n => stdPi V)).comp (hX n)
        exact (OTilde.comp hsnd (fun n => (Univ.continuous_opNorm.measurable.comp (measurable_pi_iff.2 fun i =>
          measurable_pi_iff.2 fun j => (measurable_pi_apply (w, i, j)).div_const _)).aestronglyMeasurable)
          hW).const_mul |σ|
    have hopm (n : ℕ) : AEStronglyMeasurable (fun ω => 1 + opFactor (P.step k) (X n ω)) μ :=
      aestronglyMeasurable_const.add ((measurable_opFactor _ n).comp (hX n).measurable).aestronglyMeasurable
    -- The envelope's base 1 + 2‖c'‖ + ‖Δc‖ + 2‖rows at c'‖ + √nΔ_k is Õ(1).
    have hbase := (((OTilde.const (ν := fun _ : ℕ => μ) (1 + 2 * ‖c'‖)).add (hdc.mono_exp (by norm_num))).add
      (hM.const_mul 2)).add hsq
    have hbasem (n : ℕ) : AEStronglyMeasurable (fun ω => 1 + 2 * ‖c'‖ + ‖c n ω - c'‖ +
        2 * ‖P.rows k c' (X n ω)‖ + Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X n ω)))
        μ :=
      ((aestronglyMeasurable_const.add (hdcm n)).add ((hR' k n).norm.aestronglyMeasurable.const_mul 2)).add
        ((hΔ k n).const_mul _)
    have hEnv := (hbase.pow hbasem (p + 1) p.succ_pos).const_mul L
    have hEnvm (n : ℕ) : AEStronglyMeasurable (fun ω => L * |1 + 2 * ‖c'‖ + ‖c n ω - c'‖ +
        2 * ‖P.rows k c' (X n ω)‖ + Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω))
          (P.rows k c' (X n ω))| ^ (p + 1)) μ :=
      ((continuous_abs.comp_aestronglyMeasurable (hbasem n)).pow _).const_mul L
    have hF₁ := ((OTilde.const (ν := fun _ : ℕ => μ) 1).add hop).mul hEnv hopm hEnvm
    have hF₂ := hdc.add (ih.const_mul (1 + (P.line k).order))
    have hF := hF₁.mul hF₂ (fun n => (hopm n).mul (hEnvm n)) fun n => (hdcm n).add ((hΔ k n).const_mul _)
    refine (ih.add (hF.mono_exp (by simp))).mono (hΔ (k + 1)) fun n ω => ?_
    have hb : 0 ≤ 1 + 2 * ‖c'‖ + ‖c n ω - c'‖ + 2 * ‖P.rows k c' (X n ω)‖ +
        Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X n ω)) := by
      have := Real.sqrt_nonneg (n : ℝ)
      have : 0 ≤ traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X n ω)) := Real.sqrt_nonneg _
      positivity
    rw [abs_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
    refine (hstep (c n ω) c' (X n ω) (X n ω)).trans_eq ?_
    simp only [sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero,
      zero_div, Real.sqrt_zero, add_zero, abs_of_nonneg hb]

end TensorEngine.Programs.OuterNG
