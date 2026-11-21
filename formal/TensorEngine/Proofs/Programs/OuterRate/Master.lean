import TensorEngine.Proofs.Programs.OuterRate.Coupling
import TensorEngine.Proofs.Programs.OuterRate.Pathwise

open MeasureTheory Filter

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {M d : ℕ} (P : ScalarProgram M d) {μ : ∀ n, Measure (Input M d n)}
    [∀ n, IsProbabilityMeasure (μ n)] {K : ℕ}

/-- The joint law of all vector kets, including the registers, for a single row. -/
def ScalarProgram.ketLaw (K : ℕ) : Measure (Fin (K + K) → ℝ) :=
  (stdPi K).map (P.ketRow K K)

/-- TP4b Avg after a coordinatewise nonlinearity on the current scalar inputs and vector trace. -/
def ScalarProgram.scalarReadout (K : ℕ) (f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ)
    (n : ℕ) (x : Input M d n) : ℝ :=
  (∑ i, f (x.2, P.executedRows K n x i)) / n

private theorem rootRate_map_iff {A B : ℕ → Type*}
    [∀ n, MeasurableSpace (A n)] [∀ n, MeasurableSpace (B n)]
    {ρ : ∀ n, Measure (A n)} {ν : ∀ n, Measure (B n)}
    (F : ∀ n, A n → B n) (hF : ∀ n, Measurable (F n)) (hν : ∀ n, (ρ n).map (F n) = ν n)
    {X : ∀ n, B n → ℝ} (hX : ∀ n, Measurable (X n)) :
    RootRate ν X ↔ RootRate ρ (fun n a => X n (F n a)) := by
  -- Every moving-threshold event has the same probability as its preimage.
  have htail (n : ℕ) (t : ℝ) :
      ν n {b | t ≤ |X n b|} = ρ n {a | t ≤ |X n (F n a)|} := by
    rw [← hν n]
    exact Measure.map_apply (hF n) (measurableSet_le measurable_const (hX n).abs)
  simp only [RootRate, CompleteOrder, htail]

private theorem ketRow_coordPL : Outer.CoordPL (P.ketRow K K) :=
  (Outer.frRows_good (mat := P.mat) (tr := P.tr) (σ := P.σ) P.zeroKernPL (K := K) le_rfl).1

/-- Mapping the common driver to its ket rows gives the product of the one-row joint laws. -/
theorem ket_coupling_of_driver {γ : ∀ n, Measure (CoupledInput M d K n)}
    (hc : DriverCoupling μ γ) (hx : ExecutedApprox P γ (k := K) le_rfl) :
    ∃ π : ∀ n, Measure (Rows n (K + K) × Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (P.executedRows K n)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => P.ketLaw K) ∧
      RootRate π (fun _ v => traceDistance v.1 v.2) := by
  let rows := fun n (E : Rows n K) (i : Fin n) => P.ketRow K K (E i)
  have hk : Measurable (P.ketRow K K) := (ketRow_coordPL P).continuous.measurable
  have hrows (n : ℕ) : Measurable (rows n) :=
    measurable_pi_iff.2 fun i => hk.comp (measurable_pi_apply i)
  let pair := fun n (v : CoupledInput M d K n) => (P.executedRows K n v.1, rows n v.2)
  have hp (n : ℕ) : Measurable (pair n) :=
    ((P.measurable_executedRows K n).comp measurable_fst).prodMk ((hrows n).comp measurable_snd)
  refine ⟨fun n => (γ n).map (pair n), ?_, ?_, ?_⟩
  · intro n
    calc
      ((γ n).map (pair n)).map Prod.fst = (γ n).map (Prod.fst ∘ pair n) :=
        Measure.map_map measurable_fst (hp n)
      -- The first component of the pair depends only on the original input.
      _ = (γ n).map (P.executedRows K n ∘ Prod.fst) := rfl
      _ = ((γ n).map Prod.fst).map (P.executedRows K n) :=
        (Measure.map_map (P.measurable_executedRows K n) measurable_fst).symm
      _ = _ := congrArg (Measure.map (P.executedRows K n)) (hc.input n)
  · intro n
    calc
      ((γ n).map (pair n)).map Prod.snd = (γ n).map (Prod.snd ∘ pair n) :=
        Measure.map_map measurable_snd (hp n)
      -- The second component applies the ket map row by row to the driver.
      _ = (γ n).map (rows n ∘ Prod.snd) := rfl
      _ = ((γ n).map Prod.snd).map (rows n) := (Measure.map_map (hrows n) measurable_snd).symm
      _ = (Limits.weightLaw n K).map (rows n) := congrArg (Measure.map (rows n)) (hc.driver n)
      _ = _ := Measure.pi_map_pi (μ := fun _ : Fin n => stdPi K)
        (f := fun _ => P.ketRow K K) (fun _ => hk.aemeasurable)
  · -- Pulling the trace distance back along the pair recovers the full-prefix error.
    have hd (n : ℕ) : Measurable (fun v : Rows n (K + K) × Rows n (K + K) =>
        traceDistance v.1 v.2) := by
      unfold traceDistance Stab.ms
      fun_prop
    exact (rootRate_map_iff (ρ := γ) pair hp (fun _ => rfl) hd).2 hx

/-- P74 Thm 1.2 (V), complete dequivalence in TP4b Rem 2.6.11 [TP4b:1241-1246] and Lem 4.8.2 (`lem:otimes_tp_comparison`). -/
theorem nexort_vector_rate (hμ : GaussianInputs μ) (hi : RootRate μ fun _ x => ‖x.2‖) (K : ℕ) :
    ∃ π : ∀ n, Measure (Rows n (K + K) × Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (P.executedRows K n)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => P.ketLaw K) ∧
      RootRate π (fun _ v => traceDistance v.1 v.2) := by
  obtain ⟨γ, hc, hx⟩ := executed_driver_rate P hμ hi K
  exact ket_coupling_of_driver P hc hx

/-- P74 §5 (12), Avg contributes a centered iid fluctuation in addition to the row error. -/
theorem readout_rate_of_driver {γ : ∀ n, Measure (CoupledInput M d K n)}
    (hc : DriverCoupling μ γ) (hx : ExecutedApprox P γ (k := K) le_rfl)
    (hi : RootRate μ fun _ x => ‖x.2‖) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    RootRate μ fun n x => P.scalarReadout K f n x - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K) := by
  -- Avg is a one-slot outer kernel reading the summed row and ignoring the anchor.
  let A : ((Fin d → ℝ) × ((Fin (K + K) → ℝ) × Rows 1 (K + K))) →+
      ((Fin d → ℝ) × (Fin (K + K) → ℝ)) :=
    { toFun := fun z => (z.1, z.2.2 0)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hq : Limits.PLn (fun z => f (A z)) |L| p := hf.comp_hom A fun z => by
    change max ‖z.1‖ ‖z.2.2 0‖ ≤ ‖z‖
    exact max_le (norm_fst_le z)
      ((norm_le_pi_norm z.2.2 0).trans ((norm_snd_le z.2).trans (norm_snd_le z)))
  let input := fun n (v : CoupledInput M d K n) => v.1
  have ht : RootRate γ (fun _ v => ‖v.1.2‖) :=
    (rootRate_map_iff input (fun _ => measurable_fst) hc.input
      (X := fun _ x => ‖x.2‖) (fun _ => measurable_snd.norm)).1 hi
  -- The Gaussian driver marginal gives the coupling total mass one.
  letI : ∀ n, IsProbabilityMeasure (γ n) := fun n => by
    apply (Measure.isProbabilityMeasure_map_iff (f := Prod.snd) measurable_snd.aemeasurable).1
    rw [hc.driver n]
    infer_instance
  have hr := coupled_outer_register_rate (E := fun n (v : CoupledInput M d K n) => v.2)
    (fun _ => measurable_snd) hc.driver (ketRow_coordPL P (K := K))
    (R := fun n v => P.executedRows K n v.1) hx (t := fun _ v => v.1.2) ht hq
  -- Peeling the single slot gives the executed average and the population ket integral.
  have havg (n : ℕ) (x : Input M d n) :
      Outer.vstat (fun w : Rows 1 (K + K) => f (x.2, w 0)) (P.executedRows K n x) =
        P.scalarReadout K f n x := by
    rw [Outer.vstat_succ (r := 0)]
    simp only [Outer.vstat_zero, Fin.cons_zero, ScalarProgram.scalarReadout]
  let center := ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K)
  have hlim : Outer.vlim (P.ketRow K K) 1 (fun w => f (0, w 0)) = center := by
    simp only [Outer.vlim, Fin.cons_zero, center]
  change RootRate γ (fun n v => Real.sqrt (Stab.ms (n := n) (fun _ =>
    Outer.vstat (fun w : Rows 1 (K + K) => f (v.1.2, w 0)) (P.executedRows K n v.1) -
      Outer.vlim (P.ketRow K K) 1 (fun w => f (0, w 0))))) at hr
  simp only [havg, hlim] at hr
  -- The centered readout is measurable on the original input space.
  have hm (n : ℕ) : Measurable (fun x => P.scalarReadout K f n x - center) := by
    have hrow (i : Fin n) : Measurable (fun x : Input M d n => f (x.2, P.executedRows K n x i)) :=
      hf.continuous.measurable.comp
        (measurable_snd.prodMk ((measurable_pi_apply i).comp (P.measurable_executedRows K n)))
    exact ((Finset.measurable_fun_sum Finset.univ fun i _ => hrow i).div_const (n : ℝ)).sub_const center
  apply (rootRate_map_iff input (fun _ => measurable_fst) hc.input hm).2
  -- On every positive width the RMS of a constant column is its absolute value.
  have hms (m : ℕ) (a : ℝ) : Stab.ms (n := m + 1) (fun _ => a) = a ^ 2 := by
    simp only [Stab.ms, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_div_cancel_left₀ _ (by positivity)
  intro ε hε δ hδ
  simpa only [hms, Real.sqrt_sq_eq_abs, abs_abs, input] using hr ε hε δ hδ

/-- P74 Thm 1.2 (S), the complete-rate form of TP4b Thm 2.6.10 [TP4b:1219-1239] for Gaussian initialization. -/
theorem nexort_scalar_rate (hμ : GaussianInputs μ) (hi : RootRate μ fun _ x => ‖x.2‖)
    (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    RootRate μ fun n x => P.scalarReadout K f n x - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K) := by
  obtain ⟨γ, hc, hx⟩ := executed_driver_rate P hμ hi K
  exact readout_rate_of_driver P hc hx hi hf

section Pathwise

variable {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Input M d n) (hm : ∀ n, Measurable (X n))
    (hμ : GaussianInputs (fun n => ρ.map (X n))) (hi : ASRootRate ρ fun n ω => ‖(X n ω).2‖)

include hm hμ hi

/-- TP4b Thm 2.6.10 [TP4b:1219-1239], the scalar rate on the given Gaussian input space. -/
theorem nexort_scalar_rate_as (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    ASRootRate ρ fun n ω => P.scalarReadout K f n (X n ω) - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K) := by
  obtain ⟨Y, hY, hG, hI, he⟩ := complete_input_modification X hm hμ hi
  have h := asRootRate_of_complete (ρ := ρ) (nexort_scalar_rate P hG hI K hf) Y hY (fun _ => rfl)
  -- Eventually equal inputs give equal readouts with the same deterministic centering.
  apply h.congr_eventually
  exact he.mono fun ω hω => hω.mono fun n hn =>
    congrArg (fun x => P.scalarReadout K f n x - ∫ ξ, f (0, P.ketRow K K ξ) ∂(stdPi K)) hn

/-- TP4b Rem 2.6.11 and P74 §8, with the entire original sample retained on the extension. -/
theorem nexort_vector_rate_as (K : ℕ) :
    ∃ Q : Measure (Ω × (∀ n, Rows n (K + K))), Q.map Prod.fst = ρ ∧
      (∀ n, Q.map (fun z => z.2 n) = Measure.pi fun _ : Fin n => P.ketLaw K) ∧
      ASRootRate Q (fun n z => traceDistance (P.executedRows K n (X n z.1)) (z.2 n)) := by
  obtain ⟨Y, hY, hG, hI, he⟩ := complete_input_modification X hm hμ hi
  obtain ⟨π, hfst, hsnd, hd⟩ := nexort_vector_rate P hG hI K
  let R := fun n ω => P.executedRows K n (Y n ω)
  have hR (n : ℕ) : Measurable (R n) := (P.measurable_executedRows K n).comp (hY n)
  obtain ⟨Q, hQ, hpair⟩ := extend_width_couplings ρ R hR π (fun n =>
    (hfst n).trans (Measure.map_map (P.measurable_executedRows K n) (hY n)))
  let pair := fun n (z : Ω × (∀ n, Rows n (K + K))) => (R n z.1, z.2 n)
  have hmPair (n : ℕ) : Measurable (pair n) :=
    ((hR n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
  refine ⟨Q, hQ, fun n => ?_, ?_⟩
  · -- Project the joint law at width n onto its ket rows.
    calc
      _ = (Q.map (pair n)).map Prod.snd := (Measure.map_map measurable_snd (hmPair n)).symm
      _ = (π n).map Prod.snd := congrArg (Measure.map Prod.snd) (hpair n)
      _ = _ := hsnd n
  · have h := asRootRate_of_complete hd pair hmPair hpair
    have heQ : ∀ᵐ z ∂Q, ∀ᶠ n in atTop, Y n z.1 = X n z.1 :=
      ae_of_ae_map (p := fun ω => ∀ᶠ n in atTop, Y n ω = X n ω)
        measurable_fst.aemeasurable (hQ.symm ▸ he)
    exact h.congr_eventually (heQ.mono fun z hz => hz.mono fun n hn => by
      change traceDistance (P.executedRows K n (Y n z.1)) (z.2 n) = _
      rw [hn])

end Pathwise

end TensorEngine.Programs.OuterRate
