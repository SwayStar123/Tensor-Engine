import TensorEngine.Proofs.Programs.OuterRate.InputLaw
import TensorEngine.Proofs.Programs.OuterRate.Shadow
import TensorEngine.Proofs.Programs.OuterRate.Transfer
import TensorEngine.Proofs.StableDegree.Moments.GVar

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {M d : ℕ} (P : ScalarProgram M d) {μ : ∀ n, Measure (Input M d n)}
    [∀ n, IsProbabilityMeasure (μ n)]

/-- The simulated G-vars of the integrated program depend only on the Gaussian driver. -/
abbrev ScalarProgram.resampledShadow (K : ℕ) {n : ℕ} (E : Rows n K) :=
  GenX.resGen P.mat P.tr
    (GenX.xM P.σ (Outer.phiFz P.mat P.tr P.σ P.order (P.kernel 0) K) Outer.psi0) K E

/-- P74 §4, glue the driver over the full frozen G-var array while retaining the original joint inputs. -/
theorem glue_shadow_driver (hμ : GaussianInputs μ) (K : ℕ) :
    ∃ γ : ∀ n, Measure (CoupledInput M d K n), DriverCoupling μ γ ∧
      ∀ n, ∀ᵐ v ∂(γ n), Outer.frG P.mat P.tr P.σ P.order (P.kernel 0) K n K v.1.1 =
        P.resampledShadow K v.2 := by
  let φ := Outer.phiFz P.mat P.tr P.σ P.order (P.kernel 0) K
  have hφ : GenX.JointPL φ :=
    Outer.jointPL_phiH (Outer.pl_trunc fun a _ => Outer.frz_pl _ _ P.zeroKernPL K a)
  have h0 : GenX.JointPL Outer.psi0 := fun a => ⟨0, 0, fun x y => by simp [Outer.psi0]⟩
  have hX := GenX.meas_xM P.σ hφ h0
  have oneWidth (n : ℕ) :=
    let F := GenX.gvarsT P.mat P.tr (GenX.xM P.σ φ Outer.psi0) n K
    let G := GenX.resGen P.mat P.tr (GenX.xM P.σ φ Outer.psi0) (n := n) K
    have hF : Measurable F := GenX.measurable_gvarsTM P.mat P.tr P.σ hX K
    have hG : Measurable G := GenX.measurable_resGen P.mat P.tr _ hX K
    have he : (μ n).map (F ∘ Prod.fst) = (Limits.weightLaw n K).map G := by
      rw [← Measure.map_map hF measurable_fst, hμ n]
      exact GenX.resampleGen_law P.mat P.tr _ hX K
    couple_over_image (μ n) (Limits.weightLaw n K) (hF.comp measurable_fst) hG he
  choose γ hfst hsnd hmatch using oneWidth
  exact ⟨γ, ⟨hfst, hsnd⟩, hmatch⟩

variable {K : ℕ} {γ : ∀ n, Measure (CoupledInput M d K n)}

abbrev ShadowApprox (γ : ∀ n, Measure (CoupledInput M d K n)) {k : ℕ} (hk : k ≤ K) :=
  TraceRate γ (fun n v => P.shadowRows K k n v.1) (fun _ v => P.ketPrefix hk v.2)

abbrev ExecutedApprox (γ : ∀ n, Measure (CoupledInput M d K n)) {k : ℕ} (hk : k ≤ K) :=
  TraceRate γ (fun n v => P.executedRows k n v.1) (fun _ v => P.ketPrefix hk v.2)

private theorem traceRate_rowMap {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {ν : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (ν n)] {j l : ℕ}
    {A B : ∀ n, Ω n → Rows n j} (hA : CompleteOrder ν 0 fun n v => ‖A n v‖)
    (hB : CompleteOrder ν 0 fun n v => ‖B n v‖) (hAB : TraceRate ν A B)
    {F : (Fin j → ℝ) → Fin l → ℝ} (hF : Outer.CoordPL F) :
    TraceRate ν (fun n v i => F (A n v i)) (fun n v i => F (B n v i)) := by
  let e (c : Fin l) (n : ℕ) (v : Ω n) :=
    Real.sqrt (Stab.ms fun i => F (A n v i) c - F (B n v i) c)
  -- With zero summed slots the empirical kernel is just a function of the anchor.
  have he (c : Fin l) : RootRate ν (e c) := by
    obtain ⟨L, p, hc⟩ := hF c
    let anchor : ((Fin 0 → ℝ) × ((Fin j → ℝ) × Rows 0 j)) →+ (Fin j → ℝ) :=
      { toFun := fun x => x.2.1, map_zero' := rfl, map_add' := fun _ _ => rfl }
    have hq : Limits.PLn (fun x => F (anchor x) c) |L| p :=
      Limits.PLn.comp_hom (f := fun u => F u c) hc anchor fun x =>
        (le_max_left ‖x.2.1‖ ‖x.2.2‖).trans (le_max_right ‖x.1‖ ‖x.2‖)
    have hz : RootRate ν (fun _ _ => ‖(0 : Fin 0 → ℝ)‖) := by
      simpa only [norm_zero] using rootRate_zero ν
    simpa only [Outer.vstat_zero] using
      (empirical_outer_perturbation (t := fun _ _ => (0 : Fin 0 → ℝ)) hq hz hA hB hAB)
  -- The joint Frobenius distance is at most the sum of the column RMS errors.
  refine rootRate_of_polynomial_bound (bad := fun _ => ∅) (C := 1) (q := 0)
    (Rate.rateIdeal_summableRate.measure_zero fun _ => by simp only [measure_empty]) hA he ?_
  intro n _ v _
  simp only [traceDistance, e, pow_zero, one_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  apply Real.sqrt_le_iff.mpr
  refine ⟨Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _, ?_⟩
  simpa only [e, Real.sq_sqrt (Stab.ms_nonneg _)] using
    (Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ) (f := fun c => e c n v)
      (fun c _ => Real.sqrt_nonneg _))

/-- P74 §4.5, one frozen coupling controls the registers and G-vars of all its prefixes. -/
theorem shadow_prefix_rate (hc : DriverCoupling μ γ)
    (hmatch : ∀ n, ∀ᵐ v ∂(γ n), Outer.frG P.mat P.tr P.σ P.order (P.kernel 0) K n K v.1.1 =
      P.resampledShadow K v.2) {k : ℕ} (hk : k ≤ K) : ShadowApprox P γ hk := by
  letI : ∀ n, IsProbabilityMeasure (γ n) := fun n => by
    haveI : IsProbabilityMeasure ((γ n).map Prod.snd) := by
      rw [hc.driver n]
      infer_instance
    exact Measure.isProbabilityMeasure_of_map (f := Prod.snd) measurable_snd.aemeasurable
  let H := Outer.frz P.mat P.tr P.σ P.order (P.kernel 0) K
  let φ := Outer.phiFz P.mat P.tr P.σ P.order (P.kernel 0) K
  let Z := GenX.zG P.mat P.tr P.σ φ K (GenX.thetaStarG P.mat P.tr P.σ φ Outer.psi0 K K)
  let A (n : ℕ) (v : CoupledInput M d K n) :=
    Outer.frG P.mat P.tr P.σ P.order (P.kernel 0) K n K v.1.1
  let B (n : ℕ) (v : CoupledInput M d K n) : Rows n K := fun i => Z (v.2 i)
  have hφ : GenX.JointPL φ :=
    Outer.jointPL_phiH (Outer.pl_trunc fun a _ => Outer.frz_pl _ _ P.zeroKernPL K a)
  have hZ : Outer.CoordPL Z := fun c =>
    (GenX.locPL_stGM P.mat P.tr P.σ φ hφ K _ c 0).pl_at
  -- Pull the full trace estimate back along the driver marginal using the matched shadow.
  have hAB : TraceRate γ A B := by
    have hr := momentFree_resampled_trace_rate P.mat P.tr P.σ φ hφ (fun _ _ _ _ => rfl) K
    intro ε hε δ hδ
    let bad (n : ℕ) := {E : Rows n K | δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤
      |traceDistance (P.resampledShadow K E) (fun i => Z (E i))|}
    refine Rate.rateIdeal_summableRate.mono (b := fun m => Limits.weightLaw (m + 1) K (bad (m + 1)))
      (fun m => ?_) (hr ε hε δ hδ)
    let n := m + 1
    calc
      _ ≤ γ n (Prod.snd ⁻¹' bad n) := by
        apply measure_mono_ae
        filter_upwards [hmatch n] with v hv
        intro hvbad
        change _ ≤ |traceDistance (A n v) (B n v)| at hvbad
        change _ ≤ |traceDistance (P.resampledShadow K v.2) (B n v)|
        rwa [show A n v = P.resampledShadow K v.2 from hv] at hvbad
      _ ≤ (γ n).map Prod.snd (bad n) := Measure.le_map_apply measurable_snd.aemeasurable _
      _ = _ := by rw [hc.driver n]
  have hA := coupled_coordinate_envelope (fun _ => measurable_snd) hc.driver hZ hAB
  have hBB : TraceRate γ B B := by
    simpa only [TraceRate, traceDistance, sub_self, Stab.ms, zero_pow (by norm_num : 2 ≠ 0),
      Finset.sum_const_zero, zero_div, Real.sqrt_zero] using (rootRate_zero γ)
  have hB := coupled_coordinate_envelope (fun _ => measurable_snd) hc.driver hZ hBB
  -- Restriction followed by the frozen registers is a coordinatewise PL test of the full row.
  let F (u : Fin K → ℝ) := Outer.rowF H k (fun a => u (Fin.castLE hk a))
  have hF : Outer.CoordPL F :=
    Outer.CoordPL.comp (Ψ := fun (u : Fin K → ℝ) (a : Fin k) => u (Fin.castLE hk a))
      (Outer.coordPL_rowF (H := H) (b := k)
      fun a _ => Outer.frz_pl _ _ P.zeroKernPL K a)
      (fun a => ⟨1, 0, pseudoLipschitz_coord (Fin.castLE hk a)⟩)
  have hrate := traceRate_rowMap hA hB hAB hF
  have hleft : (fun n (v : CoupledInput M d K n) i => F (A n v i)) =
      (fun n v => P.shadowRows K k n v.1) := by
    funext n v i
    exact congrArg (Outer.rowF H k)
      (congrFun (Stab.gvars_restrict P.mat P.tr (GenX.xM P.σ φ Outer.psi0) v.1.1 hk) i)
  -- The population parameters restrict at the same fixed horizon K.
  have hright : (fun n (v : CoupledInput M d K n) i => F (B n v i)) =
      (fun _ v => P.ketPrefix hk v.2) := by
    funext n v i
    apply congrArg (Outer.rowF H k)
    change (fun a => Z (v.2 i) (Fin.castLE hk a)) =
      Outer.zRow P.mat P.tr P.σ K k H (fun a => v.2 i (Fin.castLE hk a))
    rw [← Outer.zG_phiFz (r := P.order) (ψ := P.kernel 0) hk]
    exact funext (GenX.zG_stage P.mat P.tr P.σ φ Outer.psi0 (K := K) hk (v.2 i))
  rwa [hleft, hright] at hrate

/-- P74 §5 (11), the new executed register versus the integrated register on the iid prefix. -/
theorem executed_register_rate (hc : DriverCoupling μ γ) {k : ℕ} (hk : k ≤ K)
    (hi : RootRate μ fun _ x => ‖x.2‖) (ih : ExecutedApprox P γ hk) :
    RootRate γ fun n v => Real.sqrt (Stab.ms fun i =>
      Outer.reg P.order (P.kernel v.1.2)
        (Outer.exG P.mat P.tr P.σ P.order (P.kernel v.1.2) n k v.1.1) k i -
      Outer.vlim (P.ketRow K k) (P.order k)
        (fun w => P.kernel 0 k (P.ketPrefix hk v.2 i) w)) := by
  -- The Gaussian driver marginal gives the coupling total mass one.
  letI : ∀ n, IsProbabilityMeasure (γ n) := fun n => by
    apply (Measure.isProbabilityMeasure_map_iff (μ := γ n) measurable_snd.aemeasurable).1
    rw [hc.driver n]
    infer_instance
  -- The ket at stage k reads the first k columns of the coupled driver.
  let E (n : ℕ) : CoupledInput M d K n → Rows n k := StableDeg.firstCols hk ∘ Prod.snd
  have hm (n : ℕ) : Measurable (E n) :=
    (StableDeg.measurable_firstCols hk).comp measurable_snd
  have hlaw (n : ℕ) : (γ n).map (E n) = Limits.weightLaw n k := by
    change (γ n).map (StableDeg.firstCols hk ∘ Prod.snd) = _
    rw [← Measure.map_map (StableDeg.measurable_firstCols hk) measurable_snd,
      hc.driver n, StableDeg.weightLaw_map_firstCols]
  -- Each scalar tail event has its original probability under the input marginal.
  have ht : RootRate γ (fun _ v => ‖v.1.2‖) := by
    intro ε hε δ hδ
    have tail (n : ℕ) (a : ℝ) :
        γ n {v | a ≤ |‖v.1.2‖|} = μ n {x | a ≤ |‖x.2‖|} := by
      have hs : MeasurableSet {x : Input M d n | a ≤ |‖x.2‖|} :=
        measurableSet_le measurable_const measurable_snd.norm.abs
      rw [← hc.input n, Measure.map_apply measurable_fst hs]
    simpa only [tail] using hi ε hε δ hδ
  have hΦ : Outer.CoordPL (P.ketRow K k) :=
    (Outer.frRows_good (mat := P.mat) (tr := P.tr) (σ := P.σ) P.zeroKernPL hk).1
  obtain ⟨L, p, hq⟩ := P.kernel_pl k
  have hr := coupled_outer_register_rate (μ := γ) (E := E) (Φ := P.ketRow K k)
    (R := fun n v => P.executedRows k n v.1) (t := fun _ v => v.1.2)
    (r := P.order k) hm hlaw hΦ ih ht hq
  -- At its own stage the executed register is precisely the V-statistic of these rows.
  simpa only [Outer.reg_of_le P.order _ _ (le_refl k), ScalarProgram.executedRows,
    Outer.exRows, Outer.vstat] using hr

/-- P74 §5 (10)–(13), a shared MatMul transfers the new register error in either orientation. -/
theorem executed_trace_succ (hμ : GaussianInputs μ) (hc : DriverCoupling μ γ) {k : ℕ} (hk : k < K)
    (hs : ShadowApprox P γ hk) (ih : ExecutedApprox P γ hk.le)
    (hr : RootRate γ fun n v => Real.sqrt (Stab.ms fun i =>
      Outer.reg P.order (P.kernel v.1.2)
        (Outer.exG P.mat P.tr P.σ P.order (P.kernel v.1.2) n k v.1.1) k i -
      Outer.vlim (P.ketRow K k) (P.order k)
        (fun w => P.kernel 0 k (P.ketPrefix hk.le v.2 i) w))) :
    ExecutedApprox P γ hk := by
  sorry

/-- P74 (13)–(14), the finite induction on one coupling from initialization through the final trace. -/
theorem executed_driver_rate (hμ : GaussianInputs μ) (hi : RootRate μ fun _ x => ‖x.2‖) (K : ℕ) :
    ∃ γ : ∀ n, Measure (CoupledInput M d K n), DriverCoupling μ γ ∧ ExecutedApprox P γ (k := K) le_rfl := by
  obtain ⟨γ, hc, hmatch⟩ := glue_shadow_driver P hμ K
  have step : ∀ k (hk : k ≤ K), ExecutedApprox P γ hk := by
    intro k
    induction k with
    | zero =>
      intro hk
      -- At horizon zero the sum defining the distance has no columns.
      have empty_dist {n : ℕ} (A B : Rows n 0) : traceDistance A B = 0 := by
        unfold traceDistance
        rw [Fin.sum_univ_zero, Real.sqrt_zero]
      change RootRate γ (fun n ω =>
        traceDistance (k := 0) (P.executedRows 0 n ω.1) (P.ketPrefix hk ω.2))
      simpa only [empty_dist] using (rootRate_zero γ)
    | succ k ih =>
      intro hk
      have h := ih (Nat.le_of_succ_le hk)
      exact executed_trace_succ P hμ hc hk (shadow_prefix_rate P hc hmatch hk) h
        (executed_register_rate P hc (Nat.le_of_succ_le hk) hi h)
  exact ⟨γ, hc, step K le_rfl⟩

end TensorEngine.Programs.OuterRate
