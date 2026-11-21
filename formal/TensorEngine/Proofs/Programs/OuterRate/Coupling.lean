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

/-- P74 §4.5, one frozen coupling controls the registers and G-vars of all its prefixes. -/
theorem shadow_prefix_rate (hc : DriverCoupling μ γ)
    (hmatch : ∀ n, ∀ᵐ v ∂(γ n), Outer.frG P.mat P.tr P.σ P.order (P.kernel 0) K n K v.1.1 =
      P.resampledShadow K v.2) {k : ℕ} (hk : k ≤ K) : ShadowApprox P γ hk := by
  sorry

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
