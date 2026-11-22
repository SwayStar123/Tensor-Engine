import TensorEngine.Proofs.Programs.OuterRate.InputLaw
import TensorEngine.Proofs.Programs.OuterRate.Shadow
import TensorEngine.Proofs.Programs.OuterRate.Transfer
import TensorEngine.Proofs.Programs.Rate.Stab
import TensorEngine.Proofs.StableDegree.Moments.GVar

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

open OuterAS

variable {M d : ℕ} (P : ScalarProgram M d) {μ : ∀ n, Measure (Input M d n)}
    [∀ n, IsProbabilityMeasure (μ n)]

/-- The simulated G-vars of the integrated program depend only on the Gaussian driver. -/
abbrev resampledShadow (K : ℕ) {n : ℕ} (E : Rows n K) :=
  GenX.resGen P.mat P.tr
    (GenX.xM P.scale (Outer.phiFz P.mat P.tr P.scale P.order (P.kernel 0) K) Outer.psi0) K E

/-- P74 §4, glue the driver over the full frozen G-var array while retaining the original joint inputs. -/
theorem glue_shadow_driver (hμ : GaussianInputs μ) (K : ℕ) :
    ∃ γ : ∀ n, Measure (CoupledInput M d K n), DriverCoupling μ γ ∧
      ∀ n, ∀ᵐ v ∂(γ n), Outer.frG P.mat P.tr P.scale P.order (P.kernel 0) K n K v.1.1 =
        resampledShadow P K v.2 := by
  let φ := Outer.phiFz P.mat P.tr P.scale P.order (P.kernel 0) K
  have hφ : GenX.JointPL φ :=
    Outer.jointPL_phiH (Outer.pl_trunc fun a _ => Outer.frz_pl _ _ (kernPL_at P 0) K a)
  have h0 : GenX.JointPL Outer.psi0 := fun a => ⟨0, 0, fun x y => by simp [Outer.psi0]⟩
  have hX := GenX.meas_xM P.scale hφ h0
  have oneWidth (n : ℕ) :=
    let F := GenX.gvarsT P.mat P.tr (GenX.xM P.scale φ Outer.psi0) n K
    let G := GenX.resGen P.mat P.tr (GenX.xM P.scale φ Outer.psi0) (n := n) K
    have hF : Measurable F := GenX.measurable_gvarsTM P.mat P.tr P.scale hX K
    have hG : Measurable G := GenX.measurable_resGen P.mat P.tr _ hX K
    have he : (μ n).map (F ∘ Prod.fst) = (Limits.weightLaw n K).map G := by
      rw [← Measure.map_map hF measurable_fst, hμ n]
      exact GenX.resampleGen_law P.mat P.tr _ hX K
    couple_over_image (μ n) (Limits.weightLaw n K) (hF.comp measurable_fst) hG he
  choose γ hfst hsnd hmatch using oneWidth
  exact ⟨γ, ⟨hfst, hsnd⟩, hmatch⟩

variable {K : ℕ} {γ : ∀ n, Measure (CoupledInput M d K n)}

abbrev ShadowApprox (γ : ∀ n, Measure (CoupledInput M d K n)) {k : ℕ} (hk : k ≤ K) :=
  TraceRate γ (fun n v => shadowRows P K k n v.1) (fun _ v => ketPrefix P hk v.2)

abbrev ExecutedApprox (γ : ∀ n, Measure (CoupledInput M d K n)) {k : ℕ} (hk : k ≤ K) :=
  TraceRate γ (fun n v => inputRows P k n v.1) (fun _ v => ketPrefix P hk v.2)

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
    -- Evaluating the projection discards the empty tuple returned by the order-zero statistic.
    have anchor_eval (u : Fin j → ℝ) (w : Rows 0 j) :
        anchor ((0 : Fin 0 → ℝ), u, w) = u := rfl
    simpa only [Outer.vstat_zero, anchor_eval, e] using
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
    (hmatch : ∀ n, ∀ᵐ v ∂(γ n), Outer.frG P.mat P.tr P.scale P.order (P.kernel 0) K n K v.1.1 =
      resampledShadow P K v.2) {k : ℕ} (hk : k ≤ K) : ShadowApprox P γ hk := by
  letI : ∀ n, IsProbabilityMeasure (γ n) := fun n => by
    haveI : IsProbabilityMeasure ((γ n).map Prod.snd) := by
      rw [hc.driver n]
      infer_instance
    exact Measure.isProbabilityMeasure_of_map (f := Prod.snd) measurable_snd.aemeasurable
  let H := Outer.frz P.mat P.tr P.scale P.order (P.kernel 0) K
  let φ := Outer.phiFz P.mat P.tr P.scale P.order (P.kernel 0) K
  let Z := GenX.zG P.mat P.tr P.scale φ K (GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 K K)
  let A (n : ℕ) (v : CoupledInput M d K n) :=
    Outer.frG P.mat P.tr P.scale P.order (P.kernel 0) K n K v.1.1
  let B (n : ℕ) (v : CoupledInput M d K n) : Rows n K := fun i => Z (v.2 i)
  have hφ : GenX.JointPL φ :=
    Outer.jointPL_phiH (Outer.pl_trunc fun a _ => Outer.frz_pl _ _ (kernPL_at P 0) K a)
  have hZ : Outer.CoordPL Z := fun c =>
    (GenX.locPL_stGM P.mat P.tr P.scale φ hφ K _ c 0).pl_at
  -- Pull the full trace estimate back along the driver marginal using the matched shadow.
  have hAB : TraceRate γ A B := by
    have hr := momentFree_resampled_trace_rate P.mat P.tr P.scale φ hφ (fun _ _ _ _ => rfl) K
    intro ε hε δ hδ
    let bad (n : ℕ) := {E : Rows n K | δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤
      |traceDistance (resampledShadow P K E) (fun i => Z (E i))|}
    refine Rate.rateIdeal_summableRate.mono (b := fun m => Limits.weightLaw (m + 1) K (bad (m + 1)))
      (fun m => ?_) (hr ε hε δ hδ)
    let n := m + 1
    calc
      _ ≤ γ n (Prod.snd ⁻¹' bad n) := by
        apply measure_mono_ae
        filter_upwards [hmatch n] with v hv
        intro hvbad
        change _ ≤ |traceDistance (A n v) (B n v)| at hvbad
        change _ ≤ |traceDistance (resampledShadow P K v.2) (B n v)|
        rwa [show A n v = resampledShadow P K v.2 from hv] at hvbad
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
      fun a _ => Outer.frz_pl _ _ (kernPL_at P 0) K a)
      (fun a => ⟨1, 0, pseudoLipschitz_coord (Fin.castLE hk a)⟩)
  have hrate := traceRate_rowMap hA hB hAB hF
  have hleft : (fun n (v : CoupledInput M d K n) i => F (A n v i)) =
      (fun n v => shadowRows P K k n v.1) := by
    funext n v i
    exact congrArg (Outer.rowF H k)
      (congrFun (Stab.gvars_restrict P.mat P.tr (GenX.xM P.scale φ Outer.psi0) v.1.1 hk) i)
  -- The population parameters restrict at the same fixed horizon K.
  have hright : (fun n (v : CoupledInput M d K n) i => F (B n v i)) =
      (fun _ v => ketPrefix P hk v.2) := by
    funext n v i
    apply congrArg (Outer.rowF H k)
    change (fun a => Z (v.2 i) (Fin.castLE hk a)) =
      Outer.zRow P.mat P.tr P.scale K k H (fun a => v.2 i (Fin.castLE hk a))
    rw [← Outer.zG_phiFz (r := P.order) (ψ := P.kernel 0) hk]
    exact funext (GenX.zG_stage P.mat P.tr P.scale φ Outer.psi0 (K := K) hk (v.2 i))
  rwa [hleft, hright] at hrate

/-- P74 §5 (11), the new executed register versus the integrated register on the iid prefix. -/
theorem executed_register_rate (hc : DriverCoupling μ γ) {k : ℕ} (hk : k ≤ K)
    (hi : RootRate μ fun _ x => ‖x.2‖) (ih : ExecutedApprox P γ hk) :
    RootRate γ fun n v => Real.sqrt (Stab.ms fun i =>
      Outer.reg P.order (P.kernel v.1.2)
        (Outer.exG P.mat P.tr P.scale P.order (P.kernel v.1.2) n k v.1.1) k i -
      Outer.vlim (P.ketRow 0 K k) (P.order k)
        (fun w => P.kernel 0 k (ketPrefix P hk v.2 i) w)) := by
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
      change γ n (Prod.fst ⁻¹' {x : Input M d n | a ≤ |‖x.2‖|}) = _
      rw [← hc.input n, Measure.map_apply measurable_fst hs]
    simpa only [tail] using hi ε hε δ hδ
  have hΦ : Outer.CoordPL (P.ketRow 0 K k) :=
    (Outer.frRows_good (mat := P.mat) (tr := P.tr) (σ := P.scale) (kernPL_at P 0) hk).1
  obtain ⟨L, p, hq⟩ := P.regular k
  have hr := coupled_outer_register_rate (μ := γ) (E := E) (Φ := P.ketRow 0 K k)
    (R := fun n v => inputRows P k n v.1) (t := fun _ v => v.1.2)
    (r := P.order k) hm hlaw hΦ ih ht hq
  -- The projected driver supplies exactly the first k innovations of this row.
  have ket_eval (n : ℕ) (v : CoupledInput M d K n) (i : Fin n) :
      P.ketRow 0 K k (E n v i) = ketPrefix P hk v.2 i := rfl
  -- At its own stage the executed register is precisely the V-statistic of these rows.
  simpa only [Outer.reg_of_le P.order _ _ (le_refl k), inputRows, ScalarProgram.rows,
    Outer.exRows, Outer.vstat, ket_eval] using hr

private lemma traceDistance_sq_sum {n a : ℕ} (A B : Rows n a) :
    traceDistance A B ^ 2 = ∑ j, Stab.ms (fun i => A i j - B i j) :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Stab.ms_nonneg _)

/-- TP4b Lemma 4.8.2 and Proposition 4.3.14 bound the two new columns on the operator-norm event. -/
private lemma executed_trace_step_lt {n k : ℕ} (hk : k < K) (v : CoupledInput M d K n) {t : ℝ}
    (hW : Stab.OpNormLe (fun i j => blk v.1.1 (P.mat k) i j / Real.sqrt n) 8)
    (hp : traceDistance (inputRows P k n v.1) (ketPrefix P hk.le v.2) < t)
    (hs : traceDistance (shadowRows P K (k + 1) n v.1) (ketPrefix P hk v.2) < t)
    (hr : Real.sqrt (Stab.ms fun i =>
      Outer.reg P.order (P.kernel v.1.2)
        (Outer.exG P.mat P.tr P.scale P.order (P.kernel v.1.2) n k v.1.1) k i -
      Outer.vlim (P.ketRow 0 K k) (P.order k)
        (fun w => P.kernel 0 k (ketPrefix P hk.le v.2 i) w)) < t) :
    traceDistance (inputRows P (k + 1) n v.1) (ketPrefix P hk v.2) <
      Real.sqrt (4 + 512 * P.scale k ^ 2) * t := by
  classical
  let ψ := P.kernel v.1.2
  let F := Outer.frz P.mat P.tr P.scale P.order (P.kernel 0) K
  -- Both input maps take an implicit width supplied by each G-var array.
  let xe : GenX.InMap := Outer.xO P.order ψ P.scale
  let φ := Outer.phiFz P.mat P.tr P.scale P.order (P.kernel 0) K
  let xf : GenX.InMap := GenX.xM P.scale φ Outer.psi0
  let X (a : ℕ) := Outer.exG P.mat P.tr P.scale P.order ψ n a v.1.1
  let Y (a : ℕ) := Outer.frG P.mat P.tr P.scale P.order (P.kernel 0) K n a v.1.1
  let Z (i : Fin n) := Outer.zRow P.mat P.tr P.scale K K F (v.2 i)
  let pre (a : ℕ) (ha : a ≤ K) (i : Fin n) := fun j : Fin a => Z i (Fin.castLE ha j)
  let R (a : ℕ) := Outer.reg P.order ψ (X a) a
  let T (j : Fin K) (i : Fin n) := F j (pre j j.isLt.le i)
  let l : Fin K := ⟨k, hk⟩
  let g (j : Fin K) := Stab.ms fun i => X K i j - Z i j
  let r (j : Fin K) := Stab.ms (R j - T j)
  -- Every ket prefix restricts the same horizon-K Gaussian row.
  have ket {a : ℕ} (ha : a ≤ K) (i : Fin n) :
      ketPrefix P ha v.2 i = Outer.rowF F a (pre a ha i) := by
    exact congrArg (Outer.rowF F a) (funext fun j =>
      (GenX.zG_stage P.mat P.tr P.scale (Outer.phiH F) Outer.psi0 (K := K) ha (v.2 i) j).symm)
  -- Restriction identifies the old registers even though the two halves of the trace move apart.
  have energy {a : ℕ} (ha : a ≤ K) :
      traceDistance (inputRows P a n v.1) (ketPrefix P ha v.2) ^ 2 =
        (∑ j : Fin a, g (Fin.castLE ha j)) + ∑ j : Fin a, r (Fin.castLE ha j) := by
    rw [traceDistance_sq_sum, Fin.sum_univ_add]
    refine congrArg₂ (fun x y : ℝ => x + y) ?_ ?_
    · refine Finset.sum_congr rfl fun j _ => congrArg Stab.ms (funext fun i => ?_)
      simp only [inputRows, ScalarProgram.rows, Outer.exRows, Outer.row, ket, Outer.rowF, Fin.append_left]
      exact congrArg (fun x => x - Z i (Fin.castLE ha j))
        (congrFun (congrFun (Stab.gvars_restrict P.mat P.tr xe v.1.1 ha) i) j).symm
    · refine Finset.sum_congr rfl fun j _ => congrArg Stab.ms (funext fun i => ?_)
      simp only [inputRows, ScalarProgram.rows, Outer.exRows, Outer.row, ket, Outer.rowF, Fin.append_right]
      have hreg : Outer.reg P.order ψ (X a) j = R j :=
        (Outer.reg_restrict (r := P.order) (ψ := ψ) (X a) j.isLt.le j le_rfl).symm.trans
          (congrArg (fun G : Rows n j => Outer.reg P.order ψ G j)
            (Stab.gvars_restrict P.mat P.tr xe v.1.1 j.isLt.le))
      exact congrArg (fun x => x - T (Fin.castLE ha j) i) (congrFun hreg i)
  have split : traceDistance (inputRows P (k + 1) n v.1) (ketPrefix P hk v.2) ^ 2 =
      traceDistance (inputRows P k n v.1) (ketPrefix P hk.le v.2) ^ 2 + g l + r l := by
    -- In either block the final index is l and the castSucc indices give the old prefix.
    have last_term (f : Fin K → ℝ) :
        (∑ j : Fin (k + 1), f (Fin.castLE hk j)) =
          (∑ j : Fin k, f (Fin.castLE hk.le j)) + f l :=
      Fin.sum_univ_castSucc (fun j : Fin (k + 1) => f (Fin.castLE hk j))
    rw [energy hk, energy hk.le, last_term g, last_term r]
    ring
  -- The integrated target in the register hypothesis is exactly the new ket register.
  have target (i : Fin n) : T l i = Outer.vlim (P.ketRow 0 K k) (P.order k)
      (fun w => P.kernel 0 k (ketPrefix P hk.le v.2 i) w) := by
    rw [ket hk.le i]
    exact Outer.frz_eq P.order (P.kernel 0) K k (pre k hk.le i)
  have rsmall : r l < t ^ 2 := by
    have h : Real.sqrt (r l) < t := by
      change Real.sqrt (Stab.ms fun i => R k i - T l i) < t
      simpa only [target, R, X, ψ] using hr
    calc
      r l = Real.sqrt (r l) ^ 2 := (Real.sq_sqrt (Stab.ms_nonneg _)).symm
      _ < t ^ 2 := (sq_lt_sq₀ (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans h.le)).2 h
  let S (i : Fin n) := F k (Y k i)
  let y (i : Fin n) := Y (k + 1) i (Fin.last k)
  let z (i : Fin n) := Z i l
  -- Each new shadow column costs at most the full squared shadow distance.
  have shadowCol (j : Fin ((k + 1) + (k + 1))) :
      Stab.ms (fun i => shadowRows P K (k + 1) n v.1 i j - ketPrefix P hk v.2 i j) < t ^ 2 := by
    have h : traceDistance (shadowRows P K (k + 1) n v.1) (ketPrefix P hk v.2) ^ 2 < t ^ 2 :=
      (sq_lt_sq₀ (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans hs.le)).2 hs
    rw [traceDistance_sq_sum] at h
    exact lt_of_le_of_lt (Finset.single_le_sum (fun c _ => Stab.ms_nonneg
      (fun i => shadowRows P K (k + 1) n v.1 i c - ketPrefix P hk v.2 i c)) (Finset.mem_univ j)) h
  have sy : Stab.ms (y - z) < t ^ 2 := by
    have h := shadowCol (Fin.castAdd (k + 1) (Fin.last k))
    simp only [shadowRows, Outer.frRows, ket, Outer.rowF, Fin.append_left] at h
    exact h
  have restrictY (i : Fin n) : (fun j : Fin k => Y (k + 1) i (Fin.castLE (Nat.le_succ k) j)) = Y k i :=
    congrFun (Stab.gvars_restrict P.mat P.tr xf v.1.1 (Nat.le_succ k)) i
  have sr : Stab.ms (S - T l) < t ^ 2 := by
    have h := shadowCol (Fin.natAdd (k + 1) (Fin.last k))
    simp only [shadowRows, Outer.frRows, ket, Outer.rowF, Fin.append_right] at h
    change Stab.ms (fun i => F k (fun j : Fin k => Y (k + 1) i (Fin.castLE (Nat.le_succ k) j)) - T l i) < _ at h
    simp only [restrictY] at h
    exact h
  have bridge (a b c : Fin n → ℝ) :
      Stab.ms (a - c) ≤ 2 * Stab.ms (a - b) + 2 * Stab.ms (b - c) := by
    simpa only [sub_add_sub_cancel] using Stab.ms_add_le (a - b) (b - c)
  have regGap : Stab.ms (R k - S) ≤ 4 * t ^ 2 := by
    have h := bridge (R k) (T l) S
    rw [Stab.ms_sub_comm (T l) S] at h
    change Stab.ms (R k - T l) < t ^ 2 at rsmall
    linarith only [h, rsmall, sr]
  -- Both programs multiply the scaled registers by the very same oriented block.
  have frozenInput : GenX.xin xf (Y k) k = fun i => P.scale k * S i := by
    rw [ClipMom.xin_self xf (Y k)]
    funext i
    change P.scale k * (if k < K then F k (Y k i) else 0) = P.scale k * F k (Y k i)
    rw [if_pos hk]
  have act : Stab.ms ((fun i => X K i l) - y) ≤ 8 ^ 2 * (P.scale k ^ 2 * Stab.ms (R k - S)) := by
    have h := Stab.ms_op_sub_le (P.tr k) (blk v.1.1 (P.mat k))
      (GenX.xin xe (X k) k) (GenX.xin xf (Y k) k) hW
    change Stab.ms (fun i => GenX.gvarsT P.mat P.tr xe n K v.1.1 i ⟨k, hk⟩ -
      GenX.gvarsT P.mat P.tr xf n (k + 1) v.1.1 i ⟨k, Nat.lt_succ_self k⟩) ≤ _
    simp only [Stab.gvars_col P.mat P.tr xe v.1.1 hk,
      Stab.gvars_col P.mat P.tr xf v.1.1 (Nat.lt_succ_self k)]
    refine h.trans_eq (congrArg (fun u : ℝ => 8 ^ 2 * u) ?_)
    rw [ClipMom.xin_self xe (X k), frozenInput]
    exact Outer.ms_smul_sub (P.scale k) (R k) S
  have actBound : Stab.ms ((fun i => X K i l) - y) ≤ 8 ^ 2 * (P.scale k ^ 2 * (4 * t ^ 2)) :=
    act.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left regGap (sq_nonneg _)) (by norm_num))
  have gbound : g l ≤ 2 * Stab.ms ((fun i => X K i l) - y) + 2 * Stab.ms (y - z) :=
    bridge (fun i => X K i l) y z
  -- Add the prefix, register and matrix-output energies before taking the square root.
  have psmall : traceDistance (inputRows P k n v.1) (ketPrefix P hk.le v.2) ^ 2 < t ^ 2 :=
    (sq_lt_sq₀ (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans hp.le)).2 hp
  have ht : 0 ≤ t := (Real.sqrt_nonneg _).trans hp.le
  have out : traceDistance (inputRows P (k + 1) n v.1) (ketPrefix P hk v.2) ^ 2 <
      (Real.sqrt (4 + 512 * P.scale k ^ 2) * t) ^ 2 := by
    rw [split, mul_pow, Real.sq_sqrt (by positivity : 0 ≤ 4 + 512 * P.scale k ^ 2)]
    calc
      _ < t ^ 2 + (2 * Stab.ms ((fun i => X K i l) - y) + 2 * t ^ 2) + t ^ 2 := by
        linarith only [psmall, gbound, sy, rsmall]
      _ ≤ t ^ 2 + (2 * (8 ^ 2 * (P.scale k ^ 2 * (4 * t ^ 2))) + 2 * t ^ 2) + t ^ 2 := by
        gcongr <;> exact actBound
      _ = _ := by ring
  exact (sq_lt_sq₀ (Real.sqrt_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) ht)).1 out

/-- P74 §5 (10)–(13), a shared MatMul transfers the new register error in either orientation. -/
theorem executed_trace_succ (hμ : GaussianInputs μ) (hc : DriverCoupling μ γ) {k : ℕ} (hk : k < K)
    (hs : ShadowApprox P γ hk) (ih : ExecutedApprox P γ hk.le)
    (hr : RootRate γ fun n v => Real.sqrt (Stab.ms fun i =>
      Outer.reg P.order (P.kernel v.1.2)
        (Outer.exG P.mat P.tr P.scale P.order (P.kernel v.1.2) n k v.1.1) k i -
      Outer.vlim (P.ketRow 0 K k) (P.order k)
        (fun w => P.kernel 0 k (ketPrefix P hk.le v.2 i) w))) :
    ExecutedApprox P γ hk := by
  classical
  let bad (n : ℕ) : Set (Idx M n → ℝ) :=
    {W | ¬ Stab.OpNormLe (fun i j => blk W (P.mat k) i j / Real.sqrt n) 8}
  let exc (n : ℕ) : Set (CoupledInput M d K n) := {v | v.1.1 ∈ bad n}
  -- Pull the Gaussian matrix tail back through the two first marginals.
  have hbad : Rate.SummableRate (fun n => γ n (exc n)) := by
    refine Rate.rateIdeal_summableRate.mono (fun n => ?_)
      (Rate.opNorm_I Rate.rateIdeal_summableRate (P.mat k))
    have law : (γ n).map (fun v => v.1.1) = matsLaw M n := by
      calc
        _ = ((γ n).map Prod.fst).map Prod.fst := (Measure.map_map measurable_fst measurable_fst).symm
        _ = matsLaw M n := by rw [hc.input n, hμ n]
    change γ n (exc n) ≤ matsLaw M n (bad n)
    rw [← law]
    exact Measure.le_map_apply (measurable_fst.comp measurable_fst).aemeasurable (bad n)
  have hbadPos : Rate.SummableRate (fun m => γ (m + 1) (exc (m + 1))) :=
    ne_top_of_le_ne_top hbad (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
      (fun n => γ n (exc n)))
  let prev (n : ℕ) (v : CoupledInput M d K n) :=
    traceDistance (inputRows P k n v.1) (ketPrefix P hk.le v.2)
  let shadow (n : ℕ) (v : CoupledInput M d K n) :=
    traceDistance (shadowRows P K (k + 1) n v.1) (ketPrefix P hk v.2)
  let reg (n : ℕ) (v : CoupledInput M d K n) := Real.sqrt (Stab.ms fun i =>
    Outer.reg P.order (P.kernel v.1.2)
      (Outer.exG P.mat P.tr P.scale P.order (P.kernel v.1.2) n k v.1.1) k i -
    Outer.vlim (P.ketRow 0 K k) (P.order k) (fun w => P.kernel 0 k (ketPrefix P hk.le v.2 i) w))
  intro ε hε δ hδ
  let C := Real.sqrt (4 + 512 * P.scale k ^ 2)
  have hC : 0 < C := Real.sqrt_pos.2 (by positivity)
  let cutoff (n : ℕ) := δ / C * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)
  let tail (f : ∀ n, CoupledInput M d K n → ℝ) (n : ℕ) := {v | cutoff n ≤ |f n v|}
  have summableTail (f : ∀ n, CoupledInput M d K n → ℝ) (hf : RootRate γ f) :
      Rate.SummableRate (fun m => γ (m + 1) (tail f (m + 1))) :=
    hf ε hε (δ / C) (div_pos hδ hC)
  -- A successor deviation requires the matrix event or one of the three smaller deviations.
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.add (Rate.rateIdeal_summableRate.add hbadPos (summableTail prev ih))
      (Rate.rateIdeal_summableRate.add (summableTail shadow hs) (summableTail reg hr)))
  let n := m + 1
  calc
    _ ≤ γ n ((exc n ∪ tail prev n) ∪ (tail shadow n ∪ tail reg n)) := by
      apply measure_mono
      intro v hv
      by_contra outside
      simp only [Set.mem_union, not_or] at outside
      have hw : Stab.OpNormLe (fun i j => blk v.1.1 (P.mat k) i j / Real.sqrt n) 8 :=
        not_not.mp outside.1.1
      -- Outside a tail the absolute error, and hence the signed error, is below the cutoff.
      have small {f : ∀ a, CoupledInput M d K a → ℝ} (h : v ∉ tail f n) : f n v < cutoff n := by
        change ¬ cutoff n ≤ |f n v| at h
        exact (le_abs_self _).trans_lt (lt_of_not_ge h)
      have h := executed_trace_step_lt P hk v hw
        (small (f := prev) outside.1.2) (small (f := shadow) outside.2.1) (small (f := reg) outside.2.2)
      change _ < C * cutoff n at h
      have scale : C * cutoff n = δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
        calc
          _ = (δ / C * C) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
            dsimp only [cutoff]
            ring
          _ = _ := by rw [div_mul_cancel₀ _ hC.ne']
      rw [scale] at h
      change δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤
        |traceDistance (inputRows P (k + 1) n v.1) (ketPrefix P hk v.2)| at hv
      exact h.not_ge (hv.trans_eq (abs_of_nonneg (Real.sqrt_nonneg _)))
    _ ≤ _ := (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) (measure_union_le _ _))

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
        traceDistance (k := 0) (inputRows P 0 n ω.1) (ketPrefix P hk ω.2))
      simpa only [empty_dist] using (rootRate_zero γ)
    | succ k ih =>
      intro hk
      have h := ih (Nat.le_of_succ_le hk)
      exact executed_trace_succ P hμ hc hk (shadow_prefix_rate P hc hmatch hk) h
        (executed_register_rate P hc (Nat.le_of_succ_le hk) hi h)
  exact ⟨γ, hc, step K le_rfl⟩

end TensorEngine.Programs.OuterRate
