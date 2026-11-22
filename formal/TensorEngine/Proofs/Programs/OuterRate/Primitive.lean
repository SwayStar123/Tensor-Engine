import TensorEngine.Proofs.Programs.OuterRate.Projection

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

open OuterAS

variable {M V d : ℕ} (P : PrimitiveProgram M V d)

section WidthLaws

variable {μ : ∀ n, Measure (VectorInput M V d n)}
    (hμ : ∀ n, (μ n).map Prod.fst = primitiveLaw M V n)
    (hi : RootRate μ fun _ x => ‖x.2‖)

include hμ hi

private lemma complete_lift :
    ∃ ν : ∀ n, Measure (Input ((M + 1) + V) d n), GaussianInputs ν ∧
      (∀ n, IsProbabilityMeasure (ν n)) ∧ (∀ n, (ν n).map decodeVectorInput = μ n) ∧
      RootRate ν (fun _ x => ‖x.2‖) := by
  choose ν hW hD using fun n => nexort_gaussian_vector_projection (μ n) (hμ n)
  refine ⟨ν, hW, fun n => ?_, hD, ?_⟩
  · apply (Measure.isProbabilityMeasure_map_iff (μ := ν n) measurable_fst.aemeasurable).1
    rw [hW n]
    infer_instance
  · exact (rootRate_map_iff (fun _ => decodeVectorInput) (fun _ => measurable_decodeVectorInput) hD
      (X := fun _ x => ‖x.2‖) (fun _ => measurable_snd.norm)).1 hi

/-- P74 (S) in Setup 2.6.3's zero-limit coordinates: replace θ by θ−c₀ and each scalar read g(t) by g(c₀+t). -/
theorem nexort_scalar_rate (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    RootRate μ fun n x => P.avg (fun u => f (x.2, u)) x.2 x.1 - P.encoded.ketAvg (fun u => f (0, u)) 0 := by
  obtain ⟨ν, hW, hprob, hD, ht⟩ := complete_lift hμ hi
  letI := hprob
  let e (n : ℕ) (x : VectorInput M V d n) :=
    P.avg (fun u => f (x.2, u)) x.2 x.1 - P.encoded.ketAvg (fun u => f (0, u)) 0
  have hm (n : ℕ) : Measurable (e n) := by
    have hrow (i : Fin n) := hf.continuous.measurable.comp
      (measurable_snd.prodMk ((measurable_pi_apply i).comp (measurable_primitive_rows P K n)))
    exact ((Finset.measurable_fun_sum Finset.univ fun i _ => hrow i).div_const (n : ℝ)).sub_const _
  apply (rootRate_map_iff (fun _ => decodeVectorInput) (fun _ => measurable_decodeVectorInput) hD hm).2
  have he (n : ℕ) (x : Input ((M + 1) + V) d n) :
      P.encoded.avg (fun u => f (x.2, u)) x.2 n x.1 - P.encoded.ketAvg (fun u => f (0, u)) 0 =
        e n (decodeVectorInput x) :=
    congrArg (fun a => a - _) (avg_of_completion P (x := (decodeVectorInput x).1)
      ⟨fun _ => rfl, rfl⟩ (fun u => f (x.2, u)) x.2)
  simpa only [he] using encoded_scalar_rate P.encoded hW ht K hf

/-- P74 (V) compares the primitive execution with iid joint ket rows at each width. -/
theorem nexort_vector_rate (K : ℕ) :
    ∃ π : ∀ n, Measure (Rows n (K + K) × Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (fun x => P.rows K x.2 x.1)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => ketLaw P.encoded K) ∧
      RootRate π (fun _ v => traceDistance v.1 v.2) := by
  obtain ⟨ν, hW, hprob, hD, ht⟩ := complete_lift hμ hi
  letI := hprob
  obtain ⟨π, hfst, hsnd, hd⟩ := encoded_vector_rate P.encoded hW ht K
  refine ⟨π, fun n => ?_, hsnd, hd⟩
  rw [hfst n, ← hD n, Measure.map_map (measurable_primitive_rows P K n) measurable_decodeVectorInput]
  exact congrArg (fun F => (ν n).map F) (funext (rows_decode P K))

end WidthLaws

section GivenSpace

variable {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → VectorInput M V d n) (hm : ∀ n, Measurable (X n))
    (hμ : ∀ n, (ρ.map (X n)).map Prod.fst = primitiveLaw M V n)
    (hi : ASRootRate ρ fun n ω => ‖(X n ω).2‖)

include hm hμ hi

private lemma process_lift :
    let extensionLaw := ρ.prod (Measure.infinitePi fun m => matsLaw (V + 1) m)
    ∃ Y : ∀ n, Ω × (∀ m, Residual V m) → Input ((M + 1) + V) d n,
      (∀ n, Measurable (Y n)) ∧ GaussianInputs (fun n => extensionLaw.map (Y n)) ∧
      ASRootRate extensionLaw (fun n z => ‖(Y n z).2‖) ∧
      ∀ n z, Completes (Y n z).1 (X n z.1).1 ∧ (Y n z).2 = (X n z.1).2 := by
  -- The first coordinate of the input has the primitive Gaussian law at each width.
  have hg (n : ℕ) : MeasurePreserving (fun ω => (X n ω).1) ρ (primitiveLaw M V n) :=
    ⟨(hm n).fst, (Measure.map_map measurable_fst (hm n)).symm.trans (hμ n)⟩
  obtain ⟨W, hW, hmatch⟩ := lift_gaussian_vector_process hg
  -- Pair each completed matrix draw with the scalars from the same original sample.
  let Y (n : ℕ) (z : Ω × (∀ m, Residual V m)) : Input ((M + 1) + V) d n := (W n z, (X n z.1).2)
  have hY (n : ℕ) : Measurable (Y n) := (hW n).measurable.prodMk ((hm n).snd.comp measurable_fst)
  -- Pull the scalar rate event back along the first projection of the product law.
  have hfst : MeasurePreserving (Prod.fst : Ω × (∀ m, Residual V m) → Ω)
      (ρ.prod (Measure.infinitePi fun m => matsLaw (V + 1) m)) ρ := measurePreserving_fst
  exact ⟨Y, hY, fun n => (Measure.map_map measurable_fst (hY n)).trans (hW n).map_eq,
    hfst.quasiMeasurePreserving.ae hi, fun n z => ⟨hmatch n z, rfl⟩⟩

/-- TP4b Thm 2.6.10 [TP4b:1219-1239] for the actual readout on the specified space. -/
theorem nexort_scalar_rate_as (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) :
    ASRootRate ρ fun n ω => P.avg (fun u => f ((X n ω).2, u)) (X n ω).2 (X n ω).1 -
      P.encoded.ketAvg (fun u => f (0, u)) 0 := by
  obtain ⟨Y, hY, hG, ht, he⟩ := process_lift ρ X hm hμ hi
  have h := encoded_scalar_rate_as P.encoded _ Y hY hG ht K hf
  -- For almost every original sample, one residual realizes convergence for every allowance.
  filter_upwards [Measure.ae_ae_of_ae_prod h] with ω hω
  obtain ⟨z, hz⟩ := hω.exists
  intro ε hε
  apply (hz ε hε).congr
  intro n
  rw [avg_of_completion P (he n (ω, z)).1, (he n (ω, z)).2]

omit hm hμ hi in
/-- Project the rate event through a measurable map using a countable cofinal family of positive allowances. -/
private lemma asRootRate_map {S T : Type*} [MeasurableSpace S] [MeasurableSpace T]
    {ν : Measure S} (g : S → T) (hg : Measurable g) (e : ℕ → T → ℝ) (he : ∀ n, Measurable (e n))
    (h : ASRootRate ν fun n z => e n (g z)) : ASRootRate (ν.map g) e := by
  let q (j : ℕ) : ℝ := 1 / ((j : ℝ) + 1)
  let scale (ε : ℝ) (n : ℕ) : ℝ := (n : ℝ) ^ ((1 / 2 : ℝ) - ε)
  -- At each reciprocal allowance, convergence is a measurable event on the target.
  have hgood (j : ℕ) : ∀ᵐ y ∂ν.map g,
      Tendsto (fun n => scale (q j) n * e n y) atTop (𝓝 0) := by
    apply (ae_map_iff hg.aemeasurable (measurableSet_tendsto (l := atTop) (𝓝 (0 : ℝ))
      (fun n => (he n).const_mul (scale (q j) n)))).2
    filter_upwards [h] with z hz
    apply hz (q j)
    dsimp only [q]
    positivity
  -- Intersect the countably many events before choosing an arbitrary allowance.
  filter_upwards [ae_all_iff.2 hgood] with y hy
  intro ε hε
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt hε
  -- For positive widths the smaller allowance bounds the absolute scaled error.
  refine squeeze_zero_norm' ?_ ((tendsto_zero_iff_abs_tendsto_zero _).1 (hy j))
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
  change ‖scale ε n * e n y‖ ≤ |scale (q j) n * e n y|
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hscale : scale ε n ≤ scale (q j) n :=
    Real.rpow_le_rpow_of_exponent_le hn' (sub_le_sub_left hj.le _)
  have hs (a : ℝ) : 0 ≤ scale a n := Real.rpow_nonneg (Nat.cast_nonneg n) _
  simp only [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hs ε), abs_of_nonneg (hs (q j))]
  exact mul_le_mul_of_nonneg_right hscale (abs_nonneg _)

/-- TP4b Lemma 4.8.2 on an extension whose first coordinate is the entire original sample. -/
theorem nexort_vector_rate_as (K : ℕ) :
    ∃ Q : Measure (Ω × (∀ n, Rows n (K + K))), Q.map Prod.fst = ρ ∧
      (∀ n, Q.map (fun z => z.2 n) = Measure.pi fun _ : Fin n => ketLaw P.encoded K) ∧
      ASRootRate Q (fun n z => traceDistance (P.rows K (X n z.1).2 (X n z.1).1) (z.2 n)) := by
  let extensionLaw := ρ.prod (Measure.infinitePi fun m => matsLaw (V + 1) m)
  obtain ⟨Y, hY, hG, ht, he⟩ := process_lift ρ X hm hμ hi
  obtain ⟨Q, hQ, hk, hd⟩ := encoded_vector_rate_as P.encoded extensionLaw Y hY hG ht K
  -- Forget the completion noise while retaining the original sample and all comparison rows.
  let drop (z : (Ω × (∀ m, Residual V m)) × (∀ n, Rows n (K + K))) := (z.1.1, z.2)
  have hdrop : Measurable drop := (measurable_fst.comp measurable_fst).prodMk measurable_snd
  refine ⟨Q.map drop, ?_, fun n => ?_, ?_⟩
  · calc
      _ = (Q.map Prod.fst).map Prod.fst := (Measure.map_map measurable_fst hdrop).trans
        (Measure.map_map (μ := Q) measurable_fst measurable_fst).symm
      _ = ρ := by
        rw [hQ]
        exact measurePreserving_fst.map_eq
  · exact (Measure.map_map ((measurable_pi_apply n).comp measurable_snd) hdrop).trans (hk n)
  · let e (n : ℕ) (z : Ω × (∀ m, Rows m (K + K))) :=
      traceDistance (P.rows K (X n z.1).2 (X n z.1).1) (z.2 n)
    have hme (n : ℕ) : Measurable (e n) := by
      -- The executed rows on the extension depend only on its original sample.
      have hR : Measurable (fun z : Ω × (∀ m, Rows m (K + K)) =>
          P.rows K (X n z.1).2 (X n z.1).1) :=
        (measurable_primitive_rows P K n).comp ((hm n).comp measurable_fst)
      have hD : Measurable (fun v : Rows n (K + K) × Rows n (K + K) => traceDistance v.1 v.2) := by
        unfold traceDistance Stab.ms
        fun_prop
      exact hD.comp (hR.prodMk ((measurable_pi_apply n).comp measurable_snd))
    apply asRootRate_map drop hdrop e hme
    -- Completion gives pointwise equality of the encoded and primitive trace errors.
    apply hd.congr_eventually
    exact Filter.Eventually.of_forall fun z => Filter.Eventually.of_forall fun n => by
      change traceDistance (P.encoded.rows K (Y n z.1).2 n (Y n z.1).1) (z.2 n) = _
      rw [rows_of_completion P (he n z.1).1, (he n z.1).2]

end GivenSpace

end TensorEngine.Programs.OuterRate
