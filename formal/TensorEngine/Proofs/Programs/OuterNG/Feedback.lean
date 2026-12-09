import TensorEngine.Proofs.Programs.OuterNG.Empirical
import TensorEngine.Proofs.Programs.OuterNG.ScalarHistory
import TensorEngine.Proofs.Programs.OuterRate.Primitive

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d r K : ℕ}
variable {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}

private lemma norm_cons_le (y : ℝ) (v : Fin r → ℝ) :
    ‖Fin.cons (α := fun _ => ℝ) y v‖ ≤ max |y| ‖v‖ := by
  apply (pi_norm_le_iff_of_nonneg ((abs_nonneg y).trans (le_max_left _ _))).2
  intro i
  refine Fin.cases ?_ (fun j => ?_) i
  · simpa only [Fin.cons_zero, Real.norm_eq_abs] using le_max_left |y| ‖v‖
  · simpa only [Fin.cons_succ] using (norm_le_pi_norm v j).trans (le_max_right |y| ‖v‖)

private lemma scalarMoments_cons {v : ℕ → S → Fin r → ℝ} {y : ℕ → S → ℝ}
    (hm : ∀ n, AEMeasurable (fun ω => Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω)) μ)
    (hv : ScalarMoments (fun _ => μ) v)
    (hy : ∀ k : ℕ, ∃ B : ℝ, ∀ n, Integrable (fun ω => |y n ω| ^ k) μ ∧
      ∫ ω, |y n ω| ^ k ∂μ ≤ B) :
    ScalarMoments (fun _ => μ) (fun n ω => Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω)) := by
  intro k
  obtain ⟨A, hA⟩ := hy k
  obtain ⟨B, hB⟩ := hv k
  refine ⟨A + B, fun n hn => ?_⟩
  obtain ⟨hi, ha⟩ := hA n
  obtain ⟨hj, hb⟩ := hB n hn
  have hle (ω : S) : ‖Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω)‖ ^ k ≤
      |y n ω| ^ k + ‖v n ω‖ ^ k := by
    refine (pow_le_pow_left₀ (norm_nonneg _) (norm_cons_le _ _) k).trans ?_
    rcases le_total |y n ω| ‖v n ω‖ with h | h
    · rw [max_eq_right h]
      exact le_add_of_nonneg_left (pow_nonneg (abs_nonneg _) _)
    · rw [max_eq_left h]
      exact le_add_of_nonneg_right (pow_nonneg (norm_nonneg _) _)
  refine ⟨(hi.add hj).mono' (((hm n).norm.pow_const k).aestronglyMeasurable)
    (ae_of_all _ fun ω => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (norm_nonneg _) _)]
    exact hle ω
  calc
    _ ≤ ∫ ω, |y n ω| ^ k + ‖v n ω‖ ^ k ∂μ :=
      integral_mono_of_nonneg (ae_of_all _ fun _ => pow_nonneg (norm_nonneg _) _)
        (hi.add hj) (ae_of_all _ hle)
    _ ≤ A + B := by
      rw [integral_add hi hj]
      exact add_le_add ha hb

/-- A prepended coordinate adds at most its own error to the sup-norm error. -/
theorem norm_cons_sub_le (y a : ℝ) (v b : Fin r → ℝ) :
    ‖Fin.cons (α := fun _ => ℝ) y v - Fin.cons a b‖ ≤ |y - a| + ‖v - b‖ := by
  have heq : Fin.cons (α := fun _ => ℝ) y v - Fin.cons a b = Fin.cons (y - a) (v - b) := by
    funext i
    exact Fin.cases rfl (fun _ => rfl) i
  rw [heq]
  exact (norm_cons_le _ _).trans (max_le
    (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (abs_nonneg _)))

private lemma asRootRate_cons {v : ℕ → S → Fin r → ℝ} {b : Fin r → ℝ} {y : ℕ → S → ℝ} {a : ℝ}
    (hv : ASRootRate μ (fun n ω => ‖v n ω - b‖)) (hy : ASRootRate μ (fun n ω => y n ω - a)) :
    ASRootRate μ (fun n ω => ‖Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω) - Fin.cons a b‖) := by
  filter_upwards [hv, hy] with ω hvω hyω
  intro ε hε
  let w (n : ℕ) := (n : ℝ) ^ ((1 / 2 : ℝ) - ε)
  have hw (n : ℕ) : 0 ≤ w n := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have hsum : Tendsto (fun n => |w n * (y n ω - a)| + w n * ‖v n ω - b‖) atTop (𝓝 0) := by
    simpa only [abs_zero, zero_add] using ((hyω ε hε).abs.add (hvω ε hε))
  refine squeeze_zero (fun n => mul_nonneg (hw n) (norm_nonneg _)) ?_ hsum
  intro n
  rw [abs_mul, abs_of_nonneg (hw n), ← mul_add]
  exact mul_le_mul_of_nonneg_left (norm_cons_sub_le _ _ _ _) (hw n)

/-- A space carried onto a probability law by a measure-preserving draw is a probability space. -/
theorem isProbabilityMeasure_of_preserving {T : Type*} [MeasurableSpace T] {ν : Measure T}
    [IsProbabilityMeasure ν] {g : S → T} (hg : MeasurePreserving g μ ν) : IsProbabilityMeasure μ :=
  (Measure.isProbabilityMeasure_map_iff hg.measurable.aemeasurable).1 (hg.map_eq ▸ inferInstance)

/-- Each Avg is a measurable readout of the draw and the earlier scalars. -/
theorem aemeasurable_history (H : ScalarHistory M V d r) (hX : ∀ n, Measurable (X n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (n : ℕ) : AEMeasurable (fun ω => H.eval (X n ω) (θ n ω)) μ := by
  induction H with
  | inputs => exact hm n
  | @avg r k H P i ih =>
    have hc : Continuous (fun z : ℝ × (Fin r → ℝ) => Fin.cons (α := fun _ => ℝ) z.1 z.2) :=
      Continuous.finCons (A := fun _ => ℝ) continuous_fst continuous_snd
    have hy : AEMeasurable (fun ω => P.avg (fun u => u i) (H.eval (X n ω) (θ n ω)) (X n ω)) μ :=
      (measurable_readout (K := k) P (continuous_apply i) n).comp_aemeasurable
        (f := fun ω => ((X n ω, H.eval (X n ω) (θ n ω)) : VectorInput M V r n)) ((hX n).aemeasurable.prodMk ih)
    exact hc.measurable.comp_aemeasurable (hy.prodMk ih)

/-- On the supplied Gaussian space every Avg of the history converges a.s. to its ket value. -/
theorem gaussian_history_ae (H : ScalarHistory M V d r)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => H.eval (X n ω) (θ n ω)) atTop (𝓝 (H.limit c₀)) := by
  induction H with
  | inputs => exact hθ
  | @avg r k H P i ih =>
    filter_upwards [ih, nexort_ae_readout P k hX ih] with ω hold hread
    exact (hread (fun u => u i) 1 0 (pseudoLipschitz_coord i)).finCons hold

/-- On the supplied Gaussian space the feedback prefix admits every PL test on one event. -/
theorem nexort_ae (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r) (K : ℕ)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω)) atTop
        (𝓝 (P.encoded.ketAvg f (H.limit c₀))) :=
  nexort_ae_readout P K hX (gaussian_history_ae H hX hθ)

/-- Gaussian empirical row laws of a feedback prefix converge a.s. on the supplied space. -/
theorem gaussian_empirical_ae (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r) (K : ℕ)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q → Tendsto (fun n =>
      empiricalKetDistance P K q (H.limit c₀) (H.eval (X n ω) (θ n ω)) (X n ω)) atTop (𝓝 0) :=
  gaussian_empirical_ae_readout P K hX (gaussian_history_ae H hX hθ)

private lemma pln_translate {E : Type*} [SeminormedAddCommGroup E] {g : E → ℝ} {L : ℝ} {p : ℕ}
    (hg : Limits.PLn g L p) (a : E) : Limits.PLn (fun x => g (x + a)) (|L| * (1 + 2 * ‖a‖) ^ p) p := by
  intro x y
  have hb : 1 + ‖x + a‖ + ‖y + a‖ ≤ (1 + 2 * ‖a‖) * (1 + ‖x‖ + ‖y‖) := by
    nlinarith [norm_add_le x a, norm_add_le y a, norm_nonneg x, norm_nonneg y, norm_nonneg a]
  calc
    |g (x + a) - g (y + a)| ≤ |L| * (1 + ‖x + a‖ + ‖y + a‖) ^ p * ‖x + a - (y + a)‖ := hg.abs _ _
    _ ≤ |L| * ((1 + 2 * ‖a‖) * (1 + ‖x‖ + ‖y‖)) ^ p * ‖x - y‖ := by
      rw [add_sub_add_right_eq_sub]
      gcongr
    _ = _ := by
      rw [mul_pow]
      ring

/-- Every kernel reads its scalars at c + c₀, so the scalar limit c₀ moves to the origin. -/
def shiftPrefix (P : PrimitiveProgram M V r) (c₀ : Fin r → ℝ) : PrimitiveProgram M V r where
  step := P.step
  order := P.order
  kernel := fun c => P.kernel (c + c₀)
  regular k := by
    obtain ⟨L, p, hp⟩ := P.regular k
    let a : (Fin r → ℝ) × Slots k (P.order k) := (c₀, 0)
    refine ⟨|L| * (1 + 2 * ‖a‖) ^ p, p, ?_⟩
    convert pln_translate hp a using 2 with x
    simp only [a, Prod.fst_add, Prod.snd_add, add_zero]

private lemma shiftPrefix_lineKernel (P : PrimitiveProgram M V r) (c₀ c : Fin r → ℝ) :
    (shiftPrefix P c₀).lineKernel c = P.lineKernel (c + c₀) := by
  funext k
  cases h : P.step k <;> simp [PrimitiveProgram.lineKernel, shiftPrefix, h]

/-- The shifted prefix executes at c the rows of the original at c + c₀. -/
theorem shiftPrefix_rows (P : PrimitiveProgram M V r) (c₀ c : Fin r → ℝ) (K : ℕ) {n : ℕ}
    (x : PrimitiveDraw M V n) : (shiftPrefix P c₀).rows K c x = P.rows K (c + c₀) x := by
  obtain ⟨lift, _, hc⟩ := gaussian_completion M V n
  calc
    _ = (shiftPrefix P c₀).encoded.rows K c n (lift (x, 0)) :=
      (rows_of_completion (shiftPrefix P c₀) (hc x 0) K c).symm
    _ = P.encoded.rows K (c + c₀) n (lift (x, 0)) :=
      congrArg (fun ψ => Outer.exRows P.encoded.mat P.encoded.tr P.encoded.scale P.order ψ K n
        (lift (x, 0))) (shiftPrefix_lineKernel P c₀ c)
    _ = _ := rows_of_completion P (hc x 0) K (c + c₀)

/-- The shifted prefix's kets at c are the original's at c + c₀. -/
theorem shiftPrefix_ketRow (P : PrimitiveProgram M V r) (c₀ c : Fin r → ℝ) (K : ℕ) :
    (shiftPrefix P c₀).encoded.ketRow c K K = P.encoded.ketRow (c + c₀) K K :=
  congrArg (fun ψ => Outer.ket P.encoded.mat P.encoded.tr P.encoded.scale P.order ψ K K)
    (shiftPrefix_lineKernel P c₀ c)

/-- Recentre `nexort_scalar_rate_as` at the scalar limit c₀ by shifting every kernel's scalar slots. -/
private theorem nexort_scalar_rate_at [IsProbabilityMeasure μ] (P : PrimitiveProgram M V r)
    {c₀ : Fin r → ℝ} {θ : ℕ → S → Fin r → ℝ} {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hθ : ASRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  -- Replace θ by a measurable version; countably many widths agree off one null set.
  let θ' (n : ℕ) := (hm n).mk
  have hsame : ∀ᵐ ω ∂μ, ∀ n, θ n ω = θ' n ω := ae_all_iff.2 fun n => (hm n).ae_eq_mk
  have hθ' : ASRootRate μ (fun n ω => ‖θ' n ω - c₀‖) := by
    filter_upwards [hθ, hsame] with ω h hs
    simpa only [hs] using h
  let Y (n : ℕ) (ω : S) : VectorInput M V r n := (X n ω, θ' n ω - c₀)
  have hY (n : ℕ) : Measurable (Y n) := (hX n).measurable.prodMk ((hm n).measurable_mk.sub_const c₀)
  have hlaw (n : ℕ) : (μ.map (Y n)).map Prod.fst = primitiveLaw M V n := by
    rw [Measure.map_map measurable_fst (hY n)]
    exact (hX n).map_eq
  have hg : Limits.PLn (fun q : (Fin r → ℝ) × (Fin (K + K) → ℝ) => f q.2) |L| p :=
    Limits.PLn.comp_hom (E := Fin (K + K) → ℝ) hf (AddMonoidHom.snd (Fin r → ℝ) (Fin (K + K) → ℝ))
      (fun q => norm_snd_le q)
  have h := nexort_scalar_rate_as (shiftPrefix P c₀) μ Y hY hlaw hθ' K hg
  filter_upwards [h, hsame] with ω hω hs ε hε
  refine (hω ε hε).congr fun n => ?_
  change _ * ((shiftPrefix P c₀).avg f (θ' n ω - c₀) (X n ω) - (shiftPrefix P c₀).encoded.ketAvg f 0) = _
  simp only [PrimitiveProgram.avg, ScalarProgram.ketAvg, shiftPrefix_rows, shiftPrefix_ketRow, sub_add_cancel,
    zero_add, hs n]

/-- The Gaussian a.s. Õ(n^-1/2) rate of the whole scalar history [TP4b:1219-1239]. -/
theorem gaussian_history_rate [IsProbabilityMeasure μ] (H : ScalarHistory M V d r)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : ASRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    ASRootRate μ (fun n ω => ‖H.eval (X n ω) (θ n ω) - H.limit c₀‖) := by
  induction H with
  | inputs => exact hθ
  | @avg r k H P i ih =>
    exact asRootRate_cons ih (nexort_scalar_rate_at P (pseudoLipschitz_coord i) hX
      (aemeasurable_history H (fun n => (hX n).measurable) hm) ih)

/-- The Gaussian a.s. Õ(n^-1/2) clause of Thm 2.6.10 with all earlier averages available [TP4b:1219-1239]. -/
theorem nexort_feedback_rate_as (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r) (K : ℕ)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : ASRootRate μ (fun n ω => ‖θ n ω - c₀‖))
    {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    ASRootRate μ (fun n ω => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω) -
      P.encoded.ketAvg f (H.limit c₀)) := by
  have := isProbabilityMeasure_of_preserving (hX 0)
  exact nexort_scalar_rate_at P hf hX (aemeasurable_history H (fun n => (hX n).measurable) hm)
    (gaussian_history_rate H hX hm hθ)

variable [IsProbabilityMeasure μ]

/-- Setup 2.6.4 history: every Avg keeps a.s. convergence and the a.s. root rate, without moments. -/
theorem nongaussian_history_ae (H : ScalarHistory M V d r) (E : EntryLaws M)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) (hs : H.Smooth) :
    (∀ᵐ ω ∂μ, Tendsto (fun n => H.eval (X n ω) (θ n ω)) atTop (𝓝 (H.limit c₀))) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => ‖H.eval (X n ω) (θ n ω) - H.limit c₀‖)) := by
  induction H with
  | inputs => exact ⟨hθ, id⟩
  | @avg r k H P i ih =>
    obtain ⟨hav, hrv⟩ := ih hs.1
    have hf : Univ.PolySmooth (fun u : Fin (k + k) → ℝ => u i) := Univ.polySmooth_coord i
    refine ⟨?_, fun hr => asRootRate_cons (hrv hr) (nongaussian_scalar_rate_as P E hs.2 hf hX (hrv hr))⟩
    filter_upwards [hav, nongaussian_scalar_ae P E hs.2 hf hX hav] with ω hprev hnew
    exact hnew.finCons hprev

/-- Uniform moments propagate through every Avg of a Setup 2.6.4 history. -/
theorem nongaussian_history_moments (H : ScalarHistory M V d r) (E : EntryLaws M)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hM : ScalarMoments (fun _ => μ) θ) (hs : H.Smooth) :
    ScalarMoments (fun _ => μ) (fun n ω => H.eval (X n ω) (θ n ω)) := by
  induction H with
  | inputs => exact hM
  | @avg r k H P i ih =>
    have hMv := ih hs.1
    exact scalarMoments_cons (aemeasurable_history (.avg H P i) (fun n => (hX n).measurable) hm) hMv
      (readout_moment_bound P E hs.2 (Univ.polySmooth_coord i) hX
        (aemeasurable_history H (fun n => (hX n).measurable) hm) hMv)

/-- The scalar conclusions of Thm 2.6.10 with all earlier averages available [TP4b:1219-1239];
    only the L^p clause reads the scalar moments. -/
theorem nongaussian_master (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r)
    (E : EntryLaws M) {f : (Fin (K + K) → ℝ) → ℝ}
    (hs : H.Smooth) (hP : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    let y := fun n ω => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω)
    let a := P.encoded.ketAvg f (H.limit c₀)
    (∀ᵐ ω ∂μ, Tendsto (fun n => y n ω) atTop (𝓝 a)) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) → ASRootRate μ (fun n ω => y n ω - a)) ∧
      ((∀ n, AEMeasurable (θ n) μ) → ScalarMoments (fun _ => μ) θ → ∀ p : ℝ, 1 ≤ p →
        (∀ n, MemLp (y n) (ENNReal.ofReal p) μ) ∧
          Tendsto (fun n => eLpNorm (fun ω => y n ω - a) (ENNReal.ofReal p) μ) atTop (𝓝 0)) := by
  obtain ⟨hav, hrv⟩ := nongaussian_history_ae H E hX hθ hs
  refine ⟨nongaussian_scalar_ae P E hP hf hX hav,
    fun h => nongaussian_scalar_rate_as P E hP hf hX (hrv h), fun hm hM p hp => ?_⟩
  have hmv := aemeasurable_history H (fun n => (hX n).measurable) hm
  refine nongaussian_scalar_lp P E hP hf hX hmv (nongaussian_history_moments H E hX hm hM hs)
    (fun a => ?_) hp
  have ht : TendstoInMeasure μ (fun n ω => H.eval (X n ω) (θ n ω) a) atTop
      (fun _ => H.limit c₀ a) :=
    tendstoInMeasure_of_tendsto_ae
      (fun n => ((measurable_pi_apply a).comp_aemeasurable (hmv n)).aestronglyMeasurable)
      (hav.mono fun _ h => tendsto_pi_nhds.1 h a)
  simpa only [CvP, Real.dist_eq] using tendstoInMeasure_iff_dist.1 ht

/-- Setup 2.6.4 empirical row laws of a feedback prefix converge a.s. on the supplied space. -/
theorem nongaussian_empirical_ae (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r)
    (E : EntryLaws M) (K : ℕ) (hs : H.Smooth) (hP : SmoothPrefix P.encoded K)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q → Tendsto (fun n =>
      empiricalKetDistance P K q (H.limit c₀) (H.eval (X n ω) (θ n ω)) (X n ω)) atTop (𝓝 0) :=
  nongaussian_empirical_ae_readout P E K hP hX (nongaussian_history_ae H E hX hθ hs).1

end TensorEngine.Programs.OuterNG
