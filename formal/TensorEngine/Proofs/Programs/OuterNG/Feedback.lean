import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.OuterNG.Master
import TensorEngine.Proofs.Programs.OuterNG.ScalarHistory

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d r K : ℕ}
variable {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}

private theorem gaussian_history_ae (H : ScalarHistory M V d r)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => H.eval (X n ω) (θ n ω)) atTop (𝓝 (H.limit c₀)) := by
  induction H with
  | inputs => exact hθ
  | @avg r k H P i ih =>
    filter_upwards [ih, nexort_ae P k hX ih] with ω hold hread
    exact (hread (fun u => u i) 1 0 (pseudoLipschitz_coord i)).finCons hold

/-- On the supplied Gaussian space the feedback prefix admits every PL test on one event. -/
theorem nexort_feedback_ae (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r) (K : ℕ)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω)) atTop
        (𝓝 (P.encoded.ketAvg f (H.limit c₀))) :=
  nexort_ae P K hX (gaussian_history_ae H hX hθ)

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
  have heq : Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω) - Fin.cons a b =
      Fin.cons (y n ω - a) (v n ω - b) := by
    funext i
    exact Fin.cases rfl (fun _ => rfl) i
  rw [heq, abs_mul, abs_of_nonneg (hw n), ← mul_add]
  exact mul_le_mul_of_nonneg_left ((norm_cons_le _ _).trans (max_le
    (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (abs_nonneg _)))) (hw n)

variable [IsProbabilityMeasure μ]

/-- The induction invariant re-establishes uniform moments after every dependent Avg. -/
private theorem nongaussian_history (H : ScalarHistory M V d r) (E : EntryLaws M)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hM : ScalarMoments (fun _ => μ) θ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    H.Smooth →
    let v := fun n ω => H.eval (X n ω) (θ n ω)
    let b := H.limit c₀
    (∀ n, AEMeasurable (v n) μ) ∧ ScalarMoments (fun _ => μ) v ∧
      (∀ᵐ ω ∂μ, Tendsto (fun n => v n ω) atTop (𝓝 b)) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) → ASRootRate μ (fun n ω => ‖v n ω - b‖)) := by
  induction H with
  | inputs => exact fun _ => ⟨hm, hM, hθ, id⟩
  | @avg r k H P i ih =>
    intro hs
    obtain ⟨hmv, hMv, hav, hrv⟩ := ih hs.1
    let v := fun n ω => H.eval (X n ω) (θ n ω)
    let f := fun u : Fin (k + k) → ℝ => u i
    let y := fun n ω => P.avg f (v n ω) (X n ω)
    have hf : Univ.PolySmooth f := Univ.polySmooth_coord i
    obtain ⟨hay, _, hry⟩ := nongaussian_master P E hs.2 hf hX hmv hMv hav
    have hmy (n : ℕ) : AEMeasurable (y n) μ :=
      (measurable_readout (K := k) P hf.1.continuous n).comp_aemeasurable
        (f := fun ω => ((X n ω, v n ω) : VectorInput M V r n))
        ((hX n).measurable.aemeasurable.prodMk (hmv n))
    have hjoin (n : ℕ) : AEMeasurable (fun ω => Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω)) μ := by
      have hc : Continuous (fun z : ℝ × (Fin r → ℝ) => Fin.cons (α := fun _ => ℝ) z.1 z.2) :=
        Continuous.finCons (A := fun _ => ℝ) continuous_fst continuous_snd
      exact hc.measurable.comp_aemeasurable ((hmy n).prodMk (hmv n))
    refine ⟨hjoin, scalarMoments_cons hjoin hMv (readout_moment_bound P E hs.2 hf hX hmv hMv), ?_,
      fun hr => asRootRate_cons (hrv hr) (hry (hrv hr))⟩
    filter_upwards [hav, hay] with ω hprev hnew
    exact hnew.finCons hprev

/-- The scalar conclusions of Thm 2.6.10 with all earlier averages available [TP4b:1219-1239]. -/
theorem nongaussian_feedback_master (H : ScalarHistory M V d r) (P : PrimitiveProgram M V r)
    (E : EntryLaws M) {f : (Fin (K + K) → ℝ) → ℝ}
    (hs : H.Smooth) (hP : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hM : ScalarMoments (fun _ => μ) θ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    let y := fun n ω => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω)
    let a := P.encoded.ketAvg f (H.limit c₀)
    (∀ᵐ ω ∂μ, Tendsto (fun n => y n ω) atTop (𝓝 a)) ∧
      (∀ p : ℝ, 1 ≤ p → (∀ n, MemLp (y n) (ENNReal.ofReal p) μ) ∧
        Tendsto (fun n => eLpNorm (fun ω => y n ω - a) (ENNReal.ofReal p) μ) atTop (𝓝 0)) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) → ASRootRate μ (fun n ω => y n ω - a)) := by
  obtain ⟨hmv, hMv, hav, hrv⟩ := nongaussian_history H E hX hm hM hθ hs
  obtain ⟨ha, hlp, hr⟩ := nongaussian_master P E hP hf hX hmv hMv hav
  exact ⟨ha, hlp, fun h => hr (hrv h)⟩

end TensorEngine.Programs.OuterNG
