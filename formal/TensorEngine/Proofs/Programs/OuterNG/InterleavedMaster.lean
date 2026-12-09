/- TP4b Thm 2.6.10 [TP4b:1219-1239] for programs in Def 2.6.1's syntax: `compile_exec` carries the scalar history
   conclusions of `Feedback.lean` to the interleaved program, and `ketLimit_iff` identifies their limit with the c̊
   of any kets satisfying Def 2.6.5's clauses. -/
import TensorEngine.Proofs.Programs.OuterNG.Feedback
import TensorEngine.Proofs.Programs.OuterNG.Interleaved
import TensorEngine.Proofs.Programs.OuterNG.KetLaw

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d a b : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}

/-- TP4b Thm 2.6.10 [TP4b:1219-1239] for a Def 2.6.1 program, with c̊ any Def 2.6.5 limit (one exists). -/
theorem nexort_master_theorem (N : Nexort M V d a b)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    (∀ hN : N.PL, ∃ v, (N.hist hN).KetLimit c₀ v) ∧ ∀ v : Fin b → ℝ,
    (∀ hN : N.PL, (N.hist hN).KetLimit c₀ v → (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
      (∀ᵐ ω ∂μ, Tendsto (fun n => (N.exec (X n ω) (θ n ω)).2) atTop (𝓝 v)) ∧
      ((∀ n, AEMeasurable (θ n) μ) → ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => ‖(N.exec (X n ω) (θ n ω)).2 - v‖))) ∧
    (∀ (E : EntryLaws M) (hS : N.Smooth), (N.hist hS.pl).KetLimit c₀ v →
      (∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) →
      (∀ᵐ ω ∂μ, Tendsto (fun n => (N.exec (X n ω) (θ n ω)).2) atTop (𝓝 v)) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => ‖(N.exec (X n ω) (θ n ω)).2 - v‖)) ∧
      ((∀ n, AEMeasurable (θ n) μ) → ScalarMoments (fun _ => μ) θ → ∀ p : ℝ, 1 ≤ p → ∀ i : Fin b,
        (∀ n, 0 < n → MemLp (fun ω => (N.exec (X n ω) (θ n ω)).2 i) (ENNReal.ofReal p) μ) ∧
          Tendsto (fun n => eLpNorm (fun ω => (N.exec (X n ω) (θ n ω)).2 i - v i) (ENNReal.ofReal p) μ)
            atTop (𝓝 0))) := by
  have hscal (h : N.PL) (n : ℕ) (ω : S) : (N.exec (X n ω) (θ n ω)).2 = (N.hist h).eval (X n ω) (θ n ω) :=
    (Nexort.compile_exec N h _ _).1
  refine ⟨fun hN => ⟨_, (ScalarHistory.ketLimit_iff c₀ _ _).2 rfl⟩,
    fun v => ⟨fun hN hv hX => ?_, fun E hS hv hX => ?_⟩⟩
  · obtain rfl := (ScalarHistory.ketLimit_iff c₀ _ v).1 hv
    have := isProbabilityMeasure_of_preserving (hX 0)
    simp only [hscal hN]
    exact ⟨gaussian_history_ae _ hX hθ, gaussian_history_rate _ hX⟩
  · obtain rfl := (ScalarHistory.ketLimit_iff c₀ _ v).1 hv
    have := isProbabilityMeasure_of_preserving (hX 0)
    simp only [hscal hS.pl]
    let H := N.hist hS.pl
    have hH : H.Smooth := N.hist_smooth hS hS.pl
    obtain ⟨hae, hrate⟩ := nongaussian_history_ae H E hX hθ hH
    refine ⟨hae, hrate, fun hm hM p hp i => ?_⟩
    -- Scalar i is the average of a register copying it (`copy_values`), a readout `nongaussian_master` covers.
    have hcopy : SmoothPrefix (copyProgram M V i).encoded 1 :=
      (smoothPrefix_iff _ _).2 fun _ _ => Univ.polySmooth_coord _
    obtain ⟨-, -, hlp⟩ := nongaussian_master (K := 1) H (copyProgram M V i) E hH hcopy
      (Univ.polySmooth_coord _) hX hθ
    obtain ⟨hmem, hlim⟩ := hlp hm hM p hp
    have hy (n : ℕ) (hn : 0 < n) (ω : S) :
        (copyProgram M V i).avg copyTest (H.eval (X n ω) (θ n ω)) (X n ω) = H.eval (X n ω) (θ n ω) i :=
      (copy_values M V i _).1 n hn _
    rw [(copy_values M V i _).2] at hlim
    refine ⟨fun n hn => (hmem n).ae_eq (ae_of_all _ (hy n hn)), hlim.congr' ?_⟩
    filter_upwards [eventually_ge_atTop 1] with n hn
    simp only [hy n hn]
    rfl

end TensorEngine.Programs.OuterNG
