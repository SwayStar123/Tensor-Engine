import TensorEngine.Proofs.DyckTracking.FeedbackWitness

/-! The forward-induction witness at the L = 1 RMS usage: a fitted cube exists, so `exists_fb_chains` applies. -/

open Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

/-- The step each instruction links to: the first use, then the forward use for the transposed one. -/
lemma rms_link : ∀ j < 2, Link rmsUsage j 0 := by
  intro j hj
  interval_cases j
  · exact .inl ⟨rfl, by simp [Usage.partners]⟩
  · exact .inr ⟨by omega, by decide⟩

/-- The jets of every polynomial gate and moment of the RMS usage on every box of radius one. -/
lemma rms_boxes {ι : Type} (N : ι → PosProfile Bool) : JetBoxes rmsUsage 2 N (fun _ => 1) :=
  .of_univ (fun _ => ⟨one_pos, le_rfl⟩) gate_jet moment_jet

/-- The θ-jets of the features of both steps, with their reads and zeros. -/
lemma rms_gammas {ι : Type} (N : ι → PosProfile Bool) : ∃ Γ : ∀ j, Row j → Mask 1 → Row 1 → ℝ, ∀ j, j < 2 →
    (∃ (S : Set (Row 1)) (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      (∀ i, Metric.closedBall (thetaStar rmsUsage (N i) j) 1 ⊆ S) ∧ ∀ (c : Row 1) (r : ℝ), 0 < r → r ≤ 1 →
        Metric.closedBall c r ⊆ S → TJet (A * (2 + ‖c‖) ^ e) d c r (fun u θ => feature rmsUsage j 0 θ u) (Γ j)) ∧
    (∀ u v : Row j, (∀ i : Fin j, i.val ∈ rmsUsage.reads 0 → u i = v i) → Γ j u = Γ j v) ∧
    (0 = j → ∀ u a θ, Γ j u a θ = 0) := by
  have : ∀ j, ∃ Γj : Row j → Mask 1 → Row 1 → ℝ, j < 2 →
      (∃ (S : Set (Row 1)) (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
        (∀ i, Metric.closedBall (thetaStar rmsUsage (N i) j) 1 ⊆ S) ∧ ∀ (c : Row 1) (r : ℝ), 0 < r → r ≤ 1 →
          Metric.closedBall c r ⊆ S → TJet (A * (2 + ‖c‖) ^ e) d c r (fun u θ => feature rmsUsage j 0 θ u) Γj) ∧
      (∀ u v : Row j, (∀ i : Fin j, i.val ∈ rmsUsage.reads 0 → u i = v i) → Γj u = Γj v) ∧
      (0 = j → ∀ u a θ, Γj u a θ = 0) := fun j => by
    by_cases hj : j < 2
    · obtain ⟨S, Γj, A, d, e, hA, hd, hB, hT, hS, hz⟩ :=
        Link.tjet (rms_link j hj) (rms_boxes N) rms_admissible.toReusable hj
      exact ⟨Γj, fun _ => ⟨⟨S, A, d, e, hA, hd, hB, hT⟩, hS, hz⟩⟩
    · exact ⟨fun _ _ _ => 0, fun h => absurd h hj⟩
  choose Γ hΓ using this
  exact ⟨Γ, hΓ⟩

/-- The slope-cube coordinates of the RMS fit: the scalar at 0, the means at 1 and 2, the scales at 3 and 4. -/
def rmsFit {ι : Type} (N : ι → PosProfile Bool) (ρ : ι → ℝ) : FitData rmsUsage N 5 where
  cls := true
  tt _ := 0
  B _ := 1
  c _ := 0
  ρ := ρ
  κ j := if j = 0 then 1 else 2
  κ' j := if j = 0 then 3 else 4
  κθ _ := 0
  rθ _ := 1
  Γ := (rms_gammas N).choose

lemma rms_fitted {ι : Type} (N : ι → PosProfile Bool) {ρ : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i) :
    (rmsFit N ρ).Fitted 2 := by
  have hΓ := (rms_gammas N).choose_spec
  refine ⟨rms_admissible, Or.inl polyMaps, ⟨fun a b h => absurd h (by
      rw [Subsingleton.elim a b]
      exact lt_irrefl _),
    fun l j hj => by interval_cases j <;> simp [rmsFit], fun i => ⟨one_pos, le_rfl⟩,
    fun i => by
      show 1 ≤ 1 * ρ i
      linarith [h1 i], rms_boxes N, fun j hj => (hΓ j hj).1, fun j hj => (hΓ j hj).2.1, fun j hj => (hΓ j hj).2.2⟩,
    rms_link, fun _ => one_pos, fun j hj j' hj' h => ?_, fun j hj j' hj' h => ?_, fun j hj j' hj' => ?_⟩
  · interval_cases j <;> interval_cases j' <;> simp_all [rmsFit]
  · interval_cases j <;> interval_cases j' <;> simp_all [rmsFit]
  · interval_cases j <;> interval_cases j' <;> simp only [rmsFit] <;> decide

/-- The hypotheses of `exists_fb_chains` hold at the RMS usage with the observable `θ ↦ rmsScale (θ 0)`. The only
moment, ψ at ℓ = 0, does not depend on θ and the observable is constant in `u`, so the witness exercises the θ-pull
through the gate and the observable, not through a θ-dependent moment. -/
theorem rms_fb_chains {ι : Type} {R : WithTop ℝ} (N : ι → PosProfile Bool) {ρ : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i)
    (hρ : ∀ i, size rmsUsage 2 (N i) ≤ ρ i) :
    ∃ (B : ℕ → ℝ) (c : ℕ → ℕ) (Cm : Fin 1 → ℝ) (cm : Fin 1 → ℕ) (Mf : ℝ) (cf : ℕ), (∀ j, 0 < B j) ∧
      ∃ ch : Chains ((rmsFit N ρ).withB B c) 2 R, ∀ ix, MomentSlot 2 R ((rmsFit N ρ).withB B c) ch ix Cm cm ∧
        ObservableSlot 2 R ((rmsFit N ρ).withB B c) ch ix (fun _ θ => 1 * rmsScale (θ 0)) Mf cf := by
  have hJ : PolyJet Set.univ fun (_ : Row 2) (θ : Row 1) => 1 * rmsScale (θ 0) :=
    (polyJet_mul (k := 2) (α := fun _ => 1) (G := rmsScale) (G' := rmsDeriv) (T := Set.univ) (B := 1)
      measurable_const (PolyBounded.const 1) rmsScale_continuous.measurable measurable_rmsDeriv
      (fun s _ => ⟨(abs_of_pos (rmsScale_pos s)).trans_le (rmsScale_le_one s), abs_rmsDeriv_le s⟩)
      fun b r hr _ => acPair_rmsScale b hr).mono_set (fun _ _ => trivial)
  obtain ⟨A, d, e, hJ⟩ := hJ
  obtain ⟨B, c, σ, Cm, cm, Mf, cf, hB, H⟩ := (rmsFit N ρ).exists_fb_chains (R := R) (rms_fitted N h1) h1 hρ
    (dyck_population rms_admissible (rms_jetted N) (Or.inl polyMaps) (fun k hk => rms_branched N ρ hk) le_rfl hρ)
    (fun k hk => rms_branched N ρ hk) (S₀ := Set.univ) (fun _ => Set.subset_univ _) A d e
  obtain ⟨ch, -, hch⟩ := H hJ fun _ _ _ _ => rfl
  exact ⟨B, c, Cm, cm, Mf, cf, hB, ch, hch⟩

end TensorEngine.DyckTracking
