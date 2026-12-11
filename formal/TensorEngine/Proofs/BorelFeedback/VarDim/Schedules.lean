import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

/-- A positive-scale ratio schedule need not diverge for its tail statement. -/
def RatioSchedule (n : ℕ → PosProfile C) (w : ℕ → ℝ) (ρ : C → ℝ) : Prop :=
  (∀ j, 0 < w j) ∧ ∀ b, Tendsto (fun j => ((n j).1 b : ℝ) / w j) atTop (𝓝 (ρ b))

/-- A coupling with a draw of the right matrix law at every schedule entry. -/
def DrawCoupling {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (n : ℕ → PosProfile C)
    (W : ∀ j, Ω → Draw M (n j)) : Prop :=
  (∀ j, Measurable (W j)) ∧ ∀ j, μ.map (W j) = matsLaw M (Width (n j))

/-- Joint scalar and test deviations on an event under a width coupling. -/
def ASOn (n : ℕ → PosProfile C) (p : ℕ → Scales) (A : ∀ j, Set (Draw M (n j))) : Prop :=
  ∀ {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ j, Ω → Draw M (n j)),
    DrawCoupling μ n W → (∀ᵐ ω ∂μ, ∀ᶠ j in atTop, W j ω ∈ A j) →
    ∀ᵐ ω ∂μ,
      Tendsto (fun j => P.average v (n j) c f (W j ω) - P.realLimit (p j) c f) atTop (𝓝 0) ∧
      Tendsto (fun j => P.parameters v (n j) K (W j ω) - (P.pop (p j) K).θ) atTop (𝓝 0)

/-- Marginal convergence in probability for a sequence of varying probability spaces. -/
def InProbability (n : ℕ → PosProfile C) (p : ℕ → Scales) : Prop :=
  ∀ ε > (0 : ℝ), Tendsto (fun j => matsLaw M (Width (n j))
    {W | ε ≤ |P.average v (n j) c f W - P.realLimit (p j) c f| ∨
      ε ≤ ‖P.parameters v (n j) K W - (P.pop (p j) K).θ‖}) atTop (𝓝 0)

/-- For a ratio schedule, both restricted probabilities decay in its chosen base width. -/
def RatioTails (ρ : C → ℝ) (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  ∀ n w, RatioSchedule n w ρ → ∀ ε > (0 : ℝ), ∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧
    ∀ᶠ j in atTop, matsLaw M (Width (n j)) (A (n j) ∩ {W |
      ε ≤ |P.average v (n j) c f W - P.realLimit (P.balanced ρ) c f| ∨
      ε ≤ ‖P.parameters v (n j) K W - (P.pop (P.balanced ρ) K).θ‖}) ≤
        B / ENNReal.ofReal (w j) ^ s

/-- Ratio schedules: tails, in-probability convergence when the restriction is probable, and Borel–Cantelli. -/
def RatioConclusions (ρ : C → ℝ) (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  RatioTails P v c f ρ A ∧
  ∀ n w, RatioSchedule n w ρ →
    (Tendsto w atTop atTop →
      Tendsto (fun j => matsLaw M (Width (n j)) (A (n j))ᶜ) atTop (𝓝 0) →
      InProbability P v c f n (fun _ => P.balanced ρ)) ∧
    ((∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ASOn.{u} P v c f n (fun _ => P.balanced ρ) (fun j => A (n j))) ∧
    ((∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ᶠ j in atTop,
      matsLaw M (Width (n j)) (A (n j))ᶜ ≤ B / ENNReal.ofReal (w j) ^ s) →
      ∀ ε > (0 : ℝ), ∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ᶠ j in atTop,
        matsLaw M (Width (n j)) {W |
          ε ≤ |P.average v (n j) c f W - P.realLimit (P.balanced ρ) c f| ∨
          ε ≤ ‖P.parameters v (n j) K W - (P.pop (P.balanced ρ) K).θ‖} ≤
          B / ENNReal.ofReal (w j) ^ s)

/-- Minimum-normalization and comparison with the base width; then union bound and Borel–Cantelli. -/
lemma ratio_conclusions_of_local {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b)
    (A : ∀ n : PosProfile C, Set (Draw M n)) (h : LocalTails P ρ c f A) :
    RatioConclusions.{u} P .source c f ρ A := by
  sorry

/-- Box schedule tracking on the prescribed event, without assuming that event itself is probable. -/
def BoxAS (B : Set (PosProfile C)) (p : PosProfile C → Scales) (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  ∀ n : ℕ → PosProfile C, (∀ j, n j ∈ B) → (∃ s : ℕ, Summable (fun j => ((minDim (n j).1 : ℝ)⁻¹) ^ s)) →
    ASOn.{u} P v c f n (fun j => p (n j)) (fun j => A (n j))

/-- Borel–Cantelli with varying centres and an eventually true event. -/
lemma box_as_of_tails {B : Set (PosProfile C)} {p : PosProfile C → Scales} {A : ∀ n : PosProfile C, Set (Draw M n)}
    (h : P.Tails (Filter.principal B) v K c f p A) : BoxAS.{u} P v c f B p A := by
  sorry

/-- Pointwise local bounds give continuous centres whenever arbitrarily large common profiles exist. -/
lemma centers_of_local {α : Type*} [TopologicalSpace α] {G : Set α} {r : PosProfile C → α} {p : α → Scales}
    (hdense : ∀ a ∈ G, ∀ U ∈ 𝓝 a, ∀ m : ℕ, ∃ n : PosProfile C, r n ∈ U ∧ m ≤ minDim n.1)
    (h : ∀ a ∈ G, P.Tails (comap r (𝓝 a)) v K c f (fun _ => p a) (allDraws M)) :
    CentersContinuous P G p c f := by
  sorry

/-- The finite subcover step works also on a common rank event. -/
lemma moving_of_local {α : Type*} [TopologicalSpace α] {G : Set α} {r : PosProfile C → α} {p : α → Scales}
    {B : Set (PosProfile C)} {A : ∀ n : PosProfile C, Set (Draw M n)}
    (hG : IsCompact G) (hr : ∀ n ∈ B, r n ∈ G) (hc : CentersContinuous P G p c f)
    (h : ∀ a ∈ G, P.Tails (comap r (𝓝 a)) v K c f (fun _ => p a) A) :
    P.Tails (Filter.principal B) v K c f (fun n => p (r n)) A := by
  sorry

/-- Balanced ratio boxes are compact and approximated by integer profiles of arbitrarily large minimum width. -/
lemma balanced_geometry (R : ℝ) :
    IsCompact (ratioBox (C := C) R) ∧ (∀ n ∈ widthBox (C := C) R, minimumRatios n.1 ∈ ratioBox R) ∧
      ∀ a ∈ ratioBox (C := C) R, ∀ U ∈ 𝓝 a, ∀ m : ℕ,
        ∃ n : PosProfile C, minimumRatios n.1 ∈ U ∧ m ≤ minDim n.1 := by
  sorry

/-- Balanced local-to-box assembly using two tails, compactness and Borel–Cantelli. -/
lemma unconditional_box {R : ℝ}
    (h : ∀ r ∈ ratioBox R, LocalTails P r c f (allDraws M)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
      BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) := by
  obtain ⟨hG, hmap, hdense⟩ := balanced_geometry (C := C) R
  have hlocal : ∀ r ∈ ratioBox R, P.Tails (comap (fun n : PosProfile C => minimumRatios n.1) (𝓝 r))
      .source K c f (fun _ => P.balanced r) (allDraws M) := by
    intro r hr
    -- Rewrite only the filter normalization, keeping the centre at r.
    simpa only [LocalTails, normalise_eq (fun b => (hr.1 b).1) hr.2] using h r hr
  have hc := centers_of_local P .source c f hdense hlocal
  have ht := moving_of_local P .source c f hG hmap hc hlocal
  exact ⟨hc, ht, box_as_of_tails.{u} P .source c f ht⟩

end TensorEngine.BorelFeedback.VarDim
