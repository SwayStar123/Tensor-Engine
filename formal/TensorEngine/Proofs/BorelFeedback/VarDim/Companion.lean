import TensorEngine.Proofs.BorelFeedback.VarDim.Directed

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Matrices with a transposed use in the prefix. -/
def transposed (K : ℕ) : Finset (Fin M) := Finset.univ.filter fun m =>
  ∃ k < K, P.mat k = m ∧ P.tr k = true

/-- Convention I must also control the reciprocal after a transpose-to-forward reuse. -/
def conventionIEdges (K : ℕ) : Set (Edge C) :=
  {e | (∃ m ∈ transposed P K, e = (P.target m, P.source m)) ∨
    ∃ j < K, ∃ k < K, j < k ∧ P.mat j = P.mat k ∧ P.tr j = true ∧ P.tr k = false ∧ e = P.edge k}

/-- The convention-I transpose scale map and its compact range closure. -/
def transposeScales (K : ℕ) (n : PosProfile C) : Fin M → ℝ :=
  fun m => if m ∈ transposed P K then √((n.1 (P.target m) : ℝ) / n.1 (P.source m)) else 1

/-- Compact companion parameter space. -/
def sigmaBox (K : ℕ) (R : ℝ) : Set (Fin M → ℝ) :=
  closure (transposeScales P K '' directedBox (conventionIEdges P K) R)

/-- Convention-I population factors expressed in the transpose scales. -/
def sourceScales (σ : Fin M → ℝ) : Scales :=
  ⟨fun k => if P.tr k then σ (P.mat k) else 1,
   fun k => if P.tr k then σ (P.mat k) else (σ (P.mat k))⁻¹⟩

/-- The hybrid rescales only transposes whose reference scales vanish. -/
def diagonal (σ₀ σ : Fin M → ℝ) {k : ℕ} (u : Row k) : Row k :=
  fun j => if P.tr j = true ∧ σ₀ (P.mat j) = 0 then σ (P.mat j) * u j else u j

/-- Hybrid scales vary with the evaluation ratios but not the choice of vanishing matrices. -/
def companionScales (σ₀ σ : Fin M → ℝ) : Scales :=
  ⟨fun k => if P.tr k = true ∧ σ₀ (P.mat k) = 0 then 1 else (sourceScales P σ).σ k,
    (sourceScales P σ).γ⟩

/-- Replace a designated scalar instruction by a constant map. -/
def Program.seededScalar (seed : Fin L → Option ℝ) (j : Fin L) : Scalar (P.time j) j.val :=
  match seed j with
  | none => P.scalar j
  | some a => .map (fun _ => a)

/-- Replace designated time-zero scalar instructions by deterministic constants. -/
def Program.seeded (η : Fin L → Option ℝ) : Program C M L :=
  {P with toProgram := {P.toProgram with scalar := P.seededScalar η}}

/-- Converging seed slots are fixed and initialized before the first G-var. -/
def InitialScalars (η : PosProfile C → Fin L → Option ℝ) (η₀ : Fin L → Option ℝ)
    (F : Filter (PosProfile C)) : Prop :=
  (∀ j, (η₀ j).isSome → P.time j = 0) ∧
  (∀ n j, (η n j).isSome = (η₀ j).isSome) ∧
  ∀ j, Tendsto (fun n => (η n j).getD 0) F (𝓝 ((η₀ j).getD 0))

/-- Initial deterministic deviations vanish eventually at every fixed tolerance. -/
lemma initial_seed_rate {η : PosProfile C → Fin L → Option ℝ} {η₀ : Fin L → Option ℝ}
    {F : Filter (PosProfile C)} (hη : InitialScalars P η η₀ F) :
    ∀ ε > (0 : ℝ), ∀ᶠ n in F, ‖(fun j => (η n j).getD 0) - (fun j => (η₀ j).getD 0)‖ < ε := by
  sorry

/-- Deterministic seed insertion in the active-window scalar-block induction. -/
lemma seeded_window_transfer {η : PosProfile C → Fin L → Option ℝ} {η₀ : Fin L → Option ℝ}
    {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
    (hη : InitialScalars P η η₀ F)
    (hs : ∀ ε > (0 : ℝ), ∀ᶠ n in F, ‖(fun j => (η n j).getD 0) - (fun j => (η₀ j).getD 0)‖ < ε)
    (hl : ActiveLimits P v p F K)
    (h : ExactHyp (P.seeded η₀) p K c f ∨ HybridHyp (P.seeded η₀) p K c f) :
    ∀ ε > (0 : ℝ), Rate F fun n => matsLaw M (Width n) {W |
      ε ≤ |(P.seeded (η n)).average v n c f W - (P.seeded η₀).realLimit p c f| ∨
      ε ≤ ‖(P.seeded (η n)).parameters v n K W - ((P.seeded η₀).pop p K).θ‖} := by
  sorry

/-- P449 7.3A: varying deterministic initial scalars, encoded as fixed seed slots. -/
theorem vardim_initial_scalars {η : PosProfile C → Fin L → Option ℝ} {η₀ : Fin L → Option ℝ}
    {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
    (hη : InitialScalars P η η₀ F) (hl : ActiveLimits P v p F K)
    (h : ExactHyp (P.seeded η₀) p K c f ∨ HybridHyp (P.seeded η₀) p K c f) :
    ∀ ε > (0 : ℝ), Rate F fun n => matsLaw M (Width n) {W |
      ε ≤ |(P.seeded (η n)).average v n c f W - (P.seeded η₀).realLimit p c f| ∨
      ε ≤ ‖(P.seeded (η n)).parameters v n K W - ((P.seeded η₀).pop p K).θ‖} :=
  seeded_window_transfer P c f hη (initial_seed_rate P hη) hl h

/-- Substitute the vanishing transpose multipliers before evaluating the original row kernels. -/
def Program.companion (σ₀ σ : Fin M → ℝ) : Program C M L :=
  {P with toProgram := {P.toProgram with
    φ := fun k x => P.φ k (diagonal P σ₀ σ x.1, x.2)
    scalar := fun j => match P.scalar j with
      | .map Φ => .map Φ
      | .moment ψ => .moment fun x => ψ (diagonal P σ₀ σ x.1, x.2)}}

/-- Positive diagonal conjugation preserves the Gaussian population step and scalar block. -/
lemma companion_step_identify (σ₀ σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m)
    (h : P.scalarRegular (sourceScales P σ) K ∧
      P.integrands (fun k g => Measurable g ∧ PolyBounded (fun u => g (u, (P.pop (sourceScales P σ) k).θ))) K) :
    ∀ k ≤ K,
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law ∧
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ = (P.pop (sourceScales P σ) k).θ := by
  sorry

/-- P449 7.3B: exact positive-scale identification for each prefix and its scalar vector. -/
theorem vardim_companion_identify (σ₀ σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m)
    (h : P.scalarRegular (sourceScales P σ) K ∧
      P.integrands (fun k g => Measurable g ∧ PolyBounded (fun u => g (u, (P.pop (sourceScales P σ) k).θ))) K) :
    ∀ k ≤ K,
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law ∧
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ = (P.pop (sourceScales P σ) k).θ :=
  companion_step_identify P σ₀ σ hσ h

/-- The boundary reference is the correctly rescaled companion at its frozen initial scales. -/
def companionCenter (σ₀ : Fin M → ℝ) : Row L × ℝ :=
  let Q := P.companion σ₀ σ₀
  let p := companionScales P σ₀ σ₀
  ((Q.pop p K).θ, Q.realLimit p c (fun x => f (diagonal P σ₀ σ₀ x.1, x.2)))

/-- Uniform H1-comp or DeadOsc in the initial scales is encoded by an augmented seeded companion. -/
structure CompanionHyp (σ₀ : Fin M → ℝ) where
  program : Program C M (M+L)
  test : Row K × Row (M+L) → ℝ
  initial : (Fin M → ℝ) → Fin (M+L) → Option ℝ
  decode : Row (M+L) → Row L
  continuousDecode : Continuous decode
  sameMatrix : ∀ k < K, program.mat k = P.mat k ∧ program.tr k = P.tr k
  sameEndpoints : program.source = P.source ∧ program.target = P.target
  initialConverges : InitialScalars program (initial ∘ transposeScales P K) (initial σ₀)
    (comap (transposeScales P K) (𝓝 σ₀))
  compatible : ∀ n W,
    let Q := program.seeded (initial (transposeScales P K n))
    let v : Convention := .hybrid ((transposed P K).filter (fun m => σ₀ m = 0) |>.image Fin.val)
    Q.average v n c test W = P.average .source n c f W ∧
      decode (Q.parameters v n K W) = P.parameters .source n K W
  frozen : let Q := program.seeded (initial σ₀)
    let p := companionScales P σ₀ σ₀
    (decode (Q.pop p K).θ, Q.realLimit p c test) = companionCenter P c f σ₀
  admissible : let Q := program.seeded (initial σ₀)
    let p := companionScales P σ₀ σ₀
    ExactHyp Q p K c test ∨ HybridHyp Q p K c test

/-- Normalize only the vanishing transpose blocks and take the active-profile scale limits. -/
lemma companion_weight_limits {R : ℝ} {σ₀ : Fin M → ℝ} (hs : σ₀ ∈ sigmaBox P K R)
    (h : CompanionHyp P c f σ₀) :
    ActiveLimits h.program
      (.hybrid ((transposed P K).filter (fun m => σ₀ m = 0) |>.image Fin.val))
      (companionScales P σ₀ σ₀) (comap (transposeScales P K) (𝓝 σ₀)) K := by
  sorry

/-- Translate the seeded tails through continuous scalar decoding and the exact finite-width identity. -/
lemma companion_decode_tails {σ₀ : Fin M → ℝ} (h : CompanionHyp P c f σ₀)
    (ht : ∀ ε > (0 : ℝ), Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n =>
      let Q := h.program.seeded (h.initial (transposeScales P K n))
      let Q₀ := h.program.seeded (h.initial σ₀)
      let p := companionScales P σ₀ σ₀
      let v : Convention := .hybrid ((transposed P K).filter (fun m => σ₀ m = 0) |>.image Fin.val)
      matsLaw M (Width n) {W |
        ε ≤ |Q.average v n c h.test W - Q₀.realLimit p c h.test| ∨
        ε ≤ ‖Q.parameters v n K W - (Q₀.pop p K).θ‖}) :
    ∀ ε > (0 : ℝ), Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n =>
      matsLaw M (Width n) {W | ε ≤ |P.average .source n c f W - (companionCenter P c f σ₀).2| ∨
        ε ≤ ‖P.parameters .source n K W - (companionCenter P c f σ₀).1‖} := by
  sorry

/-- Apply the seed extension at a companion boundary point before comparing centres. -/
lemma companion_local {R : ℝ} {σ₀ : Fin M → ℝ} (hs : σ₀ ∈ sigmaBox P K R)
    (h : CompanionHyp P c f σ₀) :
    ∀ ε > (0 : ℝ), Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n =>
      matsLaw M (Width n) {W | ε ≤ |P.average .source n c f W - (companionCenter P c f σ₀).2| ∨
        ε ≤ ‖P.parameters .source n K W - (companionCenter P c f σ₀).1‖} := by
  exact companion_decode_tails P c f h
    (vardim_initial_scalars h.program c h.test h.initialConverges
      (companion_weight_limits P c f hs h) h.admissible)

/-- Compactness and integer scaling patch the boundary companions. -/
lemma companion_box_cover {R : ℝ}
    (hl : ∀ σ₀ ∈ sigmaBox P K R, ∀ ε > (0 : ℝ),
      Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n => matsLaw M (Width n)
        {W | ε ≤ |P.average .source n c f W - (companionCenter P c f σ₀).2| ∨
          ε ≤ ‖P.parameters .source n K W - (companionCenter P c f σ₀).1‖}) :
    ContinuousOn (companionCenter P c f) (sigmaBox P K R) ∧
    P.Tails (Filter.principal (directedBox (conventionIEdges P K) R)) .source K c f
      (sourceScales P ∘ transposeScales P K) (allDraws M) := by
  sorry

/-- At a positive reference the companion is the original unscaled program. -/
lemma companion_center_positive (σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m) :
    companionCenter P c f σ = ((P.pop (sourceScales P σ) K).θ, P.realLimit (sourceScales P σ) c f) := by
  sorry

/-- P449 7.3(2): companion hypotheses include the joint scalar/vanishing-coordinate control; all centres agree on the positive locus. -/
theorem vardim_conventionI_directed {R : ℝ} (h : ∀ σ ∈ sigmaBox P K R, CompanionHyp P c f σ) :
    ContinuousOn (companionCenter P c f) (sigmaBox P K R) ∧
    (∀ σ ∈ sigmaBox P K R, (∀ m, 0 < σ m) →
      companionCenter P c f σ = ((P.pop (sourceScales P σ) K).θ, P.realLimit (sourceScales P σ) c f)) ∧
    P.Tails (Filter.principal (directedBox (conventionIEdges P K) R)) .source K c f
      (sourceScales P ∘ transposeScales P K) (allDraws M) ∧
    LatticeAS.{u} P c f .source (directedBox (conventionIEdges P K) R) (sourceScales P ∘ transposeScales P K) := by
  obtain ⟨hc, ht⟩ := companion_box_cover P c f (fun σ hs => companion_local P c f hs (h σ hs))
  exact ⟨hc, fun σ _ hσ => companion_center_positive P c f σ hσ, ht, lattice_as_of_tails.{u} P c f ht⟩

end TensorEngine.BorelFeedback.VarDim
