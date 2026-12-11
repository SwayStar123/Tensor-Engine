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
  intro ε hε
  have h : Tendsto (fun n j => (η n j).getD 0) F (𝓝 (fun j => (η₀ j).getD 0 : Row L)) :=
    tendsto_pi_nhds.2 hη.2.2
  have hn : Tendsto (fun n => ‖(fun j => (η n j).getD 0) - (fun j => (η₀ j).getD 0)‖) F (𝓝 0) := by
    have hc : Tendsto (fun _ : PosProfile C => (fun j => (η₀ j).getD 0 : Row L)) F
        (𝓝 (fun j => (η₀ j).getD 0 : Row L)) := tendsto_const_nhds
    simpa only [sub_self, norm_zero] using (h.sub hc).norm
  exact hn.eventually (gt_mem_nhds hε)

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

/-- Prepend deterministic scale slots at stage zero. -/
def augmentedTime : Fin (M+L) → ℕ := Fin.addCases (fun _ => 0) P.time

/-- Read the original scalar block from the augmented scalar vector. -/
def companionDecode (t : Row (M+L)) : Row L := fun j => t (Fin.natAdd M j)

/-- Supply just the prepended scale slots. -/
def companionSeed (σ : Fin M → ℝ) : Fin (M+L) → Option ℝ :=
  Fin.addCases (fun j => some (σ j)) (fun _ => none)

/-- The canonical companion reads width multipliers from its prepended scalars. -/
def augmentedCompanion (σ₀ : Fin M → ℝ) : Program C M (M+L) where
  mat := P.mat
  tr := P.tr
  source := P.source
  target := P.target
  momentClass := Fin.addCases (fun _ => Classical.choice ‹Nonempty C›) P.momentClass
  time := augmentedTime P
  ordered := by
    intro i j
    refine Fin.addCases (fun _ => ?_) (fun a => ?_) i
    · simp [augmentedTime]
    · refine Fin.addCases (fun b => ?_) (fun b => ?_) j
      · intro hab
        have hh : M + a.val ≤ b.val := hab
        omega
      · intro hab
        have hh : M + a.val ≤ M + b.val := hab
        simpa [augmentedTime] using P.ordered (show a ≤ b from Nat.le_of_add_le_add_left hh)
  φ := fun k x =>
    P.φ k (diagonal P σ₀ (fun m => x.2 ⟨Fin.castAdd L m, by simp [augmentedTime]⟩) x.1,
      fun j => x.2 ⟨Fin.natAdd M j.val, by simpa [augmentedTime] using j.property⟩)
  scalar := by
    intro j
    refine Fin.addCases (fun _ => ?_) (fun i => ?_) j
    · exact .map (fun _ => 0)
    · let old (t : Row (M+i.val)) : Row i.val := fun a => t (Fin.natAdd M a)
      let scales (t : Row (M+i.val)) : Row M := fun m => t (Fin.castAdd i.val m)
      simp only [augmentedTime, Fin.addCases_right, Fin.val_natAdd]
      exact match P.scalar i with
      | .map Φ => .map (Φ ∘ old)
      | .moment ψ => .moment (fun x => ψ (diagonal P σ₀ (scales x.2) x.1, old x.2))

/-- Test the original coordinates after rescaling the selected transpose outputs. -/
def companionTest (σ₀ : Fin M → ℝ) (x : Row K × Row (M+L)) : ℝ :=
  f (diagonal P σ₀ (fun m => x.2 (Fin.castAdd L m)) x.1, companionDecode x.2)

/-- Use input normalization on the matrices with a vanishing transpose multiplier. -/
def companionConvention (σ₀ : Fin M → ℝ) : Convention :=
  .hybrid ((transposed P K).filter (fun m => σ₀ m = 0) |>.image Fin.val)

/-- The only hypothesis on the canonical companion is admissibility at its frozen seed. -/
def CompanionHyp (σ₀ : Fin M → ℝ) : Prop :=
  let Q := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
  let p := companionScales P σ₀ σ₀
  ExactHyp Q p K c (companionTest P f σ₀) ∨ HybridHyp Q p K c (companionTest P f σ₀)

/-- The canonical deterministic parameters converge in the ratio filter. -/
lemma companion_initial (σ₀ : Fin M → ℝ) :
    InitialScalars (augmentedCompanion P σ₀) (companionSeed ∘ transposeScales P K) (companionSeed σ₀)
      (comap (transposeScales P K) (𝓝 σ₀)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp [augmentedCompanion, augmentedTime]
    · simp [companionSeed]
  · intro n j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp [companionSeed, Function.comp_apply]
    · simp [companionSeed, Function.comp_apply]
  · have ht : Tendsto (transposeScales P K) (comap (transposeScales P K) (𝓝 σ₀)) (𝓝 σ₀) :=
      tendsto_comap
    intro j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simpa [companionSeed, Function.comp_apply] using (tendsto_pi_nhds.1 ht i)
    · simpa [companionSeed, Function.comp_apply] using
        (tendsto_const_nhds : Tendsto (fun _ : PosProfile C => (0 : ℝ))
          (comap (transposeScales P K) (𝓝 σ₀)) (𝓝 0))

/-- Exact finite-width conjugation on the same Gaussian draw. -/
lemma companion_compatible (σ₀ : Fin M → ℝ) (n : PosProfile C) (W : Draw M n) :
    let Q := (augmentedCompanion P σ₀).seeded (companionSeed (transposeScales P K n))
    let v := companionConvention P (K := K) σ₀
    Q.average v n c (companionTest P f σ₀) W = P.average .source n c f W ∧
      companionDecode (Q.parameters v n K W) = P.parameters .source n K W := by
  sorry

/-- Drop the frozen seed slots; on the positive locus use companion_step_identify. -/
lemma companion_frozen (σ₀ : Fin M → ℝ) :
    let Q := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
    let p := companionScales P σ₀ σ₀
    (companionDecode (Q.pop p K).θ, Q.realLimit p c (companionTest P f σ₀)) = companionCenter P c f σ₀ := by
  sorry

/-- Normalize only the vanishing transpose blocks and take the active-profile scale limits. -/
lemma companion_weight_limits {R : ℝ} {σ₀ : Fin M → ℝ} (hs : σ₀ ∈ sigmaBox P K R) :
    ActiveLimits (augmentedCompanion P σ₀) (companionConvention P (K := K) σ₀)
      (companionScales P σ₀ σ₀) (comap (transposeScales P K) (𝓝 σ₀)) K := by
  sorry

/-- Translate the seeded tails using proved conjugation and the frozen identification. -/
lemma companion_decode_tails {σ₀ : Fin M → ℝ}
    (hf : let Q := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
      let p := companionScales P σ₀ σ₀
      (companionDecode (Q.pop p K).θ, Q.realLimit p c (companionTest P f σ₀)) = companionCenter P c f σ₀)
    (hw : ∀ n W, let Q := (augmentedCompanion P σ₀).seeded (companionSeed (transposeScales P K n))
      let v := companionConvention P (K := K) σ₀
      Q.average v n c (companionTest P f σ₀) W = P.average .source n c f W ∧
        companionDecode (Q.parameters v n K W) = P.parameters .source n K W)
    (ht : ∀ ε > (0 : ℝ), Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n =>
      let Q := (augmentedCompanion P σ₀).seeded (companionSeed (transposeScales P K n))
      let Q₀ := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
      let p := companionScales P σ₀ σ₀
      let v := companionConvention P (K := K) σ₀
      matsLaw M (Width n) {W |
        ε ≤ |Q.average v n c (companionTest P f σ₀) W - Q₀.realLimit p c (companionTest P f σ₀)| ∨
        ε ≤ ‖Q.parameters v n K W - (Q₀.pop p K).θ‖}) :
    ∀ ε > (0 : ℝ), Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n =>
      matsLaw M (Width n) {W | ε ≤ |P.average .source n c f W - (companionCenter P c f σ₀).2| ∨
        ε ≤ ‖P.parameters .source n K W - (companionCenter P c f σ₀).1‖} := by
  classical
  intro ε hε s
  obtain ⟨B, hB, hbound⟩ := ht ε hε s
  refine ⟨B, hB, hbound.mono fun n hn => ?_⟩
  refine (measure_mono ?_).trans hn
  intro W hW
  let Q := (augmentedCompanion P σ₀).seeded (companionSeed (transposeScales P K n))
  let Q₀ := (augmentedCompanion P σ₀).seeded (companionSeed σ₀)
  let p := companionScales P σ₀ σ₀
  let v := companionConvention P (K := K) σ₀
  let y := Q.parameters v n K W
  let z := (Q₀.pop p K).θ
  have havg : Q.average v n c (companionTest P f σ₀) W = P.average .source n c f W := (hw n W).1
  have hparams : companionDecode y = P.parameters .source n K W := (hw n W).2
  have hcenter : Q₀.realLimit p c (companionTest P f σ₀) = (companionCenter P c f σ₀).2 :=
    congrArg Prod.snd hf
  have hθ : companionDecode z = (companionCenter P c f σ₀).1 := congrArg Prod.fst hf
  change ε ≤ |Q.average v n c (companionTest P f σ₀) W - Q₀.realLimit p c (companionTest P f σ₀)| ∨
    ε ≤ ‖y - z‖
  rcases hW with hW | hW
  · exact Or.inl (by rwa [havg, hcenter])
  · refine Or.inr (hW.trans ?_)
    rw [← hparams, ← hθ]
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
    intro j
    change ‖(y - z) (Fin.natAdd M j)‖ ≤ ‖y - z‖
    exact norm_le_pi_norm (y - z) (Fin.natAdd M j)

/-- Apply the seed extension at a companion boundary point before comparing centres. -/
lemma companion_local {R : ℝ} {σ₀ : Fin M → ℝ} (hs : σ₀ ∈ sigmaBox P K R)
    (h : CompanionHyp P c f σ₀) :
    ∀ ε > (0 : ℝ), Rate (comap (transposeScales P K) (𝓝 σ₀)) fun n =>
      matsLaw M (Width n) {W | ε ≤ |P.average .source n c f W - (companionCenter P c f σ₀).2| ∨
        ε ≤ ‖P.parameters .source n K W - (companionCenter P c f σ₀).1‖} := by
  exact companion_decode_tails P c f (companion_frozen P c f σ₀) (companion_compatible P c f σ₀)
    (vardim_initial_scalars (augmentedCompanion P σ₀) c (companionTest P f σ₀)
      (companion_initial P (K := K) σ₀) (companion_weight_limits P hs) h)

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
  have hd {k : ℕ} (u : Row k) : diagonal P σ σ u = u := by
    funext j
    simp [diagonal, (hσ (P.mat j)).ne']
  have hφ : (fun (k : ℕ) (x : Row k × ({j : Fin L // P.time j ≤ k} → ℝ)) =>
      P.φ k (diagonal P σ σ x.1, x.2)) = P.φ := by
    funext k x
    rw [hd]
  have hs : (fun j => match P.scalar j with
      | .map Φ => .map Φ
      | .moment ψ => .moment fun x => ψ (diagonal P σ σ x.1, x.2)) = P.scalar := by
    funext j
    cases P.scalar j <;> simp [hd]
  have hP : P.companion σ σ = P := by
    simp only [Program.companion, hφ, hs]
  have hp : companionScales P σ σ = sourceScales P σ := by
    unfold companionScales
    rw [show (fun k => if P.tr k = true ∧ σ (P.mat k) = 0 then 1 else (sourceScales P σ).σ k) =
        (sourceScales P σ).σ by
      funext k
      simp [(hσ (P.mat k)).ne']]
  have htest : (fun x : Row K × Row L => f (diagonal P σ σ x.1, x.2)) = f := by
    funext x
    rw [hd]
  simp only [companionCenter, hP, hp, htest]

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

/-- Convention I's transpose-scale coordinates and its normalized full ratio use the same population. -/
lemma conventionI_centers_eq_balanced (n : PosProfile C) :
    ∀ k ≤ K, P.pop (sourceScales P (transposeScales P K n)) k =
      P.pop (P.balanced (VardimRate.minimumRatios n.1)) k := by
  sorry

lemma conventionI_realLimit_eq_balanced (n : PosProfile C) :
    P.realLimit (sourceScales P (transposeScales P K n)) c f =
      P.realLimit (P.balanced (VardimRate.minimumRatios n.1)) c f := by
  unfold Program.realLimit
  rw [conventionI_centers_eq_balanced P n K le_rfl]

end TensorEngine.BorelFeedback.VarDim
