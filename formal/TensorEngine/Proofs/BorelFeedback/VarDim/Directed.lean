import TensorEngine.Proofs.BorelFeedback.VarDim.Modes
import TensorEngine.Proofs.BorelFeedback.VarDim.Generalizations

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- A directed window ratio is indexed by its input/output pair. -/
abbrev Edge (C : Type) := C × C

/-- The edge of an instruction, including same-width self-loops. -/
def Program.edge (k : ℕ) : Edge C := (P.inputClass k, P.outputClass k)

/-- Instructions with an earlier opposite-orientation use. -/
def Program.hasOpp (k : ℕ) : Prop := ∃ j < k, cls P.mat P.tr j = oppClass P.mat P.tr k

/-- The directed edges whose ratios enter the Stein corrections. -/
def Program.steinEdges (K : ℕ) : Set (Edge C) := {e | ∃ k < K, P.hasOpp k ∧ e = P.edge k}

/-- Every used input-to-output edge, for the RMS-to-RMS norm control. -/
def Program.allEdges (K : ℕ) : Set (Edge C) := {e | ∃ k < K, e = P.edge k}

/-- Profiles whose input-to-output width quotients are bounded on E. -/
def directedBox (E : Set (Edge C)) (R : ℝ) : Set (PosProfile C) :=
  {n | ∀ e ∈ E, (n.1 e.1 : ℝ) ≤ R * n.1 e.2}

/-- The square-root ratios; coordinates off E are fixed to zero. -/
def edgeRatios (E : Set (Edge C)) (n : PosProfile C) : Edge C → ℝ :=
  fun e => if e ∈ E then √((n.1 e.1 : ℝ) / n.1 e.2) else 0

/-- The compact closure of realizable directed ratios. -/
def gammaBox (E : Set (Edge C)) (R : ℝ) : Set (Edge C → ℝ) :=
  closure (edgeRatios E '' directedBox E R)

/-- Convention II has unit marginal scales and edge-based Stein factors. -/
def Program.edgeScales (g : Edge C → ℝ) : Scales := ⟨1, fun k => g (P.edge k)⟩

/-- The three local conclusions share a population at an arbitrary nonnegative ratio vector. -/
def DirectedLocal (E : Set (Edge C)) (g : Edge C → ℝ) : Prop :=
  let p := P.edgeScales g
  let F := comap (edgeRatios E) (𝓝 g)
  ((ExactHyp P p K c f ∨ HybridHyp P p K c f) →
    P.Tails F .input K c f (fun _ => p) (allDraws M)) ∧
  (RestrictedHyp P p K → P.zeroOsc p (P.classTest c f) →
    P.Tails F .input K c f (fun _ => p) (fun n => P.rankEvent p .input n K))

/-- Active-window normalization for Convention II; even a zero Stein factor is allowed. -/
lemma directed_active_limits {E : Set (Edge C)} (hE : P.steinEdges K ⊆ E) (g : Edge C → ℝ) :
    ActiveLimits P .input (P.edgeScales g) (comap (edgeRatios E) (𝓝 g)) K := by
  sorry

/-- The localized Convention-II theorem, with no restriction on the fan-out ratio at other edges. -/
lemma directed_local {E : Set (Edge C)} (hE : P.steinEdges K ⊆ E) (g : Edge C → ℝ) :
    DirectedLocal P c f E g := by
  have hl := directed_active_limits P hE g
  constructor
  · intro h
    have hh := h.elim comp_to_hybrid id
    obtain ⟨dead,b,he,hi,hf⟩ := hh
    exact active_master (q := .hybrid dead b) ⟨he,hi⟩ hl c hf
  · intro h hf
    exact active_master (q := .restricted) h hl c hf

/-- Scaling an integer profile keeps its edge ratios and yields arbitrarily large minimum width. -/
lemma directed_geometry (E : Set (Edge C)) (R : ℝ) :
    IsCompact (gammaBox E R) ∧ IsPreconnected (gammaBox E R) ∧
      (∀ n ∈ directedBox E R, edgeRatios E n ∈ gammaBox E R) ∧
    ∀ g ∈ gammaBox E R, ∀ U ∈ 𝓝 g, ∀ m : ℕ,
      ∃ n : PosProfile C, edgeRatios E n ∈ U ∧ m ≤ minDim n.1 := by
  sorry

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- The all-ones integer profile satisfies any directed bound R ≥ 1. -/
lemma unit_profile_directed (E : Set (Edge C)) {R : ℝ} (hR : 1 ≤ R) :
    (⟨1, fun _ => Nat.zero_lt_one⟩ : PosProfile C) ∈ directedBox E R := by
  intro e he
  simpa [directedBox] using hR

/-- T7(2a) population continuity and moving-centre tails. -/
def DirectedBoxRate (E : Set (Edge C)) (R : ℝ) : Prop :=
  CentersContinuous P (gammaBox E R) P.edgeScales c f ∧
    P.Tails (Filter.principal (directedBox E R)) .input K c f
      (P.edgeScales ∘ edgeRatios E) (allDraws M)

/-- Box assembly for the directed ratios from the localized theorem. -/
lemma directed_box {E : Set (Edge C)} {R : ℝ} (hE : P.steinEdges K ⊆ E)
    (h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f) :
    DirectedBoxRate P c f E R := by
  obtain ⟨hG, _, hmap, hdense⟩ := directed_geometry E R
  have hl := fun g hg => (directed_local P c f hE g).1 (h g hg)
  have hc := centers_of_local P .input c f hdense hl
  exact ⟨hc, moving_of_local P .input c f (r := edgeRatios E) (p := P.edgeScales) hG hmap hc hl⟩

/-- A reordered execution uses the same samples and observables after unpermuting G and scalar indices. -/
structure Reordered where
  program : Program C M L
  test : Row K × Row L → ℝ
  undoScalar : Equiv.Perm (Fin L)
  sameAverage : ∀ n W, program.average .input n c test W = P.average .input n c f W
  sameScalar : ∀ n W j, program.parameters .input n K W (undoScalar j) = P.parameters .input n K W j

/-- A finite family of causal reorderings encoded by their common execution and scalar relabelling. -/
def ReorderingUnion {ι : Type*} (A : ι → Reordered P c f) (R : ℝ) : Set (PosProfile C) :=
  ⋃ i, directedBox ((A i).program.steinEdges K) R

/-- Profile-level centre pair, after undoing the scalar relabelling. -/
def reorderedCenter (A : Reordered P c f) (n : PosProfile C) : Row L × ℝ :=
  let p := A.program.edgeScales (edgeRatios (A.program.steinEdges K) n)
  (fun j => (A.program.pop p K).θ (A.undoScalar j), A.program.realLimit p c A.test)

/-- Reordering centres and rates are stated only on the union and its pairwise overlaps. -/
def ReorderingConclusion {ι : Type*} (A : ι → Reordered P c f) (R : ℝ) : Prop :=
    (∀ i j n, n ∈ directedBox ((A i).program.steinEdges K) R →
      n ∈ directedBox ((A j).program.steinEdges K) R →
      reorderedCenter P c f (A i) n = reorderedCenter P c f (A j) n) ∧
    ∃ center : PosProfile C → Row L × ℝ,
      (∀ i n, n ∈ directedBox ((A i).program.steinEdges K) R → center n = reorderedCenter P c f (A i) n) ∧
      ∀ ε > (0 : ℝ), Rate (Filter.principal (ReorderingUnion P c f A R)) (fun n =>
        matsLaw M (Width n) {W | ε ≤ |P.average .input n c f W - (center n).2| ∨
          ε ≤ ‖P.parameters .input n K W - (center n).1‖})

/-- The two-tail comparison is restricted to overlaps; then take the maximum of finitely many constants. -/
lemma reordering_overlap {ι : Type*} [Fintype ι] (A : ι → Reordered P c f) (R : ℝ)
    (h : ∀ i, DirectedBoxRate (A i).program c (A i).test ((A i).program.steinEdges K) R) :
    ReorderingConclusion P c f A R := by
  sorry

/-- Directed ratios track on arbitrary summable schedules and uniformly on polynomial lattices. -/
lemma directed_schedule_modes {E : Set (Edge C)} {R : ℝ} (h : DirectedBoxRate P c f E R) :
    BoxAS.{u} P .input c f (directedBox E R) (P.edgeScales ∘ edgeRatios E) (allDraws M) ∧
    LatticeAS.{u} P c f .input (directedBox E R) (P.edgeScales ∘ edgeRatios E) ∧
    (∀ n : ℕ → PosProfile C, (∀ j, n j ∈ directedBox E R) → Tendsto (fun j => minDim (n j).1) atTop atTop →
      InProbability P .input c f n (fun j => P.edgeScales (edgeRatios E (n j)))) := by
  sorry

/-- Distinct-row product tests track the independent moving law, uniformly over distinct index selections. -/
def DirectedProductTracking (E : Set (Edge C)) (R : ℝ) (K : ℕ) : Prop :=
  ∀ (d : C → ℕ) (g₀ : Row L → ℝ) (g : ∀ b, Fin (d b) → Row K → ℝ),
    Continuous g₀ → (∃ B : ℝ, ∀ t, |g₀ t| ≤ B) →
    (∀ b i, Continuous (g b i)) → (∃ B : ℝ, ∀ b i u, |g b i u| ≤ B) →
    ∀ ε > (0 : ℝ),
    ∀ᶠ n : PosProfile C in comap (fun n : PosProfile C => minDim n.1) atTop ⊓
        Filter.principal (directedBox E R),
      ∀ idx : ∀ b, Fin (d b) → Fin (n.1 b), (∀ b, Function.Injective (idx b)) →
        let p := P.edgeScales (edgeRatios E n)
        |(∫ W, let z := jointRows P .input (K := K) n W
          g₀ z.2 * ∏ b, ∏ i, g b i (z.1 b (idx b i)) ∂matsLaw M (Width n)) -
          g₀ (P.pop p K).θ * ∏ b, ∏ i, ∫ u, g b i u ∂P.classLaw p K b| < ε

/-- Conditional tracking with one draw and one sub-sigma algebra per profile. -/
def LatticeConditional (E : Set (Edge C)) (R D : ℝ) : Prop :=
  ∀ {Ω : Type u} [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (W : ∀ n : PosProfile C, Ω → Draw M n) (A : PosProfile C → MeasurableSpace Ω),
    (∀ n, Measurable (W n)) → (∀ n, μ.map (W n) = matsLaw M (Width n)) → (∀ n, A n ≤ m) →
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ b : ℕ,
      ∀ n ∈ directedBox E R ∩ lattice D, b ≤ minDim n.1 →
      |(μ[(fun w => P.average .input n c f (W n w)) | A n]) ω -
        P.realLimit (P.edgeScales (edgeRatios E n)) c f| < ε

/-- Bounded and globally polynomial mode conclusions with their separate directed domains. -/
def DirectedModes (E : Set (Edge C)) (R : ℝ) : Prop :=
    DirectedProductTracking P E R K ∧
    (TestBounded f → MarginalModes P .input c f
      (comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal (directedBox E R)) id
      (P.edgeScales ∘ edgeRatios E)) ∧
    (P.globalPoly K → GlobalPoly f → ∀ D ≥ (1 : ℝ),
      EnvelopeMoments P .input c (K := K) (fun n : ↥(directedBox E R ∩ lattice D) => n.val) ∧
      MarginalModes P .input c f (comap (fun n : PosProfile C => minDim n.1) atTop ⊓
        Filter.principal (directedBox E R ∩ lattice D)) id (P.edgeScales ∘ edgeRatios E) ∧
      LatticeConditional.{u} P c f E R D)

/-- Directed-box bounded modes hold on the full box, unbounded moments only on polynomial lattices. -/
lemma directed_bounded_polynomial_modes {E : Set (Edge C)} {R : ℝ}
    (h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f)
    (ht : DirectedBoxRate P c f E R) : DirectedModes.{u} P c f E R := by
  sorry

/-- The constant branch's common null sets, exact relations and Gram kernels. -/
def DirectedRigidity (R : ℝ) : Prop :=
  let E := P.steinEdges K
  let μ := P.classLaw (P.edgeScales (edgeRatios E ⟨1, fun _ => Nat.zero_lt_one⟩)) K c
  Rigid P (gammaBox E R) P.edgeScales K ∧
  ZeroStable P .input c K (Filter.principal (directedBox E R)) μ ∧
  RelationsStable P .input c K (Filter.principal (directedBox E R)) μ ∧
  GramStable P .input c K (Filter.principal (directedBox E R)) μ

/-- The constant branch gives directed rigidity and uniform null-set avoidance, including boundary ratios. -/
lemma directed_constant_rigidity {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ g ∈ gammaBox (P.steinEdges K) R, ConstantHyp P (P.edgeScales g) K) :
    DirectedRigidity (K := K) P c R := by
  sorry

/-- P449 7.1: local and box sufficiency; reorderings are encoded by common execution and agree only on overlaps. -/
theorem vardim_directed_feedback {R : ℝ} (hR : 1 ≤ R) :
    (∀ g : Edge C → ℝ, (∀ e, 0 ≤ g e) → DirectedLocal P c f (P.steinEdges K) g) ∧
    let E := P.steinEdges K
    (∀ _h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f,
      DirectedBoxRate P c f E R ∧
      BoxAS.{u} P .input c f (directedBox E R) (P.edgeScales ∘ edgeRatios E) (allDraws M) ∧
      LatticeAS.{u} P c f .input (directedBox E R) (P.edgeScales ∘ edgeRatios E) ∧
      (∀ n : ℕ → PosProfile C, (∀ j, n j ∈ directedBox E R) → Tendsto (fun j => minDim (n j).1) atTop atTop →
        InProbability P .input c f n (fun j => P.edgeScales (edgeRatios E (n j)))) ∧
      Exchangeable P .input K ∧ DirectedModes.{u} P c f E R) ∧
    (∀ {ι : Type*} [Fintype ι] (A : ι → Reordered P c f),
      (∀ i g, g ∈ gammaBox ((A i).program.steinEdges K) R →
        ExactHyp (A i).program ((A i).program.edgeScales g) K c (A i).test ∨
        HybridHyp (A i).program ((A i).program.edgeScales g) K c (A i).test) →
      ReorderingConclusion P c f A R) ∧
    ((∀ g ∈ gammaBox E R, ConstantHyp P (P.edgeScales g) K) → DirectedRigidity (K := K) P c R) ∧
    (OneOrientation P K → CtrlHyp P c f unitScales →
      P.Tails ⊤ .input K c f (fun _ => unitScales) (allDraws M)) := by
  refine ⟨fun g _ => directed_local P c f (Subset.rfl) g, ?_, ?_, ?_, ?_⟩
  · intro h
    have ht := directed_box P c f (Subset.rfl) h
    have hm := directed_schedule_modes P c f ht
    let n : PosProfile C := ⟨1, fun _ => Nat.zero_lt_one⟩
    have hn := (directed_geometry (P.steinEdges K) R).2.2.1 n (unit_profile_directed _ hR)
    have hj := hybrid_joint_borel P c f ((h _ hn).elim comp_to_hybrid id)
    exact ⟨ht, hm.1, hm.2.1, hm.2.2, class_exchangeable P .input K hj,
      directed_bounded_polynomial_modes P c f h ht⟩
  · intro ι _ A h
    exact reordering_overlap P c f A R
      (fun i => directed_box (A i).program c (A i).test (Subset.rfl) (h i))
  · exact directed_constant_rigidity P c hR
  · intro ho hc
    exact (controlled_window_rate P c f (v := .input) hc ho (fun _ _ => rfl)).2

/-- Local frozen coupling uses RMS-to-RMS operator bounds, allowing arbitrary fan-out expansion. -/
lemma directed_frozen_coupling {R : ℝ} {g : Edge C → ℝ}
    (hg : g ∈ gammaBox (P.allEdges K) R) (h : RankFreeHyp P (P.edgeScales g) K c f) :
    P.Tails (comap (edgeRatios (P.allEdges K)) (𝓝 g)) .input K c f (fun _ => P.edgeScales g) (allDraws M) := by
  sorry

/-- P449 7.2: on all used edges only n_in / n_out is bounded (RMS-to-RMS transfer). -/
theorem vardim_directed_rankfree {R : ℝ}
    (h : ∀ g ∈ gammaBox (P.allEdges K) R, RankFreeHyp P (P.edgeScales g) K c f) :
    DirectedBoxRate P c f (P.allEdges K) R := by
  obtain ⟨hG, _, hmap, hdense⟩ := directed_geometry (P.allEdges K) R
  have hl := fun g hg => directed_frozen_coupling P c f hg (h g hg)
  have hc := centers_of_local P .input c f hdense hl
  exact ⟨hc, moving_of_local P .input c f (r := edgeRatios (P.allEdges K)) (p := P.edgeScales) hG hmap hc hl⟩

end TensorEngine.BorelFeedback.VarDim
