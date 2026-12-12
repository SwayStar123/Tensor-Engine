import TensorEngine.Proofs.BorelFeedback.VarDim.RankGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.ConstantBoxRigidity
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedGeometry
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
  refine ⟨fun _ _ => one_pos, fun _ _ _ _ _ => rfl, ?_, ?_⟩
  · intro k _
    refine tendsto_const_nhds.congr fun n => ?_
    simp only [gramScale, Program.edgeScales, Program.normalizer, Pi.one_apply, one_pow, mul_one]
    exact (div_self (Nat.cast_ne_zero.mpr (n.2 _).ne')).symm
  · intro k hk j hj h
    have hin : P.inputClass j = P.outputClass k := by
      obtain ⟨hm, ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 h
      cases hj' : P.tr j <;> cases hk' : P.tr k <;>
        simp_all [Program.inputClass, Program.outputClass]
    have he : P.edge k ∈ E := hE ⟨k, hk, ⟨j, hj, h⟩, rfl⟩
    have ht := (tendsto_pi_nhds.1 (tendsto_comap :
      Tendsto (edgeRatios E) (comap (edgeRatios E) (𝓝 g)) (𝓝 g))) (P.edge k)
    refine ht.congr fun n => ?_
    unfold edgeRatios
    rw [if_pos he]
    simp only [Program.edge, crossWeight,
      Program.normalizer, Program.edgeScales, Pi.one_apply, mul_one, hin]
    have ha : (0 : ℝ) < n.1 (P.inputClass k) := Nat.cast_pos.2 (n.2 _)
    have hb : (0 : ℝ) < n.1 (P.outputClass k) := Nat.cast_pos.2 (n.2 _)
    rw [Real.sqrt_div ha.le]
    symm
    calc
      _ = (√(n.1 (P.inputClass k) : ℝ) * √(n.1 (P.inputClass k) : ℝ)) /
          (√(n.1 (P.inputClass k) : ℝ) * √(n.1 (P.outputClass k) : ℝ)) := by
        rw [Real.mul_self_sqrt ha.le]
      _ = _ := by
        field_simp [(Real.sqrt_pos.2 ha).ne', (Real.sqrt_pos.2 hb).ne']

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

set_option maxHeartbeats 700000 in
/-- The two-tail comparison is restricted to overlaps; then take the maximum of finitely many constants. -/
lemma reordering_overlap {ι : Type*} [Fintype ι] (A : ι → Reordered P c f) (R : ℝ)
    (h : ∀ i, DirectedBoxRate (A i).program c (A i).test ((A i).program.steinEdges K) R) :
    ReorderingConclusion P c f A R := by
  classical
  let B (i : ι) := directedBox ((A i).program.steinEdges K) R
  let C' (i : ι) := reorderedCenter P c f (A i)
  let bad (ε : ℝ) (a : Row L × ℝ) (n : PosProfile C) : Set (Draw M n) :=
    {W | ε ≤ |P.average .input n c f W - a.2| ∨ ε ≤ ‖P.parameters .input n K W - a.1‖}
  have hnorm (e : Equiv.Perm (Fin L)) (x : Row L) : ‖x ∘ e‖ = ‖x‖ := by
    apply le_antisymm
    · exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => norm_le_pi_norm x (e j)
    · refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
      simpa only [Function.comp_apply, Equiv.apply_symm_apply] using norm_le_pi_norm (x ∘ e) (e.symm j)
  have hl (i : ι) (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
      ∃ D : ℝ≥0∞, D ≠ ⊤ ∧ ∀ n ∈ B i,
        matsLaw M (Width n) (bad ε (C' i n) n) ≤ D / (minDim n.1 : ℝ≥0∞)^s := by
    obtain ⟨D,hD,hD'⟩ := (h i).2 ε hε s
    refine ⟨D,hD,fun n hn => ?_⟩
    have hh := Filter.eventually_principal.1 hD' n hn
    let a := (A i).program
    let p := a.edgeScales (edgeRatios (a.steinEdges K) n)
    have he (W : Draw M n) :
        ‖P.parameters .input n K W - (C' i n).1‖ = ‖a.parameters .input n K W - (a.pop p K).θ‖ := by
      rw [← hnorm (A i).undoScalar (a.parameters .input n K W - (a.pop p K).θ)]
      congr 1
      funext j
      change P.parameters .input n K W j - (a.pop p K).θ ((A i).undoScalar j) =
        a.parameters .input n K W ((A i).undoScalar j) - (a.pop p K).θ ((A i).undoScalar j)
      exact congrArg (fun y => y - (a.pop p K).θ ((A i).undoScalar j)) ((A i).sameScalar n W j).symm
    have hb : bad ε (C' i n) n = {W | ε ≤ |a.average .input n c (A i).test W -
        a.realLimit p c (A i).test| ∨ ε ≤ ‖a.parameters .input n K W - (a.pop p K).θ‖} := by
      ext W
      change (ε ≤ |P.average .input n c f W - a.realLimit p c (A i).test| ∨
        ε ≤ ‖P.parameters .input n K W - (C' i n).1‖) ↔ _
      rw [he, ← (A i).sameAverage]
      rfl
    rw [hb]
    simp only [allDraws, Set.univ_inter, Function.comp_apply] at hh
    exact hh
  have hdil (i : ι) (m : ℕ) (n : PosProfile C) : C' i (dilateProfile m n) = C' i n := by
    simp only [C', reorderedCenter, edgeRatios_dilate]
  have heq (i j : ι) (n : PosProfile C) (hi : n ∈ B i) (hj : n ∈ B j) : C' i n = C' j n := by
    have hδ (δ : ℝ) (hδ : δ > 0) :
        ‖(C' i n).1 - (C' j n).1‖ < δ ∧ |(C' i n).2 - (C' j n).2| < δ := by
      obtain ⟨D,hD,hi'⟩ := hl i (δ/2) (half_pos hδ) 1
      obtain ⟨E,hE,hj'⟩ := hl j (δ/2) (half_pos hδ) 1
      obtain ⟨m,hm⟩ := ENNReal.exists_nat_gt (ENNReal.add_ne_top.2 ⟨hD,hE⟩)
      let N := dilateProfile m n
      have hNi := hi' N (directedBox_dilate m hi)
      have hNj := hj' N (directedBox_dilate m hj)
      dsimp only [N] at hNi hNj
      rw [hdil i, pow_one] at hNi
      rw [hdil j, pow_one] at hNj
      have hsum : D / (minDim N.1 : ℝ≥0∞) + E / (minDim N.1 : ℝ≥0∞) < 1 := by
        rw [← ENNReal.add_div, ENNReal.div_lt_iff
          (Or.inl (Nat.cast_ne_zero.2 (minDim_pos N.2).ne')) (Or.inl (by simp)), one_mul]
        exact hm.trans_le (by exact_mod_cast minDim_dilate_ge m n)
      have hx : ∃ W : Draw M N, W ∉ bad (δ/2) (C' i n) N ∧ W ∉ bad (δ/2) (C' j n) N := by
        by_contra hh
        push_neg at hh
        have hu : (Set.univ : Set (Draw M N)) ⊆ bad (δ/2) (C' i n) N ∪ bad (δ/2) (C' j n) N :=
          fun W _ => or_iff_not_imp_left.2 (hh W)
        have hb := ((measure_mono hu).trans (measure_union_le _ _)).trans (add_le_add hNi hNj)
        rw [measure_univ] at hb
        exact (not_lt_of_ge hb) hsum
      obtain ⟨W,hWi,hWj⟩ := hx
      simp only [bad, Set.mem_setOf_eq, not_or, not_le] at hWi hWj
      constructor
      · have htri := dist_triangle (C' i n).1 (P.parameters .input N K W) (C' j n).1
        simp only [dist_eq_norm] at htri
        rw [norm_sub_rev (C' i n).1 (P.parameters .input N K W)] at htri
        linarith [hWi.2, hWj.2]
      · have htri := abs_sub_le (C' i n).2 (P.average .input N c f W) (C' j n).2
        rw [abs_sub_comm (C' i n).2 (P.average .input N c f W)] at htri
        linarith [hWi.1, hWj.1]
    apply Prod.ext
    · by_contra hne
      have hn := norm_pos_iff.2 (sub_ne_zero.2 hne)
      exact (lt_irrefl _) (hδ _ hn).1
    · by_contra hne
      have hn := abs_pos.2 (sub_ne_zero.2 hne)
      exact (lt_irrefl _) (hδ _ hn).2
  let center (n : PosProfile C) : Row L × ℝ := if h : ∃ i, n ∈ B i then C' h.choose n else 0
  have hc (i : ι) (n : PosProfile C) (hn : n ∈ B i) : center n = C' i n := by
    have h : ∃ j, n ∈ B j := ⟨i,hn⟩
    rw [show center n = C' h.choose n from dif_pos h]
    exact heq _ _ n h.choose_spec hn
  refine ⟨heq,center,hc,fun ε hε s => ?_⟩
  choose D hD htail using fun i => hl i ε hε s
  refine ⟨∑ i, D i, ENNReal.sum_ne_top.2 (fun i _ => hD i), Filter.mem_principal.2 ?_⟩
  intro n hn
  obtain ⟨i,hi⟩ := Set.mem_iUnion.1 hn
  change matsLaw M (Width n) (bad ε (center n) n) ≤ _
  rw [hc i n hi]
  exact (htail i n hi).trans (ENNReal.div_le_div_right
    (Finset.single_le_sum (f := D) (fun i _ => bot_le) (Finset.mem_univ i)) _)

/-- Directed ratios track on arbitrary summable schedules and uniformly on polynomial lattices. -/
lemma directed_schedule_modes {E : Set (Edge C)} {R : ℝ} (h : DirectedBoxRate P c f E R) :
    BoxAS.{u} P .input c f (directedBox E R) (P.edgeScales ∘ edgeRatios E) (allDraws M) ∧
    LatticeAS.{u} P c f .input (directedBox E R) (P.edgeScales ∘ edgeRatios E) ∧
    (∀ n : ℕ → PosProfile C, (∀ j, n j ∈ directedBox E R) → Tendsto (fun j => minDim (n j).1) atTop atTop →
      InProbability P .input c f n (fun j => P.edgeScales (edgeRatios E (n j)))) := by
  refine ⟨box_as_of_tails.{u} P .input c f h.2, lattice_as_of_tails.{u} P c f h.2, ?_⟩
  intro n hn hm ε hε
  obtain ⟨D,hD,hd⟩ := h.2 ε hε 1
  have ht := ENNReal.Tendsto.const_div (ENNReal.tendsto_nat_nhds_top.comp hm) (Or.inr hD)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (show Tendsto (fun j => D / (minDim (n j).1 : ℝ≥0∞)) atTop (𝓝 0) by
      simpa only [Function.comp_apply, ENNReal.div_top] using ht) (fun _ => bot_le)
  intro j
  simpa only [allDraws, Set.univ_inter, Function.comp_apply, pow_one] using Filter.eventually_principal.1 hd (n j) (hn j)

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
  let E := P.steinEdges K
  let n₀ : PosProfile C := ⟨1,fun _ => Nat.zero_lt_one⟩
  let a := edgeRatios E n₀
  let μ := P.classLaw (P.edgeScales a) K c
  have geom := directed_geometry E R
  have ha : a ∈ gammaBox E R := geom.2.2.1 n₀ (unit_profile_directed E hR)
  have hBound (g : Row K → ℝ) (hm : Measurable g) (hg : ∃ B : ℝ, ∀ u, |g u| ≤ B) :
      DirectedBoxRate P c (g ∘ Prod.fst) E R := by
    exact directed_box P c (g ∘ Prod.fst) (R := R) (Subset.rfl) (fun x hx =>
      Or.inl (constant_bounded_exact (h x hx) c g hm hg))
  have hθ := (hBound (fun _ => 0) measurable_const ⟨0,fun _ => by simp⟩).1.1
  have hRigid := rigid_constant_on_connected P P.edgeScales geom.2.1 h hθ
  have hz : ZeroStable P .input c K (Filter.principal (directedBox E R)) μ := by
    refine zero_stable_cover (μ := fun x => P.classLaw (P.edgeScales x) K c) geom.1 geom.2.2.1
      (fun x hx => ((hRigid x hx a ha).1 K le_rfl |>.2 c).1) ?_
    intro x hx
    exact constant_local_zero (h x hx) (directed_active_limits P (Subset.rfl) x) le_rfl c
  exact ⟨hRigid,hz,relations_from_zero P .input c hz,
    gram_from_box P .input c P.edgeScales (edgeRatios E) ha geom.1 geom.2.2.1 hRigid hz hBound⟩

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
      ClassExchangeable P .input K ∧ DirectedModes.{u} P c f E R) ∧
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

/-- The Convention II op-norm budget only needs upper input/output ratios;
    the second normalization quotient is identically one. -/
lemma directed_RMSProfileBounds (g : Edge C → ℝ) :
    RMSProfileBounds P .input (comap (edgeRatios (P.allEdges K)) (𝓝 g)) K := by
  let B := 1+∑ e : Edge C, |g e|
  have hB : 0 ≤ B := by
    dsimp [B]
    positivity
  refine ⟨B^2,1,sq_nonneg _,zero_le_one,?_⟩
  have hT : Tendsto (edgeRatios (P.allEdges K))
      (comap (edgeRatios (P.allEdges K)) (𝓝 g)) (𝓝 g) := tendsto_comap
  have h₁ (e : Edge C) : ∀ᶠ n in comap (edgeRatios (P.allEdges K)) (𝓝 g),
      edgeRatios (P.allEdges K) n e < B := by
    have hlt : g e < B := by
      have h := Finset.single_le_sum (f := fun b : Edge C => |g b|) (fun b _ => abs_nonneg _) (mem_univ e)
      dsimp only [B]
      linarith [le_abs_self (g e)]
    exact (tendsto_order.1 (((continuous_apply e).continuousAt.tendsto).comp hT)).2 _ hlt
  filter_upwards [Filter.eventually_all.2 h₁] with n hn j hj
  have he : P.edge j ∈ P.allEdges K := ⟨j,hj,rfl⟩
  have hl := hn (P.edge j)
  rw [edgeRatios,ite_eq_left he] at hl
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hl.le 2
  rw [Real.sq_sqrt (by positivity)] at hsq
  have hpos : (n.1 (P.inputClass j) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (n.2 _).ne'
  exact ⟨hsq,by simp [Program.normalizer,hpos]⟩

/-- Local frozen coupling uses RMS-to-RMS operator bounds, allowing arbitrary fan-out expansion. -/
lemma directed_frozen_coupling {R : ℝ} {g : Edge C → ℝ}
    (hg : g ∈ gammaBox (P.allEdges K) R) (h : RankFreeHyp P (P.edgeScales g) K c f) :
    P.Tails (comap (edgeRatios (P.allEdges K)) (𝓝 g)) .input K c f (fun _ => P.edgeScales g) (allDraws M) := by
  have hs : ClassScales P (P.edgeScales g) := ⟨1,fun _ => one_ne_zero,rfl⟩
  have hE : P.steinEdges K ⊆ P.allEdges K := by
    rintro e ⟨j,hj,ha,rfl⟩
    exact ⟨j,hj,rfl⟩
  exact rankfree_coupling_tails h hs (directed_active_limits P hE g) (directed_RMSProfileBounds P g)

/-- P449 7.2: on all used edges only n_in / n_out is bounded (RMS-to-RMS transfer). -/
theorem vardim_directed_rankfree {R : ℝ}
    (h : ∀ g ∈ gammaBox (P.allEdges K) R, RankFreeHyp P (P.edgeScales g) K c f) :
    DirectedBoxRate P c f (P.allEdges K) R := by
  obtain ⟨hG, _, hmap, hdense⟩ := directed_geometry (P.allEdges K) R
  have hl := fun g hg => directed_frozen_coupling P c f hg (h g hg)
  have hc := centers_of_local P .input c f hdense hl
  exact ⟨hc, moving_of_local P .input c f (r := edgeRatios (P.allEdges K)) (p := P.edgeScales) hG hmap hc hl⟩

end TensorEngine.BorelFeedback.VarDim
