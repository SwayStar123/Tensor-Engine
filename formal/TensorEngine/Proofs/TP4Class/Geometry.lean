import TensorEngine.Proofs.TP4Class.Classification
import Mathlib.Analysis.Convex.Exposed
import Mathlib.Analysis.Normed.Affine.AddTorsorBases
import Mathlib.Topology.MetricSpace.Bounded

namespace TensorEngine.TP4Class

open AbcParam Set

noncomputable section

/-- Quotient coordinates (readout init, readout SGD cost, hidden SGD costs minus fan-in). -/
abbrev Coord (L : ℕ) := ℝ × ℝ × (Fin L → ℝ)

def coords {L : ℕ} (p : AbcParam L) : Coord L :=
  (p.initCost (Fin.last L), p.stepCost (Fin.last L), p.bodyCost)

/-- Linear half-spaces obtained by distributing both minima in def:r [MP:49–75]. -/
def poly (L : ℕ) : Set (Coord L) :=
  {q | 1 / 2 ≤ q.1 ∧ 1 ≤ q.2.1 ∧ ∀ i, 0 ≤ q.1 + q.2.2 i ∧
    0 ≤ q.2.1 + q.2.2 i ∧ 1 ≤ 2 * q.1 + q.2.2 i}

def updateFacet (L : ℕ) : Set (Coord L) := {q ∈ poly L | q.2.1 = 1}

def initFacet {L : ℕ} (i : Fin L) : Set (Coord L) := {q ∈ poly L | 2 * q.1 + q.2.2 i = 1}

def uniformEdge (L : ℕ) : Set (Coord L) :=
  {q ∈ updateFacet L | ∀ i : Fin L, q ∈ initFacet i}

variable {L : ℕ} [hL : NeZero L]

theorem pseudostable_iff_poly (p : AbcParam L) :
    p.Pseudostable ↔ (∀ i : Fin L, p.initCost i.castSucc = (1 - firstIndicator i) / 2) ∧
      coords p ∈ poly L := by
  let s : ℝ := p.initCost (Fin.last L)
  let y : ℝ := p.stepCost (Fin.last L)
  have hr (t : ℝ) : t ≤ p.r ↔ ∀ i : Fin L, t ≤ s + p.bodyCost i ∧ t ≤ y + p.bodyCost i := by
    unfold r
    rw [Finset.le_inf'_iff]
    constructor
    · intro h i
      have hi : t ≤ min s y + p.bodyCost i := h i (Finset.mem_univ i)
      exact ⟨by linarith only [hi, min_le_left s y], by linarith only [hi, min_le_right s y]⟩
    · intro h i _
      obtain ⟨hiS, hiY⟩ := h i
      have hm : t - p.bodyCost i ≤ min s y :=
        le_min (by linarith only [hiS]) (by linarith only [hiY])
      change t ≤ min s y + p.bodyCost i
      linarith only [hm]
  change ((∀ i : Fin L, p.initCost i.castSucc = (1 - firstIndicator i) / 2) ∧ 1 / 2 ≤ s) ∧
      0 ≤ p.r ∧ 1 ≤ y ∧ 1 ≤ s + p.r ↔
    (∀ i : Fin L, p.initCost i.castSucc = (1 - firstIndicator i) / 2) ∧
      1 / 2 ≤ s ∧ 1 ≤ y ∧ ∀ i : Fin L, 0 ≤ s + p.bodyCost i ∧
        0 ≤ y + p.bodyCost i ∧ 1 ≤ 2 * s + p.bodyCost i
  constructor
  · rintro ⟨⟨hinit, hs⟩, hbody, hy, hlogit⟩
    have hf : 1 - s ≤ p.r := by linarith only [hlogit]
    refine ⟨hinit, hs, hy, fun i => ?_⟩
    obtain ⟨hiS, hiY⟩ := (hr 0).mp hbody i
    have hiF := ((hr (1 - s)).mp hf i).1
    exact ⟨hiS, hiY, by linarith only [hiF]⟩
  · rintro ⟨hinit, hs, hy, hrows⟩
    have hbody : 0 ≤ p.r := (hr 0).mpr fun i => ⟨(hrows i).1, (hrows i).2.1⟩
    have hf : 1 - s ≤ p.r := (hr (1 - s)).mpr fun i => by
      obtain ⟨hiS, _, hiF⟩ := hrows i
      exact ⟨by linarith only [hiF], by linarith only [hiS, hy]⟩
    exact ⟨⟨hinit, hs⟩, hbody, hy, by linarith only [hf]⟩

/-- The stable polyhedron in App. G is taken modulo stmt:SGDsymmetry [TP4:2502–2505]. -/
theorem quotient_chart :
    (∀ p q : AbcParam L, p.Pseudostable → q.Pseudostable → (coords p = coords q ↔ SameOrbit p q)) ∧
    (∀ x ∈ poly L, ∃ p : AbcParam L, p.Pseudostable ∧ coords p = x) := by
  constructor
  · intro p q hp hq
    constructor
    · intro h
      have hinitP := ((pseudostable_iff_poly p).mp hp).1
      have hinitQ := ((pseudostable_iff_poly q).mp hq).1
      apply (sameOrbit_iff_costs p q).mpr
      constructor
      · funext j
        refine Fin.lastCases ?_ (fun i => ?_) j
        · exact congrArg (fun z : Coord L => z.1) h
        · exact (hinitP i).trans (hinitQ i).symm
      · funext j
        refine Fin.lastCases ?_ (fun i => ?_) j
        · exact congrArg (fun z : Coord L => z.2.1) h
        · have hd : p.bodyCost i = q.bodyCost i := congrArg (fun z : Coord L => z.2.2 i) h
          unfold bodyCost at hd
          linarith only [hd]
    · intro h
      obtain ⟨hinit, hstep⟩ := (sameOrbit_iff_costs p q).mp h
      have hbody : p.bodyCost = q.bodyCost := by
        funext i
        unfold bodyCost
        rw [hstep]
      unfold coords
      rw [hinit, hstep, hbody]
  · intro x hx
    let a : Fin (L + 1) → ℝ := Fin.lastCases (motive := fun _ => ℝ) (x.2.1 / 2)
      (fun i => (x.2.2 i + 1 - firstIndicator i) / 2)
    let b : Fin (L + 1) → ℝ := Fin.lastCases (motive := fun _ => ℝ) (x.1 - a (Fin.last L))
      (fun i => (1 - firstIndicator i) / 2 - a i.castSucc)
    let p : AbcParam L := ⟨a, b, 0⟩
    have hinit (i : Fin L) : p.initCost i.castSucc = (1 - firstIndicator i) / 2 := by
      simp only [initCost, p, b, Fin.lastCases_castSucc]
      linarith only []
    have hcoords : coords p = x := by
      apply Prod.ext
      · change p.initCost (Fin.last L) = x.1
        simp only [initCost, p, b, Fin.lastCases_last]
        linarith only []
      · apply Prod.ext
        · change p.stepCost (Fin.last L) = x.2.1
          simp only [stepCost, p, a, Fin.lastCases_last]
          linarith only []
        · change p.bodyCost = x.2.2
          funext i
          simp only [bodyCost, stepCost, p, a, Fin.lastCases_castSucc]
          linarith only []
    refine ⟨p, (pseudostable_iff_poly p).mpr ⟨hinit, ?_⟩, hcoords⟩
    rwa [hcoords]

theorem poly_convex : Convex ℝ (poly L) := by
  sorry

theorem poly_full_span : affineSpan ℝ (poly L) = ⊤ := by
  sorry

/-- Every individual nontrivial facet has an unbounded quotient coordinate [TP4:2506–2511]. -/
theorem nontrivial_facets_unbounded :
    ¬ Bornology.IsBounded (updateFacet L) ∧ ∀ i : Fin L, ¬ Bornology.IsBounded (initFacet i) := by
  sorry

/-- Unboundedness persists after quotienting out the shared SGD shift [TP4:2506–2508]. -/
theorem poly_unbounded : ¬ Bornology.IsBounded (poly L) := by
  intro h
  have hsub : updateFacet L ⊆ poly L := by
    intro q hq
    exact hq.1
  exact (nontrivial_facets_unbounded (L := L)).1 (h.subset hsub)

/-- The maximal-update equality cuts a facet [TP4:711–713, thm:nontriviality]. -/
theorem update_facet_span :
    IsExposed ℝ (poly L) (updateFacet L) ∧
    (affineSpan ℝ (updateFacet L) : Set (Coord L)) = {q | q.2.1 = 1} := by
  sorry

/-- Fixing an attaining hidden layer gives a maximal-initialization facet [TP4:711–713, 2502–2513]. -/
theorem init_facet_span (i : Fin L) :
    IsExposed ℝ (poly L) (initFacet i) ∧
    (affineSpan ℝ (initFacet i) : Set (Coord L)) = {q | 2 * q.1 + q.2.2 i = 1} ∧
    initFacet i ≠ updateFacet L ∧ ∀ j : Fin L, j ≠ i → initFacet i ≠ initFacet j := by
  sorry

/-- The two equality tests in thm:nontriviality give one update facet and L init facets [TP4:711–713]. -/
theorem nontrivial_facets {p : AbcParam L} (h : p.Pseudostable) :
    (p.ReadoutMaxUpdate ↔ coords p ∈ updateFacet L) ∧
    (p.ReadoutMaxInit ↔ ∃ i : Fin L, coords p ∈ initFacet i) ∧
    (p.ReadoutTight ↔ coords p ∈ updateFacet L ∪ ⋃ i : Fin L, initFacet i) := by
  sorry

/-- “the nontrivial parametrizations reside in two facets of the stable polyhedron.” [TP4:2510]. -/
theorem two_layer_init_boundary_counterexample :
    let u : Coord 2 := (3 / 4, 2, fun i => if i.val = 0 then -(1 / 2) else 0)
    let v : Coord 2 := (3 / 4, 2, fun i => if i.val = 1 then -(1 / 2) else 0)
    let w : Coord 2 := (3 / 4, 1, fun _ => 0)
    u ∈ initFacet (0 : Fin 2) ∧ v ∈ initFacet (1 : Fin 2) ∧ w ∈ updateFacet 2 ∧
      u ∉ updateFacet 2 ∧ v ∉ updateFacet 2 ∧
      (1 / 2 : ℝ) • (u + w) ∈ interior (poly 2) ∧
      (1 / 2 : ℝ) • (v + w) ∈ interior (poly 2) ∧
      (1 / 2 : ℝ) • (u + v) ∈ interior (poly 2) ∧
      (1 / 2 : ℝ) • (u + v) ∉ updateFacet 2 ∪ ⋃ i : Fin 2, initFacet i := by
  sorry

/-- Embed depth-one coordinates by repeating the hidden cost at every layer [TP4:2554–2556]. -/
def uniformLift (L : ℕ) : Coord 1 →ₗ[ℝ] Coord L where
  toFun q := (q.1, q.2.1, fun _ => q.2.2 0)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

include hL in
/-- This linear coordinate embedding identifies the full uniform slice and its readout faces [TP4:2554–2559]. -/
theorem uniform_slice :
    BijOn (uniformLift L) (poly 1) {q ∈ poly L | ∀ i j : Fin L, q.2.2 i = q.2.2 j} ∧
    ∀ q : Coord 1, (uniformLift L q ∈ poly L ↔ q ∈ poly 1) ∧
      (∀ i : Fin L, uniformLift L q ∈ initFacet i ↔ q ∈ initFacet (0 : Fin 1)) ∧
      (uniformLift L q ∈ updateFacet L ↔ q ∈ updateFacet 1) := by
  sorry

/-- The uniform-body test of prop:uniformupdate cuts out the constant hidden-coordinate slice [TP4:2520, 2554]. -/
theorem uniformBody_iff_constant (p : AbcParam L) :
    p.UniformBody ↔ ∀ i j : Fin L, (coords p).2.2 i = (coords p).2.2 j := by
  sorry

theorem uniform_coords (t : ℝ) :
    coords (uniform L t) = (1 - t, 1, fun _ => 2 * t - 1) := by
  sorry

include hL in
theorem edge_image :
    uniformEdge L = (fun t => coords (uniform L t)) '' Icc 0 (1 / 2) := by
  sorry

theorem edge_exposed : IsExposed ℝ (poly L) (uniformEdge L) := by
  sorry

include hL in
theorem uniform_segment :
    (fun t => coords (uniform L t)) '' Icc 0 (1 / 2) =
      segment ℝ (coords (muP L)) (coords (ntp L)) := by
  sorry

include hL in
/-- The UP family is an exposed edge between the two distinct vertices [TP4:2513, 2532–2553, thm:uniformparam]. -/
theorem uniform_exposed_edge :
    IsExposed ℝ (poly L) (segment ℝ (coords (muP L)) (coords (ntp L))) ∧
    uniformEdge L = segment ℝ (coords (muP L)) (coords (ntp L)) ∧
    coords (muP L) ≠ coords (ntp L) := by
  have he := (edge_image (L := L)).trans uniform_segment
  refine ⟨?_, he, ?_⟩
  · rw [← he]
    exact edge_exposed
  rw [← uniform_half (L := L), muP, uniform_coords, uniform_coords]
  intro h
  have hs := congrArg Prod.fst h
  norm_num at hs

include hL in
/-- Endpoints of the exposed edge are extreme in the full stable quotient [TP4:2513, thm:MUPvertex, thm:NTPvertex]. -/
theorem muP_ntp_vertices :
    coords (muP L) ∈ (poly L).extremePoints ℝ ∧ coords (ntp L) ∈ (poly L).extremePoints ℝ := by
  sorry

end
end TensorEngine.TP4Class
