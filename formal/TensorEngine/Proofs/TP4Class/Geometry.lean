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
  sorry

/-- The stable polyhedron in App. G is taken modulo stmt:SGDsymmetry [TP4:2502–2505]. -/
theorem quotient_chart :
    (∀ p q : AbcParam L, p.Pseudostable → q.Pseudostable → (coords p = coords q ↔ SameOrbit p q)) ∧
    (∀ x ∈ poly L, ∃ p : AbcParam L, p.Pseudostable ∧ coords p = x) := by
  sorry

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
  let i₀ : Fin L := 0
  let restrict (x : Coord L) : Coord 1 := (x.1, x.2.1, fun _ => x.2.2 i₀)
  have leftInverse : Function.LeftInverse restrict (uniformLift L) := by
    intro q
    refine Prod.ext rfl (Prod.ext rfl ?_)
    funext j
    exact congrArg q.2.2 (Fin.eq_zero j).symm
  have lift_mem (q : Coord 1) : uniformLift L q ∈ poly L ↔ q ∈ poly 1 := by
    constructor
    · rintro ⟨hs, hy, hd⟩
      refine ⟨hs, hy, fun j => ?_⟩
      rw [Fin.eq_zero j]
      exact hd i₀
    · rintro ⟨hs, hy, hd⟩
      exact ⟨hs, hy, fun _ => hd 0⟩
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
  · intro q hq
    exact ⟨(lift_mem q).2 hq, fun _ _ => rfl⟩
  · intro q _ q' _ h
    exact leftInverse.injective h
  · intro x hx
    have hlift : uniformLift L (restrict x) = x := by
      refine Prod.ext rfl (Prod.ext rfl ?_)
      funext i
      exact hx.2 i₀ i
    refine ⟨restrict x, (lift_mem (restrict x)).1 ?_, hlift⟩
    rw [hlift]
    exact hx.1
  · intro q
    refine ⟨lift_mem q, ?_, ?_⟩
    · intro i
      change (uniformLift L q ∈ poly L ∧ 2 * q.1 + q.2.2 0 = 1) ↔
        (q ∈ poly 1 ∧ 2 * q.1 + q.2.2 0 = 1)
      rw [lift_mem q]
    · change (uniformLift L q ∈ poly L ∧ q.2.1 = 1) ↔
        (q ∈ poly 1 ∧ q.2.1 = 1)
      rw [lift_mem q]

/-- The uniform-body test of prop:uniformupdate cuts out the constant hidden-coordinate slice [TP4:2520, 2554]. -/
theorem uniformBody_iff_constant (p : AbcParam L) :
    p.UniformBody ↔ ∀ i j : Fin L, (coords p).2.2 i = (coords p).2.2 j := by
  change p.UniformBody ↔ ∀ i j : Fin L, p.bodyCost i = p.bodyCost j
  constructor
  · intro h i j
    have hij : p.layerR i = p.layerR j := (h i).trans (h j).symm
    unfold layerR at hij
    exact add_left_cancel hij
  · intro h
    obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
    intro i
    calc
      p.layerR i = p.layerR j := by
        unfold layerR
        rw [h i j]
      _ = p.r := hj.symm

theorem uniform_coords (t : ℝ) :
    coords (uniform L t) = (1 - t, 1, fun _ => 2 * t - 1) := by
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · change (uniform L t).initCost (Fin.last L) = 1 - t
    simp only [initCost, uniform, Fin.lastCases_last]
    ring
  · change (uniform L t).stepCost (Fin.last L) = 1
    norm_num [stepCost, uniform, Fin.lastCases_last]
  · funext i
    change (uniform L t).bodyCost i = 2 * t - 1
    simp only [bodyCost, stepCost, uniform, Fin.lastCases_castSucc]
    ring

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
