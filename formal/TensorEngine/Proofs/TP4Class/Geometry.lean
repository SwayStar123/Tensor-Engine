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
  apply Set.ext
  intro q
  constructor
  · intro hq
    have hp : q ∈ poly L := hq.1.1
    have hy : q.2.1 = 1 := hq.1.2
    have hi (i : Fin L) : 2 * q.1 + q.2.2 i = 1 := (hq.2 i).2
    refine ⟨1 - q.1, ⟨?_, ?_⟩, ?_⟩
    · have hrow : 0 ≤ q.1 + q.2.2 (0 : Fin L) := (hp.2.2 (0 : Fin L)).1
      linarith only [hrow, hi (0 : Fin L)]
    · linarith only [hp.1]
    · change coords (uniform L (1 - q.1)) = q
      rw [uniform_coords]
      refine Prod.ext ?_ (Prod.ext ?_ ?_)
      · change 1 - (1 - q.1) = q.1
        ring
      · exact hy.symm
      · funext i
        change 2 * (1 - q.1) - 1 = q.2.2 i
        linarith only [hi i]
  · rintro ⟨t, ht, rfl⟩
    change coords (uniform L t) ∈ uniformEdge L
    rw [uniform_coords]
    have hp : (1 - t, 1, fun _ : Fin L => 2 * t - 1) ∈ poly L := by
      change 1 / 2 ≤ 1 - t ∧ (1 : ℝ) ≤ 1 ∧
        ∀ _ : Fin L, 0 ≤ (1 - t) + (2 * t - 1) ∧
          0 ≤ 1 + (2 * t - 1) ∧ 1 ≤ 2 * (1 - t) + (2 * t - 1)
      refine ⟨?_, le_rfl, fun _ => ⟨?_, ?_, ?_⟩⟩
      all_goals linarith only [ht.1, ht.2]
    refine ⟨⟨hp, rfl⟩, fun i => ⟨hp, ?_⟩⟩
    change 2 * (1 - t) + (2 * t - 1) = 1
    ring

open scoped BigOperators in
theorem edge_exposed : IsExposed ℝ (poly L) (uniformEdge L) := by
  rintro ⟨w, hw⟩
  let ℓ : Coord L →ₗ[ℝ] ℝ :=
    { toFun := fun q => -(q.2.1 + ∑ i : Fin L, (2 * q.1 + q.2.2 i))
      map_add' := by
        intro q r
        change -((q.2.1 + r.2.1) + ∑ i : Fin L,
          (2 * (q.1 + r.1) + (q.2.2 i + r.2.2 i))) =
          -(q.2.1 + ∑ i : Fin L, (2 * q.1 + q.2.2 i)) +
            -(r.2.1 + ∑ i : Fin L, (2 * r.1 + r.2.2 i))
        have hterm (i : Fin L) : 2 * (q.1 + r.1) + (q.2.2 i + r.2.2 i) =
            (2 * q.1 + q.2.2 i) + (2 * r.1 + r.2.2 i) := by ring
        simp only [hterm, Finset.sum_add_distrib]
        ring
      map_smul' := by
        intro a q
        change -(a * q.2.1 + ∑ i : Fin L, (2 * (a * q.1) + a * q.2.2 i)) =
          a * -(q.2.1 + ∑ i : Fin L, (2 * q.1 + q.2.2 i))
        have hterm (i : Fin L) : 2 * (a * q.1) + a * q.2.2 i =
            a * (2 * q.1 + q.2.2 i) := by ring
        simp only [hterm, ← Finset.mul_sum]
        ring }
  let f := LinearMap.toContinuousLinearMap ℓ
  have happly (q : Coord L) : f q = -(q.2.1 + ∑ i : Fin L, (2 * q.1 + q.2.2 i)) := rfl
  have hrow (q : Coord L) (hq : q ∈ poly L) (i : Fin L) : 1 ≤ 2 * q.1 + q.2.2 i :=
    (hq.2.2 i).2.2
  have hsum (q : Coord L) (hq : q ∈ poly L) :
      (∑ _i : Fin L, (1 : ℝ)) ≤ ∑ i : Fin L, (2 * q.1 + q.2.2 i) :=
    Finset.sum_le_sum fun i _ => hrow q hq i
  have hbound (q : Coord L) (hq : q ∈ poly L) : f q ≤ -(1 + ∑ _i : Fin L, (1 : ℝ)) := by
    rw [happly]
    exact neg_le_neg (add_le_add hq.2.1 (hsum q hq))
  have hvalue (q : Coord L) (hq : q ∈ uniformEdge L) :
      f q = -(1 + ∑ _i : Fin L, (1 : ℝ)) := by
    have hsum_eq : (∑ i : Fin L, (2 * q.1 + q.2.2 i)) = ∑ _i : Fin L, (1 : ℝ) :=
      Finset.sum_congr rfl fun i _ => (hq.2 i).2
    rw [happly, hq.1.2, hsum_eq]
  refine ⟨f, Set.ext fun q => ?_⟩
  constructor
  · intro hq
    exact ⟨hq.1.1, fun y hy => (hbound y hy).trans (hvalue q hq).ge⟩
  · rintro ⟨hq, hmax⟩
    have htop := hmax w hw.1.1
    rw [hvalue w hw, happly q] at htop
    refine ⟨⟨hq, ?_⟩, fun i => ⟨hq, ?_⟩⟩
    · linarith only [htop, hq.2.1, hsum q hq]
    · refine le_antisymm ?_ (hrow q hq i)
      by_contra! hi
      have hlt : (∑ _j : Fin L, (1 : ℝ)) < ∑ j : Fin L, (2 * q.1 + q.2.2 j) :=
        Finset.sum_lt_sum (fun j _ => hrow q hq j) ⟨i, Finset.mem_univ i, hi⟩
      linarith only [htop, hq.2.1, hlt]

include hL in
theorem uniform_segment :
    (fun t => coords (uniform L t)) '' Icc 0 (1 / 2) =
      segment ℝ (coords (muP L)) (coords (ntp L)) := by
  have hzero : coords (muP L) = (1 - 0, 1, fun _ : Fin L => 2 * 0 - 1) :=
    uniform_coords (L := L) 0
  have hhalf : coords (ntp L) = (1 - 1 / 2, 1, fun _ : Fin L => 2 * (1 / 2) - 1) := by
    rw [← uniform_half (L := L), uniform_coords]
  have hline (u : ℝ) :
      AffineMap.lineMap (coords (muP L)) (coords (ntp L)) u =
        coords (uniform L (u / 2)) := by
    rw [AffineMap.lineMap_apply_module, hzero, hhalf, uniform_coords]
    refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · change (1 - u) * (1 - 0) + u * (1 - 1 / 2) = 1 - u / 2
      ring
    · change (1 - u) * 1 + u * 1 = 1
      ring
    · funext i
      change (1 - u) * (2 * 0 - 1) + u * (2 * (1 / 2) - 1) = 2 * (u / 2) - 1
      ring
  rw [segment_eq_image_lineMap]
  apply Set.ext
  intro q
  constructor
  · rintro ⟨t, ht, rfl⟩
    refine ⟨2 * t, ⟨?_, ?_⟩, ?_⟩
    · linarith only [ht.1]
    · linarith only [ht.2]
    · change AffineMap.lineMap (coords (muP L)) (coords (ntp L)) (2 * t) =
        coords (uniform L t)
      rw [hline, show 2 * t / 2 = t by ring]
  · rintro ⟨u, hu, rfl⟩
    refine ⟨u / 2, ⟨?_, ?_⟩, (hline u).symm⟩
    · linarith only [hu.1]
    · linarith only [hu.2]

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
  have hedge := uniform_exposed_edge (L := L)
  have hsubset : (uniformEdge L).extremePoints ℝ ⊆ (poly L).extremePoints ℝ := by
    rw [hedge.2.1]
    exact hedge.1.isExtreme.extremePoints_subset_extremePoints
  have hendpoint (t : ℝ) (ht : t ∈ Icc 0 (1 / 2)) (hend : t = 0 ∨ t = 1 / 2) :
      coords (uniform L t) ∈ (uniformEdge L).extremePoints ℝ := by
    rw [edge_image (L := L), mem_extremePoints_iff_left]
    refine ⟨⟨t, ht, rfl⟩, ?_⟩
    rintro _ ⟨u, hu, rfl⟩ _ ⟨v, hv, rfl⟩ ⟨a, b, ha, hb, hab, h⟩
    have hfst : a * (1 - u) + b * (1 - v) = 1 - t := by
      change a • coords (uniform L u) + b • coords (uniform L v) =
        coords (uniform L t) at h
      rw [uniform_coords (L := L) u, uniform_coords (L := L) v,
        uniform_coords (L := L) t] at h
      exact congrArg (fun q : Coord L => q.1) h
    have hu_eq : u = t := by
      rcases hend with rfl | rfl
      · refine le_antisymm ?_ hu.1
        by_contra! hu_pos
        nlinarith only [hab, hfst, mul_pos ha hu_pos, mul_nonneg hb.le hv.1]
      · apply le_antisymm hu.2
        by_contra! hu_lt
        have hu_pos : 0 < a * (1 / 2 - u) := mul_pos ha (sub_pos.mpr hu_lt)
        have hv_nonneg : 0 ≤ b * (1 / 2 - v) := mul_nonneg hb.le (sub_nonneg.mpr hv.2)
        nlinarith only [hab, hfst, hu_pos, hv_nonneg]
    exact congrArg (fun s => coords (uniform L s)) hu_eq
  constructor
  · exact hsubset (hendpoint 0 ⟨le_rfl, by norm_num⟩ (Or.inl rfl))
  · rw [← uniform_half (L := L)]
    exact hsubset (hendpoint (1 / 2) ⟨by norm_num, le_rfl⟩ (Or.inr rfl))

end
end TensorEngine.TP4Class
