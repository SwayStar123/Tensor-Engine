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
  have hpoly : coords p ∈ poly L := ((pseudostable_iff_poly p).mp h).2
  have hupdate : p.ReadoutMaxUpdate ↔ coords p ∈ updateFacet L :=
    ⟨fun hu => ⟨hpoly, hu⟩, fun hu => hu.2⟩
  have hinit : p.ReadoutMaxInit ↔ ∃ i : Fin L, coords p ∈ initFacet i := by
    constructor
    · intro htight
      have ht : (coords p).1 + p.r = 1 := htight
      have hr : 0 ≤ p.r := h.2.1
      have hy : 1 ≤ (coords p).2.1 := h.2.2.1
      have hmin : (coords p).1 ≤ (coords p).2.1 := by linarith only [ht, hr, hy]
      obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
      change p.r = min (coords p).1 (coords p).2.1 + (coords p).2.2 i at hi
      rw [min_eq_left hmin] at hi
      refine ⟨i, hpoly, ?_⟩
      change 2 * (coords p).1 + (coords p).2.2 i = 1
      linarith only [ht, hi]
    · rintro ⟨i, hi⟩
      have hrow : 2 * (coords p).1 + (coords p).2.2 i = 1 := hi.2
      have hr : p.r ≤ min (coords p).1 (coords p).2.1 + (coords p).2.2 i :=
        Finset.inf'_le p.layerR (Finset.mem_univ i)
      have hmin : min (coords p).1 (coords p).2.1 ≤ (coords p).1 := min_le_left _ _
      have hlogit : 1 ≤ (coords p).1 + p.r := h.2.2.2
      change (coords p).1 + p.r = 1
      linarith only [hrow, hr, hmin, hlogit]
  refine ⟨hupdate, hinit, ?_⟩
  rw [ReadoutTight, hinit, hupdate, Set.mem_union, Set.mem_iUnion]
  exact or_comm

/-- The strict rows give an open neighborhood inside the stable polyhedron. -/
private theorem mem_interior_poly_of_strict (q : Coord L) (hs : 1 / 2 < q.1)
    (hy : 1 < q.2.1) (hd : ∀ i : Fin L,
      0 < q.1 + q.2.2 i ∧ 0 < q.2.1 + q.2.2 i ∧ 1 < 2 * q.1 + q.2.2 i) :
    q ∈ interior (poly L) := by
  let rows (i : Fin L) : Set (Coord L) :=
    {x | 0 < x.1 + x.2.2 i} ∩ ({x | 0 < x.2.1 + x.2.2 i} ∩ {x | 1 < 2 * x.1 + x.2.2 i})
  let strict : Set (Coord L) := {x | 1 / 2 < x.1} ∩ ({x | 1 < x.2.1} ∩ ⋂ i, rows i)
  have hsCont : Continuous (fun x : Coord L => x.1) := continuous_fst
  have hyCont : Continuous (fun x : Coord L => x.2.1) := continuous_fst.comp continuous_snd
  have hdCont (i : Fin L) : Continuous (fun x : Coord L => x.2.2 i) :=
    (continuous_apply i).comp (continuous_snd.comp continuous_snd)
  have hdouble : Continuous (fun x : Coord L => 2 * x.1) := continuous_const.mul hsCont
  have hrows (i : Fin L) : IsOpen (rows i) :=
    (isOpen_lt continuous_const (hsCont.add (hdCont i))).inter
      ((isOpen_lt continuous_const (hyCont.add (hdCont i))).inter
        (isOpen_lt continuous_const (hdouble.add (hdCont i))))
  have hopen : IsOpen strict :=
    (isOpen_lt continuous_const hsCont).inter
      ((isOpen_lt continuous_const hyCont).inter (isOpen_iInter_of_finite hrows))
  refine interior_maximal ?_ hopen ?_
  · intro x hx
    change 1 / 2 < x.1 ∧ 1 < x.2.1 ∧ x ∈ (⋂ i, rows i) at hx
    refine ⟨hx.1.le, hx.2.1.le, fun i => ?_⟩
    have hi : 0 < x.1 + x.2.2 i ∧ 0 < x.2.1 + x.2.2 i ∧ 1 < 2 * x.1 + x.2.2 i :=
      Set.mem_iInter.mp hx.2.2 i
    exact ⟨hi.1.le, hi.2.1.le, hi.2.2.le⟩
  · exact ⟨hs, hy, Set.mem_iInter.mpr (fun i => hd i)⟩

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
  intro u v w
  have hmid (q : Coord 2) (h : q.1 = 3 / 4 ∧ 1 < q.2.1 ∧ ∀ i : Fin 2, -(1 / 2) < q.2.2 i) :
      q ∈ interior (poly 2) ∧ q ∉ updateFacet 2 ∪ ⋃ i : Fin 2, initFacet i := by
    obtain ⟨hs, hy, hd⟩ := h
    have hrows (i : Fin 2) :
        0 < q.1 + q.2.2 i ∧ 0 < q.2.1 + q.2.2 i ∧ 1 < 2 * q.1 + q.2.2 i := by
      have hi := hd i
      exact ⟨by linarith only [hs, hi], by linarith only [hy, hi], by linarith only [hs, hi]⟩
    have hs' : 1 / 2 < q.1 := by
      rw [hs]
      norm_num
    refine ⟨mem_interior_poly_of_strict q hs' hy hrows, ?_⟩
    intro hq
    rcases Set.mem_union.mp hq with hu | hi
    · exact (ne_of_gt hy) hu.2
    · obtain ⟨i, hi⟩ := Set.mem_iUnion.mp hi
      exact (ne_of_gt (hrows i).2.2) hi.2
  have huw := hmid ((1 / 2 : ℝ) • (u + w)) (by
    norm_num [u, w, Fin.forall_fin_two, Pi.smul_apply, Pi.add_apply, smul_eq_mul])
  have hvw := hmid ((1 / 2 : ℝ) • (v + w)) (by
    norm_num [v, w, Fin.forall_fin_two, Pi.smul_apply, Pi.add_apply, smul_eq_mul])
  have huv := hmid ((1 / 2 : ℝ) • (u + v)) (by
    norm_num [u, v, Fin.forall_fin_two, Pi.smul_apply, Pi.add_apply, smul_eq_mul])
  refine ⟨?_, ?_, ?_, ?_, ?_, huw.1, hvw.1, huv.1, huv.2⟩
  · norm_num [initFacet, poly, u, Fin.forall_fin_two]
  · norm_num [initFacet, poly, v, Fin.forall_fin_two]
  · norm_num [updateFacet, poly, w, Fin.forall_fin_two]
  · intro hu
    have he : u.2.1 = 1 := hu.2
    norm_num [u] at he
  · intro hv
    have he : v.2.1 = 1 := hv.2
    norm_num [v] at he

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
