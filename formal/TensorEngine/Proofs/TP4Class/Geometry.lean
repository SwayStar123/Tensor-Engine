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

/-- The stable abc-parametrizations form a polyhedron [TP4:2502]. -/
theorem poly_convex : Convex ℝ (poly L) := by
  intro x hx y hy a b ha hb hab
  simp only [poly, Set.mem_setOf_eq] at hx hy
  obtain ⟨hxs, hxy, hxd⟩ := hx
  obtain ⟨hys, hyy, hyd⟩ := hy
  have mix_le {c u v : ℝ} (hu : c ≤ u) (hv : c ≤ v) : c ≤ a * u + b * v := by
    calc
      c = (a + b) * c := by rw [hab, one_mul]
      _ = a * c + b * c := add_mul a b c
      _ ≤ a * u + b * v :=
        add_le_add (mul_le_mul_of_nonneg_left hu ha) (mul_le_mul_of_nonneg_left hv hb)
  change 1 / 2 ≤ a * x.1 + b * y.1 ∧ 1 ≤ a * x.2.1 + b * y.2.1 ∧
    ∀ i : Fin L,
      0 ≤ (a * x.1 + b * y.1) + (a * x.2.2 i + b * y.2.2 i) ∧
      0 ≤ (a * x.2.1 + b * y.2.1) + (a * x.2.2 i + b * y.2.2 i) ∧
      1 ≤ 2 * (a * x.1 + b * y.1) + (a * x.2.2 i + b * y.2.2 i)
  refine ⟨mix_le hxs hys, mix_le hxy hyy, fun i => ?_⟩
  obtain ⟨hxsd, hxyd, hxinit⟩ := hxd i
  obtain ⟨hysd, hyyd, hyinit⟩ := hyd i
  exact ⟨by nlinarith only [mix_le hxsd hysd],
    by nlinarith only [mix_le hxyd hyyd], by nlinarith only [mix_le hxinit hyinit]⟩

/-- The polyhedron is full-dimensional, so its codimension-one faces are facets [TP4:2510]. -/
theorem poly_full_span : affineSpan ℝ (poly L) = ⊤ := by
  let c : Coord L := (2, 2, fun _ => 2)
  have hsub : Metric.ball c (1 / 4) ⊆ poly L := by
    intro q hq
    have hdist : dist q c < 1 / 4 := Metric.mem_ball.mp hq
    rw [Prod.dist_eq (x := q), max_lt_iff, Prod.dist_eq (x := q.2), max_lt_iff] at hdist
    obtain ⟨hsDist, hyDist, hdDist⟩ := hdist
    have lower {t : ℝ} (ht : dist t 2 < 1 / 4) : 7 / 4 < t := by
      rw [Real.dist_eq] at ht
      linarith only [(abs_lt.mp ht).1]
    have hs : (7 / 4 : ℝ) < q.1 := lower hsDist
    have hy : (7 / 4 : ℝ) < q.2.1 := lower hyDist
    have hd (i : Fin L) : (7 / 4 : ℝ) < q.2.2 i :=
      lower (lt_of_le_of_lt (dist_le_pi_dist q.2.2 c.2.2 i) hdDist)
    simp only [poly, Set.mem_setOf_eq]
    refine ⟨by linarith only [hs], by linarith only [hy], fun i => ?_⟩
    exact ⟨by linarith only [hs, hd i], by linarith only [hy, hd i],
      by linarith only [hs, hd i]⟩
  have hopen : IsOpen (Metric.ball c (1 / 4)) := Metric.isOpen_ball
  have hspan : affineSpan ℝ (Metric.ball c (1 / 4)) = ⊤ :=
    hopen.affineSpan_eq_top ⟨c, Metric.mem_ball_self (by norm_num)⟩
  apply top_unique
  calc
    ⊤ = affineSpan ℝ (Metric.ball c (1 / 4)) := hspan.symm
    _ ≤ affineSpan ℝ (poly L) := affineSpan_mono ℝ hsub

/-- Every individual nontrivial facet has an unbounded quotient coordinate [TP4:2506–2511]. -/
theorem nontrivial_facets_unbounded :
    ¬ Bornology.IsBounded (updateFacet L) ∧ ∀ i : Fin L, ¬ Bornology.IsBounded (initFacet i) := by
  have le_dist_zero (t : ℝ) : t ≤ dist t 0 := by
    rw [Real.dist_eq, sub_zero]
    exact le_abs_self t
  constructor
  · intro h
    obtain ⟨r, hr⟩ := (Metric.isBounded_iff_subset_closedBall (0 : Coord L)).mp h
    let q : Coord L := (2 + |r|, 1, fun _ => 2)
    have hs : (2 : ℝ) ≤ q.1 := by
      change 2 ≤ 2 + |r|
      linarith only [abs_nonneg r]
    have hq : q ∈ updateFacet L := by
      simp only [updateFacet, poly, Set.mem_setOf_eq]
      refine ⟨⟨by linarith only [hs], le_rfl, fun _ => ?_⟩, rfl⟩
      change 0 ≤ q.1 + 2 ∧ (0 : ℝ) ≤ 1 + 2 ∧ 1 ≤ 2 * q.1 + 2
      exact ⟨by linarith only [hs], by norm_num, by linarith only [hs]⟩
    have hbound : 2 + |r| ≤ r := calc
      2 + |r| = q.1 := rfl
      _ ≤ dist q.1 0 := le_dist_zero _
      _ ≤ dist q 0 := by
        rw [Prod.dist_eq (x := q)]
        exact le_max_left _ _
      _ ≤ r := Metric.mem_closedBall.mp (hr hq)
    linarith only [hbound, le_abs_self r]
  · intro i h
    obtain ⟨r, hr⟩ := (Metric.isBounded_iff_subset_closedBall (0 : Coord L)).mp h
    let d : Fin L → ℝ := fun j => if j = i then -(1 / 2) else 1
    let q : Coord L := (3 / 4, 2 + |r|, d)
    have hy : (2 : ℝ) ≤ q.2.1 := by
      change 2 ≤ 2 + |r|
      linarith only [abs_nonneg r]
    have hd (j : Fin L) : -(1 / 2 : ℝ) ≤ d j := by
      dsimp only [d]
      split <;> norm_num
    have hq : q ∈ initFacet i := by
      simp only [initFacet, poly, Set.mem_setOf_eq]
      refine ⟨⟨?_, by linarith only [hy], fun j => ?_⟩, ?_⟩
      · change (1 / 2 : ℝ) ≤ 3 / 4
        norm_num
      · change 0 ≤ 3 / 4 + d j ∧ 0 ≤ q.2.1 + d j ∧ 1 ≤ 2 * (3 / 4) + d j
        exact ⟨by linarith only [hd j], by linarith only [hy, hd j],
          by linarith only [hd j]⟩
      · change 2 * (3 / 4 : ℝ) + d i = 1
        norm_num [d]
    have hbound : 2 + |r| ≤ r := calc
      2 + |r| = q.2.1 := rfl
      _ ≤ dist q.2.1 0 := le_dist_zero _
      _ ≤ dist q.2 (0 : ℝ × (Fin L → ℝ)) := by
        rw [Prod.dist_eq (x := q.2)]
        exact le_max_left _ _
      _ ≤ dist q 0 := by
        rw [Prod.dist_eq (x := q)]
        exact le_max_right _ _
      _ ≤ r := Metric.mem_closedBall.mp (hr hq)
    linarith only [hbound, le_abs_self r]

/-- Unboundedness persists after quotienting out the shared SGD shift [TP4:2506–2508]. -/
theorem poly_unbounded : ¬ Bornology.IsBounded (poly L) := by
  intro h
  have hsub : updateFacet L ⊆ poly L := by
    intro q hq
    exact hq.1
  exact (nontrivial_facets_unbounded (L := L)).1 (h.subset hsub)

/-- A supporting plane with an open feasible patch is spanned by its exposed face. -/
private theorem exposed_slice_span {P U : Set (Coord L)} {p : Coord L}
    (f : Coord L →L[ℝ] ℝ) (hU : IsOpen U) (hpU : p ∈ U) (hp : f p = 1)
    (hbound : ∀ q ∈ P, 1 ≤ f q) (hpatch : ∀ q ∈ U, f q = 1 → q ∈ P) :
    IsExposed ℝ P {q ∈ P | f q = 1} ∧
      (affineSpan ℝ {q ∈ P | f q = 1} : Set (Coord L)) = {q | f q = 1} := by
  have hpP := hpatch p hpU hp
  refine ⟨?_, ?_⟩
  · intro _
    refine ⟨-f, Set.ext fun q => ?_⟩
    change (q ∈ P ∧ f q = 1) ↔ (q ∈ P ∧ ∀ y ∈ P, -(f y) ≤ -(f q))
    constructor
    · rintro ⟨hq, heq⟩
      refine ⟨hq, fun y hy => ?_⟩
      rw [heq]
      exact neg_le_neg (hbound y hy)
    · rintro ⟨hq, hmax⟩
      have h := hmax p hpP
      rw [hp] at h
      exact ⟨hq, le_antisymm (neg_le_neg_iff.mp h) (hbound q hq)⟩
  let A := affineSpan ℝ {q ∈ P | f q = 1}
  let H := (affineSpan ℝ ({1} : Set ℝ)).comap f.toLinearMap.toAffineMap
  have hH (q : Coord L) : q ∈ H ↔ f q = 1 := by
    change f q ∈ affineSpan ℝ ({1} : Set ℝ) ↔ f q = 1
    exact AffineSubspace.mem_affineSpan_singleton ℝ ℝ
  apply Subset.antisymm
  · have hle : A ≤ H := affineSpan_le.2 fun q hq => (hH q).2 hq.2
    exact fun q hq => (hH q).1 (hle hq)
  · intro q hq
    change f q = 1 at hq
    change q ∈ A
    let path : ℝ → Coord L := fun t => p + t • (q - p)
    have hcont : Continuous path := continuous_const.add (continuous_id.smul continuous_const)
    have hzero : (0 : ℝ) ∈ path ⁻¹' U := by
      change path 0 ∈ U
      simpa only [path, zero_smul, add_zero] using hpU
    obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp (hU.preimage hcont) 0 hzero
    let t : ℝ := ε / 2
    have ht : 0 < t := half_pos hε
    have htU : path t ∈ U := hball (by
      rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_nonneg ht.le]
      exact half_lt_self hε)
    have hpath : f (path t) = 1 := by
      simp only [path, map_add, f.map_smul, map_sub, hp, hq, sub_self, smul_zero, add_zero]
    have hpA : p ∈ A := subset_affineSpan ℝ _ ⟨hpP, hp⟩
    have htA : path t ∈ A := subset_affineSpan ℝ _ ⟨hpatch _ htU hpath, hpath⟩
    have hstep : path t - p = t • (q - p) := by
      dsimp only [path]
      abel
    have hd : path t - p ∈ A.direction := AffineSubspace.vsub_mem_direction htA hpA
    rw [hstep] at hd
    have hdiff : q - p ∈ A.direction := by
      simpa only [smul_smul, inv_mul_cancel₀ ht.ne', one_smul] using A.direction.smul_mem t⁻¹ hd
    have hqA : (q - p) + p ∈ A := AffineSubspace.vadd_mem_of_mem_direction hdiff hpA
    simpa only [sub_add_cancel] using hqA

/-- The maximal-update equality cuts a facet [TP4:711–713, thm:nontriviality]. -/
theorem update_facet_span :
    IsExposed ℝ (poly L) (updateFacet L) ∧
    (affineSpan ℝ (updateFacet L) : Set (Coord L)) = {q | q.2.1 = 1} := by
  let f : Coord L →L[ℝ] ℝ :=
    (ContinuousLinearMap.fst ℝ ℝ (Fin L → ℝ)).comp
      (ContinuousLinearMap.snd ℝ ℝ (ℝ × (Fin L → ℝ)))
  let p : Coord L := (2, 1, fun _ => 2)
  let U : Set (Coord L) := {q | 1 < q.1} ∩ ⋂ j : Fin L, {q | 0 < q.2.2 j}
  have hU : IsOpen U := by
    refine (isOpen_lt continuous_const continuous_fst).inter ?_
    exact isOpen_iInter_of_finite fun j =>
      isOpen_lt continuous_const ((continuous_apply j).comp (continuous_snd.comp continuous_snd))
  have hpU : p ∈ U := by
    simp only [U, mem_inter_iff, mem_iInter, mem_setOf_eq]
    exact ⟨by norm_num [p], fun _ => by norm_num [p]⟩
  refine exposed_slice_span (P := poly L) f hU hpU (show f p = 1 from rfl) (fun _ hq => hq.2.1) ?_
  intro q hqU hq
  change q.2.1 = 1 at hq
  simp only [U, mem_inter_iff, mem_iInter, mem_setOf_eq] at hqU
  obtain ⟨hs, hd⟩ := hqU
  refine ⟨by linarith only [hs], hq.ge, fun j => ?_⟩
  have hdj := hd j
  exact ⟨by linarith only [hs, hdj], by linarith only [hq, hdj], by linarith only [hs, hdj]⟩

/-- Fixing an attaining hidden layer gives a maximal-initialization facet [TP4:711–713, 2502–2513]. -/
theorem init_facet_span (i : Fin L) :
    IsExposed ℝ (poly L) (initFacet i) ∧
    (affineSpan ℝ (initFacet i) : Set (Coord L)) = {q | 2 * q.1 + q.2.2 i = 1} ∧
    initFacet i ≠ updateFacet L ∧ ∀ j : Fin L, j ≠ i → initFacet i ≠ initFacet j := by
  let f : Coord L →L[ℝ] ℝ :=
    (2 : ℝ) • ContinuousLinearMap.fst ℝ ℝ (ℝ × (Fin L → ℝ)) +
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin L => ℝ) i).comp
        ((ContinuousLinearMap.snd ℝ ℝ (Fin L → ℝ)).comp
          (ContinuousLinearMap.snd ℝ ℝ (ℝ × (Fin L → ℝ))))
  let p : Coord L := (3 / 4, 2, fun j => if j = i then -(1 / 2) else 1)
  let U : Set (Coord L) := {q | 1 / 2 < q.1} ∩ ({q | q.1 < 1} ∩
    ({q | 1 < q.2.1} ∩ ⋂ j : {j : Fin L // j ≠ i}, {q | 0 < q.2.2 j.1}))
  have hU : IsOpen U := by
    refine (isOpen_lt continuous_const continuous_fst).inter
      ((isOpen_lt continuous_fst continuous_const).inter
        ((isOpen_lt continuous_const (continuous_fst.comp continuous_snd)).inter ?_))
    exact isOpen_iInter_of_finite fun j =>
      isOpen_lt continuous_const ((continuous_apply j.1).comp (continuous_snd.comp continuous_snd))
  have hpU : p ∈ U := by
    simp only [U, mem_inter_iff, mem_iInter, mem_setOf_eq]
    exact ⟨by norm_num [p], by norm_num [p], by norm_num [p], fun j => by norm_num [p, j.2]⟩
  have hp : f p = 1 := by
    change 2 * p.1 + p.2.2 i = 1
    norm_num [p]
  have hpatch : ∀ q ∈ U, f q = 1 → q ∈ poly L := by
    intro q hqU hq
    change 2 * q.1 + q.2.2 i = 1 at hq
    simp only [U, mem_inter_iff, mem_iInter, mem_setOf_eq] at hqU
    obtain ⟨hs, hs', hy, hd⟩ := hqU
    refine ⟨hs.le, hy.le, fun j => ?_⟩
    by_cases hj : j = i
    · subst j
      exact ⟨by linarith only [hq, hs'], by linarith only [hq, hs', hy], hq.ge⟩
    · have hdj := hd ⟨j, hj⟩
      exact ⟨by linarith only [hs, hdj], by linarith only [hy, hdj], by linarith only [hs, hdj]⟩
  obtain ⟨hexp, hspan⟩ :=
    exposed_slice_span (P := poly L) f hU hpU hp (fun _ hq => (hq.2.2 i).2.2) hpatch
  have hpI : p ∈ initFacet i := ⟨hpatch p hpU hp, hp⟩
  refine ⟨hexp, hspan, ?_, ?_⟩
  · intro h
    have hupdate : p ∈ updateFacet L := h ▸ hpI
    have hy : p.2.1 = 1 := hupdate.2
    norm_num [p] at hy
  · intro j hj h
    have hinit : p ∈ initFacet j := h ▸ hpI
    have heq : 2 * p.1 + p.2.2 j = 1 := hinit.2
    norm_num [p, hj] at heq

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
    rcases hq with hu | hi
    · exact (ne_of_gt hy) hu.2
    · obtain ⟨i, hi⟩ := mem_iUnion.mp hi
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
