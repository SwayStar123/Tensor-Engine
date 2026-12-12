import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses
import Mathlib.Topology.Algebra.Order.Archimedean

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L : ℕ}
variable (P : Program C M L)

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

/-- Multiply all widths by the same positive integer without changing any edge ratio. -/
def dilateProfile (j : ℕ) (n : PosProfile C) : PosProfile C :=
  ⟨fun b => (j+1)*n.1 b, fun b => Nat.mul_pos (Nat.succ_pos _) (n.2 b)⟩

lemma edgeRatios_dilate (E : Set (Edge C)) (j : ℕ) (n : PosProfile C) :
    edgeRatios E (dilateProfile j n) = edgeRatios E n := by
  funext e
  by_cases h : e ∈ E
  · simp only [edgeRatios, h, ite_true, dilateProfile, Nat.cast_mul]
    rw [mul_div_mul_left _ _ (Nat.cast_ne_zero.mpr (Nat.succ_ne_zero j))]
  · simp [edgeRatios, h]

lemma directedBox_dilate {E : Set (Edge C)} {R : ℝ} (j : ℕ) {n : PosProfile C}
    (hn : n ∈ directedBox E R) : dilateProfile j n ∈ directedBox E R := by
  intro e he
  change (↑((j+1)*n.1 e.1) : ℝ) ≤ R * ↑((j+1)*n.1 e.2)
  push_cast
  have hn' : (n.1 e.1 : ℝ) ≤ R * n.1 e.2 := hn e he
  convert mul_le_mul_of_nonneg_left hn' (show (0 : ℝ) ≤ (j : ℝ)+1 by positivity) using 1 <;> ring

lemma minDim_dilate_ge (j : ℕ) (n : PosProfile C) : j ≤ minDim (dilateProfile j n).1 := by
  unfold minDim
  exact (Finset.le_inf'_iff _ _).2 fun b _ =>
    (Nat.le_succ j).trans (Nat.le_mul_of_pos_right _ (n.2 b))

/-- A nonnegative real combination traces a continuous curve of directed ratios. -/
private def ratioCurve (E : Set (Edge C)) (n m : PosProfile C) (t : ℝ) (e : Edge C) : ℝ :=
  if e ∈ E then √(((n.1 e.1 : ℝ) + |t| * m.1 e.1) / ((n.1 e.2 : ℝ) + |t| * m.1 e.2)) else 0

private lemma continuous_ratioCurve (E : Set (Edge C)) (n m : PosProfile C) :
    Continuous (ratioCurve E n m) := by
  refine continuous_pi fun e => ?_
  by_cases he : e ∈ E
  · simp only [ratioCurve, if_pos he]
    apply Real.continuous_sqrt.comp
    apply Continuous.div (by fun_prop) (by fun_prop)
    intro t
    exact (add_pos_of_pos_of_nonneg (Nat.cast_pos.2 (n.2 _))
      (mul_nonneg (abs_nonneg _) (Nat.cast_nonneg _))).ne'
  · simpa only [ratioCurve, if_neg he] using (continuous_const : Continuous fun _ : ℝ => (0 : ℝ))

private lemma ratioCurve_zero (E : Set (Edge C)) (n m : PosProfile C) :
    ratioCurve E n m 0 = edgeRatios E n := by
  funext e
  simp [ratioCurve, edgeRatios]

private lemma ratioCurve_swap (E : Set (Edge C)) (n m : PosProfile C) :
    ratioCurve E n m 1 = ratioCurve E m n 1 := by
  funext e
  simp [ratioCurve, add_comm]

/-- At a rational coefficient, clearing a positive denominator realizes the mixed profile. -/
private lemma ratioCurve_rat {E : Set (Edge C)} {R : ℝ} {n m : PosProfile C}
    (hn : n ∈ directedBox E R) (hm : m ∈ directedBox E R) (q : ℚ) :
    ratioCurve E n m (q : ℝ) ∈ edgeRatios E '' directedBox E R := by
  let q' := |q|
  let a := q'.den
  let b := q'.num.toNat
  have ha : 0 < a := Rat.den_pos q'
  have hq : |(q : ℝ)| = (b : ℝ) / (a : ℝ) := by
    rw [← Rat.cast_abs, Rat.cast_def]
    have hb : 0 ≤ q'.num := Rat.num_nonneg.2 (abs_nonneg q)
    have hbi : (b : ℤ) = q'.num := Int.toNat_of_nonneg hb
    have hbr : (b : ℝ) = (q'.num : ℝ) := by exact_mod_cast hbi
    change (q'.num : ℝ) / a = (b : ℝ) / a
    rw [hbr]
  let nm : PosProfile C :=
    ⟨fun c => a * n.1 c + b * m.1 c, fun c => Nat.add_pos_left (Nat.mul_pos ha (n.2 c)) _⟩
  refine ⟨nm, ?_, ?_⟩
  · intro e he
    change (↑(a * n.1 e.1 + b * m.1 e.1) : ℝ) ≤ R * ↑(a * n.1 e.2 + b * m.1 e.2)
    push_cast
    nlinarith [mul_le_mul_of_nonneg_left (hn e he) (Nat.cast_nonneg (α := ℝ) a),
      mul_le_mul_of_nonneg_left (hm e he) (Nat.cast_nonneg (α := ℝ) b)]
  · funext e
    by_cases he : e ∈ E
    · simp only [ratioCurve, edgeRatios, he, if_true, nm, Nat.cast_add, Nat.cast_mul, hq]
      congr 1
      have han : (a : ℝ) ≠ 0 := Nat.cast_ne_zero.2 ha.ne'
      have hD' : (0 : ℝ) < (a : ℝ) * n.1 e.2 + (b : ℝ) * m.1 e.2 :=
        add_pos_of_pos_of_nonneg (mul_pos (Nat.cast_pos.2 ha) (Nat.cast_pos.2 (n.2 _))) (by positivity)
      have hD'' : (0 : ℝ) < (n.1 e.2 : ℝ) + (b : ℝ) / (a : ℝ) * m.1 e.2 :=
        add_pos_of_pos_of_nonneg (Nat.cast_pos.2 (n.2 _)) (by positivity)
      field_simp [han, hD'.ne', hD''.ne']
      <;> ring
    · simp [ratioCurve, edgeRatios, he]

/-- The image closure is connected via the curves from an anchored profile through sums of profiles. -/
lemma gammaBox_preconnected (E : Set (Edge C)) (R : ℝ) :
    IsPreconnected (gammaBox E R) := by
  by_cases hB : (directedBox E R).Nonempty
  · obtain ⟨m,hm⟩ := hB
    let A (n : directedBox E R) := range (ratioCurve E m n.val) ∪ range (ratioCurve E n.val m)
    have hA (n : directedBox E R) : IsPreconnected (A n) := by
      exact IsPreconnected.union (ratioCurve E m n.val 1) ⟨1,rfl⟩ ⟨1,(ratioCurve_swap E _ _).symm⟩
        (isPreconnected_range (continuous_ratioCurve E _ _)) (isPreconnected_range (continuous_ratioCurve E _ _))
    have hU : IsPreconnected (⋃ n, A n) := isPreconnected_iUnion
      ⟨edgeRatios E m, Set.mem_iInter.2 (fun n => Or.inl ⟨0,ratioCurve_zero E _ _⟩)⟩ hA
    have hsub {n m : PosProfile C} (hn : n ∈ directedBox E R) (hm : m ∈ directedBox E R) :
        range (ratioCurve E n m) ⊆ gammaBox E R := by
      have hc : IsClosed ((ratioCurve E n m) ⁻¹' gammaBox E R) :=
        isClosed_closure.preimage (continuous_ratioCurve E _ _)
      have hd : range (fun q : ℚ => (q : ℝ)) ⊆ (ratioCurve E n m) ⁻¹' gammaBox E R := by
        rintro _ ⟨q,rfl⟩
        exact subset_closure (ratioCurve_rat hn hm q)
      have hv := closure_minimal hd hc
      rw [(Rat.denseRange_cast : DenseRange fun q : ℚ => (q : ℝ)).closure_range] at hv
      rintro _ ⟨t,rfl⟩
      exact hv (Set.mem_univ t)
    have hcl : closure (⋃ n, A n) = gammaBox E R := by
      apply le_antisymm
      · exact closure_minimal (Set.iUnion_subset fun n =>
          Set.union_subset (hsub hm n.property) (hsub n.property hm)) isClosed_closure
      · apply closure_mono
        rintro _ ⟨n,hn,rfl⟩
        exact Set.mem_iUnion.2 ⟨⟨n,hn⟩,Or.inr ⟨0,ratioCurve_zero E _ _⟩⟩
    rw [← hcl]
    exact hU.closure
  · simpa only [gammaBox, Set.not_nonempty_iff_eq_empty.mp hB, Set.image_empty, closure_empty] using
      (isPreconnected_empty : IsPreconnected (∅ : Set (Edge C → ℝ)))

/-- Scaling an integer profile keeps its edge ratios and yields arbitrarily large minimum width. -/
lemma directed_geometry (E : Set (Edge C)) (R : ℝ) :
    IsCompact (gammaBox E R) ∧ IsPreconnected (gammaBox E R) ∧
      (∀ n ∈ directedBox E R, edgeRatios E n ∈ gammaBox E R) ∧
    ∀ g ∈ gammaBox E R, ∀ U ∈ 𝓝 g, ∀ m : ℕ,
      ∃ n : PosProfile C, edgeRatios E n ∈ U ∧ m ≤ minDim n.1 := by
  refine ⟨?_, gammaBox_preconnected E R, fun n hn => subset_closure ⟨n,hn,rfl⟩, ?_⟩
  · have hclosed : gammaBox E R ⊆ Set.Icc (0 : Edge C → ℝ) (fun _ => √R) := by
      apply closure_minimal _ isClosed_Icc
      rintro x ⟨n,hn,rfl⟩
      change (fun _ : Edge C => (0 : ℝ)) ≤ edgeRatios E n ∧ edgeRatios E n ≤ fun _ => √R
      constructor
      · intro e
        by_cases he : e ∈ E
        · simp only [edgeRatios,ite_eq_left he]
          exact Real.sqrt_nonneg _
        · simp [edgeRatios,he]
      · intro e
        by_cases he : e ∈ E
        · have hp : (0 : ℝ) < n.1 e.2 := Nat.cast_pos.2 (n.2 _)
          have hh := (div_le_iff₀ hp).2 (hn e he)
          simpa [edgeRatios, he] using Real.sqrt_le_sqrt hh
        · simpa [edgeRatios, he] using Real.sqrt_nonneg R
    exact isCompact_Icc.of_isClosed_subset isClosed_closure hclosed
  · intro g hg U hU m
    obtain ⟨x,hxU,hx⟩ := (mem_closure_iff_nhds.1 hg) U hU
    obtain ⟨n, hn, rfl⟩ := hx
    exact ⟨dilateProfile m n, by rwa [edgeRatios_dilate], minDim_dilate_ge m n⟩

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- The all-ones integer profile satisfies any directed bound R ≥ 1. -/
lemma unit_profile_directed (E : Set (Edge C)) {R : ℝ} (hR : 1 ≤ R) :
    (⟨1, fun _ => Nat.zero_lt_one⟩ : PosProfile C) ∈ directedBox E R := by
  intro e he
  simpa [directedBox] using hR

end TensorEngine.BorelFeedback.VarDim
