import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.Analysis.Complex.Exponential
import TensorEngine.Proofs.RankFree.CodedDigits
import Mathlib.Data.Fin.Tuple.Sort

open MeasureTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

set_option maxHeartbeats 1200000 in
/-- The measurable classes of the width-n menu select the exact knot whenever
one class fires; at the center only large-width (small) knots can fire. -/
private lemma coded_registry (k : ℕ → ℕ) (A : (Σ n, Fin (k n)) → Set (ℝ × ℝ))
    (hA : ∀ i, MeasurableSet (A i)) (hdisj : Pairwise (fun i j => Disjoint (A i) (A j)))
    (hguard : ∀ i p, p ∈ A i → Real.exp (-(i.1 : ℝ)) < |p.1|)
    (knots : (Σ n, Fin (k n)) → ℝ) (U : ℕ → ℝ) (hU : Tendsto U atTop (𝓝 0))
    (hknots : ∀ i, |knots i| ≤ U i.1) :
    ∃ decode : ℝ → ℝ → ℝ, Measurable (fun p : ℝ × ℝ => decode p.1 p.2) ∧
      ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (0,0) ∧ decode 0 0 = 0 ∧
      (∀ i p, p ∈ A i → decode p.1 p.2 = knots i) ∧
      (∀ p, (∀ i, p ∉ A i) → decode p.1 p.2 = 0) := by
  let F (p : ℝ × ℝ) (i : Σ n, Fin (k n)) := (A i).indicator (fun _ => knots i) p
  let D (p : ℝ × ℝ) := ∑' i, F p i
  let decode (s t : ℝ) := D (s,t)
  have hzero (p : ℝ × ℝ) (hp : ∀ i, p ∉ A i) : D p = 0 := by
    change (∑' i, F p i) = 0
    simp [F, hp]
  have hEq (i : Σ n, Fin (k n)) (p : ℝ × ℝ) (hp : p ∈ A i) : D p = knots i := by
    unfold D
    rw [tsum_eq_single i]
    · exact Set.indicator_of_mem hp _
    · intro j hj
      apply Set.indicator_of_notMem
      exact fun h => Set.disjoint_left.mp (hdisj hj) h hp
  have h0 : D (0,0) = 0 := by
    apply hzero
    intro i hi
    have h := hguard i (0,0) hi
    simp only [Prod.fst, abs_zero] at h
    exact (not_lt_of_ge (Real.exp_pos _).le) h
  refine ⟨decode, ?_, ?_, h0, ?_, ?_⟩
  · change Measurable D
    exact Measurable.tsum fun i => measurable_const.indicator (hA i)
  · change ContinuousAt D (0,0)
    rw [Metric.continuousAt_iff]
    intro ε hε
    obtain ⟨N, hN⟩ := eventually_atTop.1 (hU.eventually (Iio_mem_nhds hε))
    refine ⟨Real.exp (-(N : ℝ)), Real.exp_pos _, fun p hp => ?_⟩
    have hm : |p.1| < Real.exp (-(N : ℝ)) := by
      have hle : dist p.1 (0 : ℝ) ≤ dist p (0,0) := by
        rw [Prod.dist_eq]
        exact le_max_left _ _
      simpa [Real.dist_eq] using hle.trans_lt hp
    rw [h0, Real.dist_eq, sub_zero]
    by_cases hall : ∀ i, p ∉ A i
    · simpa [hzero p hall] using hε
    · push_neg at hall
      obtain ⟨i, hi⟩ := hall
      have hlarge : N ≤ i.1 := by
        by_contra! h
        have hlt : -(N : ℝ) ≤ -(i.1 : ℝ) := neg_le_neg (by exact_mod_cast h.le)
        exact (not_lt_of_ge ((Real.exp_le_exp.mpr hlt).trans (hguard i p hi).le)) hm
      rw [hEq i p hi]
      exact (hknots i).trans_lt (hN _ hlarge)
  · intro i p hp
    exact hEq i p hp
  · intro p hp
    exact hzero p hp

set_option maxHeartbeats 1200000 in
/-- Measurable finite-menu decoding, using only ordered sample images and
without selecting any inverse on the ambient real line. -/
lemma coded_menu_decode {Ω : Type*} [TopologicalSpace Ω] [T1Space Ω]
    [MeasurableSpace Ω] [StandardBorelSpace Ω]
    (A : ℕ → Set Ω) (hA : TopologicalSpace.IsTopologicalBasis (Set.range A))
    (hAm : ∀ j, MeasurableSet (A j)) (key : Ω → ℝ) (hKey : Measurable key)
    (k : ℕ → ℕ) (good : ∀ n, Fin (k n) → ℝ × (Fin n → Ω) → Prop)
    (hg : ∀ n j, MeasurableSet {p | good n j p})
    (hgPerm : ∀ n j s (x : Fin n → Ω) (e : Equiv.Perm (Fin n)), good n j (s,x ∘ e) ↔ good n j (s,x))
    (knots : ∀ n, Fin (k n) → ℝ) (U : ℕ → ℝ) (hU : Tendsto U atTop (𝓝 0))
    (hU₀ : ∀ n, 0 ≤ U n) (hknots : ∀ n j, |knots n j| ≤ U n) :
    ∃ decode : ℝ → ℝ → ℝ, Measurable (fun p : ℝ × ℝ => decode p.1 p.2) ∧
      ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (0,0) ∧ decode 0 0 = 0 ∧
      ∀ n > 0, ∀ (s : ℝ) (x : Fin n → Ω), Function.Injective (key ∘ x) →
        let y := s * ((∑ i, repeatedCode A (x i)) / (n : ℝ))
        |decode s y| ≤ U n ∧ (Real.exp (-(n : ℝ)) < |s| → (∃ j, good n j (s,x)) →
          ∃ j, good n j (s,x) ∧ decode s y = knots n j) := by
  classical
  let space (n : ℕ) := ℝ × (Fin n → Ω)
  let D (n : ℕ) (j : Fin (k n)) : Set (space n) := {p |
    0 < n ∧ Real.exp (-(n : ℝ)) < |p.1| ∧ StrictMono (key ∘ p.2) ∧
      good n j p ∧ ∀ i < j, ¬ good n i p}
  let E (n : ℕ) (p : space n) : ℝ × ℝ := (p.1, p.1 * ((∑ i, repeatedCode A (p.2 i)) / (n : ℝ)))
  let R (i : Σ n, Fin (k n)) := E i.1 '' D i.1 i.2
  have hD (n : ℕ) (j : Fin (k n)) : MeasurableSet (D n j) := by
    have hK (i : Fin n) : Measurable (fun p : space n => key (p.2 i)) :=
      hKey.comp ((measurable_pi_apply i).comp measurable_snd)
    have hstrict : MeasurableSet {p : space n | StrictMono (key ∘ p.2)} := by
      have he : {p : space n | StrictMono (key ∘ p.2)} =
         ⋂ i : Fin n, ⋂ j : Fin n, {p | i < j → key (p.2 i) < key (p.2 j)} := by
        ext p
        simp [StrictMono]
      rw [he]
      apply MeasurableSet.iInter
      intro i
      apply MeasurableSet.iInter
      intro j
      by_cases h : i < j
      · simpa only [h, true_implies] using measurableSet_lt (hK i) (hK j)
      · simp [h]
    have hminimal : MeasurableSet {p : space n | ∀ i < j, ¬ good n i p} := by
      have he : {p : space n | ∀ i < j, ¬ good n i p} =
         ⋂ i : Fin (k n), {p | i < j → ¬ good n i p} := by
        ext p
        simp only [Set.mem_iInter, Set.mem_setOf_eq]
        rfl
      rw [he]
      apply MeasurableSet.iInter
      intro i
      by_cases hi : i < j
      · simp only [hi, true_implies]
        exact (hg n i).compl
      · simp [hi]
    exact (MeasurableSet.const _).inter ((measurableSet_lt measurable_const measurable_fst.abs).inter
      (hstrict.inter ((hg n j).inter hminimal)))
  have hR (i : Σ n, Fin (k n)) : MeasurableSet (R i) := by
    by_cases hn : 0 < i.1
    · unfold R
      simp only [E, ← mul_div_assoc]
      apply measurable_encoded_image A hA hAm key hn (hD _ _)
      intro p hp
      exact ⟨abs_pos.mp ((Real.exp_pos _).trans hp.2.1), hp.2.2.1⟩
    · have he : D i.1 i.2 = ∅ := by
        ext p
        simp [D, hn]
      simp [R, he]
  have hW {n m : ℕ} {s : ℝ} (hn : 0 < n) (hm : 0 < m) (hs : s ≠ 0)
      (x : Fin n → Ω) (y : Fin m → Ω) (hx : Function.Injective (key ∘ x))
      (hy : Function.Injective (key ∘ y)) (hE : E n (s,x) = E m (s,y)) : n = m := by
    refine repeatedCode_width_eq A hA hn hm x y (Function.Injective.of_comp hx) (Function.Injective.of_comp hy) ?_
    exact (mul_right_inj' hs).mp (congrArg Prod.snd hE)
  have hdisj : Pairwise (fun i j : Σ n, Fin (k n) => Disjoint (R i) (R j)) := by
    rintro ⟨n,i⟩ ⟨m,j⟩ hij
    apply Set.disjoint_left.mpr
    rintro q ⟨⟨s,x⟩, hx, rfl⟩ ⟨⟨t,y⟩, hy, hE⟩
    have hst : t = s := congrArg Prod.fst hE
    subst t
    have hs := abs_pos.mp ((Real.exp_pos _).trans hx.2.1)
    have hn := hW hx.1 hy.1 hs x y hx.2.2.1.injective hy.2.2.1.injective hE.symm
    change n = m at hn
    subst m
    have hxy := repeatedCode_ordered_eq A hA key hx.1 x y hx.2.2.1 hy.2.2.1
      ((mul_right_inj' hs).mp (congrArg Prod.snd hE.symm))
    subst y
    rcases lt_trichotomy i j with h | h | h
    · exact hy.2.2.2.2 i h hx.2.2.2.1
    · exact hij (by
        subst j
        rfl)
    · exact hx.2.2.2.2 j h hy.2.2.2.1
  have hguard (i : Σ n, Fin (k n)) (p : ℝ × ℝ) (hp : p ∈ R i) :
      Real.exp (-(i.1 : ℝ)) < |p.1| := by
    obtain ⟨⟨s,x⟩, hx, rfl⟩ := hp
    exact hx.2.1
  obtain ⟨decode, hm, hc, h₀, hEq, hz⟩ :=
    coded_registry k R hR hdisj hguard (fun i => knots i.1 i.2) U hU (fun i => hknots i.1 i.2)
  refine ⟨decode, hm, hc, h₀, fun n hn s x hx => ?_⟩
  dsimp only
  let q := E n (s,x)
  constructor
  · by_cases h : ∀ i, q ∉ R i
    · rw [hz q h, abs_zero]
      exact hU₀ n
    · push_neg at h
      obtain ⟨⟨m,j⟩, hj⟩ := h
      have heq := hEq ⟨m,j⟩ q hj
      obtain ⟨⟨t,y⟩, hy, hE⟩ := hj
      have hst : t = s := congrArg Prod.fst hE
      subst t
      have hs := abs_pos.mp ((Real.exp_pos _).trans hy.2.1)
      have he := hW hn hy.1 hs x y hx hy.2.2.1.injective hE.symm
      change n = m at he
      subst m
      rw [heq]
      exact hknots n j
  · rintro hs ⟨j₀,hj₀⟩
    let J := univ.filter (fun j => good n j (s,x))
    have hJ : J.Nonempty := ⟨j₀, mem_filter.mpr ⟨mem_univ _, hj₀⟩⟩
    let j := J.min' hJ
    have hJ' : j ∈ J := J.min'_mem hJ
    have hj : good n j (s,x) := (mem_filter.mp hJ').2
    let e := Tuple.sort (key ∘ x)
    have he : StrictMono (key ∘ (x ∘ e)) :=
      (Tuple.monotone_sort (key ∘ x)).strictMono_of_injective (hx.comp e.injective)
    have hD' : (s, x ∘ e) ∈ D n j := by
      refine ⟨hn, hs, he, (hgPerm n j s x e).mpr hj, fun i hi h => ?_⟩
      exact (not_le_of_gt hi) (J.min'_le _ (mem_filter.mpr ⟨mem_univ _, (hgPerm n i s x e).mp h⟩))
    have hE : E n (s, x ∘ e) = q := by
      unfold E q
      congr 2
      change (∑ i, repeatedCode A (x (e i))) / (n : ℝ) = (∑ i, repeatedCode A (x i)) / (n : ℝ)
      rw [Equiv.sum_comp e (fun i => repeatedCode A (x i))]
    exact ⟨j, hj, hEq ⟨n,j⟩ q ⟨(s,x ∘ e), hD', hE⟩⟩

end TensorEngine.Programs.RankFree
