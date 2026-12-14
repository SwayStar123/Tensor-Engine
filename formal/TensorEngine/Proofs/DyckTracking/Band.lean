import TensorEngine.Proofs.DyckTracking.Coefficients

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k

structure Step (U : Usage C M) (K : ℕ) (R : WithTop ℝ) (k t : ℕ) : Prop where
  adm : Admissible U K
  link : Link U k t
  bound : k < K
  prev : Tracks U K R k

/-- Uniform deterministic bounds for a positive innovation. -/
structure Band (U : Usage C M) (K : ℕ) (R : WithTop ℝ) (k t : ℕ) where
  V : ℝ
  d : ℕ
  l : ℝ
  S : ℝ
  B : ℝ
  degree : 1 ≤ d
  osc : Osc V d (touched U t) (feature U k t)
  low : 0 < l
  high : 1 ≤ S
  big : 1 ≤ B
  range : ∀ i : Region U K R, 4*l ≤ scale i k ∧ scale i k + 1 ≤ S
  mass : ∀ i : Region U K R, span i k t ≤ B
  coef : ∀ i : Region U K R, |slope U k t i.val| ≤ B * U.refocusSum i.val k t

def Ready (x : Sample U K R k) (t : ℕ) (δ : ℝ) : Prop :=
  |slopeHat x t - slope U k t x.i.val| ≤ δ * span x.i k t ∧
  |scaleHat x - scale x.i k| ≤ δ ∧
  ∀ j, proj x t j j ≤ δ * floorScale x.i outC

section Finite

variable {R : ℝ}

lemma Step.old (h : Step U K R k t) : RegionPopulation U K R k :=
  region_population h.adm h.bound.le

lemma Step.next (h : Step U K R k t) : RegionPopulation U K R (k+1) :=
  region_population h.adm h.bound

end Finite

section Finite

variable {R : ℝ} (H : Step U K R k t)

include H

lemma Step.ready {δ : ℝ} (hd : 0 < δ) : ∀ᶠ x in high U K R k, Ready x t δ := by
  filter_upwards [slope_and_leverage H.link H.adm H.bound H.prev H.old H.next hd,
    scale_close H.adm H.bound H.prev hd] with x hx hs
  exact ⟨hx.1,hs,hx.2⟩

lemma Step.cases : Nonempty (Band U K R k t) ∨ ∀ i : Region U K R, pivot U i.val k = 0 := by
  obtain ⟨l,S,hl,hS,hs,hq⟩ := H.next.pivots k (Nat.lt_succ_self _)
  rcases hq with hq | hq
  case inr => exact Or.inr hq
  obtain ⟨V,d,hd,ho⟩ := H.link.feature_osc H.adm H.bound
  obtain ⟨A,hA,hb⟩ := span_bound (U := U) H.bound t
  obtain ⟨B,hB,hc⟩ := slope_bound H.link H.next
  refine Or.inl ⟨V,d,√l/4,√S+1,A+B,hd,ho,by positivity,by simp,
    hA.trans (le_add_of_nonneg_right hB),fun i => ?_,fun i => (hb i).trans (le_add_of_nonneg_right hB),
    fun i => (hc i).trans (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left (zero_le_one.trans hA))
      (refocus_nonneg _ _ _ _))⟩
  exact ⟨by linarith [show √l ≤ scale i k from sqrt_le_sqrt (hq i)], add_le_add (sqrt_le_sqrt (hs i)) le_rfl⟩

omit H

end Finite

def rowScale (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :=
  scaleHat x * √(1 - proj x t j j)

def centre (b : Band U K R k t) := (b.B+1)*b.B

variable (b : Band U K R k t) {x : Sample U K R k} {δ : ℝ}

lemma Band.centre_pos : 0 < centre b :=
  mul_pos (by linarith [b.big]) (by linarith [b.big])

lemma Band.param {i : Region U K R} {a s : ℝ} (ha : |a - slope U k t i.val| ≤ span i k t)
    (hs : |s - scale i k| ≤ min 1 b.l) :
    |a| ≤ (b.B+1) * span i k t ∧ |a| ≤ centre b ∧ 2*b.l ≤ s ∧ s ≤ b.S := by
  have he : |a| ≤ (b.B+1)*span i k t := by
    have hu : |slope U k t i.val| ≤ b.B * span i k t := (b.coef i).trans (mul_le_mul_of_nonneg_left
      (le_add_of_nonneg_right (floor_pos i outC).le) (zero_le_one.trans b.big))
    linarith [abs_sub_abs_le_abs_sub a (slope U k t i.val)]
  exact ⟨he, he.trans (mul_le_mul_of_nonneg_left (b.mass i) (by linarith [b.big])),
    by linarith [(abs_le.mp (le_min_iff.mp hs).2).1,(b.range i).1,b.low],
    by linarith [(abs_le.mp (le_min_iff.mp hs).1).2,(b.range i).2]⟩

def small (b : Band U K R k t) (δ : ℝ) := δ ≤ min (1/2) b.l

lemma Ready.band (hx : Ready x t δ) (hd : small b δ) :
    |slopeHat x t| ≤ centre b ∧ 2*b.l ≤ scaleHat x ∧ scaleHat x ≤ b.S :=
  (b.param (hx.1.trans (mul_le_of_le_one_left (span_pos _ _ _).le
    ((le_min_iff.mp hd).1.trans (by norm_num))))
    (hx.2.1.trans (hd.trans (min_le_min (by norm_num) le_rfl)))).2

lemma Ready.half (hx : Ready x t δ) (hd : δ ≤ 1/2) (j) : proj x t j j ≤ 1/2 := by
  refine (hx.2.2 j).trans ?_
  exact (mul_le_mul_of_nonneg_right hd (floor_pos _ _).le).trans (mul_le_of_le_one_right
    (by norm_num) (floor_le _ _))

lemma Ready.row (hx : Ready x t δ) (hd : small b δ) (j) :
    b.l ≤ rowScale x t j ∧ rowScale x t j ≤ b.S ∧
    |rowScale x t j - scaleHat x| ≤ b.S * (δ * floorScale x.i outC) := by
  obtain ⟨_,hl,hu⟩ := hx.band b hd
  have hp := hx.half (le_min_iff.mp hd).1 j
  have hn := proj_nonneg x t j
  let y := √(1 - proj x t j j)
  have he : y^2 = 1 - proj x t j j := sq_sqrt (by linarith)
  have hy : 1/2 ≤ y := by
    have : 0 ≤ y := sqrt_nonneg _
    nlinarith
  have hy' : y ≤ 1 := by nlinarith
  have hs : 0 ≤ scaleHat x := sqrt_nonneg _
  change b.l ≤ scaleHat x * y ∧ scaleHat x * y ≤ b.S ∧ |scaleHat x * y - scaleHat x| ≤ _
  refine ⟨by nlinarith, (mul_le_of_le_one_right hs hy').trans hu,?_⟩
  rw [abs_of_nonpos (sub_nonpos.mpr (mul_le_of_le_one_right hs hy')), neg_sub, ← mul_one_sub]
  exact mul_le_mul hu (by nlinarith [hx.2.2 j]) (by linarith) (hs.trans hu)

end TensorEngine.DyckTracking
