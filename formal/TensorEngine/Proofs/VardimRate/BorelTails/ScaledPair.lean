import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Real.Sqrt

open Filter Finset Topology
noncomputable section

namespace TensorEngine.Programs.Measurable

variable {ι : Type*} {l : Filter ι} {t x y u v : ι → ℝ} {a b : ℝ}

/-- The two seeds approach the same reference and their difference is negligible on scale t. -/
structure ScaledPair (l : Filter ι) (t x y : ι → ℝ) (a : ℝ) : Prop where
  left : Tendsto x l (𝓝 a)
  right : Tendsto y l (𝓝 a)
  error : Tendsto (fun z => (x z - y z) / t z) l (𝓝 0)

namespace ScaledPair

lemma of_error (hx : Tendsto x l (𝓝 a)) (ht : ∀ᶠ z in l, 0 < t z ∧ t z ≤ 1)
    (he : Tendsto (fun z => (x z - y z)/t z) l (𝓝 0)) : ScaledPair l t x y a := by
  refine ⟨hx,?_,he⟩
  have hd : Tendsto (fun z => x z-y z) l (𝓝 0) := by
    refine Metric.tendsto_nhds.2 fun ε hε => ?_
    filter_upwards [ht,Metric.tendsto_nhds.1 he ε hε] with z h h'
    rw [Real.dist_eq,sub_zero,abs_div,abs_of_pos h.1,div_lt_iff₀ h.1] at h'
    rw [Real.dist_eq,sub_zero]
    exact h'.trans_le (mul_le_of_le_one_right hε.le h.2)
  simpa only [sub_zero,sub_sub_cancel] using hx.sub hd

lemma same (t : ι → ℝ) (hx : Tendsto x l (𝓝 a)) : ScaledPair l t x x a :=
  ⟨hx,hx,by simpa using (tendsto_const_nhds (x := (0:ℝ)) (f := l))⟩

lemma sub (h : ScaledPair l t x y a) (g : ScaledPair l t u v b) :
    ScaledPair l t (fun z => x z-u z) (fun z => y z-v z) (a-b) := by
  refine ⟨h.left.sub g.left,h.right.sub g.right,?_⟩
  have he := h.error.sub g.error
  rw [sub_zero] at he
  exact he.congr fun z => by ring

lemma mul (h : ScaledPair l t x y a) (g : ScaledPair l t u v b) :
    ScaledPair l t (fun z => x z*u z) (fun z => y z*v z) (a*b) := by
  refine ⟨h.left.mul g.left,h.right.mul g.right,?_⟩
  have he := (h.error.mul g.left).add (h.right.mul g.error)
  rw [zero_mul,mul_zero,add_zero] at he
  exact he.congr fun z => by ring

lemma sum {α : Type*} (s : Finset α) {X Y : ι → α → ℝ} {A : α → ℝ}
    (h : ∀ i ∈ s, ScaledPair l t (fun z => X z i) (fun z => Y z i) (A i)) :
    ScaledPair l t (fun z => ∑ i ∈ s, X z i) (fun z => ∑ i ∈ s, Y z i) (∑ i ∈ s, A i) := by
  refine ⟨tendsto_finsetSum _ fun i hi => (h i hi).left,
    tendsto_finsetSum _ fun i hi => (h i hi).right,?_⟩
  simp only [← sum_sub_distrib,sum_div]
  simpa using tendsto_finsetSum s (fun i hi => (h i hi).error)

lemma sqrt (h : ScaledPair l t x y a) (ha : 0 < a) :
    ScaledPair l t (fun z => Real.sqrt (x z)) (fun z => Real.sqrt (y z)) (Real.sqrt a) := by
  have hx := h.left.sqrt
  have hy := h.right.sqrt
  refine ⟨hx,hy,?_⟩
  have he := h.error.div (hx.add hy) (ne_of_gt (by positivity))
  rw [zero_div] at he
  refine he.congr' ?_
  filter_upwards [h.left.eventually (lt_mem_nhds ha), h.right.eventually (lt_mem_nhds ha)] with z hz hz'
  have hn := Real.sqrt_pos.2 hz
  have hp := Real.sqrt_pos.2 hz'
  change (x z - y z) / t z / (Real.sqrt (x z) + Real.sqrt (y z)) = _
  rw [div_right_comm, div_eq_iff (by positivity : Real.sqrt (x z)+Real.sqrt (y z) ≠ 0) |>.mpr
    (show x z - y z = (Real.sqrt (x z)-Real.sqrt (y z))*(Real.sqrt (x z)+Real.sqrt (y z)) by
      rw [mul_comm,← sq_sub_sq, Real.sq_sqrt hz.le,Real.sq_sqrt hz'.le])]

end ScaledPair

end TensorEngine.Programs.Measurable
