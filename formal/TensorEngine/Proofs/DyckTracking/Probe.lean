/- A four-adic family of normalised kernel differences; the rectangle depends on the profile and tolerance. -/
import TensorEngine.Proofs.DyckTracking.Movement
import TensorEngine.Proofs.DyckTracking.Ordinary

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k

variable (b : Band U K R k t) {i : Region U K R} {A δ : ℝ} {w : ℕ → ℝ} {p : ℕ}
  {f : Row (k+1) → ℝ} {z z' : Point}

def shiftAt (i : Region U K R) (k t : ℕ) (δ : ℝ) (z : Point) :=
  slope U k t i.val + δ * span i k t * z.1

def sdAt (i : Region U K R) (k : ℕ) (δ : ℝ) (z : Point) :=
  scale i k + δ * z.2

def probe (i : Region U K R) (t : ℕ) (δ : ℝ) (f : Row (k+1) → ℝ) (z : Point) :=
  smoothed U t (shiftAt i k t δ z) (sdAt i k δ z) f

def edgeTest (i : Region U K R) (t : ℕ) (δ : ℝ) (f : Row (k+1) → ℝ) (e : GridEdge) (u : Row k) :=
  (probe i t δ f (upper e) u - probe i t δ f (lower e) u) / (δ * mesh e.1)

lemma probe_zero (H : Step U K R k t) : probe i t δ f 0 = Q i f := by
  unfold Q Qn
  rw [H.link.mean H.adm H.bound]
  simp [probe,shiftAt,sdAt,smoothed,scale]

lemma ready_point {x : Sample U K R k} (h : Ready x t δ) (hd : 0 < δ) :
    ∃ z, InBox z ∧ shiftAt x.i k t δ z = slopeHat x t ∧ sdAt x.i k δ z = scaleHat x := by
  have hp := span_pos x.i k t
  refine ⟨((slopeHat x t - slope U k t x.i.val) / (δ * span x.i k t),
    (scaleHat x - scale x.i k) / δ),⟨?_,?_⟩,?_,?_⟩
  · rw [abs_div,abs_of_pos (mul_pos hd hp)]
    exact (div_le_one (by positivity)).mpr h.1
  · rw [abs_div,abs_of_pos hd]
    exact (div_le_one hd).mpr h.2.1
  · simp only [shiftAt,mul_div_cancel₀ _ (mul_pos hd hp).ne',add_sub_cancel]
  · simp only [sdAt,mul_div_cancel₀ _ hd.ne',add_sub_cancel]

lemma point_bounds (i : Region U K R) (hd : 0 < δ) (hs : small b δ) (hz : InBox z) :
    |shiftAt i k t δ z| ≤ (b.B+1)*span i k t ∧ |shiftAt i k t δ z| ≤ centre b ∧
    2*b.l ≤ sdAt i k δ z ∧ sdAt i k δ z ≤ b.S := by
  have hp := span_pos i k t
  refine b.param ?_ ?_
  · rw [shiftAt,add_sub_cancel_left,abs_mul,abs_of_pos (mul_pos hd hp)]
    exact (mul_le_of_le_one_right (by positivity) hz.1).trans
      (mul_le_of_le_one_left hp.le ((le_min_iff.mp hs).1.trans (by norm_num)))
  · rw [sdAt,add_sub_cancel_left,abs_mul,abs_of_pos hd]
    exact (mul_le_of_le_one_right hd.le hz.2).trans (hs.trans (min_le_min (by norm_num) le_rfl))

lemma point_delta (i : Region U K R) (k t) (hd : 0 < δ) {r} (hz : Near z z' r) :
    |shiftAt i k t δ z - shiftAt i k t δ z'| ≤ δ*r*span i k t ∧
    |sdAt i k δ z - sdAt i k δ z'| ≤ δ*r := by
  have hp := span_pos i k t
  simp only [shiftAt,sdAt,add_sub_add_left_eq_sub,← mul_sub,abs_mul,abs_of_pos (mul_pos hd hp),abs_of_pos hd]
  rw [mul_right_comm δ r]
  exact ⟨mul_le_mul_of_nonneg_left hz.1 (by positivity),mul_le_mul_of_nonneg_left hz.2 hd.le⟩

lemma Osc.quotient {c : ℝ} {g : Row k → ℝ} (h : Osc (A*c) p w g) (hc : 0 < c) :
    Osc A p w (fun u => g u / c) := by
  refine ⟨h.meas.div_const _,nonneg_of_mul_nonneg_left h.nonneg hc,h.weights,fun u => ?_,fun j hj u v huv => ?_⟩
  · rw [abs_div,abs_of_pos hc,div_le_iff₀ hc]
    exact (h.growth u).trans_eq (by ring)
  · rw [← sub_div,abs_div,abs_of_pos hc,div_le_iff₀ hc]
    exact (h.osc j hj u v huv).trans_eq (by ring)

lemma edge_osc (i : Region U K R) (hd : 0 < δ) (hs : small b δ) (hf : Osc A p w f) (e : GridEdge) :
    Osc (moveCost b A p) (moveDegree b p) (movedTwice i k t w) (edgeTest i t δ f e) := by
  have hn := mesh_pos e.1
  have hz : InBox (upper e) := grid_inside _ _
  have hz' : InBox (lower e) := grid_inside _ _
  have hu := point_bounds b i hd hs hz
  have hl := point_bounds b i hd hs hz'
  have hg := point_delta i k t hd (edge_near e)
  have he : δ * mesh e.1 ≤ 1 := (mul_le_of_le_one_left hn.le
    ((le_min_iff.mp hs).1.trans (by norm_num))).trans (pow_le_one₀ (by norm_num) (by norm_num))
  exact (movement b hf hu.2.2.1 hu.2.2.2 hl.2.2.1 hl.2.2.2 hl.1 hl.2.1
    (mul_pos hd hn).le he hg.1 hg.2).quotient (mul_pos hd hn)

lemma probe_reads (H : Step U K R k t) (hr : Reads U outC f) (i : Region U K R) (δ z) :
    Reads U outC (probe i t δ f z) := H.smooth_reads hr _ _

lemma edge_reads (H : Step U K R k t) (hr : Reads U outC f) (i : Region U K R) (δ e) :
    Reads U outC (edgeTest i t δ f e) := by
  intro u v h
  rw [edgeTest,edgeTest,probe_reads H hr i δ _ u v h,probe_reads H hr i δ _ u v h]

variable {j : ℕ}

lemma probe_lip (H : Step U K R k t) (ha : U.skeleton.outputClass j = outC)
    (hd : 0 < δ) (hs : small b δ) (hf : Test U outC A p f) (hA : 0 ≤ A) (x : Sample U K R k) :
    ∃ L : ℝ, ∀ z z', InBox z → InBox z' → ∀ r, Near z z' r →
      |emp x outC (tag j (probe x.i t δ f z)) - emp x outC (tag j (probe x.i t δ f z'))| ≤ L*r := by
  let d := b.d * (p+1)
  let C₀ := lipCost b A p * (span x.i k t+1) * δ
  refine ⟨C₀ * emp x outC (energy U outC (d+1)),fun z z' hz hz' r h => ?_⟩
  have hu := point_bounds b x.i hd hs hz
  have hl := point_bounds b x.i hd hs hz'
  have hg := point_delta x.i k t hd h
  let g := fun u => probe x.i t δ f z u - probe x.i t δ f z' u
  have ht : Test U outC (C₀*r) d g := by
    have hm (y) : Measurable (probe x.i t δ f y) :=
      kernel_meas (measurable_const.mul b.osc.meas) _ hf.meas
    refine ⟨fun u v h => congrArg₂ (· - ·) (probe_reads H hf.reads x.i δ z u v h)
      (probe_reads H hf.reads x.i δ z' u v h), (hm _).sub (hm _), fun u => ?_⟩
    have hn := lip_nonneg b hA p
    have hh := smooth_gap b hA hf.meas hf.growth hu.2.1 hl.2.1
      (by linarith [hu.2.2.1,b.low]) (by linarith [hl.2.2.1,b.low]) hu.2.2.2 hl.2.2.2 u
    refine hh.trans ((mul_le_mul_of_nonneg_left (add_le_add hg.1 hg.2) (by positivity)).trans_eq ?_)
    unfold C₀ d
    ring
  have H' := ht.tagged ha
  rw [← emp_sub]
  have he : (fun u => tag j (probe x.i t δ f z) u - tag j (probe x.i t δ f z') u) = tag j g :=
    funext fun _ => (mul_sub _ _ _).symm
  rw [he]
  exact (emp_le x _ H'.reads H'.growth).trans_eq (by ring)

end TensorEngine.DyckTracking
