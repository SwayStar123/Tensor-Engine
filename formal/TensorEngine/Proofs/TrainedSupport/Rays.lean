/- Tail calculus for tiled matrix uses. Radius tends to infinity in the
   finite-dimensional innovation space, NOT in width or training time. -/
import TensorEngine.Proofs.TrainedSupport.Move

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ}

/-- A sequence of points probing the trained rows. No regularity of the choice is needed. -/
structure Ray (net : Net Tag Mat Vec) (T : ℕ) (w : Vec → ℝ)
    (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T) where
  pt : ℝ → net.Noise T
  isProbe : ∀ r, net.Probe T (fun v => r * w v) (fun k b => r * a k b) x (pt r)

def ray (hp : net.Poly) (hw : net.WF) (w : Vec → ℝ)
    (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T) : net.Ray T w a x :=
  let h := fun r : ℝ => probe hp hw (fun v => r * w v) (fun k b => r * a k b) x
  ⟨fun r => (h r).choose, fun r => (h r).choose_spec⟩

/-- Linear coefficient at infinity. -/
def Slope (f : ℝ → ℝ) (c : ℝ) := Tendsto (fun r => f r / r) atTop (𝓝 c)

namespace Slope

variable {f g : ℝ → ℝ} {a b : ℝ}

lemma of_bound {B : ℝ} (h : ∀ r, |f r - r * a| ≤ B) : Slope f a := by
  have ht : Tendsto (fun r => f r / r - a) atTop (𝓝 0) := by
    refine squeeze_zero_norm' ?_ (tendsto_const_nhds.div_atTop tendsto_id (a := B))
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr
    rw [Real.norm_eq_abs, show f r / r - a = (f r - r * a) / r by field_simp,
      abs_div, abs_of_pos hr]
    exact div_le_div_of_nonneg_right (h r) hr.le
  exact tendsto_iff_norm_sub_tendsto_zero.mpr (by simpa using ht.norm)

lemma add (hf : Slope f a) (hg : Slope g b) : Slope (fun r => f r + g r) (a + b) := by
  simpa only [Slope, add_div] using Tendsto.add hf hg

lemma mul (hf : Slope f a) (b : ℝ) : Slope (fun r => b * f r) (b * a) := by
  simpa only [Slope, mul_div_assoc] using Tendsto.const_mul b hf

lemma sum {ι : Type} [Fintype ι] {F : ι → ℝ → ℝ} {c : ι → ℝ} (h : ∀ i, Slope (F i) (c i)) :
    Slope (fun r => ∑ i, F i r) (∑ i, c i) := by
  simp only [Slope, sum_div] at *
  exact tendsto_finsetSum _ fun i _ => h i

lemma eventually_ne (hf : Slope f a) (ha : a ≠ 0) : ∀ᶠ r in atTop, f r ≠ 0 := by
  filter_upwards [Tendsto.eventually_ne hf ha] with r hr
  exact fun h => hr (by rw [h, zero_div])

end Slope

variable {w : Vec → ℝ} {a : Mat → Bool → ℝ} {x : Mat → Bool → net.Noise T}

lemma Ray.vec (R : net.Ray T w a x) (hp : net.Poly) (t : ℕ) {v : Vec}
    (hv : net.vinit v = none) :
    Slope (fun r => net.productRow T t (.vpar v) (R.pt r)) (w v) := by
  obtain ⟨B, h⟩ := vec_move hp T t v
  refine Slope.of_bound (B := B) fun r => ?_
  simpa only [initR, hv, (R.isProbe r).seed] using h (R.pt r)

/-- A finite sum of projection rows, e.g. one output tile of a rectangular map. -/
structure Mix (net : Net Tag Mat Vec) (rev : Bool) where
  n : ℕ
  tag : Fin n → Tag
  key : Fin n → Mat
  input : Fin n → RE Tag Vec
  coeff : Fin n → ℝ
  use : ∀ i, net.ins (tag i) = if rev then .bwd (key i) (input i) else .fwd (key i) (input i)

namespace Mix

variable {b : Bool} (m : net.Mix b)

def out (T t : ℕ) (ξ : net.Noise T) :=
  ∑ i, m.coeff i * net.productRow T t (.row (m.tag i)) ξ

def lead (t : ℕ) (a : Mat → ℝ) (x : Mat → net.Noise T) :=
  ∑ i, m.coeff i * (a (m.key i) * net.productRow T t (m.input i) (x (m.key i)))

lemma slope (R : net.Ray T w a x) (hp : net.Poly) (ht : t ≤ T) :
    Slope (fun r => m.out T t (R.pt r)) (m.lead t (fun k => a k b) (fun k => x k b)) := by
  unfold out lead
  refine Slope.sum (F := fun i r => m.coeff i * net.productRow T t (.row (m.tag i)) (R.pt r))
    fun i => Slope.mul ?_ _
  have hi := m.use i
  have h : net.ins (m.tag i) = .fwd (m.key i) (m.input i) ∨
      net.ins (m.tag i) = .bwd (m.key i) (m.input i) := by
    rw [hi]
    split <;> simp
  obtain ⟨B, hB⟩ := mat_move hp ht h
  refine Slope.of_bound (B := B) fun r => ?_
  rw [← mul_assoc]
  cases b
  · rw [← (R.isProbe r).fwd hi ht]
    exact hB _
  · rw [← (R.isProbe r).bwd hi ht]
    exact hB _

lemma zero (R : net.Ray T w a x) (hp : net.Poly) (ht : t ≤ T) (hz : ∀ k, a k b = 0) :
    Slope (fun r => m.out T t (R.pt r)) 0 := by
  simpa only [lead, hz, zero_mul, mul_zero, sum_const_zero] using m.slope R hp ht

/-- A coefficient isolatable by choosing a single key. -/
structure Pick where
  i : Fin m.n
  ne : m.coeff i ≠ 0
  unique : ∀ j, m.key j = m.key i → j = i

def Hits (T t : ℕ) := ∃ (a : Mat → ℝ) (x : Mat → net.Noise T), m.lead t a x ≠ 0

lemma hits (p : m.Pick) (h : ∃ ξ, net.productRow T t (m.input p.i) ξ ≠ 0) :
    m.Hits T t := by
  classical
  obtain ⟨ξ, hξ⟩ := h
  refine ⟨fun k => if k = m.key p.i then 1 else 0, fun _ => ξ, ?_⟩
  rw [lead, sum_eq_single p.i]
  · simpa only [ite_true, one_mul] using mul_ne_zero p.ne hξ
  · intro j _ hj
    rw [ite_eq_right (mt (p.unique j) hj), zero_mul, mul_zero]
  · simp

end Mix

/-- Independent control of the two orientations applies even to the same matrix. -/
theorem joint_projections (hp : net.Poly) (hw : net.WF) (ht : t ≤ T)
    {m : net.Mix false} {d : net.Mix true} (hm : m.Hits T t) (hd : d.Hits T t) :
    ∃ ξ, m.out T t ξ ≠ 0 ∧ d.out T t ξ ≠ 0 := by
  obtain ⟨a, x, ha⟩ := hm
  obtain ⟨b, y, hb⟩ := hd
  let R := ray hp hw 0 (fun k t => if t then b k else a k) (fun k t => if t then y k else x k)
  obtain ⟨r, hr, hr'⟩ := (((m.slope R hp ht).eventually_ne ha).and
    ((d.slope R hp ht).eventually_ne hb)).exists
  exact ⟨R.pt r, hr, hr'⟩

end TensorEngine.Programs.AdamNet.Net
