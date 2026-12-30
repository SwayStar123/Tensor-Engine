/- Along an innovation ray the slope of each use is multiplied by
   its own cumulative retention. No sign requirement on these factors. -/
import TensorEngine.Proofs.TrainedSupport.ScheduledMove
import TensorEngine.Proofs.TrainedSupport.Block

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} {σ : Schedule Mat Vec}

def retainM (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (t : ℕ) (k : Mat) :=
  (σ.mat k).retain (net.mlr k) t

def retainV (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (t : ℕ) (v : Vec) :=
  (σ.vec v).retain (net.vlr v) t

/-- Sufficient global test at the observation step, for use by the compiler. -/
def Retained (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (t : ℕ) : Prop :=
  (∀ k, net.retainM σ t k ≠ 0) ∧ (∀ v, net.retainV σ t v ≠ 0)

structure RayW (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (T : ℕ) (w : Vec → ℝ)
    (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T) where
  pt : ℝ → net.Noise T
  isProbe : ∀ r, net.ProbeW σ T (fun v => r * w v) (fun k b => r * a k b) x (pt r)

def rayW (σ : Schedule Mat Vec) (hp : net.Poly) (hw : net.WF) (w : Vec → ℝ)
    (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T) : net.RayW σ T w a x :=
  let h := fun r : ℝ => probeW σ hp hw (fun v => r * w v) (fun k b => r * a k b) x
  ⟨fun r => (h r).choose, fun r => (h r).choose_spec⟩

variable {w : Vec → ℝ} {a : Mat → Bool → ℝ} {x : Mat → Bool → net.Noise T} {ξ : net.Noise T}

lemma RayW.vec (R : net.RayW σ T w a x) (hp : net.Poly) (t : ℕ) {v : Vec}
    (hv : net.vinit v = none) :
    Slope (fun r => net.limitW σ T t (.vpar v) (R.pt r)) (net.retainV σ t v * w v) := by
  obtain ⟨B,h⟩ := vec_moveW σ hp T t v
  refine Slope.of_bound (B := B) fun r => ?_
  simpa only [initR, hv, (R.isProbe r).seed, retainV, mul_left_comm] using h (R.pt r)

lemma vec_initialW (σ : Schedule Mat Vec) (v : Vec) (ξ : net.Noise T) :
    net.limitW σ T 0 (.vpar v) ξ = net.initR (net.limitTape σ T ξ).1 v := by
  change net.vecW σ (net.limitTape σ T ξ) v 0 = _
  rw [vecW_eq]
  simp [Clock.retain, Clock.offset]

namespace Mix

variable {b : Bool} (m : net.Mix b)

def outW (σ : Schedule Mat Vec) (T t : ℕ) (ξ : net.Noise T) :=
  ∑ i, m.coeff i * net.limitW σ T t (.row (m.tag i)) ξ

def leadW (σ : Schedule Mat Vec) (t : ℕ) (a : Mat → ℝ) (x : Mat → net.Noise T) :=
  ∑ i, m.coeff i * (net.retainM σ t (m.key i) *
    (a (m.key i) * net.limitW σ T t (m.input i) (x (m.key i))))

lemma slopeW (R : net.RayW σ T w a x) (hp : net.Poly) (ht : t ≤ T) :
    Slope (fun r => m.outW σ T t (R.pt r))
      (m.leadW σ t (fun k => a k b) (fun k => x k b)) := by
  refine Slope.sum (F := fun i r => m.coeff i * net.limitW σ T t (.row (m.tag i)) (R.pt r))
    (c := fun i => m.coeff i * (net.retainM σ t (m.key i) *
      (a (m.key i) b * net.limitW σ T t (m.input i) (x (m.key i) b)))) fun i => Slope.mul ?_ _
  have hi := m.use i
  have h : net.ins (m.tag i) = .fwd (m.key i) (m.input i) ∨
      net.ins (m.tag i) = .bwd (m.key i) (m.input i) := by
    rw [hi]
    split <;> simp
  obtain ⟨B, hB⟩ := mat_moveW σ hp ht h
  refine Slope.of_bound (B := B) fun r => ?_
  rw [mul_left_comm r, ← mul_assoc r]
  cases b
  · rw [← (R.isProbe r).fwd hi ht]
    exact hB _
  · rw [← (R.isProbe r).bwd hi ht]
    exact hB _

lemma zeroW (R : net.RayW σ T w a x) (hp : net.Poly) (ht : t ≤ T) (hz : ∀ k, a k b = 0) :
    Slope (fun r => m.outW σ T t (R.pt r)) 0 := by
  simpa only [leadW, hz, zero_mul, mul_zero, sum_const_zero] using m.slopeW R hp ht

lemma initialW (h : net.ProbeW σ T w a x ξ) :
    m.outW σ T 0 ξ = m.leadW σ 0 (fun k => a k b) (fun k => x k b) := by
  simp only [outW, leadW, retainM, Clock.retain, one_mul]
  refine sum_congr rfl fun j _ => congrArg (m.coeff j * ·) ?_
  have hi := m.use j
  cases b
  · exact (mat_initialW σ (Or.inl hi) ξ).trans (h.fwd hi (Nat.zero_le T))
  · exact (mat_initialW σ (Or.inr hi) ξ).trans (h.bwd hi (Nat.zero_le T))

lemma offW (h : net.ProbeW σ T w 0 x ξ) : m.outW σ T 0 ξ = 0 := by
  simp [m.initialW h, leadW]

lemma selectW (p : m.Pick) {k : Mat} (hk : m.key p.i = k)
    {a : Mat → ℝ} (ha : a k = 1) (hz : ∀ l, l ≠ k → a l = 0) (ξ : net.Noise T) :
    m.leadW σ t a (fun _ => ξ) =
      m.coeff p.i * (net.retainM σ t k * net.limitW σ T t (m.input p.i) ξ) := by
  rw [leadW, sum_eq_single p.i]
  · rw [hk, ha, one_mul]
  · intro j _ hj
    rw [hz _ (fun h => hj (p.unique j (h.trans hk.symm))), zero_mul, mul_zero, mul_zero]
  · simp

def HitsW (σ : Schedule Mat Vec) (T t : ℕ) :=
  ∃ (a : Mat → ℝ) (x : Mat → net.Noise T), m.leadW σ t a x ≠ 0

lemma hitsW (p : m.Pick) (hk : net.retainM σ t (m.key p.i) ≠ 0)
    (h : ∃ ξ, net.limitW σ T t (m.input p.i) ξ ≠ 0) : m.HitsW σ T t := by
  classical
  obtain ⟨ξ, hξ⟩ := h
  refine ⟨fun k => if k = m.key p.i then 1 else 0, fun _ => ξ, ?_⟩
  rw [m.selectW p rfl (by simp) (fun _ h => by simp [h])]
  exact mul_ne_zero p.ne (mul_ne_zero hk hξ)

end Mix

lemma Channel.leadW {b : Bool} {n : ℕ} (C : net.Channel n b) (i : Fin n) (ξ : net.Noise T) :
    (C.row i).leadW σ 0 C.select (fun _ => ξ) =
      (C.row i).coeff (C.pick i).i * net.limitW σ T 0 (C.src i) ξ := by
  rw [Mix.selectW _ (C.pick i) (C.shared i) (by simp [select]) (fun l h => by simp [select, h])]
  simp [retainM, Clock.retain, src]

theorem joint_projectionsW (hp : net.Poly) (hw : net.WF) (ht : t ≤ T)
    {m : net.Mix false} {d : net.Mix true} (hm : m.HitsW σ T t) (hd : d.HitsW σ T t) :
    ∃ ξ, m.outW σ T t ξ ≠ 0 ∧ d.outW σ T t ξ ≠ 0 := by
  obtain ⟨a, x, ha⟩ := hm
  obtain ⟨b, y, hb⟩ := hd
  let R := rayW σ hp hw 0 (fun k t => if t then b k else a k) (fun k t => if t then y k else x k)
  obtain ⟨r, hr, hr'⟩ := (((m.slopeW R hp ht).eventually_ne ha).and
    ((d.slopeW R hp ht).eventually_ne hb)).exists
  exact ⟨R.pt r, hr, hr'⟩

end TensorEngine.Programs.AdamNet.Net
