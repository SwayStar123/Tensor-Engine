/- Population rows of a step with a null pivot, and the classes a step leaves unread. -/
import TensorEngine.Proofs.DyckTracking.Link

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

open GenX.NonSmooth
variable {a : C} {p : ℕ} {A : ℝ} {w : ℕ → ℝ} {f : Row (k+1) → ℝ}
local notation "γ" => gaussianReal 0 1

def drop (f : Row (k+1) → ℝ) (u : Row k) := f (append u 0)

lemma drop_meas (hf : Measurable f) : Measurable (drop f) :=
  hf.comp ((measurable_snoc _).comp (measurable_id.prodMk measurable_const))

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma Reads.drop (hf : Reads U a f) : Reads U a (drop f) := by
  intro u v h
  apply hf
  intro i
  cases i using Fin.lastCases with
  | last => simp [append]
  | cast j => simpa [append] using h j

/-- A function reading a class other than the new output ignores the new coordinate. -/
lemma reads_append_eq (hne : a ≠ outC) (hf : Reads U a f) (u : Row k) (y : ℝ) : f (append u y) = drop f u := by
  apply hf
  intro i
  cases i using Fin.lastCases with
  | last => exact fun hc => (hne hc.symm).elim
  | cast j => simp [append]

/-- The population step at one profile, as a step of the one-profile family. -/
lemma point_step (h : Admissible U K) {n : PosProfile C} (hj : Jetted U K (fun _ : Unit => n)) (hk : k < K) :
    ∃ ρ, BoundedStep U (fun _ : Unit => n) ρ k := by
  have hbr : ∀ j < k+1, Branched U (fun _ : Unit => n) (fun _ => size U (k+1) n) j := fun j hj _ =>
    (h.pivot_nonneg (hj.trans_le (Nat.succ_le_of_lt hk)) n).eq_or_lt.imp (fun hz _ => hz.symm) fun hp _ => hp
  exact ⟨_, (dyck_population h hj (h.toReusable.mapsCtl (fun _ => one_le_size) ⟨_, fun _ => le_rfl⟩)
    hbr (Nat.succ_le_of_lt hk) fun _ => le_rfl).steps k (Nat.lt_succ_self k)⟩

/-- A population step with zero pivot appends the zero coordinate. -/
lemma dead_extend (h : Admissible U K) (hk : k < K) (i : Region U K R) (hj : Jetted U K (fun _ : Unit => i.val))
    (hz : pivot U i.val k = 0) (u : Row k) (z : ℝ) : extend (meanAt U i.val k) (scale i k) (u, z) = append u 0 := by
  obtain ⟨_,_,_,l,_,-,-,-,-,hs⟩ := point_step h hj hk
  have hc : l () ≤ √(pivot U i.val k) ∨ (√(pivot U i.val k) = 0 ∧ meanAt U i.val k = 0) :=
    hs.branch_at inside_zero ()
  rw [hz, sqrt_zero] at hc
  have hm := (hc.resolve_left (not_le_of_gt (hs.low_pos ()))).2
  simp [extend, scale, hz, hm]

/-- A population step with zero pivot has a gate that vanishes almost everywhere at the population scalars. -/
lemma gate_ae_zero (h : Admissible U K) (hk : k < K) (i : Region U K R) (hj : Jetted U K (fun _ : Unit => i.val))
    (hz : pivot U i.val k = 0) :
    (fun u => gate U k u (thetaStar U i.val k)) =ᵐ[laws U K R k i] 0 :=
  gate_ae_zero_of h.simple h.borel (hj.frozenPoly i.val ⟨(), rfl⟩) hk hz

/-- A gate that vanishes on the input rows at the empirical scalars makes the empirical scale and slope zero. -/
lemma dead_hats (y : Sample U K R k)
    (hg : ∀ j : Fin (Width y.i.val), j.val < width y.i inC → gate U k (rows y j) (thetaHat y) = 0) :
    scaleHat y = 0 ∧ slopeHat y t = 0 := by
  have he : emp y inC (fun u => gate U k u (thetaHat y) ^ 2) = 0 := by
    unfold emp
    rw [winAvg_congr _ (h := fun _ => 0) fun i hi => by simp [hg i hi]]
    simp [winAvg]
  have hc : emp y inC (tag t fun u => gate U k u (thetaHat y)) = 0 := by
    unfold emp
    rw [winAvg_congr _ (h := fun _ => 0) fun i hi => by simp [tag, hg i hi]]
    simp [winAvg]
  exact ⟨by rw [scaleHat, he, sqrt_zero], by rw [slopeHat, hc, mul_zero, zero_div]⟩

/-- A step whose input gate vanishes on the rows appends the zero coordinate on its output class. -/
lemma dead_row (ht : Link U k t) (h : Admissible U K) (hk : k < K) (x : Sample U K R (k+1))
    (hg : ∀ j : Fin (Width x.i.val), j.val < width x.i inC → gate U k (rows x.prev j) (thetaHat x.prev) = 0)
    (j : Fin (Width x.i.val)) (hj : j.val < width x.i outC) : rows x j = append (rows x.prev j) 0 := by
  obtain ⟨hs, hl⟩ := dead_hats (t := t) x.prev hg
  have hh := active_link ht h hk x.prev (lastCol x.e) ⟨j, hj⟩
  dsimp only at hh
  have hi : rows (push x.prev (lastCol x.e)) j = rows x j :=
    congrArg (fun E => U.skeleton.resampled .input x.i.val E j) (snocCol_initCol x.e)
  have hcast : Fin.castLE (le_outerWidth x.prev.i.val.val outC) (⟨j, hj⟩ : Fin (width x.prev.i outC)) = j := rfl
  rw [hcast, hs, hl] at hh
  rw [← hi, hh]
  simp

lemma null_fiber (h : Admissible U K) (hk : k < K) (i : Region U K R) (hj : Jetted U K (fun _ : Unit => i.val))
    {f : Row (k+1) → ℝ} (hz : f =ᵐ[laws U K R (k+1) i] 0) :
    ∀ᵐ u ∂laws U K R k i, ∀ᵐ z ∂γ, f (extend (meanAt U i.val k) (scale i k) (u,z)) = 0 := by
  obtain ⟨_,_,_,_,_,-,-,-,-,hs⟩ := point_step h hj hk
  have hn : laws U K R (k+1) i = ((laws U K R k i).prod γ).map (extend (meanAt U i.val k) (scale i k)) :=
    hs.next () 0 inside_zero
  rw [hn] at hz
  have hm : Measurable (extend (meanAt U i.val k) (scale i k)) :=
    measurable_population_step (p := moving U i.val) h.borel hk
  exact Measure.ae_ae_of_ae_prod (ae_of_ae_map hm.aemeasurable hz)

end TensorEngine.DyckTracking
