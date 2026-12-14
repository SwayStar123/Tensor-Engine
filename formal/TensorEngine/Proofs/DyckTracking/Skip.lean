/- Population rows of a step with a null pivot, and the classes a step leaves unread. -/
import TensorEngine.Proofs.DyckTracking.Link

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M}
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

/-- A population step with zero pivot appends the zero coordinate. -/
lemma dead_extend (h : Admissible U K) (hk : k < K) (i : Region U K R) (hz : pivot U i.val k = 0) (u : Row k) (z : ℝ) :
    extend (meanAt U i.val k) (scale i k) (u, z) = append u 0 := by
  obtain ⟨_,_,l,_,-,-,-,-,hs⟩ := (dyck_population (N := fun i : Region U K R => i.val)
    (ρ := fun i : Region U K R => size U (k+1) i.val) h hk fun _ => le_rfl).steps k (Nat.lt_succ_self _)
  have hc : l i ≤ √(pivot U i.val k) ∨ (√(pivot U i.val k) = 0 ∧ meanAt U i.val k = 0) :=
    hs.branch_at inside_zero i
  rw [hz, sqrt_zero] at hc
  have hm := (hc.resolve_left (not_le_of_gt (hs.low_pos i))).2
  simp [extend, scale, hz, hm]

/-- A population step with zero pivot has a gate that vanishes almost everywhere. -/
lemma gate_ae_zero (h : Admissible U K) (hk : k < K) (i : Region U K R) (hz : pivot U i.val k = 0) :
    gate U k =ᵐ[laws U K R k i] 0 := by
  have hi := population_resStar_integrable h.borel (h.growth i.val) hk
  filter_upwards [resStar_ae_zero hi hz] with u hu
  exact (h.residual i.val hk u).symm.trans hu

/-- A gate that vanishes on the input rows makes the empirical scale and slope zero. -/
lemma dead_hats (y : Sample U K R k) (hg : ∀ j : Fin (Width y.i.val), j.val < width y.i inC → gate U k (rows y j) = 0) :
    scaleHat y = 0 ∧ slopeHat y t = 0 := by
  have he : emp y inC (fun u => gate U k u ^ 2) = 0 := by
    unfold emp
    rw [winAvg_congr _ (h := fun _ => 0) fun i hi => by simp [hg i hi]]
    simp [winAvg]
  have hc : emp y inC (tag t (gate U k)) = 0 := by
    unfold emp
    rw [winAvg_congr _ (h := fun _ => 0) fun i hi => by simp [tag, hg i hi]]
    simp [winAvg]
  exact ⟨by rw [scaleHat, he, sqrt_zero], by rw [slopeHat, hc, mul_zero, zero_div]⟩

/-- A step whose input gate vanishes on the rows appends the zero coordinate on its output class. -/
lemma dead_row (ht : Link U k t) (h : Admissible U K) (hk : k < K) (x : Sample U K R (k+1))
    (hg : ∀ j : Fin (Width x.i.val), j.val < width x.i inC → gate U k (rows x.prev j) = 0)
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

lemma null_fiber (h : Admissible U K) (hk : k < K) (i : Region U K R) {f : Row (k+1) → ℝ}
    (hz : f =ᵐ[laws U K R (k+1) i] 0) :
    ∀ᵐ u ∂laws U K R k i, ∀ᵐ z ∂γ, f (extend (meanAt U i.val k) (scale i k) (u,z)) = 0 := by
  obtain ⟨_,_,_,_,-,-,-,-,hs⟩ := (dyck_population (N := fun i : Region U K R => i.val)
    (ρ := fun i : Region U K R => size U (k+1) i.val) h hk fun _ => le_rfl).steps k (Nat.lt_succ_self _)
  have hn : laws U K R (k+1) i = ((laws U K R k i).prod γ).map (extend (meanAt U i.val k) (scale i k)) :=
    hs.next i 0 inside_zero
  rw [hn] at hz
  have hm : Measurable (extend (meanAt U i.val k) (scale i k)) :=
    measurable_population_step (p := moving U i.val) h.borel hk
  exact Measure.ae_ae_of_ae_prod (ae_of_ae_map hm.aemeasurable hz)

end TensorEngine.DyckTracking
