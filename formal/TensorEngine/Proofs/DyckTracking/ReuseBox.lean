/- A profile-independent cube that detects linear combinations of gates, including the coefficients
   of population regression residuals. -/
import TensorEngine.Proofs.DyckTracking.ReuseLeast

open MeasureTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0}

local notation "cl" => cls U.skeleton.mat U.skeleton.tr

variable (U) in
/-- The inputs of one orientation among the first `k + 1`. -/
def classBlock (k : ℕ) (w : Fin (2 * M)) : Finset ℕ := (range (k + 1)).filter fun a => cl a = w

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma mem_classBlock {a : ℕ} {w : Fin (2 * M)} : a ∈ classBlock U k w ↔ a ≤ k ∧ cl a = w := by
  simp [classBlock]

private def boxKernel (s : Finset ℕ) (F : ℕ → Row k → ℝ) (r : ℕ) : Submodule ℝ (s → ℝ) where
  carrier := {v | ∀ᵐ u ∂(volume : Measure (Row k)), ‖u‖ ≤ r → ∑ a : s, v a * F a u = 0}
  zero_mem' := ae_of_all _ fun _ _ => by simp
  add_mem' := by
    intro v w hv hw
    simp only [Set.mem_ofPred_eq] at hv hw ⊢
    filter_upwards [hv, hw] with u hu hu' hr
    simp only [Pi.add_apply, add_mul, sum_add_distrib, hu hr, hu' hr, add_zero]
  smul_mem' := by
    intro c v hv
    simp only [Set.mem_ofPred_eq] at hv ⊢
    filter_upwards [hv] with u hu hr
    simp only [Pi.smul_apply, smul_eq_mul, mul_assoc, ← mul_sum, hu hr, mul_zero]

/-- The kernels on nested cubes stabilize at their intersection. -/
private lemma detects (s : Finset ℕ) (F : ℕ → Row k → ℝ) :
    ∃ r : ℕ, ∀ R : ℝ, r ≤ R → ∀ v : ℕ → ℝ,
      (∀ᵐ u ∂(volume : Measure (Row k)).restrict (Metric.closedBall 0 R), ∑ a ∈ s, v a * F a u = 0) →
      ∀ᵐ u ∂volume, ∑ a ∈ s, v a * F a u = 0 := by
  let L := boxKernel s F
  obtain ⟨_, ⟨r, rfl⟩, hmin⟩ := wellFounded_lt.has_min (Set.range fun i => Module.finrank ℝ (L i))
    (Set.range_nonempty _)
  have he (m : ℕ) : L (max m r) = L r := by
    apply Submodule.eq_of_le_of_finrank_le
    · intro v hv
      change ∀ᵐ u ∂(volume : Measure (Row k)), ‖u‖ ≤ (max m r : ℕ) → ∑ a : s, v a * F a u = 0 at hv
      change ∀ᵐ u ∂(volume : Measure (Row k)), ‖u‖ ≤ r → ∑ a : s, v a * F a u = 0
      filter_upwards [hv] with u hu hr
      exact hu (hr.trans (by exact_mod_cast le_max_right m r))
    · exact le_of_not_gt (hmin _ ⟨max m r, rfl⟩)
  refine ⟨r, fun R hR v hv => ?_⟩
  rw [ae_restrict_iff' measurableSet_closedBall] at hv
  have hv' : (fun a : s => v a) ∈ L r := by
    change ∀ᵐ u ∂(volume : Measure (Row k)), ‖u‖ ≤ r → ∑ a : s, v a * F a u = 0
    filter_upwards [hv] with u hu hr
    rw [sum_coe_sort s (fun a => v a * F a u)]
    exact hu (mem_closedBall_zero_iff.mpr (hr.trans hR))
  have hall : ∀ᵐ u ∂(volume : Measure (Row k)), ∀ m : ℕ,
      ‖u‖ ≤ (max m r : ℕ) → ∑ a : s, v a * F a u = 0 :=
    ae_all_iff.mpr fun m => show (fun a : s => v a) ∈ L (max m r) by
      rw [he]
      exact hv'
  filter_upwards [hall] with u hu
  obtain ⟨m, hm⟩ := exists_nat_ge ‖u‖
  rw [← sum_coe_sort s (fun a => v a * F a u)]
  exact hu m (hm.trans (by exact_mod_cast le_max_left m r))

variable (U) in
/-- A common quadratic-form floor for the gates through step `k`, by orientation. -/
def GateFloor (k : ℕ) (μ : Measure (Row k)) (c : ℝ) : Prop :=
  ∀ w : Fin (2 * M), ∀ v : ℕ → ℝ, c * ∑ a ∈ classBlock U k w, v a ^ 2 ≤
    ∫ u, (∑ a ∈ classBlock U k w, v a * xg U k a u) ^ 2 ∂μ

/-- Gate independence is already witnessed on a fixed bounded cube. -/
theorem gateFloor_box (h : FreeReusable U K) (hli : GateIndep U K) (hk : k < K) :
    ∃ r b : ℝ, 1 ≤ r ∧ 0 < b ∧ GateFloor U k (volume.restrict (Metric.closedBall 0 r)) b := by
  choose r hr using fun w => detects (classBlock U k w) (xg U k)
  let R : ℝ := 1 + ∑ w, (r w : ℝ)
  let μ : Measure (Row k) := volume.restrict (Metric.closedBall 0 R)
  have hR : 1 ≤ R := le_add_of_nonneg_right (by positivity)
  have hle (w) : (r w : ℝ) ≤ R :=
    (single_le_sum (f := fun w => (r w : ℝ)) (fun _ _ => by positivity) (mem_univ w)).trans
      (le_add_of_nonneg_left zero_le_one)
  obtain ⟨A, d, -, hg⟩ := h.gate_osc_all
  have hos (a : ℕ) (ha : a ≤ k) : Osc A d (touched U a) (xg U k a) := by
    rw [show xg U k a = (fun u => gate₀ U a (GenX.restrRow ha u)) by
      funext u
      simp [xg, ha]]
    exact osc_restrict ha (hg a (ha.trans_lt hk))
  have hint (w) (a) (ha : a ∈ classBlock U k w) (b) (hb : b ∈ classBlock U k w) :
      Integrable (fun u => xg U k a u * xg U k b u) μ := by
    have h₁ := hos a (mem_classBlock.mp ha).1
    have h₂ := hos b (mem_classBlock.mp hb).1
    have hA := h₁.nonneg
    have hi : Integrable (fun _ => (A * (1 + R) ^ d) * (A * (1 + R) ^ d)) μ :=
      integrableOn_const (C := (A * (1 + R) ^ d) * (A * (1 + R) ^ d)) measure_closedBall_lt_top.ne
    apply hi.mono' (h₁.meas.mul h₂.meas).aestronglyMeasurable
    filter_upwards [ae_restrict_mem measurableSet_closedBall] with u hu
    have hx := mem_closedBall_zero_iff.mp hu
    rw [Real.norm_eq_abs, Pi.mul_apply, abs_mul]
    exact (mul_le_mul (h₁.growth u) (h₂.growth u) (abs_nonneg _) (by positivity)).trans (by gcongr)
  have hper (w) : ∃ c : ℝ, 0 < c ∧ ∀ v : ℕ → ℝ, c * ∑ a ∈ classBlock U k w, v a ^ 2 ≤
      ∫ u, (∑ a ∈ classBlock U k w, v a * xg U k a u) ^ 2 ∂μ := by
    obtain ⟨c, hc, hcf⟩ := gram_floor (F := xg U k) (s := classBlock U k w) (μ := fun _ : Unit => μ)
      (β := μ) (fun _ => le_rfl) (hint w) (fun v hv => by
        apply hli k hk _ (fun a ha => (mem_classBlock.mp ha).1) (fun a ha b hb => by
          rw [(mem_classBlock.mp ha).2, (mem_classBlock.mp hb).2]) v
        rw [actLeb_univ_eq]
        exact hr w R (hle w) v hv) fun _ v => integrable_sq_sum (hint w) v
    exact ⟨c, hc, hcf ()⟩
  choose c hc hcf using hper
  obtain ⟨b, hb, hbc⟩ := exists_pos_le_fin c hc
  exact ⟨R, b, hR, hb, fun w v =>
    (mul_le_mul_of_nonneg_right (hbc w) (sum_nonneg fun _ _ => sq_nonneg _)).trans (hcf w v)⟩

end TensorEngine.DyckTracking
