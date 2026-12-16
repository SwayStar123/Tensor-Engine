/- Witnesses for P486 Corollary 2*(2): the gates 1, z₀, z₁ of one matrix used forward, transposed, forward are
   independent, so every pivot is positive at every profile; adding the gate 1 + z₁ makes the fourth pivot zero. -/
import TensorEngine.Proofs.DyckTracking.ReuseLeast

open MeasureTheory Set Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (restrRow)

/-- One matrix `A`: `A·1`, then `Aᵀ z₀`, then `A z₁`, then `A (1 + z₁)`; no scalars. -/
def liProgram : Program Bool 1 0 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := false
  target _ := true
  time j := j.elim0
  ordered j := j.elim0
  scalar j := j.elim0
  φ k x := if k = 0 then 1 else if k = 3 then 1 + eg x.1 1 else eg x.1 (k - 1)
  momentClass j := j.elim0

def liUsage : Usage Bool 1 0 where
  skeleton := liProgram
  reads k := if k = 1 then {0} else if k = 2 ∨ k = 3 then {1} else ∅
  causal := by
    intro k j hj
    by_cases h1 : k = 1
    · subst h1
      obtain rfl : j = 0 := by simpa using hj
      exact ⟨by decide, rfl⟩
    · by_cases h23 : k = 2 ∨ k = 3
      · obtain rfl : j = 1 := by simpa [h1, h23] using hj
        rcases h23 with rfl | rfl <;> exact ⟨by decide, rfl⟩
      · simp [h1, h23] at hj

lemma li_gate_zero (u : Row 0) : gate₀ liUsage 0 u = 1 := rfl

lemma li_gate_one (u : Row 1) : gate₀ liUsage 1 u = eg u 0 := rfl

lemma li_gate_two (u : Row 2) : gate₀ liUsage 2 u = eg u 1 := rfl

lemma li_gate_three (u : Row 3) : gate₀ liUsage 3 u = 1 + eg u 1 := rfl

lemma li_reusable {K : ℕ} (hK : K ≤ 4) : Reusable liUsage K := by
  refine Reusable.of_moment_free ⟨fun k hk => ?_, fun k hk => ?_⟩ fun k hk u v h => ?_
  · have hk := hk.trans_le hK
    interval_cases k
    · exact measurable_const
    · exact (measurable_eg 1 0 :)
    · exact (measurable_eg 2 1 :)
    · exact (measurable_const.add (measurable_eg 3 1) :)
  · have hk := hk.trans_le hK
    interval_cases k
    · exact PolyBounded.const 1
    · exact polyBounded_eg 0
    · exact polyBounded_eg 1
    · exact (PolyBounded.const 1).add (polyBounded_eg 1)
  · have hk := hk.trans_le hK
    interval_cases k
    · rfl
    · change gate₀ liUsage 1 u = gate₀ liUsage 1 v
      rw [li_gate_one, li_gate_one]
      simpa [eg] using h ⟨0, by omega⟩ (by simp [liUsage])
    · change gate₀ liUsage 2 u = gate₀ liUsage 2 v
      rw [li_gate_two, li_gate_two]
      simpa [eg] using h ⟨1, by omega⟩ (by simp [liUsage])
    · change gate₀ liUsage 3 u = gate₀ liUsage 3 v
      rw [li_gate_three, li_gate_three]
      simpa [eg] using h ⟨1, by omega⟩ (by simp [liUsage])

private lemma actLeb_univ_eq (k : ℕ) : actLeb (univ : Finset (Fin k)) = (volume : Measure (Row k)) := by
  rw [actLeb_eq_pi, volume_pi]
  exact congrArg Measure.pi (funext fun j => by simp [actCoord])

instance (k : ℕ) : NeZero (actLeb (univ : Finset (Fin k))) := by
  rw [actLeb_univ_eq]
  infer_instance

private lemma ae_affine {k : ℕ} (i : Fin k) {c₀ c₁ : ℝ}
    (h : ∀ᵐ u ∂actLeb (univ : Finset (Fin k)), c₀ + c₁ * u i = 0) : c₀ = 0 ∧ c₁ = 0 := by
  by_cases h1 : c₁ = 0
  · obtain ⟨u, hu⟩ := h.exists
    simp [h1] at hu
    exact ⟨hu, h1⟩
  · exfalso
    have hz : (volume : Measure (Row k)) {u | u i = -c₀ / c₁} = 0 := Measure.pi_hyperplane _ i _
    rw [actLeb_univ_eq] at h
    have hae : ∀ᵐ u ∂(volume : Measure (Row k)), u i = -c₀ / c₁ := h.mono fun u hu => by
      field_simp
      linarith
    have h2 : (volume : Measure (Row k)) (Set.univ : Set (Row k)) = 0 := by
      have : (Set.univ : Set (Row k)) = {u | u i = -c₀ / c₁} ∪ {u | ¬ u i = -c₀ / c₁} := by
        ext
        simp [em]
      rw [this]
      exact measure_union_null hz (ae_iff.1 hae)
    exact NeZero.ne (volume : Measure (Row k)) (Measure.measure_univ_eq_zero.1 h2)

local notation "cl" => cls liUsage.skeleton.mat liUsage.skeleton.tr

private lemma xg_zero (k : ℕ) (u : Row k) : xg liUsage k 0 u = 1 := by
  simp [xg, li_gate_zero]

private lemma xg_one {k : ℕ} (hk : 1 ≤ k) (u : Row k) : xg liUsage k 1 u = u ⟨0, hk⟩ := by
  simp [xg, hk, li_gate_one, eg, restrRow]
  rfl

private lemma xg_two {k : ℕ} (hk : 2 ≤ k) (u : Row k) : xg liUsage k 2 u = u ⟨1, hk⟩ := by
  simp [xg, hk, li_gate_two, eg, restrRow]
  rfl

private lemma xg_three (u : Row 3) : xg liUsage 3 3 u = 1 + u 1 := by
  simp [xg, li_gate_three, eg, restrRow]

private lemma sum_indicator (s : Finset ℕ) (hs : ∀ a ∈ s, a < 3) (f : ℕ → ℝ) :
    ∑ a ∈ s, f a = (if 0 ∈ s then f 0 else 0) + (if 1 ∈ s then f 1 else 0) + (if 2 ∈ s then f 2 else 0) := by
  have e : ∑ a ∈ s, f a = ∑ a ∈ range 3, if a ∈ s then f a else 0 := by
    rw [← Finset.sum_filter]
    refine sum_congr ?_ fun _ _ => rfl
    ext a
    simp only [Finset.mem_filter, Finset.mem_range]
    exact ⟨fun ha => ⟨hs a ha, ha⟩, fun h => h.2⟩
  rw [e]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add]

/-- The gates `1`, `z₀`, `z₁` of the first three instructions are independent modulo null sets. -/
lemma li_indep : GateIndep liUsage 3 := by
  intro k hk s hsk hcl v hae a ha
  have hs3 : ∀ x ∈ s, x < 3 := fun x hx => (hsk x hx).trans_lt hk
  have hae' : ∀ᵐ u ∂actLeb (univ : Finset (Fin k)),
      ((if 0 ∈ s then v 0 * xg liUsage k 0 u else 0) + (if 1 ∈ s then v 1 * xg liUsage k 1 u else 0)) +
        (if 2 ∈ s then v 2 * xg liUsage k 2 u else 0) = 0 :=
    hae.mono fun u hu => by rwa [sum_indicator s hs3 fun a => v a * xg liUsage k a u] at hu
  by_cases h1 : 1 ∈ s
  · have h0 : 0 ∉ s := fun h0 => absurd (hcl 0 h0 1 h1) (by decide)
    have h2 : 2 ∉ s := fun h2 => absurd (hcl 2 h2 1 h1) (by decide)
    have hk1 : 1 ≤ k := hsk 1 h1
    have := ae_affine ⟨0, hk1⟩ (c₀ := 0) (c₁ := v 1)
      (hae'.mono fun u hu => by simpa [h0, h1, h2, xg_one hk1] using hu)
    have hat : a = 1 := by
      have := hs3 a ha
      interval_cases a <;> simp_all
    subst hat
    exact this.2
  · by_cases h2 : 2 ∈ s
    · have hk2 : 2 ≤ k := hsk 2 h2
      have := ae_affine ⟨1, hk2⟩ (c₀ := if 0 ∈ s then v 0 else 0) (c₁ := v 2)
        (hae'.mono fun u hu => by simpa [h1, h2, xg_zero, xg_two hk2] using hu)
      have hat : a = 0 ∨ a = 2 := by
        have := hs3 a ha
        interval_cases a <;> simp_all
      rcases hat with rfl | rfl
      · simpa [ha] using this.1
      · exact this.2
    · have hat : a = 0 := by
        have := hs3 a ha
        interval_cases a <;> simp_all
      subst hat
      obtain ⟨u, hu⟩ := hae'.exists
      simpa [h1, h2, ha, xg_zero] using hu

/-- The gates `1`, `z₀`, `z₁` give a reusable program with every pivot positive at every profile, so
`reuse_region` applies to it. -/
theorem li_witness : Reusable liUsage 3 ∧ ∀ n : PosProfile Bool, ∀ j < 3, 0 < pivot liUsage n j := by
  refine ⟨li_reusable (by norm_num), fun n j => ?_⟩
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    exact fun hj => pivot_pos_of_gateIndep (li_reusable (by norm_num)) li_indep hj fun i hi => ih i hi (hi.trans hj)

/-- Adding the gate `1 + z₁`, the sum of two earlier gates of its orientation, makes the fourth pivot zero at every
profile although the first three are positive. -/
theorem li_fails_witness : Reusable liUsage 4 ∧ ∀ n : PosProfile Bool,
    (∀ j < 3, 0 < pivot liUsage n j) ∧ pivot liUsage n 3 = 0 := by
  have h := li_reusable (K := 4) le_rfl
  refine ⟨h, fun n => ⟨li_witness.2 n, le_antisymm ?_ (integral_nonneg fun _ => sq_nonneg _)⟩⟩
  have hS : ∀ a ∈ ({0, 2} : Finset ℕ), a < 3 ∧ cl a = cl 3 := fun a ha => by
    rcases Finset.mem_insert.1 ha with rfl | ha
    · exact ⟨by norm_num, by decide⟩
    · obtain rfl := Finset.mem_singleton.1 ha
      exact ⟨by norm_num, by decide⟩
  refine (pivot_le_integral_sq (n := n) h (by norm_num) {0, 2} hS fun _ => 1).trans (le_of_eq ?_)
  refine integral_eq_zero_of_ae (ae_of_all _ fun u => ?_)
  simp only [inpAt_eq_xg, Finset.sum_pair (by decide : (0 : ℕ) ≠ 2), xg_zero, xg_two (by norm_num : 2 ≤ 3),
    xg_three]
  simp

end TensorEngine.DyckTracking
