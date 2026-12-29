/- One matrix used four times. The fourth input either enlarges the gate span or lies in it. -/
import TensorEngine.Proofs.DyckTracking.ReuseInnovate

open MeasureTheory Set Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (restrRow)

private def fourthProgram (f : ℝ → ℝ) : Program Bool 1 0 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := false
  target _ := true
  time j := j.elim0
  ordered j := j.elim0
  scalar j := j.elim0
  φ k x := if k = 0 then 1 else if k = 3 then f (eg x.1 1) else eg x.1 (k - 1)
  momentClass j := j.elim0

private def fourthUsage (f : ℝ → ℝ) : Usage Bool 1 0 where
  skeleton := fourthProgram f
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

/-- The fourth input repeats a linear combination of the first and third inputs. -/
def liUsage := fourthUsage fun x => 1 + x

/-- The fourth input is the square of the third input. -/
def squareUsage := fourthUsage fun x => x ^ 2

private lemma gate_zero (f : ℝ → ℝ) (u : Row 0) : gate₀ (fourthUsage f) 0 u = 1 := rfl
private lemma gate_one (f : ℝ → ℝ) (u : Row 1) : gate₀ (fourthUsage f) 1 u = eg u 0 := rfl
private lemma gate_two (f : ℝ → ℝ) (u : Row 2) : gate₀ (fourthUsage f) 2 u = eg u 1 := rfl
private lemma gate_three (f : ℝ → ℝ) (u : Row 3) : gate₀ (fourthUsage f) 3 u = f (eg u 1) := rfl

private lemma first_three (f : ℝ → ℝ) : RowPolynomial (fourthUsage f) 3 := by
  intro j hj
  interval_cases j
  · exact ⟨1, fun u => by simp [gate_zero]⟩
  · exact ⟨MvPolynomial.X 0, fun u => by simp [gate_one, eg]⟩
  · exact ⟨MvPolynomial.X 1, fun u => by simp [gate_two, eg]⟩

theorem li_polynomial : RowPolynomial liUsage 3 := first_three _

theorem square_polynomial : RowPolynomial squareUsage 4 := by
  intro j hj
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
  · exact first_three _ _ hj
  · exact ⟨MvPolynomial.X 1 ^ 2, fun u => by simp [squareUsage, gate_three, eg]⟩

private lemma fourth_reusable {K : ℕ} {f : ℝ → ℝ} (hK : K ≤ 4)
    (hm : Measurable f) (hp : PolyBounded fun u : Row 3 => f (eg u 1)) :
    FreeReusable (fourthUsage f) K := by
  refine FreeReusable.of_moment_free ⟨fun k hk => ?_, fun k hk => ?_⟩ fun k hk u v h => ?_
  · have hk := hk.trans_le hK
    interval_cases k
    · exact measurable_const
    · exact (measurable_eg 1 0 :)
    · exact (measurable_eg 2 1 :)
    · exact hm.comp (measurable_eg 3 1)
  · have hk := hk.trans_le hK
    interval_cases k
    · exact PolyBounded.const 1
    · exact polyBounded_eg 0
    · exact polyBounded_eg 1
    · exact hp
  · have hk := hk.trans_le hK
    interval_cases k
    · rfl
    · change gate₀ (fourthUsage f) 1 u = gate₀ (fourthUsage f) 1 v
      rw [gate_one, gate_one]
      simpa [eg] using h ⟨0, by omega⟩ (by simp [fourthUsage])
    · change gate₀ (fourthUsage f) 2 u = gate₀ (fourthUsage f) 2 v
      rw [gate_two, gate_two]
      simpa [eg] using h ⟨1, by omega⟩ (by simp [fourthUsage])
    · change gate₀ (fourthUsage f) 3 u = gate₀ (fourthUsage f) 3 v
      rw [gate_three, gate_three]
      apply congrArg f
      simpa [eg] using h ⟨1, by omega⟩ (by simp [fourthUsage])

lemma li_reusable {K : ℕ} (hK : K ≤ 4) : FreeReusable liUsage K :=
  fourth_reusable hK (measurable_const.add measurable_id) ((PolyBounded.const 1).add (polyBounded_eg 1))

lemma square_reusable : FreeReusable squareUsage 4 :=
  fourth_reusable le_rfl (measurable_id.pow_const 2) ((polyBounded_eg 1).pow 2)

/-- On constant rows the forward gates are 1, t, t². Only the transpose reads t from slot zero. -/
private lemma fourth_indep {f : ℝ → ℝ} {K : ℕ} (hK : K ≤ 4) (hf : 3 < K → ∀ t, f t = t^2) :
    GateIndep (fourthUsage f) K := by
  intro k hk s hsk hcl v hae a ha
  have hc (j : ℕ) (hj : j ∈ s) : Continuous (xg (fourthUsage f) k j) ∧
      ∀ t : ℝ, xg (fourthUsage f) k j (fun _ => t) = if j = 0 then 1 else if j = 3 then t^2 else t := by
    have hjk := hsk j hj
    have hjK := hjk.trans_lt hk
    have hj4 := hjK.trans_le hK
    simp only [show xg (fourthUsage f) k j = (fun u => gate₀ (fourthUsage f) j (restrRow hjk u)) by
      funext u
      rw [xg, dite_eq_left hjk]]
    interval_cases j
    · exact ⟨continuous_const, fun _ => rfl⟩
    · exact ⟨continuous_apply (A := fun _ : Fin k => ℝ) ⟨0, hjk⟩, fun _ => rfl⟩
    · exact ⟨continuous_apply (A := fun _ : Fin k => ℝ) ⟨1, by omega⟩, fun _ => rfl⟩
    · simp only [gate_three, hf hjK]
      exact ⟨(continuous_apply (A := fun _ : Fin k => ℝ) ⟨1, by omega⟩).pow 2, fun _ => rfl⟩
  rw [actLeb_univ_eq] at hae
  have he := Measure.eq_of_ae_eq (f := fun u => ∑ j ∈ s, v j * xg (fourthUsage f) k j u)
    (g := fun _ => 0) hae (continuous_finsetSum _ fun j hj => continuous_const.mul (hc j hj).1)
    continuous_const
  let w (j) := if j ∈ s then v j else 0
  have hsum (t : ℝ) : w 0 + w 1*t + w 2*t + w 3*t^2 = 0 := by
    let g (j : ℕ) := if j = 0 then (1 : ℝ) else if j = 3 then t^2 else t
    have hs : s ⊆ range 4 := fun j hj => mem_range.mpr ((hsk j hj).trans_lt (hk.trans_le hK))
    have hz : ∑ j ∈ range 4, w j * g j = 0 := by
      rw [← sum_subset hs (fun j _ hn => by simp [w, hn])]
      refine (sum_congr rfl fun j hj => ?_).trans (congrFun he (fun _ => t))
      simp [w, hj, (hc j hj).2, g]
    simpa [sum_range_succ, g] using hz
  have h0 : w 0 = 0 := by simpa using hsum 0
  have h12 : w 1 = 0 ∨ w 2 = 0 := by
    by_cases h1 : 1 ∈ s
    · have h2 : 2 ∉ s := fun h2 => Bool.false_ne_true ((cls_eq_iff ..).mp (hcl 1 h1 2 h2)).2.symm
      exact Or.inr (by simp [w, h2])
    · exact Or.inl (by simp [w, h1])
  have ha4 := (hsk a ha).trans_lt (hk.trans_le hK)
  suffices w a = 0 by simpa [w, ha] using this
  rcases h12 with h1 | h2 <;> interval_cases a <;> linarith [hsum 1, hsum (-1)]

lemma li_indep : GateIndep liUsage 3 :=
  fourth_indep (by decide) fun h => absurd h (by decide)

theorem square_positive : ∀ n : PosProfile Bool, ∀ j < 4, 0 < pivot squareUsage n j :=
  pivot_pos_all_of_gateIndep square_reusable (fourth_indep le_rfl fun _ _ => rfl)

theorem square_keep (n : PosProfile Bool) :
    squareUsage.skeleton.keep (moving squareUsage n) 3
      (cls squareUsage.skeleton.mat squareUsage.skeleton.tr 3) = {0, 2} := by
  ext j
  rw [mem_keep_iff_positive square_reusable.borel (square_reusable.growth n) (by decide : 3 < 4)]
  by_cases hj : j < 3
  · have hp := square_positive n j (by omega)
    simp only [hj, hp, and_true, true_and, Finset.mem_insert, Finset.mem_singleton]
    interval_cases j <;> decide
  · simp [hj]
    omega

local notation "cl" => cls liUsage.skeleton.mat liUsage.skeleton.tr

/-- The gates `1`, `z₀`, `z₁` give a reusable program with every pivot positive at every profile, so
`reuse_region` applies to it. -/
theorem li_witness : FreeReusable liUsage 3 ∧ ∀ n : PosProfile Bool, ∀ j < 3, 0 < pivot liUsage n j := by
  exact ⟨li_reusable (by norm_num), pivot_pos_all_of_gateIndep (li_reusable (by norm_num)) li_indep⟩

/-- Adding the gate `1 + z₁`, the sum of two earlier gates of its orientation, makes the fourth pivot zero at every
profile although the first three are positive. -/
theorem li_fails_witness : FreeReusable liUsage 4 ∧ ∀ n : PosProfile Bool,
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
  simp [inpAt_eq_xg, Finset.sum_pair (by decide : (0 : ℕ) ≠ 2), liUsage, xg, gate_zero, gate_two, gate_three, eg,
    restrRow]

end TensorEngine.DyckTracking
