/- A common compatible family of shift tables for an entire set of profiles.
   Its parameters satisfy both a fixed box and the active-pair tree budgets. -/
import TensorEngine.Proofs.DyckTracking.PopFloor
import TensorEngine.Proofs.DyckTracking.WeightFrame

open MeasureTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs VardimReal.Forward PathJet

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k L : ℕ}
  {U : Usage C M 0} {N : ι → PosProfile C} {a : ι → Entries k}
  {R : Row k →L[ℝ] Row k} {D : ℝ}

section Linear

omit [Fintype C] [Nonempty C] in
lemma pulls_linear (U : Usage C M 0) (R : Row k →L[ℝ] Row k) (s t : ℝ)
    (a b : Entries k) (z : Row k) :
    pulls U R (fun j => s * a j - t * b j) z = s • pulls U R a z - t • pulls U R b z := by
  ext j
  simp only [pulls, induced, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mul_sum, ← sum_sub_distrib]
  refine sum_congr rfl fun r hr => ?_
  simp only [entry, dite_eq_left j.isLt, dite_eq_left ((U.mem_partners.mp hr).1.trans j.isLt)]
  ring

omit [Fintype C] [Nonempty C] in
lemma Respects.linear {a b : Entries k} (ha : Respects U R a) (hb : Respects U R b) (s t : ℝ) :
    Respects U R (fun j => s * a j - t * b j) := by
  filter_upwards [ha, hb] with z hz hz'
  rw [pulls_linear, map_sub, map_smul, map_smul, hz, hz']

omit [Fintype C] [Nonempty C] in
private lemma respects_zero (U : Usage C M 0) (R : Row k →L[ℝ] Row k) : Respects U R 0 := by
  refine ae_of_all _ fun z => ?_
  have e : pulls U R 0 z = 0 := by
    ext j
    simp [pulls, induced, entry]
  rw [e, map_zero]

end Linear

structure Adapted (U : Usage C M 0) (cost : ι → ℕ → ℕ → ℝ) (a : ι → Entries k)
    (R : Row k →L[ℝ] Row k) (B : Table L) (P : ι → Knobs L) (E : ℝ) : Prop where
  pos : 0 < E
  comp : ∀ d, R d = d → Compatible U B d R (xg U k)
  base : ∀ i, (P i).1 = 0
  box : ∀ i, ‖P i‖ ≤ E
  active : ∀ i l (j : Fin k), ∀ r ∈ U.partners j, B l j r ≠ 0 →
    |(P i).2 l| ≤ E * cost i j r
  sum : ∀ i z, ∑ l, (P i).2 l • field U B (xg U k) l (R z) = pulls U R (a i) z

/-- Apply weighted elimination to the linear space of compatible tables, not to the
nonlinear family of actual normal-equation solutions. -/
theorem table_frame (h : FreeReusable U K) (hk : k < K) (m : PosProfile C)
    (cost : ι → ℕ → ℕ → ℝ) (hD : 0 < D) (hr : ∀ i, Respects U (project U m k) (a i))
    (hbox : ∀ i j r, |entry (a i) j r| ≤ D) (hprice : ∀ i j r, |entry (a i) j r| ≤ D * cost i j r) :
    ∃ (L : ℕ) (B : Table L) (P : ι → Knobs L) (E : ℝ), Adapted U cost a (project U m k) B P E := by
  let R := project U m k
  obtain ⟨L, b, c, hc, hb, hf⟩ := weight_frame (Respects U R) (respects_zero _ _)
    (fun _ _ ha hb t => by simpa only [one_mul] using ha.linear hb 1 t)
    (fun _ ha t => by simpa only [zero_mul, sub_zero] using ha.linear ha t 0)
  let w (i : ι) (j : Fin k × Fin k) := min D (D * cost i j.1 j.2)
  have he (i) (j : Fin k × Fin k) : |a i j| ≤ w i j := by
    simpa [entry, w] using le_min (hbox i j.1 j.2) (hprice i j.1 j.2)
  choose p hp hle using fun i => hf (w i) (a i) (hr i) (he i)
  let q (i : ι) (l : Fin L) := if b l = 0 then 0 else p i l
  let E := 1 + c * D
  have hE : 0 < E := by
    unfold E
    positivity
  have hn (i l j) (hj : b l j ≠ 0) : |q i l| ≤ c * w i j := by
    rw [show q i l = p i l from ite_eq_right (fun e => hj (congrFun e j))]
    exact hle i l j hj
  refine ⟨L, fun l => entry (b l), fun i => (0, q i), E, hE,
    fun d hd => ⟨project_past, project_proj h hk.le, hd, hb⟩, fun _ => rfl, fun i => ?_, ?_, ?_⟩
  · rw [Prod.norm_def, norm_zero]
    refine max_le hE.le ((pi_norm_le_iff_of_nonneg hE.le).mpr fun l => ?_)
    rw [Real.norm_eq_abs]
    by_cases h0 : b l = 0
    · simpa [q, h0] using hE.le
    obtain ⟨j, hj⟩ := Function.ne_iff.mp h0
    exact (hn i l j hj).trans ((mul_le_mul_of_nonneg_left (min_le_left _ _) hc).trans
      (le_add_of_nonneg_left zero_le_one))
  · intro i l j r hr he'
    have hlt := (U.mem_partners.mp hr).1.trans j.isLt
    simp only [entry, dite_eq_left j.isLt, dite_eq_left hlt] at he'
    refine (hn i l (j, ⟨r, hlt⟩) he').trans ((mul_le_mul_of_nonneg_left (min_le_right _ _) hc).trans ?_)
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one)
      (nonneg_of_mul_nonneg_right ((abs_nonneg _).trans (hprice i j r)) hD)
  · intro i z
    ext j
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, field, mul_sum, pulls, induced]
    rw [sum_comm]
    refine sum_congr rfl fun r hr => ?_
    have hlt := (U.mem_partners.mp hr).1.trans j.isLt
    simp only [entry, dite_eq_left j.isLt, dite_eq_left hlt, ← mul_assoc, ← sum_mul]
    refine congrArg (· * _) (Eq.trans ?_ (hp i (j, ⟨r, hlt⟩)))
    exact sum_congr rfl fun l _ => by by_cases h0 : b l = 0 <;> simp [q, h0]

theorem Ready.adapt (h : FreeReusable U K) (hk : k < K) (ha : Ready U N a D) (m : PosProfile C) :
    ∃ (L : ℕ) (B : Table L) (P : ι → Knobs L) (E : ℝ),
      Adapted U (fun i => U.refocusSum (N i)) a (project U m k) B P E :=
  table_frame h hk m _ ha.pos (fun i => (ha.fits i).respects h hk m) ha.box ha.price

end TensorEngine.DyckTracking.AllRoots
