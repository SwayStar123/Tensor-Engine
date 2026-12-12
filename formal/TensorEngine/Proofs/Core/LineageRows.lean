/- A concrete common model for both weak reads. In a row split into equal
   halves, (m,d) represents m+d on one half and m−d on the other. The
   Euclidean norm of (m,d) is exactly the entry RMS, at every even width. -/
import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.Core.Lineage

namespace TensorEngine.Core.Lineage.Example

open Filter
noncomputable section

abbrev Row := EuclideanSpace ℝ (Fin 2)
def unit : Row := !₂[1, 0]
def contrast : Row := !₂[0, 1]

private theorem energy (x : Row) : ‖x‖ ^ 2 = x 0 ^ 2 + x 1 ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two]

private def coord (i : Fin 2) : Row →ₗ[ℝ] ℝ where
  toFun x := x i
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

private def center : Row →ₗ[ℝ] Row :=
  (coord 1).smulRight contrast

private theorem centered (x : Row) : ‖center x‖ ^ 2 = x 1 ^ 2 := by
  simp [energy, center, coord, contrast]
  rfl

private def rows : Rows Row where
  center _ := center
  contract _ x := by
    apply le_of_sq_le_sq _ (norm_nonneg _)
    rw [centered, energy]
    exact le_add_of_nonneg_left (sq_nonneg _)
  count t := 2 * (⌊t⌋₊ + 1 : ℝ)

private theorem grows : Tendsto rows.count atTop atTop := by
  have h : Tendsto (fun t : ℝ => (⌊t⌋₊ : ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp tendsto_nat_floor_atTop
  refine tendsto_atTop_mono (fun t => ?_) h
  · change (⌊t⌋₊ : ℝ) ≤ 2 * ((⌊t⌋₊ : ℝ) + 1)
    linarith [Nat.cast_nonneg (α := ℝ) ⌊t⌋₊]

private def piece (l r : Rat) (z : ℝ) := (l : ℝ) * min z 0 + (r : ℝ) * max z 0

private theorem piece_scale (l r : Rat) (c z : ℝ) (hc : 0 < c) :
    piece l r (c*z) = c * piece l r z := by
  unfold piece
  rw [← mul_zero c, ← mul_min_of_nonneg _ _ hc.le, ← mul_max_of_nonneg _ _ hc.le]
  simp only [mul_zero]
  ring

private def halves (l r : Rat) (x : Row) : Row :=
  let u := piece l r (x 0 + x 1)
  let v := piece l r (x 0 - x 1)
  ((u+v)/2) • unit + ((u-v)/2) • contrast

private def model (k : Key) : Assignment Row k where
  src i _ := if i = (0,0) then unit else contrast
  bounded i := tendsto_const_nhds.isBigO_one ℝ
  unit := unit
  norm_unit := by simp [unit, EuclideanSpace.norm_eq, Fin.sum_univ_two]
  uniform _ := rfl
  obs _ := if k = (0,0) then coord 0 else coord 1
  bound := by
    refine ⟨1, Eventually.of_forall fun _ x => ?_⟩
    rw [one_mul]
    apply le_of_sq_le_sq _ (norm_nonneg _)
    rw [energy, Real.norm_eq_abs, sq_abs]
    split
    · exact le_add_of_nonneg_right (sq_nonneg _)
    · exact le_add_of_nonneg_left (sq_nonneg _)
  target := Eventually.of_forall fun _ => by split <;> rfl
  bend := halves
  cont l r := by
    unfold halves piece
    fun_prop
  homogeneous l r c hc x := by
    simp only [halves, PiLp.smul_apply, smul_eq_mul, ← mul_add, ← mul_sub,
      piece_scale l r c _ hc, smul_add, smul_smul, mul_div_assoc]
  const l r c := by
    have e : piece l r c = (branch l r c : ℝ) := by
      unfold piece branch
      split
      · rename_i h
        have h' : (c : ℝ) < 0 := by exact_mod_cast h
        simp [min_eq_left h'.le, max_eq_right h'.le]
      · rename_i h
        have h' : 0 ≤ (c : ℝ) := by exact_mod_cast not_lt.mp h
        simp [min_eq_right h', max_eq_left h']
    simp [halves, unit, e, add_self_div_two]

def shifted : Term :=
  .add (.source (0,0) [[[]]] false false) (.source (1,0) [[[]]] true false)

def write : Term :=
  .add (.source (1,0) [[[]]] false false) (.source (0,0) [[[]]] true false)

/-- The witnesses have a nonzero centred input, the same actual entrywise
    two-slope map, and arbitrarily large statistics, not just satisfiable tags. -/
theorem inhabited :
    ∀ f ∈ [Failure.mean, .write],
    ∃ (a : Assignment Row f.target) (r : Rows Row),
      Valid a (normal (if f = .mean then shifted else write)) ∧
      RowLaw a r (normal (if f = .mean then shifted else write)) [("width",1)] 0
        ⟨f,[("width",1)],0⟩ ∧
      Tendsto r.count atTop atTop ∧
      (∀ t, a.src (1,0) t = contrast ∧ r.center t contrast = contrast ∧ ‖contrast‖ = 1) ∧
      a.bend = halves ∧
      accepts (normal (if f = .mean then shifted else write)) [("width",1)] 0
        ⟨f,[("width",1)],0⟩ = true := by
  intro f hf
  refine ⟨model _, rows, ?_, ?_, grows, ?_, rfl, ?_⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl
    · change Valid (model (0,0)) (.add (.mul 1 [] (.source (1,0) [[[]]] true false))
        (.mul 1 [] (.source (0,0) [[[]]] false false)))
      exact ⟨fun _ => Eventually.of_forall fun _ => rfl, by simp [Valid]⟩
    · change Valid (model (1,0)) (.add (.mul 1 [] (.source (0,0) [[[]]] true false))
        (.mul 1 [] (.source (1,0) [[[]]] false false)))
      exact ⟨fun _ => Eventually.of_forall fun _ => rfl, by simp [Valid]⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl
    · refine ⟨by simp, fun _ => ⟨fun t x => ?_, fun _ => grows, by simp⟩⟩
      change x 0 ^ 2 ≤ ‖x‖ ^ 2 - ‖center x‖ ^ 2
      rw [centered, energy, add_sub_cancel_right]
    · simp [RowLaw]
  · intro t
    refine ⟨rfl, ?_, ?_⟩
    · change (1 : ℝ) • contrast = contrast
      exact one_smul _ _
    · simp [contrast, EuclideanSpace.norm_eq, Fin.sum_univ_two]
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl <;> decide +kernel

end
end TensorEngine.Core.Lineage.Example
