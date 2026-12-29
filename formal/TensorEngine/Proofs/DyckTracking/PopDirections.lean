/- From bounds in fixed support directions to a simultaneous estimate in every
   direction. A second weighted elimination is needed to preserve small entries. -/
import TensorEngine.Proofs.DyckTracking.PopSource
import TensorEngine.Proofs.DyckTracking.PathProducts

open MeasureTheory Finset
open scoped Matrix Classical

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward PathJet

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k L : ℕ}
  {U : Usage C M 0} {N : ι → PosProfile C} {a : ι → Entries k}
  {B : Table L} {P : ι → Knobs L} {E D A : ℝ} {m : PosProfile C}
  {W : ι → Row k ≃L[ℝ] Row k} {y : ι → Row k}

def charge (w d : Row k) : ℝ := ∑ j, if d j ≠ 0 then w j else 0

lemma uniform_directions {R : Row k →L[ℝ] Row k} {w : ι → Row k}
    (hp : ∀ z, R (R z) = R z) (hw : ∀ i j, 0 ≤ w i j)
    (hd : ∀ d, R d = d → ∃ A : ℝ, 0 ≤ A ∧ ∀ i v, R (W i v) = d → |y i ⬝ᵥ v| ≤ A * charge (w i) d) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i v, y i ⬝ᵥ v ≤ ∑ j, B * w i j * |R (W i v) j| := by
  obtain ⟨L, b, c, hc, hb, hf⟩ := weight_frame (fun z => R z = z) (map_zero R)
    (fun a b ha hb t => show R (a - t • b) = a - t • b by rw [map_sub, map_smul, ha, hb])
    (fun a ha t => show R (t • a) = t • a by rw [map_smul, ha])
  choose A hn hA using fun l => hd (b l) (hb l)
  refine ⟨∑ l, A l * c, sum_nonneg fun _ _ => mul_nonneg (hn _) hc, fun i v => ?_⟩
  let d := R (W i v)
  have he : y i ⬝ᵥ v = y i ⬝ᵥ (W i).symm d := by
    obtain ⟨a, _, ha⟩ := hd 0 (map_zero _)
    have h0 := ha i (v - (W i).symm d) (by rw [map_sub, ContinuousLinearEquiv.apply_symm_apply,
      map_sub, hp, sub_self])
    simpa [dotProduct_sub, charge, sub_eq_zero] using h0
  obtain ⟨p, hp', hle⟩ := hf (fun j => |d j|) d (hp _) (fun _ => le_rfl)
  have hd' : d = ∑ l, p l • b l := by
    ext j
    rw [Finset.sum_apply]
    exact (hp' j).symm
  rw [he, hd', map_sum, dotProduct_sum]
  simp only [map_smul, dotProduct_smul, smul_eq_mul, sum_mul]
  rw [sum_comm (s := (univ : Finset (Fin k)))]
  refine sum_le_sum fun l _ => (le_abs_self _).trans ?_
  rw [abs_mul]
  refine (mul_le_mul_of_nonneg_left (hA l i ((W i).symm (b l)) (by simp [hb l])) (abs_nonneg _)).trans ?_
  unfold charge
  rw [mul_sum, mul_sum]
  refine sum_le_sum fun j _ => ?_
  split
  · rename_i hj
    exact (mul_le_mul_of_nonneg_right (hle l j hj) (mul_nonneg (hn l) (hw i j))).trans_eq
      (by
        unfold d
        ring)
  · rw [mul_zero, mul_zero]
    exact mul_nonneg (mul_nonneg (mul_nonneg (hn _) hc) (hw i _)) (abs_nonneg _)

variable (h : FreeReusable U K) (hk : k < K)
include h hk

private lemma bound_source (ht : Adapted U (fun i => U.refocusSum (N i)) a (project U m k) B P E) (hw : Envelope W A)
    (hg : ∀ i, PolyBounded (predicted U (project U m k) (W i) (a i)))
    (hy : ∀ i v, y i ⬝ᵥ v = ∫ x, predicted U (project U m k) (W i) (a i) x * (v ⬝ᵥ x) ∂stdPi k)
    (d : Row k) (hd : project U m k d = d) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ i v, project U m k (W i v) = d →
      |y i ⬝ᵥ v| ≤ c * charge (fun j => incoming U (N i) k j) d := by
  have hf := prefix_free h hk
  obtain ⟨c, hc, hb⟩ := labelled_bound hw.rapid (ht.comp _ hd) (reads_xg hf)
    (regular_xg hf _) (polynomial_xg hf _) ht.pos.le
  refine ⟨c, hc, fun i v hv => ?_⟩
  let w (l : Fin L) := |(P i).2 l| / E
  have hw0 (l) : 0 ≤ w l := div_nonneg (abs_nonneg _) ht.pos.le
  have hw1 (l) : w l ≤ 1 :=
    (div_le_one ht.pos).mpr ((norm_le_pi_norm (P i).2 l).trans ((norm_snd_le _).trans (ht.box i)))
  have hl (l : Fin L) (j : Fin k) (r) (hr : r ∈ U.partners j) (hn : B l j r ≠ 0) :
      w l ≤ U.refocusSum (N i) j r :=
    (div_le_iff₀ ht.pos).mpr ((ht.active i l j r hr hn).trans_eq (mul_comm _ _))
  let T (t : Fin k) := if d t ≠ 0 then incoming U (N i) k t else 0
  have hT (t) : 0 ≤ T t := by
    unfold T
    split
    · exact incoming_nonneg _ _
    · exact le_rfl
  rw [hy, ← ht.source_moment h hk (W i) i v (hg i), hv]
  refine hb i w hw0 hw1 _ ((norm_fst_le _).trans (ht.box i))
    (fun l => le_of_eq (mul_div_cancel₀ _ ht.pos.ne').symm) _ (sum_nonneg fun _ _ => hT _) ?_
  intro ls hs
  obtain ⟨t, hdt, he⟩ := price_path hw0 hl hs
  exact he.trans ((show incoming U (N i) k t = T t from (ite_eq_left hdt).symm).trans_le
    (single_le_sum (f := T) (fun _ _ => hT _) (mem_univ t)))

/-- Uniform innovation estimate, in the coordinates of the actual hat matrix. -/
lemma Ready.innovations (ha : Ready U N a D) (hw : Envelope (fun i => liftEquiv h hk.le (N i)) A)
    (m : PosProfile C) :
    ∃ (y : ι → Row k) (B : ℝ), 0 ≤ B ∧
      (∀ i v, y i ⬝ᵥ v = ∫ x, xAt U (N i) k k x * (v ⬝ᵥ x) ∂stdPi k) ∧
      ∀ i v, y i ⬝ᵥ v ≤ ∑ j : Fin k, B * incoming U (N i) k j * |hatMat U (N i) k j ⬝ᵥ v| := by
  let R := project U m k
  let W i := liftEquiv h hk.le (N i)
  obtain ⟨_, _, _, _, ht⟩ := ha.adapt h hk m
  obtain ⟨c, _, p, hg⟩ := predict_growth h hk ha.box hw R
  have hp (i) : PolyBounded (predicted U R (W i) (a i)) := ⟨c, p, hg i⟩
  choose y hy using fun i => ShiftBox.moments (predicted_meas h hk R (W i) (a i)) (hp i)
  obtain ⟨B, hB, hb⟩ := uniform_directions (project_proj h hk.le)
    (fun i (j : Fin k) => incoming_nonneg (U := U) (n := N i) k j) (bound_source h hk ht hw hp hy)
  refine ⟨y, B, hB, fun i v => (hy i v).trans ?_, fun i v => ?_⟩
  · refine integral_congr_ae ?_
    filter_upwards [(ha.fits i).predict h hk m] with ξ hξ
    exact congrArg (· * _) hξ
  · have he := hb i v
    rw [project_fixed h hk.le m (N i), project_lift h hk.le] at he
    exact he

end TensorEngine.DyckTracking.AllRoots
