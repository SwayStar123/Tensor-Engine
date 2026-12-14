import Mathlib.Analysis.SpecificLimits.Normed
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L : ℕ}
  {P : Program C M L} {F : Filter (PosProfile C)}

/-- The rectangular block used by one matrix instruction, in its actual orientation. -/
def activeMatrixIndex (P : Program C M L) (n : PosProfile C) (k : ℕ)
    (i : Fin (n.1 (P.outputClass k))) (j : Fin (n.1 (P.inputClass k))) : Idx M (Width n) :=
  if P.tr k then
    (P.mat k,Fin.castLE (le_outerWidth n.1 (P.inputClass k)) j,
      Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i)
  else
    (P.mat k,Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i,
      Fin.castLE (le_outerWidth n.1 (P.inputClass k)) j)

lemma activeMatrixIndex_injective (P : Program C M L) (n : PosProfile C) (k : ℕ) :
    Function.Injective (fun ij : Fin (n.1 (P.outputClass k)) × Fin (n.1 (P.inputClass k)) =>
      activeMatrixIndex P n k ij.1 ij.2) := by
  rintro ⟨i,j⟩ ⟨i',j'⟩ hij
  cases ht : P.tr k
  · simp only [activeMatrixIndex,ht,Bool.false_eq_true,ite_false,Prod.mk.injEq,true_and] at hij
    exact Prod.ext (Fin.ext (congrArg (fun i : Fin (Width n) => i.val) hij.1))
      (Fin.ext (congrArg (fun i : Fin (Width n) => i.val) hij.2))
  · simp only [activeMatrixIndex,ht,ite_true,Prod.mk.injEq,true_and] at hij
    exact Prod.ext (Fin.ext (congrArg (fun i : Fin (Width n) => i.val) hij.2))
      (Fin.ext (congrArg (fun i : Fin (Width n) => i.val) hij.1))

def activeMatrix (P : Program C M L) (n : PosProfile C) (k : ℕ) (W : Draw M n)
    (i : Fin (n.1 (P.outputClass k))) (j : Fin (n.1 (P.inputClass k))) : ℝ :=
  W (activeMatrixIndex P n k i j)

/-- The cropped active matrix has the law of an iid standard Gaussian family on its own index set. -/
lemma activeMatrix_identDistrib (P : Program C M L) (n : PosProfile C) (k : ℕ) :
    IdentDistrib (fun W : Draw M n => fun ij : Fin (n.1 (P.outputClass k)) × Fin (n.1 (P.inputClass k)) =>
      activeMatrix P n k W ij.1 ij.2) id (matsLaw M (Width n))
      (stdG (Fin (n.1 (P.outputClass k)) × Fin (n.1 (P.inputClass k)))) := by
  refine ⟨(measurable_pi_iff.2 fun ij => measurable_pi_apply
    (activeMatrixIndex P n k ij.1 ij.2)).aemeasurable, aemeasurable_id, ?_⟩
  rw [Measure.map_id]
  exact stdG_map_comp (activeMatrixIndex_injective P n k)

/-- Exponential rectangular Gaussian estimates have every minimum-width power. -/
lemma profile_geom_rate {q : ℝ} (h0 : 0 ≤ q) (h1 : q < 1)
    (m : PosProfile C → ℕ) (hm : ∀ n, minDim n.1 ≤ m n) :
    Rate F (fun n => ENNReal.ofReal (q^(m n))) := by
  intro s
  have hs : Summable (fun j : ℕ => (j : ℝ)^s*q^j) :=
    summable_pow_mul_geometric_of_norm_lt_one s (by simpa only [Real.norm_of_nonneg h0] using h1)
  let A := ∑' j : ℕ, (j : ℝ)^s*q^j
  have hA : 0 ≤ A := tsum_nonneg fun _ => by positivity
  refine ⟨ENNReal.ofReal A,ENNReal.ofReal_ne_top,Filter.Eventually.of_forall fun n => ?_⟩
  let r := minDim n.1
  have hr : 0 < (r : ℝ) := Nat.cast_pos.2 (minDim_pos n.2)
  have hBound : (r : ℝ)^s*q^r ≤ A := hs.le_tsum r fun _ _ => by positivity
  have hq : q^(m n) ≤ q^r := pow_le_pow_of_le_one h0 h1.le (hm n)
  calc
    _ ≤ ENNReal.ofReal (q^r) := ENNReal.ofReal_le_ofReal hq
    _ ≤ ENNReal.ofReal (A/(r : ℝ)^s) := ENNReal.ofReal_le_ofReal
      ((le_div_iff₀ (pow_pos hr _)).2 (by simpa only [mul_comm] using hBound))
    _ = _ := by rw [ENNReal.ofReal_div_of_pos (pow_pos hr _),ENNReal.ofReal_pow hr.le,ENNReal.ofReal_natCast]

/-- Only the active submatrix, not the padded square matrix, enters the tail. -/
lemma activeMatrix_norm_tail (k : ℕ) :
    Rate F fun n => matsLaw M (Width n) {W | ¬ ∀ u : Row (n.1 (P.inputClass k)),
      ∑ i, (∑ j, activeMatrix P n k W i j*u j)^2 ≤
        64*((n.1 (P.inputClass k) : ℝ)+n.1 (P.outputClass k))*∑ j, u j^2} := by
  let m (n : PosProfile C) := n.1 (P.inputClass k)+n.1 (P.outputClass k)
  have ht := profile_geom_rate (F := F) (q := 9*Real.exp (-8)) (by positivity)
    Comp3.nine_exp_lt_one m (fun n => (minDim_le n.1 _).trans (Nat.le_add_right _ _))
  intro s
  obtain ⟨A,hA,hT⟩ := ht s
  refine ⟨A,hA,hT.mono fun n hn => ?_⟩
  letI : MeasureSpace (Draw M n) := ⟨matsLaw M (Width n)⟩
  letI : IsProbabilityMeasure (volume : Measure (Draw M n)) := inferInstanceAs
    (IsProbabilityMeasure (matsLaw M (Width n)))
  let x := P.inputClass k
  let y := P.outputClass k
  let Z (i : Fin (n.1 y)) (j : Fin (n.1 x)) (W : Draw M n) :=
    activeMatrix P n k W i j
  have hInd : iIndepFun (fun q : Fin (n.1 y) × Fin (n.1 x) => Z q.1 q.2)
      (matsLaw M (Width n)) := by
    exact (iIndepFun_pi (X := fun _ => id) (μ := fun _ : Idx M (Width n) => gaussianReal 0 1)
      (fun _ => aemeasurable_id)).precomp (activeMatrixIndex_injective P n k)
  have hLaw (i : Fin (n.1 y)) (j : Fin (n.1 x)) : HasLaw (Z i j) (gaussianReal 0 1) := by
    exact ⟨(measurable_pi_apply _).aemeasurable,
      (measurePreserving_eval (fun _ : Idx M (Width n) => gaussianReal 0 1) (activeMatrixIndex P n k i j)).map_eq⟩
  exact (Comp3.gaussian_rect_opNorm Z hInd hLaw).trans hn

/-- Squared RMS displacement cancels the fan-out denominator, not the input
    denominator. This is the one deterministic operator bridge for both conventions. -/
lemma rms_rectangular_displacement {a b d : ℕ} (ha : 0 < a) (hb : 0 < b) (hd : 0 < d)
    (A : Fin b → Fin a → ℝ) (hA : ∀ u : Row a,
       ∑ i, (∑ j, A i j*u j)^2 ≤ 64*((a : ℝ)+b)*∑ j, u j^2)
    {R Q : ℝ} (hR : (a : ℝ)/b ≤ R) (hQ : (a : ℝ)/d ≤ Q) (u : Row a) :
    avg (fun i : Fin b => (√((d:ℝ)⁻¹)*(∑ j, A i j*u j))^2) ≤
      64*(1+R)*Q*avg (fun j : Fin a => (u j)^2) := by
  have ha' : 0 < (a : ℝ) := Nat.cast_pos.2 ha
  have hb' : 0 < (b : ℝ) := Nat.cast_pos.2 hb
  have hd' : 0 < (d : ℝ) := Nat.cast_pos.2 hd
  have hR' : 0 ≤ R := (div_nonneg ha'.le hb'.le).trans hR
  have hQ' : 0 ≤ Q := (div_nonneg ha'.le hd'.le).trans hQ
  rw [show avg (fun i : Fin b => (√((d:ℝ)⁻¹)*(∑ j, A i j*u j))^2) =
      (b : ℝ)⁻¹*((d:ℝ)⁻¹*∑ i, (∑ j, A i j*u j)^2) by
    simp only [avg,winAvg_eq (le_rfl : b ≤ b),Fin.castLE_refl,mul_pow,Real.sq_sqrt (by positivity),Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.mul_sum,mul_pow,Real.sq_sqrt (by positivity)]]
  rw [avg,winAvg_eq (le_rfl : a ≤ a)]
  simp only [Fin.castLE_refl]
  refine (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hA u) (by positivity)) (by positivity)).trans ?_
  have he : (b : ℝ)⁻¹*((d:ℝ)⁻¹*(64*((a : ℝ)+b)*∑ j, (u j)^2)) =
      (64*(1+(a : ℝ)/b)*((a : ℝ)/d))*((a : ℝ)⁻¹*∑ j, (u j)^2) := by
    field_simp [ha'.ne',hb'.ne',hd'.ne'] <;> ring
  rw [he]
  exact mul_le_mul_of_nonneg_right (mul_le_mul
    (mul_le_mul_of_nonneg_left (by linarith) (by norm_num)) hQ (by positivity) (by positivity)) (by positivity)

/-- At an active output index, outer square normalization cancels padding
    exactly and the physical normalization remains. -/
lemma window_run_active_last (P : Program C M L) (v : Convention) (n : PosProfile C)
    (k : ℕ) (W : Draw M n) (i : Fin (n.1 (P.outputClass k))) :
    let G := P.run v n k W
    let t := P.scalars n G
    let g (j : Fin (n.1 (P.inputClass k))) :=
      P.gate k (G (Fin.castLE (le_outerWidth n.1 (P.inputClass k)) j)) t
    P.run v n (k+1) W (Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i) (Fin.last k) =
      √((n.1 (P.normalizer v k) : ℝ)⁻¹)*(∑ j, activeMatrix P n k W i j*g j) := by
  intro G t g
  let X : GenX.InMap := P.paddedWith v n (fun _ => none)
  let N : ℝ := Width n
  let d : ℝ := n.1 (P.normalizer v k)
  let a := n.1 (P.inputClass k)
  let I := Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i
  have hN : 0 < N := Nat.cast_pos.2 ((n.2 _).trans_le (le_outerWidth n.1 (P.inputClass k)))
  have hd : 0 < d := Nat.cast_pos.2 (n.2 _)
  have hX (j : Fin (Width n)) : GenX.xin X G k j =
      if j.val < a then √(N/d)*P.gate k (G j) t else 0 := by
    have h := window_xin_eq (P := P) (v := v) n (fun _ => none) G (le_rfl : k ≤ k) j
    have he : GenX.restrRow (le_rfl : k ≤ k) (G j) = G j := rfl
    rw [he] at h
    exact h
  have he : (1/√N)*√(N/d) = √(d⁻¹) := by
    rw [Real.sqrt_div hN.le,Real.sqrt_inv]
    field_simp [(Real.sqrt_pos.2 hN).ne',(Real.sqrt_pos.2 hd).ne']
  have hSum (F : Fin (Width n) → ℝ) :
      (∑ j, if j.val < a then F j else 0) = ∑ j : Fin a, F (Fin.castLE (le_outerWidth n.1 (P.inputClass k)) j) := by
    rw [← Finset.sum_filter, filter_val_lt (le_outerWidth n.1 (P.inputClass k)),Finset.sum_map]
    rfl
  unfold Program.run
  simp only [GenX.gvarsT,Fin.snoc_last]
  change (if P.tr k then Ops.linearT (1/√N) (blk W (P.mat k)) (GenX.xin X G k)
      else Ops.linear (1/√N) (blk W (P.mat k)) (GenX.xin X G k)) I = _
  cases ht : P.tr k
  · simp only [ht,Bool.false_eq_true,ite_false,Ops.linear,Ops.dot,Ops.sumFin_eq_sum,blk,hX,activeMatrix,
      activeMatrixIndex]
    have h (j : Fin (Width n)) : W (P.mat k,I,j) * (if j.val < a then √(N/d)*P.gate k (G j) t else 0) =
        √(N/d)*(if j.val < a then W (P.mat k,I,j)*P.gate k (G j) t else 0) := by
      split_ifs <;> ring
    simp_rw [h]
    rw [← Finset.mul_sum, mul_right_comm, mul_comm (√(N/d)) (1/√N),he,hSum] <;> rfl
  · simp only [ht,ite_true,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum,blk,hX,activeMatrix,activeMatrixIndex]
    have h (j : Fin (Width n)) : (if j.val < a then √(N/d)*P.gate k (G j) t else 0)*W (P.mat k,j,I) =
        √(N/d)*(if j.val < a then W (P.mat k,j,I)*P.gate k (G j) t else 0) := by
      split_ifs <;> ring
    simp_rw [h]
    rw [← Finset.mul_sum, mul_right_comm, mul_comm (√(N/d)) (1/√N),he,hSum] <;> rfl

/-- The accumulated masked squared difference grows by at most the new
    coordinate's squared difference, in just its own output class. -/
lemma masked_append_sq_bound (P : Program C M L) (b : C) {k : ℕ}
    (u w : Row k) (x y : ℝ) :
    ‖P.mask b (Fin.snoc u x)-P.mask b (Fin.snoc w y)‖^2 ≤
      ‖P.mask b u-P.mask b w‖^2 + if P.outputClass k = b then (x-y)^2 else 0 := by
  let M := ‖P.mask b u-P.mask b w‖^2 + if P.outputClass k = b then (x-y)^2 else 0
  have hM : 0 ≤ M := by dsimp only [M]; split_ifs <;> positivity
  have hI : ‖P.mask b (Fin.snoc u x)-P.mask b (Fin.snoc w y)‖ ≤ √M := by
    refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i => ?_
    refine Fin.lastCases ?_ (fun j => ?_) i
    · have hl : (P.mask b (Fin.snoc u x)-P.mask b (Fin.snoc w y)) (Fin.last k) =
          if P.outputClass k = b then x-y else 0 := by
        rw [Pi.sub_apply]
        simp only [Program.mask,Fin.val_last,Fin.snoc_last]
        split_ifs <;> simp
      rw [hl]
      by_cases he : P.outputClass k = b
      · rw [if_pos he,Real.norm_eq_abs]
        exact (Real.le_sqrt (abs_nonneg _) hM).2 (by rw [sq_abs]; dsimp only [M]; simp [he])
      · simp only [he,ite_false,norm_zero]
        exact Real.sqrt_nonneg _
    · have he : (P.mask b (Fin.snoc u x)-P.mask b (Fin.snoc w y)) j.castSucc = (P.mask b u-P.mask b w) j := by
        simp only [Pi.sub_apply,Program.mask,Fin.val_castSucc,Fin.snoc_castSucc]
      rw [he]
      refine (norm_le_pi_norm (P.mask b u-P.mask b w) j).trans ?_
      apply (Real.le_sqrt (norm_nonneg _) hM).2
      dsimp only [M]
      apply le_add_of_nonneg_right
      split_ifs <;> positivity
  exact (pow_le_pow_left₀ (norm_nonneg _) hI 2).trans_eq (Real.sq_sqrt hM)

end TensorEngine.BorelFeedback.VarDim
