import TensorEngine.Proofs.Programs.General.X.Umat
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.BorelFeedback.VarDim.SineDecoder
import TensorEngine.Proofs.BorelFeedback.VarDim.ReturnProjection
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeMoments
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- CE 7.6 square-vs-linear profile (classes c=0 and d=1). -/
def profile76 (j : ℕ) := twoWidths ((j+1)^2-1) j

/-- The last G-input reads only the independent noise G-var directly, and reads the reused matrix via scalars. -/
def program76 (D : Decoder76) : Program (Fin 2) 2 4 where
  mat k := if k = 0 then 1 else 0
  tr k := decide (k = 2)
  source _ := 1
  target _ := 0
  time _ := 2
  ordered := fun _ _ _ => le_rfl
  momentClass _ := 0
  scalar j :=
    if j = 0 then .moment (fun x => D.paired (x.1 0) (x.1 1))
    else if j = 1 then .moment (fun x => x.1 0)
    else if j = 2 then .map (fun t => D.amplitude (fun i => eg t i.val))
    else .map (fun t => D.frequency (fun i => eg t i.val))
  φ k x := if h : k = 2 then
    let a := x.2 ⟨2, h.ge⟩
    let b := x.2 ⟨3, h.ge⟩
    1 + (if b = 0 then 0 else a * Real.sin (eg x.1 0 / b))
    else 1

def decoderProj {l : ℕ} (t : Row l) : Row 2 := fun i => eg t i.val

lemma continuous_decoderProj {l : ℕ} : Continuous (decoderProj (l := l)) := by
  refine continuous_pi fun i => ?_
  unfold decoderProj eg
  split
  · exact continuous_apply _
  · exact continuous_const

lemma decoder76_input (D : Decoder76) (u : Row 2) (t : Row 4) :
    (program76 D).gate 2 u t = 1 + t 2 * Real.sin (u 0 / t 3) := by
  change 1 + (if t 3 = 0 then 0 else t 2 * Real.sin (u 0 / t 3)) = _
  split
  · rename_i he
    simp [he]
  · rfl

def steer76 (D : Decoder76) {N : ℕ} (u : Row N × Row N) (i : Fin N) :=
  let t := decoderInput76 D u.1 u.2
  1 + D.amplitude t * Real.sin (u.1 i / D.frequency t)

lemma steer_meas {D : Decoder76} (h : GoodDecoder76 D) (N : ℕ) :
    Measurable (@steer76 D N) := by
  have hm : Measurable (fun u : Row N × Row N => decoderInput76 D u.1 u.2) := by
    refine measurable_pi_iff.2 fun i => ?_
    fin_cases i
    · refine measurable_winAvg _ fun j => ?_
      have hj : Measurable (fun u : Row N × Row N => (u.1 j,u.2 j)) := by fun_prop
      exact h.1.comp hj
    · exact measurable_winAvg _ fun j => (measurable_pi_apply j).comp measurable_fst
  refine measurable_pi_iff.2 fun i => measurable_const.add ((h.2.2.1.comp hm).mul ?_)
  exact Real.continuous_sin.measurable.comp
    (((measurable_pi_apply i).comp measurable_fst).div (h.2.2.2.1.comp hm))

lemma steer_bound {D : Decoder76} (h : GoodDecoder76 D) {N : ℕ} (u : Row N × Row N) (i : Fin N) :
    |steer76 D u i| ≤ 2 := by
  obtain ⟨hl,hu,_⟩ := h.2.2.2.2.1 (decoderInput76 D u.1 u.2)
  unfold steer76
  dsimp only
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul,abs_of_nonneg hl,abs_one]
  exact (add_le_add le_rfl ((mul_le_of_le_one_right hl (Real.abs_sin_le_one _)).trans hu)).trans_eq
    (by norm_num)

def unitWindow (N m : ℕ) (i : Fin N) := if i.val < m then 1/√(m:ℝ) else 0

lemma unitWindow_sq {m N : ℕ} (hm : 0 < m) (hmN : m ≤ N) : ∑ i, unitWindow N m i ^ 2 = 1 := by
  have hp := Nat.cast_pos (α := ℝ) |>.2 hm
  simp only [unitWindow,ite_pow,zero_pow two_ne_zero,← Finset.sum_filter,filter_val_lt hmN]
  simp [Real.sq_sqrt hp.le,hp.ne']

lemma profile76_dims (j : ℕ) :
    let n := profile76 j
    n.1 0 = Width n ∧ n.1 1 = j+1 ∧ Width n = (j+1)^2 := by
  intro n
  have h0 : n.1 0 = (j+1)^2 := Nat.sub_add_cancel (by exact Nat.one_le_pow _ _ (by omega))
  have h1 : n.1 1 = j+1 := rfl
  have hle : n.1 1 ≤ n.1 0 := by rw [h0,h1]; nlinarith
  have he : n.1 0 = Width n := by
    refine le_antisymm (le_outerWidth n.1 0) (Finset.sup_le fun i _ => ?_)
    fin_cases i
    · exact le_rfl
    · exact hle
  exact ⟨he,h1,he.symm.trans h0⟩

private lemma first_two (D : Decoder76) (n : PosProfile (Fin 2)) (W : Draw 2 n) :
    let P := program76 D
    let x := pairedRows (unitWindow (Width n) (n.1 1)) W
    (∀ i, P.run .input n 2 W i 0 = x.1 i) ∧ (∀ i, P.run .input n 2 W i 1 = x.2 i) := by
  intro P x
  let X : GenX.InMap := P.paddedWith .input n (fun _ => none)
  let N := Width n
  let m := n.1 1
  let v := unitWindow N m
  have hp : 0 < (N:ℝ) := Nat.cast_pos.2 ((n.2 _).trans_le (le_outerWidth n.1 1))
  have hu (w : Fin 2) (i : Fin N) (g : Row N)
      (hg : ∀ l, g l = if l.val < m then √((N:ℝ)/m) * 1 else 0) :
      Ops.linear (1/√(N:ℝ)) (blk W w) g i = rowMap w v W i := by
    rw [Ops.linear_apply,Finset.sum_mul]
    refine Finset.sum_congr rfl fun l _ => ?_
    change W (w,i,l) * g l * _ = W (w,i,l) * unitWindow N m l
    rw [hg,unitWindow,Real.sqrt_div hp.le]
    split
    · field_simp [Real.sqrt_ne_zero'.2 hp]
    · ring
  constructor
  · intro i
    have hh := congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X
      (by decide : 1 ≤ 2) W) i) (Fin.last 0)
    refine hh.trans ((congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X (k := 0) W) i).trans ?_)
    exact hu 1 i (X 0 (P.run .input n 0 W)) (fun _ => rfl)
  · intro i
    refine (congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X (k := 1) W) i).trans ?_
    exact hu 0 i (X 1 (P.run .input n 1 W)) (fun _ => rfl)

private lemma steer_execution (D : Decoder76) (n : PosProfile (Fin 2)) (hn : n.1 0 = Width n)
    (W : Draw 2 n) (i : Fin (Width n)) :
    let P := program76 D
    let G := P.run .input n 2 W
    P.gate 2 (G i) (P.scalars n G) = steer76 D (pairedRows (unitWindow (Width n) (n.1 1)) W) i := by
  intro P G
  let x := pairedRows (unitWindow (Width n) (n.1 1)) W
  let t := P.scalars n G
  let z := decoderInput76 D x.1 x.2
  obtain ⟨h0,h1⟩ := first_two D n W
  have ha : t 0 = z 0 := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) G 0 le_rfl).trans ?_
    change winAvg (n.1 0) (fun l => D.paired (P.run .input n 2 W l 0) (P.run .input n 2 W l 1)) = _
    rw [hn]
    exact congrArg (winAvg (Width n)) (funext fun l => congrArg₂ D.paired (h0 l) (h1 l))
  have hb : t 1 = z 1 := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) G 1 le_rfl).trans ?_
    change winAvg (n.1 0) (fun l => P.run .input n 2 W l 0) = _
    rw [hn]
    exact congrArg (winAvg (Width n)) (funext h0)
  have hc : t 2 = D.amplitude z := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) G 2 le_rfl).trans ?_
    change D.amplitude (decoderProj (prior (2 : Fin 4) t)) = _
    apply congrArg D.amplitude
    funext j
    fin_cases j
    · exact ha
    · exact hb
  have hd : t 3 = D.frequency z := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) G 3 le_rfl).trans ?_
    change D.frequency (decoderProj (prior (3 : Fin 4) t)) = _
    apply congrArg D.frequency
    funext j
    fin_cases j
    · exact ha
    · exact hb
  refine (decoder76_input D (G i) t).trans ?_
  rw [hc,hd,show G i 0 = x.1 i from h0 i]
  rfl

def shift76 (D : Decoder76) {N : ℕ} (m : ℕ) (u : Row N × Row N) :=
  √(N:ℝ) / √(m:ℝ) * winAvg N (fun i => u.2 i * steer76 D u i)

/-- The empirical Stein shift is shared by all return coordinates. -/
lemma return_execution (D : Decoder76) (n : PosProfile (Fin 2)) (hn : n.1 0 = Width n)
    (W : Draw 2 n) (j : Fin (n.1 1)) :
    let P := program76 D
    let N := Width n
    let m := n.1 1
    let v := unitWindow N m
    let x := pairedRows v W
    let l := Fin.castLE (le_outerWidth n.1 1) j
    P.run .input n 3 W l 2 = shift76 D m x + residualRead (steer76 D) l (x,blk (restMap 0 v W) 0) := by
  intro P N m v x l
  let G := P.run .input n 2 W
  let X : GenX.InMap := P.paddedWith .input n (fun _ => none)
  have hN : 0 < (N:ℝ) := Nat.cast_pos.2 ((n.2 _).trans_le (le_outerWidth n.1 1))
  have hm : 0 < (m:ℝ) := Nat.cast_pos.2 (n.2 1)
  have hX (i : Fin N) : X 2 G i = steer76 D x i := by
    change (if i.val < n.1 0 then √((N:ℝ)/n.1 0) * P.gate 2 (G i) (P.scalars n G) else 0) = _
    rw [show n.1 0 = N from hn,ite_eq_left i.isLt,div_self hN.ne',Real.sqrt_one,one_mul]
    exact steer_execution D n hn W i
  have he (i : Fin N) : W (0,i,l) =
      blk (restMap 0 v W) 0 i l + x.2 i * (1/√(m:ℝ)) := by
    change _ = restMap 0 v W (0,i,l) + (∑ p, W (0,i,p)*v p) * _
    rw [GenX.restMap_apply_self,show v l = 1/√(m:ℝ) from ite_eq_left j.isLt,sub_add_cancel]
  refine (congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X (k := 2) W) l).trans ?_
  change Ops.linearT (1/√(N:ℝ)) (blk W 0) (X 2 G) l =
    √(N:ℝ)/√(m:ℝ) * winAvg N (fun i => x.2 i * steer76 D x i) +
      (∑ i, blk (restMap 0 v W) 0 i l * steer76 D x i)/√(N:ℝ)
  rw [Ops.linearT_apply,winAvg_self]
  simp_rw [hX,show ∀ i, blk W 0 i l = _ from he,mul_add,Finset.sum_add_distrib]
  have hw (i) : steer76 D x i * (x.2 i * (1/√(m:ℝ))) =
      (x.2 i * steer76 D x i) * (1/√(m:ℝ)) := by ring
  simp_rw [hw,mul_comm (steer76 D x _) (blk _ _ _ l),← Finset.sum_mul]
  field_simp [Real.sqrt_ne_zero'.2 hN,Real.sqrt_ne_zero'.2 hm]
  simp only [Real.sq_sqrt hN.le]
  ring

end TensorEngine.BorelFeedback.VarDim
