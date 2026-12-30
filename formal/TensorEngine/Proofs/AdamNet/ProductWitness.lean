/- A trained SwiGLU with all three matrix groups updated. Fixed input and linear
   objective: this is not a reduction of the residual network or cross-entropy. -/
import TensorEngine.Proofs.AdamNet.ProductSupport
import TensorEngine.Proofs.LinearAdjoint

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.SwiGLU

open GenX

private abbrev E := RE (Fin 4) Empty

private def gate : E := (RE.lip Ops.silu (.row 0)).prod (.row 1)

private def grad : Fin 3 → E × E :=
  ![(.bmul (kerFn (Ops.siluVjp 1)) (.row 0) ((RE.row 3).prod (.row 1)), .cst 1),
    ((RE.row 3).prod (.lip Ops.silu (.row 0)), .cst 1), (.cst 1, gate)]

/-- Matrix keys 0,1,2 correspond to the SiLU, plain and output projections respectively.
    Rows 0,1 take the unit input; 2 is the output and 3 its pullback with unit cotangent. -/
def net : Net (Fin 4) (Fin 3) Empty where
  N := ⟨Fin.val, Fin.val, Fin.val_injective, fun i => by simp, fun _ _ h => h⟩
  ins := ![.fwd 0 (.cst 1), .fwd 1 (.cst 1), .fwd 2 gate, .bwd 2 (.cst 1)]
  mgrad := fun k => ⟨1, fun _ => (grad k).1, fun _ => (grad k).2⟩
  vgrad := Empty.elim
  vinit := Empty.elim
  β₁ := 9/10
  β₂ := 19/20
  mlr := fun _ => 1/10
  meps := fun _ => 1
  vlr := Empty.elim
  veps := Empty.elim

lemma wf : net.WF := by
  intro a
  fin_cases a <;> norm_num [net, Ins.Reads, gate, RE.prod, RE.Reads]

private lemma silu_reg : Lip Ops.silu := ⟨3/2, by norm_num, silu_lipschitz⟩

private lemma vjp_reg : Plx (kerFn (Ops.siluVjp 1)).eval := by
  have hs : Lip Real.sigmoid := by
    refine ⟨1, zero_le_one, abs_sub_le_of_deriv Real.hasDerivAt_sigmoid fun x => ?_⟩
    rw [abs_of_nonneg (mul_nonneg (Real.sigmoid_pos x).le (sub_nonneg.mpr (Real.sigmoid_lt_one x).le))]
    exact (sigmoid_mul_one_sub_le x).trans (Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg x)))
  have hx := plx_coord (0 : Fin 1)
  have hy := hx.comp hs
  have h : (kerFn (Ops.siluVjp 1)).eval = fun x =>
      Real.sigmoid (x 0) * (1 + x 0 * (1 - Real.sigmoid (x 0))) := by
    funext x
    simp [kerFn, NonSmooth.eval_fnE, NonSmooth.PExpr.eval, Ops.siluVjp_real]
  rw [h]
  exact hy.mul ((plx_const 1).add (hx.mul ((plx_const 1).sub hy)))

lemma poly : net.Poly := by
  have hg : gate.Poly := RE.Poly.prod ⟨silu_reg, trivial⟩ trivial
  refine ⟨by norm_num [net], by norm_num [net], by norm_num [net], by norm_num [net],
    fun _ => by norm_num [net], fun v => v.elim, ?_, ?_, fun v => v.elim⟩
  · intro a
    fin_cases a
    · trivial
    · trivial
    · exact hg
    · trivial
  · intro k p
    fin_cases k
    · exact ⟨⟨vjp_reg, trivial, RE.Poly.prod trivial trivial⟩, trivial⟩
    · exact ⟨RE.Poly.prod trivial ⟨silu_reg, trivial⟩, trivial⟩
    · exact ⟨trivial, hg⟩

/-- Both product VJPs are attained, including after any fixed positive number of Adam steps. -/
theorem trained_both (T : ℕ) :
    let V := fun (e : E) (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) =>
      Ops.mulElem (net.trained T T (.row 3) W i) (net.trained T T e W i) ^ 2
    ∀ e ∈ [RE.row 1, RE.lip Ops.silu (.row 0)], ∃ c > 0, RowStats (V e) c ∧
      ∃ δ > 0, ∀ n (i : Fin n), δ ≤ ∫ W, V e n W i ∂matsLaw (net.nMat T) n := by
  intro V e he
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · exact Net.unit_mul_backward poly wf (le_refl T) (a := 1) (d := 3) (k := 1) (l := 2)
      rfl rfl (by decide) (φ := id) ⟨1, zero_le_one, fun x y => by simp⟩
      (fun x hx => (by norm_num : (1 : ℝ) ≤ 2).trans hx)
  · refine Net.unit_mul_backward poly wf (le_refl T) (a := 0) (d := 3) (k := 0) (l := 2)
      rfl rfl (by decide) silu_reg fun x hx => ?_
    have h := Real.sigmoid_strictMono.monotone (show 0 ≤ x by linarith)
    rw [Real.sigmoid_zero] at h
    rw [Ops.silu_real]
    nlinarith

variable {n : ℕ}

private abbrev Weights (n : ℕ) := Fin 3 → Fin n → Fin n → ℝ

private def x (W : Weights n) (k : Fin 3) := Ops.linear (1 / Real.sqrt n) (W k) 1
private def dy (W : Weights n) := Ops.linearT (1 / Real.sqrt n) (W 2) 1
private def z (W : Weights n) (j : Fin n) := Ops.silu (x W 0 j) * x W 1 j

/-- Mean of the actual output instruction. -/
def loss (W : Weights n) : ℝ := (∑ i, net.reW W Empty.elim (.row 2) i) / n

private lemma first (W : Weights n) : net.reW W Empty.elim (.row 0) = x W 0 :=
  Net.reW_row_fwd W _ wf (k := 0) (e := .cst 1) rfl

private lemma second (W : Weights n) : net.reW W Empty.elim (.row 1) = x W 1 :=
  Net.reW_row_fwd W _ wf (k := 1) (e := .cst 1) rfl

private lemma pull (W : Weights n) : net.reW W Empty.elim (.row 3) = dy W :=
  Net.reW_row_bwd W _ wf (k := 2) (e := .cst 1) rfl

private lemma gate_eq (W : Weights n) : net.reW W Empty.elim gate = z W := by
  funext i
  unfold z
  rw [← first, ← second]
  simp only [gate, Net.reW, Net.ev, RE.eval_prod, RE.eval]

private lemma loss_eq (W : Weights n) : loss W = (∑ j, dy W j * z W j) / n := by
  unfold loss dy
  rw [Net.reW_row_fwd W _ wf (a := 2) (k := 2) (e := gate) rfl, gate_eq, ← linear_adjoint]
  simp

private lemma factors (W : Weights n) (i j : Fin n) :
    net.mOuterW W Empty.elim 0 i j = Ops.siluVjp (dy W i * x W 1 i) (x W 0 i) ∧
    net.mOuterW W Empty.elim 1 i j = dy W i * Ops.silu (x W 0 i) ∧
    net.mOuterW W Empty.elim 2 i j = z W j := by
  have one (k : Fin 3) : net.mOuterW W Empty.elim k i j =
      net.reW W Empty.elim (grad k).1 i * net.reW W Empty.elim (grad k).2 j :=
    Fin.sum_univ_one (fun _ => net.reW W Empty.elim (grad k).1 i * net.reW W Empty.elim (grad k).2 j)
  rw [one, one, one, ← first, ← second, ← pull, ← gate_eq]
  simp only [grad, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
    Net.reW, Net.ev, RE.eval_prod, RE.eval, eval_kerFn, Ops.siluVjp_real, one_mul, mul_one]
  constructor
  · ring
  · exact ⟨trivial, trivial⟩

/-- The weights really follow the gradient of loss: the supplied matrix entries,
    with exactly the normalization used by Net.step, pair to the directional derivative. -/
theorem gradient (W U : Weights n) :
    HasDerivAt (fun s : ℝ => loss (W + s • U))
      ((∑ k, ∑ i, ∑ j, net.mOuterW W Empty.elim k i j * U k i j) / (n * Real.sqrt n)) 0 := by
  have hx (k : Fin 3) (i : Fin n) :
      HasDerivAt (fun s : ℝ => x (W + s • U) k i) (x U k i) 0 := by
    simpa [x, Ops.linear_apply, sum_add_distrib, ← mul_sum, add_mul, mul_assoc] using
      (((hasDerivAt_id (0 : ℝ)).mul_const (x U k i)).const_add (x W k i))
  have hd (j : Fin n) :
      HasDerivAt (fun s : ℝ => dy (W + s • U) j) (dy U j) 0 := by
    simpa [dy, Ops.linearT_apply, sum_add_distrib, ← mul_sum, add_mul, mul_assoc] using
      (((hasDerivAt_id (0 : ℝ)).mul_const (dy U j)).const_add (dy W j))
  have h (i : Fin n) : HasDerivAt (fun s : ℝ => dy (W + s • U) i * z (W + s • U) i)
      (Ops.siluVjp (dy W i * x W 1 i) (x W 0 i) * x U 0 i +
       (dy W i * Ops.silu (x W 0 i)) * x U 1 i + z W i * dy U i) 0 := by
    have ha := hx 0 i
    have hs := (Real.hasDerivAt_sigmoid _).comp (0 : ℝ) ha
    simp only [z, Ops.silu_real, Ops.siluVjp_real]
    refine ((hd i).mul ((ha.mul hs).mul (hx 1 i))).congr_deriv ?_
    simp only [Pi.mul_apply, Function.comp_apply, zero_smul, add_zero]
    ring
  simp_rw [loss_eq]
  refine ((HasDerivAt.fun_sum (u := univ) (fun i _ => h i)).div_const (n : ℝ)).congr_deriv ?_
  rw [mul_comm (n : ℝ), ← div_div]
  congr 1
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_one]
  simp only [Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
  rw [sum_comm (f := fun i j => net.mOuterW W Empty.elim 2 i j * U 2 i j)]
  simp only [sum_add_distrib, (factors W _ _).1, (factors W _ _).2.1, (factors W _ _).2.2,
    ← mul_sum]
  simp only [x, dy, Ops.linear_apply, Ops.linearT_apply, Pi.one_apply, mul_one, one_mul, ← mul_assoc,
    ← sum_mul, div_eq_mul_inv]
  ring

private lemma moved (W : Weights n) (i : Fin n) (ha : 2 < x W 0 i) (hd : 2 < dy W i) :
    let U := (net.run W Empty.elim 1).W
    dy U i * x U 1 i < dy W i * x W 1 i := by
  intro U
  let c := net.acfg 1
  have hc : StepReg c := by constructor <;> norm_num [c, Net.acfg, net]
  let Q := fun k j l => adS₁ c (net.mOuterW W Empty.elim k j l)
  have he (k j l) : U k j l = W k j l - (1/10) / Real.sqrt n * Q k j l := by
    unfold U
    rw [Net.run_W _ _ _ (Fin.pos i), accUpd, Fin.sum_univ_one]
    have hw : (net.run W Empty.elim 0).w = Empty.elim := funext fun v => v.elim
    unfold Q adS₁
    congr 2
    exact congrArg (AdamMlp.adS c) (funext fun r => by
      fin_cases r
      change net.mOuterW W (net.run W Empty.elim 0).w k j l = _
      rw [hw])
  let a := Ops.silu (x W 0 i)
  let b := x W 1 i
  let d := dy W i
  have hp : 0 < a := by
    rw [show a = _ from Ops.silu_real (x W 0 i)]
    exact mul_pos (by linarith) (Real.sigmoid_pos _)
  have hn := (Nat.cast_ne_zero.mpr (Fin.pos i).ne' : (n : ℝ) ≠ 0)
  have hx : x U 1 i = b - 1/10 * adS₁ c (d * a) := by
    have h := act_of_entry _ (he 1) 1 i
    simpa only [Q, (factors W _ _).2.1, Pi.one_apply, mul_one, sum_const, card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_div_cancel_left₀ _ hn, x, b, d, a, Ops.linear_apply] using h
  have hy : dy U i = d - 1/10 * adS₁ c (a * b) := by
    have h := actT_of_entry _ (he 2) 1 i
    simpa only [Q, (factors W _ _).2.2, Pi.one_apply, mul_one, one_mul, sum_const, card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_div_cancel_left₀ _ hn, dy, d, z, a, b, Ops.linearT_apply] using h
  have hd' : 2 < d := hd
  have hpos : 0 < dy U i := by
    rw [hy]
    linarith [(abs_le.mp (abs_adS₁_le c hc (a * b))).2]
  have hb : x U 1 i < b := by
    rw [hx, adS₁_eq c hc]
    have := hc.ε_pos
    have hd0 : 0 < d := by linarith
    exact sub_lt_self _ (by positivity)
  have hm : 0 ≤ adS₁ c (a * b) * b := by
    apply nonneg_of_mul_nonneg_right _ hp
    nlinarith only [mul_adS₁_nonneg c hc (a * b)]
  refine (mul_lt_mul_of_pos_left hb hpos).trans_le ?_
  rw [hy]
  change _ ≤ d * b
  linarith

/-- A nonconstant pullback history on a set of probability bounded below independently
    of width. The plain branch's initial value need not even have a specified sign. -/
theorem moving_history :
    ∃ δ > (0 : ENNReal), ∀ n (i : Fin n),
      δ ≤ matsLaw (net.nMat 1) n {W |
        let V := fun t => Ops.mulElem (net.trained 1 t (.row 3) W i) (net.trained 1 t (.row 1) W i)
        V 1 < V 0} := by
  let S := {y : Fin 2 → ℝ | 2 < y 0 ∧ 2 < y 1}
  have ho : IsOpen S := (isOpen_lt continuous_const (continuous_apply _)).inter
    (isOpen_lt continuous_const (continuous_apply _))
  have := isOpenPosMeasure_stdPi 2
  refine ⟨stdPi 2 S, ho.measure_pos _ ⟨fun _ => 3, by norm_num [S]⟩, fun n i => ?_⟩
  let P := net.initialPair 1 0 2 i
  have hm : Measurable P := by
    refine measurable_pi_iff.2 fun j => ?_
    fin_cases j <;> simp [P, Net.initialPair, Ops.linear_apply, Ops.linearT_apply, Net.W0, blk] <;> fun_prop
  rw [← Net.pair_law (net := net) (T := 1) (k := 0) (l := 2) (by decide) i,
    Measure.map_apply hm ho.measurableSet]
  apply measure_mono
  intro W h
  have hi : 2 < x (net.W0 1 W) 0 i ∧ 2 < dy (net.W0 1 W) i := h
  have hw (s : ℕ) : (net.exRun 1 W s).w = Empty.elim := funext fun v => v.elim
  have hg : net.g0 1 W = Empty.elim := funext fun v => v.elim
  simp only [Set.mem_ofPred_eq, Net.trained, hw, pull, second]
  simp only [Net.exRun, hg]
  exact moved _ i hi.1 hi.2

end TensorEngine.Programs.AdamNet.SwiGLU
