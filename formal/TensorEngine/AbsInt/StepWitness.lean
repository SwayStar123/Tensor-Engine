/- Non-vacuity of the step theorem with a live parameter: a two-node graph on the width ray (`W_h1` declaring the
   "independent" update structure, with fresh Gaussian init weights and an independent Gaussian update of variance
   N^(-2) on an unchanged all-ones input, then a stop_gradient), every step value known, `W_h1`'s output changed with
   a two-sided Θ(N^(-1/2)) change, the hypotheses of `absint_step_of_kinds` discharged by `linear_step_kindSound` and
   `identity_stepKindSound`, so its conclusion holds there. -/
import TensorEngine.AbsInt.Kinds.StepLinear
import TensorEngine.Proofs.RuleCheck.ConcreteRule

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-- Known values pass `mapM id` unchanged. -/
theorem mapM_ok_map {α : Type} (cs : List α) : (cs.map Except.ok).mapM id = (.ok cs : Except String _) := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.map_cons, List.mapM_cons, ih]
    rfl

/-- On known inputs with no moment missing, the step transfer is the certificate. -/
theorem StepNode.transfer_of_certify {Ω : Type*} {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert}
    {c : StepCert} (hm : n.missing d cs = none) (h : n.certify d cs = some c) : n.transfer d (cs.map .ok) = .ok c := by
  unfold StepNode.transfer
  rw [mapM_ok_map]
  show (if let some m := n.missing d cs then throw m else match n.certify d cs with
    | some c => pure c | none => _) = _
  rw [hm, h]
  rfl

/-- The width `⌈N⌉`. -/
noncomputable abbrev wdim : ℝ → ℕ := fun N => ⌈N⌉₊

/-- The update: `W_h1`'s entry `j` is `N^(-1) ω (⌈N⌉ + j, 0)`, at coordinates `W_h1`'s init weights do not read. -/
noncomputable def stepUpdate : Update (ℕ × ℕ → ℝ) where
  size _ N := ⌈N⌉₊ * ⌈N⌉₊
  val _ N ω j := N ^ (-1 : ℝ) * ω (⌈N⌉₊ + j, 0)

/-- The declaration: `W_h1`'s second moment of exponent `width (-1)` (its `mu`), constant 1; no cross terms. -/
noncomputable def stepDecl : UpdateDecl where
  moment p k := if p = "W_h1" ∧ k = 2 then some (Mlp2.width (-1), 1) else none
  cross _ _ := none

/-- `Mlp2`'s assumptions with `W_h1`'s update structure declared "independent". -/
def indepAssumptions : Assumptions := { Mlp2.assumptions with structures := [("W_h1", "independent")] }

/-- `W_h1` (`witnessNode`) declaring "independent" updates, at step t its weights `W0 + U`, the change constants
    `linearStepκΔ` two-sided (the independent structure's gain fan_in/2 is the update's true gain). -/
noncomputable def linearStepNode : StepNode (ℕ × ℕ → ℝ) :=
  { witnessNode with
    op := { witnessNode.op with ctx := { witnessNode.op.ctx with assumptions := indepAssumptions } }
    execT := fun U => linearExec wdim wdim (fun _ => 1) fun N ω i l =>
      N ^ (-1/2 : ℝ) * ω (i, l) + updateRows U "W_h1" wdim N ω i l
    κΔ := linearStepκΔ witnessConsts true }

/-- A stop_gradient of tensor 1, the identity at init and at step t. -/
def stopNode : StepNode (ℕ × ℕ → ℝ) where
  op := ⟨{ kind := "stop_gradient" }, [1], none, {}⟩
  exec := fun _ _ xs => xs.headD fun _ => 0
  κ := passκ
  execT := fun _ _ _ xs => xs.headD fun _ => 0
  κΔ := passκΔ

noncomputable def stepNodes : List (StepNode (ℕ × ℕ → ℝ)) := [linearStepNode, stopNode]

/-- The input: all ones, exactly Θ(1), unchanged. -/
def stepIn : StepCert := (⟨Exp.one, 1, some 1, 1, []⟩, ⟨(none, none, none, none), 2, 0, some 1, 1, []⟩)

/-- `W_h1`'s output: Θ(1) at init, a shared change of exponent width^(-1/2) with constants `[1, 2]`. -/
def stepOut : StepCert :=
  (⟨Exp.one, 2, some 1, 1, []⟩, ⟨(some (Mlp2.width (-1/2)), none, none, none), 2, 2, some 1, 1, []⟩)

/-- The change certificate is two-sided, so `absint_step_witness` bounds `W_h1`'s change from both sides. -/
theorem stepOut_twoSided : stepOut.2.lo.isSome := rfl

def stepFinal : List (Except String StepCert) := [.ok stepIn, .ok stepOut, .ok stepOut]

/-- The executed tensors at init (`X0`) and at step t (`X`), each of size `⌈N⌉`. -/
noncomputable def stepNet0 : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | _ => fun N ω => linearStepNode.exec N ω [fun _ => 1]

noncomputable def stepNet : Net (ℕ × ℕ → ℝ) where
  dim _ := wdim
  val
    | 0 => fun _ _ _ => 1
    | _ => fun N ω => linearStepNode.execT stepUpdate N ω [fun _ => 1]

theorem stepRun_witness : stepRun stepDecl [stepIn] stepNodes = some stepFinal := by
  have h1 : linearStepNode.rule.rule [stepIn.val] = some (Exp.one, (some (Mlp2.width (-1/2)), none, none, none)) :=
    (by decide +kernel : (changeNode linearStepNode.op.op [0] linearStepNode.op.p linearStepNode.op.ctx).rule
      [(Exp.one, none, none, none, none)] = some (Exp.one, some (Mlp2.width (-1/2)), none, none, none))
  have h2 : stopNode.rule.rule [stepOut.val] = some (Exp.one, (some (Mlp2.width (-1/2)), none, none, none)) :=
    (by decide +kernel : (changeNode { kind := "stop_gradient" } [1] none {}).rule
      [(Exp.one, some (Mlp2.width (-1/2)), none, none, none)] =
        some (Exp.one, some (Mlp2.width (-1/2)), none, none, none))
  have h2s : linearStepNode.twoSided stepDecl [stepIn] = true := by
    simp [StepNode.twoSided, StepNode.live, stepIn, DCert.changed, linearStepNode, witnessNode, Mlp2.linear,
      GOp.toFOp]
  have t1 : linearStepNode.transfer stepDecl [.ok stepIn] = .ok stepOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, stepIn, DCert.changed, stepDecl, linearStepNode, witnessNode,
        Mlp2.linear, GOp.toFOp])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h1, h2s, Option.map_some, ite_true]
        norm_num [Cert.of, linearStepNode, witnessNode, linearκ, linearStepκΔ, witnessConsts, stepIn, stepOut])
  have t2 : stopNode.transfer stepDecl [.ok stepOut] = .ok stepOut :=
    StepNode.transfer_of_certify (cs := [_])
      (by simp [StepNode.missing, StepNode.live, stepOut, DCert.changed, stopNode])
      (by
        simp only [StepNode.certify, List.map_cons, List.map_nil, h2, Option.map_some]
        simp [Cert.of, stopNode, passκ, passκΔ, StepNode.twoSided, StepNode.live, stepOut, DCert.changed])
  have i1 : linearStepNode.op.inputs = [0] := rfl
  have i2 : stopNode.op.inputs = [1] := rfl
  simpa [stepRun, stepNodes, stepFinal, propagateV, i1, i2, t1] using t2

/-- The update's moments: iid entries of second moment `N^(-2)`, so its declared moment holds with constant 1. -/
theorem stepUpdate_momentSat : stepDecl.MomentSat wA (fun _ => 1) gaussianEntries stepUpdate := by
  intro p k e C h N hN
  simp only [stepDecl, Option.ite_none_right_eq_some, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨⟨rfl, rfl⟩, rfl, rfl⟩ := h
  set n := ⌈N⌉₊ * ⌈N⌉₊
  have hn : 0 < n := Nat.mul_pos (Nat.ceil_pos.mpr (by linarith)) (Nat.ceil_pos.mpr (by linarith))
  obtain ⟨hL2, -, hvar⟩ := gaussian_scaled_row (n := n) (fun j => (⌈N⌉₊ + j, 0))
    (fun j j' h => Fin.ext (by simpa using h)) (N ^ (-1 : ℝ))
  have hfun : (fun ω => (∑ j ∈ Finset.range (stepUpdate.size "W_h1" N), |stepUpdate.val "W_h1" N ω j| ^ 2) /
      (stepUpdate.size "W_h1" N : ℝ)) =
      fun ω : ℕ × ℕ → ℝ => (∑ j : Fin n, (N ^ (-1 : ℝ) * ω (⌈N⌉₊ + j, 0)) ^ 2) / (n : ℝ) := by
    funext ω
    simp only [stepUpdate, sq_abs, Finset.sum_range]
    rfl
  rw [hfun, integral_div, integral_finsetSum _ fun j _ => (hL2 j).integrable_sq]
  refine ⟨(integrable_finsetSum _ fun j _ => (hL2 j).integrable_sq).div_const _, ?_⟩
  simp only [hvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, val_wwidth]
  have hn' : (n : ℝ) ≠ 0 := by positivity
  rw [mul_div_cancel_left₀ _ hn', ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

/-- **The step theorem has a nondegenerate instance**: on the width ray, an unchanged all-ones input → `W_h1` with
    fresh Gaussian init weights and an independent Gaussian update of variance `N^(-2)` (its declared `mu`) → a
    stop_gradient runs to `stepFinal` (every value known, `W_h1`'s output changed in the shared channel, two-sided:
    `stepOut_twoSided`), the hypotheses of `absint_step_of_kinds` hold with each node's precondition discharged, and
    its conclusion holds: every tensor's init and change lie within its step value. -/
theorem absint_step_witness (asm : String → Prop) :
    stepRun stepDecl [stepIn] stepNodes = some stepFinal ∧ stepOut.2.changed ∧
      ∀ i (hi : i < stepFinal.length),
        StepConc wA (fun _ => 1) asm gaussianEntries (.of stepNet0 stepNet i) stepFinal[i] := by
  have hlin := freshGaussianLinear_gaussian (n := linearStepNode.toNode) asm rfl rfl rfl rfl rfl rfl rfl
  refine ⟨stepRun_witness, rfl, absint_step_of_kinds (fun _ => zero_le_one) stepDecl gaussianEntries stepUpdate
    stepUpdate_momentSat stepNet0 stepNet (fun a b e C h => by simp [stepDecl] at h) stepNodes [stepIn] stepFinal
    stepRun_witness (fun i hi => ?_) (fun k hk => ?_) (fun k hk => ?_) fun k hk => ?_⟩
  · obtain rfl : i = 0 := by simpa using hi
    refine ⟨hlin.2, fun _ => ⟨fun N _ _ => ?_, fun l hl => ?_, fun N _ _ => ?_⟩⟩
    · exact (integrable_const 0).congr (Filter.Eventually.of_forall fun ω => by
        simp [dmom, stepIn, Tensor.of, stepNet0, stepNet])
    · rw [← Option.some.inj hl]
      exact one_pos
    · simp [dmom, stepIn, Tensor.of, stepNet0, stepNet, chanSum]
  · simp only [stepNodes, List.length_cons, List.length_nil] at hk
    interval_cases k <;> exact fun _ _ => rfl
  · simp only [stepNodes, List.length_cons, List.length_nil] at hk
    interval_cases k <;> exact fun _ _ => rfl
  have hug : updateGains (fans linearStepNode.op.op).1 (fans linearStepNode.op.op).2 "independent"
      (positionsOf linearStepNode.op.op) none = pure [Mlp2.width (1 / 2)] :=
    eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
  have hpg : propagationGain (fans linearStepNode.op.op).1 (fans linearStepNode.op.op).2
      (shareOf linearStepNode.op.op linearStepNode.op.ctx.assumptions) = pure (Mlp2.width (1 / 2)) :=
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)
  have hf : (fans linearStepNode.op.op).1 = Mlp2.width 1 := rfl
  have hgu : 2 * val wA (fun _ => 1) (Mlp2.width (1 / 2)) = val wA (fun _ => 1) (fans linearStepNode.op.op).1 := by
    simp only [hf, val_wwidth]
    norm_num
  simp only [stepNodes, List.length_cons, List.length_nil] at hk
  interval_cases k
  · show ∃ pre, StepKindSound linearStepNode.op.op.kind pre ∧ pre wA (fun _ => 1) stepDecl linearStepNode
      gaussianEntries stepUpdate [(0, .of stepNet0 stepNet 0)] wdim
    refine ⟨_, linear_step_kindSound witnessConsts witnessConsts true, 0, _, _, _, _, "W_h1", _, "independent", none,
      Mlp2.width (1 / 2), Mlp2.width (1 / 2), fun _ => 1, fun N => N ^ (-1 : ℝ),
      fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), rfl, hlin.1, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hug, hpg, rfl,
      rfl, rfl, one_pos, one_pos, one_pos,
      fun N _ => gaussian_freshRows _ (fun N i l => (⌈N⌉₊ + (i * ⌈N⌉₊ + l), 0))
        fun i l l' h => Fin.ext (by simpa using h), hgu.ge, fun _ => hgu, fun N hN _ => ?_⟩
    have hN' : 0 < N := by linarith
    simp only [hf, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
      le_refl, and_true, witnessConsts, Tensor.of, stepNet0]
    refine ⟨Nat.ceil_pos.mpr (by linarith), Nat.le_ceil N, ?_, ?_⟩
    · linarith [Nat.ceil_lt_add_one hN'.le]
    · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
      norm_num
  · exact ⟨_, identity_stepKindSound "stop_gradient" ⟨_, rfl, rfl⟩ ⟨_, rfl, rfl⟩, 1, _, rfl,
      ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩

end TensorEngine.AbsInt
