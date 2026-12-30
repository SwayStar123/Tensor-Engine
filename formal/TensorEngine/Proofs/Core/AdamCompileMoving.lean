/- Non-static execution witness for the compiler target. Unlike the closed
   wire check this is a kernel proof, on normalized blocks. The proof does
   not inspect the metadata (which is read by the front end and gate). -/
import TensorEngine.Proofs.Core.AdamCompileExec

noncomputable section

namespace TensorEngine.Core.AdamCompile.Moving

open Plan Programs

-- Two tokens with distinct embeddings. A product with a repeated operand,
-- then two logits and token-mean CE. Same label on both examples.
private def layers (md : Cert.GOp) : Array Layer :=
  let make := fun op xs y ps => Layer.mk
    ⟨⟨md, op, xs, y, if op == .readout then -1 else 0⟩, ps⟩ ⟨2,1/2,2,1/5,1/2,1/20,3/4,by decide⟩ (.fixed 1 (by decide))
  #[make .lookup [.fixed 2] (.stream 1) [],
    make .mul [.stream 1, .stream 1] (.stream 1) [0,0],
    make .readout [.stream 1] (.fixed 2) [1]]

private def problem (md : Cert.GOp) : Closed :=
  let p := Plan.build ⟨9/10,19/20,3,2,#[0,1],#[0,0],![1/2,1,1/4]⟩ (layers md) (by
    norm_num [ready, layers]
    intro i
    fin_cases i <;> norm_num [Group.eps])
  ⟨p, by rfl⟩

variable (md : Cert.GOp)
local notation "P" => Closed.plan (problem md)
local notation "L" => Closed.library (problem md) (fun _ => Subtype.mk 1 one_pos)
private def key (k : Fin 3) : (P).Key := k
private def ch (k : Fin 3) : (P).Col := k
private def pos (k : Fin 2) : (P).Pos := k
private def out : (P).Tile := (key md 2,ch md 1,ch md 0)

variable {n : ℕ}

private def vectors (k : (P).Tile) (_ : Fin n) : ℝ :=
  if k.1.val == 0 then (if k.2.1.val == 0 then 1 else 2) else (if k.2.1.val == 0 then 0 else 1)

private def S (n : ℕ) (t : ℕ) : (P).Weights n := train L 0 (vectors md) t

private def row (j : Fin n) (k : Fin 3) (x : Fin 2) (a : Fin 3) (ph : Phase 3) : ℝ :=
  (Plan.pass L (S md n 0) (key md k,pos md x,ch md a,ph)).1 j

set_option maxHeartbeats 800000 in
private lemma emb (j : Fin n) (x : Fin 2) : 0 < row md j 0 x 0 .value := by
  unfold row
  rw [Plan.pass]
  simp only [code, forward, Line.exec]
  change 0 < Plan.E.value _ _ _ _ (Plan.scale _ (Plan.total _ _))
  simp only [Plan.scale, Plan.total, Plan.E.value, Ops.mulElem]
  erw [Fin.sum_univ_three]
  fin_cases x
  · change 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) * (1 + ((0 : Rat) : ℝ) + ((0 : Rat) : ℝ))
    norm_num
  · change 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) * (((0 : Rat) : ℝ) + 2 + ((0 : Rat) : ℝ))
    norm_num

private lemma product (j : Fin n) (x : Fin 2) : 0 < row md j 1 x 0 .value := by
  unfold row
  rw [Plan.pass]
  exact mul_pos (emb md j x) (emb md j x)

private lemma loss (j : Fin n) (x : Fin 2) : 0 < row md j 2 x 1 .cot := by
  unfold row
  rw [Plan.pass]
  let logits := fun a : (P).Col => (Plan.pass L (S md n 0)
    (key md 2,pos md x,a,.aux (P).zero)).2
  suffices 0 < ((1 / 2 : Rat) : ℝ) *
      (Ops.causalSoftmaxRow (ch md 1) logits (ch md 1) - 0) by
    fin_cases x <;> exact this
  rw [sub_zero]
  exact mul_pos (by norm_num) (softmax_diag_pos _ _)

private lemma grad (j : Fin n) : 0 < gradient L (S md n 0) false (out md) j j := by
  unfold gradient
  erw [Fin.sum_univ_two]
  exact add_pos (mul_pos (loss md j 0) (mul_pos (show 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) by norm_num) (product md j 0)))
    (mul_pos (loss md j 1) (mul_pos (show 0 < ((2 * (1/2) * (3/4) : Rat) : ℝ) by norm_num) (product md j 1)))

/-- At every width the first warmup step strictly exceeds pure decay in
    magnitude. The squared hidden input is the executed product row. -/
theorem step_moves (j : Fin n) :
    (S md n 1).w (out md) j < 199/200 ∧ 199/200 < (S md n 0).w (out md) j := by
  let g := gradient L (S md n 0) false (out md) j j / n
  have hn : 0 < n := Nat.zero_lt_of_lt j.isLt
  have hg : 0 < g := div_pos (grad md j) (by positivity)
  let lr := (((1/5) / 2 : Rat) : ℝ) * ((1/2 : Rat) : ℝ)
  change (1 - lr * (((1/20) * 2 : Rat) : ℝ)) * 1 - lr *
    Training.adamUpd ((9/10 : Rat) : ℝ) ((19/20 : Rat) : ℝ) ((((1/2) * 2 : Rat) : ℝ) / n) 1
      (((9/10 : Rat) : ℝ) * 0 + (1 - ((9/10 : Rat) : ℝ)) * g)
      (((19/20 : Rat) : ℝ) * 0 + (1 - ((19/20 : Rat) : ℝ)) * (g * g)) < 199/200 ∧ 199/200 < 1
  rw [show (1 - lr * (((1/20) * 2 : Rat) : ℝ)) * 1 = 199/200 by norm_num [lr]]
  refine ⟨sub_lt_self _ ?_, by norm_num⟩
  norm_num [lr, Training.adamUpd]
  positivity

end TensorEngine.Core.AdamCompile.Moving
