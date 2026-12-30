/- The dense gradient uses Ops.linearWeightVjp on full flat vectors, with
   n-scaled cotangents as in AdamNet. Tiling commutes with the entire Adam
   iteration, including both moment histories and evolving vector parameters. -/
import TensorEngine.Proofs.AdamTile.Pass

noncomputable section

namespace TensorEngine.Programs.AdamTile

open AdamNet AttentionAdam Blocks GenX

variable {Tag Mat Vec : Type} {p q : Mat → ℕ} {n : ℕ}

structure Snapshot (p q : Mat → ℕ) (Vec : Type) (n : ℕ) where
  mat : (k : Mat) → MatrixState (n * p k) (n * q k)
  vec : Vec → MatrixState n 1

namespace Snapshot

variable (S : Snapshot p q Vec n)

def W : Dense p q n := fun k => (S.mat k).weight

def w (v : Vec) (i : Fin n) := (S.vec v).weight i 0

def tiles : AdamNet.State (Block p q) Vec n :=
  ⟨fun k => stateTile k.2.1 k.2.2 (S.mat k.1), S.vec⟩

end Snapshot

namespace Rect

variable (R : Rect p q Tag Vec)

def grad (S : Snapshot p q Vec n) (k : Mat) : Fin (n * p k) → Fin (n * q k) → ℝ :=
  Ops.linearWeightVjp (R.gain k / (n * Real.sqrt n))
    (fun s => flatIn n (p k) fun i a => R.reW S.W S.w ((R.mgrad k).l s a) i)
    (fun s => flatIn n (q k) fun j b => R.reW S.W S.w ((R.mgrad k).r s b) j)

def vgradW (S : Snapshot p q Vec n) (v : Vec) (i : Fin n) : ℝ :=
  (∑ s, R.reW S.W S.w ((R.vgrad v).l s) i * R.reW S.W S.w ((R.vgrad v).r s) i) / n

def init (W : Dense p q n) (g : Vec → Fin n → ℝ) : Snapshot p q Vec n where
  mat := fun k => matrixInit (W k)
  vec := fun v => matrixInit fun i _ =>
    match R.vinit v with
    | some c => c
    | none => g v i

def cfg (ε : ℝ) : AdamMlp.Cfg := ⟨id, id, id, 0, R.β₁, R.β₂, ε⟩

def step (s : ℕ) (S : Snapshot p q Vec n) : Snapshot p q Vec n where
  mat := fun k => matrixStep (R.cfg (R.meps k / (n * Real.sqrt n))) (R.mlr k / Real.sqrt n)
    s (R.grad S k) (S.mat k)
  vec := fun v => matrixStep (R.cfg (R.veps v / n)) (R.vlr v) s (fun i _ => R.vgradW S v i) (S.vec v)

def run (W : Dense p q n) (g : Vec → Fin n → ℝ) : ℕ → Snapshot p q Vec n
  | 0 => R.init W g
  | t + 1 => R.step t (run W g t)

variable [Fintype Tag] {R} (hw : R.WF)
include hw

/-- On each tile, the actual dense VJP is the sum of the compiled outer
    products at the matrix gauge, even with repeated uses and tied weights. -/
theorem grad_eq (S : Snapshot p q Vec n) (k : Mat) (a : Fin (p k)) (b : Fin (q k)) :
    tile a b (R.grad S k) = fun i j =>
      R.compile.mOuterW S.tiles.W S.tiles.w ⟨k, a, b⟩ i j / (n * Real.sqrt n) := by
  funext i j
  simp only [tile, grad, Ops.linearWeightVjp_apply, flatIn_flat (le_refl _), Fin.castLE_refl]
  rw [div_mul_eq_mul_div, Finset.mul_sum, Net.mOuterW]
  refine congrArg (· / (n * Real.sqrt n)) (Finset.sum_congr rfl fun s _ => ?_)
  rw [reW_eq _ _ hw, reW_eq _ _ hw, ← mul_assoc]
  rfl

lemma vgrad_eq (S : Snapshot p q Vec n) (v : Vec) (i : Fin n) :
    R.vgradW S v i = R.compile.vOuterW S.tiles.W S.tiles.w v i / n := by
  simp only [vgradW, reW_eq _ _ hw]
  rfl

theorem step_eq (S : Snapshot p q Vec n) (s : ℕ) :
    (R.step s S).tiles = R.compile.step s S.tiles := by
  unfold Snapshot.tiles
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
  · change stateTile _ _ (matrixStep _ _ _ _ _) = _
    rw [step_tile, grad_eq hw]
    rfl
  · change matrixStep _ _ _ (fun i _ => R.vgradW S v i) _ = _
    simp only [vgrad_eq hw]
    rfl

/-- Pathwise conjugacy: every matrix weight, first and second moment,
    and every vector state, after arbitrarily many endogenous steps. -/
theorem run_eq (W : Dense p q n) (g : Vec → Fin n → ℝ) (t : ℕ) :
    (R.run W g t).tiles = R.compile.run (splitW W) g t := by
  induction t with
  | zero =>
    simp only [run, Net.run, init, Snapshot.tiles, Net.init]
    refine congrArg₂ AdamNet.State.mk rfl (funext fun v => ?_)
    unfold Net.initVec
    change matrixInit _ = matrixInit (fun i _ => (match R.vinit v with
      | some c => fun _ : Fin n => c
      | none => g v) i)
    cases R.vinit v <;> rfl
  | succ t ih => rw [run, Net.run, step_eq hw, ih]

theorem rows_eq (W : Dense p q n) (g : Vec → Fin n → ℝ) (t : ℕ) (e : RE Tag Vec) :
    R.reW (R.run W g t).W (R.run W g t).w e =
      R.compile.reW (R.compile.run (splitW W) g t).W (R.compile.run (splitW W) g t).w (rename R.main e) := by
  rw [reW_eq _ _ hw, ← run_eq hw]
  rfl

end Rect
end TensorEngine.Programs.AdamTile
