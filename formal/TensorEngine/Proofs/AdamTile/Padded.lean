/- Adapter for compilers with a single padded tile address space. The
   calls scale the inputs, the VJP scales the right factor, and only the
   actual fan participates. No hypothesis on values in padding slots. -/
import TensorEngine.Proofs.AdamTile.Law

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamTile.Padded

open AdamNet AttentionAdam Blocks

variable {n p q D : ℕ} (hp : p ≤ D) (hq : q ≤ D)

def gather (W : Fin D → Fin D → Fin n → Fin n → ℝ) : Fin (n * p) → Fin (n * q) → ℝ :=
  fun i j =>
    let u := finProdFinEquiv.symm i
    let v := finProdFinEquiv.symm j
    W (Fin.castLE hp u.2) (Fin.castLE hq v.2) u.1 v.1

section Layout

variable {Key Tag Vec : Type} {o d : Key → ℕ} (ho : ∀ k, o k ≤ D) (hd : ∀ k, d k ≤ D)

/-- The compiler's (key, output channel, input channel) address, reused in reverse. -/
def labels : Block o d ↪ Key × Fin D × Fin D where
  toFun k := (k.1, Fin.castLE (ho k.1) k.2.1, Fin.castLE (hd k.1) k.2.2)
  inj' := by
    rintro ⟨k, a, b⟩ ⟨l, u, v⟩ h
    obtain ⟨rfl, h'⟩ := Prod.mk.inj h
    obtain ⟨ha, hb⟩ := Prod.mk.inj h'
    have ea : a = u := Fin.castLE_injective _ ha
    have eb : b = v := Fin.castLE_injective _ hb
    rw [ea, eb]

/-- Instantiate Grid.seed_law with labels: these are exactly its dense weights. -/
theorem initial [Fintype Tag] [Fintype Key] [Fintype Vec]
    (A : Net Tag (Key × Fin D × Fin D) Vec) (T : ℕ) (Ws : Idx (A.nMat T) n → ℝ) (k : Key) :
    gather (ho k) (hd k) (fun a b => A.W0 T Ws (k, a, b)) =
      denseW (Grid.seed A (labels ho hd) T Ws) k := rfl

end Layout

lemma block (W : Fin D → Fin D → Fin n → Fin n → ℝ) (a : Fin p) (b : Fin q) :
    tile a b (gather hp hq W) = W (Fin.castLE hp a) (Fin.castLE hq b) := by
  funext i j
  simp only [tile, gather, Equiv.symm_apply_apply]

variable (W : Fin D → Fin D → Fin n → Fin n → ℝ) (c : ℝ) (x : Fin n → Fin D → ℝ)

theorem forward (a : Fin p) (i : Fin n) :
    Ops.linear (c / Real.sqrt n) (gather hp hq W) (flatIn n q x) (finProdFinEquiv (i, a)) =
      ∑ b : Fin D, if b.val < q then
        Ops.linear (1 / Real.sqrt n) (W (Fin.castLE hp a) b) (fun j => c * x j b) i else 0 := by
  rw [Ops.linear_apply, sum_flat, sum_comm, sum_fin_pad q hq]
  simp only [Finset.sum_mul, Ops.linear_apply, flatIn_flat hq, gather, Equiv.symm_apply_apply]
  refine sum_congr rfl fun b _ => sum_congr rfl fun j _ => ?_
  ring

theorem transpose (b : Fin q) (j : Fin n) :
    Ops.linearT (c / Real.sqrt n) (gather hp hq W) (flatIn n p x) (finProdFinEquiv (j, b)) =
      ∑ a : Fin D, if a.val < p then
        Ops.linearT (1 / Real.sqrt n) (W a (Fin.castLE hq b)) (fun i => c * x i a) j else 0 := by
  rw [Ops.linearT_apply, sum_flat, sum_comm, sum_fin_pad p hp]
  simp only [Finset.sum_mul, Ops.linearT_apply, flatIn_flat hp, gather, Equiv.symm_apply_apply]
  refine sum_congr rfl fun a _ => sum_congr rfl fun i _ => ?_
  ring

def state (S : Fin D → Fin D → MatrixState n n) : MatrixState (n * p) (n * q) :=
  ⟨gather hp hq fun a b => (S a b).weight, gather hp hq fun a b => (S a b).first,
    gather hp hq fun a b => (S a b).second⟩

/-- Only the old weights decay; the gradients have already been computed. -/
def retain {m : ℕ} (k : ℝ) (S : MatrixState m n) : MatrixState m n :=
  { S with weight := fun i j => k * S.weight i j }

/-- Active tiles of a dense step with arbitrary time-dependent learning
    rate and retention. Use keep = 1 for plain Adam. -/
theorem step {P : ℕ} (S : Fin D → Fin D → MatrixState n n)
    (cfg : AdamMlp.Cfg) (lr keep : ℝ) (s : ℕ) (δ y : Fin P → Fin n → Fin D → ℝ)
    (a : Fin p) (b : Fin q) :
    let u := Fin.castLE hp a
    let v := Fin.castLE hq b
    stateTile a b (matrixStep cfg lr s
      (Ops.linearWeightVjp (c / (n * Real.sqrt n)) (fun r => flatIn n p (δ r)) (fun r => flatIn n q (y r)))
      (retain keep (state hp hq S))) =
    matrixStep cfg lr s (fun i j => (∑ r, δ r i u * (c * y r j v)) / (n * Real.sqrt n))
      (retain keep (S u v)) := by
  intro u v
  rw [step_tile]
  congr 1
  · funext i j
    simp only [tile, Ops.linearWeightVjp_apply, flatIn_flat hp, flatIn_flat hq, u, v]
    rw [div_mul_eq_mul_div, mul_sum]
    exact congrArg (· / (n * Real.sqrt n)) (sum_congr rfl fun _ _ => by ring)
  · change retain keep (stateTile a b (state hp hq S)) = _
    simp only [stateTile, state, block, u, v]

end TensorEngine.Programs.AdamTile.Padded
