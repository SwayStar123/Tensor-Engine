/- Executed depth-two linear residual blocks, with normalized matrix coordinates. -/
import TensorEngine.Ops.Elementwise
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Defs

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs

abbrev Vec (n : ℕ) := Fin n → ℝ
abbrev Mat (n : ℕ) := Fin n → Fin n → ℝ

variable {n : ℕ}

def dot (x y : Vec n) : ℝ := (∑ i, x i * y i) / n

def rank (s : ℝ) (x y : Vec n) : Mat n := fun i j => s * (x i * y j / n)

def trans (A : Mat n) : Mat n := fun i j => A j i

def branch (A B : Mat n) (x : Vec n) : Vec n := mv B (mv A x)

def block (c : ℝ) (A B : Mat n) (x : Vec n) : Vec n :=
  fun i => Ops.residualAdd (x i) (Ops.linear 1 B (Ops.linear 1 A x) i) c

def stack (c : ℝ) (F : ℕ → Vec n → Vec n) (u : Vec n) : ℕ → Vec n
  | 0 => u
  | l + 1 => fun i => stack c F u l i + c * F l (stack c F u l) i

def netX (c : ℝ) (A B : ℕ → Mat n) (u : Vec n) : ℕ → Vec n :=
  stack c (fun l => branch (A l) (B l)) u

/-- The loss-free backward signal after k blocks in reverse order. -/
def netD (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (v : Vec n) : ℕ → Vec n :=
  stack c (fun k => branch (trans (B (L - (k + 1)))) (trans (A (L - (k + 1))))) v

/-- The signal at the output of block l. The scalar loss derivative is separate. -/
def downstream (c : ℝ) (L : ℕ) (A B : ℕ → Mat n) (v : Vec n) (l : ℕ) : Vec n :=
  netD c L A B v (L - (l + 1))

def deltaA (a χ : ℝ) (B : Mat n) (x d : Vec n) : Mat n :=
  rank (-a * χ) (mv (trans B) d) x

def deltaB (a χ : ℝ) (A : Mat n) (x d : Vec n) : Mat n :=
  rank (-a * χ) d (mv A x)

def corr (A B : Mat n) (x d : Vec n) : ℝ := dot (mv A x) (mv (trans B) d)

def trainedBranch (a χ : ℝ) (A B : Mat n) (x d : Vec n) (y : Vec n) : Vec n :=
  branch (fun i j => A i j + deltaA a χ B x d i j)
    (fun i j => B i j + deltaB a χ A x d i j) y

def tangentBranch (a χ : ℝ) (A B : Mat n) (x d : Vec n) (y : Vec n) : Vec n :=
  fun i => branch A B y i + mv B (mv (deltaA a χ B x d) y) i
    + mv (deltaB a χ A x d) (mv A y) i

def trained (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) : ℕ → Vec n :=
  stack c (fun l => trainedBranch a χ (A l) (B l) (netX c A B u l)
    (downstream c L A B v l)) u

def tangent (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) : ℕ → Vec n :=
  stack c (fun l => tangentBranch a χ (A l) (B l) (netX c A B u l)
    (downstream c L A B v l)) u

lemma linear_one (A : Mat n) (x : Vec n) : Ops.linear 1 A x = mv A x := by
  funext i
  simp [Ops.linear_apply, mv]

lemma block_eq (c : ℝ) (A B : Mat n) (x : Vec n) :
    block c A B x = fun i => x i + c * branch A B x i := by
  unfold BlockDepthTwo.block branch
  rw [linear_one, linear_one]
  rfl

lemma netX_succ (c : ℝ) (A B : ℕ → Mat n) (u : Vec n) (l : ℕ) :
    netX c A B u (l + 1) = block c (A l) (B l) (netX c A B u l) := by
  rw [block_eq]
  rfl

lemma netX_congr (c : ℝ) (A B A' B' : ℕ → Mat n) (u : Vec n) :
    ∀ l, (∀ k < l, A k = A' k ∧ B k = B' k) → netX c A B u l = netX c A' B' u l
  | 0, _ => rfl
  | l + 1, h => by
    rw [netX_succ, netX_succ, netX_congr c A B A' B' u l (fun k hk => h k (by omega)),
      (h l (by omega)).1, (h l (by omega)).2]

lemma netD_congr {L : ℕ} (c : ℝ) (A B A' B' : ℕ → Mat n) (v : Vec n) :
    ∀ k, k ≤ L → (∀ l, L - k ≤ l → l < L → A l = A' l ∧ B l = B' l) →
      netD c L A B v k = netD c L A' B' v k
  | 0, _, _ => rfl
  | k + 1, hk, h => by
    have ih := netD_congr c A B A' B' v k (by omega) (fun l hl hlL => h l (by omega) hlL)
    have he := h (L - (k + 1)) (by omega) (by omega)
    change (fun i => netD c L A B v k i + c *
      branch (trans (B (L - (k + 1)))) (trans (A (L - (k + 1)))) (netD c L A B v k) i) = _
    change _ = (fun i => netD c L A' B' v k i + c *
      branch (trans (B' (L - (k + 1)))) (trans (A' (L - (k + 1)))) (netD c L A' B' v k) i)
    rw [ih, he.1, he.2]

end TensorEngine.BlockDepthTwo
