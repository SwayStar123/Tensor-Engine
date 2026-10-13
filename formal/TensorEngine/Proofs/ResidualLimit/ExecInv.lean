/- The training program IS T executed SGD steps of the residual network (induction on the step).

   Weights after t steps (`rState`), starting from the program's arrays (u = g^0, v = g^1, W_l = matrix l): u = x_0^t,
   v = v_t, and every block acts on any vector as the initial block minus the sum of its own rank-one updates,
       (W_l^(t) x)_i/√n = (W_l x)_i/√n − η_W c Σ_(s<t) ⟨act x_l^s, x⟩_n δ_(l+1),i^s,
   and transposed (`rInv`). Given the invariant, the executed forward pass at step t is `val` of the program's rows
   (`rInv_X`), its output is the program's moment f_t (`rInv_out`), its backprop signals are `val` (`rInv_D`), and one
   more executed step preserves the invariant (`rInv_succ`). At every width and every weight value. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.ResidualLimit.ExecProg
import TensorEngine.Proofs.ResidualLimit.OneStep

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs.GenX

section Exec

variable (act dact dl : ℝ → ℝ) (c ηu ηW ηv s0 σv : ℝ) (L T : ℕ) {n : ℕ} (Ws : Idx (L + 3) n → ℝ)

local notation "VAL" => val act dact dl c ηu ηW ηv L T
local notation "RW" => rRw act dact dl c ηu ηW ηv s0 σv L T Ws
local notation "MO" => rMo act dact dl c ηu ηW ηv s0 σv L T Ws

/-- The executed network's weights after t SGD steps (learning rate η n per group), starting from the program's arrays:
    u = g^0, W_l = the program's matrix l, v = g^1. -/
def rState : ℕ → (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (fun i => RW i 0, rW0 L Ws, fun i => RW i 1)
  | t + 1 => netStep act dact dl c L ηu ηW ηv (rState t)

local notation "ST" => rState act dact dl c ηu ηW ηv s0 σv L T Ws

/-- The invariant of the weights after t steps. -/
def rInv (t : ℕ) : Prop :=
  (∀ i, (ST t).1 i = VAL (RW i) MO t 0) ∧
  (∀ i, (ST t).2.2 i = VAL (RW i) MO t (L + 1)) ∧
  (∀ l, l < L → ∀ (x : Fin n → ℝ) (i : Fin n),
      (∑ j, (ST t).2.1 l i j * x j) * (1 / Real.sqrt n)
        = (∑ j, rW0 L Ws l i j * x j) * (1 / Real.sqrt n)
          - ηW * c * ∑ s : Fin t, ((∑ j, act (VAL (RW j) MO s l) * x j) / n)
              * VAL (RW i) MO s (2 * L + 2 - (l + 1))) ∧
  (∀ l, l < L → ∀ (y : Fin n → ℝ) (j : Fin n),
      (∑ i, y i * (ST t).2.1 l i j) * (1 / Real.sqrt n)
        = (∑ i, y i * rW0 L Ws l i j) * (1 / Real.sqrt n)
          - ηW * c * ∑ s : Fin t, ((∑ i, VAL (RW i) MO s (2 * L + 2 - (l + 1)) * y i) / n)
              * act (VAL (RW j) MO s l))

lemma rInv_zero : rInv act dact dl c ηu ηW ηv s0 σv L T Ws 0 := by
  refine ⟨fun i => ?_, fun i => ?_, fun l _ x i => ?_, fun l _ y j => ?_⟩
  · rw [val_X0]; simp [rState]
  · rw [val_V]; simp [rState]
  · simp [rState]
  · simp [rState]

variable {act dact dl c ηu ηW ηv s0 σv L T Ws}

/-- Given the invariant, the executed stream at step t is `val` of the program's rows. -/
lemma rInv_X {t : ℕ} (ht : t ≤ T) (hI : rInv act dact dl c ηu ηW ηv s0 σv L T Ws t) :
    ∀ l, l ≤ L → ∀ i, netX act c (ST t).2.1 (ST t).1 l i = VAL (RW i) MO t l := by
  intro l
  induction l with
  | zero => intro _ i; exact hI.1 i
  | succ l ih =>
      intro hl i
      have hlL : l < L := Nat.lt_of_succ_le hl
      rw [netX_succ_apply, ih hlL.le i]
      have hy : (fun j => act (netX act c (ST t).2.1 (ST t).1 l j)) = fun j => act (VAL (RW j) MO t l) :=
        funext fun j => by rw [ih hlL.le j]
      rw [hy, Ops.linear_apply, hI.2.2.1 l hlL (fun j => act (VAL (RW j) MO t l)) i, val_X t (by omega) hl]
      simp only [Nat.add_sub_cancel]
      rw [rG_iF act dact dl c ηu ηW ηv s0 σv L T Ws hlL ht i]
      have hP : ∀ s : Fin t, MO (iP L T l s t)
          = (∑ j, act (VAL (RW j) MO s l) * act (VAL (RW j) MO t l)) / n := fun s =>
        rMo_P act dact dl c ηu ηW ηv s0 σv L T Ws hlL s.isLt ht
      simp only [hP]

/-- The executed output at step t is the program's output moment f_t. -/
lemma rInv_out {t : ℕ} (ht : t ≤ T) (hI : rInv act dact dl c ηu ηW ηv s0 σv L T Ws t) :
    netOut act c L (ST t).2.1 (ST t).1 (ST t).2.2 = MO (iO L T t) := by
  rw [rMo_O act dact dl c ηu ηW ηv s0 σv L T Ws ht]
  unfold netOut
  rw [Ops.linear_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  show (ST t).2.2 j * netX act c (ST t).2.1 (ST t).1 L j = _
  rw [hI.2.1 j, rInv_X ht hI L le_rfl j]

/-- The executed backprop signals at step t are `val` of the program's rows (slot L + 2 + k is δ_(L-k)). -/
lemma rInv_D {t : ℕ} (ht : t ≤ T) (hI : rInv act dact dl c ηu ηW ηv s0 σv L T Ws t) :
    ∀ k, k ≤ L → ∀ i, netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 k i = VAL (RW i) MO t (L + 2 + k) := by
  intro k
  induction k with
  | zero =>
      intro _ i
      simp only [Nat.add_zero]
      rw [val_DL]
      show dl (netOut act c L (ST t).2.1 (ST t).1 (ST t).2.2) * (ST t).2.2 i = _
      rw [rInv_out ht hI, hI.2.1 i]
  | succ k ih =>
      intro hk i
      have hkL : k + 1 ≤ L := hk
      have hlL : L - (k + 1) < L := by omega
      have e : netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 (k + 1) i
          = netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 k i
            + c * dact (netX act c (ST t).2.1 (ST t).1 (L - (k + 1)) i)
              * Ops.linearT (1 / Real.sqrt n) ((ST t).2.1 (L - (k + 1)))
                  (netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 k) i := rfl
      have hs1 : L + 2 + (k + 1) - 1 = L + 2 + k := by omega
      have hs2 : 2 * L + 2 - (L + 2 + (k + 1)) = L - (k + 1) := by omega
      have hs3 : 2 * L + 2 - (L - (k + 1) + 1) = L + 2 + k := by omega
      rw [e, ih (by omega) i, rInv_X ht hI (L - (k + 1)) (by omega) i, val_D t (show L + 3 ≤ L + 2 + (k + 1) by omega)]
      simp only [hs1, hs2]
      have hy : netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 k = fun j => VAL (RW j) MO t (L + 2 + k) :=
        funext fun j => ih (by omega) j
      rw [hy, Ops.linearT_apply, hI.2.2.2 (L - (k + 1)) hlL (fun j => VAL (RW j) MO t (L + 2 + k)) i,
        rG_iB act dact dl c ηu ηW ηv s0 σv L T Ws hlL ht i, hs3]
      have hQ : ∀ s : Fin t, MO (iQ L T (L - (k + 1)) s t)
          = (∑ j, VAL (RW j) MO s (L + 2 + k) * VAL (RW j) MO t (L + 2 + k)) / n := fun s => by
        rw [rMo_Q act dact dl c ηu ηW ηv s0 σv L T Ws hlL s.isLt ht, hs3]
      simp only [hQ]

/-- One executed step preserves the invariant. -/
theorem rInv_succ {t : ℕ} (ht : t < T) (hI : rInv act dact dl c ηu ηW ηv s0 σv L T Ws t) :
    rInv act dact dl c ηu ηW ηv s0 σv L T Ws (t + 1) := by
  have htT : t ≤ T := ht.le
  have hD := rInv_D htT hI
  have hX := rInv_X htT hI
  have hO := rInv_out htT hI
  refine ⟨fun i => ?_, fun i => ?_, fun l hl x i => ?_, fun l hl y j => ?_⟩
  · have h := step_u act dact dl c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 i
    simp only [Prod.mk.eta] at h
    show (netStep act dact dl c L ηu ηW ηv (ST t)).1 i = _
    rw [h, hD L le_rfl i, hI.1 i, show L + 2 + L = 2 * L + 2 by omega, val_X0 (t + 1), val_X0 t]
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring
  · have h := step_v act dact dl c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 i
    simp only [Prod.mk.eta] at h
    show (netStep act dact dl c L ηu ηW ηv (ST t)).2.2 i = _
    rw [h, hO, hX L le_rfl i, hI.2.1 i, val_V (t + 1), val_V t]
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring
  · have h := step_blk act dact dl c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 l i x
    simp only [Prod.mk.eta] at h
    show (∑ j, (netStep act dact dl c L ηu ηW ηv (ST t)).2.1 l i j * x j) * (1 / Real.sqrt n) = _
    have hd : netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 (L - (l + 1)) i
        = VAL (RW i) MO t (2 * L + 2 - (l + 1)) := by
      rw [hD _ (by omega) i, show L + 2 + (L - (l + 1)) = 2 * L + 2 - (l + 1) by omega]
    have hx : ∀ j, act (netX act c (ST t).2.1 (ST t).1 l j) = act (VAL (RW j) MO t l) :=
      fun j => by rw [hX l hl.le j]
    rw [h, hd]
    simp only [hx]
    rw [hI.2.2.1 l hl x i, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring
  · have hn : (n : ℝ) ≠ 0 := n_ne_zero' j
    have h := step_blkT act dact dl c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 l j y hn
    simp only [Prod.mk.eta] at h
    show (∑ i, y i * (netStep act dact dl c L ηu ηW ηv (ST t)).2.1 l i j) * (1 / Real.sqrt n) = _
    have hd : ∀ i, netDk act dact dl c L (ST t).2.1 (ST t).1 (ST t).2.2 (L - (l + 1)) i
        = VAL (RW i) MO t (2 * L + 2 - (l + 1)) := fun i => by
      rw [hD _ (by omega) i, show L + 2 + (L - (l + 1)) = 2 * L + 2 - (l + 1) by omega]
    rw [h, hX l hl.le j]
    simp only [hd]
    rw [hI.2.2.2 l hl y j, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring

theorem rInv_all : ∀ t, t ≤ T → rInv act dact dl c ηu ηW ηv s0 σv L T Ws t
  | 0, _ => rInv_zero act dact dl c ηu ηW ηv s0 σv L T Ws
  | t + 1, h => rInv_succ (Nat.lt_of_succ_le h) (rInv_all t (Nat.le_of_succ_le h))

/-- **The program is T executed SGD steps**: after t ≤ T steps the executed network's output is the program's moment
    f_t, its stream is `val` of the program's rows, its readout weights are v_t (every width, every weight value). -/
theorem rState_exec {t : ℕ} (ht : t ≤ T) :
    netOut act c L (ST t).2.1 (ST t).1 (ST t).2.2 = MO (iO L T t) ∧
    (∀ l, l ≤ L → ∀ i, netX act c (ST t).2.1 (ST t).1 l i = VAL (RW i) MO t l) ∧
    (∀ i, (ST t).2.2 i = VAL (RW i) MO t (L + 1)) := by
  have hI := rInv_all (act := act) (dact := dact) (dl := dl) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv) (s0 := s0)
    (σv := σv) (L := L) (T := T) (Ws := Ws) t ht
  exact ⟨rInv_out ht hI, rInv_X ht hI, hI.2.1⟩

end Exec

end TensorEngine.Programs.ResNet
