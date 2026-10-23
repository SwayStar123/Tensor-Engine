/- The pre-norm training program IS T executed SGD steps of the pre-norm residual network (induction on the step).

   Weights after t steps (`rState`), starting from the program's arrays (u = g^0, v = g^1, W_l = matrix l): u = x_0^t,
   v = v_t, and every block acts on any vector as the initial block minus the sum of its own rank-one updates,
       (W_l^(t) x)_i/√n = (W_l x)_i/√n − η_W c Σ_(s<t) ⟨z_l^s, x⟩_n δ_(l+1),i^s,   z_l^s = act(γ sc(M(l,s)) x_l^s),
   and transposed (`rInv`). Given the invariant and the scale hypothesis `ScaleOK` (the program's scale function is the
   executed norm's, sc(M) = 1/sqrt(M + ε) at the program's norm moments), the executed forward pass at step t is `val` of
   the program's rows (`rInv_X`; the executed `Ops.rmsnormGain` of x_l^t is γ sc(M(l,t)) x_l^t because the moment M(l,t) is
   ms(x_l^t)), its output is the program's moment f_t (`rInv_out`), its backprop signals through the executed norm backward
   `Ops.rmsnormGainVjp` are `val` (`rInv_D`; the radial moment τ(l,t) = ⟨w_l^t, x_l^t⟩_n is the program's), and one more
   executed step preserves the invariant (`rInv_succ`). At every width and every weight value. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.PreNormLimit.ExecProg2
import TensorEngine.Proofs.PreNormLimit.Step

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs.GenX

section Exec

variable (act dact dl sc : ℝ → ℝ) (ε c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ) {n : ℕ} (Ws : Idx (L + 3) n → ℝ)

local notation "VAL" => val act dact dl sc c ηu ηW ηv γ L T
local notation "RW" => rRw act dact dl sc c ηu ηW ηv γ s0 σv L T Ws
local notation "MO" => rMo act dact dl sc c ηu ηW ηv γ s0 σv L T Ws

/-- The executed network's weights after t SGD steps (learning rate η n per group), starting from the program's arrays:
    u = g^0, W_l = the program's matrix l, v = g^1. -/
def rState : ℕ → (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => (fun i => RW i 0, rW0 L Ws, fun i => RW i 1)
  | t + 1 => netStep act dact dl ε γ c L ηu ηW ηv (rState t)

local notation "ST" => rState act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws

/-- The program's scale function is the executed norm's scale at the program's norm moments:
    sc(M(l,t)) = 1/sqrt(M(l,t) + ε). -/
def ScaleOK : Prop := ∀ t ≤ T, ∀ l < L, sc (MO (iM L T l t)) = 1 / Real.sqrt (MO (iM L T l t) + ε)

/-- The norm's divisor is positive at the program's norm moments, M(l,t) + ε > 0 (automatic for ε > 0, because M is a
    mean of squares: `scalePos_of_eps`; for ε = 0 it is the nondegeneracy of the stream, ms(x_l^t) > 0). -/
def ScalePos : Prop := ∀ t ≤ T, ∀ l < L, 0 < MO (iM L T l t) + ε

/-- The invariant of the weights after t steps. -/
def rInv (t : ℕ) : Prop :=
  (∀ i, (ST t).1 i = VAL (RW i) MO t 0) ∧
  (∀ i, (ST t).2.2 i = VAL (RW i) MO t (L + 1)) ∧
  (∀ l, l < L → ∀ (x : Fin n → ℝ) (i : Fin n),
      (∑ j, (ST t).2.1 l i j * x j) * (1 / Real.sqrt n)
        = (∑ j, rW0 L Ws l i j * x j) * (1 / Real.sqrt n)
          - ηW * c * ∑ s : Fin t, ((∑ j, zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO s l * x j) / n)
              * VAL (RW i) MO s (2 * L + 2 - (l + 1))) ∧
  (∀ l, l < L → ∀ (y : Fin n → ℝ) (j : Fin n),
      (∑ i, y i * (ST t).2.1 l i j) * (1 / Real.sqrt n)
        = (∑ i, y i * rW0 L Ws l i j) * (1 / Real.sqrt n)
          - ηW * c * ∑ s : Fin t, ((∑ i, VAL (RW i) MO s (2 * L + 2 - (l + 1)) * y i) / n)
              * zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO s l)

lemma rInv_zero : rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws 0 := by
  refine ⟨fun i => ?_, fun i => ?_, fun l _ x i => ?_, fun l _ y j => ?_⟩
  · rw [val_X0]; simp [rState]
  · rw [val_V]; simp [rState]
  · simp [rState]
  · simp [rState]

variable {act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws}

/-- The executed norm of the program's stream at (t, l) is γ sc(M(l,t)) x_l^t. -/
lemma nz_eq (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t ≤ T) {l : ℕ} (hl : l < L)
    (i : Fin n) :
    nz ε γ (fun j => VAL (RW j) MO t l) i = γ * sc (MO (iM L T l t)) * VAL (RW i) MO t l := by
  have hM := rMo_M act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hl ht
  have hms : Ops.meanSquare n (fun j => VAL (RW j) MO t l) = MO (iM L T l t) := by
    rw [hM, Ops.meanSquare_eq]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  unfold nz
  rw [Ops.rmsnormGain_apply, hms, hS t ht l hl]
  ring

/-- ε > 0 gives the positivity of the divisor at every norm moment (M(l,t) = ms(x_l^t) ≥ 0). -/
lemma scalePos_of_eps (hε : 0 < ε) : ScalePos act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws := by
  intro t ht l hl
  have hM := rMo_M act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hl ht
  have h0 : 0 ≤ MO (iM L T l t) := by
    rw [hM]
    exact div_nonneg (Finset.sum_nonneg fun j _ => mul_self_nonneg _) (Nat.cast_nonneg n)
  linarith

/-- Given the invariant, the executed stream at step t is `val` of the program's rows. -/
lemma rInv_X (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t ≤ T)
    (hI : rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws t) :
    ∀ l, l ≤ L → ∀ i, netX act ε γ c (ST t).2.1 (ST t).1 l i = VAL (RW i) MO t l := by
  intro l
  induction l with
  | zero => intro _ i; exact hI.1 i
  | succ l ih =>
      intro hl i
      have hlL : l < L := Nat.lt_of_succ_le hl
      rw [netX_succ_apply, ih hlL.le i]
      have hz : (fun j => act (nz ε γ (netX act ε γ c (ST t).2.1 (ST t).1 l) j))
          = fun j => zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l := by
        funext j
        have hx : netX act ε γ c (ST t).2.1 (ST t).1 l = fun j => VAL (RW j) MO t l := funext (ih hlL.le)
        rw [hx, nz_eq hS ht hlL j]
        rfl
      rw [hz, Ops.linear_apply, hI.2.2.1 l hlL (fun j => zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l) i,
        val_X t (by omega) hl]
      simp only [Nat.add_sub_cancel]
      rw [rG_iF act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hlL ht i]
      have hP : ∀ s : Fin t, MO (iP L T l s t)
          = (∑ j, zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO s l
              * zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l) / n := fun s =>
        rMo_P act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hlL s.isLt ht
      simp only [hP]

/-- The executed output at step t is the program's output moment f_t. -/
lemma rInv_out (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t ≤ T)
    (hI : rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws t) :
    netOut act ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 = MO (iO L T t) := by
  rw [rMo_O act dact dl sc c ηu ηW ηv γ s0 σv L T Ws ht]
  unfold netOut
  rw [Ops.linear_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  show (ST t).2.2 j * netX act ε γ c (ST t).2.1 (ST t).1 L j = _
  rw [hI.2.1 j, rInv_X hS ht hI L le_rfl j]

/-- The executed norm backward of the branch gradient at (t, l) is γ sc(M) (w − x sc(M)² τ), `val_D`'s coefficient. -/
lemma vjp_eq (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws)
    (hP : ScalePos act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t ≤ T) {l : ℕ}
    (hl : l < L) (i : Fin n) :
    Ops.rmsnormGainVjp ε (fun _ => γ) (fun j => wRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l)
        (fun j => VAL (RW j) MO t l) i
      = γ * sc (MO (iM L T l t)) * (wRow act dact dl sc c ηu ηW ηv γ L T (RW i) MO t l
          - VAL (RW i) MO t l * sc (MO (iM L T l t)) ^ 2 * MO (iA L T l t)) := by
  have hM := rMo_M act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hl ht
  have hA := rMo_A act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hl ht
  have hms : Ops.meanSquare n (fun j => VAL (RW j) MO t l) = MO (iM L T l t) := by
    rw [hM, Ops.meanSquare_eq]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  have hn := n_ne_zero' i
  have hr : 0 < Real.sqrt (MO (iM L T l t) + ε) := Real.sqrt_pos.2 (hP t ht l hl)
  unfold Ops.rmsnormGainVjp
  rw [Ops.rmsnormVjp_apply, hms, hS t ht l hl, hA]
  set r := Real.sqrt (MO (iM L T l t) + ε) with hr0
  have hsum : ∑ j, wRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l * γ * VAL (RW j) MO t l
      = γ * ∑ j, wRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l * VAL (RW j) MO t l := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [hsum]
  field_simp

/-- The executed backprop signals at step t are `val` of the program's rows (slot L + 2 + k is δ_(L-k)). -/
lemma rInv_D (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws)
    (hP : ScalePos act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t ≤ T)
    (hI : rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws t) :
    ∀ k, k ≤ L → ∀ i, netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 k i
      = VAL (RW i) MO t (L + 2 + k) := by
  intro k
  induction k with
  | zero =>
      intro _ i
      simp only [Nat.add_zero]
      rw [val_DL]
      show dl (netOut act ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2) * (ST t).2.2 i = _
      rw [rInv_out hS ht hI, hI.2.1 i]
  | succ k ih =>
      intro hk i
      have hkL : k + 1 ≤ L := hk
      have hlL : L - (k + 1) < L := by omega
      have e : netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 (k + 1) i
          = netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 k i
            + Ops.rmsnormGainVjp ε (fun _ => γ)
              (branchGrad dact ε γ c ((ST t).2.1 (L - (k + 1))) (netX act ε γ c (ST t).2.1 (ST t).1 (L - (k + 1)))
                (netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 k))
              (netX act ε γ c (ST t).2.1 (ST t).1 (L - (k + 1))) i := rfl
      have hs1 : L + 2 + (k + 1) - 1 = L + 2 + k := by omega
      have hs2 : 2 * L + 2 - (L + 2 + (k + 1)) = L - (k + 1) := by omega
      have hs3 : 2 * L + 2 - (L - (k + 1) + 1) = L + 2 + k := by omega
      have hx : netX act ε γ c (ST t).2.1 (ST t).1 (L - (k + 1)) = fun j => VAL (RW j) MO t (L - (k + 1)) :=
        funext (rInv_X hS ht hI (L - (k + 1)) (by omega))
      have hd : netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 k = fun j => VAL (RW j) MO t (L + 2 + k) :=
        funext fun j => ih (by omega) j
      have hbg : branchGrad dact ε γ c ((ST t).2.1 (L - (k + 1))) (netX act ε γ c (ST t).2.1 (ST t).1 (L - (k + 1)))
            (netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 k)
          = fun j => wRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t (L - (k + 1)) := by
        funext j
        unfold branchGrad wRow
        rw [hx, hd, Ops.linearT_apply, hI.2.2.2 (L - (k + 1)) hlL (fun j => VAL (RW j) MO t (L + 2 + k)) j,
          rG_iB act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hlL ht j, hs3, nz_eq hS ht hlL j]
        have hQ : ∀ s : Fin t, MO (iQ L T (L - (k + 1)) s t)
            = (∑ j, VAL (RW j) MO s (L + 2 + k) * VAL (RW j) MO t (L + 2 + k)) / n := fun s => by
          rw [rMo_Q act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hlL s.isLt ht, hs3]
        simp only [hQ]
        rfl
      rw [e, ih (by omega) i, hbg, hx, vjp_eq hS hP ht hlL i,
        val_D t (show L + 3 ≤ L + 2 + (k + 1) by omega)]
      simp only [hs1, hs2]

/-- One executed step preserves the invariant. -/
theorem rInv_succ (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws)
    (hP : ScalePos act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t < T)
    (hI : rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws t) :
    rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws (t + 1) := by
  have htT : t ≤ T := ht.le
  have hD := rInv_D hS hP htT hI
  have hX := rInv_X hS htT hI
  have hO := rInv_out hS htT hI
  refine ⟨fun i => ?_, fun i => ?_, fun l hl x i => ?_, fun l hl y j => ?_⟩
  · have h := step_u act dact dl ε γ c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 i
    simp only [Prod.mk.eta] at h
    show (netStep act dact dl ε γ c L ηu ηW ηv (ST t)).1 i = _
    rw [h, hD L le_rfl i, hI.1 i, show L + 2 + L = 2 * L + 2 by omega, val_X0 (t + 1), val_X0 t]
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring
  · have h := step_v act dact dl ε γ c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 i
    simp only [Prod.mk.eta] at h
    show (netStep act dact dl ε γ c L ηu ηW ηv (ST t)).2.2 i = _
    rw [h, hO, hX L le_rfl i, hI.2.1 i, val_V (t + 1), val_V t]
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring
  · have h := step_blk act dact dl ε γ c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 l i x
    simp only [Prod.mk.eta] at h
    show (∑ j, (netStep act dact dl ε γ c L ηu ηW ηv (ST t)).2.1 l i j * x j) * (1 / Real.sqrt n) = _
    have hd : netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 (L - (l + 1)) i
        = VAL (RW i) MO t (2 * L + 2 - (l + 1)) := by
      rw [hD _ (by omega) i, show L + 2 + (L - (l + 1)) = 2 * L + 2 - (l + 1) by omega]
    have hx : ∀ j, act (nz ε γ (netX act ε γ c (ST t).2.1 (ST t).1 l) j)
        = zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l := fun j => by
      have hx' : netX act ε γ c (ST t).2.1 (ST t).1 l = fun j => VAL (RW j) MO t l := funext (hX l hl.le)
      rw [hx', nz_eq hS htT hl j]
      rfl
    rw [h, hd]
    simp only [hx]
    rw [hI.2.2.1 l hl x i, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring
  · have hn : (n : ℝ) ≠ 0 := n_ne_zero' j
    have h := step_blkT act dact dl ε γ c ηu ηW ηv L (ST t).2.1 (ST t).1 (ST t).2.2 l j y hn
    simp only [Prod.mk.eta] at h
    show (∑ i, y i * (netStep act dact dl ε γ c L ηu ηW ηv (ST t)).2.1 l i j) * (1 / Real.sqrt n) = _
    have hd : ∀ i, netDk act dact dl ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 (L - (l + 1)) i
        = VAL (RW i) MO t (2 * L + 2 - (l + 1)) := fun i => by
      rw [hD _ (by omega) i, show L + 2 + (L - (l + 1)) = 2 * L + 2 - (l + 1) by omega]
    have hx : act (nz ε γ (netX act ε γ c (ST t).2.1 (ST t).1 l) j)
        = zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l := by
      have hx' : netX act ε γ c (ST t).2.1 (ST t).1 l = fun j => VAL (RW j) MO t l := funext (hX l hl.le)
      rw [hx', nz_eq hS htT hl j]
      rfl
    rw [h, hx]
    simp only [hd]
    rw [hI.2.2.2 l hl y j, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    ring

theorem rInv_all (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws)
    (hP : ScalePos act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) :
    ∀ t, t ≤ T → rInv act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws t
  | 0, _ => rInv_zero act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws
  | t + 1, h => rInv_succ hS hP (Nat.lt_of_succ_le h) (rInv_all hS hP t (Nat.le_of_succ_le h))

/-- **The program is T executed SGD steps**: after t ≤ T steps the executed network's output is the program's moment
    f_t, its stream is `val` of the program's rows, its readout weights are v_t (every width, every weight value;
    the scale hypothesis `ScaleOK` and the positivity `ScalePos` of the norm's divisor, which holds for every ε > 0
    (`scalePos_of_eps`) and, for ε = 0, is the nondegeneracy ms(x_l^t) > 0 of the stream). -/
theorem rState_exec (hS : ScaleOK act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws)
    (hP : ScalePos act dact dl sc ε c ηu ηW ηv γ s0 σv L T Ws) {t : ℕ} (ht : t ≤ T) :
    netOut act ε γ c L (ST t).2.1 (ST t).1 (ST t).2.2 = MO (iO L T t) ∧
    (∀ l, l ≤ L → ∀ i, netX act ε γ c (ST t).2.1 (ST t).1 l i = VAL (RW i) MO t l) ∧
    (∀ i, (ST t).2.2 i = VAL (RW i) MO t (L + 1)) := by
  have hI := rInv_all hS hP t ht
  exact ⟨rInv_out hS ht hI, rInv_X hS ht hI, hI.2.1⟩

end Exec

end TensorEngine.Programs.PreNorm
