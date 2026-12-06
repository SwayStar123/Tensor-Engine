import TensorEngine.Proofs.SpanBatch.Action
import TensorEngine.Proofs.SpanBatch.Exec

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

variable {C : Cfg} {c : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}
  {F : MatMap} {n : ℕ} {Ws : Idx (C.lay.tK + 1) n → ℝ}

local notation "RW" => row C c K act dact dl η lam Ws
local notation "MO" => moments C c K act dact dl η lam Ws
local notation "XX " s:max j:max => act (h1 C c K act dact η lam (RW j) MO s)
local notation "DD " s:max i:max => delta C c K act dact dl η lam (RW i) MO s
local notation "CC" => K MO
local notation "ST" => state C c K act dact dl η lam Ws F

/-- The span formula on the empirical gradient history read by the program. -/
def ReadsSpan (C : Cfg) (c : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ)
    (η lam : ℝ) (F : MatMap) : Prop :=
  ∀ n (Ws : Idx (C.lay.tK + 1) n → ℝ) t, t < C.T →
    let R := row C c K act dact dl η lam Ws
    let M := moments C c K act dact dl η lam Ws
    let X := fun s j => act (h1 C c K act dact η lam (R j) M s)
    let D := fun s i => delta C c K act dact dl η lam (R i) M s
    ∀ (W : Fin n → Fin n → ℝ) i j,
      F n t W (fun s i j => ∑ a : Fin C.B, D (s * C.B + a) i * X (s * C.B + a) j) i j
        = c t * W i j - lam * ((∑ p : Fin ((t + 1) * C.B), ∑ q : Fin ((t + 1) * C.B),
            K M t p q * D p i * X q j) / Real.sqrt n)

lemma inv_succ (hK : Causal C K) (hF : ReadsSpan C c K act dact dl η lam F)
    {t : ℕ} (htT : t < C.T) (hI : Inv C c K act dact dl η lam Ws F t) :
    Inv C c K act dact dl η lam Ws F (t + 1) := by
  have hhist (s : ℕ) (hs : s ≤ t) (i j : Fin n) :
      (ST (t + 1)).2.2.2 s i j = ∑ a : Fin C.B, DD (s * C.B + a) i * XX (s * C.B + a) j := by
    change (if s = t then gradient C act dact dl (ST t).2.1 (ST t).1 (ST t).2.2.1 else (ST t).2.2.2 s) i j = _
    rcases hs.eq_or_lt with rfl | hs
    · rw [if_pos rfl, inv_grad hK htT.le hI]
    · rw [if_neg hs.ne, hI.2.2.1 s hs]
  have hmatrix (i j : Fin n) : (ST (t + 1)).2.1 i j
      = c t * (ST t).2.1 i j - lam * ((∑ p : Fin ((t + 1) * C.B), ∑ q : Fin ((t + 1) * C.B),
          CC t p q * DD p i * XX q j) / Real.sqrt n) := by
    change F n t (ST t).2.1 (fun s => (ST (t + 1)).2.2.2 s) i j = _
    have hh : (fun s : Fin (t + 1) => (ST (t + 1)).2.2.2 s) =
        (fun (s : Fin (t + 1)) i j => ∑ a : Fin C.B, DD (s * C.B + a) i * XX (s * C.B + a) j) := by
      funext s i j
      exact hhist s (Nat.le_of_lt_succ s.isLt) i j
    rw [hh, hF n Ws t htT]
  refine ⟨fun b hb i => ?_, fun i => ?_, fun s hs => hhist s (Nat.le_of_lt_succ hs),
    fun x i => ?_, fun y j => ?_⟩
  · have hn := nz_of i
    show BatchLimit.netH1 (bStepU C act dact dl η (ST t).2.1 (ST t).1 (ST t).2.2.1) (C.x b) i = _
    rw [netH1_stepU, h1_col_succ C c K act dact η lam _ _ t hb, ← hI.1 b hb i,
      div_eq_mul_one_div η (C.B : ℝ)]
    congr 2
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [inv_dx1 hK htT hI a.isLt i, hI.1 a a.isLt i]
    unfold Cfg.ker
    ring
  · have hn := nz_of i
    show bStepV C act dl η (ST t).2.1 (ST t).1 (ST t).2.2.1 i = _
    unfold bStepV BatchLimit.meanGradV BatchLimit.batchMean
    rw [readout_blocks C c K act dact dl η lam _ _ t, ← hI.2.1 i]
    have hs (b : Fin C.B) : BatchLimit.netGradV act (dl b) (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) i
        = dl b (MO (C.lay.outIdx (t * C.B + b))) * (1 / (n : ℝ))
          * act (h2 C c K act dact dl η lam (RW i) MO (t * C.B + b)) := by
      unfold BatchLimit.netGradV
      rw [inv_out hK htT.le hI b.isLt, inv_h2 hK htT.le hI b.isLt i]
    simp only [hs]
    congr 1
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun b _ => by field_simp
  · have hc := contract (fun i (p : Fin ((t + 1) * C.B)) => DD p i)
      (fun j (q : Fin ((t + 1) * C.B)) => XX q j) (CC t) x i
    simp_rw [hmatrix, sub_mul, mul_assoc (c t), mul_assoc lam, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [sub_mul, mul_assoc (c t), mul_assoc lam, hI.2.2.2.1, hc, decay_succ c (Nat.zero_le _)]
    rw [decay_sum c t (fun w => ∑ s : Fin ((w + 1) * C.B),
      (∑ r : Fin ((w + 1) * C.B), CC w s r * ((∑ j, XX r j * x j) / n)) * DD s i)]
    ring
  · have hmat (l : Fin n) : y l * (ST (t + 1)).2.1 l j =
        c t * (y l * (ST t).2.1 l j) -
          lam * ((∑ q : Fin ((t + 1) * C.B), ∑ p : Fin ((t + 1) * C.B), CC t p q * XX q j * DD p l)
            / Real.sqrt n * y l) := by
      rw [hmatrix]
      have hsum : (∑ p : Fin ((t + 1) * C.B), ∑ q : Fin ((t + 1) * C.B), CC t p q * DD p l * XX q j)
          = ∑ q : Fin ((t + 1) * C.B), ∑ p : Fin ((t + 1) * C.B), CC t p q * XX q j * DD p l := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun p _ => by ring
      rw [hsum]
      ring
    have hc := contract (fun j (q : Fin ((t + 1) * C.B)) => XX q j)
      (fun i (p : Fin ((t + 1) * C.B)) => DD p i) (fun q p => CC t p q) y j
    simp_rw [hmat, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [sub_mul, mul_assoc (c t), mul_assoc lam, hI.2.2.2.2, hc, decay_succ c (Nat.zero_le _)]
    rw [decay_sum c t (fun w => ∑ r : Fin ((w + 1) * C.B),
      (∑ s : Fin ((w + 1) * C.B), CC w s r * ((∑ l, DD s l * y l) / n)) * XX r j)]
    ring

/-- The executed state and the program agree at each training or evaluation block. -/
theorem state_out (hK : Causal C K) (hF : ReadsSpan C c K act dact dl η lam F)
    {t : ℕ} (ht : t ≤ C.T) {b : ℕ} (hb : b < C.B) :
    BatchLimit.netOut act (ST t).2.1 (ST t).1 (ST t).2.2.1 (C.x b) = MO (C.lay.outIdx (t * C.B + b)) ∧
    (∀ i, BatchLimit.netH1 (ST t).1 (C.x b) i = h1 C c K act dact η lam (RW i) MO (t * C.B + b)) ∧
    (∀ i, BatchLimit.netH2 act (ST t).2.1 (ST t).1 (C.x b) i
        = h2 C c K act dact dl η lam (RW i) MO (t * C.B + b)) ∧
    (∀ i, (ST t).2.2.1 i = readout C c K act dact dl η lam (RW i) MO (t * C.B)) := by
  have hI : ∀ t ≤ C.T, Inv C c K act dact dl η lam Ws F t := by
    intro t ht
    induction t with
    | zero => exact inv_zero C c K act dact dl η lam Ws F
    | succ t ih => exact inv_succ hK hF (by omega) (ih (by omega))
  exact ⟨inv_out hK ht (hI t ht) hb, (hI t ht).1 b hb, inv_h2 hK ht (hI t ht) hb, (hI t ht).2.1⟩

end TensorEngine.Programs.GenX.SpanBatch
