/- Read the two factor Gram blocks from the batch program's moments. -/
import TensorEngine.Proofs.SpanBatch.ExecStep
import TensorEngine.Proofs.Programs.General.RowBasic

noncomputable section

open Finset

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

lemma factor_col {t B : ℕ} (p : Factor t B) : (finProdFinEquiv p).val = p.1.val * B + p.2.val := by
  change p.2.val + B * p.1.val = _
  rw [Nat.mul_comm B, Nat.add_comm]

lemma sum_flat {t B : ℕ} (f : Factor t B → Factor t B → ℝ) :
    (∑ p, ∑ q, f p q) = ∑ p : Fin ((t + 1) * B), ∑ q : Fin ((t + 1) * B),
      f (finProdFinEquiv.symm p) (finProdFinEquiv.symm q) := by
  calc
    _ = ∑ p : Fin ((t + 1) * B), ∑ q, f (finProdFinEquiv.symm p) q :=
      (finProdFinEquiv.symm.sum_comp fun p => ∑ q, f p q).symm
    _ = _ := Finset.sum_congr rfl fun p _ => (finProdFinEquiv.symm.sum_comp (f (finProdFinEquiv.symm p))).symm

/-- The moment index of a pair of gradient factors. -/
def gramIdx (C : Cfg) {t : ℕ} : Factor t C.B ⊕ Factor t C.B → Factor t C.B ⊕ Factor t C.B → ℕ
  | .inl p, .inl q => C.lay.qIdx (min (finProdFinEquiv p).val (finProdFinEquiv q).val)
      (max (finProdFinEquiv p).val (finProdFinEquiv q).val)
  | .inr p, .inr q => C.lay.pIdx (min (finProdFinEquiv p).val (finProdFinEquiv q).val)
      (max (finProdFinEquiv p).val (finProdFinEquiv q).val)
  | .inl p, .inr q | .inr q, .inl p =>
    let r := (finProdFinEquiv p).val
    let s := (finProdFinEquiv q).val
    if r ≤ s then C.lay.mixIdx false r s else C.lay.mixIdx true s r

/-- Assemble the full factor Gram matrix from the program's moments. -/
def readGram (C : Cfg) (m : ℕ → ℝ) (t : ℕ) : FactorGram t C.B :=
  fun p q => m (gramIdx C p q)

lemma gramIdx_lt {C : Cfg} {t : ℕ} (ht : t < C.T) (p q : Factor t C.B ⊕ Factor t C.B) :
    gramIdx C p q < C.lay.bS ((t + 1) * C.B) := by
  have hN : (t + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ ht
  rcases p with p | p <;> rcases q with q | q <;>
    have hp := (finProdFinEquiv p).isLt <;> have hq := (finProdFinEquiv q).isLt
  · exact C.lay.lt_bS' (pos2_lt_bsz (by omega)) (by omega)
  · simp only [gramIdx]
    split_ifs
    · exact C.lay.lt_bS' (C.lay.mixPos_lt_bsz false (by omega)) hq
    · exact C.lay.lt_bS' (C.lay.mixPos_lt_bsz true (by omega)) hp
  · simp only [gramIdx]
    split_ifs
    · exact C.lay.lt_bS' (C.lay.mixPos_lt_bsz false (by omega)) hp
    · exact C.lay.lt_bS' (C.lay.mixPos_lt_bsz true (by omega)) hq
  · exact C.lay.lt_bS' (pos_lt_bsz (by omega)) (by omega)

variable {F : MatMap} (C : Cfg) (form : ∀ t, F.SpanForm C.B t)

/-- Flatten the optimizer's coefficients in pseudo-column order. -/
def spanCore : Core C.B :=
  fun m t p q => (form t).K (finProdFinEquiv.symm p) (finProdFinEquiv.symm q) (readGram C m t)

theorem spanCore_causal : Causal C (spanCore C form) := by
  intro m m' t ht hm
  have eqGram : readGram C m t = readGram C m' t := by
    funext p q
    exact hm _ (gramIdx_lt ht p q)
  funext p q
  exact congrArg ((form t).K (finProdFinEquiv.symm p) (finProdFinEquiv.symm q)) eqGram

theorem continuous_readGram {k : ℕ} (t : ℕ) : Continuous (fun m : Fin k → ℝ => readGram C (eg m) t) :=
  continuous_pi fun p => continuous_pi fun q => continuous_eg (gramIdx C p q)

section Realization

variable {C : Cfg} {c : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ}
  {η lam : ℝ} {n : ℕ} (Ws : Idx (C.lay.tK + 1) n → ℝ)

local notation "R" => row C c K act dact dl η lam Ws
local notation "M" => moments C c K act dact dl η lam Ws

/-- Left factors of the empirical gradient history. -/
def left {t : ℕ} (p : Factor t C.B) (i : Fin n) : ℝ :=
  delta C c K act dact dl η lam (R i) M (finProdFinEquiv p)

/-- Right factors of the empirical gradient history. -/
def right {t : ℕ} (p : Factor t C.B) (i : Fin n) : ℝ :=
  act (h1 C c K act dact η lam (R i) M (finProdFinEquiv p))

local notation "LF" => left (c := c) (K := K) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) Ws
local notation "RF" => right (c := c) (K := K) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) Ws

set_option maxHeartbeats 450000 in
theorem realized_gram (hca : Causal C K) {t : ℕ} (ht : t < C.T) :
    readGram C M t = factorGram LF RF := by
  let D : Factor t C.B → Fin n → ℝ := LF
  let H : Factor t C.B → Fin n → ℝ := RF
  have hN : (t + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ ht
  have gram (p q : Fin ((t + 1) * C.B)) :
      M (C.lay.qIdx (min p.val q.val) (max p.val q.val)) = (∑ i, D (finProdFinEquiv.symm p) i *
        D (finProdFinEquiv.symm q) i) / n := by
    have hp := p.isLt
    have hq := q.isLt
    rcases le_total p.val q.val with h | h
    · rw [min_eq_left h, max_eq_right h, moments_q C c K act dact dl η lam Ws hca h
        (by omega) ((lt_of_lt_of_le q.isLt hN).trans_le (S_le_nb C))]
      simp only [D, left, Equiv.apply_symm_apply, Bool.false_eq_true, if_false, if_pos rfl]
    · rw [min_eq_right h, max_eq_left h, moments_q C c K act dact dl η lam Ws hca h
        (by omega) ((lt_of_lt_of_le p.isLt hN).trans_le (S_le_nb C))]
      simp only [D, left, Equiv.apply_symm_apply, Bool.false_eq_true, if_false, if_pos rfl]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have gram' (p q : Fin ((t + 1) * C.B)) :
      M (C.lay.pIdx (min p.val q.val) (max p.val q.val)) = (∑ i, H (finProdFinEquiv.symm p) i *
        H (finProdFinEquiv.symm q) i) / n := by
    have hp := p.isLt
    have hq := q.isLt
    rcases le_total p.val q.val with h | h
    · rw [min_eq_left h, max_eq_right h, moments_p C c K act dact dl η lam Ws hca h
        (by omega) ((lt_of_lt_of_le q.isLt hN).trans_le (S_le_nb C))]
      simp only [H, right, Equiv.apply_symm_apply, Bool.false_eq_true, if_false, if_pos rfl]
    · rw [min_eq_right h, max_eq_left h, moments_p C c K act dact dl η lam Ws hca h
        (by omega) ((lt_of_lt_of_le p.isLt hN).trans_le (S_le_nb C))]
      simp only [H, right, Equiv.apply_symm_apply, Bool.false_eq_true, if_false, if_pos rfl]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have gramMix (p q : Fin ((t + 1) * C.B)) :
      M (if p.val ≤ q.val then C.lay.mixIdx false p q else C.lay.mixIdx true q p) =
        (∑ i, D (finProdFinEquiv.symm p) i * H (finProdFinEquiv.symm q) i) / n := by
    have hp := p.isLt
    have hq := q.isLt
    by_cases h : p.val ≤ q.val
    · rw [if_pos h, moments_mix C c K act dact dl η lam Ws hca false h
        (by omega) ((lt_of_lt_of_le q.isLt hN).trans_le (S_le_nb C))]
      simp only [D, H, left, right, Equiv.apply_symm_apply, Bool.false_eq_true, if_false, if_pos rfl]
    · rw [if_neg h, moments_mix C c K act dact dl η lam Ws hca true (by omega)
        (by omega) ((lt_of_lt_of_le p.isLt hN).trans_le (S_le_nb C))]
      simp only [D, H, left, right, Equiv.apply_symm_apply, Bool.false_eq_true, if_false, if_pos rfl]
      congr 1
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  funext p q
  rcases p with p | p <;> rcases q with q | q
  · simpa only [readGram, gramIdx, factorGram, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr] using gram (finProdFinEquiv p) (finProdFinEquiv q)
  · simpa only [readGram, gramIdx, factorGram, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr] using gramMix (finProdFinEquiv p) (finProdFinEquiv q)
  · simpa only [readGram, gramIdx, factorGram, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr, mul_comm] using gramMix (finProdFinEquiv q) (finProdFinEquiv p)
  · simpa only [readGram, gramIdx, factorGram, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr] using gram' (finProdFinEquiv p) (finProdFinEquiv q)

end Realization

variable {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

/-- Interpret a span form with the program's flattened core and scalar step multiplier. -/
theorem readsSpan_of_core (K : Core C.B) (hca : Causal C K)
    (hcoeff : ∀ m t (p q : Factor t C.B),
      (form t).K p q (readGram C m t) = -lam * K m t (finProdFinEquiv p) (finProdFinEquiv q)) :
    ReadsSpan C (fun t => (form t).c) K act dact dl η lam F := by
  intro n Ws t ht
  dsimp only
  intro W i j
  let c := fun t => (form t).c
  let R := row C c K act dact dl η lam Ws
  let M := moments C c K act dact dl η lam Ws
  let D : Factor t C.B → Fin n → ℝ := left (c := c) (K := K)
    (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) Ws
  let H : Factor t C.B → Fin n → ℝ := right (c := c) (K := K)
    (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) Ws
  have hh : outerHist D H =
      (fun s i j => ∑ a : Fin C.B, delta C c K act dact dl η lam (R i) M (s.val * C.B + a)
        * act (h1 C c K act dact η lam (R j) M (s.val * C.B + a))) := by
    funext s i j
    simp only [outerHist, D, H, left, right, factor_col, R, M]
  rw [← hh, (form t).eq n W D H]
  dsimp only
  have hg : readGram C M t = factorGram D H := realized_gram Ws hca ht
  have hs : (∑ p : Factor t C.B, ∑ q : Factor t C.B,
      (form t).K p q (factorGram D H) * D p i * H q j) =
      -lam * ∑ p : Fin ((t + 1) * C.B), ∑ q : Fin ((t + 1) * C.B),
        K M t p q * delta C c K act dact dl η lam (R i) M p * act (h1 C c K act dact η lam (R j) M q) := by
    rw [sum_flat]
    simp_rw [← hg, hcoeff, Equiv.apply_symm_apply, mul_assoc (-lam), ← Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
    simp only [D, H, left, right, Equiv.apply_symm_apply, R, M]
  rw [hs]
  ring

theorem readsSpan_of_form :
    ReadsSpan C (fun t => (form t).c) (spanCore C form) act dact dl η (-1) F :=
  readsSpan_of_core C form _ (spanCore_causal C form) fun m t p q => by
    simp only [spanCore, Equiv.symm_apply_apply, neg_neg, one_mul]

end TensorEngine.Programs.GenX.SpanBatch
