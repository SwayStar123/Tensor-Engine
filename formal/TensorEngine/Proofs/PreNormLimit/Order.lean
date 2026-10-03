/- Order facts of the layout: which instructions come before which. Segment starts `iS l t` (forward block l at step t,
   `iS L t = iO t`) and `jS l t` (the backward segment that consumes δ_l^t; `jS 0 t` is the start of step t + 1). -/
import TensorEngine.Proofs.PreNormLimit.Layout

noncomputable section

namespace TensorEngine.Programs.PreNorm

section Order

variable {L T : ℕ}

/-- Start of the forward segment of block l at step t (l ≤ L); iS L t = iO t. -/
def iS (L T l t : ℕ) : ℕ := 2 + (l * (T + 2) + bz L T * t)

/-- Start of the backward segment of block l - 1 at step t (1 ≤ l ≤ L); jS 0 t is the start of step t + 1. -/
def jS (L T l t : ℕ) : ℕ := 2 + (L * (T + 2) + 1 + (L - l) * (T + 2) + bz L T * t)

lemma mul_succ_T (l : ℕ) : (l + 1) * (T + 2) = l * (T + 2) + (T + 2) := Nat.succ_mul _ _

lemma mulT_mono {a b : ℕ} (h : a ≤ b) : a * (T + 2) ≤ b * (T + 2) := Nat.mul_le_mul_right _ h

lemma mulT_lt {a b : ℕ} (h : a < b) : a * (T + 2) + (T + 2) ≤ b * (T + 2) := by
  have := Nat.mul_le_mul_right (T + 2) (Nat.succ_le_of_lt h)
  rwa [Nat.succ_mul] at this

lemma mulB_lt {a b : ℕ} (h : a < b) : bz L T * a + bz L T ≤ bz L T * b := by
  have := Nat.mul_le_mul_left (bz L T) (Nat.succ_le_of_lt h)
  rwa [Nat.mul_succ] at this

lemma mulB_mono {a b : ℕ} (h : a ≤ b) : bz L T * a ≤ bz L T * b := Nat.mul_le_mul_left _ h

lemma bz_eq : bz L T = 2 * (L * (T + 2)) + 1 := rfl

lemma sub_mul_T {l : ℕ} (hl : l ≤ L) : (L - l) * (T + 2) + l * (T + 2) = L * (T + 2) := by
  rw [← Nat.add_mul]; congr 1; omega

lemma iS_mono {l l' : ℕ} (h : l ≤ l') (t : ℕ) : iS L T l t ≤ iS L T l' t := by
  unfold iS; have := mulT_mono (T := T) h; omega

lemma iS_L (t : ℕ) : iS L T L t = iO L T t := by unfold iS iO posO; omega

lemma iS_P {l : ℕ} (r t : ℕ) (hl : l < L) : iS L T l t ≤ iP L T l r t := by unfold iS iP posP; omega

lemma iP_lt_iF {l r : ℕ} (t : ℕ) (hr : r < T) : iP L T l r t < iF L T l t := by unfold iP iF posP posF; omega

lemma iF_lt_iS {l : ℕ} (t : ℕ) (hl : l < L) : iF L T l t < iS L T (l + 1) t := by
  unfold iF iS posF; rw [mul_succ_T]; omega

lemma iS_le_iF {l : ℕ} (t : ℕ) : iS L T l t ≤ iF L T l t := by unfold iS iF posF; omega

lemma iO_lt_jS (t : ℕ) : iO L T t < jS L T L t := by unfold iO jS posO; omega

lemma jS_mono {l l' : ℕ} (h : l ≤ l') (hl' : l' ≤ L) (t : ℕ) : jS L T l' t ≤ jS L T l t := by
  unfold jS
  have h1 := sub_mul_T (T := T) (show l ≤ L by omega)
  have h2 := sub_mul_T (T := T) hl'
  have h3 := mulT_mono (T := T) h
  omega

lemma iS_le_jS {l : ℕ} (hl : l ≤ L) (t : ℕ) : iS L T l t ≤ jS L T l t := by
  have h1 := iS_mono (L := L) (T := T) hl t
  rw [iS_L] at h1
  exact h1.trans ((iO_lt_jS t).le.trans (jS_mono hl le_rfl t))

lemma iA_succ {l : ℕ} (hl : l < L) (t : ℕ) : iA L T l t + 1 = jS L T l t := by
  unfold iA jS posA
  have h1 := sub_mul_T (T := T) (show l ≤ L by omega)
  have h2 : (L - 1 - l) * (T + 2) + (T + 2) = (L - l) * (T + 2) := by
    rw [← Nat.succ_mul]; congr 1; omega
  omega

lemma iB_succ {l : ℕ} (hl : l < L) (t : ℕ) : iB L T l t + 2 = jS L T l t := by
  unfold iB jS posB
  have h1 := sub_mul_T (T := T) (show l ≤ L by omega)
  have h2 : (L - 1 - l) * (T + 2) + (T + 2) = (L - l) * (T + 2) := by
    rw [← Nat.succ_mul]; congr 1; omega
  omega

lemma iQ_ge {l r : ℕ} (hl : l < L) (t : ℕ) : jS L T (l + 1) t ≤ iQ L T l r t := by
  unfold iQ jS posQ
  rw [show L - (l + 1) = L - 1 - l by omega]
  omega

lemma iQ_le_iB {l r : ℕ} (hr : r ≤ T) (t : ℕ) : iQ L T l r t ≤ iB L T l t := by
  unfold iQ iB posQ posB; omega

lemma jS_zero (t : ℕ) : jS L T 0 t = 2 + bz L T * (t + 1) := by
  have hB := bz_eq (L := L) (T := T)
  have hm : bz L T * (t + 1) = bz L T * t + bz L T := by rw [Nat.mul_add, Nat.mul_one]
  unfold jS
  simp only [Nat.sub_zero]
  omega

lemma jS_le_step {l : ℕ} (hl : l ≤ L) (t : ℕ) : jS L T l t ≤ 2 + bz L T * (t + 1) := by
  rw [← jS_zero]; exact jS_mono (Nat.zero_le l) hl t

lemma step_lt {t' t : ℕ} (h : t' < t) : 2 + bz L T * (t' + 1) ≤ 2 + bz L T * t := by
  have := mulB_lt (L := L) (T := T) h
  rw [Nat.mul_succ]; omega

lemma iS_zero_ge (t : ℕ) : 2 + bz L T * t ≤ iS L T 0 t := by unfold iS; omega

lemma iO_ge_step (t : ℕ) : 2 + bz L T * t ≤ iO L T t := by unfold iO; omega

lemma iP_lt_step {l r : ℕ} (hl : l < L) (hr : r < T) (t : ℕ) : iP L T l r t < 2 + bz L T * (t + 1) := by
  have := posP_lt hl hr
  have hB := bz_eq (L := L) (T := T)
  have hm : bz L T * (t + 1) = bz L T * t + bz L T := by rw [Nat.mul_add, Nat.mul_one]
  unfold iP; omega

lemma iF_lt_step {l : ℕ} (hl : l < L) (t : ℕ) : iF L T l t < 2 + bz L T * (t + 1) := by
  have := posF_lt (T := T) hl
  have hB := bz_eq (L := L) (T := T)
  have hm : bz L T * (t + 1) = bz L T * t + bz L T := by rw [Nat.mul_add, Nat.mul_one]
  unfold iF; omega

lemma iO_lt_step (t : ℕ) : iO L T t < 2 + bz L T * (t + 1) := by
  have hB := bz_eq (L := L) (T := T)
  have hm : bz L T * (t + 1) = bz L T * t + bz L T := by rw [Nat.mul_add, Nat.mul_one]
  unfold iO posO; omega

lemma iQ_lt_step {l r : ℕ} (hl : l < L) (hr : r < T + 2) (t : ℕ) : iQ L T l r t < 2 + bz L T * (t + 1) := by
  have := posQ_lt (L := L) (T := T) hl hr
  unfold iQ; rw [Nat.mul_succ]; omega

lemma iB_lt_step {l : ℕ} (hl : l < L) (t : ℕ) : iB L T l t < 2 + bz L T * (t + 1) := by
  have := posB_lt (L := L) (T := T) hl
  unfold iB; rw [Nat.mul_succ]; omega

lemma iM_eq_iS (l t : ℕ) : iM L T l t = iS L T l t := by unfold iM iS posM; rfl

lemma iM_lt_iP {l r : ℕ} (t : ℕ) (hr : r < T) : iM L T l t < iP L T l r t := by unfold iM iP posM posP; omega

lemma iM_lt_iF {l : ℕ} (t : ℕ) : iM L T l t < iF L T l t := by unfold iM iF posM posF; omega

lemma iM_lt_step {l : ℕ} (hl : l < L) (t : ℕ) : iM L T l t < 2 + bz L T * (t + 1) := by
  have := posM_lt (T := T) hl
  have hB := bz_eq (L := L) (T := T)
  have hm : bz L T * (t + 1) = bz L T * t + bz L T := by rw [Nat.mul_add, Nat.mul_one]
  unfold iM; omega

lemma iA_lt_step {l : ℕ} (hl : l < L) (t : ℕ) : iA L T l t < 2 + bz L T * (t + 1) := by
  have := posA_lt (L := L) (T := T) hl
  unfold iA; rw [Nat.mul_succ]; omega

lemma iB_lt_iA {l : ℕ} (t : ℕ) : iB L T l t < iA L T l t := by unfold iB iA posB posA; omega

lemma iQ_le_iA {l r : ℕ} (hr : r ≤ T + 1) (t : ℕ) : iQ L T l r t ≤ iA L T l t := by
  unfold iQ iA posQ posA; omega

lemma iA_lt_jS {l : ℕ} (hl : l < L) (t : ℕ) : iA L T l t < jS L T l t := by
  have := iA_succ (L := L) (T := T) hl t; omega

end Order

end TensorEngine.Programs.PreNorm
