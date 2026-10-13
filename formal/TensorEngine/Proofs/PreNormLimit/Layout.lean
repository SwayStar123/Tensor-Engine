/- Instruction layout of the pre-norm residual network's T-step training program (`Prog.lean`).

   Instructions 0 and 1 are the initial G-vars (the embedding vector u, the readout vector v). Then T + 1 steps of
   `bz = 2 L (T + 2) + 1` instructions each. Within step t, in this order:
     for every block l = 0, ..., L - 1: the norm moment M(l, t) = ms(x_l^t) (the mean square of the norm's input), then
       T moment slots P(l, r, t) = ⟨z_l^r, z_l^t⟩_n (r < T; used for r < t; z = act(norm(x))), then the forward use of W_l on
       z_l^t = act(γ s(M(l,t)) x_l^t);
     the output moment f_t = ⟨v_t, x_L^t⟩_n;
     for every block l = L - 1, ..., 0: T moment slots Q(l, r, t) = ⟨δ_(l+1)^r, δ_(l+1)^t⟩_n, then the transposed use of
       W_l on δ_(l+1)^t, then the radial moment τ(l, t) = ⟨w_l^t, x_l^t⟩_n (w = the gradient at the norm's output).
   `Role` is the decoded meaning of an instruction index; every use of a matrix W_l is one of its forward / transposed
   uses, every other instruction has its own placeholder matrix and the constant input 1. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.NormNum

noncomputable section

namespace TensorEngine.Programs.PreNorm

section Layout

variable (L T : ℕ)

/-- Instructions per training step. -/
def bz : ℕ := 2 * (L * (T + 2)) + 1

def posM (l : ℕ) : ℕ := l * (T + 2)
def posP (l r : ℕ) : ℕ := l * (T + 2) + 1 + r
def posF (l : ℕ) : ℕ := l * (T + 2) + (T + 1)
def posO : ℕ := L * (T + 2)
def posQ (l r : ℕ) : ℕ := L * (T + 2) + 1 + (L - 1 - l) * (T + 2) + r
def posB (l : ℕ) : ℕ := L * (T + 2) + 1 + (L - 1 - l) * (T + 2) + T
def posA (l : ℕ) : ℕ := L * (T + 2) + 1 + (L - 1 - l) * (T + 2) + (T + 1)

/-- Moment slot of M(l, t) = ms(x_l^t). -/
def iM (l t : ℕ) : ℕ := 2 + (posM T l + bz L T * t)
/-- Moment slot of P(l, r, t). -/
def iP (l r t : ℕ) : ℕ := 2 + (posP T l r + bz L T * t)
/-- Forward use of W_l at step t. -/
def iF (l t : ℕ) : ℕ := 2 + (posF T l + bz L T * t)
/-- Output moment f_t. -/
def iO (t : ℕ) : ℕ := 2 + (posO L T + bz L T * t)
/-- Moment slot of Q(l, r, t). -/
def iQ (l r t : ℕ) : ℕ := 2 + (posQ L T l r + bz L T * t)
/-- Transposed use of W_l at step t. -/
def iB (l t : ℕ) : ℕ := 2 + (posB L T l + bz L T * t)
/-- Moment slot of τ(l, t). -/
def iA (l t : ℕ) : ℕ := 2 + (posA L T l + bz L T * t)

/-- The number of instructions. -/
def tK : ℕ := 2 + bz L T * (T + 1)

/-- The meaning of an instruction. -/
inductive Role
  | emb | vec | mm (t l : ℕ) | pm (t l r : ℕ) | fw (t l : ℕ) | out (t : ℕ) | qm (t l r : ℕ) | bw (t l : ℕ) | tm (t l : ℕ)
  deriving DecidableEq

/-- Decode an instruction index. -/
def dec (k : ℕ) : Role :=
  if k = 0 then Role.emb else if k = 1 then Role.vec else
  if (k - 2) % bz L T < L * (T + 2) then
    (if ((k - 2) % bz L T) % (T + 2) = 0 then Role.mm ((k - 2) / bz L T) (((k - 2) % bz L T) / (T + 2))
      else if ((k - 2) % bz L T) % (T + 2) < T + 1 then
        Role.pm ((k - 2) / bz L T) (((k - 2) % bz L T) / (T + 2)) ((((k - 2) % bz L T) % (T + 2)) - 1)
      else Role.fw ((k - 2) / bz L T) (((k - 2) % bz L T) / (T + 2)))
  else if (k - 2) % bz L T = L * (T + 2) then Role.out ((k - 2) / bz L T)
  else
    (if (((k - 2) % bz L T) - L * (T + 2) - 1) % (T + 2) < T then
      Role.qm ((k - 2) / bz L T) (L - 1 - (((k - 2) % bz L T) - L * (T + 2) - 1) / (T + 2))
        ((((k - 2) % bz L T) - L * (T + 2) - 1) % (T + 2))
     else if (((k - 2) % bz L T) - L * (T + 2) - 1) % (T + 2) = T then
      Role.bw ((k - 2) / bz L T) (L - 1 - (((k - 2) % bz L T) - L * (T + 2) - 1) / (T + 2))
     else Role.tm ((k - 2) / bz L T) (L - 1 - (((k - 2) % bz L T) - L * (T + 2) - 1) / (T + 2)))

variable {L T}

lemma bz_pos : 0 < bz L T := by unfold bz; omega

lemma mul_T2_le {a b : ℕ} (h : a < b) : a * (T + 2) + (T + 2) ≤ b * (T + 2) := by
  have := Nat.mul_le_mul_right (T + 2) (Nat.succ_le_of_lt h)
  rwa [Nat.succ_mul] at this

lemma posM_lt {l : ℕ} (hl : l < L) : posM T l < L * (T + 2) := by
  unfold posM
  have := mul_T2_le (T := T) hl
  omega

lemma posP_lt {l r : ℕ} (hl : l < L) (hr : r < T) : posP T l r < L * (T + 2) := by
  unfold posP
  have := mul_T2_le (T := T) hl
  omega

lemma posF_lt {l : ℕ} (hl : l < L) : posF T l < L * (T + 2) := by
  unfold posF
  have := mul_T2_le (T := T) hl
  omega

lemma posQ_lt {l r : ℕ} (hl : l < L) (hr : r < T + 2) : posQ L T l r < bz L T := by
  unfold posQ bz
  have : (L - 1 - l) * (T + 2) + (T + 2) ≤ L * (T + 2) := by
    have := Nat.mul_le_mul_right (T + 2) (show L - 1 - l + 1 ≤ L by omega)
    rw [Nat.succ_mul] at this
    exact this
  omega

lemma posB_lt {l : ℕ} (hl : l < L) : posB L T l < bz L T := by
  have := posQ_lt (L := L) (T := T) hl (show T < T + 2 by omega)
  unfold posQ posB at *
  omega

lemma posA_lt {l : ℕ} (hl : l < L) : posA L T l < bz L T := by
  have := posQ_lt (L := L) (T := T) hl (show T + 1 < T + 2 by omega)
  unfold posQ posA at *
  omega

lemma posO_lt : posO L T < bz L T := by unfold posO bz; omega

lemma dec_aux {p : ℕ} (t : ℕ) (hp : p < bz L T) :
    (2 + (p + bz L T * t) - 2) % bz L T = p ∧ (2 + (p + bz L T * t) - 2) / bz L T = t := by
  rw [show 2 + (p + bz L T * t) - 2 = p + bz L T * t by omega]
  exact ⟨by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp],
    by rw [Nat.add_mul_div_left _ _ bz_pos, Nat.div_eq_of_lt hp, zero_add]⟩

lemma divmod_aux (l : ℕ) {r : ℕ} (hr : r < T + 2) : (l * (T + 2) + r) % (T + 2) = r ∧
    (l * (T + 2) + r) / (T + 2) = l := by
  rw [add_comm]
  exact ⟨by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr],
    by rw [Nat.add_mul_div_right _ _ (Nat.succ_pos (T + 1)), Nat.div_eq_of_lt hr, zero_add]⟩

lemma dec_zero : dec L T 0 = Role.emb := by simp [dec]
lemma dec_one : dec L T 1 = Role.vec := by simp [dec]

lemma dec_iM {l : ℕ} (t : ℕ) (hl : l < L) : dec L T (iM L T l t) = Role.mm t l := by
  have hp : posM T l < bz L T := (posM_lt hl).trans_le (by unfold bz; omega)
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t hp
  unfold dec iM
  have hk0 : ¬ (2 + (posM T l + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posM T l + bz L T * t) = 1) := by omega
  rw [if_neg hk0, if_neg hk1, h1, h2, if_pos (posM_lt hl)]
  obtain ⟨h3, h4⟩ := divmod_aux (T := T) l (show 0 < T + 2 by omega)
  unfold posM
  rw [add_zero] at h3 h4
  rw [h3, h4, if_pos rfl]

lemma dec_iP {l r : ℕ} (t : ℕ) (hl : l < L) (hr : r < T) : dec L T (iP L T l r t) = Role.pm t l r := by
  have hp : posP T l r < bz L T := (posP_lt hl hr).trans_le (by unfold bz; omega)
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t hp
  unfold dec iP
  have hk0 : ¬ (2 + (posP T l r + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posP T l r + bz L T * t) = 1) := by omega
  rw [if_neg hk0, if_neg hk1, h1, h2, if_pos (posP_lt hl hr)]
  obtain ⟨h3, h4⟩ := divmod_aux (T := T) l (show r + 1 < T + 2 by omega)
  have e : posP T l r = l * (T + 2) + (r + 1) := by unfold posP; omega
  rw [e, h3, h4, if_neg (by omega), if_pos (by omega)]
  congr 1

lemma dec_iF {l : ℕ} (t : ℕ) (hl : l < L) : dec L T (iF L T l t) = Role.fw t l := by
  have hp : posF T l < bz L T := (posF_lt hl).trans_le (by unfold bz; omega)
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t hp
  unfold dec iF
  have hk0 : ¬ (2 + (posF T l + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posF T l + bz L T * t) = 1) := by omega
  rw [if_neg hk0, if_neg hk1, h1, h2, if_pos (posF_lt hl)]
  obtain ⟨h3, h4⟩ := divmod_aux (T := T) l (show T + 1 < T + 2 by omega)
  unfold posF
  rw [h3, h4, if_neg (by omega), if_neg (by omega)]

lemma dec_iO (t : ℕ) : dec L T (iO L T t) = Role.out t := by
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t (posO_lt (L := L) (T := T))
  unfold dec iO
  have hk0 : ¬ (2 + (posO L T + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posO L T + bz L T * t) = 1) := by omega
  rw [if_neg hk0, if_neg hk1, h1, h2, if_neg (by unfold posO; omega), if_pos (by unfold posO; rfl)]

lemma dec_iQ {l r : ℕ} (t : ℕ) (hl : l < L) (hr : r < T) : dec L T (iQ L T l r t) = Role.qm t l r := by
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t (posQ_lt hl (show r < T + 2 by omega))
  unfold dec iQ
  have hk0 : ¬ (2 + (posQ L T l r + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posQ L T l r + bz L T * t) = 1) := by omega
  have hq : posQ L T l r - L * (T + 2) - 1 = (L - 1 - l) * (T + 2) + r := by unfold posQ; omega
  obtain ⟨h3, h4⟩ := divmod_aux (T := T) (L - 1 - l) (show r < T + 2 by omega)
  rw [if_neg hk0, if_neg hk1, h1, h2, if_neg (by unfold posQ; omega), if_neg (by unfold posQ; omega), hq, h3, h4,
    if_pos hr, show L - 1 - (L - 1 - l) = l by omega]

lemma dec_iB {l : ℕ} (t : ℕ) (hl : l < L) : dec L T (iB L T l t) = Role.bw t l := by
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t (posB_lt hl)
  unfold dec iB
  have hk0 : ¬ (2 + (posB L T l + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posB L T l + bz L T * t) = 1) := by omega
  have hq : posB L T l - L * (T + 2) - 1 = (L - 1 - l) * (T + 2) + T := by unfold posB; omega
  obtain ⟨h3, h4⟩ := divmod_aux (T := T) (L - 1 - l) (show T < T + 2 by omega)
  rw [if_neg hk0, if_neg hk1, h1, h2, if_neg (by unfold posB; omega), if_neg (by unfold posB; omega), hq, h3, h4,
    if_neg (by omega), if_pos rfl, show L - 1 - (L - 1 - l) = l by omega]

lemma dec_iA {l : ℕ} (t : ℕ) (hl : l < L) : dec L T (iA L T l t) = Role.tm t l := by
  obtain ⟨h1, h2⟩ := dec_aux (L := L) (T := T) t (posA_lt hl)
  unfold dec iA
  have hk0 : ¬ (2 + (posA L T l + bz L T * t) = 0) := by omega
  have hk1 : ¬ (2 + (posA L T l + bz L T * t) = 1) := by omega
  have hq : posA L T l - L * (T + 2) - 1 = (L - 1 - l) * (T + 2) + (T + 1) := by unfold posA; omega
  obtain ⟨h3, h4⟩ := divmod_aux (T := T) (L - 1 - l) (show T + 1 < T + 2 by omega)
  rw [if_neg hk0, if_neg hk1, h1, h2, if_neg (by unfold posA; omega), if_neg (by unfold posA; omega), hq, h3, h4,
    if_neg (by omega), if_neg (by omega), show L - 1 - (L - 1 - l) = l by omega]

end Layout

end TensorEngine.Programs.PreNorm
