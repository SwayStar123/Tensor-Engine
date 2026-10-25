/- The slot layout of the Adam-trained attention GenX program (`Prog`).

   One slot is both an instruction (a G-var) and an event index. Slots (`Slot S d`): the embedding columns `emb c`
   and the initial readout `rd`; the uses `fw μ p` of W_Q, W_K, W_V (μ = 0, 1, 2) on H_p; and per step t the
   forward outer events `zf μ t p` of the four matrices (μ = 3 is W_O), the score moments `sc t p q`, the W_O use
   `fo t p` on A_tp, the outputs `fm t p`, the W_O transposed use `bo t` on v_t (the output signals gy_tp =
   ℓ_p'(f_tp) v_t are all proportional to v_t, so one use per step), its outer event `za t` and the moments `dp t p q`. A slot of major m and minor x < R = S² + d + 1 has index m R + x (`idx`); a slot reads
   only indices below `base` of its major, so causality is arithmetic on majors. -/
import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.Ring

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

/-- The slots. Steps t are unbounded; the program keeps those below `K T`. -/
inductive Slot (S d : ℕ) : Type
  | emb (c : Fin d)
  | rd
  | fw (μ : Fin 3) (p : Fin S)
  | zf (μ : Fin 4) (t : ℕ) (p : Fin S)
  | sc (t : ℕ) (p q : Fin S)
  | fo (t : ℕ) (p : Fin S)
  | fm (t : ℕ) (p : Fin S)
  | bo (t : ℕ)
  | za (t : ℕ)
  | dp (t : ℕ) (p q : Fin S)

variable {S d : ℕ}

namespace Slot

/-- Step t occupies the majors 4 + 10 t, ..., 13 + 10 t in the order zf 0, zf 1, zf 2, sc, fo, zf 3, fm, bo, za, dp. -/
def major : Slot S d → ℕ
  | emb _ => 0
  | rd => 0
  | fw μ _ => 1 + μ
  | zf μ t _ => 4 + 10 * t + μ + 2 * (μ / 3)
  | sc t _ _ => 7 + 10 * t
  | fo t _ => 8 + 10 * t
  | fm t _ => 10 + 10 * t
  | bo t => 11 + 10 * t
  | za t => 12 + 10 * t
  | dp t _ _ => 13 + 10 * t

def minor : Slot S d → ℕ
  | emb c => c
  | rd => d
  | fw _ p => p
  | zf _ _ p => p
  | sc _ p q => p * S + q
  | fo _ p => p
  | fm _ p => p
  | bo _ => 0
  | za _ => 0
  | dp _ p q => p * S + q

end Slot

/-- The stride of a major. -/
def R (S d : ℕ) : ℕ := S * S + d + 1

/-- The first index of major m. -/
def base (S d m : ℕ) : ℕ := m * R S d

def idx (s : Slot S d) : ℕ := base S d s.major + s.minor

/-- The program for T steps stops before the transposed uses of step T. -/
def K (S d T : ℕ) : ℕ := base S d (11 + 10 * T)

lemma R_pos : 0 < R S d := by unfold R; omega

lemma lt_sq_of_lt {p : ℕ} (hp : p < S) : p < S * S := lt_of_lt_of_le hp (Nat.le_mul_self S)

lemma pair_lt {p q : ℕ} (hp : p < S) (hq : q < S) : p * S + q < S * S := by
  have : p * S + q < (p + 1) * S := by rw [add_mul, one_mul]; omega
  exact lt_of_lt_of_le this (Nat.mul_le_mul_right S hp)

lemma minor_lt (s : Slot S d) : s.minor < R S d := by
  unfold R
  cases s with
  | emb c => simp only [Slot.minor]; omega
  | rd => simp only [Slot.minor]; omega
  | sc t p q => have := pair_lt p.isLt q.isLt; simp only [Slot.minor]; omega
  | dp t p q => have := pair_lt p.isLt q.isLt; simp only [Slot.minor]; omega
  | bo _ | za _ => simp only [Slot.minor]; omega
  | fw _ p | zf _ _ p | fo _ p | fm _ p =>
      have := lt_sq_of_lt p.isLt; simp only [Slot.minor]; omega

lemma base_mono {m m' : ℕ} (h : m ≤ m') : base S d m ≤ base S d m' := Nat.mul_le_mul_right _ h

lemma base_le_idx (s : Slot S d) : base S d s.major ≤ idx s := Nat.le_add_right _ _

lemma idx_lt_base (s : Slot S d) : idx s < base S d (s.major + 1) := by
  unfold idx base
  rw [add_mul, one_mul]
  exact Nat.add_lt_add_left (minor_lt s) _

/-- Indices of a smaller major come first. -/
lemma idx_lt_base_of {s : Slot S d} {m : ℕ} (h : s.major < m) : idx s < base S d m :=
  lt_of_lt_of_le (idx_lt_base s) (base_mono h)

lemma idx_lt_idx {s s' : Slot S d} (h : s.major < s'.major) : idx s < idx s' :=
  lt_of_lt_of_le (idx_lt_base_of h) (base_le_idx s')

lemma pair_inj {p q p' q' : ℕ} (hq : q < S) (hq' : q' < S) (h : p * S + q = p' * S + q') : p = p' ∧ q = q' := by
  have hS : 0 < S := lt_of_le_of_lt (Nat.zero_le _) hq
  have hd : ∀ {a b : ℕ}, b < S → (a * S + b) / S = a := fun hb => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hb, zero_add]
  have hm : ∀ {a b : ℕ}, b < S → (a * S + b) % S = b := fun hb => by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]
  exact ⟨by rw [← hd (a := p) hq, h, hd hq'], by rw [← hm (a := p) hq, h, hm hq']⟩

lemma major_minor_of_idx {s s' : Slot S d} (h : idx s = idx s') : s.major = s'.major ∧ s.minor = s'.minor := by
  have hR := R_pos (S := S) (d := d)
  have hd : ∀ u : Slot S d, idx u / R S d = u.major := fun u => by
    unfold idx base
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hR, Nat.div_eq_of_lt (minor_lt u), zero_add]
  have hm : ∀ u : Slot S d, idx u % R S d = u.minor := fun u => by
    unfold idx base
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (minor_lt u)]
  exact ⟨by rw [← hd, h, hd], by rw [← hm, h, hm]⟩

lemma idx_inj : Function.Injective (idx (S := S) (d := d)) := by
  intro s s' h
  obtain ⟨hM, hm⟩ := major_minor_of_idx h
  cases s <;> cases s' <;> simp only [Slot.major, Slot.minor] at hM hm <;>
    first
    | (exfalso; omega)
    | rfl
    | (congr 1 <;> omega)
    | (obtain ⟨h1, h2⟩ := pair_inj (Fin.isLt _) (Fin.isLt _) hm
       congr 1 <;> omega)

open Classical in
/-- The slot at index k, if any. -/
def dec (k : ℕ) : Option (Slot S d) := if h : ∃ s : Slot S d, idx s = k then some h.choose else none

lemma dec_idx (s : Slot S d) : dec (idx s) = some s := by
  have h : ∃ s' : Slot S d, idx s' = idx s := ⟨s, rfl⟩
  simp only [dec, h, ↓reduceDIte, Option.some.injEq]
  exact idx_inj h.choose_spec

lemma idx_of_dec {k : ℕ} {s : Slot S d} (h : dec k = some s) : idx s = k := by
  unfold dec at h
  split_ifs at h with hk
  rw [← Option.some_inj.1 h]
  exact hk.choose_spec

variable (S d)

/-- Matrices: 0, 1, 2 = W_Q, W_K, W_V and 3 = W_O; every other slot k has its own matrix k + 4 (capped beyond
    the program), used with input 1. -/
def aMat (T k : ℕ) : Fin (K S d T + 4) :=
  match dec (S := S) (d := d) k with
  | some (.fw μ _) => ⟨μ, by omega⟩
  | some (.fo _ _) => ⟨3, by omega⟩
  | some (.bo _) => ⟨3, by omega⟩
  | _ => ⟨min (k + 4) (K S d T + 3), by omega⟩

/-- The transposed uses: W_O on the output signals. -/
def aTr (k : ℕ) : Bool :=
  match dec (S := S) (d := d) k with
  | some (.bo _) => true
  | _ => false

variable {S d}

lemma aMat_fw (T : ℕ) (μ : Fin 3) (p : Fin S) : aMat S d T (idx (Slot.fw (d := d) μ p)) = ⟨μ, by omega⟩ := by
  simp only [aMat, dec_idx]
lemma aMat_fo (T t : ℕ) (p : Fin S) : aMat S d T (idx (Slot.fo (d := d) t p)) = ⟨3, by omega⟩ := by
  simp only [aMat, dec_idx]
lemma aMat_bo (T t : ℕ) : aMat S d T (idx (Slot.bo (S := S) (d := d) t)) = ⟨3, by omega⟩ := by
  simp only [aMat, dec_idx]
lemma aTr_fw (μ : Fin 3) (p : Fin S) : aTr S d (idx (Slot.fw (d := d) μ p)) = false := by simp only [aTr, dec_idx]
lemma aTr_fo (t : ℕ) (p : Fin S) : aTr S d (idx (Slot.fo (d := d) t p)) = false := by simp only [aTr, dec_idx]
lemma aTr_bo (t : ℕ) : aTr S d (idx (Slot.bo (S := S) (d := d) t)) = true := by simp only [aTr, dec_idx]

end TensorEngine.Programs.AttentionAdam.Prog
