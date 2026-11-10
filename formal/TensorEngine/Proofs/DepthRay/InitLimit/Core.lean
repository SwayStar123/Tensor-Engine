import TensorEngine.Proofs.DepthRay.Basic
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.DepthRay.InitLimit.Row

/-! Known-coordinate sets, regularity and the resampled stream of the init-limit martingale argument. -/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)
open Programs.Stab (ms_nonneg)

section Core

variable {L n : ℕ}

local notation "ms" => Programs.Stab.ms

/-- Coordinates of the blocks < a and of the side blocks L, ..., L + b − 1. -/
def kn (L n a b : ℕ) : Set (Idx (2 * L) n) := {p | (p.1 : ℕ) < a ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) < L + b)}

lemma kn_mono {a b a' b' : ℕ} (ha : a ≤ a') (hb : b ≤ b') : kn L n a b ⊆ kn L n a' b' := fun p hp => by
  simp only [kn, Set.mem_ofPred_eq] at hp ⊢
  omega

variable {c : ℝ} {u : Fin n → ℝ} {y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ}

/-- y_k sees the blocks < k and the side blocks L, ..., L + k. -/
abbrev KReg (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ) : Prop := Reg (fun k => kn L n k (k + 1)) y

lemma bvec_det_kn (hy : KReg y) {k : ℕ} (hk : k < L) {Ws Ws' : Idx (2 * L) n → ℝ}
    (hW : ∀ p ∈ kn L n (k + 1) (k + 1), Ws p = Ws' p) (hg : gstream c u y Ws k = gstream c u y Ws' k) :
    bvec c u y Ws k = bvec c u y Ws' k :=
  hy.bvec_det (fun k => kn L n k k) (fun _ _ => kn_mono (Nat.le_succ _) le_rfl)
    (fun _ _ => kn_mono (Nat.le_succ _) (Nat.le_succ _)) (fun _ _ p hp => by
      simp only [kn, Set.mem_ofPred_eq]
      omega) hk hW hg

/-- x_k depends only on the blocks < k and the side blocks L, ..., L + k − 1. -/
lemma gs_det_kn (hy : KReg y) : ∀ k ≤ L, ∀ Ws Ws' : Idx (2 * L) n → ℝ,
    (∀ p ∈ kn L n k k, Ws p = Ws' p) → gstream c u y Ws k = gstream c u y Ws' k :=
  hy.gs_det (fun k => kn L n k k) (fun _ _ => kn_mono (Nat.le_succ _) le_rfl)
    (fun _ _ => kn_mono (Nat.le_succ _) (Nat.le_succ _)) fun _ _ p hp => by
      simp only [kn, Set.mem_ofPred_eq]
      omega

lemma setBlk_agree {Ws : Idx (2 * L) n → ℝ} {w : Fin (2 * L)} (Z : Fin n × Fin n → ℝ) {S : Set (Idx (2 * L) n)}
    (hS : ∀ p ∈ S, p.1 ≠ w) : ∀ p ∈ S, setBlk Ws w Z p = Ws p := fun p hp => setBlk_apply_of_ne Ws Z (hS p hp)

/-- The mean square ms(x_k) of the stream. -/
def Mk (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := ms (gstream c u y Ws k)

/-- The mean square ms(y_k) of the branch input. -/
def Phi (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := ms (y k Ws (gstream c u y Ws k))

/-- The mean square ms(B_k y_k/√n) of the branch. -/
def Msb (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := ms (bvec c u y Ws k)

/-- The part 2cX_k + c²(ms b_k − ms y_k) of the increment, centred given the blocks before block k. -/
def Aterm (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ :=
  2 * c * xcross c u y Ws k + c ^ 2 * (Msb c u y Ws k - Phi c u y Ws k)

/-- The part ms(y_k) − F(ms x_k) of the increment, centred given the side blocks before L + k. -/
def Bterm (F : ℝ → ℝ) (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := Phi c u y Ws k - F (Mk c u y Ws k)

/-- ms(x_{k+1}) = ms(x_k) + c² F(ms x_k) + A_k + c² B_k. -/
lemma Mk_succ (F : ℝ → ℝ) (Ws : Idx (2 * L) n → ℝ) (k : ℕ) :
    Mk c u y Ws (k + 1) = Mk c u y Ws k + c ^ 2 * F (Mk c u y Ws k)
      + (Aterm c u y Ws k + c ^ 2 * Bterm F c u y Ws k) := by
  simp only [Mk, Aterm, Bterm, Msb, Phi, ms_succ]
  ring

section Resample

variable (hy : KReg y) {k : ℕ} (hk : k < L)
include hy hk

/-- Resampling block k leaves x_k and y_k unchanged. -/
lemma gs_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    gstream c u y (setBlk Ws ⟨k, by omega⟩ Z) k = gstream c u y Ws k :=
  gs_det_kn hy k hk.le _ _ (setBlk_agree Z fun p hp => by
    simp only [kn, Set.mem_ofPred_eq] at hp
    intro h
    have : (p.1 : ℕ) = k := by rw [h]
    omega)

lemma y_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) (x : Fin n → ℝ) :
    y k (setBlk Ws ⟨k, by omega⟩ Z) x = y k Ws x :=
  hy.causal k _ _ x fun p hp => setBlk_apply_of_ne _ Z fun h => by
    simp only [kn, Set.mem_ofPred_eq] at hp
    have : (p.1 : ℕ) = k := by rw [h]
    omega

lemma bvec_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) (i : Fin n) :
    bvec c u y (setBlk Ws ⟨k, by omega⟩ Z) k i = rowg (y k Ws (gstream c u y Ws k)) Z i := by
  simp only [bvec_apply, wOf_apply hk, gs_setBlk_blk hy hk, y_setBlk_blk hy hk, rowg]
  simp [setBlk]

lemma Aterm_setBlk (hn : 0 < n) (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Aterm c u y (setBlk Ws ⟨k, by omega⟩ Z) k
      = rowA c (gstream c u y Ws k) (y k Ws (gstream c u y Ws k)) Z := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  set x := gstream c u y Ws k
  set v := y k Ws x
  have e : ∑ i, rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i) = 2 * c * ∑ i, x i * rowg v Z i
      + c ^ 2 * ∑ i, rowg v Z i ^ 2 - c ^ 2 * n * ms v := by
    simp only [rowQ, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have : ∀ i, 2 * c * x i * rowg v Z i = 2 * c * (x i * rowg v Z i) := fun i => by ring
    simp only [this]
    ring
  simp only [Aterm, xcross, Msb, Phi, rowA, Programs.Stab.ms, bvec_setBlk_blk hy hk, gs_setBlk_blk hy hk,
    y_setBlk_blk hy hk] at e ⊢
  rw [e]
  field_simp
  ring

lemma Msb_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Msb c u y (setBlk Ws ⟨k, by omega⟩ Z) k = (∑ i, rowg (y k Ws (gstream c u y Ws k)) Z i ^ 2) / n := by
  simp only [Msb, Programs.Stab.ms, bvec_setBlk_blk hy hk]

lemma xcross_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    xcross c u y (setBlk Ws ⟨k, by omega⟩ Z) k
      = (∑ i, gstream c u y Ws k i * rowg (y k Ws (gstream c u y Ws k)) Z i) / n := by
  simp only [xcross, bvec_setBlk_blk hy hk, gs_setBlk_blk hy hk]

/-- Resampling side block L + k leaves x_k unchanged. -/
lemma gs_setBlk_side (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    gstream c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k = gstream c u y Ws k :=
  gs_det_kn hy k hk.le _ _ (setBlk_agree Z fun p hp => by
    simp only [kn, Set.mem_ofPred_eq] at hp
    intro h
    have : (p.1 : ℕ) = L + k := by rw [h]
    omega)

lemma Mk_setBlk_side (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Mk c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k = Mk c u y Ws k := by
  simp only [Mk, gs_setBlk_side hy hk]

lemma Phi_setBlk_side (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Phi c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k
      = ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) := by
  simp only [Phi, gs_setBlk_side hy hk]

end Resample

end Core

end TensorEngine.DepthRay
