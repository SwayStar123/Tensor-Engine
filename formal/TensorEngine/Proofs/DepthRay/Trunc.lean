/- Truncated Gaussian blocks: block W kept where ‖W/√n‖ ≤ R, else 0 (`tblk`), the blocks in S removed (`tW R S`), and
   the block sign flips that preserve the Gaussian law (`flipBlk`). On the operator-norm event the truncated family is
   the family (`tW_empty_eq`). -/
import TensorEngine.Proofs.DepthRay.OpNorm
import TensorEngine.Proofs.DepthRay.StreamScale

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)

section Trunc

/-! ### Truncated blocks -/

variable {L n : ℕ} (R : ℝ)

/-- Block W kept where ‖W/√n‖ ≤ R, else 0. -/
def tblk (W : Fin n → Fin n → ℝ) : Fin n → Fin n → ℝ := by
  classical exact if Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R then W else fun _ _ => 0

/-- The truncated blocks of the family, those in S removed. -/
def tW (S : Finset ℕ) (Ws : Idx L n → ℝ) (k : ℕ) : Fin n → Fin n → ℝ :=
  if k ∈ S then fun _ _ => 0 else tblk R (wOf Ws k)

variable {R} {S : Finset ℕ}

variable (R) in
lemma tW_opNormLe (S : Finset ℕ) (Ws : Idx L n → ℝ) (k : ℕ) :
    Programs.Stab.OpNormLe (fun i j => tW R S Ws k i j / Real.sqrt n) R := by
  have hz : Programs.Stab.OpNormLe (fun _ _ : Fin n => (0 : ℝ) / Real.sqrt n) R := by simpa using opNormLe_zero
  unfold tW tblk
  split_ifs with h1 h2
  · exact hz
  · exact h2
  · exact hz

lemma tW_mem {k : ℕ} (h : k ∈ S) (Ws : Idx L n → ℝ) : tW R S Ws k = fun _ _ => 0 := by simp [tW, h]

lemma tW_insert_ne {k m : ℕ} (h : k ≠ m) (Ws : Idx L n → ℝ) : tW R (insert m S) Ws k = tW R S Ws k := by
  simp [tW, Finset.mem_insert, h]

/-- The truncated block is the block or 0, entrywise. -/
lemma tW_sq_le {k : ℕ} (h : k ∉ S) (Ws : Idx L n → ℝ) {v : Fin n → ℝ} (j : Fin n) :
    Ops.linearT (1 / Real.sqrt n) (tW R S Ws k) v j ^ 2 ≤ Ops.linearT (1 / Real.sqrt n) (wOf Ws k) v j ^ 2 := by
  unfold tW tblk
  split_ifs
  · simp
  · simp only [Ops.linearT_apply, mul_zero, Finset.sum_const_zero, zero_mul]
    rw [zero_pow two_ne_zero]
    positivity

open Classical in
lemma tblk_apply (W : Fin n → Fin n → ℝ) (i j : Fin n) :
    tblk R W i j = if Programs.Stab.OpNormLe (fun a b => W a b / Real.sqrt n) R then W i j else 0 := by
  unfold tblk
  split_ifs <;> rfl

lemma tW_meas (S : Finset ℕ) (k : ℕ) (i j : Fin n) : Measurable fun Ws : Idx L n → ℝ => tW R S Ws k i j := by
  unfold tW
  by_cases hk : k ∈ S
  · simp only [hk, ↓reduceIte]
    exact measurable_const
  · simp only [hk, ↓reduceIte, tblk_apply]
    have hw : Measurable fun Ws : Idx L n → ℝ => wOf Ws k :=
      measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun b => measurable_wOf k a b
    exact Measurable.ite (hw isClosed_opNormLe.measurableSet) (measurable_wOf k i j) measurable_const

/-- Blocks other than b do not see block b. -/
lemma tW_congr {Ws Ws' : Idx L n → ℝ} {b : ℕ} (h : ∀ p : Idx L n, (p.1 : ℕ) ≠ b → Ws p = Ws' p) {k : ℕ}
    (hk : k ≠ b) : tW R S Ws k = tW R S Ws' k := by
  unfold tW
  rw [wOf_congr k fun p hp => h p (by rw [hp]; exact hk)]

/-- With block b removed, nothing sees block b. -/
lemma tW_congr_mem {Ws Ws' : Idx L n → ℝ} {b : ℕ} (hb : b ∈ S) (h : ∀ p : Idx L n, (p.1 : ℕ) ≠ b → Ws p = Ws' p) :
    tW R S Ws = tW R S Ws' := funext fun k => by
  by_cases hk : k = b
  · rw [hk, tW_mem hb, tW_mem hb]
  · exact tW_congr h hk

/-! Block sign flips: σ_l negates block l, preserves the Gaussian law, negates the truncated block l and fixes every
truncated family with block l removed. -/

/-- Negate block l of the family. -/
def flipBlk (l : ℕ) (Ws : Idx L n → ℝ) : Idx L n → ℝ := fun p => if (p.1 : ℕ) = l then -Ws p else Ws p

lemma flipBlk_mp (l : ℕ) : MeasurePreserving (flipBlk (L := L) (n := n) l) (matsLaw L n) (matsLaw L n) := by
  refine measurePreserving_pi (ι := Idx L n) (f := fun (p : Idx L n) (x : ℝ) => if (p.1 : ℕ) = l then -x else x)
    (fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1) fun p => ?_
  by_cases h : (p.1 : ℕ) = l
  · simp only [h, ↓reduceIte]
    exact ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
  · simp only [h, ↓reduceIte]
    exact MeasurePreserving.id _

lemma flipBlk_off {l : ℕ} (Ws : Idx L n → ℝ) {p : Idx L n} (h : (p.1 : ℕ) ≠ l) : flipBlk l Ws p = Ws p := by
  simp [flipBlk, h]

lemma opNormLe_neg {n : ℕ} {M : Fin n → Fin n → ℝ} {C : ℝ} (h : Programs.Stab.OpNormLe M C) :
    Programs.Stab.OpNormLe (fun i j => -M i j) C := fun y => by
  simpa [neg_mul, Finset.sum_neg_distrib, neg_sq] using h y

lemma tblk_neg (W : Fin n → Fin n → ℝ) : tblk R (fun i j => -W i j) = fun i j => -tblk R W i j := by
  have h : Programs.Stab.OpNormLe (fun i j => -W i j / Real.sqrt n) R
      ↔ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) R := by
    simp_rw [neg_div]
    exact ⟨fun h => by simpa using opNormLe_neg h, opNormLe_neg⟩
  funext i j
  rw [tblk_apply, tblk_apply, h]
  split_ifs <;> simp

lemma tblk_flip_self (l : ℕ) (Ws : Idx L n → ℝ) :
    tblk R (wOf (flipBlk l Ws) l) = fun i j => -tblk R (wOf Ws l) i j := by
  have e : wOf (flipBlk l Ws) l = fun i j => -wOf Ws l i j := by
    unfold wOf
    split_ifs
    · funext i j
      simp [flipBlk, Programs.blk]
    · funext i j
      simp
  rw [e, tblk_neg]

lemma tW_flip_self {l : ℕ} (h : l ∉ S) (Ws : Idx L n → ℝ) :
    tW R S (flipBlk l Ws) l = fun i j => -tW R S Ws l i j := by
  simp only [tW, h, ↓reduceIte, tblk_flip_self]

/-- Blocks past the depth are 0. -/
lemma tW_ge {k : ℕ} (hk : L ≤ k) (Ws : Idx L n → ℝ) : tW R S Ws k = fun _ _ => 0 := by
  funext i j
  have e : wOf Ws k = fun _ _ => 0 := by simp [wOf, Nat.not_lt.2 hk]
  unfold tW
  split_ifs
  · rfl
  · rw [tblk_apply, e]
    simp

/-- On the operator-norm event the truncated family is the family. -/
lemma tW_empty_eq {Ws : Idx L n → ℝ} (h : ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R) :
    tW R ∅ Ws = wOf Ws := by
  funext k i j
  simp [tW, tblk_apply, h k]

lemma tW_flip_ne {l k : ℕ} (h : k ≠ l) (Ws : Idx L n → ℝ) : tW R S (flipBlk l Ws) k = tW R S Ws k :=
  tW_congr (fun _ hp => flipBlk_off Ws hp) h

lemma tW_flip_mem {l : ℕ} (h : l ∈ S) (Ws : Idx L n → ℝ) : tW R S (flipBlk l Ws) = tW R S Ws :=
  tW_congr_mem h fun _ hp => flipBlk_off Ws hp

end Trunc

end TensorEngine.DepthRay
