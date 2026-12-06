/- Attention at initialisation: the limit scores are 0, so the limit attention is uniform over the causal window.

   The score moment of block 0, ⟨Q_0p, K_0q⟩_n = (1/n) Σ_i g^(fq p)_i g^(fk q)_i, is ODD under W_Q ↦ −W_Q (the G-var of
   `fq p` flips sign, that of `fk q` and the token G-vars do not), and the Gaussian law of the matrices is invariant
   under that flip. A limit in probability of a sequence with a measure-preserving sign-reversing symmetry is 0. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AttentionLimit.Exec3

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

/-! ### A symmetric limit is zero -/

lemma cvp_zero_of_odd {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {c : ℝ} (hX : CvP μ X c) (R : ∀ n, Ω n ≃ᵐ Ω n)
    (hR : ∀ n, MeasurePreserving (R n) (μ n) (μ n)) (hodd : ∀ n ω, X n (R n ω) = - X n ω) : c = 0 := by
  by_contra hc
  have hc' : 0 < |c| := abs_pos.2 hc
  have h1 := hX (|c|) hc'
  have h2 : ∀ n, μ n {ω | |c| ≤ |X n ω + c|} = μ n {ω | |c| ≤ |X n ω - c|} := by
    intro n
    have : {ω | |c| ≤ |X n ω + c|} = (R n) ⁻¹' {ω | |c| ≤ |X n ω - c|} := by
      ext ω
      simp only [Set.mem_setOf_eq, Set.mem_preimage, hodd]
      rw [show -X n ω - c = -(X n ω + c) by ring, abs_neg]
    rw [this, (hR n).measure_preimage_equiv]
  have hcover : ∀ n, μ n Set.univ ≤ μ n {ω | |c| ≤ |X n ω - c|} + μ n {ω | |c| ≤ |X n ω + c|} := by
    intro n
    refine le_trans (measure_mono ?_) (measure_union_le _ _)
    intro ω _
    by_contra hω
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hω
    have h3 : |c + c| ≤ |X n ω - c| + |X n ω + c| := by
      calc |c + c| = |(X n ω + c) - (X n ω - c)| := by ring_nf
        _ ≤ |X n ω + c| + |X n ω - c| := abs_sub _ _
        _ = |X n ω - c| + |X n ω + c| := add_comm _ _
    have h4 : |c + c| = 2 * |c| := by
      rw [← two_mul, abs_mul]
      simp [Training.uniform]
    linarith [hω.1, hω.2]
  have hlim : Tendsto (fun n => μ n {ω | |c| ≤ |X n ω - c|} + μ n {ω | |c| ≤ |X n ω + c|}) atTop (𝓝 0) := by
    have := h1.add h1
    simp only [add_zero] at this
    refine this.congr fun n => ?_
    rw [h2 n]
  have hone : ∀ n, (1 : ENNReal) ≤ μ n {ω | |c| ≤ |X n ω - c|} + μ n {ω | |c| ≤ |X n ω + c|} := fun n => by
    simpa using hcover n
  have := ge_of_tendsto' hlim hone
  exact absurd this (by simp)

/-! ### The flip of matrix blocks -/

section Flip

variable {M n : ℕ} (F : Fin M → Bool)

/-- The arrays with the blocks w where F w negated. -/
def flipArr (Ws : Idx M n → ℝ) : Idx M n → ℝ := fun c => if F c.1 then -Ws c else Ws c

lemma flipArr_flipArr (Ws : Idx M n → ℝ) : flipArr F (flipArr F Ws) = Ws := by
  funext c
  unfold flipArr
  split_ifs <;> simp

lemma measurable_flipArr : Measurable (flipArr (n := n) F) := by
  refine measurable_pi_iff.2 fun c => ?_
  unfold flipArr
  split_ifs
  · exact (measurable_pi_apply c).neg
  · exact measurable_pi_apply c

/-- The flip as a measurable equivalence. -/
def flipArrE (M n : ℕ) (F : Fin M → Bool) : (Idx M n → ℝ) ≃ᵐ (Idx M n → ℝ) where
  toFun := flipArr F
  invFun := flipArr F
  left_inv := flipArr_flipArr F
  right_inv := flipArr_flipArr F
  measurable_toFun := measurable_flipArr F
  measurable_invFun := measurable_flipArr F

/-- The iid Gaussian law of the arrays is invariant under the flip. -/
lemma flipArrE_mp : MeasurePreserving (flipArrE M n F) (matsLaw M n) (matsLaw M n) := by
  have hneg : MeasurePreserving (fun x : ℝ => -x) (gaussianReal 0 1) (gaussianReal 0 1) := by
    refine ⟨measurable_neg, ?_⟩
    rw [gaussianReal_map_neg]
    simp [Training.uniform]
  exact measurePreserving_pi (fun _ : Idx M n => gaussianReal 0 1) (fun _ : Idx M n => gaussianReal 0 1)
    (f := fun c (x : ℝ) => if F c.1 then -x else x) fun c => by
      by_cases hc : F c.1
      · simpa [hc] using hneg
      · simp only [hc, Bool.false_eq_true, ite_false]
        exact MeasurePreserving.id _

end Flip

/-- The sign of matrix block w reversed. -/
abbrev flipW {M n : ℕ} (w : Fin M) : (Idx M n → ℝ) → Idx M n → ℝ := flipArr fun m => decide (m = w)

abbrev flipE (M n : ℕ) (w : Fin M) : (Idx M n → ℝ) ≃ᵐ (Idx M n → ℝ) := flipArrE M n fun m => decide (m = w)

lemma flipE_apply {M n : ℕ} (w : Fin M) (Ws : Idx M n → ℝ) : flipE M n w Ws = flipW w Ws := rfl

lemma flipE_measurePreserving (M n : ℕ) (w : Fin M) :
    MeasurePreserving (flipE M n w) (matsLaw M n) (matsLaw M n) := flipArrE_mp _

/-! ### The score moment of block 0 is odd under the flip of W_Q -/

section Odd

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}

/-- Step 0. -/
abbrev t0 (T : ℕ) : Fin (T + 1) := ⟨0, Nat.succ_pos T⟩

/-- The matrix W_Q as an index of the matrix family. -/
def wQ (S d T : ℕ) : Fin (nMat (numbering S d T) 4) := ⟨0, by unfold nMat; omega⟩

lemma flip_blk_other (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (m : Fin (nMat (numbering S d T) 4))
    (hm : m ≠ wQ S d T) : blk (flipW (wQ S d T) Ws) m = blk Ws m := by
  funext i j
  simp [blk, flipW, flipArr, hm]

lemma flip_blk_self (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (i j : Fin n) :
    blk (flipW (wQ S d T) Ws) (wQ S d T) i j = - blk Ws (wQ S d T) i j := by
  simp [blk, flipW, flipArr]

/-- The G-var of an embedding column does not use W_Q. -/
lemma g_emb (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (c : Fin d) (i : Fin n) :
    rwA x η dl Ws i ((numbering S d T).idx (Tag.emb c))
      = (∑ j, blk Ws (freshMat (numbering S d T) 4 ((numbering S d T).idx (Tag.emb c))) i j) * (1 / Real.sqrt n) := by
  have h := gvar_ph (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.emb c) rfl i
  simp only [Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have e1 : (attnSpec x η dl).cst (Tag.emb c) (mtA x η dl Ws) = 1 := by simp [attnSpec, attnSpecWith, attnCst, attnUse]
  have e2 : (attnSpec x η dl).inp (Tag.emb c) (mtA x η dl Ws) = 0 := rfl
  rw [e1, e2]
  simp [evG_zero]

lemma fresh_ne (a : Tag S d T) : freshMat (numbering S d T) 4 ((numbering S d T).idx a) ≠ wQ S d T := by
  intro h
  have := congrArg Fin.val h
  simp [freshMat, wQ] at this

lemma rw_emb_flip (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (c : Fin d) (i : Fin n) :
    rwA x η dl (flipW (wQ S d T) Ws) i ((numbering S d T).idx (Tag.emb c))
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.emb c)) := by
  rw [g_emb x η dl, g_emb x η dl, flip_blk_other _ _ (fresh_ne _)]

lemma Htok_flip (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (p : Fin S) :
    HtokWith x (Training.uniform (.sgd η)) dl (flipW (wQ S d T) Ws) p = HtokWith x (Training.uniform (.sgd η)) dl Ws p := by
  funext j
  unfold HtokWith hF
  simp only [evG_sum, evG_smul, bs, evG_single, rw_emb_flip x η dl]

lemma rw_fq_flip (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (p : Fin S) (i : Fin n) :
    rwA x η dl (flipW (wQ S d T) Ws) i ((numbering S d T).idx (Tag.fq p))
      = - rwA x η dl Ws i ((numbering S d T).idx (Tag.fq p)) := by
  unfold rwA
  rw [g_fqWith, g_fqWith, Htok_flip]
  have : ∀ j, wsMat (flipW (wQ S d T) Ws) 0 i j = - wsMat Ws 0 i j := fun j => flip_blk_self Ws i j
  simp only [this]
  rw [← neg_mul, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma rw_fk_flip (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (p : Fin S) (i : Fin n) :
    rwA x η dl (flipW (wQ S d T) Ws) i ((numbering S d T).idx (Tag.fk p))
      = rwA x η dl Ws i ((numbering S d T).idx (Tag.fk p)) := by
  unfold rwA
  rw [g_fkWith, g_fkWith, Htok_flip]
  have : wsMat (flipW (wQ S d T) Ws) 1 = wsMat Ws 1 := by
    unfold wsMat
    exact flip_blk_other Ws _ (by intro h; have := congrArg Fin.val h; simp [wQ] at this)
  rw [this]

lemma evA_Q_zero (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (t : Fin (T + 1)) (ht : t.val = 0) (p : Fin S) (i : Fin n) :
    evAWith x (Training.uniform (.sgd η)) dl Ws ((sdAWith x (Training.uniform (.sgd η)) dl Ws t).Q p) i = rwA x η dl Ws i ((numbering S d T).idx (Tag.fq p)) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [evA_Q]
  simp [Training.uniform, rwA]

lemma evA_K_zero (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (t : Fin (T + 1)) (ht : t.val = 0) (p : Fin S) (i : Fin n) :
    evAWith x (Training.uniform (.sgd η)) dl Ws ((sdAWith x (Training.uniform (.sgd η)) dl Ws t).K p) i = rwA x η dl Ws i ((numbering S d T).idx (Tag.fk p)) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [evA_K]
  simp [Training.uniform, rwA]

/-- The score moment of block 0 is odd under W_Q ↦ −W_Q. -/
lemma score_odd (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (p q : Fin S) :
    mtA x η dl (flipW (wQ S d T) Ws) (Tag.sc (t0 T) p q) = - mtA x η dl Ws (Tag.sc (t0 T) p q) := by
  unfold mtA
  rw [m_scWith, m_scWith, ← neg_div, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [evA_Q_zero x η dl _ (t0 T) rfl, evA_K_zero x η dl _ (t0 T) rfl, evA_Q_zero x η dl _ (t0 T) rfl, evA_K_zero x η dl _ (t0 T) rfl,
    rw_fq_flip, rw_fk_flip]
  ring

end Odd

end TensorEngine.Programs.AttnNet
