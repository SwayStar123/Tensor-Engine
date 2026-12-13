import TensorEngine.Proofs.RankFree.TransferDefs

open MeasureTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

lemma mode_bdd_mono {M : ℕ} (mode : Mode) {a b : ∀ n, Draw M n → ℝ}
    (h : ∀ n W, a n W ≤ b n W) (hb : mode.bdd b) : mode.bdd a := by
  cases mode with
  | fast =>
    obtain ⟨B, hB⟩ := hb
    exact ⟨B, hB.mono fun n _ => measure_mono fun W hW => lt_of_lt_of_le hW (h n W)⟩
  | probability =>
    exact Tight.mono (Eventually.of_forall h) hb

lemma Mode.bdd_const {M : ℕ} (mode : Mode) (c : ℝ) :
    mode.bdd (M := M) (fun _ _ => c) := by
  cases mode with
  | fast =>
    exact ⟨c, Rate.rateClosed_fastRate.of_eq_zero fun _ => by simp⟩
  | probability => exact tight_const c

lemma Mode.bdd_add {M : ℕ} (mode : Mode) {a b : ∀ n, Draw M n → ℝ}
    (ha : mode.bdd a) (hb : mode.bdd b) : mode.bdd (fun n W => a n W + b n W) := by
  cases mode with
  | probability => exact Tight.add ha hb
  | fast =>
    obtain ⟨A, hA⟩ := ha
    obtain ⟨B, hB⟩ := hb
    refine ⟨A+B, Rate.rateClosed_fastRate.subset (fun n W hW => ?_)
      (Rate.rateClosed_fastRate.union hA hB)⟩
    change A+B < a n W + b n W at hW
    by_contra ht
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at ht
    linarith [ht.1, ht.2]

lemma Mode.bdd_sum {M : ℕ} (mode : Mode) {ι : Type*} (t : Finset ι)
    {a : ι → ∀ n, Draw M n → ℝ} (ha : ∀ j ∈ t, mode.bdd (a j)) :
    mode.bdd (fun n W => ∑ j ∈ t, a j n W) := by
  classical
  induction t using Finset.induction_on with
  | empty => simpa using Mode.bdd_const (M := M) mode 0
  | insert j t hj ih =>
    simp only [Finset.sum_insert hj]
    exact Mode.bdd_add mode (ha j (Finset.mem_insert_self j t))
      (ih fun i hi => ha i (Finset.mem_insert_of_mem hi))

lemma Mode.bdd_mul {M : ℕ} (mode : Mode) {a b : ∀ n, Draw M n → ℝ}
    (ha : mode.bdd a) (hb : mode.bdd b) (hb0 : ∀ n W, 0 ≤ b n W) :
    mode.bdd (fun n W => a n W * b n W) := by
  cases mode with
  | probability => exact Tight.mul ha hb hb0
  | fast =>
    obtain ⟨A, hA⟩ := ha
    obtain ⟨B, hB⟩ := hb
    refine ⟨|A| * |B|, Rate.rateClosed_fastRate.subset (fun n W hW => ?_)
      (Rate.rateClosed_fastRate.union hA hB)⟩
    change |A| * |B| < a n W * b n W at hW
    by_contra ht
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at ht
    exact (not_le_of_gt hW) (mul_le_mul (ht.1.trans (le_abs_self A)) (ht.2.trans (le_abs_self B))
      (hb0 n W) (abs_nonneg A))

lemma Mode.bdd_pow {M : ℕ} (mode : Mode) {a : ∀ n, Draw M n → ℝ}
    (ha : mode.bdd a) (h0 : ∀ n W, 0 ≤ a n W) (r : ℕ) :
    mode.bdd (fun n W => a n W ^ r) := by
  induction r with
  | zero => simpa only [pow_zero] using mode.bdd_const (M := M) 1
  | succ r ih => simpa only [pow_succ] using Mode.bdd_mul mode ih ha h0

/-- Fast boundedness is preserved by domination away from a fast exceptional set. -/
lemma Mode.bdd_fast_of_le_off {M : ℕ} {a b : ∀ n, Draw M n → ℝ} {A : ∀ n, Set (Draw M n)}
    (hA : Rate.FastRate fun n => matsLaw M n (A n)) (hb : Mode.fast.bdd b)
    (hle : ∀ n W, W ∉ A n → a n W ≤ b n W) : Mode.fast.bdd a := by
  obtain ⟨B, hB⟩ := hb
  refine ⟨B, Rate.rateClosed_fastRate.subset (fun n W hW => ?_)
    (Rate.rateClosed_fastRate.union hA hB)⟩
  by_cases hw : W ∈ A n
  · exact Or.inl hw
  · exact Or.inr (hW.trans_le (hle n W hw))

lemma Mode.rateClosed (mode : Mode) : Rate.RateClosed mode.rate := by
  cases mode with
  | fast => exact Rate.rateClosed_fastRate
  | probability => exact Rate.rateClosed_probRate

lemma Mode.of_fast (mode : Mode) {a : ℕ → ℝ≥0∞} (h : Rate.FastRate a) : mode.rate a := by
  cases mode with
  | fast => exact h
  | probability => exact Rate.rateIdeal_invSqRate.null h.invSqRate

/-- A fixed boundedness cutoff and a vanishing variable control a vanishing error.
In the fast mode the cutoff is fixed across tail exponents; in probability it
may depend on the target probability. -/
lemma Mode.cv_zero_of_cutoff {M : ℕ} (mode : Mode) {X Y Z : ∀ n, Draw M n → ℝ}
    (hY : mode.bdd Y) (hZ : Conv mode.rate Z 0)
    (h : ∀ B ε : ℝ, 0 < ε → ∃ δ > 0, ∀ n W, Y n W ≤ B → |Z n W| < δ → |X n W| < ε) :
    Conv mode.rate X 0 := by
  intro ε hε
  have hsub (B δ : ℝ)
      (hc : ∀ n W, Y n W ≤ B → |Z n W| < δ → |X n W| < ε) (n : ℕ) :
      matsLaw M n {W | ε ≤ |X n W - 0|} ≤
        matsLaw M n {W | B < Y n W} + matsLaw M n {W | δ ≤ |Z n W - 0|} := by
    refine (measure_mono (t := {W | B < Y n W} ∪ {W | δ ≤ |Z n W - 0|}) ?_).trans
      (measure_union_le _ _)
    intro W hw
    by_contra hbad
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le, sub_zero] at hbad hw
    exact (not_le_of_gt (hc n W hbad.1 hbad.2)) hw
  cases mode with
  | fast =>
    obtain ⟨B, hB⟩ := hY
    obtain ⟨δ, hδ, hc⟩ := h B ε hε
    exact Rate.rateClosed_fastRate.mono (hsub B δ hc) (Rate.rateClosed_fastRate.add hB (hZ δ hδ))
  | probability =>
    change Rate.ProbRate _
    rw [Rate.ProbRate, ENNReal.tendsto_nhds_zero]
    intro η hη
    obtain ⟨B, hB⟩ := hY (η / 2) (ENNReal.half_pos hη.ne')
    obtain ⟨δ, hδ, hc⟩ := h B ε hε
    have hz : Rate.ProbRate _ := hZ δ hδ
    filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 hz (η / 2) (ENNReal.half_pos hη.ne')] with n hn hz
    exact (hsub B δ hc n).trans ((add_le_add hn hz).trans (ENNReal.add_halves η).le)

lemma bdd_of_mode_cv {M : ℕ} (mode : Mode) {X : ∀ n, Draw M n → ℝ} {c : ℝ}
    (h : Conv mode.rate X c) : mode.bdd X := by
  have hsub (n : ℕ) : matsLaw M n {W | c + 1 < X n W} ≤
      matsLaw M n {W | 1 ≤ |X n W - c|} := by
    apply measure_mono
    intro W hW
    change c+1 < X n W at hW
    exact (show 1 ≤ X n W - c by linarith).trans (le_abs_self _)
  cases mode with
  | fast => exact ⟨c+1, (h 1 zero_lt_one).mono fun n _ => hsub n⟩
  | probability =>
    intro δ hδ
    refine ⟨c+1, ?_⟩
    have ht : Rate.ProbRate (fun n => matsLaw M n {W | 1 ≤ |X n W - c|}) := h 1 zero_lt_one
    filter_upwards [ht.eventually (gt_mem_nhds hδ)] with n hn
    exact (hsub n).trans hn.le

end TensorEngine.Programs.RankFree
