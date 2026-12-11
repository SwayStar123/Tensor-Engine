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
    exact ⟨c, Rate.FastRate.mono (fun n _ => by simp) Rate.FastRate.zero⟩
  | probability => exact tight_const c

lemma Mode.bdd_add {M : ℕ} (mode : Mode) {a b : ∀ n, Draw M n → ℝ}
    (ha : mode.bdd a) (hb : mode.bdd b) : mode.bdd (fun n W => a n W + b n W) := by
  cases mode with
  | probability => exact Tight.add ha hb
  | fast =>
    obtain ⟨A, hA⟩ := ha
    obtain ⟨B, hB⟩ := hb
    refine ⟨A+B, (hA.add hB).mono (fun n _ => ?_)⟩
    refine (measure_mono (t := {W | A < a n W} ∪ {W | B < b n W}) ?_).trans (measure_union_le _ _)
    intro W hW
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
    refine ⟨|A| * |B|, (hA.add hB).mono (fun n _ => ?_)⟩
    refine (measure_mono (t := {W | A < a n W} ∪ {W | B < b n W}) ?_).trans (measure_union_le _ _)
    intro W hW
    change |A| * |B| < a n W * b n W at hW
    by_contra ht
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at ht
    exact (not_le_of_gt hW) (mul_le_mul (ht.1.trans (le_abs_self A)) (ht.2.trans (le_abs_self B))
      (hb0 n W) (abs_nonneg A))

lemma Mode.bdd_pow {M : ℕ} (mode : Mode) {a : ∀ n, Draw M n → ℝ}
    (ha : mode.bdd a) (h0 : ∀ n W, 0 ≤ a n W) (r : ℕ) :
    mode.bdd (fun n W => a n W ^ r) := by
  induction r with
  | zero => simp only [pow_zero]; exact Mode.bdd_const mode 1
  | succ r ih => simpa only [pow_succ] using Mode.bdd_mul mode ih ha h0

lemma Mode.rate_mono (mode : Mode) {a b : ℕ → ℝ≥0∞} (hle : ∀ n, a n ≤ b n)
    (hb : mode.rate b) : mode.rate a := by
  cases mode with
  | fast => exact Rate.FastRate.mono (fun n _ => hle n) hb
  | probability => exact Rate.rateIdeal_probRate.mono hle hb

lemma Mode.rate_add (mode : Mode) {a b : ℕ → ℝ≥0∞} (ha : mode.rate a) (hb : mode.rate b) :
    mode.rate (fun n => a n + b n) := by
  cases mode with
  | fast => exact Rate.FastRate.add ha hb
  | probability => exact Rate.rateIdeal_probRate.add ha hb

lemma Mode.rate_finset_sum (mode : Mode) {ι : Type*} (t : Finset ι) {a : ι → ℕ → ℝ≥0∞}
    (ha : ∀ i ∈ t, mode.rate (a i)) : mode.rate (fun n => ∑ i ∈ t, a i n) := by
  cases mode with
  | fast => exact Rate.FastRate.finset_sum t ha
  | probability => exact Rate.rateIdeal_probRate.finset_sum t ha

lemma Mode.rate_zero (mode : Mode) : mode.rate (fun _ => 0) := by
  cases mode with
  | fast => exact Rate.FastRate.zero
  | probability => exact Rate.rateIdeal_probRate.zero

/-- Finite-dimensional continuous mapping needs only the finite-union rate calculus. -/
lemma Mode.cv_map_tuple {M d : ℕ} (mode : Mode)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Row d → ℝ) (hf : ContinuousAt f θ₀) :
    Conv mode.rate (fun n W => f (θ n W)) (f θ₀) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp hf ε hε
  let A (n : ℕ) (j : Fin d) := {W : Draw M n | δ / 2 ≤ |θ n W j - θ₀ j|}
  have hrate : mode.rate fun n => ∑ j : Fin d, matsLaw M n (A n j) :=
    mode.rate_finset_sum Finset.univ (fun j _ => hθ j (δ / 2) (by positivity))
  refine mode.rate_mono (fun n => ?_) hrate
  refine (measure_mono (t := ⋃ j ∈ (Finset.univ : Finset (Fin d)), A n j) ?_).trans
    (measure_biUnion_finset_le _ _)
  intro W hW
  by_contra hnone
  have hcoord (j : Fin d) : |θ n W j - θ₀ j| < δ / 2 := by
    by_contra! h
    exact hnone (Set.mem_iUnion.2 ⟨j, Set.mem_iUnion.2 ⟨Finset.mem_univ j, h⟩⟩)
  have hb : dist (θ n W) θ₀ < δ := by
    rw [dist_eq_norm]
    have hh : ‖θ n W - θ₀‖ ≤ δ / 2 :=
      (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => by
        simpa only [Pi.sub_apply, Real.norm_eq_abs] using (hcoord j).le
    linarith
  have hsmall := hball hb
  rw [Real.dist_eq] at hsmall
  exact (not_le_of_gt hsmall) hW

/-- Addition of limits in either mode. -/
lemma Mode.cv_add {M : ℕ} (mode : Mode) {X Y : ∀ n, Draw M n → ℝ} {x y : ℝ}
    (hX : Conv mode.rate X x) (hY : Conv mode.rate Y y) :
    Conv mode.rate (fun n W => X n W + Y n W) (x + y) := by
  intro ε hε
  refine mode.rate_mono (fun n => ?_) (mode.rate_add (hX (ε / 2) (by positivity)) (hY (ε / 2) (by positivity)))
  refine (measure_mono (t := {W | ε / 2 ≤ |X n W - x|} ∪ {W | ε / 2 ≤ |Y n W - y|}) ?_).trans
    (measure_union_le _ _)
  intro W hW
  by_contra hbad
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hbad
  have heq : X n W + Y n W - (x + y) = (X n W - x) + (Y n W - y) := by ring
  change ε ≤ |X n W + Y n W - (x + y)| at hW
  rw [heq] at hW
  linarith [abs_add_le (X n W - x) (Y n W - y), hbad.1, hbad.2]

end TensorEngine.Programs.RankFree
