/- Random scalars of a width-indexed program that are close in probability (`SCl α α'`: α − α' → 0 and |α'| bounded
   in probability), their calculus (sums, products, Lipschitz maps), and averages of products of two close vectors
   with mean-square bounded second versions (`avg_mul_close`). The attention moments (scores, outputs, ⟨gA, V⟩_n)
   and their softmax / softmax-backward / loss-derivative images are such scalars. -/
import TensorEngine.Proofs.Programs.InProb.Vec

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab

variable {M : ℕ}

lemma bdd_of_toZero {X : RV M} (h : ToZero X) : BddInProb fun n Ws => |X n Ws| :=
  bddInProb_of_tendsto 0 fun ε hε => toZero_of_le (fun n Ws => by rw [sub_zero, abs_abs]) h ε hε

/-- Two random scalars are close: α − α' → 0 in probability, |α'| bounded in probability. -/
def SCl (α α' : RV M) : Prop := ToZero (fun n Ws => α n Ws - α' n Ws) ∧ BddInProb fun n Ws => |α' n Ws|

namespace SCl

lemma const (a : ℝ) : SCl (M := M) (fun _ _ => a) (fun _ _ => a) :=
  ⟨toZero_of_le (fun _ _ => by simp) toZero_zero, bddInProb_const _⟩

lemma of_toConst {α α' : RV M} {a : ℝ} (hd : ToZero fun n Ws => α n Ws - α' n Ws) (h : ToConst α' a) : SCl α α' :=
  ⟨hd, h.abs_bdd⟩

variable {α α' β β' : RV M}

lemma bdd (h : SCl α α') : BddInProb fun n Ws => |α n Ws| :=
  bddInProb_of_le (fun n Ws => by
    have := abs_add_le (α' n Ws) (α n Ws - α' n Ws)
    simp only [add_sub_cancel] at this
    exact this) (bddInProb_add h.2 (bdd_of_toZero h.1))

lemma add (hα : SCl α α') (hβ : SCl β β') : SCl (fun n Ws => α n Ws + β n Ws) (fun n Ws => α' n Ws + β' n Ws) :=
  ⟨toZero_of_le (fun n Ws => le_of_eq (by ring_nf)) (toZero_add hα.1 hβ.1),
    bddInProb_of_le (fun n Ws => abs_add_le _ _) (bddInProb_add hα.2 hβ.2)⟩

lemma neg (hα : SCl α α') : SCl (fun n Ws => -α n Ws) (fun n Ws => -α' n Ws) :=
  ⟨toZero_of_le (fun n Ws => le_of_eq (by rw [← abs_neg]; ring_nf)) hα.1,
    bddInProb_of_le (fun n Ws => le_of_eq (abs_neg _)) hα.2⟩

lemma sub (hα : SCl α α') (hβ : SCl β β') : SCl (fun n Ws => α n Ws - β n Ws) (fun n Ws => α' n Ws - β' n Ws) := by
  simpa only [sub_eq_add_neg] using hα.add hβ.neg

lemma mul (hα : SCl α α') (hβ : SCl β β') : SCl (fun n Ws => α n Ws * β n Ws) (fun n Ws => α' n Ws * β' n Ws) := by
  refine ⟨?_, bddInProb_of_le (fun n Ws => le_of_eq (abs_mul _ _))
    (bddInProb_mul hα.2 hβ.2 (fun _ _ => abs_nonneg _) (fun _ _ => abs_nonneg _))⟩
  have h1 : ToZero (M := M) fun n Ws => (α n Ws - α' n Ws) * β n Ws :=
    toZero_of_le_mul hα.1 hβ.bdd fun n Ws => le_of_eq (abs_mul _ _)
  have h2 : ToZero (M := M) fun n Ws => (β n Ws - β' n Ws) * α' n Ws :=
    toZero_of_le_mul hβ.1 hα.2 fun n Ws => le_of_eq (abs_mul _ _)
  exact toZero_of_le (fun n Ws => le_of_eq (by ring_nf)) (toZero_add h1 h2)

lemma sum {ι : Type*} (S : Finset ι) {α α' : ι → RV M} (h : ∀ i ∈ S, SCl (α i) (α' i)) :
    SCl (fun n Ws => ∑ i ∈ S, α i n Ws) (fun n Ws => ∑ i ∈ S, α' i n Ws) := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using const (M := M) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (h j (mem_insert_self j S)).add (ih fun i hi => h i (mem_insert_of_mem hi))

/-- A Lipschitz map of a vector of close scalars, bounded on the second version's values. -/
lemma vec_lip {k : ℕ} {α α' : Fin k → RV M} (h : ∀ r, SCl (α r) (α' r)) {g : (Fin k → ℝ) → ℝ} {L B : ℝ}
    (hg : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) (hB : ∀ x, |g x| ≤ B) :
    SCl (fun n Ws => g fun r => α r n Ws) (fun n Ws => g fun r => α' r n Ws) := by
  refine ⟨?_, bddInProb_of_le (fun n Ws => hB _) (bddInProb_const B)⟩
  have hs : ToZero (M := M) fun n Ws => ∑ r, |α r n Ws - α' r n Ws| :=
    toZero_sum _ fun r _ => toZero_of_le (fun n Ws => le_of_eq (abs_abs _)) (h r).1
  refine toZero_of_le (fun n Ws => (hg _ _).trans ?_) (toZero_const_mul hs |L|)
  rw [abs_of_nonneg (mul_nonneg (abs_nonneg L) (sum_nonneg fun r _ => abs_nonneg _))]
  refine mul_le_mul (le_abs_self L) ((pi_norm_le_iff_of_nonneg (sum_nonneg fun r _ => abs_nonneg _)).2 fun r => ?_)
    (norm_nonneg _) (abs_nonneg _)
  rw [Pi.sub_apply, Real.norm_eq_abs]
  exact single_le_sum (f := fun r => |α r n Ws - α' r n Ws|) (fun _ _ => abs_nonneg _) (mem_univ r)

/-- A Lipschitz map of a close scalar. -/
lemma lip (hα : SCl α α') {g : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L) (hg : ∀ x y, |g x - g y| ≤ L * |x - y|) :
    SCl (fun n Ws => g (α n Ws)) (fun n Ws => g (α' n Ws)) := by
  refine ⟨toZero_of_le (fun n Ws => (hg _ _).trans (le_of_eq ?_)) (toZero_const_mul hα.1 L), ?_⟩
  · rw [abs_mul, abs_of_nonneg hL]
  · refine bddInProb_of_le (fun n Ws => ?_) (bddInProb_add (bddInProb_const |g 0|)
      (bddInProb_const_mul hα.2 hL))
    have := hg (α' n Ws) 0
    rw [sub_zero] at this
    have := abs_sub_abs_le_abs_sub (g (α' n Ws)) (g 0)
    linarith

end SCl

/-- A close scalar times a close vector. -/
lemma close_scl {α α' : RV M} (hα : SCl α α') {X X' : RVec M} (hX : Close X X') (hX' : MsBdd X') :
    Close (fun n Ws i => α n Ws * X n Ws i) (fun n Ws i => α' n Ws * X' n Ws i) :=
  close_smul hα.1 hα.2 hX hX'

/-- Averages of products of close pairs whose second versions are mean-square bounded are close. -/
lemma avg_mul_close {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') (hX' : MsBdd X') (hY' : MsBdd Y') :
    ToZero fun n Ws => (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n := by
  have hdX := msToZero_iff.1 hX
  have hdY := msToZero_iff.1 hY
  have hbY : BddInProb (M := M) fun n Ws => 2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws) :=
    bddInProb_add (bddInProb_const_mul (bddInProb_of_tendsto 0 fun ε hε =>
      toZero_of_le (fun n Ws => by rw [sub_zero]) hdY ε hε) (by norm_num)) (bddInProb_const_mul hY' (by norm_num))
  have hT : ToZero (M := M) fun n Ws => 2 * (ms (fun i => X n Ws i - X' n Ws i)
      * (2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws)))
      + 2 * (ms (fun i => Y n Ws i - Y' n Ws i) * ms (X' n Ws)) := by
    refine toZero_add (toZero_const_mul (toZero_of_le_mul hdX hbY fun n Ws => ?_) 2)
      (toZero_const_mul (toZero_of_le_mul hdY hX' fun n Ws => ?_) 2)
    · rw [abs_mul, abs_of_nonneg (add_nonneg (mul_nonneg zero_le_two (ms_nonneg _))
        (mul_nonneg zero_le_two (ms_nonneg _)))]
    · rw [abs_mul, abs_of_nonneg (ms_nonneg (X' n Ws))]
  refine toZero_of_sq_le hT fun n Ws => ?_
  have he : (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n
      = (∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n + (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n := by
    rw [← sub_div, ← add_div, ← sum_sub_distrib, ← sum_add_distrib]
    congr 1
    exact sum_congr rfl fun i _ => by ring
  rw [he]
  have h1 := avg_mul_sq_le (fun i => X n Ws i - X' n Ws i) (Y n Ws)
  have h2 := avg_mul_sq_le (X' n Ws) (fun i => Y n Ws i - Y' n Ws i)
  have h3 : ms (Y n Ws) ≤ 2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws) := by
    have := ms_add_le' (fun i => Y n Ws i - Y' n Ws i) (Y' n Ws)
    simpa only [sub_add_cancel] using this
  have h0 := ms_nonneg (fun i => X n Ws i - X' n Ws i)
  have h0' := ms_nonneg (fun i => Y n Ws i - Y' n Ws i)
  have h0'' := ms_nonneg (X' n Ws)
  nlinarith [sq_nonneg ((∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n
    - (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n), mul_le_mul_of_nonneg_left h3 h0]

end TensorEngine.Programs.InProb
