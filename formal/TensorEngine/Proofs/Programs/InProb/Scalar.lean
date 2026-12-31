/- Random scalars of a width-indexed program that are close in probability (`SCl α α'`: α − α' → 0 and |α'| bounded
   in probability), their calculus (sums, products, Lipschitz maps), and averages of products of two close vectors
   with mean-square bounded second versions (`avg_mul_close`). The attention moments (scores, outputs, ⟨gA, V⟩_n)
   and their softmax / softmax-backward / loss-derivative images are such scalars. -/
import TensorEngine.Proofs.Programs.InProb.Vec

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab
open Limits (PseudoLipschitz)

variable {M : ℕ}

lemma bdd_of_toZero {X : RV M} (h : CvP (matsLaw _) X 0) : BddInProb fun n Ws => |X n Ws| :=
  (h.comp _ continuous_abs.continuousAt).bdd

/-- Two random scalars are close: α − α' → 0 in probability, |α'| bounded in probability. -/
def SCl (α α' : RV M) : Prop :=
  CvP (matsLaw _) (fun n Ws => α n Ws - α' n Ws) 0 ∧ BddInProb fun n Ws => |α' n Ws|

namespace SCl

lemma const (a : ℝ) : SCl (M := M) (fun _ _ => a) (fun _ _ => a) :=
  ⟨(CvP.const 0).congr fun _ _ => (sub_self a).symm, tight_const _⟩

lemma of_toConst {α α' : RV M} {a : ℝ} (hd : CvP (matsLaw _) (fun n Ws => α n Ws - α' n Ws) 0)
    (h : CvP (matsLaw _) α' a) : SCl α α' :=
  ⟨hd, (h.comp _ continuous_abs.continuousAt).bdd⟩

variable {α α' β β' : RV M}

lemma bdd (h : SCl α α') : BddInProb fun n Ws => |α n Ws| :=
  Tight.mono (.of_forall fun n Ws => by
    have := abs_add_le (α' n Ws) (α n Ws - α' n Ws)
    simp only [add_sub_cancel] at this
    exact this) (Tight.add h.2 (bdd_of_toZero h.1))

lemma add (hα : SCl α α') (hβ : SCl β β') : SCl (fun n Ws => α n Ws + β n Ws) (fun n Ws => α' n Ws + β' n Ws) :=
  ⟨((hα.1.add hβ.1).congr fun n Ws => by ring).congr_lim (add_zero 0),
    Tight.mono (.of_forall fun n Ws => abs_add_le _ _) (Tight.add hα.2 hβ.2)⟩

lemma neg (hα : SCl α α') : SCl (fun n Ws => -α n Ws) (fun n Ws => -α' n Ws) :=
  ⟨(((CvP.const (-1)).mul hα.1).congr fun n Ws => by ring).congr_lim (mul_zero _),
    Tight.mono (.of_forall fun n Ws => le_of_eq (abs_neg _)) hα.2⟩

lemma sub (hα : SCl α α') (hβ : SCl β β') : SCl (fun n Ws => α n Ws - β n Ws) (fun n Ws => α' n Ws - β' n Ws) := by
  simpa only [sub_eq_add_neg] using hα.add hβ.neg

lemma mul (hα : SCl α α') (hβ : SCl β β') : SCl (fun n Ws => α n Ws * β n Ws) (fun n Ws => α' n Ws * β' n Ws) := by
  refine ⟨?_, Tight.mono (.of_forall fun n Ws => le_of_eq (abs_mul _ _))
    (Tight.mul hα.2 hβ.2 (fun _ _ => abs_nonneg _))⟩
  have h1 : CvP (matsLaw M) (fun n Ws => (α n Ws - α' n Ws) * β n Ws) 0 :=
    CvP.zero_of_le_mul hα.1 hβ.bdd fun n Ws => le_of_eq (abs_mul _ _)
  have h2 : CvP (matsLaw M) (fun n Ws => (β n Ws - β' n Ws) * α' n Ws) 0 :=
    CvP.zero_of_le_mul hβ.1 hα.2 fun n Ws => le_of_eq (abs_mul _ _)
  exact ((h1.add h2).congr fun n Ws => by ring).congr_lim (add_zero 0)

lemma sum {ι : Type*} (S : Finset ι) {α α' : ι → RV M} (h : ∀ i ∈ S, SCl (α i) (α' i)) :
    SCl (fun n Ws => ∑ i ∈ S, α i n Ws) (fun n Ws => ∑ i ∈ S, α' i n Ws) := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using const (M := M) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (h j (mem_insert_self j S)).add (ih fun i hi => h i (mem_insert_of_mem hi))

/-- A pseudo-Lipschitz map of a vector of close scalars. -/
lemma vec_pl {k : ℕ} {α α' : Fin k → RV M} (h : ∀ r, SCl (α r) (α' r)) {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : PseudoLipschitz g L p) :
    SCl (fun n Ws => g fun r => α r n Ws) (fun n Ws => g fun r => α' r n Ws) := by
  have hnorm : ∀ x : Fin k → ℝ, ‖x‖ ≤ ∑ r, |x r| := fun x =>
    (pi_norm_le_iff_of_nonneg (sum_nonneg fun r _ => abs_nonneg _)).2 fun r => by
      rw [Real.norm_eq_abs]
      exact single_le_sum (f := fun r => |x r|) (fun _ _ => abs_nonneg _) (mem_univ r)
  have hs : BddInProb (M := M) fun n Ws => ∑ r, |α r n Ws| := Tight.sum univ fun r _ => (h r).bdd
  have hs' : BddInProb (M := M) fun n Ws => ∑ r, |α' r n Ws| := Tight.sum univ fun r _ => (h r).2
  have hd : CvP (matsLaw M) (fun n Ws => ∑ r, |α r n Ws - α' r n Ws|) 0 :=
    (CvP.finset_sum _ fun r _ => (h r).1.comp _ continuous_abs.continuousAt).congr_lim (by simp)
  have hpow : ∀ s : RV M, BddInProb s → (∀ n Ws, 0 ≤ s n Ws) → BddInProb fun n Ws => (1 + s n Ws) ^ p :=
    fun s hs hs0 => Tight.pow (Tight.add (tight_const 1) hs) (fun n Ws => by linarith [hs0 n Ws]) p
  refine ⟨?_, ?_⟩
  · refine CvP.zero_of_le_mul (X := fun n Ws => ∑ r, |α r n Ws - α' r n Ws|)
      (Z := fun n Ws => |L| * (1 + (∑ r, |α r n Ws| + ∑ r, |α' r n Ws|)) ^ p) hd
      (Tight.const_mul (hpow _ (Tight.add hs hs') fun n Ws => add_nonneg (sum_nonneg fun r _ => abs_nonneg _)
        (sum_nonneg fun r _ => abs_nonneg _)) (abs_nonneg L)) fun n Ws => ?_
    have h0 : 0 ≤ ∑ r, |α r n Ws - α' r n Ws| := sum_nonneg fun r _ => abs_nonneg _
    have hA := hnorm fun r => α r n Ws
    have hA' := hnorm fun r => α' r n Ws
    have hD : ‖(fun r => α r n Ws) - fun r => α' r n Ws‖ ≤ ∑ r, |α r n Ws - α' r n Ws| := hnorm _
    have h1 := hg (fun r => α r n Ws) fun r => α' r n Ws
    have h2 : (1 + ‖fun r => α r n Ws‖ + ‖fun r => α' r n Ws‖) ^ p ≤
        (1 + (∑ r, |α r n Ws| + ∑ r, |α' r n Ws|)) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith) p
    rw [abs_of_nonneg h0]
    refine h1.trans ?_
    calc L * (1 + ‖fun r => α r n Ws‖ + ‖fun r => α' r n Ws‖) ^ p * ‖(fun r => α r n Ws) - fun r => α' r n Ws‖
        ≤ |L| * (1 + (∑ r, |α r n Ws| + ∑ r, |α' r n Ws|)) ^ p * ∑ r, |α r n Ws - α' r n Ws| :=
          mul_le_mul (mul_le_mul (le_abs_self L) h2 (by positivity) (abs_nonneg L)) hD (norm_nonneg _)
            (by positivity)
      _ = _ := by ring
  · refine Tight.mono (.of_forall fun n Ws => ?_) (Tight.add (tight_const |g 0|)
      (Tight.const_mul (Tight.mul (hpow _ hs' fun n Ws => sum_nonneg fun r _ => abs_nonneg _) hs'
        fun n Ws => sum_nonneg fun r _ => abs_nonneg _) (abs_nonneg L)))
    have hA' := hnorm fun r => α' r n Ws
    have h1 := hg (fun r => α' r n Ws) 0
    have h2 : (1 + ‖fun r => α' r n Ws‖ + ‖(0 : Fin k → ℝ)‖) ^ p ≤ (1 + ∑ r, |α' r n Ws|) ^ p :=
      pow_le_pow_left₀ (by positivity) (by
        rw [norm_zero]
        linarith) p
    have h3 := abs_sub_abs_le_abs_sub (g fun r => α' r n Ws) (g 0)
    have h4 : |L| * (1 + ∑ r, |α' r n Ws|) ^ p * ∑ r, |α' r n Ws| ≥
        L * (1 + ‖fun r => α' r n Ws‖ + ‖(0 : Fin k → ℝ)‖) ^ p * ‖(fun r => α' r n Ws) - 0‖ :=
      mul_le_mul (mul_le_mul (le_abs_self L) h2 (by positivity) (abs_nonneg L)) (by simpa using hA')
        (norm_nonneg _) (by positivity)
    show |g fun r => α' r n Ws| ≤ |g 0| + |L| * ((1 + ∑ r, |α' r n Ws|) ^ p * ∑ r, |α' r n Ws|)
    rw [← mul_assoc]
    linarith

/-- A Lipschitz map of a close scalar. -/
lemma lip (hα : SCl α α') {g : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L) (hg : ∀ x y, |g x - g y| ≤ L * |x - y|) :
    SCl (fun n Ws => g (α n Ws)) (fun n Ws => g (α' n Ws)) :=
  vec_pl (k := 1) (fun _ => hα) (g := fun x => g (x 0)) (L := L) (p := 0) fun u u' => by
    have h : |u 0 - u' 0| ≤ ‖u - u'‖ := by
      rw [← Real.norm_eq_abs, ← Pi.sub_apply]
      exact norm_le_pi_norm (u - u') 0
    simpa using (hg (u 0) (u' 0)).trans (mul_le_mul_of_nonneg_left h hL)

end SCl

/-- A close scalar times a close vector. -/
lemma close_scl {α α' : RV M} (hα : SCl α α') {X X' : RVec M} (hX : Close X X') (hX' : MsBdd X') :
    Close (fun n Ws i => α n Ws * X n Ws i) (fun n Ws i => α' n Ws * X' n Ws i) :=
  close_smul hα.1 hα.2 hX hX'

/-- Averages of products of close pairs whose second versions are mean-square bounded are close. -/
lemma avg_mul_close {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') (hX' : MsBdd X') (hY' : MsBdd Y') :
    CvP (matsLaw _) (fun n Ws => (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n) 0 := by
  have hdX := msToZero_iff.1 hX
  have hdY := msToZero_iff.1 hY
  have hbY := MsBdd.of_close hY hY'
  have hT : CvP (matsLaw M) (fun n Ws => 2 * (ms (fun i => X n Ws i - X' n Ws i) * ms (Y n Ws))
      + 2 * (ms (fun i => Y n Ws i - Y' n Ws i) * ms (X' n Ws))) 0 := by
    refine ((((CvP.const 2).mul (CvP.zero_of_le_mul hdX hbY fun n Ws => ?_)).add
      ((CvP.const 2).mul (CvP.zero_of_le_mul hdY hX' fun n Ws => ?_))).congr_lim (by simp))
    · rw [abs_mul, abs_of_nonneg (ms_nonneg (Y n Ws))]
    · rw [abs_mul, abs_of_nonneg (ms_nonneg (X' n Ws))]
  refine Rate.CvI.zero_of_sq_le Rate.rateClosed_probRate hT fun n Ws => ?_
  have he : (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n
      = (∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n + (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n := by
    rw [← sub_div, ← add_div, ← sum_sub_distrib, ← sum_add_distrib]
    congr 1
    exact sum_congr rfl fun i _ => by ring
  rw [he]
  have h1 := avg_mul_sq_le (fun i => X n Ws i - X' n Ws i) (Y n Ws)
  have h2 := avg_mul_sq_le (X' n Ws) (fun i => Y n Ws i - Y' n Ws i)
  nlinarith [sq_nonneg ((∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n
    - (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n)]

/-- A deterministic sequence tending to 0 tends to 0 in probability. -/
lemma toZero_det {x : ℕ → ℝ} (hx : Tendsto x atTop (𝓝 0)) : CvP (matsLaw M) (fun n _ => x n) 0 := by
  intro ε hε
  have h : ∀ᶠ n in atTop, |x n| < ε := by
    have := (tendsto_order.1 hx.abs).2 ε (by simpa using hε)
    simpa using this
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [h] with n hn
  simp [not_le.2 hn]

end TensorEngine.Programs.InProb
