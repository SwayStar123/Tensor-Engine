/- Convergence in probability toolbox for width-indexed random reals under `matsLaw M n` (bad sets measured by the
   outer measure, as in the master theorems): `ToZero` (→ 0 in probability), its algebra with `Stab.BddInProb`
   (bounded in probability), and the link with `Stab.MsToZero`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.Transfer

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab

variable {M : ℕ}

/-- A width-indexed random real. -/
abbrev RV (M : ℕ) : Type := (n : ℕ) → (Idx M n → ℝ) → ℝ

/-- Convergence to 0 in probability. -/
def ToZero (Y : RV M) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |Y n Ws|}) atTop (𝓝 0)

lemma toZero_of_le {Y Y' : RV M} (h : ∀ n Ws, |Y n Ws| ≤ |Y' n Ws|) (hY' : ToZero Y') : ToZero Y :=
  fun ε hε => tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |Y n Ws|) => hw.trans (h n Ws)) (hY' ε hε)

lemma toZero_zero : ToZero (M := M) fun _ _ => 0 := fun ε hε => by
  refine tendsto_measure_zero_of_subset' (A := fun _ => ∅) (fun n Ws (hw : ε ≤ |(0 : ℝ)|) => ?_) (by simp)
  simp at hw; linarith

lemma toZero_add {X Y : RV M} (hX : ToZero X) (hY : ToZero Y) : ToZero fun n Ws => X n Ws + Y n Ws := by
  intro ε hε
  refine tendsto_measure_zero_of_subset (fun n Ws hw => ?_) (hX (ε / 2) (by linarith)) (hY (ε / 2) (by linarith))
  have hw' : ε ≤ |X n Ws + Y n Ws| := hw
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
  linarith [abs_add_le (X n Ws) (Y n Ws)]

lemma toZero_neg {X : RV M} (hX : ToZero X) : ToZero fun n Ws => -X n Ws :=
  toZero_of_le (fun n Ws => by rw [abs_neg]) hX

lemma toZero_const_mul {X : RV M} (hX : ToZero X) (a : ℝ) : ToZero fun n Ws => a * X n Ws := by
  intro ε hε
  have ha : 0 < |a| + 1 := by positivity
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |a * X n Ws|) => ?_) (hX (ε / (|a| + 1)) (by positivity))
  show ε / (|a| + 1) ≤ |X n Ws|
  rw [div_le_iff₀ ha]
  rw [abs_mul] at hw
  nlinarith [abs_nonneg a, abs_nonneg (X n Ws)]

/-- |Y| ≤ |X| Z with X → 0 and Z bounded in probability: Y → 0. -/
lemma toZero_of_le_mul {X Y Z : RV M} (hX : ToZero X) (hZ : BddInProb Z)
    (h : ∀ n Ws, |Y n Ws| ≤ |X n Ws| * Z n Ws) : ToZero Y := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  have hB1 : 0 < |B| + 1 := by positivity
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 (hX (ε / (|B| + 1)) (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')] with n h1 h2
  refine (measure_mono (t := {Ws | B < Z n Ws} ∪ {Ws | ε / (|B| + 1) ≤ |X n Ws|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro Ws hw
  have hw' : ε ≤ |Y n Ws| := hw
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le] at hc
  obtain ⟨hZB, hXs⟩ := hc
  have hX0 := abs_nonneg (X n Ws)
  have h3 : |X n Ws| * Z n Ws ≤ |X n Ws| * |B| := mul_le_mul_of_nonneg_left (hZB.trans (le_abs_self B)) hX0
  have h4 : |X n Ws| * (|B| + 1) < ε := by rwa [lt_div_iff₀ hB1] at hXs
  have h5 : |X n Ws| * |B| ≤ |X n Ws| * (|B| + 1) := by nlinarith
  linarith [h n Ws]

/-- Y² ≤ W with W → 0: Y → 0. -/
lemma toZero_of_sq_le {Y W : RV M} (hW : ToZero W) (h : ∀ n Ws, Y n Ws ^ 2 ≤ W n Ws) : ToZero Y := by
  intro ε hε
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |Y n Ws|) => ?_) (hW (ε ^ 2) (by positivity))
  show ε ^ 2 ≤ |W n Ws|
  have := pow_le_pow_left₀ hε.le hw 2
  rw [sq_abs] at this
  exact this.trans ((h n Ws).trans (le_abs_self _))

lemma msToZero_iff {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} :
    MsToZero V ↔ ToZero fun n Ws => ms (V n Ws) := by
  constructor
  · intro h ε hε
    refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |ms (V n Ws)|) => ?_) (h ε hε)
    show ε ≤ ms (V n Ws)
    rwa [abs_of_nonneg (ms_nonneg _)] at hw
  · intro h ε hε
    refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ ms (V n Ws)) => ?_) (h ε hε)
    show ε ≤ |ms (V n Ws)|
    rwa [abs_of_nonneg (ms_nonneg _)]

/-! ### Bounded in probability -/

lemma bddInProb_of_le {Z Z' : RV M} (h : ∀ n Ws, Z n Ws ≤ Z' n Ws) (hZ' : BddInProb Z') : BddInProb Z := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ' δ hδ
  exact ⟨B, hB.mono fun n hn => (measure_mono fun Ws (hw : B < Z n Ws) => hw.trans_le (h n Ws)).trans hn⟩

lemma bddInProb_const (a : ℝ) : BddInProb (M := M) fun _ _ => a := by
  intro δ hδ
  exact ⟨a, Eventually.of_forall fun n => by simp⟩

lemma bddInProb_add {Z Z' : RV M} (hZ : BddInProb Z) (hZ' : BddInProb Z') :
    BddInProb fun n Ws => Z n Ws + Z' n Ws := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B', hB'⟩ := hZ' (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨B + B', ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {Ws | B < Z n Ws} ∪ {Ws | B' < Z' n Ws}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro Ws hw
  have hw' : B + B' < Z n Ws + Z' n Ws := hw
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  linarith [hc.1, hc.2]

lemma bddInProb_const_mul {Z : RV M} (hZ : BddInProb Z) {a : ℝ} (ha : 0 ≤ a) :
    BddInProb fun n Ws => a * Z n Ws := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ δ hδ
  refine ⟨a * |B|, hB.mono fun n hn => (measure_mono fun Ws (hw : a * |B| < a * Z n Ws) => ?_).trans hn⟩
  show B < Z n Ws
  by_contra hc
  push_neg at hc
  have : a * Z n Ws ≤ a * |B| := mul_le_mul_of_nonneg_left (hc.trans (le_abs_self B)) ha
  linarith

lemma bddInProb_mul {Z Z' : RV M} (hZ : BddInProb Z) (hZ' : BddInProb Z') (h0 : ∀ n Ws, 0 ≤ Z n Ws)
    (h0' : ∀ n Ws, 0 ≤ Z' n Ws) : BddInProb fun n Ws => Z n Ws * Z' n Ws := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B', hB'⟩ := hZ' (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨|B| * |B'|, ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {Ws | B < Z n Ws} ∪ {Ws | B' < Z' n Ws}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro Ws hw
  have hw' : |B| * |B'| < Z n Ws * Z' n Ws := hw
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  have := mul_le_mul (hc.1.trans (le_abs_self B)) (hc.2.trans (le_abs_self B')) (h0' n Ws) (abs_nonneg B)
  linarith

lemma toZero_sum {ι : Type*} (S : Finset ι) {Y : ι → RV M} (h : ∀ i ∈ S, ToZero (Y i)) :
    ToZero fun n Ws => ∑ i ∈ S, Y i n Ws := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using (toZero_zero (M := M))
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact toZero_add (h j (mem_insert_self j S)) (ih fun i hi => h i (mem_insert_of_mem hi))

lemma bddInProb_pow {Z : RV M} (hZ : BddInProb Z) (h0 : ∀ n Ws, 0 ≤ Z n Ws) (p : ℕ) :
    BddInProb fun n Ws => Z n Ws ^ p := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ δ hδ
  refine ⟨|B| ^ p, hB.mono fun n hn => (measure_mono fun Ws (hw : |B| ^ p < Z n Ws ^ p) => ?_).trans hn⟩
  show B < Z n Ws
  by_contra hc
  push Not at hc
  have := pow_le_pow_left₀ (h0 n Ws) (hc.trans (le_abs_self B)) p
  linarith

/-- Convergence in probability to a constant c: Y − c → 0. -/
def ToConst (Y : RV M) (c : ℝ) : Prop := ToZero fun n Ws => Y n Ws - c

lemma toConst_const (c : ℝ) : ToConst (M := M) (fun _ _ => c) c := by
  simpa [ToConst] using toZero_zero (M := M)

lemma ToConst.bdd {Y : RV M} {c : ℝ} (h : ToConst Y c) : BddInProb Y := bddInProb_of_tendsto c h

lemma ToConst.abs_bdd {Y : RV M} {c : ℝ} (h : ToConst Y c) : BddInProb fun n Ws => |Y n Ws| := by
  refine bddInProb_of_tendsto |c| fun ε hε => toZero_of_le (fun n Ws => ?_) h ε hε
  simpa using abs_abs_sub_abs_le_abs_sub (Y n Ws) c

lemma ToConst.of_toZero {Y Y' : RV M} {c : ℝ} (h : ToConst Y' c) (hd : ToZero fun n Ws => Y n Ws - Y' n Ws) :
    ToConst Y c := by
  have := toZero_add hd h
  simpa [ToConst] using this

/-- Variables that agree off events of vanishing probability have the same limit in probability. -/
lemma toConst_of_eq_off {X X' : RV M} {L : ℝ} {B : (n : ℕ) → Set (Idx M n → ℝ)} (h : ToConst X' L)
    (hB : Tendsto (fun n => matsLaw M n (B n)) atTop (𝓝 0)) (hX : ∀ n Ws, Ws ∉ B n → X n Ws = X' n Ws) :
    ToConst X L :=
  ToConst.of_toZero h fun ε hε => tendsto_measure_zero_of_subset' (fun n Ws hw => by
    by_contra hb
    have hw' : ε ≤ |X n Ws - X' n Ws| := hw
    rw [hX n Ws hb, sub_self, abs_zero] at hw'
    linarith) hB

/-- Limits in probability preserve ≤. -/
lemma le_of_toConst {X Y : RV M} {a b : ℝ} (hX : ToConst X a) (hY : ToConst Y b) (h : ∀ n Ws, X n Ws ≤ Y n Ws) :
    a ≤ b := by
  by_contra hab
  have hε : 0 < (a - b) / 2 := by linarith
  have hsum := (hX _ hε).add (hY _ hε)
  rw [add_zero] at hsum
  have hone : ∀ n, 1 ≤ matsLaw M n {Ws | (a - b) / 2 ≤ |X n Ws - a|}
      + matsLaw M n {Ws | (a - b) / 2 ≤ |Y n Ws - b|} := fun n => by
    calc (1 : ENNReal) = matsLaw M n Set.univ := measure_univ.symm
      _ ≤ matsLaw M n ({Ws | (a - b) / 2 ≤ |X n Ws - a|} ∪ {Ws | (a - b) / 2 ≤ |Y n Ws - b|}) :=
          measure_mono fun Ws _ => by
            by_contra hc
            simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
            linarith [abs_lt.1 hc.1, abs_lt.1 hc.2, h n Ws]
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto hsum (Eventually.of_forall hone)
  simp at this

end TensorEngine.Programs.InProb
