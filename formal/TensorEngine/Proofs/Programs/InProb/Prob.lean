/- Convergence in probability toolbox for width-indexed random reals under a law `P n` of the matrices (default
   `matsLaw M n`; bad sets measured by the outer measure, as in the master theorems): `ToZero` (→ 0 in
   probability), its algebra with `Stab.BddInProb` (bounded in probability), and the link with `Stab.MsToZero`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.Transfer

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-- A width-indexed random real. -/
abbrev RV (M : ℕ) : Type := (n : ℕ) → (Idx M n → ℝ) → ℝ

/-- Convergence to 0 in probability. -/
def ToZero (Y : RV M) (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => P n {Ws | ε ≤ |Y n Ws|}) atTop (𝓝 0)

lemma toZero_of_le {Y Y' : RV M} (h : ∀ n Ws, |Y n Ws| ≤ |Y' n Ws|) (hY' : ToZero Y' P) : ToZero Y P :=
  fun ε hε => tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |Y n Ws|) => hw.trans (h n Ws)) (hY' ε hε)

lemma toZero_zero : ToZero (M := M) (fun _ _ => 0) P := fun ε hε => by
  refine tendsto_measure_zero_of_subset' (A := fun _ => ∅) (fun n Ws (hw : ε ≤ |(0 : ℝ)|) => ?_) (by simp)
  simp at hw; linarith

lemma toZero_add {X Y : RV M} (hX : ToZero X P) (hY : ToZero Y P) :
    ToZero (fun n Ws => X n Ws + Y n Ws) P := by
  intro ε hε
  refine tendsto_measure_zero_of_subset (fun n Ws hw => ?_) (hX (ε / 2) (by linarith)) (hY (ε / 2) (by linarith))
  have hw' : ε ≤ |X n Ws + Y n Ws| := hw
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
  linarith [abs_add_le (X n Ws) (Y n Ws)]

lemma toZero_const_mul {X : RV M} (hX : ToZero X P) (a : ℝ) : ToZero (fun n Ws => a * X n Ws) P := by
  intro ε hε
  have ha : 0 < |a| + 1 := by positivity
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |a * X n Ws|) => ?_) (hX (ε / (|a| + 1)) (by positivity))
  show ε / (|a| + 1) ≤ |X n Ws|
  rw [div_le_iff₀ ha]
  rw [abs_mul] at hw
  nlinarith [abs_nonneg a, abs_nonneg (X n Ws)]

/-- |Y| ≤ |X| Z with X → 0 and Z bounded in probability: Y → 0. -/
lemma toZero_of_le_mul {X Y Z : RV M} (hX : ToZero X P) (hZ : BddInProb Z P)
    (h : ∀ n Ws, |Y n Ws| ≤ |X n Ws| * Z n Ws) : ToZero Y P := by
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
lemma toZero_of_sq_le {Y W : RV M} (hW : ToZero W P) (h : ∀ n Ws, Y n Ws ^ 2 ≤ W n Ws) : ToZero Y P := by
  intro ε hε
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |Y n Ws|) => ?_) (hW (ε ^ 2) (by positivity))
  show ε ^ 2 ≤ |W n Ws|
  have := pow_le_pow_left₀ hε.le hw 2
  rw [sq_abs] at this
  exact this.trans ((h n Ws).trans (le_abs_self _))

lemma msToZero_iff {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} :
    MsToZero V P ↔ ToZero (fun n Ws => ms (V n Ws)) P := by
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

lemma toZero_sum {ι : Type*} (S : Finset ι) {Y : ι → RV M} (h : ∀ i ∈ S, ToZero (Y i) P) :
    ToZero (fun n Ws => ∑ i ∈ S, Y i n Ws) P := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using (toZero_zero (M := M))
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact toZero_add (h j (mem_insert_self j S)) (ih fun i hi => h i (mem_insert_of_mem hi))

/-- Convergence in probability to a constant c: Y − c → 0. -/
def ToConst (Y : RV M) (c : ℝ) (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ToZero (fun n Ws => Y n Ws - c) P

lemma toConst_const (c : ℝ) : ToConst (M := M) (fun _ _ => c) c P := by
  simpa [ToConst] using toZero_zero (M := M) (P := P)

lemma ToConst.bdd {Y : RV M} {c : ℝ} (h : ToConst Y c P) : BddInProb Y P := Programs.Tight.of_tendsto c h

lemma ToConst.abs_bdd {Y : RV M} {c : ℝ} (h : ToConst Y c P) : BddInProb (fun n Ws => |Y n Ws|) P := by
  refine Programs.Tight.of_tendsto |c| fun ε hε => toZero_of_le (fun n Ws => ?_) h ε hε
  simpa using abs_abs_sub_abs_le_abs_sub (Y n Ws) c

lemma ToConst.of_toZero {Y Y' : RV M} {c : ℝ} (h : ToConst Y' c P) (hd : ToZero (fun n Ws => Y n Ws - Y' n Ws) P) :
    ToConst Y c P := by
  have := toZero_add hd h
  simpa [ToConst] using this

/-- Variables that agree off events of vanishing probability have the same limit in probability. -/
lemma toConst_of_eq_off {X X' : RV M} {L : ℝ} {B : (n : ℕ) → Set (Idx M n → ℝ)} (h : ToConst X' L P)
    (hB : Tendsto (fun n => P n (B n)) atTop (𝓝 0)) (hX : ∀ n Ws, Ws ∉ B n → X n Ws = X' n Ws) :
    ToConst X L P :=
  ToConst.of_toZero h fun ε hε => tendsto_measure_zero_of_subset' (fun n Ws hw => by
    by_contra hb
    have hw' : ε ≤ |X n Ws - X' n Ws| := hw
    rw [hX n Ws hb, sub_self, abs_zero] at hw'
    linarith) hB

/-- Limits in probability preserve ≤. -/
lemma le_of_toConst [∀ n, IsProbabilityMeasure (P n)] {X Y : RV M} {a b : ℝ} (hX : ToConst X a P)
    (hY : ToConst Y b P) (h : ∀ n Ws, X n Ws ≤ Y n Ws) :
    a ≤ b := by
  by_contra hab
  have hε : 0 < (a - b) / 2 := by linarith
  have hsum := (hX _ hε).add (hY _ hε)
  rw [add_zero] at hsum
  have hone : ∀ n, 1 ≤ P n {Ws | (a - b) / 2 ≤ |X n Ws - a|}
      + P n {Ws | (a - b) / 2 ≤ |Y n Ws - b|} := fun n => by
    calc (1 : ENNReal) = P n Set.univ := measure_univ.symm
      _ ≤ P n ({Ws | (a - b) / 2 ≤ |X n Ws - a|} ∪ {Ws | (a - b) / 2 ≤ |Y n Ws - b|}) :=
          measure_mono fun Ws _ => by
            by_contra hc
            simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
            linarith [abs_lt.1 hc.1, abs_lt.1 hc.2, h n Ws]
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto hsum (Eventually.of_forall hone)
  simp at this

/-- Variables that agree for n ≥ 1 have the same limit in probability. -/
lemma toConst_congr {X X' : RV M} {c : ℝ} (h : ∀ n, 0 < n → ∀ Ws, X n Ws = X' n Ws)
    (hX' : ToConst X' c) : ToConst X c := fun ε hε =>
  (hX' ε hε).congr' (Filter.eventually_atTop.2 ⟨1, fun n hn => by
    congr 1
    ext Ws
    simp only [Set.mem_ofPred_eq, h n hn Ws]⟩)

/-- **A diagonal argument**: if Y k → c k in probability for every k, and Y (κ n) → c₀ in probability (at width n)
    along every κ → ∞, then c k → c₀. -/
lemma tendsto_of_diag {Y : ℕ → RV M} {c : ℕ → ℝ} {c₀ : ℝ} (hY : ∀ k, ToConst (Y k) (c k))
    (hd : ∀ κ : ℕ → ℕ, Tendsto κ atTop atTop → ToConst (fun n Ws => Y (κ n) n Ws) c₀) :
    Tendsto c atTop (𝓝 c₀) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hε3 : 0 < ε / 3 := by positivity
  have hhalf : (0 : ENNReal) < 1 / 2 := by simp
  obtain ⟨N, hN, hNY⟩ := extraction_forall_of_eventually fun k =>
    (hY k (ε / 3) hε3).eventually (gt_mem_nhds hhalf)
  let κ : ℕ → ℕ := fun n => Nat.findGreatest (fun k => N k ≤ n) n
  have hκN : ∀ k, κ (N k) = k := fun k => le_antisymm
    (hN.le_iff_le.1 (Nat.findGreatest_spec (P := fun j => N j ≤ N k) (hN.id_le k) le_rfl))
    (Nat.le_findGreatest (hN.id_le k) le_rfl)
  have hκ : Tendsto κ atTop atTop := tendsto_atTop_atTop.2 fun K =>
    ⟨N K, fun n hn => Nat.le_findGreatest ((hN.id_le K).trans hn) hn⟩
  obtain ⟨K, hK⟩ := eventually_atTop.1
    (((hd κ hκ (ε / 3) hε3).comp hN.tendsto_atTop).eventually (gt_mem_nhds hhalf))
  refine ⟨K, fun k hk => ?_⟩
  have h1 := hNY k
  have h2 := hK k hk
  simp only [Function.comp_apply, hκN] at h2
  obtain ⟨Ws, hW⟩ : ∃ Ws, Ws ∉ {Ws | ε / 3 ≤ |Y k (N k) Ws - c k|} ∪ {Ws | ε / 3 ≤ |Y k (N k) Ws - c₀|} := by
    by_contra hcon
    push Not at hcon
    have hU := (measure_union_le (μ := matsLaw M (N k)) _ _).trans_lt (ENNReal.add_lt_add h1 h2)
    rw [Set.eq_univ_of_forall hcon, measure_univ, ENNReal.add_halves] at hU
    exact lt_irrefl _ hU
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hW
  rw [Real.dist_eq]
  calc |c k - c₀| ≤ |c k - Y k (N k) Ws| + |Y k (N k) Ws - c₀| := abs_sub_le _ _ _
    _ < ε / 3 + ε / 3 := by
      rw [abs_sub_comm]
      exact add_lt_add hW.1 hW.2
    _ < ε := by linarith

/-- **Continuity from sequences**: c is continuous at x₀ when the executed quantities X x converge in probability to
    c x' along every sequence x n → x' (at width n). -/
lemma continuousAt_of_seq {X : ℝ → RV M} {c : ℝ → ℝ} {x₀ : ℝ}
    (h : ∀ (x : ℕ → ℝ) (x' : ℝ), Tendsto x atTop (𝓝 x') → ToConst (fun n Ws => X (x n) n Ws) (c x')) :
    ContinuousAt c x₀ :=
  tendsto_nhds_iff_seq_tendsto.2 fun x hx => tendsto_of_diag (Y := fun k => X (x k))
    (fun k => h (fun _ => x k) (x k) tendsto_const_nhds) fun κ hκ => h (x ∘ κ) x₀ (hx.comp hκ)

end TensorEngine.Programs.InProb
