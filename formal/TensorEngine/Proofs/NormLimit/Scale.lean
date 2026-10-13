/- The norm's scale function s(m) = 1/sqrt(max m 0 + ε) (Lipschitz for ε > 0, equal to 1/sqrt(m + ε) at every moment
   m ≥ 0 and the moments μ_t = ms(act(h1_t)) are nonnegative), and two facts about convergence in probability used for the
   limit values: limits are unique and nonnegative limits of nonnegative variables are nonnegative. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Exec

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

/-- The scale of the RMS norm as a function of the mean square m = ms(a): 1/sqrt(max m 0 + ε). -/
def sN (ε : ℝ) (m : ℝ) : ℝ := 1 / Real.sqrt (max m 0 + ε)

lemma sN_lip {ε : ℝ} (hε : 0 < ε) : Lip (sN ε) := by
  set e := Real.sqrt ε with he
  have hepos : 0 < e := Real.sqrt_pos.2 hε
  refine ⟨1 / (2 * e ^ 3), by positivity, fun x y => ?_⟩
  set A := max x 0 + ε with hA
  set B := max y 0 + ε with hB
  have hAe : ε ≤ A := by have := le_max_right x 0; rw [hA]; linarith
  have hBe : ε ≤ B := by have := le_max_right y 0; rw [hB]; linarith
  have hAp : 0 < A := lt_of_lt_of_le hε hAe
  have hBp : 0 < B := lt_of_lt_of_le hε hBe
  set a := Real.sqrt A with ha
  set b := Real.sqrt B with hb
  have hae : e ≤ a := Real.sqrt_le_sqrt hAe
  have hbe : e ≤ b := Real.sqrt_le_sqrt hBe
  have hapos : 0 < a := lt_of_lt_of_le hepos hae
  have hbpos : 0 < b := lt_of_lt_of_le hepos hbe
  have ha2 : a ^ 2 = A := Real.sq_sqrt hAp.le
  have hb2 : b ^ 2 = B := Real.sq_sqrt hBp.le
  have hdiff : |max x 0 - max y 0| ≤ |x - y| := by
    have := abs_max_sub_max_le_abs x y 0
    simpa using this
  have hBA : |B - A| ≤ |x - y| := by
    have : B - A = max y 0 - max x 0 := by rw [hA, hB]; ring
    rw [this, abs_sub_comm]
    exact hdiff
  show |1 / a - 1 / b| ≤ 1 / (2 * e ^ 3) * |x - y|
  have key : 1 / a - 1 / b = (B - A) / (a * b * (a + b)) := by
    field_simp
    nlinarith [ha2, hb2]
  rw [key, abs_div, abs_of_pos (by positivity : 0 < a * b * (a + b))]
  have hden : 2 * e ^ 3 ≤ a * b * (a + b) := by
    have h1 : e * e ≤ a * b := mul_le_mul hae hbe hepos.le hapos.le
    have h2 : 2 * e ≤ a + b := by linarith
    calc 2 * e ^ 3 = (e * e) * (2 * e) := by ring
      _ ≤ (a * b) * (a + b) := mul_le_mul h1 h2 (by positivity) (by positivity)
  calc |B - A| / (a * b * (a + b)) ≤ |x - y| / (2 * e ^ 3) :=
        div_le_div₀ (abs_nonneg _) hBA (by positivity) hden
    _ = 1 / (2 * e ^ 3) * |x - y| := by ring

lemma sN_of_nonneg (ε : ℝ) {m : ℝ} (hm : 0 ≤ m) : sN ε m = 1 / Real.sqrt (m + ε) := by
  simp [sN, max_eq_left hm]

section Scale

variable (act dact dl : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

lemma MoN_mu_nonneg {t : ℕ} (htT : t ≤ T) :
    0 ≤ MoN act dact dl (sN ε) η γ T Ws (muI T t) := by
  rw [MoN_mu act dact dl (sN ε) η γ T Ws htT]
  exact div_nonneg (Finset.sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)

/-- The scale hypothesis of the executed identity holds for s = sN ε, at every width and weight. -/
lemma scaleOK_sN : ScaleOK act dact dl (sN ε) ε η γ T Ws := fun t htT =>
  sN_of_nonneg ε (MoN_mu_nonneg act dact dl ε η γ T Ws htT)

end Scale

/-! ### Convergence in probability -/

section CvPLemmas

variable {M : ℕ}

/-- Limits in probability are unique (probability measures). -/
lemma cvp_unique {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {a b : ℝ}
    (ha : CvP (fun n => matsLaw M n) X a) (hb : CvP (fun n => matsLaw M n) X b) : a = b := by
  by_contra hab
  have hε : 0 < |a - b| / 2 := by
    have : a - b ≠ 0 := sub_ne_zero.2 hab
    positivity
  have h1 := ha _ hε
  have h2 := hb _ hε
  have hsum := h1.add h2
  rw [add_zero] at hsum
  have hone : ∀ n, 1 ≤ matsLaw M n {Ws | |a - b| / 2 ≤ |X n Ws - a|} + matsLaw M n {Ws | |a - b| / 2 ≤ |X n Ws - b|} := by
    intro n
    calc (1 : ENNReal) = matsLaw M n Set.univ := (measure_univ).symm
      _ ≤ matsLaw M n ({Ws | |a - b| / 2 ≤ |X n Ws - a|} ∪ {Ws | |a - b| / 2 ≤ |X n Ws - b|}) := by
          refine measure_mono fun Ws _ => ?_
          simp only [Set.mem_union, Set.mem_setOf_eq]
          by_contra hc
          push_neg at hc
          have : |a - b| ≤ |X n Ws - a| + |X n Ws - b| := by
            calc |a - b| = |(X n Ws - b) - (X n Ws - a)| := by ring_nf
              _ ≤ |X n Ws - b| + |X n Ws - a| := by
                  have := abs_sub (X n Ws - b) (X n Ws - a)
                  exact this
              _ = _ := by ring
          linarith [hc.1, hc.2]
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto hsum (Eventually.of_forall hone)
  simp at this

/-- A limit in probability of nonnegative variables is nonnegative. -/
lemma cvp_nonneg {X : (n : ℕ) → (Idx M n → ℝ) → ℝ} {a : ℝ} (hX : CvP (fun n => matsLaw M n) X a)
    (h0 : ∀ n Ws, 0 ≤ X n Ws) : 0 ≤ a := by
  by_contra ha
  push_neg at ha
  have hε : 0 < -a := by linarith
  have h1 := hX (-a) hε
  have hone : ∀ n, 1 ≤ matsLaw M n {Ws | -a ≤ |X n Ws - a|} := by
    intro n
    calc (1 : ENNReal) = matsLaw M n Set.univ := (measure_univ).symm
      _ ≤ _ := measure_mono fun Ws _ => by
          simp only [Set.mem_setOf_eq]
          have := h0 n Ws
          rw [abs_of_nonneg (by linarith)]
          linarith
  have := ge_of_tendsto h1 (Eventually.of_forall hone)
  simp at this

end CvPLemmas

end TensorEngine.Programs.NormNet
