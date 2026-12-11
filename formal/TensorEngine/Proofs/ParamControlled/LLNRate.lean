-- owner: S-G5b
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.Rate.Ideal

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth
variable {I : (ℕ → ℝ≥0∞) → Prop}

/-- P447b Lemma 2.1, explicit fourth-moment numerator for any admissible envelope index. -/
lemma lln_param_reg_rate {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ}
    (hF : Measurable (F θ₀)) (D : (Fin k → ℝ) → ℝ) (hD : Measurable D)
    (hF4 : MemLp (F θ₀) 4 (stdPi k)) (hD4 : MemLp D 4 (stdPi k))
    (j : ℕ) (hdom : ∀ θ e, ‖θ - θ₀‖ ≤ 1 / ((j : ℝ) + 1) → |F θ e - F θ₀ e| ≤ D e)
    (ε : ℝ) (hε : 0 < ε) (hsmall : (∫ e, |D e| ∂(stdPi k)) ≤ ε / 3)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ))
    (n : ℕ) (hn : 1 ≤ n) :
    Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n -
      ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
    Limits.weightLaw n k ({E | 1 / ((j : ℝ) + 1) ≤ ‖θ n E - θ₀‖} \ R n) +
      ENNReal.ofReal ((1539 * (∫ e, (F θ₀ e)^4 ∂(stdPi k)) + 405 * (∫ e, (D e)^4 ∂(stdPi k))) /
        (ε^4 * (n : ℝ)^2)) := by
  sorry

/-- Fourth-power Gaussian integrability follows from polynomial growth. -/
lemma memLp_four_regular {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f)
    {C : ℝ} {q : ℕ} (hg : ∀ x, |f x| ≤ C * (1 + ‖x‖)^q) :
    MemLp f 4 (stdPi k) := by
  sorry

/-- P447b Lemma 2.1: the regular LLN with a common exceptional event removed. -/
lemma lln_param_reg_off_rank {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ))
    (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n -
        ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
      Limits.weightLaw n k ({E | δ ≤ ‖θ n E - θ₀‖} \ R n) + C / (n : ℝ≥0∞)^2 := by
  obtain ⟨hm, C, p, D, hC, hgr, hDm, hDb, hD, hlim⟩ := hF
  have hint : Tendsto (fun j => ∫ e, |D j e| ∂(stdPi k)) atTop (𝓝 0) := by
    have := tendsto_integral_of_dominated_convergence (μ := stdPi k) (F := fun j e => |D j e|) (f := fun _ => 0)
      (fun e => C * (1 + ‖e‖)^p) (fun j => (hDm j).abs.aestronglyMeasurable)
      ((integrable_one_add_norm_pow p).const_mul C)
      (fun j => Eventually.of_forall fun e => by rw [Real.norm_eq_abs, abs_abs]; exact hDb j e)
      (hlim.mono fun e he => by simpa using he.abs)
    simpa using this
  obtain ⟨j, hj⟩ := (hint.eventually_lt_const (show 0 < ε / 3 by positivity)).exists
  have h0 := memLp_four_regular hm (fun e => hgr θ₀ e (by simp))
  have h4 := memLp_four_regular (hDm j) (hDb j)
  let A := (1539 * (∫ e, (F θ₀ e)^4 ∂(stdPi k)) + 405 * (∫ e, (D j e)^4 ∂(stdPi k))) / ε^4
  refine ⟨1 / ((j : ℝ)+1), by positivity, ENNReal.ofReal A, ENNReal.ofReal_ne_top, ?_⟩
  intro n hn
  have hn' : 0 ≤ (n : ℝ)^2 := by positivity
  have hh := lln_param_reg_rate hm (D j) (hDm j) h0 h4 j (hD j) ε hε hj.le θ R n hn
  rw [← div_div, ENNReal.ofReal_div_of_pos (by positivity : 0 < (n : ℝ)^2), ENNReal.ofReal_pow (by positivity),
    ENNReal.ofReal_natCast] at hh
  exact hh

/-- The fourth-moment regular LLN in a rate ideal. -/
lemma lln_param_reg_I {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ} (hI : RateIdeal I 2)
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n k {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n)
      (∫ ξ, F θ₀ ξ ∂(stdPi k)) := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := lln_param_reg_off_rank hF θ (fun _ => ∅) ε hε
  have hb' : I fun n => min 1 (C / (n : ℝ≥0∞)^2) :=
    hI.of_le_div_pow (fun n => min_le_left _ _) hC (fun n hn => min_le_right _ _)
  refine hI.mono_eventually (fun n => prob_le_one) ((eventually_ge_atTop 1).mono fun n hn => ?_)
    (hI.add (hθ δ hδ) hb')
  simp only [Pi.add_apply]
  by_cases hc : C / (n : ℝ≥0∞)^2 ≤ 1
  · rw [min_eq_right hc]
    simpa using hb n hn
  · rw [min_eq_left (le_of_not_ge hc)]
    refine prob_le_one.trans ?_
    calc
      (1 : ℝ≥0∞) = 0 + 1 := by simp
      _ ≤ _ := add_le_add bot_le le_rfl

end TensorEngine.Programs.GenX.ParamControlled
