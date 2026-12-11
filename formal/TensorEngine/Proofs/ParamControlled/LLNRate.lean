-- owner: S-G5b
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Mul
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.Proofs.Programs.Rate.Ideal

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth
variable {I : (ℕ → ℝ≥0∞) → Prop}

/-- Centering costs a factor of at most 19 (or 5 for nonnegative observations). -/
private lemma fourth_center_bounds {X : Type*} [MeasurableSpace X] (ν : Measure X)
    [IsProbabilityMeasure ν] {f : X → ℝ} (hf : MemLp f 4 ν) :
    let m := ∫ x, f x ∂ν
    let A := (∫ x, (f x - m)^4 ∂ν) + 3 * (∫ x, (f x - m)^2 ∂ν)^2
    A ≤ 19 * (∫ x, (f x)^4 ∂ν) ∧
      ((∀ x, 0 ≤ f x) → A ≤ 5 * (∫ x, (f x)^4 ∂ν)) := by
  dsimp only
  let m := ∫ x, f x ∂ν
  let M₄ := ∫ x, (f x)^4 ∂ν
  have hF := hf.integrable (by norm_num)
  have hi₂ := integrable_pow_of_memLp_four hf (j := 2) (by decide)
  have hi₄ := integrable_pow_of_memLp_four hf (j := 4) le_rfl
  have hc := hf.sub (memLp_const m)
  have hic₄ : Integrable (fun x => (f x - m)^4) ν :=
    integrable_pow_of_memLp_four hc (j := 4) le_rfl
  have hj₄ : m^4 ≤ M₄ :=
    ((show Even (4 : ℕ) by decide).convexOn_pow (𝕜 := ℝ)).map_integral_le
      (by fun_prop) isClosed_univ (ae_of_all _ fun _ => Set.mem_univ _) hF hi₄
  have hj₂ : (∫ x, (f x)^2 ∂ν)^2 ≤ M₄ := by
    have heq : (fun x : X => ((f x)^2)^2) = fun x => (f x)^4 := by funext x; ring
    have hpow : Integrable (fun x => ((f x)^2)^2) ν := heq.symm ▸ hi₄
    have h := ((show Even (2 : ℕ) by decide).convexOn_pow (𝕜 := ℝ)).map_integral_le
      (by fun_prop) isClosed_univ (ae_of_all _ fun _ => Set.mem_univ _) hi₂ hpow
    exact h.trans_eq (congrArg (fun g : X → ℝ => ∫ x, g x ∂ν) heq)
  have hv : (∫ x, (f x - m)^2 ∂ν) ≤ ∫ x, (f x)^2 ∂ν := by
    rw [← ProbabilityTheory.variance_eq_integral hf.aemeasurable]
    exact ProbabilityTheory.variance_le_expectation_sq hf.aestronglyMeasurable
  have hv₂ : (∫ x, (f x - m)^2 ∂ν)^2 ≤ M₄ :=
    (pow_le_pow_left₀ (integral_nonneg fun _ => sq_nonneg _) hv 2).trans hj₂
  have hbound : ∀ c : ℝ, 0 ≤ c → (∀ x, (f x - m)^4 ≤ c * ((f x)^4 + m^4)) →
      (∫ x, (f x - m)^4 ∂ν) ≤ (2*c) * M₄ := by
    intro c hc h
    have h' := integral_mono hic₄ ((hi₄.add (integrable_const _)).const_mul c) h
    simp only [Pi.add_apply] at h'
    rw [integral_const_mul, integral_add hi₄ (integrable_const _), integral_const,
      probReal_univ, one_smul] at h'
    exact h'.trans (by dsimp [M₄] at hj₄ ⊢; nlinarith [mul_le_mul_of_nonneg_left hj₄ hc])
  constructor
  · have h := hbound 8 (by norm_num) fun x => by
      have h := (show Even (4 : ℕ) by decide).add_pow_le (a := f x) (b := -m)
      norm_num [sub_eq_add_neg, (show Even (4 : ℕ) by decide).neg_pow] at h ⊢
      exact h
    linarith
  · intro hf₀
    have hm : 0 ≤ m := integral_nonneg hf₀
    have h := hbound 1 zero_le_one fun x => by
      rw [one_mul]
      rcases le_total (f x) m with h | h
      · calc
          (f x - m)^4 = (m - f x)^4 := by ring
          _ ≤ m^4 := pow_le_pow_left₀ (sub_nonneg.mpr h) (by linarith [hf₀ x]) 4
          _ ≤ _ := le_add_of_nonneg_left (by positivity)
      · exact (pow_le_pow_left₀ (sub_nonneg.mpr h) (by linarith) 4).trans (le_add_of_nonneg_right (by positivity))
    linarith

/-- P447b Lemma 2.1, explicit fourth-moment numerator for any admissible envelope index. -/
lemma lln_param_reg_rate {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ}
    (_hF : Measurable (F θ₀)) (D : (Fin k → ℝ) → ℝ) (_hD : Measurable D)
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
  let μ := Limits.weightLaw n k
  let A := {E | 1 / ((j : ℝ) + 1) ≤ ‖θ n E - θ₀‖}
  let B := {E : Fin n → Fin k → ℝ | ε / 3 ≤ |(∑ i, D (E i)) / n - ∫ e, D e ∂(stdPi k)|}
  let C := {E : Fin n → Fin k → ℝ | ε / 3 ≤ |(∑ i, F θ₀ (E i)) / n - ∫ e, F θ₀ e ∂(stdPi k)|}
  have hD0 : ∀ e, 0 ≤ D e := fun e => by simpa using hdom θ₀ e (by simp; positivity)
  have hsmall' : (∫ e, D e ∂(stdPi k)) ≤ ε / 3 := by
    have heq : (fun e => |D e|) = D := funext fun e => abs_of_nonneg (hD0 e)
    rwa [show (∫ e, |D e| ∂(stdPi k)) = ∫ e, D e ∂(stdPi k) from
      congrArg (fun g : (Fin k → ℝ) → ℝ => ∫ e, g e ∂(stdPi k)) heq] at hsmall
  have hsubset : ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n - ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ⊆
      ((A \ R n) ∪ B) ∪ C := by
    rintro E ⟨hdev, hR⟩
    by_contra hne
    have hd := not_or.mp hne
    have hab := not_or.mp hd.1
    have ha : E ∉ A := fun he => hab.1 ⟨he, hR⟩
    have hnear : ‖θ n E - θ₀‖ ≤ 1 / ((j : ℝ) + 1) := (lt_of_not_ge ha).le
    have hdiff : |(∑ i, F (θ n E) (E i)) / n - (∑ i, F θ₀ (E i)) / n| ≤ (∑ i, D (E i)) / n := by
      have hn' : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      rw [← sub_div, abs_div, abs_of_nonneg hn', ← Finset.sum_sub_distrib]
      exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun i _ => hdom (θ n E) (E i) hnear)) hn'
    have hb : |(∑ i, D (E i)) / n - ∫ e, D e ∂(stdPi k)| < ε / 3 := lt_of_not_ge hab.2
    have hc : |(∑ i, F θ₀ (E i)) / n - ∫ e, F θ₀ e ∂(stdPi k)| < ε / 3 := lt_of_not_ge hd.2
    have htri := abs_sub_le ((∑ i, F (θ n E) (E i)) / n) ((∑ i, F θ₀ (E i)) / n)
      (∫ e, F θ₀ e ∂(stdPi k))
    change ε ≤ |(∑ i, F (θ n E) (E i)) / n - ∫ e, F θ₀ e ∂(stdPi k)| at hdev
    linarith [(abs_lt.mp hb).2]
  have hε' : 0 < ε / 3 := by positivity
  have hd4 := (fourth_center_bounds (stdPi k) hD4).2 hD0
  have hf4 := (fourth_center_bounds (stdPi k) hF4).1
  have hn' : (0 : ℝ) < n := by exact_mod_cast (show 0 < n from hn)
  have hB : μ B ≤ ENNReal.ofReal ((405 * (∫ e, (D e)^4 ∂(stdPi k))) / (ε^4 * (n : ℝ)^2)) := by
    dsimp [μ, B]
    rw [weightLaw_eq_pi]
    refine (lln_pi_fourth (stdPi k) hD4 hn hε').trans (ENNReal.ofReal_le_ofReal ?_)
    calc
      _ ≤ (5 * (∫ e, (D e)^4 ∂(stdPi k))) / ((ε/3)^4 * (n:ℝ)^2) :=
        div_le_div_of_nonneg_right hd4 (by positivity)
      _ = _ := by field_simp; ring
  have hC : μ C ≤ ENNReal.ofReal ((1539 * (∫ e, (F θ₀ e)^4 ∂(stdPi k))) / (ε^4 * (n : ℝ)^2)) := by
    dsimp [μ, C]
    rw [weightLaw_eq_pi]
    refine (lln_pi_fourth (stdPi k) hF4 hn hε').trans (ENNReal.ofReal_le_ofReal ?_)
    calc
      _ ≤ (19 * (∫ e, (F θ₀ e)^4 ∂(stdPi k))) / ((ε/3)^4 * (n:ℝ)^2) :=
        div_le_div_of_nonneg_right hf4 (by positivity)
      _ = _ := by field_simp; ring
  have hDF : 0 ≤ ∫ e, (D e)^4 ∂(stdPi k) := integral_nonneg fun _ => by positivity
  have hFF : 0 ≤ ∫ e, (F θ₀ e)^4 ∂(stdPi k) := integral_nonneg fun _ => by positivity
  refine (measure_mono (μ := μ) hsubset).trans ((measure_union_le _ _).trans ?_)
  calc
    _ ≤ μ (A \ R n) + μ B + μ C := add_le_add (measure_union_le _ _) le_rfl
    _ ≤ μ (A \ R n) + _ + _ := add_le_add (add_le_add le_rfl hB) hC
    _ = _ := by
      rw [add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity), ← add_div, add_comm (405 * _)]


/-- Fourth-power Gaussian integrability follows from polynomial growth. -/
lemma memLp_four_regular {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f)
    {C : ℝ} {q : ℕ} (hg : ∀ x, |f x| ≤ C * (1 + ‖x‖)^q) :
    MemLp f 4 (stdPi k) := by
  have hi : Integrable (fun x => |f x| ^ (4 : ℕ)) (stdPi k) := by
    refine integrable_of_bound (hf.abs.pow_const _) (C := C^4) (p := q * 4) fun x => ?_
    rw [abs_of_nonneg (by positivity)]
    calc
      |f x| ^ (4 : ℕ) ≤ (C * (1 + ‖x‖)^q)^4 := pow_le_pow_left₀ (abs_nonneg _) (hg x) _
      _ = C^4 * (1 + ‖x‖)^(q * 4) := by rw [mul_pow, pow_mul]
  have hp := integrable_norm_rpow_iff (μ := stdPi k) (p := (4 : ℝ≥0∞)) hf.aestronglyMeasurable (by norm_num) (by simp)
  refine hp.mp ?_
  convert hi using 1
  funext x
  rw [Real.norm_eq_abs, show (4 : ℝ≥0∞).toReal = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]

/-- P447b Lemma 2.1: the regular LLN with a common exceptional event removed. -/
lemma lln_param_reg_off_rank_uniform {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧
      ∀ (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ)), ∀ n ≥ 1,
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
  intro θ R n hn
  have hn' : 0 ≤ (n : ℝ)^2 := by positivity
  have hh := lln_param_reg_rate hm (D j) (hDm j) h0 h4 j (hD j) ε hε hj.le θ R n hn
  rw [← div_div, ENNReal.ofReal_div_of_pos (by positivity : 0 < (n : ℝ)^2), ENNReal.ofReal_pow (by positivity),
    ENNReal.ofReal_natCast] at hh
  exact hh

/-- P447b Lemma 2.1: the regular LLN with a common exceptional event removed. -/
lemma lln_param_reg_off_rank {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ))
    (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n -
        ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
      Limits.weightLaw n k ({E | δ ≤ ‖θ n E - θ₀‖} \ R n) + C / (n : ℝ≥0∞)^2 := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := lln_param_reg_off_rank_uniform hF ε hε
  exact ⟨δ, hδ, C, hC, hb θ R⟩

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
