/- The law of large numbers with a random parameter for locally regular functions (`lln_param_reg`): if
   θ̂_n → θ₀ in probability and F is LocReg at θ₀, then (1/n) Σ_i F(θ̂_n, E_i) → E F(θ₀, ξ), the rows E_i iid
   N(0, I). Proof: on {‖θ̂ − θ₀‖ ≤ 1/(j+1)} the average moves by at most the average of the envelope |D_j|, whose
   expectation → 0 as j → ∞ (dominated convergence: D_j → 0 a.e., polynomial bound); then two laws of large
   numbers (for F(θ₀, ·) and |D_j|, measurable with polynomial growth, hence in L²). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-- (1 + ‖e‖)^q is integrable under N(0, I). -/
lemma integrable_one_add_norm_pow {K : ℕ} (q : ℕ) : Integrable (fun e : Fin K → ℝ => (1 + ‖e‖) ^ q) (stdPi K) := by
  have h := Limits.integrable_pi_gaussian (Limits.pseudoLipschitz_one_add_norm_pow (k := K) q) (fun _ => 1)
  refine h.mono' (by fun_prop) (Eventually.of_forall fun e => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  exact pow_le_pow_right₀ (one_le_one_add_norm e) (Nat.le_succ q)

/-- A measurable function with polynomial growth is integrable under N(0, I). -/
lemma integrable_of_bound {K : ℕ} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} {p : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) : Integrable f (stdPi K) :=
  ((integrable_one_add_norm_pow p).const_mul C).mono' hf.aestronglyMeasurable
    (Eventually.of_forall fun e => by rw [Real.norm_eq_abs]; exact h e)

/-- A measurable function with polynomial growth is in L² under N(0, I). -/
lemma memLp_two_of_bound {K : ℕ} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} {p : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) : MemLp f 2 (stdPi K) := by
  rw [memLp_two_iff_integrable_sq hf.aestronglyMeasurable]
  refine integrable_of_bound (C := C ^ 2) (p := 2 * p) (hf.pow_const 2) fun e => ?_
  rw [abs_of_nonneg (sq_nonneg _)]
  calc f e ^ 2 = |f e| ^ 2 := (sq_abs _).symm
    _ ≤ (C * (1 + ‖e‖) ^ p) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (h e) 2
    _ = C ^ 2 * (1 + ‖e‖) ^ (2 * p) := by ring

variable {Θ : Type*} [SeminormedAddCommGroup Θ]

/-- Coordinatewise convergence in probability controls the parameter sup norm. -/
lemma tendsto_norm_of_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {r : ℕ} {θs : Fin r → ℝ} {θ : ∀ n, Ω n → Fin r → ℝ}
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (θs a)) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θs‖}) atTop (𝓝 0) := by
  have h : CvP μ (fun n ω => ‖θ n ω - θs‖) 0 :=
    Rate.CvI.norm_pi Rate.rateIdeal_probRate (Z := fun a n ω => θ n ω a) hθ
  simpa only [sub_zero, abs_norm] using h δ hδ

lemma LocReg.growth {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀) :
    ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ θ e, ‖θ - θ₀‖ ≤ 1 → |F θ e| ≤ C * (1 + ‖e‖) ^ p := by
  obtain ⟨_, C, p, _, hC, hg, _⟩ := hF
  exact ⟨C, p, hC, hg⟩

lemma LocReg.memLp {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀) :
    MemLp (F θ₀) 2 (stdPi K) := by
  obtain ⟨C, p, _, hg⟩ := hF.growth
  exact memLp_two_of_bound hF.1 (C := C) (p := p) fun e => hg θ₀ e (by simp)

/-- The parameter may use additional randomness; only the row averages need a law of large numbers. -/
theorem lln_param_reg_of_rows {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (R : ∀ n, Ω n → Fin n → Fin K → ℝ)
    (hR : ∀ {g}, MemLp g 2 (stdPi K) →
      CvP μ (fun n E => (∑ i, g (R n E i)) / n) (∫ e, g e ∂(stdPi K)))
    (θ : ∀ n, Ω n → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => μ n {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP μ (fun n E => (∑ i, F (θ n E) (R n E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) := by
  have hbase := hR hF.memLp
  intro ε hε
  obtain ⟨hm, C, p, D, hC, hgr, hDm, hDb, hD, hlim⟩ := hF
  set c := ∫ ξ, F θ₀ ξ ∂(stdPi K)
  -- the expected envelope tends to 0
  have hint : Tendsto (fun j => ∫ e, |D j e| ∂(stdPi K)) atTop (𝓝 0) := by
    have := tendsto_integral_of_dominated_convergence (μ := stdPi K) (F := fun j e => |D j e|) (f := fun _ => 0)
      (fun e => C * (1 + ‖e‖) ^ p) (fun j => (hDm j).abs.aestronglyMeasurable)
      ((integrable_one_add_norm_pow p).const_mul C)
      (fun j => Eventually.of_forall fun e => by rw [Real.norm_eq_abs, abs_abs]; exact hDb j e)
      (hlim.mono fun e he => by simpa using he.abs)
    simpa using this
  obtain ⟨j, hj⟩ := (hint.eventually (gt_mem_nhds (by linarith : (0 : ℝ) < ε / 4))).exists
  set mD := ∫ e, |D j e| ∂(stdPi K)
  have hδ : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
  set E1 : ∀ n, Set (Ω n) := fun n => {E | 1 / ((j : ℝ) + 1) ≤ ‖θ n E - θ₀‖}
  set E2 : ∀ n, Set (Ω n) := fun n => {E | ε / 4 ≤ |(∑ i, |D j (R n E i)|) / n - mD|}
  set E3 : ∀ n, Set (Ω n) := fun n => {E | ε / 2 ≤ |(∑ i, F θ₀ (R n E i)) / n - c|}
  have hsub : ∀ n, {E : Ω n | ε ≤ |(∑ i, F (θ n E) (R n E i)) / n - c|} ⊆ E1 n ∪ E2 n ∪ E3 n := by
    intro n E hE
    by_contra hcon
    simp only [Set.mem_union, not_or, E1, E2, E3, Set.mem_ofPred_eq, not_le] at hcon
    obtain ⟨⟨h1, h2⟩, h3⟩ := hcon
    simp only [Set.mem_ofPred_eq] at hE
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hdiff : |(∑ i, F (θ n E) (R n E i)) / n - (∑ i, F θ₀ (R n E i)) / n| ≤ (∑ i, |D j (R n E i)|) / n := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← sum_sub_distrib]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => (hD j (θ n E) (R n E i) h1.le).trans (le_abs_self _))) hn
    have hDavg : (∑ i, |D j (R n E i)|) / n < mD + ε / 4 := by
      have := (abs_lt.mp h2).2
      linarith
    have := abs_sub_le ((∑ i, F (θ n E) (R n E i)) / n) ((∑ i, F θ₀ (R n E i)) / n) c
    linarith
  have hE1 := hθ _ hδ
  have hE2 := hR (memLp_two_of_bound (hDm j).abs (C := C) (p := p) (fun e => by rw [abs_abs]; exact hDb j e))
    (ε / 4) (by linarith)
  have hE3 := hbase (ε / 2) (by linarith)
  have hsum : Tendsto (fun n => μ n (E1 n) + μ n (E2 n)
      + μ n (E3 n)) atTop (𝓝 0) := by
    have := (hE1.add hE2).add hE3
    rwa [add_zero, add_zero] at this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    hsum (Eventually.of_forall fun n => zero_le) ?_
  refine Eventually.of_forall fun n => ?_
  exact (measure_mono (μ := μ n) (hsub n)).trans ((measure_union_le _ _).trans
    (add_le_add (measure_union_le _ _) le_rfl))

/-- **LLN with a random parameter, for LocReg functions.** -/
theorem lln_param_reg {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  lln_param_reg_of_rows hF (fun _ E => E) (fun hg => CvP.pi_mean _ hg) θ hθ

end TensorEngine.Programs.GenX.NonSmooth
