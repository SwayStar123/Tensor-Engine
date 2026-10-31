/- Gaussian moment bounds `gm` and the rate law of large numbers with a random parameter (`lln_rate`):
   the probabilistic half of the non-asymptotic master theorem (verifies the constants `gm`, `rLLN`). -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.RatesGeneral.Defs
import TensorEngine.Proofs.Programs.Master

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.RatesGen

open Programs (stdPi)

/-! ### Gaussian moments -/

private lemma exp_abs_le (x : ℝ) : Real.exp |x| ≤ Real.exp x + Real.exp (-x) := by
  rcases abs_cases x with ⟨h, _⟩ | ⟨h, _⟩
  · rw [h]; linarith [Real.exp_pos (-x)]
  · rw [h]; linarith [Real.exp_pos x]

private lemma abs_pow_le_exp (q : ℕ) (x : ℝ) : |x| ^ q ≤ q.factorial * (Real.exp x + Real.exp (-x)) := by
  have h := Real.pow_div_factorial_le_exp |x| (abs_nonneg x) q
  have hf : (0 : ℝ) < q.factorial := by exact_mod_cast q.factorial_pos
  rw [div_le_iff₀ hf] at h
  nlinarith [exp_abs_le x]

private lemma integral_exp_gauss (t : ℝ) : ∫ x, Real.exp (t * x) ∂(gaussianReal 0 1) = Real.exp (t ^ 2 / 2) := by
  have := congrFun (mgf_fun_id_gaussianReal (μ := 0) (v := 1)) t
  simpa [mgf] using this

/-- E |ξ|^q ≤ 4 q! for ξ ~ N(0, 1). -/
lemma abs_pow_gauss_le (q : ℕ) : ∫ x, |x| ^ q ∂(gaussianReal 0 1) ≤ 4 * q.factorial := by
  have h1 : Integrable (fun x : ℝ => Real.exp (1 * x)) (gaussianReal 0 1) := integrable_exp_mul_gaussianReal 1
  have h2 : Integrable (fun x : ℝ => Real.exp ((-1) * x)) (gaussianReal 0 1) :=
    integrable_exp_mul_gaussianReal (-1)
  have hb : Integrable (fun x : ℝ => q.factorial * (Real.exp (1 * x) + Real.exp ((-1) * x))) (gaussianReal 0 1) :=
    (h1.add h2).const_mul _
  have hle : ∫ x, |x| ^ q ∂(gaussianReal 0 1)
      ≤ ∫ x, q.factorial * (Real.exp (1 * x) + Real.exp ((-1) * x)) ∂(gaussianReal 0 1) :=
    integral_mono (Limits.integrable_abs_pow_gaussian q 1) hb fun x => by
      simpa using abs_pow_le_exp q x
  refine hle.trans ?_
  rw [integral_const_mul, integral_add h1 h2, integral_exp_gauss, integral_exp_gauss]
  have he : Real.exp (1 ^ 2 / 2) + Real.exp ((-1) ^ 2 / 2) ≤ 4 := by
    have : Real.exp (1 / 2 : ℝ) ≤ 2 := by
      have h1 := Real.add_one_le_exp (-1 / 2 : ℝ)
      have h2 : Real.exp (1 / 2) * Real.exp (-1 / 2) = 1 := by rw [← Real.exp_add]; norm_num
      nlinarith [Real.exp_pos (1 / 2 : ℝ)]
    norm_num
    linarith
  have hf : (0 : ℝ) ≤ q.factorial := by positivity
  nlinarith

lemma gm_nonneg (m q : ℕ) : 0 ≤ gm m q := by unfold gm; positivity

lemma gm_mono_left {m m' : ℕ} (q : ℕ) (h : m ≤ m') : gm m q ≤ gm m' q := by
  unfold gm
  gcongr

lemma gm_mono_right (m : ℕ) {q q' : ℕ} (h : q ≤ q') : gm m q ≤ gm m q' := by
  unfold gm
  have h1 : (1 : ℝ) ≤ (m : ℝ) + 1 := by linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]
  gcongr

private lemma abs_pow_coord_integral (m q : ℕ) (i : Fin m) :
    Integrable (fun z : Fin m → ℝ => |z i| ^ q) (stdPi m) ∧
      ∫ z, |z i| ^ q ∂(stdPi m) = ∫ x, |x| ^ q ∂(gaussianReal 0 1) := by
  have hmp := measurePreserving_eval (fun _ : Fin m => gaussianReal 0 1) i
  refine ⟨hmp.integrable_comp_of_integrable (g := fun x : ℝ => |x| ^ q) (Limits.integrable_abs_pow_gaussian q 1),
    ?_⟩
  have h := integral_map (μ := stdPi m) (φ := fun z : Fin m → ℝ => z i) (f := fun x : ℝ => |x| ^ q)
    (measurable_pi_apply i).aemeasurable (by fun_prop)
  rw [show (stdPi m).map (fun z => z i) = gaussianReal 0 1 from hmp.map_eq] at h
  exact h.symm

/-- (1 + ‖ξ‖)^(n+1) ≤ (m+1)^n (1 + Σ_i |ξ_i|^(n+1)), sup norm. -/
private lemma one_add_norm_pow_le (m n : ℕ) (ξ : Fin m → ℝ) :
    (1 + ‖ξ‖) ^ (n + 1) ≤ ((m : ℝ) + 1) ^ n * (1 + ∑ i, |ξ i| ^ (n + 1)) := by
  set f : Option (Fin m) → ℝ := fun o => o.elim 1 fun i => |ξ i| with hf
  have hsum : ∑ o, f o = 1 + ∑ i, |ξ i| := by simp [hf, Fintype.sum_option]
  have hnorm : ‖ξ‖ ≤ ∑ i, |ξ i| :=
    (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact Finset.single_le_sum (f := fun i => |ξ i|) (fun j _ => abs_nonneg _) (Finset.mem_univ i)
  have hpow := pow_sum_le_card_mul_sum_pow (s := (Finset.univ : Finset (Option (Fin m)))) (f := f)
    (fun o _ => by cases o <;> simp [hf]) n
  have hcard : ((Finset.univ : Finset (Option (Fin m))).card : ℝ) = (m : ℝ) + 1 := by simp
  rw [hcard, hsum] at hpow
  have hsum2 : ∑ o, f o ^ (n + 1) = 1 + ∑ i, |ξ i| ^ (n + 1) := by simp [hf, Fintype.sum_option]
  rw [hsum2] at hpow
  calc (1 + ‖ξ‖) ^ (n + 1) ≤ (1 + ∑ i, |ξ i|) ^ (n + 1) := by gcongr
    _ ≤ _ := hpow

lemma integrable_one_add_norm_pow (m q : ℕ) :
    Integrable (fun ξ : Fin m → ℝ => (1 + ‖ξ‖) ^ q) (stdPi m) := by
  rcases q with _ | n
  · simp
  · exact Limits.integrable_pi_gaussian (Limits.pseudoLipschitz_one_add_norm_pow n) (fun _ => 1)

/-- E (1 + ‖ξ‖)^q ≤ gm m q for ξ ~ N(0, I_m) (sup norm). -/
lemma integral_one_add_norm_pow_le (m q : ℕ) : ∫ ξ, (1 + ‖ξ‖) ^ q ∂(stdPi m) ≤ gm m q := by
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  have hq : (1 : ℝ) ≤ q.factorial := by exact_mod_cast q.factorial_pos
  rcases q with _ | n
  · simp [gm]
    nlinarith
  · have hint := fun i => (abs_pow_coord_integral m (n + 1) i).1
    have hrhs : Integrable (fun ξ : Fin m → ℝ => ((m : ℝ) + 1) ^ n * (1 + ∑ i, |ξ i| ^ (n + 1))) (stdPi m) :=
      (integrable_const_iff.2 (Or.inr inferInstance) |>.add (integrable_finsetSum _ fun i _ => hint i)).const_mul _
    refine (integral_mono (integrable_one_add_norm_pow m _) hrhs fun ξ => one_add_norm_pow_le m n ξ).trans ?_
    rw [integral_const_mul, integral_add (integrable_const_iff.2 (Or.inr inferInstance))
      (integrable_finsetSum _ fun i _ => hint i), integral_finsetSum _ fun i _ => hint i]
    simp only [(abs_pow_coord_integral m (n + 1) _).2, integral_const, probReal_univ, smul_eq_mul, one_mul,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hg := abs_pow_gauss_le (n + 1)
    have hpos : (0 : ℝ) ≤ ((m : ℝ) + 1) ^ n := by positivity
    have h1 : (m : ℝ) * ∫ x, |x| ^ (n + 1) ∂(gaussianReal 0 1) ≤ m * (4 * (n + 1).factorial) :=
      mul_le_mul_of_nonneg_left hg hm
    unfold gm
    have : ((m : ℝ) + 1) ^ n * (1 + m * (4 * (n + 1).factorial)) ≤ 4 * ((m : ℝ) + 1) ^ (n + 1 + 1) * (n + 1).factorial := by
      rw [pow_succ, pow_succ]
      nlinarith [mul_nonneg hpos hm, mul_nonneg hpos (Nat.cast_nonneg (α := ℝ) (n + 1).factorial),
        mul_nonneg (mul_nonneg hpos hm) (Nat.cast_nonneg (α := ℝ) (n + 1).factorial)]
    calc _ ≤ ((m : ℝ) + 1) ^ n * (1 + m * (4 * (n + 1).factorial)) := by
          gcongr
      _ ≤ _ := this

/-! ### Monotonicity of `rLLN` -/

lemma rLLN_nonneg (m : ℕ) (c : QC) {R : RC} (hR : 0 ≤ R.A ∧ 0 ≤ R.B) :
    0 ≤ (rLLN m c R).A ∧ 0 ≤ (rLLN m c R).B := by
  obtain ⟨hA, hB⟩ := hR
  have := gm_nonneg m c.p
  have := gm_nonneg m (2 * c.g)
  have := gm_nonneg m (2 * c.p)
  unfold rLLN
  constructor <;> positivity

/-- `rLLN` grows with the width m, the constants c (L ≥ 0) and the parameter tail R (A ≥ 0). -/
lemma rLLN_mono {m m' : ℕ} {c c' : QC} {R R' : RC} (hm : m ≤ m') (hL0 : 0 ≤ c.L) (hL : c.L ≤ c'.L)
    (hp : c.p ≤ c'.p) (hg : c.g ≤ c'.g) (hA0 : 0 ≤ R.A) (hA : R.A ≤ R'.A) (hB : R.B ≤ R'.B) :
    (rLLN m c R).A ≤ (rLLN m' c' R').A ∧ (rLLN m c R).B ≤ (rLLN m' c' R').B := by
  have h2p : (2 : ℝ) ^ c.p ≤ 2 ^ c'.p := pow_le_pow_right₀ (by norm_num) hp
  have h4p : (4 : ℝ) ^ c.p ≤ 4 ^ c'.p := pow_le_pow_right₀ (by norm_num) hp
  have hgp := (gm_mono_left c.p hm).trans (gm_mono_right m' hp)
  have hgg := (gm_mono_left (2 * c.g) hm).trans (gm_mono_right m' (Nat.mul_le_mul_left 2 hg))
  have hg2p := (gm_mono_left (2 * c.p) hm).trans (gm_mono_right m' (Nat.mul_le_mul_left 2 hp))
  have n1 := gm_nonneg m c.p
  have n2 := gm_nonneg m (2 * c.g)
  have n3 := gm_nonneg m (2 * c.p)
  have hM : 2 ^ c.p * gm m c.p + 1 ≤ 2 ^ c'.p * gm m' c'.p + 1 := by
    have := mul_le_mul h2p hgp n1 (by positivity)
    linarith
  have hM0 : 0 ≤ 2 ^ c.p * gm m c.p + 1 := by positivity
  have hL2 : c.L ^ 2 ≤ c'.L ^ 2 := pow_le_pow_left₀ hL0 hL 2
  unfold rLLN
  dsimp only
  constructor
  · have h1 : (2 ^ c.p * gm m c.p + 1) ^ 2 ≤ (2 ^ c'.p * gm m' c'.p + 1) ^ 2 := pow_le_pow_left₀ hM0 hM 2
    have h3 : c.L ^ 2 * (2 ^ c.p * gm m c.p + 1) ^ 2 * R.A
        ≤ c'.L ^ 2 * (2 ^ c'.p * gm m' c'.p + 1) ^ 2 * R'.A := by
      refine mul_le_mul (mul_le_mul hL2 h1 (by positivity) (by positivity)) hA hA0 (by positivity)
    have h4 : c.L ^ 2 * gm m (2 * c.g) ≤ c'.L ^ 2 * gm m' (2 * c'.g) := mul_le_mul hL2 hgg n2 (by positivity)
    linarith
  · have := mul_le_mul h4p hg2p n3 (by positivity)
    linarith

end TensorEngine.RatesGen
