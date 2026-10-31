/- Gaussian moment bounds `gm` and the rate law of large numbers with a random parameter (`lln_rate`):
   the probabilistic half of the non-asymptotic master theorem (verifies the constants `gm`, `rLLN`). -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.RatesGeneral.Defs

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

/-! ### The rate LLN -/

section Rate

variable {m : ℕ}

private lemma integrable_of_bound {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) : Integrable f (stdPi m) :=
  Integrable.mono' ((integrable_one_add_norm_pow m g).const_mul C) hf.aestronglyMeasurable
    (Filter.Eventually.of_forall fun e => by rw [Real.norm_eq_abs]; exact h e)

private lemma integral_le_of_bound {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} (hC : 0 ≤ C) {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) : ∫ e, f e ∂(stdPi m) ≤ C * gm m g :=
  calc ∫ e, f e ∂(stdPi m) ≤ ∫ e, C * (1 + ‖e‖) ^ g ∂(stdPi m) :=
        integral_mono (integrable_of_bound hf h) ((integrable_one_add_norm_pow m g).const_mul C)
          fun e => (le_abs_self _).trans (h e)
    _ = C * ∫ e, (1 + ‖e‖) ^ g ∂(stdPi m) := integral_const_mul _ _
    _ ≤ C * gm m g := mul_le_mul_of_nonneg_left (integral_one_add_norm_pow_le m g) hC

/-- Chebyshev for the row average of a polynomially bounded continuous f. -/
private lemma cheb_tail {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) {C : ℝ} {g : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ g) {n : ℕ} (hn : 0 < n) {ε : ℝ} (hε : 0 < ε) :
    Limits.weightLaw n m {E | ε ≤ |(∑ i, f (E i)) / n - ∫ e, f e ∂(stdPi m)|}
      ≤ ENNReal.ofReal (C ^ 2 * gm m (2 * g) / (n * ε ^ 2)) := by
  have hsq : ∀ e, |f e ^ 2| ≤ C ^ 2 * (1 + ‖e‖) ^ (2 * g) := fun e => by
    rw [abs_pow, mul_comm 2 g, pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (h e) 2
  have hmem : MemLp f 2 (stdPi m) :=
    (memLp_two_iff_integrable_sq hf.aestronglyMeasurable).2 (integrable_of_bound (hf.pow 2) hsq)
  refine (Programs.lln_pi_gen (stdPi m) hmem hn hε).trans (ENNReal.ofReal_le_ofReal ?_)
  gcongr
  exact (variance_le_expectation_sq hf.aestronglyMeasurable).trans
    (integral_le_of_bound (hf.pow 2) (sq_nonneg C) hsq)

variable {Θ' : Type*} [SeminormedAddCommGroup Θ']

/-- **Rate LLN with a random parameter.** (1/n) Σ_i F(θ̂, e_i) → E F(θ₀, ξ) with tail constants `rLLN`, when F is
    `QPL` at θ₀, ‖θ̂ − θ₀‖ → 0 with tail constants R and the rows e_i are iid N(0, I_m). -/
theorem lln_rate {F : Θ' → (Fin m → ℝ) → ℝ} {θ₀ : Θ'} {c : QC} (hF : QPL F θ₀ c)
    (θ : ∀ n, (Fin n → Fin m → ℝ) → Θ') {R : RC} (hR : 0 ≤ R.A ∧ 0 ≤ R.B)
    (hθ : CvR (fun n => Limits.weightLaw n m) (fun n E => ‖θ n E - θ₀‖) 0 R) :
    CvR (fun n => Limits.weightLaw n m) (fun n E => (∑ i, F (θ n E) (E i)) / n)
      (∫ ξ, F θ₀ ξ ∂(stdPi m)) (rLLN m c R) := by
  intro n hn t ht
  obtain ⟨hgr, hlip⟩ := hF
  have hL0 : 0 ≤ c.L := by simpa using (abs_nonneg _).trans (hgr θ₀ 0 (by simp))
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hF0 : Limits.PseudoLipschitz (F θ₀) c.L c.p := fun e e' => by
    simpa using hlip θ₀ θ₀ e e' (by simp) (by simp)
  have hcont : Continuous (F θ₀) := hF0.continuous
  -- the modulus (1 + 2 ‖e‖)^p and its mean
  set Bf : (Fin m → ℝ) → ℝ := fun e => (1 + 2 * ‖e‖) ^ c.p with hBf
  have hBc : Continuous Bf := by fun_prop
  have hBb : ∀ e, |Bf e| ≤ 2 ^ c.p * (1 + ‖e‖) ^ c.p := fun e => by
    rw [abs_of_nonneg (by positivity), ← mul_pow]
    show (1 + 2 * ‖e‖) ^ c.p ≤ _
    gcongr
    linarith [norm_nonneg e]
  have hmB := integral_le_of_bound hBc (by positivity) hBb
  have hgp := gm_nonneg m c.p
  have hg2g := gm_nonneg m (2 * c.g)
  have hg2p := gm_nonneg m (2 * c.p)
  obtain ⟨hRA, hRB⟩ := hR
  set M : ℝ := 2 ^ c.p * gm m c.p + 1 with hM
  have hM0 : 0 ≤ M := by positivity
  set κ : ℝ := c.L * M with hκ
  have hκ0 : 0 ≤ κ := by positivity
  set mB := ∫ e, Bf e ∂(stdPi m)
  set cc := ∫ ξ, F θ₀ ξ ∂(stdPi m)
  set μ := Limits.weightLaw n m
  -- the four bad events
  set S1 : Set (Fin n → Fin m → ℝ) := {E | 1 ≤ ‖θ n E - θ₀‖} with hS1
  set S2 : Set (Fin n → Fin m → ℝ) := {E | 1 ≤ |(∑ i, Bf (E i)) / n - mB|} with hS2
  set S3 : Set (Fin n → Fin m → ℝ) := {E | t / 2 ≤ |(∑ i, F θ₀ (E i)) / n - cc|} with hS3
  set S4 : Set (Fin n → Fin m → ℝ) := {E | t / 2 ≤ κ * ‖θ n E - θ₀‖} with hS4
  have h1 : μ S1 ≤ ENNReal.ofReal (R.A / (n * 1 ^ 2) + R.B / n) := by
    refine le_trans (measure_mono fun E hE => ?_) (hθ n hn 1 one_pos)
    have hE' : 1 ≤ ‖θ n E - θ₀‖ := hE
    show 1 ≤ |‖θ n E - θ₀‖ - 0|
    simpa using hE'
  have h2 : μ S2 ≤ ENNReal.ofReal ((2 ^ c.p) ^ 2 * gm m (2 * c.p) / (n * 1 ^ 2)) :=
    cheb_tail hBc hBb hn one_pos
  have h3 : μ S3 ≤ ENNReal.ofReal (c.L ^ 2 * gm m (2 * c.g) / (n * (t / 2) ^ 2)) :=
    cheb_tail hcont (fun e => by simpa using hgr θ₀ e (by simp)) hn (half_pos ht)
  have h4 : μ S4 ≤ ENNReal.ofReal (4 * κ ^ 2 * R.A / (n * t ^ 2) + R.B / n) := by
    rcases hκ0.eq_or_lt with hz | hpos
    · have : S4 = ∅ := by
        ext E
        simp only [hS4, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le, ← hz, zero_mul]
        linarith
      rw [this, measure_empty]
      exact bot_le
    · have hs : 0 < t / (2 * κ) := by positivity
      refine le_trans (le_trans (measure_mono fun E hE => ?_) (hθ n hn _ hs))
        (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
      · have hE' : t / 2 ≤ κ * ‖θ n E - θ₀‖ := hE
        show t / (2 * κ) ≤ |‖θ n E - θ₀‖ - 0|
        rw [sub_zero, abs_norm, div_le_iff₀ (by positivity)]
        linarith
      · field_simp
        ring
  -- the bad events cover the tail
  have hsub : {E : Fin n → Fin m → ℝ | t ≤ |(∑ i, F (θ n E) (E i)) / n - cc|} ⊆ S1 ∪ S2 ∪ S3 ∪ S4 := by
    intro E hE
    by_contra hcon
    simp only [Set.mem_union, not_or, hS1, hS2, hS3, hS4, Set.mem_ofPred_eq, not_le] at hcon hE
    obtain ⟨⟨⟨hd1, hd2⟩, hd3⟩, hd4⟩ := hcon
    have hBavg : (∑ i, Bf (E i)) / n ≤ M := by
      linarith [(abs_lt.1 hd2).2]
    have hpt : ∀ e, |F (θ n E) e - F θ₀ e| ≤ c.L * ‖θ n E - θ₀‖ * Bf e := fun e => by
      have := hlip (θ n E) θ₀ e e hd1.le (by simp)
      simp only [sub_self, norm_zero, add_zero] at this
      refine this.trans (le_of_eq ?_)
      simp only [hBf]
      ring
    have hdiff : |(∑ i, F (θ n E) (E i)) / n - (∑ i, F θ₀ (E i)) / n|
        ≤ c.L * ‖θ n E - θ₀‖ * ((∑ i, Bf (E i)) / n) := by
      rw [← sub_div, abs_div, abs_of_pos hn', ← sum_sub_distrib, mul_div_assoc', mul_sum]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => hpt (E i))) hn'.le
    have hfin : c.L * ‖θ n E - θ₀‖ * ((∑ i, Bf (E i)) / n) ≤ κ * ‖θ n E - θ₀‖ := by
      calc _ ≤ c.L * ‖θ n E - θ₀‖ * M := mul_le_mul_of_nonneg_left hBavg (by positivity)
        _ = κ * ‖θ n E - θ₀‖ := by rw [hκ]; ring
    have := abs_sub_le ((∑ i, F (θ n E) (E i)) / n) ((∑ i, F θ₀ (E i)) / n) cc
    linarith
  have hu : μ (S1 ∪ S2 ∪ S3 ∪ S4) ≤ μ S1 + μ S2 + μ S3 + μ S4 := by
    refine (measure_union_le _ _).trans ?_
    gcongr
    refine (measure_union_le _ _).trans ?_
    gcongr
    exact measure_union_le _ _
  have hn1 : (0 : ℝ) ≤ n := hn'.le
  have e4 : ((2 : ℝ) ^ c.p) ^ 2 = 4 ^ c.p := by
    rw [← pow_mul, mul_comm, pow_mul]
    norm_num
  rw [e4] at h2
  refine (measure_mono hsub).trans (hu.trans ?_)
  refine (add_le_add (add_le_add (add_le_add h1 h2) h3) h4).trans ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
  simp only [rLLN, hκ, hM]
  field_simp
  ring

end Rate

end TensorEngine.RatesGen
