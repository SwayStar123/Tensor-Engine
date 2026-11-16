/- Complete convergence of the executed empirical moments U_q = (1/n) Σ_i ‖g_i‖^q to E ‖Z‖^q (‖·‖ the sup norm on
   Fin K → ℝ) for every real q > 0 (P68 (39)–(41)), given bounded empirical moments: for q ≥ 1, ‖u‖^q is
   pseudo-Lipschitz (Bernoulli); for q < 1, it lies within η^q below the Lipschitz (‖u‖ + η)^q, both empirically and in
   the limit. -/
import TensorEngine.Proofs.ProgramsAS.Complete
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw stdPi integrable_stdPi_of_growth)
open Programs.GenX (gvarsT xM zG thetaStarG JointPL)
open Limits (PseudoLipschitz)
open Rate

section Rpow

variable {q x y : ℝ}

/-- Bernoulli for q ≥ 1: x^q − y^q ≤ q x^(q−1) (x − y) on 0 ≤ y ≤ x. -/
lemma rpow_sub_rpow_le_of_one_le (hq : 1 ≤ q) (hy : 0 ≤ y) (hyx : y ≤ x) :
    x ^ q - y ^ q ≤ q * x ^ (q - 1) * (x - y) := by
  rcases (hy.trans hyx).eq_or_lt with hx0 | hx0
  · obtain rfl : y = 0 := le_antisymm (hx0 ▸ hyx) hy
    simp [← hx0]
  set s := (y - x) / x
  have hxs : x * s = y - x := by
    simp only [s]
    field_simp
  have hs : -1 ≤ s := by
    rw [le_div_iff₀ hx0]
    linarith
  have hy' : y ^ q = x ^ q * (1 + s) ^ q := by
    rw [← Real.mul_rpow hx0.le (by linarith)]
    congr 1
    linarith
  have hxq : x ^ q = x ^ (q - 1) * x := by rw [← Real.rpow_add_one hx0.ne', sub_add_cancel]
  have hb := mul_le_mul_of_nonneg_left (one_add_mul_self_le_rpow_one_add hs hq) (Real.rpow_nonneg hx0.le q)
  rw [← hy'] at hb
  have e : x ^ q - x ^ q * (1 + q * s) = q * x ^ (q - 1) * (x - y) := by
    rw [hxq]
    linear_combination (-q * x ^ (q - 1)) * hxs
  linarith

/-- Concave Bernoulli for q ≤ 1 away from 0: x^q − y^q ≤ q η^(q−1) (x − y) on η ≤ y ≤ x. -/
lemma rpow_sub_rpow_le_of_le_one {η : ℝ} (hq0 : 0 ≤ q) (hq : q ≤ 1) (hη : 0 < η) (hy : η ≤ y) (hyx : y ≤ x) :
    x ^ q - y ^ q ≤ q * η ^ (q - 1) * (x - y) := by
  have hy0 : 0 < y := hη.trans_le hy
  set s := (x - y) / y
  have hys : y * s = x - y := by
    simp only [s]
    field_simp
  have hs : -1 ≤ s := by
    have : 0 ≤ s := div_nonneg (by linarith) hy0.le
    linarith
  have hx' : x ^ q = y ^ q * (1 + s) ^ q := by
    rw [← Real.mul_rpow hy0.le (by linarith)]
    congr 1
    linarith
  have hyq : y ^ q = y ^ (q - 1) * y := by rw [← Real.rpow_add_one hy0.ne', sub_add_cancel]
  have hb := mul_le_mul_of_nonneg_left (rpow_one_add_le_one_add_mul_self hs hq0 hq) (Real.rpow_nonneg hy0.le q)
  rw [← hx'] at hb
  have e : y ^ q * (1 + q * s) - y ^ q = q * y ^ (q - 1) * (x - y) := by
    rw [hyq]
    linear_combination (q * y ^ (q - 1)) * hys
  have hη' : y ^ (q - 1) ≤ η ^ (q - 1) := Real.rpow_le_rpow_of_nonpos hη hy (by linarith)
  have : q * y ^ (q - 1) * (x - y) ≤ q * η ^ (q - 1) * (x - y) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hη' hq0) (by linarith)
  linarith

variable {K : ℕ}

/-- ‖u‖^q is pseudo-Lipschitz for q ≥ 1. -/
lemma pl_normRpow (hq : 1 ≤ q) : PseudoLipschitz (fun u : Fin K → ℝ => ‖u‖ ^ q) q ⌈q⌉₊ := by
  intro u u'
  set S := 1 + ‖u‖ + ‖u'‖
  have hS : 1 ≤ S := by linarith [norm_nonneg u, norm_nonneg u']
  have hpow : ∀ z, 0 ≤ z → z ≤ S → z ^ (q - 1) ≤ S ^ ⌈q⌉₊ := fun z hz hzS => by
    refine (Real.rpow_le_rpow hz hzS (by linarith)).trans ?_
    rw [← Real.rpow_natCast]
    exact Real.rpow_le_rpow_of_exponent_le hS (by linarith [Nat.le_ceil q])
  have hd := abs_norm_sub_norm_le u u'
  have hq0 : 0 ≤ q := by linarith
  rcases le_total ‖u'‖ ‖u‖ with h | h
  · have h1 := rpow_sub_rpow_le_of_one_le hq (norm_nonneg u') h
    have h2 := hpow ‖u‖ (norm_nonneg u) (by linarith [norm_nonneg u'])
    rw [abs_of_nonneg (by linarith [Real.rpow_le_rpow (norm_nonneg u') h hq0])]
    refine h1.trans ?_
    rw [abs_of_nonneg (by linarith)] at hd
    exact mul_le_mul (mul_le_mul_of_nonneg_left h2 hq0) hd (by linarith) (by positivity)
  · have h1 := rpow_sub_rpow_le_of_one_le hq (norm_nonneg u) h
    have h2 := hpow ‖u'‖ (norm_nonneg u') (by linarith [norm_nonneg u])
    rw [abs_of_nonpos (by linarith [Real.rpow_le_rpow (norm_nonneg u) h hq0]), neg_sub]
    refine h1.trans ?_
    rw [abs_of_nonpos (by linarith), neg_sub] at hd
    exact mul_le_mul (mul_le_mul_of_nonneg_left h2 hq0) hd (by linarith) (by positivity)

/-- (‖u‖ + η)^q is Lipschitz for 0 ≤ q ≤ 1, η > 0. -/
lemma pl_smoothRpow {η : ℝ} (hq0 : 0 ≤ q) (hq : q ≤ 1) (hη : 0 < η) :
    PseudoLipschitz (fun u : Fin K → ℝ => (‖u‖ + η) ^ q) (q * η ^ (q - 1)) 0 := by
  intro u u'
  simp only [pow_zero, mul_one]
  have hd := abs_norm_sub_norm_le u u'
  have hL : 0 ≤ q * η ^ (q - 1) := by positivity
  rcases le_total ‖u'‖ ‖u‖ with h | h
  · have hle : ‖u'‖ + η ≤ ‖u‖ + η := by linarith
    have h1 := rpow_sub_rpow_le_of_le_one hq0 hq hη (by linarith [norm_nonneg u']) hle
    rw [abs_of_nonneg (by linarith [Real.rpow_le_rpow (by positivity) hle hq0])]
    rw [abs_of_nonneg (by linarith)] at hd
    refine h1.trans ?_
    rw [add_sub_add_right_eq_sub]
    exact mul_le_mul_of_nonneg_left hd hL
  · have hle : ‖u‖ + η ≤ ‖u'‖ + η := by linarith
    have h1 := rpow_sub_rpow_le_of_le_one hq0 hq hη (by linarith [norm_nonneg u]) hle
    rw [abs_of_nonpos (by linarith [Real.rpow_le_rpow (by positivity) hle hq0]), neg_sub]
    rw [abs_of_nonpos (by linarith), neg_sub] at hd
    refine h1.trans ?_
    rw [add_sub_add_right_eq_sub]
    exact mul_le_mul_of_nonneg_left hd hL

/-- (41): 0 ≤ (a + η)^q − a^q ≤ η^q for 0 ≤ q ≤ 1. -/
lemma smoothRpow_sub_mem {a η : ℝ} (ha : 0 ≤ a) (hη : 0 ≤ η) (hq0 : 0 ≤ q) (hq : q ≤ 1) :
    0 ≤ (a + η) ^ q - a ^ q ∧ (a + η) ^ q - a ^ q ≤ η ^ q :=
  ⟨sub_nonneg.2 (Real.rpow_le_rpow ha (by linarith) hq0), by linarith [Real.rpow_add_le_add_rpow ha hη hq0 hq]⟩

end Rpow

/-- (39)–(41) for an abstract array Ψ and limit row map Z: complete convergence of every pseudo-Lipschitz average
gives complete convergence of (1/n) Σ_i ‖Ψ_i‖^q for every real q > 0. -/
theorem cvI_normRpow {M K j : ℕ} {Ψ : ∀ n, (Idx M n → ℝ) → Fin n → Fin K → ℝ} {Z : (Fin j → ℝ) → Fin K → ℝ}
    (hZ : Continuous Z) (hint : ∀ f L p, PseudoLipschitz f L p → Integrable (fun ξ => f (Z ξ)) (stdPi j))
    (hc : ∀ f L p, PseudoLipschitz f L p →
      CvI InvSqRate (fun n => matsLaw M n) (fun n W => (∑ i, f (Ψ n W i)) / n) (∫ ξ, f (Z ξ) ∂(stdPi j)))
    {q : ℝ} (hq : 0 < q) :
    CvI InvSqRate (fun n => matsLaw M n) (fun n W => (∑ i, ‖Ψ n W i‖ ^ q) / n) (∫ ξ, ‖Z ξ‖ ^ q ∂(stdPi j)) := by
  rcases le_or_gt 1 q with h1 | h1
  · exact hc (fun u => ‖u‖ ^ q) q ⌈q⌉₊ (pl_normRpow h1)
  intro ε hε
  obtain ⟨η, hη, hηq⟩ : ∃ η : ℝ, 0 < η ∧ η ^ q = ε / 4 :=
    ⟨(ε / 4) ^ q⁻¹, Real.rpow_pos_of_pos (by positivity) _, Real.rpow_inv_rpow (by positivity) hq.ne'⟩
  have hfpl := pl_smoothRpow (K := K) hq.le h1.le hη
  have hsm : ∀ u : Fin K → ℝ, 0 ≤ (‖u‖ + η) ^ q - ‖u‖ ^ q ∧ (‖u‖ + η) ^ q - ‖u‖ ^ q ≤ ε / 4 := fun u =>
    hηq ▸ smoothRpow_sub_mem (norm_nonneg u) hη.le hq.le h1.le
  -- the limit: both are integrable and differ by at most η^q
  have hif := hint (fun u => (‖u‖ + η) ^ q) _ _ hfpl
  have hin : Integrable (fun ξ => ‖Z ξ‖ ^ q) (stdPi j) := by
    refine hif.mono ((continuous_norm.comp hZ).rpow_const fun _ => Or.inr hq.le).aestronglyMeasurable
      (Eventually.of_forall fun ξ => ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg (norm_nonneg _) _),
      abs_of_nonneg (Real.rpow_nonneg (by positivity) _)]
    linarith [(hsm (Z ξ)).1]
  have hlim : |∫ ξ, (‖Z ξ‖ + η) ^ q ∂(stdPi j) - ∫ ξ, ‖Z ξ‖ ^ q ∂(stdPi j)| ≤ ε / 4 := by
    rw [← integral_sub hif hin, abs_of_nonneg (integral_nonneg fun ξ => (hsm (Z ξ)).1)]
    refine (integral_mono (hif.sub hin) (integrable_const (ε / 4)) fun ξ => (hsm (Z ξ)).2).trans ?_
    simp
  -- the empirical side
  have havg : ∀ {n : ℕ} (W : Idx M n → ℝ),
      |(∑ i, (‖Ψ n W i‖ + η) ^ q) / n - (∑ i, ‖Ψ n W i‖ ^ q) / n| ≤ ε / 4 := fun {n} W => by
    rw [← sub_div, ← sum_sub_distrib]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
      positivity
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    rw [abs_of_nonneg (div_nonneg (sum_nonneg fun i _ => (hsm _).1) hn'.le), div_le_iff₀ hn']
    refine (sum_le_sum fun i _ => (hsm (Ψ n W i)).2).trans (le_of_eq ?_)
    simp [mul_comm]
  refine rateIdeal_invSqRate.mono (fun n => measure_mono fun W hW => ?_)
    (hc (fun u => (‖u‖ + η) ^ q) _ 0 hfpl (ε / 2) (half_pos hε))
  simp only [Set.mem_ofPred_eq] at hW ⊢
  have h1 := havg W
  have h2 := abs_sub_le ((∑ i, ‖Ψ n W i‖ ^ q) / n) ((∑ i, (‖Ψ n W i‖ + η) ^ q) / n)
    (∫ ξ, (‖Z ξ‖ + η) ^ q ∂(stdPi j))
  have h3 := abs_sub_le ((∑ i, ‖Ψ n W i‖ ^ q) / n) (∫ ξ, (‖Z ξ‖ + η) ^ q ∂(stdPi j)) (∫ ξ, ‖Z ξ‖ ^ q ∂(stdPi j))
  rw [abs_sub_comm] at h1
  linarith

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **Complete convergence of the executed empirical moments** (P68 (39)): for every real q > 0, given bounded
empirical moments, (1/n) Σ_i ‖g_i‖^q → E ‖Z‖^q with bad events O(n⁻²) (‖·‖ the sup norm on Fin K → ℝ). -/
theorem normRpow_complete (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hB : Programs.NoRank.MomBdd (fun n Ws => gvarsT mat tr (xM σ φ ψ) n K Ws)) {q : ℝ} (hq : 0 < q) :
    CvI InvSqRate (fun n => matsLaw M n) (fun n Ws => (∑ i, ‖gvarsT mat tr (xM σ φ ψ) n K Ws i‖ ^ q) / n)
      (∫ ξ, ‖zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ‖ ^ q ∂(stdPi K)) :=
  cvI_normRpow (Programs.GenX.continuous_zGM mat tr σ hφ _) (fun _ _ _ hf => by
      obtain ⟨L, p, hfZ⟩ := (Programs.GenX.locPL_comp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K K) hf).pl_at
      exact integrable_stdPi_of_growth hfZ.continuous.aestronglyMeasurable hfZ.growth)
    (master_complete_of_momBdd mat tr σ φ ψ hφ hψ K hB).1 hq

end TensorEngine.ProgramsAS
