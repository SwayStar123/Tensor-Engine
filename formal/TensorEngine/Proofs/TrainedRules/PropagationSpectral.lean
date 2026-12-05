/- A fourth-moment envelope for arbitrary inputs to a rectangular Gaussian matrix.
   Write d = m + p and sum discounted MGFs over a pair of 1 / 8-nets. Their size ≤ 17^d
   is offset by exp(-4d), so the sum has mean ≤ 1. Its fourth root (after adding 1)
   bounds every probe in units of 3√d, with no truncation or independence of the input. -/
import TensorEngine.Proofs.Composition3.RectOpNorm

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Comp3

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {m p : ℕ}

/-- Gaussian MGF for a bilinear probe with deterministic unit-ball factors. -/
private lemma net_mgf (Z : Fin p → Fin m → Ω → ℝ)
    (hind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2))
    (hlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) (u : Fin p → ℝ) (v : Fin m → ℝ)
    (huv : (∑ i, u i ^ 2) * (∑ j, v j ^ 2) ≤ 1) (s : ℝ) :
    let X := fun ω => ∑ i, ∑ j, u i * Z i j ω * v j
    Integrable (fun ω => Real.exp (s * X ω)) ∧ mgf X volume s ≤ Real.exp (s ^ 2 / 2) := by
  let c : Fin p × Fin m → ℝ := fun q => u q.1 * v q.2
  let A := fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω
  have hm (q : Fin p × Fin m) : AEMeasurable (fun ω => A ω q) := (hlaw q.1 q.2).aemeasurable
  have hA : HasLaw A (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) := by
    refine ⟨AEMeasurable.of_eval hm, ((iIndepFun_iff_map_fun_eq_pi_map
      (f := fun q : Fin p × Fin m => Z q.1 q.2) hm).mp hind).trans ?_⟩
    congr 1
    funext q
    exact (hlaw q.1 q.2).map_eq
  have hc : HasLaw (fun w : Fin p × Fin m → ℝ => ∑ q, w q * c q)
      (gaussianReal 0 (∑ q, c q ^ 2).toNNReal) (Measure.pi fun _ => gaussianReal 0 1) :=
    ⟨(show Measurable _ by fun_prop).aemeasurable, Programs.Stab.map_sum_gaussian c⟩
  have h := hc.fun_comp hA
  have hX : HasLaw (fun ω => ∑ i, ∑ j, u i * Z i j ω * v j)
      (gaussianReal 0 (∑ q, c q ^ 2).toNNReal) := by
    refine h.congr (Filter.Eventually.of_forall fun ω => ?_)
    dsimp only
    rw [Fintype.sum_prod_type]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by dsimp [c, A]; ring
  have hvar : ∑ q, c q ^ 2 ≤ 1 := by
    simpa [c, Fintype.sum_prod_type, Finset.sum_mul_sum, mul_pow] using huv
  constructor
  · exact mgf_pos_iff.mp (by rw [mgf_gaussianReal hX]; positivity)
  · rw [mgf_gaussianReal hX, Real.coe_toNNReal _ (by positivity)]
    apply Real.exp_le_exp.mpr
    nlinarith [mul_le_mul_of_nonneg_right hvar (sq_nonneg s)]

/-- Above the threshold 3a, the fourth power is bounded by an exponential tilted at 2a. -/
private lemma net_threshold {a y H : ℝ} (ha : 0 < a) (ha2 : 1 ≤ a ^ 2) (hH : 1 ≤ H)
    (he : Real.exp (2 * a * y - 6 * a ^ 2) ≤ H) : y ≤ 3 * a * Real.sqrt (Real.sqrt H) := by
  have hh : 1 ≤ Real.sqrt (Real.sqrt H) := by
    simpa using Real.sqrt_le_sqrt (Real.sqrt_le_sqrt hH)
  by_cases hy : y ≤ 3 * a
  · exact hy.trans (le_mul_of_one_le_right (by positivity) hh)
  let t := (2 * a * y - 6 * a ^ 2) / 4
  have hy' : y ≤ 3 * a * Real.exp t := by
    have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp t) (show 0 ≤ 3 * a by positivity)
    dsimp [t] at h
    nlinarith [mul_nonneg (show 0 ≤ y - 3 * a by linarith) (show 0 ≤ 3 * a ^ 2 - 2 by linarith)]
  suffices hh' : Real.exp t ≤ Real.sqrt (Real.sqrt H) from
    hy'.trans (mul_le_mul_of_nonneg_left hh' (by positivity))
  apply Real.le_sqrt_of_sq_le
  apply Real.le_sqrt_of_sq_le
  rw [← pow_mul, ← Real.exp_nat_mul]
  convert he using 2
  dsimp [t]
  ring

/-- A random factor bounding the squared norm gain simultaneously on all vectors. -/
theorem gaussian_sq_envelope (hm : 0 < m) (hp : 0 < p) (Z : Fin p → Fin m → Ω → ℝ)
    (hind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2))
    (hlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) :
    ∃ G : Ω → ℝ, MemLp G 2 ∧ (∫ ω, G ω ^ 2) ≤ 1156 * ((m : ℝ) + p) ^ 2 ∧
      ∀ ω (u : Fin m → ℝ), ∑ i, (∑ j, Z i j ω * u j) ^ 2 ≤ G ω * ∑ j, u j ^ 2 := by
  classical
  obtain ⟨Np, hNp, hcp, hnp⟩ := Programs.Stab.exists_net (n := p) (by norm_num : (0 : ℝ) < 1 / 8)
  obtain ⟨Nm, hNm, hcm, hnm⟩ := Programs.Stab.exists_net (n := m) (by norm_num : (0 : ℝ) < 1 / 8)
  let d : ℝ := m + (p : ℝ)
  let a := Real.sqrt d
  have hd : 1 ≤ d := by dsimp [d]; exact_mod_cast (show 1 ≤ m + p by omega)
  have ha : 0 < a := Real.sqrt_pos.mpr (by linarith)
  have ha2 : a ^ 2 = d := Real.sq_sqrt (by linarith)
  let Q := Np ×ˢ Nm
  let Y (q : EuclideanSpace ℝ (Fin p) × EuclideanSpace ℝ (Fin m)) (ω : Ω) :=
    ∑ i, ∑ j, q.1 i * Z i j ω * q.2 j
  let X := fun q ω => Real.exp (-(6 * d)) * Real.exp ((2 * a) * Y q ω)
  let H := fun ω => 1 + ∑ q ∈ Q, X q ω
  have hX0 q ω : 0 ≤ X q ω := by dsimp [X]; positivity
  have hH ω : 1 ≤ H ω := le_add_of_nonneg_right (sum_nonneg fun q _ => hX0 q ω)
  have normsq {n} (x : EuclideanSpace ℝ (Fin n)) (hx : ‖x‖ ≤ 1) : ∑ i, x i ^ 2 ≤ 1 := by
    rw [← EuclideanSpace.real_norm_sq_eq]
    nlinarith [norm_nonneg x]
  have hX q (hq : q ∈ Q) : Integrable (X q) ∧ (∫ ω, X q ω) ≤ Real.exp (-(4 * d)) := by
    obtain ⟨hu, hv⟩ := mem_product.mp hq
    have hvar := mul_le_mul (normsq _ (hNp _ hu)) (normsq _ (hNm _ hv))
      (sum_nonneg fun _ _ => sq_nonneg _) zero_le_one
    obtain ⟨hi, he⟩ := net_mgf Z hind hlaw _ _ (by simpa using hvar) (2 * a)
    refine ⟨hi.const_mul _, ?_⟩
    change (∫ ω, Real.exp (-(6 * d)) * Real.exp ((2 * a) * Y q ω)) ≤ _
    rw [integral_const_mul]
    refine (mul_le_mul_of_nonneg_left he (Real.exp_pos _).le).trans (le_of_eq ?_)
    rw [← Real.exp_add]
    congr 1
    nlinarith
  have hex : (17 : ℝ) ≤ Real.exp 4 := by
    have hh := Real.quadratic_le_exp_of_nonneg (show (0 : ℝ) ≤ 2 by norm_num)
    rw [show (4 : ℝ) = 2 + 2 by norm_num, Real.exp_add]
    nlinarith
  have hcard : (Q.card : ℝ) ≤ Real.exp (4 * d) := by
    norm_num at hnp hnm
    calc (Q.card : ℝ) = Np.card * (Nm.card : ℝ) := by simp [Q]
      _ ≤ (17 : ℝ) ^ p * 17 ^ m := mul_le_mul hnp hnm (by positivity) (by positivity)
      _ = 17 ^ (p + m) := (pow_add _ _ _).symm
      _ ≤ (Real.exp 4) ^ (p + m) := by gcongr
      _ = _ := by rw [← Real.exp_nat_mul]; congr 1; dsimp [d]; push_cast; ring
  have hHi : Integrable H := (integrable_const 1).add (integrable_finsetSum _ fun q hq => (hX q hq).1)
  have hHE : (∫ ω, H ω) ≤ 2 := by
    simp only [H, integral_add (integrable_const _) (integrable_finsetSum _ fun q hq => (hX q hq).1),
      integral_const, probReal_univ, smul_eq_mul, one_mul, integral_finsetSum _ fun q hq => (hX q hq).1]
    have hs := sum_le_sum fun q hq => (hX q hq).2
    rw [sum_const, nsmul_eq_mul] at hs
    have hh := mul_le_mul_of_nonneg_right hcard (Real.exp_pos (-(4 * d))).le
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at hh
    linarith
  let G := fun ω => (16 * d) * Real.sqrt (H ω)
  have hG ω : G ω ^ 2 = (16 * d) ^ 2 * H ω := by
    dsimp only [G]
    rw [mul_pow, Real.sq_sqrt (by linarith [hH ω])]
  have hGm : AEStronglyMeasurable G :=
    ((Real.continuous_sqrt.measurable.comp_aemeasurable hHi.aemeasurable).aestronglyMeasurable).const_mul _
  refine ⟨G, (memLp_two_iff_integrable_sq hGm).mpr ?_, ?_, ?_⟩
  · simpa only [hG] using hHi.const_mul ((16 * d) ^ 2)
  · simp_rw [hG]
    rw [integral_const_mul]
    change _ ≤ 1156 * d ^ 2
    nlinarith [mul_le_mul_of_nonneg_left hHE (sq_nonneg (16 * d)), sq_nonneg d]
  · intro ω u
    let r := Real.sqrt (Real.sqrt (H ω))
    have ht (x) (hx : x ∈ Np) (v) (hv : v ∈ Nm) : Y (x, v) ω ≤ 3 * a * r := by
      apply net_threshold ha (ha2 ▸ hd) (hH ω)
      have hq : (x, v) ∈ Q := mem_product.mpr ⟨hx, hv⟩
      have h := single_le_sum (f := fun q => X q ω) (fun q _ => hX0 q ω) hq
      change X (x, v) ω ≤ ∑ q ∈ Q, X q ω at h
      rw [show 2 * a * Y (x, v) ω - 6 * a ^ 2 = -(6 * d) + (2 * a) * Y (x, v) ω by rw [ha2]; ring, Real.exp_add]
      exact h.trans (le_add_of_nonneg_left zero_le_one)
    have h := rect_opNorm_of_net (fun i j => Z i j ω) (ε := 1 / 8) (t := 3 * a * r) (by norm_num) (by norm_num)
      (by dsimp [r]; positivity) Np hNp hcp Nm hcm ht u
    convert h using 2
    dsimp [G]
    have hr : r ^ 2 = Real.sqrt (H ω) := Real.sq_sqrt (Real.sqrt_nonneg _)
    rw [show (3 * a * r / (1 - 2 * (1 / 8))) ^ 2 = 16 * a ^ 2 * r ^ 2 by ring, ha2, hr]

end TensorEngine.Comp3
