/- e-free bounds for the Adam step from negative moments of its denominator (`claims/adam_sde.py`): with
   E[1/V^j] ≤ K (V = Σ c x²), E[x_k² ψ^j] ≤ √(3K) (ψ ≤ 1/√V, AM–GM, E x⁴ = 3), so J ≤ √(3K₁); at r = 0,
   Var Σ_t u_t = Σ_k E[x_k² B_k²] (sign flips), and E[x_k² B_k²] ≤ (Σ_t a_tk β_t)² whenever a_tk E[x_k² ψ_t²] ≤
   a_tk β_t² (weighted Cauchy–Schwarz (Σ a f)² ≤ (Σ a β)(Σ (a/β) f²) pathwise). -/
import TensorEngine.Proofs.AdamSde.Bounds
import TensorEngine.Proofs.AdamSde.ResponseUniform

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSde

variable {n : ℕ}

/-- E[x_k² ψ^j] ≤ √(3K) for c_k > 0 when E[1/V^j] ≤ K, V = Σ c x²: x_k² ψ^j ≤ x_k² V^{−j/2} (both 0 where
    V = 0, as then x_k = 0) and `amgm_mul` at l = √(K/3) with E x⁴ = 3. -/
lemma sq_mul_psi_pow_le {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) {e : ℝ} (he : 0 < e) {k : Fin n} (hk : 0 < c k)
    (j : ℕ) {K : ℝ} (hK : 0 < K)
    (hVi : Integrable (fun x : Fin n → ℝ => 1 / (∑ l, c l * x l ^ 2) ^ j) (γ n))
    (hVK : ∫ x, 1 / (∑ l, c l * x l ^ 2) ^ j ∂γ n ≤ K) :
    ∫ x, x k ^ 2 * psi c e (sqv x) ^ j ∂γ n ≤ Real.sqrt (3 * K) := by
  set l := Real.sqrt (K / 3)
  have hl : 0 < l := Real.sqrt_pos.2 (by positivity)
  have hl2 : l ^ 2 = K / 3 := Real.sq_sqrt (by positivity)
  set G : (Fin n → ℝ) → ℝ := fun x => (l * x k ^ 4 + 1 / (∑ i, c i * x i ^ 2) ^ j / l) / 2
  have hpt : ∀ x, x k ^ 2 * psi c e (sqv x) ^ j ≤ G x := fun x => by
    set V := ∑ i, c i * x i ^ 2
    have hV0 : 0 ≤ V := Finset.sum_nonneg fun i _ => mul_nonneg (hc0 i) (sq_nonneg _)
    have hψ : x k ^ 2 * psi c e (sqv x) ^ j ≤ x k ^ 2 * (1 / Real.sqrt V) ^ j := by
      rcases hV0.eq_or_lt with h | h
      · have hle : c k * x k ^ 2 ≤ V :=
          Finset.single_le_sum (f := fun i => c i * x i ^ 2) (fun i _ => mul_nonneg (hc0 i) (sq_nonneg _))
            (Finset.mem_univ k)
        have hx : x k ^ 2 = 0 := by nlinarith [sq_nonneg (x k), mul_nonneg hk.le (sq_nonneg (x k))]
        rw [hx, zero_mul, zero_mul]
      · have hp : psi c e (sqv x) ≤ 1 / Real.sqrt V := by
          unfold psi sqv
          exact one_div_le_one_div_of_le (Real.sqrt_pos.2 h) (le_add_of_nonneg_right he.le)
        gcongr
        exact (psi_pos c he _).le
    have hamgm := amgm_mul (m := x k ^ 2) (w := (1 / Real.sqrt V) ^ j) (A := x k ^ 4) hl (by ring_nf; rfl)
    have hw : ((1 / Real.sqrt V) ^ j) ^ 2 = 1 / V ^ j := by
      rw [← pow_mul, mul_comm j 2, pow_mul, div_pow, one_pow, Real.sq_sqrt hV0, one_div_pow]
    rw [abs_of_nonneg (sq_nonneg _), hw] at hamgm
    simp only [G]
    linarith
  have hx4 : Integrable (fun x : Fin n → ℝ => x k ^ 4) (γ n) := integrable_coord_pow k 4
  have hG : Integrable G (γ n) := ((hx4.const_mul l).add (hVi.div_const l)).div_const 2
  have hpm : Measurable fun x : Fin n → ℝ => psi c e (sqv x) ^ j :=
    ((measurable_psi c e).comp measurable_sqv).pow_const j
  calc ∫ x, x k ^ 2 * psi c e (sqv x) ^ j ∂γ n ≤ ∫ x, G x ∂γ n :=
        integral_mono (integrable_sq_mul_bdd k hpm (B := (1 / e) ^ j) fun x => by
          rw [abs_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (abs_psi_le c he _) j) hG hpt
    _ = (l * 3 + (∫ x, 1 / (∑ i, c i * x i ^ 2) ^ j ∂γ n) / l) / 2 := by
        simp only [G]
        rw [integral_div, integral_add (hx4.const_mul l) (hVi.div_const l), integral_const_mul, integral_div,
          integral_coord k (by fun_prop : Measurable fun y : ℝ => y ^ 4), moment4]
    _ ≤ (l * 3 + K / l) / 2 := by gcongr
    _ = 3 * l := by
        rw [show K = 3 * l ^ 2 by linarith]
        field_simp
        ring
    _ = Real.sqrt (3 * K) := by
        rw [show 3 * K = 3 ^ 2 * (K / 3) by ring, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]

section Rows

variable {K : ℕ} {a c : Fin K → Fin n → ℝ} {e : ℝ}

/-- E[x_k² B_k²] ≤ (Σ_t a_tk β_t)² for β_t > 0 with a_tk E[x_k² ψ_t²] ≤ a_tk β_t²: pathwise
    (Σ a f)² ≤ (Σ a β)(Σ (a/β) f²) (Cauchy–Schwarz with √(aβ) and √(a/β) f). -/
lemma coord_le_of_sq (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) (k : Fin n) {β : Fin K → ℝ} (hβ : ∀ t, 0 < β t)
    (hb : ∀ t, a t k * ∫ x, x k ^ 2 * psi (c t) e (sqv x) ^ 2 ∂γ n ≤ a t k * β t ^ 2) :
    ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n ≤ (∑ t, a t k * β t) ^ 2 := by
  set P := ∑ t, a t k * β t
  have hP : 0 ≤ P := Finset.sum_nonneg fun t _ => mul_nonneg (ha t k) (hβ t).le
  have hf : ∀ t, Integrable (fun x : Fin n → ℝ => x k ^ 2 * psi (c t) e (sqv x) ^ 2) (γ n) := fun t =>
    integrable_sq_mul_bdd k (((measurable_psi _ _).comp measurable_sqv).pow_const 2) (B := (1 / e) ^ 2) fun x => by
      rw [abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (abs_psi_le _ he _) 2
  have hpt : ∀ x : Fin n → ℝ, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ≤
      P * ∑ t, a t k / β t * (x k ^ 2 * psi (c t) e (sqv x) ^ 2) := fun x => by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun t => Real.sqrt (a t k * β t))
      (fun t => Real.sqrt (a t k / β t) * (x k * psi (c t) e (sqv x)))
    have h1 : ∀ t, Real.sqrt (a t k * β t) * (Real.sqrt (a t k / β t) * (x k * psi (c t) e (sqv x))) =
        x k * (a t k * psi (c t) e (sqv x)) := fun t => by
      rw [← mul_assoc, ← Real.sqrt_mul (mul_nonneg (ha t k) (hβ t).le),
        show a t k * β t * (a t k / β t) = a t k ^ 2 by have := (hβ t).ne'; field_simp,
        Real.sqrt_sq (ha t k)]
      ring
    have h2 : ∀ t, Real.sqrt (a t k * β t) ^ 2 = a t k * β t := fun t =>
      Real.sq_sqrt (mul_nonneg (ha t k) (hβ t).le)
    have h3 : ∀ t, (Real.sqrt (a t k / β t) * (x k * psi (c t) e (sqv x))) ^ 2 =
        a t k / β t * (x k ^ 2 * psi (c t) e (sqv x) ^ 2) := fun t => by
      rw [mul_pow, Real.sq_sqrt (div_nonneg (ha t k) (hβ t).le)]
      ring
    simp only [h1, h2, h3, ← Finset.mul_sum] at hcs
    calc x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) = (x k * coefB a c e k (sqv x)) ^ 2 := by ring
      _ ≤ _ := by simpa only [coefB] using hcs
  have hR : Integrable (fun x => P * ∑ t, a t k / β t * (x k ^ 2 * psi (c t) e (sqv x) ^ 2)) (γ n) :=
    (integrable_finsetSum _ fun t _ => (hf t).const_mul _).const_mul P
  calc _ ≤ ∫ x, P * ∑ t, a t k / β t * (x k ^ 2 * psi (c t) e (sqv x) ^ 2) ∂γ n :=
        integral_mono (integrable_coord_B ha he k) hR hpt
    _ = P * ∑ t, a t k / β t * ∫ x, x k ^ 2 * psi (c t) e (sqv x) ^ 2 ∂γ n := by
        rw [integral_const_mul, integral_finsetSum _ fun t _ => (hf t).const_mul _]
        simp_rw [integral_const_mul]
    _ ≤ P * ∑ t, a t k * β t := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) hP
        rw [div_mul_eq_mul_div, div_le_iff₀ (hβ t)]
        nlinarith [hb t]
    _ = P ^ 2 := by ring

/-- Σ_t u_t at r = 0 as Σ_k ξ_k B_k. -/
lemma steps_eq_coefB {Ω : Type*} (ξ : Fin n → Ω → ℝ) :
    (fun ω => ∑ t, (∑ k, a t k * ξ k ω) * (1 / (Real.sqrt (∑ k, c t k * ξ k ω ^ 2) + e))) =
      fun ω => ∑ k, ξ k ω * coefB a c e k (sqv fun j => ξ j ω) := by
  funext ω
  simp only [coefB, psi, sqv, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun t _ => by ring

/-- Σ_t u_t at r = 0 is in L²: each ξ_k is, and B_k ≤ Σ W/e. -/
lemma memLp_steps {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1))
    (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) :
    MemLp (fun ω => ∑ t, (∑ k, a t k * ξ k ω) * (1 / (Real.sqrt (∑ k, c t k * ξ k ω ^ 2) + e))) 2 := by
  have hX := hasLaw_vec hind hlaw
  rw [steps_eq_coefB ξ]
  refine memLp_finsetSum _ fun k _ => MemLp.of_le_mul (c := (∑ j, colW a j) / e)
    ((hlaw k).memLp (memLp_id_gaussianReal' 2 (by norm_num)))
    ((hlaw k).aemeasurable.mul (((measurable_coefB k).comp measurable_sqv).comp_aemeasurable
      hX.aemeasurable)).aestronglyMeasurable (ae_of_all _ fun ω => ?_)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right (abs_coefB_le ha he k _) (abs_nonneg _)

/-- Var Σ_t u_t at r = 0 is Σ_k E[x_k² B_k²]; Var Σ_t Σ_k a_tk ξ_k is Σ_k W_k² (sign flips kill the cross terms). -/
lemma variance_steps {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1))
    (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) :
    variance (fun ω => ∑ t, (∑ k, a t k * ξ k ω) * (1 / (Real.sqrt (∑ k, c t k * ξ k ω ^ 2) + e))) volume =
      ∑ k, ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n ∧
    variance (fun ω => ∑ t, ∑ k, a t k * ξ k ω) volume = ∑ k, colW a k ^ 2 := by
  have hX := hasLaw_vec hind hlaw
  have hvar : ∀ (β : Fin n → (Fin n → ℝ) → ℝ), (∀ k, Measurable (β k)) → ∀ Mb : ℝ, (∀ k y, |β k y| ≤ Mb) →
      variance (fun ω => ∑ k, ξ k ω * β k (sqv fun j => ξ j ω)) volume =
        ∑ k, ∫ x, x k ^ 2 * (β k (sqv x) * β k (sqv x)) ∂γ n := by
    intro β hβ Mb hMb
    have hF : Measurable fun x : Fin n → ℝ => ∑ k, x k * β k (sqv x) :=
      Finset.measurable_sum _ fun k _ => (measurable_pi_apply k).mul ((hβ k).comp measurable_sqv)
    have h0 : ∫ ω, ∑ k, ξ k ω * β k (sqv fun j => ξ j ω) = 0 := by
      rw [integral_vec hind hlaw hF]
      exact integral_odd_sum gauss_symm (by simpa using integrable_pow_gauss 1) β hβ hMb
    rw [variance_of_integral_eq_zero (X := fun ω => ∑ k, ξ k ω * β k (sqv fun j => ξ j ω))
      (hF.comp_aemeasurable hX.aemeasurable) h0,
      integral_vec hind hlaw (F := fun x => (∑ k, x k * β k (sqv x)) ^ 2) (hF.pow_const 2)]
    simp_rw [sq (∑ k, _ * _)]
    exact integral_odd_mul gauss_symm (integrable_pow_gauss 2) β β hβ hβ hMb hMb
  have hS := steps_eq_coefB (a := a) (c := c) (e := e) ξ
  have hM : (fun ω => ∑ t, ∑ k, a t k * ξ k ω) =
      fun ω => ∑ k, ξ k ω * (fun _ : Fin n → ℝ => colW a k) (sqv fun j => ξ j ω) := by
    funext ω
    simp only [colW, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun t _ => by ring
  have hbW : ∀ k (y : Fin n → ℝ), |(fun _ : Fin n → ℝ => colW a k) y| ≤ ∑ j, colW a j := fun k y => by
    rw [abs_of_nonneg (colW_nonneg ha k)]
    exact Finset.single_le_sum (fun j _ => colW_nonneg ha j) (Finset.mem_univ k)
  refine ⟨by rw [hS]; exact hvar _ (fun k => measurable_coefB k) _ (fun k y => abs_coefB_le ha he k y), ?_⟩
  rw [hM, hvar (fun k _ => colW a k) (fun k => measurable_const) _ hbW]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [integral_mul_const, integral_coord_sq]
  ring

end Rows

/-- Minkowski in ℓ²: √Σ(x + y)² ≤ √Σx² + √Σy². -/
lemma sqrt_sum_add_sq_le {ι : Type*} (s : Finset ι) (x y : ι → ℝ) :
    Real.sqrt (∑ i ∈ s, (x i + y i) ^ 2) ≤ Real.sqrt (∑ i ∈ s, x i ^ 2) + Real.sqrt (∑ i ∈ s, y i ^ 2) := by
  have hx := Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg (x i) : 0 ≤ ∑ i ∈ s, x i ^ 2)
  have hy := Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg (y i) : 0 ≤ ∑ i ∈ s, y i ^ 2)
  have hxy := Real.sum_mul_le_sqrt_mul_sqrt s x y
  rw [Real.sqrt_le_left (by positivity)]
  have : ∑ i ∈ s, (x i + y i) ^ 2 = ∑ i ∈ s, x i ^ 2 + 2 * ∑ i ∈ s, x i * y i + ∑ i ∈ s, y i ^ 2 := by
    simp only [add_sq, Finset.sum_add_distrib, Finset.mul_sum]
    ring_nf
  nlinarith

end TensorEngine.AdamSde
