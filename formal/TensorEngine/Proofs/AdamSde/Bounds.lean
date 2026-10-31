/- Moment bounds for the Adam step under iid N(0, 1) innovations (`claims/adam_sde.py`): the denominator's centred
   second moment E(Σ c (r + x)² − (1 + r²))² = (2 + 4r²) Σ c², the susceptibility bounds of one row
   (tangent-line Jensen from below, 1/e from above, √6 ρ / (e (1 + e)) concentration by AM–GM, and the e-free
   √(2/π) / √c_k from |x_k| ψ ≤ 1 / √c_k), and the bounds on E[x_k² B_k²] for the coefficient B_k = Σ_t a_tk ψ_t of x_k
   in a window sum Σ_t u_t (likewise e-free). -/
import TensorEngine.Proofs.AdamSde.Basic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSde

variable {n : ℕ}

/-! ### The denominator's second moment -/

/-- E(Σ c_k f(x_k))² = Σ c² E f² for a centred f of iid coordinates. -/
lemma integral_sum_sq (c : Fin n → ℝ) {f : ℝ → ℝ} (hf : Measurable f) (hf1 : Integrable f N1)
    (hf2 : Integrable (fun y => f y ^ 2) N1) (h0 : ∫ y, f y ∂N1 = 0) :
    ∫ x, (∑ k, c k * f (x k)) ^ 2 ∂γ n = (∑ k, c k ^ 2) * ∫ y, f y ^ 2 ∂N1 := by
  have hint : ∀ k l : Fin n, Integrable (fun x : Fin n → ℝ => f (x k) * f (x l)) (γ n) := fun k l => by
    by_cases hkl : k = l
    · subst hkl
      simpa [sq] using integrable_coord_comp k hf2
    · exact (((indep_coords (μ := N1)).indepFun hkl).comp hf hf).integrable_mul (integrable_coord_comp k hf1)
        (integrable_coord_comp l hf1)
  have hval : ∀ k l : Fin n, ∫ x, f (x k) * f (x l) ∂γ n = if k = l then ∫ y, f y ^ 2 ∂N1 else 0 :=
    fun k l => by
    by_cases hkl : k = l
    · subst hkl
      simp only [ite_true, ← sq]
      exact integral_coord k (hf.pow_const 2)
    · rw [ite_eq_right_iff.mpr (fun h => absurd h hkl)]
      have hi := (((indep_coords (μ := N1)).indepFun hkl).comp hf hf).integral_fun_mul_eq_mul_integral
        (hf.comp (measurable_pi_apply k)).aestronglyMeasurable (hf.comp (measurable_pi_apply l)).aestronglyMeasurable
      simp only [Function.comp_apply] at hi
      rw [hi, integral_coord k hf, h0, zero_mul]
  have hexp : ∀ x : Fin n → ℝ, (∑ k, c k * f (x k)) ^ 2 = ∑ k, ∑ l, c k * c l * (f (x k) * f (x l)) := by
    intro x
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
  simp_rw [hexp]
  rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun l _ => (hint k l).const_mul _]
  simp_rw [integral_finsetSum _ fun l _ => (hint _ l).const_mul _, integral_const_mul, hval]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp [sq]

lemma w_poly (r y : ℝ) :
    (r + y) ^ 2 - (1 + r ^ 2) = 0 * y ^ 4 + 0 * y ^ 3 + 1 * y ^ 2 + 2 * r * y + -1 := by
  ring

lemma w_sq_poly (r y : ℝ) : ((r + y) ^ 2 - (1 + r ^ 2)) ^ 2 =
    1 * y ^ 4 + 4 * r * y ^ 3 + (4 * r ^ 2 - 2) * y ^ 2 + (-4 * r) * y + 1 := by
  ring

/-- E(Σ c (r + x)² − (1 + r²))² = (2 + 4r²) Σ c² when Σ c = 1. -/
lemma integral_V_sq (c : Fin n → ℝ) (hc : ∑ k, c k = 1) (r : ℝ) :
    ∫ x, (∑ k, c k * (r + x k) ^ 2 - (1 + r ^ 2)) ^ 2 ∂γ n = (2 + 4 * r ^ 2) * ∑ k, c k ^ 2 := by
  set w : ℝ → ℝ := fun y => (r + y) ^ 2 - (1 + r ^ 2)
  have hV : ∀ x : Fin n → ℝ, ∑ k, c k * (r + x k) ^ 2 - (1 + r ^ 2) = ∑ k, c k * w (x k) := fun x => by
    simp only [w, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hc, one_mul]
  have hw1 : Integrable w N1 := by
    simp only [w]
    simp_rw [w_poly]
    exact integrable_poly _ _ _ _ _
  have hw2 : Integrable (fun y => w y ^ 2) N1 := by
    simp only [w]
    simp_rw [w_sq_poly]
    exact integrable_poly _ _ _ _ _
  have hw0 : ∫ y, w y ∂N1 = 0 := by
    simp only [w]
    simp_rw [w_poly]
    rw [integral_poly]
    ring
  have hw2v : ∫ y, w y ^ 2 ∂N1 = 2 + 4 * r ^ 2 := by
    simp only [w]
    simp_rw [w_sq_poly]
    rw [integral_poly]
    ring
  simp_rw [hV]
  rw [integral_sum_sq c (by fun_prop) hw1 hw2 hw0, hw2v, mul_comm]

lemma integral_V0_sq (c : Fin n → ℝ) (hc : ∑ k, c k = 1) :
    ∫ x, (∑ k, c k * x k ^ 2 - 1) ^ 2 ∂γ n = 2 * ∑ k, c k ^ 2 := by
  simpa using integral_V_sq c hc 0

lemma integrable_sq_mul_sq (k l : Fin n) : Integrable (fun x : Fin n → ℝ => x k ^ 2 * x l ^ 2) (γ n) := by
  refine Integrable.mono' ((integrable_coord_pow k 4).add (integrable_coord_pow l 4)) (by fun_prop) ?_
  refine Filter.Eventually.of_forall fun x => ?_
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  simp only [Pi.add_apply]
  nlinarith [sq_nonneg (x k ^ 2 - x l ^ 2)]

lemma integrable_V_sq (c : Fin n → ℝ) :
    Integrable (fun x : Fin n → ℝ => (∑ k, c k * x k ^ 2 - 1) ^ 2) (γ n) := by
  have hexp : ∀ x : Fin n → ℝ, (∑ k, c k * x k ^ 2 - 1) ^ 2 =
      ∑ k, ∑ l, c k * c l * (x k ^ 2 * x l ^ 2) - 2 * ∑ k, c k * x k ^ 2 + 1 := fun x => by
    rw [sub_sq, sq, Finset.sum_mul_sum]
    simp only [one_pow, mul_one]
    congr 2
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
  simp_rw [hexp]
  exact ((integrable_finsetSum _ fun k _ => integrable_finsetSum _ fun l _ =>
    (integrable_sq_mul_sq k l).const_mul _).sub ((integrable_finsetSum _ fun k _ =>
      (integrable_coord_pow k 2).const_mul _).const_mul 2)).add (integrable_const 1)

/-! ### One row's susceptibility -/

lemma moment22 (k l : Fin n) : ∫ x, x k ^ 2 * x l ^ 2 ∂γ n = if k = l then 3 else 1 := by
  by_cases hkl : k = l
  · subst hkl
    simp only [ite_true, ← pow_add]
    exact (integral_coord k (by fun_prop : Measurable fun y : ℝ => y ^ (2 + 2))).trans moment4
  · rw [ite_eq_right_iff.mpr (fun h => absurd h hkl)]
    have hm : Measurable fun y : ℝ => y ^ 2 := by fun_prop
    have hi := (((indep_coords (μ := N1)).indepFun hkl).comp hm hm).integral_fun_mul_eq_mul_integral
      (hm.comp (measurable_pi_apply k)).aestronglyMeasurable (hm.comp (measurable_pi_apply l)).aestronglyMeasurable
    simp only [Function.comp_apply] at hi
    rw [hi, integral_coord k hm, integral_coord l hm, moment2, one_mul]

/-- E[x_k² Σ c x²] = 1 + 2 c_k when Σ c = 1. -/
lemma integral_sq_mul_V (c : Fin n → ℝ) (hc : ∑ l, c l = 1) (k : Fin n) :
    ∫ x, x k ^ 2 * ∑ l, c l * x l ^ 2 ∂γ n = 1 + 2 * c k := by
  simp_rw [Finset.mul_sum]
  rw [integral_finsetSum _ fun l _ => by
    simpa [mul_left_comm] using (integrable_sq_mul_sq k l).const_mul (c l)]
  have h : ∀ l, ∫ x, x k ^ 2 * (c l * x l ^ 2) ∂γ n = c l * (if k = l then 3 else 1) := fun l => by
    rw [← moment22, ← integral_const_mul]
    congr 1
    funext x
    ring
  have h3 : ∀ l, c l * (if k = l then (3 : ℝ) else 1) = c l + (if k = l then 2 * c l else 0) := fun l => by
    split_ifs <;> ring
  simp_rw [h, h3]
  rw [Finset.sum_add_distrib, hc, Finset.sum_ite_eq]
  simp

/-- Tangent line of the convex s ↦ 1/(s + e) in the variable s², at s₀ > 0. -/
lemma tangent (e s s₀ : ℝ) (he : 0 < e) (hs : 0 ≤ s) (hs₀ : 0 < s₀) :
    1 / (s₀ + e) - (s ^ 2 - s₀ ^ 2) / (2 * s₀ * (s₀ + e) ^ 2) ≤ 1 / (s + e) := by
  rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_nonneg (sq_nonneg (s - s₀)) (by positivity : 0 ≤ 2 * s₀ + e + s),
    mul_pos hs₀ he, mul_pos (mul_pos hs₀ he) he, mul_pos (mul_pos hs₀ hs₀) he]

/-- |ψ(V) − ψ(1)| ≤ |V − 1| / (e (1 + e)) for V ≥ 0. -/
lemma psi_lip {e V : ℝ} (he : 0 < e) (hV : 0 ≤ V) :
    |1 / (Real.sqrt V + e) - 1 / (1 + e)| ≤ |V - 1| / (e * (1 + e)) := by
  set s := Real.sqrt V
  have hs : 0 ≤ s := Real.sqrt_nonneg V
  have hss : s ^ 2 = V := Real.sq_sqrt hV
  rw [div_sub_div _ _ (by positivity) (by positivity), abs_div,
    abs_of_pos (by positivity : 0 < (s + e) * (1 + e)), div_le_div_iff₀ (by positivity) (by positivity), ← hss]
  have h1 : |1 * (1 + e) - (s + e) * 1| = |1 - s| := by
    congr 1
    ring
  have h2 : |s ^ 2 - 1| = |1 - s| * (1 + s) := by
    rw [show s ^ 2 - 1 = -((1 - s) * (1 + s)) by ring, abs_neg, abs_mul, abs_of_pos (by linarith : 0 < 1 + s)]
  rw [h1, h2]
  have ha := abs_nonneg (1 - s)
  nlinarith [mul_nonneg ha (mul_nonneg hs (by positivity : 0 ≤ (1 + e) * e)),
    mul_nonneg ha (mul_nonneg hs (by positivity : (0 : ℝ) ≤ 1 + e)), mul_nonneg ha hs,
    mul_nonneg (mul_nonneg ha hs) (mul_nonneg hs (by positivity : (0 : ℝ) ≤ 1 + e))]

/-- The majorant of x_k² |V − 1| from AM–GM, (λ x_k⁴ + (V − 1)² / λ) / 2 at λ = √6 ρ / 3. -/
def amgmG (c : Fin n → ℝ) (k : Fin n) (x : Fin n → ℝ) : ℝ :=
  (Real.sqrt 6 * Real.sqrt (∑ l, c l ^ 2) / 3 * x k ^ 4 +
    (∑ l, c l * x l ^ 2 - 1) ^ 2 / (Real.sqrt 6 * Real.sqrt (∑ l, c l ^ 2) / 3)) / 2

/-- E[x_k² |V − 1|] ≤ E amgmG = √6 ρ (E x⁴ = 3, E (V − 1)² = 2 ρ²). -/
lemma amgm (c : Fin n → ℝ) (hc : ∑ k, c k = 1) (k : Fin n) :
    Integrable (amgmG c k) (γ n) ∧ (∀ x, x k ^ 2 * |∑ l, c l * x l ^ 2 - 1| ≤ amgmG c k x) ∧
      ∫ x, amgmG c k x ∂γ n = Real.sqrt 6 * Real.sqrt (∑ l, c l ^ 2) := by
  have hq2 : 0 < ∑ l, c l ^ 2 := by
    by_contra h
    push Not at h
    have hz : ∀ l, c l = 0 := fun l => by
      have h0 := (Finset.sum_eq_zero_iff_of_nonneg (fun l _ => sq_nonneg (c l))).mp
        (le_antisymm h (Finset.sum_nonneg fun l _ => sq_nonneg _)) l (Finset.mem_univ l)
      exact pow_eq_zero_iff (by norm_num) |>.mp h0
    simp [hz] at hc
  set q := Real.sqrt (∑ l, c l ^ 2)
  have hq : 0 < q := Real.sqrt_pos.mpr hq2
  have hqq : q ^ 2 = ∑ l, c l ^ 2 := Real.sq_sqrt hq2.le
  have h6 : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have h6p : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  set lam := Real.sqrt 6 * q / 3
  have hlam : 0 < lam := by positivity
  have hi4 := (integrable_coord_pow k 4).const_mul lam
  have hiV := (integrable_V_sq c).div_const lam
  refine ⟨(hi4.add hiV).div_const 2, fun x => ?_, ?_⟩
  · set D := ∑ l, c l * x l ^ 2 - 1
    show x k ^ 2 * |D| ≤ (lam * x k ^ 4 + D ^ 2 / lam) / 2
    rw [le_div_iff₀ two_pos, ← sub_nonneg]
    have h : lam * x k ^ 4 + D ^ 2 / lam - x k ^ 2 * |D| * 2 = (lam * x k ^ 2 - |D|) ^ 2 / lam := by
      field_simp
      linear_combination (-1 : ℝ) * sq_abs D
    rw [h]
    positivity
  · have hx4 : ∫ x, x k ^ 4 ∂γ n = 3 :=
      (integral_coord k (by fun_prop : Measurable fun y : ℝ => y ^ 4)).trans moment4
    simp only [amgmG]
    rw [integral_div, integral_add hi4 hiV, integral_const_mul, integral_div, integral_V0_sq c hc, hx4, ← hqq]
    simp only [lam]
    field_simp
    nlinarith [h6]

/-- I_k = E[x_k² ψ(V)] (V = Σ c x²): Jensen from below at E[x_k² V] = 1 + 2 c_k, 1/e from above, and
    |I_k − 1/(1 + e)| ≤ √6 ρ / (e (1 + e)). -/
lemma suscept_bounds (c : Fin n → ℝ) (hc0 : ∀ k, 0 ≤ c k) (hc : ∑ k, c k = 1) {e : ℝ} (he : 0 < e)
    (k : Fin n) :
    let I := ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) ∂γ n
    1 / (Real.sqrt (1 + 2 * c k) + e) ≤ I ∧ I ≤ 1 / e ∧
      |I - 1 / (1 + e)| ≤ Real.sqrt 6 * Real.sqrt (∑ l, c l ^ 2) / (e * (1 + e)) := by
  intro I
  set V : (Fin n → ℝ) → ℝ := fun x => ∑ l, c l * x l ^ 2
  have hV0 : ∀ x, 0 ≤ V x := fun x => Finset.sum_nonneg fun l _ => mul_nonneg (hc0 l) (sq_nonneg _)
  set ψ : (Fin n → ℝ) → ℝ := fun x => 1 / (Real.sqrt (V x) + e)
  have hψm : Measurable ψ := by fun_prop
  have hψb : ∀ x, |ψ x| ≤ 1 / e := fun x => by
    rw [abs_of_pos (by positivity)]
    exact one_div_le_one_div_of_le he (by linarith [Real.sqrt_nonneg (V x)])
  have hI : I = ∫ x, x k ^ 2 * ψ x ∂γ n := by
    simp only [I, ψ, V, div_eq_mul_inv, one_mul]
  have hint := integrable_sq_mul_bdd k hψm hψb
  refine ⟨?_, ?_, ?_⟩
  · set s₀ := Real.sqrt (1 + 2 * c k)
    have hs₀ : 0 < s₀ := Real.sqrt_pos.mpr (by linarith [hc0 k])
    have hs₀2 : s₀ ^ 2 = 1 + 2 * c k := Real.sq_sqrt (by linarith [hc0 k])
    set α := 1 / (s₀ + e)
    set β := 1 / (2 * s₀ * (s₀ + e) ^ 2)
    have hpt : ∀ x : Fin n → ℝ, α * x k ^ 2 - β * (x k ^ 2 * V x - s₀ ^ 2 * x k ^ 2) ≤ x k ^ 2 * ψ x :=
      fun x => by
      have ht := tangent e (Real.sqrt (V x)) s₀ he (Real.sqrt_nonneg _) hs₀
      rw [Real.sq_sqrt (hV0 x)] at ht
      have h : x k ^ 2 * (α - β * (V x - s₀ ^ 2)) ≤ x k ^ 2 * ψ x := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg (x k))
        simpa [α, β, ψ, div_eq_mul_inv, mul_comm, mul_assoc, mul_left_comm] using ht
      linarith [h]
    have hxV : Integrable (fun x : Fin n → ℝ => x k ^ 2 * V x) (γ n) := by
      simp only [V, Finset.mul_sum]
      exact integrable_finsetSum _ fun l _ => by
        simpa [mul_left_comm] using (integrable_sq_mul_sq k l).const_mul (c l)
    have hs2 : Integrable (fun x : Fin n → ℝ => s₀ ^ 2 * x k ^ 2) (γ n) :=
      (integrable_coord_pow k 2).const_mul _
    have hin : Integrable (fun x : Fin n → ℝ => x k ^ 2 * V x - s₀ ^ 2 * x k ^ 2) (γ n) := hxV.sub hs2
    have hmono : ∫ x, (α * x k ^ 2 - β * (x k ^ 2 * V x - s₀ ^ 2 * x k ^ 2)) ∂γ n ≤ ∫ x, x k ^ 2 * ψ x ∂γ n :=
      integral_mono (((integrable_coord_pow k 2).const_mul α).sub (hin.const_mul β)) hint hpt
    rw [integral_sub ((integrable_coord_pow k 2).const_mul α) (hin.const_mul β), integral_const_mul,
      integral_const_mul, integral_sub hxV hs2, integral_const_mul, integral_coord_sq,
      integral_sq_mul_V c hc k, hs₀2] at hmono
    rw [hI]
    simpa [α] using hmono
  · rw [hI]
    calc ∫ x, x k ^ 2 * ψ x ∂γ n ≤ ∫ x, x k ^ 2 * (1 / e) ∂γ n :=
          integral_mono hint ((integrable_coord_pow k 2).mul_const _) fun x =>
            mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hψb x)) (sq_nonneg _)
      _ = 1 / e := by rw [integral_mul_const, integral_coord_sq, one_mul]
  · have hdiff : I - 1 / (1 + e) = ∫ x, x k ^ 2 * (ψ x - 1 / (1 + e)) ∂γ n := by
      rw [hI]
      simp_rw [mul_sub]
      rw [integral_sub hint ((integrable_coord_pow k 2).mul_const _), integral_mul_const, integral_coord_sq,
        one_mul]
    obtain ⟨hG, hGp, hGi⟩ := amgm c hc k
    have hpt : ∀ x, ‖x k ^ 2 * (ψ x - 1 / (1 + e))‖ ≤ amgmG c k x / (e * (1 + e)) := fun x => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg _)]
      calc x k ^ 2 * |ψ x - 1 / (1 + e)| ≤ x k ^ 2 * (|V x - 1| / (e * (1 + e))) :=
            mul_le_mul_of_nonneg_left (psi_lip he (hV0 x)) (sq_nonneg _)
        _ = x k ^ 2 * |V x - 1| / (e * (1 + e)) := by ring
        _ ≤ amgmG c k x / (e * (1 + e)) := div_le_div_of_nonneg_right (hGp x) (by positivity)
    have hb := norm_integral_le_of_norm_le (hG.div_const _) (Filter.Eventually.of_forall hpt)
    rw [← hdiff, Real.norm_eq_abs, integral_div, hGi] at hb
    exact hb

/-- |x_k| ψ(Σ c x²) ≤ 1 / √c_k when c_k > 0, for every e > 0: √c_k |x_k| ≤ √(Σ c x²). -/
lemma abs_mul_psi_le (c : Fin n → ℝ) (hc0 : ∀ k, 0 ≤ c k) {e : ℝ} (he : 0 < e) {k : Fin n} (hk : 0 < c k)
    (x : Fin n → ℝ) : |x k| * psi c e (sqv x) ≤ 1 / Real.sqrt (c k) := by
  have hs : 0 < Real.sqrt (c k) := Real.sqrt_pos.mpr hk
  have hle : Real.sqrt (c k) * |x k| ≤ Real.sqrt (∑ l, c l * sqv x l) := by
    rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul hk.le]
    refine Real.sqrt_le_sqrt ?_
    exact Finset.single_le_sum (f := fun l => c l * sqv x l) (fun l _ => mul_nonneg (hc0 l) (sq_nonneg _))
      (Finset.mem_univ k)
  unfold psi
  rw [mul_one_div, div_le_div_iff₀ (by positivity) hs]
  nlinarith [Real.sqrt_nonneg (∑ l, c l * sqv x l)]

/-- I_k = E[x_k² ψ(V)] ≤ √(2/π) / √c_k for c_k > 0, whatever e > 0: x_k² ψ ≤ |x_k| / √c_k and E|x_k| = √(2/π). -/
lemma suscept_upper (c : Fin n → ℝ) (hc0 : ∀ k, 0 ≤ c k) {e : ℝ} (he : 0 < e) {k : Fin n} (hk : 0 < c k) :
    ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) ∂γ n ≤ Real.sqrt (2 / Real.pi) / Real.sqrt (c k) := by
  have hq : ∀ x : Fin n → ℝ, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) = x k ^ 2 * psi c e (sqv x) :=
    fun x => by
    simp only [psi, sqv]
    rw [mul_one_div]
  simp_rw [hq]
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  calc ∫ x, x k ^ 2 * psi c e (sqv x) ∂γ n ≤ ∫ x, |x k| / Real.sqrt (c k) ∂γ n :=
        integral_mono (integrable_sq_mul_bdd k ((measurable_psi c e).comp measurable_sqv)
          (fun x => abs_psi_le c he _)) ((integrable_coord_abs h1 k).div_const _) fun x => by
          calc x k ^ 2 * psi c e (sqv x) = |x k| * (|x k| * psi c e (sqv x)) := by
                rw [← mul_assoc, ← sq, sq_abs]
            _ ≤ |x k| * (1 / Real.sqrt (c k)) :=
                mul_le_mul_of_nonneg_left (abs_mul_psi_le c hc0 he hk x) (abs_nonneg _)
            _ = |x k| / Real.sqrt (c k) := mul_one_div _ _
    _ = Real.sqrt (2 / Real.pi) / Real.sqrt (c k) := by rw [integral_div, integral_abs_coord]

/-! ### A window of rows -/

section Rows

variable {K : ℕ} (a c : Fin K → Fin n → ℝ) (e : ℝ)

/-- B_k(y) = Σ_t a_tk ψ_t(y): the coefficient of x_k in Σ_t u_t. -/
def coefB (k : Fin n) (y : Fin n → ℝ) : ℝ := ∑ t, a t k * psi (c t) e y

/-- W_k = Σ_t a_tk. -/
def colW (k : Fin n) : ℝ := ∑ t, a t k

variable {a c e}

lemma coefB_nonneg (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) (k : Fin n) (y : Fin n → ℝ) :
    0 ≤ coefB a c e k y :=
  Finset.sum_nonneg fun t _ => mul_nonneg (ha t k) (psi_pos _ he _).le

lemma coefB_le (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) (k : Fin n) (y : Fin n → ℝ) :
    coefB a c e k y ≤ colW a k / e := by
  rw [colW, Finset.sum_div]
  exact Finset.sum_le_sum fun t _ => by
    rw [div_eq_mul_one_div]
    exact mul_le_mul_of_nonneg_left (psi_le _ he _) (ha t k)

lemma colW_nonneg (ha : ∀ t k, 0 ≤ a t k) (k : Fin n) : 0 ≤ colW a k :=
  Finset.sum_nonneg fun t _ => ha t k

lemma abs_coefB_le (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) (k : Fin n) (y : Fin n → ℝ) :
    |coefB a c e k y| ≤ (∑ j, colW a j) / e := by
  rw [abs_of_nonneg (coefB_nonneg ha he k y)]
  exact (coefB_le ha he k y).trans (div_le_div_of_nonneg_right
    (Finset.single_le_sum (fun j _ => colW_nonneg ha j) (Finset.mem_univ k)) he.le)

lemma measurable_coefB (k : Fin n) : Measurable (coefB a c e k) := by
  unfold coefB
  exact Finset.measurable_sum _ fun t _ => (measurable_psi _ _).const_mul _

lemma integrable_coord_B (ha : ∀ t k, 0 ≤ a t k) (he : 0 < e) (k : Fin n) :
    Integrable (fun x : Fin n → ℝ => x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x))) (γ n) := by
  have hBm : Measurable fun x : Fin n → ℝ => coefB a c e k (sqv x) := (measurable_coefB k).comp measurable_sqv
  exact integrable_sq_mul_bdd k (hBm.mul hBm) (B := (∑ j, colW a j) / e * ((∑ j, colW a j) / e)) fun x => by
    rw [abs_mul]
    have h := abs_coefB_le (c := c) ha he k (sqv x)
    exact mul_le_mul h h (abs_nonneg _) ((abs_nonneg _).trans h)

/-- T_k = E[x_k² B_k²] ≤ (Σ_t a_tk / √c_tk)², whatever e > 0: |x_k| B_k ≤ Σ_t a_tk / √c_tk pathwise. -/
lemma coord_upper (ha : ∀ t k, 0 ≤ a t k) (hc0 : ∀ t k, 0 ≤ c t k) (he : 0 < e)
    (hac : ∀ t k, c t k = 0 → a t k = 0) (k : Fin n) :
    ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n ≤ (∑ t, a t k / Real.sqrt (c t k)) ^ 2 := by
  set U := ∑ t, a t k / Real.sqrt (c t k)
  have hpt : ∀ x : Fin n → ℝ, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ≤ U ^ 2 := fun x => by
    have hB : |x k| * coefB a c e k (sqv x) ≤ U := by
      simp only [coefB, Finset.mul_sum, U]
      refine Finset.sum_le_sum fun t _ => ?_
      by_cases hct : c t k = 0
      · simp [hac t k hct, hct]
      · calc |x k| * (a t k * psi (c t) e (sqv x)) = a t k * (|x k| * psi (c t) e (sqv x)) := by ring
          _ ≤ a t k * (1 / Real.sqrt (c t k)) :=
              mul_le_mul_of_nonneg_left (abs_mul_psi_le (c t) (hc0 t) he
                (lt_of_le_of_ne (hc0 t k) (Ne.symm hct)) x) (ha t k)
          _ = a t k / Real.sqrt (c t k) := mul_one_div _ _
    have h0 : 0 ≤ |x k| * coefB a c e k (sqv x) := mul_nonneg (abs_nonneg _) (coefB_nonneg ha he k _)
    calc x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x))
        = (|x k| * coefB a c e k (sqv x)) ^ 2 := by rw [mul_pow, sq_abs]; ring
      _ ≤ U ^ 2 := pow_le_pow_left₀ h0 hB 2
  calc _ ≤ ∫ x, U ^ 2 ∂γ n := integral_mono (integrable_coord_B ha he k) (integrable_const _) hpt
    _ = U ^ 2 := by simp

/-- T_k = E[x_k² B_k²]: (E[x_k² B_k])² ≥ (Σ_t a_tk ψ(1 + 2 c_tk))² from below, W_k² / e² from above, and its
    distance to W_k² / (1 + e)². -/
lemma coord_bounds (ha : ∀ t k, 0 ≤ a t k) (hc0 : ∀ t k, 0 ≤ c t k) (hc : ∀ t, ∑ k, c t k = 1)
    (he : 0 < e) (k : Fin n) :
    let T := ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n
    (∑ t, a t k / (Real.sqrt (1 + 2 * c t k) + e)) ^ 2 ≤ T ∧ T ≤ colW a k ^ 2 / e ^ 2 ∧
      |T - colW a k ^ 2 / (1 + e) ^ 2|
        ≤ 2 * colW a k / (e ^ 2 * (1 + e)) * ∑ t, a t k * (Real.sqrt 6 * Real.sqrt (∑ l, c t l ^ 2)) := by
  intro T
  set B : (Fin n → ℝ) → ℝ := fun x => coefB a c e k (sqv x)
  set W := colW a k
  have hW := colW_nonneg ha k
  have hBm : Measurable B := (measurable_coefB k).comp measurable_sqv
  have hB0 : ∀ x, 0 ≤ B x := fun x => coefB_nonneg ha he k _
  have hBW : ∀ x, B x ≤ W / e := fun x => coefB_le ha he k _
  have hBB : ∀ x, |B x * B x| ≤ W / e * (W / e) := fun x => by
    rw [abs_of_nonneg (mul_nonneg (hB0 x) (hB0 x))]
    exact mul_le_mul (hBW x) (hBW x) (hB0 x) (by positivity)
  have hiT : Integrable (fun x : Fin n → ℝ => x k ^ 2 * (B x * B x)) (γ n) := integrable_coord_B ha he k
  have hT : T = ∫ x, x k ^ 2 * (B x * B x) ∂γ n := rfl
  refine ⟨?_, ?_, ?_⟩
  · have hpsi : ∀ t, Integrable (fun x : Fin n → ℝ => x k ^ 2 * psi (c t) e (sqv x)) (γ n) := fun t =>
      integrable_sq_mul_bdd k ((measurable_psi _ _).comp measurable_sqv) (fun x => abs_psi_le _ he _)
    set m := ∫ x, x k ^ 2 * B x ∂γ n
    have hm : m = ∑ t, a t k * ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c t l * x l ^ 2) + e) ∂γ n := by
      simp only [m, B, coefB, Finset.mul_sum]
      rw [integral_finsetSum _ fun t _ => by simpa [mul_left_comm] using (hpsi t).const_mul (a t k)]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [← integral_const_mul]
      congr 1
      funext x
      simp only [psi, sqv]
      ring
    have hL : ∑ t, a t k / (Real.sqrt (1 + 2 * c t k) + e) ≤ m := by
      rw [hm]
      exact Finset.sum_le_sum fun t _ => by
        rw [div_eq_mul_one_div]
        exact mul_le_mul_of_nonneg_left (suscept_bounds (c t) (hc0 t) (hc t) he k).1 (ha t k)
    have hL0 : 0 ≤ ∑ t, a t k / (Real.sqrt (1 + 2 * c t k) + e) :=
      Finset.sum_nonneg fun t _ => div_nonneg (ha t k) (by positivity)
    have hiB : Integrable (fun x : Fin n → ℝ => x k ^ 2 * B x) (γ n) :=
      integrable_sq_mul_bdd k hBm (fun x => by rw [abs_of_nonneg (hB0 x)]; exact hBW x)
    have hpt : ∀ x : Fin n → ℝ, 2 * m * (x k ^ 2 * B x) - m ^ 2 * x k ^ 2 ≤ x k ^ 2 * (B x * B x) :=
      fun x => by nlinarith [mul_nonneg (sq_nonneg (x k)) (sq_nonneg (B x - m))]
    have hmono : ∫ x, (2 * m * (x k ^ 2 * B x) - m ^ 2 * x k ^ 2) ∂γ n ≤ ∫ x, x k ^ 2 * (B x * B x) ∂γ n :=
      integral_mono ((hiB.const_mul _).sub ((integrable_coord_pow k 2).const_mul _)) hiT hpt
    rw [integral_sub (hiB.const_mul _) ((integrable_coord_pow k 2).const_mul _), integral_const_mul,
      integral_const_mul, integral_coord_sq] at hmono
    rw [hT]
    nlinarith [pow_le_pow_left₀ hL0 hL 2]
  · rw [hT]
    calc ∫ x, x k ^ 2 * (B x * B x) ∂γ n ≤ ∫ x, x k ^ 2 * (W / e * (W / e)) ∂γ n :=
          integral_mono hiT ((integrable_coord_pow k 2).mul_const _) fun x =>
            mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hBB x)) (sq_nonneg _)
      _ = W ^ 2 / e ^ 2 := by
          rw [integral_mul_const, integral_coord_sq]
          ring
  · set ψ1 := 1 / (1 + e)
    have hdiff : T - W ^ 2 / (1 + e) ^ 2 = ∫ x, x k ^ 2 * (B x * B x - (W * ψ1) ^ 2) ∂γ n := by
      simp_rw [mul_sub]
      rw [integral_sub hiT ((integrable_coord_pow k 2).mul_const _), integral_mul_const, integral_coord_sq,
        one_mul, hT]
      simp only [ψ1, mul_pow, div_pow, one_pow]
      ring
    have hG := fun t => amgm (c t) (hc t) k
    set C := 2 * W / (e ^ 2 * (1 + e))
    have hpt : ∀ x : Fin n → ℝ,
        ‖x k ^ 2 * (B x * B x - (W * ψ1) ^ 2)‖ ≤ C * ∑ t, a t k * amgmG (c t) k x := fun x => by
      have hdB : |B x - W * ψ1| ≤ ∑ t, a t k * (|∑ l, c t l * x l ^ 2 - 1| / (e * (1 + e))) := by
        have h : B x - W * ψ1 = ∑ t, a t k * (psi (c t) e (sqv x) - ψ1) := by
          simp only [B, coefB, W, colW, Finset.sum_mul, mul_sub, Finset.sum_sub_distrib]
        rw [h]
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ => ?_)
        rw [abs_mul, abs_of_nonneg (ha t k)]
        exact mul_le_mul_of_nonneg_left
          (psi_lip he (Finset.sum_nonneg fun l _ => mul_nonneg (hc0 t l) (sq_nonneg _))) (ha t k)
      have hsum : 0 ≤ B x + W * ψ1 := add_nonneg (hB0 x) (mul_nonneg hW (by positivity))
      have hsumle : B x + W * ψ1 ≤ 2 * W / e := by
        have h1 : W * ψ1 ≤ W / e := by
          simp only [ψ1]
          rw [mul_one_div]
          exact div_le_div_of_nonneg_left hW he (by linarith)
        have h2 : 2 * W / e = W / e + W / e := by ring
        linarith [hBW x]
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg _),
        show B x * B x - (W * ψ1) ^ 2 = (B x - W * ψ1) * (B x + W * ψ1) by ring, abs_mul,
        abs_of_nonneg hsum]
      calc x k ^ 2 * (|B x - W * ψ1| * (B x + W * ψ1))
          ≤ x k ^ 2 * ((∑ t, a t k * (|∑ l, c t l * x l ^ 2 - 1| / (e * (1 + e)))) * (2 * W / e)) :=
            mul_le_mul_of_nonneg_left (mul_le_mul hdB hsumle hsum
              (Finset.sum_nonneg fun t _ => mul_nonneg (ha t k) (by positivity))) (sq_nonneg _)
        _ = C * ∑ t, a t k * (x k ^ 2 * |∑ l, c t l * x l ^ 2 - 1|) := by
            simp only [C, Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun t _ => ?_
            field_simp
        _ ≤ C * ∑ t, a t k * amgmG (c t) k x :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ =>
              mul_le_mul_of_nonneg_left ((hG t).2.1 x) (ha t k)) (by positivity)
    have hint : Integrable (fun x => C * ∑ t, a t k * amgmG (c t) k x) (γ n) :=
      (integrable_finsetSum _ fun t _ => ((hG t).1.const_mul (a t k))).const_mul C
    have hb := norm_integral_le_of_norm_le hint (Filter.Eventually.of_forall hpt)
    rw [← hdiff, Real.norm_eq_abs, integral_const_mul,
      integral_finsetSum _ fun t _ => ((hG t).1.const_mul (a t k))] at hb
    simp_rw [integral_const_mul, (hG _).2.2] at hb
    exact hb

end Rows

end TensorEngine.AdamSde
