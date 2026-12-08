/- Moments of the operator norm of one matrix of independent entries from Golikov–Yang's class (`InClass m`, Setup
   2.6.4 of TP4b; Gaussian entries included): ‖W_w / √n‖_op is Õ(1), i.e. O(n^ε) in every Lq for every ε > 0
   (`opNorm_moments`). Truncating every entry at T = n^ε splits W into a centred bounded matrix, sub-Gaussian(T²) by
   Hoeffding, whose norm exceeds 8T with probability ≤ (81 e^(−8))^n (`opNorm_bad_le_subG`), the matrix of truncated
   means and the truncation remainder, the last two small in Frobenius norm by Markov at a high moment. -/
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecificLimits.Normed
import TensorEngine.Proofs.Programs.Univ.OpNorm

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ

/-- The l² operator norm of an n × n array. -/
def opNorm {n : ℕ} (A : Fin n → Fin n → ℝ) : ℝ := ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of A)‖

variable {n : ℕ}

theorem opNorm_le_of_opNormLe {A : Fin n → Fin n → ℝ} {C : ℝ} (hC : 0 ≤ C) (h : Stab.OpNormLe A C) :
    opNorm A ≤ C := by
  refine ContinuousLinearMap.opNorm_le_bound _ hC fun v => ?_
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq, ← Real.sqrt_sq hC, ← Real.sqrt_mul (sq_nonneg _)]
  refine Real.sqrt_le_sqrt ?_
  simpa [Matrix.mulVec, dotProduct, Real.norm_eq_abs, sq_abs] using h (WithLp.ofLp v)

/-- The operator norm is at most the ℓ¹ norm of the entries (through the Frobenius norm). -/
theorem opNorm_le_sum_abs (A : Fin n → Fin n → ℝ) : opNorm A ≤ ∑ i, ∑ j, |A i j| := by
  have hF : Stab.OpNormLe A (Real.sqrt (∑ i, ∑ j, A i j ^ 2)) := fun v => by
    rw [Real.sq_sqrt (by positivity), Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  refine (opNorm_le_of_opNormLe (Real.sqrt_nonneg _) hF).trans (Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩)
  calc
    _ = ∑ i, ∑ j, |A i j| ^ 2 := by simp_rw [sq_abs]
    _ ≤ ∑ i, (∑ j, |A i j|) ^ 2 :=
      Finset.sum_le_sum fun i _ => Finset.sum_sq_le_sq_sum_of_nonneg fun j _ => abs_nonneg _
    _ ≤ _ := Finset.sum_sq_le_sq_sum_of_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _

theorem opNorm_nonneg (A : Fin n → Fin n → ℝ) : 0 ≤ opNorm A := norm_nonneg _

/-- ‖A v‖² ≤ ‖A‖²_op ‖v‖². -/
theorem opNormLe_opNorm (A : Fin n → Fin n → ℝ) : Stab.OpNormLe A (opNorm A) := fun v => by
  have h := (Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of A)).le_opNorm (WithLp.toLp 2 v)
  change _ ≤ opNorm A * _ at h
  rw [Matrix.toEuclideanCLM_toLp, EuclideanSpace.norm_eq, EuclideanSpace.norm_eq,
    ← Real.sqrt_sq (opNorm_nonneg A), ← Real.sqrt_mul (sq_nonneg _), Real.sqrt_le_sqrt_iff (by positivity)] at h
  simpa [Matrix.mulVec, dotProduct, Real.norm_eq_abs, sq_abs, opNorm] using h

/-- Transposing keeps the operator norm. -/
theorem opNorm_transpose (A : Fin n → Fin n → ℝ) : opNorm (fun i j => A j i) = opNorm A := by
  have h : Matrix.of (fun i j => A j i) = star (Matrix.of A) := by
    ext i j
    simp [Matrix.star_apply]
  rw [opNorm, opNorm, h, map_star, ContinuousLinearMap.star_eq_adjoint, LinearIsometryEquiv.norm_map]

theorem opNorm_add_le (A B : Fin n → Fin n → ℝ) : opNorm (A + B) ≤ opNorm A + opNorm B := by
  unfold opNorm
  rw [show Matrix.of (A + B) = Matrix.of A + Matrix.of B from rfl, map_add]
  exact norm_add_le _ _

theorem continuous_opNorm : Continuous (opNorm (n := n)) :=
  continuous_norm.comp
    (Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ)).toAlgEquiv.toLinearMap.continuous_of_finiteDimensional

/-- Clamping to [−T, T]. -/
private def clamp (T x : ℝ) : ℝ := max (-T) (min x T)

private lemma abs_clamp_le {T : ℝ} (hT : 0 ≤ T) (x : ℝ) : |clamp T x| ≤ T :=
  abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_right _ _)⟩

private lemma continuous_clamp (T : ℝ) : Continuous (clamp T) := by
  unfold clamp
  fun_prop

/-- The truncation remainder is at most |x|^(r+1) / T^r. -/
private lemma abs_sub_clamp_le {T : ℝ} (hT : 0 < T) (r : ℕ) (x : ℝ) : |x - clamp T x| ≤ |x| ^ (r + 1) / T ^ r := by
  rcases le_or_gt |x| T with hx | hx
  · have : clamp T x = x := by
      unfold clamp
      rw [min_eq_left (abs_le.1 hx).2, max_eq_right (abs_le.1 hx).1]
    rw [this, sub_self, abs_zero]
    positivity
  have h₁ : |x - clamp T x| ≤ |x| := by
    unfold clamp
    rcases le_or_gt 0 x with h | h
    · rw [abs_of_nonneg h] at hx ⊢
      rw [min_eq_right hx.le, max_eq_right (by linarith), abs_of_nonneg (by linarith)]
      linarith
    · rw [abs_of_neg h] at hx ⊢
      rw [min_eq_left (by linarith), max_eq_left (by linarith), abs_of_nonpos (by linarith)]
      linarith
  refine h₁.trans ?_
  rw [le_div_iff₀ (pow_pos hT r)]
  calc |x| * T ^ r ≤ |x| * |x| ^ r := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hT.le hx.le r) (abs_nonneg x)
    _ = |x| ^ (r + 1) := by ring

variable {m : ℕ → ℝ}

/-- The mean of a truncated centred entry is at most m(r+1) / T^r. -/
private lemma abs_clampMean_le {ν : Measure ℝ} (hν : InClass m ν) {T : ℝ} (hT : 0 < T) (r : ℕ) :
    |∫ x, clamp T x ∂ν| ≤ m (r + 1) / T ^ r := by
  have := hν.prob
  have hcl : Integrable (clamp T) ν :=
    (integrable_const T).mono' (continuous_clamp T).aestronglyMeasurable (ae_of_all _ (abs_clamp_le hT.le))
  have hx : Integrable (fun x => x) ν := by
    exact ((hν.mom 1).1).mono' (by fun_prop : Measurable fun x : ℝ => x).aestronglyMeasurable
      (ae_of_all _ fun x => by simp)
  have hmom := hν.mom (r + 1)
  calc
    _ = |∫ x, (x - clamp T x) ∂ν| := by
      rw [integral_sub hx hcl, hν.mean, zero_sub, abs_neg]
    _ ≤ ∫ x, |x| ^ (r + 1) / T ^ r ∂ν :=
      (abs_integral_le_integral_abs).trans (integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _)
        (hmom.1.div_const _) (ae_of_all _ (abs_sub_clamp_le hT r)))
    _ ≤ _ := by
      rw [integral_div]
      exact div_le_div_of_nonneg_right hmom.2 (pow_nonneg hT.le r)

/-- Hoeffding: a truncated entry minus its mean is sub-Gaussian with parameter T². -/
private lemma clamp_subG {ν : Measure ℝ} [IsProbabilityMeasure ν] {T : ℝ} (hT : 0 ≤ T) :
    HasSubgaussianMGF id ((‖2 * T‖₊ / 2) ^ 2) (ν.map fun x => clamp T x - ∫ y, clamp T y ∂ν) := by
  set μ := ∫ y, clamp T y ∂ν
  have hf : Measurable fun x => clamp T x - μ := ((continuous_clamp T).sub continuous_const).measurable
  have hcl : Integrable (clamp T) ν :=
    (integrable_const T).mono' (continuous_clamp T).aestronglyMeasurable (ae_of_all _ (abs_clamp_le hT))
  have h := hasSubgaussianMGF_of_mem_Icc_of_integral_eq_zero (μ := ν.map fun x => clamp T x - μ) (X := id)
    (a := -T - μ) (b := T - μ) aemeasurable_id
    ((ae_map_iff hf.aemeasurable measurableSet_Icc).2 (ae_of_all _ fun x => by
      have := abs_le.1 (abs_clamp_le hT x)
      show -T - μ ≤ clamp T x - μ ∧ clamp T x - μ ≤ T - μ
      constructor <;> linarith))
    (by rw [integral_map hf.aemeasurable aestronglyMeasurable_id]; simp [integral_sub hcl (integrable_const μ), μ])
  rwa [show T - μ - (-T - μ) = 2 * T by ring] at h

/-- (E|x|^(rk))^(1/k) bounds the Lᵏ norm of |x|^r. -/
private lemma eLpNorm_abs_pow_le {ν : Measure ℝ} (hν : InClass m ν) (r k : ℕ) (hk : 0 < k) :
    eLpNorm (fun x => |x| ^ r) k ν ≤ ENNReal.ofReal (m (r * k) ^ (k : ℝ)⁻¹) := by
  have hk₀ : (k : ℝ≥0∞) ≠ 0 := by exact_mod_cast hk.ne'
  have hpow (x : ℝ) : ‖|x| ^ r‖ ^ (k : ℝ) = |x| ^ (r * k) := by
    rw [Real.rpow_natCast, Real.norm_of_nonneg (by positivity), pow_mul]
  have hmem : MemLp (fun x => |x| ^ r) k ν :=
    (integrable_norm_rpow_iff ((continuous_abs.pow r).aestronglyMeasurable) hk₀ (ENNReal.natCast_ne_top _)).1
      (by simpa only [Pi.pow_apply, ENNReal.toReal_natCast, hpow] using (hν.mom (r * k)).1)
  rw [hmem.eLpNorm_eq_integral_rpow_norm hk₀ (ENNReal.natCast_ne_top _)]
  simp only [ENNReal.toReal_natCast, hpow]
  exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow (integral_nonneg fun _ => by positivity) (hν.mom _).2
    (by positivity))

/-- ‖W_w / √n‖_op = Õ(1) for independent entries in a common `InClass m`: for every q ≥ 1 and ε > 0 its Lq norm is
    O(n^ε), uniformly in the entry laws and the number of matrices. -/
theorem opNorm_moments (m : ℕ → ℝ) {q ε : ℝ} (hq : 1 ≤ q) (hε : 0 < ε) :
    ∃ C : ℝ, ∀ {M n : ℕ}, 1 ≤ n → ∀ ν : Idx M n → Measure ℝ, (∀ e, InClass m (ν e)) → ∀ w : Fin M,
      eLpNorm (fun Ws => opNorm fun i j => blk Ws w i j / Real.sqrt n) (ENNReal.ofReal q) (prodLaw ν) ≤
        ENNReal.ofReal (C * (n : ℝ) ^ ε) := by
  obtain ⟨r, hr⟩ := exists_nat_ge (2 / ε)
  obtain ⟨k, hk⟩ := exists_nat_ge q
  have hk₀ : 0 < k := by exact_mod_cast zero_lt_one.trans_le (hq.trans hk)
  let ρ : ℝ := 81 * Real.exp (-8)
  have hρ₀ : 0 ≤ ρ := by positivity
  have hρ₁ : ρ < 1 := Stab.eighty_one_exp_lt_one
  -- n² ρ^(n/q) is bounded.
  obtain ⟨K, hK⟩ : ∃ K, ∀ n : ℕ, (n : ℝ) ^ 2 * (ρ ^ (1 / q)) ^ n ≤ K :=
    (tendsto_pow_const_mul_const_pow_of_abs_lt_one 2 (by
      rw [abs_of_nonneg (by positivity)]
      exact Real.rpow_lt_one hρ₀ hρ₁ (by positivity))).bddAbove_range.imp fun K hK n => hK ⟨n, rfl⟩
  let mk : ℝ := m ((r + 1) * k) ^ (k : ℝ)⁻¹
  refine ⟨8 + 2 * max K 0 + |m (r + 1)| + |mk|, fun {M n} hn ν hν w => ?_⟩
  have : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hsq : 1 ≤ Real.sqrt n := Real.one_le_sqrt.2 hn₁
  set T : ℝ := (n : ℝ) ^ ε with hTdef
  have hT : 0 < T := Real.rpow_pos_of_pos hn₀ ε
  have hT₁ : 1 ≤ T := Real.one_le_rpow hn₁ hε.le
  -- n² / T^r ≤ 1.
  have hTr : (n : ℝ) ^ 2 / T ^ r ≤ 1 := by
    have h2 : (2 : ℝ) ≤ ε * r := by
      have := (div_le_iff₀ hε).1 hr
      linarith
    refine (div_le_one (pow_pos hT r)).2 ?_
    calc (n : ℝ) ^ 2 = (n : ℝ) ^ (2 : ℝ) := by norm_cast
      _ ≤ (n : ℝ) ^ (ε * r) := Real.rpow_le_rpow_of_exponent_le hn₁ h2
      _ = T ^ r := by rw [Real.rpow_mul hn₀.le, Real.rpow_natCast]
  let μ (e : Idx M n) : ℝ := ∫ x, clamp T x ∂ν e
  have hμ (e : Idx M n) : |μ e| ≤ m (r + 1) / T ^ r := abs_clampMean_le (hν e) hT r
  have hμT (e : Idx M n) : |μ e| ≤ T := by
    have := (hν e).prob
    simpa using norm_integral_le_of_norm_le_const (μ := ν e) (ae_of_all _ fun x => (Real.norm_eq_abs _).trans_le
      (abs_clamp_le hT.le x))
  -- The centred truncated block and its bad event.
  let Y (Ws : Idx M n → ℝ) (i j : Fin n) : ℝ := (clamp T (Ws (w, i, j)) - μ (w, i, j)) / Real.sqrt n
  let B : Set (Idx M n → ℝ) := {Ws | 8 * T < opNorm (Y Ws)}
  have hYc : Continuous Y := continuous_pi fun i => continuous_pi fun j =>
    (((continuous_clamp T).comp (continuous_apply _)).sub continuous_const).div_const _
  have hBm : MeasurableSet B := measurableSet_lt measurable_const (continuous_opNorm.comp hYc).measurable
  have hB : prodLaw ν B ≤ ENNReal.ofReal (ρ ^ n) := by
    let f (e : Idx M n) (x : ℝ) : ℝ := clamp T x - μ e
    have hf (e : Idx M n) : Measurable (f e) := ((continuous_clamp T).sub continuous_const).measurable
    have hF : Measurable fun Ws : Idx M n → ℝ => fun e => f e (Ws e) := (continuous_pi fun e =>
      ((continuous_clamp T).sub continuous_const).comp (continuous_apply e)).measurable
    have hmap : (prodLaw ν).map (fun Ws e => f e (Ws e)) = prodLaw fun e => (ν e).map (f e) :=
      Measure.pi_map_pi fun e => (hf e).aemeasurable
    have hbad := opNorm_bad_le_subG (ν := fun e => (ν e).map (f e)) (fun e => clamp_subG hT.le) w
    have hsqrt : Real.sqrt (((‖2 * T‖₊ / 2) ^ 2 : NNReal) : ℝ) = T := by
      rw [NNReal.coe_pow, Real.sqrt_sq (by positivity), NNReal.coe_div, coe_nnnorm,
        Real.norm_of_nonneg (by positivity)]
      simp
    rw [hsqrt] at hbad
    have hsub : B ⊆ (fun Ws e => f e (Ws e)) ⁻¹'
        {W | ¬ Stab.OpNormLe (fun i j => blk W w i j / Real.sqrt n) (8 * T)} :=
      fun Ws hWs hle => (not_lt.2 (opNorm_le_of_opNormLe (by positivity) hle)) hWs
    calc
      prodLaw ν B ≤ _ := measure_mono hsub
      _ ≤ _ := Measure.le_map_apply hF.aemeasurable _
      _ = _ := by rw [hmap]
      _ ≤ _ := hbad
  -- Pointwise: ‖W/√n‖ ≤ 8T + 2Tn² 1_B + n² m(r+1)/T^r + Σ |W_ij|^(r+1)/T^r.
  let g₁ : (Idx M n → ℝ) → ℝ := fun _ => 8 * T
  let g₂ : (Idx M n → ℝ) → ℝ := B.indicator fun _ => 2 * T * (n : ℝ) ^ 2
  let g₃ : (Idx M n → ℝ) → ℝ := fun _ => (n : ℝ) ^ 2 * (m (r + 1) / T ^ r)
  let h (ij : Fin n × Fin n) (Ws : Idx M n → ℝ) : ℝ := (T ^ r)⁻¹ * |Ws (w, ij.1, ij.2)| ^ (r + 1)
  have hdiv (a : ℝ) : |a / Real.sqrt n| ≤ |a| := by
    rw [abs_div, abs_of_pos (by positivity : 0 < Real.sqrt n)]
    exact div_le_self (abs_nonneg a) hsq
  have hsum (c : ℝ) : ∑ _i : Fin n, ∑ _j : Fin n, c = (n : ℝ) ^ 2 * c := by
    simp [Finset.sum_const, sq, mul_assoc]
  have hpt (Ws : Idx M n → ℝ) : ‖opNorm fun i j => blk Ws w i j / Real.sqrt n‖ ≤
      g₁ Ws + g₂ Ws + g₃ Ws + ∑ ij, h ij Ws := by
    have hsplit : (fun i j => blk Ws w i j / Real.sqrt n) = Y Ws + (fun i j => μ (w, i, j) / Real.sqrt n) +
        fun i j => (Ws (w, i, j) - clamp T (Ws (w, i, j))) / Real.sqrt n := by
      funext i j
      simp only [Y, blk, Pi.add_apply]
      ring
    have hY : opNorm (Y Ws) ≤ g₁ Ws + g₂ Ws := by
      by_cases hWs : Ws ∈ B
      · refine (opNorm_le_sum_abs _).trans ?_
        simp only [g₁, g₂, Set.indicator_of_mem hWs]
        refine ((Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => (hdiv _).trans
          ((abs_sub _ _).trans (add_le_add (abs_clamp_le hT.le _) (hμT _)))).trans_eq (hsum _)).trans ?_
        nlinarith
      · simp only [g₁, g₂, Set.indicator_of_notMem hWs, add_zero]
        exact not_lt.1 hWs
    have hM : opNorm (fun i j => μ (w, i, j) / Real.sqrt n) ≤ g₃ Ws :=
      (opNorm_le_sum_abs _).trans ((Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
        (hdiv _).trans (hμ _)).trans_eq (hsum _))
    have hR : opNorm (fun i j => (Ws (w, i, j) - clamp T (Ws (w, i, j))) / Real.sqrt n) ≤ ∑ ij, h ij Ws := by
      refine (opNorm_le_sum_abs _).trans ?_
      rw [← Finset.univ_product_univ, Finset.sum_product]
      exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => (hdiv _).trans
        ((abs_sub_clamp_le hT r _).trans_eq (div_eq_inv_mul _ _))
    have h3a := opNorm_add_le (Y Ws + fun i j => μ (w, i, j) / Real.sqrt n)
      fun i j => (Ws (w, i, j) - clamp T (Ws (w, i, j))) / Real.sqrt n
    have h3b := opNorm_add_le (Y Ws) fun i j => μ (w, i, j) / Real.sqrt n
    rw [Real.norm_of_nonneg (opNorm_nonneg _), hsplit]
    linarith
  -- Lq norms of the four terms.
  have hq₀ : ENNReal.ofReal q ≠ 0 := (ENNReal.ofReal_pos.2 (by linarith)).ne'
  have hp1 : 1 ≤ ENNReal.ofReal q := by simpa using ENNReal.ofReal_le_ofReal hq
  have hqk : ENNReal.ofReal q ≤ k := by
    rw [← ENNReal.ofReal_natCast]
    exact ENNReal.ofReal_le_ofReal hk
  have hconst (c : ℝ) : eLpNorm (fun _ : Idx M n → ℝ => c) (ENNReal.ofReal q) (prodLaw ν) = ENNReal.ofReal |c| := by
    rw [eLpNorm_const' _ hq₀ ENNReal.ofReal_ne_top, measure_univ, ENNReal.one_rpow, mul_one,
      Real.enorm_eq_ofReal_abs]
  have hKp : 0 ≤ max K 0 := le_max_right K 0
  have e₁ : eLpNorm g₁ (ENNReal.ofReal q) (prodLaw ν) ≤ ENNReal.ofReal (8 * T) :=
    (hconst (8 * T)).trans_le (by rw [abs_of_pos (by positivity)])
  have e₂ : eLpNorm g₂ (ENNReal.ofReal q) (prodLaw ν) ≤ ENNReal.ofReal (2 * max K 0 * T) := by
    have hρn : (ρ ^ n) ^ (1 / q) = (ρ ^ (1 / q)) ^ n := by
      simp only [← Real.rpow_natCast]
      rw [← Real.rpow_mul hρ₀, ← Real.rpow_mul hρ₀, mul_comm]
    show eLpNorm (B.indicator fun _ => 2 * T * (n : ℝ) ^ 2) _ _ ≤ _
    rw [eLpNorm_indicator_const hBm.nullMeasurableSet hq₀ ENNReal.ofReal_ne_top,
      Real.enorm_eq_ofReal (by positivity), ENNReal.toReal_ofReal (by linarith)]
    calc
      _ ≤ ENNReal.ofReal (2 * T * (n : ℝ) ^ 2) * ENNReal.ofReal ((ρ ^ n) ^ (1 / q)) := by
        rw [← ENNReal.ofReal_rpow_of_nonneg (by positivity) (by positivity)]
        gcongr
      _ ≤ _ := by
        rw [← ENNReal.ofReal_mul (by positivity), hρn]
        refine ENNReal.ofReal_le_ofReal ?_
        have := mul_le_mul_of_nonneg_left ((hK n).trans (le_max_left K 0)) (by positivity : 0 ≤ 2 * T)
        linarith
  have e₃ : eLpNorm g₃ (ENNReal.ofReal q) (prodLaw ν) ≤ ENNReal.ofReal |m (r + 1)| := by
    refine (hconst ((n : ℝ) ^ 2 * (m (r + 1) / T ^ r))).trans_le (ENNReal.ofReal_le_ofReal ?_)
    rw [abs_mul, abs_div, abs_of_pos (by positivity : (0 : ℝ) < (n : ℝ) ^ 2), abs_of_pos (pow_pos hT r)]
    have := mul_le_mul_of_nonneg_right hTr (abs_nonneg (m (r + 1)))
    calc _ = (n : ℝ) ^ 2 / T ^ r * |m (r + 1)| := by ring
      _ ≤ _ := by linarith
  have e₄ (ij : Fin n × Fin n) : eLpNorm (h ij) (ENNReal.ofReal q) (prodLaw ν) ≤ ENNReal.ofReal ((T ^ r)⁻¹ * mk) := by
    have hg : AEStronglyMeasurable (fun x : ℝ => (T ^ r)⁻¹ * |x| ^ (r + 1)) (ν (w, ij.1, ij.2)) :=
      (continuous_const.mul (continuous_abs.pow _)).aestronglyMeasurable
    calc eLpNorm (h ij) (ENNReal.ofReal q) (prodLaw ν)
        = eLpNorm (fun x : ℝ => (T ^ r)⁻¹ * |x| ^ (r + 1)) (ENNReal.ofReal q) (ν (w, ij.1, ij.2)) :=
          eLpNorm_comp_measurePreserving hg (measurePreserving_eval (μ := ν) (w, ij.1, ij.2))
      _ ≤ eLpNorm (fun x : ℝ => (T ^ r)⁻¹ * |x| ^ (r + 1)) k (ν (w, ij.1, ij.2)) :=
          eLpNorm_le_eLpNorm_of_exponent_le hqk
      _ = ‖(T ^ r)⁻¹‖ₑ * eLpNorm (fun x : ℝ => |x| ^ (r + 1)) k (ν (w, ij.1, ij.2)) :=
          eLpNorm_const_smul ((T ^ r)⁻¹) (fun x : ℝ => |x| ^ (r + 1)) _ _
      _ ≤ ENNReal.ofReal (T ^ r)⁻¹ * ENNReal.ofReal mk := by
          rw [Real.enorm_eq_ofReal (by positivity)]
          gcongr
          exact eLpNorm_abs_pow_le (hν _) (r + 1) k hk₀
      _ = _ := (ENNReal.ofReal_mul (by positivity)).symm
  have e₄s : ∑ ij, eLpNorm (h ij) (ENNReal.ofReal q) (prodLaw ν) ≤ ENNReal.ofReal |mk| := by
    refine (Finset.sum_le_sum fun ij _ => e₄ ij).trans ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
      ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have hc : (Fintype.card (Fin n × Fin n) : ℝ) = (n : ℝ) ^ 2 := by simp [sq]
    have := mul_le_mul_of_nonneg_right hTr (abs_nonneg mk)
    have := mul_le_mul_of_nonneg_left (le_abs_self mk) (by positivity : 0 ≤ (n : ℝ) ^ 2 / T ^ r)
    calc _ = (n : ℝ) ^ 2 / T ^ r * mk := by rw [hc]; ring
      _ ≤ _ := by linarith
  have hFm : AEStronglyMeasurable (fun Ws : Idx M n → ℝ => opNorm fun i j => blk Ws w i j / Real.sqrt n)
      (prodLaw ν) :=
    (continuous_opNorm.comp (continuous_pi fun i => continuous_pi fun j =>
      (continuous_apply (w, i, j)).div_const _)).aestronglyMeasurable
  calc
    _ ≤ eLpNorm (g₁ + g₂ + g₃ + ∑ ij, h ij) (ENNReal.ofReal q) (prodLaw ν) :=
      eLpNorm_mono_real hFm fun Ws => (hpt Ws).trans_eq (by simp only [Pi.add_apply, Finset.sum_apply])
    _ ≤ eLpNorm g₁ (ENNReal.ofReal q) (prodLaw ν) + eLpNorm g₂ (ENNReal.ofReal q) (prodLaw ν) +
        eLpNorm g₃ (ENNReal.ofReal q) (prodLaw ν) + ∑ ij, eLpNorm (h ij) (ENNReal.ofReal q) (prodLaw ν) :=
      (eLpNorm_add_le hp1).trans (add_le_add ((eLpNorm_add_le hp1).trans
        (add_le_add (eLpNorm_add_le hp1) le_rfl)) (eLpNorm_sum_le hp1))
    _ ≤ ENNReal.ofReal (8 * T) + ENNReal.ofReal (2 * max K 0 * T) + ENNReal.ofReal |m (r + 1)| +
        ENNReal.ofReal |mk| := add_le_add (add_le_add (add_le_add e₁ e₂) e₃) e₄s
    _ ≤ _ := by
      rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity)
        (abs_nonneg _), ← ENNReal.ofReal_add (by positivity) (abs_nonneg _)]
      refine ENNReal.ofReal_le_ofReal ?_
      nlinarith [mul_nonneg (abs_nonneg (m (r + 1))) (sub_nonneg.2 hT₁), mul_nonneg (abs_nonneg mk)
        (sub_nonneg.2 hT₁)]

end TensorEngine.Programs.Univ
