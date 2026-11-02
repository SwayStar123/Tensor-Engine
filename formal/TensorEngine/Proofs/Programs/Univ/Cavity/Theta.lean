/- Cavity coordinate moments (task 41, C1), the operator-norm bound with all moments. `Theta C₀ n W` is a measurable
   random variable that bounds the operator norm of every block of W / √n (it is C₀ ≥ 8 √c on the good event, where
   the blocks are bounded by C₀, and C₀ + 1 + Σ_e W_e² otherwise, a Frobenius bound), and for iid sub-Gaussian
   entries every power of it has an expectation bounded uniformly in n: the bad event has probability ≤ M (81 e^(-8))^n
   (`opNorm_bad_le_subG`), while on it Theta is polynomial in the entries. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.Programs.Univ.Cavity.Defs
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Univ.OpNorm

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- Every block of the family, scaled by 1/√n, has operator norm at most C₀. -/
def Good (M n : ℕ) (C₀ : ℝ) : Set (Idx M n → ℝ) :=
  {W | ∀ m, Stab.OpNormLe (fun i j => blk W m i j / Real.sqrt n) C₀}

/-- 1 + the sum of squares of all entries. -/
def Ysum (W : Idx M n → ℝ) : ℝ := 1 + ∑ e, W e ^ 2

/-- The operator-norm bound: C₀ on the good event, C₀ + Ysum off it. -/
def Theta (C₀ : ℝ) (n : ℕ) (W : Idx M n → ℝ) : ℝ := C₀ + (Good M n C₀)ᶜ.indicator Ysum W

lemma one_le_Ysum (W : Idx M n → ℝ) : 1 ≤ Ysum W := by
  unfold Ysum
  linarith [sum_nonneg fun e (_ : e ∈ univ) => sq_nonneg (W e)]

lemma one_le_Theta {C₀ : ℝ} (hC₀ : 1 ≤ C₀) (n : ℕ) (W : Idx M n → ℝ) : 1 ≤ Theta C₀ n W := by
  unfold Theta
  by_cases hW : W ∈ Good M n C₀
  · simp [hW]
    linarith
  · simp only [Set.indicator_of_mem (show W ∈ (Good M n C₀)ᶜ from hW)]
    linarith [one_le_Ysum W]

/-- A matrix with Frobenius norm ≤ C has operator norm ≤ C (Cauchy–Schwarz on every row). -/
lemma opNormLe_of_sum_sq_le {A : Fin n → Fin n → ℝ} {C : ℝ} (h : ∑ i, ∑ j, A i j ^ 2 ≤ C ^ 2) :
    Stab.OpNormLe A C := by
  intro v
  calc ∑ i, (∑ j, A i j * v j) ^ 2 ≤ ∑ i, (∑ j, A i j ^ 2) * ∑ j, v j ^ 2 :=
        sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq univ (A i) v
    _ = (∑ i, ∑ j, A i j ^ 2) * ∑ j, v j ^ 2 := by rw [← sum_mul]
    _ ≤ C ^ 2 * ∑ j, v j ^ 2 := mul_le_mul_of_nonneg_right h (sum_nonneg fun _ _ => sq_nonneg _)

lemma sum_sq_blk_le (W : Idx M n → ℝ) (m : Fin M) :
    ∑ i, ∑ j, (blk W m i j / Real.sqrt n) ^ 2 ≤ ∑ e, W e ^ 2 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have h1 : ∑ i, ∑ j, (blk W m i j / Real.sqrt n) ^ 2 ≤ ∑ i, ∑ j, W (m, i, j) ^ 2 :=
    sum_le_sum fun i _ => sum_le_sum fun j _ => by
      rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
      exact div_le_self (sq_nonneg _) (by exact_mod_cast hn)
  refine h1.trans ?_
  rw [Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type]
  exact single_le_sum (f := fun m' => ∑ i, ∑ j, W (m', i, j) ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ m)

/-- Theta bounds the operator norm of every block (given C₀ ≥ 0). -/
lemma opNormLe_theta {C₀ : ℝ} (hC₀ : 0 ≤ C₀) (W : Idx M n → ℝ) (m : Fin M) :
    Stab.OpNormLe (fun i j => blk W m i j / Real.sqrt n) (Theta C₀ n W) := by
  unfold Theta
  by_cases hW : W ∈ Good M n C₀
  · simpa [hW] using hW m
  · simp only [Set.indicator_of_mem (show W ∈ (Good M n C₀)ᶜ from hW)]
    refine opNormLe_of_sum_sq_le ((sum_sq_blk_le W m).trans ?_)
    have h1 : ∑ e, W e ^ 2 ≤ Ysum W := by
      unfold Ysum
      linarith
    have h2 := one_le_Ysum W
    nlinarith

lemma measurableSet_good (C₀ : ℝ) : MeasurableSet (Good M n C₀) := by
  have : Good M n C₀ = ⋂ m, ⋂ v : Fin n → ℝ, {W | ∑ i, (∑ j, blk W m i j / Real.sqrt n * v j) ^ 2
      ≤ C₀ ^ 2 * ∑ j, v j ^ 2} := by
    ext W
    simp [Good, Stab.OpNormLe]
  rw [this]
  refine IsClosed.measurableSet (isClosed_iInter fun m => isClosed_iInter fun v => isClosed_le ?_ continuous_const)
  unfold blk
  fun_prop

lemma measurable_Ysum : Measurable (Ysum : (Idx M n → ℝ) → ℝ) := by
  unfold Ysum
  fun_prop

lemma measurable_theta (C₀ : ℝ) : Measurable (Theta C₀ n : (Idx M n → ℝ) → ℝ) :=
  measurable_const.add (measurable_Ysum.indicator (measurableSet_good C₀).compl)

/-! ### The bad event -/

lemma measure_good_compl {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : NNReal} (hc : HasSubgaussianMGF id c μ)
    {C₀ : ℝ} (h : 8 * Real.sqrt c ≤ C₀) :
    iidLaw μ M n (Good M n C₀)ᶜ ≤ M * ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  have hsub : (Good M n C₀)ᶜ ⊆ ⋃ m : Fin M, {W | ¬ Stab.OpNormLe (fun i j => blk W m i j / Real.sqrt n)
      (8 * Real.sqrt c)} := by
    intro W hW
    simp only [Good, Set.mem_compl_iff, Set.mem_ofPred_eq, not_forall] at hW
    obtain ⟨m, hm⟩ := hW
    refine Set.mem_iUnion.2 ⟨m, fun hle => hm ?_⟩
    exact opNormLe_mono hle (by positivity) h
  calc iidLaw μ M n (Good M n C₀)ᶜ ≤ iidLaw μ M n (⋃ m : Fin M, {W | ¬ Stab.OpNormLe
          (fun i j => blk W m i j / Real.sqrt n) (8 * Real.sqrt c)}) := measure_mono hsub
    _ ≤ ∑ m : Fin M, iidLaw μ M n {W | ¬ Stab.OpNormLe (fun i j => blk W m i j / Real.sqrt n)
          (8 * Real.sqrt c)} := measure_iUnion_fintype_le _ _
    _ ≤ ∑ _m : Fin M, ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) :=
        sum_le_sum fun m _ => opNorm_bad_le_subG (ν := fun _ => μ) (fun _ => hc) m
    _ = _ := by simp

/-! ### Moments of the entries and of Ysum -/

section Moments

variable {μ : Measure ℝ} [IsProbabilityMeasure μ]

lemma integrable_coord_pow (hs : SubG μ) (e : Idx M n) (k : ℕ) :
    Integrable (fun W : Idx M n → ℝ => |W e| ^ k) (iidLaw μ M n) :=
  (measurePreserving_eval (fun _ : Idx M n => μ) e).integrable_comp_of_integrable
    (g := fun x : ℝ => |x| ^ k) (hs.integrable_abs_pow k)

lemma integral_coord_pow (e : Idx M n) (k : ℕ) :
    ∫ W, |W e| ^ k ∂iidLaw μ M n = ∫ x, |x| ^ k ∂μ := by
  have hm : Measure.map (fun W : Idx M n → ℝ => W e) (iidLaw μ M n) = μ :=
    (measurePreserving_eval (fun _ : Idx M n => μ) e).map_eq
  have := integral_map (μ := iidLaw μ M n) (φ := fun W : Idx M n → ℝ => W e) (f := fun x : ℝ => |x| ^ k)
    (measurable_pi_apply e).aemeasurable
    ((by fun_prop : Measurable fun x : ℝ => |x| ^ k).aestronglyMeasurable)
  rw [hm] at this
  exact this.symm

/-- Ysum^(m+1) is at most a constant plus a multiple of the (2m+2)-th powers of the entries (Jensen). -/
lemma Ysum_pow_le (W : Idx M n → ℝ) (m : ℕ) :
    Ysum W ^ (m + 1) ≤ 2 ^ m * (1 + (Fintype.card (Idx M n) : ℝ) ^ m * ∑ e, |W e| ^ (2 * (m + 1))) := by
  have h1 := add_pow_le (zero_le_one' ℝ) (sum_nonneg fun e (_ : e ∈ univ) => sq_nonneg (W e)) (m + 1)
  have h2 := pow_sum_le_card_mul_sum_pow (s := univ) (f := fun e => W e ^ 2) (fun e _ => sq_nonneg _) m
  rw [card_univ] at h2
  have h3 : ∑ e, (W e ^ 2) ^ (m + 1) = ∑ e, |W e| ^ (2 * (m + 1)) :=
    sum_congr rfl fun e _ => by rw [pow_mul, sq_abs]
  rw [h3] at h2
  unfold Ysum
  simp only [Nat.add_sub_cancel] at h1
  calc _ ≤ _ := h1
    _ ≤ _ := by
      rw [one_pow]
      gcongr

lemma integral_Ysum_pow_le (hs : SubG μ) (m : ℕ) :
    ∃ A : ℝ, ∀ n : ℕ, Integrable (fun W : Idx M n → ℝ => Ysum W ^ (m + 1)) (iidLaw μ M n)
      ∧ ∫ W, Ysum W ^ (m + 1) ∂iidLaw μ M n ≤ A * ((n : ℝ) + 1) ^ (2 * (m + 1)) := by
  set ν : ℝ := ∫ x, |x| ^ (2 * (m + 1)) ∂μ with hν
  have hν0 : 0 ≤ ν := integral_nonneg fun x => by positivity
  refine ⟨2 ^ m * (1 + ν) * (1 + M) ^ (m + 1), fun n => ?_⟩
  set c : ℝ := (Fintype.card (Idx M n) : ℝ) with hc
  have hc0 : 0 ≤ c := Nat.cast_nonneg _
  have hint : Integrable (fun W : Idx M n → ℝ => 2 ^ m * (1 + c ^ m * ∑ e, |W e| ^ (2 * (m + 1))))
      (iidLaw μ M n) :=
    ((integrable_const (1 : ℝ)).add ((integrable_finsetSum _ fun e _ => integrable_coord_pow hs e _).const_mul
      _)).const_mul _
  have hYm : Measurable fun W : Idx M n → ℝ => Ysum W ^ (m + 1) := measurable_Ysum.pow_const _
  have hY0 : ∀ W : Idx M n → ℝ, 0 ≤ Ysum W ^ (m + 1) := fun W => by
    have := one_le_Ysum W
    positivity
  have hI : Integrable (fun W : Idx M n → ℝ => Ysum W ^ (m + 1)) (iidLaw μ M n) :=
    hint.mono' hYm.aestronglyMeasurable (Eventually.of_forall fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hY0 W)]
      exact Ysum_pow_le W m)
  refine ⟨hI, ?_⟩
  have h1 : ∫ W, Ysum W ^ (m + 1) ∂iidLaw μ M n
      ≤ ∫ W, 2 ^ m * (1 + c ^ m * ∑ e, |W e| ^ (2 * (m + 1))) ∂iidLaw μ M n :=
    integral_mono hI hint fun W => Ysum_pow_le W m
  have h2 : ∫ W, 2 ^ m * (1 + c ^ m * ∑ e, |W e| ^ (2 * (m + 1))) ∂iidLaw μ M n = 2 ^ m * (1 + c ^ (m + 1) * ν) := by
    rw [integral_const_mul, integral_add (integrable_const _)
      ((integrable_finsetSum _ fun e _ => integrable_coord_pow hs e _).const_mul _), integral_const_mul,
      integral_finsetSum _ fun e _ => integrable_coord_pow hs e _]
    simp only [integral_coord_pow, sum_const, card_univ, nsmul_eq_mul, integral_const, probReal_univ, smul_eq_mul,
      one_mul, ← hν, ← hc]
    ring
  refine h1.trans (h2.le.trans ?_)
  have h3 : 1 + c ^ (m + 1) * ν ≤ (1 + ν) * (1 + c) ^ (m + 1) := by
    have a1 : 1 ≤ (1 + c) ^ (m + 1) := one_le_pow₀ (by linarith)
    have a2 : c ^ (m + 1) ≤ (1 + c) ^ (m + 1) := pow_le_pow_left₀ hc0 (by linarith) _
    nlinarith
  have h4 : 1 + c ≤ (1 + M) * ((n : ℝ) + 1) ^ 2 := by
    simp only [hc, Fintype.card_prod, Fintype.card_fin]
    push_cast
    nlinarith [sq_nonneg (n : ℝ), (Nat.cast_nonneg M : (0 : ℝ) ≤ M), (Nat.cast_nonneg n : (0 : ℝ) ≤ n),
      mul_nonneg (Nat.cast_nonneg M : (0 : ℝ) ≤ M) (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  have h5 : (1 + c) ^ (m + 1) ≤ (1 + M) ^ (m + 1) * ((n : ℝ) + 1) ^ (2 * (m + 1)) := by
    calc (1 + c) ^ (m + 1) ≤ ((1 + M) * ((n : ℝ) + 1) ^ 2) ^ (m + 1) := pow_le_pow_left₀ (by linarith) h4 _
      _ = _ := by rw [mul_pow, ← pow_mul]
  calc 2 ^ m * (1 + c ^ (m + 1) * ν) ≤ 2 ^ m * ((1 + ν) * ((1 + M) ^ (m + 1) * ((n : ℝ) + 1) ^ (2 * (m + 1)))) := by
        gcongr
        exact h3.trans (mul_le_mul_of_nonneg_left h5 (by linarith))
    _ = _ := by ring

/-- Polynomial growth is beaten by geometric decay. -/
lemma exists_bound_pow_mul (k : ℕ) {r : ℝ} (h0 : 0 < r) (h1 : r < 1) :
    ∃ B : ℝ, ∀ n : ℕ, ((n : ℝ) + 1) ^ k * r ^ n ≤ B := by
  obtain ⟨B, hB⟩ := (tendsto_pow_const_mul_const_pow_of_abs_lt_one k (r := r)
    (by rwa [abs_of_pos h0])).bddAbove_range
  refine ⟨B / r, fun n => ?_⟩
  have h := hB ⟨n + 1, rfl⟩
  rw [le_div_iff₀ h0]
  simpa [pow_succ, mul_assoc, mul_comm, mul_left_comm] using h

/-- Real-number AM–GM used on the bad event: y ≤ (t y² + 1/t) / 2. -/
lemma le_half_add_inv {y t : ℝ} (ht : 0 < t) : y ≤ (t * y ^ 2 + t⁻¹) / 2 := by
  have : t * y ^ 2 + t⁻¹ - 2 * y = t⁻¹ * (t * y - 1) ^ 2 := by
    field_simp
    ring
  nlinarith [mul_nonneg (inv_nonneg.2 ht.le) (sq_nonneg (t * y - 1))]

/-- AM–GM on a bad event G: `∫_G Ysum^(N+1) ≤ (t ∫ Ysum^(2N+2) + t⁻¹ P(G)) / 2` for every t > 0. -/
lemma integral_indicator_Ysum_le {μ : Measure ℝ} [IsProbabilityMeasure μ] {G : Set (Idx M n → ℝ)}
    (hGm : MeasurableSet G) (N : ℕ) {t : ℝ} (ht0 : 0 < t)
    (hYI : Integrable (fun W : Idx M n → ℝ => Ysum W ^ (N + 1)) (iidLaw μ M n))
    (hY2I : Integrable (fun W : Idx M n → ℝ => Ysum W ^ (2 * N + 1 + 1)) (iidLaw μ M n)) :
    ∫ W, G.indicator (fun W => Ysum W ^ (N + 1)) W ∂iidLaw μ M n
      ≤ (t * ∫ W, Ysum W ^ (2 * N + 1 + 1) ∂iidLaw μ M n + t⁻¹ * (iidLaw μ M n G).toReal) / 2 := by
  have hpt : ∀ W : Idx M n → ℝ, G.indicator (fun W => Ysum W ^ (N + 1)) W
      ≤ (t * Ysum W ^ (2 * N + 1 + 1) + t⁻¹ * G.indicator (fun _ => (1 : ℝ)) W) / 2 := by
    intro W
    by_cases hW : W ∈ G
    · simp only [Set.indicator_of_mem hW, mul_one]
      have := le_half_add_inv (y := Ysum W ^ (N + 1)) ht0
      rw [← pow_mul] at this
      convert this using 3
      ring_nf
    · simp only [Set.indicator_of_notMem hW, mul_zero, add_zero]
      have := one_le_Ysum W
      positivity
  have hG1 : Integrable (fun W : Idx M n → ℝ => t⁻¹ * G.indicator (fun _ => (1 : ℝ)) W) (iidLaw μ M n) :=
    ((integrable_const (1 : ℝ)).indicator hGm).const_mul _
  have hint : Integrable (fun W : Idx M n → ℝ =>
      (t * Ysum W ^ (2 * N + 1 + 1) + t⁻¹ * G.indicator (fun _ => (1 : ℝ)) W) / 2) (iidLaw μ M n) :=
    ((hY2I.const_mul t).add hG1).div_const _
  refine (integral_mono (hYI.indicator hGm) hint hpt).trans (le_of_eq ?_)
  rw [integral_div, integral_add (hY2I.const_mul t) hG1, integral_const_mul, integral_const_mul,
    integral_indicator_const (1 : ℝ) hGm]
  simp [Measure.real]

/-- **Every moment of the operator-norm bound is bounded uniformly in n.** -/
theorem integral_theta_pow_le (hs : SubG μ) {c : NNReal} (hc : HasSubgaussianMGF id c μ) {C₀ : ℝ} (h1 : 1 ≤ C₀)
    (h8 : 8 * Real.sqrt c ≤ C₀) (N : ℕ) :
    ∃ B : ℝ, ∀ n : ℕ, Integrable (fun W : Idx M n → ℝ => Theta C₀ n W ^ N) (iidLaw μ M n)
      ∧ ∫ W, Theta C₀ n W ^ N ∂iidLaw μ M n ≤ B := by
  rcases N with _ | N
  · exact ⟨1, fun n => ⟨by simp, by simp⟩⟩
  set ρ : ℝ := 81 * Real.exp (-8) with hρ
  have hρ0 : 0 < ρ := by positivity
  have hρ1 : ρ < 1 := Stab.eighty_one_exp_lt_one
  set r : ℝ := Real.sqrt ρ with hr
  have hr0 : 0 < r := Real.sqrt_pos.2 hρ0
  have hr1 : r < 1 := (Real.sqrt_lt' one_pos).2 (by simpa using hρ1)
  have hr2 : r ^ 2 = ρ := Real.sq_sqrt hρ0.le
  obtain ⟨A, hA⟩ := integral_Ysum_pow_le (M := M) hs (2 * N + 1)
  obtain ⟨A', hA'⟩ := integral_Ysum_pow_le (M := M) hs N
  obtain ⟨B₂, hB₂⟩ := exists_bound_pow_mul (4 * (N + 1)) hr0 hr1
  refine ⟨2 ^ N * (C₀ ^ (N + 1) + (|A| * B₂ + M) / 2), fun n => ?_⟩
  set G := (Good M n C₀)ᶜ with hG
  have hGm : MeasurableSet G := (measurableSet_good C₀).compl
  set t : ℝ := r ^ n with ht
  have ht0 : 0 < t := pow_pos hr0 n
  -- pointwise bound of Theta^(N+1)
  have hpt : ∀ W : Idx M n → ℝ, Theta C₀ n W ^ (N + 1)
      ≤ 2 ^ N * (C₀ ^ (N + 1) + G.indicator (fun W => Ysum W ^ (N + 1)) W) := by
    intro W
    have hY := one_le_Ysum W
    have := add_pow_le (by linarith : 0 ≤ C₀) (Set.indicator_nonneg (fun W' _ => zero_le_one.trans (one_le_Ysum W')) W :
      0 ≤ G.indicator Ysum W) (N + 1)
    simp only [Nat.add_sub_cancel] at this
    refine this.trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl (le_of_eq ?_)) (by positivity))
    by_cases hW : W ∈ G
    · simp [Set.indicator_of_mem hW]
    · simp [Set.indicator_of_notMem hW]
  have hYI : Integrable (fun W : Idx M n → ℝ => Ysum W ^ (N + 1)) (iidLaw μ M n) := (hA' n).1
  have hind : Integrable (fun W : Idx M n → ℝ => G.indicator (fun W => Ysum W ^ (N + 1)) W) (iidLaw μ M n) :=
    hYI.indicator hGm
  have hdom : Integrable (fun W : Idx M n → ℝ => 2 ^ N * (C₀ ^ (N + 1) + G.indicator (fun W => Ysum W ^ (N + 1)) W))
      (iidLaw μ M n) := ((integrable_const _).add hind).const_mul _
  have hΘ0 : ∀ W : Idx M n → ℝ, 0 ≤ Theta C₀ n W ^ (N + 1) := fun W => by
    have := one_le_Theta h1 n W
    positivity
  have hI : Integrable (fun W : Idx M n → ℝ => Theta C₀ n W ^ (N + 1)) (iidLaw μ M n) :=
    hdom.mono' ((measurable_theta C₀).pow_const _).aestronglyMeasurable (Eventually.of_forall fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hΘ0 W)]
      exact hpt W)
  refine ⟨hI, ?_⟩
  -- the bad-event term
  have hPG : (iidLaw μ M n G).toReal ≤ M * ρ ^ n := by
    have := measure_good_compl (M := M) (n := n) hc h8
    have h2 := ENNReal.toReal_mono (ENNReal.mul_ne_top (by simp) ENNReal.ofReal_ne_top) this
    rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (by positivity)] at h2
    simpa using h2
  have hY2 : ∫ W, Ysum W ^ (2 * N + 1 + 1) ∂iidLaw μ M n ≤ A * ((n : ℝ) + 1) ^ (2 * (2 * N + 1 + 1)) := (hA n).2
  have hY2I : Integrable (fun W : Idx M n → ℝ => Ysum W ^ (2 * N + 1 + 1)) (iidLaw μ M n) := (hA n).1
  have hbad : ∫ W, G.indicator (fun W => Ysum W ^ (N + 1)) W ∂iidLaw μ M n
      ≤ (t * (|A| * ((n : ℝ) + 1) ^ (4 * (N + 1))) + M * t) / 2 := by
    refine (integral_indicator_Ysum_le (μ := μ) hGm N ht0 hYI hY2I).trans ?_
    refine div_le_div_of_nonneg_right (add_le_add ?_ ?_) (by norm_num)
    · calc t * ∫ W, Ysum W ^ (2 * N + 1 + 1) ∂iidLaw μ M n ≤ t * (A * ((n : ℝ) + 1) ^ (2 * (2 * N + 1 + 1))) :=
            mul_le_mul_of_nonneg_left hY2 ht0.le
        _ ≤ t * (|A| * ((n : ℝ) + 1) ^ (4 * (N + 1))) := by
            refine mul_le_mul_of_nonneg_left ?_ ht0.le
            rw [show 2 * (2 * N + 1 + 1) = 4 * (N + 1) by ring]
            exact mul_le_mul_of_nonneg_right (le_abs_self A) (by positivity)
    · calc t⁻¹ * (iidLaw μ M n G).toReal ≤ t⁻¹ * (M * ρ ^ n) := mul_le_mul_of_nonneg_left hPG (by positivity)
        _ = M * t := by
            rw [← hr2, ← pow_mul, show 2 * n = n * 2 by ring, pow_mul, ← ht]
            field_simp
  have hmain : ∫ W, Theta C₀ n W ^ (N + 1) ∂iidLaw μ M n
      ≤ 2 ^ N * (C₀ ^ (N + 1) + ∫ W, G.indicator (fun W => Ysum W ^ (N + 1)) W ∂iidLaw μ M n) := by
    refine (integral_mono hI hdom hpt).trans (le_of_eq ?_)
    rw [integral_const_mul, integral_add (integrable_const _) hind]
    simp
  refine hmain.trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl (hbad.trans ?_)) (by positivity))
  have := hB₂ n
  have hM : (0 : ℝ) ≤ M := Nat.cast_nonneg M
  have h3 : t * (|A| * ((n : ℝ) + 1) ^ (4 * (N + 1))) ≤ |A| * B₂ := by
    calc _ = |A| * (((n : ℝ) + 1) ^ (4 * (N + 1)) * r ^ n) := by rw [ht]; ring
      _ ≤ |A| * B₂ := mul_le_mul_of_nonneg_left this (abs_nonneg A)
  have h4 : M * t ≤ M := mul_le_of_le_one_right hM (pow_le_one₀ hr0.le hr1.le)
  linarith

end Moments

end TensorEngine.Programs.Univ
