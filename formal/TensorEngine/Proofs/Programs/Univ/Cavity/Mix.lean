/- Cavity coordinate moments (task 41, C1), independence of the cavity part from the cavity program. `mix T W W'` takes
   the entries in T from W' and the others from W; for two independent iid families it is again an iid family
   (`measurePreserving_mix`). With T the border of row γ and column γ, the cavity program of `mix T W W'` is that of
   W while the row-γ entries are those of W', so `cavA` becomes a linear form of independent sub-Gaussian
   coordinates with coefficients fixed by W (`cavA_mix`): its moments are bounded by the cavity input's mean
   square, hence by powers of the operator-norm bound `Theta` (`cavA_moment_le`). -/
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
import TensorEngine.Proofs.Programs.Univ.Layered.Moment

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- The entries in T are taken from W', the others from W. -/
def mix (T : Idx M n → Prop) [DecidablePred T] (W W' : Idx M n → ℝ) : Idx M n → ℝ :=
  fun e => if T e then W' e else W e

lemma measurable_mix (T : Idx M n → Prop) [DecidablePred T] :
    Measurable (fun p : (Idx M n → ℝ) × (Idx M n → ℝ) => mix T p.1 p.2) := by
  refine measurable_pi_iff.2 fun e => ?_
  unfold mix
  by_cases h : T e
  · simp only [h, ite_true]
    fun_prop
  · simp only [h, ite_false]
    fun_prop

/-- Two independent iid families, mixed along T, are again an iid family. -/
theorem measurePreserving_mix (μ : Measure ℝ) [IsProbabilityMeasure μ] (T : Idx M n → Prop) [DecidablePred T] :
    MeasurePreserving (fun p : (Idx M n → ℝ) × (Idx M n → ℝ) => mix T p.1 p.2)
      ((iidLaw μ M n).prod (iidLaw μ M n)) (iidLaw μ M n) := by
  refine ⟨measurable_mix T, (Measure.pi_eq fun s hs => ?_).symm⟩
  rw [Measure.map_apply (measurable_mix T) (MeasurableSet.univ_pi hs)]
  have hpre : (fun p : (Idx M n → ℝ) × (Idx M n → ℝ) => mix T p.1 p.2) ⁻¹' Set.univ.pi s
      = Set.univ.pi (fun e => if T e then Set.univ else s e) ×ˢ Set.univ.pi (fun e => if T e then s e else Set.univ) := by
    ext ⟨W, W'⟩
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod, mix]
    constructor
    · intro h
      refine ⟨fun e => ?_, fun e => ?_⟩ <;> have := h e <;> by_cases he : T e <;> simp_all
    · rintro ⟨h1, h2⟩ e
      have h1 := h1 e
      have h2 := h2 e
      by_cases he : T e <;> simp_all
  rw [hpre, Measure.prod_prod, iidLaw, Measure.pi_pi, Measure.pi_pi, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun e _ => ?_
  by_cases he : T e <;> simp [he]

/-! ### A linear form of the entries -/

section Form

variable {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : NNReal}

/-- A linear form in distinct entries of an iid sub-Gaussian family is sub-Gaussian, proxy c Σ a². -/
lemma hasSubgaussianMGF_form (hc : HasSubgaussianMGF id c μ) (e : Fin n → Idx M n) (he : Function.Injective e)
    (a : Fin n → ℝ) :
    HasSubgaussianMGF (fun W : Idx M n → ℝ => ∑ β, a β * W (e β)) (c * ∑ β, ‖a β‖₊ ^ 2) (iidLaw μ M n) := by
  have hcoord : ∀ k : Idx M n, HasSubgaussianMGF (fun W : Idx M n → ℝ => W k) c (iidLaw μ M n) := fun k =>
    HasSubgaussianMGF.of_map (c := c) (X := id) (Y := fun W : Idx M n → ℝ => W k)
      (measurable_pi_apply k).aemeasurable
      (by rwa [iidLaw, (measurePreserving_eval (fun _ : Idx M n => μ) k).map_eq])
  have hind : iIndepFun (fun (β : Fin n) (W : Idx M n → ℝ) => a β * W (e β)) (iidLaw μ M n) := by
    have h := (iIndepFun_pi (μ := fun _ : Idx M n => μ) (X := fun _ (x : ℝ) => x)
      fun _ => aemeasurable_id).precomp he
    exact h.comp (fun β x => a β * x) fun β => measurable_const.mul measurable_id
  have := HasSubgaussianMGF.sum_of_iIndepFun hind (s := univ) fun β _ => (hcoord (e β)).const_mul (a β)
  have hv : (c * ∑ β, ‖a β‖₊ ^ 2 : NNReal) = ∑ β, ⟨a β ^ 2, sq_nonneg _⟩ * c := by
    refine NNReal.eq ?_
    simp only [NNReal.coe_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, Real.norm_eq_abs, sq_abs, mul_sum]
    exact sum_congr rfl fun i _ => mul_comm _ _
  rw [hv]
  simpa only [mul_comm] using this

/-- Moments of such a linear form. -/
lemma integral_form_pow_le (hc : HasSubgaussianMGF id c μ) (e : Fin n → Idx M n) (he : Function.Injective e)
    (a : Fin n → ℝ) (q : ℕ) :
    Integrable (fun W : Idx M n → ℝ => |∑ β, a β * W (e β)| ^ q) (iidLaw μ M n)
      ∧ ∫ W, |∑ β, a β * W (e β)| ^ q ∂iidLaw μ M n
        ≤ 2 * q.factorial * Real.exp (1 / 2) * Real.sqrt (c * ∑ β, ‖a β‖₊ ^ 2) ^ q := by
  have h := hasSubgaussianMGF_form (M := M) hc e he a
  exact ⟨by simpa only [Real.norm_eq_abs] using (h.memLp (q : NNReal)).integrable_norm_pow', integral_abs_pow_le h q⟩

end Form

/-! ### Integrating through the mix -/

section Integral

variable {μ : Measure ℝ} [IsProbabilityMeasure μ] {T : Idx M n → Prop} [DecidablePred T]

/-- Fubini through `mix`: if the inner integrals of a nonnegative F over the mixed-in entries are bounded by g(W), then
    F is integrable and its integral is at most that of g. -/
lemma integral_le_of_mix {F g : (Idx M n → ℝ) → ℝ} (hF : Measurable F) (hF0 : ∀ W, 0 ≤ F W)
    (hg : Integrable g (iidLaw μ M n)) (hg0 : ∀ W, 0 ≤ g W)
    (h : ∀ W, Integrable (fun W' => F (mix T W W')) (iidLaw μ M n)
      ∧ ∫ W', F (mix T W W') ∂iidLaw μ M n ≤ g W) :
    Integrable F (iidLaw μ M n) ∧ ∫ W, F W ∂iidLaw μ M n ≤ ∫ W, g W ∂iidLaw μ M n := by
  have hFe : Measurable fun W => ENNReal.ofReal (F W) := ENNReal.measurable_ofReal.comp hF
  have hlint : ∫⁻ W, ENNReal.ofReal (F W) ∂iidLaw μ M n ≤ ENNReal.ofReal (∫ W, g W ∂iidLaw μ M n) := by
    calc ∫⁻ W, ENNReal.ofReal (F W) ∂iidLaw μ M n
        = ∫⁻ p, ENNReal.ofReal (F (mix T p.1 p.2)) ∂(iidLaw μ M n).prod (iidLaw μ M n) :=
          ((measurePreserving_mix μ T).lintegral_comp hFe).symm
      _ = ∫⁻ W, ∫⁻ W', ENNReal.ofReal (F (mix T W W')) ∂iidLaw μ M n ∂iidLaw μ M n :=
          lintegral_prod _ ((hFe.comp (measurable_mix T)).aemeasurable)
      _ ≤ ∫⁻ W, ENNReal.ofReal (g W) ∂iidLaw μ M n := by
          refine lintegral_mono fun W => ?_
          rw [← ofReal_integral_eq_lintegral_ofReal (h W).1 (Eventually.of_forall fun W' => hF0 _)]
          exact ENNReal.ofReal_le_ofReal (h W).2
      _ = ENNReal.ofReal (∫ W, g W ∂iidLaw μ M n) :=
          (ofReal_integral_eq_lintegral_ofReal hg (Eventually.of_forall hg0)).symm
  have hI : Integrable F (iidLaw μ M n) := by
    refine ⟨hF.aestronglyMeasurable, ?_⟩
    simp only [HasFiniteIntegral, Real.enorm_eq_ofReal (hF0 _)]
    exact hlint.trans_lt ENNReal.ofReal_lt_top
  refine ⟨hI, ?_⟩
  rw [← ENNReal.ofReal_le_ofReal_iff (integral_nonneg hg0),
    ofReal_integral_eq_lintegral_ofReal hI (Eventually.of_forall hF0)]
  exact hlint

end Integral

/-! ### The cavity part -/

section CavityPart

variable {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {L : ℕ → ℝ}

lemma cav_mix (γ : Fin n) (W W' : Idx M n → ℝ) : cav γ (mix (Border γ) W W') = cav γ W := by
  funext e
  unfold cav mix
  by_cases h : Border γ e <;> simp [h]

/-- After mixing along the border, the cavity part is a linear form of the new row-γ entries. -/
lemma cavA_mix (k : ℕ) (γ : Fin n) (W W' : Idx M n → ℝ) :
    cavA mat tr σ φ k γ (mix (Border γ) W W')
      = ∑ β, (σ k * (xv mat tr σ φ k (cav γ W) β / Real.sqrt n)) * W' (entryT mat tr k γ β) := by
  unfold cavA
  rw [cav_mix, mul_sum]
  refine sum_congr rfl fun β _ => ?_
  have hb : Border γ (entryT mat tr k γ β) := (border_entryT k γ γ β).2 (Or.inl rfl)
  simp only [eff, mix, hb, ite_true]
  ring

lemma entryT_injective (k : ℕ) (γ : Fin n) : Function.Injective (entryT mat tr k γ) := by
  intro β β' h
  unfold entryT at h
  split_ifs at h <;> simpa using h

lemma measurable_cav (γ : Fin n) : Measurable (cav (M := M) γ) := by
  refine measurable_pi_iff.2 fun e => ?_
  unfold cav
  by_cases h : Border γ e <;> simp only [h, ite_true, ite_false] <;> fun_prop

variable (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_xv (k : ℕ) (β : Fin n) : Measurable fun W : Idx M n → ℝ => xv mat tr σ φ k W β :=
  (hφ k).comp ((measurable_pi_apply β).comp (measurable_gvarsT hφ k))

lemma measurable_cavA (k : ℕ) (γ : Fin n) : Measurable fun W : Idx M n → ℝ => cavA mat tr σ φ k γ W := by
  unfold cavA
  refine (Finset.measurable_sum _ fun β _ => ?_).const_mul _
  unfold eff
  exact (((measurable_pi_apply _).comp measurable_id).div_const _).mul
    ((measurable_xv hφ k β).comp (measurable_cav γ))

variable {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : NNReal}

/-- **Moments of the cavity part** are bounded uniformly in n and the row γ. -/
theorem cavA_moment_le (hc : HasSubgaussianMGF id c μ) (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖)
    {C₀ : ℝ} (h1 : 1 ≤ C₀) (h8 : 8 * Real.sqrt c ≤ C₀) (k q : ℕ) :
    ∃ B : ℝ, ∀ (n : ℕ) (γ : Fin n),
      Integrable (fun W : Idx M n → ℝ => |cavA mat tr σ φ k γ W| ^ q) (iidLaw μ M n)
        ∧ ∫ W, |cavA mat tr σ φ k γ W| ^ q ∂iidLaw μ M n ≤ B := by
  obtain ⟨cx, hcx0, hcx⟩ := sum_sq_xv_le (mat := mat) (tr := tr) (σ := σ) (φ := φ) hL k
  obtain ⟨BΘ, hBΘ⟩ := integral_theta_pow_le (M := M) ⟨c, hc⟩ hc h1 h8 (k * q)
  set K : ℝ := 2 * q.factorial * Real.exp (1 / 2) * Real.sqrt (c * (σ k ^ 2 * cx)) ^ q with hK
  have hK0 : 0 ≤ K := by positivity
  refine ⟨K * BΘ, fun n γ => ?_⟩
  have hm := measurable_cavA (mat := mat) (tr := tr) (σ := σ) hφ k γ
  have hmain := integral_le_of_mix (μ := μ) (T := Border γ)
    (F := fun W : Idx M n → ℝ => |cavA mat tr σ φ k γ W| ^ q)
    (g := fun W => K * Theta C₀ n W ^ (k * q)) (by fun_prop) (fun W => by positivity)
    ((hBΘ n).1.const_mul K) (fun W => by
      have := one_le_Theta h1 n W
      positivity) fun W => ?_
  · refine ⟨hmain.1, hmain.2.trans ?_⟩
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left (hBΘ n).2 hK0
  set a : Fin n → ℝ := fun β => σ k * (xv mat tr σ φ k (cav γ W) β / Real.sqrt n) with ha
  have hΘ1 := one_le_Theta h1 n W
  have hB : EffBd mat tr (cav γ W) (Theta C₀ n W) :=
    (EffBd.of_blocks fun m => opNormLe_theta (by linarith) W m).cav γ
  have hx := hcx n (cav γ W) (Theta C₀ n W) hΘ1 hB
  have hsum : ∑ β, a β ^ 2 ≤ σ k ^ 2 * (cx * Theta C₀ n W ^ (2 * k)) := by
    have hdiv : (∑ β, xv mat tr σ φ k (cav γ W) β ^ 2) / n ≤ cx * Theta C₀ n W ^ (2 * k) := by
      rcases Nat.eq_zero_or_pos n with rfl | hn
      · simp only [Finset.univ_eq_empty, sum_empty, Nat.cast_zero, div_zero]
        positivity
      · rw [div_le_iff₀ (Nat.cast_pos.2 hn), mul_comm]
        exact hx
    calc ∑ β, a β ^ 2 = σ k ^ 2 * ((∑ β, xv mat tr σ φ k (cav γ W) β ^ 2) / n) := by
          simp only [ha, mul_pow, div_pow, Real.sq_sqrt (Nat.cast_nonneg n), ← sum_div, ← mul_sum]
      _ ≤ _ := mul_le_mul_of_nonneg_left hdiv (sq_nonneg _)
  have hform := integral_form_pow_le (M := M) hc (entryT mat tr k γ) (entryT_injective k γ) a q
  have e : (fun W' : Idx M n → ℝ => |cavA mat tr σ φ k γ (mix (Border γ) W W')| ^ q)
      = fun W' => |∑ β, a β * W' (entryT mat tr k γ β)| ^ q := funext fun W' => by rw [cavA_mix]
  simp only [e]
  refine ⟨hform.1, hform.2.trans ?_⟩
  have h2 : (c : ℝ) * ∑ β, a β ^ 2 ≤ (Real.sqrt (c * (σ k ^ 2 * cx)) * Theta C₀ n W ^ k) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity), ← pow_mul, mul_comm k 2]
    calc (c : ℝ) * ∑ β, a β ^ 2 ≤ c * (σ k ^ 2 * (cx * Theta C₀ n W ^ (2 * k))) :=
          mul_le_mul_of_nonneg_left hsum c.coe_nonneg
      _ = _ := by ring
  have h3 : Real.sqrt (↑(c * ∑ β, ‖a β‖₊ ^ 2)) ≤ Real.sqrt (c * (σ k ^ 2 * cx)) * Theta C₀ n W ^ k := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    simpa only [NNReal.coe_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, Real.norm_eq_abs, sq_abs] using h2
  calc 2 * q.factorial * Real.exp (1 / 2) * Real.sqrt (↑(c * ∑ β, ‖a β‖₊ ^ 2)) ^ q
      ≤ 2 * q.factorial * Real.exp (1 / 2) * (Real.sqrt (c * (σ k ^ 2 * cx)) * Theta C₀ n W ^ k) ^ q := by
        gcongr
    _ = _ := by
        rw [hK, mul_pow, ← pow_mul, mul_comm k q]
        ring

end CavityPart

end TensorEngine.Programs.Univ
