/- Yang's Z-dot term of one transposed reuse at finite width (`transpose_reuse_stein`): for Gaussian W,
   E[(Wᵀ F(W u))_j] = k k' s² u_j ∑_i E[∂_i F_i(h)], by Stein's lemma in each entry W_ij, with ∂_i F_i existing off a
   countable set on each line (`stein_gaussianReal_off`); averaged over a u and F independent of W (Fubini); and, for
   F coordinatewise, the variance of ⟨Wᵀ F, u⟩ as the sum of the independent rows' variances. -/
import Mathlib.Analysis.SpecialFunctions.Gaussian.PoissonSummation
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Filter Topology Set

noncomputable section

namespace TensorEngine.TransposeStein

open Programs

/-- (1 + |x|)^q p(x) → 0 away from compacts, p the N(0, v) density. -/
lemma tendsto_growth_mul_pdf {v : NNReal} (hv : v ≠ 0) (q : ℕ) :
    Tendsto (fun x : ℝ => (1 + |x|) ^ q * gaussianPDFReal 0 v x) (cocompact ℝ) (𝓝 0) := by
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
  have ha : (0 : ℝ) < 1 / (2 * v) := by positivity
  set c := (Real.sqrt (2 * Real.pi * v))⁻¹
  have hpdf : ∀ x, gaussianPDFReal 0 v x = c * Real.exp (-(1 / (2 * v)) * x ^ 2) := fun x => by
    simp only [gaussianPDFReal, sub_zero, c]
    congr 2
    ring
  have h0 := tendsto_rpow_abs_mul_exp_neg_mul_sq_cocompact ha 0
  have hq := tendsto_rpow_abs_mul_exp_neg_mul_sq_cocompact ha q
  have hsum := ((h0.add hq).const_mul (2 ^ q * c))
  rw [add_zero, mul_zero] at hsum
  refine squeeze_zero (fun x => by rw [hpdf]; positivity) (fun x => ?_) hsum
  simp only [Real.rpow_zero, one_mul, Real.rpow_natCast, hpdf]
  have hb : (1 + |x|) ^ q ≤ 2 ^ q * (1 + |x| ^ q) := by
    rcases le_total |x| 1 with h | h
    · calc (1 + |x|) ^ q ≤ 2 ^ q := pow_le_pow_left₀ (by positivity) (by linarith) q
        _ ≤ 2 ^ q * (1 + |x| ^ q) := le_mul_of_one_le_right (by positivity) (by linarith [pow_nonneg (abs_nonneg x) q])
    · calc (1 + |x|) ^ q ≤ (2 * |x|) ^ q := pow_le_pow_left₀ (by positivity) (by linarith) q
        _ = 2 ^ q * |x| ^ q := mul_pow _ _ _
        _ ≤ 2 ^ q * (1 + |x| ^ q) := by gcongr; linarith
  have he : 0 ≤ c * Real.exp (-(1 / (2 * v)) * x ^ 2) := by positivity
  calc (1 + |x|) ^ q * (c * Real.exp (-(1 / (2 * v)) * x ^ 2))
      ≤ 2 ^ q * (1 + |x| ^ q) * (c * Real.exp (-(1 / (2 * v)) * x ^ 2)) := mul_le_mul_of_nonneg_right hb he
    _ = 2 ^ q * c * (Real.exp (-(1 / (2 * v)) * x ^ 2) + |x| ^ q * Real.exp (-(1 / (2 * v)) * x ^ 2)) := by ring

/-- **Stein's lemma off a countable set.** For Z ~ N(0, v), f continuous with derivative f' off a countable set
    (relu's kink), f' measurable, f and f' polynomially bounded: E[Z f(Z)] = v E[f'(Z)]. -/
theorem stein_gaussianReal_off (v : NNReal) {f f' : ℝ → ℝ} {S : Set ℝ} (hS : S.Countable) (hfc : Continuous f)
    (hf : ∀ x ∉ S, HasDerivAt f (f' x) x) (hf'm : Measurable f') {C : ℝ} {q : ℕ}
    (hfb : ∀ x, |f x| ≤ C * (1 + |x|) ^ q) (hf'b : ∀ x, |f' x| ≤ C * (1 + |x|) ^ q) :
    ∫ x, x * f x ∂(gaussianReal 0 v) = v * ∫ x, f' x ∂(gaussianReal 0 v) := by
  by_cases hv : v = 0
  · subst hv
    simp
  have hv' : (v : ℝ) ≠ 0 := by exact_mod_cast hv
  have hC := growth_const_nonneg' hfb
  rw [integral_gaussianReal_eq_integral_smul hv, integral_gaussianReal_eq_integral_smul hv]
  simp only [smul_eq_mul]
  set ρ := gaussianPDFReal 0 v
  set G : ℝ → ℝ := fun x => f x * ρ x
  set G' : ℝ → ℝ := fun x => f' x * ρ x + f x * (-(x / v) * ρ x)
  have hd : ∀ x ∉ S, HasDerivAt G (G' x) x := fun x hx => (hf x hx).mul (hasDerivAt_gaussianPDFReal x)
  have hρc : Continuous ρ := by
    simp only [ρ, gaussianPDFReal_def]
    fun_prop
  have hGc : Continuous G := hfc.mul hρc
  have i1 : Integrable fun x => ρ x * f' x := integrable_pdf_mul hv hf'm hf'b
  have i2 : Integrable fun x => ρ x * (x * f x) :=
    integrable_pdf_mul hv (measurable_id.mul hfc.measurable) (C := C) (q := q + 1) fun x => by
      rw [abs_mul, pow_succ]
      have h1 : |x| ≤ 1 + |x| := by linarith
      calc |x| * |f x| ≤ (1 + |x|) * (C * (1 + |x|) ^ q) := mul_le_mul h1 (hfb x) (abs_nonneg _) (by positivity)
        _ = C * ((1 + |x|) ^ q * (1 + |x|)) := by ring
  have hG'eq : G' = fun x => ρ x * f' x + (-(1 / (v : ℝ))) * (ρ x * (x * f x)) := by
    funext x
    simp only [G']
    field_simp
  have hGi : Integrable G' := hG'eq ▸ i1.add (i2.const_mul _)
  -- ∫ G' = 0: FTC on [-R, R] off S, then R → ∞
  have hftc : ∀ R : ℝ, ∫ x in (-R)..R, G' x = G R - G (-R) := fun R =>
    integral_eq_of_hasDerivAt_off_countable G G' hS hGc.continuousOn
      (fun x hx => hd x hx.2) hGi.intervalIntegrable
  have hlim1 : Tendsto (fun R : ℝ => ∫ x in (-R)..R, G' x) atTop (𝓝 (∫ x, G' x)) :=
    intervalIntegral_tendsto_integral hGi tendsto_neg_atTop_atBot tendsto_id
  have hG0 : Tendsto G (cocompact ℝ) (𝓝 0) := by
    have h := (tendsto_growth_mul_pdf hv q).const_mul C
    rw [mul_zero] at h
    refine squeeze_zero_norm (fun x => ?_) h
    simp only [G, Real.norm_eq_abs, abs_mul, abs_of_nonneg (gaussianPDFReal_nonneg 0 v x), ρ]
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (hfb x) (gaussianPDFReal_nonneg 0 v x)
  have hlim2 : Tendsto (fun R : ℝ => G R - G (-R)) atTop (𝓝 0) := by
    have h1 := hG0.mono_left atTop_le_cocompact
    have h2 := (hG0.mono_left atBot_le_cocompact).comp tendsto_neg_atTop_atBot
    simpa using h1.sub h2
  have hzero : ∫ x, G' x = 0 :=
    tendsto_nhds_unique (hlim1.congr fun R => hftc R) hlim2
  rw [hG'eq, integral_add i1 (i2.const_mul _), integral_const_mul] at hzero
  field_simp at hzero
  simp only [mul_assoc] at hzero
  linarith

variable {n p m : ℕ}

/-- h = k' W u with W_il = s η_(idx i l), as a continuous linear map of η. -/
def rowMap (idx : Fin p → Fin m → Fin n) (k' s : ℝ) (u : Fin m → ℝ) : (Fin n → ℝ) →L[ℝ] (Fin p → ℝ) :=
  ContinuousLinearMap.pi fun a => ∑ l, (k' * s * u l) • ContinuousLinearMap.proj (idx a l)

lemma rowMap_apply (idx : Fin p → Fin m → Fin n) (k' s : ℝ) (u : Fin m → ℝ) (η : Fin n → ℝ) :
    rowMap idx k' s u η = Ops.linear k' (fun i l => s * η (idx i l)) u := by
  funext a
  simp only [rowMap, ContinuousLinearMap.pi_apply, FunLike.coe_sum, Finset.sum_apply,
    FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, Ops.linear_apply,
    Finset.sum_mul]
  exact Finset.sum_congr rfl fun l _ => by ring

lemma rowMap_single {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k' s : ℝ) (u : Fin m → ℝ) (i : Fin p) (j : Fin m) :
    rowMap idx k' s u (Pi.single (idx i j) 1) = (k' * s * u j) • Pi.single i 1 := by
  funext a
  simp only [rowMap, ContinuousLinearMap.pi_apply, FunLike.coe_sum, Finset.sum_apply,
    FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  by_cases ha : a = i
  · subst ha
    rw [Finset.sum_eq_single j]
    · simp
    · intro l _ hl
      simp [show idx a l ≠ idx a j from fun h => hl (hidx _ _ _ _ h).2]
    · simp
  · rw [Finset.sum_eq_zero fun l _ => by simp [show idx a l ≠ idx i j from fun h => ha (hidx _ _ _ _ h).1]]
    simp [ha]

lemma rowMap_insertNth {idx : Fin p → Fin m → Fin (n + 1)}
    (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l') (k' s : ℝ) (u : Fin m → ℝ) (i : Fin p) (j : Fin m)
    (t : ℝ) (y : Fin n → ℝ) :
    rowMap idx k' s u (Fin.insertNth (α := fun _ => ℝ) (idx i j) t y)
      = rowMap idx k' s u (Fin.insertNth (α := fun _ => ℝ) (idx i j) 0 y)
        + (t * (k' * s * u j)) • (Pi.single i 1 : Fin p → ℝ) := by
  rw [Programs.insertNth_eq_add, map_add, map_smul, rowMap_single hidx, smul_smul]

/-- Stein's lemma in the entry (i, j), F_i's partial along h_i existing off a countable set on each line. -/
lemma entry_stein {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k' s C : ℝ) (q : ℕ) (u : Fin m → ℝ) (F D : Fin p → (Fin p → ℝ) → ℝ) (hFc : ∀ i, Continuous (F i))
    (hDm : ∀ i, Measurable (D i))
    (hFd : ∀ i h, {t : ℝ | ¬ HasDerivAt (fun τ => F i (h + τ • Pi.single i 1)) (D i (h + t • Pi.single i 1)) t}.Countable)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |D i h| ≤ C * (1 + ‖h‖) ^ q)
    (i : Fin p) (j : Fin m) :
    Integrable (fun η => η (idx i j) * F i (rowMap idx k' s u η)) (stdPi n) ∧
    ∫ η, η (idx i j) * F i (rowMap idx k' s u η) ∂(stdPi n)
      = k' * s * u j * ∫ η, D i (rowMap idx k' s u η) ∂(stdPi n) := by
  set L := rowMap idx k' s u
  have hC : 0 ≤ C := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hb i 0)) (by positivity)
  have hgrow : ∀ η : Fin n → ℝ, (1 + ‖L η‖) ^ q ≤ (1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q := fun η => by
    rw [← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ q
    nlinarith [L.le_opNorm η, norm_nonneg L, norm_nonneg η]
  have hb2 : ∀ (g : (Fin p → ℝ) → ℝ), (∀ h, |g h| ≤ C * (1 + ‖h‖) ^ q) →
      ∀ η, |g (L η)| ≤ C * (1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q := fun g hg η => by
    calc |g (L η)| ≤ C * ((1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q) := (hg _).trans (by gcongr; exact hgrow η)
      _ = C * (1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q := by ring
  have hcont : Continuous fun η => F i (L η) := (hFc i).comp L.continuous
  have hint1 : Integrable (fun η => η (idx i j) * F i (L η)) (stdPi n) :=
    integrable_stdPi_of_growth ((continuous_apply _).mul hcont).aestronglyMeasurable
      (C := C * (1 + ‖L‖) ^ q) (r := q + 1) fun η => by
        rw [abs_mul, pow_succ]
        have h1 : |η (idx i j)| ≤ 1 + ‖η‖ := by
          have := norm_le_pi_norm η (idx i j)
          rw [Real.norm_eq_abs] at this
          linarith
        calc |η (idx i j)| * |F i (L η)| ≤ (1 + ‖η‖) * (C * (1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q) :=
              mul_le_mul h1 (hb2 _ (hb i) η) (abs_nonneg _) (by positivity)
          _ = C * (1 + ‖L‖) ^ q * ((1 + ‖η‖) ^ q * (1 + ‖η‖)) := by ring
  refine ⟨hint1, ?_⟩
  cases n with
  | zero => exact (idx i j).elim0
  | succ n =>
  have hint2 : Integrable (fun η => D i (L η)) (stdPi (n + 1)) :=
    integrable_stdPi_of_growth ((hDm i).comp L.continuous.measurable).aestronglyMeasurable (hb2 _ (hb' i))
  rw [integral_stdPi_insertNth (idx i j) hint1, integral_stdPi_insertNth (idx i j) hint2, ← integral_const_mul]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp only [Fin.insertNth_apply_same]
  set c := k' * s * u j
  set h0 := L (Fin.insertNth (α := fun _ => ℝ) (idx i j) 0 y)
  have hline : ∀ t, L (Fin.insertNth (α := fun _ => ℝ) (idx i j) t y) = h0 + (t * c) • (Pi.single i 1 : Fin p → ℝ) :=
    fun t => rowMap_insertNth hidx k' s u i j t y
  simp only [hline]
  -- the univariate identity along t, with derivative c D_i off a countable set
  set E := {τ : ℝ | ¬ HasDerivAt (fun τ => F i (h0 + τ • Pi.single i 1)) (D i (h0 + τ • Pi.single i 1)) τ}
  have hS : ({t : ℝ | c ≠ 0 ∧ t * c ∈ E}).Countable := by
    by_cases hc : c = 0
    · simp [hc]
    · refine ((hFd i h0).preimage (f := fun t => t * c) (mul_left_injective₀ hc)).mono fun t ht => ht.2
  have hd : ∀ t ∉ {t : ℝ | c ≠ 0 ∧ t * c ∈ E}, HasDerivAt (fun t => F i (h0 + (t * c) • Pi.single i 1))
      (c * D i (h0 + (t * c) • Pi.single i 1)) t := fun t ht => by
    by_cases hc : c = 0
    · simp only [hc, mul_zero, zero_smul, add_zero, zero_mul]
      exact hasDerivAt_const _ _
    · have hτ : HasDerivAt (fun τ => F i (h0 + τ • Pi.single i 1)) (D i (h0 + (t * c) • Pi.single i 1)) (t * c) := by
        by_contra hn
        exact ht ⟨hc, hn⟩
      have := hτ.comp t ((hasDerivAt_id t).mul_const c)
      simpa [Function.comp_def, mul_comm] using this
  have hgb : ∀ (g : (Fin p → ℝ) → ℝ), (∀ h, |g h| ≤ C * (1 + ‖h‖) ^ q) → ∀ t : ℝ,
      |g (h0 + (t * c) • (Pi.single i 1 : Fin p → ℝ))| ≤ C * (1 + ‖h0‖) ^ q * (1 + |c|) ^ q * (1 + |t|) ^ q :=
    fun g hg t => by
      refine (hg _).trans ?_
      have hn : ‖(Pi.single i 1 : Fin p → ℝ)‖ ≤ 1 := by
        rw [pi_norm_le_iff_of_nonneg zero_le_one]
        intro a
        by_cases ha : a = i
        · subst ha
          simp
        · simp [ha]
      have h1 : 1 + ‖h0 + (t * c) • (Pi.single i 1 : Fin p → ℝ)‖ ≤ (1 + ‖h0‖) * (1 + |c|) * (1 + |t|) := by
        have := norm_add_le h0 ((t * c) • (Pi.single i 1 : Fin p → ℝ))
        rw [norm_smul, Real.norm_eq_abs, abs_mul] at this
        have := mul_le_mul_of_nonneg_left hn (by positivity : 0 ≤ |t| * |c|)
        nlinarith [norm_nonneg h0, abs_nonneg t, abs_nonneg c, mul_nonneg (abs_nonneg t) (abs_nonneg c),
          mul_nonneg (norm_nonneg h0) (abs_nonneg c), mul_nonneg (norm_nonneg h0) (abs_nonneg t),
          mul_nonneg (mul_nonneg (norm_nonneg h0) (abs_nonneg c)) (abs_nonneg t)]
      calc C * (1 + ‖h0 + (t * c) • (Pi.single i 1 : Fin p → ℝ)‖) ^ q
          ≤ C * ((1 + ‖h0‖) * (1 + |c|) * (1 + |t|)) ^ q := by gcongr
        _ = C * (1 + ‖h0‖) ^ q * (1 + |c|) ^ q * (1 + |t|) ^ q := by rw [mul_pow, mul_pow]; ring
  set C' := C * (1 + ‖h0‖) ^ q * (1 + |c|) ^ q * (1 + |c|)
  have hC' : C * (1 + ‖h0‖) ^ q * (1 + |c|) ^ q ≤ C' := le_mul_of_one_le_right (by positivity)
    (by linarith [abs_nonneg c])
  have hFline := hgb (F i) (hb i)
  have h := stein_gaussianReal_off 1 hS (f := fun t => F i (h0 + (t * c) • Pi.single i 1))
    ((hFc i).comp (by fun_prop)) hd
    (measurable_const.mul ((hDm i).comp (by fun_prop))) (C := C') (q := q)
    (fun t => (hFline t).trans (by gcongr))
    (fun t => by
      rw [abs_mul]
      calc |c| * |D i (h0 + (t * c) • Pi.single i 1)|
          ≤ (1 + |c|) * (C * (1 + ‖h0‖) ^ q * (1 + |c|) ^ q * (1 + |t|) ^ q) :=
            mul_le_mul (by linarith) (hgb (D i) (hb' i) t) (abs_nonneg _) (by positivity)
        _ = C' * (1 + |t|) ^ q := by ring)
  rw [h, NNReal.coe_one, one_mul, integral_const_mul]

/-- The Z-dot term on N(0, I_n) with W_il = s η_(idx i l), idx injective. -/
lemma zdot_stdPi {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k k' s C : ℝ) (q : ℕ) (u : Fin m → ℝ) (F D : Fin p → (Fin p → ℝ) → ℝ) (hFc : ∀ i, Continuous (F i))
    (hDm : ∀ i, Measurable (D i))
    (hFd : ∀ i h, {t : ℝ | ¬ HasDerivAt (fun τ => F i (h + τ • Pi.single i 1)) (D i (h + t • Pi.single i 1)) t}.Countable)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |D i h| ≤ C * (1 + ‖h‖) ^ q) (j : Fin m) :
    ∫ η, Ops.linearT k (fun i l => s * η (idx i l)) (fun i => F i (Ops.linear k' (fun i l => s * η (idx i l)) u)) j
        ∂(stdPi n)
      = k * k' * s ^ 2 * u j * ∑ i, ∫ η, D i (Ops.linear k' (fun i l => s * η (idx i l)) u) ∂(stdPi n) := by
  have h := fun i => entry_stein hidx k' s C q u F D hFc hDm hFd hb hb' i j
  simp only [← rowMap_apply idx k' s u, Ops.linearT_apply]
  have heq : ∀ η : Fin n → ℝ, (∑ i, F i (rowMap idx k' s u η) * (s * η (idx i j))) * k
      = ∑ i, k * s * (η (idx i j) * F i (rowMap idx k' s u η)) := fun η => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [heq]
  rw [integral_finsetSum _ fun i _ => (h i).1.const_mul (k * s)]
  simp only [integral_const_mul, (h _).2, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The u-coordinate of the use, W^T x read against u, for x coordinatewise in h: its variance is k² times the
    sum of the rows' variances (the rows of W are independent). -/
lemma zdot_variance_stdPi {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k k' s C : ℝ) (q : ℕ) (u : Fin m → ℝ) (φ : Fin p → ℝ → ℝ) (hφc : ∀ i, Continuous (φ i))
    (hb : ∀ i x, |φ i x| ≤ C * (1 + |x|) ^ q) :
    variance (fun η => ∑ j, u j * Ops.linearT k (fun i l => s * η (idx i l))
        (fun i => φ i (Ops.linear k' (fun i l => s * η (idx i l)) u i)) j) (stdPi n)
      = k ^ 2 * ∑ i, variance (fun η => Ops.linear 1 (fun i l => s * η (idx i l)) u i
          * φ i (Ops.linear k' (fun i l => s * η (idx i l)) u i)) (stdPi n) := by
  set r : Fin p → (Fin n → ℝ) → ℝ := fun i η => Ops.linear 1 (fun i l => s * η (idx i l)) u i
  set ψ : Fin p → ℝ → ℝ := fun i t => t * φ i (t * k')
  have hlin : ∀ η i, Ops.linear k' (fun i l => s * η (idx i l)) u i = r i η * k' := fun η i => by
    simp [r, Ops.linear_apply]
  have hpt : (fun η => ∑ j, u j * Ops.linearT k (fun i l => s * η (idx i l))
        (fun i => φ i (Ops.linear k' (fun i l => s * η (idx i l)) u i)) j)
      = fun η => k * (∑ i, fun η => ψ i (r i η)) η := by
    funext η
    simp only [hlin, Ops.linearT_apply, Finset.sum_apply, ψ, r, Ops.linear_apply, Finset.mul_sum,
      Finset.sum_mul, mul_one]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun l _ => by ring
  have hpt' : ∀ i, (fun η => Ops.linear 1 (fun i l => s * η (idx i l)) u i
      * φ i (Ops.linear k' (fun i l => s * η (idx i l)) u i)) = fun η => ψ i (r i η) := fun i => by
    funext η
    simp only [hlin, ψ, r]
  rw [hpt, variance_const_mul]
  simp only [hpt']
  congr 1
  -- each r_i reads only the coordinates idx i _, so distinct rows are independent
  have hrm : ∀ i, Measurable (r i) := fun i => by
    simp only [r, Ops.linear_apply]
    fun_prop
  have hψm : ∀ i, Measurable (ψ i) := fun i => by
    simp only [ψ]
    exact (measurable_id.mul ((hφc i).measurable.comp (measurable_id.mul_const k')))
  have hind : ∀ i i', i ≠ i' → IndepFun (r i) (r i') (stdPi n) := fun i i' hne => by
    have hall : iIndepFun (fun a (η : Fin n → ℝ) => η a) (stdPi n) :=
      iIndepFun_pi (μ := fun _ : Fin n => gaussianReal 0 1) (X := fun _ x => x) fun _ => aemeasurable_id
    set S := Finset.univ.image (idx i)
    set T := Finset.univ.image (idx i')
    have hST : Disjoint S T := Finset.disjoint_left.2 fun a ha hb => by
      obtain ⟨l, -, rfl⟩ := Finset.mem_image.1 ha
      obtain ⟨l', -, hl⟩ := Finset.mem_image.1 hb
      exact hne (hidx _ _ _ _ hl).1.symm
    have h2 := hall.indepFun_finset S T hST fun a => measurable_pi_apply a
    have hRS : Measurable fun z : S → ℝ => (∑ l, s * z ⟨idx i l, Finset.mem_image_of_mem _ (Finset.mem_univ l)⟩
        * u l) * 1 := by fun_prop
    have hRT : Measurable fun z : T → ℝ => (∑ l, s * z ⟨idx i' l, Finset.mem_image_of_mem _ (Finset.mem_univ l)⟩
        * u l) * 1 := by fun_prop
    have := h2.comp hRS hRT
    convert this using 1 <;> funext η <;> simp [r, Ops.linear_apply, Function.comp]
  -- polynomial growth gives every row's second moment
  have hmem : ∀ i, MemLp (fun η => ψ i (r i η)) 2 (stdPi n) := fun i => by
    set L := rowMap idx 1 s u
    have hr : ∀ η, |r i η| ≤ ‖L‖ * (1 + ‖η‖) := fun η => by
      have h1 : r i η = L η i := by simp [r, L, rowMap_apply]
      rw [h1, ← Real.norm_eq_abs]
      exact (norm_le_pi_norm (L η) i).trans ((L.le_opNorm η).trans
        (mul_le_mul_of_nonneg_left (by linarith) (norm_nonneg _)))
    have hC : 0 ≤ C := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hb i 0)) (by positivity)
    have := memLp_stdPi_of_growth (q := 2) two_pos ((hψm i).comp (hrm i))
      (C := ‖L‖ * (C * (1 + |k'| * ‖L‖) ^ q)) (p := q + 1) fun η => by
        simp only [Function.comp, ψ, abs_mul]
        have h1 := hr η
        have h2 : |φ i (r i η * k')| ≤ C * (1 + |k'| * ‖L‖) ^ q * (1 + ‖η‖) ^ q := by
          refine (hb i _).trans ?_
          rw [mul_assoc, ← mul_pow]
          gcongr
          rw [abs_mul]
          nlinarith [abs_nonneg k', norm_nonneg L, norm_nonneg η, abs_nonneg (r i η),
            mul_le_mul_of_nonneg_left h1 (abs_nonneg k')]
        calc |r i η| * |φ i (r i η * k')| ≤ (‖L‖ * (1 + ‖η‖)) * (C * (1 + |k'| * ‖L‖) ^ q * (1 + ‖η‖) ^ q) :=
              mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
          _ = ‖L‖ * (C * (1 + |k'| * ‖L‖) ^ q) * (1 + ‖η‖) ^ (q + 1) := by ring
    exact this
  have hsum : (∑ i, fun η => ψ i (r i η)) = ∑ i ∈ Finset.univ, fun η => ψ i (r i η) := rfl
  rw [hsum, IndepFun.variance_sum (fun i _ => hmem i)
    (fun i _ i' _ hne => (hind i i' hne).comp (hψm i) (hψm i'))]

/-- Measure.pi over the entries (Fin p × Fin m) as N(0, I_(p m)) relabelled. -/
lemma entries_measurePreserving (p m : ℕ) :
    MeasurePreserving (MeasurableEquiv.piCongrLeft (fun _ => ℝ) finProdFinEquiv.symm) (stdPi (p * m))
      (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) :=
  measurePreserving_piCongrLeft (fun _ : Fin p × Fin m => gaussianReal 0 1) finProdFinEquiv.symm

lemma entries_apply (p m : ℕ) (η : Fin (p * m) → ℝ) (a : Fin p × Fin m) :
    MeasurableEquiv.piCongrLeft (fun _ => ℝ) finProdFinEquiv.symm η a = η (finProdFinEquiv a) := by
  conv_lhs => rw [show a = finProdFinEquiv.symm (finProdFinEquiv a) from (finProdFinEquiv.symm_apply_apply a).symm]
  exact Equiv.piCongrLeft_apply_apply (fun _ => ℝ) finProdFinEquiv.symm η (finProdFinEquiv a)

lemma entries_injective (p m : ℕ) (i : Fin p) (l : Fin m) (i' : Fin p) (l' : Fin m)
    (h : finProdFinEquiv (i, l) = finProdFinEquiv (i', l')) : i = i' ∧ l = l' := by
  simpa using finProdFinEquiv.injective h

end TensorEngine.TransposeStein

namespace TensorEngine

open TransposeStein Programs

/-- `transpose_reuse_stein`'s mean, on the entries' law `Measure.pi` over Fin p × Fin m. -/
theorem transpose_reuse_stein_pi (p m q : ℕ) (k k' s C : ℝ) (u : Fin m → ℝ) (F D : Fin p → (Fin p → ℝ) → ℝ)
    (hFc : ∀ i, Continuous (F i)) (hDm : ∀ i, Measurable (D i))
    (hFd : ∀ i h, {t : ℝ | ¬ HasDerivAt (fun τ => F i (h + τ • Pi.single i 1)) (D i (h + t • Pi.single i 1)) t}.Countable)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |D i h| ≤ C * (1 + ‖h‖) ^ q) (j : Fin m) :
    ∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l)) (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)
      = k * k' * s ^ 2 * u j * ∑ i, ∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) := by
  have hmp := entries_measurePreserving p m
  rw [← hmp.integral_comp' (fun ξ => Ops.linearT k (fun i l => s * ξ (i, l))
    (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j)]
  rw [Finset.sum_congr rfl fun i _ =>
    (hmp.integral_comp' (fun ξ => D i (Ops.linear k' (fun i l => s * ξ (i, l)) u))).symm]
  simp only [entries_apply]
  exact zdot_stdPi (idx := fun i l => finProdFinEquiv (i, l)) (entries_injective p m) k k' s C q u F D hFc hDm hFd
    hb hb' j

/-- `transpose_reuse_stein_pi` where the rows' mean derivatives do not cancel (their sum at least p d, each at most
    M d): |E[y_j]| lies within the factor M of |k k'| s² |u_j| p d. -/
theorem transpose_reuse_stein_noncancel (M : ℝ) (p m q : ℕ) (k k' s C d : ℝ) (u : Fin m → ℝ)
    (F D : Fin p → (Fin p → ℝ) → ℝ)
    (hFc : ∀ i, Continuous (F i)) (hDm : ∀ i, Measurable (D i))
    (hFd : ∀ i h, {t : ℝ | ¬ HasDerivAt (fun τ => F i (h + τ • Pi.single i 1)) (D i (h + t • Pi.single i 1)) t}.Countable)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |D i h| ≤ C * (1 + ‖h‖) ^ q)
    (hlo : (p : ℝ) * d ≤ |∑ i, ∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)|)
    (hhi : ∀ i, |∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)| ≤ M * d) (j : Fin m) :
    |k| * |k'| * s ^ 2 * |u j| * ((p : ℝ) * d) ≤ |∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l))
        (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)| ∧
      |∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l))
        (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)|
        ≤ M * (|k| * |k'| * s ^ 2 * |u j| * ((p : ℝ) * d)) := by
  rw [transpose_reuse_stein_pi p m q k k' s C u F D hFc hDm hFd hb hb' j]
  set S := ∑ i, ∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
    ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)
  have habs : |k * k' * s ^ 2 * u j * S| = |k| * |k'| * s ^ 2 * |u j| * |S| := by
    rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg s)]
  have hc : 0 ≤ |k| * |k'| * s ^ 2 * |u j| := by positivity
  have hS : |S| ≤ M * ((p : ℝ) * d) := by
    calc |S| ≤ ∑ i, |∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
            ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin p, M * d := Finset.sum_le_sum fun i _ => hhi i
      _ = M * ((p : ℝ) * d) := by simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  rw [habs]
  constructor
  · exact mul_le_mul_of_nonneg_left hlo hc
  · calc |k| * |k'| * s ^ 2 * |u j| * |S| ≤ |k| * |k'| * s ^ 2 * |u j| * (M * ((p : ℝ) * d)) :=
          mul_le_mul_of_nonneg_left hS hc
      _ = M * (|k| * |k'| * s ^ 2 * |u j| * ((p : ℝ) * d)) := by ring

/-- `transpose_reuse_stein_pi` averaged over (u, F, D) drawn on Ω' independently of W (the product law; Fubini). -/
theorem transpose_reuse_stein_prod {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [SFinite μ'] (p m : ℕ)
    (q : Ω' → ℕ) (k k' s : ℝ) (C : Ω' → ℝ) (u : Ω' → Fin m → ℝ) (F D : Ω' → Fin p → (Fin p → ℝ) → ℝ)
    (hFc : ∀ ω i, Continuous (F ω i)) (hDm : ∀ ω i, Measurable (D ω i))
    (hFd : ∀ ω i h, {t : ℝ | ¬ HasDerivAt (fun τ => F ω i (h + τ • Pi.single i 1))
      (D ω i (h + t • Pi.single i 1)) t}.Countable)
    (hb : ∀ ω i h, |F ω i h| ≤ C ω * (1 + ‖h‖) ^ q ω) (hb' : ∀ ω i h, |D ω i h| ≤ C ω * (1 + ‖h‖) ^ q ω)
    (j : Fin m)
    (hint : Integrable (fun z : Ω' × (Fin p × Fin m → ℝ) => Ops.linearT k (fun i l => s * z.2 (i, l))
      (fun i => F z.1 i (Ops.linear k' (fun i l => s * z.2 (i, l)) (u z.1))) j)
      (μ'.prod (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1))) :
    ∫ z, Ops.linearT k (fun i l => s * z.2 (i, l)) (fun i => F z.1 i (Ops.linear k' (fun i l => s * z.2 (i, l))
        (u z.1))) j ∂(μ'.prod (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1))
      = ∫ ω, k * k' * s ^ 2 * u ω j * ∑ i, ∫ ξ, D ω i (Ops.linear k' (fun i l => s * ξ (i, l)) (u ω))
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) ∂μ' := by
  rw [integral_prod _ hint]
  exact integral_congr_ae (Eventually.of_forall fun ω =>
    transpose_reuse_stein_pi p m (q ω) k k' s (C ω) (u ω) (F ω) (D ω) (hFc ω) (hDm ω) (hFd ω) (hb ω) (hb' ω) j)

/-- For F coordinatewise (F_i(h) = φ_i(h_i)), the variance of ⟨Wᵀ F(h), u⟩ is k² ∑_i Var[(W u)_i φ_i(h_i)]. -/
theorem transpose_reuse_stein_variance (p m q : ℕ) (k k' s C : ℝ) (u : Fin m → ℝ) (φ : Fin p → ℝ → ℝ)
    (hφc : ∀ i, Continuous (φ i)) (hb : ∀ i x, |φ i x| ≤ C * (1 + |x|) ^ q) :
    variance (fun ξ => ∑ j, u j * Ops.linearT k (fun i l => s * ξ (i, l))
        (fun i => φ i (Ops.linear k' (fun i l => s * ξ (i, l)) u i)) j)
        (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)
      = k ^ 2 * ∑ i, variance (fun ξ => Ops.linear 1 (fun i l => s * ξ (i, l)) u i
          * φ i (Ops.linear k' (fun i l => s * ξ (i, l)) u i))
          (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) := by
  have hmp := entries_measurePreserving p m
  have hm : ∀ (f : (Fin p × Fin m → ℝ) → ℝ), Continuous f →
      AEMeasurable f (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) :=
    fun f hf => hf.measurable.aemeasurable
  have hc1 : ∀ i (c : ℝ), Continuous fun ξ : Fin p × Fin m → ℝ => Ops.linear c (fun i l => s * ξ (i, l)) u i :=
    fun i c => by
      simp only [Ops.linear_apply]
      fun_prop
  have hcφ : ∀ i (c : ℝ), Continuous fun ξ : Fin p × Fin m → ℝ => φ i (Ops.linear c (fun i l => s * ξ (i, l)) u i) :=
    fun i c => (hφc i).comp (hc1 i c)
  have hcy : Continuous fun ξ : Fin p × Fin m → ℝ => ∑ j, u j * Ops.linearT k (fun i l => s * ξ (i, l))
      (fun i => φ i (Ops.linear k' (fun i l => s * ξ (i, l)) u i)) j := by
    simp only [Ops.linearT_apply]
    exact continuous_finsetSum _ fun j _ => continuous_const.mul
      ((continuous_finsetSum _ fun i _ => (hcφ i k').mul (by fun_prop)).mul continuous_const)
  rw [← hmp.variance_fun_comp (hm _ hcy)]
  rw [Finset.sum_congr rfl fun i _ => (hmp.variance_fun_comp (f := fun ξ => Ops.linear 1 (fun i l => s * ξ (i, l)) u i
    * φ i (Ops.linear k' (fun i l => s * ξ (i, l)) u i)) (hm _ ((hc1 i 1).mul (hcφ i k')))).symm]
  simp only [entries_apply]
  exact zdot_variance_stdPi (idx := fun i l => finProdFinEquiv (i, l)) (entries_injective p m) k k' s C q u φ hφc hb

end TensorEngine
