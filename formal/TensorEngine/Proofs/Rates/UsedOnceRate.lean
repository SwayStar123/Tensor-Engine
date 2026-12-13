import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.Rates.UsedOnceRepr
import TensorEngine.Proofs.Rates.UsedOnceIdeal
import TensorEngine.Proofs.Rates.UsedOnceOrtho
import TensorEngine.Proofs.Rates.UsedOnceStep

/-! The used-once init rate: the strong induction E (r̂_k − r*_k)² ≤ e_k²/n in ξ-space (pathwise coupling
`abs_rHat_sub_le`, martingale orthogonality `lintegral_ms_mix`, the ideal program `xi_ideal_rms_dev`, L² Minkowski),
then the two conjuncts of `used_once_init_rate`, transported to `Limits.gvars` by `lintegral_gvars_eq`. -/

open MeasureTheory ProbabilityTheory ENNReal

noncomputable section

namespace TensorEngine.Rates

open Limits

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ)

/-! ### Columns and the root scales as functions of ξ -/

theorem xiRow_apply (n : ℕ) : ∀ (k : ℕ) (ξ : XSpace n k) (i : Fin n) (j : Fin k),
    xiRow n k ξ i j = XSpace.col j ξ i
  | 0, _, _, j => j.elim0
  | k + 1, ξ, i, j => by
    induction j using Fin.lastCases with
    | last => simp [xiRow, Programs.snocCol]
    | cast j => simp [xiRow, Programs.snocCol, xiRow_apply n k]

theorem XSpace.ext_col {n : ℕ} : ∀ {k : ℕ} {ξ ξ' : XSpace n k},
    (∀ i, XSpace.col i ξ = XSpace.col i ξ') → ξ = ξ'
  | 0, _, _, _ => rfl
  | k + 1, ξ, ξ', h =>
    Prod.ext (XSpace.ext_col fun i => by simpa using h i.castSucc) (by simpa using h (Fin.last k))

/-- r̂_j as a function of the columns (it only reads the first j). -/
def rCol : {k : ℕ} → Fin k → XSpace n k → ℝ
  | k + 1, j => if h : j.val = k then fun ξ => rHat σ φ n k ξ.1 else fun ξ => rCol ⟨j, by omega⟩ ξ.1

@[simp] theorem rCol_last (k : ℕ) (ξ : XSpace n (k + 1)) :
    rCol σ φ n (Fin.last k) ξ = rHat σ φ n k ξ.1 := by
  simp [rCol]

@[simp] theorem rCol_castSucc {k : ℕ} (j : Fin k) (ξ : XSpace n (k + 1)) :
    rCol σ φ n j.castSucc ξ = rCol σ φ n j ξ.1 := by
  have h' : j.val ≠ k := j.isLt.ne
  simp [rCol, h']

theorem measurable_rHat (hφ : ∀ k, Continuous (φ k)) (k : ℕ) : Measurable (rHat σ φ n k) := by
  unfold rHat
  refine Measurable.const_mul (Measurable.sqrt ?_) _
  simp only [Ops.meanSquare_eq]
  exact (Finset.measurable_sum _ fun j _ => ((hφ k).measurable.comp
    ((measurable_pi_apply j).comp (measurable_gHat σ φ n hφ k))).pow_const 2).div_const _

theorem measurable_rCol (hφ : ∀ k, Continuous (φ k)) {k : ℕ} (j : Fin k) :
    Measurable (rCol σ φ n j : XSpace n k → ℝ) := by
  induction k with
  | zero => exact j.elim0
  | succ k ih =>
    induction j using Fin.lastCases with
    | last =>
      have : (rCol σ φ n (Fin.last k) : XSpace n (k + 1) → ℝ) = fun ξ => rHat σ φ n k ξ.1 :=
        funext (rCol_last σ φ n k)
      rw [this]
      exact (measurable_rHat σ φ n hφ k).comp measurable_fst
    | cast j =>
      have : (rCol σ φ n j.castSucc : XSpace n (k + 1) → ℝ) = fun ξ => rCol σ φ n j ξ.1 :=
        funext (rCol_castSucc σ φ n j)
      rw [this]
      exact (ih j).comp measurable_fst

theorem dependsBefore_rCol : ∀ {k : ℕ} (j : Fin k), XSpace.DependsBefore j (rCol σ φ n j : XSpace n k → ℝ)
  | 0, j => j.elim0
  | k + 1, j => by
    induction j using Fin.lastCases with
    | last =>
      intro ξ ξ' h
      have : ξ.1 = ξ'.1 := XSpace.ext_col fun i => by
        simpa using h i.castSucc (Fin.castSucc_lt_last i)
      simp [this]
    | cast j =>
      intro ξ ξ' h
      rw [rCol_castSucc, rCol_castSucc]
      refine dependsBefore_rCol j ξ.1 ξ'.1 fun i hi => ?_
      have := h i.castSucc (Fin.castSucc_lt_castSucc_iff.2 hi)
      simpa using this

theorem gHat_eq : ∀ (k : ℕ) (Ξ : XSpace n k) (i : Fin n) (j : Fin k),
    gHat σ φ n k Ξ i j = rCol σ φ n j Ξ * XSpace.col j Ξ i
  | 0, _, _, j => j.elim0
  | k + 1, Ξ, i, j => by
    induction j using Fin.lastCases with
    | last => rw [gHat_succ_last, rCol_last, XSpace.col_last]
    | cast j => rw [gHat_succ_castSucc, rCol_castSucc, XSpace.col_castSucc, gHat_eq k]

/-- The lower integral of a function of r̂_j over the first k columns only sees the first j. -/
theorem lintegral_rCol (hφ : ∀ k, Continuous (φ k)) {F : ℝ → ℝ≥0∞} (hF : Measurable F) :
    ∀ (k : ℕ) (j : Fin k), ∫⁻ ξ, F (rCol σ φ n j ξ) ∂xiLaw n k
      = ∫⁻ ξ, F (rHat σ φ n j.val ξ) ∂xiLaw n j.val
  | 0, j => j.elim0
  | k + 1, j => by
    induction j using Fin.lastCases with
    | last =>
      simp only [rCol_last]
      exact lintegral_xiLaw_fst (H := fun ξ => F (rHat σ φ n k ξ)) (hF.comp (measurable_rHat σ φ n hφ k))
    | cast j =>
      simp only [rCol_castSucc]
      rw [lintegral_xiLaw_fst (H := fun ξ => F (rCol σ φ n j ξ)) (hF.comp (measurable_rCol σ φ n hφ j))]
      exact lintegral_rCol hφ hF k j

/-! ### The limit variances and the constants e_j -/

theorem gaussIter_nonneg : ∀ (k : ℕ) (v : Fin k → NNReal) (ψ : (Fin k → ℝ) → ℝ), (∀ u, 0 ≤ ψ u) →
    0 ≤ gaussIter k v ψ
  | 0, _, _, h => h _
  | k + 1, _, _, h => gaussIter_nonneg k _ _ fun _ => integral_nonneg fun _ => h _

theorem uoG_nonneg (k : ℕ) : 0 ≤ uoG σ φ k := gaussIter_nonneg k _ _ fun _ => sq_nonneg _

/-- r*_j = √v_j = |σ_j| √G_j. -/
theorem sqrt_progVar : ∀ (k : ℕ) (j : Fin k),
    (NNReal.sqrt (progVar σ φ k j) : ℝ) = |σ j| * Real.sqrt (uoG σ φ j.val)
  | 0, j => j.elim0
  | k + 1, j => by
    induction j using Fin.lastCases with
    | last =>
      have h : progVar σ φ (k + 1) (Fin.last k)
          = (σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)).toNNReal := by simp [progVar]
      have h0 : 0 ≤ σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2) :=
        mul_nonneg (sq_nonneg _) (uoG_nonneg σ φ k)
      rw [h, Real.coe_sqrt, Real.coe_toNNReal _ h0, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
      rfl
    | cast j =>
      have h : progVar σ φ (k + 1) j.castSucc = progVar σ φ k j := by simp [progVar]
      rw [h, sqrt_progVar k j]
      rfl

variable (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ)

theorem uoE_apply : ∀ (k : ℕ) (j : Fin k),
    uoE σ φ Lφ w k j = |σ j| * uoX σ φ Lφ w j.val (uoE σ φ Lφ w j.val)
  | 0, j => j.elim0
  | k + 1, j => by
    induction j using Fin.lastCases with
    | last => exact uoE_succ_last σ φ Lφ w k
    | cast j =>
      rw [uoE_succ_castSucc]
      exact uoE_apply k j

/-- Lφ_k only matters through |Lφ_k|: if w_k ≠ 0 the Lipschitz hypothesis forces Lφ_k ≥ 0. -/
theorem abs_Lφ_mul_sqrt
    (hlip : ∀ k (u u' : Fin k → ℝ), |φ k u - φ k u'| ≤ Lφ k * |∑ j, w k j * (u j - u' j)|) (k : ℕ)
    (e : Fin k → ℝ) :
    |Lφ k| * Real.sqrt (∑ j, w k j ^ 2 * e j ^ 2) = Lφ k * Real.sqrt (∑ j, w k j ^ 2 * e j ^ 2) := by
  by_cases hw : ∀ j, w k j = 0
  · simp [hw]
  · obtain ⟨j, hj⟩ := not_forall.1 hw
    have h := hlip k (Pi.single j (1 / w k j)) 0
    simp [Pi.single_apply, hj] at h
    rw [abs_of_nonneg ((abs_nonneg _).trans h)]

/-! ### Arithmetic and one-line integral lemmas -/

theorem minkowski_arith {L S B : ℝ} {m : ℝ} (hL : 0 ≤ L) (hm : 0 < m) :
    (Real.sqrt (L ^ 2 * (S / m)) + Real.sqrt (B / m)) ^ 2 = (L * Real.sqrt S + Real.sqrt B) ^ 2 / m := by
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hL, Real.sqrt_div' _ hm.le, Real.sqrt_div' _ hm.le]
  rw [← mul_div_assoc, ← add_div, div_pow, Real.sq_sqrt hm.le]

theorem lintegral_sq_mul_sqrt_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (L : ℝ) (f : Ω → ℝ)
    (hf : ∀ ω, 0 ≤ f ω) {S : ℝ} (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal S) :
    ∫⁻ ω, ENNReal.ofReal ((L * Real.sqrt (f ω)) ^ 2) ∂μ ≤ ENNReal.ofReal (L ^ 2 * S) := by
  have e : ∀ ω, ENNReal.ofReal ((L * Real.sqrt (f ω)) ^ 2)
      = ENNReal.ofReal (L ^ 2) * ENNReal.ofReal (f ω) := fun ω => by
    rw [← ENNReal.ofReal_mul (sq_nonneg _), mul_pow, Real.sq_sqrt (hf ω)]
  simp_rw [e]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ENNReal.ofReal_mul (sq_nonneg _)]
  gcongr

theorem ms_eq_meanSquare {n : ℕ} (v : Fin n → ℝ) : Programs.Stab.ms v = Ops.meanSquare n v := by
  rw [Ops.meanSquare_eq]
  rfl

/-! ### The induction -/

variable {σ φ Lφ w n}

/-- E (r̂_k − r*_k)² ≤ e_k² / n, r*_k = |σ_k| √G_k and e_k = |σ_k| X_k. -/
def RateAt (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ) (n k : ℕ) : Prop :=
  ∫⁻ ξ, ENNReal.ofReal ((rHat σ φ n k ξ - |σ k| * Real.sqrt (uoG σ φ k)) ^ 2) ∂(xiLaw n k)
    ≤ ENNReal.ofReal ((|σ k| * uoX σ φ Lφ w k (uoE σ φ Lφ w k)) ^ 2 / n)

/-- Martingale orthogonality with the rate hypotheses: E ms(Σ_j c_j (r̂_j − r*_j) Ξ_j) ≤ Σ c_j² e_j² / n. -/
theorem ms_mix_le (hφ : ∀ k, Continuous (φ k)) (hn : 0 < n) (k : ℕ)
    (ih : ∀ j < k, RateAt σ φ Lφ w n j) (c : Fin k → ℝ) :
    ∫⁻ ξ, ENNReal.ofReal (Ops.meanSquare n fun i => ∑ j, c j *
        ((rCol σ φ n j ξ - (NNReal.sqrt (progVar σ φ k j) : ℝ)) * XSpace.col j ξ i)) ∂(xiLaw n k)
      ≤ ENNReal.ofReal ((∑ j, c j ^ 2 * uoE σ φ Lφ w k j ^ 2) / n) := by
  have hmix := lintegral_ms_mix hn k c (fun j ξ => rCol σ φ n j ξ - (NNReal.sqrt (progVar σ φ k j) : ℝ))
    (fun j => (measurable_rCol σ φ n hφ j).sub_const _)
    (fun j ξ ξ' h => by simp [dependsBefore_rCol σ φ n j ξ ξ' h])
  simp only [mul_assoc] at hmix
  rw [hmix]
  have hj : ∀ j : Fin k, ∫⁻ ξ, ENNReal.ofReal ((rCol σ φ n j ξ - (NNReal.sqrt (progVar σ φ k j) : ℝ)) ^ 2)
      ∂(xiLaw n k) ≤ ENNReal.ofReal (uoE σ φ Lφ w k j ^ 2 / n) := fun j => by
    rw [lintegral_rCol σ φ n hφ (F := fun x => ENNReal.ofReal ((x - (NNReal.sqrt (progVar σ φ k j) : ℝ)) ^ 2))
      (by fun_prop) k j, sqrt_progVar, uoE_apply σ φ Lφ w k j]
    exact ih j.val j.isLt
  calc ∑ j, ENNReal.ofReal (c j ^ 2) * ∫⁻ ξ, ENNReal.ofReal
        ((rCol σ φ n j ξ - (NNReal.sqrt (progVar σ φ k j) : ℝ)) ^ 2) ∂(xiLaw n k)
      ≤ ∑ j, ENNReal.ofReal (c j ^ 2) * ENNReal.ofReal (uoE σ φ Lφ w k j ^ 2 / n) :=
        Finset.sum_le_sum fun j _ => by gcongr; exact hj j
    _ = ENNReal.ofReal ((∑ j, c j ^ 2 * uoE σ φ Lφ w k j ^ 2) / n) := by
        simp_rw [← ENNReal.ofReal_mul (sq_nonneg _)]
        rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity, Finset.sum_div]
        congr 1
        exact Finset.sum_congr rfl fun j _ => by ring

/-- (1) in ξ-space: the stage's RMS from the rates of the earlier root scales. -/
theorem stage_dev
    (hlip : ∀ k (u u' : Fin k → ℝ), |φ k u - φ k u'| ≤ Lφ k * |∑ j, w k j * (u j - u' j)|)
    (hn : 0 < n) (k : ℕ) (ih : ∀ j < k, RateAt σ φ Lφ w n j) :
    ∫⁻ ξ, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n fun i => φ k (gHat σ φ n k ξ i))
        - Real.sqrt (uoG σ φ k)) ^ 2) ∂(xiLaw n k)
      ≤ ENNReal.ofReal (uoX σ φ Lφ w k (uoE σ φ Lφ w k) ^ 2 / n) := by
  have hφ : ∀ k, Continuous (φ k) := fun k => (pseudoLipschitz_of_lip_functional (w k) (hlip k)).continuous
  have hm : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  set r : Fin k → ℝ := fun j => (NNReal.sqrt (progVar σ φ k j) : ℝ) with hr
  set L' := |Lφ k| with hL'
  set d : XSpace n k → Fin n → ℝ := fun ξ i => ∑ j, w k j * ((rCol σ φ n j ξ - r j) * XSpace.col j ξ i) with hd
  set xs : XSpace n k → Fin n → ℝ := fun ξ i => φ k fun j => r j * XSpace.col j ξ i with hxs
  set a : XSpace n k → ℝ := fun ξ => L' * Real.sqrt (Ops.meanSquare n (d ξ)) with ha
  set b : XSpace n k → ℝ := fun ξ => |Real.sqrt (Ops.meanSquare n (xs ξ)) - Real.sqrt (uoG σ φ k)| with hb
  have hcol : ∀ i j, Measurable fun ξ : XSpace n k => XSpace.col j ξ i := fun i j => XSpace.measurable_col_apply j i
  have hdm : Measurable fun ξ => Ops.meanSquare n (d ξ) := by
    refine measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_)
    exact Finset.measurable_sum _ fun j _ =>
      measurable_const.mul (((measurable_rCol σ φ n hφ j).sub_const _).mul (hcol i j))
  have hxm : Measurable fun ξ => Ops.meanSquare n (xs ξ) := by
    refine measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_)
    exact (hφ k).measurable.comp (measurable_pi_iff.2 fun j => measurable_const.mul (hcol i j))
  have ham : Measurable a := measurable_const.mul hdm.sqrt
  have hbm : Measurable b := (hxm.sqrt.sub_const _).abs
  have hpath : ∀ ξ, (Real.sqrt (Ops.meanSquare n fun i => φ k (gHat σ φ n k ξ i)) - Real.sqrt (uoG σ φ k)) ^ 2
      ≤ (a ξ + b ξ) ^ 2 := by
    intro ξ
    have hlip' : ∀ u u', |φ k u - φ k u'| ≤ L' * |∑ j, w k j * (u j - u' j)| := fun u u' =>
      (hlip k u u').trans (mul_le_mul_of_nonneg_right (le_abs_self _) (abs_nonneg _))
    have hp := abs_rHat_sub_le (n := n) (k := k) 1 L' (uoG σ φ k) (abs_nonneg _) (φ k) (w k) hlip'
      (fun j => rCol σ φ n j ξ) r (fun j => XSpace.col j ξ) (xs ξ) (fun i => rfl)
    simp only [abs_one, one_mul, ms_eq_meanSquare] at hp
    have hx : (fun i => φ k (gHat σ φ n k ξ i)) = fun i => φ k fun j => rCol σ φ n j ξ * XSpace.col j ξ i := by
      funext i
      congr 1
      funext j
      exact gHat_eq σ φ n k ξ i j
    rw [hx]
    calc _ = |_| ^ 2 := (sq_abs _).symm
      _ ≤ (a ξ + b ξ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hp 2
  have hA : ∫⁻ ξ, ENNReal.ofReal (a ξ ^ 2) ∂(xiLaw n k)
      ≤ ENNReal.ofReal (L' ^ 2 * ((∑ j, w k j ^ 2 * uoE σ φ Lφ w k j ^ 2) / n)) :=
    lintegral_sq_mul_sqrt_le _ L' _ (fun ξ => meanSquare_nonneg _) (ms_mix_le hφ hn k ih (w k))
  have hB : ∫⁻ ξ, ENNReal.ofReal (b ξ ^ 2) ∂(xiLaw n k)
      ≤ ENNReal.ofReal (uoVar σ φ k / uoG σ φ k / n) := by
    have h := xi_ideal_rms_dev σ φ (pseudoLipschitz_of_lip_functional (w k) (hlip k)) hn
    simp_rw [xiRow_apply] at h
    rw [mul_comm, ← div_div] at h
    simp only [hb, sq_abs]
    exact h
  have hM := lintegral_sq_add_le (xiLaw n k) ham.aemeasurable hbm.aemeasurable hA hB
  rw [minkowski_arith (abs_nonneg _) hm, abs_Lφ_mul_sqrt φ Lφ w hlip k] at hM
  exact (lintegral_mono fun ξ => ENNReal.ofReal_le_ofReal (hpath ξ)).trans hM

/-- E (r̂_k − r*_k)² ≤ e_k² / n for every k. -/
theorem rate_at
    (hlip : ∀ k (u u' : Fin k → ℝ), |φ k u - φ k u'| ≤ Lφ k * |∑ j, w k j * (u j - u' j)|)
    (hn : 0 < n) : ∀ k, RateAt σ φ Lφ w n k := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    have h := stage_dev hlip hn k ih
    have e : ∀ ξ : XSpace n k, (rHat σ φ n k ξ - |σ k| * Real.sqrt (uoG σ φ k)) ^ 2
        = σ k ^ 2 * (Real.sqrt (Ops.meanSquare n fun i => φ k (gHat σ φ n k ξ i))
          - Real.sqrt (uoG σ φ k)) ^ 2 := fun ξ => by
      rw [rHat, ← mul_sub, mul_pow, sq_abs]
    unfold RateAt
    simp_rw [e, ENNReal.ofReal_mul (sq_nonneg _)]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, mul_pow, sq_abs, mul_div_assoc,
      ENNReal.ofReal_mul (sq_nonneg _)]
    gcongr

/-! ### The theorem -/

theorem measurable_gvars_rms (k : ℕ) (a : Fin k → ℝ) (c : ℝ) :
    Measurable fun g : Fin n → Fin k → ℝ => ENNReal.ofReal
      ((Real.sqrt (Ops.meanSquare n fun i => ∑ j, a j * g i j) - c) ^ 2) := by
  refine ENNReal.measurable_ofReal.comp ((Measurable.sub_const (Measurable.sqrt
    (measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_))) _).pow_const 2)
  exact Finset.measurable_sum _ fun j _ =>
    measurable_const.mul ((measurable_pi_apply j).comp (measurable_pi_apply i))

/-- **`used_once_init_rate`.** Every used-once program with inputs Lipschitz through one linear functional:
    (1) the input's RMS and (2) the RMS of every fixed linear readout of the first k G-vars concentrate at rate
    n^-½ in L², with the constants `uoX`, `uoRead`. -/
theorem used_once_init_rate
    (hlip : ∀ k (u u' : Fin k → ℝ), |φ k u - φ k u'| ≤ Lφ k * |∑ j, w k j * (u j - u' j)|)
    (n k : ℕ) (hn : 0 < n) :
    ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (fun i => φ k (gvars σ φ n k ω i)))
        - Real.sqrt (uoG σ φ k)) ^ 2) ∂(progLaw n k)
      ≤ ENNReal.ofReal (uoX σ φ Lφ w k (uoE σ φ Lφ w k) ^ 2 / n) ∧
    ∀ a : Fin k → ℝ,
      ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (fun i => ∑ j, a j * gvars σ φ n k ω i j))
          - Real.sqrt (∑ j, a j ^ 2 * (progVar σ φ k j : ℝ))) ^ 2) ∂(progLaw n k)
        ≤ ENNReal.ofReal (uoRead σ φ Lφ w k a ^ 2 / n) := by
  have hφ : ∀ k, Continuous (φ k) := fun k => (pseudoLipschitz_of_lip_functional (w k) (hlip k)).continuous
  have hm : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have ih : ∀ j < k, RateAt σ φ Lφ w n j := fun j _ => rate_at hlip hn j
  refine ⟨?_, fun a => ?_⟩
  · have hF : Measurable fun g : Fin n → Fin k → ℝ => ENNReal.ofReal
        ((Real.sqrt (Ops.meanSquare n fun i => φ k (g i)) - Real.sqrt (uoG σ φ k)) ^ 2) :=
      ENNReal.measurable_ofReal.comp ((Measurable.sub_const (Measurable.sqrt (measurable_meanSquare.comp
        (measurable_pi_iff.2 fun i => (hφ k).measurable.comp (measurable_pi_apply i)))) _).pow_const 2)
    rw [lintegral_gvars_eq σ φ n hφ k hF]
    exact stage_dev hlip hn k ih
  · rw [lintegral_gvars_eq σ φ n hφ k (measurable_gvars_rms (n := n) k a _)]
    set r : Fin k → ℝ := fun j => (NNReal.sqrt (progVar σ φ k j) : ℝ) with hr
    set d : XSpace n k → Fin n → ℝ := fun ξ i => ∑ j, a j * ((rCol σ φ n j ξ - r j) * XSpace.col j ξ i)
      with hd
    set xs : XSpace n k → Fin n → ℝ := fun ξ i => ∑ j, a j * (r j * xiRow n k ξ i j) with hxs
    set A : XSpace n k → ℝ := fun ξ => 1 * Real.sqrt (Ops.meanSquare n (d ξ)) with hA
    set b : XSpace n k → ℝ := fun ξ => |Real.sqrt (Ops.meanSquare n (xs ξ))
      - Real.sqrt (∑ j, a j ^ 2 * (progVar σ φ k j : ℝ))| with hb
    have hcol : ∀ i j, Measurable fun ξ : XSpace n k => XSpace.col j ξ i :=
      fun i j => XSpace.measurable_col_apply j i
    have hdm : Measurable fun ξ => Ops.meanSquare n (d ξ) := by
      refine measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_)
      exact Finset.measurable_sum _ fun j _ =>
        measurable_const.mul (((measurable_rCol σ φ n hφ j).sub_const _).mul (hcol i j))
    have hxm : Measurable fun ξ => Ops.meanSquare n (xs ξ) := by
      refine measurable_meanSquare.comp (measurable_pi_iff.2 fun i => ?_)
      refine Finset.measurable_sum _ fun j _ => measurable_const.mul (measurable_const.mul ?_)
      simp only [xiRow_apply]
      exact hcol i j
    have hAm : Measurable A := measurable_const.mul hdm.sqrt
    have hbm : Measurable b := (hxm.sqrt.sub_const _).abs
    have hpath : ∀ ξ : XSpace n k,
        (Real.sqrt (Ops.meanSquare n fun i => ∑ j, a j * gHat σ φ n k ξ i j)
          - Real.sqrt (∑ j, a j ^ 2 * (progVar σ φ k j : ℝ))) ^ 2 ≤ (A ξ + b ξ) ^ 2 := by
      intro ξ
      set u : Fin n → ℝ := fun i => ∑ j, a j * gHat σ φ n k ξ i j with hu
      have h1 : |Real.sqrt (Ops.meanSquare n u) - Real.sqrt (Ops.meanSquare n (xs ξ))|
          ≤ Real.sqrt (Ops.meanSquare n (d ξ)) := by
        have := abs_sqrt_ms_sub_le u (xs ξ)
        simp only [ms_eq_meanSquare] at this
        refine this.trans_eq ?_
        congr 2
        funext i
        simp only [Pi.sub_apply, hu, hxs, hd, ← Finset.sum_sub_distrib, gHat_eq, xiRow_apply, hr]
        exact Finset.sum_congr rfl fun j _ => by ring
      have hp : |Real.sqrt (Ops.meanSquare n u)
          - Real.sqrt (∑ j, a j ^ 2 * (progVar σ φ k j : ℝ))| ≤ A ξ + b ξ := by
        calc _ = |(Real.sqrt (Ops.meanSquare n u) - Real.sqrt (Ops.meanSquare n (xs ξ)))
              + (Real.sqrt (Ops.meanSquare n (xs ξ)) - Real.sqrt (∑ j, a j ^ 2 * (progVar σ φ k j : ℝ)))| := by
              congr 1
              ring
          _ ≤ _ := abs_add_le _ _
          _ ≤ A ξ + b ξ := add_le_add (by simpa [hA] using h1) le_rfl
      calc _ = |_| ^ 2 := (sq_abs _).symm
        _ ≤ (A ξ + b ξ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hp 2
    have hAi : ∫⁻ ξ, ENNReal.ofReal (A ξ ^ 2) ∂(xiLaw n k)
        ≤ ENNReal.ofReal (1 ^ 2 * ((∑ j, a j ^ 2 * uoE σ φ Lφ w k j ^ 2) / n)) :=
      lintegral_sq_mul_sqrt_le _ 1 _ (fun ξ => meanSquare_nonneg _) (ms_mix_le hφ hn k ih a)
    have hBi : ∫⁻ ξ, ENNReal.ofReal (b ξ ^ 2) ∂(xiLaw n k)
        ≤ ENNReal.ofReal (2 * (∑ j, a j ^ 2 * (progVar σ φ k j : ℝ)) / n) := by
      have h := xi_linear_rms_dev a (progVar σ φ k) hn
      simp only [hb, hxs, hr, sq_abs]
      exact h
    have hM := lintegral_sq_add_le (xiLaw n k) hAm.aemeasurable hbm.aemeasurable hAi hBi
    rw [minkowski_arith zero_le_one hm, one_mul] at hM
    exact (lintegral_mono fun ξ => ENNReal.ofReal_le_ofReal (hpath ξ)).trans hM

end TensorEngine.Rates
