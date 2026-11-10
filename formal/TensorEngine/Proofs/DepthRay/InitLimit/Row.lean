import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail

/-! Block resampling (`resample_map`) and the Gaussian row moments of `rowA` behind the martingale increments. -/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)
open Programs.Stab (ms_nonneg)

/-- The family with block w replaced by Z. -/
def setBlk {M n : ℕ} (Ws : Idx M n → ℝ) (w : Fin M) (Z : Fin n × Fin n → ℝ) : Idx M n → ℝ :=
  fun p => if p.1 = w then Z (p.2.1, p.2.2) else Ws p

lemma measurable_setBlk {M n : ℕ} (w : Fin M) :
    Measurable fun p : (Idx M n → ℝ) × (Fin n × Fin n → ℝ) => setBlk p.1 w p.2 := by
  refine measurable_pi_iff.2 fun p => ?_
  unfold setBlk
  split_ifs
  · exact (measurable_pi_apply _).comp measurable_snd
  · exact (measurable_pi_apply _).comp measurable_fst

lemma setBlk_apply_of_ne {M n : ℕ} (Ws : Idx M n → ℝ) {w : Fin M} (Z : Fin n × Fin n → ℝ) {p : Idx M n}
    (h : p.1 ≠ w) : setBlk Ws w Z p = Ws p := by simp [setBlk, h]

/-- Resampling one block of the iid Gaussian family preserves its law. -/
lemma resample_map {M n : ℕ} (w : Fin M) :
    MeasurePreserving (fun p : (Idx M n → ℝ) × (Fin n × Fin n → ℝ) => setBlk p.1 w p.2)
      ((stdG (Idx M n)).prod (stdG (Fin n × Fin n))) (stdG (Idx M n)) := by
  refine ⟨measurable_setBlk w, ?_⟩
  symm
  refine Measure.pi_eq fun s hs => ?_
  rw [Measure.map_apply (measurable_setBlk w) (MeasurableSet.pi Set.countable_univ fun i _ => hs i)]
  have hpre : (fun p : (Idx M n → ℝ) × (Fin n × Fin n → ℝ) => setBlk p.1 w p.2) ⁻¹' Set.pi Set.univ s
      = (Set.pi Set.univ fun p : Idx M n => if p.1 = w then Set.univ else s p) ×ˢ
        Set.pi Set.univ fun q : Fin n × Fin n => s (w, q) := by
    ext ⟨Ws, Z⟩
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod, setBlk]
    constructor
    · intro h
      refine ⟨fun p => ?_, fun q => ?_⟩
      · by_cases hp : p.1 = w
        · simp [hp]
        · simpa [hp] using h p
      · simpa using h (w, q)
    · rintro ⟨h1, h2⟩ p
      by_cases hp : p.1 = w
      · have := h2 (p.2.1, p.2.2)
        subst hp
        simpa using this
      · simpa [hp] using h1 p
  rw [hpre, Measure.prod_prod]
  unfold stdG
  rw [Measure.pi_pi, Measure.pi_pi]
  set P : Fin M → ℝ≥0∞ := fun w' => ∏ q : Fin n × Fin n, gaussianReal 0 1 (s (w', q)) with hP
  have hR : ∏ i : Idx M n, gaussianReal 0 1 (s i) = ∏ w', P w' := Fintype.prod_prod_type _
  have hL : ∏ i : Idx M n, gaussianReal 0 1 (if i.1 = w then Set.univ else s i)
      = ∏ w', if w' = w then 1 else P w' := by
    rw [Fintype.prod_prod_type]
    refine Finset.prod_congr rfl fun w' _ => ?_
    by_cases h : w' = w <;> simp [h, hP]
  rw [hR, hL, ← Finset.mul_prod_erase Finset.univ P (Finset.mem_univ w),
    ← Finset.mul_prod_erase Finset.univ (fun w' => if w' = w then 1 else P w') (Finset.mem_univ w)]
  simp only [ite_true, one_mul]
  have : P w = ∏ q : Fin n × Fin n, gaussianReal 0 1 (s (w, q)) := rfl
  rw [← this, mul_comm]
  congr 1
  refine Finset.prod_congr rfl fun w' hw' => ?_
  simp [Finset.ne_of_mem_erase hw']

section Resample

variable {M n : ℕ}

local notation "νI" => stdG (Idx M n)
local notation "γn" => stdG (Fin n × Fin n)

lemma lintegral_resample (w : Fin M) {f : (Idx M n → ℝ) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ Ws, f Ws ∂νI = ∫⁻ Ws, ∫⁻ Z, f (setBlk Ws w Z) ∂γn ∂νI := by
  rw [← (resample_map w).lintegral_comp hf]
  exact lintegral_prod (fun a => f (setBlk a.1 w a.2)) (hf.comp (measurable_setBlk w)).aemeasurable

lemma integral_resample (w : Fin M) {f : (Idx M n → ℝ) → ℝ} (hf : Integrable f νI) :
    ∫ Ws, f Ws ∂νI = ∫ Ws, ∫ Z, f (setBlk Ws w Z) ∂γn ∂νI := by
  have hmp := resample_map (M := M) (n := n) w
  have hp := hmp.integrable_comp_of_integrable hf
  have h := integral_map (μ := (stdG (Idx M n)).prod (stdG (Fin n × Fin n))) (measurable_setBlk w).aemeasurable
    (f := f) (by rw [hmp.map_eq]; exact hf.aestronglyMeasurable)
  rw [hmp.map_eq] at h
  rw [h]
  exact integral_prod _ hp

/-- E[h G] = 0 when G ignores block w and h has conditional mean zero given the other blocks. -/
lemma cond_orth (w : Fin M) {h G : (Idx M n → ℝ) → ℝ} (hi : Integrable (fun Ws => h Ws * G Ws) νI)
    (hG : ∀ Ws Z, G (setBlk Ws w Z) = G Ws) (h0 : ∀ Ws, ∫ Z, h (setBlk Ws w Z) ∂γn = 0) :
    ∫ Ws, h Ws * G Ws ∂νI = 0 := by
  rw [integral_resample w hi]
  have : ∀ Ws, ∫ Z, h (setBlk Ws w Z) * G (setBlk Ws w Z) ∂γn = 0 := fun Ws => by
    simp_rw [hG]
    rw [integral_mul_const, h0, zero_mul]
  simp [this]

/-- A nonnegative f whose conditional mean given the other blocks is at most g is integrable with E f ≤ E g. -/
lemma moment_le (w : Fin M) {f g : (Idx M n → ℝ) → ℝ} (hf : Measurable f) (hf0 : ∀ Ws, 0 ≤ f Ws)
    (hg0 : ∀ Ws, 0 ≤ g Ws) (hg : Integrable g νI)
    (hI : ∀ Ws, Integrable (fun Z => f (setBlk Ws w Z)) γn) (hb : ∀ Ws, ∫ Z, f (setBlk Ws w Z) ∂γn ≤ g Ws) :
    Integrable f νI ∧ ∫ Ws, f Ws ∂νI ≤ ∫ Ws, g Ws ∂νI := by
  have hl : ∫⁻ Ws, ENNReal.ofReal (f Ws) ∂νI ≤ ∫⁻ Ws, ENNReal.ofReal (g Ws) ∂νI := by
    rw [lintegral_resample w hf.ennreal_ofReal]
    refine lintegral_mono fun Ws => ?_
    rw [← ofReal_integral_eq_lintegral_ofReal (hI Ws) (Filter.Eventually.of_forall fun Z => hf0 _)]
    exact ENNReal.ofReal_le_ofReal (hb Ws)
  rw [← ofReal_integral_eq_lintegral_ofReal hg (Filter.Eventually.of_forall hg0)] at hl
  have hfin : ∫⁻ Ws, ENNReal.ofReal (f Ws) ∂νI < ⊤ := hl.trans_lt ENNReal.ofReal_lt_top
  have hint : Integrable f νI :=
    ⟨hf.aestronglyMeasurable, (hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall hf0)).2 hfin⟩
  refine ⟨hint, ?_⟩
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall hf0)] at hl
  exact (ENNReal.ofReal_le_ofReal_iff (integral_nonneg hg0)).1 hl

end Resample



section OneDim

variable (σ : NNReal)

lemma integrable_gauss_pow (k : ℕ) : Integrable (fun z : ℝ => z ^ k) (gaussianReal 0 σ) :=
  (Limits.integrable_abs_pow_gaussian k σ).mono' (measurable_id.pow_const k).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by simp)

lemma integral_gauss_pow : ∫ z : ℝ, z ^ 0 ∂gaussianReal 0 σ = 1 ∧ ∫ z : ℝ, z ^ 1 ∂gaussianReal 0 σ = 0 ∧
    ∫ z : ℝ, z ^ 2 ∂gaussianReal 0 σ = σ ∧ ∫ z : ℝ, z ^ 3 ∂gaussianReal 0 σ = 0 ∧
    ∫ z : ℝ, z ^ 4 ∂gaussianReal 0 σ = 3 * (σ : ℝ) ^ 2 := by
  refine ⟨by simp, by simp [integral_id_gaussianReal], integral_sq_gaussianReal_zero σ,
    ?_, Limits.integral_pow_four_gaussianReal σ⟩
  have h := integral_map (μ := gaussianReal 0 σ) (φ := fun z : ℝ => -z) (f := fun z : ℝ => z ^ 3)
    measurable_neg.aemeasurable (by fun_prop)
  rw [gaussianReal_map_neg, neg_zero] at h
  simp only [show ∀ z : ℝ, (-z) ^ 3 = -(z ^ 3) from fun z => by ring, integral_neg] at h
  linarith

/-- E (c₀ + c₁z + c₂z² + c₃z³ + c₄z⁴) = c₀ + c₂σ + 3c₄σ² under N(0, σ). -/
lemma integral_poly (c0 c1 c2 c3 c4 : ℝ) :
    ∫ z : ℝ, (c0 + c1 * z + c2 * z ^ 2 + c3 * z ^ 3 + c4 * z ^ 4) ∂gaussianReal 0 σ
      = c0 + c2 * σ + 3 * c4 * (σ : ℝ) ^ 2 := by
  obtain ⟨h0, h1, h2, h3, h4⟩ := integral_gauss_pow σ
  simp only [pow_zero, pow_one] at h0 h1
  have i1 := (integrable_gauss_pow σ 1).const_mul c1
  have i2 := (integrable_gauss_pow σ 2).const_mul c2
  have i3 := (integrable_gauss_pow σ 3).const_mul c3
  have i4 := (integrable_gauss_pow σ 4).const_mul c4
  simp only [pow_one] at i1
  rw [integral_add ((((integrable_const c0).fun_add i1).fun_add i2).fun_add i3) i4, integral_add (((integrable_const c0).fun_add i1).fun_add i2) i3,
    integral_add ((integrable_const c0).fun_add i1) i2, integral_add (integrable_const c0) i1]
  simp only [integral_const, integral_const_mul, h2, h3, h4]
  rw [integral_const_mul, h1]
  simp
  ring

lemma integrable_poly (c0 c1 c2 c3 c4 : ℝ) :
    Integrable (fun z : ℝ => c0 + c1 * z + c2 * z ^ 2 + c3 * z ^ 3 + c4 * z ^ 4) (gaussianReal 0 σ) := by
  have i1 := (integrable_gauss_pow σ 1).const_mul c1
  simp only [pow_one] at i1
  exact ((((integrable_const c0).fun_add i1).fun_add ((integrable_gauss_pow σ 2).const_mul c2)).fun_add
    ((integrable_gauss_pow σ 3).const_mul c3)).fun_add ((integrable_gauss_pow σ 4).const_mul c4)

end OneDim

section Row

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

/-- The mean square as a variance parameter. -/
def msN (v : Fin n → ℝ) : NNReal := ⟨ms v, ms_nonneg v⟩

@[simp] lemma coe_msN (v : Fin n → ℝ) : (msN v : ℝ) = ms v := rfl

/-- Row i of Z v/√n. -/
def rowg (v : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) (i : Fin n) : ℝ :=
  (∑ j, Z (i, j) * v j) * (1 / Real.sqrt n)

/-- Row i of Z v/√n as a linear map. -/
def rowL (v : Fin n → ℝ) (i : Fin n) : (Fin n × Fin n → ℝ) →ₗ[ℝ] (Unit → ℝ) where
  toFun Z _ := rowg v Z i
  map_add' Z Z' := by
    funext _
    simp [rowg, add_mul, Finset.sum_add_distrib]
  map_smul' r Z := by
    funext _
    simp only [rowg, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    rw [← mul_assoc, Finset.mul_sum]
    simp only [mul_assoc]

lemma coefOf_rowL (v : Fin n → ℝ) (i : Fin n) (a : Fin n × Fin n) :
    Programs.coefOf (rowL v i) () a = if a.1 = i then v a.2 * (1 / Real.sqrt n) else 0 := by
  obtain ⟨i', j⟩ := a
  simp only [Programs.coefOf, rowL, LinearMap.coe_mk, AddHom.coe_mk, rowg]
  by_cases h : i' = i
  · subst h
    simp only [ite_true]
    rw [Finset.sum_eq_single j]
    · simp
    · intro b _ hb
      simp [Prod.ext_iff, hb]
    · simp
  · simp only [h, ↓reduceIte]
    refine mul_eq_zero_of_left (Finset.sum_eq_zero fun b _ => ?_) _
    have : ((i, b) : Fin n × Fin n) ≠ (i', j) := fun he => h (Prod.mk.inj he).1.symm
    simp [this]

lemma sum_coef_rowL (v : Fin n → ℝ) (i : Fin n) :
    ∑ a, Programs.coefOf (rowL v i) () a ^ 2 = ms v := by
  have h : Real.sqrt n ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  simp only [coefOf_rowL, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single i]
  · simp only [ite_true, mul_pow, div_pow, one_pow, h, Programs.Stab.ms]
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by ring
  · intro b _ hb
    simp [hb]
  · simp

lemma rowg_law (v : Fin n → ℝ) (i : Fin n) :
    (stdG (Fin n × Fin n)).map (fun Z => rowg v Z i) = gaussianReal 0 (msN v) := by
  have h := Programs.Stab.map_sum_gaussian (fun a => Programs.coefOf (rowL v i) () a)
  simp only [sum_coef_rowL, Real.toNNReal_of_nonneg (ms_nonneg v)] at h
  have e : (fun Z : Fin n × Fin n → ℝ => ∑ a, Z a * Programs.coefOf (rowL v i) () a) = fun Z => rowg v Z i :=
    funext fun Z => by simp only [mul_comm (Z _), ← Programs.linear_eq_sum (rowL v i) Z ()]; rfl
  rw [e] at h
  exact h

end Row

section RowMoments

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

/-- The centred row statistic a g + b (g² − s). -/
def rowQ (a b s g : ℝ) : ℝ := a * g + b * (g ^ 2 - s)

lemma rowQ_eq (a b s g : ℝ) : rowQ a b s g = -(b * s) + a * g + b * g ^ 2 + 0 * g ^ 3 + 0 * g ^ 4 := by
  unfold rowQ
  ring

lemma rowQ_sq_eq (a b s g : ℝ) : rowQ a b s g ^ 2 = b ^ 2 * s ^ 2 + (-2 * a * b * s) * g
    + (a ^ 2 - 2 * b ^ 2 * s) * g ^ 2 + (2 * a * b) * g ^ 3 + b ^ 2 * g ^ 4 := by
  unfold rowQ
  ring

lemma measurable_rowQ (a b s : ℝ) : Measurable (rowQ a b s) := by
  unfold rowQ
  fun_prop

lemma measurable_rowg (v : Fin n → ℝ) (i : Fin n) : Measurable fun Z : Fin n × Fin n → ℝ => rowg v Z i := by
  unfold rowg
  exact (Finset.measurable_sum _ fun j _ => (measurable_pi_apply (i, j)).mul_const _).mul_const _

lemma integral_rowg (v : Fin n → ℝ) (i : Fin n) {φ : ℝ → ℝ} (hφ : Measurable φ) :
    ∫ Z, φ (rowg v Z i) ∂γn = ∫ z, φ z ∂gaussianReal 0 (msN v) := by
  rw [← rowg_law v i, integral_map (measurable_rowg v i).aemeasurable hφ.aestronglyMeasurable]

lemma integrable_rowg (v : Fin n → ℝ) (i : Fin n) {φ : ℝ → ℝ} (hφ : Measurable φ)
    (h : Integrable φ (gaussianReal 0 (msN v))) : Integrable (fun Z => φ (rowg v Z i)) γn := by
  rw [← rowg_law v i] at h
  exact (integrable_map_measure hφ.aestronglyMeasurable (measurable_rowg v i).aemeasurable).1 h

lemma integral_rowQ (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    ∫ Z, rowQ a b (ms v) (rowg v Z i) ∂γn = 0 := by
  rw [integral_rowg v i (measurable_rowQ a b _)]
  simp only [rowQ_eq]
  rw [integral_poly]
  simp

lemma integrable_rowQ_sq (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    Integrable (fun Z => rowQ a b (ms v) (rowg v Z i) ^ 2) γn := by
  refine integrable_rowg v i ((measurable_rowQ a b _).pow_const 2) ?_
  simp only [rowQ_sq_eq]
  exact integrable_poly _ _ _ _ _ _

lemma integral_rowQ_sq (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    ∫ Z, rowQ a b (ms v) (rowg v Z i) ^ 2 ∂γn = a ^ 2 * ms v + 2 * b ^ 2 * ms v ^ 2 := by
  rw [integral_rowg v i ((measurable_rowQ a b _).pow_const 2)]
  simp only [rowQ_sq_eq]
  rw [integral_poly]
  simp only [coe_msN]
  ring

end RowMoments

section RowSum

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

lemma indep_rowg (v : Fin n → ℝ) {i i' : Fin n} (h : i ≠ i') :
    IndepFun (fun Z => rowg v Z i) (fun Z => rowg v Z i') γn := by
  have := Programs.indepFun_linear (rowL v i) (rowL v i') (fun u u' => by
    cases u
    cases u'
    simp only [coefOf_rowL]
    refine Finset.sum_eq_zero fun a _ => ?_
    by_cases ha : a.1 = i
    · simp [ha, h]
    · simp [ha])
  exact this.comp (φ := fun f : Unit → ℝ => f ()) (ψ := fun f : Unit → ℝ => f ()) (measurable_pi_apply ())
    (measurable_pi_apply ())

lemma memLp_rowQ (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    MemLp (fun Z => rowQ a b (ms v) (rowg v Z i)) 2 γn :=
  (memLp_two_iff_integrable_sq ((measurable_rowQ a b _).comp (measurable_rowg v i)).aestronglyMeasurable).2
    (integrable_rowQ_sq v i a b)

lemma integral_rowTerm_cross (v : Fin n → ℝ) {i i' : Fin n} (h : i ≠ i') {q q' : ℝ → ℝ} (hq : Measurable q)
    (hq' : Measurable q') (h0 : ∫ Z, q (rowg v Z i) ∂γn = 0) (h0' : ∫ Z, q' (rowg v Z i') ∂γn = 0) :
    ∫ Z, q (rowg v Z i) * q' (rowg v Z i') ∂γn = 0 := by
  have hi := (indep_rowg v h).comp hq hq'
  have := hi.integral_mul_eq_mul_integral (hq.comp (measurable_rowg v i)).aestronglyMeasurable
    (hq'.comp (measurable_rowg v i')).aestronglyMeasurable
  simpa [Function.comp_def, h0, h0'] using this

/-- The average of centred row terms q_i(g_i), g = Z v/√n, has second moment (Σ_i E q_i(g_i)²)/n². -/
lemma integral_rowAvg_sq (v : Fin n → ℝ) {q : Fin n → ℝ → ℝ} (hq : ∀ i, Measurable (q i))
    (hm : ∀ i, MemLp (fun Z => q i (rowg v Z i)) 2 γn) (h0 : ∀ i, ∫ Z, q i (rowg v Z i) ∂γn = 0) :
    ∫ Z, ((∑ i, q i (rowg v Z i)) / n) ^ 2 ∂γn = (∑ i, ∫ Z, q i (rowg v Z i) ^ 2 ∂γn) / n ^ 2 := by
  have hQ : ∀ i i', Integrable (fun Z => q i (rowg v Z i) * q i' (rowg v Z i')) γn := fun i i' =>
    (hm i).integrable_mul (hm i')
  have e : ∀ Z, ((∑ i, q i (rowg v Z i)) / n) ^ 2
      = (∑ i, ∑ i', q i (rowg v Z i) * q i' (rowg v Z i')) / n ^ 2 := fun Z => by
    rw [div_pow, sq, Finset.sum_mul_sum]
  simp_rw [e]
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => hQ i i']
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun i' _ => hQ i i', Finset.sum_eq_single i]
  · exact integral_congr_ae (Filter.Eventually.of_forall fun Z => (sq _).symm)
  · intro i' _ hi'
    exact integral_rowTerm_cross v (Ne.symm hi') (hq i) (hq i') (h0 i) (h0 i')
  · simp

lemma memLp_rowAvg (v : Fin n → ℝ) {q : Fin n → ℝ → ℝ} (hm : ∀ i, MemLp (fun Z => q i (rowg v Z i)) 2 γn) :
    MemLp (fun Z => (∑ i, q i (rowg v Z i)) / n) 2 γn := by
  have h := (memLp_finsetSum (f := fun i (Z : Fin n × Fin n → ℝ) => q i (rowg v Z i)) Finset.univ
    fun i _ => hm i).const_mul (1 / (n : ℝ))
  refine h.ae_eq (Filter.Eventually.of_forall fun Z => ?_)
  simp only [one_div, inv_mul_eq_div]

/-- The branch statistic A = (1/n) Σ_i (2c x_i g_i + c²(g_i² − ms v)), g = Z v/√n. -/
def rowA (c : ℝ) (x v : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) : ℝ :=
  (∑ i, rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i)) / n

lemma integral_rowA (c : ℝ) (x v : Fin n → ℝ) : ∫ Z, rowA c x v Z ∂γn = 0 := by
  unfold rowA
  rw [integral_div, integral_finsetSum _ fun i _ => (memLp_rowQ v i _ _).integrable one_le_two]
  simp [integral_rowQ]

lemma integral_rowA_sq (hn : 0 < n) (c : ℝ) (x v : Fin n → ℝ) :
    ∫ Z, rowA c x v Z ^ 2 ∂γn = (4 * c ^ 2 * ms x * ms v + 2 * c ^ 4 * ms v ^ 2) / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h := integral_rowAvg_sq v (q := fun i => rowQ (2 * c * x i) (c ^ 2) (ms v))
    (fun i => measurable_rowQ _ _ _) (fun i => memLp_rowQ v i _ _) (fun i => integral_rowQ v i _ _)
  simp only [integral_rowQ_sq] at h
  unfold rowA
  rw [h, Finset.sum_add_distrib, ← Finset.sum_mul]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hx : ∑ i, (2 * c * x i) ^ 2 = 4 * c ^ 2 * (n * ms x) := by
    simp only [mul_pow, ← Finset.mul_sum, Programs.Stab.ms]
    field_simp
    ring
  rw [hx]
  field_simp

end RowSum

section RowMean

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

lemma integrable_rowg_id (v : Fin n → ℝ) (i : Fin n) : Integrable (fun Z => rowg v Z i) γn := by
  have := integrable_rowg v i (φ := fun z => z) measurable_id (by simpa using integrable_gauss_pow (msN v) 1)
  exact this

lemma integrable_rowg_sq (v : Fin n → ℝ) (i : Fin n) : Integrable (fun Z => rowg v Z i ^ 2) γn :=
  integrable_rowg v i (φ := fun z => z ^ 2) (measurable_id.pow_const 2) (integrable_gauss_pow (msN v) 2)

/-- E (1/n) Σ_i x_i g_i = 0. -/
lemma integral_rowX (x v : Fin n → ℝ) :
    ∫ Z, (∑ i, x i * rowg v Z i) / n ∂γn = 0 := by
  rw [integral_div, integral_finsetSum _ fun i _ => (integrable_rowg_id v i).const_mul _]
  have : ∀ i, ∫ Z, x i * rowg v Z i ∂γn = 0 := fun i => by
    rw [integral_const_mul, integral_rowg v i (φ := fun z => z) measurable_id]
    simp
  simp [this]

lemma integrable_rowM (v : Fin n → ℝ) : Integrable (fun Z => (∑ i, rowg v Z i ^ 2) / n) γn :=
  (integrable_finsetSum _ fun i _ => integrable_rowg_sq v i).div_const _

/-- E ms(Z v/√n) = ms v. -/
lemma integral_rowM (hn : 0 < n) (v : Fin n → ℝ) : ∫ Z, (∑ i, rowg v Z i ^ 2) / n ∂γn = ms v := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_rowg_sq v i]
  have : ∀ i, ∫ Z, rowg v Z i ^ 2 ∂γn = ms v := fun i => by
    rw [integral_rowg v i (φ := fun z => z ^ 2) (measurable_id.pow_const 2), integral_sq_gaussianReal_zero]
    rfl
  simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

end RowMean

lemma integrable_rowA_sq {n : ℕ} (c : ℝ) (x v : Fin n → ℝ) :
    Integrable (fun Z => rowA c x v Z ^ 2) (stdG (Fin n × Fin n)) :=
  (memLp_rowAvg v (q := fun i => rowQ (2 * c * x i) (c ^ 2) (Programs.Stab.ms v))
    fun i => memLp_rowQ v i _ _).integrable_sq

end TensorEngine.DepthRay
