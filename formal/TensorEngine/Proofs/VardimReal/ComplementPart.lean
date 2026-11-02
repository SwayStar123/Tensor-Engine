import Mathlib

open MeasureTheory ProbabilityTheory Polynomial
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

/-! ### Energy polynomials of p7c (3.1)-(3.3) and the bound (3.16) -/

/-- Nonnegative coefficients. -/
def NonnegCoeffs (p : ℝ[X]) : Prop :=
  ∀ n, 0 ≤ p.coeff n

theorem NonnegCoeffs.add {p q : ℝ[X]} (hp : NonnegCoeffs p) (hq : NonnegCoeffs q) :
    NonnegCoeffs (p + q) := fun n => by
  rw [coeff_add]
  exact add_nonneg (hp n) (hq n)

theorem NonnegCoeffs.mul {p q : ℝ[X]} (hp : NonnegCoeffs p) (hq : NonnegCoeffs q) :
    NonnegCoeffs (p * q) := fun n => by
  rw [coeff_mul]
  exact Finset.sum_nonneg fun x _ => mul_nonneg (hp _) (hq _)

theorem nonnegCoeffs_C {c : ℝ} (hc : 0 ≤ c) : NonnegCoeffs (C c) := fun n => by
  rw [coeff_C]
  split_ifs
  exacts [hc, le_rfl]

theorem nonnegCoeffs_X : NonnegCoeffs (X : ℝ[X]) := fun n => by
  rw [coeff_X]
  split_ifs
  exacts [zero_le_one, le_rfl]

theorem nonnegCoeffs_one : NonnegCoeffs (1 : ℝ[X]) := by
  simpa using nonnegCoeffs_C (c := 1) zero_le_one

/-- A nonnegative-coefficient polynomial of degree at most `d` is dominated by `p(1) (1+t)^d`. -/
theorem eval_le_eval_one_mul {p : ℝ[X]} {d : ℕ} (hp : NonnegCoeffs p) (hd : p.natDegree ≤ d)
    {t : ℝ} (ht : 0 ≤ t) : p.eval t ≤ p.eval 1 * (1 + t) ^ d := by
  have hd' : p.natDegree < d + 1 := Nat.lt_succ_of_le hd
  rw [eval_eq_sum_range' hd', eval_eq_sum_range' hd', Finset.sum_mul]
  refine Finset.sum_le_sum fun i hi => ?_
  have hid : i ≤ d := Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)
  have : t ^ i ≤ (1 + t) ^ d :=
    calc t ^ i ≤ (1 + t) ^ i := pow_le_pow_left₀ ht (by linarith) i
      _ ≤ (1 + t) ^ d := pow_le_pow_right₀ (by linarith) hid
  simpa using mul_le_mul_of_nonneg_left this (hp i)

section Recursion

variable (b ℓ : ℕ → ℝ) (isVec : ℕ → Bool) (R : ℝ)

/-- The energy `E_k` of instruction `k` given `∑_{j<k} E_j`: `√R·t·X_k` for a vector and `X_k` for a scalar. -/
def energyOf (c : ℝ[X]) (k : ℕ) : ℝ[X] :=
  if isVec k then C (Real.sqrt R) * X * (C (b k) + C (ℓ k) * (1 + c))
  else C (b k) + C (ℓ k) * (1 + c)

/-- The running sum `∑_{j<k} E_j`. -/
def cumEnergy : ℕ → ℝ[X]
  | 0 => 0
  | k + 1 => cumEnergy k + energyOf b ℓ isVec R (cumEnergy k) k

/-- The energy polynomial `E_k` of p7c (3.1)-(3.3). -/
def energy (k : ℕ) : ℝ[X] :=
  energyOf b ℓ isVec R (cumEnergy b ℓ isVec R k) k

variable {b ℓ isVec R} {k : ℕ}

theorem energyOf_spec (hb : 0 ≤ b k) (hℓ : 0 ≤ ℓ k) {c : ℝ[X]}
    (hc : NonnegCoeffs c) (hcd : c.natDegree ≤ k) :
    NonnegCoeffs (energyOf b ℓ isVec R c k) ∧ (energyOf b ℓ isVec R c k).natDegree ≤ k + 1 := by
  have hx : NonnegCoeffs (C (b k) + C (ℓ k) * (1 + c)) :=
    (nonnegCoeffs_C hb).add ((nonnegCoeffs_C hℓ).mul (nonnegCoeffs_one.add hc))
  have hxd : (C (b k) + C (ℓ k) * (1 + c)).natDegree ≤ k := by
    refine (natDegree_add_le _ _).trans (max_le (by simp) ?_)
    refine (natDegree_C_mul_le _ _).trans ((natDegree_add_le _ _).trans (max_le (by simp) hcd))
  unfold energyOf
  split_ifs
  · refine ⟨((nonnegCoeffs_C (Real.sqrt_nonneg R)).mul nonnegCoeffs_X).mul hx, ?_⟩
    refine (natDegree_mul_le).trans ?_
    have : (C (Real.sqrt R) * X : ℝ[X]).natDegree ≤ 1 :=
      (natDegree_C_mul_le _ _).trans natDegree_X_le
    omega
  · exact ⟨hx, hxd.trans (Nat.le_succ k)⟩

/-- Nonnegative coefficients and degree bounds for the energies, p7c (3.16). -/
theorem energy_spec (hb : ∀ k, 0 ≤ b k) (hℓ : ∀ k, 0 ≤ ℓ k) (k : ℕ) :
    NonnegCoeffs (energy b ℓ isVec R k) ∧ (energy b ℓ isVec R k).natDegree ≤ k + 1 := by
  have hcum : ∀ k, NonnegCoeffs (cumEnergy b ℓ isVec R k) ∧
      (cumEnergy b ℓ isVec R k).natDegree ≤ k := by
    intro k
    induction k with
    | zero => exact ⟨fun n => by simp [cumEnergy], by simp [cumEnergy]⟩
    | succ k ih =>
      obtain ⟨h1, h2⟩ := energyOf_spec (isVec := isVec) (hb k) (hℓ k) ih.1 ih.2
      exact ⟨ih.1.add h1, (natDegree_add_le _ _).trans (max_le (ih.2.trans (Nat.le_succ k)) h2)⟩
  exact energyOf_spec (hb k) (hℓ k) (hcum k).1 (hcum k).2

/-- p7c (3.16): `E_k(t) ≤ E_k(1) (1+t)^(k+1)` for `t ≥ 0`, used to dominate the energy off `S`
in round C of the pseudo-Lipschitz VarDim uniform-moment theorem. -/
theorem energy_le (hb : ∀ k, 0 ≤ b k) (hℓ : ∀ k, 0 ≤ ℓ k) (k : ℕ) {t : ℝ}
    (ht : 0 ≤ t) : (energy b ℓ isVec R k).eval t ≤
      (energy b ℓ isVec R k).eval 1 * (1 + t) ^ (k + 1) :=
  eval_le_eval_one_mul (energy_spec hb hℓ k).1 (energy_spec hb hℓ k).2 ht

end Recursion

/-! ### The complement part, p7c (3.17)-(3.19) -/

section Complement

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

theorem lintegral_enorm_pow_eq {f : Ω → ℝ} (hf : Measurable f) {n : ℕ} (hn : n ≠ 0) :
    ∫⁻ ω, ‖f ω‖ₑ ^ n ∂P = eLpNorm f n P ^ n := by
  have h1 := eLpNorm_eq_lintegral_rpow_enorm_toReal (μ := P) (p := (n : ℝ≥0∞))
    (by simpa using hn) (by simp) hf.aestronglyMeasurable
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  rw [ENNReal.toReal_natCast] at h1
  rw [h1, ← ENNReal.rpow_natCast, ← ENNReal.rpow_mul, one_div, inv_mul_cancel₀ hn',
    ENNReal.rpow_one]
  simp_rw [ENNReal.rpow_natCast]

/-- An `L^n` bound gives the `n`-th moment bound. -/
theorem lintegral_enorm_pow_le {f : Ω → ℝ} (hf : Measurable f) {n : ℕ} (hn : n ≠ 0) {c : ℝ≥0∞}
    (h : eLpNorm f n P ≤ c) : ∫⁻ ω, ‖f ω‖ₑ ^ n ∂P ≤ c ^ n := by
  rw [lintegral_enorm_pow_eq hf hn]
  exact ENNReal.pow_le_pow_left h

/-- The `n`-th moment bound gives an `L^n` bound. -/
theorem eLpNorm_le_of_lintegral_le {f : Ω → ℝ} (hf : Measurable f) {n : ℕ} (hn : n ≠ 0) {x : ℝ}
    (h : ∫⁻ ω, ‖f ω‖ₑ ^ n ∂P ≤ ENNReal.ofReal x ^ n) : eLpNorm f n P ≤ ENNReal.ofReal x := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have h1 := eLpNorm_eq_lintegral_rpow_enorm_toReal (μ := P) (p := (n : ℝ≥0∞))
    (by simpa using hn) (by simp) hf.aestronglyMeasurable
  rw [ENNReal.toReal_natCast] at h1
  simp_rw [ENNReal.rpow_natCast] at h1
  rw [h1]
  calc (∫⁻ ω, ‖f ω‖ₑ ^ n ∂P) ^ (1 / (n : ℝ)) ≤ (ENNReal.ofReal x ^ n) ^ (1 / (n : ℝ)) :=
        ENNReal.rpow_le_rpow h (by positivity)
    _ = ENNReal.ofReal x := by
        rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul, mul_one_div_cancel hn', ENNReal.rpow_one]

/-- `ν^a e^{-ν} ≤ a^a`, from `e^ν ≥ ν^a / a!`. -/
theorem pow_mul_exp_neg_le {ν : ℝ} (hν : 0 ≤ ν) (a : ℕ) : ν ^ a * Real.exp (-ν) ≤ (a : ℝ) ^ a := by
  have h1 : ν ^ a ≤ a.factorial * Real.exp ν := by
    have := Real.pow_div_factorial_le_exp ν hν a
    rwa [div_le_iff₀ (by positivity), mul_comm] at this
  calc ν ^ a * Real.exp (-ν) ≤ a.factorial * Real.exp ν * Real.exp (-ν) := by gcongr
    _ = a.factorial := by rw [mul_assoc, ← Real.exp_add]; simp
    _ ≤ (a : ℝ) ^ a := by exact_mod_cast Nat.factorial_le_pow a

/-- Cauchy-Schwarz on the complement: `E[1_{V>K} (1+V)^m] ≤ P(V>K)^{1/2} ‖1+V‖_{2m}^m`, with the
tail hypothesis (2.3) inserted. -/
theorem lintegral_tail_le {V : Ω → ℝ} (hV : Measurable V) (hV0 : ∀ ω, 0 ≤ V ω) {K ν Op : ℝ}
    (hOp0 : 0 ≤ Op) {m : ℕ} (hm : m ≠ 0) (hS : P {ω | K < V ω} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))))
    (hOp : eLpNorm (fun ω => 1 + V ω) (2 * m : ℕ) P ≤ ENNReal.ofReal Op) :
    ∫⁻ ω, {ω | K < V ω}.indicator (fun ω => ENNReal.ofReal (1 + V ω) ^ m) ω ∂P ≤
      ENNReal.ofReal (Real.sqrt (1 / 2) * Real.exp (-ν) * Op ^ m) := by
  set T : Set Ω := {ω | K < V ω}
  have hT : MeasurableSet T := measurableSet_lt measurable_const hV
  have hW : Measurable fun ω => 1 + V ω := measurable_const.add hV
  have hind : ∀ ω, T.indicator (fun ω => ENNReal.ofReal (1 + V ω) ^ m) ω =
      T.indicator (1 : Ω → ℝ≥0∞) ω * ENNReal.ofReal (1 + V ω) ^ m := by
    intro ω
    by_cases hω : ω ∈ T <;> simp [hω]
  have hf2 : ∀ ω, T.indicator (1 : Ω → ℝ≥0∞) ω ^ (2 : ℝ) = T.indicator 1 ω := by
    intro ω
    by_cases hω : ω ∈ T <;> simp [hω]
  have hg2 : ∀ ω, (ENNReal.ofReal (1 + V ω) ^ m) ^ (2 : ℝ) = ‖1 + V ω‖ₑ ^ (2 * m) := by
    intro ω
    rw [ENNReal.rpow_two, ← pow_mul, mul_comm, Real.enorm_of_nonneg (by linarith [hV0 ω])]
  have h2 : ∫⁻ ω, (ENNReal.ofReal (1 + V ω) ^ m) ^ (2 : ℝ) ∂P ≤ ENNReal.ofReal Op ^ (2 * m) := by
    simp_rw [hg2]
    exact lintegral_enorm_pow_le hW (by omega) hOp
  have h1 : ∫⁻ ω, T.indicator (1 : Ω → ℝ≥0∞) ω ^ (2 : ℝ) ∂P ≤
      ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) := by
    simp_rw [hf2]
    rw [lintegral_indicator_one hT]
    exact hS
  simp_rw [hind]
  calc ∫⁻ ω, T.indicator (1 : Ω → ℝ≥0∞) ω * ENNReal.ofReal (1 + V ω) ^ m ∂P
      ≤ (∫⁻ ω, T.indicator (1 : Ω → ℝ≥0∞) ω ^ (2 : ℝ) ∂P) ^ (1 / (2 : ℝ)) *
        (∫⁻ ω, (ENNReal.ofReal (1 + V ω) ^ m) ^ (2 : ℝ) ∂P) ^ (1 / (2 : ℝ)) :=
        ENNReal.lintegral_mul_le_Lp_mul_Lq P Real.HolderConjugate.two_two
          (measurable_one.indicator hT).aemeasurable
          ((ENNReal.measurable_ofReal.comp hW).pow_const m).aemeasurable
    _ ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) ^ (1 / (2 : ℝ)) *
        (ENNReal.ofReal Op ^ (2 * m)) ^ (1 / (2 : ℝ)) := by
        gcongr
    _ = ENNReal.ofReal (Real.sqrt (1 / 2) * Real.exp (-ν) * Op ^ m) := by
        have e1 : (1 / 2 * Real.exp (-(2 * ν))) ^ (1 / (2 : ℝ)) =
            Real.sqrt (1 / 2) * Real.exp (-ν) := by
          rw [← Real.sqrt_eq_rpow, Real.sqrt_mul (by norm_num), show -(2 * ν) = -ν + -ν by ring,
            Real.exp_add, Real.sqrt_mul_self (Real.exp_pos _).le]
        have e2 : (ENNReal.ofReal Op ^ (2 * m)) ^ (1 / (2 : ℝ)) = ENNReal.ofReal Op ^ m := by
          rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul]
          push_cast
          rw [show (2 * (m : ℝ)) * (1 / 2) = m by ring, ENNReal.rpow_natCast]
        rw [ENNReal.ofReal_rpow_of_nonneg (by positivity) (by norm_num), e1, e2,
          ← ENNReal.ofReal_pow hOp0, ← ENNReal.ofReal_mul (by positivity)]

/-- p7c (3.18): the `r`-th moment of the output on `S^c = {V > K}`, `r = 2a`. Round C uses it to
control the complement of the event `S` in the pseudo-Lipschitz VarDim uniform-moment theorem. -/
theorem lintegral_complement_le {V e h : Ω → ℝ} (hV : Measurable V) (he : Measurable e)
    (hV0 : ∀ ω, 0 ≤ V ω) (he0 : ∀ ω, 0 ≤ e ω) (hind : IndepFun V e P)
    {R ν K Ecoef Ip Op : ℝ} {a d : ℕ} (hR : 0 ≤ R) (hν : 0 ≤ ν) (ha : 1 ≤ a) (hd : 1 ≤ d)
    (hEc : 0 ≤ Ecoef) (hIp : 0 ≤ Ip) (hOp : 0 ≤ Op)
    (hS : P {ω | K < V ω} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))))
    (h317 : ∀ ω, |h ω| ≤ Real.sqrt (R * ν) * Ecoef * (1 + V ω) ^ d * e ω)
    (hVn : eLpNorm (fun ω => 1 + V ω) (2 * (d * (2 * a)) : ℕ) P ≤ ENNReal.ofReal Op)
    (hen : eLpNorm e (2 * a : ℕ) P ≤ ENNReal.ofReal Ip) :
    ∫⁻ ω, ‖{ω | K < V ω}.indicator h ω‖ₑ ^ (2 * a) ∂P ≤
      ENNReal.ofReal ((R * ν) ^ a * Ecoef ^ (2 * a) * Ip ^ (2 * a) * Op ^ (d * (2 * a)) *
        (Real.sqrt (1 / 2) * Real.exp (-ν))) := by
  set n := 2 * a with hn
  have hn0 : n ≠ 0 := by omega
  have hdn : d * n ≠ 0 := Nat.mul_ne_zero (by omega) hn0
  set c0 := Real.sqrt (R * ν) * Ecoef with hc0
  set T : Set Ω := {ω | K < V ω}
  have hW : Measurable fun ω => 1 + V ω := measurable_const.add hV
  let g1 : Ω → ℝ≥0∞ := fun ω => ENNReal.ofReal (e ω) ^ n
  let ψ : ℝ → ℝ≥0∞ := (Set.Ioi K).indicator fun x => ENNReal.ofReal (1 + x) ^ (d * n)
  have hψ : Measurable ψ :=
    Measurable.indicator ((ENNReal.measurable_ofReal.comp (measurable_const.add measurable_id)).pow_const _)
      measurableSet_Ioi
  have hpt : ∀ ω, ‖T.indicator h ω‖ₑ ^ n ≤ ENNReal.ofReal c0 ^ n * (g1 ω * ψ (V ω)) := by
    intro ω
    by_cases hω : K < V ω
    · have hmem : ω ∈ T := hω
      rw [Set.indicator_of_mem hmem, show ψ (V ω) = _ from Set.indicator_of_mem (show V ω ∈ Set.Ioi K from hω) _,
        Real.enorm_eq_ofReal_abs]
      calc ENNReal.ofReal |h ω| ^ n ≤ ENNReal.ofReal (c0 * (1 + V ω) ^ d * e ω) ^ n :=
            ENNReal.pow_le_pow_left (ENNReal.ofReal_le_ofReal (h317 ω))
        _ = ENNReal.ofReal c0 ^ n * (g1 ω * ENNReal.ofReal (1 + V ω) ^ (d * n)) := by
            have : 0 ≤ 1 + V ω := by linarith [hV0 ω]
            rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity),
              ENNReal.ofReal_pow this, mul_pow, mul_pow, ← pow_mul]
            simp only [g1]
            ring
    · have hmem : ω ∉ T := hω
      rw [Set.indicator_of_notMem hmem]
      simp [hn0]
  have hmul : ∫⁻ ω, g1 ω * ψ (V ω) ∂P = (∫⁻ ω, g1 ω ∂P) * ∫⁻ ω, ψ (V ω) ∂P := by
    refine lintegral_mul_eq_lintegral_mul_lintegral_of_indepFun'' ?_ ?_ ?_
    · exact ((ENNReal.measurable_ofReal.comp he).pow_const n).aemeasurable
    · exact (hψ.comp hV).aemeasurable
    · exact (hind.symm.comp (ENNReal.measurable_ofReal.pow_const n) hψ)
  have hg1 : ∫⁻ ω, g1 ω ∂P ≤ ENNReal.ofReal Ip ^ n := by
    have := lintegral_enorm_pow_le he hn0 hen
    simpa only [g1, Real.enorm_of_nonneg (he0 _)] using this
  have hψV : ∫⁻ ω, ψ (V ω) ∂P ≤ ENNReal.ofReal (Real.sqrt (1 / 2) * Real.exp (-ν) * Op ^ (d * n)) :=
    lintegral_tail_le hV hV0 hOp hdn hS (by simpa [Nat.mul_assoc] using hVn)
  calc ∫⁻ ω, ‖T.indicator h ω‖ₑ ^ n ∂P ≤ ∫⁻ ω, ENNReal.ofReal c0 ^ n * (g1 ω * ψ (V ω)) ∂P :=
        lintegral_mono hpt
    _ = ENNReal.ofReal c0 ^ n * ((∫⁻ ω, g1 ω ∂P) * ∫⁻ ω, ψ (V ω) ∂P) := by
        rw [lintegral_const_mul' _ _ (ENNReal.pow_ne_top ENNReal.ofReal_ne_top), hmul]
    _ ≤ ENNReal.ofReal c0 ^ n * (ENNReal.ofReal Ip ^ n *
          ENNReal.ofReal (Real.sqrt (1 / 2) * Real.exp (-ν) * Op ^ (d * n))) := by
        gcongr
    _ = ENNReal.ofReal ((R * ν) ^ a * Ecoef ^ n * Ip ^ n * Op ^ (d * n) *
          (Real.sqrt (1 / 2) * Real.exp (-ν))) := by
        have hc : c0 ^ n = (R * ν) ^ a * Ecoef ^ n := by
          rw [hc0, mul_pow, hn, pow_mul, Real.sq_sqrt (by positivity)]
        rw [← ENNReal.ofReal_pow (by positivity), ← ENNReal.ofReal_pow hIp,
          ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), hc]
        congr 1
        ring

/-- p7c (3.19): the `L^r` norm of the output on `S^c = {V > K}`, `r = 2a`, bounded by
`√(Rr/2)·E_k(1)·I·(o⁺)^d`. This is the complement-part estimate of round C of the pseudo-Lipschitz
VarDim uniform-moment theorem; the factor `√(r/2)` comes from `ν^a e^{-ν} ≤ a^a`. -/
theorem eLpNorm_complement_le {V e h : Ω → ℝ} (hV : Measurable V) (he : Measurable e)
    (hh : Measurable h) (hV0 : ∀ ω, 0 ≤ V ω) (he0 : ∀ ω, 0 ≤ e ω) (hind : IndepFun V e P)
    {R ν K Ecoef Ip Op : ℝ} {a d : ℕ} (hR : 0 ≤ R) (hν : 0 ≤ ν) (ha : 1 ≤ a) (hd : 1 ≤ d)
    (hEc : 0 ≤ Ecoef) (hIp : 0 ≤ Ip) (hOp : 0 ≤ Op)
    (hS : P {ω | K < V ω} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))))
    (h317 : ∀ ω, |h ω| ≤ Real.sqrt (R * ν) * Ecoef * (1 + V ω) ^ d * e ω)
    (hVn : eLpNorm (fun ω => 1 + V ω) (2 * (d * (2 * a)) : ℕ) P ≤ ENNReal.ofReal Op)
    (hen : eLpNorm e (2 * a : ℕ) P ≤ ENNReal.ofReal Ip) :
    eLpNorm ({ω | K < V ω}.indicator h) (2 * a : ℕ) P ≤
      ENNReal.ofReal (Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) * Ecoef * Ip * Op ^ d) := by
  have hT : MeasurableSet {ω | K < V ω} := measurableSet_lt measurable_const hV
  have hn0 : 2 * a ≠ 0 := by omega
  refine eLpNorm_le_of_lintegral_le (hh.indicator hT) hn0 ?_
  refine (lintegral_complement_le hV he hV0 he0 hind hR hν ha hd hEc hIp hOp hS h317 hVn hen).trans ?_
  rw [← ENNReal.ofReal_pow (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hsq : (Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2)) ^ (2 * a) = (R * a) ^ a := by
    rw [pow_mul, Real.sq_sqrt (by positivity)]
    push_cast
    ring_nf
  have hexp := pow_mul_exp_neg_le hν a
  have hhalf : Real.sqrt (1 / 2) ≤ 1 := Real.sqrt_le_one.2 (by norm_num)
  calc (R * ν) ^ a * Ecoef ^ (2 * a) * Ip ^ (2 * a) * Op ^ (d * (2 * a)) *
        (Real.sqrt (1 / 2) * Real.exp (-ν))
      = R ^ a * (ν ^ a * Real.exp (-ν)) * Real.sqrt (1 / 2) *
        (Ecoef ^ (2 * a) * Ip ^ (2 * a) * Op ^ (d * (2 * a))) := by ring
    _ ≤ R ^ a * (a : ℝ) ^ a * 1 * (Ecoef ^ (2 * a) * Ip ^ (2 * a) * Op ^ (d * (2 * a))) := by
        gcongr
    _ = _ := by
        rw [mul_pow, mul_pow, mul_pow, hsq, ← pow_mul, mul_pow]
        ring

end Complement

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.energy_le
#print axioms TensorEngine.VardimReal.lintegral_complement_le
#print axioms TensorEngine.VardimReal.eLpNorm_complement_le
