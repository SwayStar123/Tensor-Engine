/- A rate for one μP SGD step of the one-hidden-layer network of `Programs.Training` (the quantitative form of
   `Training.outAfter_limit`): the main theorem `outAfter_rate` and `out_init_rate`; the lemmas (iid averages, the
   global Lipschitz bound in χ, the envelopes) are in `TrainAux.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.NTK
import TensorEngine.Proofs.Rates.L1
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.Proofs.RatesPair.TrainAux

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.RatesPair

open TensorEngine.Programs TensorEngine.Programs.Training

variable {d : ℕ}

lemma measurable_avg {k n : ℕ} {F : (Fin k → ℝ) → ℝ} (hF : Measurable F) :
    Measurable fun E : Fin n → Fin k → ℝ => (∑ i, F (E i)) / n :=
  (Finset.measurable_sum _ fun i _ => hF.comp (measurable_pi_apply i)).div_const _

/-- **The output after one μP SGD step concentrates at its limit at rate n^-1/2 (L¹).** φ L_φ-Lipschitz, φ'
    measurable with |φ'| <= M, ℓ' bounded (|ℓ'| <= Bℓ) and Lℓ-Lipschitz; every width n >= 1 and every
    (η, ξ, ξ'): E|f'_n − f̊'| <= trainConst / √n (lower integral over the iid array of the first layer and readout). -/
theorem outAfter_rate {φ φ' dloss : ℝ → ℝ} {Lφ M Lℓ Bℓ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hB : ∀ x, |dloss x| ≤ Bℓ)
    (hLℓ : ∀ x y, |dloss x - dloss y| ≤ Lℓ * |x - y|) (η : ℝ) (ξ ξ' : Fin d → ℝ) {n : ℕ} (hn : 0 < n) :
    ∫⁻ E, ENNReal.ofReal |outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ'
        - outLimit φ φ' η (dloss 0) ξ ξ'| ∂(Limits.weightLaw n (d + 1))
      ≤ ENNReal.ofReal (trainConst φ Lφ M Lℓ Bℓ η ξ ξ' / Real.sqrt n) := by
  have hL := Rates.lip_nonneg hφ
  have hφc := Rates.lip_continuous hφ
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  have hB0 : 0 ≤ Bℓ := (abs_nonneg _).trans (hB 0)
  have hLℓ0 : 0 ≤ Lℓ := Rates.lip_nonneg hLℓ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.mpr hnpos
  have hsq : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt hnpos.le
  set s := Real.sqrt n with hsdef
  set D := growD φ Lφ M η ξ ξ' with hDdef
  have hD : 0 ≤ D := le_trans zero_le_one (growD_ge_one hL hM0 ξ ξ')
  set CK := 2 * (1 + Bℓ) * D ^ 2 * Lφ + D * |φ 0| with hCK
  set CΨ := (1 + Bℓ) * D * |φ 0| + (1 + Bℓ) ^ 2 * D ^ 2 * Lφ with hCΨ
  set CX := |φ 0| + Lφ * inA ξ with hCX
  have hCK0 : 0 ≤ CK := by positivity
  have hCΨ0 : 0 ≤ CΨ := by positivity
  have hCX0 : 0 ≤ CX := by
    have := inA_nonneg ξ
    positivity
  set M4 := mom4 d with hM4
  have hM4n : 0 ≤ M4 := integral_nonneg fun r => sq_nonneg _
  -- the row functions
  set Ψ : ℝ → (Fin (d + 1) → ℝ) → ℝ := fun θ r =>
    (vrow r - θ * (η * φ (hrow ξ r)))
      * φ (hrow ξ' r - θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r)))) with hΨdef
  set X : (Fin (d + 1) → ℝ) → ℝ := fun r => vrow r * φ (hrow ξ r) with hXdef
  set G : (Fin (d + 1) → ℝ) → ℝ := fun r => (1 + ‖r‖) ^ 2 with hGdef
  have hΨm : ∀ θ, Measurable (Ψ θ) := fun θ =>
    (measurable_vrow.sub (((hφc.measurable.comp (measurable_hrow ξ)).const_mul η).const_mul θ)).mul
      (hφc.measurable.comp ((measurable_hrow ξ').sub
        (((measurable_vrow.mul (hφ'm.comp (measurable_hrow ξ))).const_mul (η * gram ξ ξ')).const_mul θ)))
  have hXm : Measurable X := measurable_vrow.mul (hφc.measurable.comp (measurable_hrow ξ))
  have hGm : Measurable G := by
    simp only [hGdef]
    fun_prop
  have hX2 : MemLp X 2 (stdPi (d + 1)) := memLp_out_row hφ ξ
  have hG2 : MemLp G 2 (stdPi (d + 1)) := memLp_env (d + 1)
  have hΨ2 : ∀ θ, |θ| ≤ Bℓ → MemLp (Ψ θ) 2 (stdPi (d + 1)) := fun θ hθ =>
    GenX.NonSmooth.memLp_two_of_bound (hΨm θ) (C := CΨ) (p := 2) fun r => psi_le hφ hM hB0 hθ η ξ ξ' r
  have hX0 : ∫ r, X r ∂(stdPi (d + 1)) = 0 :=
    integral_vrow_mul (fun u => φ (hinit ξ u)) (hX2.integrable one_le_two)
  have hθs : |dloss 0| ≤ Bℓ := hB 0
  have hΨs := hΨ2 (dloss 0) hθs
  set θs := dloss 0 with hθsdef
  set c := ∫ r, Ψ θs r ∂(stdPi (d + 1)) with hc
  set P := Limits.weightLaw n (d + 1) with hP
  set A : (Fin n → Fin (d + 1) → ℝ) → ℝ := fun E => (∑ i, CK * G (E i)) / n with hA
  set f0 : (Fin n → Fin (d + 1) → ℝ) → ℝ := fun E => (∑ j, X (E j)) / n with hf0def
  set F2 : (Fin n → Fin (d + 1) → ℝ) → ℝ := fun E => |(∑ i, Ψ θs (E i)) / n - c| with hF2
  have hAm : Measurable A := measurable_avg (n := n) (hGm.const_mul CK)
  have hf0m : Measurable f0 := measurable_avg (n := n) hXm
  have hF2m : Measurable F2 := ((measurable_avg (n := n) (hΨm θs)).sub_const c).abs
  -- the output after the step and its limit
  have hf' : ∀ E : Fin n → Fin (d + 1) → ℝ,
      outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ'
        = (∑ i, Ψ (dloss (f0 E)) (E i)) / n := by
    intro E
    rw [outAfter_mup]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [stepMap_eq_affine]
    simp only [chi, out_mup, hΨdef, hXdef, hf0def]
  have hlim : outLimit φ φ' η (dloss 0) ξ ξ' = c := by
    unfold outLimit
    rw [hc]
    congr 1
    funext r
    rw [stepMap_eq_affine]
  -- the pointwise decomposition
  have hpt : ∀ E : Fin n → Fin (d + 1) → ℝ,
      |(∑ i, Ψ (dloss (f0 E)) (E i)) / n - c| ≤ Lℓ * |f0 E| * A E + F2 E := by
    intro E
    show |(∑ i, Ψ (dloss ((∑ j, X (E j)) / n)) (E i)) / n - c|
      ≤ Lℓ * |(∑ j, X (E j)) / n| * ((∑ i, CK * G (E i)) / n) + |(∑ i, Ψ θs (E i)) / n - c|
    set fz := (∑ j, X (E j)) / n with hfz
    set θ := dloss fz with hθ
    have hθB : |θ| ≤ Bℓ := hB _
    have hrow : ∀ i, |Ψ θ (E i) - Ψ θs (E i)| ≤ |θ - θs| * (CK * G (E i)) := by
      intro i
      have h1 := affine_bound_glob hφ hB0 (vrow (E i)) (η * φ (hrow ξ (E i))) (hrow ξ' (E i))
        (η * gram ξ ξ' * (vrow (E i) * φ' (hrow ξ (E i)))) θ θs hθB hθs
      have h2 := env_le hφ hM hB0 η ξ ξ' (E i)
      refine h1.trans ?_
      exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
    have hsum : |(∑ i, Ψ θ (E i)) / n - (∑ i, Ψ θs (E i)) / n|
        ≤ |θ - θs| * ((∑ i, CK * G (E i)) / n) := by
      rw [← sub_div, abs_div, abs_of_pos hnpos, ← Finset.sum_sub_distrib, mul_div_assoc', Finset.mul_sum]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hrow i))
        hnpos.le
    have hθd : |θ - θs| ≤ Lℓ * |fz| := by
      have := hLℓ fz 0
      simpa [hθ, hθsdef] using this
    have hA0 : 0 ≤ (∑ i, CK * G (E i)) / n := by
      refine div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg hCK0 ?_) hnpos.le
      simp only [hGdef]
      positivity
    calc |(∑ i, Ψ θ (E i)) / n - c|
        ≤ |(∑ i, Ψ θ (E i)) / n - (∑ i, Ψ θs (E i)) / n| + |(∑ i, Ψ θs (E i)) / n - c| := abs_sub_le _ _ _
      _ ≤ |θ - θs| * ((∑ i, CK * G (E i)) / n) + |(∑ i, Ψ θs (E i)) / n - c| := by linarith
      _ ≤ Lℓ * |fz| * ((∑ i, CK * G (E i)) / n) + |(∑ i, Ψ θs (E i)) / n - c| := by
          have := mul_le_mul_of_nonneg_right hθd hA0
          linarith
  -- second moments
  have hf0sq : ∫⁻ E, ENNReal.ofReal (f0 E ^ 2) ∂P
      ≤ ENNReal.ofReal ((∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n) := by
    have h := iid_dev hn hX2
    rw [hX0] at h
    simpa [hf0def] using h
  have hAsq : ∫⁻ E, ENNReal.ofReal (A E ^ 2) ∂P
      ≤ ENNReal.ofReal (CK ^ 2 * (2 * ∫ r, G r ^ 2 ∂(stdPi (d + 1)))) := by
    have h := iid_second_moment hn hG2
    have e : ∀ E : Fin n → Fin (d + 1) → ℝ, A E ^ 2 = CK ^ 2 * (((∑ i, G (E i)) / n) ^ 2) := by
      intro E
      simp only [hA]
      rw [← Finset.mul_sum, mul_div_assoc, mul_pow]
    calc ∫⁻ E, ENNReal.ofReal (A E ^ 2) ∂P
        = ∫⁻ E, ENNReal.ofReal (CK ^ 2) * ENNReal.ofReal (((∑ i, G (E i)) / n) ^ 2) ∂P := by
          refine lintegral_congr fun E => ?_
          rw [e, ENNReal.ofReal_mul (sq_nonneg _)]
      _ = ENNReal.ofReal (CK ^ 2) * ∫⁻ E, ENNReal.ofReal (((∑ i, G (E i)) / n) ^ 2) ∂P := by
          rw [lintegral_const_mul]
          exact ENNReal.measurable_ofReal.comp ((measurable_avg (n := n) hGm).pow_const 2)
      _ ≤ ENNReal.ofReal (CK ^ 2) * ENNReal.ofReal (2 * ∫ r, G r ^ 2 ∂(stdPi (d + 1))) :=
          by gcongr
      _ = ENNReal.ofReal (CK ^ 2 * (2 * ∫ r, G r ^ 2 ∂(stdPi (d + 1)))) :=
          (ENNReal.ofReal_mul (sq_nonneg _)).symm
  have hF2int : ∫⁻ E, ENNReal.ofReal (F2 E) ∂P
      ≤ ENNReal.ofReal (Real.sqrt ((∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1))) / n)) := by
    have hB' : 0 ≤ (∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1))) / n :=
      div_nonneg (integral_nonneg fun r => sq_nonneg _) hnpos.le
    exact Rates.lintegral_abs_le_sqrt P (fun E => (∑ i, Ψ θs (E i)) / n - c) hB' (iid_dev hn hΨs)
  -- the pointwise bound with the AM-GM split
  have hmain : ∀ E : Fin n → Fin (d + 1) → ℝ,
      ENNReal.ofReal |outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ'
          - outLimit φ φ' η (dloss 0) ξ ξ'|
        ≤ ENNReal.ofReal (Lℓ * s / 2) * ENNReal.ofReal (f0 E ^ 2)
          + ENNReal.ofReal (Lℓ / (2 * s)) * ENNReal.ofReal (A E ^ 2) + ENNReal.ofReal (F2 E) := by
    intro E
    rw [hf', hlim, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity),
      ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (abs_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 := hpt E
    have hA0 : 0 ≤ A E := by
      refine div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg hCK0 ?_) hnpos.le
      simp only [hGdef]
      positivity
    have h2 : |f0 E| * A E ≤ (s * f0 E ^ 2 + A E ^ 2 / s) / 2 := by
      rw [← sub_nonneg]
      have : (s * f0 E ^ 2 + A E ^ 2 / s) / 2 - |f0 E| * A E = (s * |f0 E| - A E) ^ 2 / (2 * s) := by
        rw [← sq_abs (f0 E)]
        field_simp
        ring
      rw [this]
      positivity
    have h3 : Lℓ * |f0 E| * A E ≤ Lℓ * s / 2 * f0 E ^ 2 + Lℓ / (2 * s) * A E ^ 2 := by
      have := mul_le_mul_of_nonneg_left h2 hLℓ0
      calc Lℓ * |f0 E| * A E = Lℓ * (|f0 E| * A E) := by ring
        _ ≤ Lℓ * ((s * f0 E ^ 2 + A E ^ 2 / s) / 2) := this
        _ = Lℓ * s / 2 * f0 E ^ 2 + Lℓ / (2 * s) * A E ^ 2 := by field_simp
    linarith
  -- integrate
  have hm1 : Measurable fun E => ENNReal.ofReal (Lℓ * s / 2) * ENNReal.ofReal (f0 E ^ 2) :=
    (ENNReal.measurable_ofReal.comp (hf0m.pow_const 2)).const_mul _
  have hm2 : Measurable fun E => ENNReal.ofReal (Lℓ / (2 * s)) * ENNReal.ofReal (A E ^ 2) :=
    (ENNReal.measurable_ofReal.comp (hAm.pow_const 2)).const_mul _
  have hX2int : ∫ r, X r ^ 2 ∂(stdPi (d + 1)) ≤ CX ^ 2 * M4 :=
    integral_sq_le_env hX2 hCX0 (X_le hφ ξ)
  have hΨ2int : ∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1)) ≤ CΨ ^ 2 * M4 :=
    integral_sq_le_env hΨs hCΨ0 (fun r => psi_le hφ hM hB0 hθs η ξ ξ' r)
  have hG2int : ∫ r, G r ^ 2 ∂(stdPi (d + 1)) = M4 := rfl
  calc ∫⁻ E, ENNReal.ofReal |outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ'
          - outLimit φ φ' η (dloss 0) ξ ξ'| ∂P
      ≤ ∫⁻ E, (ENNReal.ofReal (Lℓ * s / 2) * ENNReal.ofReal (f0 E ^ 2)
          + ENNReal.ofReal (Lℓ / (2 * s)) * ENNReal.ofReal (A E ^ 2) + ENNReal.ofReal (F2 E)) ∂P :=
        lintegral_mono hmain
    _ = ENNReal.ofReal (Lℓ * s / 2) * ∫⁻ E, ENNReal.ofReal (f0 E ^ 2) ∂P
          + ENNReal.ofReal (Lℓ / (2 * s)) * ∫⁻ E, ENNReal.ofReal (A E ^ 2) ∂P
          + ∫⁻ E, ENNReal.ofReal (F2 E) ∂P := by
        have hm12 : Measurable (fun E : Fin n → Fin (d + 1) → ℝ =>
            ENNReal.ofReal (Lℓ * s / 2) * ENNReal.ofReal (f0 E ^ 2)
              + ENNReal.ofReal (Lℓ / (2 * s)) * ENNReal.ofReal (A E ^ 2)) := hm1.add hm2
        rw [lintegral_add_left hm12, lintegral_add_left hm1, lintegral_const_mul,
          lintegral_const_mul]
        · exact ENNReal.measurable_ofReal.comp (hAm.pow_const 2)
        · exact ENNReal.measurable_ofReal.comp (hf0m.pow_const 2)
    _ ≤ ENNReal.ofReal (Lℓ * s / 2) * ENNReal.ofReal ((∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n)
          + ENNReal.ofReal (Lℓ / (2 * s)) * ENNReal.ofReal (CK ^ 2 * (2 * ∫ r, G r ^ 2 ∂(stdPi (d + 1))))
          + ENNReal.ofReal (Real.sqrt ((∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1))) / n)) := by
        gcongr
    _ ≤ ENNReal.ofReal (trainConst φ Lφ M Lℓ Bℓ η ξ ξ' / s) := by
        have hXi0 : 0 ≤ ∫ r, X r ^ 2 ∂(stdPi (d + 1)) := integral_nonneg fun r => sq_nonneg _
        have hΨi0 : 0 ≤ ∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1)) := integral_nonneg fun r => sq_nonneg _
        rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity),
          ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity)
            (Real.sqrt_nonneg _)]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [hG2int]
        -- the three terms
        have t1 : Lℓ * s / 2 * ((∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n) ≤ Lℓ * (CX ^ 2 * M4) / 2 / s := by
          have : Lℓ * s / 2 * ((∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n)
              = Lℓ * (∫ r, X r ^ 2 ∂(stdPi (d + 1))) / 2 / s := by
            rw [← hsq]
            field_simp
          rw [this]
          gcongr
        have t2 : Lℓ / (2 * s) * (CK ^ 2 * (2 * M4)) = Lℓ * (2 * CK ^ 2 * M4) / 2 / s := by
          field_simp
        have t3 : Real.sqrt ((∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1))) / n) ≤ CΨ * Real.sqrt M4 / s := by
          have h1 : (∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1))) / n ≤ (CΨ * Real.sqrt M4 / s) ^ 2 := by
            rw [div_pow, mul_pow, Real.sq_sqrt hM4n, sq s, hsq]
            exact div_le_div_of_nonneg_right hΨ2int hnpos.le
          calc Real.sqrt ((∫ r, Ψ θs r ^ 2 ∂(stdPi (d + 1))) / n)
              ≤ Real.sqrt ((CΨ * Real.sqrt M4 / s) ^ 2) := Real.sqrt_le_sqrt h1
            _ = CΨ * Real.sqrt M4 / s := Real.sqrt_sq (by positivity)
        have e : trainConst φ Lφ M Lℓ Bℓ η ξ ξ' / s
            = CΨ * Real.sqrt M4 / s + Lℓ * (CX ^ 2 * M4) / 2 / s + Lℓ * (2 * CK ^ 2 * M4) / 2 / s := by
          unfold trainConst
          simp only [hCΨ, hCX, hCK, hDdef, hM4]
          ring
        rw [e, t2]
        linarith

/-- **At init the μP output is O(n^-1/2)** (f = (1/n) Σ v_i φ(h_i) is centred with variance E (vφ(h))²/n):
    E|f| <= (|φ 0| + Lφ ‖ξ‖₁/√d) √(E (1 + ‖r‖)⁴) / √n. -/
theorem out_init_rate {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) {n : ℕ}
    (hn : 0 < n) :
    ∫⁻ E, ENNReal.ofReal |out φ (1 / n) (Ue E) (ve E) ξ| ∂(Limits.weightLaw n (d + 1))
      ≤ ENNReal.ofReal ((|φ 0| + Lφ * inA ξ) * Real.sqrt (mom4 d) / Real.sqrt n) := by
  have hL := Rates.lip_nonneg hφ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hX2 := memLp_out_row hφ ξ
  set X : (Fin (d + 1) → ℝ) → ℝ := fun r => vrow r * φ (hrow ξ r) with hXdef
  have hX0 : ∫ r, X r ∂(stdPi (d + 1)) = 0 :=
    integral_vrow_mul (fun u => φ (hinit ξ u)) (hX2.integrable one_le_two)
  have hCX0 : 0 ≤ |φ 0| + Lφ * inA ξ := by
    have := inA_nonneg ξ
    positivity
  have hM4n : 0 ≤ mom4 d := integral_nonneg fun r => sq_nonneg _
  have hX2int : ∫ r, X r ^ 2 ∂(stdPi (d + 1)) ≤ (|φ 0| + Lφ * inA ξ) ^ 2 * mom4 d :=
    integral_sq_le_env hX2 hCX0 (X_le hφ ξ)
  have h := iid_dev hn hX2
  rw [hX0] at h
  simp only [sub_zero] at h
  have hB : 0 ≤ (∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n :=
    div_nonneg (integral_nonneg fun r => sq_nonneg _) hnpos.le
  have hbound := Rates.lintegral_abs_le_sqrt (Limits.weightLaw n (d + 1))
    (fun E : Fin n → Fin (d + 1) → ℝ => (∑ i, X (E i)) / n) hB h
  have e : ∀ E : Fin n → Fin (d + 1) → ℝ, out φ (1 / n) (Ue E) (ve E) ξ = (∑ i, X (E i)) / n := by
    intro E
    rw [out_mup]
  simp_rw [e]
  refine hbound.trans (ENNReal.ofReal_le_ofReal ?_)
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.mpr hnpos
  have h1 : (∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n
      ≤ ((|φ 0| + Lφ * inA ξ) * Real.sqrt (mom4 d) / Real.sqrt n) ^ 2 := by
    rw [div_pow, mul_pow, Real.sq_sqrt hM4n, Real.sq_sqrt hnpos.le]
    exact div_le_div_of_nonneg_right hX2int hnpos.le
  calc Real.sqrt ((∫ r, X r ^ 2 ∂(stdPi (d + 1))) / n)
      ≤ Real.sqrt (((|φ 0| + Lφ * inA ξ) * Real.sqrt (mom4 d) / Real.sqrt n) ^ 2) := Real.sqrt_le_sqrt h1
    _ = (|φ 0| + Lφ * inA ξ) * Real.sqrt (mom4 d) / Real.sqrt n := Real.sqrt_sq (by positivity)

end TensorEngine.RatesPair
