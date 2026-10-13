/- Proofs of the generated claim statements of area Dropout (`TensorEngine/Generated/Dropout.lean`, generated
   from `tensor_engine/claims/dropout.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds` when the
   claim has an exponent reading) per claim. The probability is in `Proofs/Dropout/*.lean`: the centred mask and
   the factorisation of `E[g(masks) h(data)]` through independence (`Basic`), the product of two independent
   masks and the fresh-pair identities (`Pair`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Dropout
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Dropout.Basic
import TensorEngine.Proofs.Dropout.Pair

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### dropout_forward -/

theorem dropout_forward_identity_holds : dropout_forward_identity := by
  intro Ω _ _ q m x hq hq1 hm hx hx2 h01 hmq hind
  have hmx := hind.integral_fun_mul_eq_mul_integral hm.aestronglyMeasurable
    hx.aestronglyMeasurable
  have hsq : IndepFun m (fun ω => x ω ^ 2) :=
    hind.comp measurable_id (measurable_id.pow_const 2)
  have hmx2 := hsq.integral_fun_mul_eq_mul_integral hm.aestronglyMeasurable
    (hx.pow_const 2).aestronglyMeasurable
  have h1 : ∫ ω, m ω * x ω / q = ∫ ω, x ω := by
    rw [integral_div, hmx, hmq]
    field_simp
  have h2 : ∫ ω, (m ω * x ω / q) ^ 2 = (∫ ω, (x ω) ^ 2) / q := by
    have : (fun ω => (m ω * x ω / q) ^ 2) = fun ω => (1 / q ^ 2) * (m ω * x ω ^ 2) := by
      funext ω
      rcases h01 ω with h | h <;> simp [h] <;> field_simp
    rw [this, integral_const_mul, hmx2, hmq]
    field_simp
  refine ⟨h1, ?_, h2⟩
  rw [h2]
  field_simp
  ring

theorem dropout_forward_scaling_holds : dropout_forward_scaling := by
  intro N ξ ρ hN
  simp only [one_mul, Real.rpow_add hN, mul_pow]
  ring

/-! ### dropout_noise -/

theorem dropout_noise_identity_holds : dropout_noise_identity := by
  intro Ω _ _ n q m x hq hq1 hm hx hx2 h01 hmq hpair hind
  have hX : Measurable (fun ω j => x j ω) := Measurable.of_eval hx
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i f hf _
    have := DropoutProofs.mix_linear hq hm hX h01 hmq hind i
      (h := fun v => v i * f v) ((measurable_pi_apply i).mul hf)
    refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)) this
    beta_reduce
    ring
  · intro i j
    have := DropoutProofs.mix_linear hq hm hX h01 hmq hind i
      (h := fun v => v i * v j) ((measurable_pi_apply i).mul (measurable_pi_apply j))
    refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)) this
    beta_reduce
    ring
  · intro i j hij
    have := DropoutProofs.mix_cross hq hm hX h01 hmq hpair hind hij
      (h := fun v => v i * v j) ((measurable_pi_apply i).mul (measurable_pi_apply j))
    refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)) this
    beta_reduce
    ring
  · intro i
    have := DropoutProofs.mix_sq hq hm hX h01 hmq hind i
      (h := fun v => v i ^ 2) ((measurable_pi_apply i).pow_const 2)
    refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)) this
    beta_reduce
    ring

theorem dropout_noise_scaling_holds : dropout_noise_scaling := by
  intro N ξ ρ hN
  simp only [one_mul, Real.rpow_add hN, mul_pow]
  ring

/-! ### dropout_noise_sum -/

theorem dropout_noise_sum_identity_holds : dropout_noise_sum_identity := by
  intro Ω _ _ n q m w x hq hq1 hm hw hx hwx h01 hmq hpair hind
  have hZ : Measurable (fun ω j => (w j ω, x j ω)) :=
    Measurable.of_eval fun j => (hw j).prodMk (hx j)
  set u : Fin n → Ω → ℝ := fun i ω => w i ω * x i ω with hu
  have hui : ∀ i j, Integrable (fun ω => u i ω * u j ω) (volume : Measure Ω) :=
    fun i j => (hwx i).integrable_mul (hwx j)
  have hint : ∀ i j, Integrable (fun ω => (m i ω / q - 1) * (m j ω / q - 1) * (u i ω * u j ω))
      (volume : Measure Ω) := by
    intro i j
    refine DropoutProofs.bdd_mul_integrable (by have := hm i; have := hm j; fun_prop)
      ((1 / q + 1) * (1 / q + 1)) (fun ω => ?_) (hui i j)
    rw [abs_mul]
    exact mul_le_mul (DropoutProofs.centred_bound hq (h01 i) ω)
      (DropoutProofs.centred_bound hq (h01 j) ω) (abs_nonneg _) (by positivity)
  have hexp : ∀ ω, (∑ i, w i ω * (m i ω * x i ω / q - x i ω)) ^ 2
      = ∑ i, ∑ j, (m i ω / q - 1) * (m j ω / q - 1) * (u i ω * u j ω) := by
    intro ω
    rw [sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    simp only [hu]
    ring
  have hterm : ∀ i j, ∫ ω, (m i ω / q - 1) * (m j ω / q - 1) * (u i ω * u j ω)
      = if i = j then (1 - q) / q * ∫ ω, (w i ω * x i ω) ^ 2 else 0 := by
    intro i j
    by_cases hij : i = j
    · subst hij
      have := DropoutProofs.mix_sq hq hm hZ h01 hmq hind i
        (h := fun v => ((v i).1 * (v i).2) ^ 2) (by fun_prop)
      rw [if_pos rfl]
      refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)) this
      beta_reduce
      simp only [hu]
      ring
    · rw [if_neg hij]
      have := DropoutProofs.mix_cross hq hm hZ h01 hmq hpair hind hij
        (h := fun v => ((v i).1 * (v i).2) * ((v j).1 * (v j).2)) (by fun_prop)
      refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)) this
      beta_reduce
      simp only [hu]
  calc ∫ ω, (∑ i, w i ω * (m i ω * x i ω / q - x i ω)) ^ 2
      = ∫ ω, ∑ i, ∑ j, (m i ω / q - 1) * (m j ω / q - 1) * (u i ω * u j ω) :=
        integral_congr_ae (Filter.Eventually.of_forall hexp)
    _ = ∑ i, ∑ j, ∫ ω, (m i ω / q - 1) * (m j ω / q - 1) * (u i ω * u j ω) := by
        rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => hint i j))]
        exact Finset.sum_congr rfl fun i _ => integral_finsetSum _ (fun j _ => hint i j)
    _ = (1 - q) / q * ∑ i, ∫ ω, (w i ω * x i ω) ^ 2 := by
        simp only [hterm, Finset.sum_ite_eq, Finset.mem_univ, if_true]
        rw [Finset.mul_sum]

theorem dropout_noise_sum_scaling_holds : dropout_noise_sum_scaling := by
  intro N k a ξ ρ hN
  have hhalf : (N ^ (((1 : ℝ) / 2) * k)) ^ 2 = N ^ k := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]
    congr 1
    push_cast
    ring
  simp only [one_mul, Real.rpow_add hN, mul_pow]
  have h0 : (N ^ ((1 : ℝ) / 2 * k)) ^ 2 = N ^ k := by simpa using hhalf
  rw [h0]
  ring

/-! ### dropout_fresh_pair -/

theorem dropout_fresh_pair_identity_holds : dropout_fresh_pair_identity := by
  intro Ω _ _ n q m m' x x' hq hq1 hm hm' hx hx' hx2 hx2' h01 h01' hmq hmq' hI hind
  exact ⟨DropoutProofs.fp_cross hq hm hm' hx hx' hx2 hx2' h01 h01' hmq hmq' hI hind,
    DropoutProofs.fp_self hq hm hm' hx hx' hx2 h01 hmq hind,
    fun a b => DropoutProofs.fp_variance hq hm hm' h01 h01' hmq hmq' hI a b⟩

end TensorEngine
