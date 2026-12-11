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
import TensorEngine.Proofs.Dropout.Pair
import TensorEngine.Proofs.Gram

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
  intro Ω _ _ n q m w x hq hq1 hmm hwm hxm hL2 hbool hmean hpair hind
  have hM := fun i => Gram.mask_moments hq (hmm i) (hbool i) (hmean i)
  have hνL : ∀ i, MemLp (fun ω => m i ω / q - 1) 2 := fun i => (hM i).1
  have hν0 : ∀ i, ∫ ω, (m i ω / q - 1) = 0 := fun i => (hM i).2.1
  have hν2 : ∀ i, ∫ ω, (m i ω / q - 1) ^ 2 = (1 - q) / q := fun i => (hM i).2.2
  have hνind : IndepFun (fun ω i => m i ω / q - 1) (fun ω i => w i ω * x i ω) :=
    hind.comp (φ := fun v : Fin n → ℝ => fun i => v i / q - 1)
      (ψ := fun p : Fin n → ℝ × ℝ => fun i => (p i).1 * (p i).2)
      (measurable_pi_iff.2 fun i => by fun_prop) (measurable_pi_iff.2 fun i => by fun_prop)
  have hE := fun i j => Gram.entry_vec_indep (fun i ω => m i ω / q - 1) (fun i ω => w i ω * x i ω)
    hνind hνL hL2 i j
  have e : ∀ ω, ∑ i, w i ω * (m i ω * x i ω / q - x i ω)
      = ∑ i, 1 * ((m i ω / q - 1) * (w i ω * x i ω)) := fun ω =>
    Finset.sum_congr rfl fun i _ => by ring
  simp_rw [e]
  have hdiag : ∀ i, ∫ ω, ((m i ω / q - 1) * (w i ω * x i ω)) ^ 2
      = (1 - q) / q * ∫ ω, (w i ω * x i ω) ^ 2 := fun i => by
    have h := hE i i
    have e1 : ∀ ω, ((m i ω / q - 1) * (w i ω * x i ω)) ^ 2
        = ((m i ω / q - 1) * (w i ω * x i ω)) * ((m i ω / q - 1) * (w i ω * x i ω)) := fun ω => sq _
    have e2 : ∀ ω, (m i ω / q - 1) * (m i ω / q - 1) = (m i ω / q - 1) ^ 2 := fun ω => (sq _).symm
    have e3 : ∀ ω, (w i ω * x i ω) * (w i ω * x i ω) = (w i ω * x i ω) ^ 2 := fun ω => (sq _).symm
    simp_rw [e1]
    rw [h]
    simp_rw [e2, e3]
    rw [hν2 i]
  have hO : ∀ i j, i ≠ j → ∫ ω, (m i ω / q - 1) * (m j ω / q - 1) = 0 := fun i j hij => by
    have hp : IndepFun (fun ω => m i ω / q - 1) (fun ω => m j ω / q - 1) :=
      (hpair i j hij).comp (φ := fun t : ℝ => t / q - 1) (ψ := fun t : ℝ => t / q - 1)
        (by fun_prop) (by fun_prop)
    rw [Gram.entry_indep hp (hνL i).aestronglyMeasurable (hνL j).aestronglyMeasurable, hν0 i, zero_mul]
  rw [Gram.expand_orth (fun i ω => (m i ω / q - 1) * (w i ω * x i ω)) (fun _ => 1)
    (Gram.pairInt_vec_indep (fun i ω => m i ω / q - 1) (fun i ω => w i ω * x i ω) hνind hνL hL2)
    (fun i j hij => by rw [hE i j, hO i j hij, zero_mul])]
  simp_rw [hdiag]
  simp [Finset.mul_sum]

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
