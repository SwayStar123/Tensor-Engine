import TensorEngine.Generated.AttentionScale
import TensorEngine.Proofs.AttentionScale.Remainder
/-! Proofs of the AttentionScale claims (`tensor_engine/claims/attention_scale.py`): the linearised output's exact
    second moment on the executed attention ops (`Proofs/AttentionScale/Moment.lean`) and its pointwise remainder
    bound (`Proofs/AttentionScale/Remainder.lean`). -/

namespace TensorEngine

open MeasureTheory

theorem attention_score_scale_moment_identity_holds : attention_score_scale_moment_identity := by
  unfold attention_score_scale_moment_identity
  refine ⟨fun T t0 s0 z v => AttentionScale.attend_softmax_hasDerivAt t0 s0 z v,
    fun T t0 s0 z v _ hz => AttentionScale.attend_softmax_remainder t0 s0 z v hz, ?_, ?_⟩
  · intro Ω _ _ T n m d Wq Wk Wv σq σk σv j h c s0 t0 hqk hv hq2 hk2 hv2 hqcov hkcov hkmean hvcov
    exact AttentionScale.attention_linearized_moment Wq Wk Wv hqk hv hq2 hk2 σq σk σv j hv2 hqcov hkcov hkmean
      hvcov h c s0 t0
  · intro T d h w lam hw h1 hx hlam
    obtain ⟨hlo, hhi⟩ := AttentionScale.linMoment_comparable hw h1 hx hlam
    obtain ⟨hgl, hgu⟩ := AttentionScale.secondOrder_gap hw h1 hx
    exact ⟨hlo, hhi, hgl, by nlinarith [sq_nonneg (AttentionScale.meanSq h w)]⟩

theorem attention_score_scale_moment_scaling_holds : attention_score_scale_moment_scaling := by
  intro N μ ℓ ρ hN
  simp only [← mul_pow, ← Real.rpow_add hN, one_mul]

end TensorEngine
