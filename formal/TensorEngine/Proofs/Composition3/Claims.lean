/- Round 3, composition: proofs of the generated statements (`Generated/Composition.lean`) of the round-3 claims
   `deep_mlp_init` (from `DeepMlp.lean`), `residual_mlp_stream` (from `MlpStream.lean`, plus the α ≥ 1/2 bound and
   the α < 1/2 divergence) and `residual_attention_stream` (from `AttnStreamInit.lean`). `Proofs/Composition.lean`
   states `<claim>_identity_holds` with these. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Common
import TensorEngine.Generated.Composition
import TensorEngine.Proofs.Composition3.AttnStreamInit
import TensorEngine.Proofs.Composition3.DeepMlp
import TensorEngine.Proofs.Composition3.MlpStream

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

theorem deep_mlp_init_holds : deep_mlp_init_identity := by
  intro Ω _ _ n k s C act x W h hact hC hWm hind hL2 hrow hmean hvar h0 hrec
  have key := fun c : ℝ => deep_mlp_init n k s act x W h C c hact hC hWm hind hL2 hrow hmean hvar h0 hrec
  exact ⟨(key 0).1, (key 0).2.1, (key 0).2.2.1, (key 0).2.2.2.1, fun c => (key c).2.2.2.2⟩

/-- L^(1-2α) bound: for L ≥ 1, α ≥ 1/2, L (c L^-α)² ≤ c². -/
theorem depth_factor_le (L : ℕ) (c α : ℝ) (hL : 1 ≤ L) (hα : 1 / 2 ≤ α) :
    (L : ℝ) * (c * (L : ℝ) ^ (-α)) ^ 2 ≤ c ^ 2 := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  have hpow : (L : ℝ) * (c * (L : ℝ) ^ (-α)) ^ 2 = (L : ℝ) ^ (1 - 2 * α) * c ^ 2 := by
    rw [mul_pow, rpow_sq_eq hLpos, show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos,
      Real.rpow_one]
    ring
  have h1 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
  rw [hpow]
  nlinarith [sq_nonneg c]

theorem depth_factor_eq (L : ℕ) (c α : ℝ) (hL : 1 ≤ L) :
    (L : ℝ) * (c * (L : ℝ) ^ (-α)) ^ 2 = (L : ℝ) ^ (1 - 2 * α) * c ^ 2 := by
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  rw [mul_pow, rpow_sq_eq hLpos, show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos,
    Real.rpow_one]
  ring

theorem residual_mlp_stream_holds : residual_mlp_stream_identity := by
  refine ⟨?_, ?_⟩
  · intro Ω _ _ n m a k1 k2 s1 s2 eps γ C act x0 U V x heps hact hC hUm hVm hind hUV hU2 hUrow hUmean hUvar
      hV2 hVrow hVmean hVvar hx0 hrec
    obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩ := mlp_stream_init n m a k1 k2 s1 s2 eps γ C act x0 U V x heps hact hC
      hUm hVm hind hUV hU2 hUrow hUmean hUvar hV2 hVrow hVmean hVvar hx0 hrec
    refine ⟨h0, h1, h2, h3, h4, h5, h6, ?_, h7⟩
    intro L c α hL hα ha
    have hC0 : 0 ≤ C := by
      have := hC 1
      nlinarith [sq_nonneg (act 1)]
    have hK : 0 ≤ k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2)))))) := by positivity
    have hf := depth_factor_le L c α hL hα
    rw [← ha] at hf
    calc ∫ ω, Ops.meanSquare n (x L ω)
        ≤ Ops.meanSquare n x0
          + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2)))))))) :=
          h6 L
      _ = Ops.meanSquare n x0
          + ((L : ℝ) * a ^ 2) * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2))))))) := by
          ring
      _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_right hf hK]
  · intro n m k1 k2 s1 s2 γ c c0 α M x0 hα hne
    -- K: the per-block increment's coefficient, positive
    set K : ℝ := k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (c / 2 * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2)))))) with hKdef
    rcases lt_or_ge c 0 with hc | hc
    · -- no act satisfies the flip identity with c < 0 (act(1)² + act(-1)² ≥ 0): the statement is vacuous
      refine ⟨0, ?_⟩
      intro Ω _ _ L act U V x _ _ hflip
      exfalso
      have := hflip 1
      nlinarith [sq_nonneg (act 1), sq_nonneg (act (-1))]
    have hne' := hne
    simp only [ne_eq, mul_eq_zero, not_or] at hne'
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨hc0', hk1⟩, hk2⟩, hs1⟩, hs2⟩, hγ⟩, hcne⟩, hm⟩, hn⟩ := hne'
    have hcpos : 0 < c := lt_of_le_of_ne hc (Ne.symm hcne)
    have hmpos : (0 : ℝ) < m := lt_of_le_of_ne (Nat.cast_nonneg m) (Ne.symm hm)
    have hnpos : (0 : ℝ) < n := lt_of_le_of_ne (Nat.cast_nonneg n) (Ne.symm hn)
    have hprod : c0 * k1 * k2 * s1 * s2 * γ ≠ 0 := by simp [hc0', hk1, hk2, hs1, hs2, hγ]
    have hKpos : 0 < c0 ^ 2 * K := by
      rw [show c0 ^ 2 * K = (c0 * k1 * k2 * s1 * s2 * γ) ^ 2 * (c / 2 * (m : ℝ) * (n : ℝ)) by rw [hKdef]; ring]
      exact mul_pos (lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hprod)))
        (mul_pos (mul_pos (half_pos hcpos) hmpos) hnpos)
    have ht := (tendsto_rpow_atTop (show (0 : ℝ) < 1 - 2 * α by linarith)).comp tendsto_natCast_atTop_atTop
    obtain ⟨L0, hL0⟩ := Filter.eventually_atTop.mp (ht.eventually_gt_atTop (M / (c0 ^ 2 * K)))
    refine ⟨max L0 1, ?_⟩
    intro Ω _ _ L act U V x hL hact hflip hUm hVm hind hUV hU2 hUrow hUmean hUvar hsym hV2 hVrow hVmean hVvar hx0
      hrec hnz
    have key := mlp_stream_init n m (c0 * (L : ℝ) ^ (-α)) k1 k2 s1 s2 0 γ c act x0 U V x le_rfl hact
      (sq_le_of_flip act c hflip) hUm hVm hind hUV hU2 hUrow hUmean hUvar hV2 hVrow hVmean hVvar hx0 hrec
    have heq := key.2.2.2.2.2.2.2 c hflip hsym rfl hnz L
    rw [heq]
    have hL1 : 1 ≤ L := le_of_max_le_right hL
    have h := hL0 L (le_of_max_le_left hL)
    simp only [Function.comp] at h
    rw [div_lt_iff₀ hKpos] at h
    have hdf := depth_factor_eq L c0 α hL1
    have hms0 := Ops.meanSquare_nonneg n x0
    have hexp : (L : ℝ) * ((c0 * (L : ℝ) ^ (-α)) ^ 2 * K) = (L : ℝ) ^ (1 - 2 * α) * (c0 ^ 2 * K) := by
      rw [← mul_assoc, hdf]; ring
    rw [hKdef] at hexp h
    linarith

theorem residual_attention_stream_holds : residual_attention_stream_identity := by
  intro Ω _ _ T n dq d a kq kk kv ko f sV sO eps γ x0 WQ WK WV WO x heps hQm hKm hVm hOm hind hQKV hQKVO hV2 hVrow
    hVmean hVvar hO2 hOrow hOmean hOvar hx0 hrec
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := attn_stream_init T n dq d a kq kk kv ko f sV sO eps γ x0 WQ WK WV WO x heps
    hQm hKm hVm hOm hind hQKV hQKVO hV2 hVrow hVmean hVvar hO2 hOrow hOmean hOvar hx0 hrec
  unfold attnZeta at h5
  refine ⟨h0, h1, h2, h3, h4, h5, fun l ω t => attend_sq_le _ _ γ
    (fun s => meanSquare_rmsnormGain_le n eps γ heps _) t, h6, ?_⟩
  intro L c α t hL hα ha
  have hK : 0 ≤ ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2 * ((n : ℝ) * γ ^ 2))))) := by positivity
  have hf := depth_factor_le L c α hL hα
  rw [← ha] at hf
  calc ∫ ω, Ops.meanSquare n (x L ω t)
      ≤ Ops.meanSquare n (x0 t) + (L : ℝ) * (a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ((n : ℝ) * γ ^ 2))))))) := h6 L t
    _ = Ops.meanSquare n (x0 t) + ((L : ℝ) * a ^ 2) * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ((n : ℝ) * γ ^ 2)))))) := by ring
    _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_right hf hK]

end Comp3
end TensorEngine
