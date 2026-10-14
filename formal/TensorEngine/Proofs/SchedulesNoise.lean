/- Proof of the claim `gradient_noise_scale` (area Schedules, `tensor_engine/claims/schedules.py`): the attribution to
   McCandlish et al. derive the corresponding quadratic approximation. This proves the
   quadratic model of one SGD step. (a) the expected one-step loss change of the executed minibatch SGD step on an
   exactly quadratic loss, (b) its unique minimiser eps* = eps_max / (1 + B_noise / B) and minimum
   Delta L_max / (1 + B_noise / B), (c) the steps / examples hyperbola with its two limits, and the exponent reading
   max(1, B_noise / B) <= 1 + B_noise / B <= 2 max(1, B_noise / B). Imported by `Proofs/Schedules.lean`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Schedules

open MeasureTheory ProbabilityTheory Filter Topology

namespace TensorEngine
namespace SchedNoise

section Moments

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {d B : ℕ} (G : Fin d → ℝ) (C : Fin d → Fin d → ℝ) (ξ : Fin B → Ω → Fin d → ℝ)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- E[ξ_b,i ξ_c,j] = C i j for the same sample and 0 for independent ones. -/
lemma cross_moment (hL2 : ∀ b i, MemLp (fun ω => ξ b ω i) 2) (hind : iIndepFun ξ)
    (hmean : ∀ b i, ∫ ω, ξ b ω i = 0) (hcov : ∀ b i j, ∫ ω, ξ b ω i * ξ b ω j = C i j)
    (b c : Fin B) (i j : Fin d) :
    ∫ ω, ξ b ω i * ξ c ω j = if b = c then C i j else 0 := by
  split_ifs with h
  · subst h
    exact hcov b i j
  · have hij : IndepFun (fun ω => ξ b ω i) (fun ω => ξ c ω j) :=
      (hind.indepFun h).comp (measurable_pi_apply i) (measurable_pi_apply j)
    rw [hij.integral_fun_mul_eq_mul_integral (hL2 b i).aestronglyMeasurable (hL2 c j).aestronglyMeasurable,
      hmean b i, zero_mul]

/-- E[(G_i + ξ_b,i)(G_j + ξ_c,j)] = G_i G_j + [b = c] C i j. -/
lemma pair_moment (hL2 : ∀ b i, MemLp (fun ω => ξ b ω i) 2) (hind : iIndepFun ξ)
    (hmean : ∀ b i, ∫ ω, ξ b ω i = 0) (hcov : ∀ b i j, ∫ ω, ξ b ω i * ξ b ω j = C i j)
    (b c : Fin B) (i j : Fin d) :
    ∫ ω, (G i + ξ b ω i) * (G j + ξ c ω j) = G i * G j + if b = c then C i j else 0 := by
  have h1 : ∀ ω, (G i + ξ b ω i) * (G j + ξ c ω j)
      = G i * G j + (G i * ξ c ω j + (G j * ξ b ω i + ξ b ω i * ξ c ω j)) := fun ω => by ring
  simp_rw [h1]
  have ib : Integrable (fun ω => ξ b ω i) := (hL2 b i).integrable one_le_two
  have ic : Integrable (fun ω => ξ c ω j) := (hL2 c j).integrable one_le_two
  have ibc : Integrable (fun ω => ξ b ω i * ξ c ω j) := (hL2 b i).integrable_mul (hL2 c j)
  have i3 : Integrable (fun ω => G j * ξ b ω i + ξ b ω i * ξ c ω j) := (ib.const_mul _).add ibc
  have i2 : Integrable (fun ω => G i * ξ c ω j + (G j * ξ b ω i + ξ b ω i * ξ c ω j)) :=
    (ic.const_mul _).add i3
  rw [integral_add (integrable_const _) i2, integral_add (ic.const_mul _) i3,
    integral_add (ib.const_mul _) ibc, integral_const, integral_const_mul, integral_const_mul, hmean, hmean,
    cross_moment C ξ hL2 hind hmean hcov]
  simp

/-- The minibatch gradient's coordinates are in L². -/
lemma minibatch_memLp (hL2 : ∀ b i, MemLp (fun ω => ξ b ω i) 2) (g : Ω → Fin d → ℝ)
    (hg : ∀ ω i, g ω i = ((B : ℝ))⁻¹ * ∑ b, (G i + ξ b ω i)) (i : Fin d) :
    MemLp (fun ω => g ω i) 2 := by
  have : (fun ω => g ω i) = fun ω => ((B : ℝ))⁻¹ * ∑ b, (G i + ξ b ω i) := funext fun ω => hg ω i
  rw [this]
  exact (memLp_finsetSum (f := fun b ω => G i + ξ b ω i) _
    fun b _ => (memLp_const (G i)).add (hL2 b i)).const_mul _

/-- First moment of the minibatch gradient: E g_i = G_i. -/
lemma minibatch_mean (hB : 0 < B) (hL2 : ∀ b i, MemLp (fun ω => ξ b ω i) 2)
    (hmean : ∀ b i, ∫ ω, ξ b ω i = 0) (g : Ω → Fin d → ℝ)
    (hg : ∀ ω i, g ω i = ((B : ℝ))⁻¹ * ∑ b, (G i + ξ b ω i)) (i : Fin d) :
    ∫ ω, g ω i = G i := by
  simp_rw [hg]
  have hint : ∀ b, Integrable (fun ω => G i + ξ b ω i) := fun b =>
    (integrable_const _).add ((hL2 b i).integrable one_le_two)
  rw [integral_const_mul, integral_finsetSum _ fun b _ => hint b]
  have hb : ∀ b, ∫ ω, (G i + ξ b ω i) = G i := fun b => by
    rw [integral_add (integrable_const _) ((hL2 b i).integrable one_le_two), hmean]
    simp
  simp_rw [hb]
  have : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  simp
  field_simp

/-- Second moment of the minibatch gradient: E[g_i g_j] = G_i G_j + C i j / B. -/
lemma minibatch_second (hB : 0 < B) (hL2 : ∀ b i, MemLp (fun ω => ξ b ω i) 2) (hind : iIndepFun ξ)
    (hmean : ∀ b i, ∫ ω, ξ b ω i = 0) (hcov : ∀ b i j, ∫ ω, ξ b ω i * ξ b ω j = C i j)
    (g : Ω → Fin d → ℝ) (hg : ∀ ω i, g ω i = ((B : ℝ))⁻¹ * ∑ b, (G i + ξ b ω i)) (i j : Fin d) :
    ∫ ω, g ω i * g ω j = G i * G j + C i j / B := by
  have hprod : ∀ ω, g ω i * g ω j
      = ((B : ℝ))⁻¹ ^ 2 * ∑ b, ∑ c, (G i + ξ b ω i) * (G j + ξ c ω j) := by
    intro ω
    rw [hg, hg, mul_mul_mul_comm, Finset.sum_mul_sum]
    ring
  simp_rw [hprod]
  have hint : ∀ b c, Integrable (fun ω => (G i + ξ b ω i) * (G j + ξ c ω j)) := fun b c =>
    ((memLp_const (G i)).add (hL2 b i)).integrable_mul ((memLp_const (G j)).add (hL2 c j))
  rw [integral_const_mul, integral_finsetSum _ fun b _ => integrable_finsetSum _ fun c _ => hint b c]
  simp_rw [integral_finsetSum _ fun c _ => hint _ c, pair_moment G C ξ hL2 hind hmean hcov]
  have : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  simp [Finset.sum_add_distrib]
  field_simp

end Moments

/-- The quadratic f(ε) = -ε a + ε²/2 (c + T/B) has the unique minimiser a/c/(1 + T/c/B), with minimum
    -(a²)/(2c)/(1 + T/c/B). -/
lemma quad_min (a c T B : ℝ) (hc : 0 < c) (hT : 0 ≤ T) (hB : 0 < B) :
    (∀ ε : ℝ, ε ≠ a / c / (1 + T / c / B) →
      -(a / c / (1 + T / c / B)) * a + (a / c / (1 + T / c / B)) ^ 2 / 2 * (c + T / B)
        < -ε * a + ε ^ 2 / 2 * (c + T / B)) ∧
    -(a / c / (1 + T / c / B)) * a + (a / c / (1 + T / c / B)) ^ 2 / 2 * (c + T / B)
      = -(a ^ 2) / (2 * c) / (1 + T / c / B) := by
  have hk : 0 < c + T / B := by positivity
  have hes : a / c / (1 + T / c / B) = a / (c + T / B) := by
    field_simp
  have hden : 1 + T / c / B = (c + T / B) / c := by
    field_simp
  rw [hes, hden]
  constructor
  · intro ε hne
    have hdiff : -ε * a + ε ^ 2 / 2 * (c + T / B) - (-(a / (c + T / B)) * a + (a / (c + T / B)) ^ 2 / 2 * (c + T / B))
        = (c + T / B) / 2 * (ε - a / (c + T / B)) ^ 2 := by
      field_simp
      ring
    have hsq : 0 < (ε - a / (c + T / B)) ^ 2 := by
      have : ε - a / (c + T / B) ≠ 0 := sub_ne_zero.mpr hne
      positivity
    nlinarith
  · field_simp
    ring

theorem identity : gradient_noise_scale_identity := by
  refine ⟨?_, ?_⟩
  · intro Ω _ _ d B G θ0 H C L0 a c T L ξ g hB hL hL2 hind hmean hcov hg ha hc hT
    -- the covariance is symmetric (it is a second moment of one sample; B ≥ 1 provides the sample)
    have hsym : ∀ i j, C i j = C j i := by
      intro i j
      rw [← hcov ⟨0, hB⟩ i j, ← hcov ⟨0, hB⟩ j i]
      simp_rw [mul_comm]
    have hBr : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
    have hgL2 := minibatch_memLp G ξ hL2 g hg
    -- (a): the expected change, from the first and second moments of the minibatch gradient
    have hstep : ∀ ε : ℝ, ∫ ω, (L (fun i => θ0 i - ε * g ω i) - L θ0) = -ε * a + ε ^ 2 / 2 * (c + T / B) := by
      intro ε
      have hpt : ∀ ω, L (fun i => θ0 i - ε * g ω i) - L θ0
          = ∑ i, (-ε * G i) * g ω i + ∑ i, ∑ j, (ε ^ 2 / 2 * H i j) * (g ω i * g ω j) := by
        intro ω
        rw [hL, hL]
        simp only [sub_self, zero_mul, mul_zero, Finset.sum_const_zero, add_zero]
        have h1 : ∑ i, G i * (θ0 i - ε * g ω i - θ0 i) = ∑ i, (-ε * G i) * g ω i :=
          Finset.sum_congr rfl fun i _ => by ring
        have h2 : 1 / 2 * ∑ i, ∑ j, (θ0 i - ε * g ω i - θ0 i) * H i j * (θ0 j - ε * g ω j - θ0 j)
            = ∑ i, ∑ j, (ε ^ 2 / 2 * H i j) * (g ω i * g ω j) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by ring
        rw [h1, h2]
        ring
      simp_rw [hpt]
      have hi1 : ∀ i, Integrable (fun ω => (-ε * G i) * g ω i) := fun i =>
        ((hgL2 i).integrable one_le_two).const_mul _
      have hi2 : ∀ i j, Integrable (fun ω => (ε ^ 2 / 2 * H i j) * (g ω i * g ω j)) := fun i j =>
        ((hgL2 i).integrable_mul (hgL2 j)).const_mul _
      rw [integral_add (integrable_finsetSum _ fun i _ => hi1 i)
          (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hi2 i j),
        integral_finsetSum _ fun i _ => hi1 i,
        integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hi2 i j]
      simp_rw [integral_finsetSum _ fun j _ => hi2 _ j, integral_const_mul,
        minibatch_mean G ξ hB hL2 hmean g hg, minibatch_second G C ξ hB hL2 hind hmean hcov g hg]
      rw [ha, hc, hT]
      have hsplit : ∀ i j, ε ^ 2 / 2 * H i j * (G i * G j + C i j / B)
          = ε ^ 2 / 2 * (G i * H i j * G j) + ε ^ 2 / 2 * (H i j * C j i / B) := by
        intro i j
        rw [hsym i j]
        ring
      simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_div]
      have h3 : ∑ i, -ε * G i * G i = -ε * ∑ i, G i ^ 2 := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [h3]
      ring
    refine ⟨hstep, fun hc0 hT0 => ?_⟩
    obtain ⟨hlt, hval⟩ := quad_min a c T B hc0 hT0 (by exact_mod_cast hB)
    refine ⟨fun ε hne => ?_, ?_⟩
    · rw [hstep, hstep]
      exact hlt ε hne
    · rw [hstep]
      exact hval
  · intro Δ pmax Bn Smin Emin S hΔ hp hBn hS hSmin hEmin
    have hform : ∀ B : ℝ, 0 < B → S B = Δ / pmax * (1 + Bn / B) := by
      intro B hB
      rw [hS B hB]
      have : 0 < 1 + Bn / B := by positivity
      field_simp
    have hq : 0 < Δ / pmax := by positivity
    refine ⟨fun B hB => ⟨?_, ?_, ?_⟩, ?_, ?_⟩
    · rw [hform B hB, hEmin, hSmin]
      field_simp
      ring
    · rw [hform B hB, hSmin]
      have : 0 < Bn / B := by positivity
      nlinarith
    · rw [hform B hB, hEmin, hSmin]
      have : B * (Δ / pmax * (1 + Bn / B)) = Δ / pmax * B + Bn * (Δ / pmax) := by
        field_simp
      rw [this]
      nlinarith
    · have hlim : Tendsto (fun B : ℝ => Δ / pmax * (1 + Bn / B)) atTop (𝓝 (Δ / pmax * (1 + 0))) :=
        (tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)).const_mul _
      have h0 : Δ / pmax * (1 + 0) = Smin := by
        rw [hSmin]
        ring
      rw [h0] at hlim
      exact hlim.congr' ((eventually_gt_atTop 0).mono fun B hB => (hform B hB).symm)
    · have hlim : Tendsto (fun B : ℝ => Δ / pmax * (B + Bn)) (𝓝[>] 0) (𝓝 (Δ / pmax * (0 + Bn))) :=
        ((continuous_const.mul (continuous_id.add continuous_const)).tendsto 0).mono_left nhdsWithin_le_nhds
      have hE : Δ / pmax * (0 + Bn) = Emin := by
        rw [hEmin, hSmin]
        ring
      rw [hE] at hlim
      refine hlim.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with B (hB : 0 < B)
      rw [hform B hB]
      field_simp

theorem scaling : gradient_noise_scale_scaling := by
  intro N b n hN
  have hx : (N : ℝ) ^ ((1 : ℝ) * n + (-1 : ℝ) * b) = N ^ n / N ^ b := by
    rw [← Real.rpow_sub hN]
    congr 1
    ring
  have hpos : 0 ≤ N ^ n / N ^ b := by positivity
  rw [hx]
  constructor
  · exact max_le (by linarith) (by linarith)
  · have h1 := le_max_left 1 (N ^ n / N ^ b)
    have h2 := le_max_right 1 (N ^ n / N ^ b)
    linarith

end SchedNoise
end TensorEngine
