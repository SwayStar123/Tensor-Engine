/- Proofs of the Decay claims (`tensor_engine/claims/decay.py`): the tangent-momentum equilibrium (and its exact
   rotating witness in ℂ), the coherence certificate with its attained extremes and the biased-sign witness, and the
   radius and target-decay branches. -/
import TensorEngine.Generated.Decay
import TensorEngine.Proofs.SchedulesWd
import Mathlib.Analysis.InnerProductSpace.Basic

open Filter Topology

namespace TensorEngine
namespace Decay

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- One coupled-decay step's energy: |a W - η u|² = a² |W|² - 2 a η <W,u> + η² |u|². -/
lemma step_energy (a η : ℝ) (W u : E) :
    ‖a • W - η • u‖ ^ 2 = a ^ 2 * ‖W‖ ^ 2 - 2 * a * η * inner ℝ W u + η ^ 2 * ‖u‖ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
  ring

/-- A loss invariant under positive rescaling of W has its gradient orthogonal to W. -/
lemma scale_orthogonal (L : E → ℝ) (W g : E) (hL : HasFDerivAt L (innerSL ℝ g) W)
    (hinv : ∀ s : ℝ, 0 < s → L (s • W) = L W) : inner ℝ W g = 0 := by
  have hpath : HasDerivAt (fun s : ℝ => s • W) W 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).smul_const W
  have hL1 : HasFDerivAt L (innerSL ℝ g) ((1 : ℝ) • W) := by rwa [one_smul]
  have h1 : HasDerivAt (fun s : ℝ => L (s • W)) (innerSL ℝ g W) 1 := hL1.comp_hasDerivAt (1 : ℝ) hpath
  have h0 : HasDerivAt (fun s : ℝ => L (s • W)) 0 1 := by
    apply (hasDerivAt_const (1 : ℝ) (L W)).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with s hs
    exact hinv s hs
  have h := h1.unique h0
  rw [innerSL_apply_apply] at h
  rw [real_inner_comm]
  exact h

/-- A sequence with `e (t+1) = q e t + h t`, `0 ≤ q < 1`, `h → 0`, tends to 0 (`SchedWd.tendsto_zero_of_rec`), read
    as convergence of `x` to `x*`. -/
lemma tendsto_of_rec (q xs : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1) (x h : ℕ → ℝ)
    (hrec : ∀ t, x (t + 1) - xs = q * (x t - xs) + h t) (hh : Tendsto h atTop (𝓝 0)) :
    Tendsto x atTop (𝓝 xs) := by
  have := SchedWd.tendsto_zero_of_rec q hq0 hq1 (fun t => x t - xs) h hrec hh
  simpa using this.add_const xs

theorem tangent_momentum (a β η c U : ℝ) (W m g : ℕ → E)
    (hW : ∀ t, W (t + 1) = a • W t - η • m t) (hm : ∀ t, m (t + 1) = β • m t + c • g (t + 1))
    (hg : ∀ t, inner ℝ (W t) (g t) = 0) (hU : ∀ t, ‖m t‖ = U)
    (ha0 : 0 < a) (ha1 : a < 1) (hb0 : 0 ≤ β) (hb1 : β < 1) :
    Tendsto (fun t => inner ℝ (W t) (m t)) atTop (𝓝 (-(β * η * U ^ 2) / (1 - a * β))) ∧
    Tendsto (fun t => ‖W t‖ ^ 2) atTop
      (𝓝 (η ^ 2 * U ^ 2 * ((1 + a * β) / (1 - a * β)) / (1 - a ^ 2))) := by
  have hab : a * β < 1 := by nlinarith
  have hab0 : 0 ≤ a * β := by positivity
  have hd : (1 - a * β) ≠ 0 := by linarith
  have hD : (1 - a ^ 2) ≠ 0 := by nlinarith
  set Qs := -(β * η * U ^ 2) / (1 - a * β) with hQs
  have hQrec : ∀ t, inner ℝ (W (t + 1)) (m (t + 1)) = a * β * inner ℝ (W t) (m t) - β * η * U ^ 2 := by
    intro t
    rw [hm t, inner_add_right, real_inner_smul_right, real_inner_smul_right, hg (t + 1), hW t, inner_sub_left,
      real_inner_smul_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hU t]
    ring
  have hQ : Tendsto (fun t => inner ℝ (W t) (m t)) atTop (𝓝 Qs) := by
    refine tendsto_of_rec (a * β) Qs hab0 hab _ (fun _ => 0) (fun t => ?_) tendsto_const_nhds
    rw [hQrec t, hQs]
    field_simp
    ring
  refine ⟨hQ, ?_⟩
  set Ss := η ^ 2 * U ^ 2 * ((1 + a * β) / (1 - a * β)) / (1 - a ^ 2) with hSs
  refine tendsto_of_rec (a ^ 2) Ss (sq_nonneg a) (by nlinarith) _
    (fun t => -2 * a * η * (inner ℝ (W t) (m t) - Qs)) (fun t => ?_) ?_
  · rw [hW t, step_energy, hU t, hSs, hQs]
    field_simp
    ring
  · simpa using (hQ.sub_const Qs).const_mul (-2 * a * η)

theorem tangent_coherence (a β η U : ℝ) (ha0 : 0 < a) (ha1 : a < 1) (hb0 : 0 ≤ β) (hb1 : β < 1)
    (hη : 0 < η) (hU : 0 < U) :
    -(β * η * U ^ 2) / (1 - a * β) /
        (Real.sqrt (η ^ 2 * U ^ 2 * ((1 + a * β) / (1 - a * β)) / (1 - a ^ 2)) * U)
      = -β * Real.sqrt ((1 - a ^ 2) / (1 - a ^ 2 * β ^ 2)) ∧
    1 ≤ (1 + a * β) / (1 - a * β) ∧ (1 + a * β) / (1 - a * β) ≤ (1 + β) / (1 - β) := by
  have hab : a * β < 1 := by nlinarith
  have hab0 : 0 ≤ a * β := by positivity
  have hd : 0 < 1 - a * β := by linarith
  have hD : 0 < 1 - a ^ 2 := by nlinarith
  have hd2 : 0 < 1 - a ^ 2 * β ^ 2 := by nlinarith
  set A := η ^ 2 * U ^ 2 * ((1 + a * β) / (1 - a * β)) / (1 - a ^ 2) with hA
  set B := (1 - a ^ 2) / (1 - a ^ 2 * β ^ 2) with hB
  have hApos : 0 < A := by rw [hA]; apply div_pos _ hD; apply mul_pos (by positivity); apply div_pos _ hd; linarith
  have hAB : A * B = (η * U / (1 - a * β)) ^ 2 := by
    rw [hA, hB]
    have : 1 - a ^ 2 * β ^ 2 = (1 - a * β) * (1 + a * β) := by ring
    rw [this]
    field_simp
    ring
  have hXY : Real.sqrt A * Real.sqrt B = η * U / (1 - a * β) := by
    rw [← Real.sqrt_mul hApos.le, hAB, Real.sqrt_sq (by positivity)]
  have hX : 0 < Real.sqrt A := Real.sqrt_pos.mpr hApos
  refine ⟨?_, ?_, ?_⟩
  · rw [div_eq_iff (by positivity)]
    have : -β * Real.sqrt B * (Real.sqrt A * U) = -β * U * (Real.sqrt A * Real.sqrt B) := by ring
    rw [this, hXY]
    field_simp
  · rw [le_div_iff₀ hd]
    linarith
  · rw [div_le_div_iff₀ hd (by linarith)]
    nlinarith

theorem tangent_identity : decay_tangent_momentum_identity :=
  ⟨fun L W g hL hinv => scale_orthogonal L W g hL hinv,
   fun a β η c U W m g hW hm hg hU ha0 ha1 hb0 hb1 =>
     tangent_momentum a β η c U W m g hW hm hg hU ha0 ha1 hb0 hb1,
   tangent_coherence⟩

/-- The certificate: the balance fixes the radial share from K, and |M| ≤ R U bounds K. -/
theorem certificate (a η U R M K : ℝ) (ha0 : 0 < a) (ha1 : a < 1) (hη : 0 < η) (hU : 0 < U) (hR : 0 < R)
    (hbal : (1 - a ^ 2) * R ^ 2 + 2 * a * η * M = η ^ 2 * U ^ 2)
    (hK : K = (1 - a ^ 2) * R ^ 2 / (η ^ 2 * U ^ 2)) :
    M / (R * U) = -Real.sqrt (1 - a ^ 2) * (K - 1) / (2 * a * Real.sqrt K) ∧
    (|M| ≤ R * U → (1 - a) / (1 + a) ≤ K ∧ K ≤ (1 + a) / (1 - a)) := by
  have hD : 0 < 1 - a ^ 2 := by nlinarith
  have hs : 0 < Real.sqrt (1 - a ^ 2) := Real.sqrt_pos.mpr hD
  have hsq : Real.sqrt (1 - a ^ 2) ^ 2 = 1 - a ^ 2 := Real.sq_sqrt hD.le
  have hsK : Real.sqrt K = Real.sqrt (1 - a ^ 2) * R / (η * U) := by
    rw [hK, show (1 - a ^ 2) * R ^ 2 / (η ^ 2 * U ^ 2) = (Real.sqrt (1 - a ^ 2) * R / (η * U)) ^ 2 by
      rw [div_pow, mul_pow, mul_pow, hsq]]
    exact Real.sqrt_sq (by positivity)
  refine ⟨?_, fun hM => ?_⟩
  · rw [hsK, hK]
    field_simp
    rw [hsq]
    linear_combination (-(4 : ℝ) * a * η * U ^ 2 * R) * hbal
  · obtain ⟨hM1, hM2⟩ := abs_le.mp hM
    have hy : 0 < η * U := by positivity
    -- η²U² ≤ (1-a²)R² + 2aRηU factors as ((1+a)R - ηU)((1-a)R + ηU) ≥ 0
    have hlo : η * U ≤ (1 + a) * R := by
      by_contra h
      push_neg at h
      nlinarith [mul_pos (show 0 < (1 - a) * R + η * U by nlinarith) (show 0 < η * U - (1 + a) * R by linarith)]
    have hhi : (1 - a) * R ≤ η * U := by
      by_contra h
      push_neg at h
      nlinarith [mul_pos (show 0 < (1 + a) * R + η * U by nlinarith) (show 0 < (1 - a) * R - η * U by linarith)]
    rw [hK]
    constructor
    · rw [div_le_div_iff₀ (by linarith) (by positivity)]
      have : (η * U) ^ 2 ≤ ((1 + a) * R) ^ 2 := pow_le_pow_left₀ hy.le hlo 2
      nlinarith
    · rw [div_le_div_iff₀ (by positivity) (by linarith)]
      have : ((1 - a) * R) ^ 2 ≤ (η * U) ^ 2 := pow_le_pow_left₀ (by nlinarith) hhi 2
      nlinarith

/-- A frozen update drives W to -(η/(1-a)) u; an alternating one to the 2-cycle ±(η/(1+a)) u. -/
theorem extremes (a η : ℝ) (u : E) (W : ℕ → E) (ha0 : 0 < a) (ha1 : a < 1) :
    ((∀ t, W (t + 1) = a • W t - η • u) →
      Tendsto (fun t => ‖W t‖ ^ 2) atTop (𝓝 (η ^ 2 * ‖u‖ ^ 2 / (1 - a) ^ 2))) ∧
    ((∀ t, W (t + 1) = a • W t - η • ((-1 : ℝ) ^ t • u)) →
      Tendsto (fun t => ‖W t‖ ^ 2) atTop (𝓝 (η ^ 2 * ‖u‖ ^ 2 / (1 + a) ^ 2))) := by
  have hpow : Tendsto (fun t : ℕ => a ^ t) atTop (𝓝 0) := tendsto_pow_atTop_nhds_zero_of_lt_one ha0.le ha1
  constructor
  · intro hW
    set w := (-(η / (1 - a))) • u with hw
    have hc : a * (-(η / (1 - a))) - η = -(η / (1 - a)) := by field_simp; ring
    have hclosed : ∀ t, W t = a ^ t • (W 0 - w) + w := by
      intro t
      induction t with
      | zero => simp
      | succ k ih =>
        rw [hW k, ih, smul_add, smul_smul, ← pow_succ', hw, smul_smul, add_sub_assoc, ← sub_smul, hc]
    have hlim : Tendsto W atTop (𝓝 w) := by
      have := (hpow.smul_const (W 0 - w)).add_const w
      rw [zero_smul, zero_add] at this
      exact this.congr fun t => (hclosed t).symm
    have := (hlim.norm).pow 2
    convert this using 2
    rw [hw, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, neg_div, neg_sq, div_pow]
    ring
  · intro hW
    set w := (η / (1 + a)) • u with hw
    have hc : -(η / (1 + a)) = a * (η / (1 + a)) - η := by field_simp; ring
    have hclosed : ∀ t, W t = a ^ t • (W 0 - w) + (-1 : ℝ) ^ t • w := by
      intro t
      induction t with
      | zero => simp
      | succ k ih =>
        rw [hW k, ih, smul_add, smul_smul, ← pow_succ', hw, smul_smul, smul_smul, smul_smul, add_sub_assoc,
          ← sub_smul, pow_succ]
        congr 2
        linear_combination (-1 : ℝ) ^ k * hc
    have hnorm : Tendsto (fun t => ‖W t‖) atTop (𝓝 ‖w‖) := by
      have hsmall : Tendsto (fun t : ℕ => a ^ t * ‖W 0 - w‖) atTop (𝓝 0) := by
        simpa using hpow.mul_const ‖W 0 - w‖
      refine tendsto_iff_norm_sub_tendsto_zero.mpr (squeeze_zero (fun _ => norm_nonneg _) (fun t => ?_) hsmall)
      have h1 : ‖(-1 : ℝ) ^ t • w‖ = ‖w‖ := by rw [norm_smul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
      calc ‖‖W t‖ - ‖w‖‖ = |‖W t‖ - ‖(-1 : ℝ) ^ t • w‖| := by rw [h1, Real.norm_eq_abs]
        _ ≤ ‖W t - (-1 : ℝ) ^ t • w‖ := abs_norm_sub_norm_le _ _
        _ = a ^ t * ‖W 0 - w‖ := by
          rw [hclosed t, add_sub_cancel_right, norm_smul, norm_pow, Real.norm_eq_abs, abs_of_pos ha0]
    convert hnorm.pow 2 using 2
    rw [hw, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, div_pow]
    ring

theorem certificate_identity : decay_coherence_certificate_identity := by
  refine ⟨fun a η W u => step_energy a η W u, certificate, fun a η u W ha0 ha1 => extremes a η u W ha0 ha1,
    fun N d hd hN => ?_, ⟨by norm_num, fun x hx => ?_⟩, fun a η μ ha0 ha1 hμ => ?_⟩
  · have hd0 : d ≠ 0 := ne_of_gt hd
    have hN0 : N ≠ 0 := by linarith
    field_simp
    ring
  · obtain ⟨h1, h2⟩ := abs_le.mp hx
    rw [Real.sign_of_neg (by linarith), Real.sign_of_pos (by linarith)]
    norm_num
  · refine tendsto_of_rec a (η / (2 * (1 - a))) ha0.le ha1 μ (fun _ => 0) (fun t => ?_) tendsto_const_nhds
    rw [hμ t]
    have : (1 - a) ≠ 0 := by linarith
    field_simp
    ring

theorem radius (a η U c R : ℝ) (ha0 : 0 < a) (ha1 : a < 1) (hη : 0 < η) (hU : 0 < U) (hR : 0 ≤ R)
    (hbal : R ^ 2 = a ^ 2 * R ^ 2 - 2 * a * η * c * R * U + η ^ 2 * U ^ 2) :
    R = η * U / Real.sqrt (1 - a ^ 2) *
      (Real.sqrt (1 + (a * c / Real.sqrt (1 - a ^ 2)) ^ 2) - a * c / Real.sqrt (1 - a ^ 2)) := by
  have hD : 0 < 1 - a ^ 2 := by nlinarith
  set s := Real.sqrt (1 - a ^ 2) with hs_def
  have hs : 0 < s := Real.sqrt_pos.mpr hD
  have hss : s ^ 2 = 1 - a ^ 2 := Real.sq_sqrt hD.le
  set z := a * c / s with hz_def
  have hz : s * z = a * c := by rw [hz_def]; field_simp
  set T := Real.sqrt (1 + z ^ 2) with hT_def
  have hT : T ^ 2 = 1 + z ^ 2 := Real.sq_sqrt (by positivity)
  have hT0 : 0 ≤ T := Real.sqrt_nonneg _
  have hTz : -z < T := by
    by_contra h
    push_neg at h
    nlinarith
  have hy : 0 < η * U := by positivity
  have hkey : (s * R + η * U * z) ^ 2 = (η * U * T) ^ 2 := by
    linear_combination R ^ 2 * hss + 2 * η * U * R * hz + η ^ 2 * U ^ 2 * hT - hbal
  have hpos : 0 < s * R + η * U * z + η * U * T := by nlinarith [mul_nonneg hs.le hR]
  have hsub : s * R + η * U * z - η * U * T = 0 := by
    have : (s * R + η * U * z - η * U * T) * (s * R + η * U * z + η * U * T) = 0 := by
      linear_combination hkey
    rcases mul_eq_zero.mp this with h | h
    · exact h
    · linarith
  field_simp
  linarith

theorem branches (q c a : ℝ) (hq0 : 0 < q) (hq1 : q < 1) (hc : |c| ≤ 1) :
    ((1 = a ^ 2 - 2 * a * c * q + q ^ 2 ↔
        a = q * c + Real.sqrt (1 - q ^ 2 * (1 - c ^ 2)) ∨ a = q * c - Real.sqrt (1 - q ^ 2 * (1 - c ^ 2))) ∧
      (q * c + Real.sqrt (1 - q ^ 2 * (1 - c ^ 2)) ≤ 1 ↔ c ≤ q / 2)) := by
  have hc2 : c ^ 2 ≤ 1 := by nlinarith [abs_le.mp hc, sq_abs c]
  have harg : 0 ≤ 1 - q ^ 2 * (1 - c ^ 2) := by nlinarith
  set S := Real.sqrt (1 - q ^ 2 * (1 - c ^ 2)) with hS_def
  have hS : S ^ 2 = 1 - q ^ 2 * (1 - c ^ 2) := Real.sq_sqrt harg
  have hS0 : 0 ≤ S := Real.sqrt_nonneg _
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, ⟨fun h => ?_, fun h => ?_⟩⟩
  · have : (a - (q * c + S)) * (a - (q * c - S)) = 0 := by linear_combination -h + hS
    rcases mul_eq_zero.mp this with h' | h'
    · left; linarith
    · right; linarith
  · rcases h with rfl | rfl <;> linear_combination -hS
  · have h1 : 0 ≤ 1 - q * c := by linarith
    have : S ^ 2 ≤ (1 - q * c) ^ 2 := pow_le_pow_left₀ hS0 (by linarith) 2
    nlinarith
  · have h1 : 0 ≤ 1 - q * c := by nlinarith [abs_le.mp hc]
    have : S ≤ 1 - q * c := (Real.sqrt_le_left h1).mpr (by nlinarith)
    linarith


theorem adam_orbit : decay_adam_tangent_orbit_identity := by
  intro a η ε β₁ β₂ H b ha0 ha1 hε hb10 hb11 hb20 hb21 hH hb hHeq hbeq x y gx gy mx my ux uy
  have hsH : Real.sqrt (1 / H ^ 2) = 1 / H := by rw [← one_div_pow]; exact Real.sqrt_sq (by positivity)
  have hsb : Real.sqrt (1 / b ^ 2) = 1 / b := by rw [← one_div_pow]; exact Real.sqrt_sq (by positivity)
  have hβ : (1 + β₁) ≠ 0 := by linarith
  have hεH : (1 + ε * H) ≠ 0 := by positivity
  have hεb : (1 + ε * b) ≠ 0 := by positivity
  have hσ : ∀ t : ℕ, ((-1 : ℝ) ^ t) ^ 2 = 1 := fun t => by rw [← pow_mul, mul_comm, pow_mul]; norm_num
  have hσ0 : ∀ t : ℕ, (-1 : ℝ) ^ t ≠ 0 := fun t => pow_ne_zero _ (by norm_num)
  have hH0 : H ≠ 0 := hH.ne'
  have hb0 : b ≠ 0 := hb.ne'
  refine ⟨fun t => ?_, fun t => ⟨?_, ?_⟩, fun t => ⟨?_, ?_⟩, fun t => ⟨?_, ?_⟩, fun t => ⟨?_, ?_⟩⟩ <;>
    simp only [x, y, gx, gy, mx, my, ux, uy, hsH, hsb, pow_succ] <;>
    have h := hσ t <;> have h0 := hσ0 t <;> field_simp
  all_goals first
    | ring_nf
    | skip
  all_goals first
    | done
    | (nlinarith [h])
    | (linear_combination (exp := 1) h)

theorem radius_identity : decay_radius_branches_identity :=
  ⟨radius, branches⟩

end Decay

theorem decay_tangent_momentum_identity_holds : decay_tangent_momentum_identity := Decay.tangent_identity
theorem decay_coherence_certificate_identity_holds : decay_coherence_certificate_identity :=
  Decay.certificate_identity
theorem decay_radius_branches_identity_holds : decay_radius_branches_identity := Decay.radius_identity
theorem decay_adam_tangent_orbit_identity_holds : decay_adam_tangent_orbit_identity := Decay.adam_orbit

namespace Decay

/-- The rotating orbit W_t = ω^t, ω = (35 + 12 i) / 37, at a = 3/5, β = 4/5, η = c = 1. -/
noncomputable def ω : ℂ := ⟨35 / 37, 12 / 37⟩

lemma conj_mul_ω : (starRingEnd ℂ) ω * ω = 1 := by
  apply Complex.ext <;> simp [ω] <;> norm_num

lemma norm_ω : ‖ω‖ = 1 := by
  have h : ‖ω‖ ^ 2 = 1 := by rw [Complex.sq_norm, Complex.normSq_apply]; simp [ω]; norm_num
  have h0 : 0 ≤ ‖ω‖ := norm_nonneg _
  nlinarith

lemma conj_pow_mul (t : ℕ) : (starRingEnd ℂ) (ω ^ t) * ω ^ t = 1 := by
  rw [map_pow, ← mul_pow, conj_mul_ω, one_pow]

end Decay

open Decay in
/-- The hypotheses of `decay_tangent_momentum` (b) hold on a nondegenerate orbit: unit-norm tangent raw gradients
    driving momentum β = 4/5, with |m_t| = U > 0 constant and a nonzero radial share <W_t, m_t> at every step. -/
theorem decay_tangent_momentum_witness :
    ∃ (W m g : ℕ → ℂ) (U : ℝ), 0 < U ∧
      (∀ t, W (t + 1) = (3 / 5 : ℝ) • W t - (1 : ℝ) • m t) ∧
      (∀ t, m (t + 1) = (4 / 5 : ℝ) • m t + (1 : ℝ) • g (t + 1)) ∧
      (∀ t, inner ℝ (W t) (g t) = 0) ∧ (∀ t, ‖m t‖ = U) ∧ (∀ t, inner ℝ (W t) (m t) ≠ 0) := by
  set k : ℂ := (3 / 5 : ℂ) - ω with hk
  refine ⟨fun t => ω ^ t, fun t => k * ω ^ t, fun t => if t = 0 then 0 else k * (ω - 4 / 5) * ω ^ (t - 1),
    ‖k‖, ?_, fun t => ?_, fun t => ?_, fun t => ?_, fun t => ?_, fun t => ?_⟩
  · apply norm_pos_iff.mpr
    intro h
    have := congrArg Complex.re h
    simp [hk, ω] at this
    norm_num at this
  · simp only [Complex.real_smul, one_smul, hk, pow_succ]
    push_cast
    ring
  · simp only [Complex.real_smul, one_smul, Nat.add_sub_cancel, if_neg (Nat.succ_ne_zero t), pow_succ]
    push_cast
    ring
  · rcases t with _ | t
    · simp
    · simp only [if_neg (Nat.succ_ne_zero t), Nat.add_sub_cancel, Complex.inner]
      have : k * (ω - 4 / 5) * ω ^ t * (starRingEnd ℂ) (ω ^ (t + 1))
          = (starRingEnd ℂ) ω * (k * (ω - 4 / 5)) * ((starRingEnd ℂ) (ω ^ t) * ω ^ t) := by
        rw [pow_succ, map_mul]; ring
      rw [this, conj_pow_mul, mul_one, hk]
      simp [ω]
      norm_num
  · simp only [norm_mul, norm_pow, norm_ω, one_pow, mul_one]
  · simp only [Complex.inner]
    have : k * ω ^ t * (starRingEnd ℂ) (ω ^ t) = k * ((starRingEnd ℂ) (ω ^ t) * ω ^ t) := by ring
    rw [this, conj_pow_mul, mul_one, hk]
    simp [ω]
    norm_num

end TensorEngine
