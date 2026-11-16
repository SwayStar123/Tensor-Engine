/- The scalar innovation law at the L² level (P76 Lemma 2.1; gap G5a).

   No limit object for measurable programs exists in the repo (the `MDefs` limit defines the correction through
   derivatives), so the lemma is stated in a real inner product space H, read as L² of the scalar prefix law, with
   the Gaussian facts as hypotheses: the Gaussian parts have the input Gram as covariance, and the correction parts
   lie in the span of the opposite inputs U with the defining equations ⟨U_t, Ż⟩ = ⟨V̂_t, x⟩. Then the correction
   system is consistent (`correction_consistent`), extends to later opposite inputs ((2.6), `stein_extended`), and
   Z = c_*ᵀY + d_*ᵀU + R̂ with R̂ = Ẑ − c_*ᵀŶ orthogonal to Ŷ, ‖R̂‖² = q_*, and q_* = 0 ⇒ d_* = 0, Ẑ = c_*ᵀŶ
   (`stein_innovation_law`). Independence of R̂/√q_* from the prefix is the Gaussian step left to the measure-level
   statement. -/
import Mathlib.Analysis.InnerProductSpace.Basic

open Finset

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

local notation "⟪" a ", " b "⟫" => @inner ℝ H _ a b

/-- ⟪Σ a_i v_i, y⟫ = Σ a_i ⟪v_i, y⟫. -/
lemma inner_sum_smul_left {ι : Type*} (S : Finset ι) (a : ι → ℝ) (v : ι → H) (y : H) :
    ⟪∑ i ∈ S, a i • v i, y⟫ = ∑ i ∈ S, a i * ⟪v i, y⟫ := by
  rw [sum_inner]
  exact sum_congr rfl fun i _ => real_inner_smul_left _ _ _

/-- A vector orthogonal to each v_i is orthogonal to their combinations. -/
lemma inner_comb_eq_zero {ι : Type*} (S : Finset ι) (a : ι → ℝ) (v : ι → H) {y : H}
    (h : ∀ i ∈ S, ⟪v i, y⟫ = 0) : ⟪∑ i ∈ S, a i • v i, y⟫ = 0 := by
  rw [inner_sum_smul_left]
  exact sum_eq_zero fun i hi => by rw [h i hi, mul_zero]

/-- A combination of the v_i orthogonal to each v_i vanishes. -/
lemma comb_eq_zero {ι : Type*} (S : Finset ι) (a : ι → ℝ) (v : ι → H)
    (h : ∀ i ∈ S, ⟪v i, ∑ j ∈ S, a j • v j⟫ = 0) : ∑ j ∈ S, a j • v j = 0 :=
  inner_self_eq_zero.1 (inner_comb_eq_zero S a v h)

/-- **Consistency of the correction system**: if the Gaussian parts V̂ have the input Gram of U as covariance,
    then Σ a_t U_t = 0 forces Σ a_t ⟪V̂_t, y⟫ = 0 for every y. -/
theorem correction_consistent {ι : Type*} (S : Finset ι) (U V : ι → H)
    (hcov : ∀ s ∈ S, ∀ t ∈ S, ⟪V s, V t⟫ = ⟪U s, U t⟫) (a : ι → ℝ) (ha : ∑ t ∈ S, a t • U t = 0) (y : H) :
    ∑ t ∈ S, a t * ⟪V t, y⟫ = 0 := by
  have hn : ⟪∑ t ∈ S, a t • V t, ∑ t ∈ S, a t • V t⟫ = ⟪∑ t ∈ S, a t • U t, ∑ t ∈ S, a t • U t⟫ := by
    simp_rw [inner_sum_smul_left, inner_sum, real_inner_smul_right]
    exact sum_congr rfl fun s hs => congrArg _ (sum_congr rfl fun t ht => by rw [hcov s hs t ht])
  rw [ha, inner_zero_left, inner_self_eq_zero] at hn
  rw [← inner_sum_smul_left, hn, inner_zero_left]

/-- **(2.6) for a later opposite input**: if Ẏ lies in the span of the earlier opposite inputs U' and satisfies their
    defining equations ⟪U'_s, Ẏ⟫ = ⟪V̂'_s, X⟫, U_t − Σ β_s U'_s is orthogonal to U', and the Gaussian residual
    V̂_t − Σ β_s V̂'_s is orthogonal to X (independence from the earlier prefix), then ⟪U_t, Ẏ⟫ = ⟪V̂_t, X⟫. -/
theorem stein_extended {ι : Type*} (S : Finset ι) (U' V' : ι → H) {Ut Vt Xj Ydot : H} (β e : ι → ℝ)
    (hY : Ydot = ∑ s ∈ S, e s • U' s) (hdef : ∀ s ∈ S, ⟪U' s, Ydot⟫ = ⟪V' s, Xj⟫)
    (hproj : ∀ s ∈ S, ⟪Ut - ∑ r ∈ S, β r • U' r, U' s⟫ = 0)
    (hind : ⟪Vt - ∑ r ∈ S, β r • V' r, Xj⟫ = 0) : ⟪Ut, Ydot⟫ = ⟪Vt, Xj⟫ := by
  have h1 : ⟪Ut - ∑ r ∈ S, β r • U' r, Ydot⟫ = 0 := by
    rw [hY, real_inner_comm]
    exact inner_comb_eq_zero S e U' fun s hs => by rw [real_inner_comm, hproj s hs]
  rw [inner_sub_left, sub_eq_zero, inner_sum_smul_left] at h1
  rw [inner_sub_left, sub_eq_zero, inner_sum_smul_left] at hind
  rw [h1, hind]
  exact sum_congr rfl fun s hs => by rw [hdef s hs]

variable {ιX ιU : Type*} (SX : Finset ιX) (SU : Finset ιU) {X Yh Yd : ιX → H} {U Vh Vd : ιU → H}
  {x Zh Zd : H} {c : ιX → ℝ} {d : ιU → ℝ}

/-- **Scalar innovation law** (P76 Lemma 2.1, L² form): with c_* the projection coefficients of x on X, R = x − c_*ᵀX,
    d_* solving D_* d_* = E[V R], V = V̂ + V̇ with V̇ in the span of X, the corrections Ẏ_j and Ż in the span of U
    with ⟪U_t, Ẏ_j⟫ = ⟪V̂_t, X_j⟫ ((2.6)) and ⟪U_t, Ż⟫ = ⟪V̂_t, x⟫, and Gaussian parts with the input Gram as
    covariance: Z = c_*ᵀY + d_*ᵀU + R̂ with R̂ = Ẑ − c_*ᵀŶ ⟂ Ŷ and ‖R̂‖² = ‖R‖² = q_*; if q_* = 0 then
    d_*ᵀU = 0 and Ẑ = c_*ᵀŶ. -/
theorem stein_innovation_law
    (hc : ∀ i ∈ SX, ⟪x - ∑ j ∈ SX, c j • X j, X i⟫ = 0)
    (hd : ∀ s ∈ SU, ⟪U s, ∑ t ∈ SU, d t • U t⟫ = ⟪Vh s + Vd s, x - ∑ j ∈ SX, c j • X j⟫)
    (hVd : ∀ s ∈ SU, ∃ a : ιX → ℝ, Vd s = ∑ j ∈ SX, a j • X j)
    (hYd : ∀ j ∈ SX, ∃ e : ιU → ℝ, Yd j = ∑ t ∈ SU, e t • U t)
    (hY26 : ∀ t ∈ SU, ∀ j ∈ SX, ⟪U t, Yd j⟫ = ⟪Vh t, X j⟫)
    (hZd : ∃ e : ιU → ℝ, Zd = ∑ t ∈ SU, e t • U t) (hZdef : ∀ t ∈ SU, ⟪U t, Zd⟫ = ⟪Vh t, x⟫)
    (hYY : ∀ i ∈ SX, ∀ j ∈ SX, ⟪Yh i, Yh j⟫ = ⟪X i, X j⟫) (hZY : ∀ j ∈ SX, ⟪Zh, Yh j⟫ = ⟪x, X j⟫)
    (hZZ : ⟪Zh, Zh⟫ = ⟪x, x⟫) :
    Zh + Zd = ∑ j ∈ SX, c j • (Yh j + Yd j) + ∑ t ∈ SU, d t • U t + (Zh - ∑ j ∈ SX, c j • Yh j) ∧
    (∀ j ∈ SX, ⟪Zh - ∑ i ∈ SX, c i • Yh i, Yh j⟫ = 0) ∧
    ⟪Zh - ∑ j ∈ SX, c j • Yh j, Zh - ∑ j ∈ SX, c j • Yh j⟫
      = ⟪x - ∑ j ∈ SX, c j • X j, x - ∑ j ∈ SX, c j • X j⟫ ∧
    (x - ∑ j ∈ SX, c j • X j = 0 → ∑ t ∈ SU, d t • U t = 0 ∧ Zh = ∑ j ∈ SX, c j • Yh j) := by
  set R := x - ∑ j ∈ SX, c j • X j
  set Rh := Zh - ∑ j ∈ SX, c j • Yh j
  have hRX : ∀ a : ιX → ℝ, ⟪∑ j ∈ SX, a j • X j, R⟫ = 0 := fun a =>
    inner_comb_eq_zero SX a X fun i hi => by rw [real_inner_comm, hc i hi]
  -- the correction: Ż = c_*ᵀẎ + d_*ᵀU
  have hcorr : Zd = ∑ j ∈ SX, c j • Yd j + ∑ t ∈ SU, d t • U t := by
    obtain ⟨e, he⟩ := hZd
    have hYe : ∀ j ∈ SX, ∃ e' : ιU → ℝ, Yd j = ∑ t ∈ SU, e' t • U t := hYd
    choose! eY heY using hYe
    have hYsum : ∑ j ∈ SX, c j • Yd j = ∑ t ∈ SU, (∑ j ∈ SX, c j * eY j t) • U t := by
      rw [sum_congr rfl fun j hj => by rw [heY j hj]]
      simp_rw [smul_sum, smul_smul, sum_smul]
      exact sum_comm
    have hspan : Zd - (∑ j ∈ SX, c j • Yd j + ∑ t ∈ SU, d t • U t)
        = ∑ t ∈ SU, (e t - (∑ j ∈ SX, c j * eY j t) - d t) • U t := by
      rw [he, hYsum]
      simp_rw [sub_smul, sum_sub_distrib]
      abel
    refine (sub_eq_zero.1 ?_)
    rw [hspan]
    refine comb_eq_zero SU _ U fun s hs => ?_
    rw [← hspan, inner_sub_right, inner_add_right, inner_sum, hd s hs, hZdef s hs]
    simp_rw [real_inner_smul_right]
    rw [sum_congr rfl fun j hj => by rw [hY26 s hs j hj]]
    obtain ⟨a, ha⟩ := hVd s hs
    rw [inner_add_left, ha, hRX, add_zero, ← sum_congr rfl fun j _ => real_inner_smul_right (Vh s) (X j) (c j),
      ← inner_sum, ← inner_add_right, show ∑ j ∈ SX, c j • X j + R = x from add_sub_cancel _ _, sub_self]
  -- the Gaussian part: R̂ ⟂ Ŷ and ‖R̂‖² = ‖R‖²
  have hRhY : ∀ j ∈ SX, ⟪Rh, Yh j⟫ = 0 := fun j hj => by
    rw [inner_sub_left, inner_sum_smul_left, hZY j hj, sum_congr rfl fun i hi => by rw [hYY i hi j hj],
      ← inner_sum_smul_left, ← inner_sub_left, hc j hj]
  have hnorm : ⟪Rh, Rh⟫ = ⟪R, R⟫ := by
    have h1 : ⟪Rh, Rh⟫ = ⟪Rh, Zh⟫ := by
      rw [show Rh = Zh - ∑ j ∈ SX, c j • Yh j from rfl, inner_sub_right (Zh - _), real_inner_comm
        (∑ j ∈ SX, c j • Yh j), inner_comb_eq_zero SX c Yh fun i hi => (real_inner_comm _ _).trans (hRhY i hi),
        sub_zero]
    have h2 : ⟪R, R⟫ = ⟪R, x⟫ := by
      rw [show R = x - ∑ j ∈ SX, c j • X j from rfl, inner_sub_right (x - _), real_inner_comm
        (∑ j ∈ SX, c j • X j), hRX, sub_zero]
    rw [h1, h2]
    show ⟪Zh - ∑ j ∈ SX, c j • Yh j, Zh⟫ = ⟪x - ∑ j ∈ SX, c j • X j, x⟫
    rw [inner_sub_left, inner_sum_smul_left, hZZ, sum_congr rfl fun j hj => by
      rw [real_inner_comm, hZY j hj, real_inner_comm], inner_sub_left, inner_sum_smul_left]
  refine ⟨?_, hRhY, hnorm, fun hR0 => ⟨?_, ?_⟩⟩
  · rw [hcorr, show Rh = Zh - ∑ j ∈ SX, c j • Yh j from rfl]
    simp_rw [smul_add, sum_add_distrib]
    abel
  · refine comb_eq_zero SU d U fun s hs => ?_
    rw [hd s hs, show R = 0 from hR0, inner_zero_right]
  · rw [show R = 0 from hR0, inner_zero_left, inner_self_eq_zero] at hnorm
    exact sub_eq_zero.1 hnorm

end TensorEngine.Programs.Measurable
