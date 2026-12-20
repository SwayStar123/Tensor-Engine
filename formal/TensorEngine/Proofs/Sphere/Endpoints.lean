import TensorEngine.Proofs.Sphere.Floor
import TensorEngine.Proofs.Sphere.Gains

/-! Ordered endpoints only: no guard on intermediate points of a segment. -/
noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {q : E → ℝ} {M G d ε : ℝ} {x y : E}

lemma floor_pair (hq : Gauge q) (d ε : ℝ) (x y : E) :
    let E' := floored q d ε y - floored q d ε x
    let H := damp d ε (q y) - damp d ε (q x)
    E' = damp d ε (q y) • (radial q y - radial q x) + H • radial q x ∧
    E' = rate d ε (q y) • (y - x) - (rate d ε (q y) * (q y - q x) - H) • radial q x := by
  constructor
  · rw [interpolate hq, interpolate hq]
    module
  · by_cases hx : x = 0
    · simp [hx, radial, floored]
    have eq : q x • radial q x = x := smul_inv_smul₀ (hq.pos x hx).ne' _
    simp only [floored, damp]
    nth_rw 2 3 [← eq]
    module

lemma damp_le (hd : 0 < d) (he : 0 < ε) {s : ℝ} (hs : 0 ≤ s) :
    0 ≤ damp d ε s ∧ damp d ε s ≤ 1 := by
  refine ⟨mul_nonneg hs (rate_pos he hs d).le, ?_⟩
  rcases hs.eq_or_lt with rfl | pos
  · simp [damp]
  rw [high hd he pos]
  exact (decay_error hd (by positivity)).2.1

lemma floor_cap (hq : Gauge q) (hd : 0 < d) (he : 0 < ε)
    (bound : ∀ z, ‖radial q z‖ ≤ M) (x : E) : ‖floored q d ε x‖ ≤ M := by
  obtain ⟨h₁, h₂⟩ := damp_le hd he (hq.nonneg x)
  rw [interpolate hq, norm_smul, Real.norm_of_nonneg h₁]
  exact (mul_le_of_le_one_left (norm_nonneg _) h₂).trans (bound x)

theorem endpoints (hq : Gauge q) (hd : 0 < d) (he : 0 < ε)
    (bound : ∀ z, ‖radial q z‖ ≤ M) (hg : 0 < G)
    (lip : ∀ u v, q v - q u ≤ G * ‖v - u‖) (order : q x ≤ q y) :
    let p := q y
    let l := ‖y - x‖
    let Z := floored q d ε y - floored q d ε x
    let R := rate d ε p
    let C := M * G
    let v := p ^ d / ε
    let t := weight d ε p
    let r := ε ^ (-d⁻¹)
    damp d ε p - damp d ε (q x) ≤ G * ‖Z‖ ∧
    R / (1 + C * v) * l ≤ ‖Z‖ ∧ ‖Z‖ ≤ min (2 * M) (R * (1 + C * t) * l) ∧
    ‖Z - r • (y - x)‖ ≤ r * (1 - decay d v + C * decay d v * t) * l ∧
    r * (1 - decay d v + C * decay d v * t) * l ≤ r * (d⁻¹ + C) * v * l ∧
    ∀ b, v ≤ b → r * decay d b / (1 + C * b) * l ≤ ‖Z‖ ∧
      ‖Z‖ ≤ r * (1 + C * (b / (1 + b))) * l := by
  let R := rate d ε (q y)
  let t := weight d ε (q y)
  let v := q y ^ d / ε
  let r := ε ^ (-d⁻¹)
  let H := damp d ε (q y) - damp d ε (q x)
  let B := R * (q y - q x) - H
  let Z := floored q d ε y - floored q d ε x
  let l := ‖y - x‖
  have hm := (norm_nonneg _).trans (bound x)
  have hy := hq.nonneg y
  have hR : 0 < R := rate_pos he hy _
  have hr : 0 < r := by
    unfold r
    positivity
  have hv : 0 ≤ v := by
    unfold v
    positivity
  have hl : 0 ≤ l := norm_nonneg _
  have ht : 0 ≤ t := (weights hd he hy).2.2.1
  have Hle : H ≤ G * ‖Z‖ := by
    have h (z) : q (floored q d ε z) = damp d ε (q z) := by
      rw [floored, hq.ray _ _ (rate_pos he (hq.nonneg z) _), mul_comm, damp]
    exact (by simpa only [h] using lip (floored q d ε x) (floored q d ε y))
  obtain ⟨lb, ub⟩ := damp_step hd he (hq.nonneg x) order
  have hb : 0 ≤ B := sub_nonneg.mpr ub
  have b₁ : B ≤ R * t * (G * l) := by
    have h : B ≤ R * t * (q y - q x) := by
      unfold B R H t
      linarith only [lb]
    exact h.trans (mul_le_mul_of_nonneg_left (lip x y) (by positivity))
  have b₂ : B ≤ v * (G * ‖Z‖) := by
    apply le_trans _ (mul_le_mul_of_nonneg_left Hle hv)
    have h : R * (1 - t) * (q y - q x) ≤ H := lb
    have eq : (1 + v) * (1 - t) = 1 := by
      unfold v t
      rw [beta_eq he hy]
      have hp : 0 < q y ^ d + ε := by positivity
      field_simp
      ring
    unfold B
    linarith only [mul_le_mul_of_nonneg_left h (show 0 ≤ 1 + v by positivity),
      congrArg (· * (R * (q y - q x))) eq]
  have ez : Z = R • (y - x) - B • radial q x := (floor_pair hq d ε x y).2
  have loss : ‖B • radial q x‖ ≤ B * M := by
    rw [norm_smul, Real.norm_of_nonneg hb]
    exact mul_le_mul_of_nonneg_left (bound x) hb
  have lower : R / (1 + M * G * v) * l ≤ ‖Z‖ := by
    have h := norm_sub_norm_le (R • (y - x)) (B • radial q x)
    rw [← ez, norm_smul, Real.norm_of_nonneg hR.le] at h
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    unfold l
    linarith only [h, loss, mul_le_mul_of_nonneg_right b₂ hm]
  have upper : ‖Z‖ ≤ R * (1 + M * G * t) * l := by
    rw [ez]
    apply (norm_sub_le _ _).trans
    rw [norm_smul, Real.norm_of_nonneg hR.le]
    change R * l + _ ≤ _
    linarith only [loss, mul_le_mul_of_nonneg_right b₁ hm]
  have eq : R = decay d v * r := low he hy _
  obtain ⟨hdp, hu, herr, _⟩ := decay_error hd hv
  have hle : R ≤ r := eq.le.trans (mul_le_of_le_one_left hr.le hu)
  refine ⟨Hle, lower, le_min ?_ upper, ?_, ?_, fun b h => ?_⟩
  · rw [two_mul]
    exact norm_sub_le_of_le (floor_cap hq hd he bound _) (floor_cap hq hd he bound _)
  · change ‖Z - r • (y - x)‖ ≤ r * (1 - decay d v + M * G * decay d v * t) * l
    rw [ez, sub_right_comm, ← sub_smul]
    apply (norm_sub_le _ _).trans
    rw [norm_smul, Real.norm_eq_abs, abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr hle)]
    change (r - R) * l + _ ≤ _
    rw [eq] at b₁ ⊢
    linarith only [loss, mul_le_mul_of_nonneg_right b₁ hm]
  · have tv : t ≤ v := div_le_div_of_nonneg_left (Real.rpow_nonneg hy _) he (by linarith [Real.rpow_nonneg hy d])
    have e := (mul_le_of_le_one_left ht hu).trans tv
    change r * (1 - decay d v + M * G * decay d v * t) * l ≤ r * (d⁻¹ + M * G) * v * l
    rw [mul_assoc r (d⁻¹ + M * G)]
    gcongr
    have h := herr.trans (min_le_right _ _)
    rw [div_eq_mul_inv] at h
    linarith only [h, mul_le_mul_of_nonneg_left e (show 0 ≤ M * G by positivity)]
  · change v ≤ b at h
    have hb' := hv.trans h
    have t' : t ≤ b / (1 + b) := weight_le he hy _ ((div_le_iff₀ he).mp h)
    have lo : r * decay d b ≤ R := by
      rw [eq, mul_comm r]
      exact mul_le_mul_of_nonneg_right (decay_mono hd hv h) hr.le
    constructor
    · apply le_trans _ lower
      gcongr
    · apply upper.trans
      gcongr

lemma angular (hq : Gauge q) (hd : 0 < d) (he : 0 < ε) (hx : x ≠ 0) (hy : y ≠ 0)
    (order : q x ≤ q y) {m L : ℝ} (hm : 0 ≤ m)
    (lx : m ≤ (q (dir x))⁻¹) (ly : m ≤ (q (dir y))⁻¹)
    (bound : ‖radial q x‖ ≤ M) (hg : 0 < G)
    (lip : ∀ u v, q v - q u ≤ G * ‖v - u‖)
    (cap : ‖radial q y - radial q x‖ ≤ L * ‖dir y - dir x‖) :
    let p := q y
    let s := q x
    let a := (q (dir x))⁻¹
    let b := (q (dir y))⁻¹
    let D := ‖dir y - dir x‖
    let Z := floored q d ε y - floored q d ε x
    let F := radial q y - radial q x
    let P := damp d ε p
    let S := damp d ε s
    let H := P - S
    let u := ε / s ^ d
    ‖Z‖ ^ 2 = (P * b - S * a) ^ 2 + P * S * a * b * D ^ 2 ∧
    max (m * Real.sqrt (P * S) * D) (H / G) ≤ ‖Z‖ ∧
    ‖Z‖ ≤ P * (L * D) + M * H ∧
    ‖Z - F‖ ≤ u / d * ‖F‖ + M * (u * max 1 d⁻¹ * ((p - s) / p)) ∧
    u / d * ‖F‖ + M * (u * max 1 d⁻¹ * ((p - s) / p)) ≤
      u / d * (L * D) + M * (u * max 1 d⁻¹ * (G * ‖y - x‖ / p)) := by
  let Z := floored q d ε y - floored q d ε x
  let F := radial q y - radial q x
  let P := damp d ε (q y)
  let S := damp d ε (q x)
  let H := P - S
  let D := ‖dir y - dir x‖
  let a := (q (dir x))⁻¹
  let b := (q (dir y))⁻¹
  have hs := hq.pos x hx
  have hp := hq.pos y hy
  have hP : 0 ≤ P := (damp_le hd he hp.le).1
  have hS : 0 ≤ S := (damp_le hd he hs.le).1
  have hM := (norm_nonneg _).trans bound
  have hH : 0 ≤ H := by
    have Hle := (damp_step hd he hs.le order).1
    exact (mul_nonneg (mul_nonneg (rate_pos he hp.le _).le
      (sub_nonneg.mpr (weights hd he hp.le).2.2.2.le)) (sub_nonneg.mpr order)).trans Hle
  have e : ‖Z‖ ^ 2 = (P * b - S * a) ^ 2 + P * S * a * b * D ^ 2 := by
    unfold Z
    rw [interpolate hq, interpolate hq, hq.unit hx, hq.unit hy, smul_smul, smul_smul,
      chord (dir_norm hx) (dir_norm hy)]
    unfold P S a b D
    ring
  have pair : Z = P • F + H • radial q x := (floor_pair hq d ε x y).1
  refine ⟨e, max_le ?_ ?_, ?_, ?_, ?_⟩
  · apply le_of_sq_le_sq _ (norm_nonneg _)
    change (m * Real.sqrt (P * S) * D) ^ 2 ≤ ‖Z‖ ^ 2
    rw [e, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
    apply le_add_of_nonneg_of_le (sq_nonneg _) _
    rw [mul_comm (m ^ 2), sq, ← mul_assoc]
    have ha : m ≤ a := lx
    have := hm.trans ha
    have hb : m ≤ b := ly
    gcongr
  · have h (z) : q (floored q d ε z) = damp d ε (q z) := by
      rw [floored, hq.ray _ _ (rate_pos he (hq.nonneg z) _), mul_comm, damp]
    rw [div_le_iff₀ hg, mul_comm]
    simpa only [h] using lip (floored q d ε x) (floored q d ε y)
  · change ‖Z‖ ≤ P * (L * D) + M * H
    rw [pair]
    apply (norm_add_le _ _).trans
    rw [norm_smul, norm_smul, Real.norm_of_nonneg hP, Real.norm_of_nonneg hH, mul_comm M]
    exact add_le_add (mul_le_mul_of_nonneg_left cap hP) (mul_le_mul_of_nonneg_left bound hH)
  · have h : |P - 1| ≤ ε / q x ^ d / d := by
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (damp_le hd he hp.le).2)]
      apply (sub_le_sub_left (sub_nonneg.mp hH) 1).trans
      unfold S
      rw [high hd he hs]
      exact (decay_error hd (by positivity)).2.2.1.trans (min_le_right _ _)
    change ‖Z - F‖ ≤ _
    rw [pair, add_sub_right_comm, show P • F - F = (P - 1) • F by module]
    apply (norm_add_le _ _).trans
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_of_nonneg hH, mul_comm H]
    exact add_le_add (mul_le_mul_of_nonneg_right h (norm_nonneg _))
      (mul_le_mul bound (high_step hd he hs order) hH hM)
  · gcongr
    exact lip _ _

end TensorEngine.Sphere
