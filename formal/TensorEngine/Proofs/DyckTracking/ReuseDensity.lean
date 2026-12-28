/- Density cost on a cube. The last set of Yang links costs just one factor of the refocusing
   mass in the mean, even when the earlier hats require high powers of the size. -/
import TensorEngine.Proofs.DyckTracking.ActLeb
import TensorEngine.Proofs.DyckTracking.Reuse
import TensorEngine.Proofs.DyckTracking.ReuseMean

open MeasureTheory ProbabilityTheory Finset Real
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0}

variable (U) in
/-- The size before charging the last return, but including its pivot. -/
def priorSize (k : ℕ) (n : PosProfile C) : ℝ := refocusMass U (k - 1) n / pivotFloor U k n

omit [Fintype C] [Nonempty C] in
lemma size_le_priorSize {j : ℕ} (hj : j < k) (n : PosProfile C) : size U j n ≤ priorSize U k n := by
  refine div_le_div₀ (zero_le_one.trans one_le_refocusMass) (refocusMass_mono (Nat.le_sub_one_of_lt hj))
    pivotFloor_pos ?_
  unfold pivotFloor
  refine le_min' _ _ _ fun x hx => ?_
  rcases mem_insert.mp hx with rfl | hx
  · exact pivotFloor_le_one
  · obtain ⟨i, hi, rfl⟩ := mem_image.mp hx
    obtain ⟨hi, hp⟩ := mem_filter.mp hi
    exact pivotFloor_le_pivot ((mem_range.mp hi).trans hj) hp

omit [Fintype C] [Nonempty C] in
lemma priorSize_ge_inv (n : PosProfile C) : (pivotFloor U k n)⁻¹ ≤ priorSize U k n := by
  rw [priorSize, inv_eq_one_div]
  exact div_le_div_of_nonneg_right one_le_refocusMass pivotFloor_pos.le

omit [Fintype C] [Nonempty C] in
lemma one_le_priorSize (n : PosProfile C) : 1 ≤ priorSize U k n :=
  (one_le_inv₀ pivotFloor_pos).mpr pivotFloor_le_one |>.trans (priorSize_ge_inv n)

variable (U) in
/-- Fixed data on the gate cube: a joint envelope for the standard deviations and the
means divided by the refocusing mass. -/
def CubeEnvelope (k : ℕ) (r S : ℝ) (c : ℕ) : Prop :=
  ∀ n : PosProfile C, ∀ j < k, √(pivot U n j) ≤ S * priorSize U k n ^ c ∧
    ∀ u, ‖u‖ ≤ r → |rowMean U n j u| ≤ S * priorSize U k n ^ c * refocusMass U k n

section Envelope

variable (h : FreeReusable U K) (hp : ∀ n : PosProfile C, ∀ j < K, 0 < pivot U n j) (hk : k ≤ K)
include h hp hk

local notation "ρ" => priorSize U k
local notation "L" => refocusMass U k

/-- A common envelope for the hat parameters, with the links divided by the refocusing mass. -/
private lemma hat_envelope :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ j < k, ∀ n, √(pivot U n j) ≤ B * ρ n ^ c ∧
      (∑ a, |hatCoef U n j a|) ≤ B * ρ n ^ c ∧
      (∑ t : Fin j, |yangLink U n j t|) ≤ B * ρ n ^ c * L n := by
  have h1 : ∀ n, 1 ≤ ρ n := one_le_priorSize
  apply exists_uniform h1 (P := fun j n X => √(pivot U n j) ≤ X ∧
    (∑ a, |hatCoef U n j a|) ≤ X ∧ (∑ t : Fin j, |yangLink U n j t|) ≤ X * L n)
  · exact fun _ _ _ _ hle hx => ⟨hx.1.trans hle, hx.2.1.trans hle,
      hx.2.2.trans (mul_le_mul_of_nonneg_right hle (zero_le_one.trans one_le_refocusMass))⟩
  intro j hj
  have hjK := hj.trans_le hk
  have hρ : ∀ n, size U j n ≤ ρ n := size_le_priorSize hj
  have hz : ∀ n, ∀ i < j, 0 < pivot U n i := fun n i hi => hp n i (hi.trans hjK)
  have H := reuse_population (N := id) h hjK.le hz hρ
  obtain ⟨A, d, -, hg⟩ := h.gate_osc_all
  have hm := H.hat.moment j le_rfl (2 * d)
  have hq := (ctl_pivot (N := id) h hjK hg h1 (fun n i hi => hp n i (hi.trans_lt hjK)) hm).sqrt
    h1 fun n => (hp n j hjK).le
  have hc := ctl_coef (N := id) h hjK hg h1 hz hρ hm
  obtain ⟨Y, e, hY, hy⟩ := (H.yang.succ h1 (yangBound_step h hjK H.hat H.yang hρ)).link h1
  have hctl : Ctl ρ (fun n => Y * ρ n ^ e) :=
    (Ctl.const ρ Y).mul h1 ((Ctl.size ρ fun n => zero_le_one.trans (h1 n)).pow h1 e)
  obtain ⟨B, c, hB, hb⟩ := (hq.add h1 hc).add h1 hctl
  refine ⟨B, c, hB, fun n => ?_⟩
  have ht := (le_abs_self _).trans (hb n)
  have hρ0 := zero_le_one.trans (h1 n)
  have hnn : 0 ≤ Y * ρ n ^ e := by positivity
  have hs : 0 ≤ ∑ a, |hatCoef U n j a| := sum_nonneg fun _ _ => abs_nonneg _
  have hs' := sqrt_nonneg (pivot U n j)
  simp only [id_eq] at ht
  refine ⟨by linarith, by linarith, (hy n).trans ?_⟩
  exact mul_le_mul (by linarith) (refocusMass_mono hj) (zero_le_one.trans one_le_refocusMass)
    (by positivity)

/-- The mean on the cube, divided by the full mass, and the standard deviation are controlled by
the size that omits the last links. -/
theorem kernel_envelope {r : ℝ} (hr : 1 ≤ r) :
    ∃ (S : ℝ) (c : ℕ), 0 ≤ S ∧ CubeEnvelope U k r S c := by
  obtain ⟨B, c, hB, hb⟩ := hat_envelope h hp hk
  obtain ⟨A, d, hd, hg⟩ := h.gate_osc_all
  let T (n) := B * ρ n ^ c
  have h1 : ∀ n, 1 ≤ ρ n := one_le_priorSize
  have ht : Ctl ρ T := (Ctl.const ρ B).mul h1 ((Ctl.size ρ fun n => zero_le_one.trans (h1 n)).pow h1 c)
  have ht' := (Ctl.const ρ |A|).mul h1 ((Ctl.const ρ 1).add h1 ht)
  obtain ⟨D, e, hD, he⟩ := ht.add h1 ((ht'.add h1
    (ht.mul h1 ((Ctl.const ρ k).mul h1 ((Ctl.const ρ 1).add h1 ht')))).mul h1 (Ctl.const ρ ((1+r)^d)))
  refine ⟨D, e, hD, fun n j hj => ?_⟩
  have hA := (hg j (hj.trans_le hk)).nonneg
  have hL : 1 ≤ L n := one_le_refocusMass
  have ht0 : 0 ≤ T n := mul_nonneg hB (pow_nonneg (zero_le_one.trans (h1 n)) _)
  have hr0 := zero_le_one.trans hr
  let V := A * (1 + T n)
  have hV : 0 ≤ V := by
    unfold V
    positivity
  have hsum : T n + (V + T n * (k * (1 + V))) * (1+r)^d ≤ D * ρ n ^ e := by
    simpa only [abs_of_nonneg hA, V] using (le_abs_self _).trans (he n)
  refine ⟨(hb j hj n).1.trans ((le_add_of_nonneg_right (by positivity)).trans hsum), fun u hu => ?_⟩
  have hv : A * (1 + T n * L n) ≤ V * L n := by
    unfold V
    rw [mul_assoc A (1 + T n), add_mul, one_mul]
    exact mul_le_mul_of_nonneg_left (by linarith) hA
  have hL0 := zero_le_one.trans hL
  refine (abs_rowMean_le hA hd hg hk (fun i hi => (hb i hi n).2.2) hj (hb j hj n).2.1 u).trans ?_
  calc _ ≤ (V * L n + T n * (k * (L n + V * L n))) * (1+r)^d := by gcongr
    _ = (V + T n * (k * (1 + V))) * (1+r)^d * L n := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right ((le_add_of_nonneg_left ht0).trans hsum) hL0

end Envelope

omit [Fintype C] [Nonempty C] in
/-- The log-density loss per coordinate is polynomial in the previous size and quadratic
in the last mass. -/
private lemma density_cost {r S : ℝ} {c : ℕ} (hr : 1 ≤ r) (hS : 0 ≤ S) (hs : CubeEnvelope U k r S c)
    {n : PosProfile C} (hp : ∀ j < k, 0 < pivot U n j) (j : ℕ) (hj : j < k)
    (u : Row j) (hu : ‖u‖ ≤ r) (y : ℝ) (hy : |y| ≤ r) :
    exp (-((√(2*π)*S + (r+S)^2) * priorSize U k n ^ (c*2+1) * refocusMass U k n ^ 2)) ≤
      gaussDens (rowMean U n j u) (√(pivot U n j)) y := by
  let ρ := priorSize U k
  let B := √(2*π)*S + (r+S)^2
  let a := c*2+1
  have h1 : 1 ≤ ρ n := one_le_priorSize n
  let q := pivot U n j
  let L := refocusMass U k n
  let T := S * ρ n ^ c
  have hq : 0 < q := hp j hj
  have hL : 1 ≤ L := one_le_refocusMass
  have hL0 := zero_le_one.trans hL
  have hr0 := zero_le_one.trans hr
  have hρ := zero_le_one.trans h1
  have ht0 : 0 ≤ T := mul_nonneg hS (pow_nonneg hρ _)
  have hb : √(2*π) * T + (r + T)^2 * ρ n ≤ B * ρ n ^ a := by
    unfold B
    rw [add_mul]
    refine add_le_add ?_ ?_
    · unfold T
      rw [← mul_assoc (√(2*π)) S]
      have hac : c ≤ a := by omega
      exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ h1 hac) (by positivity)
    · rw [show a = c*2+1 by rfl, pow_succ (ρ n) (c*2), ← mul_assoc, pow_mul, ← mul_pow]
      have hsum : r + T ≤ (r + S) * ρ n ^ c := by
        rw [add_mul]
        exact add_le_add (le_mul_of_one_le_right hr0 (one_le_pow₀ h1)) le_rfl
      gcongr
  have hden : 1 / (2 * q) ≤ ρ n := by
    refine (one_div_le_one_div_of_le hq (by linarith : q ≤ 2*q)).trans ?_
    rw [one_div]
    exact (inv_anti₀ pivotFloor_pos (pivotFloor_le_pivot hj hq)).trans (priorSize_ge_inv n)
  have hdiff : |y - rowMean U n j u| ≤ (r + T) * L := by
    rw [add_mul]
    exact (abs_sub _ _).trans (add_le_add (hy.trans (le_mul_of_one_le_right hr0 hL)) ((hs n j hj).2 u hu))
  have hcost : √(2 * π) * √q + (y - rowMean U n j u)^2 / (2*q) ≤ B * ρ n ^ a * L ^ 2 := by
    calc _ ≤ √(2 * π) * T * L ^ 2 + ((r + T) * L)^2 * ρ n := by
          refine add_le_add ((mul_le_mul_of_nonneg_left (hs n j hj).1 (sqrt_nonneg _)).trans
            (le_mul_of_one_le_right (by positivity) (one_le_pow₀ hL))) ?_
          rw [div_eq_mul_inv, ← sq_abs]
          exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) hdiff _) (by rwa [one_div] at hden)
            (by positivity) (sq_nonneg _)
      _ = (√(2 * π) * T + (r + T)^2 * ρ n) * L ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hb (sq_nonneg _)
  have hnorm : exp (-(√(2 * π) * √q)) ≤ (√(2 * π) * √q)⁻¹ := by
    rw [exp_neg]
    exact inv_anti₀ (by positivity) ((le_add_of_nonneg_right zero_le_one).trans (add_one_le_exp _))
  unfold gaussDens
  rw [sq_sqrt hq.le, neg_div]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right hnorm (exp_pos _).le)
  rw [← exp_add, ← neg_add, exp_le_exp, neg_le_neg_iff]
  exact hcost

/-- Multiply conditional density bounds along the actual triangular kernels. -/
private lemma cube_minor (h : FreeReusable U K) {n : PosProfile C} {r D : ℝ}
    (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j)
    (hd : ∀ j < k, ∀ u : Row j, ‖u‖ ≤ r → ∀ y : ℝ, |y| ≤ r →
      exp (-D) ≤ gaussDens (rowMean U n j u) (√(pivot U n j)) y) :
    ENNReal.ofReal (exp (-(k * D))) • volume.restrict (Metric.closedBall 0 r) ≤ lawAt U n k := by
  have step : ∀ i ≤ k, ∃ d : Row i → ℝ≥0∞, Measurable d ∧ lawAt U n i = (actLeb univ).withDensity d ∧
      ∀ u, ‖u‖ ≤ r → ENNReal.ofReal (exp (-(i * D))) ≤ d u := by
    intro i hi
    induction i with
    | zero =>
      refine ⟨1, measurable_const, ?_, fun _ _ => by simp⟩
      rw [actLeb_zero, withDensity_one]
      rfl
    | succ i ih =>
      have hi' : i < k := hi
      obtain ⟨d, hdm, he, hlow⟩ := ih hi'.le
      have hm := measurable_rowMean (n := n) h (hi'.le.trans hk)
      rw [lawAt_succ_eq h (hi'.trans_le hk) (fun j hj => hp j (hj.trans_le hi)), he,
        map_extend_live (A' := univ) hm (sqrt_pos.mpr (hp i hi')) hdm (by simp) (mem_univ _)]
      refine ⟨_, ?_, rfl, fun u hu => ?_⟩
      · have := measurable_init i
        unfold gaussDens
        fun_prop
      · rw [Nat.cast_succ, add_mul, one_mul, neg_add, exp_add, ENNReal.ofReal_mul (exp_pos _).le]
        exact mul_le_mul' (hlow _ ((Programs.norm_init_le u).trans hu))
          (ENNReal.ofReal_le_ofReal (hd i hi' _ ((Programs.norm_init_le u).trans hu) _
            ((norm_le_pi_norm u _).trans hu)))
  obtain ⟨d, -, hdens, hlo⟩ := step k le_rfl
  rw [hdens, actLeb_univ_eq, ← withDensity_const, ← withDensity_indicator measurableSet_closedBall]
  refine withDensity_mono (ae_of_all _ fun u => ?_)
  by_cases hu : u ∈ Metric.closedBall (0 : Row k) r
  · rw [Set.indicator_of_mem hu]
    exact hlo u (mem_closedBall_zero_iff.mp hu)
  · rw [Set.indicator_of_notMem hu]
    exact bot_le

/-- A fixed box of row space has this Lebesgue minorant at every profile. -/
theorem reuse_density (h : FreeReusable U K) {n : PosProfile C} (hk : k ≤ K) (hp : ∀ j < k, 0 < pivot U n j)
    {r S : ℝ} {c : ℕ} (hr : 1 ≤ r) (hS : 0 ≤ S) (hs : CubeEnvelope U k r S c) :
    ENNReal.ofReal (exp (-(k * ((√(2*π)*S + (r+S)^2) * priorSize U k n ^ (c*2+1) *
      refocusMass U k n ^ 2)))) • volume.restrict (Metric.closedBall 0 r) ≤ lawAt U n k :=
  cube_minor h hk hp (density_cost hr hS hs hp)

end TensorEngine.DyckTracking
