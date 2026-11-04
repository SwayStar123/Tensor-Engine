/- Proofs of the generated claim statements of area Routing (`TensorEngine/Generated/Routing.lean`, generated
   from `tensor_engine/claims/routing.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds` when the
   claim has an exponent reading) per claim. Everything is elementary: finite sums (Cauchy-Schwarz over a support,
   the expansion of a square), one second moment of uncorrelated terms, and the calculus of softplus. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import TensorEngine.Generated.Routing
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace RoutingProofs

/-- Entrywise bounds give bounds on the average. -/
lemma avg_bounds {n : ℕ} (hn : 0 < n) (f : Fin n → ℝ) {L U : ℝ} (h : ∀ i, L ≤ f i ∧ f i ≤ U) :
    L ≤ (∑ i, f i) / n ∧ (∑ i, f i) / n ≤ U := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  constructor
  · rw [le_div_iff₀ hn']
    have := Finset.card_nsmul_le_sum Finset.univ f L (fun i _ => (h i).1)
    simpa [nsmul_eq_mul, mul_comm] using this
  · rw [div_le_iff₀ hn']
    have := Finset.sum_le_card_nsmul Finset.univ f U (fun i _ => (h i).2)
    simpa [nsmul_eq_mul, mul_comm] using this

lemma softplus_pos (z : ℝ) : 0 < Real.log (1 + Real.exp z) :=
  Real.log_pos (by linarith [Real.exp_pos z])

lemma softplus_mono {a b : ℝ} (h : a ≤ b) : Real.log (1 + Real.exp a) ≤ Real.log (1 + Real.exp b) :=
  Real.log_le_log (by positivity) (by linarith [Real.exp_le_exp.mpr h])

/-- The sigmoid written as softplus' derivative. -/
lemma sigma_eq (z : ℝ) : 1 / (1 + Real.exp (-z)) = Real.exp z / (1 + Real.exp z) := by
  rw [Real.exp_neg]
  have := Real.exp_pos z
  field_simp
  ring

lemma sigma_pos (z : ℝ) : 0 < 1 / (1 + Real.exp (-z)) := by positivity

lemma sigma_le_one (z : ℝ) : 1 / (1 + Real.exp (-z)) ≤ 1 := by
  rw [div_le_one (by positivity)]
  linarith [Real.exp_pos (-z)]

lemma hasDerivAt_softplus (z : ℝ) :
    HasDerivAt (fun t => Real.log (1 + Real.exp t)) (1 / (1 + Real.exp (-z))) z := by
  have h := ((Real.hasDerivAt_exp z).const_add 1).log (by positivity : (1 + Real.exp z) ≠ 0)
  rw [sigma_eq]
  exact h

/-- softplus z ≥ sigmoid z: log (1 + u) ≥ 1 - 1 / (1 + u). -/
lemma sigma_le_softplus (z : ℝ) : 1 / (1 + Real.exp (-z)) ≤ Real.log (1 + Real.exp z) := by
  have h := Real.one_sub_inv_le_log_of_pos (by positivity : (0 : ℝ) < 1 + Real.exp z)
  have e : 1 / (1 + Real.exp (-z)) = 1 - (1 + Real.exp z)⁻¹ := by
    rw [sigma_eq]
    have := Real.exp_pos z
    field_simp
    ring
  rw [e]
  exact h

lemma sqrt_deriv_pos (z : ℝ) :
    0 < 1 / (1 + Real.exp (-z)) / (2 * Real.sqrt (Real.log (1 + Real.exp z))) := by
  have := Real.sqrt_pos.mpr (softplus_pos z)
  have := sigma_pos z
  positivity

lemma sqrt_deriv_le (z : ℝ) :
    1 / (1 + Real.exp (-z)) / (2 * Real.sqrt (Real.log (1 + Real.exp z))) ≤ 1 / 2 := by
  have hs := Real.sqrt_pos.mpr (softplus_pos z)
  have h0 := sigma_pos z
  have h1 := sigma_le_one z
  have hle : 1 / (1 + Real.exp (-z)) ≤ Real.sqrt (Real.log (1 + Real.exp z)) := by
    have hsq : (1 / (1 + Real.exp (-z))) ^ 2 ≤ Real.log (1 + Real.exp z) := by
      have := sigma_le_softplus z
      nlinarith
    calc 1 / (1 + Real.exp (-z)) = Real.sqrt ((1 / (1 + Real.exp (-z))) ^ 2) := (Real.sqrt_sq h0.le).symm
      _ ≤ Real.sqrt (Real.log (1 + Real.exp z)) := Real.sqrt_le_sqrt hsq
  rw [div_le_iff₀ (by positivity)]
  linarith

lemma hasDerivAt_sqrt_softplus (z : ℝ) :
    HasDerivAt (fun t => Real.sqrt (Real.log (1 + Real.exp t)))
      (1 / (1 + Real.exp (-z)) / (2 * Real.sqrt (Real.log (1 + Real.exp z)))) z :=
  (hasDerivAt_softplus z).sqrt (softplus_pos z).ne'

end RoutingProofs

open RoutingProofs

/-! ### route_normalizer -/

theorem route_normalizer_identity_holds : route_normalizer_identity := by
  intro k a b c s hk ha hs
  have hlo : (k : ℝ) * a ≤ ∑ j, s j := by
    have := Finset.card_nsmul_le_sum Finset.univ s a (fun j _ => (hs j).1)
    simpa [nsmul_eq_mul] using this
  have hhi : ∑ j, s j ≤ (k : ℝ) * b := by
    have := Finset.sum_le_card_nsmul Finset.univ s b (fun j _ => (hs j).2)
    simpa [nsmul_eq_mul] using this
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have hS : 0 < ∑ j, s j := lt_of_lt_of_le (mul_pos hk' ha) hlo
  have hb : 0 < b := lt_of_lt_of_le ha (le_trans (hs ⟨0, hk⟩).1 (hs ⟨0, hk⟩).2)
  refine ⟨hlo, hhi, ?_, fun j => ⟨?_, ?_⟩⟩
  · rw [← Finset.mul_sum, ← Finset.sum_div, div_self hS.ne', mul_one]
  · have hsj := (hs j).1
    have : 0 < s j := lt_of_lt_of_le ha hsj
    gcongr
  · have hsj := (hs j).2
    have : 0 < s j := lt_of_lt_of_le ha (hs j).1
    gcongr

theorem route_normalizer_scaling_holds : route_normalizer_scaling := by
  intro N τ σ hN
  rw [← Real.rpow_add hN]
  congr 1; ring

/-! ### route_forward -/

theorem route_forward_identity_holds : route_forward_identity := by
  intro Ω _ _ k c w y hL2 hunc
  have hint : ∀ i j, Integrable (fun ω => y i ω * y j ω) := fun i j => (hL2 i).integrable_mul (hL2 j)
  have hcross : ∀ i j, ∫ ω, y i ω * y j ω = if i = j then ∫ ω, (y j ω) ^ 2 else 0 := by
    intro i j
    split_ifs with h
    · subst h; simp [sq]
    · exact hunc i j h
  calc ∫ ω, (c * ∑ j, w j * y j ω) ^ 2
      = ∫ ω, ∑ i, ∑ j, (y i ω * y j ω) * (c ^ 2 * (w i * w j)) := by
        congr 1
        ext ω
        rw [mul_pow, sq (∑ j, w j * y j ω), Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ i, ∑ j, (∫ ω, y i ω * y j ω) * (c ^ 2 * (w i * w j)) := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun j _ => ?_
        exact integral_mul_const _ _
    _ = c ^ 2 * ∑ j, w j ^ 2 * ∫ ω, (y j ω) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
        ring

theorem route_forward_scaling_holds : route_forward_scaling := by
  intro N s w t v hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### route_backward_values -/

theorem route_backward_values_identity_holds : route_backward_values_identity := by
  intro n D T c w g
  have row : ∀ (F : Fin n → Fin D → ℝ),
      ∑ e, ∑ d, (if e ∈ T then F e d else 0) = ∑ e ∈ T, ∑ d, F e d := by
    intro F
    have : ∀ e, ∑ d, (if e ∈ T then F e d else 0) = if e ∈ T then ∑ d, F e d else 0 := by
      intro e
      by_cases h : e ∈ T <;> simp [h]
    simp only [this]
    rw [Finset.sum_ite_mem, Finset.univ_inter]
  refine ⟨fun v => ?_, ?_⟩
  · have e1 : ∑ e, ∑ d, (if e ∈ T then c * w e * g d else 0) * v e d
        = ∑ e, ∑ d, (if e ∈ T then c * w e * g d * v e d else 0) := by
      refine Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun d _ => ?_
      split_ifs <;> simp
    rw [e1, row]
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun d _ => ?_
    ring
  · have e1 : ∑ e, ∑ d, (if e ∈ T then c * w e * g d else 0) ^ 2
        = ∑ e, ∑ d, (if e ∈ T then c ^ 2 * w e ^ 2 * g d ^ 2 else 0) := by
      refine Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun d _ => ?_
      split_ifs <;> ring
    rw [e1, row]
    have e2 : ∑ e ∈ T, ∑ d, c ^ 2 * w e ^ 2 * g d ^ 2 = c ^ 2 * (∑ e ∈ T, w e ^ 2) * ∑ d, g d ^ 2 := by
      have e3 : ∑ e ∈ T, ∑ d, c ^ 2 * w e ^ 2 * g d ^ 2 = ∑ e ∈ T, (c ^ 2 * w e ^ 2) * ∑ d, g d ^ 2 :=
        Finset.sum_congr rfl fun e _ => by rw [Finset.mul_sum]
      rw [e3, ← Finset.sum_mul, ← Finset.mul_sum]
    rw [e2]
    ring

theorem route_backward_values_scaling_holds : route_backward_values_scaling := by
  intro N s w γ t ν hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

/-! ### route_weight_change -/

theorem route_weight_change_identity_holds : route_weight_change_identity := by
  intro k s s' v hS hS'
  set S := ∑ j, s j with hSdef
  set S' := ∑ j, s' j with hS'def
  set A := ∑ j, s j * v j with hA
  set A' := ∑ j, s' j * v j with hA'
  have l1 : ∑ j, s' j / S' * v j = A' / S' := by
    rw [hA', Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have l2 : ∑ j, s j / S * v j = A / S := by
    rw [hA, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have l3 : ∑ i, s i / (∑ l, s l) * v i = A / S := l2
  rw [l3, l1]
  have key : ∑ j, (s' j - s j) * (v j - A / S) = A' - S' * (A / S) - A + S * (A / S) := by
    simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hA, hA', hSdef, hS'def]
    ring
  rw [key]
  field_simp
  ring

theorem route_weight_change_scaling_holds : route_weight_change_scaling := by
  intro N δ σ hN
  rw [← Real.rpow_sub hN]
  congr 1; ring

/-! ### route_weights_split -/

theorem route_weights_split_identity_holds : route_weights_split_identity := by
  intro k D x u hu
  have hrow : ∀ d, ∑ e, (x e d - (∑ c, x e c * u c) * u d)
      = ∑ e, x e d - (∑ e, ∑ c, x e c * u c) * u d := fun d => by
    rw [Finset.sum_sub_distrib, Finset.sum_mul]
  simp_rw [hrow]
  set A := ∑ e, ∑ c, x e c * u c with hA
  have hS : ∑ d, (∑ e, x e d) * u d = A := by
    simp_rw [Finset.sum_mul]
    exact Finset.sum_comm
  clear_value A
  have expand : ∑ d, (∑ e, x e d - A * u d) ^ 2
      = ∑ d, ((∑ e, x e d) ^ 2 - 2 * A * ((∑ e, x e d) * u d) + A ^ 2 * u d ^ 2) :=
    Finset.sum_congr rfl fun d _ => by ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hS, hu]
  ring

theorem route_weights_split_scaling_holds : route_weights_split_scaling := by
  intro N τ t σ hN
  simp only [rpow_sq_eq hN]
  rw [mul_add, ← Real.rpow_sub hN, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1 <;> congr 1 <;> ring

/-! ### sparse_rms -/

theorem sparse_rms_identity_holds : sparse_rms_identity := by
  intro n T a ha
  have hsum : ∑ i, a i ^ 2 = ∑ i ∈ T, a i ^ 2 := by
    refine (Finset.sum_subset (Finset.subset_univ T) fun i _ hi => ?_).symm
    simp [ha i hi]
  rw [hsum]
  by_cases hk : T.card = 0
  · rw [Finset.card_eq_zero.mp hk]
    simp
  · have : (T.card : ℝ) ≠ 0 := by exact_mod_cast hk
    field_simp

theorem sparse_rms_scaling_holds : sparse_rms_scaling := by
  intro N ξ κ ν hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1; ring

/-! ### sparse_aligned_sum -/

theorem sparse_aligned_sum_identity_holds : sparse_aligned_sum_identity := by
  intro n T u hu
  have hsum : ∑ i, u i = ∑ i ∈ T, u i := by
    refine (Finset.sum_subset (Finset.subset_univ T) fun i _ hi => ?_).symm
    simp [hu i hi]
  have hsq : ∑ i, u i ^ 2 = ∑ i ∈ T, u i ^ 2 := by
    refine (Finset.sum_subset (Finset.subset_univ T) fun i _ hi => ?_).symm
    simp [hu i hi]
  refine ⟨?_, fun r hr => ?_⟩
  · rw [hsum, hsq]
    exact sq_sum_le_card_mul_sum_sq
  · have e1 : ∑ i ∈ T, u i = ∑ i ∈ T, r := Finset.sum_congr rfl hr
    have e2 : ∑ i ∈ T, u i ^ 2 = ∑ i ∈ T, r ^ 2 := Finset.sum_congr rfl fun i hi => by rw [hr i hi]
    rw [hsum, hsq, e1, e2]
    simp only [Finset.sum_const, nsmul_eq_mul]
    ring

theorem sparse_aligned_sum_scaling_holds : sparse_aligned_sum_scaling := by
  intro N κ ν ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### routed_effective_positions -/

theorem routed_effective_positions_identity_holds : routed_effective_positions_identity := by
  refine ⟨?_, ?_⟩
  · intro Ω _ _ n q B hm h01 hq hind
    have hbd : ∀ i ω, ‖B i ω‖ ≤ 1 := fun i ω => by
      rcases h01 i ω with h | h <;> simp [h]
    have hL2 : ∀ i, MemLp (B i) 2 volume := fun i =>
      MemLp.of_bound (hm i).aestronglyMeasurable 1 (Filter.Eventually.of_forall (hbd i))
    have hint : ∀ i, Integrable (B i) volume := fun i => (hL2 i).integrable one_le_two
    have hsum : (fun ω => 1 + ∑ i, B i ω) = fun ω => (∑ i, B i) ω + 1 := by
      ext ω
      simp [Finset.sum_apply, add_comm]
    refine ⟨?_, ?_⟩
    · rw [integral_add (integrable_const _) (integrable_finsetSum _ fun i _ => hint i),
        integral_finsetSum _ fun i _ => hint i]
      simp [hq]
    · rw [hsum, variance_add_const (Finset.aestronglyMeasurable_sum _ fun i _ => (hm i).aestronglyMeasurable),
        IndepFun.variance_sum (fun i _ => hL2 i) (fun i _ j _ hij => hind hij)]
      have hv : ∀ i, variance (B i) volume = q - q ^ 2 := fun i => by
        have hsq : (B i) ^ 2 = B i := by
          ext ω
          rcases h01 i ω with h | h <;> simp [h]
        rw [variance_eq_sub (hL2 i), hsq]
        simp only [hq]
      simp [hv]
      ring
  · intro n q hq0 hq1
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hnq : 0 ≤ (n : ℝ) * q := mul_nonneg hn hq0
    have hle : ((n : ℝ) + 1) * q ≤ 1 + n * q := by nlinarith
    refine ⟨max_le (by linarith) hle, ?_⟩
    rcases le_total 1 (((n : ℝ) + 1) * q) with h | h
    · rw [max_eq_right h]
      nlinarith
    · rw [max_eq_left h]
      nlinarith

theorem routed_effective_positions_scaling_holds : routed_effective_positions_scaling := by
  intro N π κ ν hN
  rw [Real.rpow_zero, ← Real.rpow_sub hN, ← Real.rpow_add hN]
  congr 2
  ring

/-! ### act_softplus_forward -/

theorem act_softplus_forward_identity_holds : act_softplus_forward_identity := by
  refine ⟨fun z => ⟨softplus_pos z, softplus_mono (neg_abs_le z), softplus_mono (le_abs_self z)⟩, ?_⟩
  intro n R x hn hx
  have hb : ∀ i, Real.log (1 + Real.exp (-R)) ≤ Real.log (1 + Real.exp (x i)) ∧
      Real.log (1 + Real.exp (x i)) ≤ Real.log (1 + Real.exp R) := fun i =>
    ⟨softplus_mono (abs_le.mp (hx i)).1, softplus_mono (abs_le.mp (hx i)).2⟩
  have hlo := fun i => (softplus_pos (-R)).le.trans (hb i).1
  obtain ⟨h1, h2⟩ := avg_bounds hn (fun i => Real.log (1 + Real.exp (x i)) ^ 2)
    (L := Real.log (1 + Real.exp (-R)) ^ 2) (U := Real.log (1 + Real.exp R) ^ 2)
    (fun i => ⟨pow_le_pow_left₀ (softplus_pos (-R)).le (hb i).1 2, pow_le_pow_left₀ (hlo i) (hb i).2 2⟩)
  obtain ⟨h3, h4⟩ := avg_bounds hn (fun i => Real.sqrt (Real.log (1 + Real.exp (x i))) ^ 2)
    (L := Real.log (1 + Real.exp (-R))) (U := Real.log (1 + Real.exp R))
    (fun i => by rw [Real.sq_sqrt (softplus_pos (x i)).le]; exact hb i)
  exact ⟨h1, h2, h3, h4⟩

theorem act_softplus_forward_scaling_holds : act_softplus_forward_scaling := by
  intro N hN
  simp

/-! ### act_softplus_lipschitz -/

theorem act_softplus_lipschitz_identity_holds : act_softplus_lipschitz_identity := by
  intro n x d
  have h1 : ∀ a b : ℝ, |Real.log (1 + Real.exp a) - Real.log (1 + Real.exp b)| ≤ 1 * |a - b| :=
    abs_sub_le_of_deriv hasDerivAt_softplus (fun y => by
      rw [abs_of_pos (sigma_pos y)]; exact sigma_le_one y)
  have h2 : ∀ a b : ℝ, |Real.sqrt (Real.log (1 + Real.exp a)) - Real.sqrt (Real.log (1 + Real.exp b))|
      ≤ 1 / 2 * |a - b| :=
    abs_sub_le_of_deriv hasDerivAt_sqrt_softplus (fun y => by
      rw [abs_of_pos (sqrt_deriv_pos y)]; exact sqrt_deriv_le y)
  have step : ∀ (c : ℝ) (f : ℝ → ℝ) (i : Fin n), (∀ a b, |f a - f b| ≤ c * |a - b|) →
      (f (x i + d i) - f (x i)) ^ 2 ≤ c ^ 2 * d i ^ 2 := fun c f i h => by
    have := h (x i + d i) (x i)
    rw [add_sub_cancel_left] at this
    exact abs_sub_sq_le this
  refine ⟨?_, ?_⟩
  · calc ∑ i, (Real.log (1 + Real.exp (x i + d i)) - Real.log (1 + Real.exp (x i))) ^ 2
        ≤ ∑ i, 1 ^ 2 * d i ^ 2 :=
          Finset.sum_le_sum fun i _ => step 1 (fun t => Real.log (1 + Real.exp t)) i h1
      _ = ∑ i, d i ^ 2 := by simp
  · calc ∑ i, (Real.sqrt (Real.log (1 + Real.exp (x i + d i))) - Real.sqrt (Real.log (1 + Real.exp (x i)))) ^ 2
        ≤ ∑ i, (1 / 2) ^ 2 * d i ^ 2 :=
          Finset.sum_le_sum fun i _ => step (1 / 2) (fun t => Real.sqrt (Real.log (1 + Real.exp t))) i h2
      _ = (1 / 2) ^ 2 * ∑ i, d i ^ 2 := by rw [Finset.mul_sum]

theorem act_softplus_lipschitz_scaling_holds : act_softplus_lipschitz_scaling := by
  intro N δ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

/-! ### act_softplus_backward -/

theorem act_softplus_backward_identity_holds : act_softplus_backward_identity := by
  refine ⟨fun z => ⟨hasDerivAt_softplus z, sigma_pos z, sigma_le_one z⟩,
    fun z => ⟨hasDerivAt_sqrt_softplus z, sqrt_deriv_pos z, sqrt_deriv_le z⟩, fun n dy x => ⟨?_, ?_⟩⟩
  · refine Finset.sum_le_sum fun i _ => ?_
    have h0 := sigma_pos (x i)
    have h1 := sigma_le_one (x i)
    have : (1 / (1 + Real.exp (-x i))) ^ 2 ≤ 1 := by nlinarith
    calc (dy i * (1 / (1 + Real.exp (-x i)))) ^ 2 = dy i ^ 2 * (1 / (1 + Real.exp (-x i))) ^ 2 := by ring
      _ ≤ dy i ^ 2 * 1 := mul_le_mul_of_nonneg_left this (sq_nonneg _)
      _ = dy i ^ 2 := by ring
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have h0 := sqrt_deriv_pos (x i)
    have h1 := sqrt_deriv_le (x i)
    set q := 1 / (1 + Real.exp (-x i)) / (2 * Real.sqrt (Real.log (1 + Real.exp (x i))))
    have : q ^ 2 ≤ (1 / 2) ^ 2 := pow_le_pow_left₀ h0.le h1 2
    calc (dy i * q) ^ 2 = dy i ^ 2 * q ^ 2 := by ring
      _ ≤ dy i ^ 2 * (1 / 2) ^ 2 := mul_le_mul_of_nonneg_left this (sq_nonneg _)
      _ = (1 / 2) ^ 2 * dy i ^ 2 := by ring

theorem act_softplus_backward_scaling_holds : act_softplus_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

end TensorEngine
