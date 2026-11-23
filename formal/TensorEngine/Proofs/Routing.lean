/- Proofs of the generated claim statements of area Routing (`TensorEngine/Generated/Routing.lean`, generated
   from `tensor_engine/claims/routing.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds` when the
   claim has an exponent reading) per claim. Finite sums (Cauchy-Schwarz over a support, the expansion of a square),
   second moments of uncorrelated terms, the weights' split's Gaussian moments (Isserlis for independent N(0, s)
   coordinates), and the calculus of softplus. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Algebra.QuadraticDiscriminant
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import TensorEngine.Generated.Routing
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.UpdatesBasic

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

/-- Entrywise f² ≤ a g² + b, b ≥ 0, gives ms f ≤ a ms g + b. -/
lemma meanSquare_le_mul_add {n : ℕ} (f g : Fin n → ℝ) {a b : ℝ} (hb : 0 ≤ b) (h : ∀ i, f i ^ 2 ≤ a * g i ^ 2 + b) :
    Ops.meanSquare n f ≤ a * Ops.meanSquare n g + b := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Ops.meanSquare_eq, hb]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [Ops.meanSquare_eq, Ops.meanSquare_eq, div_le_iff₀ hn', add_mul, mul_assoc, div_mul_cancel₀ _ hn'.ne']
  calc ∑ i, f i ^ 2 ≤ ∑ i, (a * g i ^ 2 + b) := Finset.sum_le_sum fun i _ => h i
    _ = a * ∑ i, g i ^ 2 + b * n := by rw [Finset.sum_add_distrib, ← Finset.mul_sum]; simp [mul_comm]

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

namespace RoutingProofs.WeightsSplit


variable {Ω : Type*} [MeasureSpace Ω] {k m : ℕ} {s : NNReal} {v : Fin k → Fin (m + 1) → Ω → ℝ}

/-- The coordinate at index p of the family. -/
abbrev X (v : Fin k → Fin (m + 1) → Ω → ℝ) (p : Fin k × Fin (m + 1)) : Ω → ℝ := v p.1 p.2

/-- The indicator of p = q as a real. -/
abbrev δ {α : Type*} [DecidableEq α] (p q : α) : ℝ := if p = q then 1 else 0

/-- Every power of a coordinate is integrable, with its Gaussian moment. -/
lemma moment (hm : ∀ e i, Measurable (v e i)) (hlaw : ∀ e i, Measure.map (v e i) volume = gaussianReal 0 s)
    (p : Fin k × Fin (m + 1)) (n : ℕ) :
    Integrable (fun ω => X v p ω ^ n) ∧ ∫ ω, X v p ω ^ n = ∫ x, x ^ n ∂gaussianReal 0 s := by
  have hi : Integrable (fun x : ℝ => x ^ n) (gaussianReal 0 s) :=
    (Limits.integrable_abs_pow_gaussian n s).mono' (by fun_prop)
      (Filter.Eventually.of_forall fun x => by simp)
  rw [← hlaw p.1 p.2] at hi ⊢
  exact ⟨hi.comp_measurable (hm p.1 p.2),
    (integral_map (hm p.1 p.2).aemeasurable (measurable_id.pow_const n).aestronglyMeasurable).symm⟩

/-- A product of four coordinates is integrable (bounded by their fourth powers). -/
lemma integrable4 (hm : ∀ e i, Measurable (v e i))
    (hlaw : ∀ e i, Measure.map (v e i) volume = gaussianReal 0 s) (p q r t : Fin k × Fin (m + 1)) :
    Integrable (fun ω => X v p ω * X v q ω * X v r ω * X v t ω) := by
  have h4 := fun x => (moment hm hlaw x 4).1
  refine ((((h4 p).add (h4 q)).add (h4 r)).add (h4 t)).mono' (by fun_prop)
    (Filter.Eventually.of_forall fun ω => ?_)
  simp only [Real.norm_eq_abs, Pi.add_apply]
  set A := X v p ω
  set B := X v q ω
  set C := X v r ω
  set D := X v t ω
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (A ^ 2 - B ^ 2), sq_nonneg (C ^ 2 - D ^ 2), sq_nonneg (A * B + C * D),
    sq_nonneg (A * B - C * D), sq_nonneg (A ^ 2 + B ^ 2 - C ^ 2 - D ^ 2), sq_nonneg (A + B), sq_nonneg (A - B),
    sq_nonneg (C + D), sq_nonneg (C - D)]

/-- E[X_p X_q X_r X_t] = 0 when p differs from q, r and t (X_p is centred and independent of the rest). -/
lemma single (hm : ∀ e i, Measurable (v e i)) (hind : iIndepFun (X v))
    (hlaw : ∀ e i, Measure.map (v e i) volume = gaussianReal 0 s) (p q r t : Fin k × Fin (m + 1))
    (hq : p ≠ q) (hr : p ≠ r) (ht : p ≠ t) : ∫ ω, X v p ω * X v q ω * X v r ω * X v t ω = 0 := by
  have hX : ∀ p, Measurable (X v p) := fun p => hm p.1 p.2
  have hφ : Measurable (fun f : ({p} : Finset _) → ℝ => f ⟨p, by simp⟩) := by fun_prop
  have hψ : Measurable (fun g : ({q, r, t} : Finset _) → ℝ => g ⟨q, by simp⟩ * g ⟨r, by simp⟩ * g ⟨t, by simp⟩) :=
    by fun_prop
  have h := (hind.indepFun_finset {p} {q, r, t} (by simp [hq, hr, ht]) hX).comp hφ hψ
  have hmul := h.integral_fun_mul_eq_mul_integral (by fun_prop) (by fun_prop)
  have h1 : ∫ ω, X v p ω = 0 := by simpa [integral_id_gaussianReal] using (moment hm hlaw p 1).2
  have hpt : (fun ω => X v p ω * X v q ω * X v r ω * X v t ω)
      = fun ω => X v p ω * (X v q ω * X v r ω * X v t ω) := funext fun ω => by ring
  rw [hpt]
  simp only [Function.comp_def] at hmul
  rw [hmul]
  change (∫ ω, X v p ω) * _ = 0
  rw [h1, zero_mul]

/-- Isserlis for the independent N(0, s) coordinates: E[X_p X_q X_r X_t] = s² (δ_pq δ_rt + δ_pr δ_qt + δ_pt δ_qr). -/
lemma isserlis (hm : ∀ e i, Measurable (v e i)) (hind : iIndepFun (X v))
    (hlaw : ∀ e i, Measure.map (v e i) volume = gaussianReal 0 s) (p q r t : Fin k × Fin (m + 1)) :
    ∫ ω, X v p ω * X v q ω * X v r ω * X v t ω
      = (s : ℝ) ^ 2 * (δ p q * δ r t + δ p r * δ q t + δ p t * δ q r) := by
  have sg := single hm hind hlaw
  have m2 := fun p => (moment hm hlaw p 2).2.trans (integral_sq_gaussianReal_zero s)
  have m4 := fun p => (moment hm hlaw p 4).2.trans (Limits.integral_pow_four_gaussianReal s)
  have two : ∀ a b, a ≠ b → ∫ ω, X v a ω * X v a ω * X v b ω * X v b ω = (s : ℝ) ^ 2 := fun a b hab => by
    have h := ((hind.indepFun hab).comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop)
      (by fun_prop)).integral_fun_mul_eq_mul_integral (by fun_prop) (by fun_prop)
    simp only [Function.comp_def] at h
    rw [show (fun ω => X v a ω * X v a ω * X v b ω * X v b ω) = fun ω => X v a ω ^ 2 * X v b ω ^ 2 from
      funext fun ω => by ring, h]
    change (∫ ω, X v a ω ^ 2) * (∫ ω, X v b ω ^ 2) = _
    rw [m2, m2]; ring
  -- reorder the integrand
  have perm : ∀ (f : Ω → ℝ) (g : Ω → ℝ), f = g → ∫ ω, f ω = ∫ ω, g ω := fun f g h => by rw [h]
  by_cases hpq : p = q
  · subst hpq
    by_cases hrt : r = t
    · subst hrt
      by_cases hpr : p = r
      · subst hpr
        rw [show (fun ω => X v p ω * X v p ω * X v p ω * X v p ω) = fun ω => X v p ω ^ 4 from
          funext fun ω => by ring, m4]
        simp [δ]; ring
      · rw [two p r hpr]; simp [δ, hpr]
    · by_cases hpr : p = r
      · subst hpr
        have ht : t ≠ p := fun h => hrt h.symm
        rw [perm _ (fun ω => X v t ω * X v p ω * X v p ω * X v p ω) (funext fun ω => by ring),
          sg t p p p ht ht ht]
        simp [δ, hrt]
      · rw [perm _ (fun ω => X v r ω * X v p ω * X v p ω * X v t ω) (funext fun ω => by ring),
          sg r p p t (Ne.symm hpr) (Ne.symm hpr) hrt]
        simp [δ, hrt, hpr]
  · by_cases hpr : p = r
    · subst hpr
      by_cases hqt : q = t
      · subst hqt
        rw [perm _ (fun ω => X v p ω * X v p ω * X v q ω * X v q ω) (funext fun ω => by ring), two p q hpq]
        simp [δ, hpq, Ne.symm hpq]
      · rw [perm _ (fun ω => X v q ω * X v p ω * X v p ω * X v t ω) (funext fun ω => by ring),
          sg q p p t (Ne.symm hpq) (Ne.symm hpq) hqt]
        simp [δ, hpq, hqt, Ne.symm hpq]
    · by_cases hpt : p = t
      · subst hpt
        by_cases hqr : q = r
        · subst hqr
          rw [perm _ (fun ω => X v p ω * X v p ω * X v q ω * X v q ω) (funext fun ω => by ring), two p q hpq]
          simp [δ, hpq, Ne.symm hpq]
        · rw [perm _ (fun ω => X v q ω * X v p ω * X v r ω * X v p ω) (funext fun ω => by ring),
            sg q p r p (Ne.symm hpq) hqr (Ne.symm hpq)]
          simp [δ, hpq, hpr, hqr]
      · rw [sg p q r t hpq hpr hpt]
        simp [δ, hpq, hpr, hpt]


omit [MeasureSpace Ω] in
/-- An index pair is equal iff both parts are. -/
lemma δ_pair (a b : Fin k) (i j : Fin (m + 1)) : δ (a, i) (b, j) = δ a b * δ i j := by
  by_cases h : a = b <;> by_cases h' : i = j <;> simp [δ, h, h']

/-- Σ_ce f_ce δ_ac δ_be = f_ab. -/
lemma sum_δ_ac (f : Fin k → Fin k → ℝ) (a b : Fin k) : ∑ c, ∑ e, f c e * (δ a c * δ b e) = f a b := by
  simp [δ, mul_ite, Finset.sum_ite_eq]

/-- Σ_ce f_ce δ_ae δ_bc = f_ba. -/
lemma sum_δ_ae (f : Fin k → Fin k → ℝ) (a b : Fin k) : ∑ c, ∑ e, f c e * (δ a e * δ b c) = f b a := by
  simp [δ, mul_ite, Finset.sum_ite_eq]

/-- Σ_ce f_ce x δ_ce = x Σ_c f_cc. -/
lemma sum_δ_ce (f : Fin k → Fin k → ℝ) (x : ℝ) : ∑ c, ∑ e, f c e * (x * δ c e) = x * ∑ c, f c c := by
  simp [δ, mul_ite, Finset.sum_ite_eq, Finset.mul_sum, mul_comm]

/-- The along and off parts of a quadratic form in the members: for z_a = v_a0 and w_bd = v_b(d+1),
    E(Σ_ab A_ab z_a z_b)² = s² ((Σ_a A_aa)² + Σ_ab A_ab² + Σ_ab A_ab A_ba), E Σ_d (Σ_ab A_ab z_a w_bd)² = s² m Σ_ab A_ab². -/
theorem quadratic (hm : ∀ e i, Measurable (v e i)) (hind : iIndepFun (X v))
    (hlaw : ∀ e i, Measure.map (v e i) volume = gaussianReal 0 s) (A : Fin k → Fin k → ℝ) :
    ∫ ω, (∑ a, ∑ b, A a b * v a 0 ω * v b 0 ω) ^ 2
      = (s : ℝ) ^ 2 * ((∑ a, A a a) ^ 2 + ∑ a, ∑ b, A a b ^ 2 + ∑ a, ∑ b, A a b * A b a) ∧
    ∫ ω, ∑ d : Fin m, (∑ a, ∑ b, A a b * v a 0 ω * v b d.succ ω) ^ 2
      = (s : ℝ) ^ 2 * (m * ∑ a, ∑ b, A a b ^ 2) := by
  have i4 := integrable4 hm hlaw
  have iss := isserlis hm hind hlaw
  have I4 : ∀ (i j : Fin k → Fin (m + 1)), Integrable (fun ω => ∑ a, ∑ b, ∑ c, ∑ e,
      A a b * A c e * (X v (a, i a) ω * X v (b, j b) ω * X v (c, i c) ω * X v (e, j e) ω)) := fun i j =>
    integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => integrable_finsetSum _ fun c _ =>
      integrable_finsetSum _ fun e _ => (i4 _ _ _ _).const_mul _
  have E4 : ∀ (i j : Fin k → Fin (m + 1)), ∫ ω, ∑ a, ∑ b, ∑ c, ∑ e,
      A a b * A c e * (X v (a, i a) ω * X v (b, j b) ω * X v (c, i c) ω * X v (e, j e) ω)
      = ∑ a, ∑ b, ∑ c, ∑ e, A a b * A c e * ((s : ℝ) ^ 2 * (δ (a, i a) (b, j b) * δ (c, i c) (e, j e)
        + δ (a, i a) (c, i c) * δ (b, j b) (e, j e) + δ (a, i a) (e, j e) * δ (b, j b) (c, i c))) := fun i j => by
    rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => integrable_finsetSum _ fun c _ =>
      integrable_finsetSum _ fun e _ => (i4 _ _ _ _).const_mul _]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finsetSum _ fun b _ => integrable_finsetSum _ fun c _ =>
      integrable_finsetSum _ fun e _ => (i4 _ _ _ _).const_mul _]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [integral_finsetSum _ fun c _ => integrable_finsetSum _ fun e _ => (i4 _ _ _ _).const_mul _]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [integral_finsetSum _ fun e _ => (i4 _ _ _ _).const_mul _]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [integral_const_mul, iss]
  have sq4 : ∀ (i j : Fin k → Fin (m + 1)) ω, (∑ a, ∑ b, A a b * X v (a, i a) ω * X v (b, j b) ω) ^ 2
      = ∑ a, ∑ b, ∑ c, ∑ e,
        A a b * A c e * (X v (a, i a) ω * X v (b, j b) ω * X v (c, i c) ω * X v (e, j e) ω) := fun i j ω => by
    rw [sq]
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun c _ =>
      Finset.sum_congr rfl fun e _ => by ring
  constructor
  · have h := E4 (fun _ => 0) (fun _ => 0)
    simp_rw [← sq4] at h
    simp only [X] at h
    rw [h]
    simp only [δ_pair, show δ (0 : Fin (m + 1)) 0 = 1 by simp [δ], mul_one]
    have hsplit : ∀ a b c e, A a b * A c e * ((s : ℝ) ^ 2 * (δ a b * δ c e + δ a c * δ b e + δ a e * δ b c))
        = (s : ℝ) ^ 2 * (A a b * (A c e * (δ a b * δ c e)) + A a b * A c e * (δ a c * δ b e)
          + A a b * A c e * (δ a e * δ b c)) := fun a b c e => by ring
    simp_rw [hsplit, ← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum]
    simp_rw [sum_δ_ce (fun c e => A c e), sum_δ_ac (fun c e => A _ _ * A c e),
      sum_δ_ae (fun c e => A _ _ * A c e)]
    congr 1
    rw [sq, show ∑ a, ∑ b, A a b * (δ a b * ∑ c, A c c) = (∑ a, ∑ b, A a b * (1 * δ a b)) * ∑ c, A c c by
      simp_rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring]
    rw [sum_δ_ce (fun a b => A a b) 1, one_mul]
    simp only [sq]
  · have hd : ∀ d : Fin m, ∫ ω, (∑ a, ∑ b, A a b * v a 0 ω * v b d.succ ω) ^ 2
        = (s : ℝ) ^ 2 * ∑ a, ∑ b, A a b ^ 2 := fun d => by
      have h := E4 (fun _ => 0) (fun _ => d.succ)
      simp_rw [← sq4] at h
      simp only [X] at h
      rw [h]
      have h0 : δ (0 : Fin (m + 1)) d.succ = 0 := by simp [δ, (Fin.succ_ne_zero d).symm]
      have h1 : δ d.succ (0 : Fin (m + 1)) = 0 := by simp [δ, Fin.succ_ne_zero d]
      simp only [δ_pair, h0, h1, show ∀ i : Fin (m + 1), δ i i = 1 from fun i => by simp [δ], mul_one, mul_zero,
        zero_add, add_zero]
      have hsplit : ∀ a b c e, A a b * A c e * ((s : ℝ) ^ 2 * (δ a c * δ b e))
          = (s : ℝ) ^ 2 * (A a b * A c e * (δ a c * δ b e)) := fun a b c e => by ring
      simp_rw [hsplit, ← Finset.mul_sum, sum_δ_ac (fun c e => A _ _ * A c e), sq]
    rw [integral_finsetSum _ fun d _ => ?_]
    · simp_rw [hd, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
    · have h := I4 (fun _ => 0) (fun _ => d.succ)
      simp_rw [← sq4] at h
      simpa only [X] using h

omit [MeasureSpace Ω] in
/-- Centring at the members' mean is the quadratic form of M = I - J / k. -/
lemma centre (hk : 0 < k) (z y : Fin k → ℝ) :
    ∑ e, (z e - (∑ f, z f) / k) * (y e - (∑ f, y f) / k) = ∑ a, ∑ b, (δ a b - 1 / k) * z a * y b := by
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, δ, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have h2 : ∑ a, ∑ b, 1 / (k : ℝ) * z a * y b = (∑ a, z a) * (∑ b, y b) / k := by
    rw [Finset.sum_mul_sum, Finset.sum_div]
    exact Finset.sum_congr rfl fun a _ => by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun b _ => by ring
  rw [h2, ← Finset.mul_sum, ← Finset.sum_mul]
  field_simp
  ring

omit [MeasureSpace Ω] in
/-- M = I - J / k has trace, Σ M_ab² and Σ M_ab M_ba all k - 1 (M is a symmetric projection of rank k - 1). -/
lemma centre_traces (hk : 0 < k) :
    ∑ a : Fin k, (δ a a - 1 / (k : ℝ)) = (k : ℝ) - 1 ∧ ∑ a : Fin k, ∑ b, (δ a b - 1 / (k : ℝ)) ^ 2 = (k : ℝ) - 1 ∧
    ∑ a : Fin k, ∑ b, (δ a b - 1 / (k : ℝ)) * (δ b a - 1 / k) = (k : ℝ) - 1 := by
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  have hsq : ∑ a : Fin k, ∑ b, (δ a b - 1 / (k : ℝ)) ^ 2 = (k : ℝ) - 1 := by
    have : ∀ a b : Fin k, (δ a b - 1 / (k : ℝ)) ^ 2 = δ a b * (1 - 2 / (k : ℝ)) + 1 / (k : ℝ) ^ 2 := fun a b => by
      by_cases h : a = b
      · simp [δ, h]; ring
      · simp [δ, h]
    simp_rw [this, Finset.sum_add_distrib, ← Finset.sum_mul]
    simp [δ, Finset.sum_ite_eq]
    field_simp
    ring
  refine ⟨?_, hsq, ?_⟩
  · simp [δ]; field_simp
  · rw [← hsq]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    simp only [δ, eq_comm (a := b)]; ring

/-- The weights' split's moments under the router's own descent on i.i.d. N(0, s) values (s the variance): per-member
    rates c_e on the raw values, and a uniform rate on the values centred at their mean. -/
theorem moments (hm : ∀ e i, Measurable (v e i)) (hind : iIndepFun (X v))
    (hlaw : ∀ e i, Measure.map (v e i) volume = gaussianReal 0 s) (c : Fin k → ℝ) (cu G : ℝ) :
    (∀ e, ∫ ω, ∑ i, (-(c e * G * v e 0 ω) * v e i ω) ^ 2 = c e ^ 2 * G ^ 2 * (s : ℝ) ^ 2 * (m + 3)) ∧
    ∫ ω, (∑ e, -(c e * G * v e 0 ω) * v e 0 ω) ^ 2
      = G ^ 2 * (s : ℝ) ^ 2 * ((∑ e, c e) ^ 2 + 2 * ∑ e, c e ^ 2) ∧
    ∫ ω, ∑ d : Fin m, (∑ e, -(c e * G * v e 0 ω) * v e d.succ ω) ^ 2
      = G ^ 2 * (s : ℝ) ^ 2 * (m * ∑ e, c e ^ 2) ∧
    (0 < k →
      ∫ ω, (∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k)) * (v e 0 ω - (∑ f, v f 0 ω) / k)) ^ 2
        = cu ^ 2 * G ^ 2 * (s : ℝ) ^ 2 * (((k : ℝ) - 1) ^ 2 + 2 * (k - 1)) ∧
      ∫ ω, ∑ d : Fin m, (∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k))
          * (v e d.succ ω - (∑ f, v f d.succ ω) / k)) ^ 2
        = cu ^ 2 * G ^ 2 * (s : ℝ) ^ 2 * (((k : ℝ) - 1) * m)) := by
  refine ⟨fun e => ?_, ?_⟩
  · have hpt : ∀ ω, ∑ i, (-(c e * G * v e 0 ω) * v e i ω) ^ 2
        = c e ^ 2 * G ^ 2 * ∑ i, X v (e, 0) ω * X v (e, 0) ω * X v (e, i) ω * X v (e, i) ω := fun ω => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [X]; ring
    simp_rw [hpt]
    rw [integral_const_mul, integral_finsetSum _ fun i _ => integrable4 hm hlaw _ _ _ _]
    simp_rw [isserlis hm hind hlaw, δ_pair]
    simp only [δ, Fin.sum_univ_succ, (Fin.succ_ne_zero _).symm, ite_true, ite_false]
    simp
    ring
  have diag : ∀ (y : Fin k → Ω → ℝ) ω, ∑ e, -(c e * G * v e 0 ω) * y e ω
      = ∑ a, ∑ b, (if a = b then -(c a * G) else 0) * v a 0 ω * y b ω := fun y ω => by
    simp [ite_mul, Finset.sum_ite_eq]
  obtain ⟨q1, q2⟩ := quadratic hm hind hlaw (fun a b => if a = b then -(c a * G) else 0)
  have t2 : ∑ a : Fin k, ∑ b, (if a = b then -(c a * G) else 0) ^ 2 = G ^ 2 * ∑ e, c e ^ 2 := by
    simp [ite_pow, Finset.sum_ite_eq, Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
  refine ⟨?_, ?_, fun hk => ?_⟩
  · simp_rw [diag (fun e => v e 0), q1, t2]
    have t3 : ∑ a : Fin k, ∑ b, (if a = b then -(c a * G) else 0) * (if b = a then -(c b * G) else 0)
        = G ^ 2 * ∑ e, c e ^ 2 := by
      simp [ite_mul, mul_ite, Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
    rw [t3]
    simp [Finset.sum_neg_distrib, ← Finset.sum_mul]
    ring
  · simp_rw [diag (fun e => v e _), q2, t2]; ring
  obtain ⟨tr, tsq, tsym⟩ := centre_traces hk
  obtain ⟨p1, p2⟩ := quadratic hm hind hlaw (fun a b => -(cu * G) * (δ a b - 1 / k))
  have cen : ∀ (y : Ω → Fin k → ℝ) ω, ∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k)) * (y ω e - (∑ f, y ω f) / k)
      = ∑ a, ∑ b, -(cu * G) * (δ a b - 1 / k) * v a 0 ω * y ω b := fun y ω => by
    have h := centre hk (fun e => v e 0 ω) (y ω)
    rw [show ∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k)) * (y ω e - (∑ f, y ω f) / k)
        = -(cu * G) * ∑ e, (v e 0 ω - (∑ f, v f 0 ω) / k) * (y ω e - (∑ f, y ω f) / k) by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun e _ => by ring, h, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun b _ => by ring
  have s2 : ∑ a : Fin k, ∑ b, (-(cu * G) * (δ a b - 1 / k)) ^ 2 = cu ^ 2 * G ^ 2 * (k - 1) := by
    simp_rw [mul_pow, ← Finset.mul_sum, tsq]; ring
  constructor
  · simp_rw [cen (fun ω e => v e 0 ω), p1, s2]
    have s1 : ∑ a : Fin k, -(cu * G) * (δ a a - 1 / k) = -(cu * G) * (k - 1) := by rw [← Finset.mul_sum, tr]
    have s3 : ∑ a : Fin k, ∑ b, -(cu * G) * (δ a b - 1 / k) * (-(cu * G) * (δ b a - 1 / k))
        = cu ^ 2 * G ^ 2 * (k - 1) := by
      rw [← tsym, Finset.mul_sum]
      exact Finset.sum_congr rfl fun a _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun b _ => by ring
    rw [s1, s3]; ring
  · have h : ∀ ω, ∑ d : Fin m, (∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k))
          * (v e d.succ ω - (∑ f, v f d.succ ω) / k)) ^ 2
        = ∑ d : Fin m, (∑ a, ∑ b, -(cu * G) * (δ a b - 1 / k) * v a 0 ω * v b d.succ ω) ^ 2 := fun ω =>
      Finset.sum_congr rfl fun d _ => by rw [cen (fun ω e => v e d.succ ω) ω]
    simp_rw [h]
    rw [p2, s2]; ring

/-- The moments' per-coordinate ratio to a member's term against the exponent model k² / D + k, within constants. -/
theorem model_bounds (k D : ℝ) (hk : 0 ≤ k) (hD : 1 ≤ D) :
    (k ^ 2 / D + k) / 3 ≤ (k ^ 2 + k * (D + 1)) / (D + 2) ∧ (k ^ 2 + k * (D + 1)) / (D + 2) ≤ 2 * (k ^ 2 / D + k) := by
  have hD0 : 0 < D := by linarith
  constructor
  · rw [div_le_div_iff₀ (by norm_num) (by linarith), div_add' _ _ _ hD0.ne', div_mul_eq_mul_div,
      div_le_iff₀ hD0]
    nlinarith [sq_nonneg k, mul_nonneg hk (by linarith : (0 : ℝ) ≤ D - 1), mul_nonneg (sq_nonneg k) (by linarith : (0 : ℝ) ≤ D - 1)]
  · rw [div_le_iff₀ (by linarith), div_add' _ _ _ hD0.ne', mul_div_assoc', div_mul_eq_mul_div, le_div_iff₀ hD0]
    nlinarith [sq_nonneg k, mul_nonneg hk hD0.le, mul_nonneg (sq_nonneg k) hD0.le]

end RoutingProofs.WeightsSplit

theorem route_weights_split_identity_holds : route_weights_split_identity := by
  refine ⟨fun k D x gh hgh => ?_, fun k m s c cu G v hm hind hlaw => RoutingProofs.WeightsSplit.moments hm hind hlaw c cu G,
    RoutingProofs.WeightsSplit.model_bounds⟩
  have hrow : ∀ d, ∑ e, (x e d - (∑ c, x e c * gh c) * gh d)
      = ∑ e, x e d - (∑ e, ∑ c, x e c * gh c) * gh d := fun d => by
    rw [Finset.sum_sub_distrib, Finset.sum_mul]
  simp_rw [hrow]
  set A := ∑ e, ∑ c, x e c * gh c with hA
  have hS : ∑ d, (∑ e, x e d) * gh d = A := by
    simp_rw [Finset.sum_mul]
    exact Finset.sum_comm
  clear_value A
  have expand : ∑ d, (∑ e, x e d - A * gh d) ^ 2
      = ∑ d, ((∑ e, x e d) ^ 2 - 2 * A * ((∑ e, x e d) * gh d) + A ^ 2 * gh d ^ 2) :=
    Finset.sum_congr rfl fun d _ => by ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hS, hgh]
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

/-! ### selected_rms -/

theorem selected_rms_identity_holds : selected_rms_identity := by
  intro n T y hk
  have hcard := Finset.card_le_card (Finset.subset_univ T)
  simp only [Finset.card_univ, Fintype.card_fin] at hcard
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  have hk' : (0 : ℝ) < T.card := by exact_mod_cast hk
  have hratio : (n : ℝ) / T.card * ((∑ i, y i ^ 2) / n) = (∑ i, y i ^ 2) / T.card := by
    field_simp [hn, hk'.ne']
  rw [hratio, div_le_div_iff_of_pos_right hk', div_left_inj' hk'.ne']
  refine ⟨Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ T) (fun i _ _ => sq_nonneg (y i)), ?_⟩
  constructor
  · intro h i hi
    have hsum := Finset.sum_sdiff (Finset.subset_univ T) (f := fun i => y i ^ 2)
    have hoff : (∑ j ∈ Finset.univ \ T, y j ^ 2) = 0 := by linarith only [hsum, h]
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (y j))).1 hoff i
      (Finset.mem_sdiff.mpr ⟨Finset.mem_univ i, hi⟩)
    exact (pow_eq_zero_iff (n := 2) (by decide)).1 hi0
  · intro h
    exact Finset.sum_subset (Finset.subset_univ T) fun i _ hi => by simp [h i hi]

theorem selected_rms_scaling_holds : selected_rms_scaling := by
  intro N ξ κ ν hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1
  ring

/-! ### router_source_action -/

namespace RoutingProofs.SourceAction

variable {m n r : ℕ}

/-- Bessel: the coefficients along orthonormal columns carry at most the vector's energy. -/
lemma bessel (V : Fin n → Fin r → ℝ) (hV : ∀ c c', ∑ j, V j c * V j c' = if c = c' then 1 else 0) (x : Fin n → ℝ) :
    ∑ c, (∑ j, V j c * x j) ^ 2 ≤ ∑ j, x j ^ 2 := by
  set a : Fin r → ℝ := fun c => ∑ j, V j c * x j with ha
  have h1 : ∑ j, x j * ∑ c, V j c * a c = ∑ c, a c ^ 2 := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [sq, ha]
    simp only [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h2 : ∑ j, (∑ c, V j c * a c) ^ 2 = ∑ c, a c ^ 2 := Updates.sum_sq_of_orthonormal V a hV
  have h3 : ∑ j, (x j - ∑ c, V j c * a c) ^ 2
      = ∑ j, x j ^ 2 - 2 * ∑ j, x j * ∑ c, V j c * a c + ∑ j, (∑ c, V j c * a c) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h0 : 0 ≤ ∑ j, (x j - ∑ c, V j c * a c) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  linarith only [h0, h1, h2, h3]

/-- Rows `S` carrying exactly the directions `C` read those directions' coefficients. -/
lemma selected (E : Fin m → Fin r → ℝ) (hE : ∀ c c', ∑ i, E i c * E i c' = if c = c' then 1 else 0)
    (S : Finset (Fin m)) (C : Finset (Fin r)) (hin : ∀ c ∈ C, ∀ i, i ∉ S → E i c = 0)
    (hout : ∀ c, c ∉ C → ∀ i ∈ S, E i c = 0) (z : Fin r → ℝ) :
    ∑ i ∈ S, (∑ c, E i c * z c) ^ 2 = ∑ c ∈ C, z c ^ 2 := by
  set b : Fin r → ℝ := fun c => if c ∈ C then z c else 0 with hb
  have hon : ∀ i ∈ S, ∑ c, E i c * z c = ∑ c, E i c * b c := fun i hi =>
    Finset.sum_congr rfl fun c _ => by
      by_cases hc : c ∈ C <;> simp [hb, hc, hout c, hi]
  have hoff : ∀ i, i ∉ S → ∑ c, E i c * b c = 0 := fun i hi =>
    Finset.sum_eq_zero fun c _ => by
      by_cases hc : c ∈ C <;> simp [hb, hc, hin c, hi]
  calc ∑ i ∈ S, (∑ c, E i c * z c) ^ 2
      = ∑ i ∈ S, (∑ c, E i c * b c) ^ 2 := Finset.sum_congr rfl fun i hi => by rw [hon i hi]
    _ = ∑ i, (∑ c, E i c * b c) ^ 2 :=
        Finset.sum_subset (Finset.subset_univ S) fun i _ hi => by simp [hoff i hi]
    _ = ∑ c, b c ^ 2 := Updates.sum_sq_of_orthonormal E b hE
    _ = ∑ c ∈ C, z c ^ 2 := by simp [hb, Finset.sum_ite_mem]

/-- A finite law of second moment `l I` reads a direction `u` with mean square `l |u|²`. -/
lemma second_moment {K : ℕ} (w : Fin K → ℝ) (y : Fin K → Fin n → ℝ) (l : ℝ)
    (h : ∀ b b', ∑ ω, w ω * (y ω b * y ω b') = if b = b' then l else 0) (u : Fin n → ℝ) :
    ∑ ω, w ω * (∑ b, u b * y ω b) ^ 2 = l * ∑ b, u b ^ 2 := by
  calc ∑ ω, w ω * (∑ b, u b * y ω b) ^ 2
      = ∑ ω, ∑ b, ∑ b', (u b * u b') * (w ω * (y ω b * y ω b')) := Finset.sum_congr rfl fun ω _ => by
        rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun b' _ => by ring
    _ = ∑ b, ∑ b', (u b * u b') * ∑ ω, w ω * (y ω b * y ω b') := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun b' _ => (Finset.mul_sum _ _ _).symm
    _ = l * ∑ b, u b ^ 2 := by
        simp only [h, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun b _ => by ring

/-- Cauchy-Schwarz of a symmetric positive semidefinite form against a coordinate. -/
lemma psd_coordinate (M : Fin r → Fin r → ℝ) (hM : ∀ c c', M c c' = M c' c)
    (hpsd : ∀ v : Fin r → ℝ, 0 ≤ ∑ c, ∑ c', v c * M c c' * v c') (v : Fin r → ℝ) (j : Fin r) :
    (∑ l, M j l * v l) ^ 2 ≤ M j j * ∑ c, ∑ c', v c * M c c' * v c' := by
  have expand : ∀ t : ℝ, ∑ c, ∑ c', (v c + t * if c = j then 1 else 0) * M c c' * (v c' + t * if c' = j then 1 else 0)
      = M j j * (t * t) + 2 * (∑ l, M j l * v l) * t + ∑ c, ∑ c', v c * M c c' * v c' := fun t => by
    have term : ∀ c c', (v c + t * if c = j then 1 else 0) * M c c' * (v c' + t * if c' = j then 1 else 0)
        = v c * M c c' * v c' + (if c = j then t * (M c c' * v c') else 0)
          + (if c' = j then t * (v c * M c c') else 0) + (if c = j then if c' = j then t * t * M c c' else 0 else 0) :=
      fun c c' => by by_cases hc : c = j <;> by_cases hc' : c' = j <;> simp [hc, hc'] <;> ring
    simp only [term, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
      Finset.sum_ite_irrel, Finset.sum_const_zero, ← Finset.mul_sum]
    have hs : ∑ c, v c * M c j = ∑ l, M j l * v l := Finset.sum_congr rfl fun c _ => by rw [hM c j]; ring
    rw [hs]
    ring
  have h := discrim_le_zero fun t => (expand t) ▸ hpsd fun c => v c + t * if c = j then 1 else 0
  rw [discrim] at h
  nlinarith only [h]

end RoutingProofs.SourceAction

open RoutingProofs.SourceAction in
theorem router_source_action_identity_holds : router_source_action_identity := by
  refine ⟨?_, ?_, ?_⟩
  · intro m n r p E P M Q S C j hE hP hM hpsd hin hout hj hQ hQY
    have hPc : ∀ c c', ∑ b, (fun b c => P c b) b c * (fun b c => P c b) b c' = if c = c' then 1 else 0 := hP
    -- `P Yᵀ = M`
    have hPY : ∀ k c, ∑ b, P c b * ∑ l, M k l * P l b = M k c := fun k c => by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      have : ∀ l, ∑ b, P c b * (M k l * P l b) = M k l * if c = l then 1 else 0 := fun l => by
        rw [← hP c l, Finset.mul_sum]
        exact Finset.sum_congr rfl fun b _ => by ring
      simp [this]
    have hsel := selected E hE S C hin hout
    have hsrc : ∑ c ∈ C, (∑ b, P c b * ∑ l, M j l * P l b) ^ 2 = ∑ c ∈ C, M j c ^ 2 := by simp only [hPY]
    have hrow : ∑ b, (∑ l, M j l * P l b) ^ 2 = ∑ c, M j c ^ 2 := by
      rw [← Updates.sum_sq_of_orthonormal (fun b c => P c b) (fun c => M j c) hPc]
      exact Finset.sum_congr rfl fun b _ => by
        congr 1
        exact Finset.sum_congr rfl fun l _ => mul_comm _ _
    refine ⟨?_, fun x => hsel _, ?_, hsrc, ?_, ?_, ?_, ?_⟩
    · -- each coordinate's coefficients along the orthonormal rows have energy at most 1
      have hcol : ∀ b, ∑ c, P c b ^ 2 ≤ 1 := fun b => by
        have h := bessel (fun b c => P c b) hPc fun b' => if b' = b then 1 else 0
        simpa using h
      have hsum : (r : ℝ) = ∑ b, ∑ c, P c b ^ 2 := by
        rw [Finset.sum_comm]
        simp [sq, hP]
      have hle : (r : ℝ) ≤ n := by
        rw [hsum]
        simpa using Finset.sum_le_sum fun b (_ : b ∈ Finset.univ) => hcol b
      exact_mod_cast hle
    · calc ∑ b, ∑ i ∈ S, (∑ c, E i c * P c b) ^ 2 = ∑ b, ∑ c ∈ C, P c b ^ 2 :=
            Finset.sum_congr rfl fun b _ => hsel fun c => P c b
        _ = ∑ c ∈ C, ∑ b, P c b * P c b := by rw [Finset.sum_comm]; simp [sq]
        _ = C.card := by simp [hP]
    · -- the residual `p` of row `j` off the other rows, read through the polar factor
      set t : Fin p → ℝ := fun a => ∑ b, Q b a * ∑ l, M j l * P l b with ht
      set τ : ℝ := ∑ a, t a ^ 2 with hτ
      set res : Fin n → ℝ := fun b => ∑ a, Q b a * t a with hres
      set av : Fin r → ℝ := fun c => ∑ b, P c b * res b with hav
      have hnorm : ∑ b, res b ^ 2 = τ := Updates.sum_sq_of_orthonormal Q t hQ
      have hresY : ∀ c, ∑ b, res b * ∑ l, M c l * P l b = if c = j then τ else 0 := fun c => by
        have swap : ∑ b, res b * ∑ l, M c l * P l b = ∑ a, t a * ∑ b, Q b a * ∑ l, M c l * P l b := by
          calc ∑ b, res b * ∑ l, M c l * P l b
              = ∑ b, ∑ a, t a * (Q b a * ∑ l, M c l * P l b) := Finset.sum_congr rfl fun b _ => by
                rw [hres, Finset.sum_mul]
                exact Finset.sum_congr rfl fun a _ => by ring
            _ = ∑ a, ∑ b, t a * (Q b a * ∑ l, M c l * P l b) := Finset.sum_comm
            _ = ∑ a, t a * ∑ b, Q b a * ∑ l, M c l * P l b :=
                Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
        rw [swap]
        by_cases hc : c = j
        · subst hc
          simp only [ite_true, hτ, sq]
          rfl
        · simp [hc, hQY c hc]
      have hMav : ∀ c, ∑ l, M c l * av l = if c = j then τ else 0 := fun c => by
        rw [← hresY c]
        simp only [hav, Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun l _ => by ring
      have hform : ∑ c, ∑ c', av c * M c c' * av c' = av j * τ := by
        have : ∀ c, ∑ c', av c * M c c' * av c' = av c * if c = j then τ else 0 := fun c => by
          rw [← hMav c, Finset.mul_sum]
          exact Finset.sum_congr rfl fun c' _ => by ring
        simp [this]
      have hcs := psd_coordinate M hM hpsd av j
      rw [hMav j, hform] at hcs
      simp only [ite_true] at hcs
      have hMjj : 0 ≤ M j j := by
        have h := hpsd fun c => if c = j then 1 else 0
        simpa using h
      have havj : av j ^ 2 ≤ τ := by
        have h1 : av j ^ 2 ≤ ∑ c, av c ^ 2 :=
          Finset.single_le_sum (f := fun c => av c ^ 2) (fun c _ => sq_nonneg _) (Finset.mem_univ j)
        have h2 : ∑ c, av c ^ 2 ≤ ∑ b, res b ^ 2 := bessel (fun b c => P c b) hPc res
        linarith only [h1, h2, hnorm]
      have hτ0 : 0 ≤ τ := Finset.sum_nonneg fun a _ => sq_nonneg _
      have hbound : τ ≤ M j j ^ 2 := by
        rcases hτ0.eq_or_lt with h0 | hpos
        · rw [← h0]
          exact sq_nonneg _
        · have h1 : τ ≤ M j j * av j := by
            refine le_of_mul_le_mul_right ?_ hpos
            calc τ * τ = τ ^ 2 := (sq τ).symm
              _ ≤ M j j * (av j * τ) := hcs
              _ = M j j * av j * τ := by ring
          have h2 : τ ^ 2 ≤ M j j ^ 2 * τ :=
            calc τ ^ 2 ≤ (M j j * av j) ^ 2 := pow_le_pow_left₀ hτ0 h1 2
              _ = M j j ^ 2 * av j ^ 2 := by ring
              _ ≤ M j j ^ 2 * τ := mul_le_mul_of_nonneg_left havj (sq_nonneg _)
          refine le_of_mul_le_mul_right ?_ hpos
          calc τ * τ = τ ^ 2 := (sq τ).symm
            _ ≤ M j j ^ 2 * τ := h2
      exact hbound.trans (Finset.single_le_sum (f := fun c => M j c ^ 2) (fun c _ => sq_nonneg _) hj)
    · rw [hrow]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ C) fun c _ _ => sq_nonneg _
    · intro K w ξ lam β hw hmean hcov
      set g : Fin K → Fin r → ℝ := fun ω c => ∑ b, P c b * ξ ω b with hg
      have hread : ∀ ω c, ∑ b, P c b * (lam * (∑ l, M j l * P l b) + β * ξ ω b) = lam * M j c + β * g ω c :=
        fun ω c => by
          rw [← hPY j c, hg, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun b _ => by ring
      have hg1 : ∀ c, ∑ ω, w ω * g ω c = 0 := fun c => by
        simp only [hg, Finset.mul_sum]
        rw [Finset.sum_comm]
        have : ∀ b, ∑ ω, w ω * (P c b * ξ ω b) = P c b * ∑ ω, w ω * ξ ω b := fun b => by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun ω _ => by ring
        simp [this, hmean]
      have hg2 : ∀ c, ∑ ω, w ω * g ω c ^ 2 = 1 := fun c => by
        rw [second_moment w ξ 1 hcov fun b => P c b, one_mul]
        simpa [sq] using hP c c
      have hper : ∀ c, ∑ ω, w ω * (lam * M j c + β * g ω c) ^ 2 = lam ^ 2 * M j c ^ 2 + β ^ 2 := fun c => by
        have : ∀ ω, w ω * (lam * M j c + β * g ω c) ^ 2
            = lam ^ 2 * M j c ^ 2 * w ω + 2 * lam * β * M j c * (w ω * g ω c) + β ^ 2 * (w ω * g ω c ^ 2) :=
          fun ω => by ring
        simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, hw, hg1, hg2]
        ring
      calc ∑ ω, w ω * ∑ i ∈ S, (∑ c, E i c * ∑ b, P c b * (lam * (∑ l, M j l * P l b) + β * ξ ω b)) ^ 2
          = ∑ ω, ∑ c ∈ C, w ω * (lam * M j c + β * g ω c) ^ 2 := Finset.sum_congr rfl fun ω _ => by
            rw [hsel, Finset.mul_sum]
            exact Finset.sum_congr rfl fun c _ => by rw [hread]
        _ = ∑ c ∈ C, (lam ^ 2 * M j c ^ 2 + β ^ 2) := by
            rw [Finset.sum_comm]
            exact Finset.sum_congr rfl fun c _ => hper c
        _ = lam ^ 2 * ∑ c ∈ C, M j c ^ 2 + β ^ 2 * C.card := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
            ring
    · intro K w y l hcov
      refine ⟨?_, ?_⟩
      · calc ∑ ω, w ω * ∑ a, (∑ b, Q b a * y ω b) ^ 2 = ∑ a, ∑ ω, w ω * (∑ b, Q b a * y ω b) ^ 2 := by
              simp only [Finset.mul_sum]
              exact Finset.sum_comm
          _ = ∑ a : Fin p, l := Finset.sum_congr rfl fun a _ => by
              rw [second_moment w y l hcov fun b => Q b a]
              have := hQ a a
              simp only [ite_true] at this
              simp [sq, this]
          _ = l * p := by simp [mul_comm]
      · calc ∑ ω, w ω * ∑ b, y ω b ^ 2 = ∑ b, ∑ ω, w ω * (y ω b * y ω b) := by
              simp only [Finset.mul_sum, sq]
              exact Finset.sum_comm
          _ = l * n := by simp [hcov, mul_comm]
  · intro R B blk O
    exact_mod_cast (Finset.card_eq_sum_card_fiberwise fun c _ => Finset.mem_univ (blk c)).symm
  · intro V R dir t
    rw [← Finset.sum_fiberwise Finset.univ dir]
    refine Finset.sum_congr rfl fun c _ => ?_
    have hfib : ∑ τ ∈ Finset.univ.filter (fun τ => dir τ = c),
          t τ ^ 2 / ∑ τ' ∈ Finset.univ.filter (fun τ' => dir τ' = dir τ), t τ' ^ 2
        = (∑ τ ∈ Finset.univ.filter (fun τ => dir τ = c), t τ ^ 2)
          / ∑ τ' ∈ Finset.univ.filter (fun τ' => dir τ' = c), t τ' ^ 2 := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun τ hτ => by rw [(Finset.mem_filter.mp hτ).2]
    rw [hfib]
    by_cases h0 : ∑ τ' ∈ Finset.univ.filter (fun τ' => dir τ' = c), t τ' ^ 2 = 0
    · simp [h0]
    · simp [h0]

theorem router_source_action_scaling_holds : router_source_action_scaling := by
  intro N ξ f ν κ o σ hN
  simp only [rpow_sq_eq hN]
  rw [mul_add, ← Real.rpow_sub hN, ← Real.rpow_sub hN, ← Real.rpow_sub hN, ← Real.rpow_add hN, ← Real.rpow_add hN,
    ← Real.rpow_add hN]
  congr 1 <;> congr 1 <;> ring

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

/-! ### routed_position_mean -/

theorem routed_position_mean_identity_holds : routed_position_mean_identity := by
  intro P T s
  rw [Finset.sum_ite_mem, Finset.univ_inter]
  simp [nsmul_eq_mul, div_mul_eq_mul_div]

theorem routed_position_mean_scaling_holds : routed_position_mean_scaling := by
  intro N m p hN
  rw [← Real.rpow_sub hN]
  congr 1
  ring

/-! ### act_softplus_forward -/

/-- The executed softplus lies between the ideal one at `−|z|` and at `|z|`: below torch's threshold it is the ideal
    one, above it `z` (within `log(1 + e^-|z|) ≤ e^-|z| ≤ 1 < z` and `|z| ≤ log(1 + e^|z|)`). -/
lemma exec_softplus_bounds (z : ℝ) :
    Real.log (1 + Real.exp (-|z|)) ≤ Ops.softplus z ∧ Ops.softplus z ≤ Real.log (1 + Real.exp |z|) := by
  rw [Ops.softplus_real]
  split_ifs with h
  · have hz : |z| = z := abs_of_pos (by linarith)
    refine ⟨?_, ?_⟩
    · have := Real.log_le_sub_one_of_pos (by positivity : (0 : ℝ) < 1 + Real.exp (-|z|))
      have := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg z))
      linarith
    · calc z = Real.log (Real.exp |z|) := by rw [Real.log_exp, hz]
        _ ≤ _ := Real.log_le_log (Real.exp_pos _) (by linarith)
  · exact ⟨softplus_mono (neg_abs_le z), softplus_mono (le_abs_self z)⟩

namespace RoutingProofs

/-- softplus `≤ log 2 + |z|` (`1 + e^z ≤ 2 e^|z|`; above torch's threshold `z ≤ log 2 + |z|`). -/
theorem exec_softplus_le (z : ℝ) : Ops.softplus z ≤ Real.log 2 + |z| := by
  have hl : 0 ≤ Real.log 2 := Real.log_nonneg one_le_two
  rw [Ops.softplus_real]
  split_ifs
  · linarith [le_abs_self z]
  rw [← Real.log_exp |z|, ← Real.log_mul two_ne_zero (Real.exp_pos _).ne']
  refine Real.log_le_log (by positivity) ?_
  have h1 : 1 ≤ Real.exp |z| := Real.one_le_exp (abs_nonneg z)
  have h2 : Real.exp z ≤ Real.exp |z| := Real.exp_le_exp.mpr (le_abs_self z)
  linarith

end RoutingProofs

theorem act_softplus_forward_identity_holds : act_softplus_forward_identity := by
  unfold act_softplus_forward_identity
  have hl : 0 ≤ Real.log 2 := Real.log_nonneg one_le_two
  refine ⟨fun z => ⟨Ops.softplus_pos z, (exec_softplus_bounds z).1, (exec_softplus_bounds z).2, exec_softplus_le z⟩,
    fun n x => ⟨?_, ?_⟩, ?_, ?_⟩
  rotate_left 3
  · intro n M x hn hM
    set s := Real.sqrt (2 * M + 1)
    have hlow : ∀ z : ℝ, z ^ 2 ≤ 2 * M + 1 → Real.log (1 + Real.exp (-s)) ≤ Ops.softplus z := fun z hz =>
      (softplus_mono (neg_le_neg (Real.abs_le_sqrt hz))).trans (exec_softplus_bounds z).1
    refine ⟨half_le_meanSquare_of_meanSquare_le x Ops.softplus M _ hn (sq_nonneg _) hM fun z hz =>
      pow_le_pow_left₀ (softplus_pos (-s)).le (hlow z hz) 2, ?_⟩
    refine half_le_meanSquare_of_meanSquare_le x Ops.sqrtSoftplus M _ hn (softplus_pos (-s)).le hM fun z hz => ?_
    rw [Ops.sqrtSoftplus_real, Real.sq_sqrt (Ops.softplus_pos z).le]
    exact hlow z hz
  · refine (meanSquare_le_mul_add _ x (a := 2) (b := 2 * Real.log 2 ^ 2) (by positivity) fun i => ?_).trans_eq
      (by ring)
    have h0 := (Ops.softplus_pos (x i)).le
    have h1 := exec_softplus_le (x i)
    nlinarith [sq_nonneg (Real.log 2 - |x i|), sq_abs (x i), abs_nonneg (x i)]
  · refine (meanSquare_le_mul_add _ x (a := 1 / 2) (b := Real.log 2 + 1 / 2) (by positivity)
      fun i => ?_).trans_eq (by ring)
    rw [Ops.sqrtSoftplus_real, Real.sq_sqrt (Ops.softplus_pos (x i)).le]
    nlinarith [exec_softplus_le (x i), sq_nonneg (|x i| - 1), sq_abs (x i)]
  intro n R x hn hx
  have hb : ∀ i, Real.log (1 + Real.exp (-R)) ≤ Ops.softplus (x i) ∧
      Ops.softplus (x i) ≤ Real.log (1 + Real.exp R) := fun i =>
    ⟨(softplus_mono (neg_le_neg (hx i))).trans (exec_softplus_bounds (x i)).1,
      (exec_softplus_bounds (x i)).2.trans (softplus_mono (hx i))⟩
  have hlo := fun i => (softplus_pos (-R)).le.trans (hb i).1
  obtain ⟨h1, h2⟩ := avg_bounds hn (fun i => Ops.softplus (x i) ^ 2)
    (L := Real.log (1 + Real.exp (-R)) ^ 2) (U := Real.log (1 + Real.exp R) ^ 2)
    (fun i => ⟨pow_le_pow_left₀ (softplus_pos (-R)).le (hb i).1 2, pow_le_pow_left₀ (hlo i) (hb i).2 2⟩)
  obtain ⟨h3, h4⟩ := avg_bounds hn (fun i => Ops.sqrtSoftplus (x i) ^ 2)
    (L := Real.log (1 + Real.exp (-R))) (U := Real.log (1 + Real.exp R))
    (fun i => by rw [Ops.sqrtSoftplus_real, Real.sq_sqrt (Ops.softplus_pos (x i)).le]; exact hb i)
  exact ⟨h1, h2, h3, h4⟩

theorem act_softplus_forward_scaling_holds : act_softplus_forward_scaling := by
  intro N hN
  simp

/-! ### act_softplus_lipschitz -/

namespace RoutingProofs

/-- log(1 + e^z) = z + log(1 + e^-z). -/
lemma log_one_add_exp_eq (z : ℝ) : Real.log (1 + Real.exp z) = z + Real.log (1 + Real.exp (-z)) := by
  have h : 1 + Real.exp z = Real.exp z * (1 + Real.exp (-z)) := by
    rw [mul_add, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
    ring
  rw [h, Real.log_mul (Real.exp_pos z).ne' (show (0 : ℝ) < 1 + Real.exp (-z) by positivity).ne', Real.log_exp]

/-- The executed softplus lies within [0, τ], τ = log(1 + e^-20), below the ideal one (0 up to the threshold). -/
lemma exec_softplus_gap (z : ℝ) :
    0 ≤ Real.log (1 + Real.exp z) - Ops.softplus z ∧
      Real.log (1 + Real.exp z) - Ops.softplus z ≤ Real.log (1 + Real.exp (-20)) := by
  rw [Ops.softplus_real]
  split_ifs with h
  · rw [log_one_add_exp_eq z, add_sub_cancel_left]
    exact ⟨(softplus_pos (-z)).le, softplus_mono (by linarith)⟩
  · rw [sub_self]
    exact ⟨le_rfl, (softplus_pos (-20)).le⟩

/-- The executed √softplus lies within [0, τ / (2 √20)] below the ideal one: above 20,
    √L − √z = (L − z) / (√L + √z) with √L, √z ≥ √20. -/
lemma exec_sqrt_softplus_gap (z : ℝ) :
    0 ≤ Real.sqrt (Real.log (1 + Real.exp z)) - Ops.sqrtSoftplus z ∧
      Real.sqrt (Real.log (1 + Real.exp z)) - Ops.sqrtSoftplus z
        ≤ Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20) := by
  have hτ := (softplus_pos (-20)).le
  have h20 : 0 < Real.sqrt 20 := Real.sqrt_pos.mpr (by norm_num)
  rw [Ops.sqrtSoftplus_real, Ops.softplus_real]
  split_ifs with h
  · obtain ⟨g0, g1⟩ := exec_softplus_gap z
    rw [Ops.softplus_real, ite_eq_left h] at g0 g1
    set L := Real.log (1 + Real.exp z)
    have hs : Real.sqrt z ≤ Real.sqrt L := Real.sqrt_le_sqrt (by linarith)
    have ht : Real.sqrt 20 ≤ Real.sqrt z := Real.sqrt_le_sqrt h.le
    have hL := Real.sq_sqrt (show 0 ≤ L by linarith)
    have hz := Real.sq_sqrt (show 0 ≤ z by linarith)
    refine ⟨by linarith, ?_⟩
    rw [le_div_iff₀ (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left (show 2 * Real.sqrt 20 ≤ Real.sqrt L + Real.sqrt z by linarith)
      (show 0 ≤ Real.sqrt L - Real.sqrt z by linarith)]
  · rw [sub_self]
    exact ⟨le_rfl, by positivity⟩

/-- A function within [0, τ] below a c-Lipschitz one moves by at most c |a − b| + τ. -/
lemma abs_sub_le_of_gap {F f : ℝ → ℝ} {c τ : ℝ} (hF : ∀ a b, |F a - F b| ≤ c * |a - b|)
    (hg : ∀ z, 0 ≤ F z - f z ∧ F z - f z ≤ τ) (a b : ℝ) : |f a - f b| ≤ c * |a - b| + τ := by
  have h1 := hF a b
  obtain ⟨ha0, ha1⟩ := hg a
  obtain ⟨hb0, hb1⟩ := hg b
  have h2 : |(F a - f a) - (F b - f b)| ≤ τ := abs_sub_le_iff.mpr ⟨by linarith, by linarith⟩
  calc |f a - f b| = |(F a - F b) - ((F a - f a) - (F b - f b))| := by ring_nf
    _ ≤ |F a - F b| + |(F a - f a) - (F b - f b)| := abs_sub _ _
    _ ≤ c * |a - b| + τ := add_le_add h1 h2

/-- |Δ| ≤ c |d| + τ gives Δ² ≤ 2 c² d² + 2 τ². -/
lemma sq_le_of_abs_le_add {Δ d c τ : ℝ} (h : |Δ| ≤ c * |d| + τ) :
    Δ ^ 2 ≤ 2 * c ^ 2 * d ^ 2 + 2 * τ ^ 2 := by
  have := pow_le_pow_left₀ (abs_nonneg Δ) h 2
  rw [sq_abs] at this
  nlinarith [sq_nonneg (c * |d| - τ), sq_abs d, abs_nonneg d]

lemma ideal_softplus_lipschitz (a b : ℝ) :
    |Real.log (1 + Real.exp a) - Real.log (1 + Real.exp b)| ≤ 1 * |a - b| :=
  abs_sub_le_of_deriv hasDerivAt_softplus (fun y => by
    rw [abs_of_pos (sigma_pos y)]; exact sigma_le_one y) a b

lemma ideal_sqrt_softplus_lipschitz (a b : ℝ) :
    |Real.sqrt (Real.log (1 + Real.exp a)) - Real.sqrt (Real.log (1 + Real.exp b))| ≤ 1 / 2 * |a - b| :=
  abs_sub_le_of_deriv hasDerivAt_sqrt_softplus (fun y => by
    rw [abs_of_pos (sqrt_deriv_pos y)]; exact sqrt_deriv_le y) a b

/-- On one side of the threshold the executed softplus and √softplus are 1- and 1/2-Lipschitz: below it they are the
    ideal ones, above it z and √z (√a + √b ≥ 2). -/
lemma exec_softplus_same_side {a b : ℝ} (h : a ≤ 20 ↔ b ≤ 20) :
    |Ops.softplus a - Ops.softplus b| ≤ 1 * |a - b| ∧
      |Ops.sqrtSoftplus a - Ops.sqrtSoftplus b| ≤ 1 / 2 * |a - b| := by
  simp only [Ops.sqrtSoftplus_real, Ops.softplus_real]
  by_cases ha : a ≤ 20
  · rw [ite_eq_right (not_lt.mpr ha), ite_eq_right (not_lt.mpr (h.mp ha))]
    exact ⟨ideal_softplus_lipschitz a b, ideal_sqrt_softplus_lipschitz a b⟩
  · have hb : 20 < b := not_le.mp (fun hb => ha (h.mpr hb))
    have ha' : 20 < a := not_le.mp ha
    rw [ite_eq_left ha', ite_eq_left hb, one_mul]
    refine ⟨le_rfl, ?_⟩
    have hsa : 1 ≤ Real.sqrt a := Real.one_le_sqrt.mpr (by linarith)
    have hsb : 1 ≤ Real.sqrt b := Real.one_le_sqrt.mpr (by linarith)
    have e : a - b = (Real.sqrt a - Real.sqrt b) * (Real.sqrt a + Real.sqrt b) := by
      linear_combination Real.sq_sqrt (show 0 ≤ b by linarith) - Real.sq_sqrt (show 0 ≤ a by linarith)
    rw [e, abs_mul, abs_of_pos (by linarith : 0 < Real.sqrt a + Real.sqrt b)]
    nlinarith [abs_nonneg (Real.sqrt a - Real.sqrt b)]

/-- A straddling entry moves by at most c |d| + τ, one on one side by at most c |d|: in mean square,
    ms Δ ≤ 2 c² ms d + 2 τ² ms s, with s the straddle indicator. -/
lemma meanSquare_le_straddle {n : ℕ} (x d : Fin n → ℝ) {f : ℝ → ℝ} {c τ : ℝ}
    (hgap : ∀ a b, |f a - f b| ≤ c * |a - b| + τ) (hside : ∀ {a b : ℝ}, (a ≤ 20 ↔ b ≤ 20) → |f a - f b| ≤ c * |a - b|) :
    Ops.meanSquare n (fun i => f (x i + d i) - f (x i))
      ≤ 2 * c ^ 2 * Ops.meanSquare n d +
        2 * τ ^ 2 * Ops.meanSquare n (fun i => if (x i ≤ 20 ↔ x i + d i ≤ 20) then (0 : ℝ) else 1) := by
  simp only [Ops.meanSquare_eq]
  rw [mul_div_assoc', mul_div_assoc', ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have e : x i + d i - x i = d i := by ring
  by_cases h : (x i ≤ 20 ↔ x i + d i ≤ 20)
  · rw [ite_eq_left h]
    have := pow_le_pow_left₀ (abs_nonneg _) ((hside h.symm).trans_eq (by rw [e])) 2
    rw [sq_abs, mul_pow, sq_abs] at this
    nlinarith [mul_nonneg (sq_nonneg c) (sq_nonneg (d i))]
  · rw [ite_eq_right h]
    have := sq_le_of_abs_le_add ((hgap (x i + d i) (x i)).trans_eq (by rw [e]))
    linarith

end RoutingProofs

theorem act_softplus_lipschitz_identity_holds : act_softplus_lipschitz_identity := by
  have hτ := (softplus_pos (-20)).le
  have hτs : 0 ≤ Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20) := by positivity
  have e1 := abs_sub_le_of_gap ideal_softplus_lipschitz exec_softplus_gap
  have e2 := abs_sub_le_of_gap ideal_sqrt_softplus_lipschitz exec_sqrt_softplus_gap
  refine ⟨⟨?_, fun z hz => by rw [Ops.softplus_real, ite_eq_left hz]⟩,
    fun a b => ⟨by simpa using e1 a b, e2 a b⟩, fun n x d => ⟨?_, ?_⟩, fun n x d => ⟨?_, ?_⟩⟩
  · rw [Ops.softplus_real, ite_eq_right (lt_irrefl _), log_one_add_exp_eq]
  · refine meanSquare_le_mul_add _ d (by positivity) fun i => ?_
    have := sq_le_of_abs_le_add ((e1 (x i + d i) (x i)).trans_eq (by rw [add_sub_cancel_left]))
    linarith
  · exact meanSquare_le_mul_add _ d (by positivity) fun i =>
      sq_le_of_abs_le_add ((e2 (x i + d i) (x i)).trans_eq (by rw [add_sub_cancel_left]))
  · simpa using meanSquare_le_straddle x d (by simpa using e1)
      fun h => (exec_softplus_same_side h).1
  · exact meanSquare_le_straddle x d e2 fun h => (exec_softplus_same_side h).2

theorem act_softplus_lipschitz_scaling_holds : act_softplus_lipschitz_scaling := by
  intro N δ K n x d _ hd hs
  obtain ⟨h1, h2⟩ := act_softplus_lipschitz_identity_holds.2.2.2 n x d
  rw [one_mul, ← hd]
  have hτ := sq_nonneg (Real.log (1 + Real.exp (-20)))
  have hτs := sq_nonneg (Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20))
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left hs hτ]
  · nlinarith [mul_le_mul_of_nonneg_left hs hτs]

/-! ### act_softplus_backward -/

namespace RoutingProofs

lemma softplusVjp_eq (dy x : ℝ) : Ops.softplusVjp dy x = dy * Ops.softplusVjp 1 x := by
  simp only [Ops.softplusVjp_real]
  split_ifs <;> ring

/-- On the log1p branch the factor is the sigmoid: e^x / (e^x + 1) = 1 / (1 + e^-x). -/
lemma softplusVjp_one_le (x : ℝ) (h : ¬ 20 < x) : Ops.softplusVjp 1 x = 1 / (1 + Real.exp (-x)) := by
  rw [Ops.softplusVjp_real, ite_eq_right h, sigma_eq, one_mul, add_comm]

lemma abs_softplusVjp_le (dy x : ℝ) : |Ops.softplusVjp dy x| ≤ |dy| := by
  rw [softplusVjp_eq, abs_mul]
  by_cases h : 20 < x
  · rw [Ops.softplusVjp_real, ite_eq_left h, abs_one, mul_one]
  · rw [softplusVjp_one_le x h, abs_of_pos (sigma_pos x)]
    exact mul_le_of_le_one_right (abs_nonneg dy) (sigma_le_one x)

lemma abs_sqrtSoftplusVjp_le (dy x : ℝ) : |Ops.sqrtSoftplusVjp dy x| ≤ |dy| / 2 := by
  rw [Ops.sqrtSoftplusVjp_real, softplusVjp_eq, abs_mul, abs_div, abs_mul, abs_two,
    abs_of_pos (Real.sqrt_pos.mpr (Ops.softplus_pos x))]
  by_cases h : 20 < x
  · rw [Ops.softplusVjp_real, ite_eq_left h, abs_one, mul_one, Ops.softplus_real, ite_eq_left h]
    have : 1 ≤ Real.sqrt x := Real.one_le_sqrt.mpr (by linarith)
    exact div_le_div_of_nonneg_left (abs_nonneg dy) (by norm_num) (by linarith)
  · rw [softplusVjp_one_le x h, abs_of_pos (sigma_pos x), Ops.softplus_real, ite_eq_right h]
    have hq := sqrt_deriv_le x
    have hs := Real.sqrt_pos.mpr (softplus_pos x)
    calc |dy| / (2 * Real.sqrt (Real.log (1 + Real.exp x))) * (1 / (1 + Real.exp (-x)))
        = |dy| * (1 / (1 + Real.exp (-x)) / (2 * Real.sqrt (Real.log (1 + Real.exp x)))) := by ring
      _ ≤ |dy| * (1 / 2) := mul_le_mul_of_nonneg_left hq (abs_nonneg dy)
      _ = |dy| / 2 := by ring

/-- Off the threshold the executed softplus has derivative `softplusVjp 1 x` (sigmoid below, 1 above). -/
lemma hasDerivAt_exec_softplus {x : ℝ} (hx : x ≠ 20) :
    HasDerivAt (fun t => Ops.softplus t) (Ops.softplusVjp 1 x) x := by
  rcases lt_or_gt_of_ne hx with h | h
  · rw [softplusVjp_one_le x (by linarith)]
    refine (hasDerivAt_softplus x).congr_of_eventuallyEq ?_
    filter_upwards [Iio_mem_nhds h] with t ht
    rw [Ops.softplus_real, ite_eq_right (show ¬ 20 < t by simp at ht; linarith)]
  · rw [Ops.softplusVjp_real, ite_eq_left h]
    refine (hasDerivAt_id x).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds h] with t ht
    rw [Ops.softplus_real, ite_eq_left (show 20 < t from ht)]
    rfl

end RoutingProofs

theorem act_softplus_backward_identity_holds : act_softplus_backward_identity := by
  refine ⟨fun x hx => ⟨hasDerivAt_exec_softplus hx, ?_⟩,
    fun dy x => ⟨abs_softplusVjp_le dy x, abs_sqrtSoftplusVjp_le dy x⟩, fun n dy x => ⟨?_, ?_⟩⟩
  · have h := (hasDerivAt_exec_softplus hx).sqrt (Ops.softplus_pos x).ne'
    rw [Ops.sqrtSoftplusVjp_real, softplusVjp_eq]
    convert h using 1
    · funext t; exact Ops.sqrtSoftplus_real t
    · ring
  · exact (meanSquare_le_mul _ dy (1 ^ 2) fun i => abs_sub_sq_le
      ((abs_softplusVjp_le (dy i) (x i)).trans_eq (one_mul _).symm)).trans_eq (by rw [one_pow, one_mul])
  · exact meanSquare_le_mul _ dy _ fun i => abs_sub_sq_le
      ((abs_sqrtSoftplusVjp_le (dy i) (x i)).trans_eq (by ring))

theorem act_softplus_backward_scaling_holds : act_softplus_backward_scaling := by
  intro N γ hN
  simp only [rpow_sq_eq hN]
  congr 2; ring

end TensorEngine
