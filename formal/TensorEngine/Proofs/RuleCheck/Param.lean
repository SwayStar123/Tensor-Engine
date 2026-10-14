/- Soundness of the model's `param_activation` (`rules.param_activation`): the gradient of an effective parameter has
   entries (output gradient) × (this activation), so the parameter gradient's quantity has the scale g + the rule's
   exponent. -/
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Model

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A matrix weight's gradient: dW_ij = k g_i x_j, so its mean square is ≤ K qg qx kk. -/
theorem param_activation_linear_sound (op : OpInfo) (hk : op.kind = "linear" ∨ op.kind = "grouped")
    (a : Assumptions) (x k g : Exp)
    (xr : List Exp) (s : Effects) (m : Exp) (s' : Effects) (h : (paramActivation op (x :: xr) a k).run s = .ok (m, s'))
    (q qg qx kk : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (hkk : Upper A r kk k)
    (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg kk) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * qx N * kk N)) :
    Upper A r q (g.add m) := by
  rcases hk with hk | hk <;> simp [paramActivation, hk, nth] at h
  all_goals obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  all_goals exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg hx h0.1 h0.2.1) hkk (nonneg_mul h0.1 h0.2.1) h0.2.2) K
    hid (nonneg_mul (nonneg_mul h0.1 h0.2.1) h0.2.2)) (by simp; ring)

/-- A short convolution tap's gradient is the output gradient times the corresponding input-window entry. -/
theorem param_activation_shortconv_sound (op : OpInfo) (hk : op.kind = "shortconv") (pn : String)
    (hp : op.paramName = some pn) (a : Assumptions) (x : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (h : (paramActivation op (x :: xr) a f).run s = .ok (m, s'))
    (q qg qx : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (h0 : Nonneg qg ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * qx N)) : Upper A r q (g.add m) := by
  simp [paramActivation, hk, hp, nth, need] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact upper_of_val_eq (upper_of_single (upper_mul hg hx h0.1 h0.2) K hid (nonneg_mul h0.1 h0.2)) (by simp)

/-- The coherent ("training") or independent ("init") count factor of a broadcast parameter's gradient
    (claims.BROADCAST_BACKWARD_SUM / GAIN_PARAM_GRADIENT: K² m² + K s²; at init the common part m is taken absent). -/
noncomputable def countFactor (a : Assumptions) (n : ℝ → ℝ) (N : ℝ) : ℝ :=
  if a.gradientScale = "training" then n N ^ 2 else n N

/-- A bias broadcast over n = N^copies copies: its gradient sums the copies (claims.BROADCAST_BACKWARD_SUM). -/
theorem param_activation_bias_sound (op : OpInfo) (hk : op.kind = "bias") (pn : String)
    (hp : op.paramName = some pn) (a : Assumptions) (xs : List Exp) (g : Exp) (f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (h : (paramActivation op xs a f).run s = .ok (m, s')) (q qg n : ℝ → ℝ) (hg : Upper A r qg g)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (h0 : Nonneg qg) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * countFactor a n N)) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  by_cases htr : a.gradientScale = "training"
  · simp [paramActivation, hk, hp, htr, nth, need, pick, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_val_eq (upper_of_single (upper_mul hg (upper_count hn) h0 (fun N _ => sq_nonneg _)) K
      (fun N hN => by simpa [countFactor, htr] using hid N hN) (nonneg_mul h0 (fun N _ => sq_nonneg _))) (by simp)
  · simp [paramActivation, hk, hp, htr, nth, need, pick, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_val_eq (upper_of_single (upper_mul hg (upper_count_half hn) h0 nn) K
      (fun N hN => by simpa [countFactor, htr] using hid N hN) (nonneg_mul h0 nn)) (by simp)

/-- A gain broadcast over n copies: its gradient Σ_c dy_c x_c (claims.GAIN_PARAM_GRADIENT), x the gain's input. -/
theorem param_activation_gain_sound (op : OpInfo) (hk : op.kind = "gain") (pn : String) (hp : op.paramName = some pn)
    (a : Assumptions) (x : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp) (s' : Effects)
    (h : (paramActivation op (x :: xr) a f).run s = .ok (m, s'))
    (q qg qx n : ℝ → ℝ) (hg : Upper A r qg g) (hqx : Upper A r qx x)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (h0 : Nonneg qg ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * countFactor a n N * qx N)) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  by_cases htr : a.gradientScale = "training" <;>
  simp [paramActivation, hk, hp, htr, nth, need, pick, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT] at h <;>
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  all_goals first
    | exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg (upper_count hn) h0.1 nn2) hqx
        (nonneg_mul h0.1 nn2) h0.2) K (fun N hN => by simpa [countFactor, htr] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nn2) h0.2)) (by simp; ring)
    | exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg (upper_count_half hn) h0.1 nn) hqx
        (nonneg_mul h0.1 nn) h0.2) K (fun N hN => by simpa [countFactor, htr] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nn) h0.2)) (by simp; ring)

/-- A norm's gain broadcast over n copies: its gradient Σ_c dy_c x̂_c (claims.GAIN_PARAM_GRADIENT), x̂ the normalised
    input (the model's l2 shift: unit for RMS, D^-1/2 for unit-L2; `hl2`). -/
theorem param_activation_norm_sound (op : OpInfo) (hk : op.kind = "norm") (pn : String) (hp : op.paramName = some pn)
    (a : Assumptions) (xact : Exp) (hl2 : l2Shift op = pure xact) (xs : List Exp) (g f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (h : (paramActivation op xs a f).run s = .ok (m, s'))
    (q qg qx n : ℝ → ℝ) (hg : Upper A r qg g) (hqx : Upper A r qx xact)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (h0 : Nonneg qg ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * countFactor a n N * qx N)) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  by_cases htr : a.gradientScale = "training" <;>
  simp [paramActivation, hk, hp, htr, hl2, nth, need, pick, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT] at h <;>
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  all_goals first
    | exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg (upper_count hn) h0.1 nn2) hqx
        (nonneg_mul h0.1 nn2) h0.2) K (fun N hN => by simpa [countFactor, htr] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nn2) h0.2)) (by simp; ring)
    | exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg (upper_count_half hn) h0.1 nn) hqx
        (nonneg_mul h0.1 nn) h0.2) K (fun N hN => by simpa [countFactor, htr] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nn) h0.2)) (by simp; ring)

/-- A lerp weight or a normalised residual's step: its gradient is the residual factor times Σ_c dy_c (b_c - a_c)
    (the factor is one for lerp; claims.GAIN_PARAM_GRADIENT with x = max(a, b): ms(b - a) ≤ 2 (ms a + ms b)). -/
theorem param_activation_lerp_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo)
    (hk : op.kind = "lerp" ∨ op.kind = "residual") (pn : String) (hp : op.paramName = some pn) (a : Assumptions)
    (x y : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp) (s' : Effects)
    (h : (paramActivation op (x :: y :: xr) a f).run s = .ok (m, s')) (q qg qa qb qf n : ℝ → ℝ)
    (hg : Upper A r qg g) (ha : Upper A r qa x) (hb : Upper A r qb y) (hf : Upper A r qf f)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut))
    (h0 : Nonneg qg ∧ Nonneg qa ∧ Nonneg qb ∧ Nonneg qf) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * countFactor a n N * (qa N + qb N) *
      if op.kind = "residual" then qf N else 1)) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  have hab : Upper A r (fun N => qa N + qb N) (x.max y) := upper_max2 hr ha hb (fun N _ => le_refl _)
  have nab : Nonneg (fun N => qa N + qb N) := fun N hN => add_nonneg (h0.2.1 N hN) (h0.2.2.1 N hN)
  by_cases htr : a.gradientScale = "training" <;>
  rcases hk with hk | hk <;>
  simp [paramActivation, hk, hp, htr, nth, need, pick, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT] at h <;>
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  all_goals first
    | exact upper_of_val_eq (upper_of_single (upper_mul
        (upper_mul (upper_mul hg (upper_count hn) h0.1 nn2) hab (nonneg_mul h0.1 nn2) nab) hf
          (nonneg_mul (nonneg_mul h0.1 nn2) nab) h0.2.2.2) K
        (fun N hN => by simpa [countFactor, htr, hk, mul_assoc] using hid N hN)
        (nonneg_mul (nonneg_mul (nonneg_mul h0.1 nn2) nab) h0.2.2.2)) (by simp; ring)
    | exact upper_of_val_eq (upper_of_single (upper_mul
        (upper_mul (upper_mul hg (upper_count_half hn) h0.1 nn) hab (nonneg_mul h0.1 nn) nab) hf
          (nonneg_mul (nonneg_mul h0.1 nn) nab) h0.2.2.2) K
        (fun N hN => by simpa [countFactor, htr, hk, mul_assoc] using hid N hN)
        (nonneg_mul (nonneg_mul (nonneg_mul h0.1 nn) nab) h0.2.2.2)) (by simp; ring)
    | exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg (upper_count hn) h0.1 nn2) hab
        (nonneg_mul h0.1 nn2) nab) K (fun N hN => by simpa [countFactor, htr, hk] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nn2) nab)) (by simp; ring)
    | exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hg (upper_count_half hn) h0.1 nn) hab
        (nonneg_mul h0.1 nn) nab) K (fun N hN => by simpa [countFactor, htr, hk] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nn) nab)) (by simp; ring)

end TensorEngine.Rules
