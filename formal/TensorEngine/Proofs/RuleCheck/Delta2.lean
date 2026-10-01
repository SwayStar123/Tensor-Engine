/- Soundness of the model's delta rules, continued: the norm (relative change, saturating) and the linear map's
   shared channel. -/
import TensorEngine.Proofs.RuleCheck.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem upper_of_le_mul {q q1 q2 : ℝ → ℝ} {e1 e2 : Exp} (h1 : Upper A r q1 e1) (h2 : Upper A r q2 e2)
    (h01 : Nonneg q1) (h0 : Nonneg q2) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (q1 N * q2 N)) : Upper A r q (e1.add e2) := by
  obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const h1
  obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const h2
  refine ⟨max K 0 * (C1 * C2), fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hp : q1 N * q2 N ≤ (C1 * N ^ (2 * val A r e1)) * (C2 * N ^ (2 * val A r e2)) :=
    mul_le_mul (hC1 N hN) (hC2 N hN) (h0 N hN) (mul_nonneg hC10 (Real.rpow_nonneg hN0.le _))
  have hp0 : 0 ≤ (C1 * N ^ (2 * val A r e1)) * (C2 * N ^ (2 * val A r e2)) :=
    mul_nonneg (mul_nonneg hC10 (Real.rpow_nonneg hN0.le _)) (mul_nonneg hC20 (Real.rpow_nonneg hN0.le _))
  calc q N ≤ K * (q1 N * q2 N) := h N hN
    _ ≤ max K 0 * ((C1 * N ^ (2 * val A r e1)) * (C2 * N ^ (2 * val A r e2))) := by
        exact (mul_le_mul_of_nonneg_right (le_max_left _ _) (mul_nonneg (h01 N hN) (h0 N hN))).trans
          (mul_le_mul_of_nonneg_left hp (le_max_right _ _))
    _ = _ := by rw [val_add, mul_add, Real.rpow_add hN0]; ring

/-- The relative change of a norm's output: g |dx| / |x| (`hrel1`, with a LOWER bound on the input `hx`) has the scale
    gain + dx - x. -/
theorem upper_relative {qrel qg qdx qx : ℝ → ℝ} {σ d xe : Exp} (hg : Upper A r qg σ) (hdx : Upper A r qdx d)
    (hx : Lower A r qx xe) (h0 : Nonneg qg ∧ Nonneg qdx ∧ Nonneg qrel) (K1 : ℝ)
    (hrel1 : ∀ N : ℝ, 1 ≤ N → qrel N * qx N ≤ K1 * (qg N * qdx N)) :
    Upper A r qrel ((((one.add σ).add one).add d).sub xe) := by
  obtain ⟨c, hc0, hcx⟩ := hx
  have hq := upper_of_le_mul hg hdx h0.1 h0.2.1 (K1 / c) (q := fun N => qrel N * N ^ (2 * val A r xe)) (fun N hN => by
    have h1 := hrel1 N hN
    have h2 : c * N ^ (2 * val A r xe) ≤ qx N := hcx N hN
    have : qrel N * (c * N ^ (2 * val A r xe)) ≤ K1 * (qg N * qdx N) :=
      (mul_le_mul_of_nonneg_left h2 (h0.2.2 N hN)).trans h1
    rw [show K1 / c * (qg N * qdx N) = K1 * (qg N * qdx N) / c by ring, le_div_iff₀ hc0]
    linarith)
  obtain ⟨C, hC⟩ := hq
  refine ⟨C, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hpow : 0 < N ^ (2 * val A r xe) := Real.rpow_pos_of_pos hN0 _
  have := hC N hN
  simp only at this
  have hv : val A r ((((one.add σ).add one).add d).sub xe) = val A r (σ.add d) - val A r xe := by simp
  rw [hv, show 2 * (val A r (σ.add d) - val A r xe) = 2 * val A r (σ.add d) - 2 * val A r xe by ring,
    Real.rpow_sub hN0, mul_div_assoc', le_div_iff₀ hpow]
  exact this

/-- `delta` of an RMS norm with a gain, for a present input change: the rule's term is the relative change
    gain + dx - x when it is below the saturated bound `gain` on every axis, else `gain` (a rotation saturates); plus
    the gain's own step mu. The quantities: qrel the output change from the input change, with qrel · qx ≤ K1 qg qdx
    (g |dx| / |x|: the relative change, which needs a LOWER bound on the input, `hx`, the exact scale `ctx.exact`) and
    qrel ≤ K2 qg (saturation); qmu the gain step's contribution. Both branches are sound for every ray. -/
theorem delta_norm_rms_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind ≠ "l2")
    (x : Exp) (xr : List Exp) (d : Exp) (dr : List (Option Exp)) (σ : Exp) (mu gr : Option Exp) (ctx : Ctx)
    (xe : Exp) (hxe : ctx.exact = some xe) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (some d :: dr) (some ⟨some σ, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (qdy qrel qmu qg qdx qx : ℝ → ℝ) (hg : Upper A r qg σ) (hdx : Upper A r qdx d) (hx : Lower A r qx xe)
    (hmu : OptScale A r qmu mu) (h0 : Nonneg qg ∧ Nonneg qdx ∧ Nonneg qrel ∧ Nonneg qmu) (K1 K2 : ℝ)
    (hrel1 : ∀ N : ℝ, 1 ≤ N → qrel N * qx N ≤ K1 * (qg N * qdx N)) (hrel2 : ∀ N : ℝ, 1 ≤ N → qrel N ≤ K2 * qg N)
    (hid : ∀ N : ℝ, 1 ≤ N → qdy N ≤ qrel N + qmu N) : UpperSum A r qdy ts := by
  simp [delta, hk, hl, hxe, nth, need, normOutput, l2Shift, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT,
    keep] at h
  -- the change term: either branch of the rule
  have hrel : Upper A r qrel (if ((((one.add σ).add one).add d).sub xe).le ((one.add σ).add one) = true
      then ((((one.add σ).add one).add d).sub xe) else ((one.add σ).add one)) := by
    split_ifs
    · exact upper_relative hg hdx hx ⟨h0.1, h0.2.1, h0.2.2.1⟩ K1 hrel1
    · exact upper_of_val_eq (upper_of_single hg K2 hrel2 h0.1) (by simp)
  generalize (if ((((one.add σ).add one).add d).sub xe).le ((one.add σ).add one) = true
      then ((((one.add σ).add one).add d).sub xe) else ((one.add σ).add one)) = ch at hrel h
  cases mu with
  | none =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨C, hC⟩ := hrel
    refine ⟨C, fun N hN => ?_⟩
    have := hmu N hN
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    linarith [hid N hN, hC N hN]
  | some m =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    have hm : Upper A r qmu m := hmu
    obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const hrel
    obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const hm
    refine ⟨C1 + C2, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    have p1 := Real.rpow_nonneg hN0.le (2 * val A r ch)
    have p2 := Real.rpow_nonneg hN0.le (2 * val A r m)
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    nlinarith [hid N hN, hC1 N hN, hC2 N hN]

end TensorEngine.Rules
