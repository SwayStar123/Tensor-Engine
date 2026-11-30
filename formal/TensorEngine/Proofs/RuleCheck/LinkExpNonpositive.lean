/- Per-op hypotheses for exp read on a nonpositive input (`assumptions.nonpositive_input`, the act rule's flagged
   arm), from claims.ACT_EXP_NONPOSITIVE_FORWARD / _CHANGE / _BACKWARD applied to every entry: the input (and its
   changed value) nonpositive at every point, a.e.-measurable, the change and the output gradient square-integrable. -/
import TensorEngine.Proofs.RuleCheck.LinkExpSubgaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- exp on a nonpositive input, from claims.ACT_EXP_NONPOSITIVE_FORWARD's upper bound: exp z ≤ 1 on z ≤ 0, so every
    entry has E exp(x)² ≤ 1 and ms(exp x) ≤ 1 ≤ ms x + 1 in expectation. -/
theorem fwdHyp_act_exp_nonpositive_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hm : ∀ N : ℝ, 1 ≤ N → ∀ i, AEMeasurable fun ω => X N ω i)
    (hx : ∀ N : ℝ, 1 ≤ N → ∀ i ω, X N ω i ≤ 0) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => actFn op.fn (X N ω i)) :=
  FwdHypPrim.actRange hk (Or.inl hf) (EQ_nonneg n X) 1 (fun N hN => by
    simp only [hf, actFn, actOp, Option.getD_some]
    have hb : ∀ i ω, Ops.Scalar.exp (X N ω i) ^ 2 ≤ 1 := fun i ω => by
      rw [Ops.exp_real]
      have h0 := Real.exp_pos (X N ω i)
      have h1 := exp_le_one_of_nonpos (hx N hN i ω)
      nlinarith
    have hsq : ∀ i, Integrable fun ω => Ops.Scalar.exp (X N ω i) ^ 2 := fun i =>
      (integrable_const (1 : ℝ)).mono' ((((hm N hN i).const_mul 2).exp.congr (ae_of_all _ fun ω =>
        (exp_sq_eq _).symm)).aestronglyMeasurable) (ae_of_all _ fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          exact hb i ω)
    have hle : EQ Ω n (fun N ω i => Ops.Scalar.exp (X N ω i)) N ≤ 1 := by
      rw [EQ_eq_sum' n _ N hsq]
      rcases Nat.eq_zero_or_pos (n N) with h0 | h0
      · simp only [h0, Nat.cast_zero, div_zero]
        positivity
      · rw [div_le_iff₀ (by exact_mod_cast h0)]
        calc ∑ i, ∫ ω, Ops.Scalar.exp (X N ω i) ^ 2 ≤ ∑ _i : Fin (n N), (1 : ℝ) :=
              Finset.sum_le_sum fun i _ => (integral_mono (hsq i) (integrable_const 1) (hb i)).trans (by simp)
          _ = 1 * n N := by simp
    linarith [EQ_nonneg n X N hN])

/-- exp on a nonpositive input, from claims.ACT_EXP_NONPOSITIVE_CHANGE's upper bound: exp is 1-Lipschitz on
    (-inf, 0], so in each channel, every entry and its changed value nonpositive: E (exp(x + d) - exp x)² ≤ E d². -/
theorem deltaHyp_act_exp_nonpositive_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hXm : ∀ N : ℝ, 1 ≤ N → ∀ i, AEMeasurable fun ω => X N ω i)
    (hDm : ∀ c (N : ℝ), 1 ≤ N → ∀ i, AEMeasurable fun ω => DX c N ω i)
    (hD2 : ∀ c (N : ℝ), 1 ≤ N → ∀ i, Integrable fun ω => DX c N ω i ^ 2)
    (hx : ∀ c (N : ℝ), 1 ≤ N → ∀ i ω, X N ω i ≤ 0 ∧ X N ω i + DX c N ω i ≤ 0) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) 1 (fun c N hN => by
    simp only [chq_CQ, hf, actFn, actOp, Option.getD_some]
    have hb : ∀ i ω, (Ops.Scalar.exp (X N ω i + DX c N ω i) - Ops.Scalar.exp (X N ω i)) ^ 2 ≤ DX c N ω i ^ 2 :=
      fun i ω => by
        have h := abs_exp_sub_exp_le_of_nonpos (hx c N hN i ω).2 (hx c N hN i ω).1
        rw [add_sub_cancel_left] at h
        simpa only [Ops.exp_real, sq_abs] using pow_le_pow_left₀ (abs_nonneg _) h 2
    have hmeas : ∀ i, AEMeasurable fun ω => (Ops.Scalar.exp (X N ω i + DX c N ω i) - Ops.Scalar.exp (X N ω i)) ^ 2 :=
      fun i => by
        simp only [Ops.exp_real]
        exact ((((hXm N hN i).add (hDm c N hN i)).exp).sub (hXm N hN i).exp).pow_const 2
    exact EQ_le_of_entries n _ (DX c) N 1
      (fun i => (hD2 c N hN i).mono' (hmeas i).aestronglyMeasurable (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact hb i ω))
      (hD2 c N hN) (fun i => by
        rw [one_mul]
        exact integral_mono_of_nonneg (ae_of_all _ fun ω => sq_nonneg _) (hD2 c N hN i) (ae_of_all _ (hb i))))

/-- exp on a nonpositive input, from claims.ACT_EXP_NONPOSITIVE_BACKWARD's upper bound: its executed backward map
    `Ops.expVjp` is dy exp x with exp x ≤ 1 on x ≤ 0, so every entry has E expVjp(g, x)² ≤ E g². -/
theorem bwdHyp_act_exp_nonpositive_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp} (n : ℝ → ℕ)
    (X Gy : ∀ N, Ω N → Fin (n N) → ℝ)
    (hm : ∀ N : ℝ, 1 ≤ N → ∀ i, AEMeasurable fun ω => X N ω i)
    (hG : ∀ N : ℝ, 1 ≤ N → ∀ i, MemLp (fun ω => Gy N ω i) 2)
    (hx : ∀ N : ℝ, 1 ≤ N → ∀ i ω, X N ω i ≤ 0) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n fun N ω i => Ops.expVjp (Gy N ω i) (X N ω i)] :=
  BwdHyp.passthrough (Or.inr (Or.inl hk)) (EQ_nonneg n Gy) 1 (fun N hN => by
    have hb : ∀ i ω, Ops.expVjp (Gy N ω i) (X N ω i) ^ 2 ≤ Gy N ω i ^ 2 := fun i ω => by
      rw [Ops.expVjp_real, mul_pow]
      have h0 := Real.exp_pos (X N ω i)
      have h1 := exp_le_one_of_nonpos (hx N hN i ω)
      have h2 : Real.exp (X N ω i) ^ 2 ≤ 1 := by nlinarith
      nlinarith [sq_nonneg (Gy N ω i)]
    have hmeas : ∀ i, AEMeasurable fun ω => Ops.expVjp (Gy N ω i) (X N ω i) ^ 2 := fun i => by
      simp only [Ops.expVjp_real]
      exact (((hG N hN i).aestronglyMeasurable.aemeasurable).mul (hm N hN i).exp).pow_const 2
    have hG2 := fun i => (hG N hN i).integrable_sq
    exact EQ_le_of_entries n _ Gy N 1
      (fun i => (hG2 i).mono' (hmeas i).aestronglyMeasurable (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact hb i ω))
      hG2 (fun i => by
        rw [one_mul]
        exact integral_mono_of_nonneg (ae_of_all _ fun ω => sq_nonneg _) (hG2 i) (ae_of_all _ (hb i))))

end TensorEngine.Rules
