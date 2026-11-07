/- Per-op hypotheses for exp read on a sub-Gaussian input (`assumptions.subgaussian_input`, the act rule's flagged
   arm), from claims.ACT_EXP_SUBGAUSSIAN_FORWARD / _CHANGE / _BACKWARD applied to every entry: the claims' premises
   (the MGF bounds at λ = ±2 and ±4, the change's kurtosis, the gradient's independence of the input, integrability)
   are hypotheses entry by entry at every N ≥ 1. -/
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.Link8
import TensorEngine.Proofs.RuleCheck.Link9

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- Entrywise second-moment bounds E F_j² ≤ K E X_j² give E ms F ≤ K E ms X. -/
theorem EQ_le_of_entries (n : ℝ → ℕ) (F X : ∀ N, Ω N → Fin (n N) → ℝ) (N K : ℝ)
    (hF : ∀ j, Integrable (fun ω => F N ω j ^ 2)) (hX : ∀ j, Integrable (fun ω => X N ω j ^ 2))
    (h : ∀ j, ∫ ω, F N ω j ^ 2 ≤ K * ∫ ω, X N ω j ^ 2) : EQ Ω n F N ≤ K * EQ Ω n X N := by
  rw [EQ_eq_sum' n F N hF, EQ_eq_sum' n X N hX, mul_div_assoc', Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => h j) (Nat.cast_nonneg _)

/-- A square-integrable change on a finite measure: d² ≤ 1 + d⁴. -/
theorem integrable_sq_of_four {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsFiniteMeasure μ] {d : α → ℝ}
    (hm : AEMeasurable d μ) (h4 : Integrable (fun ω => d ω ^ 4) μ) : Integrable (fun ω => d ω ^ 2) μ :=
  ((integrable_const 1).add h4).mono' (hm.pow_const 2).aestronglyMeasurable (ae_of_all _ fun ω => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), Pi.add_apply]
    nlinarith [sq_nonneg (d ω ^ 2 - 1), sq_nonneg (d ω)])

theorem exp_sq_eq (z : ℝ) : Ops.Scalar.exp z ^ 2 = Real.exp (2 * z) := by
  rw [Ops.exp_real, sq, ← Real.exp_add]
  ring_nf

/-- exp on a sub-Gaussian input, from claims.ACT_EXP_SUBGAUSSIAN_FORWARD: every entry with E e^(±2x) ≤ e^(2v) has
    E exp(x)² ≤ e^(2v), so ms(exp x) ≤ e^(2v) ≤ e^(2v) (ms x + 1) in expectation. -/
theorem fwdHyp_act_exp_subgaussian_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {p : Option ParamScales} {ctx : Ctx} {rest : List (ℝ → ℝ)} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (v : ℝ)
    (hX : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => X N ω i)
    (hE : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (2 * X N ω i))
    (hE' : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (-2 * X N ω i))
    (hmgf : ∀ N : ℝ, 1 ≤ N → ∀ i, mgf (fun ω => X N ω i) volume 2 ≤ Real.exp (2 * v))
    (hmgf' : ∀ N : ℝ, 1 ≤ N → ∀ i, mgf (fun ω => X N ω i) volume (-2) ≤ Real.exp (2 * v)) :
    FwdHypPrim A r op p ctx (EQ Ω n X :: rest) (EQ Ω n fun N ω i => actFn op.fn (X N ω i)) :=
  FwdHypPrim.actRange hk (Or.inl hf) (EQ_nonneg n X) (Real.exp (2 * v)) (fun N hN => by
    simp only [hf, actFn, actOp, Option.getD_some]
    have hsq : ∀ i, Integrable fun ω => Ops.Scalar.exp (X N ω i) ^ 2 := fun i =>
      (hE N hN i).congr (ae_of_all _ fun ω => (exp_sq_eq _).symm)
    have hb : ∀ i, ∫ ω, Ops.Scalar.exp (X N ω i) ^ 2 ≤ Real.exp (2 * v) := fun i =>
      (act_exp_subgaussian_forward_identity_holds volume (fun ω => X N ω i) v (hX N hN i) (hE N hN i) (hE' N hN i)
        (hmgf N hN i) (hmgf' N hN i)).2.2
    have hle : EQ Ω n (fun N ω i => Ops.Scalar.exp (X N ω i)) N ≤ Real.exp (2 * v) := by
      rw [EQ_eq_sum' n _ N hsq]
      rcases Nat.eq_zero_or_pos (n N) with h0 | h0
      · simp only [h0, Nat.cast_zero, div_zero]
        positivity
      · rw [div_le_iff₀ (by exact_mod_cast h0)]
        calc ∑ i, ∫ ω, Ops.Scalar.exp (X N ω i) ^ 2 ≤ ∑ _i : Fin (n N), Real.exp (2 * v) :=
              Finset.sum_le_sum fun i _ => hb i
          _ = Real.exp (2 * v) * n N := by simp [mul_comm]
    nlinarith [mul_nonneg (Real.exp_pos (2 * v)).le (EQ_nonneg n X N hN)])

/-- exp on a sub-Gaussian input, from claims.ACT_EXP_SUBGAUSSIAN_CHANGE: its change in each channel, every entry and
    its changed value with E e^(±4y) ≤ e^(8v) and every entry's change of kurtosis at most k²:
    E (exp(x + d) - exp x)² ≤ 4 k e^(4v) E d². -/
theorem deltaHyp_act_exp_subgaussian_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {p : Option ParamScales} {ctx : Ctx} {rest : List ChangeQ} (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (v k : ℝ) (hk0 : 0 ≤ k)
    (hXm : ∀ N : ℝ, 1 ≤ N → ∀ i, AEMeasurable fun ω => X N ω i)
    (hDm : ∀ c (N : ℝ), 1 ≤ N → ∀ i, AEMeasurable fun ω => DX c N ω i)
    (hD4 : ∀ c (N : ℝ), 1 ≤ N → ∀ i, Integrable fun ω => DX c N ω i ^ 4)
    (hE : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (4 * X N ω i))
    (hE' : ∀ c (N : ℝ), 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (4 * (X N ω i + DX c N ω i)))
    (hEn : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (-4 * X N ω i))
    (hEn' : ∀ c (N : ℝ), 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (-4 * (X N ω i + DX c N ω i)))
    (hmgf : ∀ N : ℝ, 1 ≤ N → ∀ i, mgf (fun ω => X N ω i) volume 4 ≤ Real.exp (8 * v))
    (hmgf' : ∀ c (N : ℝ), 1 ≤ N → ∀ i, mgf (fun ω => X N ω i + DX c N ω i) volume 4 ≤ Real.exp (8 * v))
    (hmgfn : ∀ N : ℝ, 1 ≤ N → ∀ i, mgf (fun ω => X N ω i) volume (-4) ≤ Real.exp (8 * v))
    (hmgfn' : ∀ c (N : ℝ), 1 ≤ N → ∀ i, mgf (fun ω => X N ω i + DX c N ω i) volume (-4) ≤ Real.exp (8 * v))
    (hkurt : ∀ c (N : ℝ), 1 ≤ N → ∀ i, ∫ ω, DX c N ω i ^ 4 ≤ k ^ 2 * (∫ ω, DX c N ω i ^ 2) ^ 2) :
    DeltaHyp A r op p ctx (CQ Ω n X DX :: rest)
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) :=
  DeltaHyp.act hk (fun c => CQ_nonneg n X DX c) (4 * k * Real.exp (4 * v)) (fun c N hN => by
    simp only [chq_CQ, hf, actFn, actOp, Option.getD_some]
    have h := fun i => act_exp_subgaussian_change_identity_holds volume (fun ω => X N ω i)
      (fun ω => DX c N ω i) v k (hXm N hN i) (hDm c N hN i) (hD4 c N hN i) (hE N hN i) (hE' c N hN i)
      (hEn N hN i) (hEn' c N hN i) (hmgf N hN i) (hmgf' c N hN i) (hmgfn N hN i) (hmgfn' c N hN i) hk0
      (hkurt c N hN i)
    exact EQ_le_of_entries n _ (DX c) N _ (fun i => (h i).1)
      (fun i => integrable_sq_of_four (hDm c N hN i) (hD4 c N hN i)) (fun i => (h i).2.1))

/-- exp on a sub-Gaussian input, from claims.ACT_EXP_SUBGAUSSIAN_BACKWARD: its executed backward map `Ops.expVjp`
    on an output gradient whose every entry is independent of the input's (square-integrable), every input entry
    with E e^(2x) ≤ e^(2v): E expVjp(g, x)² ≤ e^(2v) E g². -/
theorem bwdHyp_act_exp_subgaussian_of_claim {op : OpInfo} (hk : op.kind = "act") (hf : op.fn = "exp")
    {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp} (n : ℝ → ℕ)
    (X Gy : ∀ N, Ω N → Fin (n N) → ℝ) (v : ℝ)
    (hind : ∀ N : ℝ, 1 ≤ N → ∀ i, IndepFun (fun ω => Gy N ω i) (fun ω => X N ω i))
    (hG : ∀ N : ℝ, 1 ≤ N → ∀ i, MemLp (fun ω => Gy N ω i) 2)
    (hX : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => X N ω i)
    (hE : ∀ N : ℝ, 1 ≤ N → ∀ i, Integrable fun ω => Real.exp (2 * X N ω i))
    (hmgf : ∀ N : ℝ, 1 ≤ N → ∀ i, mgf (fun ω => X N ω i) volume 2 ≤ Real.exp (2 * v)) :
    BwdHyp A r op xs p f a (EQ Ω n Gy) [EQ Ω n fun N ω i => Ops.expVjp (Gy N ω i) (X N ω i)] :=
  BwdHyp.passthrough (Or.inr (Or.inl hk)) (EQ_nonneg n Gy) (Real.exp (2 * v)) (fun N hN => by
    have h := fun i => act_exp_subgaussian_backward_identity_holds volume (fun ω => Gy N ω i)
      (fun ω => X N ω i) v (hind N hN i) (hG N hN i).aestronglyMeasurable.aemeasurable (hX N hN i).aemeasurable
      (hX N hN i) (hE N hN i) (hmgf N hN i)
    refine EQ_le_of_entries n _ Gy N _ (fun i => ?_) (fun i => (hG N hN i).integrable_sq) (fun i => (h i).2.2)
    have hi := ((hind N hN i).comp (φ := fun y : ℝ => y ^ 2) (ψ := fun z : ℝ => Real.exp (2 * z)) (by fun_prop)
      (by fun_prop)).integrable_mul (hG N hN i).integrable_sq (hE N hN i)
    refine hi.congr (ae_of_all _ fun ω => ?_)
    simp only [Pi.mul_apply, Function.comp_apply, Ops.expVjp]
    rw [mul_pow, exp_sq_eq])

end TensorEngine.Rules
