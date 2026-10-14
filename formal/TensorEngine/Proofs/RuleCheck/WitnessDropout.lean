/- Non-vacuity witness for the dropout links (`LinkDropout.lean`): every hypothesis of `forward_dropout_of_claim`,
   `backward_dropout_of_claim` and `delta_dropout_noise_of_claim` is met on a GROWING ray, with a noise ratio that
   grows (r² = N, the keep probability q(N) = 1/(1 + N) → 0, the factor of scale N^(1/2)) and a vector of ⌈N⌉ + 1
   coordinates.

   The law: ⌈N⌉ + 1 independent Bernoulli(q(N)) masks (the product measure), the input the constant vector 1 (so it is
   independent of the masks, in L², with mean square 1, scale N^0). The masks are {0, 1}-valued with mean q(N),
   pairwise independent, and independent of the input vector: the claims' own hypotheses. The witness shows that the
   hypotheses are satisfiable (and the theorems' conclusions are then instances); it does not claim that a trained
   network's activations are independent of its masks. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import TensorEngine.Proofs.RuleCheck.LinkDropout
import TensorEngine.Rules.Model

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

namespace DropoutWitness

/-- The ray: one scaling axis, width, growing as N. -/
abbrev dA : Finset String := {"width"}
def dr : String → ℝ := fun _ => 1

theorem dr_nonneg : ∀ a, 0 ≤ dr a := fun _ => zero_le_one

/-- The exponent N^q along the width axis. -/
def dw (q : Rat) : Exp := [("width", q)]

theorem val_dw (q : ℚ) : val dA dr (dw q) = (q : ℝ) := by
  simp [val, dA, dr, dw, Exp.get]

/-- The keep probability q(N) = 1 / (1 + |N|): in (0, 1], noise ratio² (1 - q)/q = |N|. -/
noncomputable def qd (N : ℝ) : ℝ := 1 / (1 + |N|)

theorem qd_pos (N : ℝ) : 0 < qd N := by unfold qd; positivity

theorem qd_le_one (N : ℝ) : qd N ≤ 1 := by
  unfold qd
  rw [div_le_one (by positivity)]
  linarith [abs_nonneg N]

theorem ratio_qd {N : ℝ} (hN : 1 ≤ N) : (1 - qd N) / qd N = N := by
  have h1 : (1 + |N|) = 1 + N := by rw [abs_of_nonneg (by linarith)]
  unfold qd
  rw [h1]
  field_simp
  ring

/-- The Bernoulli(q(N)) law of one mask. -/
noncomputable def bern (N : ℝ) : Measure Bool :=
  (PMF.bernoulli (Real.toNNReal (qd N)) (by
    rw [Real.toNNReal_le_one]; exact qd_le_one N)).toMeasure

instance (N : ℝ) : IsProbabilityMeasure (bern N) := by unfold bern; infer_instance

/-- The mask as a {0, 1}-valued variable. -/
def ind (b : Bool) : ℝ := if b then 1 else 0

theorem integral_ind (N : ℝ) : ∫ b, ind b ∂(bern N) = qd N := by
  unfold bern
  rw [PMF.integral_eq_sum]
  simp [ind, PMF.bernoulli_apply, Fintype.sum_bool, Real.toNNReal_of_nonneg (qd_pos N).le]

/-- The number of coordinates: ⌈N⌉ + 1. -/
noncomputable def nw : ℝ → ℕ := fun N => ⌈N⌉₊ + 1

theorem nw_pos (N : ℝ) : 0 < nw N := Nat.succ_pos _

/-- The probability space at size N: independent Bernoulli(q(N)) coins, one per coordinate. -/
abbrev DΩ (N : ℝ) : Type := Fin (nw N) → Bool

noncomputable instance (N : ℝ) : MeasureSpace (DΩ N) := ⟨Measure.pi fun _ => bern N⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (DΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (Measure.pi fun _ : Fin (nw N) => bern N))

theorem volume_DΩ (N : ℝ) : (volume : Measure (DΩ N)) = Measure.pi fun _ => bern N := rfl

/-- The masks: coordinate j of the coins, as 0 or 1. -/
def dmask (N : ℝ) (j : Fin (nw N)) (ω : DΩ N) : ℝ := ind (ω j)

/-- The input: the constant vector 1. -/
def dinput (N : ℝ) (j : Fin (nw N)) (ω : DΩ N) : ℝ := 1

theorem integral_dmask (N : ℝ) (j : Fin (nw N)) : ∫ ω, dmask N j ω = qd N := by
  have h := (measurePreserving_eval (fun _ : Fin (nw N) => bern N) j).map_eq
  have hm : AEStronglyMeasurable ind (Measure.map (fun ω : DΩ N => ω j) (Measure.pi fun _ => bern N)) :=
    (measurable_of_finite ind).aestronglyMeasurable
  show ∫ ω, ind (ω j) ∂(Measure.pi fun _ : Fin (nw N) => bern N) = qd N
  rw [← integral_map (measurable_pi_apply j).aemeasurable hm, h]
  exact integral_ind N

theorem dmask_01 (N : ℝ) (j : Fin (nw N)) (ω : DΩ N) : dmask N j ω = 0 ∨ dmask N j ω = 1 := by
  unfold dmask ind; split_ifs <;> simp

theorem dmask_pair (N : ℝ) (j j' : Fin (nw N)) (h : j ≠ j') : IndepFun (dmask N j) (dmask N j') volume := by
  have hind : iIndepFun (fun (i : Fin (nw N)) (ω : DΩ N) => (id : Bool → Bool) (ω i)) (volume : Measure (DΩ N)) :=
    iIndepFun_pi (μ := fun _ : Fin (nw N) => bern N) (X := fun _ => (id : Bool → Bool)) (fun _ => aemeasurable_id)
  exact (hind.indepFun h).comp (measurable_of_finite ind) (measurable_of_finite ind)

theorem dmask_input (N : ℝ) : IndepFun (fun ω j => dmask N j ω) (fun ω j => dinput N j ω) volume :=
  indepFun_const_right (fun ω j => dmask N j ω) (fun _ : Fin (nw N) => (1 : ℝ))

theorem dmask_input1 (N : ℝ) (j : Fin (nw N)) : IndepFun (dmask N j) (dinput N j) volume :=
  indepFun_const_right _ _

theorem upper_one_ms : Upper dA dr (fun N => ∫ ω : DΩ N, (dinput N (⟨0, nw_pos N⟩) ω) ^ 2) Exp.one := by
  refine ⟨1, fun N hN => ?_⟩
  simp [dinput]

theorem upper_ratio : Upper dA dr (fun N => (1 - qd N) / qd N) (dw (1 / 2)) := by
  refine ⟨1, fun N hN => ?_⟩
  show (1 - qd N) / qd N ≤ _
  rw [ratio_qd hN, val_dw]
  have : 2 * (((1 / 2 : ℚ)) : ℝ) = 1 := by norm_num
  rw [this, Real.rpow_one]; simp

/-- The op: a per-coordinate dropout whose noise ratio scales as N^(1/2) (r² = N); the context its factor. -/
def dOp : OpInfo := { kind := "dropout" }
def dCtx : Ctx := { factor := some (dw (1 / 2)), channel := "noise" }

theorem dCtx_own : dCtx.channel = dropoutNoiseChannel dOp := rfl

theorem dForward : ∃ ts s', (forward dOp [Exp.one] none dCtx).run {} = .ok (ts, s') := ⟨_, _, rfl⟩

theorem dBackward : ∃ out s', (backward dOp [Exp.one] Exp.one none (some (dw (1 / 2))) {}).run {} = .ok (out, s') :=
  ⟨_, _, rfl⟩

theorem dDelta : ∃ ts s', (delta dOp [Exp.one] [none] none dCtx).run {} = .ok (ts, s') := ⟨_, _, rfl⟩

/-- Non-vacuity of `forward_dropout_of_claim`: all its hypotheses hold on the growing ray (r² = N, q → 0). -/
theorem forward_dropout_of_claim_nonvacuous :
    ∃ ts s', (forward dOp [Exp.one] none dCtx).run {} = .ok (ts, s') ∧ ∃ mm, maxList ts = some mm ∧
      Upper dA dr (fun N => ∫ ω : DΩ N, (dmask N ⟨0, nw_pos N⟩ ω * dinput N ⟨0, nw_pos N⟩ ω / qd N) ^ 2) mm := by
  obtain ⟨ts, s', h⟩ := dForward
  refine ⟨ts, s', h, ?_⟩
  exact forward_dropout_of_claim dr_nonneg dOp rfl Exp.one (dw (1 / 2)) [] none dCtx rfl {} ts s' h DΩ qd
    (fun N => dmask N ⟨0, nw_pos N⟩) (fun N => dinput N ⟨0, nw_pos N⟩) qd_pos qd_le_one
    (fun N => measurable_of_finite _) (fun N => measurable_of_finite _) (fun N => MemLp.of_discrete)
    (fun N ω => dmask_01 N _ ω) (fun N => integral_dmask N _) (fun N => dmask_input1 N _) upper_one_ms upper_ratio

/-- Non-vacuity of `backward_dropout_of_claim`. -/
theorem backward_dropout_of_claim_nonvacuous :
    ∃ out s', (backward dOp [Exp.one] Exp.one none (some (dw (1 / 2))) {}).run {} = .ok (out, s') ∧
      ∃ mm, out = [some mm] ∧
        Upper dA dr (fun N => ∫ ω : DΩ N, (dmask N ⟨0, nw_pos N⟩ ω * dinput N ⟨0, nw_pos N⟩ ω / qd N) ^ 2) mm := by
  obtain ⟨out, s', h⟩ := dBackward
  refine ⟨out, s', h, ?_⟩
  exact backward_dropout_of_claim dr_nonneg dOp rfl [Exp.one] Exp.one (dw (1 / 2)) none {} {} out s' h DΩ qd
    (fun N => dmask N ⟨0, nw_pos N⟩) (fun N => dinput N ⟨0, nw_pos N⟩) qd_pos qd_le_one
    (fun N => measurable_of_finite _) (fun N => measurable_of_finite _) (fun N => MemLp.of_discrete)
    (fun N ω => dmask_01 N _ ω) (fun N => integral_dmask N _) (fun N => dmask_input1 N _) upper_one_ms upper_ratio

/-- Non-vacuity of `delta_dropout_noise_of_claim`: ⌈N⌉ + 1 pairwise independent masks. -/
theorem delta_dropout_noise_of_claim_nonvacuous :
    ∃ ts s', (delta dOp [Exp.one] [none] none dCtx).run {} = .ok (ts, s') ∧
      UpperSum dA dr (fun N => ∫ ω : DΩ N, (dmask N ⟨0, nw_pos N⟩ ω * dinput N ⟨0, nw_pos N⟩ ω / qd N
        - dinput N ⟨0, nw_pos N⟩ ω) ^ 2) ts := by
  obtain ⟨ts, s', h⟩ := dDelta
  refine ⟨ts, s', h, ?_⟩
  exact delta_dropout_noise_of_claim dOp rfl (dw (1 / 2)) dCtx rfl dCtx_own Exp.one [] [] none {} ts s' h DΩ nw qd
    dmask dinput (fun N => ⟨0, nw_pos N⟩) qd_pos qd_le_one (fun N j => measurable_of_finite _)
    (fun N j => measurable_of_finite _) (fun N j => MemLp.of_discrete) (fun N j ω => dmask_01 N j ω)
    (fun N j => integral_dmask N j) (fun N j j' hjj => dmask_pair N j j' hjj) dmask_input upper_one_ms upper_ratio

end DropoutWitness

end TensorEngine.Rules
