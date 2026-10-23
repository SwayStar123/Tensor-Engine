"""Executed Adam state for the RMS-normalised MLP (finite-width groundwork)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NormAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.NormAdam.Construction",
                "TensorEngine.Proofs.NormAdam.Moments",
                "TensorEngine.Proofs.NormAdam.Observables")
EXTRA_THEOREMS: tuple[str, ...] = ()

NORM_MLP_ADAM_MOMENTS_EXECUTED = Claim(
    name="norm_mlp_adam_moments_executed",
    used_by=("the state invariant required to identify `NormAdam.run` with the finite-width outer-event GenX "
             "program in the still-open `norm_mlp_adam_t_steps_executed`"),
    statement=("Exact at every width and every parameter value. For the norm network "
               "x1 = γ act(Ux)/sqrt(ms(act(Ux)) + ε_norm), with frozen γ, `NormAdam.run` applies the "
               "already-proved executed norm gradients `NormNet.netGradUN/WN/VN` and shipped Adam's EMA, bias "
               "correction, and μP learning-rate/epsilon placement. From zero accumulators, after every t its six "
               "stored first/second moments for U, W, and v are exactly the EMAs of the complete entrywise gradient "
               "history. This does not yet identify the parameters or output with a GenX program."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S₀ : Programs.NormAdam.Net n),
  Programs.NormAdam.zeroMoments S₀ → ∀ t : ℕ,
    (∀ i j, (Programs.NormAdam.run c S₀ t).mU i j = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradU c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i j, (Programs.NormAdam.run c S₀ t).wU i j = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradU c (Programs.NormAdam.run c S₀ r) i j *
        Programs.NormAdam.gradU c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i j, (Programs.NormAdam.run c S₀ t).mW i j = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradW c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i j, (Programs.NormAdam.run c S₀ t).wW i j = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradW c (Programs.NormAdam.run c S₀ r) i j *
        Programs.NormAdam.gradW c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i, (Programs.NormAdam.run c S₀ t).mv i = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradV c (Programs.NormAdam.run c S₀ r) i)) ∧
    (∀ i, (Programs.NormAdam.run c S₀ t).wv i = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradV c (Programs.NormAdam.run c S₀ r) i *
        Programs.NormAdam.gradV c (Programs.NormAdam.run c S₀ r) i))
""",
)

NORM_MLP_ADAM_PARAMETERS_EXECUTED = Claim(
    name="norm_mlp_adam_parameters_executed",
    used_by=("the parameter-side invariant still needed by `NormAdam.run_identity`; together with "
             "`norm_mlp_adam_moments_executed` it exposes the complete finite-width Adam state"),
    statement=("Exact at every width and every parameter value, without analytic hypotheses. After t executed "
               "steps of the normalised network, every entry of U, W, and v is its initial value minus the sum "
               "of the shipped, bias-corrected Adam updates computed from the stored first and second moments "
               "after each step, with precisely the executed μP learning rates and epsilons. Combined with the "
               "six-EMA theorem, these are the complete gradient histories. This is not yet a GenX program "
               "identity or an infinite-width prediction. It is an algebraic identity about the executed run; it does not establish nonconstant program "
               "histories, whose non-vacuity is deferred to the open run identity."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S₀ : Programs.NormAdam.Net n) (t : ℕ),
  (∀ i j, (Programs.NormAdam.run c S₀ t).U i j = S₀.U i j - c.η * ∑ s : Fin t,
    Programs.NormAdam.updateU c (Programs.NormAdam.run c S₀ s) s i j) ∧
  (∀ i j, (Programs.NormAdam.run c S₀ t).W i j = S₀.W i j - c.η / Real.sqrt n * ∑ s : Fin t,
    Programs.NormAdam.updateW c (Programs.NormAdam.run c S₀ s) s i j) ∧
  (∀ i, (Programs.NormAdam.run c S₀ t).v i = S₀.v i - c.η * ∑ s : Fin t,
    Programs.NormAdam.updateV c (Programs.NormAdam.run c S₀ s) s i)
""",
)

NORM_MLP_ADAM_GRADIENT_FACTORIZATION = Claim(
    name="norm_mlp_adam_gradient_factorization",
    used_by=("the row functions and outer-average events of the still-open "
             "`NormAdam.run_identity` GenX construction"),
    statement=("Exact at every finite width and every parameter value, without distributional or analytic "
               "hypotheses. The RMS statistic in the executed normalised MLP is the empirical second moment "
               "of its activation rows. Its U and v gradients are width-scaled row functions, and its W "
               "gradient is a width-scaled outer product of a left backprop row and a right normalised-activation "
               "row. This identifies the moments and "
               "outer events needed by the GenX program, but does not yet construct that program or prove a "
               "large-width limit."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S : Programs.NormAdam.Net n),
  Ops.meanSquare n (Programs.NormNet.netAN c.act S.U Programs.NormAdam.x0) =
      Programs.NormAdam.normMoment c S ∧
  ((∀ i j, Programs.NormAdam.gradU c S i j = (1 / (n : ℝ)) *
      Programs.NormAdam.scaledGradU c S i * Programs.NormAdam.x0 j) ∧
   (∀ i j, Programs.NormAdam.gradW c S i j = (1 / (n : ℝ)) *
      Programs.NormAdam.scaledGradWLeft c S i * Programs.NormAdam.scaledGradWRight c S j *
        (1 / Real.sqrt n)) ∧
   (∀ i, Programs.NormAdam.gradV c S i = (1 / (n : ℝ)) *
      Programs.NormAdam.scaledGradV c S i))
""",
)

NORM_MLP_ADAM_BACKWARD_ROW = Claim(
    name="norm_mlp_adam_backward_row",
    used_by="the step induction in the still-open `NormAdam.run_identity`",
    statement=("Exact at every finite width. If the executed state's activation rows, RMS moment, incoming "
               "normalisation-gradient rows, and radial inner-product event equal the corresponding causal "
               "NormAdam program quantities at a step, then every row of the executed RMS backward equals "
               "the program row `dA`. The hypotheses are finite-width identities supplied by the run invariant, "
               "not Gaussian or asymptotic assumptions. This conditional algebraic identity does not establish "
               "a nonconstant inhabitant; non-vacuity is deferred to the open run identity. It does not "
               "yet prove the complete executed-run or large-width limit."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n T t : ℕ}
    (Ws : Programs.Idx (Programs.NormAdamExec.K T + 1) n → ℝ)
    (S : Programs.NormAdam.Net n),
  (∀ i, Programs.NormNet.netAN c.act S.U Programs.NormAdam.x0 i =
    Programs.NormAdamExec.aa c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t) →
  (∀ i, Ops.meanSquare n (Programs.NormNet.netAN c.act S.U Programs.NormAdam.x0) =
    Programs.NormAdamExec.aZ c T Ws i (5 * t)) →
  (∀ i, Programs.NormNet.netDx1N c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v
    Programs.NormAdam.x0 i = Programs.NormAdamExec.dx c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t) →
  (∀ i, (∑ j, Programs.NormAdamExec.dx c (Programs.NormAdamExec.aA c T Ws j)
    (Programs.NormAdamExec.aZ c T Ws j) t * c.γ *
    Programs.NormAdamExec.aa c (Programs.NormAdamExec.aA c T Ws j)
      (Programs.NormAdamExec.aZ c T Ws j) t) / n =
      Programs.NormAdamExec.aZ c T Ws i (5 * t + 4)) →
  ∀ i, Programs.NormNet.netDAN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v
    Programs.NormAdam.x0 i = Programs.NormAdamExec.dA c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t
""",
)


NORM_MLP_ADAM_INPUT_GRADIENT_ROW = Claim(
    name="norm_mlp_adam_input_gradient_row",
    used_by="the U-moment update in the still-open `NormAdam.Inv` step induction",
    statement=("Exact at every finite width. Under the run invariant's forward-row, RMS-moment, incoming-gradient, "
               "and radial-event identities, the executed U-gradient at coordinate zero is the causal program "
               "backward row times the activation derivative and 1/n. These hypotheses are exact finite-width "
               "identities, not Gaussian assumptions. This conditional algebraic identity does not establish "
               "a nonconstant inhabitant; non-vacuity is deferred to the open run identity. This closes "
               "the previous U-gradient blocker but does not yet prove the full run identity or a limit."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n T t : ℕ}
    (Ws : Programs.Idx (Programs.NormAdamExec.K T + 1) n → ℝ)
    (S : Programs.NormAdam.Net n),
  (∀ i, Programs.GenX.netH1 S.U Programs.NormAdam.x0 i =
    Programs.NormAdamExec.h1 c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t) →
  (∀ i, Programs.NormNet.netAN c.act S.U Programs.NormAdam.x0 i =
    Programs.NormAdamExec.aa c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t) →
  (∀ i, Ops.meanSquare n (Programs.NormNet.netAN c.act S.U Programs.NormAdam.x0) =
    Programs.NormAdamExec.aZ c T Ws i (5 * t)) →
  (∀ i, Programs.NormNet.netDx1N c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v
    Programs.NormAdam.x0 i = Programs.NormAdamExec.dx c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t) →
  (∀ i, (∑ j, Programs.NormAdamExec.dx c (Programs.NormAdamExec.aA c T Ws j)
    (Programs.NormAdamExec.aZ c T Ws j) t * c.γ *
    Programs.NormAdamExec.aa c (Programs.NormAdamExec.aA c T Ws j)
      (Programs.NormAdamExec.aZ c T Ws j) t) / n =
      Programs.NormAdamExec.aZ c T Ws i (5 * t + 4)) →
  ∀ i, Programs.NormNet.netGradUN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v
    Programs.NormAdam.x0 i 0 = Programs.NormAdamExec.dA c (Programs.NormAdamExec.aA c T Ws i)
      (Programs.NormAdamExec.aZ c T Ws i) t * c.dact (Programs.NormAdamExec.h1 c
        (Programs.NormAdamExec.aA c T Ws i) (Programs.NormAdamExec.aZ c T Ws i) t) / n
""",
)

CLAIMS: tuple[Claim, ...] = (
    NORM_MLP_ADAM_BACKWARD_ROW,
    NORM_MLP_ADAM_INPUT_GRADIENT_ROW,
    NORM_MLP_ADAM_MOMENTS_EXECUTED,
    NORM_MLP_ADAM_PARAMETERS_EXECUTED,
    NORM_MLP_ADAM_GRADIENT_FACTORIZATION,
)

__all__ = claim_exports(globals())
