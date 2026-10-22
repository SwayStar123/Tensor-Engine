"""Executed Adam state for the RMS-normalised MLP (finite-width groundwork)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NormAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.NormAdam.Moments",)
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

CLAIMS: tuple[Claim, ...] = (NORM_MLP_ADAM_MOMENTS_EXECUTED,)

__all__ = claim_exports(globals())
