"""P478 T1-E: the execution-level characterisation of rate convergence for feedback programs with zero pivots.

Lean: statement generated into `formal/TensorEngine/Generated/ZeroPivotExec.lean`; proof in
`formal/TensorEngine/Proofs/ZeroPivotExec.lean` from `Proofs/ZeroPivot/Exec.lean`. No rule reads it."""
from __future__ import annotations

from .core import Claim

AREA = "ZeroPivotExec"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.ZeroPivot.ExecEmbed",)
LEAN_OPENS: tuple[str, ...] = ()
EXTRA_THEOREMS: tuple[str, ...] = ()

BOREL_FEEDBACK_EXEC_IFF = Claim(
    name="borel_feedback_exec_iff",
    used_by="No rule reads it: exactness at zero pivots is necessary and sufficient for full-row concentration",
    statement=("Square Gaussian NETSOR⊤⁺ under Standing, with the program class of `borel_feedback_master`. Every "
               "(H1) test of the full G-row at its population law and the whole scalar vector converge at every "
               "polynomial rate (deviations ≥ ε have probability O(n⁻ˢ) for every s) if and only if: (i) the "
               "executed input of every zero-pivot instruction equals the combination of the executed retained "
               "inputs with the limit regression coefficients, except on an event of probability O(n⁻ˢ) for every "
               "s; (ii) every parameter-free Borel polynomially bounded function of the positive-pivot "
               "coordinates concentrates at rate; (iii) the scalar vector converges at rate. In particular a "
               "zero pivot whose executed input is inexact with non-vanishing probability, or whose coefficients "
               "differ from the limit ones, defeats the test that its relation holds on the row."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} (h : BorelFeedback.Standing P K),
    ((∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ, BorelFeedback.H1 (P.pop K).law (P.pop K).θ F →
        BorelFeedback.TestRate P (fun _ => Set.univ) F) ∧
      BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ)) ↔
    (P.badRate K (fun _ => {G | ¬ P.execExact G}) ∧ P.PRate K ∧
      BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ))
""",
)

CLAIMS = (BOREL_FEEDBACK_EXEC_IFF,)
