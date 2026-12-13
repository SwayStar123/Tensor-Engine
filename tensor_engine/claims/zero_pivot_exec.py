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
    used_by="No rule reads it: execution-level characterisation of full-row concentration at zero pivots",
    statement=("Square Gaussian NETSOR⊤⁺ under Standing, as in `borel_feedback_master`. Every (H1) test of the full "
               "G-row concentrates at rate (deviations ≥ ε have probability O(n⁻ˢ) for every s) if and only if: "
               "(i) the executed input of every zero-pivot instruction equals the limit-coefficient combination of "
               "the executed retained inputs, except on an event of probability O(n⁻ˢ) for every s; (ii) every "
               "parameter-free Borel polynomially bounded function of the positive-pivot coordinates concentrates "
               "at rate; (iii) the scalar vector converges at rate. These are execution-level conditions, not "
               "program-level ones. Not covered: the in-probability analogue and the VarDim (unequal width) port."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} (h : BorelFeedback.Standing P K),
    (∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ, BorelFeedback.H1 (P.pop K).law (P.pop K).θ F →
        BorelFeedback.TestRate P (fun _ => Set.univ) F) ↔
    (P.badRate K (fun _ => {G | ¬ P.execExact G}) ∧ P.PRate K ∧
      BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ))
""",
)

CLAIMS = (BOREL_FEEDBACK_EXEC_IFF,)
