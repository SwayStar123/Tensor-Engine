"""Infinite-width MLP output convergence for continuous batch span updates."""
from .core import Claim, claim_exports

AREA = "SpanBatch"
LEAN_IMPORTS = ("TensorEngine.Proofs.SpanBatch.Limit",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_STATE = "§state C (fun s => (form s).c) (§spanCore C form) act dact dl η (-1) Ws F t"
_CONCLUSION = f"""
∀ t ≤ C.T, ∀ b < C.B, ∀ ε > 0,
  Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {{Ws | ε ≤
    |BatchLimit.netOut act ({_STATE}).2.1 ({_STATE}).1 ({_STATE}).2.2.1 (C.x b)
      - §limitMoment C (fun s => (form s).c) (§spanCore C form) act dact dl η (-1) (C.lay.outIdx (t * C.B + b))|}})
    Filter.atTop (nhds 0)
""".strip()


def _lean(text: str) -> str:
    return text.replace("§", "Programs.GenX.SpanBatch.")


SPAN_BATCH_LIMIT = Claim(
    name="span_batch_limit",
    used_by="μP output convergence for optimizers that combine coherent gradient-history factors",
    statement=(
        "An MLP with batch-mean SGD on U and v and a span update on W has outputs converging in probability "
        "at each fixed step. The W coefficients read the joint Gram matrix of left and right factors and "
        "are continuous at the corresponding limit moments. The initial matrix and each historical correction "
        "are multiplied by the applicable product of subsequent decays. No input-rank or pivot assumption is "
        "needed. The W map takes the sum of coherent per-sample gradients, so an optimizer on their mean absorbs "
        "the factor 1/B into its coefficients."
    ),
    terms=(),
    lean_identity=_lean("""
∀ (C : Programs.GenX.SpanBatch.Cfg) (F : Programs.MatMap) (form : ∀ t, F.SpanForm C.B t)
  (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η : ℝ), 0 < C.B →
  Programs.GenX.Lip act → Programs.GenX.Lip dact → (∃ Bd : ℝ, ∀ x, |dact x| ≤ Bd) →
  (∀ b, Continuous (dl b)) →
  §ContinuousAtGram C form act dact dl η →
  """ + _CONCLUSION),
)


SPAN_BATCH_LINEAR_FILTERS = Claim(
    name="span_batch_linear_filters",
    used_by="the SGD and heavy-ball (with optional decoupled weight decay) instances of span_batch_limit",
    statement=(
        "The batch span limit applies to SGD and to heavy ball with decoupled weight decay: their coefficients "
        "in the gradient-history span are constant in the Gram moments. The program supplies gradient sums. "
        "For batch-mean heavy ball, use taps −lr·β^(t−s)/B on these sums and retention 1 − lr·wd, not "
        "1 − (lr/B)·wd. For batch-mean SGD only the newest tap is nonzero, at −lr/B."
    ),
    terms=(),
    lean_identity=_lean("""
∀ (C : Programs.GenX.SpanBatch.Cfg) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lr β wd : ℝ), 0 < C.B →
  Programs.GenX.Lip act → Programs.GenX.Lip dact → (∃ Bd : ℝ, ∀ x, |dact x| ≤ Bd) →
  (∀ b, Continuous (dl b)) →
  (let F := (Programs.LinearFilter.sgd lr).mat
   let form := (Programs.LinearFilter.sgd lr).span C.B
   """ + _CONCLUSION + """) ∧
  (let F := (Programs.LinearFilter.heavyBall lr β wd).mat
   let form := (Programs.LinearFilter.heavyBall lr β wd).span C.B
   """ + _CONCLUSION + ")"),
)

CLAIMS = (SPAN_BATCH_LIMIT, SPAN_BATCH_LINEAR_FILTERS)
__all__ = claim_exports(globals())
