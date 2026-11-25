"""The TP4 MLP+SGD certificate claims that run the rule model (`GradientAgreement`), apart from the TP4Class area so
that only they rebuild when the rule model changes."""

from .core import Claim, claim_exports
from .tp4_class import CERTIFICATE

AREA = "TP4ClassCert"
LEAN_MODULES = ("TensorEngine.Proofs.TP4Class.MlpSgdCertificate",)
LEAN_IMPORTS = LEAN_MODULES
LEAN_OPENS = (
    "TensorEngine.TP4Class",
    "TensorEngine.TP4Class.AbcParam",
    "TensorEngine.TP4Class.MlpSgd",
    "TensorEngine.Solver",
    "TensorEngine.Solver.MlpSgd (lp0 u0)",
    "Set",
    "MeasureTheory",
)
EXTRA_THEOREMS = ()

TP4_CERTIFIED_OPTIMUM = Claim(
    name="tp4_certified_optimum",
    used_by=CERTIFICATE,
    statement=("The two-hidden-layer SGD MLP solution lexicographically maximizes the certificate's objectives "
               "over its feasible union with its pins. The algebraic gradient decoder agrees for all three "
               "matrices with the generated backward and parameter rules at the solution. Its c = 0 "
               "matrix exponents pass the TP4 pseudostability and maximality tests [TP4:1005–1013]."),
    terms=(),
    lean_identity="""
LexMaxS u0 u0.lp.pins u0.lp.order solution ∧ GradientAgreement solution ∧ (readAbc solution 0).FullyMaximal
""",
)

TP4_FEASIBLE_WITHOUT_MAX_INIT = Claim(
    name="tp4_feasible_without_max_init",
    used_by=CERTIFICATE,
    statement=("The certified two-hidden-layer SGD MLP admits a point feasible for the selected LP rows and "
               "their feasible union where the matrix decoder agrees with the executed parameter-gradient rules. "
               "The c = 0 exponents pass pseudostability and all three maximal update tests while the readout "
               "initialization test is slack [TP4:1005–1007]. The witness lowers the readout initialization "
               "and its forward bound by δ = 1."),
    terms=(),
    lean_identity="""
∃ x, Feasible lp0.rows x ∧ FeasibleS u0 x ∧ GradientAgreement x ∧
  (readAbc x 0).Pseudostable ∧ (∀ j, (readAbc x 0).MaxUpdated j) ∧ ¬ (readAbc x 0).ReadoutMaxInit
""",
)

CLAIMS = (TP4_CERTIFIED_OPTIMUM, TP4_FEASIBLE_WITHOUT_MAX_INIT)

__all__ = claim_exports(globals())
