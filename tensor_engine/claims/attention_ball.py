"""Finite-dimensional nondegeneracy facts for attention backward at initialisation."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AttnBall"
LEAN_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Ring.Finset",
    "TensorEngine.OpsReal.Attention",
    "TensorEngine.OpsReal.Norm",
)

_LAW = (
    "The intended `attention_init_law` is: q, k_0, ..., k_(K-1) are independent N(0,s^2 I_d), s>0; "
    "a is N(0,sigma^2 I_K) and independent of (q,k); and, for W_v, u is N(0,sigma_u^2 I_d) and "
    "independent of (q,k). At network initialisation q=W_q x_K and k_j=W_k x_j is exact conditional "
    "on orthonormal token inputs when the projection matrices have independent Gaussian rows. Treating distinct "
    "finite-width learned token vectors as orthonormal is only the width-limit reading. The identification "
    "a_j=<dO_h,v_j> has the stated independent Gaussian law only as a width-limit reading using W_v and W_o "
    "independent of W_q and W_k; it is not an exact finite-width consequence."
)

ATTENTION_VALUE_BACKWARD_ENERGY = Claim(
    name="attention_value_backward_energy",
    used_by="P0.3 W_v initial Adam-step nondegeneracy; generic tested-use pairing consumes this row-energy bound",
    statement=(
        "For the last causal row with K>0, `Ops.attendBackV` applied to one output cotangent u gives "
        "delta^v_j=p_j u. Consequently sum_(j,c) (delta^v_jc)^2 >= ||u||^2/K. This is deterministic, "
        "uses the executed causal softmax and attend VJP, and has no independence approximation. Under "
        "`attention_init_law`, the remaining probability statement is the standard chi-square small-ball bound "
        "P(||u||^2 >= theta d sigma_u^2) >= (1-theta)^2 d/(d+2), not yet formalised here. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (T d : ℕ) (q : Fin T) (z : Fin T → ℝ) (u : Fin d → ℝ),
  (∑ j, ∑ c, Ops.attendBackV (fun _ : Fin 1 => Ops.causalSoftmaxRow q z)
      (fun _ : Fin 1 => u) j c ^ 2) ≥ (∑ c, u c ^ 2) / (((q : ℕ) : ℝ) + 1)
""",
)

ATTENTION_SINGLE_KEY_ZERO = Claim(
    name="attention_single_key_zero",
    used_by="P0.3 necessity witness for K >= 2",
    statement=(
        "For K=1 the executed causal softmax backward row is identically zero, for every score and contrast. "
        "Thus the score-mediated W_q/W_k and q_norm/k_norm gradients vanish. This is a non-vacuity guard, not "
        "a hypothesis that restates a positive conclusion. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (z a : Fin 1 → ℝ) (j : Fin 1), Ops.causalSoftmaxBackRow (Fin.last 0) z a j = 0
""",
)

ATTENTION_ONE_DIM_NORM_VJP_ZERO = Claim(
    name="attention_one_dim_norm_vjp_zero",
    used_by="P0.3 necessity witness for d >= 2 when RMSNorm epsilon is zero",
    statement=(
        "In dimension d=1 with eps_norm=0 and a nonzero input, the executed `Ops.rmsnormGainVjp` is zero for every "
        "gain and output cotangent. Hence the W_q/W_k input-side gradients vanish after q/k norm. This proves "
        "that d>=2 is necessary rather than convenient. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (g dy x : Fin 1 → ℝ), x 0 ≠ 0 → Ops.rmsnormGainVjp 0 g dy x 0 = 0
""",
)

CLAIMS = (ATTENTION_VALUE_BACKWARD_ENERGY, ATTENTION_SINGLE_KEY_ZERO, ATTENTION_ONE_DIM_NORM_VJP_ZERO)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
