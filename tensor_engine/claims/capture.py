"""Formal claims supporting Muon input-capture certificates."""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "Capture"
LEAN_IMPORTS = ( "Mathlib.Analysis.SpecificLimits.Normed",
                "TensorEngine.Ops.Sinkhorn", "TensorEngine.Ops.Updates", "TensorEngine.OpsReal")
EXTRA_THEOREMS: tuple[str, ...] = ()

CAPTURE_FRAME = Claim(
    name="capture_frame",
    used_by=("capture.certificates (rule A: the own-input and dictionary capture bounds and kappa_in <= upper^2); "
             "calculus.ORTHOGONAL_INPUT_CAPTURE"),
    statement=("The executed Muon direction satisfies the stated lower Gram bound and upper operator bound; "
               "a row-wise input-frame gap yields the stated aggregate capture bound."),
    terms=(),
    constants=(("lower", F(17, 25)), ("upper", F(121, 100))),
    lean_identity="""
∀ (m n N k : ℕ) (eps γ : ℝ) (g : Fin m → Fin n → ℝ) (x : Fin N → Fin n → ℝ), 0 ≤ eps →
  (∀ u : Fin n → ℝ,
    {k_lower} ^ 2 * (∑ i, (∑ l, g i l * u l) ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
        ≤ ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 ∧
      ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 ≤ {k_upper} ^ 2 * ∑ l, u l ^ 2) ∧
  ((∀ i, γ * ∑ l, g i l ^ 2 ≤ ∑ j, (∑ l, g i l * x j l) ^ 2) →
    {k_lower} ^ 2 * γ * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
      ≤ ∑ j, ∑ i, (∑ l, Ops.orthogonalise k eps g i l * x j l) ^ 2)
""",
)

CAPTURE_DESCENT = Claim(
    name="capture_descent",
    used_by="capture.certificates (the depth obligation: <r, J_l U_l> >= 0 for first-update tangents)",
    statement="The executed Muon direction has the stated positive inner-product lower bound.",
    terms=(),
    constants=(("lower", F(17, 25)),),
    lean_identity="""
∀ (m n k : ℕ) (eps : ℝ) (g : Fin m → Fin n → ℝ), 0 ≤ eps →
  {k_lower} * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps)
    ≤ ∑ i, ∑ l, g i l * Ops.orthogonalise k eps g i l
""",
)

LINEAR_MEAN_DECOMPOSITION = Claim(
    name="linear_mean_decomposition",
    used_by=("capture.certificates (rule B: decomposition of the single-use plain linear weight VJP identified by "
             "pairing.FIRST_STEP_DESCENT into its position-mean term and centred remainder)"),
    statement=("The shared `Ops.linearWeightVjp` for one executed plain linear op splits exactly into its "
               "position-mean term and centred remainder."),
    terms=(),
    lean_identity="""
∀ (m n N : ℕ), 0 < N → ∀ (k : ℝ) (y : Fin N → Fin m → ℝ) (x : Fin N → Fin n → ℝ) (i : Fin m) (l : Fin n),
  Ops.linearWeightVjp k y x i l =
    (N : ℝ) * k * ((N : ℝ)⁻¹ * ∑ j, y j i) * ((N : ℝ)⁻¹ * ∑ j, x j l) +
      k * ∑ j, y j i * (x j l - (N : ℝ)⁻¹ * ∑ j', x j' l)
""",
)


def _ledger(constants, *, mu: float) -> float:
    """The identity's constant mu^2 / (1 - mu): old momentum's leak per unit q d / F."""
    return mu ** 2 / (1 - mu)


LEDGER_BOUND = Claim(
    name="momentum_ledger",
    used_by="capture.certificates (the persistence obligation's constant mu^2 / (1 - mu), the claim's evaluator)",
    statement="Nesterov momentum leakage outside the current input frame satisfies the stated ledger bound.",
    terms=(),
    evaluator=_ledger,
    lean_identity="""
∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (μ qmax dmax : ℝ) (T : ℕ) (G : ℕ → E) (P : E →ₗ[ℝ] E)
    (q d : ℕ → ℝ), 0 ≤ μ → μ < 1 →
  (1 - μ) • (G T + μ • ∑ s ∈ Finset.range (T + 1), μ ^ (T - s) • G s)
      = (1 - μ) • G T + μ • ∑ s ∈ Finset.range (T + 1), ((1 - μ) * μ ^ (T - s)) • G s ∧
  (P (G T) = 0 → (∀ s ∈ Finset.range (T + 1), ‖P (G s)‖ ≤ q s * ∑ k ∈ Finset.Ioc s T, d k) →
    ‖P ((1 - μ) • G T + μ • ∑ s ∈ Finset.range (T + 1), ((1 - μ) * μ ^ (T - s)) • G s)‖
      ≤ μ * ∑ s ∈ Finset.range (T + 1), (1 - μ) * μ ^ (T - s) * (q s * ∑ k ∈ Finset.Ioc s T, d k)) ∧
  ((∀ s, 0 ≤ q s ∧ q s ≤ qmax) → (∀ k, 0 ≤ d k ∧ d k ≤ dmax) →
    μ * ∑ s ∈ Finset.range (T + 1), (1 - μ) * μ ^ (T - s) * (q s * ∑ k ∈ Finset.Ioc s T, d k)
      ≤ μ ^ 2 / (1 - μ) * qmax * dmax)
""",
)

_CAUSAL_SHIFT = """∀ (T : ℕ) (s : Fin T → Fin T → ℝ) (c : Fin T → ℝ),
  Ops.causalSoftmax (fun i j => s i j + c i) = Ops.causalSoftmax s"""
_SHIFT = "∀ (n : ℕ) (s : Fin n → ℝ) (c : ℝ), Ops.softmaxRow (fun j => s j + c) = Ops.softmaxRow s"
# a shift of the keys' operand by b0 at every key position shifts each query's scores by a constant along the keys
_CONTRACT_SHIFT = """∀ (Tq Tk d : ℕ) (k : ℝ) (a : Fin Tq → Fin d → ℝ) (b : Fin Tk → Fin d → ℝ) (b0 : Fin d → ℝ),
  Ops.contract k a (fun j c => b j c + b0 c) = fun i j => Ops.contract k a b i j + (∑ c, a i c * b0 c) * k"""
# softmax weights p (rows summing to one) and inputs x whose every position has the same component c along v
_KEY_SOFTMAX_GRADIENT = """∀ (T dk n : ℕ) (p g : Fin T → Fin T → ℝ) (q : Fin T → Fin dk → ℝ) (x : Fin T → Fin n → ℝ)
    (v : Fin n → ℝ) (c : ℝ),
  (∀ i, ∑ j, p i j = 1) → (∀ j, ∑ l, x j l * v l = c) →"""
# the key projection's gradient through the softmax backward annihilates v
_POSITION_NULL = "∀ a, ∑ l, (∑ j, (∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a) * x j l) * v l = 0"

KEY_POSITION_NULL = Claim(
    name="key_position_null",
    used_by=("primitives.softmax.Softmax.invariance (KEYS: `causal_softmax_shift_invariant` for the causal mask, "
             "`softmax_shift_invariant` for none) and primitives.contract.Contract.invariance (POSITION on the keys' "
             "operand: `contract_key_shift`), which `onset.invariances` composes into capture's ``position_null``"),
    statement=("Per op: the causal and the unmasked softmax are invariant to row-constant score shifts, and "
               "`Ops.contract` maps a shift of the keys' operand by the same vector at every key position to a row-constant score "
               "shift (`contract_key_shift`). End to end (`key_gradient_annihilates_position_constants`, not read by "
               "a rule): for keys k_j = x_j W the key projection's gradient through the softmax backward annihilates "
               "every input direction v with x_j . v the same at every position. That chain is linear -> contract -> "
               "softmax only; the engine's composition also passes through reshape, scale, add and bias ops, which "
               "it does not cover."),
    terms=(),
    facts={"causal_softmax_shift_invariant": _CAUSAL_SHIFT, "softmax_shift_invariant": _SHIFT,
           "contract_key_shift": _CONTRACT_SHIFT,
           "key_gradient_annihilates_position_constants": _KEY_SOFTMAX_GRADIENT + "\n  " + _POSITION_NULL},
    lean_identity=("(" + _CAUSAL_SHIFT + ") ∧\n(" + _SHIFT + ") ∧\n(" + _CONTRACT_SHIFT + ") ∧\n"
                   + _KEY_SOFTMAX_GRADIENT) + """
  (∀ i, ∑ j, p i j * (g i j - ∑ j', p i j' * g i j') = 0) ∧
  (∀ a, ∑ j, ∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a = 0) ∧
  (""" + _POSITION_NULL + ")",
)

CONE_BOUND = Claim(
    name="depth_cone",
    used_by="capture.DEPTH_CONE_GEOMETRY (a pure inequality, tied to the engine only through that stated assumption)",
    statement="The weighted Kantorovich inequality gives the stated cone-coherence bound.",
    terms=(),
    lean_identity="""
∀ (r : ℕ) (w lam : Fin r → ℝ) (a b : ℝ), 0 < a → a ≤ b → (∀ i, 0 ≤ w i) → (∀ i, a ≤ lam i ∧ lam i ≤ b) →
  4 * a * b * (∑ i, w i) * (∑ i, w i * lam i ^ 2) ≤ (a + b) ^ 2 * (∑ i, w i * lam i) ^ 2
""",
)

TIED_COHERENCE = Claim(
    name="tied_coherence",
    used_by="capture.certificates (why the depth-tied shared-update obligation remains undetermined)",
    statement=("For every nonzero matrix and nonnegative damping, the executed five-step shared Muon direction "
               "descends on the sum of use-site gradients -G and 2G but ascends at the first use."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (eps : ℝ) (G : Fin m → Fin n → ℝ), 0 ≤ eps → G ≠ 0 →
  let u := Ops.orthogonalise 5 eps G
  0 < ∑ i, ∑ j, G i j * u i j ∧
  ∑ i, ∑ j, (-G i j) * u i j < 0 ∧
  0 < ∑ i, ∑ j, (2 * G i j) * u i j
""",
)


CLAIMS: tuple[Claim, ...] = (
    CAPTURE_FRAME,
    CAPTURE_DESCENT,
    LINEAR_MEAN_DECOMPOSITION,
    LEDGER_BOUND,
    KEY_POSITION_NULL,
    CONE_BOUND,
    TIED_COHERENCE,
)

__all__ = claim_exports(globals())
