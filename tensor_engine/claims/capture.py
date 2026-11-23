"""Formal claims supporting Muon input-capture certificates."""
from __future__ import annotations

from .core import Bounds, F, Claim, claim_exports

AREA = "Capture"
LEAN_IMPORTS = ( "Mathlib.Analysis.SpecificLimits.Normed",
                "TensorEngine.Ops.Sinkhorn", "TensorEngine.Ops.Updates", "TensorEngine.OpsReal")
EXTRA_THEOREMS: tuple[str, ...] = ()

CAPTURE_FRAME = Claim(
    name="capture_frame",
    bounds=Bounds.LOWER,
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
    bounds=Bounds.LOWER,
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

def _closed_form(filt) -> float:
    L = len(filt.taps)
    head = sum(k * abs(filt(k)) for k in range(L))
    return head + sum(abs(c) * abs(r) ** L * (L * (1 - abs(r)) + abs(r)) / (1 - abs(r)) ** 2 for c, r in filt.tails)


def _ledger(constants, *, filt, start=None) -> float:
    """The constant for ``filt`` (`linear_filter.Filter`, L = len(taps), rho_i = |r_i|), sum_{k < L} k |h_k| +
    sum_i |c_i| rho_i^L (L (1 - rho_i) + rho_i) / (1 - rho_i)^2 (sum_k k |h_k| when the tails' terms past the taps
    share a sign, an upper bound otherwise), plus the same closed form of ``start`` (e: the filtered gradient minus
    e_T G_0; None: no such term)."""
    return _closed_form(filt) + (0.0 if start is None else _closed_form(start))


LEDGER_BOUND = Claim(
    name="momentum_ledger",
    bounds=Bounds.UPPER,
    used_by="capture._persistence (the persistence obligation's constant for the executed filter normalised to unit "
            "DC gain, with its first-step term `Transform.zero_state_term`)",
    statement=("Momentum leakage outside the current input frame: for any filter of leading taps plus geometric tails "
               "run from a zero state, if each old gradient's projection is at most q_s times the input drift "
               "accumulated since step s, the projected filtered gradient is at most max q · max d times a closed form "
               "that equals sum_k k |h_k| when the tails' terms past the taps share a sign and bounds it otherwise. "
               "Subtracting a first-step term e_T G_0, e another such filter, adds e's closed form (e = 0: the bound "
               "alone)."),
    terms=(),
    evaluator=_ledger,
    lean_identity="""
∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (L n L' n' T : ℕ) (f f' : ℕ → ℝ) (c r : Fin n → ℝ)
    (c' r' : Fin n' → ℝ) (qmax dmax : ℝ) (G : ℕ → E) (P : E →ₗ[ℝ] E) (q d : ℕ → ℝ),
  let h : ℕ → ℝ := fun k => f k + if 1 ≤ k then ∑ i, c i * r i ^ k else 0
  let e : ℕ → ℝ := fun k => f' k + if 1 ≤ k then ∑ i, c' i * r' i ^ k else 0
  (∀ s ∈ Finset.range (T + 1), ‖P (G s)‖ ≤ q s * ∑ k ∈ Finset.Ioc s T, d k) →
  (∀ k, L ≤ k → f k = 0) → (∀ i, |r i| < 1) → (∀ k, L' ≤ k → f' k = 0) → (∀ i, |r' i| < 1) →
  (∀ s, 0 ≤ q s ∧ q s ≤ qmax) → (∀ k, 0 ≤ d k ∧ d k ≤ dmax) →
  ‖P (∑ s ∈ Finset.range (T + 1), h (T - s) • G s - e T • G 0)‖
    ≤ (∑ k ∈ Finset.range L, (k : ℝ) * |h k| +
        ∑ i, |c i| * |r i| ^ L * (L * (1 - |r i|) + |r i|) / (1 - |r i|) ^ 2 +
        (∑ k ∈ Finset.range L', (k : ℝ) * |e k| +
          ∑ i, |c' i| * |r' i| ^ L' * (L' * (1 - |r' i|) + |r' i|) / (1 - |r' i|) ^ 2)) * qmax * dmax
""",
)

_CAUSAL_SHIFT = """∀ (T : ℕ) (s : Fin T → Fin T → ℝ) (c : Fin T → ℝ),
  Ops.causalSoftmax (fun i j => s i j + c i) = Ops.causalSoftmax s"""

_SHIFT = """∀ (n : ℕ) (s : Fin n → ℝ) (c : ℝ),
  Ops.softmaxRow (fun j => s j + c) = Ops.softmaxRow s"""

_CONTRACT_SHIFT = """∀ (Tq Tk d : ℕ) (k : ℝ)
    (a : Fin Tq → Fin d → ℝ) (b : Fin Tk → Fin d → ℝ) (b0 : Fin d → ℝ),
  Ops.contract k a (fun j l => b j l + b0 l) =
    fun i j => Ops.contract k a b i j + (∑ l, a i l * b0 l) * k"""

_VISIBLE = """∀ (n : ℕ) (v : Fin n → Bool) (s : Fin n → ℝ) (c : ℝ),
  let w : Fin n → ℝ := fun j => if v j then Real.exp (s j) else 0
  let hasKey := (List.finRange n).any v
  Ops.softmaxOn v s =
      (if hasKey then some (fun j => w j / ∑ k, w k)
       else if n = 0 then some (fun _ => 0) else none) ∧
    Ops.softmaxOn v (fun j => s j + c) = Ops.softmaxOn v s ∧
    (Ops.softmaxOn v s).map (fun p => ∑ j, p j) =
      (if hasKey then some (1 : ℝ) else if n = 0 then some 0 else none)"""

_VJP_PRE = """∀ (T dk n : ℕ) (p g : Fin T → Fin T → ℝ)
    (q : Fin T → Fin dk → ℝ) (x : Fin T → Fin n → ℝ)
    (v : Fin n → ℝ) (c : ℝ),
  (∀ i, ∑ j, p i j = 1) → (∀ j, ∑ l, x j l * v l = c) → """

_NULL = """∀ a, ∑ l, (∑ j, (∑ i, p i j *
    (g i j - ∑ j', p i j' * g i j') * q i a) * x j l) * v l = 0"""

_VJP = _VJP_PRE + """(
  (∀ i, ∑ j, p i j * (g i j - ∑ j', p i j' * g i j') = 0) ∧
  (∀ a, ∑ j, ∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a = 0) ∧
  (""" + _NULL + "))"

KEY_POSITION_NULL = Claim(
    name="key_position_null",
    used_by=("primitives.softmax.Softmax.invariance (KEYS on defined rows: "
             "`softmax_shift_invariant`, `causal_softmax_shift_invariant` or "
             "`visible_softmax_shift_invariant`) and primitives.contract.Contract.invariance "
             "(POSITION on the keys' operand: `contract_key_shift`)"),
    statement=("A positive-length softmax row requires a visible finite key. Its weights sum to one and are "
               "invariant to a common visible-key shift (`visible_softmax_shift_invariant`). A common key-vector "
               "shift induces that row shift under contraction. The auxiliary VJP corollary annihilates directions "
               "whose projection is constant across keys."),
    terms=(),
    bounds=Bounds.EXACT,
    lean_identity=" ∧\n".join(f"({part})" for part in (_CAUSAL_SHIFT, _SHIFT, _CONTRACT_SHIFT, _VISIBLE, _VJP)),
    lean_scaling=None,
    facts={
        "causal_softmax_shift_invariant": _CAUSAL_SHIFT,
        "softmax_shift_invariant": _SHIFT,
        "contract_key_shift": _CONTRACT_SHIFT,
        "visible_softmax_shift_invariant": _VISIBLE,
        "key_gradient_annihilates_position_constants": _VJP_PRE + _NULL,
    },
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
