"""Formal claims supporting Muon input-capture certificates."""
from __future__ import annotations

from .core import Bounds, F, Claim, claim_exports
from ..assumptions import DEPTH_CONE_GEOMETRY, DICTIONARY_GAP, NORMALISATION_FLOOR, OWN_FRAME_GAP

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
∀ (m n N k : ℕ) (eps γ : ℝ) (g : Fin m → Fin n → ℝ) (x : Fin N → Fin n → ℝ) (hf_optimizer_eps_nonnegative : 0 ≤ eps),
  (∀ u : Fin n → ℝ,
    {k_lower} ^ 2 * (∑ i, (∑ l, g i l * u l) ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
        ≤ ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 ∧
      ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 ≤ {k_upper} ^ 2 * ∑ l, u l ^ 2) ∧
  (∀ (hp_own_frame_gap : ∀ i, γ * ∑ l, g i l ^ 2 ≤ ∑ j, (∑ l, g i l * x j l) ^ 2),
    {k_lower} ^ 2 * γ * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
      ≤ ∑ j, ∑ i, (∑ l, Ops.orthogonalise k eps g i l * x j l) ^ 2)
""",
    rests=(NORMALISATION_FLOOR, OWN_FRAME_GAP, DICTIONARY_GAP),
)

_F = "Real.sqrt (∑ i, ∑ l, g i l ^ 2)"

ATTAINED_DAMPING_FLOOR = Claim(
    name="attained_damping_floor",
    used_by=("assumptions.ATTAINED_STEP_MAGNITUDE entails assumptions.NORMALISATION_FLOOR (`calculus.deduplicated` "
             "drops the floor beside it at the same use)"),
    statement=("For the matrix g that the executed Muon direction `Ops.orthogonalise k eps g` normalises (eps >= 0, "
               "as `EngineOptimizer` requires; g is the filtered buffer, the floor's Y): with ||g||_F > 0 (an attained "
               "step is nonzero), `attained step magnitude`'s damping clause read at Muon's Frobenius damping, c eps <= "
               "||g||_F for a share c > 0 (any entry, column or singular-pair reading implies it: ||g||_F dominates "
               "each), is the `damped normalisation floor` ||g||_F / (||g||_F + eps) >= v0 at v0 = c / (1 + c). The "
               "implication is algebra; the reading is the step Lean does not check. The second conjunct is "
               "`capture_frame`'s corollary: with it that claim's lower bound "
               "(17/25)^2 ||g u||^2 / (||g||_F + eps)^2 on the executed direction's action is at least (17/25)^2 v0^2 "
               "||g u||^2 / ||g||_F^2 for every u. Without ||g||_F > 0 the implication fails (g = 0, eps = 0, where the "
               "floor's ratio is 0 in Lean's 0/0 = 0). "
               "Nondegenerate instance: g = 1 (1 x 1), eps = 1/2, c = 1 meets every hypothesis and the executed "
               "direction's action on u = 1 is positive at every k. Exact real arithmetic: the float execution matches "
               "it to rounding only (tests/test_lean_differential_updates.py)."),
    terms=(),
    entails=(("attained step magnitude", "damped normalisation floor"),),
    conditional_on=("attained step magnitude",),        # read only beside it (`Stated.deduplicates`)
    lean_identity=f"""
(∀ (m n k : ℕ) (eps c : ℝ) (g : Fin m → Fin n → ℝ) (hf_optimizer_eps_nonnegative : 0 ≤ eps),
  ∀ (hp_attained_step_magnitude : 0 < c) (hp_attained_step_magnitude : 0 < {_F}),
  (c * eps ≤ {_F} ↔ c / (1 + c) ≤ {_F} / ({_F} + eps)) ∧
  (∀ (hp_attained_step_magnitude : c * eps ≤ {_F}), ∀ u : Fin n → ℝ,
    (17 / 25) ^ 2 * (c / (1 + c)) ^ 2 * (∑ i, (∑ l, g i l * u l) ^ 2) / (∑ i, ∑ l, g i l ^ 2)
      ≤ ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2)) ∧
¬ (∀ (m n : ℕ) (eps c : ℝ) (g : Fin m → Fin n → ℝ), 0 ≤ eps → 0 < c →
  c * eps ≤ {_F} → c / (1 + c) ≤ {_F} / ({_F} + eps)) ∧
∀ k : ℕ, let g : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
  0 < {_F} ∧ 1 * (1 / 2 : ℝ) ≤ {_F} ∧ 0 < ∑ i, (∑ l, Ops.orthogonalise k (1 / 2) g i l * 1) ^ 2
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
∀ (m n k : ℕ) (eps : ℝ) (g : Fin m → Fin n → ℝ) (hf_optimizer_eps_nonnegative : 0 ≤ eps),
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
∀ (m n N : ℕ) (hr_at_least_one_term : 0 < N),
  ∀ (k : ℝ) (y : Fin N → Fin m → ℝ) (x : Fin N → Fin n → ℝ) (i : Fin m) (l : Fin n),
  Ops.linearWeightVjp k y x i l =
    (N : ℝ) * k * ((N : ℝ)⁻¹ * ∑ j, y j i) * ((N : ℝ)⁻¹ * ∑ j, x j l) +
      k * ∑ j, y j i * (x j l - (N : ℝ)⁻¹ * ∑ j', x j' l)
""",
)

def _closed_form(filt) -> float:
    L = len(filt.taps)
    head = sum(k * abs(filt(k)) for k in range(L))
    return head + sum(abs(c) * abs(r) ** L * (L * (1 - abs(r)) + abs(r)) / (1 - abs(r)) ** 2 for c, r in filt.tails)


def _ledger(constants, *, filt, start=None) -> float:  # boundary: float — numeric bound of a float filter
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
_SHIFT = "∀ (n : ℕ) (s : Fin n → ℝ) (c : ℝ), Ops.softmaxRow (fun j => s j + c) = Ops.softmaxRow s"
# a shift of the keys' operand by b0 at every key position shifts each query's scores by a constant along the keys
_CONTRACT_SHIFT = """∀ (Tq Tk d : ℕ) (k : ℝ) (a : Fin Tq → Fin d → ℝ) (b : Fin Tk → Fin d → ℝ) (b0 : Fin d → ℝ),
  Ops.contract k a (fun j c => b j c + b0 c) = fun i j => Ops.contract k a b i j + (∑ c, a i c * b0 c) * k"""
# softmax weights p (rows summing to one) and inputs x whose every position has the same component c along v
_KEY_SOFTMAX_GRADIENT = """∀ (T dk n : ℕ) (p g : Fin T → Fin T → ℝ) (q : Fin T → Fin dk → ℝ) (x : Fin T → Fin n → ℝ)
    (v : Fin n → ℝ) (c : ℝ),
  ∀ (hd_weights_sum_to_one : ∀ i, ∑ j, p i j = 1) (hd_position_constant : ∀ j, ∑ l, x j l * v l = c),"""
# the key projection's gradient, the softmax VJP written inline (not Ops's backward maps), annihilates v
_POSITION_NULL = "∀ a, ∑ l, (∑ j, (∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a) * x j l) * v l = 0"

KEY_POSITION_NULL = Claim(
    name="key_position_null",
    bounds=Bounds.EXACT,
    used_by=("primitives.softmax.Softmax.invariance (KEYS: `causal_softmax_shift_invariant` for the causal mask, "
             "`softmax_shift_invariant` for none) and primitives.contract.Contract.invariance (POSITION on the keys' "
             "operand: `contract_key_shift`), per op only: `onset.invariances` composing them through other ops into "
             "``position_null`` is not credited here"),
    statement=("Per op: the causal and the unmasked softmax are invariant to row-constant score shifts, and "
               "`Ops.contract` maps a shift of the keys' operand by the same vector at every key position to a "
               "row-constant score shift (`contract_key_shift`). End to end "
               "(`key_gradient_annihilates_position_constants`, not read by a rule): for keys k_j = x_j W, rows p_i "
               "summing to one, any upstream g and queries q, the explicit formula sum_j (sum_i p_ij (g_ij - "
               "sum_j' p_ij' g_ij') q_i) x_j for the key projection's gradient (the softmax VJP written inline, not "
               "Ops's executable backward maps) annihilates every input direction v with x_j . v the same at every "
               "position. That chain is linear -> contract -> softmax only and no rule reads it: the engine's composition "
               "(`onset.invariances`, also through reshape, scale, offset, add and bias ops) is uncredited."),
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
∀ (r : ℕ) (w lam : Fin r → ℝ) (a b : ℝ)
    (hp_depth_cone_geometry : 0 < a) (hp_depth_cone_geometry : a ≤ b),
  (∀ i, 0 ≤ w i) → ∀ (hp_depth_cone_geometry : ∀ i, a ≤ lam i ∧ lam i ≤ b),
  4 * a * b * (∑ i, w i) * (∑ i, w i * lam i ^ 2) ≤ (a + b) ^ 2 * (∑ i, w i * lam i) ^ 2
""",
    rests=(DEPTH_CONE_GEOMETRY,),
)

TIED_COHERENCE = Claim(
    name="tied_coherence",
    used_by="capture.certificates (why the depth-tied shared-update obligation remains undetermined)",
    statement=("For every nonzero matrix and nonnegative damping, the executed five-step shared Muon direction "
               "descends on the sum of use-site gradients -G and 2G but ascends at the first use."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (eps : ℝ) (G : Fin m → Fin n → ℝ) (hf_optimizer_eps_nonnegative : 0 ≤ eps), G ≠ 0 →
  let u := Ops.orthogonalise 5 eps G
  0 < ∑ i, ∑ j, G i j * u i j ∧
  ∑ i, ∑ j, (-G i j) * u i j < 0 ∧
  0 < ∑ i, ∑ j, (2 * G i j) * u i j
""",
)


CLAIMS: tuple[Claim, ...] = (
    CAPTURE_FRAME,
    ATTAINED_DAMPING_FLOOR,
    CAPTURE_DESCENT,
    LINEAR_MEAN_DECOMPOSITION,
    LEDGER_BOUND,
    KEY_POSITION_NULL,
    CONE_BOUND,
    TIED_COHERENCE,
)

__all__ = claim_exports(globals())
