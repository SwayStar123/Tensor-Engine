"""Nondegeneracy in training: descent pairing of each optimizer transform with the gradient (the first step's change is nonzero).

For one linear op, a step dW = -eta T(G) changes the loss to first order by -eta <G, T(G)> (`first_step_descent`).
Each calculus transform T (`tensor_engine/calculus.py`, executed by `calculus.executed_transforms`) pairs positively
with the gradient at its first live step: <G, T(G)> > 0 whenever G != 0 (one claim per transform below), so the
first step always does something. Momentum / Adam at later steps does NOT pair with the current gradient in
general (`momentum_late_step_no_pairing`, plan risk R5): only step 1 (the onset step) is certified; for stationary
gradients the steady-state buffer does pair, in expectation (`momentum_steady_state_pairing`). A readout's coherent
action is, to first order, its upstream parameters' own descent pairing (`readout_pairing`). A parameter
whose gradient is identically zero never moves (`zero_gradient_fixed_point`, the zero-init deadlock). All of this
is for unconstrained parameters: on a sphere (retraction after the step) the first-order change is
-<P_T G, u> with the tangent gradient P_T G (`sphere_step_pairing`); SGD still descends, sign / Adam / Lion / Muon
can ascend (`sphere_step_no_pairing`).

The claims are about the mathematical transforms (Mathlib matrices, `cfc`) and, where the code is executed, about
the recursions of the transforms’ `execute` methods (zero-initialised EMAs, bias correction by 1 - beta^t, the same operation
order) and the executable `Ops.orthogonalise` (Muon's Newton-Schulz). None has an exponent reading: they are
lower bounds (nonvanishing) for the nondegeneracy workstream, not rules. tests/test_claims_pairing.py compares
them with the executed code.

Lean: statements generated into `formal/TensorEngine/Generated/Pairing.lean`; proofs in
`formal/TensorEngine/Proofs/Pairing.lean`."""
from __future__ import annotations

from ..assumptions import DIFFERENTIABLE_AT_THE_STEP, STATIONARY_GRADIENTS
from .core import B1_RANGE, B2_RANGE, Bounds, Claim, PROBABILITY, beta_hypotheses, claim_exports  # noqa: F401
from .updates import NEWTON_SCHULZ_BAND

_BAND_STEPS = NEWTON_SCHULZ_BAND.value("steps")       # the Newton-Schulz steps from which the band holds

AREA = "Pairing"
# Lean modules the generated statements import: the executable Newton-Schulz `Ops.orthogonalise` and the gain ops over ℝ
LEAN_IMPORTS: tuple[str, ...] = (
                                 "Mathlib.Analysis.Matrix.HermitianFunctionalCalculus", "Mathlib.Basic.Real.Sign", "Mathlib.Probability.Moments.Basic",
                                 "Mathlib.MeasureTheory.Function.L2Space",
                                 "TensorEngine.Ops.Updates", "TensorEngine.OpsReal.Elementwise")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_NOT_ROUTED = "nondegeneracy (training does something; not routed: a lower bound, no exponent reading)"
# appended to every pairing statement about the step dW = -eta T(G) applied as is
_FREE = (" UNCONSTRAINED parameters only (the step applied as is): on a sphere (calculus.Sphere, "
         "`torch_optim.EngineOptimizer` with sphere=True: HyperP / nGPT / synthesis) the retraction removes the "
         "radial part, the pairing is with the tangent gradient, and sign / Adam / Lion / Muon steps can ascend "
         "(`sphere_step_pairing`, `sphere_step_no_pairing`).")

# ------------------------------------------------------------------------------------------------ one linear op

FIRST_STEP_DESCENT = Claim(
    name="first_step_descent",
    used_by=f"{_NOT_ROUTED}: the change of the loss under a step dW = -eta T(G) of one linear op is -eta <G, T(G)>",
    statement=("One linear op y_q = `Ops.linear` k W x_q applied at P positions q (inputs x_q), output gradients "
               "delta_q = dL/dy_q, weight gradient G = `Ops.linearWeightVjp` k delta x (what torch autograd computes for "
               "the executed `torch_ops.linear`, checked in tests/test_claims_pairing.py). For any step direction D "
               "(D = T(G) for an optimizer transform T): (i) the op is linear in W, so the change of its output "
               "under W -> W - eta D is exactly -eta `Ops.linear` k D x_q (first-step lr homogeneity: the output "
               "change is linear in eta, no higher order for the op itself); (ii) sum_q <delta_q, linear k D x_q> "
               "= <G, D>_F (exact); (iii) for any loss L of the outputs, differentiable at the current outputs "
               "with gradient delta (HasFDerivAt, the derivative represented by delta), "
               "d/d eta L(outputs at W - eta D) at eta = 0 is -<G, D>_F (PROVED as HasDerivAt). So the first-order "
               "change of the loss is -eta <G, T(G)>, a descent iff the transform pairs positively with G (the "
               "per-transform pairing claims below). Exact; the loss's higher-order terms (curvature) are not "
               "bounded here." + _FREE),
    terms=(),
    lean_identity="""
∀ (P m n : ℕ) (k η : ℝ) (W D : Fin m → Fin n → ℝ) (x : Fin P → Fin n → ℝ) (δ : Fin P → Fin m → ℝ),
  (∀ q i, Ops.linear k (fun i' j => W i' j - η * D i' j) (x q) i
      = Ops.linear k W (x q) i - η * Ops.linear k D (x q) i) ∧
  (∑ q, ∑ i, δ q i * Ops.linear k D (x q) i = ∑ i, ∑ j, Ops.linearWeightVjp k δ x i j * D i j) ∧
  (∀ (ℓ : (Fin P → Fin m → ℝ) → ℝ) (ℓ' : (Fin P → Fin m → ℝ) →L[ℝ] ℝ),
    HasFDerivAt ℓ ℓ' (fun q => Ops.linear k W (x q)) →
    ∀ (hd_gradient_coordinates : (∀ h, ℓ' h = ∑ q, ∑ i, δ q i * h q i)),
    HasDerivAt (fun e : ℝ => ℓ (fun q => Ops.linear k (fun i j => W i j - e * D i j) (x q)))
      (-(∑ i, ∑ j, Ops.linearWeightVjp k δ x i j * D i j)) 0)
""",
)

# ------------------------------------------------------------------------------------------------ Identity

SGD_PAIRING = Claim(
    name="sgd_pairing",
    used_by=f"{_NOT_ROUTED}: calculus.Identity (SGD, executed `calculus.Identity.execute`)",
    statement=("SGD with the executed momentum buffer M_{t+1} = b M_t + G_t (zero-initialised, `calculus.Identity.execute`, "
               "any b): the first step's direction is M_1 = G_0, so <G_0, M_1>_F = ||G_0||_F^2 >= 0, and > 0 "
               "whenever G_0 != 0 (exact). Without momentum (b = 0) every step pairs this way: <G_t, M_{t+1}> = "
               "||G_t||_F^2. With b > 0 later steps need not pair with the current gradient "
               "(`momentum_late_step_no_pairing`)." + _FREE),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (b : ℝ) (G M : ℕ → Fin m → Fin n → ℝ),
  ∀ (hd_zero_state : (∀ i j, M 0 i j = 0)) (hd_moment_update : (∀ t i j, M (t + 1) i j = b * M t i j + G t i j)),
  (∑ i, ∑ j, G 0 i j * M 1 i j = ∑ i, ∑ j, G 0 i j ^ 2) ∧
  (G 0 ≠ 0 → 0 < ∑ i, ∑ j, G 0 i j * M 1 i j) ∧
  (b = 0 → ∀ t, ∑ i, ∑ j, G t i j * M (t + 1) i j = ∑ i, ∑ j, G t i j ^ 2)
""",
)

GAIN_SGD_STEP = Claim(
    name="gain_sgd_step",
    used_by=f"{_NOT_ROUTED}: SGD on a norm gain (coefficient_certificates._update_coefficient)",
    statement=("An unconstrained gain w = k g as executed (`Ops.gainMul`, gradient k `Ops.gainVjpW` delta x): an SGD "
               "step changes output i by exactly -eta k^2 delta_i x_i^2. With delta_i independent of x_i, x_i^2 in L^2 "
               "and lower bounds d <= E delta_i^2, 0 <= v <= E x_i^2 shared by every coordinate: sum_i E change_i^2 "
               ">= n eta^2 k^4 d v^2 (Jensen: E x^4 >= (E x^2)^2). `gain_sgd_step_witness`: independent nonconstant "
               "two-point delta, x with E x^4 = 8 > 4 = (E x^2)^2."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (k η d v : ℝ) (g : Fin n → ℝ) (δ x : Fin n → Ω → ℝ),
  let change := fun ω i =>
    Ops.gainMul (x i ω) (k * (g i - η * (k * Ops.gainVjpW (K := 1) (fun _ j => δ j ω) (fun _ j => x j ω) i)))
      - Ops.gainMul (x i ω) (k * g i)
  (∀ ω i, change ω i = -(η * k ^ 2 * δ i ω * x i ω ^ 2)) ∧
  ((∀ i, IndepFun (δ i) (x i)) → (∀ i, MemLp (δ i) 2) → (∀ i, MemLp (fun ω => x i ω ^ 2) 2) →
    (∀ i, d ≤ ∫ ω, (δ i ω) ^ 2) → 0 ≤ v → (∀ i, v ≤ ∫ ω, (x i ω) ^ 2) →
    η ^ 2 * k ^ 4 * d * v ^ 2 * n ≤ ∑ i, ∫ ω, (change ω i) ^ 2)
""",
)

# ------------------------------------------------------------------------------------------------ Elementwise

SIGN_PAIRING = Claim(
    name="sign_pairing",
    used_by=f"{_NOT_ROUTED}: calculus.Elementwise(damped=False) (sign descent / Lion, executed `calculus.Elementwise.execute`)",
    statement=("The executed Lion / sign step u = sign(m b1 + g (1 - b1)) (torch.sign, sign(0) = 0; "
               "`calculus.Elementwise.execute`) with b1 < 1, at the first step (zero-initialised m) or without momentum "
               "(b1 = 0): u = sign(G), so <G, u>_F = sum_ij |G_ij| = ||G||_1 (exact), which is >= ||G||_F "
               "((sum |G|)^2 >= sum G^2) and > 0 whenever G != 0. Later steps with b1 > 0 need not pair "
               "(`momentum_late_step_no_pairing`)." + _FREE),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (b1 : ℝ) (G Mo : Fin m → Fin n → ℝ) (hf_rendered_beta : b1 < 1), (b1 = 0 ∨ Mo = 0) →
  (∑ i, ∑ j, G i j * Real.sign (Mo i j * b1 + G i j * (1 - b1)) = ∑ i, ∑ j, |G i j|) ∧
  (∑ i, ∑ j, G i j ^ 2 ≤ (∑ i, ∑ j, |G i j|) ^ 2) ∧
  (G ≠ 0 → 0 < ∑ i, ∑ j, |G i j|)
""",
)

ADAM_FIRST_STEP_PAIRING = Claim(
    name="adam_first_step_pairing",
    used_by=("coefficient_certificates (Adam step 1 update coefficients); calculus.Elementwise (Adam, executed "
             "`calculus.Elementwise.execute`)"),
    statement=("The executed Adam direction U_t = (M_t / (1 - b1^t)) / (sqrt(V_t / (1 - b2^t)) + eps) with "
               "zero-initialised EMAs M_{t+1} = b1 M_t + (1 - b1) G_t, V_{t+1} = b2 V_t + (1 - b2) G_t^2 "
               "(`calculus.Elementwise.execute`, entrywise), 0 <= b1 < 1, 0 <= b2 < 1, eps >= 0 (every conclusion holds at b2 = 0: V_1 = G_0^2, and the b1 = 0 pairing needs only a denominator >= 0). Step 1: U_1 = G_0 / (|G_0| + "
               "eps) entrywise (exact), so <G_0, U_1>_F = sum G^2 / (|G| + eps) >= 0, > 0 whenever G_0 != 0, at least "
               "||G_0||_1^2 / (||G_0||_1 + nnz(G_0) eps) (Cauchy-Schwarz over the nonzero entries), and every nonzero "
               "entry with eps <= |G_ij| has |U_ij| >= 1/2 and G_ij U_ij >= |G_ij| / 2. Without momentum (b1 = 0) EVERY "
               "step pairs entrywise: G_t U_{t+1} >= 0, > 0 where G_t != 0 (the denominator sqrt(V) + eps >= 0 whatever "
               "the past gradients); no lower bound relative to |G_t| holds then (a large past V shrinks the step). "
               "With b1 > 0, steps t >= 2 need not pair (`momentum_late_step_no_pairing`). In Lean 0/0 = 0; the "
               "executed torch code gives NaN for an entry with G = 0 when eps = 0 (eps > 0 in every executed config)." + _FREE),
    terms=(),
    betas=(B1_RANGE, B2_RANGE),
    lean_identity=f"""
∀ (m n : ℕ) (b1 b2 ε : ℝ), {beta_hypotheses((B1_RANGE, B2_RANGE))} → ∀ (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (G M V U : ℕ → Fin m → Fin n → ℝ),
    ∀ (hd_zero_state : (∀ i j, M 0 i j = 0)) (hd_zero_state : (∀ i j, V 0 i j = 0)),
    ∀ (hd_moment_update : (∀ t i j, M (t + 1) i j = b1 * M t i j + (1 - b1) * G t i j)),
    ∀ (hd_moment_update : (∀ t i j, V (t + 1) i j = b2 * V t i j + (1 - b2) * G t i j ^ 2)),
    ∀ (hd_adam_direction : (∀ t i j, U t i j = (M t i j / (1 - b1 ^ t)) / (Real.sqrt (V t i j / (1 - b2 ^ t)) + ε))),
    (∀ i j, U 1 i j = G 0 i j / (|G 0 i j| + ε)) ∧
    0 ≤ ∑ i, ∑ j, G 0 i j * U 1 i j ∧
    (G 0 ≠ 0 → 0 < ∑ i, ∑ j, G 0 i j * U 1 i j) ∧
    (∑ i, ∑ j, |G 0 i j|) ^ 2 / (∑ i, ∑ j, |G 0 i j| + (∑ i, ∑ j, if G 0 i j = 0 then (0 : ℝ) else 1) * ε) ≤
      ∑ i, ∑ j, G 0 i j * U 1 i j ∧
    (∀ i j, G 0 i j ≠ 0 → ε ≤ |G 0 i j| → 1 / 2 ≤ |U 1 i j| ∧ |G 0 i j| / 2 ≤ G 0 i j * U 1 i j) ∧
    (b1 = 0 → ∀ t i j, 0 ≤ G t i j * U (t + 1) i j ∧ (G t i j ≠ 0 → 0 < G t i j * U (t + 1) i j))
""",
)

MOMENTUM_LATE_STEP_NO_PAIRING = Claim(
    name="momentum_late_step_no_pairing",
    used_by=(f"{_NOT_ROUTED}: why only the onset step is certified (plan risk R5): SGD momentum, Adam and Lion with "
             "momentum at step 2"),
    statement=("A NEGATIVE result (the honest limit of the pairing claims): with momentum, the step at t >= 2 need "
               "not pair with the current gradient. For every b > 0 (SGD momentum M_{t+1} = b M_t + g_t), every "
               "0 < b1 < 1, 0 < b2 < 1, eps >= 0 (Adam, the executed recursion and bias correction) and every "
               "0 < b1, b2 < 1 (Lion: u_t = sign(M_t b1 + g_t (1 - b1)), M_{t+1} = b2 M_t + (1 - b2) g_t) there are "
               "scalar gradients g_0 = 1, g_1 = -c (c small: b/2, b1/2, b1 (1 - b2)/2) whose second step has "
               "g_1 u_2 < 0: the step moves AGAINST the current gradient (the first-order loss change on the "
               "current batch is positive). The witness is not stationary (a large gradient, then a small opposite "
               "one, read through a zero-initialised buffer). So a lower bound on |<G_t, T_t>| for t >= 2 needs "
               "stationarity (an assumption: second-moment stationary gradients over the memory window, read in "
               "steady state, `momentum_steady_state_pairing`; oscillation alone is harmless for the linear EMA, "
               "SGD's buffer and Adam's numerator; Adam's direction, Lion, which can anti-pair on stationary "
               "alternating gradients, and Muon are not covered), and the engine "
               "certifies step 1 (or the onset step) only. Muon's Nesterov "
               "momentum behaves the same way (checked numerically in tests/test_claims_pairing.py, not proved)."),
    terms=(),
    lean_identity="""
(∀ b : ℝ, 0 < b → ∃ g : ℕ → ℝ, ∀ M : ℕ → ℝ, M 0 = 0 → (∀ t, M (t + 1) = b * M t + g t) → g 1 * M 2 < 0) ∧
(∀ b1 b2 ε : ℝ, 0 < b1 → ∀ (hf_optimizer_betas : b1 < 1), 0 < b2 → ∀ (hf_optimizer_betas : b2 < 1)
  (hf_nonnegative_eps : 0 ≤ ε),
  ∃ g : ℕ → ℝ, ∀ M V : ℕ → ℝ, M 0 = 0 → V 0 = 0 →
    (∀ t, M (t + 1) = b1 * M t + (1 - b1) * g t) → (∀ t, V (t + 1) = b2 * V t + (1 - b2) * g t ^ 2) →
    g 1 * ((M 2 / (1 - b1 ^ 2)) / (Real.sqrt (V 2 / (1 - b2 ^ 2)) + ε)) < 0) ∧
(∀ b1 b2 : ℝ, 0 < b1 → ∀ (hf_rendered_beta : b1 < 1), 0 < b2 → ∀ (hf_rendered_beta : b2 < 1),
  ∃ g : ℕ → ℝ, ∀ M : ℕ → ℝ, M 0 = 0 → (∀ t, M (t + 1) = b2 * M t + (1 - b2) * g t) →
    g 1 * Real.sign (M 1 * b1 + g 1 * (1 - b1)) < 0)
""",
)

_EMA_A = "∑' k, b ^ k * c k"
_EMA_HYPOTHESES = """∀ (hf_optimizer_betas : 0 ≤ b), ∀ (hf_optimizer_betas : b < 1),
  ∀ (hp_stationary_gradients : ∀ t s : ℤ, {pair} = c (t - s).natAbs),
  ∀ (hp_stationary_gradients : ∀ t : ℤ, HasSum (fun k : ℕ => ((1 - b) * b ^ k) • G (t - k)) (m t))"""

MOMENTUM_STEADY_STATE_PAIRING = Claim(
    name="momentum_steady_state_pairing",
    bounds=Bounds.LOWER,
    used_by=(f"{_NOT_ROUTED}: the steady-state EMA of `calculus.Identity` (the buffer M = m / (1 - b)) and of "
             "`calculus.Elementwise` (Adam's numerator m) pairs with the current gradient under stationarity; the "
             "late-step clause of assumptions.ATTAINED_STEP_ACTION and ATTAINED_ACCUMULATED_UPDATE"),
    statement=("Gradients G_t (t in Z) in a real inner product space (random vectors in L^2 with <X, Y> = E<X, Y>: "
               "every pairing below is an expectation, every cosine a ratio of expectations, not a pathwise sign), "
               "wide-sense stationary: <G_t, G_s> = c(|t - s|) (the premise; S = c(0) = E|G|^2). The steady-state EMA "
               "m_t = (1 - b) sum_{k >= 0} b^k G_{t-k} (convergent in norm; 0 <= b < 1), with A S = sum_k b^k c(k): "
               "(1) E<G_t, m_t> = (1 - b) S A; (2) E|m_t|^2 = S (1 - b)/(1 + b) (2A - 1); (3) 1/(1 + b) <= A <= "
               "1/(1 - b), so the expected pairing is positive for every stationary sequence with S > 0, oscillating and "
               "rotating ones included (SGD's buffer M = m/(1 - b): E<G, M> >= S/(1 + b) >= S/2); (4) sqrt(1 - b^2) "
               "<= E<G_t, m_t> / sqrt(E|G_t|^2 E|m_t|^2) <= 1. No spectral representation is assumed: (3) and (4) "
               "are Cauchy-Schwarz between G_t and m_t and (A - S)^2 >= 0. The second conjunct is (1), (2) and the "
               "lower bound of (4) for G_t, m_t in L^2(mu; R^d), the pairings written as integrals. Third conjunct (non-vacuity on an "
               "oscillating history): alternating G_t = (-1)^t is stationary with c(k) = (-1)^k, its steady-state EMA "
               "exists, and A = 1/(1 + b): the lower bound of (3) is attained. Not covered: the zero-initialised "
               "buffer before its memory window has passed (it can anti-pair, `momentum_late_step_no_pairing`); "
               "non-stationary gradients; Adam's denominator (v is not in the statement), Lion's sign and Muon's "
               "orthogonalisation of the buffer. The slow memory class (1 - b -> 0 along a scaled axis, "
               "`calculus.MemoryClass`): the floor sqrt(1 - b^2) of (4) tends to 0, so stationarity alone gives no "
               "Theta(1) floor on the cosine there; that sqrt(1 - b^2) is attained by uncorrelated gradients (A = 1) is not formalised."),
    terms=(),
    lean_identity=f"""
(∀ {{E : Type*}} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (b : ℝ) (c : ℕ → ℝ) (G m : ℤ → E),
  {_EMA_HYPOTHESES.format(pair="inner ℝ (G t) (G s)")},
  ∀ t : ℤ,
    inner ℝ (G t) (m t) = (1 - b) * {_EMA_A} ∧
    ‖m t‖ ^ 2 = (1 - b) / (1 + b) * (2 * {_EMA_A} - c 0) ∧
    c 0 / (1 + b) ≤ {_EMA_A} ∧ {_EMA_A} ≤ c 0 / (1 - b) ∧
    Real.sqrt (1 - b ^ 2) * (‖G t‖ * ‖m t‖) ≤ inner ℝ (G t) (m t) ∧
    inner ℝ (G t) (m t) ≤ ‖G t‖ * ‖m t‖) ∧
(∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (d : ℕ) (b : ℝ) (c : ℕ → ℝ)
    (G m : ℤ → Lp (EuclideanSpace ℝ (Fin d)) 2 μ),
  {_EMA_HYPOTHESES.format(pair="∫ ω, inner ℝ (G t ω) (G s ω) ∂μ")},
  ∀ t : ℤ,
    ∫ ω, inner ℝ (G t ω) (m t ω) ∂μ = (1 - b) * {_EMA_A} ∧
    ∫ ω, ‖m t ω‖ ^ 2 ∂μ = (1 - b) / (1 + b) * (2 * {_EMA_A} - c 0) ∧
    Real.sqrt (1 - b ^ 2) * (Real.sqrt (∫ ω, ‖G t ω‖ ^ 2 ∂μ) * Real.sqrt (∫ ω, ‖m t ω‖ ^ 2 ∂μ))
      ≤ ∫ ω, inner ℝ (G t ω) (m t ω) ∂μ) ∧
(∀ b : ℝ, ∀ (hf_optimizer_betas : 0 ≤ b), ∀ (hf_optimizer_betas : b < 1), ∃ (c : ℕ → ℝ) (G m : ℤ → ℝ),
  (∀ t s : ℤ, inner ℝ (G t) (G s) = c (t - s).natAbs) ∧
  (∀ t : ℤ, HasSum (fun k : ℕ => ((1 - b) * b ^ k) • G (t - k)) (m t)) ∧
  G 1 = -G 0 ∧ c 0 = 1 ∧ {_EMA_A} = 1 / (1 + b))
""",
    rests=(STATIONARY_GRADIENTS,),
)

_READOUT_LOSS = "(fun V' => ∑ b, ℓ b (Ops.linear k W (x b V')))"
_READOUT_STEP = "∑ b, ∑ i, g b i * Ops.linear k W (Dx b (fun v => -(η v • T v (G v)))) i"

READOUT_PAIRING = Claim(
    name="readout_pairing",
    bounds=Bounds.LOWER,
    used_by=(f"{_NOT_ROUTED}: the first-order term of the coherence coefficient that "
             "`assumptions.readout_coherence` states (the readout's weight acting on its input's change, read with "
             "the coherent gain of claims.PROPAGATION_SPLIT)"),
    statement=("A readout f_b = `Ops.linear` k W x_b(V) on a batch b < B, its features x_b functions of the upstream "
               "parameters V = (V_v) alone (they do not read W; W is held fixed), a loss sum_b l_b(f_b) that V reaches "
               "only through this readout, cotangents g_b = dl_b/df_b, upstream gradients G_v = dL/dV_v (the "
               "gradient of that loss; x_b, l_b and the loss differentiable at the current point: the premise). For "
               "every direction dV: sum_b <g_b, W Dx_b[dV]> = sum_v <G_v, dV_v> (the chain rule, read backwards). "
               "For one step dV_v = -eta_v T_v(G_v) of any transforms T_v: sum_b <g_b, W Dx_b[dV]> = -sum_v eta_v "
               "<G_v, T_v(G_v)>, so it is at most -sum_v p_v for any lower bounds p_v <= eta_v <G_v, T_v(G_v)> of "
               "the upstream descent pairings (the per-transform pairing claims of this module: ||G_v||_F^2 for SGD, "
               "||G_v||_1 for a sign step): the coherent action of the readout on its input's first-order change "
               "is the upstream steps' own loss pairing, nonzero and against the cotangent whenever every upstream "
               "term eta_v <G_v, T_v(G_v)> is >= 0 and some is > 0; no lower bound uniform in the width is proved. "
               "Any init scale of W, any loss, batch, depth and activation; no sign argument. First "
               "order in the step only: at finite step constants the second-order remainder is not bounded (the "
               "coefficient can vanish at isolated constants, docs/findings_log.md 2026-10-31); the batch is covered "
               "in aggregate (the sum over b), not per sample. Not covered: features that read W (a tied readout), "
               "a loss that V also reaches around the readout (the pairing is then with this use's backward part "
               "only), a point where a feature is not differentiable (a relu kink). Last conjunct (non-vacuity on a "
               "nonlinear feature): x(V) = V^2 at V = 1, W = 1, l(f) = f, SGD at unit lr: G = 2 and the pairing is "
               "-4."),
    terms=(),
    lean_identity=f"""
(∀ {{ι : Type*}} [Fintype ι] {{E : Type*}} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (B n o : ℕ) (k : ℝ)
    (W : Fin o → Fin n → ℝ) (x : Fin B → (ι → E) → Fin n → ℝ) (Dx : Fin B → (ι → E) →L[ℝ] (Fin n → ℝ))
    (ℓ : Fin B → (Fin o → ℝ) → ℝ) (ℓ' : Fin B → (Fin o → ℝ) →L[ℝ] ℝ) (g : Fin B → Fin o → ℝ)
    (V G : ι → E) (L' : (ι → E) →L[ℝ] ℝ),
  ∀ (hp_differentiable_at_the_step : ∀ b, HasFDerivAt (x b) (Dx b) V),
  ∀ (hp_differentiable_at_the_step : ∀ b, HasFDerivAt (ℓ b) (ℓ' b) (Ops.linear k W (x b V))),
  ∀ (hd_gradient_coordinates : ∀ b h, ℓ' b h = ∑ i, g b i * h i),
  ∀ (hp_differentiable_at_the_step : HasFDerivAt {_READOUT_LOSS} L' V),
  ∀ (hd_gradient_coordinates : ∀ dV, L' dV = ∑ v, inner ℝ (G v) (dV v)),
    (∀ dV : ι → E, ∑ b, ∑ i, g b i * Ops.linear k W (Dx b dV) i = ∑ v, inner ℝ (G v) (dV v)) ∧
    ∀ (η : ι → ℝ) (T : ι → E → E),
      {_READOUT_STEP} = -∑ v, η v * inner ℝ (G v) (T v (G v)) ∧
      ∀ p : ι → ℝ, ∀ (hd_pairing_lower_bound : ∀ v, p v ≤ η v * inner ℝ (G v) (T v (G v))),
        ∑ v, p v ≤ -{_READOUT_STEP}) ∧
(∃ (x : Fin 1 → (Fin 1 → ℝ) → Fin 1 → ℝ) (Dx : Fin 1 → (Fin 1 → ℝ) →L[ℝ] (Fin 1 → ℝ))
    (ℓ : Fin 1 → (Fin 1 → ℝ) → ℝ) (ℓ' : Fin 1 → (Fin 1 → ℝ) →L[ℝ] ℝ) (g : Fin 1 → Fin 1 → ℝ)
    (V G : Fin 1 → ℝ) (L' : (Fin 1 → ℝ) →L[ℝ] ℝ),
  (∀ b, HasFDerivAt (x b) (Dx b) V) ∧
  (∀ b, HasFDerivAt (ℓ b) (ℓ' b) (Ops.linear 1 (fun _ _ => (1 : ℝ)) (x b V))) ∧
  (∀ b h, ℓ' b h = ∑ i, g b i * h i) ∧
  HasFDerivAt (fun V' => ∑ b, ℓ b (Ops.linear 1 (fun _ _ => (1 : ℝ)) (x b V'))) L' V ∧
  (∀ dV, L' dV = ∑ v, inner ℝ (G v) (dV v)) ∧
  ∑ b, ∑ i, g b i * Ops.linear 1 (fun _ _ => (1 : ℝ)) (Dx b (fun v => -((1 : ℝ) • G v))) i = -4)
""",
    rests=(DIFFERENTIABLE_AT_THE_STEP,),
)

# ------------------------------------------------------------------------------------------------ Orthogonal

ORTHOGONAL_PAIRING = Claim(
    name="orthogonal_pairing",
    used_by=f"{_NOT_ROUTED}: calculus.Orthogonal (Muon, executed `newton_schulz.orthogonalise` = `Ops.orthogonalise`)",
    statement=("For G = U diag(s) V^T with orthonormal columns in U and V and s >= 0 (any thin SVD, zero singular "
               "values allowed): (i) the exact polar factor U V^T pairs as the nuclear norm, <G, U V^T>_F = "
               "sum_k s_k = ||G||_*, which is >= ||G||_F (exact); (ii) the executed Newton-Schulz quintic "
               "(`Ops.orthogonalise` steps eps, eps >= 0, any number of steps; it acts on singular values only, "
               "`newton_schulz_spectral`) pairs nonnegatively and STRICTLY positively whenever G != 0 (each "
               "normalised singular value t in (0, 1] maps to p^k(t) >= min(g^k t, lo) > 0, `newton_schulz_band` (2)); "
               f"(iii) with >= {_BAND_STEPS} steps "
               "and every nonzero singular value s_k >= delta (||s||_2 + eps) (the hypothesis of "
               "`newton_schulz_band`, constants delta and lo read from that claim), <G, NS(G)>_F >= lo ||G||_* "
               ">= lo ||G||_F. Muon executes orthogonalise(g + mu m) (Nesterov): at step 1 its input is (1 + mu) G, "
               "and <G, NS((1 + mu) G)> = <(1 + mu) G, NS((1 + mu) G)> / (1 + mu), so (ii) and (iii) apply to the "
               "SVD of (1 + mu) G (same U, V; singular values (1 + mu) s). "
               "The SVD of G is a hypothesis (given orthonormal U, V), not Mathlib's SVD." + _FREE),
    terms=(),
    constants=tuple((k, NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "steps")),
    lean_identity="""
∀ (m n r steps : ℕ) (eps : ℝ) (U : Matrix (Fin m) (Fin r) ℝ) (s : Fin r → ℝ) (V : Matrix (Fin n) (Fin r) ℝ),
  ∀ (hd_singular_value_decomposition : U.transpose * U = 1) (hd_singular_value_decomposition : V.transpose * V = 1)
    (hd_nonnegative_singular_values : (∀ k, 0 ≤ s k)) (hf_nonnegative_eps : 0 ≤ eps),
  ∀ G : Matrix (Fin m) (Fin n) ℝ, ∀ (hd_singular_value_decomposition : G = U * Matrix.diagonal s * V.transpose),
    (∑ i, ∑ j, G i j * (U * V.transpose) i j = ∑ k, s k) ∧
    Real.sqrt (∑ i, ∑ j, G i j ^ 2) ≤ ∑ k, s k ∧
    0 ≤ ∑ i, ∑ j, G i j * Ops.orthogonalise steps eps (Matrix.of.symm G) i j ∧
    (G ≠ 0 → 0 < ∑ i, ∑ j, G i j * Ops.orthogonalise steps eps (Matrix.of.symm G) i j) ∧
    ({n_steps} ≤ steps → (∀ k, s k = 0 ∨ {k_delta} * (Real.sqrt (∑ k', s k' ^ 2) + eps) ≤ s k) →
      {k_lo} * ∑ k, s k ≤ ∑ i, ∑ j, G i j * Ops.orthogonalise steps eps (Matrix.of.symm G) i j)
""",
)

# ------------------------------------------------------------------------------------------------ Kronecker

KRONECKER_PAIRING = Claim(
    name="kronecker_pairing",
    used_by=f"{_NOT_ROUTED}: calculus.Kronecker (Shampoo, executed `calculus.Kronecker.execute` / `_inverse_root`)",
    statement=("(i) For positive-definite preconditioners A (m x m) and B (n x n) (Mathlib `Matrix.PosDef`), "
               "<G, A G B>_F > 0 whenever G != 0 (exact: it is vec(G)^T (A kron B^T) vec(G), and the Kronecker "
               "product of positive-definite matrices is positive definite). (ii) The executed Shampoo step 1 "
               "(`calculus.Kronecker.execute` at t = 1: zero-initialised EMAs, so the bias-corrected statistics are "
               "G G^T and G^T G and the bias-corrected momentum is G; `_inverse_root(stat, e, eps)` = eigh(stat + "
               "eps I) with eigenvalues clamped below at eps and raised to -e, i.e. the continuous functional "
               "calculus cfc(x -> max(x + eps, eps)^-e) of stat) pairs strictly positively with G != 0 for any "
               "eps > 0 and any exponents e_left, e_right: the clamped damped roots are positive definite. "
               "Later steps (EMA statistics, stale roots refreshed every `every` steps) keep positive-definite "
               "preconditioners, so the pairing of the preconditioned MOMENTUM with the momentum holds, but the "
               "momentum need not pair with the current gradient (`momentum_late_step_no_pairing`)." + _FREE),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (G : Matrix (Fin m) (Fin n) ℝ),
  (∀ (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ), A.PosDef → B.PosDef → G ≠ 0 →
    0 < ∑ i, ∑ j, G i j * (A * G * B) i j) ∧
  (∀ ε eL eR : ℝ, 0 < ε → G ≠ 0 →
    0 < ∑ i, ∑ j, G i j * (cfc (fun x => (max (x + ε) ε) ^ (-eL)) (G * G.transpose) * G
          * cfc (fun x => (max (x + ε) ε) ^ (-eR)) (G.transpose * G)) i j)
""",
)

# ------------------------------------------------------------------------------------------------ Rotated

ROTATED_PAIRING = Claim(
    name="rotated_pairing",
    used_by=f"{_NOT_ROUTED}: calculus.Rotated (two-sided SOAP, executed `calculus.Rotated.execute`)",
    statement=("SOAP's direction QL (R / D) QR^T with R = QL^T G QR the rotated gradient (QL, QR orthogonal: ANY "
               "eigenbases, fresh or stale, any rank of G) and an entrywise denominator D >= 0: <G, QL (R/D) QR^T>_F "
               "= sum_kl R_kl^2 / D_kl >= 0 (exact: the trace is invariant under the rotation), and > 0 whenever "
               "G != 0 and D_kl > 0 wherever R_kl != 0 (R = 0 iff G = 0). The executed step 1 "
               "(`calculus.Rotated.execute` at t = 1, as in `rotated_damping`: bias-corrected first moment G, second "
               "moment R^2, D = sqrt(R^2) + eps, eps >= 0) therefore pairs strictly positively with G != 0, and "
               "<G, step> >= ||G||_F - m n eps (sum |R| >= ||R||_F = ||G||_F). Without momentum (b1 = 0) the "
               "same holds at every step (D = sqrt(V) + eps >= 0 for any past second moment). With momentum, "
               "later steps need not pair (`momentum_late_step_no_pairing`). One-sided SOAP and blocked SOAP are "
               "not executed and not covered." + _FREE),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (QL : Matrix (Fin m) (Fin m) ℝ) (QR : Matrix (Fin n) (Fin n) ℝ),
  ∀ (hd_orthogonal_basis : QL.transpose * QL = 1) (hd_orthogonal_basis : QR.transpose * QR = 1),
  ∀ G : Matrix (Fin m) (Fin n) ℝ,
    (∀ D : Matrix (Fin m) (Fin n) ℝ, (∀ k l, 0 ≤ D k l) →
      ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => (QL.transpose * G * QR) k l / D k l) * QR.transpose) i j
          = ∑ k, ∑ l, (QL.transpose * G * QR) k l ^ 2 / D k l ∧
      0 ≤ ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => (QL.transpose * G * QR) k l / D k l) * QR.transpose) i j ∧
      (G ≠ 0 → (∀ k l, (QL.transpose * G * QR) k l ≠ 0 → 0 < D k l) →
        0 < ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => (QL.transpose * G * QR) k l / D k l)
          * QR.transpose) i j)) ∧
    (∀ (ε : ℝ) (hf_nonnegative_eps : 0 ≤ ε),
      Real.sqrt (∑ i, ∑ j, G i j ^ 2) - m * n * ε
        ≤ ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => (QL.transpose * G * QR) k l
            / (Real.sqrt ((QL.transpose * G * QR) k l ^ 2) + ε)) * QR.transpose) i j ∧
      (G ≠ 0 → 0 < ∑ i, ∑ j, G i j * (QL * Matrix.of (fun k l => (QL.transpose * G * QR) k l
            / (Real.sqrt ((QL.transpose * G * QR) k l ^ 2) + ε)) * QR.transpose) i j))
""",
)

# ------------------------------------------------------------------------------------------------ Grafted

GRAFTED_PAIRING = Claim(
    name="grafted_pairing",
    used_by=f"{_NOT_ROUTED}: calculus.Grafted (Q1#Q2; `Grafted.execute` is its eps = 0 case)",
    statement=("Grafting Q1#Q2 takes the direction B = Q2(G) rescaled to the Frobenius norm of A = Q1(G), with the "
               "grafting damping eps >= 0 on ||B||_F: S = ||A||_F / (||B||_F + eps) B (eps = 0 is `graft_norm`). Then "
               "<G, S>_F = ||A||_F / (||B||_F + eps) <G, B>_F (exact), and for A != 0, B != 0 the grafted step pairs "
               "positively iff the direction does: <G, S> > 0 iff <G, B> > 0. So Grafted inherits the pairing of its "
               "direction transform (the claims above) whenever its norm transform's output is nonzero. The executed "
               "graft (`Grafted.execute`) is the eps = 0 case." + _FREE),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (G A B : Fin m → Fin n → ℝ) (ε : ℝ) (hf_nonnegative_eps : 0 ≤ ε),
  (∑ i, ∑ j, G i j * (Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / (Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) + ε) * B i j)
    = Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / (Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) + ε) * ∑ i, ∑ j, G i j * B i j) ∧
  (A ≠ 0 → B ≠ 0 →
    (0 < ∑ i, ∑ j, G i j * (Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / (Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) + ε) * B i j)
      ↔ 0 < ∑ i, ∑ j, G i j * B i j))
""",
)

# ------------------------------------------------------------------------------------------------ deadlock

ZERO_GRADIENT_FIXED_POINT = Claim(
    name="zero_gradient_fixed_point",
    used_by=(f"{_NOT_ROUTED}: the onset analysis (a parameter moves one step after its gradient is first nonzero) "
             "and the zero-init deadlock (plan risk R2)"),
    statement=("Two consecutive zero-initialised matrices form an exact saddle that no optimizer leaves. Net: "
               "z = `Ops.linear` k1 W1 x, h = phi(z), y = `Ops.linear` k2 W2 h, no biases, phi(0) = 0 (relu, tanh, "
               "silu, gelu); output gradients delta_t arbitrary (any loss). Executed backward: G2 = k2 delta h^T, "
               "G1 = k1 (`Ops.linearT` k2 W2 delta * phi'(z)) x^T, input gradient `Ops.linearT` k1 W1 (...). Each "
               "matrix is updated by its optimizer's direction from a state, W <- W - eta_t (direction + wd_t W) "
               "(any lr / decoupled weight-decay schedule), with ANY executor whose direction and new state are 0 "
               "at state 0 and gradient 0 (true for every executed transform with eps > 0: SGD, Adam, Lion, "
               "Shampoo, SOAP, and Muon: `Ops.orthogonalise` steps eps 0 = 0, PROVED as the first conjunct). If "
               "W1 = W2 = 0 and the states are 0 at init, then for all t both matrices, both states, both weight "
               "gradients and the gradient passed upstream stay exactly 0: nothing upstream ever trains. (A "
               "nonzero bias between the layers breaks the deadlock; a zero-initialised one does not, its "
               "gradient is W2^T delta phi' = 0.) torch computes 0/0 = NaN for Adam / Muon / SOAP when eps = 0; "
               "every executed config has eps > 0. Executed in IEEE floats the zeros are exact too, under any rounding, "
               "summation order or stochastic rounding, while every value is finite (inf * 0 = NaN) and eps does not "
               "round to 0 in the state dtype (`compounding.vanishes`: 0/0 = NaN): rounding never seeds an escape "
               "(tested in tests/test_exact_arithmetic.py, not proved here)."),
    terms=(),
    lean_identity="""
(∀ (m n steps : ℕ) (eps : ℝ), Ops.orthogonalise steps eps (fun (_ : Fin m) (_ : Fin n) => (0 : ℝ)) = fun _ _ => 0) ∧
∀ (h n m : ℕ) (k1 k2 : ℝ) (φ φ' : ℝ → ℝ) (x : Fin n → ℝ) (δ : ℕ → Fin m → ℝ)
  (S1 S2 : Type) [Zero S1] [Zero S2]
  (step1 : ℕ → S1 → (Fin h → Fin n → ℝ) → S1 × (Fin h → Fin n → ℝ))
  (step2 : ℕ → S2 → (Fin m → Fin h → ℝ) → S2 × (Fin m → Fin h → ℝ))
  (η wd : ℕ → ℝ) (W1 G1 : ℕ → Fin h → Fin n → ℝ) (W2 G2 : ℕ → Fin m → Fin h → ℝ) (s1 : ℕ → S1) (s2 : ℕ → S2),
  φ 0 = 0 → (∀ t, step1 t 0 0 = (0, 0)) → (∀ t, step2 t 0 0 = (0, 0)) →
  W1 0 = 0 → W2 0 = 0 → ∀ (hd_zero_state : s1 0 = 0) (hd_zero_state : s2 0 = 0),
  ∀ (hd_weight_gradient : (∀ t i j, G2 t i j = k2 * δ t i * φ (Ops.linear k1 (W1 t) x j))),
  ∀ (hd_weight_gradient : (∀ t j l, G1 t j l = k1 * (Ops.linearT k2 (W2 t) (δ t) j * φ' (Ops.linear k1 (W1 t) x j)) * x l)),
  ∀ (hd_optimizer_trajectory : (∀ t, s1 (t + 1) = (step1 t (s1 t) (G1 t)).1 ∧
    W1 (t + 1) = fun j l => W1 t j l - η t * ((step1 t (s1 t) (G1 t)).2 j l + wd t * W1 t j l))),
  ∀ (hd_optimizer_trajectory : (∀ t, s2 (t + 1) = (step2 t (s2 t) (G2 t)).1 ∧
    W2 (t + 1) = fun i j => W2 t i j - η t * ((step2 t (s2 t) (G2 t)).2 i j + wd t * W2 t i j))),
  ∀ t, W1 t = 0 ∧ W2 t = 0 ∧ s1 t = 0 ∧ s2 t = 0 ∧ G1 t = 0 ∧ G2 t = 0 ∧
    Ops.linearT k1 (W1 t) (fun j => Ops.linearT k2 (W2 t) (δ t) j * φ' (Ops.linear k1 (W1 t) x j)) = 0
""",
)

# ------------------------------------------------------------------------------------------------ batch gradient

BATCH_GRADIENT_IID = Claim(
    name="batch_gradient_iid",
    used_by=(f"{_NOT_ROUTED}: the size of the summed gradient G = sum_p delta_p x_p^T over P samples (the pairing "
             "claims' ||G||; the P_eff dilution of `sign_update_coherence` is its non-iid version)"),
    statement=("For P samples with output gradients delta_p (m) and inputs x_p (n), PAIRWISE independent across "
               "samples (the vector pairs (delta_p, x_p), (delta_q, x_q) independent for p != q, e.g. iid samples) "
               "and with the same first and second moments of the products, E[delta_pi x_pj] = mu_ij and "
               "E[(delta_pi x_pj)^2] = s_ij for every p, products in L^2: E||sum_p delta_p x_p^T||_F^2 = "
               "P sum_ij s_ij + P (P - 1) sum_ij mu_ij^2 = P E[|delta|^2 |x|^2] + P (P - 1) ||E[delta x^T]||_F^2 "
               "(exact; sum_ij (delta_i x_j)^2 = |delta|^2 |x|^2). A sum of nonnegative terms: the per-sample "
               "(noise) term P E|delta|^2|x|^2 is always attained, the coherent term needs a nonzero mean gradient. "
               "Positions within one sequence are not independent: that is the P_eff assumption, not covered."),
    terms=(),
    lean_identity=PROBABILITY + """
  (P m n : ℕ) (δ : Fin P → Fin m → Ω → ℝ) (x : Fin P → Fin n → Ω → ℝ) (μ s : Fin m → Fin n → ℝ),
  (∀ p q, p ≠ q → IndepFun (fun ω => ((fun i => δ p i ω), (fun j => x p j ω)))
      (fun ω => ((fun i => δ q i ω), (fun j => x q j ω)))) →
  (∀ p i j, MemLp (fun ω => δ p i ω * x p j ω) 2) →
  (∀ p i j, ∫ ω, δ p i ω * x p j ω = μ i j) →
  (∀ p i j, ∫ ω, (δ p i ω * x p j ω) ^ 2 = s i j) →
  ∫ ω, ∑ i, ∑ j, (∑ p, δ p i ω * x p j ω) ^ 2
    = (P : ℝ) * ∑ i, ∑ j, s i j + (P : ℝ) * ((P : ℝ) - 1) * ∑ i, ∑ j, μ i j ^ 2
""",
)

# ------------------------------------------------------------------------------------------------ sphere

SPHERE_STEP_PAIRING = Claim(
    name="sphere_step_pairing",
    used_by=(f"{_NOT_ROUTED}: calculus.Sphere (HyperP / nGPT / synthesis presets), executed by "
             "`torch_optim.EngineOptimizer` with sphere=True (step, then `_retract`)"),
    statement=("A parameter W on a sphere of radius rho = ||W||_F > 0 (one sphere: the whole matrix for per='matrix'; "
               "for per='row' each row is its own sphere and the first-order changes of the rows add) takes the "
               "executed step W - e u followed by the executed retraction W' = (rho / ||W - e u||) (W - e u) "
               "(`EngineOptimizer._retract`: radius / norm times the entries; its clamp_min(1e-12) is inactive for "
               "rho > 1e-12). With P_T G = G - (<G, W> / rho^2) W the tangent gradient: for any loss L differentiable "
               "at W with gradient G (HasFDerivAt, represented by G), d/de L(W'(e)) at e = 0 is -<P_T G, u>_F "
               "(exact, PROVED as HasDerivAt): the step descends to first order iff <P_T G, u> > 0, NOT iff "
               "<G, u> > 0. The 'normalized' step only rescales u by rho / ||u|| > 0 (same sign). P_T G is tangent "
               "(<P_T G, W> = 0), so SGD (u = G) pairs as <P_T G, G> = ||P_T G||^2 >= 0, > 0 unless G is radial "
               "(G parallel to W: then nothing moves to first order). For sign / Adam / Lion / Muon there is no such "
               "identity: they can ascend (`sphere_step_no_pairing`)."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (W u G PG : Fin m → Fin n → ℝ),
  0 < ∑ i, ∑ j, W i j ^ 2 →
  ∀ (hd_tangent_gradient : (∀ i j, PG i j = G i j - (∑ i', ∑ j', G i' j' * W i' j') / (∑ i', ∑ j', W i' j' ^ 2) * W i j)),
  (∀ (ℓ : (Fin m → Fin n → ℝ) → ℝ) (ℓ' : (Fin m → Fin n → ℝ) →L[ℝ] ℝ),
    HasFDerivAt ℓ ℓ' W → ∀ (hd_gradient_coordinates : (∀ h, ℓ' h = ∑ i, ∑ j, G i j * h i j)),
    HasDerivAt (fun e : ℝ => ℓ (fun i j => Real.sqrt (∑ i', ∑ j', W i' j' ^ 2)
        / Real.sqrt (∑ i', ∑ j', (W i' j' - e * u i' j') ^ 2) * (W i j - e * u i j)))
      (-(∑ i, ∑ j, PG i j * u i j)) 0) ∧
  ∑ i, ∑ j, PG i j * W i j = 0 ∧
  ∑ i, ∑ j, PG i j * G i j = ∑ i, ∑ j, PG i j ^ 2 ∧
  (PG ≠ 0 → 0 < ∑ i, ∑ j, PG i j * G i j)
""",
)

SPHERE_STEP_NO_PAIRING = Claim(
    name="sphere_step_no_pairing",
    used_by=f"{_NOT_ROUTED}: why sign / Adam / Lion / Muon steps on a sphere are not certified (counterexample)",
    statement=("A NEGATIVE result: on a sphere, normalising transforms need not descend. W = diag(1, 1/2), "
               "G = diag(1, 1/10) (2 x 2; one Frobenius sphere, or equivalently the vectors (1, 1/2), (1, 1/10) as one "
               "row): P_T G = diag(4/25, -8/25), and the first-order change -<P_T G, u> (`sphere_step_pairing`) is "
               "POSITIVE (ascent) for (i) sign descent / Lion step 1, u = sign(G): <P_T G, u> = -4/25; (ii) Adam step "
               "1, u = G / (|G| + eps), for every 0 <= eps < 1/8; (iii) the exact polar factor U V^T = I of G; "
               f"(iv) the executed Newton-Schulz `Ops.orthogonalise` with >= {_BAND_STEPS} steps and 0 <= eps <= 1 (the "
               "band [0.68, 1.21] of `newton_schulz_band` already forces 0.16 p1 - 0.32 p2 < 0). SGD descends on the "
               "same example (<P_T G, G> = 4/25 - 4/125 > 0). Mechanism: the normalised step weights the small "
               "gradient coordinate, which the tangent projection makes negative, as much as the large one. "
               "Reproduced with the real optimizer in tests/test_claims_pairing.py (EngineOptimizer, sphere=True)."),
    terms=(),
    constants=(("steps", _BAND_STEPS),),
    lean_identity="""
∀ (W G PG : Matrix (Fin 2) (Fin 2) ℝ) (hd_sphere_example : W = !![1, 0; 0, 1 / 2])
  (hd_sphere_example : G = !![1, 0; 0, 1 / 10]),
  ∀ (hd_tangent_gradient : (∀ i j, PG i j = G i j - (∑ i', ∑ j', G i' j' * W i' j') / (∑ i', ∑ j', W i' j' ^ 2) * W i j)),
  PG = !![4 / 25, 0; 0, -(8 / 25)] ∧
  0 < ∑ i, ∑ j, PG i j * G i j ∧
  ∑ i, ∑ j, PG i j * Real.sign (G i j) < 0 ∧
  (∀ (ε : ℝ) (hf_nonnegative_eps : 0 ≤ ε), ε < 1 / 8 → ∑ i, ∑ j, PG i j * (G i j / (|G i j| + ε)) < 0) ∧
  ∑ i, ∑ j, PG i j * (1 : Matrix (Fin 2) (Fin 2) ℝ) i j < 0 ∧
  (∀ (steps : ℕ) (eps : ℝ), {n_steps} ≤ steps → ∀ (hf_nonnegative_eps : 0 ≤ eps), eps ≤ 1 →
    ∑ i, ∑ j, PG i j * Ops.orthogonalise steps eps (Matrix.of.symm G) i j < 0)
""",
)

CLAIMS: tuple[Claim, ...] = (
    FIRST_STEP_DESCENT, SGD_PAIRING, GAIN_SGD_STEP, SIGN_PAIRING, ADAM_FIRST_STEP_PAIRING, MOMENTUM_LATE_STEP_NO_PAIRING,
    MOMENTUM_STEADY_STATE_PAIRING, READOUT_PAIRING,
    ORTHOGONAL_PAIRING, KRONECKER_PAIRING, ROTATED_PAIRING, GRAFTED_PAIRING, ZERO_GRADIENT_FIXED_POINT,
    BATCH_GRADIENT_IID, SPHERE_STEP_PAIRING, SPHERE_STEP_NO_PAIRING,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("gain_sgd_step_witness",)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
