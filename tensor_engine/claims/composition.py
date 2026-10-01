"""L3: composition of per-op claims through a network under stated independence hypotheses.

Each claim chains per-op lemmas (`linear_init_forward`, `act_relu_forward`, `linear_backward_random`,
`residual_forward`, `rms_norm_output`, ...) through a small network built from the executable ops, and states
exactly which independence each step needs. Where the independence follows from the setup (weights of
different layers independent, a layer's weights independent of the past), it is PROVED (an `IndepFun`
conclusion), not assumed; where it does not (the incoming gradient independent of the readout weights, a
pre-activation that is a.s. nonzero), it is a stated hypothesis.
(Item 3, one SGD/Adam step and where independence fails, lives in area Steps.)

Lean: statements generated into `formal/TensorEngine/Generated/Composition.lean`; proofs in
`formal/TensorEngine/Proofs/Composition.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY
from .elementwise import ACT_RELU_FORWARD

AREA = "Composition"
# the executable ops the statements use: relu / reluVjp / residualStack / residualAdd (Elementwise); linear,
# linearT, rmsnormGain, meanSquare come with TensorEngine.OpsReal
LEAN_IMPORTS = ("TensorEngine.OpsReal.Elementwise",)

# ----- two-layer MLP at init ----------------------------------------------------------------------------

MLP_INIT_FORWARD = Claim(
    name="mlp_init_forward",
    used_by=("rules.forward composed (linear -> relu -> linear at init; no rule of its own: the engine's "
             "derived forward exponents of mlp graphs equal this composed reading, tests/test_claims_composition.py)"),
    statement=("Two layers at init as executed: h = `Ops.linear` k1 W1 x, a = `Ops.relu` h, y = `Ops.linear` k2 W2 a "
               "(torch_ops.linear / act / linear), x fixed. Hypotheses: (W1) each row's entries W1_j. independent "
               "(iIndepFun), in L^2, mean zero, second moment s1^2, each with a symmetric law (law of -W1_jl = law "
               "of W1_jl); rows need not be independent of each other. (W2) each "
               "row's entries independent, in L^2, mean zero, second moment s2^2. (W1 vs W2) the matrix W2 is "
               "independent of the matrix W1. PROVED from these (not assumed): (i) row i of W2 is independent of "
               "the hidden activations a = relu(W1 x) (the composed independence the per-op lemma needs at layer "
               "2: `IndepFun.comp` of the W1/W2 independence); (ii) E[a_j^2] = E[h_j^2] / 2 = k1^2 s1^2 |x|^2 / 2 "
               "(relu(z)^2 + relu(-z)^2 = z^2 and the row's joint law is symmetric, which follows from "
               "independence + symmetric marginals; no Gaussianity needed); (iii) E[y_i^2] = k2^2 s2^2 sum_j "
               "E[a_j^2] = k2^2 s2^2 m k1^2 s1^2 |x|^2 / 2 (m hidden units). Exact, no approximation. Non-vacuous: `mlp_init_forward_gaussian` proves every "
               "hypothesis at once for iid N(0, v1) / N(0, v2) entries on a concrete product space (s_l^2 = v_l). "
               "Exponent "
               "reading (n = N^fan_in inputs of RMS N^x, m = N^fan_mid, s_l = N^sigma_l, k_l = N^factor_l): "
               "sigma2 + fan_mid/2 + sigma1 + fan_in/2 + x + factor1 + factor2, i.e. `linear_init_forward` -> "
               "`act_relu_forward` ([x]) -> `linear_init_forward` composed."),
    terms=((("sigma2", F(1)), ("fan_mid", F(1, 2)), ("sigma1", F(1)), ("fan_in", F(1, 2)), ("x", F(1)),
            ("factor1", F(1)), ("factor2", F(1))),),
    constants=(("relu_second_moment", ACT_RELU_FORWARD.value("second_moment")),),
    lean_identity=PROBABILITY + """
  (n m p : ℕ) (k1 k2 s1 s2 : ℝ) (W1 : Fin m → Fin n → Ω → ℝ) (W2 : Fin p → Fin m → Ω → ℝ)
  (x : Fin n → ℝ) (i : Fin p),
  (∀ j l, MemLp (W1 j l) 2) →
  (∀ j, iIndepFun (W1 j)) →
  (∀ j l, ∫ ω, W1 j l ω = 0) →
  (∀ j l, ∫ ω, (W1 j l ω) ^ 2 = s1 ^ 2) →
  (∀ j l, Measure.map (fun ω => -W1 j l ω) volume = Measure.map (W1 j l) volume) →
  (∀ i' j, MemLp (W2 i' j) 2) →
  (∀ i', iIndepFun (W2 i')) →
  (∀ i' j, ∫ ω, W2 i' j ω = 0) →
  (∀ i' j, ∫ ω, (W2 i' j ω) ^ 2 = s2 ^ 2) →
  IndepFun (fun ω i' j => W2 i' j ω) (fun ω j l => W1 j l ω) →
  IndepFun (fun ω j => W2 i j ω) (fun ω j => Ops.relu (Ops.linear k1 (fun j' l => W1 j' l ω) x j)) ∧
  (∀ j, ∫ ω, (Ops.relu (Ops.linear k1 (fun j' l => W1 j' l ω) x j)) ^ 2
      = k1 ^ 2 * (s1 ^ 2 * ∑ l, x l ^ 2) * {k_relu_second_moment}) ∧
  ∫ ω, (Ops.linear k2 (fun i' j => W2 i' j ω)
          (fun j => Ops.relu (Ops.linear k1 (fun j' l => W1 j' l ω) x j)) i) ^ 2
    = k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (k1 ^ 2 * (s1 ^ 2 * ∑ l, x l ^ 2) * {k_relu_second_moment})))
""",
    lean_scaling="""
∀ (N f fm σ1 σ2 ξ κ1 κ2 : ℝ), 0 < N →
  (N ^ κ2) ^ 2 * ((N ^ σ2) ^ 2 * (N ^ fm * ((N ^ κ1) ^ 2 * ((N ^ σ1) ^ 2 * (N ^ f * (N ^ ξ) ^ 2))
      * {k_relu_second_moment})))
    = (N ^ ({c0_sigma2} * σ2 + {c0_fan_mid} * fm + {c0_sigma1} * σ1 + {c0_fan_in} * f + {c0_x} * ξ
        + {c0_factor1} * κ1 + {c0_factor2} * κ2)) ^ 2 * {k_relu_second_moment}
""",
)

MLP_INIT_BACKWARD = Claim(
    name="mlp_init_backward",
    used_by=("rules.backward composed (linearT -> reluVjp -> linearT at init, gradient_scale='init'; no rule of its "
             "own: the engine's derived init gradient exponents of mlp graphs equal this reading)"),
    statement=("The input gradient of the two-layer net at init as executed: u = `Ops.linearT` k2 W2 dy (backward of "
               "the readout), v_j = `Ops.reluVjp` u_j h_j (= u_j if h_j > 0 else 0, torch's threshold_backward) "
               "with h = `Ops.linear` k1 W1 x, dx = `Ops.linearT` k1 W1 v. Hypotheses: the incoming gradient dy is "
               "FIXED, i.e. independent of W2 (ASSUMED: in a real network dy = dloss/dy depends on y and so on W2; "
               "this is the gradient-independence approximation, and it fails in training). (W1) each row's "
               "entries independent, in L^2, second moment s1^2, symmetric marginals; every pre-activation h_j is "
               "a.s. nonzero (a hypothesis here; for iid Gaussian W1 with x != 0 and k1 != 0 it is PROVED, with the "
               "other row hypotheses, by `gaussian_row_hypotheses`: h_j is then Gaussian with positive variance). "
               "(W2) ALL entries independent "
               "(iIndepFun over (i, j)), in L^2, mean zero, second moment s2^2; W2 independent of W1. Note layer "
               "1's column l is NOT independent of the mask 1[h_j > 0] (both depend on W1's row j), so the per-op "
               "CLT lemma does not apply to layer 1 directly; what is PROVED instead: the terms (W1_jl 1[h_j > 0]) "
               "u_j are uncorrelated across j because u's coordinates are (W2's columns are independent), u is "
               "independent of W1, and E[W1_jl^2 1[h_j > 0]] = s1^2 / 2 by the row's symmetry. Result: "
               "E[dx_l^2] = k1^2 s1^2 m (1/2) k2^2 s2^2 |dy|^2, exactly. Non-vacuous: `mlp_init_backward_gaussian` proves every hypothesis at once (including "
               "Ops.linear k1 W1 x j != 0 a.s.) for iid Gaussian entries with v1 != 0, k1 != 0, x != 0. "
               "Exponent reading (m = N^fan_mid hidden "
               "units, p = N^fan_out outputs, dy of RMS N^g): sigma1 + fan_mid/2 + sigma2 + fan_out/2 + g + factor1 "
               "+ factor2, i.e. `linear_backward_random` -> relu backward ([g]) -> `linear_backward_random`."),
    terms=((("sigma1", F(1)), ("fan_mid", F(1, 2)), ("sigma2", F(1)), ("fan_out", F(1, 2)), ("g", F(1)),
            ("factor1", F(1)), ("factor2", F(1))),),
    constants=(("active_fraction", F(1, 2)),),
    lean_identity=PROBABILITY + """
  (n m p : ℕ) (k1 k2 s1 s2 : ℝ) (W1 : Fin m → Fin n → Ω → ℝ) (W2 : Fin p → Fin m → Ω → ℝ)
  (x : Fin n → ℝ) (dy : Fin p → ℝ) (l : Fin n),
  (∀ j l', MemLp (W1 j l') 2) →
  (∀ j, iIndepFun (W1 j)) →
  (∀ j l', ∫ ω, (W1 j l' ω) ^ 2 = s1 ^ 2) →
  (∀ j l', Measure.map (fun ω => -W1 j l' ω) volume = Measure.map (W1 j l') volume) →
  (∀ j, ∀ᵐ ω, Ops.linear k1 (fun j' l' => W1 j' l' ω) x j ≠ 0) →
  (∀ i j, MemLp (W2 i j) 2) →
  iIndepFun (fun q : Fin p × Fin m => W2 q.1 q.2) →
  (∀ i j, ∫ ω, W2 i j ω = 0) →
  (∀ i j, ∫ ω, (W2 i j ω) ^ 2 = s2 ^ 2) →
  IndepFun (fun ω i j => W2 i j ω) (fun ω j l' => W1 j l' ω) →
  ∫ ω, (Ops.linearT k1 (fun j l' => W1 j l' ω)
          (fun j => Ops.reluVjp (Ops.linearT k2 (fun i j' => W2 i j' ω) dy j)
            (Ops.linear k1 (fun j' l' => W1 j' l' ω) x j)) l) ^ 2
    = k1 ^ 2 * (s1 ^ 2 * ((m : ℝ) * {k_active_fraction})) * (k2 ^ 2 * (s2 ^ 2 * ∑ i, dy i ^ 2))
""",
    lean_scaling="""
∀ (N fm fo σ1 σ2 γ κ1 κ2 : ℝ), 0 < N →
  (N ^ κ1) ^ 2 * ((N ^ σ1) ^ 2 * (N ^ fm * {k_active_fraction}))
      * ((N ^ κ2) ^ 2 * ((N ^ σ2) ^ 2 * (N ^ fo * (N ^ γ) ^ 2)))
    = (N ^ ({c0_sigma1} * σ1 + {c0_fan_mid} * fm + {c0_sigma2} * σ2 + {c0_fan_out} * fo + {c0_g} * γ
        + {c0_factor1} * κ1 + {c0_factor2} * κ2)) ^ 2 * {k_active_fraction}
""",
)

# ----- residual stack over depth ------------------------------------------------------------------------

RESIDUAL_DEPTH_BOUND = Claim(
    name="residual_depth_bound",
    used_by=("rules.forward (residual: the constraint require_le(gap, ONE) with gap read from this claim, i.e. the "
             "branches summed over depth stay within the stream's scale)"),
    statement=("CompleteP's depth-scaled residual stack at init as executed (`Ops.residualStack` with factor "
               "c L^-alpha, L >= 1 blocks), branches b_l independent, mean zero, second moment s^2, start x0 fixed: "
               "E[out^2] = x0^2 + L^(1 - 2 alpha) c^2 s^2 exactly (`residual_forward` with a = c L^-alpha). Hence "
               "for alpha >= 1/2 it is <= x0^2 + c^2 s^2 for every L (bounded uniformly in depth), and for "
               "alpha < 1/2 and c s != 0 the second moment of the stack itself diverges: for every M there is L0 "
               "such that E[out^2] > M for every L >= L0 and every probability space and branches meeting the "
               "hypotheses. "
               "The reading is the gap of the rule's constraint: (branches' share of the second moment)^(1/2) has "
               "exponent factor + depth/2 + branch - stream, and the stream is not dominated by the branches iff "
               "this is <= 0 (with factor = -alpha depth, stream = branch = 0: alpha >= 1/2). Same independence "
               "hypothesis as `residual_forward` (exact for independent branches; the realistic branch that reads "
               "the stream is `residual_stream_filtration`)."),
    terms=((("factor", F(1)), ("depth", F(1, 2)), ("branch", F(1)), ("stream", F(-1))),),
    lean_identity="""
(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (c α x0 s : ℝ) (b : Fin L → Ω → ℝ),
    (∀ l, MemLp (b l) 2) →
    iIndepFun b →
    (∀ l, ∫ ω, b l ω = 0) →
    (∀ l, ∫ ω, (b l ω) ^ 2 = s ^ 2) →
    1 ≤ L →
    ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2
        = x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s ^ 2) ∧
      (1 / 2 ≤ α →
        ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2 ≤ x0 ^ 2 + c ^ 2 * s ^ 2)) ∧
  ∀ (c α x0 s M : ℝ), α < 1 / 2 → c * s ≠ 0 → ∃ L0 : ℕ,
    ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (L : ℕ) (b : Fin L → Ω → ℝ),
      (∀ l, MemLp (b l) 2) →
      iIndepFun b →
      (∀ l, ∫ ω, b l ω = 0) →
      (∀ l, ∫ ω, (b l ω) ^ 2 = s ^ 2) →
      L0 ≤ L →
      M < ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2
""",
    lean_scaling="""
∀ (N D φ β ς : ℝ), 0 < N →
  N ^ D * ((N ^ φ) ^ 2 * (N ^ β) ^ 2) / (N ^ ς) ^ 2
    = (N ^ ({c0_factor} * φ + {c0_depth} * D + {c0_branch} * β + {c0_stream} * ς)) ^ 2
""",
)

RESIDUAL_STREAM_FILTRATION = Claim(
    name="residual_stream_filtration",
    used_by=("rules.forward (residual: the realistic version of residual_forward, where each branch reads the "
             "stream through a pre-norm; no rule of its own)"),
    statement=("A pre-norm residual stream as executed: x_0 = x0 fixed and x_{l+1,i} = `Ops.residualAdd` x_{l,i} "
               "f_{l,i} a with the branch f_l = `Ops.linear` k W_l (`Ops.rmsnormGain` eps gamma x_l): a SINGLE linear "
               "map of the normalised stream (uniform gain gamma, eps >= 0; MLP or attention branches are not "
               "covered). Hypotheses: the weight matrices W_0, W_1, "
               "... are mutually independent (iIndepFun) and measurable; each row's entries independent, in L^2, "
               "mean zero, second moment s^2. PROVED from these: (0) every coordinate of every x_l is in L^2 (so "
               "the integrals below are genuine, not Bochner junk values); (i) W_l is independent of the stream x_l "
               "entering block l (x_l is measurable w.r.t. the sigma-algebra of W_0..W_{l-1}, which is independent "
               "of W_l: a filtration argument, `indep_iSup_of_disjoint`); (ii) the branch is uncorrelated with the "
               "stream, E[<x_l, f_l>] = 0; (iii) E[ms(x_{l+1})] = E[ms(x_l)] + a^2 k^2 s^2 n E[ms(norm(x_l))] "
               "exactly (n = width; the per-op lemma `linear_init_forward` applied with a random input independent "
               "of the weights); (iv) with ms(norm(x)) <= gamma^2 (`rms_norm_output`): E[ms(x_L)] <= ms(x0) + "
               "L a^2 k^2 s^2 n gamma^2 for every L, so with CompleteP's a = c L^-alpha, alpha >= 1/2, "
               "E[ms(x_L)] <= ms(x0) + c^2 k^2 s^2 n gamma^2 uniformly in depth (non-vacuous: `residual_stream_filtration_gaussian` proves every hypothesis at once "
               "for independent Gaussian weight matrices on an infinite product space). (iv) is an upper bound (the "
               "norm's eps makes ms(norm) slightly below gamma^2), so the reading is an O(.), not a Theta(.); "
               "(vi) for eps = 0 and every x_l a.s. nonzero it is an equality: E[ms(x_L)] = ms(x0) + "
               "L a^2 k^2 s^2 n gamma^2. Exponent reading of the bound: "
               "max(stream, factor + depth/2 + [k + sigma + fan_in/2 + gain]) where the bracket is "
               "`linear_init_forward` applied to the norm's output (`rms_norm_output`: [gain])."),
    terms=((("stream", F(1)),),
           (("factor", F(1)), ("depth", F(1, 2)), ("k", F(1)), ("sigma", F(1)), ("fan_in", F(1, 2)), ("gain", F(1)))),
    lean_identity=PROBABILITY + """
  (n : ℕ) (a k s eps γ : ℝ) (x0 : Fin n → ℝ) (W : ℕ → Ω → Fin n → Fin n → ℝ) (x : ℕ → Ω → Fin n → ℝ),
  0 ≤ eps →
  (∀ l, Measurable (W l)) →
  iIndepFun W →
  (∀ l i j, MemLp (fun ω => W l ω i j) 2) →
  (∀ l i, iIndepFun (fun j ω => W l ω i j)) →
  (∀ l i j, ∫ ω, W l ω i j = 0) →
  (∀ l i j, ∫ ω, (W l ω i j) ^ 2 = s ^ 2) →
  (∀ ω, x 0 ω = x0) →
  (∀ l ω i, x (l + 1) ω i
      = Ops.residualAdd (x l ω i) (Ops.linear k (W l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) i) a) →
  (∀ l i, MemLp (fun ω => x l ω i) 2) ∧
  (∀ l, IndepFun (W l) (x l)) ∧
  (∀ l, ∫ ω, ∑ i, x l ω i * Ops.linear k (W l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) i = 0) ∧
  (∀ l, ∫ ω, Ops.meanSquare n (x (l + 1) ω)
      = (∫ ω, Ops.meanSquare n (x l ω))
        + a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * ∫ ω, Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => γ) (x l ω)))))) ∧
  (∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2))))) ∧
  (∀ (L : ℕ) (c α : ℝ), 1 ≤ L → 1 / 2 ≤ α → a = c * (L : ℝ) ^ (-α) →
    ∫ ω, Ops.meanSquare n (x L ω) ≤ Ops.meanSquare n x0 + c ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2)))) ∧
  (eps = 0 → (∀ l, ∀ᵐ ω, x l ω ≠ 0) → ∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      = Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2)))))
""",
    lean_scaling="""
∀ (N ς φ D κ σ f g : ℝ), 0 < N →
  (N ^ ς) ^ 2 + N ^ D * ((N ^ φ) ^ 2 * ((N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ g) ^ 2))))
    = (N ^ ({c0_stream} * ς)) ^ 2
      + (N ^ ({c1_factor} * φ + {c1_depth} * D + {c1_k} * κ + {c1_sigma} * σ + {c1_fan_in} * f
          + {c1_gain} * g)) ^ 2
""",
)

CLAIMS = (MLP_INIT_FORWARD, MLP_INIT_BACKWARD, RESIDUAL_DEPTH_BOUND, RESIDUAL_STREAM_FILTRATION)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "gaussian_row_hypotheses",   # iid N(0, v) rows satisfy the MLP claims' row hypotheses (incl. h a.s. nonzero)
    # non-vacuity: every hypothesis of the claim holds at once on a concrete Gaussian-init probability space
    "mlp_init_forward_gaussian",
    "mlp_init_backward_gaussian",
    "residual_stream_filtration_gaussian",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
