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

from .core import Claim, F, GRADIENT_INDEPENDENCE, PROBABILITY, claim_exports
from ..assumptions import PER_LAYER_BUFFERS_DIFFER, WRITES_MEAN_ZERO_OVER_DEPTH

AREA = "Composition"
# the executable ops the statements use: relu / reluVjp / residualStack / residualAdd (Elementwise); linear,
# linearT, rmsnormGain, meanSquare come with TensorEngine.OpsReal
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops.Elementwise", "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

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
    constants=(("relu_second_moment", F(1, 2)),),     # E relu(z)^2 = v / 2: the Lean identity below is proved with `Core.Moment.relu_second`
    lean_identity=PROBABILITY + """
  (n m p : ℕ) (k1 k2 s1 s2 : ℝ) (W1 : Fin m → Fin n → Ω → ℝ) (W2 : Fin p → Fin m → Ω → ℝ)
  (x : Fin n → ℝ) (i : Fin p),
  ∀ (hr_memlp_two : ∀ j l, MemLp (W1 j l) 2 volume),
  (∀ j, iIndepFun (W1 j)) →
  (∀ j l, ∫ ω, W1 j l ω = 0) →
  (∀ j l, ∫ ω, (W1 j l ω) ^ 2 = s1 ^ 2) →
  (∀ j l, Measure.map (fun ω => -W1 j l ω) volume = Measure.map (W1 j l) volume) →
  ∀ (hr_memlp_two : ∀ i' j, MemLp (W2 i' j) 2 volume),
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
    conditional_on=(GRADIENT_INDEPENDENCE,),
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
  ∀ (hr_memlp_two : ∀ j l', MemLp (W1 j l') 2 volume),
  (∀ j, iIndepFun (W1 j)) →
  (∀ j l', ∫ ω, (W1 j l' ω) ^ 2 = s1 ^ 2) →
  (∀ j l', Measure.map (fun ω => -W1 j l' ω) volume = Measure.map (W1 j l') volume) →
  (∀ j, ∀ᵐ ω, Ops.linear k1 (fun j' l' => W1 j' l' ω) x j ≠ 0) →
  ∀ (hr_memlp_two : ∀ i j, MemLp (W2 i j) 2 volume),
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
    credit=True,
    used_by=("rules.forward (residual: the constraint require_le(gap, ONE) with gap read from this claim, i.e. the "
             "branches summed over depth stay within the stream's scale)"),
    statement=("CompleteP's depth-scaled residual stack (`Ops.residualStack`, factor c L^-alpha, L >= 1) with "
               "pairwise-uncorrelated mean-zero branches, slo^2 <= E[b_l^2] <= shi^2, x0 fixed: x0^2 + L^(1 - 2 alpha) "
               "c^2 slo^2 <= E[out^2] <= x0^2 + L^(1 - 2 alpha) c^2 shi^2; so for alpha >= 1/2 it is <= x0^2 + c^2 "
               "shi^2 at every L, and for alpha < 1/2, c slo != 0 it exceeds every M from some L0 on; with s^2 <= "
               "E[b_l^2] <= K s^2 (K >= 1 fixed) it lies within a factor K of x0^2 + L^(1 - 2 alpha) c^2 s^2. "
               "Reading: the "
               "gap factor + depth/2 + branch - stream <= 0, two-sided for the band slo, shi = Theta(N^branch): the "
               "branch's scale exponent, a Theta reading like every exponent, not a further premise. The branches' "
               "premise is `roles.mean_zero_writes`, else stated (`writes mean zero over depth`, `per-layer buffers "
               "differ`, `depth-tied blocks`)."),
    terms=((("factor", F(1)), ("depth", F(1, 2)), ("branch", F(1)), ("stream", F(-1))),),
    lean_identity="""
(""" + PROBABILITY + """
    (L : ℕ) (c α x0 slo shi : ℝ) (b : Fin L → Ω → ℝ),
    ∀ (hr_memlp_two : ∀ l, MemLp (b l) 2 volume),
    ∀ (hp_writes_mean_zero_over_depth : ∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0),
    ∀ (hp_writes_mean_zero_over_depth : ∀ l, ∫ ω, b l ω = 0),
    (∀ l, slo ^ 2 ≤ ∫ ω, (b l ω) ^ 2 ∧ ∫ ω, (b l ω) ^ 2 ≤ shi ^ 2) →
    ∀ (hr_at_least_one_term : 1 ≤ L),
    x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * slo ^ 2)
        ≤ ⟪∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2⟫ ∧
      ⟪∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2⟫
        ≤ x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * shi ^ 2) ∧
      (1 / 2 ≤ α →
        ⟪∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2⟫ ≤ x0 ^ 2 + c ^ 2 * shi ^ 2)) ∧
  (∀ (c α x0 slo M : ℝ), α < 1 / 2 → c * slo ≠ 0 → ∃ L0 : ℕ,
    """ + PROBABILITY + """ (L : ℕ) (b : Fin L → Ω → ℝ),
      (∀ l, MemLp (b l) 2) →
      (∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0) →
      (∀ l, ∫ ω, b l ω = 0) →
      (∀ l, slo ^ 2 ≤ ∫ ω, (b l ω) ^ 2) →
      L0 ≤ L →
      M < ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2) ∧
  ∀ (K s : ℝ) (hd_bound_constant : 0 < K) (hd_bound_constant : 1 ≤ K),
    """ + PROBABILITY + """ (L : ℕ) (c α x0 : ℝ) (b : Fin L → Ω → ℝ),
    ∀ (hr_memlp_two : ∀ l, MemLp (b l) 2 volume),
    ∀ (hp_writes_mean_zero_over_depth : ∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0),
    ∀ (hp_writes_mean_zero_over_depth : ∀ l, ∫ ω, b l ω = 0),
    ∀ (hd_norm_envelope : ∀ l, s ^ 2 ≤ ∫ ω, (b l ω) ^ 2 ∧ ∫ ω, (b l ω) ^ 2 ≤ K * s ^ 2),
    ∀ (hr_at_least_one_term : 1 ≤ L),
    x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s ^ 2)
        ≤ ⟪∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2⟫ ∧
      ⟪∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2⟫
        ≤ K * (x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s ^ 2))
""",
    lean_scaling="""
∀ (N D φ β ς : ℝ), 0 < N →
  N ^ D * ((N ^ φ) ^ 2 * (N ^ β) ^ 2) / (N ^ ς) ^ 2
    = (N ^ ({c0_factor} * φ + {c0_depth} * D + {c0_branch} * β + {c0_stream} * ς)) ^ 2
""",
    rests=(PER_LAYER_BUFFERS_DIFFER, WRITES_MEAN_ZERO_OVER_DEPTH),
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
    counts=("depth", "fan_in"),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # (vi): ms(x0) + L a^2 k^2 s^2 n gamma^2 at eps = 0
    lean_identity=PROBABILITY + """
  (n : ℕ) (a k s eps γ : ℝ) (x0 : Fin n → ℝ) (W : ℕ → Ω → Fin n → Fin n → ℝ) (x : ℕ → Ω → Fin n → ℝ),
  ∀ (hf_norm_epsilon : 0 ≤ eps),
  ∀ (hr_measurable : ∀ l, Measurable (W l)),
  iIndepFun W →
  ∀ (hr_memlp_two : ∀ l i j, MemLp (fun ω => W l ω i j) 2 volume),
  (∀ l i, iIndepFun (fun j ω => W l ω i j)) →
  (∀ l i j, ∫ ω, W l ω i j = 0) →
  (∀ l i j, ∫ ω, (W l ω i j) ^ 2 = s ^ 2) →
  ∀ (hd_layer_zero : ∀ ω, x 0 ω = x0),
  ∀ (hd_layer_step : ∀ l ω i, x (l + 1) ω i
      = Ops.residualAdd (x l ω i) (Ops.linear k (W l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) i) a),
  (∀ l i, MemLp (fun ω => x l ω i) 2) ∧
  (∀ l, IndepFun (W l) (x l)) ∧
  (∀ l, ∫ ω, ∑ i, x l ω i * Ops.linear k (W l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) i = 0) ∧
  (∀ l, ∫ ω, Ops.meanSquare n (x (l + 1) ω)
      = (∫ ω, Ops.meanSquare n (x l ω))
        + a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * ∫ ω, Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => γ) (x l ω)))))) ∧
  (∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k ^ 2 * (s ^ 2 * ((n : ℝ) * γ ^ 2))))) ∧
  (∀ (L : ℕ) (c α : ℝ) (hr_at_least_one_term : 1 ≤ L), 1 / 2 ≤ α → ∀ (hd_depth_multiplier : a = c * (L : ℝ) ^ (-α)),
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

# ----- round 3: deep MLP and the MLP-branch residual stream at init --------------------------------------

DEEP_MLP_INIT = Claim(
    name="deep_mlp_init",
    used_by=("rules.forward composed over any number of layers (linear -> act -> linear -> ... at init; no rule of "
             "its own: the engine's derived forward exponents of mlp(1..3) equal this reading layer by layer, "
             "tests/test_claims_composition.py; this is the conditioning step mlp_init_forward left unproved for "
             "the interior layer pairs)"),
    statement=("An MLP of any depth at init as executed, any widths n_0, n_1, ... (layer l maps width n_l to "
               "n_{l+1}): h_0 = `Ops.linear` k_0 W_0 x with x fixed, h_{l+1} = `Ops.linear` k_{l+1} W_{l+1} "
               "(act(h_l)) (pre-activations; torch_ops.linear / act). Hypotheses: the weight matrices W_0, W_1, ... "
               "are measurable and mutually independent (iIndepFun); each row's entries independent, in L^2, mean "
               "zero, second moment s_l^2; act measurable with act(z)^2 <= C z^2 for all z (relu, tanh, silu, gelu "
               "with C = 1: an assumption on act, not on the network). PROVED from these: (0) every h_l is "
               "square-integrable; (i) W_{l+1} is independent of h_l (h_l is measurable w.r.t. the sigma-algebra "
               "of W_0..W_l: the conditioning on the earlier layers, by a filtration argument); (ii) the exact "
               "one-layer step E[h_{l+1,i}^2] = k_{l+1}^2 s_{l+1}^2 sum_j E[act(h_{l,j})^2] (`linear_init_forward` "
               "with the random input act(h_l), independent of the row); (iii) the bound E[h_{l,i}^2] <= k_0^2 "
               "s_0^2 |x|^2 prod_{t<l} (k_{t+1}^2 s_{t+1}^2 n_{t+1} C); (iv) if moreover act is in the 'flip class' "
               "act(z)^2 + act(-z)^2 = c z^2 for all z (relu: c = 1; leaky relu with slope r: c = 1 + r^2; "
               "identity / abs: c = 2) and every weight entry has a symmetric law, then E[act(h_{l,j})^2] = (c/2) "
               "E[h_{l,j}^2] at every layer (the row's sign flip preserves the joint law of (row, h_{l-1}) because "
               "the row is independent of h_{l-1}; no Gaussianity) and the closed form E[h_{l,i}^2] = k_0^2 s_0^2 "
               "|x|^2 prod_{t<l} (k_{t+1}^2 s_{t+1}^2 n_{t+1} c/2) holds exactly. Non-vacuous: "
               "`deep_mlp_init_gaussian` proves every hypothesis at once for independent Gaussian weight "
               "matrices on an infinite product space (any act in the flip class). Exponent reading (no new "
               "terms): `linear_init_forward` iterated with act's [x] (`act_relu_forward` for relu), i.e. the "
               "engine's own per-op composition; tanh / silu only get the upper bound (iii)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ → ℕ) (k s : ℕ → ℝ) (C : ℝ) (act : ℝ → ℝ) (x : Fin (n 0) → ℝ)
  (W : (l : ℕ) → Ω → Fin (n (l + 1)) → Fin (n l) → ℝ) (h : (l : ℕ) → Ω → Fin (n (l + 1)) → ℝ),
  ∀ (hr_measurable : Measurable act),
  (∀ z, act z ^ 2 ≤ C * z ^ 2) →
  ∀ (hr_measurable : ∀ l, Measurable (W l)),
  iIndepFun W →
  ∀ (hr_memlp_two : ∀ l i j, MemLp (fun ω => W l ω i j) 2 volume),
  (∀ l i, iIndepFun (fun j ω => W l ω i j)) →
  (∀ l i j, ∫ ω, W l ω i j = 0) →
  (∀ l i j, ∫ ω, (W l ω i j) ^ 2 = s l ^ 2) →
  ∀ (hd_layer_zero : ∀ ω, h 0 ω = Ops.linear (k 0) (W 0 ω) x),
  ∀ (hd_layer_step : ∀ l ω, h (l + 1) ω = Ops.linear (k (l + 1)) (W (l + 1) ω) (fun j => act (h l ω j))),
  (∀ l i, MemLp (fun ω => h l ω i) 2) ∧
  (∀ l, IndepFun (W (l + 1)) (h l)) ∧
  (∀ l i, ∫ ω, (h (l + 1) ω i) ^ 2 = k (l + 1) ^ 2 * (s (l + 1) ^ 2 * ∑ j, ∫ ω, act (h l ω j) ^ 2)) ∧
  (∀ l i, ∫ ω, (h l ω i) ^ 2 ≤ k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2)
      * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * (s (t + 1) ^ 2 * ((n (t + 1) : ℝ) * C)))) ∧
  (∀ c : ℝ, (∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) →
    (∀ l i j, Measure.map (fun ω => -W l ω i j) volume = Measure.map (fun ω => W l ω i j) volume) →
    (∀ l j, ∫ ω, act (h l ω j) ^ 2 = c / 2 * ∫ ω, (h l ω j) ^ 2) ∧
    (∀ l i, ∫ ω, (h l ω i) ^ 2 = k 0 ^ 2 * (s 0 ^ 2 * ∑ j, x j ^ 2)
      * ∏ t ∈ Finset.range l, (k (t + 1) ^ 2 * (s (t + 1) ^ 2 * ((n (t + 1) : ℝ) * (c / 2))))))
""",
)

RESIDUAL_MLP_STREAM = Claim(
    name="residual_mlp_stream",
    used_by=("rules.forward (residual: the realistic version of residual_forward / residual_depth_bound with an "
             "MLP branch that reads the stream through a pre-norm; no rule of its own)"),
    statement=("A pre-norm residual stream whose branch is a two-layer MLP, at init, as executed: x_0 = x0 fixed, "
               "x_{l+1,i} = `Ops.residualAdd` x_{l,i} f_{l,i} a with f_l = `Ops.linear` k2 V_l (act(`Ops.linear` k1 "
               "U_l (`Ops.rmsnormGain` eps gamma x_l))) (width n, hidden width m, uniform gain gamma, eps >= 0). "
               "Hypotheses: the blocks' weight pairs (U_l, V_l) are measurable and mutually independent over l, "
               "and U_l is independent of V_l (so all matrices are mutually independent); each row's entries "
               "independent, in L^2, mean zero, second moment s1^2 (U) / s2^2 (V); act measurable with act(z)^2 <= "
               "C z^2 (relu, tanh, silu, gelu: C = 1). PROVED from these: (0) every coordinate of every x_l is in "
               "L^2; (i) (U_l, V_l) is independent of x_l (filtration argument) and V_l is independent of (x_l, U_l) "
               "(three independent pieces); (ii) the branch is uncorrelated with the stream, E[<x_l, f_l>] = 0; "
               "(iii) the hidden pre-activation h = `Ops.linear` k1 U_l (norm x_l) has E[h_j^2] = k1^2 s1^2 n "
               "E[ms(norm x_l)]; (iv) the exact one-step recursion E[ms(x_{l+1})] = E[ms(x_l)] + a^2 k2^2 s2^2 "
               "sum_j E[act(h_j)^2]; (v) E[ms(x_L)] <= ms(x0) + L a^2 k2^2 s2^2 m C k1^2 s1^2 n gamma^2 for every "
               "L, so with CompleteP's a = c L^-alpha, alpha >= 1/2: E[ms(x_L)] <= ms(x0) + c^2 k2^2 s2^2 m C k1^2 "
               "s1^2 n gamma^2 uniformly in depth; (vi) if act is in the flip class act(z)^2 + act(-z)^2 = c z^2 "
               "(relu: c = 1), U's entries have symmetric laws, eps = 0 and every x_l is a.s. nonzero (a "
               "HYPOTHESIS here, not proved), then (v) is an equality with C replaced by c/2: E[ms(x_L)] = ms(x0) + "
               "L a^2 k2^2 s2^2 m (c/2) k1^2 s1^2 n gamma^2; (vii) divergence for alpha < 1/2: under the hypotheses "
               "of (vi) with a = c0 L^-alpha and c0 k1 k2 s1 s2 gamma c m n != 0, for every M there is L0 (chosen "
               "before the probability space, the weights and the stream) such that E[ms(x_L)] > M for every "
               "L >= L0. Non-vacuous: `residual_mlp_stream_gaussian` proves the hypotheses of (0)-(v) at once for "
               "independent Gaussian weights on an infinite product space (any measurable act with act^2 <= C "
               "z^2); `residual_mlp_stream_gaussian_exact` discharges the a.s.-nonzero hypothesis of (vi) for that "
               "Gaussian init whenever x0 != 0 and v2 != 0 (given (x_l, U_l), the next stream's first coordinate is "
               "Gaussian with variance a^2 k2^2 v2 |act(h)|^2, so it avoids the one value that would zero it unless "
               "act(h) = 0, in which case x_{l+1} = x_l) and gives the exact form (vi) there; "
               "`residual_mlp_stream_gaussian_diverges` instantiates (vii) on it (v1, v2 != 0, x0 != 0, eps = 0, "
               "flip-class act). Exponent reading (no new "
               "terms): the bound is `residual_stream_filtration`'s with the branch read by `linear_init_forward` "
               "-> act -> `linear_init_forward` on the norm's output, i.e. max(stream, factor + depth/2 + [k2 + s2 + "
               "fan_mid/2 + k1 + s1 + fan_in/2 + gain])."),
    terms=(),
    lean_identity="""
(""" + PROBABILITY + """
    (n m : ℕ) (a k1 k2 s1 s2 eps γ C : ℝ) (act : ℝ → ℝ) (x0 : Fin n → ℝ)
    (U : ℕ → Ω → Fin m → Fin n → ℝ) (V : ℕ → Ω → Fin n → Fin m → ℝ) (x : ℕ → Ω → Fin n → ℝ),
    ∀ (hf_norm_epsilon : 0 ≤ eps),
    ∀ (hr_measurable : Measurable act),
    (∀ z, act z ^ 2 ≤ C * z ^ 2) →
    ∀ (hr_measurable : ∀ l, Measurable (U l)),
    ∀ (hr_measurable : ∀ l, Measurable (V l)),
    iIndepFun (fun l ω => (U l ω, V l ω)) →
    (∀ l, IndepFun (U l) (V l)) →
    ∀ (hr_memlp_two : ∀ l j p, MemLp (fun ω => U l ω j p) 2 volume),
    (∀ l j, iIndepFun (fun p ω => U l ω j p)) →
    (∀ l j p, ∫ ω, U l ω j p = 0) →
    (∀ l j p, ∫ ω, (U l ω j p) ^ 2 = s1 ^ 2) →
    ∀ (hr_memlp_two : ∀ l i j, MemLp (fun ω => V l ω i j) 2 volume),
    (∀ l i, iIndepFun (fun j ω => V l ω i j)) →
    (∀ l i j, ∫ ω, V l ω i j = 0) →
    (∀ l i j, ∫ ω, (V l ω i j) ^ 2 = s2 ^ 2) →
    ∀ (hd_layer_zero : ∀ ω, x 0 ω = x0),
    ∀ (hd_layer_step : ∀ l ω i, x (l + 1) ω i = Ops.residualAdd (x l ω i)
      (Ops.linear k2 (V l ω) (fun j => act (Ops.linear k1 (U l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) j)) i)
      a),
    (∀ l i, MemLp (fun ω => x l ω i) 2) ∧
    (∀ l, IndepFun (fun ω => (U l ω, V l ω)) (x l)) ∧
    (∀ l, IndepFun (fun ω => (x l ω, U l ω)) (V l)) ∧
    (∀ l, ∫ ω, ∑ i, x l ω i
      * Ops.linear k2 (V l ω) (fun j => act (Ops.linear k1 (U l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) j)) i
      = 0) ∧
    (∀ l j, ∫ ω, (Ops.linear k1 (U l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) j) ^ 2
      = k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * ∫ ω, Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => γ) (x l ω))))) ∧
    (∀ l, ∫ ω, Ops.meanSquare n (x (l + 1) ω)
      = (∫ ω, Ops.meanSquare n (x l ω))
        + a ^ 2 * (k2 ^ 2 * (s2 ^ 2
          * ∑ j, ∫ ω, act (Ops.linear k1 (U l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) j) ^ 2))) ∧
    (∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      ≤ Ops.meanSquare n x0
        + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2))))))))) ∧
    (∀ (L : ℕ) (c α : ℝ) (hr_at_least_one_term : 1 ≤ L), 1 / 2 ≤ α → ∀ (hd_depth_multiplier : a = c * (L : ℝ) ^ (-α)),
      ∫ ω, Ops.meanSquare n (x L ω)
        ≤ Ops.meanSquare n x0 + c ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2)))))))) ∧
    (∀ c : ℝ, (∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) →
      (∀ l j p, Measure.map (fun ω => -U l ω j p) volume = Measure.map (fun ω => U l ω j p) volume) →
      eps = 0 → (∀ l, ∀ᵐ ω, x l ω ≠ 0) → ∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
        = Ops.meanSquare n x0
          + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (c / 2 * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2)))))))))) ∧
  ∀ (n m : ℕ) (k1 k2 s1 s2 γ c c0 α M : ℝ) (x0 : Fin n → ℝ),
    α < 1 / 2 → c0 * k1 * k2 * s1 * s2 * γ * c * (m : ℝ) * (n : ℝ) ≠ 0 → ∃ L0 : ℕ,
    """ + PROBABILITY + """ (L : ℕ) (act : ℝ → ℝ)
      (U : ℕ → Ω → Fin m → Fin n → ℝ) (V : ℕ → Ω → Fin n → Fin m → ℝ) (x : ℕ → Ω → Fin n → ℝ),
      L0 ≤ L →
      Measurable act →
      (∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) →
      (∀ l, Measurable (U l)) →
      (∀ l, Measurable (V l)) →
      iIndepFun (fun l ω => (U l ω, V l ω)) →
      (∀ l, IndepFun (U l) (V l)) →
      (∀ l j p, MemLp (fun ω => U l ω j p) 2) →
      (∀ l j, iIndepFun (fun p ω => U l ω j p)) →
      (∀ l j p, ∫ ω, U l ω j p = 0) →
      (∀ l j p, ∫ ω, (U l ω j p) ^ 2 = s1 ^ 2) →
      (∀ l j p, Measure.map (fun ω => -U l ω j p) volume = Measure.map (fun ω => U l ω j p) volume) →
      (∀ l i j, MemLp (fun ω => V l ω i j) 2) →
      (∀ l i, iIndepFun (fun j ω => V l ω i j)) →
      (∀ l i j, ∫ ω, V l ω i j = 0) →
      (∀ l i j, ∫ ω, (V l ω i j) ^ 2 = s2 ^ 2) →
      (∀ ω, x 0 ω = x0) →
      (∀ l ω i, x (l + 1) ω i = Ops.residualAdd (x l ω i)
        (Ops.linear k2 (V l ω) (fun j => act (Ops.linear k1 (U l ω) (Ops.rmsnormGain 0 (fun _ => γ) (x l ω)) j)) i)
        (c0 * (L : ℝ) ^ (-α))) →
      (∀ l, ∀ᵐ ω, x l ω ≠ 0) →
      M < ∫ ω, Ops.meanSquare n (x L ω)
""",
)

RESIDUAL_ATTENTION_STREAM = Claim(
    name="residual_attention_stream",
    used_by=("rules.forward (residual: the realistic version of residual_forward / residual_depth_bound with a "
             "causal attention branch that reads the stream through a pre-norm; no rule of its own)"),
    statement=("A pre-norm residual stream of T tokens whose branch is one causal attention head, at init, as "
               "executed: x_0 = x0 fixed, z_s = `Ops.rmsnormGain` eps gamma x_{l,s} (per token), scores "
               "S = `Ops.contract` f (`Ops.linear` kq WQ_l z) (`Ops.linear` kk WK_l z), P = `Ops.causalSoftmax` S, "
               "x_{l+1,t,i} = `Ops.residualAdd` x_{l,t,i} (`Ops.linear` ko WO_l (`Ops.attendMap` P (`Ops.linear` kv "
               "WV_l z) t))_i a (width n, query/key dim dq, value dim d, eps >= 0). Hypotheses: the blocks "
               "(WQ_l, WK_l, WV_l, WO_l) are measurable and mutually independent over l; within a block (WQ, WK) is "
               "independent of WV and (WQ, WK, WV) is independent of WO (WQ and WK may be dependent; NO hypothesis "
               "on their laws: the scores can be anything); each row of WV / WO has independent, L^2, mean-zero "
               "entries of second moment sV^2 / sO^2. PROVED from these: (0) every coordinate of every x_l is in "
               "L^2; (i) the block is independent of x_l (filtration), WV is independent of (x_l, WQ, WK) and WO "
               "of (x_l, WQ, WK, WV); (ii) the branch is uncorrelated with the stream token by token; (iii) the "
               "value projection commutes with the attention average, so with zeta_t = `Ops.attendMap` P z t "
               "(the attention-weighted normalised tokens) the exact per-token recursion is E[ms(x_{l+1,t})] = "
               "E[ms(x_{l,t})] + a^2 ko^2 sO^2 d kv^2 sV^2 E[|zeta_t|^2]; (iv) |zeta_t|^2 <= n gamma^2 for ANY "
               "scores (softmax weights are nonnegative and sum to one, and |z_s|^2 <= n gamma^2: Jensen), hence "
               "E[ms(x_{L,t})] <= ms(x0_t) + L a^2 ko^2 sO^2 d kv^2 sV^2 n gamma^2, and with a = c L^-alpha, "
               "alpha >= 1/2, the bound ms(x0_t) + c^2 ko^2 sO^2 d kv^2 sV^2 n gamma^2 is uniform in depth. "
               "(iv) is an upper bound: E|zeta_t|^2 can be as small as ~ n gamma^2 / (t+1) (uniform attention over "
               "uncorrelated tokens, `attend_mean_plus_noise`), so no divergence statement for alpha < 1/2 is "
               "claimed here. Non-vacuous: `residual_attention_stream_gaussian` proves every hypothesis at once "
               "for independent Gaussian matrices on an infinite product space. Exponent reading (no new terms): "
               "the bound is `residual_stream_filtration`'s with the branch read as linear -> attend -> linear on "
               "the norm's output (the attend step read at most [x], its sharp-attention end)."),
    terms=(),
    lean_identity="""
""" + PROBABILITY + """
    (T n dq d : ℕ) (a kq kk kv ko f sV sO eps γ : ℝ) (x0 : Fin T → Fin n → ℝ)
    (WQ WK : ℕ → Ω → Fin dq → Fin n → ℝ) (WV : ℕ → Ω → Fin d → Fin n → ℝ) (WO : ℕ → Ω → Fin n → Fin d → ℝ)
    (x : ℕ → Ω → Fin T → Fin n → ℝ),
    ∀ (hf_norm_epsilon : 0 ≤ eps),
    ∀ (hr_measurable : ∀ l, Measurable (WQ l)),
    ∀ (hr_measurable : ∀ l, Measurable (WK l)),
    ∀ (hr_measurable : ∀ l, Measurable (WV l)),
    ∀ (hr_measurable : ∀ l, Measurable (WO l)),
    iIndepFun (fun l ω => (WQ l ω, WK l ω, WV l ω, WO l ω)) →
    (∀ l, IndepFun (fun ω => (WQ l ω, WK l ω)) (WV l)) →
    (∀ l, IndepFun (fun ω => (WQ l ω, WK l ω, WV l ω)) (WO l)) →
    ∀ (hr_memlp_two : ∀ l c j, MemLp (fun ω => WV l ω c j) 2 volume),
    (∀ l c, iIndepFun (fun j ω => WV l ω c j)) →
    (∀ l c j, ∫ ω, WV l ω c j = 0) →
    (∀ l c j, ∫ ω, (WV l ω c j) ^ 2 = sV ^ 2) →
    ∀ (hr_memlp_two : ∀ l i c, MemLp (fun ω => WO l ω i c) 2 volume),
    (∀ l i, iIndepFun (fun c ω => WO l ω i c)) →
    (∀ l i c, ∫ ω, WO l ω i c = 0) →
    (∀ l i c, ∫ ω, (WO l ω i c) ^ 2 = sO ^ 2) →
    ∀ (hd_layer_zero : ∀ ω, x 0 ω = x0),
    ∀ (hd_layer_step : ∀ l ω t i, x (l + 1) ω t i = Ops.residualAdd (x l ω t i)
      (Ops.linear ko (WO l ω) (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
        (fun s => Ops.linear kq (WQ l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))
        (fun s => Ops.linear kk (WK l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))))
        (fun s => Ops.linear kv (WV l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s))) t) i) a),
    (∀ l t i, MemLp (fun ω => x l ω t i) 2) ∧
    (∀ l, IndepFun (fun ω => (WQ l ω, WK l ω, WV l ω, WO l ω)) (x l)) ∧
    (∀ l, IndepFun (fun ω => (x l ω, WQ l ω, WK l ω)) (WV l)) ∧
    (∀ l, IndepFun (fun ω => (x l ω, WQ l ω, WK l ω, WV l ω)) (WO l)) ∧
    (∀ l t, ∫ ω, ∑ i, x l ω t i * (Ops.linear ko (WO l ω) (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
        (fun s => Ops.linear kq (WQ l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))
        (fun s => Ops.linear kk (WK l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))))
        (fun s => Ops.linear kv (WV l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s))) t) i) = 0) ∧
    (∀ l t, ∫ ω, Ops.meanSquare n (x (l + 1) ω t)
      = (∫ ω, Ops.meanSquare n (x l ω t))
        + a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ∫ ω, ∑ j, (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
            (fun s => Ops.linear kq (WQ l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))
            (fun s => Ops.linear kk (WK l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))))
            (fun s => Ops.rmsnormGain eps (fun _ => γ) (x l ω s)) t j) ^ 2)))))) ∧
    (∀ l ω t, ∑ j, (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
            (fun s => Ops.linear kq (WQ l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))
            (fun s => Ops.linear kk (WK l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))))
            (fun s => Ops.rmsnormGain eps (fun _ => γ) (x l ω s)) t j) ^ 2 ≤ (n : ℝ) * γ ^ 2) ∧
    (∀ (L : ℕ) t, ∫ ω, Ops.meanSquare n (x L ω t)
      ≤ Ops.meanSquare n (x0 t) + (L : ℝ) * (a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ((n : ℝ) * γ ^ 2)))))))) ∧
    (∀ (L : ℕ) (c α : ℝ) t, ∀ (hr_at_least_one_term : 1 ≤ L), 1 / 2 ≤ α → ∀ (hd_depth_multiplier : a = c * (L : ℝ) ^ (-α)),
      ∫ ω, Ops.meanSquare n (x L ω t)
        ≤ Ops.meanSquare n (x0 t) + c ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2 * ((n : ℝ) * γ ^ 2)))))))
""",
)

CLAIMS = (MLP_INIT_FORWARD, MLP_INIT_BACKWARD, RESIDUAL_DEPTH_BOUND, RESIDUAL_STREAM_FILTRATION, DEEP_MLP_INIT,
          RESIDUAL_MLP_STREAM, RESIDUAL_ATTENTION_STREAM)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "gaussian_row_hypotheses",   # iid N(0, v) rows satisfy the MLP claims' row hypotheses (incl. h a.s. nonzero)
    # non-vacuity: every hypothesis of the claim holds at once on a concrete Gaussian-init probability space
    "mlp_init_forward_gaussian",
    "mlp_init_backward_gaussian",
    "residual_stream_filtration_gaussian",
    "deep_mlp_init_gaussian",               # round 3: independent Gaussian matrices, any flip-class act
    "residual_mlp_stream_gaussian",
    "residual_attention_stream_gaussian",
    "residual_mlp_stream_gaussian_exact",     # (vi): the stream is a.s. nonzero under Gaussian init (x0, v2 != 0)
    "residual_mlp_stream_gaussian_diverges",  # (vii) instantiated on Gaussian init
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
