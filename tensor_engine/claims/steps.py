"""L3: one optimizer step on a small network: the exact first-step update, its action, and where independence fails (W^T reuse).

Lean: statements generated into `formal/TensorEngine/Generated/Steps.lean`; proofs in
`formal/TensorEngine/Proofs/Steps.lean`."""
from __future__ import annotations

from ..assumptions import SMOOTH_ZDOT_INPUT
from .core import Claim, F, GRADIENT_INDEPENDENCE, PROBABILITY, claim_exports

AREA = "Steps"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Basic.Real.Sign",
                                 "Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.Ops")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# ----- one SGD step on a two-layer net: the exact change of the output -------------------------------------

SGD_STEP_TWO_LAYER = Claim(
    name="sgd_step_two_layer",
    used_by=("validation (not routed; no exponent reading): justifies rules.delta (linear) and "
             "rules.Assumptions.update_alignment = 'aligned' for SGD: in one SGD step on a two-layer net, layer 2's "
             "own update is an aligned update action and layer 1's update reaches the output through W2 reused "
             "transposed (`transpose_reuse_action`)"),
    statement=("One SGD step on the two-layer linear net y = `Ops.linear` k2 W2 (`Ops.linear` k1 W1 x) with "
               "output gradient dy (= dL/dy, any loss; deterministic algebra, no approximation). With "
               "h = linear k1 W1 x and u = `Ops.linearT` k2 W2 dy (the executed backward of layer 2), the weight "
               "gradients are G2_ij = dy_i h_j k2 and G1_jl = u_j x_l k1: PROVED as the derivatives of <dy, y> "
               "along any directions V2, V1 (HasDerivAt at t = 0; this is what torch autograd computes, "
               "tests/test_claims_steps.py). After W2 <- W2 - eta2 G2 and W1 <- W1 - eta1 G1 the output on the "
               "same x is exactly y' = y - eta2 k2^2 |h|^2 dy - eta1 k1^2 |x|^2 linear k2 W2 u + eta1 eta2 "
               "k1^2 k2^2 |x|^2 <dy, y> dy, and <h, u> = <dy, y> (adjoint). Reading: both gradients are rank one "
               "and built from the layer's own input, so on that input they act coherently (sum of squares, "
               "`aligned_update_action`: G2 h = k2 |h|^2 dy, G1 x = k1 |x|^2 u): the 'aligned' update "
               "structure is exact for one SGD step on one input. Layer 1's change dh = -eta1 k1^2 |x|^2 u "
               "is built from W2 itself (u = W2^T dy k2), so its effect on y, k1^2 |x|^2 k2^2 W2 W2^T dy, passes "
               "through W2 twice: the init CLT lemma (`linear_init_forward`, input independent of W) does not "
               "apply to it (`sgd_step_correlation`); its size is `transpose_reuse_action`. Linear net only "
               "(with a relu between the layers the step is exact only while no pre-activation changes sign)."),
    terms=(),
    lean_identity="""
∀ (n m p : ℕ) (k1 k2 η1 η2 : ℝ) (W1 V1 : Fin m → Fin n → ℝ) (W2 V2 : Fin p → Fin m → ℝ) (x : Fin n → ℝ)
  (dy : Fin p → ℝ),
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.linear k2 (fun i' j => W2 i' j + t * V2 i' j) (Ops.linear k1 W1 x) i)
      (∑ i, ∑ j, (dy i * Ops.linear k1 W1 x j * k2) * V2 i j) 0 ∧
  HasDerivAt (fun t : ℝ => ∑ i, dy i * Ops.linear k2 W2 (Ops.linear k1 (fun j l => W1 j l + t * V1 j l) x) i)
      (∑ j, ∑ l, (Ops.linearT k2 W2 dy j * x l * k1) * V1 j l) 0 ∧
  (∀ i, Ops.linear k2 (fun i' j => W2 i' j - η2 * (dy i' * Ops.linear k1 W1 x j * k2))
        (Ops.linear k1 (fun j l => W1 j l - η1 * (Ops.linearT k2 W2 dy j * x l * k1)) x) i
    = Ops.linear k2 W2 (Ops.linear k1 W1 x) i
      - η2 * (k2 ^ 2 * (∑ j, Ops.linear k1 W1 x j ^ 2) * dy i)
      - η1 * (k1 ^ 2 * (∑ l, x l ^ 2) * Ops.linear k2 W2 (Ops.linearT k2 W2 dy) i)
      + η1 * η2 * (k1 ^ 2 * k2 ^ 2 * (∑ l, x l ^ 2)
          * (∑ i', dy i' * Ops.linear k2 W2 (Ops.linear k1 W1 x) i') * dy i)) ∧
  ∑ j, Ops.linear k1 W1 x j * Ops.linearT k2 W2 dy j = ∑ i, dy i * Ops.linear k2 W2 (Ops.linear k1 W1 x) i
""",
)

# ----- the correlated term: a random W acting on a change built from W^T -----------------------------------

TRANSPOSE_REUSE_ACTION = Claim(
    name="transpose_reuse_action",
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by=("validation of rules.propagation_gain (its coherent term, attained by a change built by backprop through W "
             "itself, dx = W^T dy; the rule reads `propagation_split`, which carries this term for the built part of a "
             "change and `linear_init_forward`'s CLT term for the rest)"),
    statement=("A random p x m matrix W (fan_in m, fan_out p) acting (`Ops.linear` k) on the change "
               "dx = `Ops.linearT` k W dy that backprop through W produces, z = k^2 W W^T dy. Hypotheses: ALL "
               "entries independent (iIndepFun over (i, j)), in L^4, mean zero, second moment s^2, fourth "
               "moment mu4; dy fixed (independent of W: the gradient-independence approximation; for a real "
               "loss dy depends on y = W h, which adds further correlation not covered here). Exactly: "
               "(1) E[z_i] = k^2 m s^2 dy_i: a coherent sum over the m = fan_in terms (law of large numbers, "
               "linear in fan_in), because W_ij multiplies dx_j, which contains W_ij itself (this part needs only "
               "E[W_ij W_aj] = s^2 [i = a], `transpose_reuse_mean`); (2) E[dx_j^2] = k^2 s^2 |dy|^2 (the backward "
               "CLT, `linear_backward_random`); (3) sum_i E[z_i^2] = k^4 m ((m + p - 2) s^4 + mu4) |dy|^2 (for "
               "Gaussian W, mu4 = 3 s^4: the Wishart value k^4 m (m + p + 1) s^4 |dy|^2); (4) s^4 <= mu4 (when W has an entry); (5) "
               "contrast: for an input X independent of W with the same second moments as dx, the init CLT "
               "lemma (`linear_init_forward`) gives sum_i E[(linear k W X)_i^2] = k^4 s^4 m p |dy|^2, smaller "
               "by k^4 m ((m - 2) s^4 + mu4) |dy|^2 >= k^4 m (m - 1) s^4 |dy|^2. So ms(z) / ms(dx) = k^2 s^2 "
               "(m^2 / p + m + (mu4 / s^4 - 2) m / p): the coherent (mean) part m^2 / p and the CLT "
               "fluctuation m, where an independent input gives k^2 s^2 m only (sqrt(fan_in) instead of "
               "fan_in / sqrt(fan_out) when fan_in > fan_out, e.g. a readout). Exponent reading of z's RMS "
               "(s = N^sigma, k = N^factor, dx of RMS N^dx, m = N^fan_in, p = N^fan_out): max(sigma + fan_in - "
               "fan_out/2, sigma + fan_in/2) + dx + factor, within constant factors 1/2 and mu4/s^4 (the "
               "scaling statement: the (mu4/s^4 - 2) m/p term is lower order). The gain over sigma + dx + factor "
               "is max(fan_in - fan_out/2, fan_in/2) = max(fan_in, fan_out)/2 + (fan_in - fan_out)/2, the rule's "
               "spectral propagation gain, which is therefore ATTAINED (not just an upper bound) by the "
               "backprop-correlated change dx = W^T dy; for an input change independent of W only the CLT term "
               "fan_in/2 remains (the rule's 'independent'). Exact for dx = W^T dy only: the rule applies the "
               "same gain to every input change (for a general dx it is the operator-norm upper bound, not "
               "proved here)."),
    terms=((("sigma", F(1)), ("fan_in", F(1)), ("fan_out", F(-1, 2)), ("dx", F(1)), ("factor", F(1))),
           (("sigma", F(1)), ("fan_in", F(1, 2)), ("dx", F(1)), ("factor", F(1)))),
    counts=("fan_in", "fan_out"),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # m^2 / p + m (Gaussian W, up to the lower-order m / p)
    lean_identity=PROBABILITY + """
  (m p : ℕ) (k s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dy : Fin p → ℝ),
  (∀ i j, MemLp (W i j) 4) →
  iIndepFun (fun q : Fin p × Fin m => W q.1 q.2) →
  (∀ i j, ∫ ω, W i j ω = 0) →
  (∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  (∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) →
  (∀ i, ∫ ω, Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i
      = k ^ 2 * ((m : ℝ) * s ^ 2) * dy i) ∧
  (∀ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) dy j) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, dy i ^ 2)) ∧
  ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i) ^ 2
    = k ^ 4 * ((m : ℝ) * ((((m : ℝ) + p - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2)) ∧
  (0 < p → 0 < m → s ^ 4 ≤ μ4) ∧
  (∀ X : Fin m → Ω → ℝ, (∀ j, MemLp (X j) 2) →
    IndepFun (fun ω (q : Fin p × Fin m) => W q.1 q.2 ω) (fun ω j => X j ω) →
    (∀ j, ∫ ω, (X j ω) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, dy i ^ 2)) →
    ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => X j ω) i) ^ 2
      = k ^ 4 * (s ^ 4 * ((m : ℝ) * p * ∑ i, dy i ^ 2)))
""",
    lean_scaling="""
∀ (N σ fi fo υ κ r : ℝ), 0 < N → 1 ≤ N ^ fi → 1 ≤ N ^ fo → 1 ≤ r →
  ((N ^ ({c0_sigma} * σ + {c0_fan_in} * fi + {c0_fan_out} * fo + {c0_dx} * υ + {c0_factor} * κ)) ^ 2
      + (N ^ ({c1_sigma} * σ + {c1_fan_in} * fi + {c1_dx} * υ + {c1_factor} * κ)) ^ 2) / 2
    ≤ (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ υ) ^ 2
      * (N ^ fi * N ^ fi / N ^ fo + N ^ fi + (r - 2) * N ^ fi / N ^ fo) ∧
  (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (N ^ υ) ^ 2 * (N ^ fi * N ^ fi / N ^ fo + N ^ fi + (r - 2) * N ^ fi / N ^ fo)
    ≤ r * ((N ^ ({c0_sigma} * σ + {c0_fan_in} * fi + {c0_fan_out} * fo + {c0_dx} * υ + {c0_factor} * κ)) ^ 2
      + (N ^ ({c1_sigma} * σ + {c1_fan_in} * fi + {c1_dx} * υ + {c1_factor} * κ)) ^ 2)
""",
)

# ----- where independence fails: after one step, layer 1's output is correlated with W2 ----------------------

SGD_STEP_CORRELATION = Claim(
    name="sgd_step_correlation",
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by=("validation (not routed; no exponent reading): justifies the part of an input change built through W^T "
             "(`Assumptions.propagation`, rules.delta (linear)): after one step the input change is correlated with W, "
             "so the init CLT lemma does not apply to it"),
    statement=("The precise point where independence fails. Two-layer linear net as in `sgd_step_two_layer`, "
               "W1 and x fixed, W2 random with (for the entries used) E[W2_ij] = 0, E[W2_ij^2] = s^2, "
               "E[W2_ij W2_aj] = 0 for a != i, in L^2; dy fixed (independent of W2: the gradient-independence "
               "approximation). At init h = linear k1 W1 x does not depend on W2, so E[W2_ij h_j] = E[W2_ij] h_j "
               "= 0. After one SGD step of layer 1 (rate eta1), h'_j = (linear k1 (W1 - eta1 G1) x)_j with "
               "G1 = (linearT k2 W2 dy) x^T k1 built from W2: exactly E[W2_ij h'_j] = -eta1 k1^2 k2 |x|^2 s^2 "
               "dy_i, while E[W2_ij] E[h'_j] = 0; so whenever eta1 k1 k2 s dy_i |x|^2 != 0, W2_ij and h'_j are NOT "
               "independent (a theorem, not an assumption). Consequently the per-op lemma for layer 2 at step 2 "
               "(`linear_init_forward`, which assumes W independent of its input) cannot be applied to the init "
               "part of W2 acting on h': its mean E[(linear k2 W2 h')_i] = -eta1 k1^2 k2^2 |x|^2 m s^2 dy_i is "
               "nonzero and grows like fan_in m (LLN; the CLT lemma would predict mean 0). Tensor Programs' "
               "Netsor-transpose handles exactly this; the engine handles it by the coherent term for the built part of the change "
               "(`transpose_reuse_action`). Holds for any loss as long as dy is treated as fixed."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n m p : ℕ) (k1 k2 η1 s : ℝ) (W1 : Fin m → Fin n → ℝ) (W2 : Fin p → Fin m → Ω → ℝ) (x : Fin n → ℝ)
  (dy : Fin p → ℝ) (i : Fin p),
  (∀ a j, MemLp (W2 a j) 2) →
  (∀ a j, a ≠ i → ∫ ω, W2 i j ω * W2 a j ω = 0) →
  (∀ j, ∫ ω, W2 i j ω = 0) →
  (∀ j, ∫ ω, (W2 i j ω) ^ 2 = s ^ 2) →
  (∀ j, ∫ ω, W2 i j ω * Ops.linear k1 W1 x j = 0) ∧
  (∀ j, ∫ ω, W2 i j ω
      * Ops.linear k1 (fun j' l => W1 j' l - η1 * (Ops.linearT k2 (fun a j'' => W2 a j'' ω) dy j' * x l * k1)) x j
    = -(η1 * k1 ^ 2 * k2 * (∑ l, x l ^ 2) * s ^ 2 * dy i)) ∧
  (∀ j, η1 * k1 * k2 * s * dy i * (∑ l, x l ^ 2) ≠ 0 →
    ¬ IndepFun (W2 i j) (fun ω =>
      Ops.linear k1 (fun j' l => W1 j' l - η1 * (Ops.linearT k2 (fun a j'' => W2 a j'' ω) dy j' * x l * k1)) x j)) ∧
  ∫ ω, Ops.linear k2 (fun a j => W2 a j ω)
      (Ops.linear k1 (fun j' l => W1 j' l - η1 * (Ops.linearT k2 (fun a j'' => W2 a j'' ω) dy j' * x l * k1)) x) i
    = -(η1 * k1 ^ 2 * k2 ^ 2 * (∑ l, x l ^ 2) * ((m : ℝ) * s ^ 2) * dy i)
""",
)

# ----- sign / Adam: a rank-one gradient's sign is rank one -------------------------------------------------

SIGN_RANK_ONE_ACTION = Claim(
    name="sign_rank_one_action",
    used_by=("validation of rules.update_gains ('sign') at P_eff = 1 (test-checked agreement, not routed: the rule "
             "reads `sign_update_coherence`; one position, a rank-one gradient: gain fan_in, = the aligned gain)"),
    statement=("For a rank-one gradient G = a b^T (one sample through a linear layer: a = the backward signal, b = "
               "the input), sign(G_ij) = sign(a_i) sign(b_j) exactly (Real.sign, sign(0) = 0 as torch.sign), and "
               "Adam's first bias-corrected step with eps = 0 is that sign: m_hat = G, v_hat = G^2 and "
               "G / sqrt(G^2) = sign(G) (over the reals with 0/0 = 0; torch gives nan at G = 0). Its action "
               "through the executed linear map (`Ops.linear`, factor k) is k sign(a_i) (sign(b) . x), and on the "
               "input that built it (x = b) it is coherent: k sign(a_i) |b|_1 = k sign(a_i) sum_j |b_j|. "
               "Exponent reading: sign entries are O(1) (update exponent 0); for n = N^f inputs of size N^x the "
               "output is f + x (|b|_1 = n times the mean |b_j|; the mean |b_j| is of the RMS scale when "
               "the entries are alike, an assumption): the aligned gain fan_in, the P_eff = 1 limit of "
               "`sign_update_coherence` (max(f - p/2, f/2) at p = 0). Many positions (P_eff > 1) dilute it "
               "(`sign_update_coherence`); this claim is the deterministic one-sample case."),
    terms=((("fan_in", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (a : Fin m → ℝ) (b x : Fin n → ℝ) (i : Fin m),
  (∀ j, Real.sign (a i * b j) = Real.sign (a i) * Real.sign (b j)) ∧
  (∀ j, (a i * b j) / Real.sqrt ((a i * b j) ^ 2) = Real.sign (a i * b j)) ∧
  Ops.linear k (fun i' j => Real.sign (a i' * b j)) x i = k * (Real.sign (a i) * ∑ j, Real.sign (b j) * x j) ∧
  Ops.linear k (fun i' j => Real.sign (a i' * b j)) b i = k * (Real.sign (a i) * ∑ j, |b j|)
""",
    lean_scaling="""
∀ (N f ξ : ℝ), 0 < N →
  N ^ f * N ^ ξ = N ^ ({c0_fan_in} * f + {c0_x} * ξ)
""",
)

# ----- round 3: which input changes attain the spectral gain, and the bound for every input change ----------

TRANSPOSE_REUSE_MIXED = Claim(
    name="transpose_reuse_mixed",
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by=("validation of rules.propagation_gain (not routed; no new terms: it reads TRANSPOSE_REUSE_ACTION): which "
             "input changes attain the 'spectral' gain and which get only the 'independent' one"),
    statement=("A random p x m matrix W (fan_in m, fan_out p; ALL entries independent, in L^4, mean zero, second "
               "moment s^2, fourth moment mu4) acting (`Ops.linear` k) on an input change that is the sum of a part "
               "built by backprop through W itself and a part independent of W: dx = `Ops.linearT` k W v + e, with v "
               "FIXED (independent of W: the gradient-independence approximation) and e independent of W (as a "
               "vector), square-integrable, mean zero (any law, any correlation among its coordinates). Exactly: "
               "(1) sum_j E[dx_j^2] = k^2 s^2 m |v|^2 + sum_j E[e_j^2] (no cross term); (2) sum_i E[z_i^2] = "
               "k^4 m ((m + p - 2) s^4 + mu4) |v|^2 + k^2 s^2 p sum_j E[e_j^2], z = `Ops.linear` k W dx (no cross "
               "term: E[W_ij W_aj W_ib] E[e_b] = 0). So with rho = k^2 s^2 m |v|^2 / sum_j E[dx_j^2] the share of the "
               "input change's second moment that is backprop-correlated, the squared RMS gain is exactly "
               "ms(z)/ms(dx) = k^2 s^2 (rho (m^2/p + m + (mu4/s^4 - 2) m/p) + (1 - rho) m): the 'spectral' gain "
               "(`transpose_reuse_action`, exponent max(fan_in - fan_out/2, fan_in/2)) differs from the "
               "'independent' gain (fan_in/2, `linear_init_forward`) only when fan_in > fan_out; then it is attained "
               "iff rho is bounded below, and the independent one iff rho -> 0 fast enough (rho m/p = O(1)); when "
               "fan_in <= fan_out the two readings coincide (m^2/p <= m) and every rho gives the same exponent. "
               "This is the finite-width form of the Tensor Programs decomposition of a "
               "vector built with one transposed use of W into its W^T-correlated part and an independent part. "
               "Limits: one transposed use, v fixed; a v that depends on W (a real loss) is not covered."),
    terms=(),
    lean_identity=PROBABILITY + """
  (m p : ℕ) (k s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (v : Fin p → ℝ) (e : Fin m → Ω → ℝ),
  (∀ i j, MemLp (W i j) 4) →
  iIndepFun (fun q : Fin p × Fin m => W q.1 q.2) →
  (∀ i j, ∫ ω, W i j ω = 0) →
  (∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  (∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) →
  (∀ j, MemLp (e j) 2) →
  IndepFun (fun ω (q : Fin p × Fin m) => W q.1 q.2 ω) (fun ω j => e j ω) →
  (∀ j, ∫ ω, e j ω = 0) →
  ∑ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) ^ 2
      = k ^ 2 * (s ^ 2 * ((m : ℝ) * ∑ i, v i ^ 2)) + ∑ j, ∫ ω, (e j ω) ^ 2 ∧
  ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) i) ^ 2
      = k ^ 4 * ((m : ℝ) * ((((m : ℝ) + p - 2) * s ^ 4 + μ4) * ∑ i, v i ^ 2))
        + k ^ 2 * (s ^ 2 * ((p : ℝ) * ∑ j, ∫ ω, (e j ω) ^ 2))
""",
)

TRANSPOSE_REUSE_UPPER = Claim(
    name="transpose_reuse_upper",
    used_by=("validation of rules.propagation_gain ('spectral', applied to every input change; not routed, no new "
             "terms): the upper-bound direction for an input change with ANY dependence on W"),
    statement=("The gain of a random p x m matrix W (fan_in m, fan_out p; all entries independent, in L^4, mean "
               "zero, second moment s^2, fourth moment mu4) on an input change dx that may depend on W in ANY way "
               "(no independence hypothesis; dx_j in L^4). (0) For every matrix A and vector u (deterministic): "
               "|A u|^4 <= |A^T A|_F^2 |u|^4 (two Cauchy-Schwarz steps; the Gram matrix's Frobenius norm bounds the "
               "squared operator norm). (1) E |W^T W|_F^2 = m p ((m + p - 2) s^4 + mu4) exactly. (2) Hence "
               "sum_i E[z_i^2] <= k^2 sqrt(m p ((m + p - 2) s^4 + mu4)) sqrt(E[|dx|^4]) for z = `Ops.linear` k W dx "
               "(Cauchy-Schwarz in L^2). Exponent reading, under two ASSUMPTIONS that are not part of the Lean "
               "statement: mu4/s^4 = O(1) and E|dx|^4 = Theta((E|dx|^2)^2) (the input change's squared norm "
               "concentrates); with dx of RMS N^dx: the squared RMS gain is at most k^2 s^2 m sqrt(m (m + p + "
               "mu4/s^4 - 2) / p), i.e. the gain exponent is at most sigma + factor + fan_in/2 + (fan_in + "
               "max(fan_in, fan_out) - fan_out)/4 = the rule's spectral gain max(fan_in - fan_out/2, fan_in/2) + "
               "min(fan_in, fan_out)/4. So in expectation the spectral gain is an upper bound for every input change "
               "when min(fan_in, fan_out) = 0: at fan_out = 0 (a readout to a fixed number of outputs) this is where "
               "spectral and independent differ most (by fan_in/2); at fan_in = 0 both readings are 0. When both fans "
               "grow this bound exceeds it by min(fan_in, fan_out)/4; the tight form is `transpose_reuse_spectral` "
               "(Gaussian W, with high probability). Not an equality: `transpose_reuse_mixed` gives which changes "
               "attain it."),
    terms=(),
    lean_identity=PROBABILITY + """
  (m p : ℕ) (k s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dx : Fin m → Ω → ℝ),
  (∀ i j, MemLp (W i j) 4) →
  iIndepFun (fun q : Fin p × Fin m => W q.1 q.2) →
  (∀ i j, ∫ ω, W i j ω = 0) →
  (∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  (∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) →
  (∀ j, MemLp (dx j) 4) →
  (∀ (A : Fin p → Fin m → ℝ) (u : Fin m → ℝ),
    (∑ i, (∑ j, A i j * u j) ^ 2) ^ 2 ≤ (∑ j, ∑ j', (∑ i, A i j * A i j') ^ 2) * (∑ j, u j ^ 2) ^ 2) ∧
  ∫ ω, ∑ j, ∑ j', (∑ i, W i j ω * W i j' ω) ^ 2 = (m : ℝ) * p * (((m : ℝ) + p - 2) * s ^ 4 + μ4) ∧
  ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2
    ≤ k ^ 2 * (Real.sqrt ((m : ℝ) * p * (((m : ℝ) + p - 2) * s ^ 4 + μ4))
      * Real.sqrt (∫ ω, (∑ j, (dx j ω) ^ 2) ^ 2))
""",
)

TRANSPOSE_REUSE_SPECTRAL = Claim(
    name="transpose_reuse_spectral",
    used_by=("validation of rules.propagation_gain ('spectral', applied to every input change; not routed, no new "
             "terms): the tight upper bound, with high probability, for a Gaussian matrix of any shape"),
    statement=("The operator norm of a RECTANGULAR p x m matrix W of independent N(0, 1) entries (the entry scale s "
               "sits in the factor k; fan_in m, fan_out p): (1) except on an event of probability at most "
               "(9 e^-8)^(m+p), |W u|^2 <= 64 (m + p) |u|^2 for EVERY u (1/4-nets of both unit balls with at most "
               "9^m and 9^p points, the Gaussian tail of u^T W v, a union bound; generalises the square case of area "
               "Stability, `opNormBoundC_eight`); (2) hence for an input change dx with ANY dependence on W (no "
               "hypothesis on dx at all), the executed z = `Ops.linear` k W dx has |z|^2 <= 64 k^2 (m + p) |dx|^2 "
               "except with probability at most (9 e^-8)^(m+p); (3) 9 e^-8 < 1, so the failure probability decays "
               "exponentially in m + p. Reading: ms(z)/ms(dx) = (m/p) |z|^2/|dx|^2 <= 64 k^2 (m^2/p + m), so the "
               "gain exponent is at most factor + sigma + max(fan_in - fan_out/2, fan_in/2): EXACTLY the rule's "
               "spectral gain (constant 8 in RMS), for every shape, as a high-probability statement (no expectation "
               "is claimed: on the exponentially small bad event dx is unconstrained). With `transpose_reuse_action` "
               "(attained in expectation by dx = W^T dy) the spectral reading is tight. Gaussian entries are "
               "assumed (the tail bound uses the Gaussian law)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (m p : ℕ) (k : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dx : Fin m → Ω → ℝ),
  iIndepFun (fun q : Fin p × Fin m => W q.1 q.2) →
  (∀ i j, HasLaw (W i j) (gaussianReal 0 1)) →
  volume {ω | ¬ ∀ u : Fin m → ℝ, ∑ i, (∑ j, W i j ω * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}
      ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) ∧
  volume {ω | 64 * k ^ 2 * ((m : ℝ) + p) * ∑ j, (dx j ω) ^ 2
      < ∑ i, (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2}
      ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) ∧
  9 * Real.exp (-8) < 1
""",
)

# ----- the Z-dot term of one transposed reuse: W^T F(W u) carries u ----------------------------------------

TRANSPOSE_REUSE_STEIN = Claim(
    name="transpose_reuse_stein",
    credit=True,
    used_by=("solve._zdot_own (an op with no own rule carrying a weight's own component as TP's Z-dot term: a use of "
             "W after its other side, `provenance.init_provenance`'s Z-dot sites): the coefficient of the fed vector u in the "
             "use's output, read on exponents with x's component along W's rows at its `solve._own_component` scale"),
    statement=("A Gaussian p x m matrix W (fan_in m, fan_out p) used forward on a vector u, h = `Ops.linear` k' W u, "
               "then transposed on x = F(h), y = `Ops.linearT` k W x (Yang's Z-dot term in unnormalised form), "
               "W_il = s xi_(i,l) with xi i.i.d. standard Gaussian (`Measure.pi` over the entries). Premise (`smooth "
               "Z-dot input`): each F_i continuous, its partial D_i along h_i existing off a countable set of every "
               "line in that direction (relu's kink included), D_i measurable, F_i and D_i polynomially bounded. "
               "(1) Mean, at every width, u and F fixed: E[y_j] = k k' s^2 u_j sum_i E[D_i(h)] (Stein's lemma off a "
               "countable set, in the entry W_ij, which reaches x only through h_i); where the rows' E[D_i] do not "
               "cancel (their sum at least p d in magnitude, each at most M d: `smooth Z-dot input`), |E[y_j]| is "
               "within the factor M of |k k'| s^2 |u_j| p d. (2) u, F and D drawn on any space independently of W "
               "(every engine use: u is an activation reading other weights): wherever y_j is jointly integrable, E[y_j] is the average of (1) over them (Fubini). (3) Scale, F coordinatewise "
               "(F_i(h) = phi_i(h_i), phi_i continuous and polynomially bounded): y's component along u is "
               "<y, u>/|u|^2 times u exactly (the rest is orthogonal to u), and Var <y, u> = k^2 sum_i "
               "Var[(W u)_i phi_i(h_i)], p independent rows; at equal laws its relative fluctuation is "
               "sd(g phi(k' g))/(sqrt(p) |E[g phi(k' g)]|), g ~ N(0, s^2 |u|^2), so where E[phi'(h_i)] is nonzero "
               "and h_i's law does not move with width the coefficient c = k k' s^2 sum_i E[D_i] is y's u-component "
               "to Theta. Not proved: that concentration for F not coordinatewise (x reading h through other "
               "layers: premised, `smooth Z-dot input`), several vectors fed to W's other side, u reading W, x "
               "reading W through another use, or a non-Gaussian W (Yang's Z-dot, exact only in the width limit: "
               "`Z-dot own term`). Exponent reading: with x's component along W's rows of RMS N^rows (k' s E[dF/dh] "
               "times u's per-entry RMS, so rows - fed - sigma is k' E[dF/dh]'s exponent), u of per-entry RMS "
               "N^fed, s = N^sigma, k = N^factor, p = N^fan_in (the transposed use's summed side) and u's own "
               "component of another weight at N^own, that component in y is N^(own + rows - fed + sigma + factor "
               "+ fan_in)."),
    terms=((("own", F(1)), ("rows", F(1)), ("fed", F(-1)), ("sigma", F(1)), ("factor", F(1)), ("fan_in", F(1))),),
    rests=(SMOOTH_ZDOT_INPUT,),
    lean_identity="""
(∀ (p m q : ℕ) (k k' s C : ℝ) (u : Fin m → ℝ) (F D : Fin p → (Fin p → ℝ) → ℝ),
  ∀ (hp_smooth_z_dot_input : ∀ i, Continuous (F i)),
  ∀ (hp_smooth_z_dot_input : ∀ i, Measurable (D i)),
  ∀ (hp_smooth_z_dot_input : ∀ i (h : Fin p → ℝ), {t : ℝ | ¬ HasDerivAt (fun τ => F i (h + τ • Pi.single i 1))
      (D i (h + t • Pi.single i 1)) t}.Countable),
  ∀ (hp_smooth_z_dot_input : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q),
  ∀ (hp_smooth_z_dot_input : ∀ i h, |D i h| ≤ C * (1 + ‖h‖) ^ q),
  ∀ j, ∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l))
        (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)
    = k * k' * s ^ 2 * u j * ∑ i, ∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)) ∧
(∀ {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [hd_probability_space : IsProbabilityMeasure μ'] (p m : ℕ)
    (q : Ω' → ℕ) (k k' s : ℝ) (C : Ω' → ℝ) (u : Ω' → Fin m → ℝ) (F D : Ω' → Fin p → (Fin p → ℝ) → ℝ),
  ∀ (hp_smooth_z_dot_input : ∀ ω i, Continuous (F ω i)),
  ∀ (hp_smooth_z_dot_input : ∀ ω i, Measurable (D ω i)),
  ∀ (hp_smooth_z_dot_input : ∀ ω i (h : Fin p → ℝ), {t : ℝ | ¬ HasDerivAt (fun τ => F ω i (h + τ • Pi.single i 1))
      (D ω i (h + t • Pi.single i 1)) t}.Countable),
  ∀ (hp_smooth_z_dot_input : ∀ ω i h, |F ω i h| ≤ C ω * (1 + ‖h‖) ^ q ω),
  ∀ (hp_smooth_z_dot_input : ∀ ω i h, |D ω i h| ≤ C ω * (1 + ‖h‖) ^ q ω),
  ∀ j, ∀ (hr_integrable : Integrable (fun z : Ω' × (Fin p × Fin m → ℝ) => Ops.linearT k (fun i l => s * z.2 (i, l))
      (fun i => F z.1 i (Ops.linear k' (fun i l => s * z.2 (i, l)) (u z.1))) j)
      (μ'.prod (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1))),
  ∫ z, Ops.linearT k (fun i l => s * z.2 (i, l)) (fun i => F z.1 i (Ops.linear k' (fun i l => s * z.2 (i, l))
      (u z.1))) j ∂(μ'.prod (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1))
    = ∫ ω, k * k' * s ^ 2 * u ω j * ∑ i, ∫ ξ, D ω i (Ops.linear k' (fun i l => s * ξ (i, l)) (u ω))
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) ∂μ') ∧
(∀ (p m q : ℕ) (k k' s C : ℝ) (u : Fin m → ℝ) (φ : Fin p → ℝ → ℝ),
  ∀ (hp_smooth_z_dot_input : ∀ i, Continuous (φ i)),
  ∀ (hp_smooth_z_dot_input : ∀ i x, |φ i x| ≤ C * (1 + |x|) ^ q),
  variance (fun ξ => ∑ j, u j * Ops.linearT k (fun i l => s * ξ (i, l))
      (fun i => φ i (Ops.linear k' (fun i l => s * ξ (i, l)) u i)) j)
      (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)
    = k ^ 2 * ∑ i, variance (fun ξ => Ops.linear 1 (fun i l => s * ξ (i, l)) u i
        * φ i (Ops.linear k' (fun i l => s * ξ (i, l)) u i))
        (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)) ∧
(∀ (M : ℝ) (hp_smooth_z_dot_input : 0 < M) (p m q : ℕ) (k k' s C d : ℝ) (u : Fin m → ℝ)
    (F D : Fin p → (Fin p → ℝ) → ℝ),
  ∀ (hp_smooth_z_dot_input : ∀ i, Continuous (F i)),
  ∀ (hp_smooth_z_dot_input : ∀ i, Measurable (D i)),
  ∀ (hp_smooth_z_dot_input : ∀ i (h : Fin p → ℝ), {t : ℝ | ¬ HasDerivAt (fun τ => F i (h + τ • Pi.single i 1))
      (D i (h + t • Pi.single i 1)) t}.Countable),
  ∀ (hp_smooth_z_dot_input : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q),
  ∀ (hp_smooth_z_dot_input : ∀ i h, |D i h| ≤ C * (1 + ‖h‖) ^ q),
  ∀ (hp_smooth_z_dot_input : (p : ℝ) * d ≤ |∑ i, ∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)|),
  ∀ (hp_smooth_z_dot_input : ∀ i, |∫ ξ, D i (Ops.linear k' (fun i l => s * ξ (i, l)) u)
      ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)| ≤ M * d),
  ∀ j, |k| * |k'| * s ^ 2 * |u j| * ((p : ℝ) * d) ≤ ⟪|∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l))
        (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)|⟫ ∧
    ⟪|∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l))
        (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)|⟫
      ≤ M * (|k| * |k'| * s ^ 2 * |u j| * ((p : ℝ) * d)))
""",
    lean_scaling="""
∀ (N ω ρ υ σ κ f : ℝ), 0 < N →
  N ^ ω * (N ^ κ * (N ^ (ρ - υ - σ) * ((N ^ σ) ^ 2 * N ^ f)))
    = N ^ ({c0_own} * ω + {c0_rows} * ρ + {c0_fed} * υ + {c0_sigma} * σ + {c0_factor} * κ + {c0_fan_in} * f)
""",
)

CLAIMS = (SGD_STEP_TWO_LAYER, TRANSPOSE_REUSE_ACTION, SGD_STEP_CORRELATION, SIGN_RANK_ONE_ACTION,
          TRANSPOSE_REUSE_MIXED, TRANSPOSE_REUSE_UPPER, TRANSPOSE_REUSE_SPECTRAL, TRANSPOSE_REUSE_STEIN)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("transpose_reuse_mean",)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
