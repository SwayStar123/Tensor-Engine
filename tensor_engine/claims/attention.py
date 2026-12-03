"""Attention: contract (scores), softmax, attend, rope; forward and backward.

Lean: statements generated into `formal/TensorEngine/Generated/Attention.lean`; proofs in
`formal/TensorEngine/Proofs/Attention.lean`. The backward maps (`Ops.contractBackA/B`, `Ops.causalSoftmaxBackRow`,
`Ops.attendBackP/V`, in `formal/TensorEngine/Ops/Attention.lean`) are compared with torch autograd of torch_ops by
`tests/test_lean_differential_attention.py`, and proved to be the adjoints of their forward ops' derivatives
(`EXTRA_THEOREMS`)."""
from __future__ import annotations

from ..assumptions import CONTRACT_GRADIENT_INDEPENDENCE
from .core import Bounds, Claim, F, PROBABILITY, claim_exports

AREA = "Attention"
# Lean modules the generated statements import: the area's executable ops (`Ops/Attention.lean`) and the
# shared bridge to ℝ (`OpsReal.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops.Attention", "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

ROPE_ROTATION = Claim(
    name="rope_rotation",
    bounds=Bounds.EXACT,
    used_by="rules.forward / rules.delta (rope)",
    statement=("RoPE as executed (`Ops.rope`, rotate-half, angle_i = t base^(-2i/d)) at any position t and base "
               "preserves the sum of squares, sum_j rope(x)_j^2 = sum_j x_j^2, and is linear, so a change dx "
               "of the input changes the output by rope(dx). Deterministic. Exponent: that of its input "
               "(for the output and for its change)."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (base : ℝ) (t h : ℕ) (x dx : Fin (h + h) → ℝ),
  (∑ j, (Ops.rope base t h x j) ^ 2 = ∑ j, x j ^ 2) ∧
    ∀ j, Ops.rope base t h (fun j' => x j' + dx j') j - Ops.rope base t h x j = Ops.rope base t h dx j
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

ATTEND_MEAN_PLUS_NOISE = Claim(
    name="attend_mean_plus_noise",
    bounds=Bounds.EXACT,
    conditional_on=("value independence (the engine's beta)",),
    used_by="rules.forward (attend: weights x values summed over the keys)",
    statement=("Attention's weighted sum as executed (`Ops.attend`: sum_k p_k v_k) of values v_k = m + xi_k "
               "(xi_k pairwise uncorrelated, E[xi_k xi_k'] = 0 for k != k', mean zero, second moment s^2, in "
               "L^2; independence is not needed: the independent case is the corollary "
               "`attend_mean_plus_noise_independent`) "
               "with fixed weights p: "
               "E[out^2] = (sum_k p_k)^2 m^2 + (sum_k p_k^2) s^2. With K = N^k keys of uniform weight N^w: "
               "the output's exponent is max(k + w + mean, k/2 + w + noise). Uniform softmax weights "
               "(w = -k) average independent values down by K^-1/2; the engine's value_independence beta "
               "sets the common part's relative size K^-beta/2 (an assumption, not part of this identity)."),
    terms=((("size", F(1)), ("weight", F(1)), ("mean", F(1))),
           (("size", F(1, 2)), ("weight", F(1)), ("noise", F(1)))),
    counts=("size",),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # uniform weights: K^2 w^2 m^2 + K w^2 s^2
    lean_identity=PROBABILITY + """
  (T : ℕ) (p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) →
  (∀ k k', k ≠ k' → ∫ ω, ξ k ω * ξ k' ω = 0) →
  (∀ k, ∫ ω, ξ k ω = 0) →
  (∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.attend p fun k => m + ξ k ω) ^ 2 = (∑ k, p k) ^ 2 * m ^ 2 + (∑ k, p k ^ 2) * s ^ 2
""",
    lean_scaling="""
∀ (N k w μ σ : ℝ), 0 < N →
  (N ^ k * N ^ w) ^ 2 * (N ^ μ) ^ 2 + (N ^ k * (N ^ w) ^ 2) * (N ^ σ) ^ 2
    = (N ^ ({c0_size} * k + {c0_weight} * w + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_size} * k + {c1_weight} * w + {c1_noise} * σ)) ^ 2
""",
)

# ----- contract (scores S_qk = factor * a_q . b_k) ----------------------------------------------------------

CONTRACT_INIT_FORWARD = Claim(
    name="contract_init_forward",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (contract of two different tensors, at init). The engine leaves the product law and "
             "conditional moment bounds stated; noncoherent sign parity does not discharge them"),
    statement=("A score as executed (`Ops.contract`: S_qk = (sum_c a_qc b_kc) * factor, d contracted coordinates) "
               "at init, CONDITIONALLY on the block's input. The probability space is a product, (input x) x "
               "(randomness p of the query projection) x (randomness w of the key projection), with the product "
               "measure: the input and the two projections' weights are mutually independent. The query row is a "
               "function A(x, p), the key row a function B(x, w). Both may read the same input, so the self score "
               "(q = W_q x_i, k = W_k x_i) and any pair of rows that read the same or correlated inputs are covered: "
               "all of their dependence runs through x. Any probability space with x independent of (w_q, w_k) and "
               "w_q independent of w_k has this joint law (`contract_init_forward_of_indep`). When the rows read a "
               "common input they are NOT independent unconditionally (their squared norms move together with x), "
               "which was the round-1 hypothesis; it is kept as `contract_init_forward_unconditional`, for rows "
               "that read independent inputs. "
               "Hypotheses, for every x: the rows are in L^2 given x; the query row's conditional second-moment "
               "matrix is sa(x)^2 times the identity (E_p[A_c A_c'] = 0 for c != c' and sa(x)^2 for c = c': "
               "conditionally uncorrelated coordinates of equal second moment; independence among them and mean zero "
               "are not needed); the key row's conditional mean square is sum_c E_w[B_c^2] = d sb(x)^2 (its "
               "coordinates need not be uncorrelated, alike or centred); sa^2 sb^2 is integrable over x. "
               "Then S_qk^2 is integrable and E[S_qk^2] = factor^2 d E_x[sa(x)^2 sb(x)^2] (CLT size, exact) "
               "for every pair (q, k). "
               "Exponent reading (the third conjunct): if sa(x)^2 lies in [ca, Ca] and sb(x)^2 in [cb, Cb] for "
               "every x, then factor^2 d ca cb <= E[S^2] <= factor^2 d Ca Cb, so with sa^2 = Theta(N^(2a)) and "
               "sb^2 = Theta(N^(2b)) the exponent is a + b + d/2 + factor, two-sided. This holds for rows whose "
               "conditional mean square is bounded for every x, e.g. after an RMS norm: its output's mean square is "
               "at most gain^2 for every draw (`rms_norm_output`) and at least gain^2 / 2 for every draw whose "
               "input is above eps (`rms_norm_output_lower`). Without such bounds the exponent reading is not implied: "
               "E_x[sa^2 sb^2] can exceed E sa^2 E sb^2, by the factor 3 for the self score of Gaussian "
               "projections of an input with a Gaussian scale (`contract_init_forward_gaussian_scale`). "
               "Instantiations: q = W_q x with iid entries has conditional second-moment matrix "
               "(factor_q^2 |x|^2) I exactly (`contract_init_forward_gaussian`); a rotation within pairs "
               "(RoPE, `Ops.rope`) keeps both conditional hypotheses exactly (`rope_isotropy`, `rope_trace`); an "
               "RMS norm with a uniform gain after the Gaussian projection keeps the query row's (the row's law "
               "given x is invariant under coordinate sign flips and permutations, and the norm commutes with "
               "them: `qknorm_row_isotropy`; the key side needs only its trace); per-coordinate gains commute "
               "with sign flips but not permutations, so they can break the equality of the diagonal second "
               "moments. Not covered: operands that share one weight matrix (W_q = W_k: "
               "`contract_self_diagonal`)."),
    terms=((("a", F(1)), ("b", F(1)), ("size", F(1, 2)), ("factor", F(1))),),
    lean_identity="""
∀ {X P Q : Type*} [MeasurableSpace X] [MeasurableSpace P] [MeasurableSpace Q]
  (μX : Measure X) (μP : Measure P) (μQ : Measure Q)
  [IsProbabilityMeasure μX] [IsProbabilityMeasure μP] [IsProbabilityMeasure μQ]
  (Tq Tk d : ℕ) (factor : ℝ) (sa sb : X → ℝ)
  (A : X → P → Fin Tq → Fin d → ℝ) (B : X → Q → Fin Tk → Fin d → ℝ) (q : Fin Tq) (k : Fin Tk),
  (∀ c, Measurable fun z : X × P => A z.1 z.2 q c) →
  (∀ c, Measurable fun z : X × Q => B z.1 z.2 k c) →
  (∀ x c, MemLp (fun p => A x p q c) 2 μP) →
  (∀ x c, MemLp (fun w => B x w k c) 2 μQ) →
  (∀ x c c', ∫ p, A x p q c * A x p q c' ∂μP = if c = c' then sa x ^ 2 else 0) →
  (∀ x, ∑ c, ∫ w, B x w k c ^ 2 ∂μQ = d * sb x ^ 2) →
  Integrable (fun x => sa x ^ 2 * sb x ^ 2) μX →
  Integrable (fun z : X × P × Q =>
      (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2)
      (μX.prod (μP.prod μQ)) ∧
    ∫ z, (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2
        ∂(μX.prod (μP.prod μQ))
      = factor ^ 2 * ((d : ℝ) * ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX) ∧
    ∀ ca Ca cb Cb : ℝ, 0 ≤ ca → 0 ≤ cb → (∀ x, ca ≤ sa x ^ 2 ∧ sa x ^ 2 ≤ Ca) →
      (∀ x, cb ≤ sb x ^ 2 ∧ sb x ^ 2 ≤ Cb) →
      factor ^ 2 * ((d : ℝ) * (ca * cb))
          ≤ ∫ z, (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2
              ∂(μX.prod (μP.prod μQ)) ∧
        ∫ z, (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2
            ∂(μX.prod (μP.prod μQ)) ≤ factor ^ 2 * ((d : ℝ) * (Ca * Cb))
""",
    lean_scaling="""
∀ (N t α β κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * (N ^ t * ((N ^ α) ^ 2 * (N ^ β) ^ 2))
    = (N ^ ({c0_a} * α + {c0_b} * β + {c0_size} * t + {c0_factor} * κ)) ^ 2
""",
)

CONTRACT_SELF_DIAGONAL = Claim(
    name="contract_self_diagonal",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (contract of a tensor with itself, or of two operands coherent at init: e.g. shared "
             "query / key projections, `provenance.init_coherence`)"),
    statement=("The diagonal score of a self-contraction as executed (`Ops.contract factor x x`, S_qq = "
               "(sum_c x_qc^2) * factor) is a coherent sum: for any coordinates with E[x_qc^2] = s^2 (no "
               "independence needed), E[S_qq] = factor d s^2. So its typical size is at least factor d s^2 "
               "(exponent a + b + d + factor, with a = b the tensor's exponent); it equals that up to relative "
               "fluctuations O(d^-1/2) when the x_qc^2 are independent with bounded relative variance (not "
               "formalized). This is the row's largest entry: an off-diagonal entry (q != k, rows independent given the input) "
               "is only factor sqrt(d) s^2 (`contract_init_forward`), so the rule's exponent for a "
               "self-contraction is the max entry of a row (what bounds the softmax), not its RMS over the T "
               "keys, which is max(d - T/2, d/2) + a + b + factor. "
               "Second part, two operands coherent at init (the rule's init-coherent contractions, e.g. q = W x and "
               "k = W x with a shared projection, or q, k with separate deterministic gains after a shared "
               "projection): for any rows a_q, b_k with E[a_qc b_kc] = rho for every coordinate c (each product "
               "integrable; no independence needed), E[S_qk] = factor d rho exactly, and if S_qk is in L^2, "
               "E[S_qk^2] >= (factor d rho)^2 (variance >= 0): a lower bound, the coherent sum; the exact second "
               "moment needs the correlations between coordinates, which are not assumed. A shared projection with "
               "the same input gives b_k = a_k, i.e. the first part. The exponent reading a + b + size + factor "
               "takes rho = Theta(sa sb) (a correlation coefficient bounded below: an assumption; provenance shows "
               "only that E[a b] can be nonzero). "
               "Round 3: (i) second moment of the diagonal, under the extra hypotheses E[x_qc^4] = kappa s^4, "
               "E[x_qc^2 x_qc'^2] = s^4 for c != c' and the products integrable (e.g. independent coordinates of "
               "kurtosis kappa; Gaussian kappa = 3): E[S_qq^2] = factor^2 (d^2 s^4 + d (kappa - 1) s^4), so "
               "Var S_qq / (E S_qq)^2 = (kappa - 1)/d, so for any k > 0, with probability >= 1 - 1/k^2 (Chebyshev; not a "
               "separate Lean statement) |S_qq - E S_qq| <= k sqrt((kappa - 1)/d) E S_qq: the diagonal's exponent "
               "a + b + d + factor is two-sided. (ii) Deterministic, any vectors, factor >= 0: S_kk >= 0 and "
               "|S_qk| <= sqrt(S_qq S_kk) (Cauchy-Schwarz). So the rule's 'row's largest entry' reading is an upper "
               "bound for every entry of row q up to the ratio sqrt(S_kk / S_qq) of the row norms: exact when all "
               "rows have the same norm (e.g. after qk-norm / rms-norm), within a factor sqrt((1 + k r) / (1 - k r)), "
               "r = sqrt((kappa - 1)/d) and k r < 1, for i.i.d. rows with probability >= 1 - 2/k^2 by (i) (Chebyshev for both "
               "diagonal entries, union bound), and it is attained by the diagonal entry itself."),
    terms=((("a", F(1)), ("b", F(1)), ("size", F(1)), ("factor", F(1))),),
    lean_identity=PROBABILITY + """
  (T d : ℕ) (factor s : ℝ) (x : Fin T → Fin d → Ω → ℝ) (q : Fin T),
  (∀ c, Integrable (fun ω => x q c ω ^ 2)) →
  (∀ c, ∫ ω, x q c ω ^ 2 = s ^ 2) →
  ∫ ω, Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q = factor * ((d : ℝ) * s ^ 2) ∧
  (∀ (Tq Tk : ℕ) (a : Fin Tq → Fin d → Ω → ℝ) (b : Fin Tk → Fin d → Ω → ℝ) (q' : Fin Tq) (k : Fin Tk) (ρ : ℝ),
    (∀ c, Integrable (fun ω => a q' c ω * b k c ω)) →
    (∀ c, ∫ ω, a q' c ω * b k c ω = ρ) →
    ∫ ω, Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k = factor * ((d : ℝ) * ρ) ∧
    (MemLp (fun ω => Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k) 2 →
      (factor * ((d : ℝ) * ρ)) ^ 2 ≤ ∫ ω, (Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k) ^ 2)) ∧
  (∀ κ : ℝ, (∀ c c', Integrable (fun ω => x q c ω ^ 2 * x q c' ω ^ 2)) →
    (∀ c, ∫ ω, x q c ω ^ 4 = κ * s ^ 4) →
    (∀ c c', c ≠ c' → ∫ ω, x q c ω ^ 2 * x q c' ω ^ 2 = s ^ 4) →
    ∫ ω, (Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q) ^ 2
      = factor ^ 2 * ((d : ℝ) ^ 2 * s ^ 4 + d * (κ - 1) * s ^ 4)) ∧
  (0 ≤ factor → ∀ (ω : Ω) (k : Fin T),
    0 ≤ Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) k k ∧
      |Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q k|
        ≤ Real.sqrt (Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q
            * Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) k k))
""",
    lean_scaling="""
∀ (N t α β κ : ℝ), 0 < N →
  N ^ κ * (N ^ t * (N ^ α * N ^ β))
    = N ^ ({c0_a} * α + {c0_b} * β + {c0_size} * t + {c0_factor} * κ)
""",
)

CONTRACT_BACKWARD_KEYS = Claim(
    name="contract_backward_keys",
    bounds=Bounds.UPPER,
    used_by="rules.backward (contract: gradient to the first input, a sum over the keys)",
    statement=("The gradient of a score contraction to the queries as executed (`Ops.contractBackA`, torch "
               "autograd of `torch_ops.contract`, proved to be the adjoint of contract's derivative: "
               "`contract_vjp`): da_qc = sum_k (dS_qk * factor) b_kc, a sum over the T keys. For keys "
               "b_kc = mu_k + xi_k (column c; xi_k pairwise uncorrelated over k, mean zero, second moment s^2 (the "
               "independent case: corollary `contract_backward_keys_independent`); mu_k a "
               "deterministic part) and a fixed score gradient dS: E[da_qc^2] = factor^2 ((sum_k dS_qk mu_k)^2 "
               "+ (sum_k dS_qk^2) s^2), and (sum_k dS_qk mu_k)^2 <= (sum_k dS_qk^2)(sum_k mu_k^2) "
               "(Cauchy-Schwarz; equality iff mu is aligned with the row dS_q). Exponent reading (an upper "
               "bound, attained in the aligned case): T = N^count terms with dS entries N^grad and mu entries "
               "N^mean: max(grad + factor + count + mean, grad + factor + count/2 + noise). The rule's "
               "coherent ('training') case is mean = the keys' scale (aligned); at init it takes a common "
               "part of relative size T^-beta/2 (value_independence), an assumption outside this identity. "
               "The identity takes dS as fixed (deterministic): in a network dS is computed from a forward pass "
               "that used the keys, so treating it as independent of their noise is the gradient-independence "
               "approximation (as in `linear_backward_random`), not part of this identity. "
               "The init reading (mean = keys' scale - beta count/2) is an assumption on how dS correlates with "
               "the keys, outside this identity (tests/test_rule_findings.py): exact for repeated content (keys "
               "equal for repeated tokens); a part constant over all keys is annihilated (softmax rows sum to 0), "
               "an over-estimate by T^((1-beta)/2); keys and values read from one input x of width D give "
               "da_q = factor W_k^T Cov_p(x) W_v g_q, whose T-independent mean adds T_eff / D to the mean "
               "square (T_eff = (1 - sum p^2)^2 / sum p^2), missed once T_eff > D. The training (aligned) "
               "reading bounds all three."),
    terms=((("grad", F(1)), ("factor", F(1)), ("count", F(1)), ("mean", F(1))),
           (("grad", F(1)), ("factor", F(1)), ("count", F(1, 2)), ("noise", F(1)))),
    counts=("count",),                  # the coherent term is a Cauchy-Schwarz bound: no constants
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (Tq Tk d : ℕ) (factor s : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (μ : Fin Tk → Fin d → ℝ)
  (ξ : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (c : Fin d),
  (∀ k, MemLp (ξ k c) 2) →
  (∀ k k', k ≠ k' → ∫ ω, ξ k c ω * ξ k' c ω = 0) →
  (∀ k, ∫ ω, ξ k c ω = 0) →
  (∀ k, ∫ ω, (ξ k c ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.contractBackA factor dS (fun k c' => μ k c' + ξ k c' ω) q c) ^ 2
      = factor ^ 2 * ((∑ k, dS q k * μ k c) ^ 2 + (∑ k, dS q k ^ 2) * s ^ 2) ∧
    (∑ k, dS q k * μ k c) ^ 2 ≤ (∑ k, dS q k ^ 2) * ∑ k, μ k c ^ 2
""",
    lean_scaling="""
∀ (N t γ κ μ σ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ μ) ^ 2) + (N ^ t * (N ^ γ) ^ 2) * (N ^ σ) ^ 2)
    = (N ^ ({c0_grad} * γ + {c0_factor} * κ + {c0_count} * t + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_grad} * γ + {c1_factor} * κ + {c1_count} * t + {c1_noise} * σ)) ^ 2
""",
    regime=CONTRACT_GRADIENT_INDEPENDENCE,
    over="count",
)

CONTRACT_BACKWARD_QUERIES = Claim(
    name="contract_backward_queries",
    bounds=Bounds.UPPER,
    used_by="rules.backward (contract: gradient to the second input, a sum over the queries)",
    statement=("The gradient of a score contraction to the keys as executed (`Ops.contractBackB`, torch autograd of `torch_ops.contract`; `contract_vjp`): "
               "db_kc = sum_q (dS_qk * factor) a_qc. For queries a_qc = mu_q + xi_q (xi_q pairwise uncorrelated over "
               "q, mean zero, second moment s^2; the independent case: corollary "
               "`contract_backward_queries_independent`) and a fixed dS: E[db_kc^2] = factor^2 ((sum_q dS_qk "
               "mu_q)^2 + (sum_q dS_qk^2) s^2), with (sum_q dS_qk mu_q)^2 <= (sum_q dS_qk^2)(sum_q mu_q^2). "
               "Exponent reading as `contract_backward_keys`, count = the queries that see key k (the op's "
               "``queries``: a key mask's attending count, claims.KEYMASK_ATTENDING_COUNTS). Causal "
               "attention: key k has T - k queries with weights ~ 1/(q+1) at init, so the rule's count = T is right "
               "in exponent; the sums differ by log factors and early keys get larger gradients, which exponents do "
               "not see. dS is fixed: its independence of the queries' noise is the gradient-independence "
               "approximation, not part of this identity. At init the reading assumes the output gradient at query "
               "q repeats with the query's content; independent across positions db adds incoherently (measured "
               "-0.45 vs -1/4 at beta = 1/2: over-estimate), repeating by token it matches (-0.235) "
               "(docs/findings.md, round-2 rule findings; not a test)."),
    terms=((("grad", F(1)), ("factor", F(1)), ("count", F(1)), ("mean", F(1))),
           (("grad", F(1)), ("factor", F(1)), ("count", F(1, 2)), ("noise", F(1)))),
    counts=("count",),
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (Tq Tk d : ℕ) (factor s : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (μ : Fin Tq → Fin d → ℝ)
  (ξ : Fin Tq → Fin d → Ω → ℝ) (k : Fin Tk) (c : Fin d),
  (∀ q, MemLp (ξ q c) 2) →
  (∀ q q', q ≠ q' → ∫ ω, ξ q c ω * ξ q' c ω = 0) →
  (∀ q, ∫ ω, ξ q c ω = 0) →
  (∀ q, ∫ ω, (ξ q c ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.contractBackB factor dS (fun q c' => μ q c' + ξ q c' ω) k c) ^ 2
      = factor ^ 2 * ((∑ q, dS q k * μ q c) ^ 2 + (∑ q, dS q k ^ 2) * s ^ 2) ∧
    (∑ q, dS q k * μ q c) ^ 2 ≤ (∑ q, dS q k ^ 2) * ∑ q, μ q c ^ 2
""",
    lean_scaling="""
∀ (N t γ κ μ σ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ μ) ^ 2) + (N ^ t * (N ^ γ) ^ 2) * (N ^ σ) ^ 2)
    = (N ^ ({c0_grad} * γ + {c0_factor} * κ + {c0_count} * t + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_grad} * γ + {c1_factor} * κ + {c1_count} * t + {c1_noise} * σ)) ^ 2
""",
    regime=CONTRACT_GRADIENT_INDEPENDENCE,
    over="count",
)

CONTRACT_BACKWARD_KEYS_ALIGNED = Claim(
    name="contract_backward_keys_aligned",
    bounds=Bounds.UPPER,
    used_by="rules.backward (contract: gradient to the first input, its sum over the keys read aligned)",
    statement=("The queries' gradient as executed (`Ops.contractBackA`: da_qc = sum_k (dS_qk * factor) b_kc, per slice "
               "s of the head dims; batch is not an axis of these exponents, over a batch the same bound holds with S "
               "the batch's slices too) for any score gradient and any keys. Over the whole tensor, no law assumed: "
               "sum_sqc da^2 <= factor^2 (sum_sqk dS^2)(sum_skc b^2) (Cauchy-Schwarz), i.e. with S slices and Tk key "
               "positions ms(da) <= factor^2 S Tk^2 ms(dS) ms(b), every mean square over its whole tensor (masked "
               "score gradients count as zeros). Exponent grad + factor + count + operand, the inputs' tracked scales "
               "read as their whole-tensor RMS (for the score gradient, the softmax rule's 1 / keys under spread "
               "attention; under a causal mask, at its rows' aggregate count, `softmax_row_count`, an upper bound under "
               "the stated row law), where count is all the key positions (the operands' derived extents, the scores "
               "consumed only by their normaliser at the contraction's own counts) and "
               "the slices do not grow: the rule reads this claim only there; elsewhere it reads the two-term claim's "
               "exponent, resting on `no local concentration` where K_eff is one or count is not all of them. Locally, "
               "with V the keys query q sees in slice s (dS = 0 off V): da_sqc^2 <= factor^2 (sum_{k in V} dS^2)(sum_{k in V} "
               "b^2), with equality for keys proportional to the row on V, and if every visible set's keys have sum of "
               "squares at most E, sum_sqc da^2 <= factor^2 (sum of the visible dS^2) E. A narrower visible count, or "
               "growing slices, needs E at its share of the keys' energy: it fails for tensors concentrated in one "
               "window or head by (Tk / K)^1/2 or S^1/2. The executed causal and sink softmax backward vanish on "
               "k > q (the last two conjuncts). An upper bound, attained per slice by rank-one alignment."),
    terms=((("grad", F(1)), ("factor", F(1)), ("count", F(1)), ("operand", F(1))),),
    counts=("count",),
    terms_kind="bound",
    lean_identity="""
(∀ (S Tq Tk d : ℕ) (factor : ℝ) (dS : Fin S → Fin Tq → Fin Tk → ℝ) (b : Fin S → Fin Tk → Fin d → ℝ),
    ∑ s, ∑ q, ∑ c, (Ops.contractBackA factor (dS s) (b s) q c) ^ 2
        ≤ factor ^ 2 * ((∑ s, ∑ q, ∑ k, dS s q k ^ 2) * ∑ s, ∑ k, ∑ c, b s k c ^ 2) ∧
    ∀ V : Fin S → Fin Tq → Finset (Fin Tk), (∀ s q k, k ∉ V s q → dS s q k = 0) →
      (∀ s q c, (Ops.contractBackA factor (dS s) (b s) q c) ^ 2
          ≤ factor ^ 2 * ((∑ k ∈ V s q, dS s q k ^ 2) * ∑ k ∈ V s q, b s k c ^ 2)) ∧
      (∀ s q c (l : ℝ), (∀ k ∈ V s q, b s k c = l * dS s q k) →
        (Ops.contractBackA factor (dS s) (b s) q c) ^ 2
          = factor ^ 2 * ((∑ k ∈ V s q, dS s q k ^ 2) * ∑ k ∈ V s q, b s k c ^ 2)) ∧
      ∀ E : ℝ, (∀ s q, ∑ k ∈ V s q, ∑ c, b s k c ^ 2 ≤ E) →
        ∑ s, ∑ q, ∑ c, (Ops.contractBackA factor (dS s) (b s) q c) ^ 2
          ≤ factor ^ 2 * ((∑ s, ∑ q, ∑ k ∈ V s q, dS s q k ^ 2) * E)) ∧
  (∀ (T : ℕ) (s dP : Fin T → Fin T → ℝ) (q k : Fin T), ¬ k ≤ q → Ops.causalSoftmaxBack s dP q k = 0) ∧
  ∀ (T : ℕ) (s : Fin T → Fin T → ℝ) (β : ℝ) (dP : Fin T → Fin T → ℝ) (q k : Fin T), ¬ k ≤ q →
    Ops.causalSinkBack s β dP q k = 0
""",
    lean_scaling="""
∀ (N t γ κ μ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ μ) ^ 2))
    = (N ^ ({c0_grad} * γ + {c0_factor} * κ + {c0_count} * t + {c0_operand} * μ)) ^ 2
""",
)

CONTRACT_BACKWARD_QUERIES_ALIGNED = Claim(
    name="contract_backward_queries_aligned",
    bounds=Bounds.UPPER,
    used_by="rules.backward (contract: gradient to the second input, its sum over the queries read aligned)",
    statement=("The keys' gradient as executed (`Ops.contractBackB`: db_kc = sum_q (dS_qk * factor) a_qc, per slice s "
               "of the head dims, per example) for any score "
               "gradient and any queries. Over the whole tensor, no law assumed: sum_skc db^2 <= factor^2 (sum_sqk "
               "dS^2)(sum_sqc a^2), i.e. ms(db) <= factor^2 S Tq^2 ms(dS) ms(a) with Tq query positions: exponent "
               "grad + factor + count + operand (tracked scales read as whole-tensor RMS, as for the keys) where "
               "count is all the query positions (derived, whole) and the slices "
               "do not grow: the rule reads this claim only there; elsewhere it reads the two-term claim's exponent, "
               "resting on `no local concentration` where K_eff is one or count is not all of them. Locally, with V "
               "the queries that see key k in slice s (dS = 0 off V; causal: q >= k, "
               "`contract_backward_keys_aligned`'s last conjuncts): db_skc^2 <= factor^2 (sum_{q in V} dS^2)"
               "(sum_{q in V} a^2), with equality for queries proportional to the column, and the summed form with "
               "a bound E on every visible set's queries; a narrower count or growing slices need E at its share "
               "(no concentration), as for the keys. An upper bound, attained per slice by rank-one alignment."),
    terms=((("grad", F(1)), ("factor", F(1)), ("count", F(1)), ("operand", F(1))),),
    counts=("count",),
    terms_kind="bound",
    lean_identity="""
∀ (S Tq Tk d : ℕ) (factor : ℝ) (dS : Fin S → Fin Tq → Fin Tk → ℝ) (a : Fin S → Fin Tq → Fin d → ℝ),
  ∑ s, ∑ k, ∑ c, (Ops.contractBackB factor (dS s) (a s) k c) ^ 2
      ≤ factor ^ 2 * ((∑ s, ∑ q, ∑ k, dS s q k ^ 2) * ∑ s, ∑ q, ∑ c, a s q c ^ 2) ∧
  ∀ V : Fin S → Fin Tk → Finset (Fin Tq), (∀ s q k, q ∉ V s k → dS s q k = 0) →
    (∀ s k c, (Ops.contractBackB factor (dS s) (a s) k c) ^ 2
        ≤ factor ^ 2 * ((∑ q ∈ V s k, dS s q k ^ 2) * ∑ q ∈ V s k, a s q c ^ 2)) ∧
    (∀ s k c (l : ℝ), (∀ q ∈ V s k, a s q c = l * dS s q k) →
      (Ops.contractBackB factor (dS s) (a s) k c) ^ 2
        = factor ^ 2 * ((∑ q ∈ V s k, dS s q k ^ 2) * ∑ q ∈ V s k, a s q c ^ 2)) ∧
    ∀ E : ℝ, (∀ s k, ∑ q ∈ V s k, ∑ c, a s q c ^ 2 ≤ E) →
      ∑ s, ∑ k, ∑ c, (Ops.contractBackB factor (dS s) (a s) k c) ^ 2
        ≤ factor ^ 2 * ((∑ s, ∑ k, ∑ q ∈ V s k, dS s q k ^ 2) * E)
""",
    lean_scaling="""
∀ (N t γ κ μ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ μ) ^ 2))
    = (N ^ ({c0_grad} * γ + {c0_factor} * κ + {c0_count} * t + {c0_operand} * μ)) ^ 2
""",
)

# ----- causal softmax ------------------------------------------------------------------------------------------

SOFTMAX_UNIFORM_INIT = Claim(
    name="softmax_uniform_init",
    bounds=Bounds.EXACT,
    used_by="rules.forward (softmax)",
    statement=("The causal softmax as executed (`Ops.causalSoftmaxRow`, max-shifted, masked keys k > q) at "
               "constant scores (zero-init queries or keys) gives row q exactly the uniform weights 1/(q+1) on "
               "its q+1 unmasked keys and 0 on the masked ones; for any scores every weight is in [0, 1] "
               "(and each row sums to 1: `Ops.causalSoftmaxRow_sum`). Exponent: -keys, reading K = q+1 = N^keys "
               "for its rows' aggregate (`softmax_row_count`). The rule uses this exponent for every input "
               "(only the input's boundedness is required); for non-uniform weights it is the weights' mean "
               "1/K, while their RMS lies between 1/K and 1/sqrt(K) (a weight concentrated on O(1) keys). "
               "Spread attention: scores whose range on the unmasked keys is at most 2M (s_j - s_k <= 2M for "
               "all j, k <= q) give every unmasked weight in [e^{-2M}/K, e^{2M}/K], so the exponent -keys "
               "holds for every weight, two-sided with constants e^{+-2M}, when M is bounded independently of "
               "the scaling axes (the rule's assumption; see `softmax_derivative` for sharp attention)."),
    terms=((("keys", F(-1)),),),
    lean_identity="""
(∀ (T : ℕ) (q : Fin T) (c : ℝ) (k : Fin T),
    Ops.causalSoftmaxRow q (fun _ => c) k = if k ≤ q then 1 / (((q : ℕ) : ℝ) + 1) else 0) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (k : Fin T),
    0 ≤ Ops.causalSoftmaxRow q s k ∧ Ops.causalSoftmaxRow q s k ≤ 1) ∧
  ∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (M : ℝ),
    (∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) →
    ∀ k, k ≤ q →
      Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 1) ≤ Ops.causalSoftmaxRow q s k ∧
        Ops.causalSoftmaxRow q s k ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1)
""",
    lean_scaling="""
∀ (N t : ℝ), 0 < N →
  (N ^ t)⁻¹ = N ^ ({c0_keys} * t)
""",
)

SOFTMAX_DERIVATIVE = Claim(
    name="softmax_derivative",
    bounds=Bounds.EXACT,
    unattained=("causal rows over a growing count are read at their aggregate under the row cotangent law, an upper "
                "bound: a cotangent constant along each row meets it with zero score gradient "
                "(`Softmax.unattained_inputs`)"),
    used_by="rules.backward (softmax) and rules.delta (softmax)",
    statement=("The causal softmax's backward map as executed (`Ops.causalSoftmaxBackRow`: dS_k = P_k (v_k - "
               "sum_j v_j P_j), autograd of `primitives.softmax.causal_softmax`) is the adjoint of the row's "
               "derivative (`causalSoftmax_vjp`) and, the Jacobian being symmetric, also its Jacobian-vector "
               "product (`causalSoftmaxRow_hasDerivAt`): the same map sends a weight gradient v = dP to the "
               "score gradient and a score change v = ds to the weights' change. Every row of it sums to 0 "
               "(any scores). At constant scores (uniform weights, init) row q is (v_k - mean_{j<=q} v_j)/(q+1) "
               "on its K = q+1 unmasked keys (0 on masked ones), so sum_k dS_k^2 = (sum_{k<=q} v_k^2 - "
               "(sum_{k<=q} v_k)^2 / K) / K^2 <= sum_{k<=q} v_k^2 / K^2, with equality iff v's unmasked mean is "
               "zero (mean subtraction can only shrink it). For any scores, sum_k dS_k^2 <= (max_k P_k)^2 "
               "sum_{k<=q} v_k^2 and >= (min_{k<=q} P_k)^2 sum_{k<=q} (v_k - mean v)^2 (stated with any bound "
               "pmax >= every unmasked weight, and 0 <= pmin <= every unmasked weight; mean v over the K "
               "unmasked keys). Scores whose range on the unmasked keys is at most 2M give every weight in "
               "[e^{-2M}/K, e^{2M}/K] (`softmax_uniform_init`), so e^{-4M} sum_{k<=q} (v_k - mean v)^2 / K^2 "
               "<= sum_k dS_k^2 <= e^{4M} sum_{k<=q} v_k^2 / K^2: the exponent (RMS over the K keys) v - keys "
               "holds two-sided (v not concentrated on its mean) with constants e^{+-4M}, reading K = N^keys "
               "for a row. Causal rows over a growing count (different K_q) are read at their aggregate "
               "(`softmax_row_count` (vii)) under its row law, an upper bound only (`unattained`). Assumption "
               "of the rule (spread attention): M bounded independently of the scaling axes. "
               "Any scores (round 3), with P the row's weights, D = sum_j v_j P_j and sums over the K unmasked "
               "keys: (i) exactly sum_k dS_k^2 = sum_k P_k^2 (v_k - D)^2; (ii) sum_k dS_k^2 <= (1/4) sum_k v_k^2 "
               "(the derivative's operator norm is at most 1/2; best constant: K = 2, constant scores, v = (1, -1) "
               "give equality by the constant-score formula); (iii) for every key k0, sum_k dS_k^2 <= "
               "8 (1 - P_k0)^2 sum_k v_k^2 (a saturated row, one key carrying 1 - r, has derivative O(r)); "
               "(iv) for a top key k0 (every unmasked weight <= P_k0) sum_k dS_k^2 <= 32 (P_k0 (1 - P_k0))^2 "
               "sum_k v_k^2 for every v, and (v) for every unmasked k0 the unit gradient v = e_k0 (sum_k v_k^2 = 1) "
               "gives sum_k dS_k^2 >= (P_k0 (1 - P_k0))^2: the worst-case gain of the derivative (RMS to RMS over "
               "the K keys) is Theta(p_max (1 - p_max)), constants 1 and sqrt(32); (vi) the pmax^2 bound is "
               "attained: if v vanishes on every unmasked key whose weight is not c and D = 0, sum_k dS_k^2 = "
               "c^2 sum_k v_k^2 (e.g. two tied top keys with v = (1, -1) on them). "
               "Regimes of the rule's reading (exponent v - keys, i.e. sum dS^2 <~ sum v^2 / K^2). The reading "
               "ASSUMES SPREAD ATTENTION. Worst case over v: it is an upper "
               "bound up to constants for every v exactly when p_max (1 - p_max) = O(1/K): spread rows (p_max = "
               "O(1/K), e.g. score range 2M with M bounded: constant e^{4M}) and saturated rows (1 - p_max = "
               "O(1/K), by (iii)); in the spread regime it is attained (two-sided, v not concentrated on its "
               "mean). In between it is NOT an upper bound: with p_max = K^-mu (0 <= mu < 1, 1 - p_max bounded "
               "below) the worst-case exponent is v - mu keys ((iv), attained by (v)), so the rule under-estimates "
               "by up to (1 - mu) keys (mu = 0: exponent v instead of v - keys). Typical case, v independent of "
               "the scores (the gradient-independence approximation; at init dP = dO V^T): for v with uncorrelated "
               "mean-zero entries of second moment rho^2 and fixed weights, (i) gives E sum_k dS_k^2 = rho^2 "
               "sum_k P_k^2 (1 - 2 P_k + sum_j P_j^2), between rho^2 sum_k P_k^2 (1 - P_k)^2 and 2 rho^2 sum_k "
               "P_k^2 (computed from (i); not a separate Lean statement), so the RMS gain squared is ~ sum P^2 / K "
               "= 1 / (K K_eff), K_eff = 1 / sum_k P_k^2 (the effective number of keys): exponent v - keys/2 - "
               "(1/2) log_N K_eff, i.e. v - keys - (1/2) log_N (K_eff / K). The reading is right for random v "
               "when K_eff = Theta(K): at init with Gaussian scores of O(1) standard deviation sigma, sum P^2 ~ "
               "e^{sigma^2} / K, a constant gain factor e^{sigma^2 / 2}. With p_max = K^-mu, p_max^2 <= sum P^2 <= "
               "p_max gives K^mu <= K_eff <= K^(2 mu): for random v the reading certainly fails when mu < 1/2 "
               "(K_eff <= K^(2 mu) << K), can fail for any mu < 1 if the mass sits on ~K^mu keys of weight K^-mu "
               "(K_eff = K^mu), and holds if a few keys carry K^-mu each and the rest is spread (K_eff ~ K); in "
               "the worst case over v it fails for every mu < 1 (above). Scores O(1) in exponent still "
               "allow a range c ln K (sharp attention), which exponents do not see: the largest weight is then up "
               "to K^{c-1} (Theta(1) for c >= 1) and the derivative O(v); measured slope "
               "~0 instead of -1 for v on the top key at c = 1. Gaussian O(1) scores have range ~ 2 sigma "
               "sqrt(2 ln K), so M is not bounded: e^{±4M} = K^{o(1)}, the exponent is right in the limit but "
               "finite-K slopes are shallower and seed-dependent (about -0.8 to -1.05 at sigma 1, -0.5 to -0.95 "
               "at sigma 2, K = 64..4096; docs/findings.md, round-2 rule findings)."),
    terms=((("v", F(1)), ("keys", F(-1))),),
    lean_identity="""
(∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ), ∑ k, Ops.causalSoftmaxBackRow q s dP k = 0) ∧
  (∀ (T : ℕ) (q : Fin T) (c : ℝ) (dP : Fin T → ℝ),
    (∀ k, Ops.causalSoftmaxBackRow q (fun _ => c) dP k
        = if k ≤ q then (dP k - (∑ j, if j ≤ q then dP j else 0) / (((q : ℕ) : ℝ) + 1)) / (((q : ℕ) : ℝ) + 1)
          else 0) ∧
    ∑ k, Ops.causalSoftmaxBackRow q (fun _ => c) dP k ^ 2
        = ((∑ k, if k ≤ q then dP k ^ 2 else 0)
            - (∑ k, if k ≤ q then dP k else 0) ^ 2 / (((q : ℕ) : ℝ) + 1)) / (((q : ℕ) : ℝ) + 1) ^ 2 ∧
    ∑ k, Ops.causalSoftmaxBackRow q (fun _ => c) dP k ^ 2
        ≤ (∑ k, if k ≤ q then dP k ^ 2 else 0) / (((q : ℕ) : ℝ) + 1) ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ) (pmax : ℝ),
    (∀ k, k ≤ q → Ops.causalSoftmaxRow q s k ≤ pmax) →
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2 ≤ pmax ^ 2 * ∑ k, (if k ≤ q then dP k ^ 2 else 0)) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ) (pmin : ℝ), 0 ≤ pmin →
    (∀ k, k ≤ q → pmin ≤ Ops.causalSoftmaxRow q s k) →
    pmin ^ 2 * ∑ k, (if k ≤ q then
        (dP k - (∑ j, if j ≤ q then dP j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
      ≤ ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ) (M : ℝ),
    (∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) →
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2
        ≤ Real.exp (4 * M) / (((q : ℕ) : ℝ) + 1) ^ 2 * ∑ k, (if k ≤ q then dP k ^ 2 else 0) ∧
      Real.exp (-(4 * M)) / (((q : ℕ) : ℝ) + 1) ^ 2 * ∑ k, (if k ≤ q then
          (dP k - (∑ j, if j ≤ q then dP j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
        ≤ ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ),
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2
      = ∑ k, Ops.causalSoftmaxRow q s k ^ 2 * (dP k - ∑ j, dP j * Ops.causalSoftmaxRow q s j) ^ 2) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ),
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2 ≤ 1 / 4 * ∑ k, (if k ≤ q then dP k ^ 2 else 0)) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ) (k0 : Fin T),
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2
      ≤ 8 * (1 - Ops.causalSoftmaxRow q s k0) ^ 2 * ∑ k, (if k ≤ q then dP k ^ 2 else 0)) ∧
  (∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ) (k0 : Fin T),
    (∀ k, k ≤ q → Ops.causalSoftmaxRow q s k ≤ Ops.causalSoftmaxRow q s k0) →
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2
      ≤ 32 * (Ops.causalSoftmaxRow q s k0 * (1 - Ops.causalSoftmaxRow q s k0)) ^ 2
          * ∑ k, (if k ≤ q then dP k ^ 2 else 0)) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (k0 : Fin T), k0 ≤ q →
    (Ops.causalSoftmaxRow q s k0 * (1 - Ops.causalSoftmaxRow q s k0)) ^ 2
      ≤ ∑ k, Ops.causalSoftmaxBackRow q s (fun j => if j = k0 then 1 else 0) k ^ 2) ∧
  ∀ (T : ℕ) (q : Fin T) (s dP : Fin T → ℝ) (c : ℝ),
    (∀ k, k ≤ q → Ops.causalSoftmaxRow q s k = c ∨ dP k = 0) →
    ∑ j, dP j * Ops.causalSoftmaxRow q s j = 0 →
    ∑ k, Ops.causalSoftmaxBackRow q s dP k ^ 2 = c ^ 2 * ∑ k, (if k ≤ q then dP k ^ 2 else 0)
""",
    lean_scaling="""
∀ (N t γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 / (N ^ t) ^ 2 = (N ^ ({c0_v} * γ + {c0_keys} * t)) ^ 2
""",
)

# ----- attend (out_qc = sum_k p_qk v_kc) backward ------------------------------------------------------------------

ATTEND_BACKWARD_VALUES = Claim(
    name="attend_backward_values",
    bounds=Bounds.UPPER,
    used_by="rules.backward (attend: gradient to the values, a sum over the queries)",
    statement=("The gradient of attention's weighted sum to the values as executed (`Ops.attendBackV`, "
               "autograd of `primitives.attend.attend`; `attend_vjp`): dv_kc = sum_q g_qc p_qk, a sum over the queries "
               "attending to key k. For output gradients g_qc = mu_q + xi_q (column c; xi_q pairwise uncorrelated "
               "over q (the independent case: corollary `attend_backward_values_independent`), "
               "mean zero, second moment s^2) and fixed weights p: E[dv_kc^2] = (sum_q p_qk mu_q)^2 + "
               "(sum_q p_qk^2) s^2, with (sum_q p_qk mu_q)^2 <= (sum_q p_qk^2)(sum_q mu_q^2) (Cauchy-Schwarz, "
               "equality iff aligned). Exponent reading (upper bound): T = N^count queries that see key k (the op's "
               "``queries``), weights N^weight, "
               "mu entries N^mean: max(weight + count + mean, weight + count/2 + noise). The rule's 'training' "
               "case is the aligned one (mean = g's scale), its 'init' case a common part of relative size "
               "T^-beta/2 (value_independence: an assumption). Causal count: T - k queries (see "
               "`contract_backward_queries`). The identity takes the weights p as fixed (deterministic): "
               "treating them as independent of the gradient's noise is the gradient-independence "
               "approximation, not part of this identity."),
    terms=((("weight", F(1)), ("count", F(1)), ("mean", F(1))),
           (("weight", F(1)), ("count", F(1, 2)), ("noise", F(1)))),
    counts=("count",),
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (Tq Tk d : ℕ) (s : ℝ) (p : Fin Tq → Fin Tk → ℝ) (μ : Fin Tq → Fin d → ℝ)
  (ξ : Fin Tq → Fin d → Ω → ℝ) (k : Fin Tk) (c : Fin d),
  (∀ q, MemLp (ξ q c) 2) →
  (∀ q q', q ≠ q' → ∫ ω, ξ q c ω * ξ q' c ω = 0) →
  (∀ q, ∫ ω, ξ q c ω = 0) →
  (∀ q, ∫ ω, (ξ q c ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.attendBackV p (fun q c' => μ q c' + ξ q c' ω) k c) ^ 2
      = (∑ q, p q k * μ q c) ^ 2 + (∑ q, p q k ^ 2) * s ^ 2 ∧
    (∑ q, p q k * μ q c) ^ 2 ≤ (∑ q, p q k ^ 2) * ∑ q, μ q c ^ 2
""",
    lean_scaling="""
∀ (N t w μ σ : ℝ), 0 < N →
  (N ^ t * (N ^ w) ^ 2) * (N ^ t * (N ^ μ) ^ 2) + (N ^ t * (N ^ w) ^ 2) * (N ^ σ) ^ 2
    = (N ^ ({c0_weight} * w + {c0_count} * t + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_weight} * w + {c1_count} * t + {c1_noise} * σ)) ^ 2
""",
)

ATTEND_BACKWARD_PROBS = Claim(
    name="attend_backward_probs",
    bounds=Bounds.UPPER,
    used_by="rules.backward (attend: gradient to the weights, a sum over the value dims)",
    statement=("The gradient of attention's weighted sum to the weights as executed (`Ops.attendBackP`, "
               "autograd of `primitives.attend.attend`; `attend_vjp`): dp_qk = sum_c g_qc v_kc, a sum over the D value "
               "dims (per head). For values v_kc = mu_c + xi_c (row k; xi_c pairwise uncorrelated over c (the "
               "independent case: corollary `attend_backward_probs_independent`), mean zero, "
               "second moment s^2) and a fixed output gradient g: E[dp_qk^2] = (sum_c g_qc mu_c)^2 + "
               "(sum_c g_qc^2) s^2, with (sum_c g_qc mu_c)^2 <= (sum_c g_qc^2)(sum_c mu_c^2). Exponent reading "
               "(upper bound): D = N^count dims, g entries N^grad, mu entries N^mean: max(grad + count + mean, "
               "grad + count/2 + noise). The rule's 'training' case is the aligned one (mean = v's scale: "
               "+ count), its 'init' case independent terms (a common part of relative size D^-1/2: "
               "+ count/2). The identity takes the output gradient g as fixed (deterministic): treating it as "
               "independent of the values' noise is the gradient-independence approximation, not part of this "
               "identity."),
    terms=((("grad", F(1)), ("count", F(1)), ("mean", F(1))),
           (("grad", F(1)), ("count", F(1, 2)), ("noise", F(1)))),
    counts=("count",),
    terms_kind="bound",
    lean_identity=PROBABILITY + """
  (Tq Tk d : ℕ) (s : ℝ) (g : Fin Tq → Fin d → ℝ) (μ : Fin Tk → Fin d → ℝ)
  (ξ : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (k : Fin Tk),
  (∀ c, MemLp (ξ k c) 2) →
  (∀ c c', c ≠ c' → ∫ ω, ξ k c ω * ξ k c' ω = 0) →
  (∀ c, ∫ ω, ξ k c ω = 0) →
  (∀ c, ∫ ω, (ξ k c ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.attendBackP g (fun k' c => μ k' c + ξ k' c ω) q k) ^ 2
      = (∑ c, g q c * μ k c) ^ 2 + (∑ c, g q c ^ 2) * s ^ 2 ∧
    (∑ c, g q c * μ k c) ^ 2 ≤ (∑ c, g q c ^ 2) * ∑ c, μ k c ^ 2
""",
    lean_scaling="""
∀ (N t γ μ σ : ℝ), 0 < N →
  (N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ μ) ^ 2) + (N ^ t * (N ^ γ) ^ 2) * (N ^ σ) ^ 2
    = (N ^ ({c0_grad} * γ + {c0_count} * t + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_grad} * γ + {c1_count} * t + {c1_noise} * σ)) ^ 2
""",
)

ATTEND_BACKWARD_VALUES_ALIGNED = Claim(
    name="attend_backward_values_aligned",
    bounds=Bounds.UPPER,
    used_by="rules.backward (attend: gradient to the values, its sum over the queries read aligned)",
    statement=("The values' gradient as executed (`Ops.attendBackV`: dv_kc = sum_q g_qc p_qk, per slice s of the head "
               "dims, per example) for any weights and any "
               "output gradient. Over the whole tensor, no law assumed: sum_skc dv^2 <= (sum_sqk p^2)(sum_sqc g^2), "
               "i.e. ms(dv) <= S Tq^2 ms(p) ms(g) with Tq query positions, every mean square over its whole tensor "
               "(masked weights count as zeros): exponent weight + count + grad, the tracked scales read as "
               "whole-tensor RMS (the weights': the softmax rule's spread-attention reading; a causal mask's sink-free "
               "weights at constant scores have whole-tensor energy sum_q 1/K_q exactly, `softmax_row_count` (i), "
               "spread scores within e^{+-4M} of it and a sink's at most e^{4M} times it, read at its rows' aggregate "
               "count, which is a mean square per visible pair: the whole-tensor one where the rows' count is the "
               "contraction's keys, as the whole reading requires; keys outgrowing queries leave them a power apart "
               "and their contraction narrowed, `base.consume`), where count is all the query positions (derived, "
               "whole), the weights' and the values' key axes have the keys' exact derived extent (an operand "
               "broadcast over the other's keys is refused: no claim reads the sum that adds) and the slices do not "
               "grow: the rule reads this claim only there; elsewhere it reads the two-term claim's exponent, resting "
               "on `no local concentration` where K_eff is one or count is not all of them. Locally, with V the "
               "queries that see key k in slice s (p = 0 off V): dv_skc^2 <= (sum_{q in V} p^2)(sum_{q in V} g^2), with equality for "
               "gradients proportional to the weights, and the summed form with a bound E on every visible set's "
               "gradients; a narrower count or growing slices need E at its share (no concentration). The executed "
               "causal and sink softmax rows vanish on k > q (the last two conjuncts). An upper bound, attained per "
               "slice by rank-one alignment."),
    terms=((("weight", F(1)), ("count", F(1)), ("grad", F(1))),),
    counts=("count",),
    terms_kind="bound",
    lean_identity="""
(∀ (S Tq Tk d : ℕ) (p : Fin S → Fin Tq → Fin Tk → ℝ) (g : Fin S → Fin Tq → Fin d → ℝ),
    ∑ s, ∑ k, ∑ c, (Ops.attendBackV (p s) (g s) k c) ^ 2
        ≤ (∑ s, ∑ q, ∑ k, p s q k ^ 2) * ∑ s, ∑ q, ∑ c, g s q c ^ 2 ∧
    ∀ V : Fin S → Fin Tk → Finset (Fin Tq), (∀ s q k, q ∉ V s k → p s q k = 0) →
      (∀ s k c, (Ops.attendBackV (p s) (g s) k c) ^ 2 ≤ (∑ q ∈ V s k, p s q k ^ 2) * ∑ q ∈ V s k, g s q c ^ 2) ∧
      (∀ s k c (l : ℝ), (∀ q ∈ V s k, g s q c = l * p s q k) →
        (Ops.attendBackV (p s) (g s) k c) ^ 2 = (∑ q ∈ V s k, p s q k ^ 2) * ∑ q ∈ V s k, g s q c ^ 2) ∧
      ∀ E : ℝ, (∀ s k, ∑ q ∈ V s k, ∑ c, g s q c ^ 2 ≤ E) →
        ∑ s, ∑ k, ∑ c, (Ops.attendBackV (p s) (g s) k c) ^ 2 ≤ (∑ s, ∑ k, ∑ q ∈ V s k, p s q k ^ 2) * E) ∧
  (∀ (T : ℕ) (s : Fin T → ℝ) (q k : Fin T), ¬ k ≤ q → Ops.causalSoftmaxRow q s k = 0) ∧
  ∀ (T : ℕ) (s : Fin T → ℝ) (β : ℝ) (q k : Fin T), ¬ k ≤ q → Ops.causalSinkRow q s β k = 0
""",
    lean_scaling="""
∀ (N t w γ : ℝ), 0 < N →
  (N ^ t * (N ^ w) ^ 2) * (N ^ t * (N ^ γ) ^ 2)
    = (N ^ ({c0_weight} * w + {c0_count} * t + {c0_grad} * γ)) ^ 2
""",
)

ATTEND_BACKWARD_PROBS_ALIGNED = Claim(
    name="attend_backward_probs_aligned",
    bounds=Bounds.UPPER,
    used_by="rules.backward (attend: gradient to the weights, its sum over the value dims read aligned)",
    statement=("The weights' gradient as executed (`Ops.attendBackP`: dp_qk = sum_c g_qc v_kc over the D value dims, "
               "per head slice s, per example), any gradient and values, no law. Per entry dp_sqk^2 <= (sum_c "
               "g_sqc^2)(sum_c v_skc^2) (Cauchy-Schwarz; equality for values proportional to the gradient). Whole "
               "tensor: ms(dp) <= S D^2 ms(g) ms(v): exponent grad + count + values, D = N^count, the tracked "
               "scales read as whole-tensor RMS. The rule reads it only where the kernel sums the D dims alone "
               "(`base.executed`'s axes_match) and the slices do not grow; elsewhere the two-term claim, under `no "
               "local concentration` where K_eff is one or axes_match fails. Over growing slices: with E bounding "
               "every slice's values, sum dp^2 <= (sum g^2) E; a tensor concentrated in one head falls short by "
               "S^1/2. An upper bound, attained per slice by rank-one alignment."),
    terms=((("grad", F(1)), ("count", F(1)), ("values", F(1))),),
    counts=("count",),
    terms_kind="bound",
    lean_identity="""
∀ (S Tq Tk d : ℕ) (g : Fin S → Fin Tq → Fin d → ℝ) (v : Fin S → Fin Tk → Fin d → ℝ),
  (∀ s q k, (Ops.attendBackP (g s) (v s) q k) ^ 2 ≤ (∑ c, g s q c ^ 2) * ∑ c, v s k c ^ 2) ∧
  (∀ s q k (l : ℝ), (∀ c, v s k c = l * g s q c) →
    (Ops.attendBackP (g s) (v s) q k) ^ 2 = (∑ c, g s q c ^ 2) * ∑ c, v s k c ^ 2) ∧
  ∑ s, ∑ q, ∑ k, (Ops.attendBackP (g s) (v s) q k) ^ 2
      ≤ (∑ s, ∑ q, ∑ c, g s q c ^ 2) * ∑ s, ∑ k, ∑ c, v s k c ^ 2 ∧
  ∀ E : ℝ, (∀ s, ∑ k, ∑ c, v s k c ^ 2 ≤ E) →
    ∑ s, ∑ q, ∑ k, (Ops.attendBackP (g s) (v s) q k) ^ 2 ≤ (∑ s, ∑ q, ∑ c, g s q c ^ 2) * E
""",
    lean_scaling="""
∀ (N t γ μ : ℝ), 0 < N →
  (N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ μ) ^ 2)
    = (N ^ ({c0_grad} * γ + {c0_count} * t + {c0_values} * μ)) ^ 2
""",
)

# (iii): under the row law the causal rows' score-gradient energy is at most e^{4M} rho^2 sum_i 1/K_i
_ROW_LAW_AGGREGATE = """∀ (R T : ℕ) (r : Fin R → Fin T) (s v : Fin R → Fin T → ℝ) (M ρ : ℝ),
    (∀ i j k, j ≤ r i → k ≤ r i → s i j - s i k ≤ 2 * M) →
    (∀ i, (∑ k, if k ≤ r i then v i k ^ 2 else 0) ≤ (((r i : ℕ) : ℝ) + 1) * ρ ^ 2) →
    ∑ i, ∑ k, Ops.causalSoftmaxBackRow (r i) (s i) (v i) k ^ 2
      ≤ Real.exp (4 * M) * ρ ^ 2 * ∑ i, 1 / (((r i : ℕ) : ℝ) + 1)"""

# the executed rows: Tq queries over Tk keys, row i seeing the keys k <= min(i, Tk - 1) (`softmax.causal_softmax`'s
# tril); K_i = r i + 1, m = min(Tq, Tk), the row law with rho a uniform row RMS bound
_EXECUTED = """∀ (Tq Tk : ℕ) (r : Fin Tq → Fin Tk), 0 < Tq → (∀ i, (r i : ℕ) = min (i : ℕ) (Tk - 1)) →"""
_K, _M = "(((r i : ℕ) : ℝ) + 1)", "((min Tq Tk : ℕ) : ℝ)"
_RANGE = "(∀ i j k, j ≤ r i → k ≤ r i → s i j - s i k ≤ 2 * M)"
_LAW = f"(∀ i, (∑ k, if k ≤ r i then v i k ^ 2 else 0) ≤ {_K} * ρ ^ 2)"
_CAUSAL_ROWS = f"""{_EXECUTED}
    (∀ c : ℝ, ∑ i, {_K} ≤ {_M} ^ 2 * ∑ i, ∑ k, Ops.causalSoftmaxRow (r i) (fun _ => c) k ^ 2 ∧
      {_M} ^ 2 * ∑ i, ∑ k, Ops.causalSoftmaxRow (r i) (fun _ => c) k ^ 2
        ≤ 2 * (2 + Real.log Tq) * ∑ i, {_K}) ∧
    ∀ (s v : Fin Tq → Fin Tk → ℝ) (M ρ : ℝ), {_RANGE} → {_LAW} →
      {_M} ^ 2 * ∑ i, ∑ k, Ops.causalSoftmaxBackRow (r i) (s i) (v i) k ^ 2
        ≤ 2 * (2 + Real.log Tq) * (Real.exp (4 * M) * ρ ^ 2) * ∑ i, {_K}"""
_SINK_MIN = f"min ((Tq : ℝ) * {_M}) ({_M} ^ 4)"
_SINK_CHANGE = "(Ops.causalSinkRow (r i) (s i) b k * Ops.causalSinkWeight (r i) (s i) b)"
_CAUSAL_SINK_ROWS = f"""{_EXECUTED}
    (∀ (s v : Fin Tq → Fin Tk → ℝ) (b M ρ : ℝ), {_RANGE} → {_LAW} →
      {_M} ^ 2 * ∑ i, ∑ k, Ops.causalSinkBackRow (r i) (s i) b (v i) k ^ 2
        ≤ 2 * (2 + Real.log Tq) * (Real.exp (4 * M) * ρ ^ 2) * ∑ i, {_K}) ∧
    ∀ (s : Fin Tq → Fin Tk → ℝ) (b M : ℝ), {_RANGE} →
      (∀ i j, j ≤ r i → b - s i j ≤ 2 * M ∧ s i j - b ≤ 2 * M) →
      {_SINK_MIN} * ∑ i, ∑ k, {_SINK_CHANGE} ^ 2 ≤ 6 * Real.exp (8 * M) * ∑ i, {_K} ∧
      Real.exp (-(8 * M)) / 16 * ∑ i, {_K} ≤ {_SINK_MIN} * ∑ i, ∑ k, {_SINK_CHANGE} ^ 2"""

_SINK_NOISE = f"""{_EXECUTED}
    ∀ (s : Fin Tq → Fin Tk → ℝ) (b M : ℝ), {_RANGE} →
      (∀ i j, j ≤ r i → b - s i j ≤ 2 * M ∧ s i j - b ≤ 2 * M) →
      min (Tq : ℝ) ({_M} ^ 3) * ∑ i, ∑ k, {_SINK_CHANGE} ^ 2 ≤ 3 * Real.exp (8 * M) * Tq ∧
      Real.exp (-(8 * M)) / 16 * Tq ≤ min (Tq : ℝ) ({_M} ^ 3) * ∑ i, ∑ k, {_SINK_CHANGE} ^ 2"""
_SINK_MEAN_ROW = "(∑ k, Ops.causalSinkRow (r i) (s i) b k * Ops.causalSinkWeight (r i) (s i) b)"
_SINK_MEAN = f"""{_EXECUTED}
    ∀ (s : Fin Tq → Fin Tk → ℝ) (b M : ℝ), {_RANGE} →
      (∀ i j, j ≤ r i → b - s i j ≤ 2 * M ∧ s i j - b ≤ 2 * M) →
      min (Tq : ℝ) ({_M} ^ 2) * ∑ i, {_SINK_MEAN_ROW} ^ 2 ≤ 3 * Real.exp (4 * M) * Tq ∧
      Real.exp (-(8 * M)) / 16 * Tq ≤ min (Tq : ℝ) ({_M} ^ 2) * ∑ i, {_SINK_MEAN_ROW} ^ 2"""
_COVERAGE = f"""{_EXECUTED} Tk ≤ Tq →
    (Tq : ℝ) * Tk / 2 ≤ ∑ i, {_K} ∧ ∑ i, {_K} ≤ (Tq : ℝ) * Tk"""

SOFTMAX_ROW_COUNT = Claim(
    name="softmax_row_count",
    used_by=("primitives.softmax.row_count, sink_count, sink_noise_count, sink_mean_count and causal_narrows (the "
             "counts a causal softmax's or sink softmax's rules read, and its contraction's coverage)"),
    statement=("Rows of the executed causal softmax indexed by a row map r : Fin R -> Fin T (row i sees the K_i = "
               "r i + 1 keys k <= r i). (i) At constant scores the weights' energy is exactly sum_i 1/K_i. (ii) At "
               "scores whose range on each row's visible keys is at most 2M the score gradient's energy is at most "
               "e^{4M} sum_i (row i's visible cotangent energy)/K_i^2. (iii) Under the row law (each row's visible "
               "cotangent energy at most K_i rho^2, rho^2 one uniform bound on the rows' visible mean squares) it is "
               "at most e^{4M} rho^2 sum_i 1/K_i: an upper bound only (a cotangent constant along each row meets the "
               "law with zero score gradient). (iv) The sink softmax's rows: at most sum_i pmax_i^2 (row i's visible "
               "cotangent energy) for any bound pmax_i on row i's visible weights; at scores whose range on its "
               "visible keys is at most 2M, pmax_i = e^{2M}/K_i bounds them, whatever the sink logit. (v) Without the "
               "row law the aggregate fails: a cotangent (1, -1) on a 2-key row at constant scores keeps energy 1/2, a "
               "quarter of its own 2, whatever T. (vi) Square causal rows: sum_q 1/(q+1) <= 1 + log T and sum_q "
               "(q+1) = T(T+1)/2. (vii) `causal_rows`, the executed map (Tq queries over Tk keys, top-left as "
               "torch's tril: r i = min(i, Tk - 1)), with m = min(Tq, Tk): per visible pair (sum_i K_i of them) the "
               "weights' mean square at constant scores lies in [1, 2 (2 + log Tq)] / m^2, and under the row law the "
               "score gradient's is at most 2 (2 + log Tq) e^{4M} rho^2 / m^2: the rules read keys = m. (viii) "
               "`causal_sink_rows`: the sink rows' score gradient alike; their change from the sink logit, "
               "-p_k p_sink per unit db, with the sink logit within 2M of every visible score, has per visible pair a "
               "mean square in [e^{-8M} / 16, 6 e^{8M}] / min(Tq m, m^4): the rules read sink_keys = min(Tq m, "
               "m^4)^1/4: sum_i 1/K_i^3 is Theta(max(1, Tq / m^3)), carried by the first rows, not the Tq / m^3 that "
               "reading the rows' count m twice gives. (ix) `causal_sink_noise`: the sink gradient's independent "
               "part, -p_sink sum_k p_k xi_k over uncorrelated unit xi, has row variance sum_k (p_k p_sink)^2, whose "
               "mean over the queries lies in [e^{-8M} / 16, 3 e^{8M}] / min(Tq, m^3): the rules read sink_noise = "
               "min(Tq, m^3)^1/3. (x) `causal_coverage`: keys no more than queries, the visible pairs are between "
               "half and all of the Tq Tk, so their mean squares and the whole tensors' agree within 2: the "
               "contraction behind such rows stays whole (`softmax.causal_narrows`). (xi) `causal_sink_mean`: the sink "
               "gradient's coherent part, -p_sink (1 - p_sink) c on a row-constant unit cotangent c, has a squared "
               "row coefficient whose mean over the queries lies in [e^{-8M} / 16, 3 e^{4M}] / min(Tq, m^2): the "
               "rules read sink_mean = min(Tq, m^2)^1/2, sum_i 1/K_i^2 being Theta(max(1, Tq / m^2))."),
    terms=(),
    facts={"row_law_aggregate": _ROW_LAW_AGGREGATE, "causal_rows": _CAUSAL_ROWS, "causal_sink_rows": _CAUSAL_SINK_ROWS,
           "causal_sink_noise": _SINK_NOISE, "causal_coverage": _COVERAGE, "causal_sink_mean": _SINK_MEAN},
    lean_identity="""
(∀ (R T : ℕ) (r : Fin R → Fin T) (c : ℝ),
    ∑ i, ∑ k, Ops.causalSoftmaxRow (r i) (fun _ => c) k ^ 2 = ∑ i, 1 / (((r i : ℕ) : ℝ) + 1)) ∧
  (∀ (R T : ℕ) (r : Fin R → Fin T) (s v : Fin R → Fin T → ℝ) (M : ℝ),
    (∀ i j k, j ≤ r i → k ≤ r i → s i j - s i k ≤ 2 * M) →
    ∑ i, ∑ k, Ops.causalSoftmaxBackRow (r i) (s i) (v i) k ^ 2
      ≤ Real.exp (4 * M) * ∑ i, (∑ k, if k ≤ r i then v i k ^ 2 else 0) / (((r i : ℕ) : ℝ) + 1) ^ 2) ∧
  (""" + _ROW_LAW_AGGREGATE + """) ∧
  (∀ (R T : ℕ) (r : Fin R → Fin T) (s v : Fin R → Fin T → ℝ) (b : ℝ) (pmax : Fin R → ℝ),
    (∀ i k, k ≤ r i → Ops.causalSinkRow (r i) (s i) b k ≤ pmax i) →
    ∑ i, ∑ k, Ops.causalSinkBackRow (r i) (s i) b (v i) k ^ 2
      ≤ ∑ i, pmax i ^ 2 * ∑ k, (if k ≤ r i then v i k ^ 2 else 0)) ∧
  (∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (b M : ℝ),
    (∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) →
    ∀ k, k ≤ q → Ops.causalSinkRow q s b k ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1)) ∧
  (∀ (T : ℕ) (q : Fin T) (c : ℝ), (q : ℕ) = 1 →
    ∑ k, Ops.causalSoftmaxBackRow q (fun _ => c)
        (fun k => if (k : ℕ) = 0 then 1 else if (k : ℕ) = 1 then -1 else 0) k ^ 2 = 1 / 2) ∧
  (∀ T : ℕ, (∑ q : Fin T, 1 / (((q : ℕ) : ℝ) + 1)) ≤ 1 + Real.log T ∧
    ∑ q : Fin T, (((q : ℕ) : ℝ) + 1) = (T : ℝ) * (T + 1) / 2) ∧
  (""" + _CAUSAL_ROWS + """) ∧
  (""" + _CAUSAL_SINK_ROWS + """) ∧
  (""" + _SINK_NOISE + """) ∧
  (""" + _COVERAGE + """) ∧
  (""" + _SINK_MEAN + """)
""",
)

CLAIMS = (ROPE_ROTATION, ATTEND_MEAN_PLUS_NOISE, CONTRACT_INIT_FORWARD, CONTRACT_SELF_DIAGONAL,
          CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, CONTRACT_BACKWARD_KEYS_ALIGNED,
          CONTRACT_BACKWARD_QUERIES_ALIGNED, SOFTMAX_UNIFORM_INIT, SOFTMAX_DERIVATIVE,
          SOFTMAX_ROW_COUNT, ATTEND_BACKWARD_VALUES, ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES_ALIGNED,
          ATTEND_BACKWARD_PROBS_ALIGNED)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check: the backward maps
# are the adjoints of the forward ops' derivatives (and the softmax map its Jacobian-vector product)
EXTRA_THEOREMS: tuple[str, ...] = ("Ops.causalSoftmaxRow_eq", "Ops.causalSoftmaxRow_sum", "contract_vjp",
                                   "causalSoftmaxRow_hasDerivAt", "causalSoftmax_vjp", "attend_vjp",
                                   # the round-1 (independent) statements, corollaries of the uncorrelated ones
                                   "attend_mean_plus_noise_independent", "contract_init_forward_independent",
                                   "contract_backward_keys_independent", "contract_backward_queries_independent",
                                   "attend_backward_values_independent", "attend_backward_probs_independent",
                                   # the unconditional contract statement (rows reading independent inputs), the RoPE
                                   # bridge and the Gaussian-projection instantiations of the conditional claim
                                   "contract_init_forward_unconditional", "rope_isotropy", "rope_trace",
                                   "contract_init_forward_gaussian", "contract_init_forward_gaussian_scale",
                                   "contract_gaussian_rows_not_independent", "gaussian_equivariant_isotropy",
                                   "rmsnormGain_equivariant", "rms_gaussian_row_isotropy", "qknorm_row_isotropy",
                                   "AttnCond.contract_init_forward_of_indep")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
