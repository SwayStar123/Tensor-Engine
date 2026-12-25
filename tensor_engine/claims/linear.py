"""Linear maps: forward at init, zero init (grown part), backward (W^T g).

Lean: statements generated into `formal/TensorEngine/Generated/Linear.lean`; proofs in
`formal/TensorEngine/Proofs/Linear.lean`, the certificate-fact forms (`Claim.facts`) in `Proofs/LinearFacts.lean`."""
from __future__ import annotations

from ..assumptions import (ATTAINED_ACCUMULATED_UPDATE, BACKWARD_ALIGNMENT, OWN_ROW, RANDOM_BACKWARD_INDEPENDENCE,
                           RANDOM_FORWARD_INDEPENDENCE, UNBUILT_CHANGE_INDEPENDENCE, UNCORRELATED_COPY_GRADIENTS,
                           VANISHING_Z_DOT)
from .core import Bounds, F, Claim, PROBABILITY, claim_exports

AREA = "Linear"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Probability.Moments.Basic",
                                 "Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic", "TensorEngine.Ops")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
LEAN_PROOF = "LinearFacts"

# The certificate-fact forms: every hypothesis is a fact a derivation's certificate carries (`hf_iid_draws`,
# `hf_drawn_weight`: the weight is an init draw, `provenance.drawn`; `hf_graph_input`: the operand is a graph input,
# independent of every draw by construction) or a stated premise (`hp_`), so which reads are unconditional is read off
# the Lean statement's binders.
_DRAWN_ROW = """
  ∀ (hr_memlp_two : ∀ j, MemLp (W i j) 2 volume),
  ∀ (hr_memlp_two : ∀ j, MemLp (x j) 2 volume),
  ∀ (hf_iid_draws : iIndepFun (W i) volume),
  ∀ (hf_drawn_weight : ∀ j, ∫ ω, W i j ω = 0 ∧ ∫ ω, (W i j ω) ^ 2 = s ^ 2),"""
_FORWARD_READ = """
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => x j ω) i) ^ 2
    = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2)
"""
_FORWARD_BINDERS = """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → Ω → ℝ) (i : Fin m),"""

LINEAR_INIT_FORWARD = Claim(
    name="linear_init_forward",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (linear, random init). The engine leaves row-input independence and vanishing Z-dot "
             "stated; selecting the noncoherent branch does not discharge either premise. rules.propagation_gain (a "
             "change no part of which is built through W^T: a noise channel's, a declared or derived share of None) "
             "states `unbuilt change independence`"),
    statement=("A random linear map at init, as executed (`Ops.linear`: y_i = (sum_j W_ij x_j) * k with the "
               "fused factor k). Hypotheses (exactly what the proof uses): row i's entries W_ij in L^2, pairwise "
               "uncorrelated with mean zero, or more generally orthogonal, E[W_ij W_ij'] = 0 for j != j', with "
               "second moment s^2; the input x_j random in L^2, and the row vector (W_ij)_j independent of the "
               "input vector (x_j)_j (as at init: W drawn independently of the data and of the earlier layers; "
               "a fixed x is the special case; the proof uses only the factorisation E[W_ij W_ij' x_j x_j'] = "
               "E[W_ij W_ij'] E[x_j x_j'] that this implies). Independence among the W_ij, their mean, and any "
               "structure of x across j are not needed. Then E[y_i^2] = k^2 s^2 sum_j E[x_j^2] (the round-1 statement, fixed "
               "x and independent mean-zero W_ij, is the corollary `linear_init_forward_independent`). With "
               "n = N^f inputs of RMS N^x, s = N^sigma and k = N^factor, the output's scale exponent is "
               "sigma + f/2 + x + factor."),
    terms=((("sigma", F(1)), ("fan_in", F(1, 2)), ("x", F(1)), ("factor", F(1))),),
    lean_identity=PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → Ω → ℝ) (i : Fin m),
  ∀ (hr_memlp_two : ∀ j, MemLp (W i j) 2 volume),
  ∀ (hr_memlp_two : ∀ j, MemLp (x j) 2 volume),
  (∀ j j', j ≠ j' → ∫ ω, W i j ω * W i j' ω = 0) →
  (∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  ∀ (hp_random_forward_independence : IndepFun (fun ω j => W i j ω) (fun ω j => x j ω) volume),
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => x j ω) i) ^ 2
    = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2)
""",
    lean_scaling="""
∀ (N f σ ξ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ ξ) ^ 2))
    = (N ^ ({c0_sigma} * σ + {c0_fan_in} * f + {c0_x} * ξ + {c0_factor} * κ)) ^ 2
""",
    facts={
        # a graph input (fixed, i.e. conditional on the data) read by a drawn weight: independence is proved, no
        # stated premise is left
        "graph_input": PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → ℝ) (i : Fin m),
  ∀ (hr_memlp_two : ∀ j, MemLp (W i j) 2 volume),
  ∀ (hf_iid_draws : iIndepFun (W i) volume),
  ∀ (hf_drawn_weight : ∀ j, ∫ ω, W i j ω = 0 ∧ ∫ ω, (W i j ω) ^ 2 = s ^ 2),
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) x i) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, x j ^ 2)
""",
        # any other operand: the one hypothesis that is no certificate fact is the stated premise
        "iid_draws": PROBABILITY + _FORWARD_BINDERS + _DRAWN_ROW + """
  ∀ (hp_random_forward_independence : IndepFun (fun ω j => W i j ω) (fun ω j => x j ω) volume),""" + _FORWARD_READ,
    },
    rests=(RANDOM_FORWARD_INDEPENDENCE, UNBUILT_CHANGE_INDEPENDENCE, VANISHING_Z_DOT),
)


def _coherent_mean_square(constants, *, k: float, c: float, n: int, s: float, m4: float, z: float) -> float:
    return k ** 2 * (c ** 2 * (n * m4 + n * (n - 1) * s ** 4) + s ** 2 * z)


LINEAR_INIT_COHERENT = Claim(
    name="linear_init_coherent",
    bounds=Bounds.EXACT,
    used_by=("rules.forward (linear, random init, a contraction coherent at init: the input carries the weights' "
             "own row, e.g. a tied unembedding acting on a stream holding its token's embedding; "
             "`provenance.init_coherence`). The reading is the largest entry (the input token's logit), at the own "
             "component's scale `solve._own_scales` derives, beside the remainder's CLT sum (`linear_init_forward`, "
             "`solve._forward`); where no own rule derives it, at the input's full scale, an overestimate "
             "`solve.evaluate` reports. Coherent along only some summed dims, each slice over them reads this at n = the coherent dims' size "
             "and the slices add as a CLT sum over the rest where the rest grows (`rulelang.COHERENT_SIZE`)"),
    statement=("A random linear map at init whose input contains the weights' own row, as executed (`Ops.linear`: "
               "y_i = (sum_j W_ij x_j) * k with the fused factor k). Model: x_j = c W_ij + z_j, the row's own "
               "component with a deterministic coefficient c plus a remainder z. Hypotheses (exactly what the proof "
               "uses): row i's entries W_ij in L^4, pairwise orthogonal (E[W_ij W_ij'] = 0, j != j'), second moment "
               "s^2, fourth moment m4, squares pairwise uncorrelated at s^4 (E[W_ij^2 W_ij'^2] = s^4, j != j'; "
               "e.g. independent entries); z_j in L^2 with mean zero; the row vector (W_ij)_j independent of the "
               "vector (z_j)_j. Then exactly: E[y_i] = k c n s^2 (the coherent mean, a law-of-large-numbers sum: "
               "E[W_ij x_j] = c s^2 for every j) and E[y_i^2] = k^2 (c^2 (n m4 + n (n - 1) s^4) + s^2 sum_j E[z_j^2]): "
               "the squared mean k^2 c^2 n^2 s^4, the fluctuation of sum_j W_ij^2 (k^2 c^2 n (m4 - s^4)), and the "
               "CLT noise of the remainder (k^2 s^2 sum_j E[z_j^2], `linear_init_forward`). Exponent reading: with "
               "n = N^f, s = N^sigma, k = N^factor and the own component of RMS c s = N^x (its scale along the "
               "graph, `solve._own_scales`; the input's full scale, an upper bound, where no own rule derives it), "
               "the mean is N^(sigma + f + x + factor). It dominates the sum-of-squares fluctuation "
               "sigma + f/2 + x + factor (m4 = O(s^4), e.g. 3 s^4 for Gaussian weights) since f >= 0, so the rule "
               "keeps the one term; the remainder's CLT term (`linear_init_forward` at the input's scale) is read "
               "beside it (`solve._forward`). The decomposition is exact for a tied head reading its own embedding "
               "(c = 1, z = the other parts of the stream); with a norm in between, c is the norm's 1/RMS, "
               "deterministic only in the wide limit, and the branches added to the stream are independent of the row only in the "
               "wide limit (Tensor Programs: a fresh Gaussian matrix's output): approximations."),
    terms=((("sigma", F(1)), ("fan_in", F(1)), ("x", F(1)), ("factor", F(1))),),
    evaluator=_coherent_mean_square,
    lean_identity=PROBABILITY + """
  (m n : ℕ) (k c s m4 : ℝ) (W : Fin m → Fin n → Ω → ℝ) (z : Fin n → Ω → ℝ) (i : Fin m),
  ∀ (hr_memlp_four : ∀ j, MemLp (W i j) 4 volume),
  ∀ (hr_memlp_two : ∀ j, MemLp (z j) 2 volume),
  (∀ j j', j ≠ j' → ∫ ω, W i j ω * W i j' ω = 0) →
  (∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  (∀ j j', j ≠ j' → ∫ ω, (W i j ω) ^ 2 * (W i j' ω) ^ 2 = s ^ 4) →
  (∀ j, ∫ ω, (W i j ω) ^ 4 = m4) →
  (∀ j, ∫ ω, z j ω = 0) →
  ∀ (hp_own_row_readout : IndepFun (fun ω j => W i j ω) (fun ω j => z j ω) volume),
  ∫ ω, Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω + z j ω) i = k * (c * ((n : ℝ) * s ^ 2)) ∧
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω + z j ω) i) ^ 2
    = k ^ 2 * (c ^ 2 * ((n : ℝ) * m4 + (n : ℝ) * ((n : ℝ) - 1) * s ^ 4) + s ^ 2 * ∑ j, ∫ ω, (z j ω) ^ 2)
""",
    lean_scaling="""
∀ (N f σ ξ κ : ℝ), 0 < N →
  N ^ κ * (N ^ (ξ - σ) * (N ^ f * (N ^ σ) ^ 2))
    = N ^ ({c0_sigma} * σ + {c0_fan_in} * f + {c0_x} * ξ + {c0_factor} * κ)
""",
    facts={
        # the second-moment reading of the own part (the identity at z = 0, on the executed op): within [1, 1 + C] of
        # the squared mean the scaling reads, so its RMS exponent is the mean's. Orthogonality, the squares' product
        # moments and (E w^2)^2 <= E w^4 are proved from the draws; the kurtosis bound is the one hypothesis
        "second_moment": PROBABILITY + """
  (m n : ℕ) (k c s m4 C : ℝ) (W : Fin m → Fin n → Ω → ℝ) (i : Fin m),
  ∀ (hr_memlp_four : ∀ j, MemLp (W i j) 4 volume),
  ∀ (hf_iid_draws : iIndepFun (W i) volume),
  ∀ (hf_drawn_weight : ∀ j, ∫ ω, W i j ω = 0 ∧ ∫ ω, (W i j ω) ^ 2 = s ^ 2 ∧ ∫ ω, (W i j ω) ^ 4 = m4),
  ∀ (hf_init_kurtosis : m4 ≤ C * (n : ℝ) * s ^ 4),
  (k * (c * ((n : ℝ) * s ^ 2))) ^ 2
    ≤ ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2 ∧
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => c * W i j ω) i) ^ 2
    ≤ (1 + C) * (k * (c * ((n : ℝ) * s ^ 2))) ^ 2
""",
        # the kurtosis hypothesis discharged for the Gaussian init law N(0, max v 0): kurtosis 3, so C = 3 at any fan-in n + 1
        "gaussian_kurtosis": """
∀ (v : ℝ) (n : ℕ),
  ∫ x, x ^ 4 ∂(gaussianReal 0 v.toNNReal) = 3 * (∫ x, x ^ 2 ∂(gaussianReal 0 v.toNNReal)) ^ 2 ∧
  ∫ x, x ^ 4 ∂(gaussianReal 0 v.toNNReal) ≤ 3 * ((n + 1 : ℕ) : ℝ) * (∫ x, x ^ 2 ∂(gaussianReal 0 v.toNNReal)) ^ 2
""",
        # and for the uniform init law U(-a, a) (density 1 / (2 a) on the interval): kurtosis 9/5
        "uniform_kurtosis": """
∀ (a : ℝ) (n : ℕ),
  (∫ x in (-a)..a, x ^ 4) / (2 * a) = 9 / 5 * ((∫ x in (-a)..a, x ^ 2) / (2 * a)) ^ 2 ∧
  (∫ x in (-a)..a, x ^ 4) / (2 * a) ≤ 9 / 5 * ((n + 1 : ℕ) : ℝ) * ((∫ x in (-a)..a, x ^ 2) / (2 * a)) ^ 2
""",
    },
    rests=(OWN_ROW,),
)

LINEAR_LOOKUP = Claim(
    name="linear_lookup",
    bounds=Bounds.EXACT,
    used_by=("primitives.linear.read_fans (linear whose input is a one-hot graph input, `param_geometry.is_lookup_input`: a "
             "column lookup, e.g. an embedding or a position table): its sum over fan-in has ONE nonzero term, so every "
             "rule that sums over the fan-in (init, update, grown part) reads it at fan-in 1; a whole-matrix reading (the "
             "gradient's counted rank, `solve._rank_floor_crossovers`) reads the parameter's fans, not the use's"),
    statement=("A one-hot input x = e_J (x_j = 1 at the selected index J, else 0; token ids, position indices) "
               "through the executed linear map (`Ops.linear`: y_i = (sum_j W_ij x_j) * k with the fused factor k) "
               "selects one column, exactly: y_i = k W_iJ, for every W (so also for an update dW and a grown W + dW: "
               "the output change is k dW_iJ). Hence a rank-one update built from this very input, dW = a x^T "
               "(SGD, and any first-step rank-one rule), acts with gain exactly 1, not fan_in: dW x = a (since "
               "sum_j x_j^2 = 1); a sign update of a rank-one gradient is column-sparse, sign(a_i x_j) = sign(a_i) "
               "[j = J] (sign 0 = 0), and acts as sign(a_i): the step's entry at the selected column, again one term. "
               "The input's own size: sum_j x_j^2 = 1, so its mean square over V = n entries is 1/V (RMS V^(-1/2)). "
               "The dense reading of `linear_init_forward` (sigma + fan_in/2 + x) with fan_in = V and that RMS gives "
               "sigma again, which the exponent reading states: it equals the reading with the sum's one term (constant "
               "`fan_in` = 0, the exponent of the number of nonzero terms) and the input at the scale of its nonzero "
               "entry (O(1), the scale the engine gives every graph input), whether or not the one-hot dim grows: "
               "the rules read a lookup at fan-in 1 (`primitives.linear.read_fans`), which makes the init, the update "
               "and the grown part act on one weight entry per output. Not covered (assumptions of the rules, not of "
               "this identity): the selected column of an UPDATE is the entry of the optimizer's step at that column, "
               "whose size the optimizer calculus sets from the column-sparse gradient (it reads a lookup-only "
               "parameter's fan-in as the rows a step reads: `param_geometry.ParamGeometry.read_fan_in`); distinct "
               "examples select distinct columns (repeated tokens add their updates into one column); a norm-ball or "
               "sphere retraction of the WHOLE matrix (`Manifold(per=\"matrix\")`) rescales by the full Frobenius norm "
               "and so is not the per-column step the calculus reads."),
    terms=(),
    constants=(("fan_in", F(0)),),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (W dW : Fin m → Fin n → ℝ) (a : Fin m → ℝ) (J : Fin n),
  (∑ j, (Pi.single J (1 : ℝ) : Fin n → ℝ) j ^ 2) = 1 ∧
  (∑ j, (Pi.single J (1 : ℝ) : Fin n → ℝ) j ^ 2) / (n : ℝ) = 1 / (n : ℝ) ∧
  ∀ i : Fin m,
    Ops.linear k W (Pi.single J (1 : ℝ)) i = k * W i J ∧
    Ops.linear k (fun i' j => W i' j + dW i' j) (Pi.single J (1 : ℝ)) i = k * (W i J + dW i J) ∧
    Ops.linear k (fun i' j => a i' * (Pi.single J (1 : ℝ) : Fin n → ℝ) j) (Pi.single J (1 : ℝ)) i = k * a i ∧
    (∀ j, ((SignType.sign (a i * (Pi.single J (1 : ℝ) : Fin n → ℝ) j) : SignType) : ℝ)
      = (Pi.single J ((SignType.sign (a i) : SignType) : ℝ) : Fin n → ℝ) j) ∧
    Ops.linear k (fun i' j => ((SignType.sign (a i' * (Pi.single J (1 : ℝ) : Fin n → ℝ) j) : SignType) : ℝ))
      (Pi.single J (1 : ℝ)) i = k * ((SignType.sign (a i) : SignType) : ℝ)
""",
    lean_scaling="""
∀ (N f σ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ (-f / 2)) ^ 2))
    = (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ {k_fan_in} * (N ^ (0 : ℝ)) ^ 2))
""",
)

LINEAR_LOOKUP_ROWS = Claim(
    name="linear_lookup_rows",
    bounds=Bounds.UPPER,
    used_by=("rulelang.vocabulary.read_share (a lookup row's mean-loss gradient over one use's: the `read_share` the "
             "lookup's `PARAM_ACTIVATION` adds)"),
    statement=("The executed weight VJP (`Ops.linearWeightVjp`) of a lookup read by U uses of one example, use u "
               "with one-hot input e_{id u} and output gradient g_u, under the mean loss (gradient g_u / U at use "
               "u): table entry (i, t) is k (sum over the c_t uses holding id t of g_u i) / U, so a row no use holds "
               "gets an exact zero and, with every use's ms(g_u) <= B (ms = mean square over the m outputs), "
               "ms(row t) <= (c_t / U)^2 k^2 B: the row's gradient is at most the share c_t / U of one use's (k g_u). "
               "The counts sum to U; a read row's share is in [1/U, 1]; injective ids (a position index within an "
               "example) give share <= 1/U. Exponent reading (`read_share`): a share bounded by C N^share (the "
               "encoding's law, `param_geometry.LookupLaw`) or by the one-use floor C N^-uses is bounded by "
               "C N^max(share, -uses); the floor is sound because a read row has c_t / U >= 1/U (above). "
               "Deterministic except which bound the share obeys: c_t / U <= 1 for any id law, so a fixed V gives "
               "the exponent of max(1/V, 1/U) whatever the law (FIXED_ID_LAW holds its constants); where V grows, a "
               "token id's c_t / U <= C max(1/V, 1/U) is the stated UNIFORM_GROWTH (Zipf ids with s >= 1 break it; "
               "at U ~ V the largest row carries a log factor, balls into bins); a position index's share is 1/U by "
               "the injective case."),
    terms=((("share", F(1)),), (("uses", F(-1)),)),
    counts=("uses",),
    terms_kind="alternatives",
    lean_identity="""
∀ (m V U : ℕ) (k B : ℝ) (ids : Fin U → Fin V) (g : Fin U → Fin m → ℝ) (c : Fin V → ℕ),
  ∀ (hd_lookup_multiplicity : ∀ t, c t = (Finset.univ.filter (fun u => ids u = t)).card),
  (∀ i t, Ops.linearWeightVjp k (fun u i' => g u i' / (U : ℝ))
      (fun u => (Pi.single (ids u) (1 : ℝ) : Fin V → ℝ)) i t =
    k * ((∑ u ∈ Finset.univ.filter (fun u => ids u = t), g u i) / (U : ℝ))) ∧
  (∀ (hd_norm_envelope : ∀ u, (∑ i, g u i ^ 2) / (m : ℝ) ≤ B), ∀ t,
    (∑ i, Ops.linearWeightVjp k (fun u i' => g u i' / (U : ℝ))
      (fun u => (Pi.single (ids u) (1 : ℝ) : Fin V → ℝ)) i t ^ 2) / (m : ℝ) ≤
    ((c t : ℝ) / (U : ℝ)) ^ 2 * (k ^ 2 * B)) ∧
  (∑ t, c t) = U ∧
  (∀ t, ∀ (hd_read_row : 0 < c t), 1 / (U : ℝ) ≤ (c t : ℝ) / (U : ℝ) ∧ (c t : ℝ) / (U : ℝ) ≤ 1) ∧
  (Function.Injective ids → ∀ t, (c t : ℝ) / (U : ℝ) ≤ 1 / (U : ℝ))
""",
    lean_scaling="""
∀ (N s u C ρ : ℝ), 1 ≤ N → ∀ (hd_lookup_share : 0 ≤ ρ),
  (ρ ≤ C * N ^ ({c0_share} * s) ∨ ρ ≤ C * N ^ ({c1_uses} * u)) →
  ρ ≤ C * N ^ max ({c0_share} * s) ({c1_uses} * u)
""",
    facts={
        # identity and exponent reading composed on a one-hot graph input: the only hypothesis that is not a
        # definition is the encoding's share law or the one-use floor (`param_geometry.LookupLaw`, which also carries
        # what the law rests on where the table grows)
        "graph_input": """
∀ (m V U : ℕ) (k B N s u C : ℝ) (ids : Fin U → Fin V) (g : Fin U → Fin m → ℝ) (c : Fin V → ℕ),
  ∀ (hd_scale_base : 1 ≤ N),
  ∀ (hd_lookup_multiplicity : ∀ t, c t = (Finset.univ.filter (fun u => ids u = t)).card),
  ∀ (hd_norm_envelope : 0 ≤ B ∧ ∀ u, (∑ i, g u i ^ 2) / (m : ℝ) ≤ B),
  ∀ (hf_lookup_law : ∀ t, (c t : ℝ) / (U : ℝ) ≤ C * N ^ ({c0_share} * s) ∨
    (c t : ℝ) / (U : ℝ) ≤ C * N ^ ({c1_uses} * u)),
  ∀ t, (∑ i, Ops.linearWeightVjp k (fun u i' => g u i' / (U : ℝ))
      (fun u => (Pi.single (ids u) (1 : ℝ) : Fin V → ℝ)) i t ^ 2) / (m : ℝ) ≤
    (C * N ^ max ({c0_share} * s) ({c1_uses} * u)) ^ 2 * (k ^ 2 * B)
""",
    },
)

LINEAR_BACKWARD_ADJOINT = Claim(
    name="linear_backward_adjoint",
    used_by="rules.backward (linear: the executed backward is the vector-Jacobian product of Ops.linear)",
    statement=("The backward map of the linear op as executed (`Ops.linearT`: y_j = (sum_i g_i W_ij) * k, "
               "which is what torch autograd of `torch_ops.linear` w.r.t. x computes, checked by "
               "tests/test_lean_differential_linear.py) is the exact adjoint of the forward map "
               "(`Ops.linear`, same fused factor k): sum_i g_i (linear k W x)_i = sum_j (linearT k W g)_j x_j "
               "for every W, x, g; equivalently, the directional derivative of <g, linear k W x> along a "
               "direction v is <linearT k W g, v> (HasDerivAt at t = 0 of t -> <g, linear k W (x + t v)>). "
               "Deterministic, no approximation. It has no exponent reading: the two claims below read the "
               "size of linearT's output."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (W : Fin m → Fin n → ℝ) (g : Fin m → ℝ) (x v : Fin n → ℝ),
  ∑ i, g i * Ops.linear k W x i = ∑ j, Ops.linearT k W g j * x j ∧
  HasDerivAt (fun t : ℝ => ∑ i, g i * Ops.linear k W (fun j => x j + t * v j) i)
    (∑ j, Ops.linearT k W g j * v j) 0
""",
)

LINEAR_BACKWARD_RANDOM = Claim(
    name="linear_backward_random",
    bounds=Bounds.EXACT,
    used_by="rules.backward (linear, random part: CLT over fan_out)",
    statement=("The gradient w.r.t. the input of a random linear map (`Ops.linearT`: (linearT k W g)_j = "
               "(sum_i g_i W_ij) * k, the executed backward). Hypotheses (exactly what the proof uses): column "
               "j's entries W_ij in L^2, pairwise orthogonal over i (E[W_ij W_i'j] = 0 for i != i', e.g. "
               "uncorrelated with mean zero), second moment s^2; the incoming gradient g_i random in L^2, and "
               "the column vector (W_ij)_i independent of the gradient vector (g_i)_i (the proof uses only the "
               "factorisation E[W_ij W_i'j g_i g_i'] = E[W_ij W_i'j] E[g_i g_i'] that this implies). That last "
               "hypothesis is the standard gradient-independence assumption, now explicit "
               "(`RANDOM_BACKWARD_INDEPENDENCE`); it is the init statement, the training case is the aligned claim. "
               "A fixed g (the round-1 statement, with independent mean-zero W_ij: the corollary "
               "`linear_backward_random_independent`) is the special case. Then E[(linearT k W g)_j^2] = "
               "k^2 s^2 sum_i E[g_i^2]. With m = N^f outputs (the sum's length), g of RMS N^g, s = N^sigma and "
               "k = N^factor, the gradient's scale exponent is sigma + f/2 + g + factor."),
    terms=((("sigma", F(1)), ("fan_out", F(1, 2)), ("g", F(1)), ("factor", F(1))),),
    lean_identity=PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → Ω → ℝ) (j : Fin n),
  ∀ (hr_memlp_two : ∀ i, MemLp (W i j) 2 volume),
  ∀ (hr_memlp_two : ∀ i, MemLp (g i) 2 volume),
  (∀ i i', i ≠ i' → ∫ ω, W i j ω * W i' j ω = 0) →
  (∀ i, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  IndepFun (fun ω i => W i j ω) (fun ω i => g i ω) →
  ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) (fun i => g i ω) j) ^ 2
    = k ^ 2 * (s ^ 2 * ∑ i, ∫ ω, (g i ω) ^ 2)
""",
    lean_scaling="""
∀ (N f σ γ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ γ) ^ 2))
    = (N ^ ({c0_sigma} * σ + {c0_fan_out} * f + {c0_g} * γ + {c0_factor} * κ)) ^ 2
""",
    facts={
        # a drawn weight's column: the one hypothesis that is no certificate fact is the stated premise (the regime)
        "iid_draws": PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → Ω → ℝ) (j : Fin n),
  ∀ (hr_memlp_two : ∀ i, MemLp (W i j) 2 volume),
  ∀ (hr_memlp_two : ∀ i, MemLp (g i) 2 volume),
  ∀ (hf_iid_draws : iIndepFun (fun i => W i j) volume),
  ∀ (hf_drawn_weight : ∀ i, ∫ ω, W i j ω = 0 ∧ ∫ ω, (W i j ω) ^ 2 = s ^ 2),
  ∀ (hp_random_backward_independence : IndepFun (fun ω i => W i j ω) (fun ω i => g i ω) volume),
  ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) (fun i => g i ω) j) ^ 2
    = k ^ 2 * (s ^ 2 * ∑ i, ∫ ω, (g i ω) ^ 2)
""",
    },
    regime=RANDOM_BACKWARD_INDEPENDENCE,     # about g's dependence on W0, not a growing sum: no `over`, any fan-out,
    rests=(RANDOM_BACKWARD_INDEPENDENCE,),
)

LINEAR_BACKWARD_ALIGNED = Claim(
    name="linear_backward_aligned",
    bounds=Bounds.EXACT,
    used_by="rules.backward (linear, grown part with aligned update structure: acts on g like an update on x)",
    statement=("The gradient through the accumulated (grown) part of a weight, modelled as the rank-one "
               "'aligned' matrix W_ij = a_i x_j built from an input direction x and an output direction a "
               "(`Ops.linearT`): (linearT k W g)_j = k x_j sum_i a_i g_i exactly, for every a, x, g. When the "
               "output direction is aligned with the incoming gradient (a_i = c g_i: training has correlated "
               "the accumulated updates' output side with the backward signal; this alignment is an "
               "assumption, not derived) the sum is coherent: (linearT k W g)_j = k c x_j sum_i g_i^2. With "
               "m = N^f outputs, g of RMS N^g and c x_j of scale N^u (so W's entries c g_i x_j have scale "
               "grown = u + g), the gradient's exponent is grown + f + g + factor: the update action with the "
               "fans swapped (fan_out replaces fan_in)."),
    terms=((("grown", F(1)), ("fan_out", F(1)), ("g", F(1)), ("factor", F(1))),),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (a g : Fin m → ℝ) (x : Fin n → ℝ) (c : ℝ) (j : Fin n),
  Ops.linearT k (fun i j' => a i * x j') g j = k * (x j * ∑ i, a i * g i) ∧
  Ops.linearT k (fun i j' => c * g i * x j') g j = k * (c * x j * ∑ i, g i ^ 2)
""",
    lean_scaling="""
∀ (N f γ υ κ : ℝ), 0 < N →
  N ^ κ * (N ^ υ * (N ^ f * (N ^ γ) ^ 2))
    = N ^ ({c0_grown} * (υ + γ) + {c0_fan_out} * f + {c0_g} * γ + {c0_factor} * κ)
""",
    regime=BACKWARD_ALIGNMENT,
    over="fan_out",
    rests=(BACKWARD_ALIGNMENT,),
)

LINEAR_ZERO_INIT_GROWN = Claim(
    name="linear_zero_init_grown",
    bounds=Bounds.EXACT,
    conditional_on=("the accumulated update has one update's structure and a stated size",),
    used_by=("rules.forward (linear, zero init: the grown weight acts on the input like an update, "
             "p.grown + update gain + x + factor)"),
    statement=("A zero-initialised weight after T steps is the sum of its updates, W = sum_s dW_s, so through the "
               "executed linear map (`Ops.linear`, fused factor k) W x = sum_s dW_s x exactly (linearity): every "
               "term is an update action (`aligned_update_action`, `independent_update_action`, "
               "`flat_update_action`, `sign_update_coherence`). For aligned (rank-one, input-built) updates "
               "dW_s = a_s x_s^T: (W x)_i = k sum_s a_s,i (x_s . x) exactly. When the past inputs are aligned "
               "with the current one, x_s = c_s x, the grown weight is itself one aligned update A x^T with "
               "A = sum_s c_s a_s, and (W x)_i = k A_i ||x||^2 exactly (`aligned_update_action` with "
               "update = the grown entries A_i x_j). Exponent reading: with grown = the accumulated entry scale "
               "(N^(alpha + xi) for A of scale N^alpha and x of RMS N^xi), n = N^f inputs and the aligned gain "
               "f, the output is grown + gain + x + factor. The rule applies the same reading with the gain of "
               "the layer's update structure (`rules.update_gains`): that the accumulated sum has the structure "
               "of one update (e.g. its row space spanned by past inputs correlated with the current input; "
               "for flat / sign / independent structures, the corresponding update claim) is an assumption, "
               "not part of this identity; so is the size of `grown` (between sqrt(T) and T times one step's, "
               "set by the training-duration rules). "
               "Round 3, what is true for batch-1 steps of any structure whose step is rank one, dW_s = u_s v_s^T "
               "(momentum-free (or first-step) sign descent / Adam on a rank-one gradient a_s x_s^T: sign(a_i x_j) = "
               "sign(a_i) sign(x_j), so u = sign a, v = sign x; momentum-free (or first-step) Muon on a rank-one "
               "gradient: u = a/|a|, v = x/|x| times the Newton-Schulz constant, the r = 1 case of "
               "`newton_schulz_spectral`. With the executed momentum / EMA (Adam's m, Muon's Nesterov buffer) a later "
               "step is the sign or polar factor of a SUM of past rank-one gradients, which is not rank one, so the "
               "rank-one statements below do not apply to it; only the linearity part does): with the per-step actions c_s = k <v_s, x> "
               "(for v_s = sign x: <sign x, x> = ||x||_1, proved): (W x)_i = sum_s c_s u_s,i and ||W x||^2 = "
               "sum_s sum_t c_s c_t <u_s, u_t> exactly; ||W x||^2 <= (sum_s |c_s| ||u_s||)^2 (at most T times one "
               "step); an aligned history u_s = u0 gives ||W x||^2 = (sum_s c_s)^2 ||u0||^2, attaining that bound "
               "when the c_s have one sign; an incoherent history (<u_s, u_t> = 0 for s != t) gives sum_s c_s^2 "
               "||u_s||^2 (sqrt(T) times one step); a random history u_s,i = mu + xi_s,i with xi pairwise "
               "uncorrelated over the steps (mean 0, second moment sigma^2) and fixed c gives E[(W x)_i^2] = "
               "(sum_s c_s)^2 mu^2 + (sum_s c_s^2) sigma^2 (between sqrt(T) and T). If the input direction is the "
               "same at every step (v_s = v, e.g. sign x_s = sign x, or x_s parallel to x for Muon), W = A v^T with "
               "A = sum_s u_s: the grown weight is exactly ONE update of the same structure with entries A, so the "
               "rule's reading (grown + the structure's gain) is exact with grown = A's scale. When the inputs vary "
               "the per-step gains c_s are <v_s, x> for the current x, i.e. the alignment assumption of the rule "
               "(fan_in for aligned past inputs, fan_in/2 for independent ones), not something this identity "
               "fixes; batch > 1 steps are not rank one and are covered only by the first (linearity) part."),
    terms=((("grown", F(1)), ("gain", F(1)), ("x", F(1)), ("factor", F(1))),),
    lean_identity="""
(∀ (m n T : ℕ) (k : ℝ) (x : Fin n → ℝ) (i : Fin m),
  (∀ dW : Fin T → Fin m → Fin n → ℝ,
    Ops.linear k (fun i' j => ∑ s, dW s i' j) x i = ∑ s, Ops.linear k (dW s) x i) ∧
  (∀ (a : Fin T → Fin m → ℝ) (xs : Fin T → Fin n → ℝ),
    Ops.linear k (fun i' j => ∑ s, a s i' * xs s j) x i = k * ∑ s, a s i * ∑ j, xs s j * x j) ∧
  (∀ (a : Fin T → Fin m → ℝ) (c : Fin T → ℝ),
    Ops.linear k (fun i' j => ∑ s, a s i' * (c s * x j)) x i = k * ((∑ s, c s * a s i) * ∑ j, x j ^ 2)) ∧
  (∀ (u : Fin T → Fin m → ℝ) (v : Fin T → Fin n → ℝ),
    (∑ i', (Ops.linear k (fun i'' j => ∑ s, u s i'' * v s j) x i') ^ 2
        = ∑ s, ∑ t, (k * ∑ j, v s j * x j) * (k * ∑ j, v t j * x j) * ∑ i', u s i' * u t i') ∧
    (∑ i', (Ops.linear k (fun i'' j => ∑ s, u s i'' * v s j) x i') ^ 2
        ≤ (∑ s, |k * ∑ j, v s j * x j| * Real.sqrt (∑ i', u s i' ^ 2)) ^ 2) ∧
    ((∀ s t, s ≠ t → ∑ i', u s i' * u t i' = 0) →
      ∑ i', (Ops.linear k (fun i'' j => ∑ s, u s i'' * v s j) x i') ^ 2
        = ∑ s, (k * ∑ j, v s j * x j) ^ 2 * ∑ i', u s i' ^ 2) ∧
    (∀ u0 : Fin m → ℝ, (∀ s, u s = u0) →
      ∑ i', (Ops.linear k (fun i'' j => ∑ s, u s i'' * v s j) x i') ^ 2
        = (∑ s, k * ∑ j, v s j * x j) ^ 2 * ∑ i', u0 i' ^ 2)) ∧
  (∀ (u : Fin T → Fin m → ℝ) (v : Fin n → ℝ),
    Ops.linear k (fun i' j => ∑ s, u s i' * v j) x i = k * ((∑ s, u s i) * ∑ j, v j * x j)) ∧
  (∀ (a : Fin m → ℝ) (b : Fin n → ℝ) (i' : Fin m) (j : Fin n),
    ((SignType.sign (a i' * b j) : SignType) : ℝ)
      = ((SignType.sign (a i') : SignType) : ℝ) * ((SignType.sign (b j) : SignType) : ℝ)) ∧
  ∑ j, ((SignType.sign (x j) : SignType) : ℝ) * x j = ∑ j, |x j|) ∧
""" + PROBABILITY + """
  (T : ℕ) (c : Fin T → ℝ) (μ σ : ℝ) (ξ : Fin T → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ s, MemLp (ξ s) 2 volume), (∀ s t, s ≠ t → ∫ ω, ξ s ω * ξ t ω = 0) → (∀ s, ∫ ω, ξ s ω = 0) →
  (∀ s, ∫ ω, (ξ s ω) ^ 2 = σ ^ 2) →
  ∫ ω, (∑ s, c s * (μ + ξ s ω)) ^ 2 = (∑ s, c s) ^ 2 * μ ^ 2 + (∑ s, c s ^ 2) * σ ^ 2
""",
    lean_scaling="""
∀ (N f α ξ κ : ℝ), 0 < N →
  N ^ κ * (N ^ α * (N ^ f * (N ^ ξ) ^ 2))
    = N ^ ({c0_grown} * (α + ξ) + {c0_gain} * f + {c0_x} * ξ + {c0_factor} * κ)
""",
    rests=(ATTAINED_ACCUMULATED_UPDATE,),
)

GROUPED_MEMBER_SUM = Claim(
    name="grouped_member_sum",
    bounds=Bounds.EXACT,
    used_by="rules.backward (grouped, broadcast input: its gradient summed over the members)",
    statement=("The input gradient of a broadcast group (y_c = W_c x per member, `grouped`) sums each member's "
               "executed backward, dx_j = sum_c (linearT k W_c g_c)_j (`Ops.linearT`), over all G members. With "
               "t_c = m + xi_c (xi_c in L^2, mean zero, pairwise uncorrelated): E[dx_j^2] = G^2 m^2 + "
               "sum_c E[xi_c^2], as for any copy sum (`broadcast_backward_sum`). Read at one member scale N^member, "
               "the RMS over all G (`linear_backward_random`): max(members + member, members/2 + member), the first "
               "where `provenance.copy_sums` reads the sum coherent, else the CLT sum. The CLT sum is exact, G/2 for "
               "a routed group too (k active members at RMS (G/k)^1/2 times that over all). The coherent one is exact "
               "for identical members of an unrouted group (sum = G t); for a routed group's (sqrt(k G)) and for "
               "non-identical members it is an upper bound (Cauchy-Schwarz), outside the identity."),
    terms=((("members", F(1)), ("mean", F(1))), (("members", F(1, 2)), ("noise", F(1)))),
    counts=("members",),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # G^2 m^2 + G s^2 at equal moments
    lean_identity=PROBABILITY + """
  (G m n : ℕ) (k μ : ℝ) (W : Fin G → Fin m → Fin n → Ω → ℝ) (g : Fin G → Fin m → Ω → ℝ) (j : Fin n),
  ∀ (hr_memlp_two : ∀ c, MemLp (fun ω => Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) 2 volume),
  ∀ (hp_uncorrelated_copy_gradients : ∀ c c', c ≠ c' →
  ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ)
      * (Ops.linearT k (fun i j' => W c' i j' ω) (fun i => g c' i ω) j - μ) = 0),
  (∀ c, ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) = 0) →
  ∫ ω, (∑ c, Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j) ^ 2
    = (G : ℝ) ^ 2 * μ ^ 2 + ∑ c, ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_members} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_members} * k + {c1_noise} * σ)) ^ 2
""",
    rests=(UNCORRELATED_COPY_GRADIENTS,),
)

CLAIMS = (LINEAR_INIT_FORWARD, LINEAR_INIT_COHERENT, LINEAR_ZERO_INIT_GROWN, LINEAR_LOOKUP, LINEAR_LOOKUP_ROWS,
          LINEAR_BACKWARD_ADJOINT, LINEAR_BACKWARD_RANDOM, LINEAR_BACKWARD_ALIGNED, GROUPED_MEMBER_SUM)

# further Lean theorems whose axioms the tests check: the round-1 statements (fixed input, independent mean-zero
# weights) as corollaries of the weakened claims (pairwise uncorrelated weights, random input)
EXTRA_THEOREMS: tuple[str, ...] = ("linear_init_forward_independent", "linear_backward_random_independent")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
