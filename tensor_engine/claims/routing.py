"""Routing: stacked independent matrices (`grouped`), top-k routing over a group (`route`) and the router scores.


A *group* is a stack of independent members (experts, a block-diagonal projection's blocks, per-head blocks). Top-k
routing selects, per position, the k members with the largest biased scores and returns c * sum_{e in T} w_e v_e
with w_e = s_e / sum_{j in T} s_j (normalised) or s_e, over the members' outputs v_e (computed densely, one per
member). The engine's convention that a tensor's scale is its RMS over coordinates (what conformance measures) puts
each member's data exposure into the rules through two exact facts about sparse vectors: a vector with k of n entries
nonzero has mean square (k / n) times its mean square over the support (`sparse_rms`), and a sum of such entries is at
most sqrt(k n) times its RMS (`sparse_aligned_sum`, Cauchy-Schwarz over the support, attained by aligned entries).

The router scores: softplus z = log(1 + e^z) and its square root (DeepSeek-V4's router score) are positive, O(1) for an
O(1) input, and Lipschitz with constants 1 and 1/2 (`act_softplus_*`).

Lean: statements generated into `formal/TensorEngine/Generated/Routing.lean`, proofs in
`formal/TensorEngine/Proofs/Routing.lean`; Mathlib statements (softplus is written out as `Real.log (1 + Real.exp z)`).
The flip term a re-selection adds (`route_flip`) is in `claims/route_flips.py`."""
from __future__ import annotations

from ..assumptions import ALIGNED_MEMBERS, DECLARED_ROUTER_SOURCES, ROUTER_OWN_DESCENT, SOFTPLUS_RARE_STRADDLE
from .core import Bounds, F, Claim, PROBABILITY, claim_exports

AREA = "Routing"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.OpsReal.Gates")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

ROUTE_NORMALIZER = Claim(
    name="route_normalizer",
    used_by=("the route primitive (normalize=True): the normaliser S = sum of the selected scores, whose scale the "
             "rules read as top + score, and the weights w_e = s_e / S, read as score - S = -top"),
    statement=("k selected scores s_j in [a, b] with 0 < a (positive router scores, e.g. a sigmoid or "
               "sqrt(softplus) of O(1) logits): the normaliser S = sum_j s_j lies in [k a, k b]; the normalised "
               "weights w_j = s_j / S sum to 1 exactly, so c w sums to the route scale c exactly, and each lies in "
               "[a / (k b), b / (k a)]. Deterministic. Exponent reading with k = N^top and the scores of scale N^score "
               "at a fixed ratio b / a (spread routing weights, stated by the route primitive unless decided): S has "
               "scale top + score, so each weight has scale score - (top + score) = -top."),
    terms=((("top", F(1)), ("score", F(1))),),
    lean_identity="""
∀ (k : ℕ) (a b c : ℝ) (s : Fin k → ℝ), 0 < k → 0 < a → (∀ j, a ≤ s j ∧ s j ≤ b) →
  (k : ℝ) * a ≤ ∑ j, s j ∧ ∑ j, s j ≤ (k : ℝ) * b ∧
  ∑ j, c * (s j / ∑ i, s i) = c ∧
  ∀ j, a / ((k : ℝ) * b) ≤ s j / ∑ i, s i ∧ s j / ∑ i, s i ≤ b / ((k : ℝ) * a)
""",
    lean_scaling="""
∀ (N τ σ : ℝ), 0 < N → N ^ τ * N ^ σ = N ^ ({c0_top} * τ + {c0_score} * σ)
""",
)

ROUTE_FORWARD = Claim(
    name="route_forward",
    used_by=("the route primitive's forward (the routed sum at init) and its change in the local channel (the members' "
             "own changes; that they meet the hypotheses, conditionally uncorrelated with mean zero, is stated, "
             "`route.UNCORRELATED_MEMBERS`, `route.UNCORRELATED_OWN_CHANGES`, not derived)"),
    statement=("out = c sum_{j < k} w_j y_j over the k selected members, the weights w_j deterministic and the "
               "members' outputs y_j in L^2 pairwise uncorrelated (E[y_i y_j] = 0 for i != j, e.g. independent with "
               "mean zero): E[out^2] = c^2 sum_j w_j^2 E[y_j^2], exactly. At init this holds conditionally on the "
               "input and the router's weights, which fix the selection and the weights, while each member's output "
               "depends on its own independent weights (stated by the route primitive). Exponent reading with "
               "k = N^top weights of scale N^weight, members' outputs of scale N^value and c = N^scale: "
               "scale + weight + top / 2 + value (k terms of equal size add in square). With normalised weights "
               "(weight = -top) the routed output is k^(-1/2) of a member's: it shrinks as more members are "
               "selected, unless the scale grows like k^(1/2)."),
    terms=((("scale", F(1)), ("weight", F(1)), ("top", F(1, 2)), ("value", F(1))),),
    lean_identity=PROBABILITY + """
  (k : ℕ) (c : ℝ) (w : Fin k → ℝ) (y : Fin k → Ω → ℝ),
  (∀ j, MemLp (y j) 2) →
  (∀ i j, i ≠ j → ∫ ω, y i ω * y j ω = 0) →
  ∫ ω, (c * ∑ j, w j * y j ω) ^ 2 = c ^ 2 * ∑ j, w j ^ 2 * ∫ ω, (y j ω) ^ 2
""",
    lean_scaling="""
∀ (N s w t v : ℝ), 0 < N →
  (N ^ s) ^ 2 * (N ^ t * (N ^ w) ^ 2) * (N ^ v) ^ 2
    = (N ^ ({c0_scale} * s + {c0_weight} * w + {c0_top} * t + {c0_value} * v)) ^ 2
""",
)

ROUTE_BACKWARD_VALUES = Claim(
    name="route_backward_values",
    used_by=("the route primitive's backward to the members' outputs: the gradient is c w_e g for the k selected "
             "members and exactly 0 for the others, so its RMS over the members carries their exposure k / N"),
    statement=("out_d = c sum_{e in T} w_e v_{e,d} over a selected set T of the n members is linear in the values, "
               "with adjoint: sum_d g_d out_d = sum_{e,d} (1[e in T] c w_e g_d) v_{e,d} for every v, so the gradient "
               "w.r.t. v_{e,d} is 1[e in T] c w_e g_d (the weights do not depend on the values). Its mean square over "
               "the n x D coordinates is c^2 (sum_{e in T} w_e^2 / n) ms(g), exactly. Deterministic. Exponent reading "
               "with |T| = k = N^top weights of scale N^weight, n = N^over, g = N^g, c = N^scale: "
               "scale + weight + g + top / 2 - over / 2. For normalised weights this is scale + g - (top + over) / 2: "
               "each member's gradient is that of a dense sum's term times its exposure k / N, in RMS."),
    terms=((("scale", F(1)), ("weight", F(1)), ("g", F(1)), ("top", F(1, 2)), ("over", F(-1, 2))),),
    lean_identity="""
∀ (n D : ℕ) (T : Finset (Fin n)) (c : ℝ) (w : Fin n → ℝ) (g : Fin D → ℝ),
  (∀ v : Fin n → Fin D → ℝ,
    ∑ d, g d * (c * ∑ e ∈ T, w e * v e d) = ∑ e, ∑ d, (if e ∈ T then c * w e * g d else 0) * v e d) ∧
  (∑ e, ∑ d, (if e ∈ T then c * w e * g d else 0) ^ 2) / ((n : ℝ) * D)
    = c ^ 2 * ((∑ e ∈ T, w e ^ 2) / n) * ((∑ d, g d ^ 2) / D)
""",
    lean_scaling="""
∀ (N s w γ t ν : ℝ), 0 < N →
  (N ^ s) ^ 2 * (N ^ t * (N ^ w) ^ 2 / N ^ ν) * (N ^ γ) ^ 2
    = (N ^ ({c0_scale} * s + {c0_weight} * w + {c0_g} * γ + {c0_top} * t + {c0_over} * ν)) ^ 2
""",
)

ROUTE_WEIGHT_CHANGE = Claim(
    name="route_weight_change",
    used_by=("the route primitive (normalize=True): the change of the weights' contribution over a step (delta) and "
             "the gradient w.r.t. a selected score (backward)"),
    statement=("Normalised weights over a fixed selected set, w_j = s_j / S (S = sum_j s_j > 0), new scores s' "
               "(S' = sum_j s'_j > 0), any values v_j and their weighted mean u = sum_j w_j v_j: exactly, "
               "sum_j (s'_j / S') v_j - u = sum_j (s'_j - s_j)(v_j - u) / S'. So the weights' part of the output's "
               "change is a sum over the selected members of (score change) x (the member's deviation from the "
               "weighted mean) / S', and the gradient w.r.t. a selected score is c <g, v_e - u> / S (the identity's "
               "first-order part, S' -> S). Deterministic. Exponent reading: a selected member's weight change has "
               "scale dscore - normalizer (the deviation v - u is at most the values' scale; the product rule adds "
               "it)."),
    terms=((("dscore", F(1)), ("normalizer", F(-1))),),
    lean_identity="""
∀ (k : ℕ) (s s' v : Fin k → ℝ), 0 < ∑ j, s j → 0 < ∑ j, s' j →
  (∑ j, s' j / (∑ i, s' i) * v j) - (∑ j, s j / (∑ i, s i) * v j)
    = (∑ j, (s' j - s j) * (v j - ∑ i, s i / (∑ l, s l) * v i)) / ∑ i, s' i
""",
    lean_scaling="""
∀ (N δ σ : ℝ), 0 < N → N ^ δ / N ^ σ = N ^ ({c0_dscore} * δ + {c0_normalizer} * σ)
""",
)

ROUTE_WEIGHTS_SPLIT = Claim(
    name="route_weights_split",
    used_by=("the route primitive's change at the init reading on member-private values: the weights' part "
             "sum_e dw_e (v_e - u) split along the output gradient and off it"),
    statement=("k vectors x_e in R^D (a selected member's weights' term dw_e (v_e - u)) and a unit vector g^ (the "
               "output gradient's direction): exactly, |sum_e x_e|^2 = (sum_e <x_e, g^>)^2 "
               "+ |sum_e (x_e - <x_e, g^> g^)|^2 (Pythagoras, deterministic). The two parts' moments under the "
               "router's own descent (stated by the route primitive): values v_e i.i.d. N(0, s I_D) (s = sigma^2, "
               "the variance) independent of g, written in an orthonormal basis whose first vector is g^ "
               "(coordinates v_e0 = <v_e, g^> and v_e(d+1), D = m + 1, all independent N(0, s); this rotation, by "
               "the isotropic law's rotation invariance, is not formalised), |g| = G. Raw values (u = 0) with "
               "per-member rates c_e (dw_e = -c_e <g, v_e>): E |x_e|^2 = c_e^2 G^2 s^2 (D + 2), along g^ "
               "G^2 s^2 ((sum c_e)^2 + 2 sum c_e^2), off it G^2 s^2 (D - 1) sum c_e^2. Values centred at their mean "
               "(u = the mean, normalised weights at their uniform 1/k) with one rate c: along g^ "
               "c^2 G^2 s^2 ((k - 1)^2 + 2 (k - 1)), off it c^2 G^2 s^2 (k - 1)(D - 1): k - 1 members' worth, so "
               "relative to the raw values (k^2 - 1) / (k^2 + 2k) along g^ and (k - 1) / k off it, the two factors "
               "selected-mean centering reads (stated by the route primitive). So at uniform rates the routed "
               "weights' change per coordinate is (k'^2 + k' (D + 1)) / (D + 2) times the raw member term's mean "
               "square c^2 G^2 s^2 (D + 2) / D (k' = k raw, k - 1 centred), and for D >= 1 that lies within "
               "[1/3, 2] of the exponent model k'^2 / D + k'; the k^2 leading term needs the rates one-signed and "
               "comparable (sum c_e ~ k c). "
               "Exponent reading with x_e of scale N^term per coordinate, k = N^top, D = N^size: the part along g^ "
               "is term + top - size / 2 (aligned over the members, D^-1/2 of a member's term), the rest "
               "term + top / 2 (an uncorrelated sum); the scaling statement is the model k^2 / D + k. The square is "
               "the two terms' squares' sum, so the dropped one only lowers the local slope. The unit constants hold "
               "for this per-position descent step only; the engine reads the split under other updates too "
               "(`summed router update`), so it does not read them."),
    terms=((("term", F(1)), ("top", F(1)), ("size", F(-1, 2))), (("term", F(1)), ("top", F(1, 2)))),
    counts=("top", "size"),
    terms_kind="identity",
    identity_under=ROUTER_OWN_DESCENT,
    lean_identity="""(
∀ (k D : ℕ) (x : Fin k → Fin D → ℝ) (gh : Fin D → ℝ), ∑ d, gh d ^ 2 = 1 →
  ∑ d, (∑ e, x e d) ^ 2
    = (∑ e, ∑ d, x e d * gh d) ^ 2 + ∑ d, (∑ e, (x e d - (∑ c, x e c * gh c) * gh d)) ^ 2) ∧
(""" + PROBABILITY + """
  (k m : ℕ) (s : NNReal) (c : Fin k → ℝ) (cu G : ℝ) (v : Fin k → Fin (m + 1) → Ω → ℝ),
  (∀ e i, Measurable (v e i)) → iIndepFun (fun p : Fin k × Fin (m + 1) => v p.1 p.2) →
  (∀ e i, Measure.map (v e i) volume = gaussianReal 0 s) →
  (∀ e, ∫ ω, ∑ i, (-(c e * G * v e 0 ω) * v e i ω) ^ 2 = c e ^ 2 * G ^ 2 * (s : ℝ) ^ 2 * (m + 3)) ∧
  ∫ ω, (∑ e, -(c e * G * v e 0 ω) * v e 0 ω) ^ 2
    = G ^ 2 * (s : ℝ) ^ 2 * ((∑ e, c e) ^ 2 + 2 * ∑ e, c e ^ 2) ∧
  ∫ ω, ∑ d : Fin m, (∑ e, -(c e * G * v e 0 ω) * v e d.succ ω) ^ 2 = G ^ 2 * (s : ℝ) ^ 2 * (m * ∑ e, c e ^ 2) ∧
  (0 < k →
    ∫ ω, (∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k)) * (v e 0 ω - (∑ f, v f 0 ω) / k)) ^ 2
      = cu ^ 2 * G ^ 2 * (s : ℝ) ^ 2 * (((k : ℝ) - 1) ^ 2 + 2 * (k - 1)) ∧
    ∫ ω, ∑ d : Fin m, (∑ e, -(cu * G * (v e 0 ω - (∑ f, v f 0 ω) / k))
        * (v e d.succ ω - (∑ f, v f d.succ ω) / k)) ^ 2
      = cu ^ 2 * G ^ 2 * (s : ℝ) ^ 2 * (((k : ℝ) - 1) * m))) ∧
(∀ (k D : ℝ), 0 ≤ k → 1 ≤ D →
  (k ^ 2 / D + k) / 3 ≤ (k ^ 2 + k * (D + 1)) / (D + 2) ∧ (k ^ 2 + k * (D + 1)) / (D + 2) ≤ 2 * (k ^ 2 / D + k))
""",
    lean_scaling="""
∀ (N τ t σ : ℝ), 0 < N →
  (N ^ τ) ^ 2 * ((N ^ t) ^ 2 / N ^ σ + N ^ t)
    = (N ^ ({c0_term} * τ + {c0_top} * t + {c0_size} * σ)) ^ 2 + (N ^ ({c1_term} * τ + {c1_top} * t)) ^ 2
""",
)

SPARSE_RMS = Claim(
    name="sparse_rms",
    used_by=("the route primitive's backward to the scores (nonzero for the k selected of the N members) and the "
             "grouped primitive's broadcast backward (the RMS over the active members of a gradient that vanishes on "
             "the others), and the inverse reading on a linear step's selected rows"),
    statement=("A vector a in R^n whose entries vanish outside a set T of k coordinates: its mean square is "
               "(1/n) sum_{i in T} a_i^2 = (k / n) ms_T(a), ms_T the mean square over T, exactly. Deterministic. "
               "Exponent reading with an RMS over T of N^x, k = N^active, n = N^total: x + active / 2 - total / 2."),
    terms=((("x", F(1)), ("active", F(1, 2)), ("total", F(-1, 2))),),
    lean_identity="""
∀ (n : ℕ) (T : Finset (Fin n)) (a : Fin n → ℝ), (∀ i, i ∉ T → a i = 0) →
  (∑ i, a i ^ 2) / n = ((T.card : ℝ) / n) * ((∑ i ∈ T, a i ^ 2) / T.card)
""",
    lean_scaling="""
∀ (N ξ κ ν : ℝ), 0 < N →
  (N ^ ξ) ^ 2 * (N ^ κ / N ^ ν) = (N ^ ({c0_x} * ξ + {c0_active} * κ + {c0_total} * ν)) ^ 2
""",
)

SELECTED_RMS = Claim(
    name="selected_rms",
    used_by="linear and grouped flat maps' update and built gains on selected output rows",
    statement=("Any vector y in R^n and a set T of k > 0 coordinates: (1/k) sum_{i in T} y_i^2 <= "
               "(n/k) (1/n) sum_i y_i^2, with equality iff y vanishes off T. Deterministic. Exponent reading "
               "with RMS over all coordinates of N^x, k = N^active, n = N^total: x + total / 2 - active / 2 "
               "(an upper bound)."),
    bounds=Bounds.UPPER,
    terms=((("x", F(1)), ("total", F(1, 2)), ("active", F(-1, 2))),),
    lean_identity="""
∀ (n : ℕ) (T : Finset (Fin n)) (y : Fin n → ℝ), 0 < T.card →
  (∑ i ∈ T, y i ^ 2) / T.card ≤ ((n : ℝ) / T.card) * ((∑ i, y i ^ 2) / n) ∧
  ((∑ i ∈ T, y i ^ 2) / T.card = ((n : ℝ) / T.card) * ((∑ i, y i ^ 2) / n) ↔
    ∀ i, i ∉ T → y i = 0)
""",
    lean_scaling="""
∀ (N ξ κ ν : ℝ), 0 < N →
  (N ^ ξ) ^ 2 * (N ^ ν / N ^ κ) = (N ^ ({c0_x} * ξ + {c0_total} * ν + {c0_active} * κ)) ^ 2
""",
)

ROUTER_SOURCE_ACTION = Claim(
    name="router_source_action",
    used_by=("linear flat maps' update gains on selected output rows under declared router sources "
             "(`Assumptions.router_sources`), in place of `selected_rms`' bound"),
    statement=("The exact polar factor T = E P of an accumulated router gradient D = E Y (E: m x r, orthonormal "
               "columns, the occupied directions, each supported on one selection block; Y: r x n; Y = M P with P's "
               "rows orthonormal and M symmetric positive semidefinite, the polar decomposition), read on a token's "
               "selected rows S, which carry exactly the directions C (|C| = r_b). Deterministic, per history: "
               "r <= n; sum_{i in S} (T x)_i^2 = sum_{c in C} (P x)_c^2, whose sum over the inputs' basis is r_b; at "
               "x = Y_j, j in C, it is sum_{c in C} M_jc^2, between sum_a <q_a, Y_j>^2 for orthonormal q_a orthogonal "
               "to the other rows of Y (the squared distance of Y_j from their span) and |Y_j|^2. So a token "
               "x = lam Y_j + beta xi, xi of mean 0 and identity second moment over a finite law, has selected energy "
               "lam^2 sum_{c in C} M_jc^2 + beta^2 r_b: with leverage q (lam^2 = q / l, beta^2 = 1 - q, l the "
               "per-coordinate variance of row j) and row j of second moment l I, the means of the two bounds are "
               "(1 - q) r_b + p q and (1 - q) r_b + n q, p the number of q_a. Counting: the blocks' r_b sum to r, "
               "and the leverages t^2 / (their direction's sum of t^2) of the types sum to the number of occupied "
               "directions. Under the declared sources (the block source law: N / k blocks of k rows with k - 1 "
               "centred contrasts each, R = N (1 - 1 / k) directions; V uniform source types spread evenly over "
               "J = min(V, R, the declared rank cap) of them, all occupied; inputs of squared norm n that are a "
               "function of their source; independent Gaussian rows, so p = n - J + 1, which needs J <= n): "
               "E r_b = J k / N and E q = J / V, so the selected mean square is (1 - q) J / N + c (n / k) J / V, "
               "c in [(n - J + 1) / n, 1]. Not formalised: the rows' law and their full rank. Exponent reading in "
               "the flat gain's units (entries of RMS 1: T's energy times n N / r, the gain x = n / sqrt(r)): floor "
               "x - fan_in / 2 + occupied / 2, source x + members / 2 - top / 2 + occupied / 2 - sources / 2 "
               "(R reads as the members: 1 - 1 / k in [1/2, 1)). At V <= R the source term is `selected_rms`' "
               "(occupied = sources) and the floor is below it. With J growing like n the constant c is only in "
               "[1 / n, 1]: the source term is then an upper bound. Diffuse inputs (q = 0) have no source term: "
               "the gain is the floor's."),
    terms=((("x", F(1)), ("fan_in", F(-1, 2)), ("occupied", F(1, 2))),
           (("x", F(1)), ("members", F(1, 2)), ("top", F(-1, 2)), ("occupied", F(1, 2)), ("sources", F(-1, 2)))),
    counts=("fan_in", "members", "top", "occupied", "sources"),
    terms_kind="identity",
    identity_under=DECLARED_ROUTER_SOURCES,
    lean_identity="""
(∀ (m n r p : ℕ) (E : Fin m → Fin r → ℝ) (P : Fin r → Fin n → ℝ) (M : Fin r → Fin r → ℝ) (Q : Fin n → Fin p → ℝ)
    (S : Finset (Fin m)) (C : Finset (Fin r)) (j : Fin r),
  (∀ c c', ∑ i, E i c * E i c' = if c = c' then 1 else 0) →
  (∀ c c', ∑ b, P c b * P c' b = if c = c' then 1 else 0) →
  (∀ c c', M c c' = M c' c) → (∀ v : Fin r → ℝ, 0 ≤ ∑ c, ∑ c', v c * M c c' * v c') →
  (∀ c ∈ C, ∀ i, i ∉ S → E i c = 0) → (∀ c, c ∉ C → ∀ i ∈ S, E i c = 0) → j ∈ C →
  (∀ a a', ∑ b, Q b a * Q b a' = if a = a' then 1 else 0) →
  (∀ c, c ≠ j → ∀ a, ∑ b, Q b a * ∑ l, M c l * P l b = 0) →
  r ≤ n ∧
  (∀ x : Fin n → ℝ, ∑ i ∈ S, (∑ c, E i c * ∑ b, P c b * x b) ^ 2 = ∑ c ∈ C, (∑ b, P c b * x b) ^ 2) ∧
  ∑ b, ∑ i ∈ S, (∑ c, E i c * P c b) ^ 2 = C.card ∧
  ∑ c ∈ C, (∑ b, P c b * ∑ l, M j l * P l b) ^ 2 = ∑ c ∈ C, M j c ^ 2 ∧
  ∑ a, (∑ b, Q b a * ∑ l, M j l * P l b) ^ 2 ≤ ∑ c ∈ C, M j c ^ 2 ∧
  ∑ c ∈ C, M j c ^ 2 ≤ ∑ b, (∑ l, M j l * P l b) ^ 2 ∧
  (∀ (K : ℕ) (w : Fin K → ℝ) (ξ : Fin K → Fin n → ℝ) (lam β : ℝ), ∑ ω, w ω = 1 → (∀ b, ∑ ω, w ω * ξ ω b = 0) →
    (∀ b b', ∑ ω, w ω * (ξ ω b * ξ ω b') = if b = b' then 1 else 0) →
    ∑ ω, w ω * ∑ i ∈ S, (∑ c, E i c * ∑ b, P c b * (lam * (∑ l, M j l * P l b) + β * ξ ω b)) ^ 2
      = lam ^ 2 * ∑ c ∈ C, M j c ^ 2 + β ^ 2 * C.card) ∧
  ∀ (K : ℕ) (w : Fin K → ℝ) (y : Fin K → Fin n → ℝ) (l : ℝ),
    (∀ b b', ∑ ω, w ω * (y ω b * y ω b') = if b = b' then l else 0) →
    ∑ ω, w ω * ∑ a, (∑ b, Q b a * y ω b) ^ 2 = l * p ∧ ∑ ω, w ω * ∑ b, y ω b ^ 2 = l * n) ∧
(∀ (R B : ℕ) (blk : Fin R → Fin B) (O : Finset (Fin R)),
  ∑ b, ((O.filter fun c => blk c = b).card : ℝ) = O.card) ∧
∀ (V R : ℕ) (dir : Fin V → Fin R) (t : Fin V → ℝ),
  ∑ τ, t τ ^ 2 / ∑ τ' ∈ Finset.univ.filter (fun τ' => dir τ' = dir τ), t τ' ^ 2
    = ∑ c, if ∑ τ' ∈ Finset.univ.filter (fun τ' => dir τ' = c), t τ' ^ 2 = 0 then (0 : ℝ) else 1
""",
    lean_scaling="""
∀ (N ξ f ν κ o σ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 * (N ^ o / N ^ f + N ^ ν / N ^ κ * (N ^ o / N ^ σ))
    = (N ^ ({c0_x} * ξ + {c0_fan_in} * f + {c0_occupied} * o)) ^ 2
      + (N ^ ({c1_x} * ξ + {c1_members} * ν + {c1_top} * κ + {c1_occupied} * o + {c1_sources} * σ)) ^ 2
""",
)

SPARSE_ALIGNED_SUM = Claim(
    name="sparse_aligned_sum",
    used_by=("the grouped primitive's broadcast backward: dx = sum_g W_g^T dy_g over the members, of which only the "
             "active ones carry a gradient, and the linear map's grown part on a routed output (its row blocks); the "
             "blocks' grown parts act along the shared input's directions, so their contributions are aligned"),
    statement=("A vector u in R^n vanishing outside a set T of k coordinates: (sum_i u_i)^2 <= k sum_i u_i^2 = "
               "k n ms(u) (Cauchy-Schwarz over the support), with equality when the k entries on T are equal "
               "(aligned terms). Deterministic; applied coordinatewise to a sum of vectors. Exponent reading with "
               "k = N^active, n = N^total, rms(u) = N^x: active / 2 + total / 2 + x. A dense aligned sum (k = n) is "
               "the law-of-large-numbers n rms(u); terms supported on k of the n members gain only sqrt(k n) over "
               "their RMS taken over all n."),
    terms=((("active", F(1, 2)), ("total", F(1, 2)), ("x", F(1))),),
    lean_identity="""
∀ (n : ℕ) (T : Finset (Fin n)) (u : Fin n → ℝ), (∀ i, i ∉ T → u i = 0) →
  (∑ i, u i) ^ 2 ≤ (T.card : ℝ) * ∑ i, u i ^ 2 ∧
  ∀ r : ℝ, (∀ i ∈ T, u i = r) → (∑ i, u i) ^ 2 = (T.card : ℝ) * ∑ i, u i ^ 2
""",
    lean_scaling="""
∀ (N κ ν ξ : ℝ), 0 < N →
  N ^ κ * (N ^ ν * (N ^ ξ) ^ 2) = (N ^ ({c0_active} * κ + {c0_total} * ν + {c0_x} * ξ)) ^ 2
""",
    regime=ALIGNED_MEMBERS,
    over="active",
)

ROUTED_EFFECTIVE_POSITIONS = Claim(
    name="routed_effective_positions",
    used_by=("the linear and grouped primitives' sign-update and selected-row aligned gains for a parameter whose "
             "output gradient a route supports on its selected positions (`route.refresh_routed_support`), and a "
             "top-k key mask's queries per selected key (`Graph.keymask`)"),
    statement=("A member's parameter gradient sums over the positions that select it. Given one selected position, "
               "each of the n other positions selects it independently with probability q = k / N (balanced exposure "
               "with selections independent across positions, a stated assumption): the count is "
               "M = 1 + sum_i B_i with B_i in {0, 1}, E B_i = q, pairwise independent. Exactly E M = 1 + n q and "
               "Var M = n q (1 - q) <= E M, so M concentrates at its mean as the mean grows; deterministically "
               "max(1, (n + 1) q) <= 1 + n q <= 2 max(1, (n + 1) q) for q in [0, 1]. The selected summands' sizes "
               "differ by bounded factors (each scaled by its position's routing weight; stated as routed sign "
               "coherence by the gains that read P_eff where M grows; the position-wise Jacobians between the route "
               "and the parameter are those of the dense sign rule), so the sign update's coherence c^2 / (c^2 + v) "
               "is Theta(1 / M): P_eff = Theta(M) (Gaussian positions; this step is stated, not proved; Lean "
               "proves the count's mean, variance and bounds). Exponent reading along a scaling base s with P = "
               "s^positions, k = s^top, N = s^members: max(0, positions + top - members)."),
    terms=((), (("positions", F(1)), ("top", F(1)), ("members", F(-1)))),
    counts=("positions", "top", "members"),
    terms_kind="identity",
    power=1,                            # M = 1 + n q, a count: its terms add linearly
    term_constants=(1.0, 1.0),          # E M = 1 + n q exactly, n at most the base count it is read at
    lean_identity="(" + PROBABILITY + """
  (n : ℕ) (q : ℝ) (B : Fin n → Ω → ℝ),
  (∀ i, Measurable (B i)) → (∀ i ω, B i ω = 0 ∨ B i ω = 1) → (∀ i, ∫ ω, B i ω = q) →
  Pairwise (fun i j => IndepFun (B i) (B j)) →
  ∫ ω, (1 + ∑ i, B i ω) = {t0} * 1 + {t1} * (n * q) ∧ variance (fun ω => 1 + ∑ i, B i ω) volume = n * (q - q ^ 2)) ∧
(∀ (n : ℕ) (q : ℝ), 0 ≤ q → q ≤ 1 →
  max 1 (((n : ℝ) + 1) * q) ≤ 1 + n * q ∧ 1 + n * q ≤ 2 * max 1 (((n : ℝ) + 1) * q))
""",
    lean_scaling="""
∀ (N π κ ν : ℝ), 0 < N →
  max 1 (N ^ π * (N ^ κ / N ^ ν)) = max (N ^ (0 : ℝ)) (N ^ ({c1_positions} * π + {c1_top} * κ + {c1_members} * ν))
""",
)

ROUTED_POSITION_MEAN = Claim(
    name="routed_position_mean",
    used_by="the linear primitive's coherent gradient-linear gain on selected rows",
    statement=("A row contribution equal to s at M of P positions and zero at the others has mean (M / P) s, "
               "exactly. Exponent reading for the ratio: hits - positions."),
    bounds=Bounds.EXACT,
    terms=((("hits", F(1)), ("positions", F(-1))),),
    lean_identity="""
∀ (P : ℕ) (T : Finset (Fin P)) (s : ℝ),
  (∑ i : Fin P, if i ∈ T then s else 0) / P = ((T.card : ℝ) / P) * s
""",
    lean_scaling="""
∀ (N m p : ℝ), 0 < N → N ^ m / N ^ p = N ^ ({c0_hits} * m + {c0_positions} * p)
""",
)

# ----- router scores: softplus and sqrt(softplus) ------------------------------------------------------------------

ACT_SOFTPLUS_FORWARD = Claim(
    name="act_softplus_forward",
    bounds=Bounds.EXACT,
    used_by="rules.forward (act: softplus, sqrt_softplus)",
    statement=("softplus as executed (`Ops.softplus`, torch's threshold 20: z above 20, else log(1 + e^z)) and "
               "sqrt_softplus z = sqrt(softplus z) (`Ops.sqrtSoftplus`). Per entry: "
               "softplus z > 0, log(1 + e^-|z|) <= softplus z <= log(1 + e^|z|) and softplus z <= log 2 + |z|. "
               "Hence for every vector x: ms(softplus x) <= 2 (log 2)^2 + 2 ms(x) and ms(sqrt_softplus x) <= "
               "log 2 + (1 + ms(x)) / 2 (|z| <= (1 + z^2) / 2), so an input with O(1) mean square (Gaussian "
               "entries included) has an O(1) output; for n > 0 entries bounded by R: "
               "log(1 + e^-R)^2 <= ms(softplus x) <= log(1 + e^R)^2 and "
               "log(1 + e^-R) <= ms(sqrt_softplus x) <= log(1 + e^R). From the mean square alone (what the rule "
               "reads: ms(x) <= M), at most n M / (2M + 1) < n / 2 entries have x_i^2 > 2M + 1 (Markov), so with "
               "s = sqrt(2M + 1): ms(softplus x) >= log(1 + e^-s)^2 / 2 and ms(sqrt_softplus x) >= log(1 + e^-s) / 2. "
               "For an O(1) input (the rule requires it: "
               "softplus grows like a large input) the output's scale is O(1) (exponent 0); like the sigmoid's it "
               "does not shrink with a small input: softplus 0 = log 2. Deterministic."),
    terms=((),),
    lean_identity="""
(∀ z : ℝ, 0 < Ops.softplus z ∧
    Real.log (1 + Real.exp (-|z|)) ≤ Ops.softplus z ∧ Ops.softplus z ≤ Real.log (1 + Real.exp |z|) ∧
    Ops.softplus z ≤ Real.log 2 + |z|) ∧
  (∀ (n : ℕ) (x : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.softplus (x i)) ≤ 2 * Real.log 2 ^ 2 + 2 * Ops.meanSquare n x ∧
    Ops.meanSquare n (fun i => Ops.sqrtSoftplus (x i)) ≤ Real.log 2 + (1 + Ops.meanSquare n x) / 2) ∧
  (∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ), 0 < n → (∀ i, |x i| ≤ R) →
    Real.log (1 + Real.exp (-R)) ^ 2 ≤ (∑ i, Ops.softplus (x i) ^ 2) / n ∧
    (∑ i, Ops.softplus (x i) ^ 2) / n ≤ Real.log (1 + Real.exp R) ^ 2 ∧
    Real.log (1 + Real.exp (-R)) ≤ (∑ i, Ops.sqrtSoftplus (x i) ^ 2) / n ∧
    (∑ i, Ops.sqrtSoftplus (x i) ^ 2) / n ≤ Real.log (1 + Real.exp R)) ∧
  ∀ (n : ℕ) (M : ℝ) (x : Fin n → ℝ), 0 < n → Ops.meanSquare n x ≤ M →
    Real.log (1 + Real.exp (-Real.sqrt (2 * M + 1))) ^ 2 / 2 ≤ Ops.meanSquare n (fun i => Ops.softplus (x i)) ∧
    Real.log (1 + Real.exp (-Real.sqrt (2 * M + 1))) / 2 ≤ Ops.meanSquare n (fun i => Ops.sqrtSoftplus (x i))
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_SOFTPLUS_LIPSCHITZ = Claim(
    name="act_softplus_lipschitz",
    used_by=("rules.delta (act: softplus, sqrt_softplus: the output's change is bounded by the input's while threshold "
             "straddles are rare, `assumptions.SOFTPLUS_RARE_STRADDLE`)"),
    statement=("softplus and sqrt_softplus as executed (`Ops.softplus`, `Ops.sqrtSoftplus`: torch's threshold 20) are "
               "not Lipschitz: softplus jumps by tau = log(1 + e^-20) ~ 2.06e-9 at 20 (softplus 20 = 20 + tau, "
               "softplus z = z above), sqrt_softplus by at most tau_s = tau / (2 sqrt 20) ~ 2.3e-10. Each is within "
               "[0, tau] (resp. [0, tau_s]) below the ideal log(1 + e^z) (resp. its root), which is 1-Lipschitz "
               "(derivative the sigmoid) resp. 1/2-Lipschitz (sigmoid z <= softplus z: log(1 + u) >= u / (1 + u)). "
               "Hence per entry |f(a) - f(b)| <= c |a - b| + tau_f (c = 1, 1/2), and on one side of the threshold "
               "(a, b both <= 20 or both > 20) |f(a) - f(b)| <= c |a - b| (the ideal function below, z resp. sqrt z "
               "with sqrt a + sqrt b >= 2 above). In mean square, for every x and change d, with s the fraction of "
               "entries straddling 20 (x_i and x_i + d_i not both <= 20 nor both > 20): ms(f(x + d) - f(x)) <= "
               "2 c^2 ms(d) + 2 tau_f^2 s (s <= 1: the unconditional floor). Deterministic. Mean-square exponent "
               "reading: where s <= K ms(d), K independent of N (`assumptions.SOFTPLUS_RARE_STRADDLE`, in expectation), "
               "ms(d) = N^(2 delta) gives ms(Delta) <= (2 c^2 + 2 tau_f^2 K) N^(2 delta), a scale exponent of at "
               "most delta; unconditionally the mean-square exponent is max(2 delta, 0), the floor dominating a "
               "shrinking change. For an unbounded input (a Gaussian pre-activation, a nonzero change) entries "
               "straddle with positive probability at every N: E s ~ p_X(20) E|d| ~ N^delta, so the hypothesis "
               "fails for delta < 0, leaving an expected floor 2 tau_f^2 p_X(20) E|d| above N^(2 delta). The "
               "delta rule's [dx] reads "
               "the first, an upper bound attained where the derivative is bounded below on the input's range (an "
               "O(1) input)."),
    terms=((("dx", F(1)),),),
    regime=SOFTPLUS_RARE_STRADDLE,
    lean_identity="""
(Ops.softplus 20 = 20 + Real.log (1 + Real.exp (-20)) ∧ ∀ z : ℝ, 20 < z → Ops.softplus z = z) ∧
  (∀ a b : ℝ, |Ops.softplus a - Ops.softplus b| ≤ |a - b| + Real.log (1 + Real.exp (-20)) ∧
    |Ops.sqrtSoftplus a - Ops.sqrtSoftplus b|
      ≤ 1 / 2 * |a - b| + Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20)) ∧
  (∀ (n : ℕ) (x d : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.softplus (x i + d i) - Ops.softplus (x i))
      ≤ 2 * Ops.meanSquare n d + 2 * Real.log (1 + Real.exp (-20)) ^ 2 ∧
    Ops.meanSquare n (fun i => Ops.sqrtSoftplus (x i + d i) - Ops.sqrtSoftplus (x i))
      ≤ 2 * (1 / 2) ^ 2 * Ops.meanSquare n d + 2 * (Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20)) ^ 2) ∧
  ∀ (n : ℕ) (x d : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.softplus (x i + d i) - Ops.softplus (x i))
      ≤ 2 * Ops.meanSquare n d + 2 * Real.log (1 + Real.exp (-20)) ^ 2 *
        Ops.meanSquare n (fun i => if (x i ≤ 20 ↔ x i + d i ≤ 20) then (0 : ℝ) else 1) ∧
    Ops.meanSquare n (fun i => Ops.sqrtSoftplus (x i + d i) - Ops.sqrtSoftplus (x i))
      ≤ 2 * (1 / 2) ^ 2 * Ops.meanSquare n d + 2 * (Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20)) ^ 2 *
        Ops.meanSquare n (fun i => if (x i ≤ 20 ↔ x i + d i ≤ 20) then (0 : ℝ) else 1)
""",
    lean_scaling="""
∀ (N δ K : ℝ) (n : ℕ) (x d : Fin n → ℝ), 0 < N → Ops.meanSquare n d = (N ^ δ) ^ 2 →
  Ops.meanSquare n (fun i => if (x i ≤ 20 ↔ x i + d i ≤ 20) then (0 : ℝ) else 1) ≤ K * Ops.meanSquare n d →
  Ops.meanSquare n (fun i => Ops.softplus (x i + d i) - Ops.softplus (x i))
    ≤ (2 + 2 * Real.log (1 + Real.exp (-20)) ^ 2 * K) * (N ^ ({c0_dx} * δ)) ^ 2 ∧
  Ops.meanSquare n (fun i => Ops.sqrtSoftplus (x i + d i) - Ops.sqrtSoftplus (x i))
    ≤ (2 * (1 / 2) ^ 2 + 2 * (Real.log (1 + Real.exp (-20)) / (2 * Real.sqrt 20)) ^ 2 * K) * (N ^ ({c0_dx} * δ)) ^ 2
""",
)

ACT_SOFTPLUS_BACKWARD = Claim(
    name="act_softplus_backward",
    bounds=Bounds.UPPER,
    used_by="rules.backward (act: softplus, sqrt_softplus: the input's gradient is the output's times the derivative)",
    statement=("The backward maps as executed: `Ops.softplusVjp` (ATen's softplus_backward: dy above 20, else "
               "dy z / (z + 1), z = e^x) and `Ops.sqrtSoftplusVjp` (torch autograd of sqrt_softplus: sqrt's "
               "dy / (2 sqrt_softplus x), then softplusVjp). Off the threshold (x != 20) each is the executed op's "
               "derivative times dy (HasDerivAt); |softplusVjp dy x| <= |dy| and |sqrtSoftplusVjp dy x| <= |dy| / 2 "
               "(on the log1p branch softplus x >= sigmoid x, above 20 1 / (2 sqrt x) < 1/2). Hence "
               "ms(vjp) <= c^2 ms(dy) with c = 1, 1/2 for every dy and x. Deterministic. The rule's [g] is an upper "
               "bound, attained where the derivative is bounded below on the input's range (an O(1) input)."),
    terms=((("g", F(1)),),),
    lean_identity="""
(∀ x : ℝ, x ≠ 20 → HasDerivAt (fun t => Ops.softplus t) (Ops.softplusVjp 1 x) x ∧
    HasDerivAt (fun t => Ops.sqrtSoftplus t) (Ops.sqrtSoftplusVjp 1 x) x) ∧
  (∀ dy x : ℝ, |Ops.softplusVjp dy x| ≤ |dy| ∧ |Ops.sqrtSoftplusVjp dy x| ≤ |dy| / 2) ∧
  ∀ (n : ℕ) (dy x : Fin n → ℝ),
    Ops.meanSquare n (fun i => Ops.softplusVjp (dy i) (x i)) ≤ Ops.meanSquare n dy ∧
    Ops.meanSquare n (fun i => Ops.sqrtSoftplusVjp (dy i) (x i)) ≤ (1 / 2) ^ 2 * Ops.meanSquare n dy
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

CLAIMS = (ROUTE_NORMALIZER, ROUTE_FORWARD, ROUTE_BACKWARD_VALUES, ROUTE_WEIGHT_CHANGE, ROUTE_WEIGHTS_SPLIT,
          SPARSE_RMS, SELECTED_RMS, ROUTER_SOURCE_ACTION, SPARSE_ALIGNED_SUM, ROUTED_EFFECTIVE_POSITIONS,
          ROUTED_POSITION_MEAN, ACT_SOFTPLUS_FORWARD, ACT_SOFTPLUS_LIPSCHITZ, ACT_SOFTPLUS_BACKWARD)

EXTRA_THEOREMS: tuple[str, ...] = ()

# the attainment bookkeeping of the terms the grouped / route rules and the softplus activations return
# (`positivity.ATTAINS`, merged by `claims/__init__.py`)
_LIPSCHITZ = ("upper_only: Lipschitz bound (softplus: where no entry straddles its threshold, stated); attained where "
              "the derivative is bounded below on the input's range")
_DERIVATIVE = "upper_only: derivative bound; attained where the derivative is bounded below on the input's range"
_SPARSE_GROWN = ("upper_only: grown part acting on a gradient supported on the routed members: the aligned sum over "
                 "the active members (sparse_aligned_sum, attained by equal entries) is a training statement "
                 "(stated: aligned members)")
_ROUTE_ALIGNED = ("upper_only: the k selected members' coherent changes (shared channel), inherited changes and, in "
                  "training, the weights' change read aligned (activation_alignment aligned): an upper bound")
_ROUTE_WEIGHTS = ("upper_only: the weights' part along the output gradient at the init reading, D^-1/2 of a member's "
                  "term: attained up to constants by the router's own per-position descent step (route_weights_split's "
                  "Gaussian moments); a router update summed over positions is read through the same exponent, "
                  "stated (`summed router update`; a toy layer measures it far below: findings 2026-10-31)")
_SOURCED = ("exact: given declared router sources whose occupied rank J grows slower than the fan-in n (the source "
            "term's constant is in [(n - J + 1) / n, 1]); with J growing like n that is [1 / n, 1]: an upper bound")
_SOURCED_GROWN = ("upper_only: the grown part's accumulated flat updates on an input change, whose sources are the "
                  "declared ones only while the input stays their function: a training statement")
_TIES = "upper_only: product terms of a change can cancel (ties)"
_POSITIONS = ("upper_only: routed_effective_positions proves the selected-position count M's law. The gains that use "
              "it read routed sign coherence for P_eff = Theta(M) or routed position alignment for M/P.")
_OWN = "exact: given uncorrelated members' own changes"
ATTAINS_ENTRIES: dict[tuple[str, str, str, int, str], str] = {
    # ----- act: softplus, sqrt_softplus -----
    **{("act", "forward", "act_softplus_forward", 0, f"{fn}: 1"): "lower: act_softplus_forward"
       for fn in ("softplus", "sqrt_softplus")},
    **{("act", "delta", "act_softplus_lipschitz", 0, f"{fn}: dx0"): _LIPSCHITZ for fn in ("softplus", "sqrt_softplus")},
    **{("act", "backward", "act_softplus_backward", 0, f"{fn}: in0: g"): _DERIVATIVE
       for fn in ("softplus", "sqrt_softplus")},
    # ----- linear: a routed fan-out (the router) -----
    ("linear", "backward", "aligned_update_action", 0, "in0: factor+g+gain+grown"): _SPARSE_GROWN,
    ("linear", "backward", "sparse_aligned_sum", 0, "in0: factor+g+gain+grown"): _SPARSE_GROWN,
    # a flat update on the router's rows under declared sources (`linear._sourced`): two-sided for the update on its
    # input, a bound for the grown part
    **{("linear", "delta", "router_source_action", term, "factor+gain+mu+x0"): _SOURCED for term in (0, 1)},
    **{("linear", direction, "router_source_action", term, role): _SOURCED_GROWN for term in (0, 1)
       for direction, role in (("forward", "factor+gain+grown+x0"), ("delta", "dx0+factor+gain+grown"),
                               ("delta", "emit prop_grown: dx0+factor+gain+grown"),
                               ("delta", "emit shared: dx0+factor+gain+grown"))},
    # the positions a member's update sums over (a factor of its update terms)
    **{("linear", "delta", "routed_effective_positions", term, role): _POSITIONS for term in (0, 1)
       for role in ("dx0+factor+gain+grown", "emit prop_grown: dx0+factor+gain+grown",
                    "emit shared: dx0+factor+gain+grown", "factor+gain+mu+x0")},
    **{("linear", "forward", "routed_effective_positions", term, "factor+gain+grown+x0"): _POSITIONS
       for term in (0, 1)},
    # ----- grouped: per member the linear map's terms (copied below); its own member sum -----
    ("grouped", "backward", "aligned_update_action", 0, "in0: factor+g+gain+grown"): _SPARSE_GROWN,
    ("grouped", "backward", "sparse_aligned_sum", 0, "in0: factor+g+gain+grown"): _SPARSE_GROWN,
    **{("grouped", "backward", "routed_effective_positions", term, "in0: factor+g+gain+grown"): _POSITIONS
       for term in (0, 1)},
    **{("grouped", "forward", "routed_effective_positions", term, "factor+gain+grown+x0"): _POSITIONS
       for term in (0, 1)},
    **{("grouped", "delta", "routed_effective_positions", term, role): _POSITIONS for term in (0, 1)
       for role in ("dx0+factor+gain+grown", "emit prop_grown: dx0+factor+gain+grown",
                    "emit shared: dx0+factor+gain+grown", "factor+gain+mu+x0")},
    # ----- route -----
    ("route", "forward", "route_forward", 0, "factor+x1"): "exact",
    ("route", "forward", "route_forward", 0, "factor+x0+x1"): "exact",
    # the members' own changes (local channel)
    **{("route", "delta", "route_forward", 0, role): _OWN for role in ("dx1+factor", "dx1+factor+x0")},
    ("route", "backward", "route_backward_values", 0, "in1: factor+g"): "exact",
    ("route", "backward", "equicorrelated_sum", 0, "in0: factor+g+gain-x0+x1"):
        "upper_only: the coherent term needs g aligned with the members' deviations v_e - u (training alignment)",
    ("route", "backward", "equicorrelated_sum", 1, "in0: factor+g+gain-x0+x1"):
        ("upper_only: |v_e - u| is bounded by the values' scale, not below: with k = 1 the normalised weight is 1 and "
         "the score's gradient exactly 0"),
    ("route", "backward", "sparse_rms", 0, "in0: factor+g+gain-x0+x1"):
        "upper_only: the selected member's term c <g, v_e - u> / S is an upper bound (see equicorrelated_sum)",
    **{("route", "delta", "equicorrelated_sum", 0, role): _ROUTE_ALIGNED
       for role in ("dx0+dx1+factor+gain-x0", "dx0+factor+gain-x0+x1", "dx1+factor+gain")},
    **{("route", "delta", "route_weights_split", i, role): _ROUTE_WEIGHTS if i == 0 else _TIES
       for i in (0, 1) for role in ("dx0+factor-x0+x1", "dx0+factor+x1")},
    # the members' own term and the weights' rest share their graph part, so each is also listed under the other claim
    **{("route", "delta", "equicorrelated_sum", 1, role): _TIES
       for role in ("dx0+dx1+factor+gain-x0", "dx0+factor+gain-x0+x1", "dx1+factor+gain")},
    # the summands: the product's change (mul_delta: the weights' change on the values, the weights on the values'
    # change, both changes), the weights' change itself an upper bound (route_weight_change: the deviation v - u is at
    # most the values' scale)
    **{("route", "delta", "mul_delta", term, role): _TIES for term, roles in (
        (0, ("dx0+factor+gain-x0+x1", "dx0+factor+gain+x1")), (1, ("dx1+factor+gain", "dx1+factor+gain+x0")),
        (2, ("dx0+dx1+factor+gain-x0", "dx0+dx1+factor+gain"))) for role in roles},
    **{("route", "delta", "route_weight_change", 0, role):
       "upper_only: the weights' change times the members' deviation from the mean, at most the values' scale"
       for role in ("dx0+factor+gain-x0+x1", "dx0+dx1+factor+gain-x0")},
    # the normaliser S (a factor of every normalised weight's term), two-sided for positive scores
    **{("route", direction, "route_normalizer", 0, role): "lower: route_normalizer" for direction, role in (
        ("forward", "factor+x1"), ("backward", "in0: factor+g+gain-x0+x1"), ("backward", "in1: factor+g"),
        ("delta", "dx0+dx1+factor+gain-x0"), ("delta", "dx0+factor+gain-x0+x1"), ("delta", "dx0+factor-x0+x1"),
        ("delta", "dx1+factor"), ("delta", "dx1+factor+gain"))},
    ("route", "backward", "route_weight_change", 0, "in0: factor+g+gain-x0+x1"):
        "upper_only: the score gradient c <g, v_e - u> / S: |v_e - u| is at most the values' scale, not below",
    **{("route", "delta", "mul_delta", 0, role): _TIES for role in ("dx0+factor+x1", "dx0+factor-x0+x1")},
    ("route", "delta", "route_weight_change", 0, "dx0+factor-x0+x1"):
        "upper_only: the weights' change times the members' deviation from the mean, at most the values' scale",
    # unnormalised weights (the score itself): the same terms without the normaliser's -x0
    ("route", "backward", "route_backward_values", 0, "in1: factor+g+x0"): "exact",
    ("route", "backward", "equicorrelated_sum", 0, "in0: factor+g+gain+x1"):
        "upper_only: the coherent term needs g aligned with the members' deviations v_e - u (training alignment)",
    ("route", "backward", "equicorrelated_sum", 1, "in0: factor+g+gain+x1"):
        "upper_only: |v_e - u| is bounded by the values' scale, not below (v_e = u cancels it)",
    ("route", "backward", "sparse_rms", 0, "in0: factor+g+gain+x1"):
        "upper_only: the selected member's term c <g, v_e - u> is an upper bound (v_e = u cancels it)",
    **{("route", "delta", "equicorrelated_sum", 0, role): _ROUTE_ALIGNED
       for role in ("dx0+dx1+factor+gain", "dx0+factor+gain+x1", "dx1+factor+gain+x0")},
    **{("route", "delta", "equicorrelated_sum", 1, role): _TIES
       for role in ("dx0+dx1+factor+gain", "dx0+factor+gain+x1", "dx1+factor+gain+x0")},
}


def _grouped_entries() -> dict:
    """The grouped map's per-member terms are the linear map's: the same keys under the grouped kind."""
    from .positivity import ATTAINS, GROUPED_EMITTED
    keys = [("forward", "linear_init_forward", 0, "factor+sigma+x0"), ("param_activation", "passthrough", 0, "factor+x0"),
            ("backward", "linear_backward_random", 0, "in0: factor+g+sigma"),
            ("backward", "linear_backward_aligned", 0, "in0: factor+g+grown")]
    keys += [("backward", c, i, "in0: factor+g+gain+grown") for c, i in (
        ("equicorrelated_sum", 0), ("equicorrelated_sum", 1), ("flat_update_action", 0),
        ("independent_update_action", 0), ("sign_update_coherence", 0), ("sign_update_coherence", 1))]
    updates = (("aligned_update_action", 0), ("equicorrelated_sum", 0), ("flat_update_action", 0),
               ("independent_update_action", 0), ("sign_update_coherence", 0), ("sign_update_coherence", 1))
    for role in ("dx0+factor+gain+grown", "emit prop_grown: dx0+factor+gain+grown", "factor+gain+mu+x0"):
        keys += [("delta", c, i, role) for c, i in updates]
    # a zero-init member's forward is its grown part alone
    keys += [("forward", c, i, "factor+gain+grown+x0") for c, i in updates + (("linear_zero_init_grown", 0),)]
    keys += [key[1:] for key in ATTAINS if key[0] == "linear" and key[2] == "selected_rms"]
    for role in ("dx0+factor+gain+sigma", "emit local: dx0+factor+gain+sigma"):
        keys += [("delta", c, i, role) for c, i in (("linear_init_forward", 0), ("propagation_split", 0),
                                                     ("propagation_split", 1))]
    emitted = {("grouped", "delta", c, i, role): ATTAINS[("linear", "delta", c, i, role.split(": ", 1)[1])]
               for role, terms in GROUPED_EMITTED.items() for c, i in terms}
    return {("grouped", *key): ATTAINS[("linear", *key)] for key in keys} | emitted


ATTAINS_ENTRIES.update(_grouped_entries())
_BUILT = "upper_only: selected rows need not overlap the gradient that built the input change"
ATTAINS_ENTRIES.update({(kind, "delta", "selected_rms", 0, role): _BUILT for kind in ("linear", "grouped")
                        for role in ("dx0+factor+gain+sigma", "emit shared: dx0+factor+gain+sigma",
                                     "emit prop: dx0+factor+gain+sigma")})
# The selected-step factors appear in the same forward and delta roles as the routed position count.
_SELECTED_STEP_ENTRIES = {
    (kind, direction, source, 0, role): attainment
    for kind, direction, count, i, role in ATTAINS_ENTRIES
    if count == "routed_effective_positions" and i == 0 and direction in ("forward", "delta")
    for source, attainment in (("sparse_rms", "exact"),
                               ("routed_position_mean", "exact: given routed position alignment"))
}
if _overlap := _SELECTED_STEP_ENTRIES.keys() & ATTAINS_ENTRIES.keys():
    raise RuntimeError(f"routing: duplicate attainment entries {sorted(_overlap)}")
ATTAINS_ENTRIES.update(_SELECTED_STEP_ENTRIES)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
