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
`formal/TensorEngine/Proofs/Routing.lean`; Mathlib statements (softplus is written out as `Real.log (1 + Real.exp z)`),
except that `route_flip` conjoins the RouteFlips claims on the executed `Ops.route`."""
from __future__ import annotations

from ..assumptions import ALIGNED_MEMBERS, ROUTE_MARGIN, ROUTER_OWN_DESCENT
from .core import F, Claim, PROBABILITY, claim_exports

AREA = "Routing"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.Generated.RouteFlips")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

ROUTE_NORMALIZER = Claim(
    name="route_normalizer",
    used_by=("the route primitive (normalize=True): the normaliser S = sum of the selected scores, whose scale the "
             "rules read as top + score, and the weights w_e = s_e / S, read as score - S = -top"),
    statement=("k selected scores s_j in [a, b] with 0 < a (positive router scores, e.g. a sigmoid or "
               "sqrt(softplus) of O(1) logits): the normaliser S = sum_j s_j lies in [k a, k b]; the normalised "
               "weights w_j = s_j / S sum to 1 exactly, so c w sums to the route scale c exactly, and each lies in "
               "[a / (k b), b / (k a)]. Deterministic. Exponent reading with k = N^top and the scores of scale N^score "
               "at a fixed ratio b / a (spread routing weights, stated by the route primitive): S has scale "
               "top + score, so each weight has scale score - (top + score) = -top."),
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
             "`route.UNCORRELATED_MEMBERS`, not derived)"),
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
               "(u = the mean, normalised weights at spread routing's uniform 1/k) with one rate c: along g^ "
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

ROUTE_FLIP = Claim(
    name="route_flip",
    used_by=("the route primitive's change: the part a re-selection adds over a step (the flip term), beside the "
             "change at the selection held"),
    statement=("A step moves the scores s to s' = s + u and the members' outputs F to F'; A, B are the selections "
               "before and after, H the change at A held and J = R_B(s', F') - R_A(s', F') the flip part (p22 Lemma "
               "1). Proved here: unnormalised weights give J = sum_{B \\ A} s' F' - sum_{A \\ B} s' F', the swapped "
               "members' weighted outputs; and for any selection map S locally constant off a set K (p22 Theorem "
               "16), S(s + u) != S(s) forces dist(s, K) <= |u| (the segment from s to s + u meets K), so P(flip) <= "
               "P(dist(s, K) <= r) + P(|u| > r) for every r. Its top-k instance: the executed selection "
               "(`Ops.routeSel` on exp s, k <= N) is locally constant off K = the cutoff ties (some top-k set of s "
               "ties an unselected score), so a flip forces dist(s, K) <= |u|_inf. Proved on the executed "
               "normalised top-k route (`Ops.route`, exp scores), and conjoined here, in `route_change_split` (dy = "
               "H + J exactly, |J| <= D times the entering gate mass, 0 if A = B), `route_flip_probability` (a flip "
               "forces the cutoff gap below twice the step's max, the margin form; P(flip) bracketed under an assumed power law of the gap) and `route_flip_rms` (J vanishes off the flip "
               "event, so its RMS is within [jlo, jhi] sqrt P(flip) when its size on the event is within [jlo, "
               "jhi]). Exponent reading: jump + excess / 2, the jump the routed sum over the swapped members "
               "(route_forward's when all k swap, adding as sqrt of their count: `uncorrelated selected members`), "
               "the excess min(0, step - gap) the log of the swapped fraction (`route margin`). Stated, not proved: "
               "the margin's law (the exponent beta = 1 for Gaussian scores), the crossing, the members' contrast "
               "and the sqrt sum."),
    terms=((("jump", F(1)), ("excess", F(1, 2))),),
    regime=ROUTE_MARGIN,
    lean_identity="""(
∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (n : ℕ) (A B : Finset (Fin n)) (s : Fin n → ℝ)
    (F : Fin n → E),
  (∑ e ∈ B, s e • F e) - ∑ e ∈ A, s e • F e
    = (∑ e ∈ B \\ A, s e • F e) - ∑ e ∈ A \\ B, s e • F e) ∧
(∀ {X ι : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] (S : X → ι) (K : Set X),
  (∀ x ∉ K, ∀ᶠ y in nhds x, S y = S x) →
  ∀ x u, S (x + u) ≠ S x → Metric.infDist x K ≤ ‖u‖) ∧
(∀ {Ω X ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [NormedAddCommGroup X] [NormedSpace ℝ X]
    (S : X → ι) (K : Set X) (x u : Ω → X) (r : ℝ),
  (∀ y ∉ K, ∀ᶠ z in nhds y, S z = S y) →
  μ {ω | S (x ω + u ω) ≠ S (x ω)} ≤ μ {ω | Metric.infDist (x ω) K ≤ r} + μ {ω | r < ‖u ω‖}) ∧
(∀ (N k : ℕ), k ≤ N →
  let S := fun t : Fin N → ℝ => Ops.routeSel (fun e => Real.exp (t e)) k none
  let K := {t : Fin N → ℝ | ∃ A, RouteFlips.TopK k A t ∧ ∃ i ∈ A, ∃ j ∉ A, t j = t i}
  (∀ t ∉ K, ∀ᶠ y in nhds t, S y = S t) ∧ ∀ s u, S (s + u) ≠ S s → Metric.infDist s K ≤ ‖u‖) ∧
route_change_split_identity.{0, 0, 0, 0, 0, 0, 0} ∧ route_flip_rms_identity.{0, 0, 0, 0, 0} ∧
  route_flip_probability_identity.{0, 0}
""",
    lean_scaling="""
∀ (N j x : ℝ), 0 < N → (N ^ j) ^ 2 * N ^ x = (N ^ ({c0_jump} * j + {c0_excess} * x)) ^ 2
""",
)

SPARSE_RMS = Claim(
    name="sparse_rms",
    used_by=("the route primitive's backward to the scores (nonzero for the k selected of the N members) and the "
             "grouped primitive's broadcast backward (the RMS over the active members of a gradient that vanishes on "
             "the others)"),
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
    used_by=("the linear and grouped primitives' sign-update gains (`rules.update_gains`, P_eff) for a parameter whose "
             "output gradient a route supports on its selected positions (`route.refresh_routed_support`); a top-k key "
             "mask's queries per selected key (`Graph.keymask`)"),
    statement=("A member's parameter gradient sums over the positions that select it. Given one selected position, "
               "each of the n other positions selects it independently with probability q = k / N (balanced exposure "
               "with selections independent across positions, a stated assumption): the count is "
               "M = 1 + sum_i B_i with B_i in {0, 1}, E B_i = q, pairwise independent. Exactly E M = 1 + n q and "
               "Var M = n q (1 - q) <= E M, so M concentrates at its mean as the mean grows; deterministically "
               "max(1, (n + 1) q) <= 1 + n q <= 2 max(1, (n + 1) q) for q in [0, 1]. The selected summands' sizes "
               "differ by bounded factors (spread routing weights, stated by the route primitive; the position-wise "
               "Jacobians between the route and the parameter are those of the dense sign rule), so the sign update's "
               "coherence c^2 / (c^2 + v) is Theta(1 / M): P_eff = Theta(M) (this step is stated, not proved; Lean "
               "proves the count's mean, variance and bounds). Exponent reading along a scaling base s with P = "
               "s^positions, k = s^top, N = s^members: max(0, positions + top - members)."),
    terms=((), (("positions", F(1)), ("top", F(1)), ("members", F(-1)))),
    counts=("positions", "top", "members"),
    terms_kind="identity",
    power=1,                            # M = 1 + n q, a count: its terms add linearly
    lean_identity="(" + PROBABILITY + """
  (n : ℕ) (q : ℝ) (B : Fin n → Ω → ℝ),
  (∀ i, Measurable (B i)) → (∀ i ω, B i ω = 0 ∨ B i ω = 1) → (∀ i, ∫ ω, B i ω = q) →
  Pairwise (fun i j => IndepFun (B i) (B j)) →
  ∫ ω, (1 + ∑ i, B i ω) = 1 + n * q ∧ variance (fun ω => 1 + ∑ i, B i ω) volume = n * (q - q ^ 2)) ∧
(∀ (n : ℕ) (q : ℝ), 0 ≤ q → q ≤ 1 →
  max 1 (((n : ℝ) + 1) * q) ≤ 1 + n * q ∧ 1 + n * q ≤ 2 * max 1 (((n : ℝ) + 1) * q))
""",
    lean_scaling="""
∀ (N π κ ν : ℝ), 0 < N →
  max 1 (N ^ π * (N ^ κ / N ^ ν)) = max (N ^ (0 : ℝ)) (N ^ ({c1_positions} * π + {c1_top} * κ + {c1_members} * ν))
""",
)

# ----- router scores: softplus and sqrt(softplus) ------------------------------------------------------------------

ACT_SOFTPLUS_FORWARD = Claim(
    name="act_softplus_forward",
    used_by="rules.forward (act: softplus, sqrt_softplus)",
    statement=("softplus as executed (`Ops.softplus`, torch's threshold 20: z above 20, else log(1 + e^z)) and "
               "sqrt_softplus z = sqrt(softplus z) (`Ops.sqrtSoftplus`). Per entry: "
               "softplus z > 0 and log(1 + e^-|z|) <= softplus z <= log(1 + e^|z|). Hence for a vector of n > 0 "
               "entries bounded by R: log(1 + e^-R)^2 <= ms(softplus x) <= log(1 + e^R)^2 and "
               "log(1 + e^-R) <= ms(sqrt_softplus x) <= log(1 + e^R). For an O(1) input (the rule requires it: "
               "softplus grows like a large input) the output's scale is O(1) (exponent 0); like the sigmoid's it "
               "does not shrink with a small input: softplus 0 = log 2. Deterministic."),
    terms=((),),
    lean_identity="""
(∀ z : ℝ, 0 < (if 20 < z then z else Real.log (1 + Real.exp z)) ∧
    Real.log (1 + Real.exp (-|z|)) ≤ (if 20 < z then z else Real.log (1 + Real.exp z)) ∧ (if 20 < z then z else Real.log (1 + Real.exp z)) ≤ Real.log (1 + Real.exp |z|)) ∧
  ∀ (n : ℕ) (R : ℝ) (x : Fin n → ℝ), 0 < n → (∀ i, |x i| ≤ R) →
    Real.log (1 + Real.exp (-R)) ^ 2 ≤ (∑ i, (if 20 < x i then x i else Real.log (1 + Real.exp (x i))) ^ 2) / n ∧
    (∑ i, (if 20 < x i then x i else Real.log (1 + Real.exp (x i))) ^ 2) / n ≤ Real.log (1 + Real.exp R) ^ 2 ∧
    Real.log (1 + Real.exp (-R)) ≤ (∑ i, Real.sqrt (if 20 < x i then x i else Real.log (1 + Real.exp (x i))) ^ 2) / n ∧
    (∑ i, Real.sqrt (if 20 < x i then x i else Real.log (1 + Real.exp (x i))) ^ 2) / n ≤ Real.log (1 + Real.exp R)
""",
    lean_scaling="""
∀ (N : ℝ), 0 < N → (N ^ (0 : ℝ)) ^ 2 = 1
""",
)

ACT_SOFTPLUS_LIPSCHITZ = Claim(
    name="act_softplus_lipschitz",
    used_by="rules.delta (act: softplus, sqrt_softplus: the output's change is bounded by the input's)",
    statement=("softplus is 1-Lipschitz (its derivative is the sigmoid, in (0, 1)) and sqrt_softplus is "
               "1/2-Lipschitz (its derivative sigmoid z / (2 sqrt(softplus z)) is at most sqrt(sigmoid z) / 2 <= 1/2, "
               "because softplus z >= sigmoid z: log(1 + u) >= u / (1 + u)). Hence for every x and change d: "
               "sum_i (softplus(x_i + d_i) - softplus x_i)^2 <= sum_i d_i^2 and the same with (1/2)^2 for "
               "sqrt_softplus. Deterministic. The delta rule's [dx] is an upper bound, attained where the derivative "
               "is bounded below on the input's range (an O(1) input)."),
    terms=((("dx", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (x d : Fin n → ℝ),
  ∑ i, (Real.log (1 + Real.exp (x i + d i)) - Real.log (1 + Real.exp (x i))) ^ 2 ≤ ∑ i, d i ^ 2 ∧
  ∑ i, (Real.sqrt (Real.log (1 + Real.exp (x i + d i))) - Real.sqrt (Real.log (1 + Real.exp (x i)))) ^ 2
    ≤ (1 / 2) ^ 2 * ∑ i, d i ^ 2
""",
    lean_scaling="""
∀ (N δ : ℝ), 0 < N → (N ^ δ) ^ 2 = (N ^ ({c0_dx} * δ)) ^ 2
""",
)

ACT_SOFTPLUS_BACKWARD = Claim(
    name="act_softplus_backward",
    used_by="rules.backward (act: softplus, sqrt_softplus: the input's gradient is the output's times the derivative)",
    statement=("The derivatives as executed: softplus' z = 1 / (1 + e^-z) in (0, 1] and sqrt_softplus' z = "
               "softplus' z / (2 sqrt(softplus z)) in (0, 1/2] (HasDerivAt). So the backward map dy -> dy f'(x) obeys "
               "sum_i (dy_i f'(x_i))^2 <= c^2 sum_i dy_i^2 with c = 1, 1/2. Deterministic. The rule's [g] is an "
               "upper bound, attained where f' is bounded below on the input's range (an O(1) input)."),
    terms=((("g", F(1)),),),
    lean_identity="""
(∀ z : ℝ, HasDerivAt (fun t => Real.log (1 + Real.exp t)) (1 / (1 + Real.exp (-z))) z ∧
    0 < 1 / (1 + Real.exp (-z)) ∧ 1 / (1 + Real.exp (-z)) ≤ 1) ∧
  (∀ z : ℝ, HasDerivAt (fun t => Real.sqrt (Real.log (1 + Real.exp t)))
      (1 / (1 + Real.exp (-z)) / (2 * Real.sqrt (Real.log (1 + Real.exp z)))) z ∧
    0 < 1 / (1 + Real.exp (-z)) / (2 * Real.sqrt (Real.log (1 + Real.exp z))) ∧
    1 / (1 + Real.exp (-z)) / (2 * Real.sqrt (Real.log (1 + Real.exp z))) ≤ 1 / 2) ∧
  ∀ (n : ℕ) (dy x : Fin n → ℝ),
    ∑ i, (dy i * (1 / (1 + Real.exp (-x i)))) ^ 2 ≤ ∑ i, dy i ^ 2 ∧
    ∑ i, (dy i * (1 / (1 + Real.exp (-x i)) / (2 * Real.sqrt (Real.log (1 + Real.exp (x i)))))) ^ 2
      ≤ (1 / 2) ^ 2 * ∑ i, dy i ^ 2
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N → (N ^ γ) ^ 2 = (N ^ ({c0_g} * γ)) ^ 2
""",
)

CLAIMS = (ROUTE_NORMALIZER, ROUTE_FORWARD, ROUTE_BACKWARD_VALUES, ROUTE_WEIGHT_CHANGE, ROUTE_WEIGHTS_SPLIT, ROUTE_FLIP,
          SPARSE_RMS, SPARSE_ALIGNED_SUM, ROUTED_EFFECTIVE_POSITIONS,
          ACT_SOFTPLUS_FORWARD, ACT_SOFTPLUS_LIPSCHITZ, ACT_SOFTPLUS_BACKWARD)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("RoutingProofs.Flip.boundary_witness",)

# the attainment bookkeeping of the terms the grouped / route rules and the softplus activations return
# (`positivity.ATTAINS`, merged by `claims/__init__.py`)
_LIPSCHITZ = "upper_only: Lipschitz bound; attained where the derivative is bounded below on the input's range"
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
_TIES = "upper_only: product terms of a change can cancel (ties)"
_OWN = "exact: given uncorrelated members' own changes"
_FLIP = "exact: given route crossing; expert contrast"
ATTAINS_ENTRIES: dict[tuple[str, str, str, int, str], str] = {
    # ----- act: softplus, sqrt_softplus -----
    **{("act", "forward", "act_softplus_forward", 0, f"{fn}: 1"): "lower: act_softplus_forward"
       for fn in ("softplus", "sqrt_softplus")},
    **{("act", "delta", "act_softplus_lipschitz", 0, f"{fn}: dx0"): _LIPSCHITZ for fn in ("softplus", "sqrt_softplus")},
    **{("act", "backward", "act_softplus_backward", 0, f"{fn}: in0: g"): _DERIVATIVE
       for fn in ("softplus", "sqrt_softplus")},
    # ----- linear: a routed fan-out (the router) -----
    ("linear", "backward", "aligned_update_action", 0, "in0: factor+g+gain+grown"): _SPARSE_GROWN,
    # ----- grouped: per member the linear map's terms (copied below); its own member sum -----
    ("grouped", "backward", "aligned_update_action", 0, "in0: factor+g+gain+grown"): _SPARSE_GROWN,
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
    **{("route", "delta", "route_weights_split", 1, role): _OWN for role in ("dx1+factor", "dx1+factor+x0")},
    **{("route", "delta", "route_forward", 0, role): _TIES for role in ("dx0+factor-x0+x1", "dx0+factor+x1")},
    **{("route", "delta", "equicorrelated_sum", 1, role): _TIES
       for role in ("dx0+dx1+factor+gain-x0", "dx0+factor+gain-x0+x1", "dx1+factor+gain")},
    # a re-selection (operand 2: the ranking tensor): unsaturated, saturated at the routed sum (its jump, read through
    # route_forward), and the held terms that share a graph part with it
    **{("route", "delta", "route_flip", 0, role): _FLIP
       for role in ("1/2*dx2+factor+x0+x1-1/2*x2", "1/2*dx2+factor+x1-1/2*x2", "factor+x0+x1", "factor+x1",
                    "dx0+factor+x1", "dx0+factor-x0+x1", "dx1+factor", "dx1+factor+x0")},
    **{("route", "delta", "route_forward", 0, role): _FLIP for role in ("factor+x0+x1", "factor+x1")},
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
        ("equicorrelated_sum", 0), ("flat_update_action", 0), ("independent_update_action", 0),
        ("sign_update_coherence", 0), ("sign_update_coherence", 1))]
    updates = (("aligned_update_action", 0), ("equicorrelated_sum", 0), ("flat_update_action", 0),
               ("independent_update_action", 0), ("sign_update_coherence", 0), ("sign_update_coherence", 1))
    for role in ("dx0+factor+gain+grown", "emit prop_grown: dx0+factor+gain+grown", "factor+gain+mu+x0"):
        keys += [("delta", c, i, role) for c, i in updates]
    for role in ("dx0+factor+gain+sigma", "emit local: dx0+factor+gain+sigma"):
        keys += [("delta", c, i, role) for c, i in (("linear_init_forward", 0), ("propagation_split", 0),
                                                     ("propagation_split", 1))]
    emitted = {("grouped", "delta", c, i, role): ATTAINS[("linear", "delta", c, i, role.split(": ", 1)[1])]
               for role, terms in GROUPED_EMITTED.items() for c, i in terms}
    return {("grouped", *key): ATTAINS[("linear", *key)] for key in keys} | emitted


ATTAINS_ENTRIES.update(_grouped_entries())

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
