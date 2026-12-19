"""The release gates' finite-sample levels, as the gates compute them: gate 1a.1's two-cone lack-of-fit test
(`experiments/release/coord.lack_of_fit`, p37 Theorem 9) and gate 2.1's drift bounds (`experiments/verdicts.
optimum_drift`, p38). Each level rests on a distributional law taken as a hypothesis (`assumptions.GAUSSIAN_GATE_SEEDS`,
`assumptions.GAUSSIAN_DRIFT_SEEDS`). What is proved is the rejection's form as the code composes it, given that law and
the coverage of each computed bound as hypotheses; those computations are Python only: `exact_hotelling`'s exact
annihilator B' and interval T² enclosure, `polar_support`'s branch and bound, gate 2.1's t / sign interval cuts, and the
quantiles certified by `experiments.quantiles`.

Lean: statements generated into `formal/TensorEngine/Generated/GateLevel.lean`; proofs in
`formal/TensorEngine/Proofs/GateLevel/*.lean` (collected in `Proofs/GateLevel.lean`)."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY, claim_exports
from ..assumptions import GAUSSIAN_DRIFT_SEEDS, GAUSSIAN_GATE_SEEDS

AREA = "GateLevel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Notation", "Mathlib.Probability.Independence.Basic")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Matrix")

TWO_CONE_LEVEL = Claim(
    name="two_cone_level",
    used_by=("gate 1a.1's mixed-row rejections, `lack_of_fit` and `decay_exclusion` in experiments/release/coord.py "
             "(both signs certified by `certified_distance` above `certified_threshold`)"),
    statement=("A certified two-cone rejection has level at most eta. z: the seeds' mean coordinates, S their sample "
               "covariance (symmetric) with inverse Sinv (symmetric, positive semidefinite), K a cone holding the "
               "true mean mu (the PATH_MIX family). The gate rejects only when, for each sign sigma, some w polar to K "
               "(w.k <= 0 on K) has w.(sigma z) > 0 and n (w.(sigma z))^2 / (w' S w) > thr (Mahalanobis "
               "Cauchy-Schwarz: then n d^2(sigma z, K) > thr), with thr at least the Hotelling quantile q. As K and -K "
               "hold the line through mu, the rejection forces n inf_t (z - t mu)' Sinv (z - t mu) > q (p37 (27)-(28)); "
               "given that statistic's law (its tail above q at most eta: the central T^2(p, n-1) law for Gaussian "
               "seeds, `assumptions.GAUSSIAN_GATE_SEEDS`), the rejection's probability is at most eta."),
    terms=(),
    lean_identity=PROBABILITY + """
  (d : ℕ) (n thr q η : ℝ) (K : Set (Fin d → ℝ)) (μ : Fin d → ℝ) (z : Ω → Fin d → ℝ)
  (S Sinv : Ω → Matrix (Fin d) (Fin d) ℝ),
  0 ≤ n → q ≤ thr → μ ∈ K → ∀ (hd_cone_scaling : ∀ k ∈ K, ∀ t : ℝ, 0 ≤ t → t • k ∈ K),
  (∀ ω, (S ω).IsSymm) → (∀ ω, (Sinv ω).IsSymm) → (∀ ω (v : Fin d → ℝ), 0 ≤ v ⬝ᵥ (Sinv ω *ᵥ v)) →
  (∀ ω, S ω * Sinv ω = 1) →
  ∀ (hp_gaussian_gate_seeds : volume {ω | q < n * ⨅ t : ℝ, (z ω - t • μ) ⬝ᵥ (Sinv ω *ᵥ (z ω - t • μ))} ≤ ENNReal.ofReal η),
  volume {ω | ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ w : Fin d → ℝ, (∀ k ∈ K, w ⬝ᵥ k ≤ 0) ∧ 0 < w ⬝ᵥ (σ • z ω) ∧
      thr < n * (w ⬝ᵥ (σ • z ω)) ^ 2 / (w ⬝ᵥ (S ω *ᵥ w))} ≤ ENNReal.ofReal η
""",
    rests=(GAUSSIAN_GATE_SEEDS,),
)

POLAR_SHIFT = Claim(
    name="polar_shift",
    used_by="`polar_direction` in experiments/release/coord.py (the certificate's polar direction)",
    statement=("Lowering the last coordinate makes a direction polar to the cone of the law's atoms: if every "
               "generator g has c.g <= s g_last (s: the bound on c.f / f_W over the atoms from `family_slopes`), "
               "then (c - s e_last).k <= 0 for every k in the cone they span."),
    terms=(),
    lean_identity="""
∀ (W : ℕ) (c : Fin W → ℝ) (s : ℝ) (G : Set (Fin W → ℝ)) (last : Fin W),
  (∀ g ∈ G, c ⬝ᵥ g ≤ s * g last) →
  ∀ k (hd_cone_member : k ∈ PointedCone.hull ℝ G), (c - s • Pi.single last 1) ⬝ᵥ k ≤ 0
""",
)

CERTIFIED_DISTANCE = Claim(
    name="certified_distance_formula",
    used_by="`certified_distance` in experiments/release/coord.py (its per-seed formula)",
    statement=("`certified_distance`'s per-seed formula is the Cauchy-Schwarz bound of `two_cone_level`: for seeds Z_s "
               "(m >= 2) and x_s = w.Z_s, total = sum x_s, spread = sum x_s^2 - total^2 / m, total^2 (m - 1) / (m^2 "
               "spread) = (w.zbar)^2 / (w' S w), zbar the seeds' mean and S their sample covariance (ddof 1)."),
    terms=(),
    lean_identity="""
∀ (m d : ℕ) (Z : Fin m → Fin d → ℝ) (w : Fin d → ℝ) (hd_sample_covariance_size : 2 ≤ m),
  let zbar : Fin d → ℝ := fun j => (∑ s, Z s j) / m
  let S : Matrix (Fin d) (Fin d) ℝ := fun i j => (∑ s, (Z s i - zbar i) * (Z s j - zbar j)) / (m - 1)
  let total := ∑ s, w ⬝ᵥ Z s
  let spread := ∑ s, (w ⬝ᵥ Z s) ^ 2 - total ^ 2 / m
  total ^ 2 * (m - 1) / (m ^ 2 * spread) = (w ⬝ᵥ zbar) ^ 2 / (w ⬝ᵥ (S *ᵥ w))
""",
)

DRIFT_LEVEL = Claim(
    name="drift_level",
    used_by=("gate 2.1's bounds, `optimum_drift` and `argmin_reach` in experiments/verdicts.py (its shares "
             "`DRIFT_LEVELS` read slope, gap, sign and joint)"),
    statement=("Gate 2.1's one-sided bound on theta = sum_k a_k m*_k has level at most slope + gap + sign + joint (= "
               "LEVEL) under any divergence. Per width k with a_k != 0 (W' of them) reach_k toward sign(a_k) is the "
               "far end of the m no test cuts, each slope and gap test a t where every seed observes its support, "
               "else certified signs. t_k (s_k): below both m*_k and reach_k (in a_k's order) where a t (sign) test "
               "cuts m*_k, else the farther of them; a t cuts it with probability at most (slope + gap) / W' (on the "
               "latent complete data), a sign test at most sign / W' (`sign_reach_level`). Where neither cuts m*_k, "
               "reach_k is past it, so a_k reach_k >= min(a_k t_k, a_k s_k) always. The bound is `joint_reach` over "
               "the box from each width's opposite grid end to its reach, at least theta whenever every reach holds "
               "and the joint t (at joint) does not cut m*: the event J. Then the bound is below theta with "
               "probability at most the four shares' sum (each test's law: `assumptions.GAUSSIAN_DRIFT_SEEDS`; the t "
               "and sign cuts' interval computations are Python only). The other side is the same statement at -a."),
    terms=(),
    constants=(("slope", F(3, 500)), ("gap", F(3, 125)), ("sign", F(1, 200)), ("joint", F(3, 200))),
    lean_identity=PROBABILITY + """
  (W : ℕ) (a mstar : Fin W → ℝ) (t s reach : Ω → Fin W → ℝ) (bound : Ω → ℝ) (J : Set Ω),
  0 < (Finset.univ.filter fun k => a k ≠ 0).card →
  (∀ ω k, min (a k * t ω k) (a k * s ω k) ≤ a k * reach ω k) →
  (∀ ω, (∀ k, a k * mstar k ≤ a k * reach ω k) → ω ∉ J → ∑ k, a k * mstar k ≤ bound ω) →
  ∀ (hp_gaussian_drift_seeds : ∀ k, a k ≠ 0 → volume {ω | a k * t ω k < a k * mstar k}
    ≤ ENNReal.ofReal (({k_slope} + {k_gap}) / (Finset.univ.filter fun k => a k ≠ 0).card)),
  ∀ (hp_gaussian_drift_seeds : ∀ k, a k ≠ 0 → volume {ω | a k * s ω k < a k * mstar k}
    ≤ ENNReal.ofReal ({k_sign} / (Finset.univ.filter fun k => a k ≠ 0).card)),
  ∀ (hp_gaussian_drift_seeds : volume J ≤ ENNReal.ofReal {k_joint}),
  volume {ω | bound ω < ∑ k, a k * mstar k} ≤ ENNReal.ofReal ({k_slope} + {k_gap} + {k_sign} + {k_joint})
""",
    rests=(GAUSSIAN_DRIFT_SEEDS,),
)

SEQUENTIAL_DRIFT_LEVEL = Claim(
    name="sequential_drift_level",
    used_by=("gate 2.1's registered looks: `drift_look` and `drift_levels` in experiments/verdicts.py (look k runs "
             "`optimum_drift` with each `DRIFT_LEVELS` share times 2^-(k+1); an arm passes at its first passing look)"),
    statement=("`drift_level` at every look: at looks k < looks, if each look's bound satisfies `drift_level`'s "
               "hypotheses with the shares slope, gap, sign, joint scaled by 2^-(k+1) (same a, m*; the look's own t, s, "
               "reach, bound, J), the probability that some look's bound is below theta is at most slope + gap + sign + "
               "joint (= LEVEL); the looks' events need no independence (union bound, `spent_level`)."),
    terms=(),
    constants=DRIFT_LEVEL.constants,
    lean_identity=PROBABILITY + """
  (W looks : ℕ) (a mstar : Fin W → ℝ) (t s reach : ℕ → Ω → Fin W → ℝ) (bound : ℕ → Ω → ℝ) (J : ℕ → Set Ω),
  0 < (Finset.univ.filter fun k => a k ≠ 0).card →
  (∀ k < looks, ∀ ω i, min (a i * t k ω i) (a i * s k ω i) ≤ a i * reach k ω i) →
  (∀ k < looks, ∀ ω, (∀ i, a i * mstar i ≤ a i * reach k ω i) → ω ∉ J k → ∑ i, a i * mstar i ≤ bound k ω) →
  (∀ k < looks, ∀ i, a i ≠ 0 → volume {ω | a i * t k ω i < a i * mstar i}
    ≤ ENNReal.ofReal (({k_slope} / 2 ^ (k + 1) + {k_gap} / 2 ^ (k + 1)) /
      (Finset.univ.filter fun k => a k ≠ 0).card)) →
  (∀ k < looks, ∀ i, a i ≠ 0 → volume {ω | a i * s k ω i < a i * mstar i}
    ≤ ENNReal.ofReal ({k_sign} / 2 ^ (k + 1) / (Finset.univ.filter fun k => a k ≠ 0).card)) →
  (∀ k < looks, volume (J k) ≤ ENNReal.ofReal ({k_joint} / 2 ^ (k + 1))) →
  volume {ω | ∃ k < looks, bound k ω < ∑ i, a i * mstar i} ≤
    ENNReal.ofReal ({k_slope} + {k_gap} + {k_sign} + {k_joint})
""",
)

SIGN_TAIL_DOMINATION = Claim(
    name="sign_tail_domination",
    used_by=("`sign_reach`, `sign_count` and `sign_tail` in experiments/verdicts.py (a sign cut's level under any "
             "divergence)"),
    statement=("A sign cut has level at most its binomial tail under any missingness: independent events A_s (seed s's "
               "latent contrast positive), each of probability at most 1/2 (a null point of a symmetric law); a count "
               "at most the number of A_s that hold (a seed certifies only a positive latent contrast, and a seed with "
               "a missing loss certifies nothing, whatever made it diverge); then the count reaches k with probability "
               "at most b_n(k) = 2^-n sum_{r >= k} C(n, r) (`sign_tail`; p38's completion lifting and binomial "
               "domination)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n k : ℕ) (A : Fin n → Set Ω) (count : Ω → ℕ),
  ∀ (hd_measurable_event : ∀ i, MeasurableSet (A i)) (hp_gaussian_drift_seeds : iIndepSet A)
    (hp_gaussian_drift_seeds : ∀ i, volume (A i) ≤ 1 / 2),
  (∀ ω, (count ω : ℝ) ≤ ∑ i, (A i).indicator (fun _ => (1 : ℝ)) ω) →
  volume {ω | k ≤ count ω} ≤ ENNReal.ofReal ((∑ r ∈ Finset.Icc k n, (n.choose r : ℝ)) / 2 ^ n)
""",
    rests=(GAUSSIAN_DRIFT_SEEDS,),
)

PROJECTED_FORM = Claim(
    name="projected_form",
    used_by=("`assumptions.GAUSSIAN_GATE_SEEDS` (the statistic whose Hotelling law it states) and `two_cone_level`'s "
             "hypothesis"),
    statement=("p37 (28)'s statistic in closed form: with Sinv symmetric positive semidefinite and mu' Sinv mu > 0, "
               "inf_t (z - t mu)' Sinv (z - t mu) = z' Sinv z - (mu' Sinv z)^2 / (mu' Sinv mu), the Hotelling form of "
               "z's component off the line through mu."),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (Sinv : Matrix (Fin d) (Fin d) ℝ) (z μ : Fin d → ℝ),
  Sinv.IsSymm → (∀ v : Fin d → ℝ, 0 ≤ v ⬝ᵥ (Sinv *ᵥ v)) → 0 < μ ⬝ᵥ (Sinv *ᵥ μ) →
  ⨅ t : ℝ, (z - t • μ) ⬝ᵥ (Sinv *ᵥ (z - t • μ)) = z ⬝ᵥ (Sinv *ᵥ z) - (μ ⬝ᵥ (Sinv *ᵥ z)) ^ 2 / (μ ⬝ᵥ (Sinv *ᵥ μ))
""",
)

CERTIFIED_REJECTION_LEVEL = Claim(
    name="certified_rejection_level",
    used_by=("gate 1a.1's mixed-row rejection as `lack_of_fit` computes it in experiments/release/coord.py: per sign, "
             "c = `polar_direction`(M w), x_s = sign c.y_s, "
             "n `certified_distance` (`directional`) above `certified_threshold`"),
    statement=("The rejection's form as coded has level at most eta, given the shift bounds the atoms "
               "(`family_slopes`) and thr >= q (`certified_threshold`), both computed in Python only. Seeds y_s (n >= "
               "2, W widths), M (W x d) with its amplitude column e_W / v (v > 0), Z_s = M' y_s, zbar and S their "
               "mean and sample covariance (Sinv: S's "
               "inverse, symmetric positive semidefinite), the null cone K = M' hull(G) of the law's atoms G holding "
               "the true mean M' theta. The gate rejects when for each sign some w and shift s >= the atoms' bound "
               "(c.g <= s g_W, c = M w) give, for c' = c - s e_W and x_s = sign c'.y_s, a positive total and n total^2 "
               "(n - 1) / (n^2 spread) > thr >= q. Composed from `polar_shift`, `certified_distance_formula` and "
               "`two_cone_level`; the hypothesis is p37 (28)'s statistic's tail (`projected_form`)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (W d n : ℕ) (thr q η v : ℝ) (M : Matrix (Fin W) (Fin d) ℝ) (last : Fin W) (amp : Fin d)
  (G : Set (Fin W → ℝ)) (θ : Fin W → ℝ) (y : Ω → Fin n → Fin W → ℝ) (Sinv : Ω → Matrix (Fin d) (Fin d) ℝ),
  ∀ (hd_sample_covariance_size : 2 ≤ n), q ≤ thr → 0 < v →
  ∀ (hd_amplitude_column : ∀ i, M i amp = if i = last then 1 / v else 0), θ ∈ PointedCone.hull ℝ G →
  let Z : Ω → Fin n → Fin d → ℝ := fun ω s => Mᵀ *ᵥ y ω s
  let zbar : Ω → Fin d → ℝ := fun ω j => (∑ s, Z ω s j) / n
  let S : Ω → Matrix (Fin d) (Fin d) ℝ :=
    fun ω i j => (∑ s, (Z ω s i - zbar ω i) * (Z ω s j - zbar ω j)) / (n - 1)
  (∀ ω, (Sinv ω).IsSymm) → (∀ ω (u : Fin d → ℝ), 0 ≤ u ⬝ᵥ (Sinv ω *ᵥ u)) → (∀ ω, S ω * Sinv ω = 1) →
  volume {ω | q < n * ⨅ t : ℝ, (zbar ω - t • (Mᵀ *ᵥ θ)) ⬝ᵥ (Sinv ω *ᵥ (zbar ω - t • (Mᵀ *ᵥ θ)))}
    ≤ ENNReal.ofReal η →
  volume {ω | ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ (w : Fin d → ℝ) (sh : ℝ), (∀ g ∈ G, (M *ᵥ w) ⬝ᵥ g ≤ sh * g last) ∧
      0 < ∑ k, σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω k) ∧
      thr < n * ((∑ k, σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω k)) ^ 2 * (n - 1) /
        (n ^ 2 * (∑ k, (σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω k)) ^ 2 -
          (∑ k, σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω k)) ^ 2 / n)))} ≤ ENNReal.ofReal η
""",
    rests=(GAUSSIAN_GATE_SEEDS,),
)

EXACT_LAW_LEVEL = Claim(
    name="exact_law_level",
    used_by="gate 1a.1's exact-law rejection, `lack_of_fit` / `exact_hotelling` in experiments/release/coord.py",
    statement=("An exact law's rejection (K = {0}: n zbar' S^-1 zbar above thr >= q) has level at most eta given the "
               "Hotelling tail at the true mean 0 (`assumptions.GAUSSIAN_GATE_SEEDS`): its event lies in the tail's. "
               "Python only: that `exact_hotelling` bounds that T² below (z = B'y, B'X = 0 exactly for the law's "
               "columns X, B and T² enclosed in interval arithmetic) and that `certified_threshold` >= q."),
    terms=(),
    lean_identity=PROBABILITY + """
  (d : ℕ) (n thr q η : ℝ) (z : Ω → Fin d → ℝ) (Sinv : Ω → Matrix (Fin d) (Fin d) ℝ),
  q ≤ thr → ∀ (hp_gaussian_gate_seeds : volume {ω | q < n * (z ω ⬝ᵥ (Sinv ω *ᵥ z ω))} ≤ ENNReal.ofReal η),
  volume {ω | thr < n * (z ω ⬝ᵥ (Sinv ω *ᵥ z ω))} ≤ ENNReal.ofReal η
""",
    rests=(GAUSSIAN_GATE_SEEDS,),
)

SIGN_REACH_LEVEL = Claim(
    name="sign_reach_level",
    used_by=("`argmin_reach`'s sign tests in experiments/verdicts.py: a null point is cut by its slope test or one of "
             "its g gap tests (counts `sign_count` at level / 2 and level / (2 g))"),
    statement=("A sign reach cuts a null point with probability at most the sum of its tests' levels: tests j (the "
               "slope and the g gaps), each count at most the number of its independent events of probability <= 1/2 "
               "(`sign_tail_domination`), its threshold k_j with b_n(k_j) <= l_j (`sign_count`); then some test "
               "reaches its threshold with probability at most sum_j l_j (= level, so `drift_level`'s sign "
               "hypothesis)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n g : ℕ) (A : Fin (g + 1) → Fin n → Set Ω) (count : Fin (g + 1) → Ω → ℕ) (kk : Fin (g + 1) → ℕ)
  (ℓ : Fin (g + 1) → ℝ),
  ∀ (hd_measurable_event : ∀ j i, MeasurableSet (A j i)) (hp_gaussian_drift_seeds : ∀ j, iIndepSet (A j))
    (hp_gaussian_drift_seeds : ∀ j i, volume (A j i) ≤ 1 / 2),
  (∀ j ω, (count j ω : ℝ) ≤ ∑ i, (A j i).indicator (fun _ => (1 : ℝ)) ω) →
  (∀ j, (∑ r ∈ Finset.Icc (kk j) n, (n.choose r : ℝ)) / 2 ^ n ≤ ℓ j) →
  volume {ω | ∃ j, kk j ≤ count j ω} ≤ ENNReal.ofReal (∑ j, ℓ j)
""",
    rests=(GAUSSIAN_DRIFT_SEEDS,),
)

SPENT_LEVEL = Claim(
    name="spent_level",
    used_by=("gate 1a.1's registered looks, `look_level` in experiments/looks.py: look k spends "
             "share / 2^(k+1) of each share (fail: the tests whose rejection fails the engine; pass: those whose "
             "rejection is needed to pass); gate 2.1's registered looks, `drift_levels` in experiments/verdicts.py "
             "(each `drift_level` share)"),
    statement=("Spending share / 2^(k+1) at look k bounds a wrong decision over any number of looks by the share: "
               "events E_k (look k's wrong rejection), each of probability at most alpha / 2^(k+1) (alpha >= 0), have "
               "union at most alpha. The gate's two shares fail and pass sum to its registered 0.05."),
    terms=(),
    constants=(("fail", F(1, 40)), ("pass", F(1, 40))),
    lean_identity=PROBABILITY + """
  (looks : ℕ) (α : ℝ) (E : ℕ → Set Ω), 0 ≤ α →
  (∀ k < looks, volume (E k) ≤ ENNReal.ofReal (α / 2 ^ (k + 1))) →
  volume (⋃ k < looks, E k) ≤ ENNReal.ofReal α ∧ ({k_fail} : ℝ) + {k_pass} = 1 / 20
""",
)

SEQUENTIAL_REJECTION_LEVEL = Claim(
    name="sequential_rejection_level",
    used_by=("gate 1a.1's decay-exclusion test over its registered looks: `looks.look_level` spends each look's level and "
             "`decay_exclusion` / `lack_of_fit` in experiments/release/coord.py reject \"E y lies in the decayed "
             "family d (.) K\", the cone hull(G') of the decayed atoms G', so `certified_rejection_level` applies "
             "with G'"),
    statement=("The coded rejection, run at looks k < looks on the first n_k seeds of one seed stream (n_k >= 2, "
               "thresholds thr_k >= q_k), has probability at most alpha of rejecting at some look when at each look "
               "p37 (28)'s statistic exceeds q_k with probability at most alpha / 2^(k+1) (the hypothesis of "
               "`certified_rejection_level` at eta = alpha / 2^(k+1)); the looks' events need no independence "
               "(union bound, `spent_level`)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (W d : ℕ) (looks : ℕ) (n : ℕ → ℕ) (thr q : ℕ → ℝ) (α v : ℝ) (M : Matrix (Fin W) (Fin d) ℝ) (last : Fin W)
  (amp : Fin d) (G : Set (Fin W → ℝ)) (θ : Fin W → ℝ) (y : Ω → ℕ → Fin W → ℝ)
  (Sinv : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ),
  0 ≤ α → 0 < v → ∀ (hd_amplitude_column : ∀ i, M i amp = if i = last then 1 / v else 0), θ ∈ PointedCone.hull ℝ G →
  (∀ k < looks, 2 ≤ n k ∧ q k ≤ thr k) →
  let Z : ∀ k, Ω → Fin (n k) → Fin d → ℝ := fun k ω (s : Fin (n k)) => Mᵀ *ᵥ y ω s
  let zbar : ℕ → Ω → Fin d → ℝ := fun k ω j => (∑ s, Z k ω s j) / (n k : ℝ)
  let S : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ :=
    fun k ω i j => (∑ s, (Z k ω s i - zbar k ω i) * (Z k ω s j - zbar k ω j)) / ((n k : ℝ) - 1)
  (∀ k < looks, ∀ ω, (Sinv k ω).IsSymm) → (∀ k < looks, ∀ ω (u : Fin d → ℝ), 0 ≤ u ⬝ᵥ (Sinv k ω *ᵥ u)) →
  (∀ k < looks, ∀ ω, S k ω * Sinv k ω = 1) →
  (∀ k < looks, volume {ω | q k < (n k : ℝ) * ⨅ t : ℝ, (zbar k ω - t • (Mᵀ *ᵥ θ)) ⬝ᵥ
      (Sinv k ω *ᵥ (zbar k ω - t • (Mᵀ *ᵥ θ)))} ≤ ENNReal.ofReal (α / 2 ^ (k + 1))) →
  volume {ω | ∃ k < looks, ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ (w : Fin d → ℝ) (sh : ℝ),
      (∀ g ∈ G, (M *ᵥ w) ⬝ᵥ g ≤ sh * g last) ∧
      0 < ∑ s : Fin (n k), σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω s) ∧
      thr k < (n k : ℝ) * ((∑ s : Fin (n k), σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω s)) ^ 2 *
        ((n k : ℝ) - 1) / ((n k : ℝ) ^ 2 * (∑ s : Fin (n k), (σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω s)) ^ 2 -
          (∑ s : Fin (n k), σ * ((M *ᵥ w - sh • Pi.single last 1) ⬝ᵥ y ω s)) ^ 2 / (n k : ℝ))))}
    ≤ ENNReal.ofReal α
""",
)

SEQUENTIAL_EXACT_LEVEL = Claim(
    name="sequential_exact_level",
    used_by=("gate 1a.1's exact-law rejection over its registered looks, `looks.look_level` and `lack_of_fit` in "
             "experiments/release/coord.py"),
    statement=("`exact_law_level` at every look: rejecting at some look k < looks (n_k zbar_k' S_k^-1 zbar_k above "
               "thr_k >= q_k) has probability at most alpha when each look's Hotelling tail above q_k is at most "
               "alpha / 2^(k+1) (`spent_level`)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (d looks : ℕ) (n thr q : ℕ → ℝ) (α : ℝ) (z : ℕ → Ω → Fin d → ℝ) (Sinv : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ),
  0 ≤ α → (∀ k < looks, q k ≤ thr k) →
  (∀ k < looks, volume {ω | q k < n k * (z k ω ⬝ᵥ (Sinv k ω *ᵥ z k ω))} ≤ ENNReal.ofReal (α / 2 ^ (k + 1))) →
  volume {ω | ∃ k < looks, thr k < n k * (z k ω ⬝ᵥ (Sinv k ω *ᵥ z k ω))} ≤ ENNReal.ofReal α
""",
)

DECAY_CONTRAST_NULL = Claim(
    name="decay_contrast_null",
    used_by=("gate 1a.1's decay bounds, `decay_contrast`, `contrast_constant` and `family_end_ratio` in "
             "experiments/release/coord.py, "
             "both sides (their nulls H_slow; each one-sided t's level over the looks is `spent_level` given the "
             "Student-t law under `assumptions.GAUSSIAN_GATE_SEEDS`, a hypothesis)"),
    statement=("Each decay bound's null holds every law on its side of its start ratio moved at least as far as the "
               "registered rate. f_1, f_W: a law's means at the first and last width (f_1 >= 0); rho: the end ratio "
               "the side's null starts from; kappa: the registered move's factor at the last width, r^(q s); tau: "
               "the truth's; c: the shipped constant. A law not above rho (f_W <= rho f_1) moved down at least as far "
               "(0 <= tau <= kappa) has tau f_W - c f_1 <= 0 whenever c >= rho kappa (the constant moved outward); "
               "the mirror (f_W >= rho f_1, tau >= kappa, c <= rho kappa) has c f_1 - tau f_W <= 0. Open side: rho "
               "is the derived power law's r^(q e), so the null holds every law its crossovers move toward their "
               "side (a lowered row's or one none reach: the first conjunct; a raising mix: the mirror), no constant "
               "of the law entering. Closed side: rho is an outward bound on the row's family K's extreme end ratio "
               "toward its crossovers (`family_end_ratio`; r^(q e) where none reach), so the null holds every law of "
               "K moved the other way (where the open side's move lowers y, q s < 0: the mirror at rho = K's least; "
               "where it raises y: the first conjunct at K's greatest): there K's box enters."),
    terms=(),
    lean_identity="""
∀ (fW f1 ρ κ τ c : ℝ), 0 ≤ f1 → 0 ≤ ρ → 0 ≤ κ →
  (0 ≤ τ → τ ≤ κ → fW ≤ ρ * f1 → ρ * κ ≤ c → τ * fW - c * f1 ≤ 0) ∧
  (κ ≤ τ → ρ * f1 ≤ fW → c ≤ ρ * κ → c * f1 - τ * fW ≤ 0)
""",
    rests=(GAUSSIAN_GATE_SEEDS,),
)

CLAIMS = (TWO_CONE_LEVEL, POLAR_SHIFT, CERTIFIED_DISTANCE, DRIFT_LEVEL, SEQUENTIAL_DRIFT_LEVEL, SIGN_TAIL_DOMINATION, PROJECTED_FORM,
          CERTIFIED_REJECTION_LEVEL, EXACT_LAW_LEVEL, SIGN_REACH_LEVEL, SPENT_LEVEL,
          SEQUENTIAL_REJECTION_LEVEL, SEQUENTIAL_EXACT_LEVEL, DECAY_CONTRAST_NULL)

EXTRA_THEOREMS: tuple[str, ...] = ("GateLevel.two_cone_level_witness", "GateLevel.drift_level_witness",
                                   "GateLevel.sign_tail_domination_witness",
                                   "GateLevel.spent_level_witness")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
