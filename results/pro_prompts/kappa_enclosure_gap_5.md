# kappa enclosure gap 5: an enclosure of norm.weight's a over the final Gram box

**Blocks release** (`norm.weight` kappa needs A = E[a_norm]; B is certified by F3,
`results/pro_answers/kappa_enclosure_theorem1.md` §5).

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit so that it can be formalised in Lean 4 / Mathlib.

## Setting (self-contained)

Step row S (32 positions), held row H (32 positions); K~ a 64 x 64 correlation matrix, entrywise ≥ 0, known only in an
entrywise box [K~^ − e~, K~^ + e~] (Theorem 1's output, true value inside with high probability). ζ ~ N(0, K~).
Step targets c_1..c_32 i.i.d. Zipf over K = 50304 classes (π_c ∝ 1/c), C the set of distinct targets, D = |C|,
I_c = {i : c_i = c}. For ζ: m_c = Σ_{i∈I_c} ζ_i, s = Σ_{i∈S} ζ_i, den² = Σ_{c∈C} m_c² − s²/K (≥ (1 − D/K) Σ m_c²).
The width-limit first-step gain of the final norm's gain under Adam's sign step (forward_dense Prop N; σ n = 16) is

    a(K~) = 16 η √(2/π) E_targets [ mean_{a∈H} Σ_{c∈C} (π_c − 1/K) Φ_ac(K~) ],   Φ_ac(K~) = E_ζ[ ζ_a m_c / den ].

Facts (proved, theorem file §3(v), §4): |Φ_ac| ≤ √(2/π)(1 − D/K)^(-1/2) κ_a with κ_a² = K~_aS K~_SS⁺ K~_Sa;
Φ_ac = E[Y_a m_c/den], Y_a = β_aᵀ ζ_S its projection on ζ_S; Adam's ε enters as a bounded factor (§4).
K~_SS can be singular (repeated ids in the step row).

## Claim

**Lemma G5.** (a) A computable bound L_ac(box) with |Φ_ac(K~′) − Φ_ac(K~^)| ≤ L_ac for every correlation matrix K~′
in the box (dependence on K~_aS is linear through β_a; on K~_SS through the law of (m, s), a D + 1 dimensional
Gaussian: e.g. Price's formula, or the chi-square change of measure of A3(b) with its λ_min condition, or a
pathwise bound using den ≥ √(1 − D/K)|m_c|). (b) A confidence bound for Φ_ac(K~^) from N i.i.d. ζ samples: the
summand is sub-Gaussian, not bounded (|Y_a m_c/den| ≤ |Y_a|(1 − D/K)^(-1/2)); give an explicit radius (e.g. integrate
the component of Y_a orthogonal to m_c in closed form, or truncate |Y_a| with a Gaussian tail, or a sub-Gaussian
Bernstein inequality with explicit constants). (c) The target average: a sampled estimator over target draws with a
two-sided radius, the summand bounded by 16η(2/π)(1 − 32/K)^(-1/2) mean_a κ̄_a Σ_C|π_c − 1/K|; or an exact
reduction like a_out's Prop T (here den couples all classes, so it is not linear in the classes).
Give the resulting enclosure of a(K~) and its failure probability, in the form of Theorem 1's budget.

## What is known

The swarm specified the functional (limit_direct.md Prop F, forward_dense Prop N) and did not run it. Uncertified
centre: E[a_norm]_∞ ≈ 2.75e-5 η (±10%), 1.36e-3 η given a coincidence. A-priori bound 1.9601 η, so the pattern sum
needs strata up to excess 3 (0.54%) or 4.

## Why it blocks release

Without it the `norm.weight` kappa has a certified B and an uncertified A.
