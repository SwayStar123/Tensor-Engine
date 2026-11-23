# Adam's eps along batch and duration: the engine's B^-½ D^0 against Complete(d)P's √(D/B)

Paper derivation, 2026-11-23, not formalised. Status per statement: **[P]** proved here; **[S]** proof sketch;
**[C]** rests on a cited result, under that result's hypotheses; **[A]** assumption. Paper attributions are checked
against the paper notes cited below only. Measured counterparts: `docs/findings_log.md` 2026-11-23.

## Setting

One coordinate, steps k = 1..K, K = D/B, h = B/D, run fraction t = kh:

    g_k = A(θ_k) + σ(θ_k) ξ_k / √B,   ξ_k iid, mean 0, variance 1
    θ_{k+1} = θ_k − η m̂_k / (√v̂_k + ε)      (zero-initialised, bias-corrected EMAs, as shipped)

Both rules share η = η₀√h, the β clocks and K (`sde.schedule`; `docs/papers/complete_d_p.md` [tab:40, 58, 59, 61]).
They differ in eps alone: engine ε = e₀ B^-½ D^0, paper ε = e_b √(D/B) [tab:47]. ρ = ε/√v̂.

## Lemma 1 (exact reduction) [P]

Hypotheses: the compared runs start at the same θ₀ with zero moments, and the whole law of ξ does not depend on B
(Gaussian noise). Put G = √B g, E = ε√B. By the step's gauge (g, ε) → (cg, cε) at c = √B (claim
`adam_sde_scale_invariance`),

    θ_{k+1} = θ_k − η₀√h M̂_k / (√V̂_k + E),   G_k = √B A(θ_k) + σ(θ_k) ξ_k.

So the law of the discrete trajectory is a function of (h, √B·A, σ, E, η₀, β, θ₀) only, at finite K and in every memory
class (the bias-correction factors read k and β only). For minibatch noise, whose law moves with B beyond its first
two moments, the reduction is not exact: already the first update's law differs.

## Theorem

**T1 (batch at fixed D) [C].** Both rules give ε ∝ B^-½, Malladi's `def:adam_scaling`
(`docs/papers/adaptive_sde.md` [sqrt_scaling:8-10]). What is proved about it:
- Malladi's `thm:scaling_rules` [sqrt_scaling:14-38]: a weak error (on expectations of test functions) C(1 + κ)η²
  between the two batch sizes, for an Adam whose update reads v_k, not v_{k+1} [prelim:6], a well-behaved oracle
  with low skewness and bounded moments, noise dominating the mean gradient, and states matched at a positive time
  t₀ (a warm start; [sqrt_scaling:48-55]). It does not cover a run from zero moments.
- For the shipped zero-initialised update: P47 item 1 (the premise `sde.SLOW_MEMORY_RESPONSE`), convergence of the
  slow-memory chain as h → 0 with ε = e·s at fixed e ≥ 0 (s = σB^-½ the per-step noise scale), under Lipschitz
  force, bounded elliptic Lipschitz Σ^½ and uniform fourth moments; a general O(h) weak rate is refuted there. Two
  batch sizes at one D are two values of h on that chain (force √D·A/σ): each is as close to the limit as its own h
  allows.

"Right" = approximate law invariance, with no general rate. Both rules are right.

**T2 (duration, iso-horizon family A = a D^-½, σ fixed).** Here √B·A = √h·a.
- (a) [P, under Lemma 1's hypotheses] Runs with the same h and the same ε√B have the same trajectory law. So along
  B ∝ D the engine's eps gives exact invariance at finite size, in every memory class and at every ρ.
- (b) [C: P47 item 1, its hypotheses, slow memory] Along D at fixed B (h → 0) the chain under the engine's eps
  (fixed e = ε/s) converges to a limit law that depends on e. P47 item 6(b): keeping an identifiable positive ε/s
  gives B^-½ D^0; it is not necessary without that aim.
- (c) [S] Under the paper's eps the run freezes: |step| ≤ η|m̂|/ε, whose mean part sums to η₀a/(e_b√D) and whose noise
  part to O(η₀σ/(e_b√D)) over the run.
- (d) [the gauge P; the limits C and S] On the family A fixed, σ ∝ √D (the same family rescaled by D^½) the roles
  swap: the paper's eps is the one at fixed e, with (b)'s limit. The engine's has e ∝ D^-½ → 0; that it tends to the
  e = 0 limit is not covered by P47, which fixes e (sketch).

An experiment on one of these two families therefore cannot say which rule suits a fixed loss. "Right" = law
invariance (exact along B ∝ D, in the limit along D).

**T3 (duration, one fixed loss).** A fixed loss with A ≢ 0 is on neither family of T2; no law invariance is claimed.
- (a) [P for the mean; concentration S] v̂_k is a bias-corrected weighted average of the past g_j², and with slow
  memory the average runs over a non-vanishing fraction of the run. Its conditional mean is the same average of
  σ(θ_j)²/B + A(θ_j)² over the path, not the current state's value. Under (H4) [A]: along the compared runs this path
  average carries no D power (for example σ constant and A√B/σ ≪ 1 throughout), √v̂ ∝ B^-½ D^0 under either rule, so
  the engine's eps keeps ρ and the paper's raises it by √m_D. H4 fails where σ falls with the loss (an interpolating
  problem). "Right" = keeping the operating point ρ: under H4 the engine's rule does, and the paper's does not.
- (b) [S] Under the paper's rule, as D → ∞ at fixed B and e_b, ρ → ∞ and the step is (η₀/e_b) K^-1 m̂ (1 + O(1/ρ)),
  an Euler scheme with an O(K^-½) martingale for

      dθ/dt = −(η₀/e_b) ν̂,   dν/dt = c₁(A(θ) − ν),   ν̂ = ν/(1 − e^{−c₁t})        (ODE*)

  a bias-corrected heavy-ball gradient flow of total time η₀/e_b, independent of D, B and σ (Lipschitz A, bounded σ).
  So its loss tends to a D-independent value. The rate of approach is not derived: at a large finite ρ the loss may
  still be improving. This limit is the engine's `FIXED_DOMINANT` at γ_D = −1 (`tests/test_rule_findings.py`).
- (c) [P, algebra] Where ε ≫ √v̂ the engine's rule is SGD-momentum with per-step lr η/ε ∝ B D^-½, total gradient-flow
  time ∝ √D; the paper's has per-step lr ∝ B/D and total time ∝ D^0.
- (d) No loss optimum of eps along D is derived for either rule.

**T4 (the paper's table) [algebra P; the paper's claims as `docs/papers/complete_d_p.md` records them].** Its lr,
eps, β and step cells are Malladi's rule at κ = m_B/m_D: "B and D grown together at fixed iterations need no change"
[cdp:151-154] composed with the batch rule [cdp:173-174].
Malladi's rule holds the SDE coefficients σ₀ = ση, ε₀ = εη, c_i fixed when the step noise scales as κ^-½ at a fixed
mean gradient [sqrt_scaling:39-47]: a sufficient condition. Along D at fixed B on a fixed loss the noise does not
move, so σ₀ ∝ D^-½; the paper holds ε₀, the engine holds ε₀/σ₀, and neither holds every coefficient. The paper
claims no kept ρ along D: its token rule lowers the SNR on purpose [cdp:151-154], and it argues eps-matches-gradient
for width [app:169, 179, 185]. A differing assumption, not an error.

**T5 (when it matters) [P].** At an identical optimizer state and gradient history the two rules' steps differ per
entry by the factor (1 + ρ)/(1 + ρ√m_D), ρ the engine's: near 1 only while ρ√m_D ≪ 1. Closeness of whole
trajectories on a fixed loss is not proved.

**Signal-dominated corner [the gauge P; the emitted power is read from `sde`].** v̂ → A²: eps ∝ |A|, B^0, with A's
own D power on a stated family: D^-½ on the iso-horizon one, which the engine's signal-dominated scale emits. There the noise-dominated D^0 is half a power off
and the paper's D^+½ a full power.

## Predictions on a fixed loss (engine / paper)

| Along D at fixed B | engine | paper |
|---|---|---|
| √v̂ at a matched run fraction, under H4 | D^0 | D^0 |
| ρ, under H4 | D^0 | D^+½ |
| per-entry effective lr at an identical state | ∝ D^-½ | the engine's times (1 + ρ)/(1 + ρ√m_D) |
| loss as D → ∞ at pinned base constants | not derived | (ODE*)'s value [S] |

## Not proved

T1 and T2b are cited, each under its source's hypotheses. T2c, T2d's engine limit and T3b are sketches. H4 is an
assumption about the run. No final-loss optimum of eps along D is derived for either rule.
