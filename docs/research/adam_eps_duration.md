# Adam's eps along batch and duration: the engine's B^-½ D^0 against Complete(d)P's √(D/B)

Paper derivation, 2026-11-23, not formalised. Status per statement: **[P]** proved here; **[S]** proof sketch;
**[C]** rests on a cited result; **[A]** assumption. Paper attributions are checked against `docs/papers/` only.
Measured counterparts: `docs/findings_log.md` 2026-11-23.

## Setting

One coordinate, steps k = 1..K, K = D/B, h = B/D, run fraction t = kh:

    g_k = A(θ_k) + σ(θ_k) ξ_k / √B,   ξ_k iid, mean 0, variance 1
    θ_{k+1} = θ_k − η m̂_k / (√v̂_k + ε)      (bias-corrected EMAs, as shipped)

Both rules share η = η₀√h, the β clocks and K (`sde.schedule`; `docs/papers/complete_d_p.md` [tab:40, 58, 59, 61]).
They differ in eps alone: engine ε = e₀ B^-½ D^0, paper ε = e_b √(D/B) [tab:47]. ρ = ε/√v̂.

Hypotheses. (H1) the law of ξ does not depend on B (Gaussian noise; for minibatch sampling only its first two moments,
so Lemma 1 then holds to second-moment order) [A]. (H2) A, σ Lipschitz, σ bounded, and σ ≥ s > 0 or ε > 0 [A].
(H3) slow memory (1 − β_i = c_i h) wherever a limit is taken.

## Lemma 1 (exact reduction) [P]

Put G = √B g, E = ε√B. By the step's gauge (g, ε) → (cg, cε) at c = √B (claim `adam_sde_scale_invariance`),

    θ_{k+1} = θ_k − η₀√h M̂_k / (√V̂_k + E),   G_k = √B A(θ_k) + σ(θ_k) ξ_k.

Under H1 the law of the discrete trajectory is a function of (h, √B·A, σ, E, η₀, β) only: at finite K, in every
memory class, with bias correction (its factors read k and β only).

## Theorem

**T1 (batch at fixed D) [P + C].** √B·A = √h (√D·A) and both rules give E = e₀: two batch sizes run one reduced chain
at step sizes h, h′. They agree to that chain's weak error as h → 0, which needs noise dominance (A√B/σ ≪ 1) at both
ends (Malladi's rule, `docs/papers/adaptive_sde.md` [sqrt_scaling:8-10, 14-38, 48-55]; P47 item 1). "Right" =
approximate law invariance. Both rules are right.

**T2 (duration, iso-horizon family A = a D^-½, σ fixed) [P; the limit C].** √B·A = √h·a, so the trajectory law is a
function of (h, E). Along B ∝ D (fixed h) it is exactly invariant, at finite size, in every memory class and at every
ρ, iff ε√B is constant on that line. Along D at fixed B, h → 0 and the chain tends to its weak limit, which reads eps
as E alone [C: P47 item 1, Malladi]: a non-degenerate limit that keeps eps needs E → a positive constant, so the D
power of eps is 0, with a finite-size error that vanishes as h → 0. Under the paper's eps E = e_b√D → ∞ and the
trajectory freezes at θ₀. On the gauge-equivalent family (A fixed, σ ∝ √D) the roles swap: the paper's eps keeps the
limit and the engine's e₀ drops out. The two are one family in two gauges, so an experiment on one of them cannot
say which rule suits a fixed loss; a fixed loss pins the gauge. "Right" = law invariance (exact along B ∝ D, in the
limit along D).

**T3 (duration, one fixed loss).**
- (a) [S] √v̂ concentrates on E g² = σ²/B + A² at the visited state (slow class; in the fixed class E v̂ is the same). If
  the run is noise-dominated (A√B/σ ≪ 1) and the compared states' σ does not move with D [A for a general run; false
  where the loss interpolates and σ shrinks with it], √v̂ ∝ B^-½ D^0 under either rule: the engine keeps
  ρ, the paper has ρ ∝ √m_D. "Right" = keeping the operating point ρ. The engine's rule is right.
- (b) [S] No rule has a non-degenerate (diffusive) limit along D: that needs A√D/σ = Θ(1), which a fixed loss violates.
  At η ∝ D^-½ and fixed ρ the drift speed is Θ(√D), so the engine's rule has no limit law either; the run converges
  further as D grows (excess loss ~ D^-½ near a stable minimum, linearised).
- (c) [S] Deterministic limits exist. Under the paper's rule ρ → ∞ and the step is (η₀/e_b) K^-1 m̂ (1 + O(1/ρ)), an
  Euler scheme plus an O(K^-½) martingale for

      dθ/dt = −(η₀/e_b) ν̂,   dν/dt = c₁(A(θ) − ν),   ν̂ = ν/(1 − e^{−c₁t})        (ODE*)

  a bias-corrected heavy-ball gradient flow of total time η₀/e_b, independent of D, B and σ (run-to-run sd ~ K^-½). Its terminal loss is a
  constant: once ρ ≫ 1 (m_D ≳ ρ_b^-2) more data stops improving the loss. This is the engine's `FIXED_DOMINANT` at
  γ_D = −1 (`tests/test_rule_findings.py`). The engine's rule at ρ ≫ 1 is SGD-momentum of gradient-flow time ∝ √D.
- (d) [P for the toy; its large-K asymptotics S] Loss optimum on a frozen-v diagonal quadratic, constant lr, no
  momentum. With x_i = η/(σ_i/√B + ε), r_i = 1 − x_iH_i and initial offset d_i,
  loss_i = (H_i/2)[d_i² r_i^{2K} + x_i² (σ_i²/B)(1 − r_i^{2K})/(1 − r_i²)]. As K → ∞, η* ~ log K / (2K min_i φ_iH_i) and
  ε* → argmin_ε Σ_i σ_i²φ_i / min_j φ_jH_j, φ_i = 1/(σ_i/√B + ε), when that argmin is finite and positive: ε* tends to
  a K-independent constant (ε* ∝ B^-½ D^0, approached log-slowly) and η* ∝ D^-1 log D. The
  paper's eps is off by √m_D there; neither rule's η ∝ D^-½ is the loss optimum of a fixed loss. Not proved beyond the
  toy.

**T4 (the paper's table) [P].** Its lr, eps, β and step cells are Malladi's rule at κ = m_B/m_D: the composition of
"B and D grown together at fixed iterations need no change" [cdp:151-154] with the batch rule [cdp:173-174]. That is an
SDE invariance iff the step noise scales as κ^-½ at a fixed mean gradient [sqrt_scaling:39-47], i.e. on T2's second
family. The paper claims neither invariance nor a kept ρ along D (its token rule lowers the SNR on purpose
[cdp:151-154]; eps-matches-gradient is argued for width [app:169, 179, 185]): a differing assumption, not an error.

**T5 (when it matters) [P, per step].** The two steps differ per entry by (1 + ρ)/(1 + ρ√m_D): at most ρ(√m_D − 1)
relative, ρ the largest per-entry value over the run. Trajectory-level closeness on a fixed loss is not proved.

**Signal-dominated corner.** v̂ → A²: eps ∝ |A| by the gauge, B^0, and A's own D power on a stated family (D^-½ on the
iso-horizon one; the paper's D^+½ is a full power off).

## Predictions on a fixed loss, noise-dominated (engine / paper)

| Along D at fixed B | engine | paper |
|---|---|---|
| √v̂ at a matched run fraction | D^0 | D^0 |
| ρ | D^0 | D^+½ |
| per-entry effective lr | D^-½ | D^(−½ − ½ρ/(1+ρ)) → D^-1 |
| tail loss at pinned base constants, ρ ≫ 1 | keeps falling | plateau at (ODE*)'s loss |
| jointly loss-optimal ε* (T3d toy) | matches (D^0) | off by D^+½ |
| jointly loss-optimal η* (T3d toy) | D^-1 log D, rule says D^-½ | same; its effective lr is nearer |

## Not proved

The weak limit on the iso-horizon family is cited (P47 item 1, Malladi), not re-proved. T3b, T3c are sketches. T3d
holds for its toy only. Whether a real run's visited noise scale moves with D (T3a's condition) is open.
