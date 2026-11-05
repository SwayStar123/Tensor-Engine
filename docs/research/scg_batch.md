# SCG batch / duration rules against the engine (arXiv 2603.21191, 2503.12645)

Interpretive note (task 73, item 3). Paper entries: `docs/papers/scg_batch.md`, `docs/papers/scg_trust_region.md`.
Anchors: `[main:N]` = `references/papers/scg_batch/main_arxiv.tex:N` (Islamov et al.); `[tr:N]` =
`references/papers/scg_trust_region/main.tex:N` (Kovalev). Derivations marked *(derived here)* are ours, unreviewed.

## 0. Dictionary

| paper | engine |
|---|---|
| α, momentum weight on the new gradient [main:169] | 1 − β1 |
| β, Frank–Wolfe step [main:171]: per-step shrinkage | lr · wd (`weight_decay_decoupled`) |
| η, ball radius [main:171] | 1 / wd (decoupled AdamW convention; scion_lmo.md "weight-decay link") |
| β η | lr |
| T = K B S tokens, BS tokens per step [main:293] | D, B (steps D/B) |
| SCG with ℓ∞ / spectral LMO [main:557] | `Dual(kind="sign")` / `Orthogonal` (Muon) and `Dual` kinds; sign-of-EMA = Lion only at β1 = β2 (Lion's argument filter, calculus.py:1144) |

## 1. The paper's prescription at BS ~ T^b *(derived here from its own statements)*

Full theorem [main:1454-1472]: β = c/K, η = (2e^{3c/2}/(μc))·log(2Δ/ε), α = min{1, (εμ)²/((32ρσ)²e^{3c})},
σ² = σ*²/(BS) [main:242]. Corollary [main:302-310]: ε = max{LBS/(μ²T), (Lρ²σ*²/(μ⁴T))^{1/3}, ρσ*/(μ(T²BS)^{1/6})}
up to constants and logs. With BS = T^b the three terms are T^{b−1}, T^{−1/3}, T^{−(2+b)/6}:

| b | ε | α | β = lr·wd | lr = βη | wd = 1/η |
|---|---|---|---|---|---|
| 0 ≤ b ≤ 2/3 | T^{−1/3} | T^{b−2/3}, i.e. B·D^{−2/3} | c/K = T^{b−1} | 2e^{3c/2}log(2Δ/ε)/(μK) ~ T^{b−1}·log T | μc/(2e^{3c/2}log(2Δ/ε)) ~ 1/log T |
| b = 2/3 (BST [main:364-366]) | T^{−1/3} | Const [main:357] | 1/K [main:350] | same | same |
| b > 2/3 | T^{b−1} | 1 (clipped: no momentum) | 1/K | same | same |

So the task's α ~ T^{b−2/3} (0 ≤ b ≤ 2/3) checks out. In tokens, the momentum memory BS/α ~ T^{2/3} is independent of
b: a vanishing fraction T^{−1/3} of the run. In engine monomials the clock is B·D^{−2/3}: between fixed (1) and slow
(B/D) for every b < 2/3, equal to fixed at the BST point. It is never the engine's slow class.

"Optimal batch": ε is flat in BS over [(μρσ*/L)², (Tμρσ*/L)^{2/3}] (regime 2, [main:330]); T^{2/3} is its upper edge,
chosen for "balancing final performance and hardware efficiency" [main:335-348], i.e. a critical batch of the bound,
not a unique optimum. The nonconvex remark's T^{1/2} [main:1646-1670] is the same construction on uSCG's
stationarity bound.

## 2. Per transform × memory class

Engine: `schedule(transform_rule_data(T, memory_class=m), TrainingScale.weak_force())` (A ~ σD^{−1/2}, noise
dominant at the base), run 2026-11-05 on `cl-scg-batch`. At the default `TrainingScale()` every row is
`undetermined (first moment a: A/sigma at the base point is not stated)` (slow, hybrid) or `... root second moment b
...` (fixed): the default states no family. Wherever lr is determined, lr·wd = `B D^-1` and 1 − β1 is `B D^-1` (slow) or
`1` (fixed, hybrid). Paper column (LMO rows only): §1, α ~ B·D^{−2/3}, lr ~ K^{−1} log T, lr·wd ~ K^{−1}.

| transform | class | engine lr / wd (weak force) | paper | p9 / p15 / fuzzer |
|---|---|---|---|---|
| Muon `Orthogonal` | fixed (default) | `undetermined (transform muon fixed-beta stationary response and integrated covariance are underived)` | at b = 2/3 this is the paper's class: lr ~ K^{−1} | fuzzer A10: (B/D)^{1/2}, B^{+0.51}, K^{−0.56} (μ = 0.5) [REPORT.md:241, 302] |
| | slow | `undetermined (executed first moment: transform muon: first-moment filter Filter(taps=(1.95,), tails=((0.95, 0.95),)) is not geometric in beta1)` | — | — |
| | hybrid | refused: `transform muon cannot use hybrid memory; it has no running second moment` | — | — |
| `Dual` spectral / columns / rows | fixed (class constant) | as Muon fixed (`transform dual ...`) | as Muon | — |
| | slow (rule-data override only) | as Muon slow | — | — |
| `Dual` sign | fixed | as Muon fixed | as Muon | — |
| | slow (override) | `B D^-1` / `1` | lr ~ K^{−1} (if its clock were slow) | — |
| Lion / sign `Elementwise(damped=False)` | fixed (default) | `undetermined (transform lion fixed-beta ...)` | at b = 2/3: lr ~ K^{−1} | A10: B^{+0.48}, K^{−0.57} |
| | slow | `B D^-1` / `1` | — | p9 Thm 14: K^{−1} the unique nontrivial exponent at zero force [p9:758-796]; fuzzer −1.002 [REPORT.md:281] |
| | hybrid | refused (no second moment) | — | — |
| Adam `Elementwise` | slow / hybrid / fixed | `B^(1/2) D^(-1/2)` / `B^(1/2) D^(-1/2)` (all three) | not an LMO: not covered | fixed 0.50 / −0.53 [REPORT.md:283] |
| SGD `Identity` (linear reference) | slow (heavy ball) | `B^2 D^(-3/2)` / `B^-1 D^(1/2)` | not covered | — |
| | fixed | `B D^(-1/2)` / `D^(-1/2)` | — | — |
| | hybrid | refused | — | — |
| `Sphere(MUON / LION / ADAM)`, normalised step | forced fixed | lr `undetermined (... underived)`, wd `None` | no manifold result (§6) | — |

Muon's executed momentum is the constant `Orthogonal.momentum` (calculus.py:1398, `filtered` ignores `betas`), so
no Muon or Scion step executes a moving β1; the slow refusal is that mismatch, reported through the filter check. A
probe whose momentum follows β1 (EMA form) gives `B D^-1` / wd `1`, as sign.

## 3. Two questions, two families

- **Paper:** fixed problem (L, μ, ρ, σ* independent of T at a fixed model, [main:379, 383]), T → ∞; choose parameters that make a
  worst-case *upper bound* on E[f(x_K) − f*] reach the best rate. ε → 0, so noise must be averaged (α ~ ε²σ⁻²) and the
  travel lr·K must grow like log(1/ε)/μ (contraction, [main:1586-1590]).
- **Engine:** `ISO_HORIZON` (sde.py:90) in the weak-force family: the trajectory at (B, D) matches the base run in
  t = k/K; travel lr·K and memory fraction are fixed choices, "not by itself a claim of final-loss optimality".
- **Disjoint domains** *(derived here)*. In the weak-force family put f_T = s f, s = T^{−1/2}, σ fixed: μ-KL is
  scale-invariant (‖∇(sf)‖_* ≥ μ(sf − sf*)), L → sL. The corollary's third term over the loss scale sΔ is
  T^{(1−b)/6} → ∞: the bound is vacuous there. Conversely the paper's family is outside the engine's weak-force premise
  (fuzzer A3, [REPORT.md:234]). Both can be right; neither tests the other.
- **Where they coincide:** slow memory with a normalised step. Under weak force (p9 Thm 14, engine `B D^-1`) and under
  a fixed force (drift sign(A): p15 (4.7), η ~ K^{−(1−u)} with u = 0 [p15:438]) lr ~ K^{−1}. The paper's log T factor
  is exactly what converts a fixed-horizon trajectory into a converging one.
- **Where they part:** with any faster clock, a fixed force saturates the response, so lr ~ K^{−1} for every α (the
  paper); weak force keeps it linear, so lr depends on the clock (§7).

## 4. Mismatches, classified

| # | mismatch | class | reason |
|---|---|---|---|
| M1 | 1 − β1: engine slow B/D vs paper B·D^{−2/3} (const at b = 2/3) | differing assumption | different family and question (§3). In the paper's family a slow clock keeps a momentum lag 8Lβη/(αμ) ~ (L/μ²)·log(1/ε) in the bound [main:1514], so it cannot reach ε → 0; in the engine's the paper's clock gives a different (memoryless-in-t) trajectory |
| M2 | lr: paper K^{−1}·log(1/ε); engine slow sign / LMO B/D | agree on the power | the log is the convergence factor (§3) |
| M3 | lr at the paper's own point (α const = fixed memory): paper K^{−1}, engine Undetermined, fuzzer (B/D)^{1/2} | engine gap (A10) + differing assumption | the engine refuses; once derived (Q1 / §7) its weak-force answer K^{−1/2} differs from the paper's fixed-force K^{−1} for a stated reason |
| M4 | slow Muon / Scion refused | engine gap | constant executed momentum (§2) |
| M5 | lr·wd = β ~ 1/K vs engine `weight_decay_decoupled` B/D | agree | both fix the decay horizon in t (p15 (4.10) [p15:515], p9 (50) [p9:1430]) |
| M6 | wd: paper 1/η ~ 1/log T; engine (slow sign / LMO) `1` | agree up to the log | §5 |
| M7 | optimal batch T^{2/3} (T^{1/2} nonconvex) vs none | differing question, no gap | batch is an input axis; the paper's batch is the edge of a flat region of a bound and needs L, μ, ρ, σ* (constant estimation, out of scope). The engine's only batch thresholds are validity conditions (B vs √D skew regime, sde.py:159; offset certificate, sde.py:390), a coincidence of exponent with T^{1/2} |
| M8 | global A1 + A3 | paper error | §8 |

## 5. The tightened family and w *(derived here)*

Claim (external, unverified): bsz ~ T^b, steps ~ T^{1−b}, α ~ T^{b−2/3}, lr ~ T^{b−1}, wd ~ T^{−w}, and w = 0 forced.

- α, steps, lr: confirmed for 0 ≤ b ≤ 2/3 (§1), lr up to log T.
- With lr = βη and β = lr·wd: lr ~ T^{b−1} and β ~ 1/K = T^{b−1} give wd ~ T^0, so *inside the main-text statement*
  (c a numerical constant, η = Õ(1/μ) [main:271]) w = 0 (wd ~ 1/log T). The strategies keep η fixed [main:526, 546].
- The full theorem does not force it. c > 0 is free [main:1455]; every error term depends on β, η only through βη
  [main:1505-1514], and on c only through e^{3c/2}, e^{3c}, bounded for c ≤ 1. Take c = T^{−w}, w ≥ 0: η ∝ T^w log T,
  lr = βη unchanged, α and K unchanged up to e^{3c} → 1. So every w ≥ 0 satisfies the full theorem; w < 0 (c → ∞)
  breaks it through e^{3c}.
- w = 0 *is* forced once A3 is assumed only where the proof uses it (the η-ball, §8) at a fixed μ: the ball must not
  grow. In Kovalev's star-convex theorem the radius is lr/(lr·wd) = η/β ≥ ‖x*‖ [tr:356-358] and the bound grows with it
  [tr:365-370], so his corollary's radius D = ‖x*‖ (η = βD [tr:393]) is the bound's best: w = 0 there too.
- Engine: slow sign / LMO gives lr ∝ B/D, lr·wd ∝ B/D, so wd fixed: w = 0, from `ISO_HORIZON`, not from either paper.

## 6. Manifold-constrained variant

Neither TeX mentions a manifold, sphere or Stiefel set (case-insensitive grep: 0 hits in every file). SCG is a
*convex ball* constraint by Frank–Wolfe averaging (iterates inside the η-ball, [main:1350-1356]); Kovalev's constrained
variant is a convex regulariser, e.g. weight clipping [tr:694-704]. So the task's "manifold-constrained variant" claim
has no source; record it as absent. The engine's nearest objects:

- `Sphere` / `Manifold` (fixed radius, retraction): the radius replaces weight decay (`Assignment.weight_decay` →
  None, calculus.py:2462; CLAUDE.md recipe step 6). SCG's analogue is its equilibrium radius η = 1/wd, held fixed at
  w = 0 (§5).
- `SpectralBall` (projection, raw steps): decay stays the optimizer's, which is SCG's structure with a hard ball.
- Batch / duration on the sphere: a normalised sphere step is forced to fixed memory (`Assignment.memory_class_for`,
  calculus.py:2428-2432), overriding a declared slow inner, so it is Undetermined. §7 says a slow clock would give B/D.

## 7. Resolved heuristically: a normalised step after an EMA of any clock *(derived here)*

Step x ← x − η N(m), N degree 0 in its own argument (sign, polar, m/‖m‖: `normalises_after_filter`), m a
bias-corrected EMA of clock h1 = 1 − β1 ∈ [B/D, 1], weak force A = σD^{−1/2}, gradient noise σB^{−1/2}.
Then sd(m) ~ σB^{−1/2}h1^{1/2}, so the state's SNR is (B/(D h1))^{1/2} ≤ 1 and the mean response is linear:
E N(m) ~ (B/(D h1))^{1/2}. The step covariance is correlated over 1/h1 steps, so over K = D/B steps it sums to K/h1
(p15 (4.9) at h1 = 1/K). Drift ηK(B/(Dh1))^{1/2} and diffusion η²K/h1 are both Θ(1) iff

  **η ∝ (h1 · B/D)^{1/2}** (exponent ½(H + clock1)).

Checks: h1 = B/D gives B/D (engine slow, p9 Thm 14); h1 = 1 gives (B/D)^{1/2} (fuzzer A10's B^{+0.48..0.51},
K^{−0.56..0.57}). At the paper's clock h1 = B·D^{−2/3} it gives **B·D^{−5/6}**: not the paper's K^{−1}, because the
paper's fixed force saturates the response (§3). Rigour = Q1 extended (below). Adam is excluded: m/√v is linear in m.

## 8. Paper error: global μ-KL with Lipschitz gradients forces a constant f *(derived here)*

A1 [main:187-193], A2 [main:196-200] and A3 [main:206-210] hold "for all x". Let g = f − f* and x0 with g(x0) > 0.
On the unit-speed Euclidean ascent curve γ' = ∇g/‖∇g‖₂, (g∘γ)' = ‖∇g‖₂ ≥ ‖∇g‖_*/ρ ≥ (μ/ρ)g, so g(γ(s)) ≥ g(x0)e^{μs/ρ}
(the curve exists for all s: g > 0 on it gives ∇g ≠ 0 by A3, and it is 1-Lipschitz). A1 with norm equivalence makes
∇g Euclidean-Lipschitz (constant C), so g(γ(s)) ≤ g(x0) + ‖∇g(x0)‖₂s + Cs²/2. Contradiction: f ≡ f*. The theorem is
vacuous as stated.

The proof uses A3 only at iterates [main:1496], which lie in the η-ball [main:1356]. With A3 on that ball, the
contraction needs μη·c/(2e^{3c/2}) ≥ log(2Δ/ε) [main:1586], i.e. μη ≥ 3e·log(2Δ/ε) ≈ 8.2·log(2Δ/ε) at the best c = 2/3.
For f = ‖x‖₂²/2 in the Euclidean, ℓ∞ or spectral norm, the point x = η·(an extreme point with ‖x‖_*‖x‖ = ‖x‖₂²) gives
μη ≤ 2, so quadratics never qualify. The rates hold only for objectives sharp at the radius scale. The paper's
empirical μ (Fig. 1, [main:218-224, 231]) is fitted along one run, so it says nothing about how μ moves with T.

## 9. Open questions (for the pro queue)

**Q1′ (extends fuzzer Q1 [REPORT.md:287-302] to every clock).** Let x_{k+1} = x_k − η N(m_k), m_k = (1−h)m_{k−1} +
h g_k (bias-corrected), g_k = H(x_k − x*) + ξ_k B^{−1/2}, ξ_k iid N(0, σ²I), N entrywise sign or polar on n×m
matrices. Family indexed by D = BK: σ, x0 − x* fixed, H = H0·D^{−1/2}, h = h0·K^{−a}, a ∈ [0, 1]. Prove: with
η = c·K^{−(1+a)/2}, t ↦ x_{⌊tK⌋} converges weakly to an SDE with nonzero drift and diffusion; for a = 1 to p9's augmented
OU system. Hence lr ∝ (h·B/D)^{1/2}. Or refute (a counterexample law or a value of a).

**Q2 (is the paper's momentum clock necessary?).** Class 𝓕: f on ℝ^d satisfying A1, A2 and A3 restricted to the
ball ‖x‖ ≤ η, with L, μ, ρ, σ* fixed; SCG [main:162-174] with constant α, β, η, BS = T^b, 0 < b < 2/3. The paper shows
sup_𝓕 E[f(x_K) − f*] = Õ(T^{−1/3}) at α ~ T^{b−2/3}. Prove or refute: for every δ > 0, if α ≤ T^{b−2/3−δ} or
α ≥ T^{b−2/3+δ}, then inf_{β,η} sup_𝓕 E[f(x_K) − f*] ≥ c·T^{−1/3+δ'} for some δ' > 0. Also: is 𝓕 nonempty with
μη ≥ 3e·log(2Δ/ε) as ε → 0 at fixed L/μ² (§8)?

## 10. Engine changes implied (for todo, optimizer-calculus upgrade)

- Derive lr ∝ (h1·B/D)^{1/2} for steps normalised after their filter at any first clock h1 ∈ [B/D, 1] (closes A10,
  covers B·D^{−2/3}); gate on Q1′.
- Make Muon's and `Dual`'s executed momentum follow the emitted β1 (today the constant `Orthogonal.momentum`), or
  refuse a slow class with that reason, not "filter not geometric".
- Stop `Assignment.memory_class_for` forcing fixed memory on normalised sphere steps over a declared slow inner.
- Emit `weight_decay_decoupled` = B/D even when lr is Undetermined: the shrinkage clock does not depend on the response.
- State in `ISO_HORIZON` that a fixed problem with T → ∞ (the SCG papers' family) is outside it: there lr carries
  log(1/ε) and the memory must be o(run) (with fuzzer A3).
- No optimal-batch statement: batch stays an input axis.

## 11. Findings summary

- SCG (2603.21191) and the engine agree on lr·wd ∝ 1/steps (decay horizon fixed in normalised time) for every LMO step.
- They agree on lr ∝ 1/steps for a normalised step after a slow EMA; the paper's extra log(1/ε) is its convergence
  factor. Weight decay is fixed (w = 0) on both sides, up to that log.
- They disagree on momentum: paper 1 − β1 ~ B·D^{−2/3} (const at BS ~ T^{2/3}), engine slow B/D. Different questions:
  the paper minimises a worst-case bound for a fixed problem as T → ∞; the engine matches trajectories under weak
  force. Each side's guarantee is vacuous in the other's family.
- At the paper's own point (fixed memory) the engine refuses Muon / sign (A10). A short derivation gives
  lr ∝ (h1·B/D)^{1/2} under weak force (fuzzer: K^{−0.57}); the paper's fixed force gives K^{−1}.
- w = 0 is forced by the main-text theorem and by Kovalev's radius ‖x*‖, not by Islamov's full theorem (any w ≥ 0).
- Paper error: global μ-KL plus Lipschitz gradients forces a constant f; on the iterate ball the theorem needs
  μη ≳ 8 log(2Δ/ε), which no quadratic meets.
- "Optimal batch ∝ T^{2/3}" is the upper edge of a flat region of a bound; the engine has no optimal batch, by design.
