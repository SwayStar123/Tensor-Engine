# SCG batch / duration rules against the engine (arXiv 2603.21191, 2503.12645)

Interpretive note (task 73, item 3). Paper entries: `docs/papers/scg_batch.md`, `docs/papers/scg_trust_region.md`.
Anchors: `[main:N]` = `references/papers/scg_batch/main_arxiv.tex:N` (Islamov et al.); `[tr:N]` =
`references/papers/scg_trust_region/main.tex:N` (Kovalev); `[p9:N]`, `[p15:N]` =
`origin/pro-answers:pro_answers/p9.txt`, `p15.txt`; `[REPORT.md:N]` = `results/fuzz/REPORT.md`. Derivations marked *(derived here)* are ours, unreviewed.

## 0. Dictionary

| paper | engine |
|---|---|
| α, momentum weight on the new gradient [main:169] | 1 − β1 |
| β, Frank–Wolfe step [main:171]: per-step shrinkage | lr · wd (`weight_decay_decoupled`) |
| η, ball radius [main:171] | 1 / wd (decoupled AdamW convention; scion_lmo.md "weight-decay link") |
| β η | lr |
| T = K B S tokens, BS tokens per step [main:293] | D, B (steps D/B) |
| SCG with ℓ∞ / spectral LMO [main:557], filter a plain EMA [main:169] | `Dual(kind="sign")` / `Orthogonal` (Muon, Nesterov filter) and `Dual` kinds; sign-of-EMA = Lion only at β1 = β2 (Lion's argument filter, calculus.py:1144) |

## 1. The paper's prescription at BS ~ T^b *(derived here from its own statements)*

Full theorem [main:1454-1473]: β = c/K, η = (2e^{3c/2}/(μc))·log(2Δ/ε), α = min{1, (εμ)²/((32ρσ)²e^{3c})},
σ² = σ*²/(BS) [main:242]. Corollary [main:302-311]: ε = max{LBS/(μ²T), (Lρ²σ*²/(μ⁴T))^{1/3}, ρσ*/(μ(T²BS)^{1/6})}
up to constants and logs (the full statement [main:1600-1605] drops the log its proof carries [main:1616, 1621]). With
BS = T^b the three terms are T^{b−1}, T^{−1/3}, T^{−(2+b)/6}:

| b | ε | α | β = lr·wd | lr = βη | wd = 1/η |
|---|---|---|---|---|---|
| 0 ≤ b ≤ 2/3 | T^{−1/3} | T^{b−2/3}, i.e. B·D^{−2/3} | c/K = T^{b−1} | 2e^{3c/2}log(2Δ/ε)/(μK) ~ T^{b−1}·log T | μc/(2e^{3c/2}log(2Δ/ε)) ~ 1/log T |
| b = 2/3 (BST [main:364-366]) | T^{−1/3} | min{1, Const} [main:357] (= 1 at the paper's prefactor, papers 9a.2) | 1/K [main:350] | same | same |
| b > 2/3 | T^{b−1} | 1 (clipped: no momentum) | 1/K | same | same |

So the task's α ~ T^{b−2/3} (0 ≤ b ≤ 2/3) checks out. In tokens, the momentum memory BS/α ~ T^{2/3} is independent of
b: a vanishing fraction T^{−1/3} of the run. In engine monomials the clock is B·D^{−2/3}: between fixed (1) and slow
(B/D) for every b < 2/3, equal to fixed at the BST point. It is never the engine's slow class.

## 2. Per transform × memory class

Engine: `schedule(transform_rule_data(T, memory_class=m), TrainingScale.weak_force())`, run 2026-11-05 on `cl-scg-batch`.

| transform | class | engine lr / wd (weak force) | paper | p9 / p15 / fuzzer |
|---|---|---|---|---|
| Muon `Orthogonal` | fixed (default) | `undetermined (transform muon fixed-beta stationary response and integrated covariance are underived)` | at b = 2/3 this is the paper's class: lr ~ K^{−1} | fuzzer A10: (B/D)^{1/2}, B^{+0.51}, K^{−0.56} (μ = 0.5) [REPORT.md:241, 302] |
| | slow | `B D^-1` / `1` (executes and declares β1) | — | — |
| | hybrid | `ValueError: second_moment_normalised: transform muon has no running second moment` (the constructor `Orthogonal(memory_class="hybrid")` refuses earlier, calculus.py:1317) | — | — |
| `Dual` spectral / columns / rows | fixed (default) | as Muon fixed (`transform dual ...`); task 79: columns / rows `B^(1/2) D^(-1/2)` / `B^(1/2) D^(-1/2)` | as Muon | — |
| | slow (`memory_class="slow"`) | as Muon slow | — | — |
| `Dual` sign | fixed | as Muon fixed; task 79: `B^(1/2) D^(-1/2)` / `B^(1/2) D^(-1/2)` | as Muon | — |
| | slow | `B D^-1` / `1` (executes β1; the β1 check still skips it, M9) | — | — |
| Lion / sign `Elementwise(damped=False)` | fixed (default) | `undetermined (transform lion fixed-beta ...)`; task 79: `B^(1/2) D^(-1/2)` / `B^(1/2) D^(-1/2)` under stated certificates | at b = 2/3: lr ~ K^{−1} | A10: B^{+0.48}, K^{−0.57} |
| | slow | `B D^-1` / `1` | — | p9 Thm 14: K^{−1} the unique nontrivial exponent at zero force [p9:758-796]; fuzzer −1.002 [REPORT.md:281] |
| | hybrid | refused (no second moment) | — | — |
| Adam `Elementwise` | slow / hybrid / fixed | `B^(1/2) D^(-1/2)` / `B^(1/2) D^(-1/2)` (all three) | not an LMO: not covered | fixed 0.50 / −0.53 [REPORT.md:283] |
| SGD `Identity` (linear reference) | slow (heavy ball) | `B^2 D^(-3/2)` / `B^-1 D^(1/2)` | not covered | — |
| | fixed | `B D^(-1/2)` / `D^(-1/2)` | — | — |
| | hybrid | refused | — | — |
| `Sphere(MUON / LION / ADAM)`, normalised step | forced fixed | `schedule` (via `parameter_schedules`): lr and wd `undetermined (transform … fixed-beta … underived)`; the parameterize path's `Assignment.weight_decay` is `None` | no manifold result (§6) | — |

Wherever lr is determined, lr·wd (`weight_decay_decoupled`) = `B D^-1`, 1 − β1 = `B D^-1` (slow) or `1` (fixed, hybrid).
Paper column: §1. Slow `Orthogonal` and slow `Dual` execute and declare the emitted β1 (`Orthogonal._mu`; fixed memory keeps
`momentum` = 0.95), so slow Muon and every slow `Dual` kind derive. `_filter_gain`, the only place β1 is checked, still
runs only when output[0] or damping[0] is nonzero (sde.py:558): sign checks nothing, which is benign for a β1-geometric
filter and unchecked otherwise, as slow Lion's, which tails at β2 (M9).

## 3. Two questions, two families

- **Paper:** T → ∞ at a fixed model: L, μ fixed, ρ moves with batch [main:533], σ* assumed size-independent
  [main:383] (across sizes L, μ, ρ are measured per size [main:379]). It chooses parameters that make a worst-case
  *upper bound* on E[f(x_K) − f*] reach the best rate. ε → 0, so noise must be averaged (α ~ ε²σ⁻²) and the travel
  lr·K must grow like log(1/ε)/μ (contraction, [main:1586-1590]).
- **Engine:** `ISO_HORIZON` (sde.py:90) in the weak-force family: the trajectory at (B, D) matches the base run in
  t = k/K; travel lr·K and memory fraction are fixed choices, "not by itself a claim of final-loss optimality".
- **Disjoint domains** *(derived here)*. In the weak-force family put f_T = s f, s = T^{−1/2}, σ fixed: μ-KL is
  scale-invariant (‖∇(sf)‖_* ≥ μ(sf − sf*)), L → sL. Over the loss scale sΔ the corollary's third term is
  T^{(1−b)/6} → ∞ and its second O(1): the paper's bound is vacuous there. In the paper's family the engine's
  weak-force premise fails (fuzzer A3, [REPORT.md:234]): its rule is inapplicable, not wrong. Neither tests the other.

## 4. Mismatches, classified

| # | mismatch | class | reason |
|---|---|---|---|
| M1 | 1 − β1: engine slow B/D vs paper B·D^{−2/3} (const at b = 2/3) | differing assumption | different family and question (§3). In the paper's family a slow clock (α = 1/K, β = c/K) leaves the momentum lag 8Lβη e^{3c/2}/(αμ) = 8cLη e^{3c/2}/μ ~ (L/μ²)·log(1/ε) in the bound [main:1514], so it cannot reach ε → 0 (the noise term 2βηρσ/α = 2cηρσ*(BS)^{−1/2} vanishes for b > 0). In the engine's the paper's clock gives a different trajectory |
| M2 | lr: paper K^{−1}·log(1/ε) at its clock B·D^{−2/3}; engine K^{−1} only at the slow clock B/D | differing assumption | same power, different clocks. The paper never prescribes a slow EMA; its K^{−1} holds at its own clock because a fixed force saturates the normalised response (p15 (4.7) [p15:437-438]: η ≍ s_B^{−1}K^{−(1−u)} for a fixed nonzero normalised mean; its u = 0 case is K^{−1} at fixed B). The engine's K^{−1} needs the slow clock under weak force (p9 Thm 14); at a faster clock it gives (h1·B/D)^{1/2} (heuristic, §7). The log is the paper's convergence factor |
| M3 | lr at the paper's own point (α const = fixed memory): paper K^{−1}, engine Undetermined (task 79: (B/D)^{1/2} for sign, Lion, `Dual` lines and exact-polar Muon; quintic Muon still Undetermined), fuzzer (B/D)^{1/2} | engine gap (A10) + differing assumption | the engine refused; the heuristic §7 gives K^{−1/2} under weak force, against the paper's fixed-force K^{−1} |
| M5 | lr·wd = β ~ 1/K vs engine `weight_decay_decoupled` B/D | agree, slow class only | both fix the decay horizon in t (p15 (4.10) [p15:515], p9 (50) [p9:1430]). At the paper's own point (fixed memory, b = 2/3) the engine refused (A10): an engine gap, closed by task 79 except quintic Muon (M3) |
| M6 | wd: paper 1/η ~ 1/log T; engine slow sign, slow Muon and slow `Dual` `1` | agree up to the log, slow class only | §5; fixed memory as M5 |
| M7 | optimal batch T^{2/3} (T^{1/2} nonconvex) vs none | differing question, no gap | the paper's T^{2/3} is the upper edge of the flat regime 2 of its bound, [(μρσ*/L)², (Tμρσ*/L)^{2/3}] [main:330], chosen for "balancing final performance and hardware efficiency" [main:335-348]; the nonconvex T^{1/2} is the same construction on uSCG's stationarity bound [main:1646-1670]. Both need L, μ, ρ, σ* (constant estimation, out of scope). Batch is an input axis; the engine's only batch thresholds are validity conditions (B vs √D skew regime, sde.py:159; offset certificate, sde.py:390), a coincidence of exponent with T^{1/2} |
| M8 | A1 + A3 | paper error | §8 |

Engine gaps and bugs found on the way (no paper counterpart: the paper has no slow clock):

| # | issue | class | reason |
|---|---|---|---|
| M9 | the β1 check sits only in `_filter_gain`, gated off for output (0, 0) without damping (sde.py:558): a slow step with no gain test is derived unchecked (slow Lion's filter tails at β2) | engine gap | slow Muon / `Dual` executing a constant 0.95 is fixed (slow `Dual(sign)` is now β1-geometric); the unchecked cases left are slow Lion (`Elementwise`, β2 tail) and a rule-data override (`transform_rule_data(Dual(kind="sign"), memory_class="slow")`), which declares slow while executing the transform's own fixed class; same todo SCG line; the check for every non-fixed class is not a few lines |

## 5. The tightened family and w *(derived here)*

Claim (external, unverified): bsz ~ T^b, steps ~ T^{1−b}, α ~ T^{b−2/3}, lr ~ T^{b−1}, wd ~ T^{−w}, and w = 0 forced.

- α, steps, lr: confirmed for 0 ≤ b ≤ 2/3 (§1), lr up to log T.
- With lr = βη and β = lr·wd: lr ~ T^{b−1} and β ~ 1/K = T^{b−1} give wd ~ T^0, so *inside the main-text statement*
  (c a numerical constant, η = Õ(1/μ) [main:271]) w = 0 (wd ~ 1/log T). The strategies keep η fixed [main:526, 546].
- Under the literal global A3 the full theorem does not force it. c > 0 is free [main:1455]; every error term depends
  on β, η only through βη [main:1505-1514], and on c only through e^{3c/2}, e^{3c}, bounded for c ≤ 1. Take c = T^{−w},
  w ≥ 0: η ∝ T^w log T, lr = βη unchanged, α and K unchanged up to e^{3c} → 1; w < 0 (c → ∞) breaks it through e^{3c}.
  But global A1 + A3 admit only constant f (`docs/papers/scg_batch.md` 9a.1), so this freedom is vacuous.
- Under A3 on the η-ball (the only non-vacuous reading; the proof uses A3 nowhere else, §8) at a fixed μ, w = 0 is
  forced, by §8's unreviewed argument, which also leaves only vanishing-Δ problems in the class. With ℓ = log(2Δ/ε) and c = T^{−w}, μη/2 = e^{3c/2}ℓ/c ≥ T^w ℓ, so §8's inequality
  Δ(e^{μη/2} − 1) ≤ √(2LΔ)·η/2 + Lη²/8 gives (2Δ/ε)^{T^w} ≤ 1 + poly(T, ℓ): ℓ = O(T^{−w} log T) → 0 for w > 0, i.e.
  Δ ≤ (ε/2)·e^{o(1)}, nothing left to optimise. At w = 0 the class keeps Δ ≲ ε^{0.80} ≫ ε (§8). Kovalev's η is the
  step radius (= Islamov's βη); in his star-convex theorem the ball radius is η/β = lr/(lr·wd) ≥ ‖x*‖ [tr:356-358]
  and the bound grows with it [tr:365-370], so his corollary's radius D = ‖x*‖ (η = βD [tr:393]) is the bound's best:
  w = 0 there too.
- Engine: slow sign, slow Muon and slow `Dual` give lr ∝ B/D, lr·wd ∝ B/D, so wd fixed: w = 0, from `ISO_HORIZON`, not
  from either paper. Fixed memory, the paper's own point: as M3.

## 6. Manifold-constrained variant

Absent from both papers (`docs/papers/scg_batch.md` 9b.1; refs.bib's "Riemannian manifolds" title is a citation only).
Engine analogues: `Sphere` (the fixed radius replaces decay, as SCG's η = 1/wd at w = 0) and `SpectralBall` (SCG's ball).

## 7. Heuristic: a normalised step after an EMA of any clock *(derived here)*

Step x ← x − η N(m), N degree 0 in its own argument (sign, polar, m/‖m‖: `normalises_after_filter`), m a
bias-corrected EMA of clock h1 = 1 − β1 ∈ [B/D, 1], weak force A = σD^{−1/2}, gradient noise σB^{−1/2}. Assumed:
per-entry Gaussian noise with a linear (Gaussian) susceptibility of N at SNR ≤ 1; for polar, Q1(iii)'s integrability.
Then sd(m) ~ σB^{−1/2}h1^{1/2}, so the state's SNR is (B/(D h1))^{1/2} ≤ 1 and the mean response is linear:
E N(m) ~ (B/(D h1))^{1/2}. The step covariance is correlated over 1/h1 steps, so over K = D/B steps it sums to K/h1
(p15 (4.9) at h1 = 1/K). Drift ηK(B/(Dh1))^{1/2} and diffusion η²K/h1 are both Θ(1) iff

  **η ∝ (h1 · B/D)^{1/2}**.

Checks: h1 = B/D gives B/D (engine slow, p9 Thm 14); h1 = 1 gives (B/D)^{1/2} (fuzzer A10's B^{+0.48..0.51},
K^{−0.56..0.57}). At the paper's clock h1 = B·D^{−2/3} it gives **B·D^{−5/6}**, not the paper's K^{−1} (M2). Rigour =
Q1′. Adam is excluded: m/√v is linear in m.
It gives lr from the clock under weak force; it says nothing about the loss-optimal clock.

**Why the measured fixed-problem clock is (B/K)^{1/2} at B = 1** *(heuristic, unreviewed; a numpy replica of the
harness)*.
Inverted at lr ∝ B/D the rule above gives h = B/D, a matching condition, not an optimum. (a) At lr = c/K, hK ≫ 1, the
path in t sees B, h only through hK and H·D^{1/2}, so h* = Γ(H²D)/K (force family: B/D). (b) Γ ∝ (H²D)^{1/2}: the
equilibrium variance ∝ c/(H(Dγ)^{1/2}), γ = hK, wants γ large; offsets dense at the reach c leave late-arrival loss
∝ γ^{3/2}/(cHD^{1/2})³. With equal |x0 − x*| entries the exponents move (Q3).
(a) and (b) hold at B = 1 (brute force: fixed family B^{+0.489} K^{−0.503}, difference 0.992; fixed tokens B^{+0.99}).
At B = 64 the brute force departs from (a) (numerical, unexplained): fixed tokens B^{−0.801 ± 0.004} in both families,
not +1; fixed family B^{+0.361} K^{−0.525} (difference 0.886, not 1); force family K^{−0.94}. h*K on those paths is
14–330 (14 at the fixed-token path's K = 256 end).

## 8. Paper error: A3 with A1 *(derived here; unreviewed statement)*

Globally, A1 + A3 admit only constant f (`docs/papers/scg_batch.md` 9a.1). The proof uses A3 only at iterates
[main:1496], inside the η-ball [main:1356], and the contraction needs μη·c/(2e^{3c/2}) ≥ log(2Δ/ε) [main:1586], i.e.
μη ≥ 3e·log(2Δ/ε) ≈ 8.2·log(2Δ/ε) at the best c = 2/3. Take A3 on the η-ball, A1 global, g = f − f*, Δ = g(x0),
‖x0‖ ≤ η/2. LMO-ascent steps from x0 (step → 0) have (g∘γ)' = ‖∇g‖_* ≥ μg and stay in the ball for path length
s ≤ η/2, so g ≥ Δe^{μs}. A1 with g ≥ 0 gives ‖∇g(x0)‖_* ≤ √(2LΔ) and g ≤ Δ + √(2LΔ)s + Ls²/2. At s = η/2:

  Δ(e^{μη/2} − 1) ≤ √(2LΔ)·η/2 + Lη²/8.

With μη ≥ 3e·log(2Δ/ε) the left side is ≥ Δ((2Δ/ε)^{3e/2} − 1) and grows faster in η than the right, so take
μη = 3e·log(2Δ/ε): the Lη² term gives Δ ≲ ε^{0.80}(L/μ²)^{0.20}·polylog (exponents (3e/2)/(1+3e/2) = 0.803,
1/(1+3e/2) = 0.197), the √(2LΔ) term the smaller ε^{0.89}(L/μ²)^{0.11}. From x0 = 0 the ascent runs path length η:
Δ(e^{μη} − 1) ≤ √(2LΔ)·η + Lη²/2, so Δ ≲ ε^{0.89}(L/μ²)^{0.11}·polylog (3e/(1+3e) = 0.891).
No fixed-Δ problem qualifies as ε → 0; the class is non-empty only with Δ → 0, and the exponent is attained by the
1-D g = L'(cosh μr − 1)/μ² with L' = L/cosh μη (g'' clamped outside the ball). The paper's own route (ζ-QC on a set
of diameter R, μ = ζ/R [main:229]) gives R ≥ 2η on the ball, so μη ≤ ζ/2 < 3e·log(2Δ/ε) for ζ ≤ 1, ε ≤ Δ. The
paper's empirical μ (Fig. 1, [main:218-224, 231]) is fitted along one run, so it says nothing about how μ moves with T.

## 9. Open questions (for the pro queue)

**Q1′ (any first-moment clock).** Let N be either entrywise sign on ℝ^d (d ≥ 1 fixed,
sign 0 = 0) or the polar map on ℝ^{n×m} (n, m fixed, min(n, m) ≥ 2; N(M) = UVᵀ for a thin SVD M = UΣVᵀ, defined
almost surely), and write V for that space with the Euclidean (Frobenius) inner product. Fix σ > 0, x0 ≠ x* in V, c > 0
and a self-adjoint positive definite linear operator H0 on V. For K → ∞ take any batches B = B_K ≥ 1, D = BK,
H = D^{−1/2}H0, and clocks h = h_K ∈ [1/K, 1] with hK → λ ∈ [1, ∞]. Iterate, for k = 0, …, K − 1,

  g_k = H(x_k − x*) + B^{−1/2}ξ_k, ξ_k iid N(0, σ²I_V); m_{k+1} = (1 − h)m_k + h g_k, m_0 = 0;
  x_{k+1} = x_k − η N(m_{k+1}).

(N is degree 0, so bias correction does not change the step.) Call a sequence of laws of X^K_t = x_{⌊tK⌋}, t ∈ [0, 1],
nondegenerate if it is tight in D([0, 1]; V) and every subsequential limit X has finite first moments and E X_t ≠ x0 and Cov X_t ≠ 0 for some
t. Prove: (i) η = c(h/K)^{1/2} gives a nondegenerate sequence; (ii) η = c(h/K)^{1/2}·r_K gives X^K → x0 in law when
r_K → 0, and non-tight laws when r_K → ∞. Hence lr ∝ (h·B/D)^{1/2} uniquely. Or
refute (a counterexample λ, H0 or sequence h_K). *Answered: p16 (unverified) proves (i)–(ii), with B cancelling
exactly; for hK → ∞ the limit SDE depends on the subsequential limit of h.*

**Q2 (is the paper's momentum clock necessary?).** Fix d, a norm ‖·‖ on ℝ^d with dual ‖y‖_* = sup_{‖x‖≤1}⟨y, x⟩, and
L, μ, R, Δ, σ*, ρ > 0 with ‖x‖_* ≤ ρ‖x‖₂ for all x. Class 𝓕_B: pairs (f, oracle) with f differentiable on ℝ^d,
f* = min_{ℝ^d} f attained, and

  ‖∇f(x) − ∇f(y)‖_* ≤ L‖x − y‖ for all x, y ∈ ℝ^d;  ‖∇f(x)‖_* ≥ μ(f(x) − f*) for all ‖x‖ ≤ R;  f(0) − f* ≤ Δ;

the oracle returns at each query x an independent g with E g = ∇f(x) and E‖g − ∇f(x)‖₂² ≤ σ*²/B. Run, from x_0 = 0
with m_0 an oracle sample at x_0, for k = 0, …, K − 1: g_k an oracle sample at x_k; m_{k+1} = (1 − α)m_k + αg_k;
d_{k+1} any element of argmin_{‖d‖≤1}⟨m_{k+1}, d⟩ (the sup below includes the choice); x_{k+1} = (1 − β)x_k + βηd_{k+1} (so ‖x_k‖ ≤ η). Take a token budget T → ∞,
B = T^b with 0 < b < 2/3, K = T/B (rounded), α = min{1, T^a} with a ≤ 0. (𝓕_B always holds the constant f; §8's ascent from x_0 = 0, path length R, gives every
member g(0) = f(0) − f* with g(0)(e^{μR} − 1) ≤ √(2L·g(0))R + LR²/2.) Let E_T(a) = inf_{β ∈ (0, 1), η ∈ (0, R]} sup_{𝓕_B}
E[f(x_K) − f*] and e(a) = liminf_T −log E_T(a)/log T. Determine e; is it maximised exactly at a = b − 2/3? (Context:
the paper's bound does not apply here, since it needs μη ≳ log T, §8.) *Answered: p17 (unverified) shows the question is
ill-posed: the class admits a minimiser outside the ball, so e(a) = 0 for every a; SCG's α ~ T^(b−2/3) has no
lower-bound support.*

**Q3 (loss-optimal clock at fixed force, §7).** Q1′'s sign iteration with H = H0 fixed, η = c/K and the entries of
x0 − x* iid from a law with a positive continuous density at |·| = c: show the final-loss-optimal h is
Γ(D)/K·(1 + o(1)) with Γ(D) ≍ D^{1/2} as D → ∞ (h* ∝ (B/K)^{1/2}), and Γ ≍ D/log²D when every |x0 − x*| entry equals
one value below c.

## Open (todo, 2026-11-05)

For the optimizer-calculus upgrade; sources: §4 above and the β-clock check (findings 2026-11-05).

- Extend Q1 (A10): lr ∝ (h1·B/D)^1/2 for a step normalised after a filter of first clock h1 ∈ [B/D, 1] (heuristic,
  §7); gate on Q1′ (§9; prompt `results/pro_prompts/P16_normalised_step_any_clock.md`). Done (task 79, p16 unverified):
  `docs/research/optimizer_calculus.md`.
- Fuzzer-bug-fix task: `schedule` runs the β1 check (`_filter_gain`) only when output[0] or damping[0] is nonzero
  (sde.py:558). Repro: `_filter_gain(transform_rule_data(Elementwise(damped=False, memory_class="slow")), Mono.of(batch=1,
  tokens=-1))` returns "first-moment filter ... is not geometric in beta1" (Lion's tail rate is β2), yet `schedule` derives
  slow Lion. Checking every non-fixed class refuses slow Lion, so the check needs a per-transform statement of which beta
  its first-moment filter follows (a new declaration on the filter), not a gate change. Task 79: at the weak force
  every readout's filter is checked against its declared first clock (`sde._squared_weight_ratio`; slow Lion's follows
  β1); off it the gap stays.
- Sphere: derive slow normalised sphere steps (as slow Lion is) or refuse with the real reason
  (`Assignment.memory_class_for` forces fixed).
- Emit `weight_decay_decoupled` = B/D also when lr is Undetermined (the shrinkage clock does not use the response).
- With A3 / A5: `ISO_HORIZON` states that a fixed problem with T → ∞ is outside it; there the measured optimal slow
  1 − β is ≈ B^1/2 K^-1/2 at B = 1, not B/D (open, beside A3).
- β-clock check at B ≳ 50 (the paper's middle regime): the brute force already gives exponents at B = 64 (findings
  2026-11-05); what is missing is estimator power (heavy ball's null fires 0/20 at every planted offset), i.e. an
  optimum estimator robust to heavy ball's non-parabolic loss in β.
- Fixed Muon / `Dual` execute their constant `momentum` and ignore the emitted β1, while fixed Lion executes the
  emitted betas: a design asymmetry; unifying it changes the execution golden, so it goes with this upgrade.
- `parameter_schedules` refuses slow `Dual(sign)` at every rank: its vector block's cap is one (`Dual.cap`), read as a
  counted rank the lag count lifts; sign has no lift, so probably an over-refusal.
