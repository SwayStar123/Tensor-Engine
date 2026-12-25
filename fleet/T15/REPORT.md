F200-T15 | DONE | Sparse-exposure law derived and checked in numpy (closed-form operand E[v|live] = E g² (β2 + (1−β2)/q)); δ, η shown unnecessary for the run-averaged reading, not derived as numbers; nothing implemented in the engine

# F200-T15: sparse-exposure rule for a routed member below the selection tail

Base: master bbf02df. Deliverable is a derivation and a numpy check (`check_sparse_exposure.py`, log
`check_output.txt`). No engine, test or doc file is edited, so no refusal is removed by this branch.

Not done / not verified:
- The "~590 release cells" count was not reproduced (no release sweep was run here).
- The rule is not in the engine or the verified core; no Lean statement was written or built.
- The check is a scalar Monte Carlo of the stated process, not of the shipped code path or of a trained MoE.
- δ and η are not derived as numbers (section 4 says what replaces them and what stays open).

## 1. Setting and premises

A member is selected at each of the step's P positions independently with probability p (balanced exposure: p = k / N),
independently across steps. c = P p. Its gradient under a mean-reduced loss is g = (1/P) Σ_{i ≤ n} x_i, n ~ Binomial(P, p),
x_i i.i.d. per coordinate with mean μ and variance σ², ρ = μ/σ. Premises beyond `BALANCED_EXPOSURE`:

1. Selection independent across positions and steps (control: clumped selection breaks E g² by 5.7x).
2. The optimizer's moments step on the member's zero gradient at unselected steps (torch's dense Adam; control: a lazy
   optimizer breaks the operand law by 16x at c = 0.03). A lazy optimizer reads |g_live| always (E^0 B^-1 at every c).
3. Gradient statistics stationary over the memory window 1/(1−β2).

## 2. Exposure and gradient moments (exact at every c, no regime split)

- Live chance q = 1 − (1−p)^P, between c/(1+c) and min(1, c) (Bernoulli's inequality).
- Own batch E[n | live] = c/q, between max(1, c) and 1 + c. Own steps q T. Own tokens c T = p D in every regime.
  Dense (c ≫ 1): batch c, steps T, the engine's present reading (`Exposure.seen`). Sparse (c ≪ 1): batch 1, steps
  p D: the member's batch stops shrinking and its horizon K_e = q T shrinks instead.
- E g = p μ. E g² = (c/P²)(σ² + μ²(1 − p + c)).
- Per-step SNR (E g)²/Var g = c ρ² / (1 + (1−p) ρ²) < c/(1−p) for every ρ: linear in c with no break, and below one
  routed token per step the gradient is noise-dominated whatever the token SNR (the selection's own Bernoulli noise).
  Run SNR = T times that: a function of the token exposure p D only.

SGD is linear in g, so its drift lr T p μ and diffusion follow from these moments at every c: no eps, no regime.

## 3. Adam's eps operand and lr

Stationary EMA v_t = β2 v_{t−1} + (1−β2) g_t². At a live step the current gradient is live and the past is unconditioned:

    E[v | live] = (1−β2) E g²/q + β2 E g² = E g² (β2 + (1−β2)/q).

One closed form covering three regimes, K2 = 1/(1−β2):

| regime | condition | operand √E[v\|live] | exponent in c at fixed P |
|---|---|---|---|
| dense | c ≳ 1 | √(E g²) | 1/2 noise-dominated, 1 signal-dominated (crossover c* = 1/ρ² + 1 − p) |
| sparse, slow memory | 1/K2 ≪ q < 1 | √(E g²) = √(c (σ²+μ²))/P | 1/2: the dense noise-dominated exponent continues |
| sparse, fast memory | q ≪ 1/K2 | √(1−β2) √(σ²+μ²)/P | 0: E^0 B^-1 (todo's sparse-regime line), times the β2 clock^1/2 |

So the eps crossover sits at q K2 = 1, not at c = 1, and not at c = 8 ln(100 N T): a member whose dense rule is
noise-dominated keeps its eps exponent down to q = 1 − β2. A signal-dominated dense rule crosses first at c* ≥ 1 − p (its
location needs ρ, an undetermined constant; its existence and the bound are structural).

lr (sign-like step m/√v, eps → 0): slow memory, drift per step lr E g/√(E g²), the dense law. Fast memory, each live step
is a lone burst of total displacement lr G sign(g_live), G = (1−β1)/(√(1−β2)(1 − β1/√β2)) (needs β1 < √β2), so drift per
step is lr q G E sign(g_live): exponent 1 in c against the dense noise-dominated 1/2. The lr's exposure factor therefore
steepens by c^-1/2 below q K1,2 = 1, and G carries the β clocks.

## 4. The tail constants δ = 1/2, η = 1/100

- **Not needed for a running moment.** `LIMITING_MEMBER_TAIL` asks every member's count at every step to be within
  (1 − δ) of c. The operand is an average over the memory window, and its mean is exact at every c (section 3). What
  replaces δ is a derived fluctuation: Var v/(E v)² = ((1−β2)/(1+β2)) (E g⁴/(E g²)² − 1), about κ_live/(2 K2 q) when
  sparse. Effective sample count 2 K2 q/κ_live, in place of the per-step c.
- **Per-step reading (fixed memory).** The run's displacement averages over the N T (member, step) pairs; it is not a
  maximum, so no union bound applies to it. The mean amplification of a count shortfall is
  E[(n/c)^-1/2 | live] = 1 + 3(1−p)/(8c) + r, with 0 ≤ r ≤ 1/c² checked on c = 8..64 (exact binomial sums; not
  proved). The correction is O(1/c) with no ln(N T).
- **Bound from structure for δ.** A count at (1 − δ) c moves a noise-dominated operand by √(1−δ), so the step by at
  most (1−δ)^-1/2: any fixed δ < 1 preserves exponents; δ = 1/2 is the choice "amplification ≤ √2".
- **Open.** η is a confidence level and is not derivable; it is only removable (above). A guarantee uniform over the N
  members (the limiting unit, #454) for the windowed operand needs a tail bound on v, heavier than Gaussian when sparse:
  not derived here.

## 5. Check (`python fleet/T15/check_sparse_exposure.py`, ~4 min, numpy only, exit 0)

50,000 scalar Adam chains, 4,000 measured steps, β = (0.9, 0.99), P = 64, ρ = 0.3, c from 16 to 2e-4 (q K2 from 100 to
0.02). Every law within its tolerance (3%; 8% under c = 0.01; 10% drift): q, c/q, E g, E g², E[v | live], Var v, both
drift limits. Operand exponent: 0.699 measured against 0.699 dense, 0.042 against 0.045 sparse-fast; sparse-fast drift
exponent 0.956 (law 1; finite q K2 = 0.3 at the upper point). Negative controls, same comparator, all rejected: the
dense operand reading in the sparse regime (4.3x, 52x), the slow-memory drift reading (0.12x), lazy moments (16x),
clumped selection (5.7x), the amplification coefficient 1/2 for 3/8.

## 6. Claim statement (proposed, `tensor_engine/claims/routing.py`, beside `ROUTED_EFFECTIVE_POSITIONS`)

> `sparse_exposure_operand` (exact under its premises). A member selected independently with probability p at each of
> P positions per step, its gradient the 1/P-reduced sum of n ~ Binomial(P, p) i.i.d. token gradients (mean μ, variance
> σ²), has E g = p μ, E g² = (c/P²)(σ² + μ²(1 − p + c)), c = P p, and live chance q = 1 − (1−p)^P with
> c/(1+c) ≤ q ≤ min(1, c). A stationary second-moment EMA of rate β2 that reads the zero gradients has, at a live step,
> E v = E g² (β2 + (1−β2)/q). Its exponent in c is that of E g² where q ≥ 1 − β2 and that of E g²/q below.

## 7. Code location and the refusal it replaces

- Refusal: `route.SelectionTail.refusal`, "the reference/target build lies outside it" (`_inside`, the region
  c ≥ (2/δ²) ln(N T/η)), and `sde.schedule`'s refusal of a co-scaled eps where the exposure unit is missing (todo, "Routed
  ε in the sparse regime").
- Rule: `sde.Exposure.seen` / `seen_scale` read the own batch c/q and own steps q T; the eps and lr rows take a
  crossover at q K2 = 1 (`crossover.composed`, as `route.coherence_crossovers` does for P_eff), which moves with the β2
  clock along batch and duration under slow memory. `core.schedule` reads the exposure, so the rule lands in the verified
  core, not in Python.
- `assumptions.py:1893` (`TAIL_SHORTFALL`, `TAIL_CHANCE`) and the region test retire for the run-averaged operand; they
  stay only where a uniform every-member guarantee is wanted. Coupled L2's operand g + λW stays unlocated.
- New stated premises: zero-gradient moment steps, selection independent across steps, stationarity over the window.
