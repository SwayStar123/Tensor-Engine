# F200-T11: steady-state alignment of momentum / EMA updates with the current gradient

Status: DONE (theory + numpy check; nothing in the engine, tests or docs changed). Base: master bbf02df.
Check: `python fleet/T11/check_momentum_alignment.py` (numpy only, ~1 min, exit code = number of FAILs; 0 FAIL here).

## Result

Setting. Gradients `G_t` of one parameter, wide-sense stationary: `E<G_t, G_{t-k}> = S rho(k)`, `S = E|G|^2`,
`rho(0) = 1`. `rho` is positive semidefinite, so `rho(k) = int cos(om k) dF(om)` for a probability measure `F`
(Herglotz). An update that is linear in past gradients, `u_t = sum_k w_k G_{t-k}`, has transfer function
`W(z) = sum_k w_k z^k`, and

    E<G_t, u_t> / S = sum_k w_k rho(k) = int Re W(e^{i om}) dF        E|u_t|^2 / S = int |W(e^{i om})|^2 dF.

**EMA** (`m_t = b m_{t-1} + (1-b) G_t`; SGD's buffer is `M = m/(1-b)`, Adam's numerator is `m`). With
`A(b) = sum_{k>=0} b^k rho(k)`:

    E<G_t, m_t> = (1-b) S A        E|m_t|^2 = S (1-b)/(1+b) (2A - 1)        cos = sqrt(1-b^2) A / sqrt(2A - 1)

(`cos` = ratio of expectations; the sample cosine concentrates on it when many coordinates contribute.)
`2A - 1 = int P_b dF` with the Poisson kernel `P_b(om) = (1-b^2)/(1 - 2b cos om + b^2) in [(1-b)/(1+b), (1+b)/(1-b)]`, so

1. `1/(1+b) <= A <= 1/(1-b)`: **the expected pairing is positive for every stationary gradient sequence**, including
   oscillating and rotating ones. SGD momentum: `E<G_t, M_t> = S A >= S/(1+b) >= S/2`, at least half the step-one
   pairing `S`.
2. `sqrt(1-b^2) <= cos <= 1`: writing `p = 2A - 1`, `cos = sqrt(1-b^2) (1+p)/(2 sqrt p)`, minimal at `p = 1`.
   **White noise is the worst case**; constant and exactly alternating gradients both give `cos = 1`.
3. Closed forms: AR(1) `rho(k) = r^k`: `cos = sqrt((1-b^2)/(1-b^2 r^2))`. Signal fraction `s` plus white noise
   (`rho(k) = s` for `k >= 1`; minibatch gradients, `s = |mu|^2 / (|mu|^2 + tr Sigma / B)`): `A = s/(1-b) + 1 - s`,
   and `cos -> sqrt(s)` as `b -> 1`. Rotation by `om` per step: `p = P_b(om)`, and `cos -> sin(om/2)` as `b -> 1`.

**Adam.** With `v` read at its stationary value `sigma_i^2` per coordinate (an approximation, good for `b2` near 1):
`E<G, u> = (1-b1) sum_i sigma_i A_i`, in `[(1-b1)/(1+b1), 1] x sum_i sigma_i`. Bias correction is a positive scalar.

**Lion** (`u = sign(b1 M + (1-b1) g)`, `M <- b2 M + (1-b2) g`). For jointly Gaussian coordinates
`E[g sign(c)] = sqrt(2/pi) sigma corr(g, c)`, so the pairing relative to step one (`E|g|`) is the filter cosine of
`W(z) = (1-b1) + b1 (1-b2) z / (1 - b2 z)`. `min_om Re W = (1-b1) - b1 (1-b2)/(1+b2)`: Lion pairs positively for every
spectrum **iff `b1 (1-b2) <= (1-b1)(1+b2)`** (true at (0.9, 0.99); false at (0.9, 0.5)).

## When alignment stays Theta(1) (non-laziness past step one)

- Gradients second-order stationary over the memory window `1/(1-b)`, enough coordinates for concentration, and
  **either** `b` fixed along the scaled axis (`cos >= sqrt(1-b^2)`, no condition on the autocorrelation at all),
  **or**, when `1-b -> 0` along an axis (the slow memory class, `calculus.MemoryClass`), the gradient keeps a Theta(1)
  share of its energy at frequencies `<~ 1-b`: signal fraction `s = Theta(1)`, or correlation time `>~ 1/(1-b)`.
- Lion additionally needs the positive-real condition above (or a spectrum away from `om = pi`).
- Zero-initialised buffer: the step-`t` filter is the truncated one; it is positive-real for all
  `t > ln(1-b^2) / (2 ln b)` (from `b^(2t) + b^2 < 1`; ~`ln(1/(2(1-b))) / (2(1-b))`), and for every `t` when `b <= 0.8`.

## Counterexamples (all in the check)

- (a) `b -> 1` against white noise: `cos = sqrt(1-b^2) -> 0` (0.044 at `b = 0.999`). The pairing stays positive, but
  the update is almost all stale noise: lazy relative to the update's size.
- (b) Non-stationary: fresh orthogonal directions with `|G_t| = gamma^t`, `gamma < b`: `cos_t = (sum_{k<t} (b/gamma)^{2k})^{-1/2} -> 0`
  geometrically. The existing `momentum_late_step_no_pairing` witness (`g_0 = 1, g_1 = -c`) is the sign-flipping member
  of this family.
- (c) Rapid rotation during buffer warm-up: a unit gradient rotating by `om` with `cos om = -1/(4b)` has
  `<G_3, M_3> = 1 - b^2 - 1/8 < 0` for `b > sqrt(7/8) = 0.935` (executed: -0.0275 at `b = 0.95`). At `b = 0.9` steps 5
  and 6 can anti-pair; at `b = 0.99`, steps 3..194. In steady state the same rotation pairs positively.
- (d) Lion outside the positive-real region, alternating gradients: every steady-state step ascends (`<g, u> = -|g|_1`
  at (0.9, 0.5)).
- (e) One coordinate: `E g m > 0`, but `P(g_t m_t < 0) = 0.355` for white noise at `b = 0.9`. The statement is about
  the expectation / the concentrated sum, not a pathwise sign.

## Check

`fleet/T11/check_momentum_alignment.py`: 36 lines of output, 0 FAIL. Simulated cosines (d = 4000, AR(1), signal + noise,
executed zero-init EMA / Lion / Adam recursions in the engine's operation order) agree with the formulas within 3%
(Adam 5%); rotation agrees to 1e-6; bounds 1-2 hold over 20,000 random spectra.
Negative controls (each must be rejected, and is): the white-noise formula on `r = 0.9` data (0.436 vs 0.744), the
first-step value `cos = 1`, the formula at the wrong beta (0.970), and a non-PSD "autocorrelation" breaking
`A >= 1/(1+b)` (so the PSD hypothesis is what carries bound 1).

One of my own conjectures was refuted by the check and corrected: I first wrote that warm-up anti-pairing cannot occur
at `b = 0.9`; it can, at steps 5-6. The `ln(1-b^2)/(2 ln b)` bound replaces it.

## Proposed claim (not added; no engine edits in this task)

`momentum_steady_state_pairing` (area Pairing, `tensor_engine/claims/pairing.py`, next to
`MOMENTUM_LATE_STEP_NO_PAIRING`, line 166; not routed, a lower bound):

> For a real sequence `rho` with `rho(k) = int cos(om k) dF(om)`, `F` a probability measure on `[0, pi]`, and `0 <= b < 1`:
> `A = sum_k b^k rho(k)` satisfies `2A - 1 = int P_b dF`, hence `1/(1+b) <= A <= 1/(1-b)` and
> `sqrt(1-b^2) <= sqrt(1-b^2) A / sqrt(2A-1) <= 1`. For random vectors `G_t` in L^2 with `E<G_t, G_{t-k}> = S rho(k)` and
> `m_t = (1-b) sum_k b^k G_{t-k}`: `E<G_t, m_t> = (1-b) S A` and `E|m_t|^2 = S (1-b)/(1+b) (2A-1)`. Lion's interpolation
> has `min_om Re W = (1-b1) - b1(1-b2)/(1+b2)`. Truncated (zero-init, step t) EMA: `Re W_t > 0` whenever
> `b^(2t) + b^2 < 1`; negative witness at `t = 3`, `b^2 > 7/8`.

All parts are elementary (geometric series, AM-GM, a Poisson-kernel bound): Lean-provable without new Mathlib theory
if `rho` is given in the spectral form (finite mixtures suffice for the bound; Herglotz itself need not be proved).

## Code locations

- Recursions the statement is about: `calculus.Identity.execute` (`tensor_engine/calculus.py:1231`, SGD buffer),
  `calculus.Elementwise` (`:1441`, execute `:1691`; Adam's `m`, sign / Lion interpolation).
- Existing claims it extends: `tensor_engine/claims/pairing.py` `SGD_PAIRING` (:75), `ADAM_FIRST_STEP_PAIRING` (:133),
  `MOMENTUM_LATE_STEP_NO_PAIRING` (:166); the signal fraction `s` is `BATCH_GRADIENT_IID`'s coherent-term share (:357).
- Memory classes that decide whether `b` is fixed or `1-b -> 0`: `calculus.MemoryClass` (`calculus.py:375`), `sde.py`.

## Premise it discharges

Partially, the "no pairing at t >= 2 with momentum" clause of `ATTAINED_STEP_ACTION`
(`tensor_engine/assumptions.py:2536`) and the same clause in `ATTAINED_ACCUMULATED_UPDATE` (:2545): under stationarity
the momentum step's expected pairing with the current gradient is at least `1/(1+b)` of the step-one pairing (SGD) and
its cosine at least `sqrt(1-b^2)`.

It also corrects the wording of `momentum_late_step_no_pairing`, which says a late-step lower bound "needs
non-oscillating gradients": for a pure EMA, steady-state oscillation is harmless; what is needed is second-moment
stationarity over the memory window (plus Lion's beta condition, plus `t` past the warm-up bound).

Not discharged: the premise's "constant uniform in N" for the update's action on the layer input (that is the step-k
coefficient certificates), stationarity itself (a new stated hypothesis that replaces the old one, weaker but not
derived from the graph), the slow-memory case without a signal-fraction assumption, pathwise sign, Adam with a
non-stationary `v`, Muon's Nesterov momentum after orthogonalisation (nonlinear in the buffer; not covered).
