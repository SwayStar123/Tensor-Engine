# F200-T32: MoE routing premises, derived or shown graph-independent

Master bbf02df. Check: `python fleet/T32/check_routing_premises.py` (numpy only, ~1 min, seed 0; output in
`check_output.txt`, 16 checks, all pass). No engine, test or doc edits. Nothing here is formalised or refereed:
the statements below are paper proofs plus a numerical check, so the premises stay `Stated` until a Lean claim lands.

Verdict per premise: each is a theorem under declared conditions **and** is not determined by the graph (a
two-model witness on one graph). So none can become a graph-decided fact; each can become a `Stated` with a
`special_cases` claim, and the margin law can replace two "not proved" clauses.

Instance count: not re-measured. Each of the four names appears in 12 files of `tests/golden/`; the task's "~80"
was not verified.

## T1. Route margin (`assumptions.ROUTE_MARGIN`, assumptions.py:1954; read at `defn/selection.py:104`)

**Theorem.** Scores s_1..s_N iid with density f, sup f < inf; G = s_(k) - s_(k+1) the cutoff gap, 1 <= k < N. Then
G has density f_G(g) = c int F(x)^(N-k-1) (1 - F(x+g))^(k-1) f(x) f(x+g) dx, c = N! / ((k-1)! (N-k-1)!), and
- f_G <= N sup f everywhere (bound f(x+g) by sup f, 1 - F(x+g) by 1 - F(x); the rest is a Beta integral equal to N / c),
  so P(G <= r) <= N r sup f for every r: for N(0, sigma^2), P(G <= r) <= N r / (sigma sqrt(2 pi));
- P(G <= r) = f_G(0) r + O(r^2): **beta = 1**;
- a perturbation of the scores with oscillation (max - min over members) at most r changes the top-k set only if
  G <= r, so P(flip) <= N r sup f.

Conditions: scores independent across members with one bounded density. At init this is the engine's case (iid
Gaussian router rows on a fixed input), which is `ROUTE_MARGIN`'s default.

**Check.** N,k = (8,2), (16,4), (64,8): fitted beta 0.996 / 0.991 / 0.993, P(G<=r) / (f_G(0) r) within 1.1% of 1
with f_G(0) by quadrature (2.28, 4.80, 12.9), all under N sup f. Flip implies G <= r on 10^6 draws.

**Not graph-determined (control).** Same graph, score law with density ~ |x|^(a-1), a = 1/4 (bounded density
fails): measured beta = 0.47 (theory 2a = 0.5). The exponent depends on the trained score law, as the assumption
text already says.

**Finding for the engine.** The constant is not N-free: the linear window is r << sigma / f_G(0), and f_G(0)
grows with N (2.3, 4.8, 12.9 above; per selected member f_G(0) / k = 1.1, 1.2, 1.6). The rule's
min(1, (r / sigma)^beta) is an exponent statement only; along a growing N or k axis the prefactor's growth is not
derived here beyond these three values.

## T2. Balanced exposure (`assumptions.BALANCED_EXPOSURE`, assumptions.py:1875)

Used at `effective_positions.py:233`, `calculus.py:2276`, `primitives/route.py:203,510,533,659,988`,
`primitives/keymask.py:136`, `claims/routing.py:309`.

**Theorem.** Fix the selector (W, b), selection = top-k of s(x) + b, tokens x iid across positions, score
differences with bounded densities. Let Phi(b) = E[sum of the top-k of s(x) + b] - (k / N) sum_e b_e.
- Phi is convex (a mean of maxima of linear functions) with gradient load_e(b) - k / N (Danskin; ties are null).
- A minimiser exists on zero-sum b (Phi grows along every direction: some load tends to 1 or 0), and there
  load_e = k / N **exactly, for every member, conditional on the realised selector**.
- The proportional rule b <- b + g (k / N - load(b)) is gradient descent on Phi; it converges for g < 2 / L, L the
  Lipschitz constant of load(b) (finite under the density condition).
- Given that selector, a member's selections are independent across positions, so its per-step count is exactly
  Binomial(P, k / N) and E[1 / M] is `claims.ROUTED_EFFECTIVE_POSITIONS`' closed form.

Conditions: tokens iid across positions; population load (a finite-batch load adds error not derived here).
This agrees with the assumption text: the sign rule and the one-sweep quantile rule (`torch_routing.py:53,84`) are
not this descent; "a rule without the sign obstruction (not shipped)" is the proportional rule.

**Check.** N=8, k=2, shared-mean tokens. No balancer: max |load - k/N| = 0.70. Proportional rule (g = 1): 0.0055 on
held-out tokens (5-sigma noise 0.011). Count variance / (P q (1-q)) = 1.008; E[1/M] 0.06217 vs closed form 0.06221.

**Controls / not graph-determined.** Same graph, bias buffer 0 vs b*: loads off by 0.70 vs balanced. The shipped
`AuxFreeBias` sign step (0.5): error stays in [0.10, 0.20], no convergence. Tokens sharing a sequence mean within a
step: variance ratio 18.7, not Binomial (independence across positions is a data premise).

## T3. Boundary avoidance (`assumptions.BOUNDARY_AVOIDANCE`, assumptions.py:1969; added at `defn/selection.py:200`, `primitives/route.py:215`)

**Theorem.** Scores s_e(x) = phi(w_e . x), phi strictly monotone, token x with a density on R^d. If the trained
rows are pairwise distinct, every tie set {x : (w_e - w_f) . x = 0} is a hyperplane, so the margin is positive
almost surely. Rows are pairwise distinct almost surely when, on each frozen selection history, the map from the
Gaussian init to w_e - w_f after T steps is real-analytic and not identically zero (the zero set of such a map is
null; finitely many histories).

Conditions: a token density; analytic step map on each history; non-vanishing differences, which is exactly
excluding `RESONANT_BASE_CONSTANTS`. It gives positivity only, no lower bound on the margin (T1's law is the
quantitative part, at init only).

**Check.** N=6, k=2, 5 SGD + decoupled-decay steps on a routed loss: min row difference 0.020, 0 ties in 2x10^5
tokens (min margin 3.5e-8, as a margin with a density at 0 should give).

**Not graph-determined (two witnesses, one graph each).** (A) k = 1 normalised route, where the router gets no
gradient (`defn/selection.py:143`): lr lambda = 1/2 keeps a positive margin, lr lambda = 1 sends every row to 0 and
ties 100% of tokens. (B) Same trained weights, token law with an atom of mass 0.1 at 0 (a zero padding embedding):
P(margin = 0) = 0.100.

## T4. Two-scale selection (`assumptions.TWO_SCALE_SELECTION`, assumptions.py:1985; `claims/route_flips.py:338` ROUTE_TWO_SCALE)

`ROUTE_TWO_SCALE` proves the lexicographic selection given its margins and says "NOT proved: any law of the
margins". T1 supplies that law for the engine's stated case.

**Theorem.** s = a + delta (b + R), delta > 0. Coarse a with distinct values at least g0 apart; the cutoff falls
inside a coarse tie of m members taking j of them; fine field b iid N(0, tau^2) on those members (never-selected
rows' init readout); |b| <= B, |R| <= u. Then, by `ROUTE_TWO_SCALE` and T1 on the tied members,

P(selection != lexicographic top-k) <= P(2 delta (B + u) >= g0) + m 2u / (tau sqrt(2 pi)),

which tends to 0 as delta -> 0 and u -> 0. So two-scale selection holds with probability 1 - O(u / tau) under: a
coarse gap, a Gaussian independent fine field, and a remainder that vanishes against the fine scale.

**Check.** N=8, k=3, m=6, delta = 10^-3: P(miss) = 0.0012 / 0.0041 / 0.0127 at u = 0.003 / 0.01 / 0.03, under the
bound, slope 1.03 in u (the bound's constant is ~11x loose here).

**Controls / not graph-determined.** Same score structure, delta = 1 (no scale separation): P(miss) = 0.43.
Remainder not vanishing (u = 1): 0.35. Both are properties of the trained fields, not of the graph; joint
convergence of the fields is still assumed, as in the assumption text.

## Proposed claim statements (for a later task; nothing added to `claims/`)

1. `route_margin_law`: the three bullets of T1 (density bound N sup f, beta = 1, flip implies G <= osc). Would
   let `ROUTE_MARGIN` cite a claim for "beta = 1 at init" (now findings 2026-11-19 only).
2. `balanced_exposure_potential`: Phi convex, gradient load - k/N, minimiser balanced, descent converges for
   g < 2/L. A `special_cases` entry of `BALANCED_EXPOSURE`; it does not discharge it for any shipped balancer.
3. `boundary_avoidance_generic`: T3; hypotheses name the token density and the non-resonance.
4. `route_two_scale_probability`: T4's bound, composing `ROUTE_TWO_SCALE` with claim 1.

## Limits

- Paper proofs, checked numerically at a few sizes on one seed; not refereed, not in Lean.
- T1 and T4 use the init law; nothing here gives a margin exponent after training.
- T2 is a population statement; T3 has no rate.
