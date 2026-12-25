# F200-T28: W0 dx's base amplitude and P_eff through a token mix (todo O21 (c))

Status: DONE on paper and in a numpy model; NOT evaluated on the DeepSeek replica (no torch run here: the replica's
stream Gram at the router and its upstream actions are inputs this task did not execute). Nothing in the engine, tests
or docs was edited. Master bbf02df. Check: `python fleet/T28/check_router_amplitude.py` (numpy only, ~15 s, exit 0;
output in `check_output.txt`, 68 of 68 as expected, 32 of them negative controls that must and do miss).

## Rule 1: the amplitude of W0 dx

Setting: a use s = W x, W0 m x n with i.i.d. entries of variance sigma^2, one step, ds = dW x + W0 dx + dW dx.

**Claim 1a (second moment).** For dx = v + c W0' delta, v and delta independent of W0:
E ||W0 dx||^2 = sigma^2 (m ||v||^2 + c^2 sigma^2 n (n + m + 1) ||delta||^2). So with
kappa = rms(W0 dx) rms(x) / (rms(s0) rms(dx)) (the script's, `experiments/router_change_terms.py:110`) and f the share
of ||dx||^2 lying along W0' delta,

    kappa^2 = 1 + f (n + 1) / m,     rms(W0 dx) = kappa rms(s0) rho,     rho = rms(dx) / rms(x).

Proof: Gaussian fourth moments of W0 W0'. Premise for kappa = 1: f << m / n, i.e. the loss reaches x almost entirely
by paths that do not pass through W0. The replica's measured kappa 0.96 .. 1.01 bounds f (n + 1) / m there; it is not
derived from the graph (f is the router path's share of dx, a ratio of two backward amplitudes).

**Claim 1b (rho is upstream own actions).** rho^2 <x^2> = sum over upstream parameter uses k of J_k^2 A_k^2, each
A_k^2 = lr_k^2 r <s_k> (C_k n_k^2 + V_k n_k) the same sign action law (`finite_width.SignAction`) at that use's P_eff,
J_k its forward gain to x. Premise: the upstream steps' contributions add in second moment (cross terms between
sign-coherent upstream steps are not derived). So rho has a coherent n^0 part and an incoherent n^-1/2 part of its
own: it is not a pure power of the width.

**Claim 1c (crossover).** With own_coh^2 = lr^2 <x^2> (2/pi) n^2 / P_eff (u = 0, r = 1):

    W0 dx / own_coh = kappa rms(s0) rho sqrt(pi P_eff / 2) / (lr n rms(x)).

Under the derived scalings (rms(s0) ~ n^-1/2, lr n fixed) and rho ~ n^e, the two meet at
n* / n0 = R0^(1 / (1/2 - e)), R0 the ratio at the base; no meeting for e >= 1/2.

Against findings 2026-12-02 (recorded measurements, replayed, not an engine input): dec.0's W0 dx / own = 2.06 at
n0 = 64, P_eff 85.6 gives R0 = 3.65 and n* = 13.3x the base at e = 0, against the log's rough "~12x"; at the e = +0.08
measured past 8x it moves to 21.8x. The crossover is that sensitive to e, and e is open (below).

## Rule 2: P_eff through a token-mixing op

**Claim 2 (Gram transport).** P_eff is a functional of the uses' input Gram S alone
(1/P_eff = E_d[d'S^2 d / d'S d] / tr S, `effective_positions.gaussian`), and S moves through ops by congruence:

- lookup of token ids: S = K, K_uv = 1[tok_u = tok_v] (`collisions`' case);
- a position mix y = M x, M independent of the coordinates: S' = M S M';
- residual x + alpha M x: S' = (I + alpha M) S (I + alpha M)';
- per-position normaliser: S' = D^-1/2 S D^-1/2, D = diag S;
- an i.i.d. weight read x = W e: S' = the realised e e' / n, so 1/P_eff gains about (P + 1) / (P n): P_eff moves
  with the width after a dense layer.

1/P_eff <= tr S^2 / (tr S)^2 (the ratio and its denominator are positively correlated). For a lookup that bound is
P / (1 + (P - 1) / V) = 85.6 at P = 128, V = 256: the post-hoc count of the findings is the trace bound of Claim 2 on
K, and is exact for no mix only. Mixing lowers it: uniform causal mean at alpha = 1, 4 x 32 positions: 72; alpha = 3: 32.

Premises: Gaussian coordinates independent across coordinates, cotangents isotropic and independent of the inputs
(`SIGN_LAW`), M independent of the coordinates. Softmax attention's M reads the coordinates: the rule with the
realised M is then its mean-field limit.

## What the check shows, and what it does not

- 1a: kappa^2 matches at f = 0 and f = 0.05 (2.604 +- 0.056 against 2.606); reading the aligned dx as random misses.
- 1b, 1c on a two-layer sign step (x = W1 e, s = W0 x, widths 32 .. 512): rho^2, kappa^2, the own step and
  W0 dx / own each within 4 SE of the law; crossover 115.6 measured, 115.5 derived. Controls: rho without its coherent
  part; the own step at the input's count 16 instead of the transported 10.9 .. 14.3 (crossover 128); an upstream
  gradient passing through W0 only (kappa^2 30).
- 2: causal mean, alpha 0, 1, 3, widths 64 .. 1024: within 1.7 SE. Softmax attention: within 2.8 SE at 256 and 1024.
  Controls: the declared 128 misses by 31 SE or more, the unmixed lookup count by 13 SE or more.
- Misses reported, not hidden: (i) softmax attention at n = 64 is off by +1.8% and +4.5% in A^2 (4.1, 6.4 SE): an
  O(1/n) effect of M's dependence on the coordinates, not derived; (ii) a sample RMS norm in place of D shifts A^2 by
  -0.5 .. -4.5% (-1.1% at n = 64, causal mean alpha = 1; of order 1/n), not derived; both are small against the 128-vs-85.6 gap but not
  against a 2.6 SE question. (iii) one kappa^2 cell reads 1.035 +- 0.011 (3.2 SE, n = 32).
- Not done: the replica's S at each router (needs its attention weights and branch gains at init), so no P_eff number
  for enc.0 .. dec.1 and no verdict on the 2.6-8.9 SE own-step miss; e (dx's width slope) and Claim 1b's cross terms;
  f from the graph; Muon; eps > 0.

## Against `origin/claude/softmax-router-width-slope-bi8zak-floor` (3f6ea117e)

It exists. `validate.dropped_term_led` (validate.py:2517 there) takes the rest's energy share from measured data and
floors the row at the dropped exponent for a crossover that is `unit_located` ("neither derived nor bounded"). No
conflict: Claim 1c is that missing constant, and its uncorrelated-rest case is the branch's stated one. The branch
shares no merge base with this clone's master, so no diff against bbf02df was read.

## Where it would land

- `tensor_engine/effective_positions.py`: a transported-Gram constructor beside `gaussian` (330) and `collisions`
  (396); `UNCORRELATED_INPUTS` (212) already names mixing as what breaks the declared count.
- `Primitive.positions_law` (`primitives/base.py:771`, `defn/bases.py:151`): one transport rule per primitive;
  `finite_width.counted` (399) then stops declaring `routed(128, share)` for a read behind a mix.
- `crossover.Crossover` (`unit_located`, `constant`) and `finite_width.SignAction`: Claim 1c's constant.
- Lean: 1a is a fourth-moment identity; the trace bound is a covariance inequality; both small.
