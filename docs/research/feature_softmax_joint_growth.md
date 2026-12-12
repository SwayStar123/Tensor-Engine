# When the feature-softmax rules hold as N grows: a growing sum, not a present dim

`feature_softmax.joint_growth` decides which logits a softmax over N may read as N grows. This note derives the
criterion and gives the measurements it rests on.

## What the rules need

The rules read one row of N logits s, its change ds and its weights' gradient g:

- weights: p_e ~ 1/N (`claims.BLOCK_SOFTMAX_WEIGHTS`, exact given a logit range 2M bounded off the axes);
- change: dp = p (ds - <p, ds>), and backward: g_s = p (g - <p, g>), both v - N (`claims.BLOCK_SOFTMAX_DERIVATIVE`).

v - N is an upper bound. It is attained under two premises:

- (P1) Spread weights, `SPREAD_MEMBERS`. At O(1) logits the largest weights carry e^{sigma sqrt(2 ln N)}, a stated
  deviation.
- (P2) ds (resp. g) is not concentrated on its p-mean.

Given P1, pmin and pmax are within e^{+-2M} of 1/N, so rms(p (ds - <p, ds>)) = rms(ds - <p, ds>) / N up to those
constants. Only P2 and the law the exponents are read under remain.

## Sufficient condition: every sum computing the logits adds a fixed number of terms on the axes N grows on

Every op declares the sums its forward adds per output entry, derivation-free (`Primitive.forward_sums`). That one
declaration gives `sum_rule`'s forward lengths, exactly, but where a rule reads an effective horizon below the declared
structural count (a normalised stream's memory, a scan's certified memory). The check is
`test_every_forward_accumulation_is_a_declared_forward_sum`. It is also what `joint_growth` reads; an op without a
declaration is refused.

Suppose every declared sum on the logits' computation has a count fixed along each axis N's size changes on (given it
grows on one), a bounded normaliser aside. Then, on each axis N grows on alone, each entry s_e is a fixed-size
computation from:

- its own parameter row, i.i.d. over the members;
- inputs whose law does not move along those axes.

The row is N exchangeable draws from one law, which is the n-slot reading the claims make:

- P1 costs only the stated sqrt(2 ln N) range;
- the row's common part <p, ds> is an average over i.i.d. rows, CLT-suppressed by N^-1/2 against each entry, so P2
  holds.

What counts:

- A matrix's fan-in, per member for a grouped one (groups growing alone add none).
- A route's k selected members. With k fixed, the routed output's law moves only by the selected weights' order
  statistic, the same log factor.
- A stream's writes over its blocks: the stream start's (the stream at a typical layer), a residual's, a
  hyper-connection's, and a stream map's changes.
- A scan's memory, where the whole transition contracts: a gate with a contraction gap and, erasing, an erasure of
  norm at most 1 (0 <= beta ||k||^2 <= 2: unit-L2 keys and a write strength within [0, 1]). Each is read off the
  block's own value, never across a stream (each block replaces it), and the keys' rounding is checked in the
  executed dtype (at eps 0 an L2 norm can round a key to ||k||^2 > 2, float32 included). Otherwise it counts every
  position: a decay at 1 keeps it, and an erasure of unnormalised keys can amplify (one channel, alpha 1/2, beta 1,
  k 2: the state is kept times -1.5 each step). The erasure's dk horizon is stated (`EFFECTIVE_MEMORY`), not certified.
- A normaliser's statistic: a norm's mean square, which can raise one entry to sqrt(N).

Only a normaliser whose outputs are convex weights is exempt (`ForwardSum.bounded`: a softmax's denominator). Its count
sets the weights' 1/N, never an entry's range. Positivity alone gives no such control. A one-hot row joined to an equal
zero row and RMS-normalised at eps 0 has one logit sqrt(N) and the rest 0, so the softmax over the joined N concentrates
(RMS ~ N^-1/2, the rules' N^-1). It is refused at the norm. Sums whose count shrinks (exponent -1) are accepted.

Rays. The builder refuses a sum growing on an axis N changes on, including when N shrinks on that axis but grows on
another. If both N and a sum computing its logits grow along a ray, the entire derivation is undetermined on that
direction. `Derivation.exponent_at` checks the same domain as conformance and the joint solver. A projected graph
with an excluded axis has no derived rules; otherwise the exported rules keep their per-axis coefficients and mark the
excluded directions. Applying exported rules also checks the direction of the log build ratios. Face atlases of a
split cone are separate from executable coefficients: joint queries read a checked face or solve the admitted ray
with the ordinary LP. A skipped diagonal leaves joint readings that mix its axes undetermined unless covered by a
certified face. Growth is tested at the ray's actual rates. On `joint_router` (96 seeds), the former additive
prediction -1 for the weights' change missed under Muon (-0.61 ± 0.014); Adam's -0.82 ± 0.009 was within the allowance.

The exclusion keeps its original rows through export. With fan-in width^-1 and N = experts, halving width and
doubling experts doubles both counts: projection refused correctly but the old nonnegative-cone pruning admitted
the build. Keeping experts fixed instead is allowed, so neither row can be dropped.

Along the width alone the same row measured -0.49 (Adam), -0.47 (Muon) against 0. N is fixed there, so no sum grows
with it. The miss is P1 at the base: the logits' RMS is 1 over 32 members and falls as width^-1/2, so the factors the
rules read at 1 move along the width. P2 holds, and dp = p (ds - <p, ds>), a differential identity, reproduces the
measured finite step to 4 digits. The forward's factor is predicted (`sharpness_deviation`); the change's is not
(todo O30; findings 2026-11-28).

When some sum adds terms growing on N's axis, the logits' law, or its init/change balance, is a limit over that count:

- a fixed-size readout of a growing width is a CLT draw vanishing like n^-1/2 under muP;
- an aligned change over it is an LLN sum.

Neither is the n-slot reading, and nothing derives P2 there. The criterion refuses it.

Mere presence of a growing dim is no such sum: a route over growing members with k fixed, the logits' other dims
(separate rows). The dim-presence walk (#505) refused these, and with them the Qwen 3.8 Flash Next replica's second
router (7 of 11 tests on #504).

## Measured (`validate.conformance`, the check bypassed; batch 2 x 16 positions)

Weights' change `delta p`, derived -1 in every row, each sum growing or fixed on the axis N grows on:

| logits | growing sum | Adam | Muon |
| --- | --- | --- | --- |
| x(n) -> W -> N (n grows with N) | W's n | -0.82 +- 0.03 | -0.57 +- 0.05 |
| same, n fixed | none | -0.88 +- 0.03 | -0.74 +- 0.05 |
| x(n) -> m -> N, two maps up | W_hidden's n | -1.57 +- 0.03 | -1.55 +- 0.04 |
| same, n fixed | none | -0.93 +- 0.05 | -0.88 +- 0.06 |

The two-maps-up row departs by -0.57 only when its upstream sum grows. The direct map departs beyond its N-alone
value under Muon (-0.57 against -0.74). Under Adam the two are within 1.5 se, so the direct map's refusal rests on
Muon. The order-statistic part above -1 is `SPREAD_MEMBERS`' stated deviation in every row.

Two softmax-routed MoE blocks (`moe_block(layers=2, fixed_top=True)`, the shipped case's settings, Adam, 24
seeds), along the experts. The second router sits behind the first block's route (raw weights, so no route
normaliser), experts and softmax normaliser:

| row | first router | second router |
| --- | --- | --- |
| forward | -0.89 +- 0.008 | -0.89 +- 0.012 |
| backward | -0.48 +- 0.031 | -0.50 +- 0.032 |
| weights' change | -0.58 +- 0.021 | -0.80 +- 0.054 (derived as an upper bound) |

The derived values are forward -1, backward -1/2 and weights' change -1. The second's change is derived as an upper
bound, which its slope exceeds by 0.20 +- 0.05, within the case's finite-size allowance (0.25). `test_feature_softmax`
gates every row against its derived exponent, the second's change against that bound with no deviation. Under Muon
(forward -0.89 / -0.89, backward -0.48 / -0.50) the second's change is undetermined: it rests on a routed member's use
count, which one step does not verify.

k growing with N (granularity): the first block's route adds k terms, so the second router is refused. Measured with
the check bypassed (Adam, 12 seeds), its weights' change is -0.97 +- 0.03, compatible with its derived upper bound -1.
A fixed-k stack along granularity gives -1.10 +- 0.03. That refusal is the criterion's conservative side, not a
measured departure: whether a growing *selection* sum departs, as a growing contraction does, is open.

## Spread weights (`SPREAD_MEMBERS`, `SPREAD_POOLING`)

The premise is per weight: each of the N weights in [a/N, b/N]. A logit RMS rate does not give it: logits
(2 ln N, 0, ..., 0) have RMS -> 0, yet one weight -> 1 and the rest are Theta(N^-2)
(`test_a_logit_rms_rate_does_not_give_the_spread_derivative`). Gaussian logits of scale O(1 / sqrt(log N)) meet it
with high probability. At O(1) logits of RMS sigma the rules omit e^{sigma sqrt(2 ln N)} on the largest weights: an
effective exponent of +sigma / sqrt(2 ln N), 0.5 at N = 8 and 0.3 at N = 256 for sigma = 1. A sharp softmax is
therefore under-estimated: along an axis that moves it, the forward's factor is `sharpness_deviation` and the change's
is not derived (todo O30). A sharp pooling (its weight on O(1) of the n slots) keeps the values' independent part, an
output up to n^1/2 larger, and its derivatives O(1) instead of ~1/n.
The derivative's two-sided reading adds a second premise (`SPREAD_MEMBERS_DERIVATIVE`, `SPREAD_POOLING_DERIVATIVE`):
each signal it maps not concentrated on its mean. A rule reading only the forward (values pooled by fixed logits)
rests on the weight bound alone.

## Scope

- The `Tensor Programs` limit (width only) was not re-examined: no limit test covers a softmax over a width-growing N.
- The bounded-normaliser exemption rests on the convex-weight argument and on the second router's measurement (it sits
  behind the first softmax's normaliser over N).
- Unmeasured: the shipped route with `normalize=True` (its normaliser counts its k), and Sinkhorn, declared a bounded
  normaliser (every entry in (0, 1], its last step normalising the columns) on that argument alone.
- The logits' other dims are separate rows. The router's weight gradient summed over them is its own rule's, not the
  softmax's.
