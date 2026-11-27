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

Suppose every sum the logits' computation adds (each op's `Primitive.summed_terms`) has a count fixed along the axes N
grows on. Then each entry s_e is a fixed-size computation from:

- its own parameter row, i.i.d. over the members;
- inputs whose law does not move along those axes.

The row is N exchangeable draws from one law, which is the n-slot reading the claims make:

- P1 costs only the stated sqrt(2 ln N) range;
- the row's common part <p, ds> is an average over i.i.d. rows, CLT-suppressed by N^-1/2 against each entry, so P2
  holds.

Sums no axis link shows declare their counts: a stream's blocks and streams (`residual`, `hyper_residual`), a depth
read's sources. A route over the N members adds k of them (`Route.summed_terms`). With k fixed, the routed output's law moves only by
the selected weights' order statistic, the same log factor. A softmax's or a norm's normaliser is no summed term: it is
an LLN mean of positive terms, whose limit the op's own rule reads.

When some sum adds terms growing on N's axis, the logits' law, or its init/change balance, is a limit over that count:

- a fixed-size readout of a growing width is a CLT draw vanishing like n^-1/2 under muP;
- an aligned change over it is an LLN sum.

Neither is the n-slot reading, and nothing derives P2 there. The criterion refuses it.

Mere presence of a growing dim is no such sum. Examples:

- a route over growing members with k fixed;
- the logits' other dims, which give separate rows.

The dim-presence walk (#505) refused these. It refused the Qwen 3.8 Flash Next replica's second router (7 of 11
tests on #504).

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

Two softmax-routed MoE blocks (`moe_block(layers=2, fixed_top=True)`, the shipped case's settings, Adam, 24 seeds), along
the experts. The second router sits behind the first block's route (raw weights, so no route normaliser), experts
and softmax normaliser:

| row | first router | second router |
| --- | --- | --- |
| forward | -0.89 +- 0.008 | -0.89 +- 0.012 |
| backward | -0.48 +- 0.031 | -0.50 +- 0.032 |
| weights' change | -0.58 +- 0.021 | -0.80 +- 0.054 (derived as an upper bound) |

The derived values are forward -1, backward -1/2 and weights' change -1. The second router conforms where the first
does. Its change departs from its derived upper bound by less than the first's stated order-statistic deviation.
`test_feature_softmax` gates every row. Since the second's change is only bounded, it is compared two-sided with the
first's measured slope: an experiment-against-experiment guard, not a derivation. Under Muon (forward -0.89 / -0.89,
backward -0.48 / -0.50) the second's change is undetermined: it rests on a routed member's use count, which one step
does not verify.

k growing with N (granularity): the first block's route adds k terms, so the second router is refused. Measured with
the check bypassed (Adam, 12 seeds), its weights' change is -0.97 +- 0.03 under its derived upper bound -1. A fixed-k
stack along granularity gives -1.10 +- 0.03. That refusal is the criterion's conservative side, not a measured
departure: whether a growing *selection* sum departs, as a growing contraction does, is open.

## Scope

- The `Tensor Programs` limit (width only) was not re-examined: no limit test covers a softmax over a width-growing N.
- Normalisers are excluded on the LLN argument above and on the second router's measurement (it sits behind the first
  softmax's normaliser over N). A norm's statistic or a route's normaliser over a growing count is not measured.
- The logits' other dims are separate rows. The router's weight gradient summed over them is its own rule's, not the
  softmax's.
