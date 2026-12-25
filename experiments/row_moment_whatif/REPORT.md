# Row-moment what-if (master bbf02df)

How many of the 181 output-side "floored divisor attenuation attained at init" premises close if missing init row
kinds succeed. `whatif.py` monkeypatches its own process and re-asks the shipped `floor_certificate`; nothing in
`tensor_engine/` changes.

181 = DeepSeek-V4.1 96 (24 × 4 derivations) + Kimi-K3 85 (17 × 5). Baseline closed: 0. These are upper bounds: a
stub returns the strongest row (`EVERY`), which a real rule may not reach.

## What "succeeds" means

A kind is stubbed only where its rule refuses even with every input row certified (not where it inherits a refusal).

| mode | the stub succeeds when | reading |
|---|---|---|
| unconditional | always | the literal one-kind stub; it hides everything upstream |
| values | the carried value inputs have rows (gates, weights, logits ignored) | work needed if a rule reads only its values |
| all inputs | every input with a row to certify has one | work needed if a rule reads all inputs |

`depth_read floor rows` is not a row rule: `DepthRead` declares no `floor_rows` (5 Kimi premises per derivation).

## Best kind sets (exact), premises closed

| mode, k kinds | DeepSeek /96 | Kimi /85 | both /181 | best set for both |
|---|---|---|---|---|
| unconditional 1 | 48 | 35 | 48 | mix |
| unconditional 2 | 64 | 60 | 83 | mix, depth_read |
| unconditional 3 | 76 | 70 | 108 | + depth_read floor rows |
| unconditional 4 | 84 | 80 | 124 | + hyper_residual |
| values 1 | 0 | 0 | 0 | |
| values 2 | 4 | 5 | 5 | depth_read, depth_stack |
| values 3 | 18 | 10 | 18 | expand, mix, stream |
| values 4 | 24 | 15 | 24 | expand, mix, reshape, stream |
| all inputs 1 | 0 | 0 | 0 | |
| all inputs 2 | 4 | 5 | 5 | depth_read, depth_stack |
| all inputs 3 | 4 | 10 | 10 | + depth_read floor rows |
| all inputs 4 | 4 | 15 | 15 | depth_read, depth_stack, shortconv, silu |

Each per-replica column is that replica's own best set. In `values` and `all inputs`, greedy one-at-a-time selection
closes nothing in 4 steps, so the sets above come from an exact search.

One kind alone (unconditional): DeepSeek mix 48, hyper_residual 16, reshape 12, linear 8, stream 8, pool 4;
Kimi depth_read 35, route 10, silu 10, delta_rule 5. In the other modes no single kind closes anything.

## Minimal sets for 50% and 100% (kind count)

| mode | DeepSeek 50% / 100% | Kimi 50% / 100% | both 50% / 100% |
|---|---|---|---|
| unconditional | 1 / 6 | 2 / 5 | 3 / 11 |
| values | 14 / 15 | 11 / 14 | 15 / 24 |
| all inputs | 24 / 25 | 15 / 18 | 21 / 33 |

**unconditional**
- both 50%: depth_read, mix + any one of depth_read floor rows, hyper_residual, linear, reshape, route, silu.
- both 100%: delta_rule, depth_read, depth_read floor rows, hyper_residual, linear, mix, pool, reshape, route, silu,
  stream.

**values**
- DeepSeek 50% (also the only minimal set reaching it): add, attend, concat, expand, grouped, hyper_residual, mix,
  mul, pool, reshape, rope, route, silu, stream. 100%: + linear.
- Kimi 50%: add, delta_rule, depth_read, depth_stack, grouped, mul, norm, shortconv, sigmoid, silu, tanh.
  100%: + depth_push, depth_read floor rows, route.
- both 50%: the DeepSeek 100% set (15). both 100%: the union of the two 100% sets (24).

**all inputs** adds to `values`: bias, contract, gain, keymask, norm, offset, sigmoid, sink_softmax, sinkhorn,
sqrt_softplus (DeepSeek); bias, bounded_decay, gain, reshape (Kimi).

## Behind each first blocker (`values`)

First blocker: the nearest kind on the value path that refuses on its own. "Behind" is the further kinds a premise
needs; counts are premises across all derivations.

| first blocker | premises | behind it |
|---|---|---|
| DeepSeek mix | 48 | 14: expand, stream. 4: 9 kinds. 30: 13 kinds |
| DeepSeek hyper_residual | 16 | 4: 9 kinds. 12: 13 kinds |
| DeepSeek reshape | 12 | 6: expand, mix, stream. 6: 13 kinds |
| DeepSeek linear | 8 | 4: 7 kinds. 4: 14 kinds |
| DeepSeek stream | 8 | 4: expand. 4: 13 kinds |
| DeepSeek pool | 4 | expand, mix, stream |
| Kimi depth_read | 35 | 5: depth_stack. 30: 8 to 12 kinds |
| Kimi depth_read floor rows | 25 | 5: depth_read, depth_stack. 20: 9 to 13 kinds |
| Kimi route | 10 | 10 to 11 kinds |
| Kimi silu | 10 | depth_read, depth_stack, shortconv |
| Kimi delta_rule | 5 | depth_read, depth_stack, shortconv, silu |

`whatif.py report` prints the exact sets for both input modes.

## Notes

- Derivations of one replica agree, except that DeepSeek headwise reports 4 premises' first blocker as mix where the
  other three report reshape.
- The `cl-row-moment` prototype reported concat (2) where this measure reports linear (the `indexer.wk` weights).
- Output side only; no tests were run (no shipped code changed).

## Reproduce

```
python -m experiments.row_moment_whatif.whatif run <deepseek_v41|deepseek_v41_headwise|kimi_k3> <optimizer> out.json
python -m experiments.row_moment_whatif.whatif report *.json
```
