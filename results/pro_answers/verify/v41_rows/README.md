# DeepSeek-V4.1's three unexplained depth rows (PR #384's list)

Lead, 2026-11-24. Engine `cl-train-v43`; rows measured on it merged with `cl-release-checks-v43` (`depth_rows.py`,
CPU release sizes, depths 2, 4, 8, init reading).

| row | listed | verdict | after this branch |
|---|---|---|---|
| grad `sinkhorn_2`, `sinkhorn_3` | −0.45, −0.43 vs 0 | **engine bug**: an upper bound asserted two-sided (`sinkhorn_depth.md`) | `upper`; −0.46, −0.44 pass (48 and 96 seeds) |
| param `enc.0.attn.hc.alpha_pre` | −1.05 vs −2 | **checker artefact**; the engine's −2 holds per block (`alpha_pre_depth.md`) | −1.62 ± 0.075 (48 seeds), −1.85 ± 0.11 (96): passes, underpowered |

- No coefficient of V4.1 was wrong or moves: the rules, lr, eps and every exponent are unchanged. What was wrong is the
  two-sided assertion of the decoder mixings' gradient exponent, now a bound, as the encoder's already was.
- The mixing's own gradient is L^-1/2 in the bulk and L^-1 in the last decoder block at init (16 seeds, depths 4..32,
  null and detector in `sinkhorn_depth.md`). Deriving it is `docs/todo.md` (mHC): it needs a Lean claim and a
  degree-0-reader analysis.
- `alpha_pre` read −1.05 through two checker effects: a Jensen bias of per-seed logs on rows pooling L blocks, and
  the first block, which the derivation calls null, pooled in. Both are fixed in `validate`.
- `mhc_eps.md` W1 / W2 are the cause of neither row; they are not folded in.
- Fixed-branch rows and the gate's verdicts: `data/fixed_depth_{48,96}seeds.txt`. `alpha_pre`'s power rule asks ~92
  seeds at 48 and ~360 at 96 (one heavy seed widened its se): the row stays listed as underpowered in #384, not as a
  miss.
- `streams_apart.py` and `analyze.py` ran on the paired reading (`varying=False`), before `fit` took it as an argument.
