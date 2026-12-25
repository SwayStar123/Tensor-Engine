# F200-C12: how much of the LP can the verified core already rebuild?

`F200-C12 | DONE | not killed: the core justifies 85% of the Python LP's rows on five zoo graphs (98.7% on mlp + transformer), but its own row emission (`required`) completes on only 3 of 9 solves`

Master bbf02df, Adam, strict check. Script `coverage.py`, raw output `coverage.txt`.

| graph | solves | rows | justified strictly | every what-if family accepted | `required` rebuilds | coefficients certified |
|---|---|---|---|---|---|---|
| mlp | 1 | 68 | 67 (98.5%) | 67 | 1/1 | 9/9 |
| transformer | 1 | 321 | 317 (98.8%) | 317 | 1/1 | 40/40 |
| gpt | 1 | 496 | 458 (92.3%) | 496 | 0/1 | 0/57 |
| attention_block | 3 | 360 | 324 (90.0%) | 348 | 1/3 | 17/51 |
| deep_transformer | 3 | 954 | 711 (74.5%) | 780 | 0/3 | 1/87 |
| all five | 9 | 2199 | 1877 (85.4%) | 2008 (91.3%) | 3/9 | 67/244 |

Per row family (all five): bound 762/762; term 1039/1174 (88%); require 63/195 (32%); stream 3/45 (7%);
desideratum 10/23.

Rejected rows by first blocker family (322 rows):

| family | rows | where |
|---|---|---|
| exact minimum (`a row reads an exact minimum`, refused, no what-if) | 150 | deep_transformer 138, attention_block 9, transformer 3 |
| depth tying | 58 | deep_transformer (stream 42) |
| decided premise (orthogonal addends, `Cert.moment`) | 38 | gpt |
| credit `init_coherent=…averaged` | 24 | attention_block |
| update attained | 12 | deep_transformer |
| other refused (no replayed term; nondegenerate desideratum; non_lazy row unmatched) | 19 | all but gpt |
| desideratum coverage | 9 | deep_transformer |
| depth | 8 | deep_transformer |
| across overlap, unstated premise (as a row's first blocker) | 0 | |

`required` stops on: gpt `desideratum coverage > decided premise`; deep_transformer `depth tying > depth > update
attained > refused`; attention_block (2 solves) `unstated premise` (refused).

Reading:

- Not R0's gap list restated at the row level: the named graphs are at 98.7% and fully certified, the wider set at
  85%. The kill threshold fails only on deep_transformer (74.5%).
- The largest gap is not in the task's list: rows reading an exact minimum `M` (47% of rejections), which the core
  refuses outright and no what-if lifts. One emitter needs the core to emit minima, not only replay rule calls.
- Depth (tying + depth + stream rows) is the second: 66 rows, all deep_transformer; stream rows are 7% covered.
- `todo.md`'s "Strict: 15 of 355" is stale for these graphs (mlp + transformer alone certify 49).

Limits of this measurement:

- "Justified" means the core checks a row Python supplied, with Python's logged rule calls. The emitter direction is
  `required`, which is all-or-nothing per solve (first refusal only) and whose rows the core does not export, so the
  row-set comparison `required` vs `_build_rows` (missing or extra rows) is unmeasured; it needs a core op that prints
  `Cert.entries`. Where `required` succeeds it only shows x* satisfies its rows.
- Blocker = the single what-if family that changes the row's rejection; refused families are named by their text.
- Replica (llama-dense) not finished inside the budget (>9 CPU min in emission, 4 jobs on 4 cores); stopped.
- gpt-style graphs: rows 92% justified yet 0 coefficients certified, since every dual reads a blocked row; row
  coverage overstates coefficient coverage.
