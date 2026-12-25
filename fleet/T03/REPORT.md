# F200-T03: a floored divisor behind a depth read: its base moment along depth and its crossover

Status: DONE as a derivation and a numpy check; nothing in the engine, tests or docs was edited. The engine was not
run (no torch / verified core in this VM): code readings below are from source and the goldens at master bbf02df.

## What the 19,200 cells are (correction to the task's premise)

They are not behind a plain sum stream. A pre-norm sum stream's moment has depth exponent 0, and
`solve._eps_crossovers` records nothing for it ("a moment of exponent 0 has none"): the stream's moment is
q0 + J L^(1-2α) c >= q0 for every α in [1/2, 1] (check part 4), so a divisor above eps at the start never crosses.

Every cell is in the five `replica_kimi_k3_*` goldens (3,840 each) and sits behind a **depth read** (Block AttnRes,
`primitives/depth_read.py`), whose forward is L^-1 and whose moment has exponent -2:

| family | divisor | cells | status here |
|---|---|---|---|
| A | the norm after a read (`blocks.*.norm1/2.weight`, `norm.weight`), eps on the read's mean square | 12,000 | derived |
| B | the read's own key RMSNorm (`depth_read_*`, `KEY_EPS` 1e-12), eps on a source's mean square | 7,200 | reduced to an open item |

`attnres.txt` carries the same two families (17,920 more cells). The location is "underived" only because
`DepthRead` has no `base_value` (its mixture falls to `defn.init._pool`, which needs shared fresh maps), so the
moment's base is `UNIT`.

Prior work: `results/pro_answers` has nothing on it (one unrelated hit, `verify/v41_rows/sinkhorn_depth.md`);
`cl-ref-crossover-demo*` are width crossovers; `claude/floored-divisors-crossover-6vksqg-depth` (2026-12-03) is the
O25 machinery, no depth-read base value. todo O25 lists this as open ("its norms' crossovers along depth underived").

## Derivation (family A)

Setting: a read at a zero query over k sources: the stack's start v_0 (per-row mean square q0), the completed block
sums, and optionally the block's partial sum. Every write is y = L^-α W u with W the block's own zero-mean map.

1. **Exact** (claims.DEPTHMIX_UNIFORM_WEIGHTS, Lean-proved): at a zero query the read is h = (1/k) Σ_s v_s, whatever
   the keys.
2. **Exact**: for writes in computation order a < b, E<y_a, y_b> = 0 and E<v_0, y_b> = 0. Condition on everything but
   W_b: y_b is linear in W_b, which is zero-mean and independent of the rest. Needs only that each write ends in an
   untied zero-mean map drawn independently (what `depth_push.UNCORRELATED` states, and `retention.transport` /
   `Base.centred` already witness for sums). No Gaussianity, no width limit.
3. **Exact**, from 1 and 2: M(L) := E|h|²/n = (q0 + Σ_writes E|y|²/n) / k², hence
   **M(L) >= q0 / k(L)²**, for every α and every write size. The entries of h stay pairwise uncorrelated over the
   feature dims when every source's are (`Base.centred` carries over: LayerNorm's centred moment keeps 1 - 1/n).
4. **Exact**: k is the affine count `depth_read.most_sources`: k(L) = 1 + (L - 1) p + behind + partial (p pushes per
   block), largest at the last block, so the last block's read is the worst copy.
5. **Model** (two-sided, not needed for the rule): with J writes per block of base moment c each,
   M = (q0 + J c L^(1-2α)) / k² up to the affine offsets: the floor is tight as L grows for α > 1/2 (ratio
   1 + J c L^(1-2α) / q0 → 1) and off by the Θ(1) factor 1 + J c / q0 at α = 1/2. c is not derived in general (a
   write behind a nonlinearity has no exact base), so only the lower side is claimed.
6. **Stated** (existing conventions, unchanged): the branch is decided on the population moment against eps
   (`UNIT_CROSSOVER_CONSTANT`), not row by row (todo O26 (b)); base values read init constants at their declared
   value (O26 (d)).

**Rule.** For a floored divisor reading a zero-query depth read, the eps-free branch holds at every depth with
k(L)² eps <= q0·(centred share), i.e. up to the ratio

    r* = (sqrt(q0 / eps) - b) / (p L_base),    b = 1 - p + behind + partial,

a conservative (lower) location, α-free. For b >= 0 (one push per block: always) k(r L_base) <= r k(L_base), so the
engine's existing pure-power `_meets` on the base value sqrt(q0) / k(L_base), side `AT_LEAST`, gives a location
<= r*: no new location code is needed. Example: q0 = 1, eps = 1e-5 on the mean square: k* = 316 sources.

**Refusals (the rule gives no base, the location stays unknown):** a query not zero at init (weights depend on the
sources: step 1 fails; `RANDOM_QUERY` reads only an upper scale), a write not ending in its own fresh zero-mean map
(depth-tied or zero-init last map, a shared component: step 2 fails), a start base that is `None` / `UNIT` /
`AT_MOST`, an unknown base depth (`most_sources` None).

## Family B (the keys' floor)

The quantity is one source's mean square. The smallest source is a single write, and by step 2 every source is at
least one write's moment: c L^-2α exactly, a pure power, so `_meets` already places it once the write's base is
known from below: r = (c L_base^-2α / eps)^(1/2α) (≈ 1e6 sqrt(c) blocks at α = 1, eps 1e-12). What is missing is not
depth theory but the write's base value: K3 has no branch multiplier, the depth factor sits in the init sigma, and
base values read init constants at their unit value (todo O26 (d)); a write behind GELU / attention also needs a
lower base through that op. Not delivered; it is O26 (d) plus a lower base per producer. At a zero query the
forward does not read the keys at all (step 1), so these cells could alternatively be narrowed to the query's
gradient and change rows; that is a `crossover_reach` question, not checked here.

## Numpy check

`python fleet/T03/check_depth_read_floor.py` (numpy only, ~1 min), last line `ALL OK`. Width 256, 24 seeds.

1. Identity and floor, α in {1/2, 3/4, 1}, L = 2..64: measured M matches (q0 + Σ write moments) / k² within the
   cross terms' sampling band; M / floor runs 1.77-2.02 at α = 1/2 and falls 1.38 → 1.04 at α = 1 (step 5).
2. Crossover at eps = 2e-3, base depth 2: located 10.7x (L = 21.4); measured crossing L = 30 (α = 1/2) and L = 22
   (α = 1), both above the location and inside the upper enclosure from the writes' measured moments.
3. Negative controls, both refused by the rule and both violating its bound: writes tied to the start
   (M = 3.1e-3 < q0/k² = 3.5e-3) and a non-zero query against the start's key (M = 2.8e-4).
4. Plain sum stream: state moment within [1.0, 2.0] q0 at every L: no depth crossover.

Limits: one toy stack (ReLU after an eps-free norm, one push per block), population means over seeds; it does not
run the shipped code path.

## Claim (tensor_engine/claims form, for `claims/depthmix.py`)

```python
DEPTHMIX_STATE_FLOOR = Claim(
    name="depthmix_state_floor",
    bounds=Bounds.LOWER,
    conditional_on=("each source after the first is a sum of writes, each linear in its own zero-mean map drawn "
                    "independently of the start and of every earlier write (`depth_push.UNCORRELATED`), so the "
                    "cross second moments vanish; the Lean statement takes them as a hypothesis",),
    used_by=("the depth_read primitive's base value at a zero pseudo-query: a lower bound on its output's RMS at "
             "init, which places the crossover of a floored divisor reading it along depth"),
    statement=("A uniform mixture h = (1/k) sum_s v_s of k >= 1 sources whose first is uncorrelated with the sum of "
               "the others has E|h|^2 = (E|v_0|^2 + E|sum_{s>0} v_s|^2) / k^2 >= E|v_0|^2 / k^2. Exponent reading "
               "with k = N^sources: the read's RMS is at least the start's at -sources."),
    terms=((("sources", F(-1)),),),
    lean_identity="""
∀ (k : ℕ) (a r c : ℝ) (hr_at_least_one_term : 0 < k), 0 ≤ r → c = 0 →
  a / (k : ℝ) ^ 2 ≤ (a + 2 * c + r) / (k : ℝ) ^ 2
""",
)
```

(a = E|v_0|², r = E|Σ_{s>0} v_s|², c their cross moment.) Step 2's vanishing cross moment is the conditional part;
tying it to the shipped code is the existing fresh-write witness (`defn.writes.fresh`, `retention.transport`), not
a new proof.

## Where it goes and what it replaces

- `tensor_engine/defn/init.py`, `base_value`: one rule for a uniform mixture over an entries slot, i.e. the case
  `t.Ein` of `softmax(logits over ENTRIES)` with values where the logits' parameter is `provenance.zero_at_init`:
  `Base(start.value / k_base, AT_LEAST, centred=start.centred ∩ feature dims)`, k_base from the entries label's
  base extent (the read's `most_sources` at the base build), the start's base read through the stack's `Fold`
  (`retention.start` already gives the stream's lower side; the partial input needs its `retention.transport`
  witness). A rule on the term, not a `DepthRead` hook: any uniform softmax mixture over a fold's entries gets it.
- No change to `_eps_crossovers`: with the base `AT_LEAST` its `known` turns true and `_meets` places `at`.
- Replaces, for family A: the `UNIT` reading ("the moment's base value read at 1", "holds below unknown") on the
  forward crossover of each norm behind a read, and with it the `PastCrossover.at = None` refusal
  ("undetermined past crossover at depth an underived ratio"), which today refuses every build off the base depth.
  With a located crossover the fields are emitted for depth ratios below it and refused only past it.
- Goldens (derivation shards for `replica_kimi_k3_*`, `attnres`) regenerate on a train; the `-1` limit attenuation
  diagnostic is unchanged.

Open before landing: (i) `most_sources` raises on non-whole block counts, so the base count must be read at the
base build only; (ii) with several pushes per block b can be negative and `_meets` is then not conservative: use r*
directly or refuse; (iii) the cells also name `depth_read_*` (family B) in their closure, so family A alone does not
clear a cell whose rows rest on both: the 12,000 / 7,200 split above counts cell lines per divisor, not cells freed.
