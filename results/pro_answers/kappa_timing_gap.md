# κ replica timing gap: cause and price

Labels: **[num]** measured here, **[extr]** extrapolated. Uncontended 4-core / 15 GB VM, `uptime` before every run, `load1` in each log
(`kappa_timing_gap.d/*.log`; `table.md` is the full table; driver `replica_cost.py`, run lists `chain*.sh`). One replica = `tp.kappa._run`
(seed 0, pilot step: init forward + backward + 7 stepped forwards), group `out.weight`, P = 32, Adam, other groups frozen, B = 1 unless stated.
Heavy runs cut after the first stepped forward (`mf1`) where marked. RSS cap 12 GB.

## Cause

**Dense: #430's head compacts the vocabulary dim; master and the current checkout do not.** `LimitModel(present_ids=torch.unique(tokens))`
(commit `a7e179d3` "an id dim runs at its batches' ids alone (lookup_dims)", with `d80b0fb1`) runs the id dim `f50304` at the ≤ 64 ids the
batch presents instead of 50304 particles-by-rows. That commit is on `claude/certify-kappa-cross-arch-inkr8k` only: not an ancestor of
master (36fae2e) or of this checkout (`git merge-base --is-ancestor` both false; `grep present_ids tensor_engine` empty here).

Controlled A/B, identical code (#430 head), dense v4, B = 1, load1 1.2–1.7 **[num]**:

| #430 head | init fwd | backward | stepped fwd | replica total |
|---|---|---|---|---|
| as shipped (`present_ids`) | 0.22 s | 0.38 s | 0.15–0.2 s | 1.95 s (7 fwds) |
| `present_ids` argument removed (one-line edit) | 19.7 s | 30.8 s | 17.8 s | ≈ 175 s (composed; cut at 1 fwd: 76 s) |

About 90× per phase, from that one argument. The py-spy profile on the current code (`pyspy_cur_dense_v8_inclusive.txt`) puts the time in
`Tape.linear_map` / `Layout.regrouped` / `fixed_map` / `Reshape.limit`: dense ops over the 50304 dim; on #430 the replica is a few % of the run
(`pyspy_p430_dense_v8_inclusive.txt`). So there is no hidden bug in the current code: it runs the full vocabulary, the earlier 42–51 s init forwards were
this cost (26–29 s uncontended) times a contention factor (~1.7×).

**Contention** (the rest of the 8–20× for GDN/KDA, and the 1.7× for dense). Same GDN v8 init forward, current code **[num]**: 29.8 s at load1 1.35;
**192 s** with three busy-loop processes on the 4 cores (load1 5.1), and `build_graph_model` 9 s → 204 s (22×). The loops
ran 400 s (`timeout 400`): the last ~15 s of that init forward, and its backward and stepped forward (51 s, 31 s, the
uncontended values), ran without them. `chain3.sh` now tracks its own PIDs and runs the loops 1500 s; the committed
`contended3_*` log and `chain3.status` are from the earlier version (`pkill`, 400 s), not rerun. BLAS threads (4 default,
GDN/KDA use cpu/wall ≈ 1.6–2) oversubscribed against other workers turn into 6–22× slowdowns. The earlier worker's GDN v32 init forward of 606 s
(load 4–7) is **42 s** here (load1 1.9–2.4), a 14× contention artefact.

**Not a cause:** B (1 vs 3: 252 vs 273 s dense v4 current), P, V (init forward is nearly flat in V), float dtype, sample. Master vs current (#435/#437/#440/init-law):
same dense time (28.9 vs 26.3 s init); master's backward exceeds 12 GB RSS from dense v8 up (current's #437/#440 changes bring it under), GDN v8 init on master
82 s vs 30 s (#437's short-conv). So #437/#440 explain GDN, not dense.

**Residual**: the published "GDN init forward 26 s at V/2" is 42 s here (v32, current); #430's own GDN v32 init is 169 s (it predates #437's short-conv).
The #437/#440 descriptions are not in `git log`/this VM; I could not read the PRs, so their exact V/B settings are unverified. The referee's dense v4 B = 3: 5.4 s whole replica on #430 here (14 s on theirs) **[num]**.

## Measurements (wall s, 4 BLAS threads; load1 in logs)

| run | init fwd | backward | stepped fwd | RSS after init / bwd peak GB |
|---|---|---|---|---|
| current dense v4 (full, 7 fwds; replica 252 s, B = 3: 273 s) | 26.3 | 21.3 | 22.9 | 2.2 / 2.2 |
| current dense v8 / v16 / v32 (mf1) | 26.9 / 28.7 / 29.7 | 22.1 / 23.2 / 23.4 | 25.8 / 25.6 / 24.9 | 2.6 / 3.4 / 5.7; bwd 6.5 at v32 |
| current dense v64 | 32.4 | killed > 12 GB in backward | – | 10.3 / > 12 |
| #430 dense v4 / v8 / v16 / v32 / v64 (mf1) | 0.22 / 0.35 / 0.71 / 1.3 / 3.0 | 0.38 / 0.61 / 1.4 / 2.3 / 5.3 | 0.2 / 0.3 / 0.5 / 0.8 / 1.8 | v64: 3.8 / 5.7 |
| master dense v4 (full) | 28.9 | 27.8 | 23.8 | – (v8+: bwd > 12 GB, killed) |
| current GDN v8 / v32 | 29.8 / 41.8 | 51.1 / 63.5 | 32.3 / 41.9 | 2.6 / 7.2; v32 bwd 8.1 |
| current GDN v64 | killed > 12 GB in init fwd | | | > 12 |
| #430 GDN v8 / v32 | 42.8 / 169.2 | 90.5 / 320.2 | 48.2 / 176.0 | v32 6.0 |
| current KDA v8 / v16 | 512 / 521 | 868 / > 142 (killed > 12 GB) | v8: > 390 (30-min cap) | 4.8 / 8.5 |
| current KDA v32 | killed > 12 GB at 268 s in init fwd | | | > 12 |
| #430 KDA v8 | 128 | 783 | 117 | 7.6 peak |

## Price (single-core hours per replica; cpu ≈ wall × 1.2 dense, × 2 GDN, × 1.3 KDA, from `cpu_s`/`seconds` in the logs)

Replica = init + backward + 7 stepped forwards (full replicas measured only for dense v4; the rest composed from measured phases **[num composed]**, v64/v128 **[extr]**).
Dense growth: init ≈ 25.5 + 0.11 V s, others ≈ flat; GDN ×1.17 per V doubling (from v8→v32); KDA time flat in V (v8→v16), memory linear (0.46 GB/V).
**KDA never completed a stepped forward on the current code.** Measured lower bounds **[num]**: v8 init 512 s (563 cpu-s), backward 868 s
(1397 cpu-s), first stepped forward > 390 s (cut by the 30-min cap); v16 init 521 s, backward > 142 s (RSS cap); v32 init > 268 s (RSS cap).
So a v8 replica costs > 1960 cpu-s (> 0.54 cpu-h) from its two completed phases alone, and "flat in V" rests on the v8/v16 init forwards only.
The 1.8 cpu-h figure ((512 + 868 + 7 × 512) s × 1.3, one cpu/wall factor for all phases; the measured init 1.10 and
backward 1.61, weighted by the scenario's phases, give 1.19, i.e. 1.6 cpu-h) is **scenario S** (assumed, not measured): each of the 7 stepped forwards costs one init forward (512 s wall, ×1.3 cpu),
as it does for dense, GDN and #430's KDA (stepped 117 s vs init 128 s), and the cost stays flat from v8 to v128.
All three groups priced like `out.weight`: a **lower bound** (`tok` / `norm` groups were slower and over the RAM cap in the earlier worker's runs).

| model, current code | v32 | v64 | v128 | RSS (v32 / v64 / v128) |
|---|---|---|---|---|
| dense, cpu-h per replica | 0.076 [num composed] | 0.080 [extr] | 0.090 [extr] | 6.7 [num] / ≥ 10.3 init, > 12 bwd [num] / ≈ 20 [extr] GB |
| GDN | 0.22 [num composed] | 0.26 [extr] | 0.30 [extr] | 8.1 [num] / > 12 [num] ≈ 14 / ≈ 28 [extr] GB |
| KDA, measured floor | > 0.54 [num at v8; v32 ≥ v8 assumed] | – | – | > 12 [num] / – / – |
| KDA, scenario S | ≈ 1.8 [extr from v8, assumes S] | ≈ 1.8 [extr] | ≈ 1.8 [extr] | > 12 (≈ 16) / ≈ 31 / ≈ 60 [extr] GB |

Total cpu-hours for R replicas × 3 groups × the three widths (v32, v64, v128) **[extr]**:

| model | R = 12 | R = 64 | R = 160 |
|---|---|---|---|
| dense (current code) | 9 | 47 | 118 |
| GDN | 28 | 150 | 374 |
| KDA, scenario S | 193 | 1030 | 2580 |
| KDA, measured floor (v8 floor at every width, cost assumed non-decreasing in V) | > 58 | > 313 | > 784 |

Dense with #430's id compaction (wall s per replica composed from the phases, 4 threads: v32 ≈ 9, v64 ≈ 21, v128 ≈ 50 [extr], RSS ≈ 6 GB): R = 160 × 3 groups × 3 widths ≈ 11 h wall, against ≈ 98 h wall (118 cpu-h) on the current code: ~5–25× cheaper per replica (v128 to v32).
Memory, not time, binds on a 15 GB box: dense v64 (and GDN v64, KDA v32) do not fit in the current code; v128 needs ≈ 20 / 28 / 60 GB.
Under scenario S, KDA is ≈ 6–8× GDN per replica (v32 to v128; on the measured floor > 4.7× GDN's 0.115 cpu-h at v8) and has no compaction-style fix measured here; its time is in `Tape.bilinear` (earlier profile), unchanged by `present_ids` beyond the init forward (128 s on #430).
