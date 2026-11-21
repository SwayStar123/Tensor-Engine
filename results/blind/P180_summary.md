# P180 / P190: blind campaign waves 4-5 (engine at master 9ca8e43e5, `D:/wt/base-blind4`)

Method as P157 (pipeline `results/blind/pipeline/`; cases `cases_w4.py`, `cases_w4b.py`, `cases_w5.py`; setups
`setups_w4*.py`, `setups_w5.py`; new standalone models `models/{moe,mhc,hc,lora_gpt}.py`, all `equiv.py`-exact).
Engine answers frozen before every blind run; astra + sol xhigh sandboxed (0 exec attempts in every log); blind Opus
normaliser + referee (with CPU probes) on every case with a substantive DIFF not already covered by a known class.
33 cases designed, 32 run (w4-hc: engine refuses unconstrained hyper-connection mixing, `hyper_residual` needs a
`mixing_bound` op such as Sinkhorn: a stated limit, research target).

## Results (engine label in `pipeline/briefs/<P>-<case>-mapping.txt`)

| case | optimizer | AGREE / DIFF | outcome (unblinded) |
|---|---|---|---|
| w4-mixtral | AdamW | 104/0 | agree |
| w4-dsmoe | AdamW | 128/0 | agree |
| w4-dsmoe-muon | Moonlight | 128/0 | agree |
| w4-finegrained | AdamW, G axis | 109/7 | **engine loses all 5** (w_gate/w_up σ G^-1/2, P156 class; w_down ε G^-2 -> G^-1; router ε), high/medium |
| w4-auxfree | AdamW, E axis | 99/5 | engine loses expert/router ε E^-1/2 and router σ (medium) - see MoE ε below |
| w4-moe-raw | AdamW, raw top-k | 82/9 | **engine loses**: routed branch ~1/E uncompensated (w_down σ/η/λ need E), moe_norm ε, router σ (high) |
| w4-mhc | AdamW | n agree; ε 11 DIFF | engine wins depth / pre / collapse / fn-depth; loses res ε (P165 class, now n^-3/2 and n^-2); shared: hc.fn ε n^-1 -> n^-3/2 |
| w4-mhc-muon | Moonlight | ε 15 DIFF | engine (Sinkhorn ε ∝ L^-1 assumption) loses depth form (medium); res ε (P165 class) |
| w4-lora | AdamW adapters | 58/6 | DIFF only on A init law (data-dependent vs independent); engine consistent with astra |
| w4-lora-rank | AdamW, rank axis | 58/6 | **engine wins** (A init n^-1 r^1/2, B ε n^-3/2 r^1/2), high |
| w4-llama-soap | SOAP | 94/2 | wk/wv ε: P157 rank class (not re-refereed) |
| w4-llama-soap-rank1 | SOAP spread 1/2, 0 | DIFF 12 | wq/wk zero gradient at T=1 sized (P157 zero-gradient class; T=1 was a design choice to satisfy rank-one) |
| w4-llama-adafactor | unfactored+clip; factored no-clip | 192/0 | agree |
| w4-llama-adafactor-rel | relative step | 89/7 | **engine loses λ** (ηλ = η² vanishes), high |
| w4-llama-relative | LAMB, LARS | 14 DIFF | **engine loses λ** (same class), high |
| w4-llama-mini-ademamix | Adam-mini, AdEMAMix | 168/0 | agree |
| w4-llama-mars | MARS-AdamW, MARS-Lion | 192/0 | agree |
| w4-llama-normuon | NorMuon, AdaMuon | 27 DIFF | **engine loses** NorMuon wk/wv η/λ/ε (rank class), high; AdaMuon all matrices n^-1/2 vs n^-1 limit (medium; crossover at n ~ 2e5) |
| w4-llama-ngpt | row sphere, projection kept | 96/0 | agree (P157 prompt defect fixed) |
| w4-llama-unit | unit gauge | 84/0 | agree |
| w4-llama-hyperp | HyperP | 94/2 | **engine loses** wk/wv η 1 -> n^-1/2 (rank class), high |
| w4-llama-bd-adamw | AdamW, B and D | 96/0 | agree (η B^1/2 D^-1/2, ε B^-1/2, 1-β B/D) |
| w4-llama-bd-sgd | SGD, B and D | 84/0 | agree |
| w4-llama-bd-muon | Muon, B and D | Muon cells undetermined in all three (engine honest); AdamW crossover form only | no loss |
| w4-vit-muon / resnet-muon | VMuon | 5 / 1 DIFF | bias σ free choice (engine 1) |
| w4-cnn-muon | VMuon | 12 DIFF | BN-cancelled conv biases sized (P157 class) |
| w5-dsmoe-sgd | SGD | 112/0 | agree |
| w5-mhc-sgd | SGD | n agree; depth n/c | engine's Sinkhorn ε ∝ L^-1 assumption again; zero-init base symmetry (shared) |
| w5-vit-sgd / resnet-sgd | SGD | 5 / 1 DIFF | bias σ free choice |
| w5-auxfree-bd | AdamW, n E B D | 4 DIFF groups | engine expert ε E^0 here vs E^-1/2 without B/D (inconsistent); engine gives rules in the E/D -> ∞ limit where astra = sol say none transfers (not refereed) |

## Engine losses by class (routed to HoE a4d21154dcaabf76b + AFTER_TRAIN)
1. **Relative-step decay** (new, high): LAMB / LARS / Adafactor-rel λ n^-1/2 -> n^1/2 (ηλ fixed). `relative.py:25-32`.
2. **Raw top-k route** (new, high): normalize=False branch ~1/E not compensated. `primitives/route.py` normalize=False.
3. **Rank read in a finite window hits η** (P157 class extended, high): HyperP and NorMuon wk/wv lr.
4. **MoE ε along E** (caution on P164 item 1, medium-high): second referee `P180_moe_eps_second_referee.md`: ε tracks
   √E[v̂|hit]; E^-1/2 to E* ≈ kBT·β2/(1-β2) ≈ 1e4, E^0 beyond and at init; k/N wrong everywhere.
5. **Reconfirmed**: P156 MoE σ along G (+ ε consequences); P165 mHC res ε (+ hc.fn ε); P157 zero-gradient class.

## Shared caveats the referees raised (all answers)
- Gate / router / hc ε sized at init grows to n^0 in training (no monomial); mHC zero-init bases with n^-1 projections
  leave the streams identical as n -> ∞; mHC blocks.0 res/pre parameters are dead; expert lr misses an exposure factor
  E^0.2 before levelling off.
