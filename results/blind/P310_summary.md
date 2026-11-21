# P310: blind campaign wave E (engine at master 3e44c256d, `D:/wt/base-blindE`)

Method as P180 (pipeline `results/blind/pipeline/`, cases `cases_w6.py`, setups `setups_w6.py`, notes `w6_notes.md`).
All 16 cases `equiv.py`-exact (mHC to float rounding, as w4-mhc). Engine answers frozen before every blind run; astra +
sol xhigh sandboxed (0 exec/tool lines in all 32 logs). Stage-1 normaliser: local Codex gpt-6.2-sol xhigh (cells +
mapping files below). Stage-2 referees NOT run (briefs `pipeline/briefs/P310-<case>-referee.md`). "Outlier" below is
the unblinded normaliser reading (engine vs the two blind answers), not a verdict.

Variant changes from the worker's list: SOAP with a nonzero spread needs rank one, which the engine's rank check refuses
at the normal token count, so wE-llama-soap-spread varies basis refresh cadence instead; mHC has no stream-count axis
(the engine rejects a growing stream axis), so wE-mhc-lion is width x depth.

| case | optimizer, axes | AGREE / DIFF | engine reading (unblinded) |
|---|---|---|---|
| wE-llama-bd-lion | Lion; n L B D | 84/0 | agree |
| wE-llama-adafactor-default | Adafactor factored+clip; unfactored no clip | 168/0 | agree |
| wE-llama-sphere | Adam on row spheres | 84/0 | agree |
| wE-llama-bd-adafactor | Adafactor; n L B D | 84/0 leading powers | agree (others add crossover formulas) |
| wE-llama-unit-muon | Moonlight, unit gauge | 75/2 | extraction only |
| wE-llama-soap-spread | SOAP | 94/2 | **engine outlier**: wk/wv ε n^-1/2 L^-1 vs L^-1 (P157 rank class; open PR #379 fixes it) |
| wE-mixtral-experts | AdamW; n L E | 87/4 | **engine outlier**: routed + router ε E^-1/2 vs E^0 (MoE ε class 4, P180 2nd referee) |
| wE-auxfree-muon | Moonlight; n E | 92/4 | **engine outlier** (new, medium-high): expert Muon NS ε E^-1/2 vs 1 (exposure class on a Muon ε); router σ: three different rules |
| wE-finegrained-muon | Moonlight; n G | 120/8 | **engine outlier**: router σ n^-1 vs n^-1 G^1/2; gate/up σ extra G^-1/4; w_down NS ε G^-2 vs G^-3/2 (P156 class under Muon); router and gate/up NS ε three-way |
| wE-resnet-normuon | NorMuon; n L | 81/6 | **engine outlier** (rank / NorMuon class, high): conv η n^-1/2 vs n^-1 (λ inverse); conv1 NS ε min(L^-1, n^-1/2) vs min(n^-1, L^-1); head.bias σ free choice |
| wE-lora-muon | Muon adapters; n L r | 36/28 | **engine outlier** on A σ (n^-1 vs n^-1/2, coherent-action premise); η / NS ε / λ three-way |
| wE-lora-depth | AdamW adapters; n L r | 48/8 | A σ n^-1 vs n^-1/2 (same premise); B ε three-way (n^-3/2 L^-1 vs n^-1 L^-1) |
| wE-vit-muon-depth | Moonlight; n L F | 147/5 | bias σ (known free-choice class) |
| wE-gdn-bd-adamw | AdamW; n B D | 420 long-run powers agree; 300 full-rule DIFF | engine gives noise-dominated monomials; both blind answers add the mean-gradient (signal) term and a finite-run Λ(η) (missing crossover, medium) |
| wE-mhc-bd | AdamW; n L B D | 104/99 | depth: engine conditional on eL fixed (Sinkhorn ε ∝ L^-1 class); hc.*/collapse ε width powers differ from sol in 11 cells (P165 class) |
| wE-mhc-lion | Lion; n L | 226/3 (99 n/c) | width all agree; engine's Sinkhorn ε ∝ L^-1 depth assumption again; base_post zero-init symmetry shared |

Referee next (new classes): auxfree-muon, finegrained-muon, resnet-normuon, lora-muon, lora-depth, gdn-bd-adamw, mhc-bd.
Known classes, no re-referee: soap-spread, mixtral-experts, vit-muon-depth, mhc-lion.
