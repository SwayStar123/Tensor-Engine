# Wave E · P310 · master `3e44c256d`

- Mixtral already had depth. Keep it and add E. Fine-grained Moonlight starts at n = 128 so the routed use count (64) sits strictly below both expert fans at the base. At n = 64 the counts tie and the hidden fan varies as n/G.
- mHC stays at four streams and uses Lion in `wE-mhc-lion`. `experiments/models/deepseek.py:47` fixes the count and `tensor_engine/primitives/hyper_residual.py:162` rejects a growing stream axis.
- SOAP spread s models participation over fan^s rotated coordinates on each side. `tensor_engine/calculus.py:2609` requires rank one for spread, and `:1902` checks that declaration against the normal 256-token trace. `wE-llama-soap-spread` instead keeps the default rank reading and refreshes both bases every step, a different executed update from wave 4's ten-step cadence. This replacement may have the same exponents.
- `UnitInit` fixes stored parameter init at unit scale and moves effective init into forward multipliers. The exact RMS-one constraint on every activation and gradient is outside this gauge. `wE-llama-unit-muon` uses `UnitInit` with the regular forward and backward pass.
- Wave 4 ViT Muon and fixed-rank LoRA already had symbolic depth via `stacks`, confirmed by the P180 frozen answers' depth base. ViT adds the independent MLP expansion ratio. AdamW LoRA combines depth with the rank axis from `w4-lora-rank`. Moonlight LoRA also grows rank so that both adapter fans qualify. Both LoRA prompts use the same AdamW checkpoint convention as the pinned pretraining solve, which unfreezes the base on the adapter-bearing graph.
- The sphere variant uses relative, radius-normalised Adam steps. Wave 4 nGPT used raw Adam steps before retraction. The sphere holds each initial vector norm fixed and retraction removes the radial component to first order.
- B/D cases reuse the weak-force convention. Lion keeps both β values fixed and its stationary response may remain undetermined. The factored, clipped Adafactor tables state the engine's inactive-clipping premise.

## API anchors at `3e44c256d`

| Used by | Definition and dispatch |
| --- | --- |
| Optimizer exports | `tensor_engine/__init__.py:20` (ADAM, LION, SOAP, Assignment, Chain, Elementwise, Rotated, Sphere), `:26` (ADAFACTOR, NORMUON, UnitRMS), `:28` (MOONLIGHT, NGPT), `:39` (EngineOptimizer) |
| AdamW, Lion | `tensor_engine/calculus.py:3225` (ADAM), `:3226` (LION), `:1249` (Elementwise), `:1277` (slow vs fixed memory), `:1471` (execute) |
| Moonlight, NorMuon | `tensor_engine/geometry.py:48` (MOONLIGHT), `tensor_engine/calculus.py:3436` (Assignment), `tensor_engine/param_geometry.py:541`, `:545`, `:557` (is_vector, is_matrix, both_fans_grow), `tensor_engine/update_norms.py:79` (UnitRMS), `:591` (PostSecondMoment), `:805` and `:808` (NORMUON recipe and descriptor) |
| SOAP, Adafactor | `tensor_engine/calculus.py:3083` (Chain), `:2555` (Rotated), `:2581` (rank and spread defaults), `:2584` and `:2739` (refresh cadence and execution), `:1817` and `:1893` (read_rank and dispatch), `:3231` (SOAP), `:1082` (factored moment), `tensor_engine/update_norms.py:224` (Clipped), `:283` (ADAFACTOR) |
| Gauges, sphere | `tensor_engine/parameterization.py:42`, `:51` (MultiplierFree, UnitInit), `tensor_engine/calculus.py:3317`, `:3615` (Manifold, Sphere), `tensor_engine/geometry.py:31`, `:41` (raw row-sphere preset), `tensor_engine/roles.py:528` (stream_sides), `tensor_engine/torch_bridge.py:99` (sphere side dispatch), `tensor_engine/torch_optim.py:75`, `:195`, `:201`, `:258`, `:287` (executor, norms, retraction, radius, direction) |
| Trace and schedules | `tensor_engine/frontend.py:1052` (`widths`, `layouts`, `stacks`, `axes`, `scale_bases`, `pretrained`), `:2638` (stack detection), `tensor_engine/solve.py:2947`, `:4585` (derive_for, pretraining), `tensor_engine/parameterization.py:168`, `:299` (parameterize, format_table), `tensor_engine/sde.py:47`, `:311` (parameter_exposures, TrainingScale.weak_force) |
| Traced models | `experiments/models/llama.py:31`, `:61`, `:139`, `:178` (Attention, DeltaMixer, SwiGLU, Llama), `experiments/models/deepseek.py:270`, `:300` (Sublayer, Collapse), `experiments/models/vit.py:44`, `experiments/models/resnet.py:27`, `experiments/models/lora.py:65`, `tensor_engine/primitives/grouped.py:197`, `tensor_engine/primitives/route.py:908` |

Static verification only. All equivalence widths are at most 128. The existing standalone sources suffice.
