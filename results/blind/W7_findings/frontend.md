# W7 frontend / engine failures (engine 36fae2e31)

Every entry checked against its repro and `engine/<repro>.log` (last error line, verbatim; long name lists and the
exp message's example list trimmed to `...`) and `.done` (all `exit=1` unless noted). Paths are relative to
`results/blind/`. `W7_vit_ls_shampoo` (appeared mid-compilation, no notes, no `freeze.done`) is not covered.

## Cases

| case | status | concessions | optimizer | axes |
|---|---|---|---|---|
| convnext | frozen w/ concessions | 1 (channels-first LN as permute + `F.layer_norm`) | LION | width, depth |
| dit | frozen w/ concessions | 4 (MHA attention, per-patch output, no label drop, (head_dim, heads) coords) | ADAM | head_dim, depth, heads |
| dit_ademamix | frozen w/ concessions | 3 (dit's model) | ADEMAMIX | width, depth, batch, tokens |
| gnn | frozen w/ concessions | 2 (dense adjacency, `message_in` as three Linears) | ADAM | width, depth |
| mamba2 | frozen w/ concessions | 9 (split in_proj/conv, const A_log, sigmoid dt, per-channel D, const-SEQ loop, unfold conv, precomputed write/decay + expand, per-step cat, recurrent form, unsplit heads) | ADAM | width, depth |
| mixer | refused | 0 | SHAMPOO | width, depth |
| moe_ec | refused | 0 | ADAM | width, depth, experts |
| resnet_bn | frozen w/ concessions | 1 (transition blocks outside stage stacks) | SGD | width, depth, batch, tokens |
| unet | frozen w/ concessions | 6 (per-level containers, one skip per level + merge, `skip=None`, chunk before unsqueeze, `(1+scale)[...]`, separate token-layout q/k/v) | ADAM | width, depth |
| unet_adafactor | frozen w/ concessions | 6 (unet's model) | ADAFACTOR | width, depth |
| vae | frozen w/ concessions | 3 (noise as input, tanh-bounded logvar, per-example loss) | ADAM | width, depth, batch, tokens |
| vit_ls | frozen | 0 | MUON | width, depth |
| vit_ls_soap | frozen w/ concessions | 1 (shipped SOAP, no declared spread) | SOAP | width, depth |

## Crashes

| id | description | verbatim last line | minimal repro | others | expected |
|---|---|---|---|---|---|
| C1 | attention traced along `width` and `heads` together (head_dim = n/H): scores' `contract` delta rule, `over` dim `heads^-1 n` (rulelang `semantics.py:305 _eval_Term`) | `ValueError: term 0 of 2 (expected 1)` | `W7_dit/repro_heads_width_scores.py` | `W7_dit/engine/probe_heads_contract.log` (MHA and SDPA; each axis alone derives) | a derivation |
| C2 | `F.layer_norm(h, h.shape[-1:])` (runtime-shape normalized_shape), `frontend.py:5006 call_function` | `TypeError: object of type 'Node' has no len()` | `W7_dit/repro_layer_norm_runtime_shape.py` | - | trace as `nn.LayerNorm` or a clean refusal |
| C3 | product of two broadcast operands `x.unsqueeze(-1) * B.unsqueeze(2)`: internal `ValueError` from `graph._tensor` via `expand_copies` (frontend.py:7125), wrapped | `tensor_engine.errors.FrontendError: mul: duplicate tensor 'mul_copies_source'` | `W7_mamba2/repro_two_sided_broadcast.py` | - | a trace (or a refusal naming the cause) |
| C4 | graph check (`_run_check_graph`) feeds an engine conv the wrong layout: a `Conv1d` on a transposed (B, C, T) tensor gets (B, T, C); wrapped torch `RuntimeError` | `tensor_engine.errors.FrontendError: graph check could not run an engine op: Given groups=32, weight of size [32, 1, 4], expected input[2, 6, 32] to have 32 channels, but got 6 channels instead` | `W7_mamba2/repro_conv1d_token_layout.py` | `W7_unet/repro_attn_out_conv1d.py` (Conv1d reading an `einsum("bts,bcs->bct")` output: `... weight of size [8, 8, 1], expected input[2, 16, 8] to have 8 channels, but got 16 channels instead`; also `probe_conv1d_reduce2.log`, `probe_attention_variants.log`) | trace (it is the reference DDPM / Mamba layout) |

## Refusals where a derivation was expected

| id | description | verbatim last line | minimal repro | others | concession |
|---|---|---|---|---|---|
| R1 | op on a non-token physical layout (keepdim reduction, unsqueezed (B,C,1,1), conv layout) | `tensor_engine.errors.FrontendError: chunk: operation chunk does not handle non-token physical layout` | `W7_unet/repro_chunk_layout.py` | convnext `repro_channels_first_ln.py` (`sub:`), unet `repro_film_add.py` (`add:`, scalar + unsqueezed), gnn `repro_index_select_buffer.py` (`index_select:`, fixed table; `h[src]` traces), mamba2 `repro_masked_fill_layout.py` (`masked_fill:`), dit `probe_unpatchify.log` (`fold:`, `unflatten:`) | rewrite in token layout / reorder ops (convnext, unet); dense form (gnn); 0/1 multiply then recurrent form (mamba2) |
| R2 | feature split (head reshape) of a tensor with a recorded physical layout | `tensor_engine.errors.FrontendError: reshape: reshape changes the features of a tensor whose positions come from a conv or flatten (a recorded physical layout ['batch', 'pos', 'feat']); splitting its features needs a redistribution rule` | `W7_dit/repro_modulate_head_split.py` (adaLN `x*(1+s[:,None])+b[:,None]` then head split) | mamba2 `repro_heads_after_unfold.py` (same line), unet `repro_fused_qkv_attention.py` (`reshape_1:`, layout `['batch', 'feat', 'pos']`), dit `probe_modulate_forms.log` (all spellings) | `nn.MultiheadAttention` (dit); unsplit heads + `repeat_interleave` (mamba2); separate q/k/v Linears (unet) |
| R3 | runtime position axis split/merged by reshape (unpatchify) | `tensor_engine.errors.FrontendError: reshape: runtime position axis split/merged by reshape is not supported` | `W7_dit/repro_unpatchify.py` | `pixel_shuffle` in `probe_unpatchify.log` | per-patch output, patchified target |
| R4 | hand-written random draw in forward; message assumes a dropout mask | `tensor_engine.errors.FrontendError: unsupported op _VariableFunctionsClass.randn_like at randn_like: a hand-written random mask. Dropout traces as nn.Dropout, ...; write the mask with one of them` | `W7_vae/repro_forward_noise.py` | dit `repro_label_drop.py` (`rand`, CFG label drop) | noise as a second input (vae); no label drop (dit) |
| R5 | exp of an input with no derived bounded range / sub-Gaussian law (no sign reading; LN output not read as sub-Gaussian) | `tensor_engine.errors.FrontendError: exp: exp: exp is Lipschitz and bounded only on a bounded input range, and the graph derives neither a bounded range nor a sub-Gaussian law at init for its input b.bias (...)` | `W7_vae/repro_exp_after_norm.py` | mamba2 `repro_exp_nonpositive.py` (`input neg`), `repro_exp_cumsum.py` (`input cumsum`), `probe_decay.log`, `probe_quadratic.log` | tanh-bounded logvar (vae); sigmoid dt (mamba2); quadratic SSD form dropped |
| R6 | exp of a parameter with a spread (non-constant) init | `tensor_engine.errors.FrontendError: exp: value-changing map exp of parameter 'A_log' requires a fixed O(1) initial constant` | `W7_mamba2/repro_A_log_spread.py` | - | constant A_log = log 4 |
| R7 | broadcast axis inserted next to another (or after a position select) read as a position | `tensor_engine.errors.FrontendError: mul: broadcast expansion along pos axis 2 is not modelled` | `W7_mamba2/repro_double_unsqueeze.py` | mamba2 `repro_select_unsqueeze.py`; dit `probe_modulate_forms.log` tokens-first (`mul: unequal-rank virtual broadcasts are not supported`) | precompute for all positions, explicit `expand` |
| R8 | broadcast / size-1 axis not counted as a position: misleading "contraction" message | `tensor_engine.errors.FrontendError: cat: contraction requires 1 position axes` | `W7_gnn/repro_pairwise_cat.py` (`cat([x_i expanded, e_ij])`; `expand` and `repeat` both, `probe_variants.log`) | unet `repro_single_head_sdpa.py` (`scaled_dot_product_attention: ...`, head axis of size 1) | blockwise sum of three Linears (gnn); 2 heads (unet) |
| R9 | depth-stack discovery: stage with a distinct first block, flat renumbered list, skip per block | `tensor_engine.errors.FrontendError: stack 'decoder': repeated block connections are not sequential` | `W7_unet/repro_depth_skips.py` | resnet `repro_stage_transition.py` (`stack 'stage': added blocks do not execute the same operations as the base block ('1' pairs with none of ['0']; ...)`), unet `repro_depth_flat_list.py` (`a build lacks parameters of the base build: ['input_blocks.2.bias', ...]`; also `probe_faithful.log`) | restructured containers (resnet: transitions out; unet: per-level stacks, one skip per level) |
| R10 | residual through `nn.Identity` not found | `tensor_engine.errors.FrontendError: no residual add found in stacks ['blocks']` | `W7_unet/repro_identity_skip.py` | - | `skip = None` |
| R11 | depth-stack block traced symbolically without inputs: shape-dependent ints or module constants fail | `tensor_engine.errors.FrontendError: block Block: cannot compare executed graph: FX tracing failed ('AugmentedProxy' object cannot be interpreted as an integer); torch.export tracing also failed: missing a required argument: 'h'` | `W7_mamba2/repro_block_shape_mask.py` (`... (ones() takes 1 positional argument but 2 were given) ...`) | mamba2 `repro_block_shape_loop.py` (line quoted), `repro_constant_in_block.py` (`the builds trace differently at blocks_0__tensor_constant0`) | loop over constant SEQ; buffer |
| R12 | fused projection whose size is not a power law in width | `tensor_engine.errors.FrontendError: in_proj: (72, 136, 264) is not a power law along width (e.g. a logarithm of a size)` | `W7_mamba2/repro_fused_in_proj.py` | - | five Linears, three convs |
| R13 | parameter views / non-elementwise maps of a parameter | `tensor_engine.errors.FrontendError: getitem_1: split of parameter 'pair.weight' is not supported: a parameter view is selected by indexing` | `W7_gnn/repro_param_split.py` | mamba2 `repro_param_repeat_interleave.py` (`repeat_interleave: operation repeat_interleave on parameter 'D' is not an elementwise map`) | separate parameters; per-channel D |
| R14 | einsum lowering limits (3 operands; one-matmul form) | `tensor_engine.errors.FrontendError: einsum: einsum 'bln,bsn,bsp->blp' is lowered for one or two operands` | `W7_mamba2/repro_einsum_multi.py` | moe_ec `engine/repro_ec_onehot_einsum.log` (no repro, no `.done`: see Unverified), mixer `probe_forms.log` (`'qp,bpc->bqc' is lowered to one matmul ...`) | pairwise einsums |
| R15 | unsupported ops / no scale rule | `tensor_engine.errors.FrontendError: unsupported op _VariableFunctionsClass.rms_norm at h in module L['self'].norm (RMSNorm)` | `W7_mamba2/repro_export_rms_norm.py` (FX fails on `reshape(*h.shape[:2], -1)`, export fallback) | moe_ec `repro_ec_argsort.py` (`unsupported op argsort at argsort`), `repro_ec_threshold.py` (`sort: tuple output from sort is not supported`); mamba2 `probe_decay.log` (`pow_1: a power with a tensor exponent has no scale rule`, `unsupported op log_sigmoid`, `log: log has no scale rule ...`), `old/5_probe_decay.log` (`unsupported op clamp at clamp`); dit `probe_modulate_forms.log` (`expand_as`, `addcmul`) | avoided (off path) |
| R16 | concat role `x2` missing from positivity claims (`claims/positivity.py` lists x0 / x1) | `tensor_engine.errors.DerivationError: stack_1: concat forward term F[unsqueeze_6] has no positivity classification ([Key(op_kind='concat', direction='forward', source='concat_forward', index=0, role='x2')])` | `W7_mamba2/repro_stack_full.py` (full model) | - | pairwise `torch.cat` per step |
| R17 | mean over the batch axis (loss returned from forward) | `tensor_engine.errors.FrontendError: mean: mean over the batch axis is not supported` | `W7_vae/repro_batch_mean_loss.py` | - | per-example loss |
| R18 | data-dependent gather (edge-list input); by design | `tensor_engine.errors.FrontendError: getitem: the index table is computed from the input's values or runtime position extents (a data-dependent gather or map is not modelled); only a fixed table is` | `W7_gnn/repro_edge_index_input.py` | - | dense adjacency |
| R19 | SOAP with a declared spread: read only at rank one, which a multi-use step refuses (rank `one` raises a `ValueError`, not `DerivationError`) | `tensor_engine.errors.DerivationError: Rotated rank 'full': two-sided SOAP reads a spread or decay only at rank 'one'` | `W7_vit_ls_soap/repro_soap_spread_full.py` | `repro_soap_spread_auto.py` (`parameter inp.weight: Rotated rank ExactRank(r=1, read=True): ...`), `repro_soap_spread_one.py` (`ValueError: parameter inp.weight: rank 'one' (rank_one_gradient): the declared counts read a gradient of rank 4 ...`) | shipped SOAP, no spread |
| R20 | learned map over positions (token mixing); deliberate (`frontend.TOKEN_MIXING`) | `tensor_engine.errors.FrontendError: mix: nn.Linear over a position axis (a learned map over positions, e.g. MLP-Mixer token mixing) needs a primitive the engine does not have` | `W7_mixer/repro_token_mixing.py` | `freeze.log` (`blocks.0.token_mixing.fc1:`, exit=1); einsum / `F.linear` / Conv1d / `w @ x` in `probe_forms.log` | case refused |
| R21 | expert-choice routing (top-k over tokens per expert) in every form | `tensor_engine.errors.FrontendError: getitem_4: top-k dispatch from topk: an index into a region tensor that is not a flat slot index, token or member` | `W7_moe_ec/repro_ec_gather.py` | `freeze.log` (`getitem_10:`, exit=1), `repro_ec_dim0.py` (`topk: a dispatch selects the largest scores over their last axis (the members)`), `repro_ec_onehot.py` (`one_hot: ... one_hot of the member ids has no known semantics in the index algebra`), `repro_ec_mask.py` (`scatter: ... scatter of the member ids ...`), R15's sort / argsort | case refused |

## Report / export failures

| id | description | verbatim | minimal repro | hit in freeze (`engine/undetermined.error.txt`) | fault |
|---|---|---|---|---|---|
| U1 | `derivation.undetermined()` raises in `solver_certificates.py:73 capture` when parameters drop out of the final solver call: zero-init adaLN on a dense conditioning (dit), FiLM linears in conv residual stacks (unet), fused QKV + reshape/permute (vit_ls; optimizer-independent, `control_undetermined.log` under ADAM) | `ValueError: cannot capture final desiderata: variables absent from solver call: Dshared[ada.bias], Dshared[ada.weight], F[ada.bias], F[ada.weight], mu[ada.bias]` | `W7_dit/repro_undetermined_zero_adaln.py` | dit, dit_ademamix, unet, unet_adafactor (`W7_unet/repro_undetermined_film.py`), vit_ls, vit_ls_soap (`W7_vit_ls/repro_undetermined_fused_qkv.py`): 6 of 11 frozen cases | engine |
| U2 | `undetermined()` with separate q/k/v under MUON (`uniqueness.py:508 effects_at`) | `AttributeError: 'NoneType' object has no attribute 'get'` | `W7_vit_ls/repro_undetermined_attention_muon.py` | not on a frozen path | engine |
| E1 | `export_rules` in `W7_pipeline/freeze.py:38` called without the `training=` the rules were rendered with | `ValueError("rules do not match the derivation and rendering options: ['blocks.0.adaLN_modulation.1.bias', ...]")` | `engine/rules.json.error` | dit_ademamix, resnet_bn, vae (every case with a `TrainingScale`) | pipeline misuse |

## Still open from wave 6

| W6 item | W7 |
|---|---|
| `masked_fill` / `torch.where` masks on explicit scores | met: `masked_fill` (R1, `W7_mamba2/repro_masked_fill_layout.py`); `torch.where` not reached (label drop refuses at `rand` first) |
| product of two broadcast operands | met, still a crash (C3) |
| depthwise `nn.Conv1d` on transposed token layout | met, still a crash (C4, mamba2; same crash in unet's DDPM attention) |
| fused-QKV `view` + `split` | met fixed for timm's `reshape(b,t,3,H,hd).permute(...).unbind(0)` (vit_ls / vit_ls_soap freeze, exit=0); still refused in conv layout (R2, unet) |
| `torch.lerp` | not met |
| tensor exponents and tensor division | tensor exponent met (`pow_1`, R15, `W7_mamba2/engine/probe_decay.log`); division not tried (mamba2, gnn avoided it) |
| `exp(dt * A)` | met (R5 `repro_exp_nonpositive.py`, R6 `repro_A_log_spread.py`) |
| per-expert biases | not met (moe_ec experts are bias-free and refused earlier) |
| `derivation.undetermined()` raising | met, three triggers (U1, U2) |
| SOAP with a declared spread | met (R19) |

## Lint / engine-output oddities noted by authors (not judged)

- convnext: sign update reads `declared P_eff` = 1 effective position per step although convs see 4 x 256; hidden lr n^-1 rests on it.
- dit / dit_ademamix: two `[conflict]` lints ("no stable parameterization exists") yet a table is produced; `[unchecked]` liveness fails to execute ("size of tensor a (385) must match ... after 'y_embedder.weight'"); fused `in_proj` gives q/k's sqrt(head_dim) carry to v rows too.
- dit_ademamix: AdEMAMix comes out exactly as slow-memory Adam; alpha changes nothing; the paper's betas break the stated beta3^2 < beta2 bound.
- gnn: `edge_encoder.*` eps L^-1/2 (incoherent sum over layers) while `trained depth coherence` reads block writes as coherent; `independent data coordinates` stated although `adj` is a 0/1 mask.
- mamba2: B_proj / C_proj readout init n^-1 (SSD term ~n^-1 below D x); exp input `dt A` read sub-Gaussian although dt is a sigmoid.
- resnet_bn: `1-beta2` column filled for SGD; lr ~ B^2 at fixed D (momentum moved by SLOW class); `LayerNorm uncorrelated coordinates` stated for a BatchNorm-only net; with `duration_exponent=None` every lr / wd (width and depth parts too) was undetermined.
- unet / unet_adafactor: two `[conflict]` lints on attention scores with no issue on those parameters; `[unchecked]` liveness replay fails ("input has 16448 elements, but traced reshape requires 64"); zero-init writes in sequences get eps without L; FiLM `emb` get ordinary rules although U1 says they are absent from the final solve.
- unet_adafactor: eps is exactly AdamW's squared; `row-block spectra comparable` stated for Adafactor.
- vae: `encoder.logvar` eps B^-1/2 vs `encoder.mu` eps B^-1/2 n^-1/2 (KL cancellation read as O(1)); `[unchecked]` liveness fails ("size of tensor a (16) must match ... (4)"); only the first returned tensor is a loss input (a tuple return silently drops the KL).
- vit_ls: `full_rank_gradient` in rests_on although 20 uses < every fan; qkv eps L^-1 n^1/4 vs SOAP's L^-1 n^-1/4 (only cell differing); attention scores' nondegenerate desideratum unmet (n^-1/2).
- vit_ls_soap: qkv / qkv.bias carry `eps below the trained gradient`; otherwise as vit_ls.
- moe_ec: frontend reads any top-k over a last axis as token choice (messages call token ids "member ids").

## Unverified

- moe_ec R14: `engine/repro_ec_onehot_einsum.log` exists (line matches) but there is no `repro_ec_onehot_einsum.py` (rewritten into `repro_ec_onehot.py`) and no `.done`.
- moe_ec: `repro_ec_mask.py`'s first-version einsum refusal (`'td,ehd->eth' is lowered to one matmul ...`): log overwritten, no evidence.
- resnet_bn: the full model refusing on `stack 'stages.1'`: no log (freeze ran the concession).
- mamba2 R5: "with the gate on the raw Gaussian input it traces": no log found.
- dit U1: "with an `nn.Embedding` conditioning only, no crash": `probe_undetermined.log` shows `undetermined = []` for gate variants, but which variant is embedding-only is not stated in the log.
