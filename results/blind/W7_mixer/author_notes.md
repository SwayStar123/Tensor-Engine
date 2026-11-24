# mixer author notes (not shown to blind agents)

Status: **refused** (no frozen table). Engine at 36fae2e31; optimizer `SHAMPOO` (`Chain(Kronecker(0.25, 0.25))`);
axes width (32, 64), depth (1, 2); trace `{"image": "BCHW"}`, example batch 2 x 3 x 8 x 8 (16 patches).

## Model

Faithful to the reference MLP-Mixer (Tolstikhin et al., Flax `MixerBlock`): Conv2d patch stem (patch 2, 16 patches);
per block `x + T(LN(x)^T)^T` with T = Dense(P -> D_S) -> GELU -> Dense(D_S -> P) acting across patches, then
`x + C(LN(x))` with C = Dense(n -> 4n) -> GELU -> Dense(4n -> n); final LayerNorm, mean over patches, linear head.
D_S = n / 2 (the paper's ratio for every model size: S 512/256, B 768/384, L 1024/512, H 1280/640), so the token MLP's
hidden grows with width while its in / out size P = 16 stays fixed. Departures from the reference, none forced by the
engine: exact GELU (Flax uses the tanh approximation), a normal 1/sqrt(fan_in) head instead of the reference's
zero-init head (keeps "base init" unambiguous), LN eps 1e-6 as Flax. `model.py` smoke test passes.

Note for a future freeze: `token_mixing.fc2.bias` is dead (a per-patch constant across all channels, removed by the
next LayerNorm's mean subtraction; its gradient is ~1e-8 in the smoke test). Kept on purpose (the reference has it).

## Refusals

1. Token mixing. `repro_token_mixing.py` (log `engine/repro_token_mixing.log`, exit=1); the full model's freeze fails
   identically (`engine/freeze.log`, `engine/freeze.done` exit=1). Verbatim last line:

       tensor_engine.errors.FrontendError: mix: nn.Linear over a position axis (a learned map over positions, e.g. MLP-Mixer token mixing) needs a primitive the engine does not have

   Expected: a derivation in which the token MLP's weights have one fixed fan (P) and one width-growing fan (n / 2)
   and per-step uses batch x width (the channel axis acts as the token MLP's batch), which would exercise Shampoo's
   rank reading min(uses, fan_in, fan_out) with uses growing in width.
   Other spellings (`probe_forms.py`, log `engine/probe_forms.log`), all clean refusals:
   - `torch.einsum("qp,bpc->bqc", w, x)`: "einsum 'qp,bpc->bqc' is lowered to one matmul: one contracted label, one
     free label of the second operand and free labels of the first (several only without batch labels); merge or
     add labels with a reshape first"
   - `F.linear(x.transpose(1, 2), w)`: "F.linear requires a trailing feature axis"
   - `nn.Conv1d(16, 16, 1)` on (batch, patches, width): "Conv1d requires batch, channel, and 1 spatial axes"
   - `w @ x`: "matmul with a parameter used directly (a learned map over positions, e.g. MLP-Mixer token mixing)
     needs a primitive the engine does not have; a feature map should be an nn.Linear"

   Concession: none. Dropping the token MLP, or freezing it as a fixed position table (the only learned-free map over
   positions the frontend accepts, `A @ h`), removes the architecture's distinguishing feature, which AUTHOR.md
   forbids; there is no input layout that makes the patch axis a feature axis without also refusing the stem
   ("several feature axes"). The refusal is the result. It is deliberate in the engine (`frontend.TOKEN_MIXING`,
   tested by `tests/test_frontend.py::test_token_mixing_is_refused_with_a_clear_error`; todo P0.10.3 R3 "Mixer").

## Crashes

None (every failure is a clean `FrontendError`).

## case.md

Written for the day the primitive exists; not validated against a frozen table (no stated.txt): its Shampoo premises
are taken from `calculus.Kronecker` (`assumes`: full / read rank, flat spectrum, eigenbasis-diagonal gradient) and the
rank reading (`calculus.RANK_READING`, `full_rank_reading`), and its knob list ("None") must be rechecked against the
engine's table then.
