# mixer: refused

The engine (frozen 36fae2e31) refuses MLP-Mixer's distinguishing feature, the token-mixing MLP (a learned map across
patches applied to the transposed (batch, width, patches) tensor), with a clean `FrontendError` at trace time:

    tensor_engine.errors.FrontendError: blocks.0.token_mixing.fc1: nn.Linear over a position axis (a learned map over positions, e.g. MLP-Mixer token mixing) needs a primitive the engine does not have

Repro: `repro_token_mixing.py` (log `engine/repro_token_mixing.log`). Every other spelling of a learned map over the
patch axis is refused too (`probe_forms.py`, log `engine/probe_forms.log`): einsum, `F.linear`, a 1x1 `nn.Conv1d`
with patches as channels, and `parameter @ x`. No faithful reduction exists (removing or freezing the token MLP is
not MLP-Mixer), so no table was frozen. The refusal is deliberate in the engine (`frontend.TOKEN_MIXING`,
`tests/test_frontend.py::test_token_mixing_is_refused_with_a_clear_error`; todo P0.10.3 lists Mixer under R3).
