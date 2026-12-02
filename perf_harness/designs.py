"""Measurement designs under study (harness only): `common_inputs` draws each seed's example alike at every ratio."""
import torch

import tensor_engine.validate as V

# a seed's example stream: seed INPUT_SEED + seed, apart from its init's (seed); torch seeds its CPU generator with the
# low 32 bits only (1 << 40 replayed the init stream), so the offset stays below 2^32
INPUT_SEED = 1 << 31


def common_inputs() -> None:
    initialised = V._initialised

    def common(model, example, *args, **kwargs):
        seed = torch.initial_seed()     # the measured unit's `torch.manual_seed(seed)`
        assert seed < INPUT_SEED, seed

        def drawn(m):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(INPUT_SEED + seed)
                return example(m)
        return initialised(model, drawn, *args, **kwargs)
    V._initialised = common
