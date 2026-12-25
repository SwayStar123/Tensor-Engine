"""F2: `spread_attention` confirms (margin >= 1, `confirmed`) whatever it fails to reject; at the seed counts it
accepts below its default the wrong model (scores `factor` x the predicted RMS) is confirmed."""
import functools
from tensor_engine import ADAM, derive_for
from tensor_engine.model_zoo import models as M
from tensor_engine.validate import spread_attention
from tests.test_spread_attention_check import Replayed

d = derive_for(M.transformer(), ADAM)
for spread in (0.0, 0.3):       # 0.3: the suite's own "seed_scales" case
    for factor in (1.0, 3.0, 10.0):
        row = []
        for seeds in (2, 3, 5):
            confirmed = sum(spread_attention(Replayed(d, 0.7, spread=spread, factor=factor), seeds=seeds,
                                             first_seed=first).confirmed for first in range(0, 100, 10))
            row.append(f"{seeds} seeds: confirmed {confirmed}/10")
        print(f"seed spread {spread}, scores {factor}x predicted RMS (variance {factor ** 2:g}x): " + "; ".join(row))
