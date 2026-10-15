# Zero-init depth fix round

The LP and concrete evaluator now maintain separate init-map and grown-map stream recurrences. Focused rule and LP tests cover all four linear routes and prevent either stream variable from being copied into the other. The numerical regression uses the depth-normalized coherent-sum ratio, bounded above by Cauchy--Schwarz, rather than an arbitrary activation threshold.

`python tools/behaviour_dump.py derivation` was run without `--update`. Against the existing golden, only `pretrained_deep` changes, for SGD, Adam, Muon, HyperP, and nGPT. In each case both residual factors move from `L^-1/2` to `L^-1`, with the corresponding frozen-block gradients changing likewise: the embedding injects a grown/shared stream change and each frozen pretrained block contains a nonzero grown map built from the pretraining gradient, so repeated grown-map contributions are coherent and require `L c = O(1)`. The random-init route does not remove this coherent path.

The general init-map prefix bound remains assumed. An external, unverified result derives only the width-first, one-input, one-SGD-step case; for broader gradient histories the open obligation is its whitened-correction inequality (29).
