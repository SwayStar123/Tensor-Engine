"""Labelled-tensor oracle vs the engine's pure layout readings (no trace): extents, window tables, coverage."""
import itertools

import torch
import torch.nn.functional as F

from tensor_engine.graph import conv_extent, count_value
from tensor_engine.primitives.dependence import windows
from tensor_engine.primitives.spatial_pool import covers


def ids(n):
    """One-hot labels: entry i of the single axis carries id i (channel i), so an output's nonzero channels are the ids it reads."""
    return torch.eye(n).reshape(1, n, n, 1)       # (1, C=n ids, H=n, W=1)


def conv_reads(n, k, s, p, d):
    """Per output position the set of input ids read, by a ones kernel on one-hot labels."""
    y = F.conv2d(ids(n), torch.ones(n, 1, k, 1), stride=(s, 1), padding=(p, 0), dilation=(d, 1), groups=n)
    return [set(torch.nonzero(y[0, :, o, 0]).flatten().tolist()) for o in range(y.shape[2])]


def pool_reads(n, k, s, p, ceil):
    y = F.avg_pool2d(ids(n), (k, 1), (s, 1), (p, 0), ceil_mode=ceil)
    return [set(torch.nonzero(y[0, :, o, 0]).flatten().tolist()) for o in range(y.shape[2])]


bad = {"conv_extent": [], "pool_extent": [], "windows": [], "pool_covers_fixed": [], "pool_covers_any": [],
       "conv_stride1_covers": []}
checked = dict.fromkeys(bad, 0)
for n, k, s, p, d in itertools.product(range(1, 13), range(1, 5), range(1, 5), range(0, 3), range(1, 4)):
    if n + 2 * p < d * (k - 1) + 1:
        continue
    reads = conv_reads(n, k, s, p, d)
    checked["conv_extent"] += 1
    if count_value(conv_extent(n, k, s, p, d), None) != len(reads):
        bad["conv_extent"].append((n, k, s, p, d))
    table = windows(n, len(reads), k, s, p, d)
    checked["windows"] += 1
    if [set(torch.nonzero(table[o].any(0)).flatten().tolist()) for o in range(len(reads))] != reads:
        bad["windows"].append((n, k, s, p, d))
    if s == 1:                                   # `primitives.linear.covers`: stride absent => every position read
        checked["conv_stride1_covers"] += 1
        if set().union(*reads) != set(range(n)):
            bad["conv_stride1_covers"].append(dict(n=n, k=k, p=p, d=d, unread=sorted(set(range(n)) - set().union(*reads))))

for n, k, s, p, ceil in itertools.product(range(1, 14), range(1, 5), range(1, 6), range(0, 3), (False, True)):
    if 2 * p > k or n + 2 * p < k:
        continue
    reads = pool_reads(n, k, s, p, ceil)
    for d in (1,) if True else ():
        checked["pool_extent"] += 1
        if count_value(("pool", n, k, s, p, 1, ceil), None) != len(reads):
            bad["pool_extent"].append((n, k, s, p, ceil))
    config = {"kind": "avg", "kernel_size": (k, 1), "stride": (s, 1), "padding": (p, 0), "ceil_mode": ceil}
    truth = set().union(*reads) == set(range(n))
    checked["pool_covers_fixed"] += 1
    if covers(config, (n, 1)) and not truth:
        bad["pool_covers_fixed"].append((n, k, s, p, ceil))
    checked["pool_covers_any"] += 1
    if covers(config, (None, None)) and not truth:           # an extent not an int: claimed at every shape
        bad["pool_covers_any"].append((n, k, s, p, ceil))

# max pool extents incl. dilation
bad["maxpool_extent"], checked["maxpool_extent"] = [], 0
for n, k, s, p, d, ceil in itertools.product(range(1, 13), range(1, 4), range(1, 4), range(0, 2), range(1, 4), (False, True)):
    if 2 * p > k or n + 2 * p < d * (k - 1) + 1:
        continue
    y = F.max_pool2d(torch.zeros(1, 1, n, 1), (k, 1), (s, 1), (p, 0), (d, 1), ceil_mode=ceil)
    checked["maxpool_extent"] += 1
    if count_value(("pool", n, k, s, p, d, ceil), None) != y.shape[2]:
        bad["maxpool_extent"].append((n, k, s, p, d, ceil))

for name in bad:
    print(f"{name}: {checked[name]} cases, {len(bad[name])} disagree", bad[name][:6])
