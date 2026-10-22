"""The frontier replicas (`experiments.frontier_check`'s registry): DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3."""
from __future__ import annotations

import torch

from experiments.frontier_check import Replica
from experiments.models.deepseek import DeepSeekV4, DeepSeekV41
from experiments.models.kimi import KDAOnly, KimiK3

MOE_AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}
MOE_DEFAULTS = {"width": 64, "depth": 2, "experts": 4, "granularity": 1}
V4_AXES = {"width": (64, 128), "suffix_depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}
V4_DEFAULTS = {"width": 64, "suffix_depth": 2, "experts": 4, "granularity": 1}
KDA_AXES = {"width": (64, 128), "depth": (1, 2)}
KDA_DEFAULTS = {"width": 64, "depth": 2}


def synthetic_v4_hash_table(experts: int, granularity: int, vocab: int = 256) -> torch.Tensor:
    """Bundled balanced schedule; V4's actual frozen table construction is not published."""
    count, top = experts * granularity, 2 * granularity
    entries = torch.arange(vocab)[:, None] * top + torch.arange(top)
    return entries.remainder(count)


REPLICAS = {
    "deepseek_v4": Replica(lambda width, suffix_depth, experts, granularity: DeepSeekV4(
        width, suffix_depth, experts, granularity, synthetic_v4_hash_table(experts, granularity)),
        64, V4_AXES, V4_DEFAULTS),
    "deepseek_v41": Replica(lambda width, depth, experts, granularity:
                            DeepSeekV41(width, depth, experts, granularity), 64, MOE_AXES, MOE_DEFAULTS),
    "kimi_k3": Replica(lambda width, depth, experts, granularity:
                       KimiK3(width, depth, experts, granularity=granularity), 64, MOE_AXES, MOE_DEFAULTS),
    # one block's delta-rule layers alone: the smallest graph with the per-head projections and the head-wise RMSNorm
    "kimi_kda": Replica(lambda width, depth: KDAOnly(width, depth), 64, KDA_AXES, KDA_DEFAULTS),
    # the same with a plain pre-norm residual stream instead of Block AttnRes (for comparison)
    "kimi_k3_residual": Replica(lambda width, depth, experts, granularity:
                                KimiK3(width, depth, experts, attnres=False, granularity=granularity), 64, MOE_AXES,
                                MOE_DEFAULTS),
}
