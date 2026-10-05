"""The frontier replicas (`experiments.frontier_check`'s registry): DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3."""
from __future__ import annotations

from experiments.frontier_check import Replica
from experiments.models.deepseek import DeepSeekV4, DeepSeekV41
from experiments.models.kimi import KDAOnly, KimiK3

AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8)}
DEFAULTS = {"width": 64, "depth": 2, "experts": 4}

REPLICAS = {
    "deepseek_v4": Replica(lambda width, depth, experts: DeepSeekV4(width, depth, experts), 64, AXES, DEFAULTS),
    "deepseek_v41": Replica(lambda width, depth, experts: DeepSeekV41(width, depth, experts), 64, AXES, DEFAULTS),
    "kimi_k3": Replica(lambda width, depth, experts: KimiK3(width, depth, experts), 64, AXES, DEFAULTS),
    # one block's delta-rule layers alone: the smallest graph with the per-head projections and the head-wise RMSNorm
    "kimi_kda": Replica(lambda width, depth, experts: KDAOnly(width, depth, experts), 64, AXES, DEFAULTS),
    # the same with a plain pre-norm residual stream instead of Block AttnRes (for comparison)
    "kimi_k3_residual": Replica(lambda width, depth, experts: KimiK3(width, depth, experts, attnres=False), 64, AXES,
                                DEFAULTS),
}
