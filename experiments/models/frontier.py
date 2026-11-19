"""The frontier replicas (`experiments.frontier_check`'s registry): DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3; and their
reduced forms (`REDUCED`): every sublayer kind of a block once (K3: 1 KDA + 1 MLA layer; V4: CSA, MoE, HCA). V4.1-Flash's
encoder and decoder blocks already hold each kind once. Dropped, covered by the full tier only: V4's MoE after HCA
(`hca_moe=False`) and K3's KDA -> KDA stacking (`kda_layers=1`)."""
from __future__ import annotations

from experiments.frontier_check import Replica
from experiments.models.deepseek import DeepSeekV4, DeepSeekV41
from experiments.models.kimi import KDAOnly, KimiK3

MOE_AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}
MOE_DEFAULTS = {"width": 64, "depth": 2, "experts": 4, "granularity": 1}
KDA_AXES = {"width": (64, 128), "depth": (1, 2)}
KDA_DEFAULTS = {"width": 64, "depth": 2}

REPLICAS = {
    "deepseek_v4": Replica(lambda width, depth, experts, granularity:
                           DeepSeekV4(width, depth, experts, granularity), 64, MOE_AXES, MOE_DEFAULTS),
    "deepseek_v41": Replica(lambda width, depth, experts, granularity:
                            DeepSeekV41(width, depth, experts, granularity), 64, MOE_AXES, MOE_DEFAULTS),
    "deepseek_v41_headwise": Replica(lambda width, depth, experts, granularity:
                                     DeepSeekV41(width, depth, experts, granularity, headwise_muon=True),
                                     64, MOE_AXES, MOE_DEFAULTS),
    "kimi_k3": Replica(lambda width, depth, experts, granularity:
                       KimiK3(width, depth, experts, granularity=granularity), 64, MOE_AXES, MOE_DEFAULTS),
    # one block's delta-rule layers alone: the smallest graph with the per-head projections and the head-wise RMSNorm
    "kimi_kda": Replica(lambda width, depth: KDAOnly(width, depth), 64, KDA_AXES, KDA_DEFAULTS),
    # the same with a plain pre-norm residual stream instead of Block AttnRes (for comparison)
    "kimi_k3_residual": Replica(lambda width, depth, experts, granularity:
                                KimiK3(width, depth, experts, attnres=False, granularity=granularity), 64, MOE_AXES,
                                MOE_DEFAULTS),
}

REDUCED = {
    "deepseek_v4": Replica(lambda width, depth, experts, granularity:
                           DeepSeekV4(width, depth, experts, granularity, hca_moe=False), 64, MOE_AXES, MOE_DEFAULTS),
    "deepseek_v41": REPLICAS["deepseek_v41"],
    "deepseek_v41_headwise": REPLICAS["deepseek_v41_headwise"],
    "kimi_k3": Replica(lambda width, depth, experts, granularity:
                       KimiK3(width, depth, experts, granularity=granularity, kda_layers=1), 64, MOE_AXES,
                       MOE_DEFAULTS),
    "kimi_kda": REPLICAS["kimi_kda"],
    "kimi_k3_residual": Replica(lambda width, depth, experts, granularity:
                                KimiK3(width, depth, experts, attnres=False, granularity=granularity, kda_layers=1),
                                64, MOE_AXES, MOE_DEFAULTS),
}
