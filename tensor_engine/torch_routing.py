"""Torch modules that hold routing selection state."""
import math

import torch


class HashRouting(torch.nn.Module):
    """Frozen balanced token-to-expert selections."""
    def __init__(self, table):
        super().__init__()
        table = torch.as_tensor(table).detach().clone()
        if table.dtype == torch.bool or table.is_floating_point() or table.is_complex():
            raise ValueError(f"hash routing: table must hold integer expert indices, got {table.dtype}")
        table = table.long()
        if table.ndim != 2 or table.shape[0] == 0 or table.shape[1] == 0:
            raise ValueError("hash routing: table must have shape (tokens, k) with k > 0")
        if (table < 0).any():
            raise ValueError("hash routing: expert indices must be non-negative")
        if torch.sort(table, dim=1).values.diff(dim=1).eq(0).any():
            raise ValueError("hash routing: a token cannot select the same expert twice")
        experts = int(table.max()) + 1
        counts = torch.bincount(table.flatten(), minlength=experts)
        if not counts.eq(counts[0]).all():
            raise ValueError(f"hash routing: table does not give every expert exposure k/N: counts={counts.tolist()}")
        self.register_buffer("table", table)

    @property
    def experts(self):
        return int(self.table.max()) + 1

    def selection(self, scores, k, token_ids):
        if token_ids is None:
            raise ValueError("hash routing: token_ids are required")
        if scores.shape[-1] != self.experts:
            raise ValueError(f"hash routing: table has {self.experts} experts but scores have {scores.shape[-1]}")
        if k != self.table.shape[1]:
            raise ValueError(f"hash routing: requested k={k}, table selects {self.table.shape[1]}")
        if not isinstance(token_ids, torch.Tensor):
            raise ValueError("hash routing: token_ids must be an integer tensor")
        if token_ids.dtype == torch.bool or token_ids.is_floating_point() or token_ids.is_complex():
            raise ValueError(f"hash routing: token_ids must be integer, got {token_ids.dtype}")
        ids = token_ids.to(device=scores.device, dtype=torch.long)
        if ids.shape != scores.shape[:-1]:
            raise ValueError(f"hash routing: token_ids have shape {tuple(ids.shape)}, expected {scores.shape[:-1]}")
        if (ids < 0).any() or (ids >= self.table.shape[0]).any():
            raise ValueError("hash routing: token id is outside the frozen table")
        return self.table.to(scores.device)[ids]

    def observe(self, index, scores, k):
        return None


class AuxFreeBias(torch.nn.Module):
    """Load-balancing bias updated by signed load error. Executes; does not enforce balanced exposure
    (`BALANCED_EXPOSURE`): a constant step two-cycles at a balanced router."""
    def __init__(self, experts: int, step: float | None):
        super().__init__()
        if step is None:
            raise ValueError("aux-free routing: update step is not derivable from scores; provide it in score units")
        if (
            isinstance(experts, bool)
            or not isinstance(experts, int)
            or experts < 1
            or step <= 0
            or not math.isfinite(step)
        ):
            raise ValueError("aux-free routing: experts and update step must be positive and finite")
        self.register_buffer("bias", torch.zeros(experts))
        self.step = float(step)

    def selection(self, scores, k, token_ids):
        if scores.shape[-1] != self.bias.numel():
            raise ValueError(
                f"aux-free routing: bias has {self.bias.numel()} experts but scores have {scores.shape[-1]}")
        return (scores.detach() + self.bias.to(scores)).topk(k, dim=-1).indices

    def observe(self, index, scores, k):
        experts = scores.shape[-1]
        counts = torch.bincount(index.reshape(-1).cpu(), minlength=experts).to(self.bias)
        target = index.numel() / experts
        self.bias.add_(self.step * torch.sign(target - counts))


class QuantileBalancing(torch.nn.Module):
    """Per-expert quantile-balancing bias. Executes; does not enforce balanced exposure (`BALANCED_EXPOSURE`): one
    sweep leaves O(1) load error."""
    def __init__(self, experts: int):
        super().__init__()
        if isinstance(experts, bool) or not isinstance(experts, int) or experts < 2:
            raise ValueError("quantile balancing: at least two experts (an integer) are required")
        self.register_buffer("bias", torch.zeros(experts))

    def selection(self, scores, k, token_ids):
        if not 0 < k < scores.shape[-1]:
            raise ValueError("quantile balancing: k must be smaller than the number of experts")
        if scores.shape[-1] != self.bias.numel():
            raise ValueError(
                f"quantile balancing: bias has {self.bias.numel()} experts but scores have {scores.shape[-1]}")
        return (scores.detach() + self.bias.to(scores)).topk(k, dim=-1).indices

    def observe(self, index, scores, k):
        with torch.no_grad():
            flat = scores.detach().reshape(-1, scores.shape[-1])
            biased = flat + self.bias.to(flat)
            cutoff = biased.topk(k + 1, dim=-1).values[:, -1]
            q = 1 - k / flat.shape[-1]
            updated = -torch.quantile(flat - cutoff[:, None], q, dim=0)
            self.bias.copy_((updated - updated.mean()).to(self.bias))
