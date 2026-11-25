"""Lemma D1 check: the unrolled delta rule o_t = sum_{s<=t} W_ts v_s, W_ts = beta_s q_t^T Phi(t,s) k_s,
Phi(t,s) = M_t ... M_{s+1}, M_r = (I - beta_r k_r k_r^T) Diag(alpha_r), equals tensor_engine.torch_ops.delta_rule
(GDN: scalar decay per head; KDA: per key channel), and |W_ts| <= beta_s, ||Phi|| <= 1, |o_t| <= sum_s beta_s |v_s|."""
import sys
import torch
sys.path.insert(0, ".")
from tensor_engine.torch_ops import delta_rule

torch.set_num_threads(1)
torch.manual_seed(0)
B, T, H, dk, dv = 64, 32, 2, 16, 16
worst = {"match": 0.0, "W/beta": 0.0, "Phi": 0.0, "o/bound": 0.0}
for kind in ("gdn", "kda"):
    q = torch.nn.functional.normalize(torch.randn(B, T, H, dk, dtype=torch.float64), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, dk, dtype=torch.float64), dim=-1)
    v = torch.randn(B, T, H, dv, dtype=torch.float64)
    beta = torch.rand(B, T, H, dtype=torch.float64)
    alpha = torch.rand(B, T, H, dk if kind == "kda" else 1, dtype=torch.float64)
    o = delta_rule(q, k, v, alpha if kind == "kda" else alpha[..., 0], beta)
    eye = torch.eye(dk, dtype=torch.float64)
    M = (eye - beta[..., None, None] * k[..., :, None] * k[..., None, :]) * alpha[..., None, :]   # (B,T,H,dk,dk)
    W = torch.zeros(B, H, T, T, dtype=torch.float64)
    for t in range(T):
        Phi = eye.expand(B, H, dk, dk).clone()
        for s in range(t, -1, -1):
            worst["Phi"] = max(worst["Phi"], torch.linalg.matrix_norm(Phi, ord=2).max().item())
            W[:, :, t, s] = beta[:, s] * torch.einsum("bhi,bhij,bhj->bh", q[:, t], Phi, k[:, s])
            Phi = Phi @ M[:, s]
    o_unrolled = torch.einsum("bhts,bshc->bthc", W, v)
    worst["match"] = max(worst["match"], (o - o_unrolled).abs().max().item())
    worst["W/beta"] = max(worst["W/beta"], (W.abs() / beta.permute(0, 2, 1)[:, :, None, :]).nan_to_num().max().item())
    bound = torch.cumsum(beta[..., None] * v.norm(dim=-1, keepdim=True), 1)
    worst["o/bound"] = max(worst["o/bound"], (o.norm(dim=-1, keepdim=True) / bound).max().item())
    print(kind, {kk: f"{vv:.3e}" for kk, vv in worst.items()})
