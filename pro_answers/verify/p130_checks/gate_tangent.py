"""P130 sections 6.2, 6.5: the output gate and the decay gate of the demo's DeltaMixer have first-order additive tangents
(remainder O(eps^2), joint tangent = sum); the channel-wise output gate's tangent is not radial even pointwise, a
per-head scalar gate's is (control); the decay tangent survives the RMS norm (not radial)."""
import torch
from torch.func import functional_call, jvp

from common import sys  # noqa: F401
from experiments.models.llama import DeltaMixer

torch.set_default_dtype(torch.float64)
WIDTH, HD = 32, 8


def wo_input(m, params, z):
    """The gated branch (gate * RMS(o)), the input of wo, through the shipped forward."""
    seen = {}
    h = m.wo.register_forward_pre_hook(lambda mod, args: seen.setdefault("x", args[0]))
    functional_call(m, params, (z,))
    h.remove()
    return seen["x"]


def main():
    torch.manual_seed(0)
    m = DeltaMixer(WIDTH, HD, "gdn", fast=False).double()
    z = torch.nn.functional.rms_norm(torch.randn(2, 8, WIDTH), (WIDTH,))
    p = {k: v.detach() for k, v in m.named_parameters()}
    D = {"g_proj.weight": torch.randn_like(p["g_proj.weight"]), "a_proj.weight": torch.randn_like(p["a_proj.weight"])}
    f = lambda q: functional_call(m, q, (z,))                         # noqa: E731
    base = f(p)
    tan = {k: jvp(lambda w, k=k: f({**p, k: w}), (p[k],), (d,))[1] for k, d in D.items()}
    for k in D:
        rem = [((f({**p, k: p[k] + e * D[k]}) - base - e * tan[k]).norm() / (e * tan[k].norm())).item()
               for e in (1e-2, 1e-3, 1e-4)]
        print(f"[6.5] {k}: relative remainder at eps 1e-2, 1e-3, 1e-4: {[f'{r:.2e}' for r in rem]} (O(eps): ratio ~10)")
    for e in (1e-2, 1e-3):
        joint = f({**p, **{k: p[k] + e * d for k, d in D.items()}}) - base
        lin = e * (tan["g_proj.weight"] + tan["a_proj.weight"])
        print(f"[6.5] joint gate + decay step eps={e:g}: ||f(th+e(Dg+Dd)) - f - e(J Dg + J Dd)|| / ||e(J Dg+J Dd)|| = "
              f"{((joint - lin).norm() / lin.norm()).item():.2e}")

    def radial(params, delta, key):
        y = wo_input(m, params, z).view(2, 8, -1, HD)
        dy = jvp(lambda w: wo_input(m, {**params, key: w}, z), (params[key],), (delta,))[1].view(2, 8, -1, HD)
        return (torch.nn.functional.cosine_similarity(dy, y, dim=-1).abs())
    c = radial(p, D["g_proj.weight"], "g_proj.weight")
    print(f"[6.5] channel-wise output gate: |cos(tangent, gated branch)| per (position, head): min {c.min():.3f}, "
          f"median {c.median():.3f}, max {c.max():.3f}")
    tied = dict(p)                                                    # control: one gate value per head
    tied["g_proj.weight"] = p["g_proj.weight"].view(-1, HD, WIDTH)[:, :1].expand(-1, HD, -1).reshape(-1, WIDTH)
    dt = D["g_proj.weight"].view(-1, HD, WIDTH)[:, :1].expand(-1, HD, -1).reshape(-1, WIDTH)
    c = radial(tied, dt, "g_proj.weight")
    print(f"[6.5 control] per-head scalar gate: |cos| min {c.min():.6f}, max {c.max():.6f} (radial: 1)")
    c = radial(p, D["a_proj.weight"], "a_proj.weight")
    print(f"[6.2] decay-gate tangent of the gated branch: |cos| with the branch min {c[:, 1:].min():.3f}, "
          f"median {c[:, 1:].median():.3f} (positions >= 1; 1 would be radial, which the RMS norm would remove)")


if __name__ == "__main__":
    main()
