"""Is the restricted-vs-GDN gap in the long float64 sweep rounding amplified by training? Train both 300 Adam steps at
lr 2^-5 (seed 0) and record |loss diff| per step; the null is GDN against GDN with one weight perturbed by 1e-13."""
import torch

from common import batches, loss, model, restrict, tie
from sweep_toy import SEQ, STEPS


def losses(m, lr=2.0 ** -5):
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    out = []
    for x in batches(100, STEPS, seq=SEQ):
        opt.zero_grad()
        l = loss(m, x)
        l.backward()
        opt.step()
        out.append(l.item())
    return torch.tensor(out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    g = losses(model("gdn", 0, seq=SEQ))
    r = losses(restrict(tie(model("gdn", 0, seq=SEQ), model("kda", 0, seq=SEQ))))
    p = model("gdn", 0, seq=SEQ)
    with torch.no_grad():
        p.tok.weight[0, 0] += 1e-13
    n = losses(p)
    f = losses(tie(model("gdn", 0, seq=SEQ), model("kda", 0, seq=SEQ)))
    for name, other in (("restricted", r), ("null: GDN + 1e-13", n), ("full KDA, tied init", f)):
        d = (other - g).abs()
        print(f"{name:22s} |loss - GDN| at steps 1, 10, 50, 100, 200, 300: "
              + " ".join(f"{d[i - 1]:.1e}" for i in (1, 10, 50, 100, 200, 300)))
