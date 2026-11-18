"""P130 sections 3.1-3.2, 4.4, 5.2-5.3: GDN embeds in the demo's KDA as a function; the restricted KDA parameterisation
reproduces GDN's Adam trajectory; each relaxation of it (wrong-variant controls) does not. float64, CPU."""
import torch

from common import batches, loss, model, restrict, tie

STEPS, LR = 40, 3e-3


def run(m, data, groups=None, opt="adam"):
    params = groups or [{"params": [p for p in m.parameters() if p.requires_grad]}]
    o = {"adam": lambda: torch.optim.Adam(params, lr=LR), "sgd": lambda: torch.optim.SGD(params, lr=LR * 30),
         "adamw": lambda: torch.optim.AdamW(params, lr=LR, weight_decay=0.1)}[opt]()
    out = []
    for x in data:
        o.zero_grad()
        l = loss(m, x)
        l.backward()
        o.step()
        out.append(l.item())
    return torch.tensor(out, dtype=torch.float64)


def decay_logits(m, x):
    """Every block's decay logit per key channel (GDN: per head, broadcast), at the trained parameters."""
    out, h = [], m.tok(x)
    for b in m.blocks:
        z, mix = b.attn_norm(h), b.mixer
        if mix.channel:
            out.append(mix.f_up(mix.f_down(z)) + mix.decay_bias)
        else:
            out.append((mix.a_proj(z) + mix.decay_bias).repeat_interleave(mix.head_dim, -1))
        h = b(h)
    return torch.cat(out, -1)


def main():
    data = batches(1, STEPS)
    probe = batches(2, 1, batch=4)[0][:, :-1]
    gdn0 = model("gdn", 0)
    # function embedding at init and on fresh inputs
    kda = tie(gdn0, model("kda", 0), rest_rows=1.0)
    with torch.no_grad():
        print(f"[function] tied KDA vs GDN, max |logit diff| on a fresh batch: {(kda(probe) - gdn0(probe)).abs().max():.3e}")
        ctrl = tie(gdn0, model("kda", 0))
        ctrl.blocks[0].mixer.decay_bias[3] += 1e-3
        print(f"[function control] one channel bias +1e-3: {(ctrl(probe) - gdn0(probe)).abs().max():.3e}")
        # decay rows agreeing only on the training tokens' stream inputs: a deviation in the null space of a batch
        ctrl = tie(gdn0, model("kda", 0))
        x0 = data[0][:1, :8]
        z = ctrl.blocks[0].attn_norm(ctrl.tok(x0)).reshape(-1, 64)
        null = torch.linalg.svd(z, full_matrices=True).Vh[z.shape[0]:]          # directions orthogonal to every z
        mix = ctrl.blocks[0].mixer                                               # channel 1 of head 0 reads unused row H
        mix.f_up.weight[1] = torch.eye(16, dtype=torch.float64)[mix.heads]
        mix.f_down.weight[mix.heads] = mix.f_down.weight[0] + 3 * null[0]
        seen = (ctrl(x0) - gdn0(x0)).abs().max()
        print(f"[function control] channel deviation in the null space of 8 tokens' inputs: on those tokens "
              f"{seen:.3e}, on a fresh batch {(ctrl(probe) - gdn0(probe)).abs().max():.3e}")

    ref = {opt: run(model("gdn", 0), data, opt=opt) for opt in ("adam", "sgd", "adamw")}
    print(f"[train] GDN Adam loss {ref['adam'][0]:.4f} -> {ref['adam'][-1]:.4f} over {STEPS} steps")

    def compare(name, m, opt="adam", groups=None):
        g = model("gdn", 0)
        run(g, data, opt=opt)
        l = run(m, data, groups(m) if groups else None, opt)
        with torch.no_grad():
            dz = (decay_logits(m, probe) - decay_logits(g, probe)).abs().max()
        print(f"[train {opt}] {name}: max_t |loss - GDN| = {(l - ref[opt]).abs().max():.3e}, final loss diff "
              f"{l[-1] - ref[opt][-1]:+.3e}, max |decay-logit diff| after training {dz:.3e}")

    fresh = lambda **kw: tie(model("gdn", 0), model("kda", 0), **kw)  # noqa: E731
    for opt in ("adam", "sgd", "adamw"):
        compare("restricted KDA (f_up frozen, per-head shared bias)", restrict(fresh(rest_rows=1.0)), opt)
    compare("control: channel biases independent", restrict(fresh(), tie_bias=False))
    compare("control: f_up trainable", restrict(fresh(), freeze_up=False))
    compare("control: full KDA from the tied init", fresh())

    # eq. (18): frozen U with |u| = 2 needs lr / ||u||_1 and eps * |u| on f_down under Adam
    def scaled(lr_div, eps_mul):
        def groups(m):
            down = [b.mixer.f_down.weight for b in m.blocks]
            rest = [p for p in m.parameters() if p.requires_grad and all(p is not d for d in down)]
            return [{"params": rest}, {"params": down, "lr": LR / lr_div, "eps": 1e-8 * eps_mul}]
        return groups
    for lr_div, eps_mul, tag in ((2, 2, "eq. (18): lr/2, eps*2"), (1, 1, "control: lr, eps unchanged"),
                                 (2, 1, "control: lr/2, eps unchanged")):
        compare(f"frozen U = 2*pattern, {tag}", restrict(fresh(scale=2.0)), groups=scaled(lr_div, eps_mul))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
