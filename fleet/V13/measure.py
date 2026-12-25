"""F200-V13: gradient / update scales against context length T on a small causal LM (see PREREG.md)."""
import json
import math
import sys

import torch
import torch.nn.functional as F

WIDTH, BLOCKS, BATCH, ETA, MAX_T = 64, 2, 4, 1e-4, 1024
LENGTHS = [8, 16, 32, 64, 128, 256, 512, 1024]
STEPS, STEP_LAW = torch.tensor([1, 2, 3]), torch.tensor([0.5, 0.3, 0.2])


IID = len(sys.argv) > 2 and sys.argv[2] == "iid"    # exploratory: i.i.d. uniform ids in place of the chain


def chain(vocab, batch, length, gen):
    if IID:
        return torch.randint(vocab, (batch, length), generator=gen)
    start = torch.randint(vocab, (batch, 1), generator=gen)
    steps = STEPS[torch.multinomial(STEP_LAW, batch * length, True, generator=gen)].view(batch, length)
    return (start + steps.cumsum(1)) % vocab


def rotate(x):
    half = x.shape[-1] // 2
    angle = torch.arange(x.shape[1])[:, None] * 10000 ** (-torch.arange(half) / half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)


class LM(torch.nn.Module):
    def __init__(self, vocab, rope):
        super().__init__()
        self.rope = rope
        self.emb = torch.nn.Parameter(torch.randn(vocab, WIDTH))
        self.pos = None if rope else torch.nn.Parameter(torch.randn(MAX_T, WIDTH))
        shapes = {"q": (WIDTH, WIDTH), "k": (WIDTH, WIDTH), "v": (WIDTH, WIDTH), "o": (WIDTH, WIDTH),
                  "fc1": (4 * WIDTH, WIDTH), "fc2": (WIDTH, 4 * WIDTH)}
        self.maps = torch.nn.ParameterDict({f"b{i}_{name}": torch.nn.Parameter(torch.randn(shape) / math.sqrt(shape[1]))
                                            for i in range(BLOCKS) for name, shape in shapes.items()})
        self.maps["readout"] = torch.nn.Parameter(torch.randn(vocab, WIDTH) / math.sqrt(WIDTH))

    def linear(self, name, x, tape):
        out = x @ self.maps[name].T
        if tape is not None:
            out.retain_grad()
            tape[name] = (x, out)
        return out

    def forward(self, ids, tape=None, acts=None):
        length = ids.shape[1]
        h = self.emb[ids] if self.rope else self.emb[ids] + self.pos[:length]
        mask = torch.ones(length, length).triu(1).bool()
        for i in range(BLOCKS):
            x = F.rms_norm(h, (WIDTH,))
            q, k = self.linear(f"b{i}_q", x, tape), self.linear(f"b{i}_k", x, tape)
            if self.rope:
                q, k = rotate(q), rotate(k)
            scores = (q @ k.transpose(1, 2) / WIDTH).masked_fill(mask, -math.inf)
            h = h + self.linear(f"b{i}_o", scores.softmax(-1) @ self.linear(f"b{i}_v", x, tape), tape)
            hidden = self.linear(f"b{i}_fc1", F.rms_norm(h, (WIDTH,)), tape).relu()
            if acts is not None and i == 0:
                acts["relu"] = hidden
            h = h + self.linear(f"b{i}_fc2", hidden, tape)
        return self.linear("readout", F.rms_norm(h, (WIDTH,)), tape)


def loss_of(model, ids, tape=None):
    logits = model(ids[:, :-1], tape)
    return F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()), logits


def coherence(x):
    """T sum|x_u|^2 / |sum_u x_u|^2 per sequence, batch mean."""
    return (x.shape[1] * x.square().sum((1, 2)) / x.sum(1).square().sum(1)).mean().item()


def measure(vocab, rope, length, seed):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model, ids = LM(vocab, rope), chain(vocab, BATCH, length + 1, gen)
    tape = {}
    loss, logits = loss_of(model, ids, tape)
    loss.backward()
    out = {}
    for name, (x, y) in tape.items():
        x, g = x.detach(), y.grad
        weights = g.square().sum(2) * x.square().sum(2)
        per_sequence = torch.einsum("btm,btn->bmn", g, x).square().sum((1, 2))
        out[name] = {"P_x": coherence(x), "P_g": coherence(g),
                     "P_joint": (length * weights.sum(1) / per_sequence).mean().item(),
                     "N_part": (weights.sum(1).square() / weights.square().sum(1)).mean().item(),
                     "grad_norm": model.maps[name].grad.norm().item()}
    params = dict(model.maps.items(), emb=model.emb) | ({} if rope else {"pos": model.pos})
    for name, param in params.items():
        step = ETA * param.grad.sign()
        with torch.no_grad():
            param -= step
            moved = model(ids[:, :-1])
            param += step
        out.setdefault(name, {})["sign_response"] = (moved - logits).square().mean().sqrt().item()
    if not rope:
        out["pos"]["row_rms"] = model.pos.grad[:length].square().sum(1).mean().sqrt().item()
    return out


def pools(vocab, seed):
    """Prefix sum-pool norms at T = MAX_T; the shared mean is a held-out batch's (a per-sequence mean pins N = T)."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = LM(vocab, False)
    acts, held = {}, {}
    with torch.no_grad():
        ids = chain(vocab, BATCH, MAX_T, gen)
        model(ids, acts=acts)
        model(chain(vocab, 4 * BATCH, MAX_T, gen), acts=held)
        emb, relu = model.emb[ids], acts["relu"]
        tensors = {"emb_raw": emb, "emb_centred": emb - model.emb.mean(0), "relu_raw": relu,
                   "relu_centred": relu - held["relu"].mean((0, 1)),
                   "relu_centred_per_sequence": relu - relu.mean(1, keepdim=True)}
        return {name: [x[:, :n].sum(1).norm(dim=1).mean().item() for n in LENGTHS] for name, x in tensors.items()}


if __name__ == "__main__":
    results = {"lengths": LENGTHS, "runs": [], "pools": []}
    for vocab in (16, 64):
        for seed in range(3):
            results["pools"].append({"vocab": vocab, "seed": seed, "norms": pools(vocab, seed)})
            for rope in (False, True):
                for length in LENGTHS:
                    results["runs"].append({"vocab": vocab, "rope": rope, "seed": seed, "T": length,
                                            "maps": measure(vocab, rope, length, seed)})
                    print(vocab, seed, rope, length, flush=True)
    json.dump(results, open(sys.argv[1], "w"))
