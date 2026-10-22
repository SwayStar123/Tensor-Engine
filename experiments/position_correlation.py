"""How many *independent* positions does text give a gradient? (measurement)

Corpora form a ladder, each removing one layer of structure from TinyStories:
  text        original;
  sentences   sentences shuffled across the corpus (within-sentence structure and word
              frequencies kept; cross-sentence predictiveness and story burstiness removed);
  words       words shuffled across the corpus (exact Zipf unigram frequencies kept; all
              sequential structure between words removed);
  random      uniform random bytes.

Part A, data only: Zipf exponent of word frequencies, Heaps exponent (distinct words ~ N^h),
and decay of byte-level excess repetition C(d) = P(x_p = x_p+d) - sum_v p_v^2.

Part B, model: for weight W each position contributes c_p = g_p x_p^T to the gradient
(g_p: loss gradient at W's output, x_p: W's input). Define
    P_eff = P * sum_p |c_p|^2 / |sum_p c_p|^2      (P for independent positions, 1 if identical)
measured within sequences vs sequence length T (P_eff ~ T^beta) and across the sequences of
a batch (a per-layer relative of the gradient noise scale). Each corpus gets its own model,
trained on that corpus, measured at init and after training.

    python -m experiments.position_correlation
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.depth_alignment import BASE, BASE_DEPTH
from experiments.xarch_common import hf_hub_root

DATA = next((hf_hub_root() / "datasets--roneneldan--TinyStories" / "snapshots").glob(
    "*/TinyStoriesV2-GPT4-valid.txt"))
TS = [16, 32, 64, 128, 256]
CHECKPOINTS = (0, 300, 1500)


def fit_slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


# ----- corpora and data statistics -----------------------------------------------------------

def corpora(raw: bytes, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    text = raw.decode("utf-8", errors="ignore").replace("<|endoftext|>", " ")
    text = re.sub(r"\s+", " ", text)
    sentences = re.findall(r"[^.!?]+[.!?]", text)
    words = text.split(" ")
    variants = {
        "text": text,
        "sentences": "".join(sentences[i] for i in rng.permutation(len(sentences))),
        "words": " ".join(words[i] for i in rng.permutation(len(words))),
    }
    out = {name: np.frombuffer(v.encode(), dtype=np.uint8) for name, v in variants.items()}
    out["random"] = rng.integers(0, 256, len(out["text"]) // 4, dtype=np.uint8)
    return out


def data_statistics(name: str, data: np.ndarray) -> str:
    if name == "random":
        return f"{name:9s} (uniform bytes)"
    words = re.findall(r"[a-z']+", data[:20_000_000].tobytes().decode("utf-8", errors="ignore").lower())
    counts = np.array(sorted(Counter(words).values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(counts) + 1)
    sel = (ranks >= 10) & (ranks <= 1000)
    zipf = -fit_slope(ranks[sel], counts[sel])

    rng = np.random.default_rng(0)
    Ns = [2 ** k for k in range(6, 17)]
    distinct = [np.mean([len(set(words[s:s + N])) for s in rng.integers(0, len(words) - N, 20)]) for N in Ns]
    heaps = fit_slope(Ns, distinct)

    b = data[:5_000_000]
    p = np.bincount(b, minlength=256) / len(b)
    base = float((p ** 2).sum())
    ds = [8, 16, 32, 64, 128, 256, 512]
    C = [float(np.mean(b[:-d] == b[d:])) - base for d in ds]
    positive = [(d, c) for d, c in zip(ds, C) if c > 0]
    gamma = -fit_slope(*zip(*positive)) if len(positive) >= 3 else float("nan")
    return (f"{name:9s} Zipf s = {zipf:.2f} (1/s = {1 / zipf:.2f})  Heaps = {heaps:.2f}   "
            f"byte excess repetition C(64) = {C[3]:+.4f}  C(512) = {C[6]:+.4f}  decay ~ d^-{gamma:.2f}")


# ----- effective positions seen by gradients -------------------------------------------------

def windows(data: np.ndarray, B: int, T: int, rng) -> torch.Tensor:
    starts = rng.integers(0, len(data) - T - 1, B)
    return torch.tensor(np.stack([data[s:s + T + 1] for s in starts]), dtype=torch.long, device="cuda")


def p_eff(g: torch.Tensor, x: torch.Tensor):
    """g: (B, T, d_out), x: (B, T, d_in) -> (within-sequence P_eff/T, geometric mean over
    sequences; across-sequence P_eff/B)."""
    B, T = g.shape[:2]
    g, x = g.double(), x.double()
    self_terms = g.pow(2).sum(-1) * x.pow(2).sum(-1)              # |c_p|^2, (B, T)
    per_seq = torch.einsum("bto,bti->boi", g, x)                  # sum_p c_p per sequence
    within = T * self_terms.sum(1) / per_seq.pow(2).sum((1, 2))
    across = B * per_seq.pow(2).sum() / per_seq.sum(0).pow(2).sum()
    return torch.exp(torch.log(within).mean()).item() / T, across.item() / B


def measure(model, data, T, rng, B=16):
    seq = windows(data, B, T, rng)
    logits, rec = model(seq[:, :-1], record=True, retain_grad=True)
    model.zero_grad()
    loss_fn(logits, seq[:, 1:]).backward()
    within, across = [], []
    for out, inp in (("W_up", "ln_mlp"), ("W_down", "act")):
        for g_t, x_t in zip(rec[out], rec[inp]):
            w, a = p_eff(g_t.grad, x_t.detach())
            within.append(w)
            across.append(a)
    return float(np.exp(np.mean(np.log(within)))), float(np.exp(np.mean(np.log(across))))


def run_corpus(name: str, data: np.ndarray) -> list[str]:
    graph = deep_transformer()
    d = derive(graph, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": 4.0, "depth": 4.0}, BASE_DEPTH)).cuda()
    opt = torch.optim.Adam(param_groups(model, 3e-3, 1e-12))
    rng = np.random.default_rng(0)
    lines, trained, loss = [], 0, None
    for step in CHECKPOINTS:
        while trained < step:
            seq = windows(data, 32, 128, rng)
            logits, _ = model(seq[:, :-1])
            opt.zero_grad()
            loss = loss_fn(logits, seq[:, 1:])
            loss.backward()
            opt.step()
            trained += 1
        rows = [measure(model, data, T, rng) for T in TS]
        within = [r[0] for r in rows]
        beta = 1 + fit_slope(TS, within)
        note = f"loss {loss.item():.2f}" if loss is not None else "init"
        lines.append(f"{name:9s} step {step:5d} ({note:9s}) " + " ".join(f"{w:.2f}" for w in within)
                     + f"   beta = {beta:.2f}   across batch P_eff/B = {rows[3][1]:.2f}")
    return lines


def main():
    print(f"data: {DATA}\n")
    sources = corpora(open(DATA, "rb").read())
    for name, data in sources.items():
        print(data_statistics(name, data))
    print(f"\nP_eff / P within sequences for T = {TS} (1 = independent positions); P_eff ~ T^beta")
    for name, data in sources.items():
        for line in run_corpus(name, data):
            print(line)


if __name__ == "__main__":
    main()
