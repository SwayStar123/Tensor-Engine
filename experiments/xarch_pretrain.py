"""Pretrain the GPT bases for the LoRA task (TinyStories bytes), one per width.

Every width is trained the same way: the engine's mup rules for the traced GPT at one base lr (so the
bases are muP-trained, the setting the engine's LoRA rules are derived for), 5% warmup and cosine to
0. Saved as plain-GPT state dicts to results/xarch_bases/gpt_w{width}_d{depth}.pt (gitignored), with
the val / test loss logged. A base that exists is skipped.

    python -m experiments.xarch_pretrain --widths 128,256,512,1024 --depth 4 --steps 4000
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.xarch_common import BASES, PRETRAINING, TASKS, base_path, run, trace_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="128,256,512,1024")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--log2-lr", type=float, default=-7.0)
    args = ap.parse_args()
    BASES.mkdir(parents=True, exist_ok=True)
    for width in (int(w) for w in args.widths.split(",")):
        path = base_path(width, args.depth)
        if path.exists():
            print(f"{path} exists, skipped")
            continue
        keep = []
        r = run("gpt", PRETRAINING, width, args.depth, seed=0, steps=args.steps, lr=2.0 ** args.log2_lr,
                reference=trace_base(TASKS["gpt"]), keep=keep)    # --log2-lr states no build
        torch.save({k: v.detach().cpu() for k, v in keep[0].state_dict().items()}, path)
        print(f"width {width} depth {args.depth}: val {r['val_loss']:.4f} test {r['test_loss']:.4f} "
              f"({r['seconds']:.0f}s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
