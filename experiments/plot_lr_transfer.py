"""Plot LR-transfer sweeps written by experiments/lr_transfer.py (one or more result files).

    python -m experiments.plot_lr_transfer results/lr_transfer_gpt.txt results/lr_transfer_gpt_high.txt
    python -m experiments.plot_lr_transfer results/lr_transfer_hdit_wide.txt --out results/lr_transfer_hdit.png
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def parse(paths):
    data = defaultdict(lambda: defaultdict(dict))   # param -> width -> log2 lr -> loss
    parse.seeds = None
    for path in paths:
        param, lrs = None, []
        for line in Path(path).read_text().splitlines():
            if m := re.match(r"(\w+): median eval loss over (\d+) seeds", line):
                param = m.group(1)
                parse.seeds = int(m.group(2))
            elif line.startswith("width"):
                lrs = [float(x) for x in re.findall(r"2\^(-?\d+)", line)]
            elif param and re.match(r"\d+\s", line):
                cells = line.split()
                width, losses = int(cells[0]), [float(x) for x in cells[1:1 + len(lrs)]]
                for lr, loss in zip(lrs, losses):
                    data[param][width][lr] = loss
    return data


def main():
    args = sys.argv[1:]
    out = Path("results") / "lr_transfer_gpt.png"
    if "--out" in args:
        k = args.index("--out")
        out = Path(args[k + 1])
        args = args[:k] + args[k + 2:]
    data = parse(args)
    best = min(v for widths in data.values() for lrs in widths.values() for v in lrs.values())
    fig, axes = plt.subplots(1, len(data), figsize=(5.5 * len(data), 4), sharey=True)
    for ax, (param, widths) in zip(axes, data.items()):
        for width in sorted(widths):
            points = sorted(widths[width].items())
            ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=f"width {width}")
        ax.set_title({"engine": "engine rules (traced from the model)", "standard": "standard (PyTorch default)"}.get(param, param))
        ax.set_xlabel(f"log2 learning rate (engine: base lr at width {min(widths)})")
        ax.set_ylim(best * 0.97, best * 1.6)
    axes[0].set_ylabel(f"eval loss (median of {parse.seeds} seeds)")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
