"""Plot LR-transfer sweeps written by experiments/lr_transfer.py (one or more result files).

    python -m experiments.plot_lr_transfer results/lr_transfer_gpt.txt results/lr_transfer_gpt_high.txt
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def parse(paths):
    data = defaultdict(lambda: defaultdict(dict))   # param -> width -> log2 lr -> loss
    for path in paths:
        param, lrs = None, []
        for line in Path(path).read_text().splitlines():
            if m := re.match(r"(\w+): median eval loss", line):
                param = m.group(1)
            elif line.startswith("width"):
                lrs = [float(x) for x in re.findall(r"2\^(-?\d+)", line)]
            elif param and re.match(r"\d+\s", line):
                cells = line.split()
                width, losses = int(cells[0]), [float(x) for x in cells[1:1 + len(lrs)]]
                for lr, loss in zip(lrs, losses):
                    data[param][width][lr] = loss
    return data


def main():
    data = parse(sys.argv[1:])
    fig, axes = plt.subplots(1, len(data), figsize=(5.5 * len(data), 4), sharey=True)
    for ax, (param, widths) in zip(axes, data.items()):
        for width in sorted(widths):
            points = sorted(widths[width].items())
            ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=f"width {width}")
        ax.set_title({"engine": "engine rules (traced from the model)", "standard": "standard (PyTorch default)"}.get(param, param))
        ax.set_xlabel("log2 learning rate (engine: base lr at width 64)")
        ax.set_ylim(1.3, 2.3)
    axes[0].set_ylabel("eval loss (median of 3 seeds)")
    axes[-1].legend()
    out = Path("results") / "lr_transfer_gpt.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
