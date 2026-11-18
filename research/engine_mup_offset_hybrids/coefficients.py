"""Every per-parameter coefficient of the engine and μP arms on the hybrids (init std, lr scale, ε), at widths 64, 128,
256, grouped by parameter role (block index dropped; layers 0-2 delta mixer, layer 3 attention)."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from arms import BASE_WIDTH, BATCH, EPS, SP_INIT_STD, TOKENS, construct, engine, mup_shapes  # noqa: E402
from experiments.release.arms import ordinary_init_std, ordinary_lr_scale  # noqa: E402

WIDTHS = (64, 128, 256)


def coefficients(arch):
    """{role: {arm: [(init std, lr, eps) per width]}}, role = name with layer index 0-2 -> 'delta', 3 -> 'attn'."""
    traced, _, rules = engine(arch)
    shapes = mup_shapes(arch)
    out = {}
    for width in WIDTHS:
        ratios = traced.ratios({"width": width, "batch": BATCH, "tokens": TOKENS})
        cfg = SimpleNamespace(width=width, mup_base_width=BASE_WIDTH, sp_init_std=SP_INIT_STD)
        for name, p in construct(arch, width).named_parameters():
            role = re.sub(r"blocks\.[0-2]\.", "delta.", re.sub(r"blocks\.3\.", "attn.", name))
            rule = rules[traced.engine_name(name)]
            kind, base = traced.base_init[traced.engine_name(name)]
            e = ("const" if kind == "const" else base * rule.init_std.value(ratios), rule.lr.value(ratios),
                 EPS * rule.eps.value(ratios))
            m = (ordinary_init_std(cfg, shapes, name, p) or "const", ordinary_lr_scale(cfg, shapes, name), EPS)
            row = out.setdefault(role, {"engine": [], "mup": [], "class": shapes[name]})
            if len(row["engine"]) < WIDTHS.index(width) + 1:
                row["engine"].append(e)
                row["mup"].append(m)
    return out


def fmt(v):
    return v if isinstance(v, str) else f"{v:.3g}"


if __name__ == "__main__":
    for arch in ("gdn", "kda"):
        print(f"## {arch}: init std / lr / eps at widths {WIDTHS} (engine | μP)")
        for role, row in coefficients(arch).items():
            cols = [" ".join(fmt(t[i]) for t in row[arm]) for i in range(3) for arm in ("engine", "mup")]
            print(f"{role:28s} {row['class']:7s} std {cols[0]} | {cols[1]}   lr {cols[2]} | {cols[3]}   "
                  f"eps {cols[4]} | {cols[5]}")
