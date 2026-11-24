"""Lead's un-blinded verdicts: python verdicts.py -> W7_<case>/verdict.md and ../W7_cells.json.

Classes are the lead's reading of each refereed cell (rules below, first match wins); values, winners,
confidences and measurements are copied from normalised.json / referee_unblinded.json / audit.json.
"""
import collections
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
CLASSES = {
    "N1": "eps at init where two backward paths cancel at the init state (the gradient is read at the larger path)",
    "N2": "SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share)",
    "N3": "eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read)",
    "B2": "eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient)",
    "EQ": "exact symmetry or zero-gradient parameter: same function",
    "CV": "convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the "
          "engine takes the smallest block)",
    "W": "engine right, blind solver wrong",
}
# (case regex, cell-id regex, winner regex) -> class
RULES = [
    ("vae", r"eps_init", "blind", "N1"),
    ("vit_ls_soap", r"qkv\.weight.eps", "blind", "N2"),
    ("vit_ls.*", r"(patch_embed|pos_embed).*eps_init.depth", "blind", "N3"),
    (".*", r"eps_trained", "blind|neither", "B2"),
    ("vit_ls.*", r"qkv\.bias.eps_init", "engine|convention", "CV"),
    (".*", r".*", "equivalent", "EQ"),
    (".*", r".*", "convention", "CV"),
    (".*", r".*", "engine", "W"),
]
NOTES = {
    "vae": "MLP VAE (Adam; width, depth, batch, duration). The encoder's first-step gradient is n^-1/2 below its "
           "trained one; the engine's eps has the trained value (W7_findings/eps_init_behind_small_heads.md).",
    "resnet_bn": "ResNet with training-mode BatchNorm (SGD + momentum; width, depth, batch). The stem conv before a "
                 "BatchNorm is an exact scale gauge (trajectories equal to 1e-11); the engine's member keeps BN's "
                 "fixed eps size-independent but declares no family.",
    "gnn": "Message passing on dense graphs (AdamW). Full agreement; audit: all controls caught.",
    "gnn_shampoo": "The same network under Shampoo. Full agreement.",
    "convnext": "ConvNeXt (Lion, no eps). Full agreement, three declared families with the engine's member chosen.",
    "dit": "DiT, adaLN-Zero (AdamW; head_dim, heads, depth; attention as nn.MultiheadAttention). The blind scheme "
           "for the fused in_proj / out_proj is stable but lazy.",
    "dit_ademamix": "DiT under AdEMAMix with batch and duration. Full agreement; the blind solver did not test the "
                    "batch / duration cells numerically.",
    "mamba2": "Mamba-2 / SSD (AdamW), nine frontend concessions. Every init and eps_init cell to the engine, every "
              "eps_trained cell to the blind side.",
    "unet": "Diffusion U-Net (AdamW), six concessions. q / k eps: engine at the first steps, blind once trained; "
            "k.bias has zero gradient (softmax shift), the blind side copied q.bias.",
    "unet_adafactor": "The same U-Net under Adafactor: only the dead k.bias cells differ.",
    "vit_ls": "ViT + LayerScale, class-token read (Muon). The blind qkv / proj scheme is lazy; qkv.bias eps_trained "
              "is -3/4 (neither side).",
    "vit_ls_soap": "The same ViT under SOAP. Blind agents found the literal 10-step eigenbasis refresh breaks the "
                   "diagonal-gradient premise as width grows and measured with a per-step refresh.",
    "vit_ls_shampoo": "The same ViT under Shampoo. Referee and auditor recomputed the roots every step (the 10-step "
                      "refresh blew up in their runs).",
}


def cells_of(path):
    data = json.loads(path.read_text())
    return data["cells"] if isinstance(data, dict) else data


def classify(case, cell):
    for case_re, id_re, winner_re, name in RULES:
        if re.fullmatch(case_re, case) and re.search(id_re, cell["id"]) and re.fullmatch(winner_re, cell["winner"]):
            return name
    return "-"


everything = []
for directory in sorted(root.glob("W7_*")):
    case = directory.name[3:]
    if not (directory / "normalised.json").exists():
        continue
    cells = cells_of(directory / "normalised.json")
    counts = collections.Counter(cell["status"] for cell in cells)
    refereed = cells_of(directory / "referee_unblinded.json") if (directory / "referee_unblinded.json").exists() else []
    lines = [f"# W7 verdict: {case}", "", NOTES.get(case, ""), "",
             f"Engine frozen at `{(directory / 'engine' / 'commit.txt').read_text().strip()[:9]}` "
             f"(origin/master (36fae2e)). Cells: {len(cells)} ("
             + ", ".join(f"{status} {count}" for status, count in sorted(counts.items())) + ").", ""]
    if refereed:
        lines += ["| cell | engine | blind | referee | conf. | measured | class |", "|---|---|---|---|---|---|---|"]
        for cell in refereed:
            cell["class"] = classify(case, cell)
            measured = str(cell.get("measured", "")).replace("|", "/").replace("\n", " ")
            lines.append(f"| `{cell['id'].replace('|', ' / ')}` | {cell['engine']} | {cell['blind']} | {cell['winner']} | "
                         f"{cell.get('confidence', '')} | {measured} | {cell['class']} |")
            everything.append({"case": case, **{k: cell.get(k) for k in
                                                ("id", "engine", "blind", "winner", "confidence", "measured", "class")}})
        lines.append("")
    unrefereed = [cell for cell in cells if cell["status"] in ("DIFF", "ONE_SIDED")
                  and cell["id"] not in {r["id"] for r in refereed}]
    if unrefereed:
        lines += ["Not refereed (classed by reference, see the note above):", ""]
        for cell in unrefereed:
            lines.append(f"- `{cell['id']}`: engine {cell['engine']}, blind {cell['blind']}")
            name = classify(case, {"id": cell["id"], "winner": "unrefereed"})
            lines[-1] += f" ({name})"
            everything.append({"case": case, "id": cell["id"], "engine": cell["engine"], "blind": cell["blind"],
                               "winner": "unrefereed", "confidence": None, "measured": None, "class": name})
        lines.append("")
    if (directory / "audit.json").exists():
        audited = cells_of(directory / "audit.json")
        audit = collections.Counter(cell["verdict"] for cell in audited if not cell.get("control"))
        caught = [cell["verdict"] for cell in audited if cell.get("control")]
        lines += ["Measurement audit of agreed cells: " + ", ".join(f"{k} {v}" for k, v in sorted(audit.items()))
                  + f"; planted controls: {', '.join(caught)}.", ""]
    lines += ["Classes: " + "; ".join(f"{name} = {text}" for name, text in CLASSES.items()) + ".", ""]
    (directory / "verdict.md").write_text("\n".join(lines))
(root / "W7_cells.json").write_text(json.dumps(everything, indent=1))
table = collections.Counter((cell["case"], cell["class"], cell["winner"]) for cell in everything)
for key, count in sorted(table.items()):
    print(*key, count)
