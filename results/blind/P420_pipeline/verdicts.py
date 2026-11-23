"""Lead's un-blinded verdicts: python verdicts.py -> P420_<case>/verdict.md and ../P420_cells.json.

Classes are the lead's reading of each refereed cell (rules below, first match wins); values, winners,
confidences and measurements are copied from normalised.json / referee_unblinded.json / audit.json.
"""
import collections
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
CLASSES = {
    "B1": "post-norm block: depth factor missing on the second branch and on the post-add norms",
    "B2": "eps sized at the first step's gradient where training raises the gradient's scale",
    "B3": "eps of a score-bias table shared by L blocks misses the sum over the blocks",
    "G1": "exact width gauge (tied table / stream scale against the norm gain before the head); the engine's "
          "member rescales a constant-initialised gain",
    "EQ": "exact symmetry or zero-gradient parameter: same function",
    "W": "engine right, blind solver wrong",
}
# (case regex, cell-id regex, winner regex) -> class
RULES = [
    ("bert", r"(attn_norm|ffn_norm|ffn\.fc[12]).*depth", "blind", "B1"),
    ("t5", r"relative_attention_bias.*eps.*depth", "blind", "B3"),
    (".*", r"k\.bias", "equivalent", "EQ"),
    ("ngpt", r"alpha|ALPHA", "equivalent", "EQ"),
    ("bert|t5", r".*", "equivalent", "G1"),
    ("t5", r"cross_attn\.[qk]\.weight.(init_std|lr|wd)", "unrefereed", "EQ"),
    ("t5", r"relative_attention_bias.*eps.*width", "unrefereed", "unjudged"),
    (".*", r"eps", "blind|convention|unrefereed", "B2"),
    (".*", r".*", "engine", "W"),
]
NOTES = {
    "qwen": "GQA + QK-norm (head dim fixed, heads grow). Opus solver, paper derivation. Thin referee support: the "
            "slope reaches 0 only in one window (steps 64-128) and is back at -1/2 by step 200.",
    "bert": "Post-norm BERT, tied MLM head. B1 is the wave's clearest bug: attn.o gets L^-1 on init and lr, ffn.fc2 "
            "none; the post-add LayerNorm gains and biases get no L^-1 on lr (measured per-class depth slopes +1.0).",
    "vitmoe": "ViT with top-2-of-N MoE MLPs; axes width, depth, experts. Round 2: the engine's experts^-1/2 eps "
              "holds (-0.46 .. -0.55 measured; the blind -1 is > 15 se away). The router's init is held at n^-1 "
              "and flagged not maximal by the engine itself (engine/issues.txt); both sides give n^-1.",
    "neox": "Parallel residual. Not refereed: its 4 q/k eps:width cells (engine -5/4, blind -3/4) are the gemma "
            "dispute (same optimizer, fixed head count, same n^-1/4 q/k split) and are classed B2 by reference. "
            "Engine report crash: derivation.undetermined() raises 'cannot capture final desiderata' with RoPE "
            "and the q/k exchange (engine/undetermined.error.txt).",
    "gemma": "Soft-capped scores and logits, tied head (knob head_multiplier: n^-1/2 on both sides). Frozen without "
             "a causal mask and without Gemma 2's post-branch norms (author_notes.md: refusals).",
    "llama_adafactor": "Llama under Adafactor (factored second moment, clipping, absolute lr).",
    "llama_lion": "Llama under Lion: full agreement, then a measurement audit (audit.json): 24 cells, all HOLDS.",
    "llama_soap_default": "Llama under the shipped SOAP (rank read off the graph: 64 tokens per step). The declared "
                          "spread is refused (P420_llama_soap/REFUSED.md). The referee's main run used its own "
                          "rules for the other parameters and base std 1/sqrt(32).",
    "ngpt": "Engine answer from the zoo graph (the traced plain-torch nGPT is refused as infeasible: "
            "engine/trace_refusal.txt). s_z eps:width is the cleanest B2 cell (slope -0.47 at step 0, 0.00 from "
            "step 2). The q/k/s_q/s_k verdicts rest on a task the referee built; on the source's task the slope "
            "stays at the engine's value.",
    "unit": "Unit gauge, 12 named multipliers: full agreement (120 cells), then a measurement audit (audit.json): "
            "34 cells, 33 HOLDS, 1 CONVENTION (head wd:width, 0 trained / +1/2 at init). The o multiplier's O(1) "
            "unit constant drifts per layer and with depth by up to ~6% (author_notes.md).",
    "mamba": "Reduced selective SSM (A fixed at -1; author_notes.md lists the refusals and two frontend crashes). "
             "Every step-0 slope matches the engine, every step-10 slope the blind side.",
    "t5": "Encoder-decoder with cross-attention and learned relative-position bias. Frontend: one crash and two "
          "gaps (author_notes.md). Round 2 (encoder eps:depth): the engine's extra L^-1/2 is the step-0 value (L "
          "decoder cross-attentions add incoherently into the encoder's gradient); only the L >= 16 fits (wi, wo, "
          "final_norm) reach the trained slope, the other six cells are pre-asymptotic. Not refereed: the q/k "
          "eps:width cells (round 1's question), the two position-bias eps:width cells (unjudged), and the cross "
          "q/k init/lr/wd cells (the exact q/k exchange: engine a = 0, blind a = 1/2; no recorded verdict).",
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
for directory in sorted(root.glob("P420_*")):
    case = directory.name[5:]
    if not (directory / "normalised.json").exists():
        continue
    cells = cells_of(directory / "normalised.json")
    counts = collections.Counter(cell["status"] for cell in cells)
    refereed = cells_of(directory / "referee_unblinded.json") if (directory / "referee_unblinded.json").exists() else []
    lines = [f"# P420 verdict: {case}", "", NOTES.get(case, ""), "",
             f"Engine frozen at `{(directory / 'engine' / 'commit.txt').read_text().strip()[:9]}` "
             f"(origin/cl-train-v43). Cells: {len(cells)} ("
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
    unrefereed = [cell for cell in cells if cell["status"] in ("AGREE_IN_FAMILY", "DIFF", "ONE_SIDED")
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
        audit = collections.Counter(cell["verdict"] for cell in cells_of(directory / "audit.json"))
        lines += ["Measurement audit of agreed cells: " + ", ".join(f"{k} {v}" for k, v in sorted(audit.items())) + ".", ""]
    lines += ["Classes: " + "; ".join(f"{name} = {text}" for name, text in CLASSES.items()) + ".", ""]
    (directory / "verdict.md").write_text("\n".join(lines))
(root / "P420_cells.json").write_text(json.dumps(everything, indent=1))
table = collections.Counter((cell["case"], cell["class"], cell["winner"]) for cell in everything)
for key, count in sorted(table.items()):
    print(*key, count)
