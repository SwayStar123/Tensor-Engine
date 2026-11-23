"""Markdown tables from table_*.json: per shape, P_eff / h / secant by matrix kind (rows) and token law (columns)."""
import json, sys, os
laws = [("zipf 0", "table_zipf0.json"), ("zipf 0.8", "table_zipf0.8.json"), ("zipf 1.0", "table_zipf1.0.json"),
        ("zipf 1.1", "table_zipf1.1.json"), ("zipf 1.2", "table_zipf1.2.json"), ("real", "table_real.json")]
data = {name: json.load(open(f)) for name, f in laws if os.path.exists(f)}
short = [
 ("collision, independent cotangents (exact)", "collision Gram, independent cotangents (exact)"),
 ("collision, independent cotangents (roe: 1/(1/P + pi2))", "same, roe = 1/(1/P+pi2)"),
 ("collision, declared targets, Gaussian rows [w2] (exact)", "collision Gram, declared targets, Gaussian rows: w2 (exact)"),
 ("collision, declared targets, w1-modulated rows [w1, w3; Q, K declared] (exact)", "same, modulated rows: w1, w3 (Q, K declared) (exact)"),
 ("collision, fully shared cotangent (limit)", "collision Gram, fully shared cotangent"),
 ("wv block 0, declared targets (roe)", "wv block 0, declared targets (roe)"),
 ("wv block 3, declared targets (roe)", "wv block 3, declared targets (roe)"),
 ("wv block 3, uniform targets (roe)", "wv block 3, uniform targets (roe)"),
 ("wo, uniform targets (exact)", "wo, uniform targets (exact)"),
 ("wo, declared targets (exact)", "wo, declared targets (exact)"),
 ("head, collision Gram, uniform softmax: uniform rows", "head, uniform rows (collision Gram, uniform softmax)"),
 ("head, collision Gram, uniform softmax: target-weighted rows", "head, target-weighted rows (same)"),
 ("head, as constructed (final stream, logit variance 1/3, fan 256): uniform rows", "head, uniform rows, as constructed"),
 ("head, as constructed: target-weighted rows", "head, target-weighted rows, as constructed"),
]
for shape in ("1x128", "1x1024", "4x1024", "256x1024"):
    print(f"\n**(B, S) = ({shape.replace('x', ', ')})**: each cell is P_eff / h / secant 256->2048\n")
    print("| matrix kind | " + " | ".join(data) + " |")
    print("|---|" + "---|" * len(data))
    for key, label in short:
        cells = []
        for name in data:
            v = data[name][shape][key]
            cells.append(f"{v['p_eff']:.4g} / {v['h']:.4g} / {v['secant']:+.3f}")
        print(f"| {label} | " + " | ".join(cells) + " |")
    cells = [f"{data[n][shape]['head: fraction of rows absent']:.3f}" for n in data]
    print("| head rows absent from the targets (fraction) | " + " | ".join(cells) + " |")
    e = [data[n][shape]["embedding (no crossover)"] for n in data]
    print("| embedding: rows moved / held-out coverage / multiplicity / alignment | " + " | ".join(
        f"{x['rows_moved']:.3f} / {x['coverage']:.3f} / {x['multiplicity']:.4g} / {x['alignment']:.3f}" for x in e) + " |")
