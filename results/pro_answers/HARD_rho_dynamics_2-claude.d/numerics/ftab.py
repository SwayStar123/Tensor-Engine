"""Compact F(rho_in) tables for the failing cases (markdown)."""
import json, glob
rows = [json.loads(l) for f in sorted(glob.glob("out/q1_*.jsonl")) for l in open(f)]


def tab(title, case, tag, n, seed, step=1, lo=-1, hi=9, B=128):
    rs = sorted([r for r in rows if r["case"] == case and r["tag"] == tag and r["n"] == n and r["seed"] == seed and r.get("B") == B and r.get("dseed") is None
                 and lo <= r["rho_in"] <= hi], key=lambda r: r["rho_in"])[::step]
    print(f"\n**{title}**\n")
    print("| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |")
    print("|---|---|---|---|---|---|")
    for r in rs:
        print(f"| {r['rho_in']:.4f} | {r['rho']:.4f} | {r['rho_big']:.4f} | {r['rho_train']:.4f} | {r['agree'][-1]:+.2f} | {r['loss'][-1]:.2f} |")


tab("A: T=5, eta=0.3, L=16, seed 2, n=256 (round 1: cycle 0.041 <-> 0.069)", "A", "grid", 256, 2, 2)
tab("A zoom, same seed, step 5e-4 around the crossing (every 3rd row)", "A", "zoom", 256, 2, 3)
tab("A: same seed label at n=1024 (a different realisation)", "A", "grid", 1024, 2, 4)
tab("A: same seed label at n=2048", "A", "grid", 2048, 2, 2)
tab("E: T=20, eta=0.3, L=32, seed 1, n=256 (round 1: two converged starts, 0.088 and 0.124)", "E", "grid", 256, 1, 2)
tab("E zoom, same seed, step 1e-3", "E", "zoom", 256, 1, 1, 0.1075, 0.1165)
tab("E: seed 1 at n=1024", "E", "grid", 1024, 1, 1)
tab("B: T=5, eta=0.3, L=64, seed 1, n=256 (round 1: 0.094 <-> 0.097)", "B", "grid", 256, 1, 2)
tab("B: seed 4, n=256, zoom step 1e-3 (every 2nd row): the sharpest feature found", "B", "zoom", 256, 4, 2)
tab("B: seed 1 at n=1024", "B", "grid", 1024, 1, 2)
tab("C: T=5, eta=0.3, L=256, seed 1, n=256 (round 1: slow oscillating convergence)", "C", "grid", 256, 1)
tab("D: T=5, eta=1.0, L=256, seed 0, n=256 (round 1: slow oscillating convergence)", "D", "grid", 256, 0)
