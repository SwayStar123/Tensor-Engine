import json, sys
d = json.load(open(sys.argv[1]))
ts = [int(t) for t in sys.argv[2].split(",")]
rows = {r["t"]: r for r in d["rows"]}
print("cum_lr", [round(rows[t]["cum_lr"], 2) for t in ts], "e_final", [round(rows[t]["e_final"], 2) for t in ts], "bias_std", [round(rows[t]["bias_std"], 2) for t in ts])
names = list(rows[0]["share"])
print("mean share of each Linear input")
for n in names:
    print(f"  {n:22s}", " ".join(f"{rows[t]['share'][n]:.3f}" for t in ts))
print("writer mean contribution: proj on final mean dir / |mean out|  (per-coordinate rms = value/sqrt(n))")
for n in rows[0]["contrib"]:
    print(f"  {n:22s}", " ".join(f"{rows[t]['contrib'][n][0]:+.2f}/{rows[t]['contrib'][n][1]:.2f}" for t in ts))
print("coherence of last step on mean input: rms(dW abar) / (eta |abar|_1) ; eta")
for n in names:
    if n == "out": continue
    print(f"  {n:22s}", " ".join((f"{rows[t]['coh'][n][0]/max(rows[t]['coh'][n][1],1e-30)*( (len(rows[t]['coh'][n])>0)):.2f}" if n in rows[t]["coh"] else "  - ") for t in ts))
