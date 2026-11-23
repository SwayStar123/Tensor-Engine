import json, sys, collections
d = json.load(open(sys.argv[1]))
kind = lambda n: n.split(".")[-1] + ("" if n == "out" else "@" + n.split(".")[1])
for b in sorted({r["batch"] for r in d}):
    print("batch", b)
    for r in d:
        if r["batch"] != b: continue
        inv = max((r["inv_p"]), 1e-12)
        invd = (r["inv_direct"] - 0) 
        extra = "".join(f" {k}={1/r[k]:.0f}" for k in ("inv_p_absent","inv_p_present","inv_direct_absent","inv_direct_present") if k in r and r[k] > 0)
        print(f"  {kind(r['name']):8s} n={r['n']:4d} s={r['s']:.4f} Peff_est={1/inv:8.1f} Peff_direct={1/invd if invd>0 else float('inf'):8.1f} "
              f"within={r['within']:.2e} cross={r['cross']:.2e} 1S1/P={r['one_S_one']:.3f} Rsh={r['shared_R']:.3f} cotmean={r['cot_mean_share']:.2e}{extra}")
