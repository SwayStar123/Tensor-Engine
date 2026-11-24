import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
f = lambda v: "  -  " if v is None else f"{v:5.2f}"
print("bins by p: <1e-6,1e-5,1e-4,3e-4,1e-3,3e-3,1e-2,>1e-2")
for r in rows:
    print(f"\nt={r['t']} loss {r['loss']:.3f} emb share {r['emb']['mean_share']:.5f} 1/Px-1/n {r['emb']['inv_Px_minus_1n']:.5f} topeig {r['emb']['top_eig']:.4f}")
    for k in ("q", "k"):
        print(f"  nu2_{k} bins " + " ".join(f(v) for v in r[f'nu2_{k}_bins']) + " | top8 " + " ".join(f"{v:.2f}" for v in r[f'nu2_{k}_top8']) + f" | PN(nu) {r['PN_from_nu_'+k]:.0f}")
    print("  final-stream ms bins " + " ".join("  -  " if v is None else f"{v:7.1f}" for v in r['Hn_bins']))
    for k in ("wq", "wk", "wv", "w1"):
        pg = r[k + '_PG']
        print(f"  {k}: P_N {r[k+'_PN']:9.0f} P_G {pg if pg is None else round(pg,1)} rho2@1024 {r[k+'_rho2_at_P1024']:.3f} | e bins " + " ".join(f(v) for v in r[k+'_e_bins']) + " | mu2/noise bins " + " ".join("  -  " if v is None else f"{v:8.1e}" for v in r[k+'_mu2_bins']))
