import glob, json, re, sys
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.log")):
    n = f.split("/")[-1][:-4]
    ph = [eval(l.split("] ", 1)[1]) for l in open(f) if l.startswith("[") and "'phase'" in l]
    g = lambda p: [x for x in ph if x["phase"] == p]
    fw = g("forward(step=1)")
    init = g("forward(step=0)")
    bw = g("backward")
    tot = g("replica_total")
    rows.append((n,
        g("build_graph_model")[0]["seconds"] if g("build_graph_model") else "-",
        init[0]["seconds"] if init else "-", init[0].get("trunk_s", "-") if init else "-",
        bw[0]["seconds"] if bw else "-",
        round(sum(x["seconds"] for x in fw) / len(fw), 1) if fw else "-", len(fw),
        tot[0]["seconds"] if tot else "-",
        max((x["peak_gb"] for x in ph), default="-"), init[0]["load1"] if init else "-"))
print("| run | build s | init fwd s | (trunk s) | backward s | mean stepped fwd s | n fwd | replica total s | peak GB | load1 at init |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(map(str, r)) + " |")
