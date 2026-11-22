import json
A="<scratchpad>/nar/anatomy"
CL={r[0]:r[1] for r in json.load(open(A+"/stated_classes.json"))["rows"]}
def cls(n):
    if n in CL: return CL[n]
    for k,v in CL.items():
        if k.endswith("…") and n.startswith(k[:-1].rstrip()): return v
    return "?"
runs={m:json.load(open(A+f"/raw_{m}.json")) for m in ("llama_dense","llama_gdn","llama_kda","v41","kimi_k3")}
short={"llama_dense":"D","llama_gdn":"G","llama_kda":"K","v41":"V","kimi_k3":"Ki"}
D=[
("P353","common part of copy sum at","REMOVABLE at fixed count; STAYS at growing count","3780 executed (Llama/GDN/KDA) + 3486 predicted (V4.1 fixed sites)"),
("P353","bitwise copies","DERIVABLE (views) / STAYS (computed orbits)","-"),
("P353","copy deviation","STAYS (text fix)","-"),
("P353","exact cancellation","CHECKABLE","-"),
("P353","exact zero products","STAYS","0 release"),
("P352","previous-solve fixed point","DERIVABLE per solve (certificate) / STAYS on V4.1","-"),
("P352","per-block grown action","BOUNDED (upper) / STAYS (two-sided)","-"),
("P352","one-sided gradient coefficients","BOUNDED (relabel)","1162"),
("P352","multiplier scale bounds","DERIVABLE (certified scalars) / STAYS (learned gains)","-"),
("P352","grown update operator: sign","DERIVABLE at bounded positions / STAYS","miscounted (exporter)"),
("P352","grown update operator: decay","STAYS","1330 reads exist"),
("P352","grown update operator: retraction","STAYS","-"),
("P350","uncorrelated selected members","DERIVABLE (init forward) / STAYS (trained)","0"),
("P350","spread routing weights","DERIVABLE (floor+cap) / CHECKABLE / STAYS on V4.1","0"),
("P350","uncorrelated members' own changes","STAYS","0"),
("P350","aligned members","BOUNDED (upper) / CHECKABLE / STAYS (attainment)","0"),
("P350","aligned routed product","BOUNDED (5 golden) / STAYS (attainment)","0"),
("P350","selected-mean centering","CHECKABLE / STAYS","0"),
("P351","route margin","STAYS","0 of 1162"),
("P351","two-scale selection","STAYS","0 of 1162"),
("P351","selection fixed over a step","CHECKABLE / STAYS","0 of 1162"),
("P351","resonant base constants","CHECKABLE (runtime) / STAYS","0 of 1162"),
("P351","rare threshold straddles","STAYS","0 of 1162"),
("P351","unsplit routed update","BOUNDED (upper) / STAYS (attainment)","0 of 581"),
("P354","bounded sinkhorn logits","CHECKABLE / STAYS","0"),
("P354","positive sinkhorn epsilon transfer","DERIVABLE (K>=2, fixed rows)","1162 predicted"),
("P354","Sinkhorn leakage over depth","split; STAYS","0"),
("P354","finite Sinkhorn mixing with eps","DERIVABLE (fixed n,K)","1162 conditional"),
("P354","mixing independent of the writes","DERIVABLE (init) / STAYS (trained)","0"),
("P354","stream consensus","split; clause false; STAYS","0"),
("P355","slice maximality unchecked","DERIVABLE after a capability","<=1162 conditional"),
("P355","row-block step unchecked","DERIVABLE after a capability / CHECKABLE","<=1162 conditional"),
("P355","row-block spectra comparable","DERIVABLE (NS5) / STAYS (polar) / CHECKABLE","<=581 conditional"),
("P355","balanced_flat_spectrum","DERIVABLE (rank one, fixed cap) / STAYS (growing rank)","<=581 conditional"),
("P355","built shares bounded","BOUNDED (stability) / STAYS (maximality)","<=581 conditional"),
("P355","coupled rules sampled","STAYS (DERIVABLE where an exact atlas covers)","<=581 conditional"),
("P356","contraction forward product law","DERIVABLE (one fresh side) / STAYS (trained, pretrained)","1162 iff V4.1 enumeration"),
("P356","orthogonal mixed terms","DERIVABLE (indexer) / CHECKABLE / STAYS","0 unless enumeration"),
("P356","spread pooling","DERIVABLE (fixed block) / STAYS (contrast)","0 net"),
("P356","input-proportional consumer update","DERIVABLE as unnecessary on V4.1","1162 iff"),
("P356","contracted concat axis","DERIVABLE as unnecessary on V4.1","1162 iff"),
("P357","depth residual-support share","CHECKABLE / STAYS","0"),
("P357","depth cone geometry","STAYS","0"),
("P357","dictionary frame gap","CHECKABLE","0"),
("P357","uncertified input capture","CHECKABLE","0 release (30 golden)"),
("P357","traced power laws along","CHECKABLE","0"),
("P358","score remainder","DERIVABLE (fixed vocab)","0 release (25 golden)"),
("P358","Gaussian score moment regime","DERIVABLE / CHECKABLE","0"),
("P358","key-count score rate","STAYS","0"),
("P358","aligned head change","STAYS","0"),
("P358","values-gradient independence","CHECKABLE / STAYS","0"),
("P358","a shared input's Gram across positions","DERIVABLE","0"),
("P358","coherent averages","STAYS (text wrong)","0"),
("P359","broadcast gradient mean at","BOUNDED","0 release (73 golden total)"),
("P359","random forward independence","DERIVABLE (fresh, implemented) / STAYS","0"),
("P359","vanishing Z-dot","same","0"),
("P359","update-input alignment","BOUNDED","0"),
("P359","own-row readout","DERIVABLE (affine remainder) / STAYS","0"),
("P359","value-change coherence","STAYS","0"),
("P360","sgd sized by its largest gradient","STAYS","0"),
("P360","step sized at the init gradient","STAYS","0"),
("P360","use positions","DERIVABLE","0 release (5 HDiT)"),
("P360","fixed norm group entries","DERIVABLE / CHECKABLE","0"),
("P360","streams read at their start's change","DERIVABLE (policy) / STAYS (physical)","0"),
("P360","streams not read at their start's change","same","0"),
("P361","normalised-stream transport","STAYS","0"),
("P361","writes mean zero over depth","DERIVABLE (flip) / STAYS (pretrained)","0"),
("P361","pretrained weights as sources","STAYS","0"),
("P361","exchange execution arithmetic","REMOVABLE to an execution scope","0 release (10 golden)"),
]
FIELD={"R1":"rows it reads -> LP cone","R2":"backward: lr, eps, wd","R3":"per site","OP":"forward/change rows of the op's cone, or backward only","OPT":"mu rows of its parameter (+ cone), lr/eps","GS":"per site","IN":"all (trace)","SOL":"all LP fields (policy)","GD":"lr/eps/wd of its parameters","SDE":"lr, eps, wd, clocks","REN":"named field","CAP":"none (Rule.capture)","OUT":"none","TXT":"as its parent","?":"?"}
out=[]
for p,n,v,reads in D:
    here=[]; cnt=0
    for m,R in runs.items():
        names=R.get("charged_stated_names",[])
        k=sum(1 for x in names if x==n or x.startswith(n))
        if k: here.append(short[m]+(f"x{k}" if k>1 else "")); cnt+=k*R["coefficients"]
    out.append((p,n,v,reads,"".join(h+" " for h in here).strip() or "-",cnt,cls(n if n in CL else n+" …")))
json.dump(out,open(A+"/dtable.json","w"),indent=1)
for r in out: print("| "+" | ".join(str(x) for x in r)+" |")
tot={m:(len(R["charged_stated_names"]),R["coefficients"]) for m,R in runs.items()}; print(tot)
# names charged on releases NOT covered by D
dn={n for _,n,_,_ in D}
for m,R in runs.items():
    rest=[x for x in R["charged_stated_names"] if not any(x==n or x.startswith(n) for n in dn)]
    print(m, len(rest), sorted(rest)[:80])
