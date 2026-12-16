import sys,pickle,numpy as np
pre,lr,arm=sys.argv[1:4]
STEPS=(1,2,4,8,16,32,64,128,256,512)
D=pickle.load(open(f"{pre}_{arm}_{lr}.pkl","rb")); R=sorted(D[1])
for key in (("grad","mid.res"),("delta","merge"),("forward","W_out")):
    print(f"\n{pre} arm {arm} lr {lr} {key}: mean RMS by ratio (rows) x step (cols), then local slope between successive ratios")
    print("ratio".ljust(8)+"".join(f"{s:>10}" for s in STEPS))
    M={r:[np.mean(D[s][r][key]) for s in STEPS] for r in R}
    for r in R: print(str(r).ljust(8)+"".join(f"{v:10.3g}" for v in M[r]))
    for a,b in zip(R,R[1:]):
        print(f"slope {a}-{b}".ljust(12)+"".join(f"{np.log(M[b][i]/M[a][i])/np.log(b/a):+10.2f}" if M[a][i]>0 and M[b][i]>0 else f"{'0':>10}" for i in range(len(STEPS))))
