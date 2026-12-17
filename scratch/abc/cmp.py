import pickle,numpy as np,sys
STEPS=(1,2,4,8,16,32,64,128,256,512)
old="/home/user/Tensor-Engine/scratch/readout_stack_lazy/"
for regime,pre in (("fresh","full"),("fixed","fix")):
    for lr in sys.argv[1:]:
        try: N=pickle.load(open(f"{regime}_A_{lr}.pkl","rb"))["data"]; O=pickle.load(open(f"{old}{pre}_A_{lr}.pkl","rb"))
        except FileNotFoundError: continue
        print(f"\n{regime} lr {lr}: new A (this gauge) / old A (gauge t^-3/2, mid.down lr t^3/2): ratio of seed-means, per step; ratios 1,8,32 ; max over seeds of per-seed rel diff in brackets")
        for key in (("forward","W_out"),("forward","mid"),("grad","mid.res"),("delta","mid.res"),("delta","W_out")):
            print(" ",key)
            for r in (1,8,32):
                vals=[]
                for s in STEPS:
                    n=np.array(N[s][r][key]); o=np.array(O[s][r][key])
                    vals.append(f"{n.mean()/o.mean():.3f}({np.max(np.abs(n/o-1)):.2f})")
                print(f"   ratio {r}: "+" ".join(vals))
