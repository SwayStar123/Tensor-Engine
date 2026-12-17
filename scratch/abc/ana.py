import sys,pickle,numpy as np,warnings; warnings.filterwarnings("ignore")
STEPS=(1,2,4,8,16,32,64,128,256,512)
LAY=["W_in","W_a","merge","mid.up","mid.down","split","W_out"]
TOL=0.15
def load(regime,arm,lr): return pickle.load(open(f"{regime}_{arm}_{lr}.pkl","rb"))
def arr(D,s,key): 
    R=sorted(D["data"][s]); return R,np.array([D["data"][s][r][key] for r in R],float)   # (ratio, seed)
def slopes(R,v,sel=None):
    R=np.array(R)
    if sel is not None: m=np.isin(R,sel); R=R[m]; v=v[m]
    if (v<=0).any() or not np.isfinite(v).all(): return None
    x=np.log(R); s=np.array([np.polyfit(x,np.log(v[:,k]),1)[0] for k in range(v.shape[1])])
    return s.mean(), s.std(ddof=1)/np.sqrt(len(s))
def fmt(sl): return "   n/a     " if sl is None else f"{sl[0]:+.2f}±{sl[1]:.2f}"
def table(title,rows,loc=True):
    print(f"\n{title}"); print("row".ljust(26)+"".join(f"{s:>12}" for s in STEPS))
    for name,fn in rows: print(name.ljust(26)+"".join(fmt(fn(s)).rjust(12) for s in STEPS))
def report(regime,lr,arm):
    D=load(regime,arm,lr); R=sorted(D["data"][1])
    get=lambda s,k: arr(D,s,k)[1]
    nonf=[(s,r,k) for s in STEPS for r in R for k,v in D["data"][s][r].items() if not np.isfinite(v).all()]
    nonf_loss=[r for r in R if not np.isfinite(D["loss"][r]).all()]
    print(f"\n{'='*100}\n{regime} lr {lr} arm {arm} ratios {R}; nonfinite data rows: {len(nonf)} {nonf[:3]}; nonfinite loss ratios: {nonf_loss or 'none'}")
    def own(l): return lambda s,sel=None: slopes(R,get(s,("own",l)),sel)
    def ownn(l): return lambda s,sel=None: slopes(R,get(s,("own",l))/np.minimum(get(s,("forward",l)),1.0),sel)
    out={}
    for sel,tag in ((None,"all ratios"),((16,32),"pair 16-32")):
        rows=[(f"own {l}",(lambda s,l=l: own(l)(s,sel))) for l in LAY]
        rows+=[(f"own/min(fwd,1) {l}",(lambda s,l=l: ownn(l)(s,sel))) for l in LAY]
        rows+=[("mid.down blk share/fwd mid",lambda s: slopes(R,get(s,("own","mid.down"))/np.array(R)[:,None]/get(s,("forward","mid")),sel)),
               ("mid.down sum-over-blocks/fwd mid",lambda s: slopes(R,get(s,("own","mid.down"))/get(s,("forward","mid")),sel)),
               ("delta mid / fwd mid (all upd)",lambda s: slopes(R,get(s,("delta","mid"))/get(s,("forward","mid")),sel)),
               ("fwd mid",lambda s: slopes(R,get(s,("forward","mid")),sel)),
               ("fwd W_out (logits RMS)",lambda s: slopes(R,get(s,("forward","W_out")),sel)),
               ("delta W_out (all upd)",lambda s: slopes(R,get(s,("delta","W_out")),sel)),
               ("grad mid.res",lambda s: slopes(R,get(s,("grad","mid.res")),sel)),
               ("loss CE (per-seed slope)",lambda s: slopes(R,np.array([D["loss"][r][:,s-1,0] for r in R]),sel))]
        table(f"-- slopes over t, {tag} (mean±SE over seeds) [{regime} lr {lr} arm {arm}]",rows)
    # raw
    for r in (1,32):
        print(f"\nraw at ratio {r} (mean over seeds): step: logits RMS | CE loss | fwd mid | own layers (normalised by min(fwd,1))")
        for s in (1,16,128,512):
            print(f"  step {s}: logits {get(s,('forward','W_out'))[R.index(r)].mean():.4g} | loss {D['loss'][r][:,s-1,0].mean():.4g} | mid {get(s,('forward','mid'))[R.index(r)].mean():.4g} | "+
                  " ".join(f"{l}:{get(s,('own',l))[R.index(r)].mean():.2g}/{(get(s,('own',l))/np.minimum(get(s,('forward',l)),1))[R.index(r)].mean():.2g}" for l in LAY))
    # grad mid.res closing
    print("\ngrad mid.res local slope per adjacent pair, by step; closure step = first step from which |slope|<0.15 for all later steps")
    M={s:np.array([get(s,("grad","mid.res"))[i].mean() for i in range(len(R))]) for s in STEPS}
    for a,b in zip(R,R[1:]):
        i=R.index(a); j=R.index(b)
        sl=[np.log(M[s][j]/M[s][i])/np.log(b/a) if M[s][i]>0 and M[s][j]>0 else np.nan for s in STEPS]
        ok=[abs(x)<TOL for x in sl]; cl=next((STEPS[k] for k in range(len(STEPS)) if all(ok[k:])),None)
        print(f" {a}-{b}: "+" ".join(f"{x:+.2f}" for x in sl)+f"  closes at step {cl}")
    # roundoff flag
    flags=[]
    for l in LAY:
        for s in STEPS:
            v=get(s,("own",l))/np.minimum(get(s,("forward",l)),1)
            if np.isfinite(v).all() and (v<3e-6).any() and not (l=="mid.up" and s==1): flags.append((l,s))
    print("cells with own/fwd < 3e-6 for some ratio (roundoff-unreliable):",flags or "none")
    # classification
    def cls(x): return "maximal" if abs(x)<=TOL else ("lazy" if x<0 else "over-step")
    sumrows={l:(lambda s,l=l: ownn(l)(s)) for l in LAY if l!="mid.down"}
    sumrows["mid.down (sum over blocks/fwd mid)"]=lambda s: slopes(R,get(s,("own","mid.down"))/get(s,("forward","mid")))
    for lab,ss in (("(a) steps 1-8",(1,2,4,8)),("(b) steps 256-512",(256,512))):
        for l,fn in sumrows.items():
            v=[fn(s) for s in ss]; v=[x[0] for x in v if x is not None]
            out[(lab,l)]=f"{cls(np.mean(v)) if v else 'n/a'} ({', '.join(f'{x:+.2f}' for x in v)})"
    return out
if __name__=="__main__":
    regime,lr=sys.argv[1:3]; arms=sys.argv[3].split(",")
    summ={}
    for a in arms: summ[a]=report(regime,lr,a)
    print(f"\n{'#'*100}\nSUMMARY {regime} lr {lr}: slope classification of own-update/min(fwd,1) (tolerance ±{TOL}); in brackets per-step slopes")
    for lab in ("(a) steps 1-8","(b) steps 256-512"):
        print(lab)
        for l in summ[arms[0]].keys():
            if l[0]==lab: print(" ",l[1].ljust(36),"  ".join(f"{a}: {summ[a][l]}" for a in arms))
