import numpy as np
SP="<scratch>"
p=np.load(SP+"/work/DATA/unigram.npy").astype(np.float64); p/=p.sum(); pi2=(p*p).sum()
from scipy.optimize import brentq
# mean-cotangent: s threshold for P=28 (h 43) and P=24.65 ; white: s for h=43, 128
fm=lambda kap,P:((p*(p+kap)**2).sum())/(pi2+kap)-1/P
for P in (28.0,24.65,17.8):
    k=brentq(fm,0.012,0.5,args=(P,)); print("mean cot: P",P,"kappa",round(k,4),"s",round(pi2+k,4))
for h in (43,128):
    P=(h+1)*2/np.pi; R=1/P; kap=np.sqrt((R-pi2)/(1-pi2)); print("white: h",h,"s",round(pi2+(1-pi2)*kap,4))
def sched(t):
    return (t+1)/10 if t<10 else 0.1+0.45*(1+np.cos(np.pi*(t-10)/502))
def sb(t,base,c=1.165):
    a=c*base*sum(sched(k) for k in range(t)); return np.inf if a>=1 else ((np.sqrt(pi2)+2*a)*(1+a)/(1-a))**2
for base in (2**-7,2**-8,2**-9):
    out=[]
    for thr in (0.0306,0.0357,0.071,0.17):
        out.append(next(t for t in range(1,500) if sb(t,base)>=thr)-1)
    print("base",base,"last t excluded for s thresholds 0.0306/0.0357/0.071/0.17:",out)
