import mpmath as mp
mp.mp.dps=40
from math import comb
def run(K,n=32):
    H=mp.fsum(mp.mpf(1)/i for i in range(1,K+1))
    pis=[mp.mpf(1)/(i*H) for i in range(1,K+1)]
    Esum=mp.fsum(p*(1-(1-p)**n) for p in pis)
    ED=mp.fsum(1-(1-p)**n for p in pis)
    om=[mp.fsum((p-mp.mpf(1)/K)*p**m*(1-p)**(n-m) for p in pis)*comb(n,m) for m in range(1,n+1)]
    pi2=mp.fsum(p*p for p in pis)
    print("K",K,"n",n,"E sum_C pi=%.9f"%float(Esum),"E D=%.9f"%float(ED),"centre (K-1-ED)/K=%.9f"%float((K-1-ED)/K),"||pi||^2=%.6g"%float(pi2))
    print(" omega_m C(n,m) m=1..10:",["%.5g"%float(x) for x in om[:10]],"sum all=%.6f"%float(mp.fsum(om)),"sum E sum_C (pi-1/K)=%.6f"%float(Esum-ED/K))
    return Esum,ED
for K in (50304,64):
    run(K)
run(50304,128)
