import numpy as np
exec(open('toy.py').read().split('rho=0.9')[0])
for n in [1000,4000,16000]:
    T,P=toy(n,0.9,1500); d=T-P
    print(n,"mean(T-P)=%.5f sd=%.5f  mean T=%.4f mean P=%.4f"%(d.mean(),d.std(),T.mean(),P.mean()))
