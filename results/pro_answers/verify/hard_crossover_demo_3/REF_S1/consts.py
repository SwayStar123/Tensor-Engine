import numpy as np
SP="<scratch>"
p=np.load(SP+"/work/DATA/unigram.npy").astype(np.float64); p/=p.sum()
b=np.load(SP+"/work/DATA/beta.npy").astype(np.float64)
print("beta nan",np.isnan(b).sum(),"range",np.nanmin(b),np.nanmax(b), "p of nan-beta", p[np.isnan(b)].sum())
b=np.nan_to_num(b,nan=1.0)
pi=lambda k:(p[p>0]**k).sum()
print("pi2",pi(2),"1/pi2",1/pi(2),"pi2/pi3",pi(2)/pi(3),"1/pmax",1/p.max(), "h floor",np.pi/2/p.max()-1, "h wv", np.pi/2*pi(2)/pi(3)-1)
P=262144; V=len(p)
for tag,mu2,s2 in [("st0",np.clip(b-1/V,0,None),1-b),("blind",np.ones(V),1-b),("blindnoise",np.clip(b-1/V,0,None),np.ones(V))]:
    S2,S3=(p**2*mu2).sum(),(p**3*mu2).sum(); N1,N2=(p*s2).sum(),(p**2*s2).sum()
    print(tag,"rho2",P*S2/N1,"PG",S2/S3,"PN",N1/N2)
# sensitivity: beta nan -> 0 instead of 1
b2=np.nan_to_num(np.load(SP+"/work/DATA/beta.npy").astype(np.float64),nan=0.0)
mu2=np.clip(b2-1/V,0,None); s2=1-b2
print("nan->0: rho2",P*(p**2*mu2).sum()/(p*s2).sum(),"PG",(p**2*mu2).sum()/(p**3*mu2).sum(),"PN",(p*s2).sum()/(p**2*s2).sum())
# ratios
for n in (256,512,1024,2048):
    print(n,[round(np.sqrt(1+(np.pi/2*P_-1)/n),3) for P_ in (24.65,32.73,129.3,266,386,352)])
