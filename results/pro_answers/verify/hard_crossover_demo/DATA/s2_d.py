import json, numpy as np, time
from s2common import *
Nu=np.load('N_u.npy'); 
cnty=np.bincount(Y.ravel(),minlength=V).astype(np.float64); py=cnty/n; S2p=float((py**2).sum())
NP=128; Bw=256; P=Bw*S
perm=np.random.default_rng(7).permutation(W)
def prep(b):
    idx=perm[b*Bw:(b+1)*Bw]
    k=(X[idx].astype(np.uint32)*V+Y[idx]).ravel(); uk,c=np.unique(k,return_counts=True); c=c.astype(np.float64)
    u=(uk//V).astype(np.int64); y=(uk%V).astype(np.int64)
    return dict(k=uk,c=c,u=u,cu=np.bincount(u,weights=c,minlength=V),sq=np.bincount(u,weights=c*c,minlength=V),sp=np.bincount(u,weights=c*py[y],minlength=V))
def J(a,b):
    _,i,j=np.intersect1d(a['k'],b['k'],assume_unique=True,return_indices=True)
    return np.bincount(a['u'][i],weights=a['c'][i]*b['c'][j],minlength=V)
rows=[]
for i in range(NP):
    a,b,c3=prep(3*i),prep(3*i+1),prep(3*i+2)
    Ju=J(a,b); r=[]
    for cen in (0,1):
        if not cen:
            ip=Ju-a['cu']*b['cu']/V; na=(a['sq']-a['cu']**2/V).sum(); nb=(b['sq']-b['cu']**2/V).sum()
        else:
            ip=a['cu']*b['cu']*S2p-a['cu']*b['sp']-b['cu']*a['sp']+Ju
            na=(a['cu']**2*S2p-2*a['cu']*a['sp']+a['sq']).sum(); nb=(b['cu']**2*S2p-2*b['cu']*b['sp']+b['sq']).sum()
        ipt=ip.sum(); nn=0.5*(na+nb)
        r+= [ipt,nn,ipt/(nn-ipt),(c3['cu']/P*ip).sum()/ipt]
    rows.append(r)
a=np.array(rows)
R={'n_pairs':NP,'P':P,'note':'rho2=<G,G2>/(mean(|G|^2,|G2|^2)-<G,G2>); chi third-batch weighted Rayleigh share'}
for ci,nm in enumerate(('raw','centred')):
    ip,nn,rho,chi=a[:,4*ci:4*ci+4].T
    d={}
    for lab,sl in (('first32',slice(0,32)),('all128',slice(0,NP))):
        m=sl.stop-sl.start
        d[lab]={'rho2_mean':[float(rho[sl].mean()),float(rho[sl].std(ddof=1)/np.sqrt(m))],'rho2_ratio_of_means':float(ip[sl].mean()/(nn[sl].mean()-ip[sl].mean())),
          'chi_mean':[float(chi[sl].mean()),float(chi[sl].std(ddof=1)/np.sqrt(m))],'1/chi_of_mean_chi':float(1/chi[sl].mean()),'mean_1/chi':float((1/chi[sl]).mean()),
          'ip_mean':float(ip[sl].mean()),'gnorm2_mean':float(nn[sl].mean())}
    R[nm]=d
json.dump(R,open('s2_d.json','w'),indent=1); print(json.dumps(R,indent=1))
