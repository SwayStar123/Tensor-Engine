import json, numpy as np, time
from s2common import *
T0=time.time()
def log(*a): print(f'[{time.time()-T0:.0f}s]',*a,flush=True)
tabs={}
for j in range(8):
    for h in (0,1):
        tabs[(j,h)]=table(unit_windows(j,h)); log('unit',j,h,len(tabs[(j,h)][0]))
def M(keys): return merge([tabs[k] for k in keys])
allk=list(tabs)
u,y,c=M(allk); log('full table',len(u))
Nu=np.bincount(u,weights=c,minlength=V); cnty=np.bincount(y,weights=c,minlength=V)
assert Nu.sum()==n
pw=Nu/n; ok=Nu>=2
sq=np.bincount(u,weights=c*(c-1),minlength=V)
beta=np.full(V,np.nan); beta[ok]=sq[ok]/(Nu[ok]*(Nu[ok]-1))
np.save('beta.npy',beta); np.save('N_u.npy',Nu)
q=np.where(Nu[u]>0,c/Nu[u],0); q2=np.zeros_like(c); m=Nu[u]>=2; q2[m]=c[m]*(c[m]-1)/(Nu[u][m]*(Nu[u][m]-1))
A=np.zeros((3,V)); B=np.zeros((3,V))
for k in (1,2,3):
    A[k-1]=np.bincount(y,weights=pw[u]**k*q,minlength=V); B[k-1]=np.bincount(y,weights=pw[u]**k*q2,minlength=V)
np.save('head_A.npy',A); np.save('head_B.npy',B)
R={'n_positions':int(n),'V':V,'dropped_input_mass_Nlt2':float(pw[~ok].sum())}
S2=float((cnty*(cnty-1)).sum()/(n*(n-1)))   # unbiased sum_y p_y^2
R['sum_py2_unbiased']=S2
log('check A1 vs cnt/n',float(np.abs(A[0]-cnty/n).max()),'sum_y B_1',float(B[0].sum()),'sum_y B_2',float(B[1].sum()))
# cross terms with independent halves (window-parity halves A=0,B=1)
def tab_half(js,h): return M([(j,h) for j in js])
def crossterm(js):
    ua,ya,ca=tab_half(js,0); ub,yb,cb=tab_half(js,1)
    return ua,ya,ca,ub,yb,cb
# global half target distributions
ug0,yg0,cg0=tab_half(range(8),0); ug1,yg1,cg1=tab_half(range(8),1)
pY=[np.bincount(yg0,weights=cg0,minlength=V),np.bincount(yg1,weights=cg1,minlength=V)]
pY=[a/a.sum() for a in pY]
def rowstats(uu,yy,cc):
    Nn=np.bincount(uu,weights=cc,minlength=V); okk=Nn>=2
    s=np.bincount(uu,weights=cc*(cc-1),minlength=V)
    b=np.full(V,np.nan); b[okk]=s[okk]/(Nn[okk]*(Nn[okk]-1))
    return Nn,okk,b
def cross(tA,tB):
    out=np.zeros(V); cntv=np.zeros(V)
    for (uu,yy,cc),po in ((tA,pY[1]),(tB,pY[0])):
        Nn=np.bincount(uu,weights=cc,minlength=V)
        x=np.bincount(uu,weights=cc*po[yy],minlength=V)
        g=Nn>0; out[g]+=x[g]/Nn[g]; cntv[g]+=1
    g=cntv>0; out[g]/=cntv[g]; return out
def bk(js,tabset):
    uu,yy,cc=merge([tabs[(j,h)] for j in js for h in (0,1)])
    Nn,okk,b=rowstats(uu,yy,cc)
    cr=cross(tab_half(js,0),tab_half(js,1))
    bc=b-2*cr+S2
    out={}
    for k in (1,2,3,4):
        out[f'b{k}']=float((pw[okk]**k*b[okk]).sum())
        out[f'b{k}c']=float((pw[okk]**k*bc[okk]).sum())
    out['dropped_mass']=float(pw[~okk].sum())
    return out
sets={'full':range(8),'first_half':range(4),'second_half':range(4,8)}
for j in range(8): sets[f'block{j}']=[j]
res={}
for nm,js in sets.items(): res[nm]=bk(list(js),None); log(nm,res[nm])
names=[k for k in res['full'] if k!='dropped_mass']
bl=np.array([[res[f'block{j}'][k] for k in names] for j in range(8)])
R['b']={}
for i,k in enumerate(names):
    R['b'][k]={'full':res['full'][k],'block_mean':float(bl[:,i].mean()),'se8':float(bl[:,i].std(ddof=1)/np.sqrt(8)),'first_half':res['first_half'][k],'second_half':res['second_half'][k]}
R['b_dropped_mass']={nm:res[nm]['dropped_mass'] for nm in res}
pi={k:float((pw[pw>0]**k).sum()) for k in (1,2,3,4)}
R['pi']=pi
bi={k:i for i,k in enumerate(names)}
def ratio(num,den,pn=None,pd=None):
    full=res['full'][num]/res['full'][den]
    r=np.array([res[f'block{j}'][num]/res[f'block{j}'][den] for j in range(8)])
    return {'full':full,'block_mean':float(r.mean()),'se8':float(r.std(ddof=1)/np.sqrt(8)),'first_half':res['first_half'][num]/res['first_half'][den],'second_half':res['second_half'][num]/res['second_half'][den]}
R['ratios']={'b3/b2':ratio('b3','b2'),'b3c/b2c':ratio('b3c','b2c'),'b2/b1':ratio('b2','b1'),'b4/b3':ratio('b4','b3'),'pi3/pi2':pi[3]/pi[2],'pi2/pi1':pi[2]/pi[1],'pi4/pi3':pi[4]/pi[3]}
json.dump(R,open('s2_a.json','w'),indent=1)
# ---- item 6
del u,y,c,q,q2,ug0,yg0,cg0,ug1,yg1,cg1
u,y,c=M(allk); u=u.astype(np.int32); y=y.astype(np.int32)
c2=c*c; c2m=c*(c-1)
den=np.bincount(y,weights=c2,minlength=V); denm=np.bincount(y,weights=c2m,minlength=V)
A1=cnty/n
okr=den>0; okm=denm>0
pop_n=np.bincount(y,weights=c2*pw[u],minlength=V); pop_m=np.bincount(y,weights=c2m*pw[u],minlength=V)
R6={'pop_reading_N2':float((A1[okr]*pop_n[okr]/den[okr]).sum()),'pop_reading_NN1':float((A1[okm]*pop_m[okm]/denm[okm]).sum()/A1[okm].sum()),'A1_mass_dropped_NN1':float(A1[~okm].sum())}
log('item6 pop',R6)
perm=np.random.default_rng(6).permutation(W)
for Bw,nb in ((1,64),(4,64),(256,32)):
    P=Bw*S; v1=[]; v2=[]
    for b in range(nb):
        idx=perm[b*Bw:(b+1)*Bw]; cu=np.bincount(X[idx].ravel(),minlength=V).astype(np.float64)
        g=cu[u]
        n1=np.bincount(y,weights=c2*g,minlength=V); n2=np.bincount(y,weights=c2m*g,minlength=V)
        v1.append((A1[okr]*n1[okr]/den[okr]).sum()/P)
        v2.append((A1[okm]*n2[okm]/denm[okm]).sum()/A1[okm].sum()/P)
    v1=np.array(v1); v2=np.array(v2)
    se=lambda a: float(a.reshape(8,-1).mean(1).std(ddof=1)/np.sqrt(8))
    R6[f'B{Bw}']={'n_batches':nb,'ratio_N2':[float(v1.mean()),se(v1)],'ratio_NN1':[float(v2.mean()),se(v2)]}
    log('item6',Bw,R6[f'B{Bw}'])
R['item6']=R6
json.dump(R,open('s2_a.json','w'),indent=1)
