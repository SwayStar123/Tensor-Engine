import json, numpy as np
from tokenizers import Tokenizer
V=50304; S=1024
t=np.load('tokens.npy'); N=len(t); W=(N-1)//S; n=W*S
X=t[:n].reshape(W,S); Y=t[1:n+1].reshape(W,S)
tk=Tokenizer.from_file('raw/gpt2/tokenizer.json')
R={'N_tokens':int(N),'windows':int(W),'positions':int(n)}
def blocks(f):
    v=np.array([f(t[i*(N//8):(i+1)*(N//8)]) for i in range(8)]); return float(v.mean()),float(v.std(ddof=1)/np.sqrt(8))
def pw(a,k):
    p=np.bincount(a,minlength=V)/len(a); return float((p[p>0]**k).sum())
cnt=np.bincount(t,minlength=V); p=cnt/N; np.save('unigram.npy',p)
R['unigram']={}
for k in (2,3,4,1.5): R['unigram'][f'sum_p^{k}']=[pw(t,k),*blocks(lambda a:pw(a,k))]
ent=lambda a:(lambda q:float(-(q[q>0]*np.log(q[q>0])).sum()))(np.bincount(a,minlength=V)/len(a))
R['unigram']['entropy_nats']=[ent(t),*blocks(ent)]
R['unigram']['distinct_tokens']=int((cnt>0).sum())
top=np.argsort(-cnt)[:30]
R['top30']=[(int(i),tk.decode([int(i)]),float(p[i])) for i in top]
o=np.sort(cnt[cnt>0])[::-1]; r=np.arange(1,len(o)+1); m=(r>=10)&(r<=10**4)
R['zipf_slope_ranks10-1e4']=float(np.polyfit(np.log(r[m]),np.log(o[m]/N),1)[0])
# batches
rng=np.random.default_rng(0); perm=rng.permutation(W)
def runs(k):
    k=np.sort(k); b=np.flatnonzero(np.diff(k))+1
    return np.diff(np.concatenate([[0],b,[len(k)]]))
R['batch']={}
for B in (1,2,4,16,64,256):
    nb=min(W//B,2048); P=B*S
    rows=[]
    for b in range(nb):
        idx=perm[b*B:(b+1)*B]
        x=X[idx].ravel(); y=Y[idx].ravel()
        c=np.bincount(x,minlength=V).astype(np.float64); c=c[c>0]
        s2=(c**2).sum(); s3=(c**3).sum()
        cy=runs(x.astype(np.uint32)*V+y.astype(np.uint32)).astype(np.float64)
        j2=(cy**2).sum(); j3=(cy**3).sum()
        rows.append([s2/P**2,s3/(P*s2),s3/P**3,len(c),(c==1).sum()/P,s2,j2/P**2,j3/(P*j2)])
    a=np.array(rows); blk=a.reshape(8,nb//8,-1).mean(1)
    mean=a.mean(0); se=blk.std(0,ddof=1)/np.sqrt(8)
    sp=pw(t,2); pp=p[p>0]
    names=['coll=sum c^2/P^2','sum c^3/(P sum c^2)','sum c^3/P^3','distinct','singleton_frac','sum c^2 (raw)','joint sum c_vy^2/P^2','joint sum c_vy^3/(P sum c_vy^2)']
    d={nm:[float(m_),float(s_)] for nm,m_,s_ in zip(names,mean,se)}
    d['n_batches']=nb
    d['multinomial_coll']=1/P+(1-1/P)*sp
    d['multinomial_distinct']=float((1-(1-pp)**P).sum())
    d['multinomial_singleton_frac']=float((pp*(1-pp)**(P-1)).sum())
    R['batch'][B]=d
    print(B,d,flush=True)
# target law
del X
keys=(t[:n].astype(np.uint32)*V+t[1:n+1].astype(np.uint32))
def bigram(k):
    k=np.sort(k); b=np.flatnonzero(np.diff(k))+1
    cnts=np.diff(np.concatenate([[0],b,[len(k)]])); uk=k[np.concatenate([[0],b])]
    return uk//V,cnts.astype(np.float64)
def tcl(k):
    v,c=bigram(k); nn=len(k)
    cv=np.bincount(v,weights=c,minlength=V)
    q2=np.bincount(v,weights=c*(c-1),minlength=V)   # sum_y c(c-1)
    q2p=np.bincount(v,weights=c*c,minlength=V)
    ok=cv>=2; pv=cv/nn
    unb=np.zeros(V); unb[ok]=q2[ok]/(cv[ok]*(cv[ok]-1))
    plug=np.zeros(V); plug[cv>0]=q2p[cv>0]/cv[cv>0]**2
    w=pv[ok]
    return dict(n=nn,dropped_mass=float(pv[~ok].sum()),
      unb_sum_pv_q2=float((w*unb[ok]).sum()/w.sum()),
      plug_sum_pv_q2=float((pv*plug).sum()),
      unb_sum_pv2_q2=float((w**2*unb[ok]).sum()),
      sum_pv2=float((pv**2).sum()),
      sum_py2=float(((np.bincount(k%V,minlength=V)/nn)**2).sum()))
R['target']={}
for name,sl in (('quarter',slice(0,n//4)),('half',slice(0,n//2)),('half2',slice(n//2,n)),('full',slice(0,n))):
    R['target'][name]=tcl(keys[sl]); print(name,R['target'][name],flush=True)
F=R['target']['full']; Z=1-1/V
a=F['sum_py2']-1/V; b=F['unb_sum_pv_q2']-F['sum_py2']; c=1-F['unb_sum_pv_q2']
R['decomp_fractions_of_1-1/V']={'common_mean E|mu|^2':a/Z,'token_cond E_v|mu_v-mu|^2':b/Z,'residual':c/Z}
# per-row distribution at P=262144
nb=512; edges=[0,1,10,100,1000,10**9]; rowc=np.zeros((nb,5)); posw=np.zeros((nb,5))
for b_ in range(nb):
    idx=perm[b_*256:(b_+1)*256]; cy=np.bincount(Y[idx].ravel(),minlength=V)
    for i in range(5):
        m=(cy>=edges[i])&(cy<edges[i+1]) if i else (cy==0)
        if i==1: m=(cy>=1)&(cy<10)
        rowc[b_,i]=m.sum(); posw[b_,i]=cy[m].sum()/cy.sum()
R['rows_P262144']={'buckets':['0','1-9','10-99','100-999','>=1000'],'rows_mean':rowc.mean(0).tolist(),'rows_se':(rowc.reshape(8,-1,5).mean(1).std(0,ddof=1)/np.sqrt(8)).tolist(),
 'pweighted_mean':posw.mean(0).tolist(),'pweighted_se':(posw.reshape(8,-1,5).mean(1).std(0,ddof=1)/np.sqrt(8)).tolist(),'note':'V=50304 rows, 47 pad rows always c=0'}
# position-in-window
Xw=t[:n].reshape(W,S); eot=[float((Xw[:,j]==50256).mean()) for j in range(6)]
R['position']={'eot_frac_pos0-5':eot,'eot_frac_overall':float(p[50256])}
ref=p
R['position']['TV_pos0_vs_unigram']=float(0.5*np.abs(np.bincount(Xw[:,0],minlength=V)/W-ref).sum())
R['position']['TV_pos500_vs_unigram']=float(0.5*np.abs(np.bincount(Xw[:,500],minlength=V)/W-ref).sum())
after=t[1:][t[:-1]==50256]
R['position']['TV_afterEOT_vs_unigram']=float(0.5*np.abs(np.bincount(after,minlength=V)/len(after)-ref).sum())
R['position']['top5_afterEOT']=[(tk.decode([int(i)]),float(np.bincount(after,minlength=V)[i]/len(after))) for i in np.argsort(-np.bincount(after,minlength=V))[:5]]
R['position']['n_docs']=int((t==50256).sum()); R['position']['mean_doc_len']=float(N/(t==50256).sum())
json.dump(R,open('stats.json','w'),indent=1)
