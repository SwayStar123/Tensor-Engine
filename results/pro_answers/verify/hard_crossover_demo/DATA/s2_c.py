import json, numpy as np, time
from s2common import *
T0=time.time()
TS=[1,4,16,64,256,1024]
H=np.concatenate([[0],np.cumsum(1/np.arange(1,S+1))])   # H[s]
ws=(H[S]-H[:S])/S                                         # weight of occurrence at 0-based position s in fbar
CH=2048
sel=np.zeros((W,len(TS))); runm=np.zeros(W); fbar2=np.zeros(W)
sumf_t=np.zeros((8,len(TS),V)); sumfbar=np.zeros((8,V))
for w0 in range(0,W,CH):
    w1=min(W,w0+CH); cw=w1-w0; Xc=X[w0:w1]
    key=(np.arange(cw,dtype=np.uint32)[:,None]*V+Xc.astype(np.uint32)).ravel()
    order=np.argsort(key,kind='stable'); sk=key[order]
    new=np.concatenate([[True],sk[1:]!=sk[:-1]]); idx=np.arange(len(sk))
    rs=np.maximum.accumulate(np.where(new,idx,0)); m=np.empty(len(sk),np.int64); m[order]=idx-rs
    m=m.reshape(cw,S)
    St=np.cumsum(2*m+1,axis=1).astype(np.float64)
    F=St/np.arange(1,S+1)**2
    sel[w0:w1]=F[:,[t-1 for t in TS]]; runm[w0:w1]=F.mean(1)
    wts=np.tile(ws,cw)[order]
    st=np.flatnonzero(new); fb=np.add.reduceat(wts,st); win=(sk[st]//V).astype(np.int64)
    fbar2[w0:w1]=np.bincount(win,weights=fb**2,minlength=cw)
    j=min(w0//16384,7)
    for i,t in enumerate(TS): sumf_t[j,i]+=np.bincount(Xc[:,:t].ravel(),minlength=V)/t
    sumfbar[j]+=np.bincount(Xc.ravel(),weights=np.tile(ws,cw),minlength=V)
    if (w0//CH)%8==0: print(f'[{time.time()-T0:.0f}s] {w0}/{W}',flush=True)
R={'n_windows':int(W)}
bid=np.minimum(np.arange(W)//16384,7)
def blockmean(a): 
    b=np.array([a[bid==j].mean() for j in range(8)]); return [float(a.mean()),float(b.std(ddof=1)/np.sqrt(8))]
cnt=np.array([(bid==j).sum() for j in range(8)])
def cross(sumv,selfsum):   # mean over distinct window pairs, per block and overall
    per=[]
    for j in range(8):
        m_=cnt[j]; per.append(((sumv[j]**2).sum()-selfsum[bid==j].sum())/(m_*(m_-1)))
    tot=sumv.sum(0); Wt=cnt.sum()
    allv=((tot**2).sum()-selfsum.sum())/(Wt*(Wt-1))
    per=np.array(per); return [float(allv),float(per.std(ddof=1)/np.sqrt(8)),float(per.mean())]
R['prefix']={}
for i,t in enumerate(TS):
    R['prefix'][t]={'same_window_sum_f2':blockmean(sel[:,i]),'cross_window_sum_ff':cross(sumf_t[:,i],sel[:,i]),'multinomial_pred_1/t+(1-1/t)pi2':None}
R['running_mean_same_window_E_t_sum_ft2']=blockmean(runm)
R['fbar_same_window_E_tt_indep_incl_t=t']=blockmean(fbar2)
sumsq_t=S*runm   # sum_t ||f_t||^2
R['same_window_E_tneqt']=blockmean((S**2*fbar2-sumsq_t)/(S*(S-1)))
R['diff_windows_E_tt_indep']=cross(sumfbar,fbar2)
pi2=float((np.load('unigram.npy')**2).sum()); R['pi2_unigram']=pi2
for t in TS: R['prefix'][t]['multinomial_pred_1/t+(1-1/t)pi2']=1/t+(1-1/t)*pi2
json.dump(R,open('s2_c.json','w'),indent=1); print(json.dumps(R,indent=1))
