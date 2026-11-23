import numpy as np
V=50304; S=1024
t=np.load('tokens.npy'); N=len(t); W=(N-1)//S; n=W*S
X=t[:n].reshape(W,S); Y=t[1:n+1].reshape(W,S)
def blk(w): return min(w//16384,7)
def half(w): return (w//64)%2
def unit_windows(j,h):
    w=np.arange(W); return w[(np.minimum(w//16384,7)==j)&((w//64)%2==h)]
def table(idx):
    k=(X[idx].astype(np.uint32)*V+Y[idx]).ravel()
    uk,c=np.unique(k,return_counts=True)
    return uk,c.astype(np.uint32)
def merge(tabs):
    v=np.concatenate([(k.astype(np.uint64)<<np.uint64(24))|c.astype(np.uint64) for k,c in tabs])
    v.sort()
    k=(v>>np.uint64(24)); c=(v&np.uint64(0xFFFFFF)).astype(np.float64)
    st=np.concatenate([[0],np.flatnonzero(np.diff(k))+1])
    cc=np.add.reduceat(c,st); kk=k[st].astype(np.uint64)
    return (kk//V).astype(np.int64),(kk%V).astype(np.int64),cc
