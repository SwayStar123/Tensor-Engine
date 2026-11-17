import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
import numpy as np
rng=np.random.default_rng(6)
def psd_sqrt(A):
    w,V=np.linalg.eigh(A); return (V*np.sqrt(np.clip(w,0,None)))@V.T
def rpsd(q,rank=None):
    r=q if rank is None else rank
    A=rng.standard_normal((q,r)); return A@A.T
def pos(w,tol=1e-9): w=np.sort(w); return w[w>tol*max(1,w.max())]
for (B,q,rkE,rkF,rkES) in [(3,4,None,None,None),(3,5,3,2,None),(3,4,None,2,2),(4,3,None,None,None),(2,4,2,3,3)]:
    EG=rpsd(q,rkE); FG=rpsd(q,rkF); ES=rpsd(q,rkES); FS=rpsd(q,rkF)
    I=np.eye(B); J=np.ones((B,B))
    Gam=np.kron(I,EG)+np.kron(J,FG); S=np.kron(I,ES)+np.kron(J,FS)
    Gh=psd_sqrt(Gam)
    spec=pos(np.linalg.eigvalsh(Gh@S@Gh))
    Eh=psd_sqrt(EG); Dp=Eh@ES@Eh
    Ph=psd_sqrt(EG+B*FG); Dpar=Ph@(ES+B*FS)@Ph
    pred=pos(np.concatenate([np.tile(np.linalg.eigvalsh(Dp),B-1),np.linalg.eigvalsh(Dpar)]))
    # also T=Gamma^1/2 S^1/2 squared singular values
    sv=pos(np.linalg.svd(Gh@psd_sqrt(S),compute_uv=False)**2)
    ok=len(spec)==len(pred) and np.abs(spec-pred).max()<1e-10*max(1,pred.max())
    chk(f"(85) spectrum B={B} q={q} ranks E,F,ES={rkE},{rkF},{rkES}",ok,npos=len(spec),npos_pred=len(pred),maxdiff=np.abs(spec-pred).max() if len(spec)==len(pred) else -1)
    chk("   D0 = eig(Gam^1/2 S Gam^1/2) = sv^2 of T=Gam^1/2 S^1/2 (consistency)",len(sv)==len(spec) and np.abs(sv-spec).max()<1e-9*max(1,spec.max()),maxdiff=np.abs(sv-spec).max())
    # tr Lambda^j identity
    for j in (1,2,3):
        lhs=(spec**-float(j)).sum(); rhs=(B-1)*(pos(np.linalg.eigvalsh(Dp))**-float(j)).sum()+(pos(np.linalg.eigvalsh(Dpar))**-float(j)).sum()
        chk(f"   (85) tr Lambda^{j}",abs(lhs/rhs-1)<1e-9,lhs=lhs,rhs=rhs)
    # control: wrong D_par (no B factor) must fire
    Ph2=psd_sqrt(EG+FG); Dw=Ph2@(ES+FS)@Ph2
    wrong=pos(np.concatenate([np.tile(np.linalg.eigvalsh(Dp),B-1),np.linalg.eigvalsh(Dw)]))
    chk("   control (F without factor B) fires",len(wrong)!=len(spec) or np.abs(spec-wrong).max()>1e-3,)
    # control: D_perp using different order of E (E_S^1/2 E_G E_S^1/2 is same spectrum -> must NOT fire)
    Ehs=psd_sqrt(ES); Dalt=Ehs@EG@Ehs
    chk("   alt order D_perp spectrum identical (no commutation needed)",np.abs(pos(np.linalg.eigvalsh(Dalt))-pos(np.linalg.eigvalsh(Dp))).max()<1e-9)
done()
