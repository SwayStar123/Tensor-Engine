import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,'.')
from neg_common import *
import numpy as np
from fractions import Fraction as Fr
def run(c1,c2,verbose=True):
    a=(1-np.sqrt(c1))**2; b=(1+np.sqrt(c1))**2
    ph,wph=np.polynomial.legendre.leggauss(600); ph=(ph+1)*np.pi/2; wph=wph*np.pi/2
    tH=(a+b)/2+(b-a)/2*np.cos(ph)
    wH=((b-a)/2)**2*np.sin(ph)**2/(2*np.pi*c1*tH)*wph   # MP(c1) weights (total mass 1)
    assert abs(wH.sum()-1)<1e-10 and abs((wH*tH).sum()-1)<1e-10
    # Z support estimate via real-u critical points of z(u)
    def zfun(u): return -1/u+c2*(wH*tH/(1+tH*u)).sum()
    # edges: dz/du=0 on u>0 (upper edge) and u in (-1/b,0)... find numerically
    from scipy.optimize import brentq
    def dz(u): return 1/u**2-c2*(wH*tH**2/(1+tH*u)**2).sum()
    uu=np.concatenate([np.linspace(-500,-1/a-1e-7,40000),np.linspace(-1/b+1e-7,-1e-7,20000),np.linspace(1e-7,500,40000)])
    vals=np.array([dz(u) for u in uu]); idx=np.where((np.sign(vals[1:])!=np.sign(vals[:-1]))&(np.abs(uu[1:]-uu[:-1])<0.1))[0]
    crit=[brentq(dz,uu[i],uu[i+1]) for i in idx ]
    zc=sorted(zfun(u) for u in crit)
    lam_lo,lam_hi=zc[0],zc[-1]
    A=lam_lo/2; B=2*lam_hi; c0=(A+B)/2; r=(B-A)/2
    th=np.linspace(0,np.pi,6001)
    z=c0+r*np.exp(1j*th)
    def F(u,zz): return -1/u+c2*(wH*tH/(1+tH*u)).sum()-zz
    def dF(u): return 1/u**2-c2*(wH*tH**2/(1+tH*u)**2).sum()
    us=np.zeros(len(z),complex)
    # start at endpoint th=0 (z=B real, right of support): u<0 real root near -1/B ... find root with continuation from th=pi/2 using Newton from -1/z
    u=-1/z[len(z)//2]
    def newton(u,zz):
        for _ in range(200):
            f=F(u,zz); u2=u-f/dF(u)
            if abs(u2-u)<1e-14*abs(u): return u2
            u=u2
        return u
    mid=len(z)//2; us[mid]=newton(u,z[mid])
    assert us[mid].imag>0, us[mid]
    for i in range(mid+1,len(z)): us[i]=newton(us[i-1],z[i])
    for i in range(mid-1,-1,-1): us[i]=newton(us[i+1],z[i])
    assert (us.imag>=-1e-12).all()
    dzd=1j*r*np.exp(1j*th)
    # quantities
    I1=lambda p,q: np.array([(wH*tH**p/(1+tH*uu_)**q).sum() for uu_ in us])
    J=1-c2*us**2*I1(2,2)
    bB=c2*us**3*I1(2,3)/J**2
    # b_A(w)=int (t-w)^-1 omega_A, omega_A=1/4(delta_a+delta_b)-1/2 Arcsine[a,b]
    w=-1/us
    phi=(np.arange(2000)+0.5)*np.pi/2000; ta=(a+b)/2+(b-a)/2*np.cos(phi)    # arcsine nodes
    arc=np.array([(1/(ta-ww)).mean() for ww in w])
    bA=0.25*(1/(a-w)+1/(b-w))-0.5*arc
    bprod=bB+bA/J
    m_comp=us; m=(us+(1-c2)/z)/c2
    def contour(fz,p):
        up=z**p*fz*dzd; dth=th[1]-th[0]
        up_int=np.trapezoid(up,th)
        # lower half by conjugate symmetry: contribution conj(upper)
        full=up_int-np.conj(up_int)
        return -full/(2j*np.pi)
    out={}
    for p in (-1,-2,1,2):
        mu_free=contour(m,p).real
        Bp=contour(bprod,p).real
        BpB=contour(bB,p).real
        out[p]=(mu_free,Bp,BpB,contour(bprod,p).imag)
    return out,(lam_lo,lam_hi)
def exact_free(c1,c2,p,d=10**8):
    e=Fr(d)/Fr(c1).limit_denominator(1000); f=Fr(d)/Fr(c2).limit_denominator(1000)
    e=int(round(d/c1)); f=int(round(d/c2)); ge,gf=e-d,f-d
    if p==-1: ex=Fr(e*f,(ge-1)*(gf-1)); fr=Fr(e*f,ge*gf)
    elif p==-2:
        def bg(g): return Fr(1,g*(g-1)*(g-3))
        ex=Fr(e*f)**2*bg(ge)*bg(gf)*((ge-1)*(gf-1)+2+(ge+gf-3)*d); fr=Fr(e*f)**2/(Fr(ge)**3*gf**3)*(ge*gf+d*(ge+gf))
    else: return None
    return float(fr),float((ex-fr)*d)
for (c1,c2) in [(0.4,0.3),(0.2,0.5)]:
    out,edges=run(c1,c2)
    print(f"c1={c1} c2={c2} support of free law Z: {edges}")
    for p in (-1,-2):
        mf,Bp,BpB,im=out[p]; fr,Bex=exact_free(c1,c2,p)
        chk(f"free moment mu_{p} from contour equals closed form (c1={c1},c2={c2})",abs(mf/fr-1)<1e-6,contour=mf,closed=fr)
        chk(f"(83) B_{p} equals lim d*(exact-free)  (c1={c1},c2={c2})",abs(Bp/Bex-1)<1e-3,B_p_candidate=Bp,B_p_exact=Bex,ratio=Bp/Bex,imag=im)
        chk(f"control: dropping b_A term (b_B only) fails to match, p={p} (c1={c1},c2={c2})",abs(BpB/Bex-1)>0.05,B_B_only=BpB,exact=Bex)
done()
