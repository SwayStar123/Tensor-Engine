import mpmath as mp
mp.mp.dps=40
phi=lambda t: mp.exp(-t*t/2)/mp.sqrt(2*mp.pi)
def He(m,t):
    a,b=mp.mpf(1),t
    if m==0: return a
    for k in range(1,m): a,b=b,t*b-k*a
    return b
t3=mp.mpf(5)/2
def Eq(m,t1,t2): return 2*(phi(t1)*He(m-1,t1)-phi(t2)*He(m-1,t2)+phi(t3)*He(m-1,t3))
F=lambda t1,t2:[Eq(4,t1,t2),Eq(5,t1,t2)]
r=mp.findroot(F,(mp.mpf('-1.8494'),mp.mpf('1.9290')))
t1,t2=r
print("t1=",mp.nstr(t1,25)," t2=",mp.nstr(t2,25))
print("residual",[mp.nstr(v,3) for v in F(t1,t2)])
J=mp.matrix(2,2)
h=mp.mpf('1e-15')
for j in range(2):
    tp=[t1,t2]; tp[j]+=h; tm=[t1,t2]; tm[j]-=h
    fp=F(*tp); fm=F(*tm)
    for i in range(2): J[i,j]=(fp[i]-fm[i])/(2*h)
print("Jacobian det",mp.nstr(mp.det(J),6))
from mpmath import ncdf
q0=-ncdf(t1)+(ncdf(t2)-ncdf(t1))-(ncdf(t3)-ncdf(t2))+(1-ncdf(t3))
print("E[q He_m], m=0..7:",mp.nstr(q0,6),[mp.nstr(Eq(m,t1,t2),6) for m in range(1,8)])
# phi1 coefficients
import sympy as sp
x=sp.symbols('x')
p=sp.expand((x-sp.Float(str(t1),30))*(x-sp.Float(str(t2),30))*(x-sp.Rational(5,2)))
print("phi1 =",p)
