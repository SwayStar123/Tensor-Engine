from mpmath import mp, mpf, quad, exp, sqrt, pi, gammainc, gamma, hermite, factorial, inf, log, findroot, tanh, e
mp.dps=40
# chi2 tail
print("P(chi2_64<16)", gammainc(32,0,8,regularized=True))
print("P(chi2_64<1/4)*320", 320*gammainc(32,0,mpf(1)/8,regularized=True))
Ey2=mpf(32)**2/(31*30); print("c1",sqrt(Ey2))
def Eyp(p):
    r=mpf(1)
    for i in range(1,p+1): r*=mpf(32)/(32-i)
    return r
print("c2 p14",(64*Eyp(14))**(mpf(1)/14), "best", min(((64*Eyp(p))**(mpf(1)/p),p) for p in range(2,32)))
print("Emax32 p13",(32*Eyp(13))**(mpf(1)/13))
c1=sqrt(Ey2); c2=(64*Eyp(14))**(mpf(1)/14)
print("sqrtM2 coeffs",2+2*c1+4*c2, 2*c1+12*c2)
print("tail coef", sqrt(4.254e-8)*(2+2*c1+4*c2), sqrt(4.254e-8)*(2*c1+12*c2))
# true E max via simulation-free check: E max of 64 inverse chi2 - numeric integral
# Hermite
phi=lambda x: exp(-x*x/2)/sqrt(2*pi)
s=lambda x: x/(1+exp(-x))
He=lambda k,x: hermite(k,x/sqrt(2))*2**(-mpf(k)/2)
a2=[]
for k in range(24):
    I=quad(lambda x: s(x)*He(k,x)*phi(x),[-inf,-10,0,10,inf])
    a2.append(I**2/factorial(k))
for k in range(24): print(k, mp.nstr(a2[k],20))
Es2=quad(lambda x: s(x)**2*phi(x),[-inf,0,inf]); print("Esilu2",Es2)
for M in (12,16,24): print("t",M, Es2-sum(a2[:M]))
ds=lambda x: 1/(1+exp(-x))+x*exp(-x)/(1+exp(-x))**2
Eds2=quad(lambda x: ds(x)**2*phi(x),[-inf,0,inf]); print("Esilu'2",Eds2, "gamma(1)",Es2+Eds2)
gp=lambda c: sum((k+1)*a2[k]*c**k for k in range(24))
cs=findroot(gp,-0.09); print("c*",cs, "g(c*)", sum(a2[k]*cs**(k+1) for k in range(24)), "g'(-1)",gp(-1))
g2=lambda c: sum(k*(k+1)*a2[k]*c**(k-1) for k in range(1,24))
print("min g'' grid", min(g2(mpf(i)/50) for i in range(-50,51)))
L=log(mpf(2)/5e-8); print("L",L, 7*L/0.15*26+1, 7*L/0.15*56)
print("w coef", 8*(mpf(32)/31+(32*Eyp(13))**(mpf(1)/13)), 8*(mpf(32)/31+(32*Eyp(13))**(mpf(1)/13))*2**-23)
u=mpf(2)**-53; g65=65*u/(1-65*u); print("dC",64*g65/(1-g65))
