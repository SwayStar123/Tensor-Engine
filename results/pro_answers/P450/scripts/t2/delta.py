import sympy as sp
x,z=sp.symbols('x z',real=True)
t1,t2,t3=sp.Float('-1.849404724596502748085988',30),sp.Float('1.929012734475973211518769',30),sp.Rational(5,2)
phi1=(x-t1)*(x-t2)*(x-t3)
def E(expr,c):
    Y=c*x+sp.sqrt(1-c**2)*z
    P=sp.Poly(sp.expand(expr),x,z); mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
    return sp.N(sum(co*mom(i)*mom(j) for (i,j),co in P.terms()),15)
for c in (sp.Rational(0),sp.Rational(1,2),sp.Rational(9,10)):
    Y=c*x+sp.sqrt(1-c**2)*z
    gY=(Y**4-6*Y**2+3)+(Y**5-10*Y**3+15*Y)
    F=phi1*gY
    mean=E(F,c)
    dx=-E(x*sp.diff(phi1,x)*gY,c)
    y=sp.symbols('y'); gy=(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
    dy=-E(phi1*(Y*sp.diff(gy,y)).subs(y,Y),c)
    L=F+dx*(x**2-1)/2+dy*(Y**2-1)/2
    s2=E(L**2,c)
    na=E(phi1**2,c); nb=E(gY**2,c)
    s=sp.sqrt(s2/(na*nb))
    print(f"c={c}: E[F]={float(mean):.2e}  sd of sqrt(n)cos = {float(s):.3f}  predicted median |N| = {0.6745*float(s):.3f}")
