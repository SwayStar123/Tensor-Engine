import sympy as sp
x,z,y=sp.symbols('x z y',real=True)
t1,t2,t3=sp.Float('-1.849404724596502748085988',30),sp.Float('1.929012734475973211518769',30),sp.Rational(5,2)
f=(x-t1)*(x-t2)*(x-t3); gy=(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
def E(expr,c):
    P=sp.Poly(sp.expand(expr.subs(y,c*x+sp.sqrt(1-c**2)*z)),x,z)
    return sp.N(sum(co*mom(i)*mom(j) for (i,j),co in P.terms()),12)
for c in (sp.Rational(-1,2),sp.Rational(0),sp.Rational(1,2),sp.Rational(9,10)):
    F=f*gy
    Fe=(F+F.subs({x:-x,y:-y},simultaneous=True))/2      # even part under global flip
    # delta-method linearisation of the U-flip sum (RMSNorm): Fe + dx (x^2-1)/2 + dy (y^2-1)/2
    dx=-E(x*sp.diff(Fe,x),c); dy=-E(y*sp.diff(Fe,y),c)
    L=2*(Fe+dx*(x**2-1)/2+dy*(y**2-1)/2)
    print(f"c={c}: E[F]={float(E(F,c)):+.1e}  E[F^3]={float(E(F**3,c)):.4e}  limit Var of sqrt(n)(T+T∘flip) = {float(E(L**2,c)):.4e}")
