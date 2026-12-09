import sympy as sp
u1,u2,u3=sp.symbols('u1 u2 u3',real=True)
def check(cxy,cxw,cyw):
    C=sp.Matrix([[1,cxy,cxw],[cxy,1,cyw],[cxw,cyw,1]]); L=C.cholesky(hermitian=False)
    X,Y,W=list(L*sp.Matrix([u1,u2,u3]))
    He4=X**4-6*X**2+3
    mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
    def E(e):
        P=sp.Poly(sp.expand(e),u1,u2,u3); return sp.nsimplify(sum(co*mom(i)*mom(j)*mom(k) for (i,j,k),co in P.terms()))
    F=He4*Y*W
    print((cxy,cxw,cyw),"E[He4(X)YW] =",sp.simplify(E(F)),"  E[He2(X)YW] =",sp.simplify(E((X**2-1)*Y*W)),"(=2cxy*cxw)", "  E[F^3] =",sp.N(E(F**3),8))
check(sp.Rational(1,2),sp.Rational(1,3),sp.Rational(1,4))
check(sp.Rational(-2,5),sp.Rational(1,5),sp.Rational(3,5))
