import sympy as sp
# radial (O(N)) projection of F at fixed covariance vanishes iff E[homogeneous part of degree 2m] = 0 for all m
z1,z2,z3,c=sp.symbols('z1 z2 z3 c',real=True)
mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
def Eparts(F,vars_):
    P=sp.Poly(sp.expand(F),*vars_); out={}
    for mon,co in P.terms():
        deg=sum(mon); v=co
        for k in mon: v*=mom(k)
        out[deg]=sp.simplify(out.get(deg,0)+v)
    return {k:sp.factor(v) for k,v in sorted(out.items())}
X=z1; Y=c*z1+sp.sqrt(1-c**2)*z2
F=(1+X)*((Y**2-1)+(Y**3-3*Y))
print("poly twin homogeneous-part means:",Eparts(F,[z1,z2]))
# CX3 at (1/2,1/3,1/4)
C=sp.Matrix([[1,sp.Rational(1,2),sp.Rational(1,3)],[sp.Rational(1,2),1,sp.Rational(1,4)],[sp.Rational(1,3),sp.Rational(1,4),1]])
L=C.cholesky(hermitian=False); Xv,Yv,Vv=list(L*sp.Matrix([z1,z2,z3]))
F3=(Xv**4-6*Xv**2+3)*Yv*Vv
print("CX3 homogeneous-part means:",Eparts(F3,[z1,z2,z3]))
