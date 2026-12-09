import sympy as sp
x,y,z,c,sx,sy=sp.symbols('x y z c s_x s_y',real=True)
He=lambda m,t: sp.hermite_prob(m,t)
def gauss_E(expr, X, Y, cc):
    # E over (X,Y) standard bivariate normal corr cc: X=x, Y=cc*x+sqrt(1-cc^2)*z, x,z iid N(0,1); use moments
    e=sp.expand(expr.subs(Y, cc*x+sp.sqrt(1-cc**2)*z))
    P=sp.Poly(e,x,z)
    mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
    return sp.simplify(sum(coef*mom(i)*mom(j) for (i,j),coef in P.terms()))
f=1+x; g=He(2,y)+He(3,y)
print("CX1  E[f(X)g(Y)] =", gauss_E(f*g,x,y,c))
print("CX1  E[F^3]      =", sp.factor(gauss_E((f*g)**3,x,y,c)))
print("CX1  E[F^2]      =", sp.factor(gauss_E((f*g)**2,x,y,c)))
# U-flip CLT variance: L = X He3(Y) - 3c He2(Y)
print("Uflip V/4 =", sp.expand(gauss_E((x*He(3,y)-3*c*He(2,y))**2,x,y,c)))
# CX0: H = X+Y+XY with independent X~N(0,sx^2),Y~N(0,sy^2)
X=sx*x; Y=sy*z
H=X+Y+X*Y
def E_ind(e):
    P=sp.Poly(sp.expand(e),x,z); mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
    return sp.factor(sum(coef*mom(i)*mom(j) for (i,j),coef in P.terms()))
print("CX0 E[H]=",E_ind(H)," E[H^3]=",E_ind(H**3))
