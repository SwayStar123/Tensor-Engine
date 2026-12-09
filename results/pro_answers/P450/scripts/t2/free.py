import sympy as sp
x,z,c,sx,sy=sp.symbols('x z c s_x s_y',positive=True)
X=sx*x; Y=sy*(c*x+sp.sqrt(1-c**2)*z)
He=lambda m,t: sp.hermite_prob(m,t)
P=sp.Poly(sp.expand((1+X)*(He(2,Y)+He(3,Y))),x,z); mom=lambda k: 0 if k%2 else sp.factorial2(k-1)
print(sp.factor(sum(co*mom(i)*mom(j) for (i,j),co in P.terms())))
