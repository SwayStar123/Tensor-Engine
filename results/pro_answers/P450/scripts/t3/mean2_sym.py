import sympy as sp
G,V,t,eW,ev,q,s,y,b = sp.symbols('G V t eta_W eta_v q s y beta', real=True)
psi = lambda z: z + b*z**2
dpsi = lambda z: 1 + 2*b*z
def E(expr):
    p = sp.Poly(sp.expand(expr), G, V)
    tot = 0
    for (i,j),c in p.terms():
        mG = 0 if i%2 else s**i*sp.factorial2(i-1) if i>0 else 1
        mV = 0 if j%2 else sp.factorial2(j-1) if j>0 else 1
        tot += c*mG*mV
    return sp.expand(tot)
chi0 = -y
h1 = G - eW*q*chi0*dpsi(G)*V; v1 = V - ev*chi0*psi(G)
f1 = E(v1*psi(h1)); chi1 = f1 - y
h2 = h1 - eW*q*chi1*dpsi(h1)*v1
m1 = E(h1); m2 = sp.factor(E(h2))
print('m1 =', m1)
print('m2 =', m2)
print('t^2 coeff (eta_W=eta_v=t):', sp.factor(sp.expand(m2.subs({eW:t, ev:t})).coeff(t,2)))
# step 3 (theta_3) t^2 coefficient, eta_W = eta_v = t
def run(K):
    h, v = G, V
    chi = -y
    ms = []
    for k in range(K):
        ms.append(E(h))
        f = E(v*psi(h)); chi = f - y
        h, v = h - eW*q*chi*dpsi(h)*v, v - ev*chi*psi(h)
    ms.append(E(h))
    return ms
ms = run(3)
for k,m in enumerate(ms):
    ser = sp.series(m.subs({eW:t, ev:t}), t, 0, 3).removeO()
    print(f'm_{k}: t^2 coeff =', sp.factor(ser.coeff(t,2)), ' t^1 coeff =', ser.coeff(t,1))
