# Referee: check the stated Fourier transform of SiLU'' (even): int SiLU''(x) cos(w x) dx = pi^2 w^2 cosh(pi w)/sinh^2(pi w).
import mpmath as mp
mp.mp.dps = 25
s = lambda x: 1/(1+mp.e**(-x))
d2 = lambda x: mp.diff(lambda y: y*s(y), x, 2)
for w in [0.5, 1.0, 2.0]:
    lhs = mp.quadosc(lambda x: 2*d2(x)*mp.cos(w*x), [0, mp.inf], omega=w)
    rhs = mp.pi**2*w**2*mp.cosh(mp.pi*w)/mp.sinh(mp.pi*w)**2
    print(w, mp.nstr(lhs, 12), mp.nstr(rhs, 12))
print("even check:", mp.nstr(d2(1.3) - d2(-1.3), 5))
