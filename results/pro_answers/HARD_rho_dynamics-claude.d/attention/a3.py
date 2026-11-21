import numpy as np
from math import sqrt, pi
from mlp import ode
def lead(e1, e2): return (2 / pi ** 2) * (e1 * e1 + 2 * e1 * e2) + e2 * e2 / pi
def cubic(e1, e2): return lead(e1, e2) - (2 / pi ** 3) * e1 * e1 * (e1 + e2)
R = lambda e1, e2, A, **k: ode(sqrt(A), 1.0, 1.0, e1, e2, 1.0, m=400, **k)[0]
print("invariance: sigma=(1.2,1.3), eta=(.5,.7), c0=2, q0=1 ->", ode(2.0, 1.2, 1.3, .5, .7, 1.0, m=400)[0],
      " reduced (e1,e2,A)=", (.5 / 1.2, .7 / 1.3, 4 * 1.2 ** 2 * 1.3 ** 2), R(.5 / 1.2, .7 / 1.3, 4 * 1.2 ** 2 * 1.3 ** 2))
print("\nTable 1: rho_1(inf)(e1,e2,A), e_i = eta_i/sigma_i, A = c0^2 sigma1^2 sigma2^2/q0")
As = (0.0, 0.25, 1.0, 4.0, 16.0, 100.0)
print("  e1    e2   | " + "  ".join(f"A={A:<6g}" for A in As) + " | e^2 term  +e^3 term")
for e1, e2 in ((.05, .05), (.1, .1), (.2, .2), (.4, .4), (.4, 0.0), (0.0, .4), (.4167, .5385), (.8, .8), (1.6, 1.6), (3.2, 3.2)):
    print(f"  {e1:<5g} {e2:<5g}| " + "  ".join(f"{R(e1, e2, A):.5f} " for A in As) + f"| {lead(e1,e2):.5f}  {cubic(e1,e2):.5f}")
print("\nsmall-eta check, A=4: (rho - e^2 term)/e^3 -> -(2/pi^3)*2 = %.5f for e1=e2=e ; (rho - cubic)/e^4:" % (-(4 / pi ** 3)))
for e in (.2, .1, .05, .025):
    x = R(e, e, 4.0)
    print(f"  e={e}: {(x - lead(e, e)) / e ** 3:+.5f}   {(x - cubic(e, e)) / e ** 4:+.4f}   (A=0: {(R(e, e, 0.0) - cubic(e, e)) / e ** 4:+.4f})")
print("\nlarge eta. e2 -> inf at e1 = 0.4, A = 4: rho vs t/(1+t), t = e2^2/(4 pi):")
for e2 in (2, 8, 32, 128):
    t = e2 * e2 / (4 * pi)
    print(f"  e2={e2}: {R(.4, e2, 4.0):.5f}  {t / (1 + t):.5f}")
print("e1 -> inf at e2 = 0 (only W1 trained) and e2 = 0.4, A = 4 and A = 0.25:")
for e1 in (2, 8, 32, 128, 512):
    print(f"  e1={e1}: e2=0: A=4 {R(e1, 0.0, 4.0):.5f} A=.25 {R(e1, 0.0, .25):.5f} A=0 {R(e1, 0.0, 0.0):.5f};  e2=.4: A=4 {R(e1, .4, 4.0):.5f}   [1/(1+2pi) = {1/(1+2*pi):.5f}]")
print("e1 = e2 = e -> inf, A = 4:", [round(R(e, e, 4.0), 5) for e in (4, 16, 64, 256)])
print("\nTable 2: probe != train, rho0 = cos(probe, train input); (e1,e2)=(.4167,.5385)")
for A in (0.25, 4.0, 8.2):
    print(f"  A={A}: " + "  ".join(f"rho0={r0}: {R(.4167, .5385, A, rho0=r0):.5f}" for r0 in (1.0, .9, .5, .2, 0.0)),
          f"  closed form at rho0=0: {(.5385**2/(4*pi))/(1+.5385**2/(4*pi)):.5f}")
print("\nTable 3: trained embedding, sign step eta_E per coordinate (q0=1), (e1,e2,A)=(.4167,.5385,8.2):")
print("  " + "  ".join(f"eta_E={eE}: {R(.4167, .5385, 8.2, eE=eE):.5f}" for eE in (0.0, .1, .3, 1.0, 3.0)))
