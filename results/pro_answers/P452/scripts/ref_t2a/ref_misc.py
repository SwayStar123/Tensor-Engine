"""Referee check 5 (deterministic): (a) Prop A.2 unit Euler on E2-no-forcing (x1'=x2^2, x2'=x1, d=(2,2), s=2/3):
T_Euler/n^s against the ODE constant; the rescaled discrete min L_k = min_j eta_j^(1/alpha_j) at the start of the
blow-up phase and the number of steps the discrete blow-up lemma allows. (b) H1 as literally written (negative c off
the dual support) breaks the upper bound. (c) A >= 0 is needed for the lower bound: x1'=n^-2 x2^-1, x2'=n^-5 x2, d=(1,1)."""
import math

# (a)
alpha = (3.0, 2.0)
for n in (1e3, 1e6, 1e9):
    x1, x2, k, tau = n ** -2, n ** -2, 0, n ** (2 / 3)
    while max(x1, x2) < 0.5:
        x1, x2 = x1 + x2 * x2, x2 + x1
        k += 1
    print(f"(a) n={n:.0e}: Euler T/n^(2/3) = {k / tau:.4f}  (ODE constant 3.2102)")
# discrete blow-up lemma bound from u0 = 2 (rescaled time) on: steps <= 2 tau/(kappa' L_k0) + O(1)
n = 1e9
tau = n ** (2 / 3)
x1, x2 = n ** -2, n ** -2
k0 = int(2 * tau)
for _ in range(k0):
    x1, x2 = x1 + x2 * x2, x2 + x1
L = min((tau ** alpha[0] * x1) ** (1 / alpha[0]), (tau ** alpha[1] * x2) ** (1 / alpha[1]))
kap = 1.0 / (2 * max(alpha))
k = k0
while max(x1, x2) < 0.5:
    x1, x2 = x1 + x2 * x2, x2 + x1
    k += 1
print(f"(a) n=1e9: L at u0=2 is {L:.4f}; steps after u0: {k - k0} = {(k - k0) / tau:.4f} tau; lemma allows 2 tau/(kappa' L) = {2 / (kap * L):.2f} tau (+O(1))")

# (b) x' = 1*x^2 + (-1)*x^2 : pairs have equal (M, e), y = (1, 0) is a dual optimum supported on the c=1 pair; x' = 0
x = 1e-3 ** 1
for _ in range(10 ** 6):
    x = x + 1.0 * x * x - 1.0 * x * x
print(f"(b) H1 literal: x after 1e6 Euler steps = {x} (no onset; Thm A promises T <= C n ln n)")

# (c) exact: x2(t) = n^-1 exp(n^-5 t), x1(t) = n^-1 + n^-1 (1 - exp(-n^-5 t)) n^5  -> onset at t ~ (eps0 - 1/n) n
for n in (1e2, 1e3, 1e4):
    eps0 = 0.5
    # solve n^-1 + n^4 (1 - exp(-n^-5 t)) = eps0
    t = -n ** 5 * math.log1p(-(eps0 - 1 / n) / n ** 4)
    print(f"(c) n={n:.0e}: T = {t:.6g}, T/n = {t / n:.6f}; the LP with A_12=-1 gives sigma*=2 (delta=0), i.e. T >= c n^2: false")
