# Independent check of Theorem 1's scalar constants (mpmath, 40 digits)
import mpmath as mp
mp.mp.dps = 40
K = 50304
Ey = lambda p: mp.mpf(32)**p*mp.gamma(32-p)/mp.gamma(32)          # E (64/chi2_64)^p
# --- (iv) ||Z||_14 from (*) : Z <= 2rho + rho(1+rho)*1/2*sum_h p_u p_v + 4 rho(1+3rho) R*^2
c1 = Ey(14)**(mp.mpf(1)/14)            # ||p_u p_v||_14 <= (E y^14)^(1/14)
c2 = (64*Ey(14))**(mp.mpf(1)/14)       # ||max_64 y||_14
lin, quad = 2 + 2*c1 + 4*c2, 2*c1 + 12*c2
print("||Z||_14 <= %.6f rho + %.6f rho^2   (claim 11.779, 24.039); c1=%.6f c2=%.6f" % (lin, quad, c1, c2))
# sanity: same recipe at p=2 reproduces gap 1's sqrt(M2)
d1 = Ey(2)**(mp.mpf(1)/2); d2 = (64*Ey(14))**(mp.mpf(1)/14)
print("gap1 sqrt(M2) recompute: %.5f rho + %.5f rho^2 (11.229, 23.489)" % (2+2*d1+4*d2, 2*d1+12*d2))
Pchi = mp.gammainc(32, 0, 8, regularized=True)
PG = 320*Pchi
print("P(chi2_64<16)=%.6e  P(Gc)<=%.6e  P(Gc)^(6/7)=%.6e (claim 4.81e-7)" % (Pchi, PG, PG**(mp.mpf(6)/7)))
print("  E[Z^2 1_Gc] <= (%.4e rho + %.4e rho^2)^2 ; compare Cauchy-Schwarz alt needs ||Z||_4: not used" % (lin*mp.sqrt(PG**(mp.mpf(6)/7)), quad*mp.sqrt(PG**(mp.mpf(6)/7))))
# Holder optimisation check: E[Z^2 1_Gc] <= ||Z||_{2q}^2 P^(1-1/q); at q=7 the exponent 6/7
# --- c_32
f = lambda p: (32*Ey(p))**(1/p)
pstar = mp.findroot(lambda p: mp.diff(f, p), 12.5)
print("c_32 = min_p (32 E y^p)^(1/p) = %.7f at p = %.4f  (claim 1.68961 at 12.56); f(12.56)=%.7f f(12.5)=%.7f" % (f(pstar), pstar, f(mp.mpf('12.56')), f(mp.mpf('12.5'))))
# --- Zipf sums
H = mp.fsum(mp.mpf(1)/c for c in range(1, K+1))
pis = [mp.mpf(1)/(c*H) for c in range(1, K+1)]
incl = [1-(1-p)**32 for p in pis]
Eabs = mp.fsum(abs(p-mp.mpf(1)/K)*q for p, q in zip(pis, incl))
Epi = mp.fsum(p*q for p, q in zip(pis, incl))
ED = mp.fsum(incl)
print("E sum_C |pi-1/K| = %.8f (claim 0.19237); E sum_C pi = %.9f; E D = %.9f" % (Eabs, Epi, ED))
Ba = 2*mp.sqrt(2/mp.pi)*Eabs
KBb = 8/mp.pi*ED
Bn = 16*(2/mp.pi)*(1-mp.mpf(32)/K)**-0.5*Eabs
print("B a_out = %.6f (0.30697); K B b_out = %.5f (71.846); B a_norm = %.6f eta (1.9601)" % (Ba, KBb, Bn))
tails = [2.828e-2, 4.016e-4, 3.772e-6, 2.618e-8]
for nm, B, c in (("a_out", Ba, 9.8e-4), ("Kb_out", KBb, 8.85e-3), ("a_norm", Bn, 1.36e-3)):
    print(nm, "tail/centre J*=1..4:", ["%.3g" % (B*t/c) for t in tails])
# omega_m C(32,m) and the m>=5 mass
om = [mp.fsum((p-mp.mpf(1)/K)*p**m*(1-p)**(32-m) for p in pis)*mp.binomial(32, m) for m in range(1, 33)]
print("omega_m C(32,m), m=1..6:", ["%.5f" % x for x in om[:6]], " sum m>=5 = %.5f, sum |.| m>=5 = %.5f" % (mp.fsum(om[4:]), mp.fsum(abs(x) for x in om[4:])))
# --- F3 limit bound
print("F3: (512/pi)/((1-32/K)K) = %.5e (claim <= 3.25e-3); E(K-1-D)/K = %.8f" % (512/mp.pi/((1-mp.mpf(32)/K)*K), (K-1-ED)/K))
# --- Adam eps constants
print("r_c coeff sqrt(pi/2)*32/sqrt(1-64/K) = %.4f (40.13); r_R coeff sqrt(pi/2)*32K/sqrt(32) = %.5e (3.566e5)" % (mp.sqrt(mp.pi/2)*32/mp.sqrt(1-mp.mpf(64)/K), mp.sqrt(mp.pi/2)*32*K/mp.sqrt(32)))
print("r_R at 1^T K 1 = 207.97, eps=1e-8: %.4e (1.40e-3)" % (mp.sqrt(mp.pi/2)*1e-8*32*K/mp.sqrt(207.97)))
