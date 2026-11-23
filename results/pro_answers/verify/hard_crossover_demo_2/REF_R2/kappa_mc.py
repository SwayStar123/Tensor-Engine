"""Referee: P2 kappa^2 = 1 - psi(c), c^2 = (1-sigma) b/(sigma tau), by a sign-step MC on a synthetic Gram with a mean."""
import numpy as np
from scipy.special import erfcx
psi = lambda c: c*np.sqrt(np.pi/2)*erfcx(c/np.sqrt(2))
c1 = np.sqrt(2/np.pi)
def run(sigma, gamma, P=512, f=2048, rows=256, seed=0, bulk_aniso=False):
    r = np.random.default_rng(seed)
    m = r.standard_normal(f)*np.sqrt(sigma)                 # fixed mean input, rms sqrt(sigma)
    xi = r.standard_normal((P, f))*np.sqrt(1-sigma)
    if bulk_aniso:                                          # anisotropic bulk: a few strong directions
        Q = r.standard_normal((f, 8)); xi = xi*0.5 + (r.standard_normal((P, 8)) @ Q.T)*np.sqrt(0.75*(1-sigma)/8)
    X = m + xi
    g = r.standard_normal(rows)                             # shared cotangent per row
    D = np.sqrt(gamma)*g[None, :] + np.sqrt(1-gamma)*r.standard_normal((P, rows))
    G = D.T @ X                                             # rows x f
    a = X.mean(0)
    sig_hat = a @ a / (X*X).sum(1).mean()
    tau = (D.sum(0)**2).sum()/(D*D).sum()
    Xc = X - a
    b = ((D.T @ Xc)**2).sum()/((D*D).sum()*(Xc*Xc).sum(1).mean())
    proj = np.sign(G) @ a / (c1*np.linalg.norm(a)*np.sqrt(f))      # = cos_i plus floor
    kap_meas = np.sqrt((proj**2).mean())
    floor = 1/(c1*np.sqrt(f))
    kap_coh = np.sqrt(max(kap_meas**2 - floor**2*np.mean(1-0), 0))  # crude floor removal
    cos = (G @ a)/(np.linalg.norm(G, axis=1)*np.linalg.norm(a))
    c = np.sqrt((1-sig_hat)*b/(sig_hat*tau))
    kap_form = np.sqrt(1-psi(c))
    z = D.sum(0); z = z/np.sqrt((z*z).mean())
    align = (z*proj).mean()/np.sqrt((proj**2).mean())        # output-space alignment of the write with the mean cotangent
    return sig_hat, tau, b, kap_meas, np.sqrt((cos**2).mean()), kap_form, floor, align
print("sigma gamma | sig_hat tau b | kappa_sign(meas) rms_cos(meas) kappa_formula floor | align(write, mean cot)")
for sigma, gamma in ((0.01, 0.0077), (0.094, 0.0077), (0.3, 0.0077), (0.5, 0.0077), (0.094, 0.05), (0.5, 0.2), (0.02, 0.0)):
    res = np.array([run(sigma, gamma, seed=s) for s in range(4)])
    mu, se = res.mean(0), res.std(0)/2
    print(f"{sigma:.3f} {gamma:.4f} | {mu[0]:.4f} {mu[1]:7.2f} {mu[2]:.2f} | {mu[3]:.3f}({se[3]:.3f}) {mu[4]:.3f}({se[4]:.3f}) {mu[5]:.3f} {mu[6]:.3f} | {mu[7]:.3f}")
print("anisotropic bulk:")
for sigma, gamma in ((0.094, 0.0077), (0.3, 0.0077)):
    res = np.array([run(sigma, gamma, seed=s, bulk_aniso=True) for s in range(4)])
    mu = res.mean(0)
    print(f"{sigma:.3f} {gamma:.4f} | {mu[0]:.4f} {mu[1]:7.2f} {mu[2]:.2f} | {mu[3]:.3f} {mu[4]:.3f} {mu[5]:.3f} {mu[6]:.3f} | {mu[7]:.3f}")
# alignment E[z cos]/sqrt(E cos^2) in the formula's own model, kappa -> 1 limit
zz = np.random.default_rng(1).standard_normal(2_000_000)
for c in (3.0, 1.0, 0.3, 0.03):
    cs = zz/np.sqrt(zz**2 + c*c)
    print(f"c={c}: kappa={np.sqrt((cs**2).mean()):.3f} (formula {np.sqrt(1-psi(c)):.3f})  E[z cos]={np.mean(zz*cs):.3f}  alignment={np.mean(zz*cs)/np.sqrt((cs**2).mean()):.3f}")
