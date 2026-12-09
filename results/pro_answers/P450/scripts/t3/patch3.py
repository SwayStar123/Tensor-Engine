p='/tmp/claude-0/s/454921412071/scratchpad/p450/T3.md'; s=open(p).read()
a=s.index("### Proposition 3.1 (init, exact) — PROVED"); b=s.index("Value sum, uniform attention (H_unif)")
new='''### Proposition 3.1 (init) — PROVED for layer 1; deeper layers conditional
Layered MLP at init, h_u = Wx_u with x_u = φ(g_u) the previous layer's features, P = n^c, any c > 0. W is independent
of x̄ = P⁻¹Σ_ux_u, so exactly rms(h̄)² = σ²·(‖x̄‖²/n)·χ²_n/n, and
P‖x̄‖²/n = Q_n := P⁻¹Σ_{u,u′}K_n(ξ_u, ξ_{u′}) (K_n the empirical feature kernel) = D_n + O_n, with diagonal part
D_n = P⁻¹Σ_uK_n(ξ_u,ξ_u) and off-diagonal part O_n = P⁻¹Σ_{u≠u′}K_n(ξ_u,ξ_{u′}).
Let μ(g) := E_ξφ(g(ξ)) for the limit GP g, M := E_g μ(g)² = E_{ξ,ξ′}K(ξ,ξ′) ≥ 0, V̄ := E_ξK(ξ,ξ) − M... (for μ ≡ 0,
V̄ = E_ξK(ξ,ξ)), and λ_k ≥ 0 the eigenvalues of K on L²(ν), Σ_kλ_k = E_ξK(ξ,ξ). Assume E φ⁴ < ∞.

**Layer 1** (x_u = φ(Uξ_u), rows U_i iid, K_n(ξ,ξ′) = n⁻¹Σ_iφ(U_i·ξ)φ(U_i·ξ′)):
- **M > 0 ⇒ rms(h̄)² → σ²M a.s.: γ = 1.** (‖x̄‖²/n = n⁻¹Σ_iμ̂_P(U_i)², μ̂_P(w) = P⁻¹Σ_uφ(w·ξ_u), and
  E_wμ̂_P(w)² = M + O_P(P^{−½}) + O(P⁻¹).)
- **μ ≡ 0 exactly at every n** (e.g. odd φ, no bias, ν symmetric: E_ξφ(U_i·ξ) = 0 for every row) **⇒
  P·rms(h̄)²/σ² → Σ_kλ_kZ_k² in law** (Z_k iid N(0,1)), a.s. positive when K ≢ 0 and tight, so
  **γ = ½ in probability** for every c > 0. *(Corrects v1, which claimed rms(h̄)² = σ²(V̄/P)(1 + o_P(1)): false,
  because O_n has the same order as D_n.)*
  *Proof.* Condition on U. Then K_n is degenerate: ∫K_n(ξ,ξ′)ν(dξ′) = n⁻¹Σ_iφ(U_i·ξ)E_ξ′φ(U_i·ξ′) = 0; likewise K. For
  degenerate kernels E[(O_n − O_K)² | U] = 2(P−1)P⁻¹‖K_n − K‖²_{L²(ν⊗ν)}, and ‖K_n − K‖_{L²(ν⊗ν)} → 0 a.s. by the SLLN
  in the separable Hilbert space L²(ν⊗ν) (summands k_{U_i}(ξ,ξ′) = φ(U_i·ξ)φ(U_i·ξ′), E‖k_U‖ = E φ² < ∞).
  Also E[|D_n − D_K| | U] ≤ ‖K_n − K‖_{L¹(diag)} → 0 a.s. (SLLN in L¹(ν)), D_K → Σλ_k a.s. (SLLN over u), and
  O_K → Σλ_k(Z_k² − 1) in law (the classical limit of degenerate U-statistics, E K² < ∞ from E φ⁴ < ∞). Hence
  Q_n → Σλ_kZ_k² in law, and χ²_n/n → 1. The limit is > 0 a.s. iff some λ_k > 0. ∎
  Example: ν = uniform on {±1} (d = 1) makes K rank one and the limit λ₁χ²₁, so the relative fluctuation does not
  shrink. Referee's numbers (d = 2, ν = N(0,I), tanh): P‖x̄‖²/(nV̄) has mean 0.87, sd 0.58 at n = P = 1000, and mean
  1.16, sd 1.20 at n = P = 4000.
- M = 0 iff μ = 0 a.e. (Hermite expansion: M = Σ_k E_{ξξ′}[c_k(ξ)c_k(ξ′)K(ξ,ξ′)^k]/k!, each term ≥ 0 by the Schur
  product theorem). At layer 1, M = 0 in the limit forces μ(w) = 0 for a.e. w, which is exactly the finite-n condition
  E_ξφ(U_i·ξ) = 0 for every row. **At layer 1 the dichotomy is therefore exact.**

**Deeper layers (conditional).** Given the earlier layers the neuron functions g_{·,i} are iid GPs with the empirical
kernel of the previous layer, so the same argument applies *assuming* uniform convergence of that kernel on supp ν
(e.g. ν compactly supported, φ Lipschitz). It gives γ = 1 if M > 0, and γ = ½ in probability if μ = 0 exactly at
every n (odd network without biases, symmetric ν). **Third case:** M = 0 in the limit but with an O(n^{−½}) finite-n
drift of the population mean (not an exact symmetry). There the dichotomy is not exact; see the crossover below.

Weight gradient applied to a vector, Gx = P⁻¹Σ_u χ_u dy_u K_n(ξ_u, ξ), at the first step: the same conditional-iid
argument. γ = 1 iff the population gradient E_ξ[χ(ξ)dy_i(ξ)K(ξ,ξ_test)] is nonzero in L²(i) (at init χ = −y: the
targets correlate with the features). If it vanishes exactly at every n (e.g. labels independent of ξ with zero mean),
P·rms(Gx)² converges in law to a degenerate-U-statistic limit Σλ′_kZ_k², a.s. positive when its kernel is ≢ 0, so
γ = ½ in probability (same proof, with kernel χ(ξ)χ(ξ′)dy(ξ)·dy(ξ′)K(ξ,ξ_test)K(ξ′,ξ_test)/n).
'''
s=s[:a]+new+s[b:]
s=s.replace("V̄ := E_ξK(ξ,ξ) − M... (for μ ≡ 0,\nV̄ = E_ξK(ξ,ξ)), and λ_k","V̄ := E_ξK(ξ,ξ) − M, and λ_k")
s=s.replace("If the limit coherent part vanishes but not by an exact finite-n symmetry, the finite-width population mean is\nO_P(n^{−½}) (CLT over width), so rms(S/P) ≍ max(P^{−½}, n^{−½})",
 "If the limit coherent part vanishes but not by an exact finite-n symmetry (deeper layers, or a trained program), the\nfinite-width population mean is O_P(n^{−½}) (CLT over width), so rms(S/P) ≍ max(P^{−½}, n^{−½})")
open(p,'w').write(s); print('ok')
