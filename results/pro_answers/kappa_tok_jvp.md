# tok.weight in the width limit by backward + JVP (dense Llama, arm (d) proxy)

Checkout 3f12b2d (decay 0.1, eps 1e-8, trace init law). Scripts and logs: `kappa_tok_jvp.d/`. Labels: P proved, N
numerical, H heuristic, C code reading. Units: tok lr eta = 1 (base lr 1, as `tp.kappa` steps), readout limit constant
omega = n sigma_o = sqrt(256/3) (nn.Linear's law at base width 256), eps 1e-8 at base width, nominal law
N(0, 1/(3 fan_in)) (the engine reads the trace draw's sample stds instead: ~0.3% per matrix at width 256).

## 1. The limit formula (P, given the hypotheses below)

Line theta(c) = theta0 (1 - c lam) + c u, u_v = -eta psi_eps(G_v), G_v = sum of the per-occurrence embedding gradients of
id v, psi_eps(g) = g / (|g| + eps) (Adam's first step). Per coincident id v (held and step share it), inject xi ~ N(0, I)
at every occurrence of v (held and step rows) and run the forward's tangent (JVP); Pi^v(p, q) = lim (1/n) z'_p . z'_q =
lim (1/n) tr(J_{p,v}^T J_{q,v}) (z the final norm's output). Then

    x_ac = eta omega sum_v h(e_v) [sum_{tau: y_tau = c} Pi^v(a, tau)] / sqrt(V'_v),
    V'_v = sum_{tau,tau'} ([y_tau = y_tau'] - 1/K) Pi^v(tau, tau'),   e_v = eps N / (sigma_o sqrt(V'_v)),
    h(e) = E[e / (|Z| + e)^2] = sqrt(2/pi) - 2e int_0^inf z phi(z) / (z + e) dz,
    a = mean_a sum_{c in C} (pi_c - 1/K) x_ac,   b = (1/K) mean_a [sum_c x_ac^2 - (sum_c x_ac)^2 / K]

(x_ac = fdot_ac less the common value of the classes outside C; `_Classes.gain` / `.curvature`; b_perp = 0).
Derivation: given the trunk, (d_i, G_i) are jointly Gaussian in the readout, so E[d_i psi(G_i)] = Cov E psi' (Stein,
exact at every width); per-coordinate Gram diagonals concentrate on Pi (TP Master Theorem: the JVP is a forward
program, psi_eps is Lipschitz with eps held); N cancels except in e. Hypotheses: Gaussian centred readout independent of
the trunk, seeds at r0 = 1/K - e_y (`KAPPA_LIMIT_READOUT`).

- **Exact given Pi (closed forms):** the readout integral, Adam's kink and eps (h by 1-D quadrature), class
  contractions, decay (below). P.
- **Backward Gram:** V'_v (the variance of G_v: step-step block). a needs only one more backward Gram: a =
  (eta omega / P) sum_v h_v / sqrt(V'_v) sum_tau (pi_{y_tau} - 1/K) sum_a Pi^v(a, tau) (held seeded 1 at every
  position against the step seeded pi_y - 1/K; per v, not on the summed tok gradient: T6 as narrowed). P.
- **JVP Gram:** b needs Pi^v(a, tau) per held output a (and class): one tangent per coincident id resolves every a. P.
- **The recursion** (`limit_tok.py`): augmented Gram [primal; tangent] through pre-norm blocks. RMSNorm and residual:
  closed form. SwiGLU: closed form by Stein to 2-D Gaussian moments of SiLU derivatives (40-node Gauss-Hermite;
  identical to 1e-15 at 64 nodes). Attention (QK-RMS-norm, RoPE, causal, GQA 4:1): values integrated in closed form,
  (A, A') per KV group by Monte Carlo with pathwise JVP (D-channel blocks: no closed form). MC error 0.1% on a, b per
  pattern at S = 4096 (two seeds: a 1.7781e-3 / 1.7798e-3). N.
- **Structure (P, dense):** Pi^v between two rows depends only on those two rows (marginal law), so B rows decompose into
  two-row problems; with uniform tokens nearly every coincidence is a "single pattern" (held position a', step position
  t). A 64-pattern library (stratified: 2 random t per a') serves B = 1 and B = 256. Checks: the step block depends on t
  only (median relative difference across a' 2e-4, `check_ss.log`); a two-coincidence replica equals the superposition of
  its singles to 0.08% (a), 0.45% (b) (`double.log`).

## 2. Decay and T1's exact zero

- **Limit (P):** off the event the held rows only shrink, fdot = W J(-lam x0) with J, x0 independent of W:
  Var = lam^2 omega^2 (|J x0|^2 / n) / n -> 0. Off-event a = b = 0 in the limit; on the event the decay term adds 0
  to a and to the Gauss-Newton b (fdot^T H fdot). T1's stratification E[X_inf] = P_c E[X_inf | event] survives because
  the readout init vanishes.
- **On-event loss curvature (N): b here is Gauss-Newton only; decay makes the full curvature negative.** The loss
  curvature adds g2 = sum_c (pi_c - 1/K) fddot_c (fddot = W z''; seeds r0 and `_Classes`' contraction, not the executed
  K-class loss): b_loss = b - g2. At lam = 0, E[g2] = 0 exactly (W -> -W flips psi and W, not z''[psi, psi]); the
  measured lam = 0 means are within 1.4 se of 0 but noisy (se 2.4e-4 to 5.2e-4), so only the paired difference is
  informative. The decay cross term -2 lam W z''[psi, theta0] is even in W and survives. `decay_curvature.py`, check_ab's
  replica, lam 0 vs 0.1 on the same seeds, z'' by a central difference of the exact JVP at h = 1e-4
  (`decay_curvature_h.log`: h 1e-5 agrees to 1e-7 relative): paired g2 difference 5.6e-4 +- 1.4e-4, 6.2e-4 +- 0.9e-4,
  5.0e-4 +- 0.5e-4, 5.0e-4 +- 0.6e-4 at n = 128, 256, 512, 1024, flat in n; 1.46-1.67x the paired seeds' 2 lam a (the
  scale-invariant prediction; H: the gap is the pre-norm stream's lack of scale invariance) and 21x b_GN = 2.4e-5.
  So b_loss = -4.8e-4 at lam = 0.1: no quadratic optimum on this replica, and b / a is the Gauss-Newton kappa. The
  paired difference is the term #463's engine now adds to b, r0^T (fddot - fddot_0) (86b055d); this report predates it.
- **Finite width (P + N):** E[a | trunk] = 0 exactly and E[b_halves | trunk] = 0 exactly off the event (centred
  Gaussian readout, disjoint halves); per replica they are not 0. `decay_check.log` (off-event, K = 50304, 120-400
  seeds): a, a_exec, b_exec, b_half means all 0 within se (a's per-seed sd ~1.4e-3 at n = 256: as large as the on-event
  mean at B = 1); b_full = 6.4e-5 / n (n b_full 6.44e-5, 6.43e-5, 6.32e-5 at n = 128, 256, 512): an O(1/n) leak in the
  full square. So T1 (exact zero at every width) is **refuted per replica** under decay, **holds in expectation** for a
  and the halves' b, and holds exactly in the limit.
- **Engine (N, new finding):** with decay the engine's off-event replica is no longer round-off: a = -2.3e-4, -1.1e-4,
  +3.2e-5, -2.2e-4, -3.5e-4 at V = 24, 32, 48, 64, 128 (seed 4, K = 512), not shrinking with V; without decay
  -4.5e-14 (`offevent_engine.py`). Particle noise of order 3% of the on-event mean per replica (H: in-sample Z-dot
  regressions of the decayed held columns); its mean over replicas was not measured. The vacuous pilot no longer
  fires on such replicas (the logits now move).

## 3. Validation

| check | result | label |
|---|---|---|
| Limit Grams vs materialised network (pattern held 15 = step 3) | n = 512 (64 seeds), 1024 (48): entry rms z 0.99-1.15, max |z| <= 4.5; tangent HS sum 1.6253 vs 1.6264 +- 0.028, 1.6356 +- 0.021 (`check_grams_*`) | N |
| Readout integrated exactly at finite width, E_W[a | trunk] | 1.690e-3 (n 256), 1.753e-3 +- 1.2% (512), 1.768e-3 +- 1.4% (1024) vs limit 1.778e-3: -5.0%, -1.4%, -0.6%, O(1/n); b of the mean 2.269e-5, 2.371e-5, 2.367e-5 +- 0.3% vs 2.389e-5 (`check_ab_cond*`) | N |
| Sampled readout, actual Adam step + JVP, n = 512 | b_half 2.363e-5 +- 2.3% vs 2.389e-5; a 2.04e-3 +- 13% (decay changes a by 2%, paired) | N |
| Engine `first_steps` rows, tiny dense (head dim 8, K = 512, B = 1, 10 replicas, 2V = 128) vs the limit at the engine's base stds | paired engine - limit: a -0.2% +- 6.6%, b +0.2% +- 1.0%; kappa 0.1815 (limit) vs 0.1823 (engine 2V); per replica b within 1-5% (`cmp_engine_0.1.log`). The engine's own 1/V extrapolation amplifies its a noise (+20% +- 48%). | N |

Engine notes (C/N): at V = 16 tok.weight refuses (wk/wv bases saturate); at V = 64 `first_steps` returns Undetermined
(stencil reach rho 0.67 > sqrt(3/7)); V = 128 needs ~5 GB.

## 4. Results (dense proxy: width 256 base, depth 4, head dim 64, K = 50304, P = 32, uniform tokens, Zipf targets)

**B = 1 x 32** (`strata_b1.log`, `other_*.log`): P(event) = 0.0201506 (exact), clean single coincidence 0.971719 of it.

| stratum | weight in event | E[a] | E[b] |
|---|---|---|---|
| clean single (library, 64/1024 patterns, 200 target draws each) | 0.9717 | 3.590e-3 +- 3.4% | 2.874e-5 +- 1.6% |
| other (60 sampled replicas, direct recursions) | 0.0283 | 5.10e-3 +- 18% | 3.97e-5 +- 4.8% |
| event | 1 | 3.632e-3 +- 3.4% | 2.905e-5 +- 1.6% |

kappa = E[b]/E[a] = 7.996e-3 +- 3.5% (P_c cancels; unconditional E[a] 7.32e-5, E[b] 5.85e-7). Errors: pattern
sampling (dominant), target MC; recursion MC ~0.1%.

**B = 256 x 32** (4000 replicas from the library, `strata_b256.log`): E[a] = 0.01750, E[b] = 1.373e-4,
kappa = 7.848e-3 (replica se 1.3% / 0.7%; plus the library's pattern-sampling error, ~3.4% / 1.6%, shared with B = 1, so
kappa_256 / kappa_1 = 0.981 is tighter). 4.79 coincident held positions per replica (15% of held ids; P(no coincidence)
0.0075); a and b grow linearly in the count m (b(m) ~ 2.87e-5 m: cross terms between ids negligible); per-m table in the
log. Approximations: cross-row step blocks of an id in several rows (8% of coincidences) dropped; at their Cauchy-Schwarz
bound E[a], E[b] move -0.41%, -0.30% (H as a bound: the negative side can make V' < 0, not run); 8 of 19171 coincident
ids with a repeat superposed.

**Token law.** The 68% figure holds under Zipf tokens (P(held id in step) 0.677 at 8192 positions, checked); the arm (d)
probe (`DataLaw.zipf`) has uniform tokens: 0.150. Results above are for the probe's law.

## 5. Open, and cost

- Zipf tokens at 256 x 32: not run. Frequent ids sit in every row, so each id needs two-row problems for ~33k row pairs
  with many shared ids (~10 s each at 2 threads): ~4 CPU-days per replica. Needs a structural reduction (open).
- Hybrids (GDN/KDA): the recursion is pluggable per mixer (per-head MC with pathwise JVP), but values enter nonlinearly
  (silu, output RMSNorm) and the cross-row common mode is nonzero: not implemented.
- The engine's decay-induced off-event noise (section 2): mean not measured.
- Limit as theorem: per-coordinate concentration and the Master Theorem for this program (fixed-D QK-norm) are H.
- Cost: library 64 patterns x 8-11 s (S = 2048, 2 threads) ~10 min; all 1024 patterns ~3 h (removes the dominant pattern
  error); B = 256 assembly 4000 replicas in seconds; B = 1 other stratum 60 replicas ~6 min.
