# Referee verdict: exact zeros / strata / Prop T / F3 / Theorem Z (arm (d) kappa), master 36fae2e

Scripts + logs: results/pro_answers/kappa_limit_direct_referee.d/strata/{strata,targets,bounds,gram,gdn_cross,gdn_ablate,f3,f3w}.{py,log}

## Scope finding (code reading)
Probe layout (`kappa.probe`, `_stepped`, `executed`): at batch B, B step rows and B independent held rows, P = seq positions
each, run as one joint forward; a held row's logits move under a tok.weight-only step iff that row holds a step id.
The arm (d) demo (`experiments/demos/kappa_ratios.py` -> `tests/test_demos_dryrun.tiny`) runs **B = batch_seqs = 4**,
P = 32, vocab **64** unless `--vocab 50304`. Every B=1 / K=50304 number below is correct arithmetic, but it is not the
setting the demo runs by default: at B=4, P_c = 0.27798 and E D = 98.6678, E sum_C pi = 0.313622, centre 0.998019. At K=64, E D = 18.024,
centre 0.70275, and F3's b0 bound (512/pi)/K ~ 2.5 is vacuous.

| Claim | Verdict | Evidence |
|---|---|---|
| 1 tok.weight exact zero (id-disjoint held row => a=b=0, E[X]=P_c E[X given the event]) | SURVIVES (code reading): Adam with eps>0, no decay, zero-gradient rows get exactly 0 update; untied readout; attention/delta scans act within a row. At B>1 the event is per held row | llama.py, kappa.py:472 |
| 2 P_c = 0.020150641; 1-exp(-1024B^2/K) first order | SURVIVES (proved, exact rationals): 0.0201506410578 | strata.log |
| Prop S strata table (P(j), P(j and c), shares, tails, j=0..4) | SURVIVES (exact): every entry reproduced to the digits shown | strata.log |
| 4 j=1 stratum = 1024 clean single coincidences, each 1.912183e-5 | SURVIVES (exact): P(j=1 and c)/p1 = 1024 exactly, p1 = 1.9121831e-5 | strata.log |
| B table (B=1,2,4,16,256) | SURVIVES (exact/mp50): 0.0204/0.0202/6.4e-4; 0.0814/0.0782/1.27e-3; 0.326/0.278/2.54e-3; 5.21/0.99454/0.0101; 1334/1/0.150 | strata.log |
| 5 E sum_C pi = 0.192758, E D = 28.2139 (Zipf `DataLaw.zipf`, 32 step targets, K=50304) | SURVIVES (numerical, mp40): 0.192757553, 28.213916680. B=1 only | targets.log |
| Prop T identity (a_out depends on targets only through I_c) | SURVIVES (code reading + Gaussian sign identity): `_Classes.gain` = mean_a sum_c (pi_c-1/K)(fdot_ac - alpha_a); out.weight alone + entrywise Adam => row c of the update depends only on row c of G, so only on I_c; classes outside C give f(empty)=0 (rho scale-invariant) | kappa.py:299-323 |
| Prop T omega_m C(32,m), m=1..10, sum 0.192197; 528 and 41448 term counts | SURVIVES (numerical): all ten values to the digits shown; sum 0.192197 = E sum_C (pi-1/K) | targets.log |
| a-priori bound abs(E a_out) <= 0.3085 | NARROWED: valid but loose; derived bound 2 sqrt(2/pi) E sum_C abs(pi_c-1/K) = 0.30697 (0.3085 appears to be 1.6 x 0.1928 rounded) | bounds.log |
| K b_out <= 71.85 | SURVIVES: (8/pi) E D = 71.846 from abs(x_ac) <= 2 sqrt(2/pi) and K b <= sum_C x^2 | bounds.log |
| F3 centre 0.99941925 = (K-1-E D)/K | SURVIVES (arithmetic) | targets.log |
| F3 decomposition b = eta^2 ((K-1-D)/K) mean K~_aa + b0, abs(b0) <= 3.25e-3 eta^2 | NARROWED: plausible and consistent with an executed check (finite dense Llama, Gaussian readout v n = 1, H0, sign step on the final norm gain): E_W[b] - main between +9e-5 and +1.3e-3 (positive in 12 of 12 trunks) (16 readout draws, se ~3e-4) at w = 256, 1024, 2048, id-disjoint and shared-id trunks, inside the bound. Holds only at K=50304 and only when v n is the main term's unit; at the demo's default K=64 the bound is vacuous. A heuristic concern is unresolved: in a coincidence replica the coherent C-class part should grow like n/K relative to the rest, so "at every w and in the limit" is UNVERIFIED in the limit (no growth seen up to w=2048) | f3.log, f3w.log |
| F3 corollary B_g/B_h = 1 +- 0.65% | NARROWED: needs K~_aa ~ 1 on both models (true for eps-free RMSNorm final norm: measured 1.000000), the same D law and the same readout normalisation; B=1, K=50304 only | f3.log |
| 3 Theorem Z (dense: id-disjoint rows => held x step block of every limit Gram = 0) | SURVIVES (heuristic proof + numerical): the final-norm cross block RMS goes 0.124, 0.061, 0.032, 0.022 at w = 64, 256, 1024, 2048 (n^-1/2). One shared id leaves the entry width-flat (0.94-0.95 at emb std 1; 0.44-0.54 at 0.3). Argument: rows independent GPs; SwiGLU's silu(u1)u3 is centred (u1, u3 from different matrices); attention's v is centred and independent of the softmax | gram_dense_emb1.log, gram_dense_emb0.3.log |
| Hybrid exception (delta mixers: nonzero cross-row kernel; "+0.016 at Sigma=I") | Existence SURVIVES (numerical); value UNVERIFIED. GDN mixer cross-row mean is width-flat: 0.00423 +- 0.00036 at w 512, 0.00368 +- 0.00016 at w 2048 (cross/diag ~0.0126, under N(0,1/fan_in) init); attention control is 0 +- se. Mechanism (ablation): non-centred silu(v) carried through the delta rule (strongly attenuated by the erase) times the non-centred sigmoid gate; centring either one removes it (-3e-5 +- 1.5e-4, 3e-5 +- 3e-5). The 0.016 depends on the master law's init, which I did not reproduce | gdn_cross.log, gdn_ablate.log |
