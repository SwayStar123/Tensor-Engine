# Independent verification (own code; scripts in this dir: t3.py, t1b.py, t1b_eta4.py, t2.py, t2b logic inline)
Slopes = log2/ln-log fits over widths (T3: 2^6..2^12, 10 seeds; attention: 2^6..2^11, 8 seeds; saddles 2^6..2^18), ± regression SE.

| # | claim | verdict | measured |
|---|---|---|---|
| 1 | Model B true G_M order 0,0,0 (aligned reading 0,-1/2,-1/2) | CONFIRMED | slopes -0.004±0.009, +0.048±0.035, -0.003±0.057 |
| 2 | Model C step-2 gradient +1/2 | CONFIRMED (finite-n slope slightly low) | step1 +0.009±0.003, step2 +0.458±0.017 (seed sd 0.09), step3 -0.034±0.061 |
| 3 | Model D critical lr: norm-grad -1 vs -1.5 | CONFIRMED | eta*alpha=1: rms x1 -0.504±0.008, dmain2 -0.978±0.014; eta*alpha=.5: 0.003, -1.480±0.008 |
| 4 | Muon quintic ||U||<=1.2024 eta all K | CONFIRMED | max_{sigma in (0,1]} p^(K): 1.202369 (K=1..7), 1.20237 (K=8-10, grid error); p(1.21)=0.977<1.21 so [0,1.21] invariant |
| 5 | L1 parity: raw alignment of dP slope -1/2 at step 1 (indep readout) | CONFIRMED | rho slope -0.52±0.02, dS -0.54±0.03 |
| 5b | broken by zero-init readout | INCONCLUSIVE | step-1 gradient identically 0 (not an alignment test); step 2 rho -0.06±0.02 but generic indep readout is also -0.12±0.04 (eta=1), -0.05 (eta=4); dS -0.22±0.05 vs -0.32/-0.16 |
| 5c | broken by tied embeddings | REFUTED in the one-layer attention model | tied R=E: step-1 rho -0.50±0.01, dS -0.50±0.03 (no break). Parity under W_O -> -W_O survives; L1's hypothesis is sufficient, not necessary |
| 6 | mean-blind CE1: bidir, frozen E, distinct ids: dS slope -1/2 for 7 steps with loss falling | CONFIRMED | dS -0.50,-0.50,-0.50,-0.50,-0.50,-0.49,-0.48 (±0.01); score change -0.54..-0.57; loss 3.47->2.10 (eta=1) |
| 6b | repeated ids / causal mask restore ~0 from step 2 | CONFIRMED at eta=4; slower at eta=1 | eta=4 dS steps2-4: repeated -0.07,-0.02,+0.10; causal -0.16,-0.07,+0.12 (CE1 stays -0.49,-0.48,-0.47). eta=1: repeated -0.26,-0.13,-0.06; causal -0.37,-0.26,-0.21 (crossover width ~eta^-2) |
| 7 | Adam step-1 score change slope ~0 vs SGD -1/2 | CONFIRMED (-0.09, not exactly 0) | Adam lr .02: -0.09±0.02 (step2 -0.08); SGD -0.49±0.02 |
| 8 | depth softmax one source: query gradient exactly 0 | CONFIRMED | |grad w| = 0 exactly, n=16,256,4096, w=0 and w!=0 (also equal values exactly 0; equal keys ~1e-17); generic 4 sources: ~0.1 |
| 9 | product saddle steps vs ln n slope = d/ln(1+c sqrt(eta_u eta_v)) | CONFIRMED to 1-2% (systematically slightly below) | fractional-crossing fit (n 2^6..2^18): (.5,.5,c1) .608±.003 vs .617; (.8,.2) .735±.002 vs .743; (.1,.1) 2.58±.015 vs 2.62; (1,1,c2) .2225±.002 vs .2276. Integer-step fits: ratios .90-.98. Bounded 1/2(1-cuv)^2 same |
| 10 | m-factor saddle steps ~ n^{d(m-2)} | CONFIRMED (scalar dynamics) | m=3,d=.25: .2491±.0003 (pred .25); m=3,d=.5: .4994; m=4,d=.25: .4988 (pred .5); m=4,d=.1: .1963 (pred .2) |

Notes / flaws spotted
- T1b L1 "tied embeddings break it" is not borne out for single attention layer (see 5c); the parity argument fails but another sign symmetry (W_O) holds. Zero-init-readout break is untested by step-1 data because the gradient is exactly zero.
- T1b controls (repeated ids/causal) restore alignment only at large eta or finite-width crossover; at eta=1 slopes are still -0.2..-0.4 at step 2-4, so "slope 0 from step 2" needs eta large.
- T2 saddle slope is leading order; measured values sit 1-2% below prediction (O(1)/finite-size), and the test (9) used here is on the vector LLN model; (10) only the scalar recursion (not a width-n vector model).
- T3 Model C relies on the stated caveat (lower bracket reads gain sum at init coherence 1/2); verified numerically only the truth (+1/2), not the bracket readings.
