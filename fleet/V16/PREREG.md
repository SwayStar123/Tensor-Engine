# F200-V16 preregistration (written before any measurement)

Base: master bbf02df. Executed code: `torch.optim.Adamax`, `torch.optim.RMSprop` (float64, CPU), 3 seeds (0, 1, 2).

## Claims and pass criteria

C1 **Adamax running max under Gaussian noise.** g ~ N(0, sigma^2) i.i.d. per entry and step. Stationary mean of
`exp_inf` / sigma = M(beta2), frozen M = 1.36, 2.08, 2.76, 3.35, 3.88 at beta2 = 0.9, 0.99, 0.999, 0.9999, 0.99999.
Run 10/(1-beta2) steps (min 20,000), discard the first 40%, average over time and 2048 entries.
PASS: every seed within 0.015 of the frozen value (0.005 rounding + 0.01 sampling) at every beta2.
Rival sqrt(2 ln 1/(1-beta2)) = 2.146, 3.035, 3.717, 4.292, 4.799: REJECTED if every measurement is > 0.3 from it.
Cross-check (theory, not fit): exact stationary mean, integral of 1 - prod_k erf(x beta2^-k / sqrt 2), by quadrature.

C2 **Adamax step bound.** |step| / lr <= (1-beta1)/(1-beta1/beta2) = 1.00909 at defaults (0.9, 0.999).
PASS: (a) max |step|/lr over all Gaussian and Student-t runs at default betas <= 1.00909 + 1e-9;
(b) the adversarial sequence g_t = beta2^-t (the bound's equality case) reaches within 1e-3 of 1.00909 without exceeding it.

C3 **Centred RMSprop drift.** g = mu + sigma xi, SNR = mu/sigma in {0.01, 0.03, 0.1, 0.3, 1, 3, 10}, alpha 0.99.
Drift = stationary mean of step/lr. PASS: log-log slope over SNR <= 0.1 within 1 +- 0.05 (each seed).
Also reported, no pass criterion: the coefficient drift/SNR at every SNR, and uncentred RMSprop (expected
mu/sqrt(mu^2+sigma^2), saturating at 1) as the contrast the engine's refusal of `centered=True` rests on.

Control **Student-t noise** (nu = 3, scaled to unit variance), same protocol as C1.
PASS (control bites): the Student-t M differs from the frozen Gaussian M by > 10% at every beta2 >= 0.999, all seeds.

## Engine comparison
`tensor_engine/stock_reading.py`: Adamax refused (states the 1.009 bound formula, no claim proves it); RMSprop read as
`PostSecondMoment`; `centered=True` refused (step sized by SNR, unbounded). Verdict: do measurements agree with the
stated reasons. No engine, test or doc edits.

Verdicts are reported as they fall; no criterion is changed after measurement.
