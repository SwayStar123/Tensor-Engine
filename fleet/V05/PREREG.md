# F200-V05 preregistration (written before any measurement)

Question: how does the hidden-layer gradient behind a cross-entropy head scale with the class count K?

Seen before freezing (engine output only, no measurement): `engine_read.py` at fixed width, no verified core,
gives fc1/fc2 Adam eps ∝ classes^1 and `Derivation.grad` ∝ classes^1 behind CE (head init, lr, multiplier K^0);
MSE: hidden K^0, head K^-1. The task states the engine's reading as K^1/2. Both are frozen as "engine".

## Setup (`measure.py`)
MLP 32 -> n -> n -> K, tanh, no bias, n = 128, torch default init (head init K-independent, as the engine derives).
K in {64, 128, ..., 16384} (9 points), seeds 0, 1, 2. Data: 4096 Gaussian inputs, labels sampled from
softmax(teacher(x) + log prior), prior uniform or Zipf (∝ 1/rank). Batch 256, batch-mean loss.
Statistic: g_h = RMS over entries of B * dL/dh (h = last hidden activation; per-example cotangent) and
g_W = RMS of dL/dW for fc2, on a fixed probe batch, at init and after 30 Adam steps (lr 1e-3, eps 1e-12, all
parameters trained). Slope = least-squares slope of log(mean over seeds) on log K over all 9 K.

## Frozen predictions (CE, both target laws, init and step 30)
- Derivation: slope 0, band [-0.10, 0.10]. Reason: ||W^T (p - e_y)|| <= ||p - e_y||_1 max_k ||W_k|| <= 2 max row norm.
- Engine as tasked: slope 1/2, band [0.40, 0.60]. Engine table as shipped coreless: slope 1, band [0.90, 1.10].
A slope outside all bands is reported as neither.

## Plant (the measurement can see K^1/2)
Head loss = sum over the K logits of BCE against independent fair-coin targets (cotangent Theta(1) per entry,
independent of W's column sums). Predicted at init: slope 1/2 in [0.40, 0.60]. If the plant misses its band at init,
the measurement is void (BLOCKED). After 30 steps the plant is only reported (alignment may raise it).

## Control (MSE, torch `MSELoss` mean over K, one-hot targets)
Engine and derivation agree: K^0 for K >> n. Closed form at init: g_h ∝ sqrt(1 + n/K). Predicted slope over
K >= 512 in [-0.10, 0.10] at init; step 30 reported.

## Consequence check (eps)
Rerun CE/uniform with fc1, fc2 eps = eps0 * (K/64)^e, e in {0, 1/2, 1}, eps0 = g_W(fc2) at K = 64 init (seed 0):
report fc2's 30-step RMS displacement. If the gradient is K^0, displacement under e > 0 falls roughly as
(1 + (K/64)^e)^-1 * 2 relative to K = 64, while e = 0 stays flat (within 25% across K).

## Verdict rule
DONE with "K^0" if all four CE cells land in the derivation band and plant and control pass; DONE with "K^1/2"
(or K^1) if they land there; NEGATIVE if the cells disagree or sit in no band; BLOCKED if the plant fails.
