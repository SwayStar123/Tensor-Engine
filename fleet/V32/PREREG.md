# F200-V32 preregistration (written before any measurement; master bbf02df)

## Scope found
- O22: one strict xfail on master, `tests/test_conformance.py::test_a_readout_of_a_zero_init_weights_grown_part_changes_as_derived_at_its_first_step`.
- O23: its two strict xfails lived in `tests/test_archfuzz_fixtures.py`, deleted with `experiments/archfuzz/` in #750
  (9c0bad2d). They do not exist on master; `docs/todo.md` O23 is stale. Not measurable here (the synthesizer is gone).
  The control below (the same residual ReLU MLP with a non-zero down projection) is the nearest surviving fixture.
- The verified core is not built in this session (no Lean build in 45 min): the engine states it took the fallback path.

## Fixture (archfuzz "normalised-stream layer before a residual MLP", as in `_grown_branch_checks`)
h = W_in x / ||W_in x||, a = relu(W_up h), y = h + W_down a, logits = W_out y, cross-entropy, batch 1, in = out = 32.
Engine rules under Adam (`rules.txt`): init W_in 1, W_up 1, W_down 0 (control n^-1/2), W_out n^-1; lr W_in 1,
W_up n^-1/2, W_down n^-1, W_out n^-1. Standalone torch (float64), every base constant 1, base lr eta = 1e-3,
eps 1e-30 (sign regime), betas (0.9, 0.999). Widths 64..4096 (x2), seeds 0, 1, 2.

## Derivation (step one, sign-like update, d = dL/dlogits, dhat = d/||d||, uniform softmax at init)
1. W_up: its cotangent passes through W_down = 0, so its first update is exactly zero. Step two: nonzero rows are the
   active units, each moving u_j by lr ||h||_1 = eta sqrt(2/pi); Adam's bias-corrected step two after a zero first
   gradient scales it by sqrt(1.999)/1.9. Prediction: rms(dW_up^(2) h) = 0.4198 eta, width exponent 0.
2. Readout change, three first-order terms:
   - grown branch: W_out dW_down a = -eta (1/pi) dhat_k                      (n^0)
   - stream:       W_out dh (from dW_in) = -eta chi sqrt(2/pi) n^-1/2 dhat_k, chi = ||x||_1/||x|| ~ sqrt(2 in/pi)
   - own:          dW_out y0, y0 = h: -eta sqrt(2/pi) n^-1/2 sign(d_k)
   So the engine's exponent 0 is the n^0 term's; the miss is the two n^-1/2 terms, whose constants exceed it below
   n ~ (C/A)^2 (chi sqrt(2/pi) pi)^2 = 128 for the dhat component alone.
3. Frozen predictions (`predict.py`), rms over logits of the first-step change / eta:
   n = 64 .1945, 128 .1522, 256 .1227, 512 .1022, 1024 .0880, 2048 .0782, 4096 .0715; asymptote .0563.
   Log-log fit 64-4096: -0.241 (64-1024: -0.286). Local slope reaches -0.25 at n ~ 450, -0.1 at ~5.7e3, -0.05 at ~2.6e4.
4. Control (W_down ~ N(0, 1/n)): every term is n^0: own eta/sqrt(pi) along sign(d); along dhat 1/pi (W_down) +
   1/pi (W_up) + chi/sqrt(pi) (W_in through W_up). Prediction: rms = 0.925 eta, slope 0. Its n^-1/2 corrections
   are not derived.

## Gates
- G1 zero-init: 3-seed mean rms within 15% of the prediction at every width; fitted slope 64-4096 in [-0.29, -0.19].
- G2 step one: rms(dW_up) exactly 0. Step two: rms(dW_up^(2) h)/eta within 10% of 0.4198 at every width, |slope| < 0.05.
- G3 control: |slope| < 0.10 and rms within 15% of 0.925 eta at n = 4096.
- Components (grown, stream, own) are measured separately and reported against A, C n^-1/2, B n^-1/2.
Any gate failing is reported NEGATIVE for that claim. No gate is changed after measurement.

## What converts
If G1 holds, O22's xfail is explained as a derived crossover (exponent right, constants known for this fixture), not
converted: conversion needs the referee to compare against a crossover-aware reading, an engine change outside this
task (no edits). O23: nothing to convert on master.
