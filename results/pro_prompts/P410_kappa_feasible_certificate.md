# P410: a certified kappa for cross-architecture demo arm (d) at feasible cost

You are a research mathematician with read access to the Tensor Engine repository (the current directory, at PR #430's
head). Read CLAUDE.md first; it is binding. Do not run tests, builds, Lean or training; tiny numpy/sympy checks are fine.
Edit no file. Put your exact model name on the first line. Never kill a process you did not start. Label every claim
**proved**, **heuristic** or **numerical**. Aim for the complete end-goal method, and go beyond the targets where the
mathematics leads.

## Context
Arm (d) of the release demo transfers tuned base constants from Llama to DeepSeek across architectures, by Theorem S in
docs/research/cross_arch_conversion.md. It needs the model kappa per parameter group, computed by the Tensor Programs
limit calculator: tensor_engine/tp/kappa.py, program.py, slices.py, gaussian.py and tape.py. kappa is a ratio of
Monte Carlo means over R replicas, run at virtual widths V/2, V and 2V (V = 64). Each replica runs the proxy forward and
backward over 16384 probe-batch tokens, with 123 groups.
PR #430 certifies kappa's Monte Carlo error with a Fieller interval (tp.kappa.fieller) under one stated premise, kernel
kurtosis <= 9 (KAPPA_SAMPLING_KURTOSIS). Without a moment bound no certificate exists (Bahadur-Savage). The P306
tolerance is tau = (h/2) sqrt(kappa_lcb/kappa_ucb), 0.25 octave. Two blockers make this infeasible:
1. **The interval is finite only from R = 284 replicas;** the export uses R = 12.
2. **Compute:** each matrix product's Gaussian conditioning eigendecomposes a 16384 x 16384 matrix, one row per
   probe-batch token, about 340 s on 4 cores. That's about 5 h per forward/backward of one replica.
Memory is solved: lookup_dims runs the token table only at the batches' ids.

## Targets
1. **The conditioning step, exactly and cheaply.** What exactly does each product's conditioning compute (read
   gaussian.py and tape.py)? Give an exact algorithm with far lower cost, exploiting:
   - the Gram's structure (rank, low-rank-plus-identity, Kronecker or block structure across sequences and positions);
   - Cholesky or triangular solves in place of eigendecomposition;
   - reuse across replicas, widths and groups;
   - updates between steps.
   Give operation counts at the arm (d) shape, and prove the result equals the current one in law (or exactly).
2. **Variance reduction with a certificate.** Bring the replicas needed for a finite certified interval at the 0.25
   octave tolerance from 284 down to what is affordable, preserving certification, with:
   - control variates from the analytic limit or known exact moments;
   - paired or common random numbers across V/2, V, 2V and across the ratio's numerator and denominator;
   - antithetic replicas, stratification, or exact integration of some coordinates.
   Give the certified interval's form, its premise (keep or weaken the kurtosis bound), and the R it needs.
3. **Or prove a lower bound:** if no exact method with certification can be affordable at this shape, prove it, and
   give the minimal change to the operating point (probe batch size, widths) that makes it affordable, and what that
   costs in certification.
4. **The engine change:** the exact code-level plan (functions in tp/), with tests: equality in law against the
   current path on a small case, and a calibrated null for the new interval with a negative control.
Write the complete answer in your reply.
