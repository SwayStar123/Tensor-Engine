# Lean checks (Lean v4.34.1, Mathlib v4.34.1)

## Scope
Formalised: only the finite inequalities: tube-increment assembly, finite and measure-theoretic chi-square
transfer, the theta product bound, the second-order Taylor remainder, the two softmax l1/variance bounds
(scalar and vector), and the arithmetic of the pathwise constants (L6, written by the orchestrator).
NOT formalised: Price's formula across the singular set, the exact second-order integrand and its majorants,
the norm-only bounds, the moment bounds, the Gaussian chi-square identity.

## Files and theorems
- L4: tube_increment
- L1: chisq_transfer_finite
- L1m: chisq_transfer_measure
- L2: theta_prod_bound, theta_prod_bound_320
- L3: taylor_second_order (ContDiff on all of R)
- L3on: taylor_second_order_on (HasDerivWithinAt on Icc 0 1 only)
- L5: softmax_centered_l1_index, softmax_centered_l1_variance (scalar)
- L5vec: softmax_centered_l1_variance_vec (inner product space)
- L6: pathwise-constant arithmetic (orchestrator's file)

## Setup (about 3 min)
    curl -sSf https://elan.lean-lang.org/elan-init.sh | sh -s -- -y --default-toolchain none
    export PATH=$HOME/.elan/bin:$PATH
    cd formal && lake exe cache get          # Mathlib oleans only; no repo build

## Re-check (one file at a time)
    cd formal && for f in L4 L1 L1m L2 L3 L3on L5 L5vec L6; do
      LEAN_NUM_THREADS=1 lake env lean ../results/pro_answers/kappa_enclosure_gap_2.d/lean/$f.lean; done
