# A practical certificate for softmax moments under a random chi-product logit scale

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

P471 (refereed) reduces E tr(J C J C) for a softmax over m <= 16 slots whose logits are read through a Gaussian chain
of K <= 3 maps (widths 4..64) to finite sums sum_q E_t [t^(2q) <H_q>_t], <H>_t = E_a H(softmax(t a)), a ~ N(0, I_m),
H_q polynomials in p of degree <= 8 (coefficient l1 norms up to 1e7, heavy cancellation), and t = sigma prod_l chi_(d_l)
/ sqrt(w_l) with shifted chi degrees, sigma in (0, 4]. The answer's certified quadrature (panels over every chi and the
Gamma variable, monomial-by-monomial bounds) is correct but costs ~1e15 operations at m = 8, K = 2.

## Questions

1. Give an enclosure of E_t <H>_t to relative 1e-3 at these sizes in under 1e8 floating-point operations, with every
   error term explicit: e.g. a 1-D law for t (Mellin convolution of the chi laws, or its moments), sup bounds of H and
   its t-derivatives on the simplex (Bernstein coefficients) in place of the monomial sums, and per-node panels.
2. State which steps need interval arithmetic and the rounding bound used where float64 is enough.
