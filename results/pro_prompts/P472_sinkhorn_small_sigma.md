# Moments of an iterated Sinkhorn map at Gaussian logits: a small-sigma expansion with a bounded remainder

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

n >= 2, iterations T >= 1, eps >= 0. For an n x n logit matrix Z, S(Z) is: A_0 = softmax of Z over each column (or
exp(Z) normalised), then T alternating row and column normalisations x -> x / (sum + eps) (2T - 1 of them in total), the
output B = S(Z) an n x n matrix with column sums (near) 1. Let Z = sigma X, X with i.i.d. N(0, 1) entries. Needed, as
functions of sigma:
(a) E B_ab, E B_ab^2, E B_ab^4, E B_ab B_cd (by permutation symmetry, a few distinct values);
(b) for Z' = c Z + sqrt(1 - c^2) sigma X' (X' independent), E B_ab(Z) B_ab(Z');
(c) the Jacobian J = dB / dZ: E[J^T S J] for a fixed symmetric n^2 x n^2 matrix S, E sqrt((J^T S J)_bb),
    E (J^T S J)_bb^2, and E[J(Z) J(Z')^T].

## Questions

1. At sigma = 0 all of these are explicit (B = 1/n, J = D / n with D the double centring when eps = 0). Give the
   sigma^2 term of each (even in sigma by symmetry) in closed form in n, T, eps.
2. Give an explicit bound on the remainder after the sigma^2 (or sigma^4) term, valid for all sigma <= sigma_0 with an
   explicit sigma_0 (e.g. from bounds on the third/fifth derivatives of S, which is a composition of analytic maps with
   explicit Lipschitz constants: each normalisation at most doubles |d log x| per the l_inf norm of the log-change).
3. Is there an exact finite-dimensional reduction (e.g. by the permutation symmetry and the T -> infinity limit, where
   B is the unique doubly stochastic scaling of exp(Z)) giving the moments for T = infinity in closed form or as a
   certified low-dimensional integral?
