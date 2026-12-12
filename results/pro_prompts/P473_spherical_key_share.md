# The share of a sum of rank-one maps a projected isotropic gradient sees, over independent spherical keys

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

N >= 2 features, n >= 2 sources with weights r_1, ..., r_n > 0, A = sum r_s^2. Keys u_1, ..., u_n i.i.d. uniform on the
unit sphere of R^N. M = sum_s r_s u_s u_s^T, h = sum_s r_s u_s (= M applied to nothing: h is the weighted key sum). The
quantity is

    share = E [ tr M^2 - |M h|^2 / |h|^2 ] / A.

Known: E tr M^2 = A + ((sum r)^2 - A) / N. For orthogonal keys (u_s . u_t = 0) share = 1 - sum r^4 / A^2. For n = 2,
r_1 = r_2 the share is E (1 - c)^2 / 2 = (1 + 1/N) / 2 with c = u_1 . u_2.

## Questions

1. Find E |M h|^2 / |h|^2 in closed form for general n, N, r (or for equal r), or prove none exists in elementary
   / hypergeometric terms. In terms of the keys' Gram C (unit diagonal, law ∝ det(C)^((N - n - 1)/2) for n <= N):
   |M h|^2 / |h|^2 = w^T C w / r^T C r with w = r ∘ (C r).
2. Failing that, an expansion in 1/N with an explicit, proved remainder bound valid for N >= n (or N >= some explicit
   N_0): share = 1 - sum r^4 / A^2 + c_1(r) / N + R, |R| <= K(r, n) / N^2 with K explicit.
3. Is the share monotone in N (so the orthogonal value is a one-sided bound), and on which side?
