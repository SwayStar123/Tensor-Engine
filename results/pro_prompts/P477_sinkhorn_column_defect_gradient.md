# The gradient of an iterated Sinkhorn map's column-sum defect at small Gaussian logits

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

n >= 2, T >= 2, eps in (0, 10^-2]. For an n x n logit matrix Z, with x / s meaning entrywise division:

    x = softmax of each row of Z, plus eps on every entry
    x <- x / (column sums + eps)
    repeat T - 1 times:  x <- x / (row sums + eps);  x <- x / (column sums + eps)
    B(Z) = x.

The sizes in use are n = 4, T = 20, eps = 1e-6, Z = sigma X with X of i.i.d. N(0, 1) entries and 0 < sigma <= 0.05.

The loss gradient on B is constant along the rows' index: G_ij = c_j, with c ~ N(0, Sigma) independent of Z and Sigma a
fixed symmetric PSD n x n matrix. (This happens when the n mixed streams are identical copies.) So the logits see only the
column sums C_j(Z) = sum_i B_ij = s_j / (s_j + eps), with s_j the column sum before the last column step:

    h_ab = sum_j c_j dC_j / dZ_ab,   C_j -> s_j -> ... as above.

At eps = 0 every C_j = 1 and h = 0. So h is of order eps, and it is also small in sigma.

Known (proved): T-uniform bounds on all derivatives of B on real boxes, for eps >= 0; a T-uniform contraction of the
potentials in the Hilbert metric; B(0) = beta 11^T with beta the uniform fixed value; and the linearisation at 0 is a
product of row and column centrings with factors near 1.

## Questions

1. The leading order. Expand E[h_ab^2] in (eps, sigma) for T >= 2: which power of sigma leads, at fixed eps and T? Does a
   sigma^0 term survive at eps > 0 (through the linearisation at Z = 0), and of what order in eps and in T? Give each
   coefficient that matters at the sizes in use in closed form in n, T, eps and Sigma (or as an explicit finite
   recursion in T).
2. The same for E |h_ab| (or E sqrt(E[h_ab^2 | Z])), E[h_ab^4], and the covariance E[h_ab h_cd].
3. A remainder for each, explicit and uniform in T >= 20. NUMERIC TARGET: at n = 4, T = 20, eps = 1e-6 and every sigma in
   [0.001, 0.05], the certified error is below 3% of the quantity itself, for Sigma = I and for Sigma = 11^T. If the
   leading coefficients cross over inside this range, give an enclosure that covers the crossover. If the target can't be
   met, say by how much it misses and why.
4. For which Sigma does the leading term vanish (which c does the defect annihilate in turn)? What is the next order
   there?
5. Does anything change at T -> infinity with eps fixed, or with eps T fixed?
