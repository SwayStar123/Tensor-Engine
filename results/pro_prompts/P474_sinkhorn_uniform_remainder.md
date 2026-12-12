# Iterated Sinkhorn near uniform logits: derivative bounds uniform in the iteration count

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

n >= 2, T >= 1, eps in [0, 10^-2]. For an n x n logit matrix Z, B = S_T(Z): A_0 = softmax of each row of Z plus eps
on every entry, then 2T - 1 normalisations x -> x / (sum + eps), alternately over columns and rows, starting and
ending with columns. Z = sigma X, X with i.i.d. N(0, 1) entries. The sigma^2 coefficients of E B_ab, E B_ab^2,
E B_ab^4, E B(Z) B(Z'), E[J^T S J], E (J^T S J)_bb^2, E sqrt((J^T S J)_bb) and E[J(Z) J(Z')^T] (J = dB / dZ) are known
exactly from the derivatives of S_T at 0. The known remainder bounds use ||D^r B(z)||_inf <= M_r with M_r ~ 2^(r(2T+1)),
vacuous at T = 20 (n = 4: M_4 ~ 6e37).

## Questions

1. Prove bounds ||D^r S_T(z)[h_1..h_r]||_inf <= C_r(n, rho) prod ||h_j||_inf for r <= 6, uniform in T, valid on the box
   ||z||_inf <= rho (or globally), with explicit constants. Candidate routes: the potentials' oscillation contracts
   (Hilbert metric); the linearised layers' products are (I - (1 - r) R)(I - (1 - d) C) near uniform; analyticity on a
   complex polydisc |z_ij| <= rho with a T-uniform bound on the imaginary parts of the potentials, then Cauchy estimates.
2. From 1, an explicit remainder |E f(sigma X) - f(0) - sigma^2 Delta f(0) / 2| <= K sigma^4 for each moment above
   (S symmetric PSD for the square root, q_0 > 0), uniform in T, with the box's complement bounded by a Gaussian tail
   and the global (T-dependent) bound. Target: n = 4, T = 20, eps = 1e-6, sigma <= 0.05 with K sigma^4 below 1 % of
   the sigma^2 term.
