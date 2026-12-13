# The first step through an RMS norm of a gated mix of near-copies

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

n = 4 streams X_1..X_n in R^d (d = 64 at the size in use; give results for every d >= 16). Per use (one position of one
sequence) the gates are

    a_j = sigmoid(alpha z_j) + delta,   alpha = 0.01, delta = 1e-6,
    z = W r,   r = rms_norm(concat(X_1..X_n)) in R^{nd} (so |r|^2 = nd),   W in R^{n x nd} i.i.d. N(0, 1/(nd)),

W drawn once and shared by every use; so given the uses' streams, z is Gaussian with E z_j z'_k = [j = k] <r, r'> / (nd)
between two uses. The mix and its norm are

    v = sum_j a_j X_j,   m = |v|^2 / d,   y = gamma (.) v / sqrt(m + e),   e = 2.2e-16 (float64), gamma = 1.

For a cotangent g on y (independent of the gates and streams, E g = 0, E g g^T = I_d), the backward is
dv = (g - y <y, g> / d) / sqrt(m + e), dX_j = a_j dv, da_j = <X_j, dv>.

The streams are near-copies: X_j = x + u_j with x, u_j in R^d, and kappa = max_j |u_j| / |x|. At the first layer the
streams are exact copies (kappa = 0); later layers have kappa = O(alpha) at init.

The engine currently reads 1/(m + e) at its mean and refuses here because m varies per use through the gates. What it
needs is the exact conditional expectation over the gates (that is, over W at fixed streams, and over the uses), or a
certified enclosure of it.

## Questions

1. Exact copies (kappa = 0). Show that y is independent of the gates and that dX_j = (a_j / sum_k a_k) P g / rms(x) with
   P = I - y y^T / d, da_j = O(e). Give closed forms or certified enclosures for
   E (a_j / S)^2, E (a_j / S)(a_k / S) (j != k), and the two-use moment E (a_j / S)(a'_j / S') at gate correlation rho
   (S = sum_k a_k), for alpha in [0, 0.05], with z_j ~ N(0, 1).
2. Near-copies. Expand E |dX_j|^2, E <dX_j, dX_k>, E (da_j)^2 and E da_j da_k to leading order in (kappa, alpha) at
   fixed x, u (and the gates' law as above), with an explicit remainder for kappa <= 0.1, alpha <= 0.05.
3. Which of these the at-mean reading E a_j^2 / E m gets wrong, and by how much (the Jensen gap in closed form).
4. NUMERIC TARGET: at n = 4, d = 64, alpha = 0.01, delta = 1e-6, kappa in [0, 0.05]: a certified relative error below
   1e-3 for each quantity of 1 and 2. If a quantity is O(e) or O(kappa^2 alpha^2) small, an absolute upper bound with its
   constant is enough. If the target can't be met, say by how much and why.
5. General gates. For a mix sum_j a_j X_j of n near-copies with gates a_j = phi(alpha z_j) for a smooth positive phi with
   |phi'| <= L and phi(0) > 0, state the version of 1-4 in terms of phi(0), L, alpha, n, d, kappa (this is the rule the
   engine would ship; the sigmoid is one instance).
