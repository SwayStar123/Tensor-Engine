# Value, output and inner-map moments of a softmax pool read through a Gaussian chain: exact reduction

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

Fixed integers m >= 2 (slots), widths w_1, ..., w_K >= 1 (K <= 3 matters most) and a logit scale sigma > 0. Take
independent standard Gaussian matrices X_l in R^(w_(l-1) x w_l), w_0 = m, and the chain prefixes

    L_l = X_1 X_2 ... X_l / sqrt(w_1 ... w_l),   C_l = L_l L_l^T   (l = 1..K),   L = L_K,  C = C_K,

so C_l is the normalised Gram of m slots after l fresh Gaussian maps (E C_l = I; C_1 is the source's Gram). One
channel reads the slots through two fresh vectors u, nu ~ N(0, I_(w_K)) and a scalar output gradient gamma ~ N(0, 1),
all independent of each other and of the X_l:

    z = sigma L u (logits),  v = L nu (values),  p = softmax(z),  J = diag(p) - p p^T,  out = p . v,
    dv = gamma p,  dz = gamma J v   (the pool's backward: dz_j = gamma p_j (v_j - out)),
    dL_j = dv_j nu + sigma dz_j u   (row j of the gradient on L).

The gradient on the map X_l (l <= K) is G_l = (1 / sqrt(w_1 ... w_l)) L_(l-1)'^T Delta_l with Delta_l = dL X_K^T ...
X_(l+1)^T / sqrt(w_(l+1) ... w_K) (Delta_K = dL), L_0' = I_m and L_(l-1)' = sqrt(w_1 ... w_(l-1)) L_(l-1); up to the
constant normalisation, its energy is tr(Delta_l^T C_(l-1) Delta_l) with C_0 = I_m.

Known (refereed): Q = E tr(J C J C), the logits' part of the top map's gradient energy (l = K, the sigma dz_j u part
of dL, averaged over gamma and nu), reduces exactly as follows. Rotating each factor onto the logit direction, the
chain is a sequence of maps Y_l = [h_l e_1  Z_l] (h_l ~ chi_(w_l), Z_l standard Gaussian with w_l - 1 columns,
independent). For symmetric M let v(M) = (M_11^2, (M^2)_11, M_11 tr M, tr M^2, (tr M)^2). Transition lemma: with
n = w - 1 and x = h^2,

    E_Z v(Y^T M Y / w) = M_w(x) v(M),   M_w(x) = (1/w^2) [[x^2, 0, 0, 0, 0], [x^2, n x, 0, 0, 0],
                                                         [x^2, 0, n x, 0, 0], [x^2, 2 n x, 0, n (n+1), n],
                                                         [x^2, 0, 2 n x, 2 n, n^2]],

(from E B_11^2 = x^2 s^2, E (B^2)_11 = x^2 s^2 + n x r, E B_11 tr B = x^2 s^2 + n x s T, E tr B^2 = x^2 s^2 + 2 n x r
+ n (n+1) U + n T^2, E (tr B)^2 = x^2 s^2 + 2 n x s T + 2 n U + n^2 T^2, s = M_11, r = (M^2)_11, T = tr M,
U = tr M^2, B = Y^T M Y). The first factor uses the logit vector a ~ N(0, I_m) as its distinguished column, the input
vector V(a, J) = (A^2, R, A T, U, T^2) with A = a^T J a, R = |J a|^2, T = tr J, U = tr J^2, and M_(w_1)(1). Stein's
identity (E a_i f(a) = E d_i f(a)) then turns every term into softmax polynomials H_q(p) of degree <= 8, and Q =
sum_q E_t[t^(2q) <H_q>_t], <H>_t = E_a H(softmax(t a)), a ~ N(0, I_m), t = sigma prod_l chi_(d_l) / sqrt(w_l) with
shifted chi degrees d_l = w_l + 2 b_l + 2 q (shifts <= 8) from size-biasing the chi factors.

Certified evaluation (refereed): such sums are enclosed to relative width <= 2e-4 in ~2 s under these hypotheses:
m <= 16 slots, K <= 3 maps, every width 4 <= w <= 64, H_q of degree <= 8 in p, chi degree shifts <= 16 (w <= d <=
w + 16), sigma in (0, 4], one block of slots (one common random scale).

## Questions

1. E p^T C p (the values' gradient energy E |sum_j dv_j L_j|^2 and the output power E out^2 both equal it). Reduce it
   exactly, as Q is reduced above: rotate onto the logit direction, integrate the Wishart residuals (a first-moment analogue
   of the transition lemma on the statistics (M_11, tr M) should close), apply Stein's identity, and give an
   explicit finite sum of E_t[t^(2q) <H_q>_t] over shifted chi laws, H_q softmax polynomials (state their degrees and
   the shifts). Same for E p^T C_l p for l < K (logits read through the whole chain, the Gram at an earlier level).
2. The map gradients' energies E tr(Delta_l^T C_(l-1) Delta_l) for l = 1..K, including the cross terms between the
   values' and the logits' parts of dL (they share nu: dz contains v = L nu). Reduce each exactly to such finite sums,
   or prove a term is not of that form. Check: at sigma -> 0 (uniform p) every quantity must reduce to Wishart moments.
3. For each reduction, do the resulting polynomials and shifts satisfy the certified evaluation's hypotheses (degree <= 8, shifts <= 16,
   widths 4..64)? If not, what bound changes?
4. (Optional) E (p^T C p)^2, the output's fourth moment, by the same route.
