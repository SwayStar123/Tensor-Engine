# The energy of a softmax-weighted covariance through a Gaussian chain: exact value or certified enclosure

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

Fixed integers m >= 1 (slots), widths w_1, ..., w_K >= 1 and a logit scale sigma > 0. Let r_0 = m,
r_l = min(r_{l-1}, w_l), and F_l the (r_{l-1} x r_l) Bartlett factor of W_l / w_l, W_l ~ Wishart_{r_{l-1}}(w_l, I)
(below-diagonal entries N(0, 1), diagonal entries sqrt(chi^2_{w_l - i})), independent over l = 1..K. L = F_1 F_2 ... F_K and
C = L L^T: the normalised Gram of m slots pushed through a chain of K fresh Gaussian maps. Given C, the logits are z = sigma L g with
g ~ N(0, I) independent, p = softmax(z) (over the m slots), D = diag(p) and J = D - p p^T. The quantity is

    E = E || L^T J L ||_F^2 = E tr(J C J C),

expectation over the chain and g jointly. (A layout variant: the slots split into groups, C block diagonal with each
block a principal block of one shared chain's Gram, p the softmax over all slots; treat the single-block case first.)

## Questions

1. One factor (K = 1): condition on g, rotate g to |g| e_1. Show z = (sigma |g| / sqrt(w)) a with a ~ N(0, I_m),
   |g| ~ chi_w, and C = (a a^T + B) / w with B ~ Wishart_m(w - 1, I) independent of a. Reduce E to Wishart moments
   of B (E B, E B (x) B) and expectations over i.i.d. Gaussian logits of polynomials in (p, a); by Stein's identity
   (E a_i f(a) = E d_i f(a)) reduce those to expectations of polynomials in p alone. State the result as an explicit
   finite sum of terms E_tau [ M_k(tau) ] with M_k(tau) softmax monomial moments of m i.i.d. N(0, tau^2) logits and
   tau = sigma chi_w / sqrt(w).
2. Give a certified enclosure for E_tau M(tau) (a one-dimensional mixture over the chi law of quantities that are
   themselves 1-D integrals by the Gamma identity Z^-k = Gamma(k)^-1 int t^(k-1) e^(-tZ) dt): an explicit quadrature
   with a proved error bound, or a closed form.
3. K >= 2 factors: does the reduction iterate (condition on each factor's projection in turn)? If not, what is the
   obstruction, and is there a monotonicity or convexity bound giving a two-sided enclosure of E in terms of the
   one-factor quantity?
