F200-T25 | DONE | One rule (a mixture of conditionally independent rows) gives softmax row moments and step change for correlated masked keys, token collisions and top-k; numpy check passes with three negative controls; engine untouched, certified evaluator and three sub-cases open

# F200-T25: softmax over masked correlated keys and top-k (todo O35 b, e)

Master bbf02df. No engine, test or doc edits (task rule), so no refusal is replaced in code: this is the derivation,
its check, the claim and where it lands. Check: `python fleet/T25/check_softmax_mixture.py` (numpy only, ~30 s, seed
fixed, exit 0, "ALL OK").

## Rule

A row of scores over its visible keys, grouped so that colliding keys (same token, cosine 1) form one group of
multiplicity c with one score. Premise M: there is a mixing variable G given which the groups' scores are independent,
a group of multiplicity c having law mu_c(. | G). With x_g = e^(s_g) / Z, Z = sum_g c_g e^(s_g) (each of the c_g
keys of group g has weight p = x_g), L = sum_j l_j >= 1, and distinct groups 1..m:

    E prod_j x_j^(l_j) = E_G  Gamma(L)^-1 int_0^inf t^(L-1) prod_j phi_(l_j)^(c_j)(t | G) prod_(g > m) phi_0^(c_g)(t | G) dt,
    phi_l^(c)(t | G) = E[exp(l s - c t e^s) | G].

Proof: Z^-L = Gamma(L)^-1 int t^(L-1) e^(-tZ) dt (DLMF 5.2.1, as `softmax_moments` already uses), Tonelli (positive
integrand), conditional independence given G, tower over G. A collision is the kernel's c: a shift of the score by
log c in the decay only. This is `softmax_moments`' integral with (i) kernels of any conditional score law in place of
the Gaussian one, (ii) an outer expectation over G. The existing shared-part kernel psi_e (equicorrelated Gaussian
keys beside constant mass) is the instance G = a, mu = N(a, (1 - rho) sigma^2).

Step change and backward. With J = diag(p) - p p^T and a score change ds that is, given G, independent of the scores,
of variance v per group and pair covariance c_d between groups (the common part cancels: J 1 = 0):

    E |J ds|^2 = (v - c_d) E[ sum_g c_g x_g^2 - 2 sum_g c_g^2 x_g^3 + (sum_g c_g x_g^2)(sum_g c_g^2 x_g^2) ],

at c_g = 1: (v - c_d) E[sum p^2 - 2 sum p^3 + (sum p^2)^2], the fixed-weight row energy of
`SOFTMAX_BACKWARD_SECOND_MOMENT` averaged over the row law; the same polynomial serves the gradient J g. Every
`KeyPoly` the first-step rules read is a combination of the distinct-group moments above, so `coefficients` /
`_Table.read` apply unchanged. Cross-entropy's power sums E sum p^j (j = 2..4) are n-fold single-group moments.

### (b) correlated masked keys

Indexer scores s_ts = sum_h w_th ReLU(q_th . k_s / sqrt m), keys of distinct tokens with pair correlation rho:
k_s = sqrt(rho) c + sqrt(1 - rho) e_s, so q_th . k_s / sqrt m = |q_th| / sqrt m (sqrt(rho) a_h + sqrt(1 - rho) z_hs).
Given G = (w_t, q_t's Gram, a) the scores are independent over distinct tokens: M holds with
mu(. | G) = law of sum_h w_h |q_h| ReLU(sqrt(rho) a_h + sqrt(1 - rho) z_h). The shared part does not cancel (ReLU
is not shift-equivariant), which is why the existing equicorrelated reading (cancellation, or one Gaussian against
constant mass) cannot serve these rows. rho = 0 is the instance with no a (P481's case, not available to me: its
6-d quadrature is presumably the outer law of (w, q); I did not compare). The mixing dimension is H (heads) plus the
row variables.

Token collisions enter as multiplicities (n_t keys over fewer tokens), exactly; the multiplicity profile's own law
(the token distribution) is a further outer expectation, an input-law premise.

### (e) top-k

Keys carry i.i.d. pairs (u_i selector, s_i score), u continuous (no ties a.s.), any dependence within a pair. The
mask keeps the k largest u of n eligible. Let tau be the (k + 1)-th largest u. Classical (Markov property of order
statistics): given tau the k selected pairs are i.i.d. from the law of (u, s) given u > tau, and

    f_tau(x) = n! / ((n - k - 1)! k!) F(x)^(n - k - 1) (1 - F(x))^k f(x).

So M holds with G = tau, mu(. | tau) = law(s | u > tau), k groups: the selected keys' law given the indexer's scores
that todo (e) names. Instances: s independent of u (the premise `Keymask.dependence` already records) gives k i.i.d.
keys at the unconditioned law, i.e. `row_moments(k, ...)`, no tau; s = u is routing over its own top-k scores (a
softmax over the selected experts). With equicorrelated pairs, G = (shared factor, tau given it): (b) and (e) compose.
The change formula is for the selection held over the step (`SELECTION_FIXED`, already stated by the op).

## Check (fleet/T25/check_softmax_mixture.py)

Rule by quadrature (trapezoid in log t, Gauss-Legendre past the ReLU kink with its atom, Gauss-Hermite over the shared
factor, Gauss-Legendre over tau) against 2e6 Monte Carlo rows; statistics E sum p^2, sum p^3, sum p^4, (sum p^2)^2 and
the measured E |softmax(s + eps ds) - softmax(s)|^2 / eps^2 (ds = a shared draw + i.i.d. units, so the cancellation
is exercised). A rule must sit within 4 MC standard errors on all five; a control must miss one by more than 10.

| case | max z of the rule | negative control (rule with the premise dropped) | control's max z |
|---|---|---|---|
| (b) 12 keys, 2 heads, rho 0.4 | 0.4 | the rho = 0 rule | 1003 (change: 10.8) |
| (b) rho = 0 rows, rho = 0 rule (the control is right where its premise holds) | 1.4 | | |
| (b) collisions (3, 2, 1 x 7), rho 0.4 | 1.7 | the collision-free rule | 260 (change: 139) |
| (e) top-6 of 32, corr(u, s) = 0 | 0.4 | | |
| (e) corr 0.6 | 0.6 | independent selection | 462 (change: 24.5) |
| (e) corr 1 (self-selected) | 0.9 | independent selection | 1906 (change: 10.4) |

The change statistic separates the controls only weakly in two cases (z 10.4 and 10.8 at 2e6 rows; relative effect
~1%): the power sums carry the discrimination there. The check is float quadrature, not a certified enclosure.

## Claim statement (proposed, not added)

`SOFTMAX_MIXTURE_ROW_MOMENT`: for a measurable G, groups with multiplicities c_g >= 1 whose scores are conditionally
independent given G with E[e^(l s_g)] finite for l <= L, and exponents l_j >= 0 with L = sum l_j >= 1, the displayed
identity holds. Rests on: the Gamma integral (classical, unformalised, as today). Corollaries as their own claims:
`TOPK_THRESHOLD_LAW` (i.i.d. pairs, continuous u: conditional i.i.d. given tau and f_tau; classical, unformalised) and
the change energy (algebra on J, from `SOFTMAX_BACKWARD_SECOND_MOMENT`). Stated premises per use: M itself (which G),
ds independent of the scores given G (`SCORE_ROWS` already states this for cotangents), held selection.

## Code location and refusals

- `tensor_engine/softmax_moments.py`: `_program` / `_class_program` build the nest; `_kernel` is the Gaussian phi_l,
  `_constant_mass` the one existing mixing kernel. The rule is: a kernel takes a conditional score law (a core
  program in the group's own variables) and a multiplicity; the outer node integrates G. `ClassMoments` keys stay.
- `tensor_engine/primitives/softmax.py` `classified` (lines 764-798) and `ScoreClasses`: a row law that is a mixture
  (G, kernels, multiplicities) in place of (row RMS, constant keys, scale, common). Refusals it replaces:
  `_require_equicorrelated`'s non-equicorrelated refusal for the block (collision) structure (line 753), and the
  O35 (b) refusal on `keymask_1` / `keymask_4` (the row-conditional score law not carried; I did not reproduce that
  refusal or locate its raise: the DeepSeek probe is a long run).
- `tensor_engine/primitives/keymask.py:269-271`, "top-k needs the selector-covariance law": replaced by a `StepRule`
  that passes the classes with G = tau; where `dependence` holds (s independent of u), simply k visible keys.

## Open, not covered

- Certified evaluation: the engine's nest is one outer variable plus one shared Gaussian. (b) needs an H-dimensional
  outer node plus (w, q); (e) needs the truncated-law kernel and the tau node. Float quadrature here shows the rule,
  not an enclosure; cost untested.
- A general key Gram (cosines neither 0 / rho / 1): no finite mixing variable; stays refused. Low-rank-plus-diagonal
  Grams fit M with G of the rank's dimension (not checked).
- Two-row correlations (rows sharing keys, and for top-k rows selecting overlapping keys): not addressed; P481 only
  bounds them. `ScoreRows.query` and the attending counts under a correlated selection were not examined.
- Top-k with collisions: equal selector scores tie, breaking the threshold law; needs selection over groups. Grouped
  top-k (`block` r) is the same rule with r keys per selected group; not checked.
- ds correlated with (s, u) given G, re-selection over the step, and the sink beside correlated keys (line 787, a
  recorded execution miss) are outside the rule.
- Nothing was compared with the DeepSeek-V4.1 graph or an executed step.
