# Zero pivots under reuse: bound the quotient, not the substituted paths

**Paper proof.** Moment-free, arbitrary finite reuse, Borel gates of polynomial growth, input
normalisation. Write m(s,r) for the *original* refocusing sum for a pair, zero for nonpartners.
On D_R, there is a representation of each Yang shift

    Ż_s = sum_{r in O(s)} A_sr X_r,                 |A_sr| ≤ C m(s,r).                 (1)

Here O includes **all** earlier opposite uses. Consequently the coefficients in the retained
basis obey

    |γ_s κ_{s,t}| ≤ C sum_{r in O(s)} |c_rt| m(s,r),                                (2)

where c is the fixed reconstruction table (identity at retained rows). In particular all these
coefficients are bounded. Neither visibility of the relation nor a rank condition on unread
members is needed. Constants may depend on the program, gates and R. This is not a bound on
each path of the row-substitution overestimate.

## Why literal re-rooting fails

Use widths d=N, c=e=N², A:d→c, B:c→e. In order, with normalized products, take

    z0=A1, z1=B z0, z2=B(1+z0), z3=B1, z4=Bᵀ z3, z5=Aᵀ z4, z6=Bᵀ(z1+z2).

Step 3 is a zero pivot with X3=X2−X1; it has no reads, and both retained members are read.
All B ratios are one. There is no tree for (5,0): 4 reads only 3 and 3 reads nothing.
Hence the profiles lie in D_1. Substituting 3 before bounding gives two paths
0→(1 or 2)→4→5 with monomial √N. Indeed Ż4=X2−X1=1 (the hat pairing with
X4=Ẑ3 gives coefficients −1,1 on 1,2), so these terms cancel and Ż5=0. Thus a
termwise domination of the substituted trees is false.

## Proof of (1)

Use the fixed linear support E of rows of a prefix, in coordinates given by its retained
members. Equivalently E is the direct sum over oriented blocks of the images of their
reconstruction tables c. Hats H have a nonsingular centred Gaussian law on E, covariance Σ in
retained coordinates. These facts and the fixed relations follow by moment-free rigidity:
a retained step adds a positive conditional density and a zero step appends its fixed linear
combination. In particular the row law is equivalent to Lebesgue measure on E. Each input X_r
is a function on E of the coordinates in its original read set. Row relations hold for the
shifts too (subtract the hats). All statements involving Borel functions on E can ignore one
Lebesgue null set.

Assume (1) up to but not including s. On that prefix let F(z)=A X(z). Allow A to vary in
the **fixed linear space** V of tables supported on earlier opposite pairs and satisfying
F(z) ∈ E a.e. on E. The inductively chosen table belongs to V; changing representatives
of a shift modulo input relations does not change this. For each such A the row law is given
by Z=H+F(Z): solve the retained equations in time order and reconstruct other rows by c.
The density on E, in retained coordinates, is

    p(z) = φ_Σ(z_ret − F_ret(z)).

Indeed each retained coordinate is translated using earlier ones only, so successive Fubini
translations preserve Lebesgue measure, including for Borel gates. Hence the other equations
hold a.s. On compact parameter sets (Σ positive definite), p and every finite parameter
derivative have integrable polynomially weighted envelopes: with y=z_ret−F_ret(z),
triangularity gives |z|≤C(1+|y|)^D, and derivatives are polynomially bounded factors times
a Gaussian in y. This also applies with an additional translation hd, d ∈ E.

Let
    L(d) = ∂_h E X_s(Z(H+hd)) at h=0 = E[(d_retᵀ Σ⁻¹ H_ret) X_s(Z)].
We prove the estimate
    |L(d)| ≤ C sum_j |d_j| sum_{v in reads(s)} P(j,v),                              (3)
where P sums paths from j to v, including the empty path, each link i→u through r with
i in reads(r) costing m(u,r). Only original reads occur.

*Linear coordinates adapted to the weights.* Order entries of V by increasing m, and greedily
take a basis of V* from their restrictions in this order. Write A=sum_l a_l B_l in the dual
basis of V. Thus |a_l|≤C m_l, the weight of the chosen entry, and every nonzero entry of B_l
has weight ≥m_l: earlier entries are spanned by earlier chosen ones. There are only finitely
many bases. All m are bounded on D_R. No change of a single a_l breaks compatibility with E.

*Path jets.* Expand L in each a_l separately about zero to order K−1 with integral remainder
of order K, K the horizon (s>0). Each term is bounded by C |d| prod_l |a_l|^{α_l}, 0≤α_l≤K,
by the density bounds. Its derivative is evaluated with unsaturated coordinates (α_l<K) zero,
and the saturated ones anywhere on their segments. It vanishes unless there is a path from
supp d to a read of s using at most α_l links of label l, a link i→u with label l being
allowed if some (B_l)_{ur}≠0 and i in reads(r).

To verify this first smooth **all** X including X_s by convolution on E with the same smooth
compactly supported approximate identity. This preserves all linear identities defining V,
now everywhere, and dependence only on the indicated reads: translations in the kernel of
the read projection leave the result invariant. Each smoothed function factors smoothly
through the read projection (use a linear section on its image and a projection onto that
image). Its derivatives have polynomial growth for each fixed smoothing radius. Thus one may
differentiate the triangular solution under the Gaussian expectation. The h derivative
starts at d; every further propagation in the chain rule multiplies by a_l (B_l)_{ur}
and a partial derivative of X_r in one of its reads. The final derivative of X_s selects
a read. When differentiating in parameters, each unsaturated factor a_l on this path must
be differentiated away; a derivative hitting other factors cannot remove it. Saturated
labels need no restriction since all paths have length <K. This proves vanishing, including
multiplicities. For the Borel gates pass to the limit **in the density formula for the
derivatives**, not in gate derivatives. Convolutions converge a.e., have common polynomial
bounds, and the density envelopes above are uniform. Dominated convergence proves exactly
the same vanishing. In dimension zero the derivative is zero.

By boundedness of unused factors, the product for each nonzero term is at most a constant
times the m-product of its witnessing path, also when a label repeats. To replace |d| by
the appropriate starting |d_j|, greedily choose coordinates on E by increasing |d_j|,
as for V. Decompose d in the resulting fixed directions, apply the preceding argument to
each direction, and use that its coefficient is no larger in modulus than any |d_j| on
that direction's support. Linearity gives (3). All constants are uniform over finitely
many orders and labels.

Apply (3) on the opposite block only. By extension of linear functionals dominated by a
weighted ℓ¹ seminorm (or separation of the image of the coefficient box), there are numbers
b_r with L(d)=sum_r b_r d_r on this block and |b_r|≤C sum_{v in reads(s)} P(r,v).
Taking d=Cov(H,H_t) for every opposite t gives precisely the Yang normal equations:
sum_r b_r E[X_r X_t]=E[H_t X_s]. Thus A_sr=γ_s b_r represents the actual shift.
Closing a path by (s,r) gives γ_s sum_{v in reads(s)} P(r,v)=m(s,r) by the tree identity.
This proves (1); reducing on the retained basis gives (2). For the empty prefix there is
nothing to solve.

*Uniformity.* Induct jointly on prefixes. With previous Σ in a compact positive definite
set and previous A bounded, the same density gives uniform moments and a common strictly
positive lower density on E (take the infimum over compact parameters). Hence the input
Gram on the enlarged retained lists has bounded entries and a positive uniform least
eigenvalue: these fixed functions are independent modulo Lebesgue null sets, so their Gram
against the minorant is positive definite. This closes the induction and gives pivot floors.
Regression c and the residual Stein coefficients are bounded as well, by Gram inversion and
subtracting the same-orientation regression of earlier Yang shifts. No bound on a bare γ
was used.

## Shorter proof for pseudo-Lipschitz gates (Lean route)

Use the standard innovations ξ of the entire horizon, H=Lξ (L may be singular). Solutions
of the normal equations give the row identity a.s., hence everywhere by continuity. For
ξ'−ξ=h v, bound differences directly in the triangular equations, using the original reads,
never substituting a zero row. With the earlier bounds this gives

    |ΔX_s| ≤ C (1+|ξ|+|ξ'|)^p |h| sum_j |(Lv)_j| sum_{i in reads(s)} P(j,i).

Uniform polynomial growth follows in the same induction: the squared length of row j of L
is E X_j², and each earlier link is bounded on D_R. Divide the integrated inequality by |h|
and use Gaussian translation at zero. Take v a linear combination of opposite rows of L,
so Lv is zero off that block, and separate the coefficient box as above. No lower bound on
any positive pivot is needed here; the relative constants can even be polynomial in
1+max m. This argument includes nonlinear gates and arbitrary overlapping relations.

The statements above concern the **population**, not the empirical concentration theorem.
