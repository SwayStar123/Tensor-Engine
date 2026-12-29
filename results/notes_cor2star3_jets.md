# Path jets: a full-dimensional lift of a singular triangular recursion

Paper argument. Work with a prefix of K outputs and its next gate (step K, not an output
of this prefix). Use all K slots, adding dummy coordinates at zero pivots. Let R be the
causal linear reconstruction projection onto the fixed support E. Thus R fixes retained
coordinates and each discarded coordinate is a fixed combination of earlier retained ones.
Let d be any vector in E. Each label l carries a table B_l supported on earlier opposite
pairs, giving F_l(z)_u = sum_r B_l(u,r) g_r(z). Compatibility is F_l(Rz) in E for Lebesgue
a.e. z. Gates g_j on the full row read only the declared slots of j.

For parameters p=(h,a) put

    Y_p(z) = z - h d - sum_l a_l F_l(Rz).
    M(p)   = integral g_K(Rz) q(Y_p(z)) dz.

For smooth compactly supported q and locally bounded Borel gates, M is smooth. For each
ordered list α of labels, the corresponding partial of ∂_h M at p is zero unless there is
an original path from supp(d) to a read of K. A link through (u,r) is labelled l only if
B_l(u,r) ≠ 0. For every l with a_l=0, that label occurs at most count(l,α) times on the
path. Consequently the same bound holds for *all* labels on Taylor faces where each
nonzero a_l has count at least K, since time decreases at every link.

Indeed Y_p is a triangular translation preserving volume (successively translate the last
coordinate, then the preceding ones). Its inverse is K steps of the fixed-point iteration
with input x. Thus M is the integral, with weight q(x), of the gate evaluated at the forward
row; in that row R only projects the initial x, since every shift is compatible. For smooth
gates the compatible identities hold everywhere. Differentiate the forward recursion in h.
The chain rule gives a sum over reads; each propagated term has a literal factor a_l and
the corresponding earlier gate response. In each application of the product rule a
derivative is spent on exactly one factor. If a_l=0, each literal factor a_l must receive
a derivative with label l. This proves the claimed support including repetitions, pointwise
for each x. Integration against q commutes with these derivatives by compactness.

For Borel gates, simultaneously convolve g_j ∘ R in all K variables with the same normalized
smooth bump of shrinking radius. These convolutions are smooth, converge a.e., and remain
uniformly bounded on each compact. They preserve compatibility by integration of a linear
identity against a translated density. To get smooth gates on ambient rows, let P_j be
the read mask and choose a linear inner inverse S of P_j R (so P_j R S P_j R = P_j R).
Apply the convolution to S P_j z. It then respects the declared reads even off E; at Rz it
equals the original convolution at z by invariance under the kernel of P_j R.

Pass to the limit in the *inverse* integral for each derivative. Its integrand is a smooth
function of (p,z,(g_j(Rz))_j) differentiated only in p. On compact parameter sets these
integrands have a common compact support in z: the inverse iteration sends the support of q
to a bounded set uniformly by the common local bounds. All derivative integrands therefore
have a common integrable bound, order by order. Dominated convergence proves vanishing.

For Schwartz q and polynomially bounded gates one may insert smooth expanding cutoffs on q.
In the inverse formula the derivatives of the cutoff densities have uniform rapid decay;
the inverse iteration gives |z| ≤ C(1+|Y_p(z)|)^D on compact parameter sets. Thus the jet
integrands have an integrable common majorant. This includes any nonsingular Gaussian on
retained slots times independent Schwartz dummy densities of mass one. No derivatives of a
Borel gate enter this passage.

## Quantitative consequence without Taylor integrals

Fix D > 0 and require |h| ≤ D and |a_i| ≤ D w_i with w_i in [0,1]. Suppose all labelled
path products of w are at most T. On the full box ‖(h,a)‖ ≤ D let M bound the source jets
up to order K times the number of labels. This bound depends on D and is finite by the
inverse density estimates. For a jet with list α, multiply
its absolute value by the product of w along α. Use as remaining budget the sum, over
nonzero a_i, of max(K−count(i,α),0). At budget zero the result is ≤ MT by path support:
extra factors are ≤1. Otherwise choose a nonzero unsaturated i. Compare with the value at
a_i=0. That term has smaller budget; the difference costs at most |a_i| times a bound on
the jet with i appended along the whole segment. This also reduces the budget by at least
one, and |a_i| pays the extra w_i up to D. Thus each level costs at most 1+D by the mean
value inequality. Starting at the empty list gives the path bound on the source derivative.

**Why the box matters (paper only).** Take the first four slots of `repeatUsage`, square
the terminal read at step 4, and use only the table entry (3,2) with coefficient a.
For the copied first slot, source h on both copies and independent standard Gaussian
innovations, the integral is E[(X₃ + a 1{X₀+h>0})²] = 1 + a² Φ(h). At widths
(false=N³, true=N), the tree sum at (3,2) is N, so a=N meets the active-pair bound
with D=1. But at h=0 the edge ratio 1/N times the source derivative is N/√(2π),
whereas the two trees closing at 4 have weights 1/N and 1. No constant works without
the separate box restriction. This example concerns a supplied shift table, not a
moving-centre coefficient.
