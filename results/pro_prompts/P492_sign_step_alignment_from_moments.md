# P492: the first sign step's alignment from moments up to order four

Goal: sharp, provable bounds, and a canonical point value with its error, for the alignment

  A_s(a; X) := E[sign(aᵀX) X_s],  s = 1..T,

where X ∈ ℝ^T is a random vector known only through its moments up to order four, and a ∈ ℝ^T is fixed. Then the
outer average over a random a. Give complete proofs organised for Lean/Mathlib. Nothing may be settled by
simulation; the Monte Carlo numbers below are sanity targets only.

## Where it comes from (context, not part of the statement)

A linear layer y_t = W x_t (W ∈ ℝ^{m×n}) sees T positions. Its weight gradient is G = Σ_t g_t x_tᵀ, where g_t ∈ ℝ^m
is the output gradient at position t. The first Adam step, with ε → 0, is ΔW = −η sign(G). At position s it changes
the output by Δy_{s,i} = −η Σ_j sign(G_ij) x_{s,j}.

Take the columns j to be i.i.d. copies of X = (x_{1,j}, …, x_{T,j}), independent of row i's gradient
a = (g_{1,i}, …, g_{T,i}). Given a,

  E[Δy_{s,i}² | a] = η² ( n(n−1) A_s(a; X)² + n E[X_s² 1{aᵀX ≠ 0}] ),

so the step's coherent (order n) part is n A_s(a; X). Its RMS over rows is n sqrt(E_a A_s(a; X)²).

The engine carries, per tensor, a mean vector over positions, the uncentred second-moment matrix over positions (a
position Gram) and marginal third and fourth moments. It does not carry the law. For Gaussian X with mean 0 and
covariance C there is a closed form, A_s = sqrt(2/π) (C a)_s / sqrt(aᵀ C a). The engine needs the general case:
X is an activation's output (nonzero mean, skewed), or X is masked (dropout, relu′ gates: heavier fourth moment).

## Wanted

1. **Sharp bounds.** Let 𝓛 be the set of laws on ℝ^T with given mean m, second-moment matrix S = E[XXᵀ], and
   marginal moments E X_s³ and E X_s⁴. Find, or bound sharply, sup_𝓛 and inf_𝓛 of A_s(a; X). Start with T = 1, where
   A = E|X| sign(a). Is Hölder's E|X| ≥ (E X²)^{3/2} / (E X⁴)^{1/2} sharp with a mean constraint added? Then do
   general T. If the extremes are attained by discrete laws, say how many atoms, and whether the problem reduces to
   a finite-dimensional LP or SDP with exact rational certificates.
2. **A canonical point value.** Give the value from the Gaussian law with the same m and S. Bound its error over 𝓛
   in terms of the third and fourth moments (an Edgeworth-type or Stein-type bound), with explicit constants.
3. **The outer average.** With a itself random (given its mean vector, second-moment matrix and marginal fourth
   moments, and independent of X), bound E_a[A_s(a; X)²] using the bounds above. State whether
   (a, X) ↦ A_s(a; X)² is homogeneous of degree 0 in a, so that only a's direction enters.
4. **Degenerate cases.** Cover P(aᵀX = 0) > 0 (relu outputs, masks), with sign(0) = 0, the torch convention. Also
   cover X ≥ 0 a.s. with a of one sign, where A_s = sign(a) E[X_s 1{aᵀX ≠ 0}] = sign(a) E X_s exactly.
5. **Formalisation.** List the lemmas, ordered for Lean/Mathlib.

What counts as an answer: statements of items 1–4 with full proofs, plus item 5. Where the extremes in item 1 are not
in closed form, give the finite optimisation and a proof that it computes them.

## Sanity targets (T = 2, a = (1, 0.6), Monte Carlo with 4·10⁷ samples, about 3 digits)

Z ~ N(0, [[1, 0.5], [0.5, 1]]).

| X | E[sign(aᵀX) X] | mean | E[X Xᵀ] | E X³ | E X⁴ |
|---|---|---|---|---|---|
| Z | (0.7408, 0.6270); closed form (0.740893, 0.626909) | 0 | [[1, .5], [.5, 1]] | 0 | 3, 3 |
| Z + (0.5, 0) | (0.8351, 0.5882) | (0.5, 0) | [[1.25, .5], [.5, 1]] | 1.626, 0 | 4.567, 3 |
| relu(Z) | (0.3989, 0.3989) | (0.3989, 0.3989) | [[.5, .3045], [.3045, .5]] | 0.798, 0.798 | 1.5, 1.5 |
| Z ⊙ B / √0.5, B i.i.d. Bernoulli(½) | (0.5440, 0.5039) | 0 | [[1, .25], [.25, 1]] | 0 | 6, 6 |

The Gaussian point value of item 2, with the same mean and second-moment matrix, differs from the masked row's true
value. Report your bound's interval for each row, and check that it contains the target.
