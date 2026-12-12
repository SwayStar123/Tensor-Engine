# The first step is a spectral integral (O17b)

## Which ensemble?

Write m × n for the active rectangle, H for the raw matrix, L² for
`GradientLaw.grad_f2()`. The spectral path uses **G = LH/||H||**, Frobenius
norm throughout, not a random radius. Zero energy gives a zero response.
Up to an overall scalar the two models in `_draw` are

* H = A½ Z B½ / √n (many independent uses; also a lookup, with n the sum
  of rounded active counts and B the conditional column energies);
* H = A½ Z C Yᵀ B½ / √(Kn), with Z m × K and Y n × K independent standard
  real Gaussian matrices. A,B are the row and input variance spectra
  (`_row_scale`, `_spectrum`; for a lookup A is just the profile).
  C = Γ½ S½ from the two use covariances as coloured (including the PSD
  clipping in `use_kernels.draw`). Rotate the two white matrices by the
  left and right singular bases of C: only d = spec(CᵀC) matters for the
  singular values. Thus tr(ΓS) = Σd counts effective uses. For fixed m,n,
  Σd²/(Σd)² → 0 gives the first model after rescaling: every linear
  combination of entries is a sum of independent centred terms with
  fourth-moment sum / variance² tending to zero (Lyapunov CLT, order 4).
  A finite cutoff on K alone does not prove this approximation.

## Bulk and spikes

For bounded nonnegative deterministic populations P,Q with converging
empirical laws neither concentrated at zero and dimension ratio c tending
to a positive finite constant, write W(c,P,Q) for the limiting row Gram
law of P½ Z Q½ / √(number of columns). By Zhang's separable covariance
theorem ([Couillet–Hachem, Prop. 1.1](https://arxiv.org/pdf/1310.8094)),
for independent standard Gaussian entries, z in the upper half-plane,
solve on the Stieltjes branch (positive imaginary parts)

    u = c ∫ p / [-z(1+vp)] dP,    v = ∫ q / [-z(1+uq)] dQ.
    m(z) = ∫ 1 / [-z(1+vp)] dP.

This is ∫(x−z)⁻¹ dW: Im m/π is convolution with the Cauchy kernel of
width Im z, hence recovers the measure as the width vanishes. For P=Q=1
the quadratic gives Marchenko–Pastur: (1−1/c)₊ at zero, density
√((b−x)(x−a))/(2πcx) on [a,b], endpoints (1±√c)².

Use W(m/n,A,B) or **W(m/K,A,W(K/n,d,B))**. Indeed, condition on Y:
the column covariance is CYᵀBYCᵀ/n. This is the rectangular free
multiplicative convolution computed by two covariance solves, including
the intermediate zeros. Its norm is a.s. eventually bounded: a 1/4-net
of each unit sphere has ≤9^dimension points by disjoint-ball volume;
the operator norm is at most twice the max bilinear form on the nets,
so Gaussian tails give exponentially small exceptions at a large constant.
Thus the outer theorem applies conditionally. Delete m−r zeros in count
units, r = min of the ranks of the populations and rectangle dimensions
(a maximal minor is a nonzero polynomial in continuous entries); keep
genuine limiting mass near zero. For fixed K use instead the K × K Grams
ZᵀAZ/tr A, YᵀBY/tr B: each entry differs from identity by RMS at most
√(2 tr A²)/tr A or its B analogue by Gaussian fourth moments. Hence the
squared singular fractions tend to d/Σd (multiply the two square-root
Grams around C, using equality of nonzero Gram spectra).

A shared part a11ᵀ is **not** bounded. For equicorrelation a,b the common
mode has d = (1+(K−1)a)(1+(K−1)b), the others (1−a)(1−b). In general split
off finitely many exceptional modes. Each contributes an independent
outer product of length ≈ √(d tr A tr B/(Kn)); relative norm and mutual
cosine errors are O_p(N⁻½) for bounded spectra with positive mean and
comparable dimensions N, by the same variance calculation. Diverging
lengths thus give singular values of that order with relative error
O_p(N⁻½ + 1/length) by the singular-value perturbation inequality
(from min-max), since the bulk has bounded norm. Include them in the
trace **before** normalising. For bounded lengths the CDF changes by at
most rank/N by interlacing (restrict the min-max spaces to the kernel
of the perturbation). To locate separated values, dilate the bulk H₀ to
J = [[0,H₀],[H₀ᵀ,0]] and write the spike dilation UDUᵀ with U the two
sets of padded unit vectors. Outside spec J solve
det(I−D Uᵀ(tI−J)⁻¹U)=0 by factoring tI−J−UDUᵀ and det(I−AB)=det(I−BA).
At fixed positive distance from the bulk the compressed resolvent may
be replaced up to O_p(N⁻½) by diagonal block traces weighted by A/tr A,
B/tr B (condition on J, Gaussian second and fourth moments). No uniform
outlier error at a merging edge is implied.

## Readings and their limits

With λ the count measure of singular values s = L√(x/Σx) from squared
values x, integrate s f(s) for gain and f(s)² for squared length by
orthogonality. Take the square root **after** averaging energy. For a
normalised map use h(s)=f(s/L), otherwise h=f. Put
q(s,t)=(s h(s)−t h(t))/(s²−t²); diagonal (h/s+h')/2.
At distinct positive singular values the divergence is

    ∫∫ q dλ dλ + ∫ [h' − q(s,s) + |m−n| h/s − I_normalised (s/L)² h'] dλ.

Indeed in singular coordinates diagonal perturbations give h' (differentiate
the radius too), rotations of a pair give slopes (h(s)±h(t))/(s±t)
on the skew/symmetric directions by differentiating left and right
orthogonal actions, and rotations into spare dimensions give h/s.
Each pair contributes 2q. Extend by continuity for C¹ odd maps, retaining
all min(m,n) modes with h/s = h'(0) at zero. No ambient derivative there
for a discontinuous polar map. At finite size take the **joint** pair
law off diagonal, not two independent eigenvalues. For iid and F C¹
on an annulus around radius L, integrating div F over a thin spherical
shell equals the difference of the fluxes by the divergence theorem.
Divide by volume and shrink (area proportional to L^(mn−1)):
E div F = E[(mn−1)⟨G,F⟩ + ⟨G,DF[G]⟩]/L² exactly. The second pairing
vanishes for normalised maps. Even the trace is not
`stein_shared`: for D the partial divergence the engine needs T=XᵀDX M,
K tr(T²)/tr(T)² and projected T. Same G, different X (rescale two use
pairs reciprocally) changes T. For polynomial odd h use the same paired
Gaussian contractions below on these mixed traces: expand q in s²,t²
and replace V diag(s²) Vᵀ by GᵀG. A ratio needs a denominator separated
from zero; positivity does not follow for a nonmonotone map.

Row RMS division has squared length (stored width) × (# live rows)
exactly; gain is √(stored width) Σ row norms. Transpose for columns.
Before fixing radius, a row norm in the product has law
√(Aᵢᵢ/(Kn)) χ(d) χ(B) with independent χ(w)=√ΣwⱼZⱼ², by conditioning
on its signal; drop χ(d)/√K in the first model. Its exact mean follows
from Eχ(w)=∫₀^∞[1−∏(1+2twⱼ)⁻½]dt/(2√π t^1.5) by integration by parts
and the Gaussian integral. With fixed radius and iid entries the row
energy fraction is Beta(n/2,(m−1)n/2) by independent chi squares,
so its mean root is Eχₙ/Eχₘₙ (also m=1). In general, condition on Y:
row energies Rᵢ are independent weighted chi squares. Integrate
E√(Rᵢ/ΣR) by inserting the same root integral and
(ΣR)⁻½=∫₀^∞ exp(−uΣR)du/√(πu), then average over Y. All interchanges
are of nonnegative integrands.

## Accuracy, not a universal 1/√(mn)

In bulk units (singular values order one, traces divided by dimension,
double traces by its square), bounded colours of positive mean, dimensions
comparable N, use the actual finite aspect ratios and populations:

* Fixed polynomial tests in x (including polynomial q) have O(1/N) bias
  and RMS fluctuation. By Isserlis' formula for centred joint Gaussians,
  pair equal white entries around a trace polygon. In diagonal bases each
  free index gives one dimension times an empirical colour moment. With
  e paired edges there are ≤e+1 vertices by connectedness; normalisation
  costs N^(e+1). Only trees survive; these terms equal the covariance
  limit by repeating the populations at fixed ratios (norm tails above
  ensure moment convergence). In the variance disconnected pairings
  cancel; connected pairs of polygons have ≤e vertices since an edge
  traversed once by each closed walk cannot be a bridge. This also handles
  products of normalised traces. Replacing the radial trace by its mean
  costs O_p(1/N) by the same estimate; for fixed powers the bad lower
  tail is exponentially small by conditioning on the inner Gram of
  bounded norm and extensive trace (Gaussian square Laplace product).
* Continuous tests on the bounded bulk, including positive fractional
  powers, have o(1) bias by polynomial approximation; no such conclusion
  for unbounded q without uniform integrability. Counts converge at
  continuity points only. Row/column gain divided by √(mn)L differs
  from replacing energies by means by O_p(N⁻½), bias O(1/N):
  each relative variance is O(1/N) as above, and
  √x−1−(x−1)/2=−(√x−1)²/2. Squared block lengths and ranks have zero error.
* Fixed K gives O_p(m⁻½+n⁻½) for smooth spectral readings on positive
  modes and continuous smooth extensions at structural zeros, from the
  Gram estimate (O(1/m+1/n) mean bias for bounded second derivatives by
  Taylor about the identity). Even a row's χ(d) need not concentrate;
  averaging independent signal rows and replacing the input Gram by
  identity gives the same fluctuation order for block gain. No general
  rate for spiked, singular or ratio readings. In particular at m=n≥2
  the inverse map has **infinite expected squared length**: the distance
  of one row to the span of the others is |N(0,1)| and bounds the smallest
  singular value from above, even with other rows restricted away from
  zero. Neither rate formerly claimed for one draw covers all these cases.

## Finite iid law first

Rank one gives x=1 exactly after normalisation. Otherwise put M≥r≥2,
Qⱼ=E tr((ZZᵀ)ʲ) for real standard r × M, b=M+r−1, a=M−r.
[Cunden et al., Thm 8.3, (8.16),(8.18),(8.23)](https://maths.ucd.ie/~noconnell/pubs/cmos19.pdf)
give, for integer j≥2,

    Rⱼ = Qⱼ₊₁ − 2b Qⱼ − ((2j−1)²−a²) Qⱼ₋₁,   R₂ = −3Mr(M−1)(r−1),
    (j+3)Rⱼ₊₁ = (2j+1)bRⱼ + (j−2)(j²−a²)Rⱼ₋₁.

Q₀=r, Q₁=Mr, Q₂=Mr(M+r+1) by the three Gaussian pairings. Divide Qⱼ
by ∏ᵢ₌₀^{j−1}(Mr+2i), the chi-square radial moment independent of direction,
for **exact** moments of the fixed-trace count measure. They determine
it on [0,1] by polynomial density. Integrate at shifted Chebyshev roots
by cosine interpolation: Tⱼ(2x−1)=cos(jθ), x=cos²(θ/2); every omitted
cosine aliases to zero or ± a retained cosine, so error per mode ≤ twice
the absolute coefficient tail. For polynomials this tail is finite
(obtain it by a cosine transform longer than the degree). For x^p, p>0,
cosine coefficients after the constant satisfy cⱼ₊₁/cⱼ=(p−j)/(p+j+1)
by integrating by parts using (1+cos θ)g'=−p sin θ g; hence for D>p
the tail from D is |c_D|(D+p)/(2p) by telescoping. This controls
quadrature separately from model error. A finite product needs the two
independent Gram laws, not this radial division: its radius and shape
are dependent. The small-K expectation is an exact finite Gaussian
integral over those Grams; replacing it by a bulk limit is not exact.

The implementation keeps 1024 modes of a 4096-node interpolant (so
discarded modes may also vanish rather than alias). For the five-fold
quintic, verify the absolute tails at 1024 by substituting
t=(z+1/z)/2: sum absolute Laurent coefficients at |index|≥2048.
With B=2²⁵⁶, floor each coefficient after each product to a multiple
of 1/B. Iterate u←u(34445+v(−47750+20315v))/10000, v=u², from t;
also floor after the division. The five coefficient 1-norms round up
to 2,3,4,4,5; the tails of tu and u² are <1e−70 and <4.44e−15 before
rounding allowance. Each product loses <6300/B in 1-norm (degree
≤6250, fixed parity); by submultiplicativity each iteration adds
<1e8/B local error at norm ≤5 and amplifies previous errors by
≤3.45+3·4.78·25+5·2.04·625<7000. Thus even after the final square
the rounding allowance is <1e−50. This bounds truncation, not runtime
floating point. For negative powers ≥−1 weight by 1/x, integrate x times
the test, requiring M−r>1: an inverse Gram diagonal is inverse χ² with
M−r+1 degrees (project one row off the others), so E Σ 1/x =
r(Mr−2)/(M−r−1) by radial independence and the gamma integral.
