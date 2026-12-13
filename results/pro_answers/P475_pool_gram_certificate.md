## Verdict

| Part | Status | Result |
|---|---|---|
| 1. Uniform relative \(10^{-3}\) certificate | **REFUTED** | The polynomial class admits arbitrarily severe cancellation. This is an obstruction even with exact inputs. |
| 1. Practical certificate with a computable acceptance test | **PROVED**, under the hypotheses below | Fewer than \(8.5\times10^7\) floating-point operations, including exponential evaluation, for \(m\le16,\ K\le3\). |
| 2. Rounding certificate | **PROVED**, under the hypotheses below | Binary64 suffices for the quadrature itself. Only the final enclosure and acceptance test require outward rounding. |

The practical result is the following. Write \(A\) for an upper bound on the input coefficient \(\ell^1\) norm and \(\widehat B\) for the maximum absolute computed degree-eight symmetric Bernstein coefficient. The algorithm below returns a midpoint \(\widehat F\) and a certified radius

\[
\boxed{
R=7.0\,10^{-12}\widehat B+2.0\,10^{-14}A+2^{-500}.
}
\tag{1}
\]

Thus, ignoring only the explicitly outward-rounded endpoint operations,

\[
\boxed{|\widehat F|\ge2001R}
\tag{2}
\]

suffices for an enclosure whose **full width** is at most \(10^{-3}|F|\). For relative midpoint error \(10^{-3}\), replace \(2001\) by \(1001\).

At \(A=\widehat B=10^7\), the full-width test requires approximately \(|\widehat F|\ge0.14048\). Bernstein cancellation can improve this considerably.

I tested the method at the requested sizes. One deliberately cancellation-heavy example with \(m=8,K=2,A>8.5\,10^6\) passes the full-width test with relative width \(7.55\,10^{-4}\). Changing its constant coefficient by \(0.01\) makes the same certificate miss the target by a factor of \(8.06\).

The distinction is essential to interpreting the result.

---

# 1. Why the unconditional request is false

### 1.1 Explicit binary64 counterexample

Take \(m=8,\ K=2,\ d_1=d_2=w_1=w_2=4\), and

\[
H(p)=(p_1-p_2)^8,\qquad \sigma=2^{-150}.
\]

All these inputs are exactly representable in binary64. The coefficient norm is \(256\).

For any logits,

\[
|p_1-p_2|
\le\left|\tanh\frac{t(a_1-a_2)}2\right|
\le \frac{t|a_1-a_2|}{2}.
\]

Consequently,

\[
\begin{aligned}
0<F
&\le \sigma^8
\left(\mathbb E(\chi_4/2)^8\right)^2
\frac{\mathbb E(a_1-a_2)^8}{2^8}\\
&=2^{-1200}(7.5)^2\frac{105}{16}\\
&=369.140625\,2^{-1200}
<2^{-1191}.
\end{aligned}
\]

The smallest positive binary64 number is \(2^{-1074}\). Any enclosing interval with binary64 endpoints therefore has relative width greater than \(2^{117}\).

This counterexample misses the requested relative width by a factor exceeding \(10^3\,2^{117}\), regardless of the number of quadrature nodes.

An extended-exponent representation fixes this particular obstruction.

### 1.2 Cancellation remains an obstruction with exact real arithmetic

For a simple example at ordinary scales, put

\[
H_c(p)=4p_1p_2-c,\qquad m=2,\quad K=1,\quad d=w=4.
\]

Let \(f(\sigma)=\mathbb E[4p_1p_2]\). Then

\[
F_c=f(\sigma)-c.
\]

The coefficient norm is at most \(5\) for \(0<c<1\). Both signs of \(F_c\), as well as zero, occur arbitrarily close together.

There is a stronger obstruction than poor conditioning here. In the usual bounded arithmetic decision-tree model, even a uniform relative-error algorithm using **exact real** arithmetic and elementary functions cannot solve this family in any fixed finite operation budget.

I give the proof because a small denominator alone does not establish that assertion.

**Computational hypothesis.** The algorithm is a finite decision tree using arithmetic, comparisons, and elementary functions such as exponentials, logarithms and roots. Constants can be arbitrary. More generally, the argument applies to analytic primitives whose partial derivatives belong to a finitely generated differential field of elementary intermediates. An oracle returning the desired integral is excluded.

Set \(z=\sqrt2/\sigma\). If \(X=\chi_4 Z\), with \(Z\) a standard normal independent of \(\chi_4\), then

\[
\mathbb E e^{iuX}=(1+u^2)^{-2},
\qquad
\rho_X(x)=\frac{(1+|x|)e^{-|x|}}4.
\]

Fourier inversion, or convolution of two Laplace densities, gives the second identity. Hence

\[
f(z)=\frac12\int_0^\infty(1+x)e^{-x}
                \operatorname{sech}^2(x/(2z))\,dx.
\]

Define

\[
B(z)=\int_0^1\frac{u^z}{1+u}\,du.
\]

Substitution \(x=zy\) and integration by parts give

\[
L(z)=\int_0^\infty e^{-zy}\operatorname{sech}^2(y/2)\,dy
=2-4zB(z)
\]

and

\[
f(z)=\frac z2(L-zL')=z+2z^3B'(z).
\tag{3}
\]

I claim that \(B\) satisfies no nonzero algebraic differential equation over \(\mathbb C(z)\). Indeed,

\[
B(z+2)-B(z)=r(z)=\frac1{z+2}-\frac1{z+1}.
\]

If there were a differential polynomial relation, choose one \(P(z,Y_0,\ldots,Y_s)\) with least leading monomial in graded lexicographic order, normalized to be monic. The polynomial

\[
P(z+2,Y_0+r,\ldots,Y_s+r^{(s)})-P(z,Y_0,\ldots,Y_s)
\]

would be another relation with smaller leading monomial. It must vanish identically.

Its highest homogeneous degree shows that the highest homogeneous part of \(P\) has rational, two-periodic coefficients, hence constant coefficients. Comparing the next homogeneous degree yields a rational function \(a\) satisfying

\[
a(z+2)-a(z)=\sum_{j=0}^s c_jr^{(j)}(z)
\]

for some constants \(c_j\), not all zero. This is impossible. At the highest occurring pole order, the sum of Laurent coefficients over the orbit \(-1+2\mathbb Z\) vanishes for the left side by telescoping. The right side has exactly one nonzero such coefficient.

Equation (3) now proves that \(f\) is differentially transcendental as well.

A relative-error enclosure of width less than \(|F_c|\) determines the sign of \(f(z)-c\) whenever it is nonzero. A finite elementary decision tree deciding this sign must have a branch boundary containing an open arc of the graph \(c=f(z)\). To see this, follow its comparisons along the graph, restricting to a smaller open arc whenever necessary. A comparison that is nonzero there has locally constant sign. A comparison identically zero in a neighborhood can be bypassed. If no nontrivial analytic equality occurs, the output has locally constant sign across the graph, which is impossible.

Such a boundary supplies an analytic elementary expression \(G(z,c)\) vanishing on the arc. Taking the lowest necessary number of \(c\)-derivatives supplies an expression with \(G_c\ne0\) on a smaller arc. Implicit differentiation gives

\[
f'=-G_z/G_c.
\]

The field generated by \(z,f\) and the finitely many elementary intermediates is closed under differentiation along that arc. Its finite transcendence degree forces an algebraic differential relation for \(f\), contradicting the preceding proof.

Thus even exact elementary arithmetic does not remove the need for a separation hypothesis or an acceptance test. This result concerns a conventional fixed-cost arithmetic model. An unrestricted model with uncharged arbitrary-precision or special-function oracles would require a separate complexity specification.

---

# 2. A practical certificate

## 2.1 Extra hypotheses

For the explicit operation and error bounds below I assume

* \(1\le m\le16\), \(1\le K\le3\).
* Integer widths \(4\le w_i\le64\) and integer shifted degrees
  \[
  w_i\le d_i\le w_i+16.
  \]
* Independent chi variables and independent standard Gaussian logits.
* Exact binary64 input coefficients and \(\sigma\), with \(0<\sigma\le4\).
* A collected polynomial representation, at most one coefficient per monomial.
* IEEE binary64 round-to-nearest, gradual underflow, and the summation and exponential implementations specified below.
* Flops count real additions, subtractions, multiplications, divisions and exponential-kernel arithmetic. Index generation, integer operations, memory accesses and comparisons are excluded. An FMA counts as two flops.

The degree shift bound is an extra hypothesis. The question does not give a numerical upper bound on the shifts.

The certificate treats one \(H\). Its quadrature weights can be reused for arbitrarily many polynomials at the same distribution parameters.

## 2.2 Compress the polynomial to 22 coefficients

Let \(\lambda\) be a partition padded with zeros to length \(m\). Define

\[
M_\lambda=\frac{m!}{\prod_{j=0}^{8} n_j(\lambda)!},
\]

where \(n_j(\lambda)\) is the number of parts equal to \(j\).

For each degree \(r\le8\), sum the input monomial coefficients sharing the same sorted exponent vector. Call this sum \(C_\lambda\).

Exchangeability allows replacement of \(H\) by its permutation average without affecting its expectation.

Construct Bernstein coefficients recursively, starting with the constant coefficient \(b^{(0)}\). For \(|\alpha|=r\),

\[
b^{(r)}_{\mathrm{sort}(\alpha)}
=
\frac{C_{\mathrm{sort}(\alpha)}}
{M_{\mathrm{sort}(\alpha)}\binom r\alpha}
+
\sum_{i:\alpha_i>0}
\frac{\alpha_i}{r}\,
b^{(r-1)}_{\mathrm{sort}(\alpha-e_i)}.
\tag{4}
\]

Missing input coefficients are zero. The recursion follows by multiplying the degree-\((r-1)\) polynomial by \(\sum p_i=1\).

Set \(b_\lambda=b^{(8)}_\lambda\), and let \(B=\max_\lambda|b_\lambda|\).

If \(N\mid p\sim\operatorname{Multinomial}(8,p)\),

\[
H_{\rm sym}(p)=\mathbb E[b_{\mathrm{sort}(N)}\mid p].
\tag{5}
\]

In particular, \(\|H_{\rm sym}\|_\infty\le B\). There are only \(p(8)=22\) possible partitions, fewer when \(m<8\).

All subsequent quadrature computes one probability vector \(P\), independently of the coefficient magnitudes.

\[
F=\sum_\lambda b_\lambda P_\lambda.
\tag{6}
\]

This conversion is responsible for much of the improvement in both error bounds and cost.

---

## 2.3 One-dimensional distribution of the random scale

Use log-chi variables

\[
v_i=\log(\chi_{d_i}/\sqrt{w_i}).
\]

Their densities are

\[
g_i(v)=
\frac{2(w_i/2)^{d_i/2}}{\Gamma(d_i/2)}
\exp\left(d_i v-\frac{w_i}2e^{2v}\right).
\tag{7}
\]

Thus the density of \(\log(t/\sigma)\) is the ordinary convolution of the \(g_i\).

The following discrete convolution avoids both Gamma-function evaluations and continuous density interpolation.

Choose

\[
(H,L,h)=
\begin{cases}
(3/64,1,3/64),&K=1,\\
(1/16,4,1/64),&K=2,3.
\end{cases}
\]

On the lattice \(v=jh\), form arrays

\[
a_i[j]=\exp(\beta_i(jh)),
\qquad
\beta_i(v)=d_iv-\frac{w_i}{2}e^{2v}.
\]

Use indices from \(-9/h\) through \(\lceil2/h\rceil\). Set an entry to zero if its computed \(\beta_i<-128\).

Perform ordinary discrete convolution of the \(K\) arrays. Keep only entries with index divisible by \(L\), and only those satisfying

\[
-14\le kh\le4.5.
\]

For \(K=1\) the original array endpoints already provide the tighter range.

Normalize the retained array to sum to one. Its entries are outer weights \(W_k\), with nodes

\[
T_k=\sigma e^{kh}.
\tag{8}
\]

Only **297 outer nodes** are ever required.

### Proof of the outer discretization bound

Write \(P(T)\) for the conditional probability vector from (5). As a function of \(\log T\), it has an analytic continuation obtained by integrating against the Gaussian density with complex scale. For \(|\theta|<\pi/4\),

\[
\|P(Te^{i\theta})\|_1
\le \cos(2\theta)^{-m/2}.
\tag{9}
\]

Indeed, take absolute values of the complex Gaussian density on the real-logit integration domain. The conditional multinomial probabilities sum to one there.

Likewise,

\[
\int_{\mathbb R}|g_i(v+i\theta)|\,dv
=\cos(2\theta)^{-d_i/2}.
\tag{10}
\]

The retained infinite lattice, before truncation, has reciprocal frequencies

\[
\frac{2\pi}{H}(b_1,\ldots,b_K),
\qquad b_1\equiv\cdots\equiv b_K\pmod L.
\]

This follows by expanding the congruence indicator into its \(L\) discrete Fourier characters and applying one-dimensional Poisson summation in each coordinate.

Every nonzero reciprocal vector has \(\ell^1\) length at least \(K\). Shift each nonzero frequency coordinate by imaginary magnitude \(1/(2K)\) in its decaying direction. Equations (9)–(10) give the error bound

\[
E_{\rm lattice}
\le
\cos(1)^{-8}\cos(1/K)^{-40K}
\frac{(2Kq)^K}{1-2Kq},
\qquad q=e^{-\pi/(KH)}.
\tag{11}
\]

Here the number of integer vectors of \(\ell^1\) length \(j\) was bounded by \((2K)^j\). The analytic-strip bounds give absolute convergence of the Fourier sums and justify the contour shifts.

Numerically,

| \(K\) | Bound from (11) |
|---:|---:|
| 1 | \(1.07\,10^{-16}\) |
| 2 | \(1.13\,10^{-14}\) |
| 3 | \(3.93\,10^{-15}\) |

### Outer truncation

For the individual lower tails, stochastic domination by \(\chi_{w_i}\) and the chi-square Chernoff bound give

\[
\Pr(v_i<-9)\le e^{-34}.
\]

For the upper tails, use the chi-square moment generating function at \(1/4\):

\[
\Pr(v_i>2)
\le 2^{d_i/2}e^{-w_i e^4/4}
\le2^{10}e^{-e^4}.
\]

Both densities are monotone in their respective omitted tails. The discarded lattice sums are consequently bounded by the corresponding integrals.

For use in the product-tail estimates, the individual fine-lattice mass has relative error at most

\[
\frac{2\cos(1)^{-40}}{e^{\pi/h}-1}
<7.8\,10^{-19}.
\tag{12}
\]

This remains true after tilting a density by a chi power or changing its positive scale parameter, provided the resulting degree is between \(1\) and \(80\).

For the lower product tail,

\[
\mathbb E e^{-3v_i}\le\sqrt{8\pi}.
\]

The maximum occurs at \(d_i=w_i=4\). For \(d_i=w_i\), monotonicity in \(w_i\) follows from convexity of \(x^{-3/2}\) applied to sample means of independent squared normals. Increasing the degree only decreases the inverse moment.

Markov's inequality on the fine lattice therefore bounds the discarded mass below \(-14\) by

\[
4e^{-42}(\sqrt{8\pi})^3(1+10^{-17})^3
<2.90\,10^{-16}.
\]

For the upper product tail, the arithmetic-geometric mean inequality gives

\[
\sum_i\frac{\chi_{d_i}^2}{w_i}>K e^{9/K}
\quad\text{if}\quad \sum_i v_i>4.5.
\]

Also,

\[
\mathbb E\exp\left(\frac{3\chi_{d_i}^2}{2w_i}\right)
=(1-3/w_i)^{-d_i/2}\le2^{20}.
\]

The corresponding discrete bound is

\[
4\exp\left(20K\log2-\frac32Ke^{9/K}\right)
(1+10^{-17})^3
<2.58\,10^{-21}.
\]

The factor \(4\) bounds the cost of restricting the fine lattice to its congruence class.

The entry cutoff \(\beta_i<-128\) contributes less than \(10^{-35}\). For example, even allowing a cutoff at \(-127\), each fine array contains at most 705 entries and its origin has unnormalized mass at least \(e^{-32}\).

Combining these bounds, the unnormalized vector has \(\ell^1\) error below \(3.5\,10^{-14}\). Normalizing a nonnegative vector with \(\ell^1\) error \(\epsilon\) relative to a probability vector costs at most another \(\epsilon\).

I use the rounded-up outer error allowance

\[
\boxed{E_{\rm outer}=8\,10^{-14}.}
\tag{13}
\]

---

## 2.4 Conditional softmax calculation

This is the main computational saving.

For \(k=0,\ldots,8\), define

\[
f_k(y)=\exp(-e^y/m)\frac{(e^y/m)^k}{k!},
\qquad
U_k(s,T)=\mathbb E_Z f_k(s+TZ).
\]

The exact pattern probability is

\[
\boxed{
P_\lambda(T)
=8M_\lambda\int_{\mathbb R}
\prod_{i=1}^m U_{\lambda_i}(s,T)\,ds.
}
\tag{14}
\]

To prove it, condition on the logits \(x_i\), put \(S=\sum_i e^{x_i}/m\), and substitute \(r=e^s S\). The product of Poisson probabilities integrates to

\[
\frac{\Gamma(8)}{\prod_i\lambda_i!}
\prod_i p_i^{\lambda_i}.
\]

Multiplication by \(8M_\lambda\) produces precisely the grouped multinomial probability.

The same nine functions \(U_0,\ldots,U_8\) serve all 22 patterns.

### Lattices and finite ranges

Set

\[
D=3/16.
\]

For each outer node \(T\ge2^{-30}\), choose

\[
\delta=
\begin{cases}
D,&T\ge1,\\
D/2^j,&T<1,
\end{cases}
\]

where in the second case \(j\ge1\) is the smallest integer satisfying \(\delta\le T/2\).

Choose

\[
\begin{aligned}
b&=D\max\left(1,\left\lfloor\frac{T}{5.25D}\right\rfloor\right),\\
N&=\lceil9T/\delta\rceil,\qquad X=N\delta,\\
J&=\left\lceil\frac{X+4.5}{b}\right\rceil.
\end{aligned}
\tag{15}
\]

Use Gaussian weights and Gamma-coordinate nodes

\[
g_j=\exp\left(-\frac12(j\delta/T)^2\right),\qquad
s_l=lb,
\]

with \(-N\le j\le N\), \(-J\le l\le J\).

For each \(l\), compute

\[
u_k(l)=\sum_{j=-N}^N g_j f_k(s_l+j\delta).
\tag{16}
\]

Form

\[
Q_\lambda=M_\lambda
\sum_{l=-J}^{J}
u_0(l)^{n_0(\lambda)}
\prod_{i:\lambda_i>0}u_{\lambda_i}(l).
\tag{17}
\]

Normalize by \(\sum_\lambda Q_\lambda\). The omitted Gaussian normalization, the factor \(8\), and the factor \(b\) are common to all patterns and cancel.

For \(T<2^{-30}\), use the uniform-softmax probabilities directly:

\[
P_\lambda(0)=
\frac{M_\lambda\binom8\lambda}{m^8}.
\tag{18}
\]

### Essential shortcut for (16)

Use the following replacements, with \(y=s_l+j\delta\) and \(\mu=e^y/m\).

| Condition | Replacement |
|---|---|
| \(k=0,\ y<-50\) | \(f_0=1\) |
| \(k>0,\ y<-50/k\) | \(f_k=0\) |
| \(y>8\) or computed \(\mu>128\) | \(f_k=0\) |

The \(f_0=1\) portion is a prefix sum of Gaussian weights. Use a binary sum tree for these queries.

Cache the remaining \(f_k\) values indexed by the dyadic number \(y\). The spacing \(b\) is always an integer multiple of \(\delta\), so no interpolation is involved.

Generate the nine values at a given \(y\) using

\[
f_0=e^{-\mu},\qquad f_k=f_{k-1}\mu/k.
\tag{19}
\]

The active length of dot product \(k\) is at most

\[
W_k(N,\delta)=
\min\left(2N+1,\
1+\left\lfloor
\frac{50/\max(1,k)+8}{\delta}
\right\rfloor\right).
\tag{20}
\]

This bound is particularly important at large \(T\).

---

# 3. Proof of the conditional error bounds

Throughout this section errors are \(\ell^1\) errors of probability vectors, before applying \(b_\lambda\).

## 3.1 Gamma-coordinate discretization

For fixed logits, the sum of the pattern integrands in (14) is a translated log-Gamma density of shape eight.

Its Fourier transform in \(s\), divided by its total integral, has modulus

\[
G(\omega)=\frac{|\Gamma(8+i\omega)|}{\Gamma(8)}
=
\sqrt{\frac{\pi\omega}{\sinh(\pi\omega)}
\prod_{r=1}^7\left(1+\frac{\omega^2}{r^2}\right)}.
\tag{21}
\]

The formula follows from the Gamma recurrence and reflection identity.

The average logit \(\bar x\) is independent of the centered logits and has variance \(T^2/m\). Its translation of \(s\) adds the Fourier attenuation \(e^{-\omega^2T^2/(2m)}\).

Consequently the entire pattern-vector error is bounded by

\[
E_s\le
2\sum_{\nu\ge1}
G(2\pi\nu/b)
\exp\left(-\frac{2\pi^2\nu^2T^2}{mb^2}\right).
\tag{22}
\]

For \(b=D\), the first term without Gaussian attenuation is \(4.00740\,10^{-15}\). Successive terms are bounded geometrically using the ratio \(2^{7.5}e^{-\pi^2/D}\).

For \(b>D\), use \(G\le1\) and \(T/b\ge5.25\), giving

\[
E_s\le
\frac{2e^{-2\pi^2(5.25)^2/16}}
{1-e^{-2\pi^2(5.25)^2/16}}
<3.42\,10^{-15}.
\]

Thus

\[
\boxed{E_s<4.1\,10^{-15}.}
\tag{23}
\]

## 3.2 Gaussian-coordinate discretization

This step avoids derivative bounds growing like high powers of \(T\).

For a nonzero Gaussian reciprocal frequency, shift the corresponding real-logit coordinate by imaginary magnitude \(\theta\), with \(0<\theta<\pi/2\).

The Gaussian modulus incurs a factor \(e^{\theta^2/(2T^2)}\). For the Poisson factors,

\[
|f_k(y+i\theta)|
=(\cos\theta)^{-k} f_k(y+\log\cos\theta).
\tag{24}
\]

For unshifted factors the same right side is an upper bound. Since \(\sum_i\lambda_i=8\), the product incurs just \((\cos\theta)^{-8}\).

Apply Poisson summation in all Gaussian coordinates, then sum the shifted \(s\)-lattice using (22), which holds uniformly under translation. The result is

\[
E_x\le
(1+E_s)(\cos\theta)^{-8}
\left[
\left(
1+\frac{2e^{\theta^2/(2T^2)}}{e^{2\pi\theta/\delta}-1}
\right)^m-1
\right].
\tag{25}
\]

For \(T\ge1\), choose \(\theta=1.33\). The maximum occurs at \(T=1,\delta=D,m=16\), giving \(3.265\,10^{-13}\).

For \(T<1\), choose \(\theta=\min(1,6T)\). When \(\theta=1\), use \(\delta\le D/2\) and \(1/(2T^2)\le18\). Otherwise use \(T/\delta\ge2\). Both yield bounds below \(4\,10^{-18}\).

A uniform allowance is

\[
\boxed{E_x<3.27\,10^{-13}.}
\tag{26}
\]

## 3.3 Gaussian truncation

The omitted one-dimensional normalized Gaussian lattice mass is at most

\[
\operatorname{erfc}(9/\sqrt2).
\]

The full normalized one-dimensional lattice mass differs from one by at most

\[
\frac{2e^{-8\pi^2}}{1-e^{-8\pi^2}},
\]

since \(\delta/T\le1/2\).

A unimodal probability density \(q\) has trapezoidal mass at most \(1+b\sup q\). The log-Gamma density of shape eight has supremum less than \(2\).

Here \(T<361\), hence \(1+2b<139\). Applying a union bound to the omitted Gaussian coordinates gives

\[
E_{x,\mathrm{tail}}
\le16(139)\operatorname{erfc}(9/\sqrt2)(1+10^{-32})
<5.1\,10^{-16}.
\tag{27}
\]

## 3.4 Gamma-coordinate truncation

For retained Gaussian nodes,

\[
\left|\log\left(\frac1m\sum_i e^{x_i}\right)\right|\le X.
\]

The \(s\)-range in (15) therefore leaves a margin of at least \(4.5\) at both ends of the translated log-Gamma density.

Monotonicity of the omitted tails gives

\[
E_{s,\mathrm{tail}}
\le
\frac{e^{-36}}{8!}
+
e^{-e^{4.5}}\sum_{r=0}^7\frac{e^{4.5r}}{r!}
<5.8\,10^{-21}.
\tag{28}
\]

## 3.5 Poisson table cutoffs

Every replacement in the shortcut changes a scalar Poisson probability by at most \(e^{-50}\).

For the upper cutoff, even allowing a rounded \(\mu\) to trigger the cutoff when the true value is \(127\),

\[
e^{-127}127^8/8!<e^{-50}.
\]

For the lower cutoffs use \(1-e^{-\mu}\le\mu\) and \(e^{-\mu}\mu^k/k!\le e^{ky}\).

The \(\ell^1\) perturbation of each nine-component vector is therefore at most \(9e^{-50}\). The product-vector telescoping inequality, together with

\[
b(2J+1)<6720,
\]

gives

\[
E_{\rm cutoff}
\le8(6720)(16)(9)e^{-50}(1+10^{-17})
<1.50\,10^{-15}.
\tag{29}
\]

## 3.6 Small scales and rounding of the scale node

For an ordered sequence of eight categorical observations, its log probability \(\ell\) satisfies

\[
|\ell'|\le16\|a\|_\infty,\qquad
|\ell''|\le8\|a\|_\infty^2.
\]

Using \(P''=P((\ell')^2+\ell'')\), summing over sequences and averaging gives

\[
\|P''(T)\|_1\le264m\le4224.
\]

Symmetry gives \(P'(0)=0\), so the replacement (18) introduces at most

\[
2112\,2^{-60}<1.84\,10^{-15}.
\tag{30}
\]

For relative perturbations of \(T\), differentiation of the Gaussian scale density gives

\[
\left\|\frac{dP}{d\log T}\right\|_1
\le\mathbb E|\chi_m^2-m|
\le\sqrt{2m}.
\tag{31}
\]

The exponential kernel below and one multiplication give relative error in \(T\) at most \(5.1u\), where \(u=2^{-53}\). Thus the node-rounding contribution is below \(3.3\,10^{-15}\).

For \(\sigma<2^{-38}\), all retained nodes satisfy \(T<2^{-30}\), so they can be replaced directly by (18), without computing potentially underflowing products.

## 3.7 Combined analytic error

The nonnormalized conditional error from (23), (26)–(29) is below \(3.4\,10^{-13}\).

Normalization at most doubles this. Including (30)–(31) and the outer error (13), a convenient uniform bound is

\[
\boxed{
\|P_{\rm computed,exact\ arithmetic}-P_{\rm true}\|_1
<8\,10^{-13}.
}
\tag{32}
\]

The scale-node rounding allowance is already included here.

---

# 4. Operation count

The following count includes computing the quadrature from scratch. It assumes no precomputed numerical tables beyond the 32 exponential constants described in Section 5.

Define

\[
S=2J+1,\qquad W=\sum_{k=0}^8W_k(N,\delta).
\]

The nine dot products cost at most \(2SW\) flops.

The powers of \(u_0\), grouped products, multiplicity factors and sums over \(s\) cost at most \(240S\) flops. Each nonzero-part pattern contains at most eight factors.

## 4.1 Verification of the worst-case node counts

The following short integer/rational computation reproduces the upper bounds. `floor`, `ceil` and the arithmetic in this counting code are exact.

```python
from fractions import Fraction as F
from math import ceil, floor

D = F(3, 16)

def caps(a, b, d):
    N = ceil(9*b/d)
    step = D * max(1, floor(a/(D*F(21, 4))))
    S = 1 + 2*ceil((N*d + F(9, 2))/step)
    W = sum(
        min(2*N+1, 1+floor((F(50, max(1, k))+8)/d))
        for k in range(9)
    )
    return S, S*W, N

def upper_counts(A, V, P):
    small = (67, 67*73*9, 36)
    bins = []

    for left, right, d in [
        (D, F(1), D/2),
        (F(1), F(V), D)
    ]:
        a = left
        while a < right:
            b = min(a*F(A+1, A), right)
            bins.append(caps(a, b, d))
            a = b

    return tuple(
        P*v + sum(max(0, z[i]-v) for z in bins)
        for i, v in enumerate(small)
    )

print(upper_counts(17, 361, 297))
print(upper_counts(21, 31, 236))
```

The outputs are

| Case | \(\sum S\) | \(\sum SW\) | \(\sum N\) |
|---|---:|---:|---:|
| \(K=2,3\) | 26,519 | 26,690,624 | 335,393 |
| \(K=1\) | 21,916 | 21,601,366 | 38,384 |

To justify the counting code, the scale nodes are geometrically spaced. Each bin has log width strictly below the log-node spacing, since

\[
\log(18/17)<1/16,\qquad
\log(22/21)<3/64.
\]

Each bin therefore contains at most one node. Its upper endpoint bounds \(N\), and its lower endpoint bounds the reciprocal \(s\)-spacing from above.

Below \(D\), one always has \(N\le36,\ S\le67\). The code charges all nodes the small-scale bound and adds each positive excess over that bound.

## 4.2 Total cost

The Gaussian weights are symmetric, so only \(N\) positive-index weights are needed.

For the Poisson tables, the two largest spacings require at most 1,240 tabulated \(y\) values together. Below \(T=D\), the number of smaller dyadic spacings is bounded by 29, each with at most \(67\cdot73\) possible arguments. This deliberately overcounts repeated arguments.

Using the 20-flop exponential kernel below gives

| Work | Worst-case flops |
|---|---:|
| Nine Poisson/Gaussian dot products | 53,381,248 |
| Pattern products and accumulation | 6,364,560 |
| Gaussian table, 24 flops per positive node | 8,049,432 |
| Poisson tables, 57 flops per argument | 8,155,503 |
| Binary trees and prefix queries | 1,766,974 |
| Two direct chi-array convolutions | 2,980,740 |
| Chi weights | 100,000 |
| Dense input grouping and degree elevation | 750,000 |
| Normalizations, outer sums and remaining scalar arithmetic | 2,000,000 |
| **Total, rounded up** | **\(8.36\,10^7\)** |

The direct convolution count uses lengths \(705,705,1409\). The input count uses

\[
\binom{16+8}{8}=735471
\]

possible monomials of total degree at most eight.

The remaining scalar allowance includes normalization of at most 297 vectors of at most 22 elements, generation of scale and panel parameters, and the final 22-term sum. It substantially exceeds their direct arithmetic counts.

This leaves approximately \(1.64\,10^7\) flops of margin under the requested budget.

---

# 5. Floating-point certificate

## 5.1 Exponential evaluation

A system `exp` with no specified accuracy guarantee cannot be assumed to have a rigorous error bound. Here is a sufficient small kernel with a reproducible bound.

All its arguments lie in \([-128,8]\).

Use

\[
c=\log(2)/32,\qquad
c_h=2^{-32}\lfloor2^{32}c\rfloor,\qquad
c_l=\operatorname{RN}(c-c_h).
\]

The binary64 constants in hexadecimal are

```text
c_h    0x1.62e42fc000000p-6
c_l    0x1.7d1cf79abc9e4p-33
1/c    0x1.71547652b82fep+5
```

Store the 32 correctly rounded constants \(L_j=2^{j/32}\).

```text
k = nearest_integer(x * inv_c)
r = (x - k*c_h) - k*c_l

p = 1/720
p = 1/120 + r*p
p = 1/24  + r*p
p = 1/6   + r*p
p = 1/2   + r*p
p = 1     + r*p
p = 1     + r*p

return scale_by_power_of_two(p * L[k mod 32], floor(k/32))
```

The divisions in the Horner coefficients are compile-time correctly rounded constants.

The integer \(k\) has magnitude below 6000. The product \(kc_h\) is exact, and the first subtraction is exact by Sterbenz's lemma, with the zero case immediate. The second subtraction gives a reduced-argument error below \(0.012u\) in absolute value. Also \(|r|<0.011\).

The degree-six Taylor remainder has relative magnitude bounded by

\[
e^{0.022}\frac{0.011^7}{7!}<0.036u.
\]

For Horner rounding, expanding each coefficient's multiplication path bounds the relative error by

\[
e^{0.011}
\sum_{j=0}^6\gamma_{2j+2}\frac{0.011^j}{j!},
\qquad
\gamma_n=\frac{nu}{1-nu}.
\]

The constant term is exactly \(1\) and undergoes only the final addition, so its \(\gamma_2\) contribution can be replaced by \(u\). The resulting Horner bound is below \(1.10u\).

Including the table constant, final multiplication and argument reduction gives the conservative specification

\[
\boxed{
|\widehat{\exp}(x)/e^x-1|\le4u.
}
\tag{33}
\]

The power-of-two scaling is exact on this range. The kernel costs at most 20 flops, counting the integer rounding and final scaling as one operation each.

The 32 constants can be certified once by integer bisection of the equations \(L_j^{32}=2^j\).

## 5.2 Summation and arithmetic rules

Use pairwise binary-tree summation for every long sum, including

* coefficient groups,
* convolution entries,
* Gaussian/Poisson dot products,
* pattern sums across panels,
* outer sums.

For the \(f_0=1\) region, construct a binary tree of Gaussian weights and express a prefix as a disjoint union of at most 16 tree nodes. Sum those nodes pairwise.

The longest raw Gaussian array has fewer than \(2^{16}\) entries.

Use integer indices for \(s_l+j\delta\) and the table cutoffs. The dyadic arguments on the retained scale range are exactly representable. Panel selection can likewise use exact integer comparisons of dyadic numbers.

## 5.3 Conditional rounding budget

For a nonzero retained Gaussian sample, its exponent magnitude is at most

\[
(9.5)^2/2=45.125.
\]

One division, squaring and exact halving perturb that exponent by at most \(45.125\gamma_3\). With (33), the relative Gaussian-weight error is below \(150u\).

For the Poisson table, \(\mu=e^y/m\) has relative error below \(5.1u\). On the retained range \(\widehat\mu\le128\),

\[
|\widehat\mu-\mu|<654u.
\]

Including the exponential and eight recurrence steps in (19) bounds the relative error of a nonzero tabulated probability by \(720u\).

The following are conservative relative-error bounds for nonnegative intermediates, with underflow handled separately below.

| Quantity | Bound |
|---|---:|
| Gaussian weight | \(150u\) |
| Nonzero Poisson table entry | \(720u\) |
| Dot product including prefix tree | \(950u\) |
| Pattern sum \(Q_\lambda\) | \(15300u\) |
| Normalized conditional probability vector, \(\ell^1\) | \(31000u\) |

For example, the pattern products contain at most 16 scalar factors. Expanding the powers of \(u_0\) as repeated multiplication gives an error bounded by

\[
(1+950u)^{16}(1+u)^{25}-1<15300u.
\]

The elementary normalization inequality for nonnegative entries with relative error \(\epsilon\) is

\[
\left\|\frac{\widehat q}{\sum\widehat q}
-\frac{q}{\sum q}\right\|_1
\le \frac{2\epsilon}{1-\epsilon},
\]

plus the stated summation and division rounding.

## 5.4 Outer-weight rounding

Compute \(d_iv\) exactly, using the dyadic grid and integer degree.

For a retained weight, \(\widehat\beta_i\ge-128\) implies

\[
\frac{w_i}{2}e^{2v}<290.
\]

Equation (33), multiplication and subtraction therefore give absolute exponent error below \(1600u\). Allowing for the subsequent exponential yields a relative weight error below \(1700u\).

Three factors, pairwise convolution sums and normalization give an outer-weight \(\ell^1\) error below \(10400u\).

The omitted cutoff entries remain covered by Section 2.3.

## 5.5 Coefficient rounding and final dot product

The coefficient recursion (4) consists of division by positive integers, convex combinations and addition of the new degree contribution.

For exact arithmetic, the absolute contribution of any input coefficient to any final Bernstein coefficient is at most its magnitude. Pairwise grouping has depth at most 20. Expanding (4) through eight degrees adds fewer than 80 arithmetic operations on any coefficient path.

Consequently,

\[
\max_\lambda|\widehat b_\lambda-b_\lambda|
\le\gamma_{100}A+\text{underflow allowance}.
\tag{34}
\]

The final 22-term pairwise dot product contributes at most \(\gamma_6\widehat B\) when the probabilities sum exactly to one, with the already bounded probability perturbation supplying the corresponding negligible cross term.

## 5.6 Underflow

An additive error allowance is needed when the usual relative-error model reaches subnormals. Use

\[
|\operatorname{fl}(x)-x|
\le u|x|+2^{-1074}.
\]

The Gaussian and retained Poisson samples and their individual dot-product terms are normal. In particular, the Poisson cutoffs imply retained nonzero samples exceed \(e^{-212}\), and the Gaussian samples exceed \(e^{-46}\).

Small pattern products can underflow. A direct absolute propagation bound suffices.

* Each raw \(u_k\) is below \(4\,10^4\).
* A pattern contains at most 16 factors.
* Its multiplicity is at most \(16^8\).
* There are fewer than 250 panels at a given scale and at most 22 patterns.
* The raw conditional normalization denominator is greater than \(10^{-3}\), by its exact scaling in (14)–(17) and the discretization bounds.
* The unnormalized outer denominator is at least \(e^{-96}\), from the origin entry.

Even charging every underflow error a subsequent amplification of

\[
10^8(4\,10^4)^{16}16^8\,10^3e^{96}10^7
\]

gives less than \(2^{-500}\) after multiplication by \(2^{-1074}\). The coefficient recursion is also covered by this allowance, since its propagation uses convex combinations apart from its additive degree contributions.

## 5.7 Combining all errors

Combining (32), (34) and the arithmetic budgets gives

\[
\begin{aligned}
|\widehat F-F|
&\le
\left(8\,10^{-13}+42400u\right)\widehat B
+\gamma_{100}A+2^{-500}\\
&<
7\,10^{-12}\widehat B
+2\,10^{-14}A+2^{-500}.
\end{aligned}
\]

The \(42400u\) allowance includes \(1000u\) beyond the inner and outer probability budgets for the final combinations and cross terms.

This establishes (1).

### Where interval arithmetic is needed

| Step | Required arithmetic |
|---|---|
| Input coefficient norm \(A\) | Known upper bound or upward-rounded absolute sum |
| Equation (4) | Ordinary binary64 with bound (34) |
| Convolution, Gaussian and Poisson tables | Ordinary binary64 with the specified kernel |
| Dot products and normalized probabilities | Ordinary binary64 with the specified sum trees |
| Exponential constants | Certified once |
| Radius (1) | Upward rounding |
| Final interval endpoints | Outward rounding |
| Relative acceptance test | Exact comparison or directed rounding |

The final implementation should compute

\[
L_F=\operatorname{down}(\widehat F-R),\qquad
U_F=\operatorname{up}(\widehat F+R)
\]

and accept if zero is excluded and

\[
1000(U_F-L_F)\le\min(|L_F|,|U_F|),
\tag{35}
\]

using outward rounding on the left.

Equation (35) directly certifies the full-width interpretation of relative error.

---

# 6. Numerical checks at the requested sizes

I ran short in-memory Python checks. The main numerical results are below.

## 6.1 Independent two-slot check

For \(m=2,K=1,d=w=4,\sigma=4\), equation (3) supplies an independent one-dimensional integral for \(H=4p_1p_2\).

| Calculation | Result |
|---|---:|
| Pattern quadrature | \(0.3162494067042463\) |
| Independent integral | \(0.31624940670424645\) |
| Absolute discrepancy | \(1.67\,10^{-16}\) |

At \(z=1\), another exact test is

\[
f(1)=\frac{\pi^2}{6}-1.
\]

This follows from \(B'(1)=-1+\pi^2/12\).

## 6.2 Larger cases

Take \(H=\sum_i p_i^2\). Its exact degree-eight Bernstein coefficients are

\[
b_\lambda=\frac{\sum_i\lambda_i(\lambda_i-1)}{56}.
\]

This supplies an independent check on (4).

| \(m\) | \(K\) | All \(w_i\) | All \(d_i\) | \(\sigma\) | Computed expectation |
|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 4 | 4 | 4 | \(0.5700922010378456\) |
| 16 | 3 | 4 | 4 | 4 | \(0.4422980339378881\) |
| 16 | 3 | 4 | 20 | 4 | \(0.9556677233910286\) |

The largest observed discrepancy of a conditional unnormalized mass from one, restoring its exact common scaling factors, was \(8.11\,10^{-14}\).

The corresponding actual panel-count checks were

| Case | \(\sum S\) | \(\sum N\) | \(\sum SW\) |
|---|---:|---:|---:|
| \(m=8,K=2,\sigma=4\) | 21,919 | 178,190 | 19,992,790 |
| \(m=16,K=3,\sigma=4\) | 22,695 | 290,437 | 21,065,222 |

All are below the proved operation-count bounds.

## 6.3 Cancellation-heavy examples

For these checks I also implemented the specified exponential kernel, binary-tree summation, coefficient elevation and binary64 normalization.

Use \(m=8,K=2,d_i=w_i=4,\sigma=4\), and

\[
H_c(p)=10^6\sum_i p_i^2-c.
\]

For these constants, \(\widehat B=c\) and \(A=8\,10^6+c\), with the decimal inputs interpreted as their nearest binary64 values.

| Quantity | \(c=570092.19\) | \(c=570092.20\) |
|---|---:|---:|
| Computed midpoint | \(0.0110378457794\) | \(0.00103784577732\) |
| Certified radius | \(4.162048\,10^{-6}\) | \(4.162048\,10^{-6}\) |
| Relative full-width bound | \(0.00075443\) | \(0.00805285\) |
| Outcome | **PASS** | **FAIL by \(8.06\times\)** |

For the first case, rounding the displayed endpoints outward, a certified enclosure is

\[
\boxed{
0.0110336837\ \le F\le\ 0.0110420079.
}
\]

For the second case, the method still supplies the valid enclosure

\[
0.0010336837\ \le F\le\ 0.0010420079,
\]

but it cannot certify the requested relative tolerance.

## 6.4 Implementation checks that would falsify the certificate

1. **Uniform limit.** For \(m=2,T=0\), the five partition probabilities in descending partition order must be
   \[
   (2,16,56,112,70)/256.
   \]
2. **Degree elevation.** Applying (4) to \(\sum p_i^2\) must reproduce the collision coefficients above. Applying it to \((\sum p_i)^r\) must yield all ones.
3. **Two-slot integral.** Check the independent value \(0.31624940670424645\) at \(\sigma=4\), and the exact value \(\pi^2/6-1\) at \(\sigma=\sqrt2\).
4. **Normalization.** Restore the common factor \(8b(\delta/(\sqrt{2\pi}T))^m\) to (17). A discrepancy exceeding \(10^{-11}\) from unit mass indicates an implementation error or failed arithmetic assumptions.
5. **Exponential kernel.** Compare against correctly rounded high-precision exponentials on the complete interval \([-128,8]\), especially near range-reduction boundaries. Relative error over \(4u\) invalidates (33). A sample at spacing \(1/128\) had maximum observed error two ulps.
6. **Complexity.** The rational counting code must reproduce the three bounds \(26519,\ 26690624,\ 335393\). Computing full Gaussian-length dot products after their Poisson factors have vanished invalidates the operation budget.
7. **Cancellation.** The two examples in Section 6.3 must give different outcomes under (35).
8. **Extreme scale.** The positive underflow counterexample in Section 1.1 must never be reported as a successful relative certificate merely because the computed midpoint is zero.

---

# 7. Incorporating the \(t^{2q}\) factors

For the expression in the question, there is no need to evaluate large powers of the quadrature nodes.

For each nonnegative integer \(q\), exponential tilting of the chi-square densities yields the exact identity

\[
\boxed{
\mathbb E[t^{2q}H(p)]
=
\sigma^{2q}
\prod_{i=1}^K
\frac{\prod_{j=0}^{q-1}(d_i+2j)}{w_i^q}
\ \mathbb E_{\tilde d}[H(p)],
\qquad
\tilde d_i=d_i+2q.
}
\]

It follows immediately by multiplying the chi density by \(x^{2q}\) and normalizing.

The preceding certificate applies when the resulting degrees satisfy the stated bound \(\tilde d_i\le w_i+16\). Compute the scalar prefactor with outward rounding. For a sum over \(q\), sum the individual interval enclosures outward and apply (35) to the resulting interval.

The operation budget proved here is per distinct scale distribution. Reuse the 22 probabilities for every polynomial sharing that distribution. I have not established a \(10^8\)-flop bound for an unspecified number of distinct shifted distributions.

**The remaining limitation is quantitative.** A lower bound on the final expectation relative to its Bernstein norm, or an actual polynomial passing (35), is sufficient to obtain the requested guarantee. The original hypotheses provide neither. The absolute certificate above meets the computational budget and demonstrates successful relative certification with substantial cancellation, while the uniform relative claim is false.## Referee (2026-12-12, separate Opus referee, end to end against Monte Carlo of the Bartlett definition)

Accepted with corrections; every constant recomputed, all section 6 checks reproduced. C1: P471's coefficients are
exact rationals, so round b_lam once: R = 7.0e-12 B^ + 2^-52 B^ + 2^-500 (the 2e-14 A term reaches 3.4e11 and fails
m = 16, widths (4, 4, 4), sigma = 4 at 6 % width; with C1 1.7e-5). C2: constants assume 4 <= w <= 64 and w <= d <= w +
16 for every width. C3: 3 / 9 / 18 chi laws at K = 1 / 2 / 3 share one inner grid; not P471's compressed (29). C4:
the block layout (P471 section 6) is not covered. 1.2's transcendence argument is a sketch (irrelevant). End to end
(P471 + P475 vs 1e7-sample MC): 20 cases m <= 16, K <= 3, sigma in [0.25, 4], all pass, |z| <= 2.13; 1.3-2.3 s each.
