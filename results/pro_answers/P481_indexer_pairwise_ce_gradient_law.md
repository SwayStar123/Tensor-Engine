# Results

There is a feasibility problem with the specified input cosines. It affects the numerical experiment and the interpretation of the answer.

**REFUTED — the exact-Gram experiment exists at the stated input dimensions.** For \(l\) distinct inputs the proposed Gram matrix is
\[
C_l(\rho)=(1-\rho)I_l+\rho{\bf1}{\bf1}^{T}.
\]
Its eigenvalues are \(1-\rho\), with multiplicity \(l-1\), and \(1+(l-1)\rho\). At both requested values of \(\rho\), its rank is \(l\).

In particular, 63 such key inputs cannot exist in \(\mathbb R^{16}\), and 64 such query inputs cannot exist in \(\mathbb R^{32}\). Requiring zero cross-sequence cosines increases the required ranks further. Multiplying a Cholesky factor by a rectangular Gaussian matrix and normalizing its rows produces a **random sample Gram**, which does not fix this problem.

I use the following interpretation for the numerical results. Generate the Gaussian **projections** with the prescribed covariance matrices, then normalize them exactly as in the question. This is the exact distribution for realizable input Grams, and defines a consistent extension to larger Grams. It is equivalent to increasing the input dimensions sufficiently. The distinction matters if the intended experiment is instead the random-sample-Gram experiment in the original dimensions.

Here is the status of the results.

| Part | Status |
|---|---|
| 1. Independent keys | **PROVED**, including an explicit large-\(n\) remainder |
| 2. Correlated inputs | **PROVED**, exact conditional-integral reduction |
| 3. Correlations | **PROVED** for the formulas and structural zeros. **OPEN** for a universal strict-positivity assertion for unequal nested lengths at zero cosine |
| 4. Regression and ceiling | **PROVED**. Equality of the regression and Jacobian slopes is **REFUTED** |
| 5. Profile | **PROVED** |
| 6. Numbers | **OPEN** as a deterministic certification of the original experiment. For the projection interpretation, I obtained simultaneous statistical error bounds meeting the requested tolerances for the energies and gradient correlations. The separate normalized target-mean correlations have weaker bounds |
| 7. General rule | **PROVED** with the requisite joint laws. A universal finite marginal-moment rule is **REFUTED** |

The most immediately useful numerical results are the following mean squares **per visible entry**, before loss normalization.

| \(\rho\) | \(\sigma\) | Encoder | Decoder |
|---:|---:|---:|---:|
| 0 | 0.4 | 0.05490263 | 0.02907404 |
| 0 | \(1/\sqrt3\) | 0.05546766 | 0.02926661 |
| 0 | 0.8 | 0.05642454 | 0.02961066 |
| 0.2 | 0.4 | 0.05482087 | 0.02904702 |
| 0.2 | \(1/\sqrt3\) | 0.05529586 | 0.02920805 |
| 0.2 | 0.8 | 0.05610729 | 0.02949911 |

The error bounds, complete per-\(n\) numerical table, correlation tables and simulation checks are in Part 6.

---

# 1. One row with independent keys — PROVED

Write
\[
P_n=I_n-\frac{{\bf1}{\bf1}^T}{n},\qquad
u_n=\frac{{\bf1}}n,\qquad
\delta=p-u_n.
\]

I will use the power sums
\[
Q_j(n)=\mathbb E\sum_{i=1}^n p_i^j,\qquad Q(n)=Q_2(n),
\]
and two energies
\[
A(n)=Q(n)-\frac1n,\qquad
G(n)=Q(n)+1-\frac2n.
\]

Thus \(A\) is the target-mean energy and \(G\) the full cotangent energy.

## 1.1 Exact bounded-dimensional integral

Let \(\theta=(w,q_1,\ldots,q_H)\) be the row latent variables. Conditional on \(\theta\), put
\[
Z=\sum_h w_h\left(\frac{q_h^Tk}{\sqrt m}\right)_+,\qquad X=e^Z.
\]
Define
\[
L_j(\lambda\mid\theta)
  =\mathbb E[X^j e^{-\lambda X}\mid\theta].
\]

Then, for any \(j>0\),
\[
\boxed{
Q_j(n)=
\frac{n}{\Gamma(j)}
\mathbb E_\theta\int_0^\infty
\lambda^{j-1}L_j(\lambda\mid\theta)
L_0(\lambda\mid\theta)^{n-1}\,d\lambda .
}
\tag{1}
\]

**Proof.** Conditional on \(\theta\), the \(X_i\) are iid. Apply
\[
S^{-j}=\frac1{\Gamma(j)}
\int_0^\infty \lambda^{j-1}e^{-\lambda S}\,d\lambda
\]
to \(S=\sum_iX_i\) and use symmetry. The integrand is nonnegative, so Tonelli's theorem justifies the interchange. ∎

Only the query Gram matrix and \(w\) enter the conditional score law.

### Particularly simple form for \(H=2,\ m=8\)

Let
\[
c=\frac{q_1^Tq_2}{m},\qquad
f(c)=\frac{16}{5\pi}(1-c^2)^{5/2},\quad -1<c<1.
\]

Independently draw \(w_1,w_2\sim N(0,\sigma^2)\). For the inner conditional expectation, integrate \((a,b)\) on the unit disk with density
\[
f(a,b)=\frac3\pi(1-a^2-b^2)^2.
\]
Use
\[
Z=\sqrt8\left[
w_1a_++w_2(ca+\sqrt{1-c^2}\,b)_+
\right].
\tag{2}
\]

This follows by rotating the first query onto coordinate one and the second into the first two coordinates. The disk density is the two-coordinate marginal of a uniform point on \(S^7\).

Equations (1) and (2) give an integral with three outer random coordinates, two inner random coordinates and one Laplace coordinate, independent of \(n\).

For an implementation, a useful change of variables is \(\lambda=e^v\), with \(v\in\mathbb R\). Evaluate powers of \(L_0\) through their logarithms.

## 1.2 Exact cotangent statistics

For \(n\ge2\),
\[
\boxed{\begin{aligned}
\mathbb E\|g\|^2&=G(n),\\
\mathbb E g_i^2&=\frac{G(n)}n,\\
\mathbb E\|\mathbb E[g\mid I]\|^2&=A(n),\\
\mathbb E\|\ g-\mathbb E[g\mid I]\|^2&=1-\frac1n.
\end{aligned}}
\tag{3}
\]

Indeed,
\[
g=\delta+(u_n-e_y).
\]
The second summand has conditional mean zero and conditional covariance \(P_n/n\). The two summands are orthogonal in \(L^2\).

The per-entry fourth moment is
\[
\boxed{
\mathbb E g_i^4
=\frac1n\left[
Q_4(n)+1-\frac4n+\frac{6Q_2(n)}n-\frac{4Q_3(n)}n
\right].
}
\tag{4}
\]
Consequently the ordinary, non-excess kurtosis is
\[
\boxed{
\operatorname{Kurt}(g_i)=
\frac{n\left[Q_4+1-4/n+6Q_2/n-4Q_3/n\right]}{G(n)^2}.
}
\tag{5}
\]

**Proof.** Conditional on \(p_i\), the variable \(g_i\) takes the values \(p_i-1\) and \(p_i\) with probabilities \(1/n\) and \(1-1/n\). Expand the fourth power and use \(\mathbb E p_i^j=Q_j/n\). Exchangeability gives \(\mathbb E g_i=0\). ∎

At uniform \(p\) this becomes \(n^2/(n-1)-3\). For general random scores, using that two-point kurtosis without averaging over the random \(p_i\) is an approximation.

### Mean absolute value

Conditionally,
\[
\mathbb E[|g_i|\mid p]=\frac1n+\left(1-\frac2n\right)p_i.
\]
Hence
\[
\boxed{\mathbb E|g_i|=\frac{2(n-1)}{n^2}}
\tag{6}
\]
whenever \(\mathbb E p_i=1/n\). This includes the exchangeable models here.

**REFUTED for every score law at a particular entry.** Take \(n=3\) and deterministic \(p=(1/2,1/4,1/4)\). The first entry has \(\mathbb E|g_1|=1/2\), whereas the proposed value is \(4/9\).

The average over the \(n\) entries is always \(2(n-1)/n^2\), even without exchangeability.

For \(n=1\), all the energies and absolute moments are zero. Kurtosis is undefined.

## 1.3 Large-\(n\) expansion with an error bound

Define the **conditional** exponential moments
\[
\mu_j=\mathbb E[X^j\mid\theta],\qquad
r_j=\frac{\mu_j}{\mu_1^j}.
\]

For this model,
\[
\boxed{
nQ(n)=
\mathbb E r_2+
\frac1n\mathbb E[3r_2^2-r_2-2r_3]+\mathcal R_n.
}
\tag{7}
\]

A conservative explicit error bound is
\[
\boxed{
|\mathcal R_n|\le \frac{37}{n^2}\mathbb E B^6,\qquad
B=\exp\left(\sqrt m\sum_h |w_h|\right).
}
\tag{8}
\]

The constant is large. Equation (8) proves the asymptotic order but is unsuitable for estimating the requested finite-\(n\) numbers.

**Proof.** Work conditionally and set \(Y=X/\mu_1\), \(D=Y-1\). Then \(B^{-1}\le Y\le B\), \(\mathbb E D=0\), and
\[
n\mathbb E\left[\sum_i p_i^2\mid\theta\right]
=\mathbb E\frac{\overline{Y^2}}{(1+\bar D)^2}.
\]

Use the exact identity
\[
(1+x)^{-2}=1-2x+3x^2-4x^3+
\frac{x^4(5+4x)}{(1+x)^2}.
\]
Independence gives
\[
\begin{aligned}
\mathbb E[\overline{Y^2}\bar D]&=(r_3-r_2)/n,\\
\mathbb E[\overline{Y^2}\bar D^2]
&=\frac{r_2(r_2-1)}n+
\frac{\mathbb E[Y^2D^2]-r_2\mathbb E D^2}{n^2}.
\end{aligned}
\]
The second line's correction, including its factor 3, is bounded by \(6B^4/n^2\).

Expanding the third power gives
\[
\mathbb E[\overline{Y^2}\bar D^3]
=\frac{\mathbb E[Y^2D^3]+(n-1)
(r_2\mathbb ED^3+3\mathbb E[Y^2D]\mathbb ED^2)}{n^3}.
\]
Its contribution is bounded by \(16B^5/n^2\).

Finally \(\overline{Y^2}\le B(1+\bar D)\) and
\(\mathbb E\bar D^4\le3B^4/n^2\). The remaining contribution is at most \(15B^6/n^2\). Adding the bounds proves (7)–(8).

For independent Gaussian head weights the bound is finite, with
\[
\mathbb E B^6=
\left[2e^{18m\sigma^2}\Phi(6\sqrt m\,\sigma)\right]^H.
\]
∎

In particular,
\[
\boxed{\lim_{n\rightarrow\infty}nQ(n)
=\mathbb E_\theta\frac{\mathbb E[e^{2Z}\mid\theta]}
{\mathbb E[e^Z\mid\theta]^2}.}
\]

The distinction between the conditional and unconditional ratios can be arbitrarily important. A random common additive logit leaves softmax unchanged and can change the unconditional ratio by an arbitrarily large factor.

---

# 2. Correlated keys and queries — PROVED

There is an exact reduction for the requested nonnegative equicorrelation. No expansion in \(\rho\) is necessary.

Let \(U_0,U_1,U_2,\ldots\) be independent \(N(0,I_m)\) vectors. Generate the keys by
\[
v_i=\sqrt{\rho_a}U_0+\sqrt{1-\rho_a}U_i,\qquad
k_i=\sqrt m\,\frac{v_i}{\|v_i\|}.
\tag{9}
\]
This is the Gaussian projection law of the specified equicorrelated key inputs.

Conditional on
\[
\theta=(w,q_1,\ldots,q_H,U_0)
\]
the keys are again iid. Equations (1)–(8) apply, using the conditional law (9) in \(L_j\).

**Proof.** Each output coordinate of the Gaussian matrix projection is a Gaussian vector across key positions with covariance \(C_l(\rho_a)\), independently of the other output coordinates. Equation (9) has precisely this joint law before normalization. Normalization is a measurable transformation of this vector. ∎

The marginal law of a single row is unaffected by \(\rho_b,\rho_x\). Those parameters enter two-row calculations.

## Reduced inner law at the specified sizes

Put \(r=\sqrt{\rho_a/(1-\rho_a)}\). In the rotated coordinates of (2), generate independent outer variables
\[
C_1,C_2\sim N(0,1),\qquad C_\perp\sim\chi_6.
\]
For the inner key draw take independent
\[
a,b,h\sim N(0,1),\qquad D\sim\chi^2_5.
\]
Set
\[
\begin{aligned}
a'&=a+rC_1,\quad b'=b+rC_2,\quad h'=h+rC_\perp,\\
F&=\sqrt{\frac8{(a')^2+(b')^2+(h')^2+D}},\\
Z&=F\,[w_1(a')_++w_2(ca'+\sqrt{1-c^2}\,b')_+].
\end{aligned}
\tag{10}
\]

This integrates the unused directions by rotational invariance. For \(\rho=0.2\), \(r=1/2\).

This formula also describes the reduced sampler I used in Part 6.

## Arbitrary input cosine matrices

For a general realizable key Gram \(C_a\), draw a matrix with \(m\) independent Gaussian rows of covariance \(C_a\), then normalize its columns. Generate the query projections with covariance \(C_b\) independently for each head, and the Gaussian weight rows with covariance \(\sigma^2 C_x\).

This is an exact general rule. The dimension of a common-factor reduction can increase with the rank of the covariance structure. Pairwise cosines summarised by a single average generally do not determine the answer for an arbitrary fixed nonexchangeable Gram.

---

# 3. Correlations — PROVED with one qualification about strict signs

## 3.1 One row

Exchangeability and \({\bf1}^Tg=0\) give
\[
\boxed{\mathbb E[gg^T]=\frac{G(n)}{n-1}P_n.}
\tag{11}
\]
In particular
\[
\boxed{
\mathbb E[g_i g_j]=-\frac{G(n)}{n(n-1)}
\quad(i\ne j),\qquad
\operatorname{Corr}(g_i,g_j)=-\frac1{n-1}.
}
\tag{12}
\]

For \(\delta\), replace \(G\) by \(A\).

**Proof.** Write the common diagonal entry as \(a\) and the common off-diagonal entry as \(b\). Trace gives \(na=G\), and the zero row sum gives \(a+(n-1)b=0\). ∎

## 3.2 Two different rows

Independence of the targets gives the exact identity
\[
\boxed{\mathbb E[g_i g'_j]=\mathbb E[\delta_i\delta'_j].}
\tag{13}
\]

For nested visible sets, take \(V\subseteq V'\), \(|V|=n\le N=|V'|\). Define the single scalar
\[
D_{nN}=\mathbb E\sum_{i\in V}\delta_i\delta'_i
=\mathbb E\sum_{i\in V}p_i p'_i-\frac1N.
\tag{14}
\]

The last equality uses marginal exchangeability of \(p'\).

Under the equicorrelated input model, for \(i\in V\) the complete cross-row answer is
\[
\boxed{
\mathbb E[g_i g'_j]=
\begin{cases}
D_{nN}/n,&j=i,\\[2mm]
-D_{nN}/[n(n-1)],&j\in V,\ j\ne i,\\[2mm]
0,&j\in V'\setminus V.
\end{cases}}
\tag{15}
\]

**Proof.** Simultaneous permutations of the shared keys leave the joint distribution unchanged, as do permutations of the extra keys. For any extra key \(j\), the covariance is constant over \(i\in V\) and sums to zero over \(i\), hence it vanishes. For the shared keys there is one diagonal value and one off-diagonal value. The sum over \(i\) for a fixed \(j\) is zero. Equation (14) determines the diagonal value. ∎

The corresponding same-key Pearson correlations are
\[
\boxed{
c_g(n,N)=\frac{D_{nN}}{\sqrt{G(n)G(N)}}\sqrt{\frac Nn},\qquad
c_\delta(n,N)=\frac{D_{nN}}{\sqrt{A(n)A(N)}}\sqrt{\frac Nn}.
}
\tag{16}
\]

For different shared keys, multiply each by \(-1/(n-1)\). For an extra key they are zero. These formulas require positive marginal variances.

It is important to distinguish \(c_g\) and \(c_\delta\). The independent target noise can make the former much smaller.

## 3.3 Exact two-row integral

Generate the two rows' latent variables as follows.

* For every head generate independent standard Gaussian \(m\)-vectors \(B_h,E_h\). Use \(B_h\) and \(\rho_b B_h+\sqrt{1-\rho_b^2}E_h\) before query normalization.
* Independently generate \(w=\sigma F\), \(w'=\sigma(\rho_xF+\sqrt{1-\rho_x^2}F')\), with independent standard Gaussian \(H\)-vectors \(F,F'\).
* Generate the common key factor in (9).

Conditional on these variables, a common key has a pair of scores \(Z,Z'\). Put \(X=e^Z,\ Y=e^{Z'}\) and
\[
L_{ab}(s,t)=\mathbb E[X^aY^b e^{-sX-tY}\mid\theta].
\]

Then
\[
\boxed{
D_{nN}
=n\,\mathbb E_\theta\int_0^\infty\!\!\int_0^\infty
L_{11}(s,t)L_{00}(s,t)^{n-1}
L_{00}(0,t)^{N-n}\,ds\,dt-\frac1N.
}
\tag{17}
\]

**Proof.** Use two independent Laplace variables for the two reciprocal softmax denominators. The marked common key contributes \(L_{11}\), the other common keys contribute \(L_{00}\), and the extra keys contribute \(L_{00}(0,t)\). ∎

This replaces the log-normal correlation formula at finite \(n,N\).

More generally, with overlap \(l\), the unmarked transform is
\[
L_{00}(s,t)^l L_{00}(s,0)^{n-l}L_{00}(0,t)^{N-l}.
\]
To compute \(\mathbb E[p_i p'_j]\), replace the factors corresponding to the marked keys by their transforms with the requisite powers of \(X,Y\). A shared marked key gets both powers if the indices coincide. Subtract \(1/(nN)\) under marginal exchangeability.

For the large-length iid-conditional model, the replacement for the same-key log-normal numerator is
\[
\mathbb E_\theta
\frac{\mathbb E[XY\mid\theta]}{\mathbb E[X\mid\theta]\mathbb E[Y\mid\theta]}-1.
\]
The two normalized denominators are the square roots of \(\mathbb E r_2-1\) for the respective rows.

This limit follows from the conditional strong law for each denominator and dominated convergence. For example, if both conditional ranges have ratio at most \(B\), the error in the scaled same-key product \(nN\mathbb E[p_i p'_i]\), relative to its limiting expression, is bounded in absolute value by
\[
\mathbb E[B^6]\left(n^{-1/2}+N^{-1/2}\right).
\]
To see this, normalize each numerator by its conditional mean, use \(|\bar X^{-1}-1|\le B|\bar X-1|\) for the normalized variable, and apply conditional Cauchy–Schwarz. This is a deliberately loose bound.

## 3.4 What vanishes at zero cosine?

There is a subtle shared-key effect.

Even at \(\rho_a=\rho_b=\rho_x=0\), the two rows share the realizations of the keys. Their queries and head weights are independent in the Gaussian projection model. Conditional on the entire key collection \(K_V\), define
\[
b_{n,i}(K_V)=\mathbb E_{q,w}[p_i\mid K_V]-\frac1n.
\]
Then
\[
\mathbb E[g_i g'_j]=\mathbb E[b_{n,i}(K_V)b_{N,j}(K_{V'})].
\tag{18}
\]

The following assertions are exact.

* The cross-row expectation for a key outside the smaller visible set is zero.
* If \(n=2\), every cross-row expectation in (18) is zero. Conditional on the keys, the score difference has a symmetric distribution, and \(s(x)+s(-x)=1\) for the logistic function \(s\).
* If the rows have equal visible sets of length \(n\ge3\), then \(D_{nn}>0\) for the stated nondegenerate Gaussian ReLU model.
* Completely disjoint key collections give zero at zero input cosines.

**Proof of strict positivity at equal lengths.** Conditional independence gives
\[
D_{nn}=\mathbb E\sum_i b_{n,i}(K_V)^2.
\]
Consider a configuration with the first key different from all the other \(n-1\) identical keys. The probability assigned to the first key is \(f(d)=e^d/(e^d+n-1)\), with \(d\) a symmetric nonconstant score difference. Writing \(a=n-1>1\) and \(r=e^d\),
\[
\frac12\left(\frac r{r+a}+\frac1{1+ar}\right)-\frac1{1+a}
=\frac{a(a-1)(r-1)^2}{2(1+a)(r+a)(1+ar)}.
\]
This is strictly positive with positive probability. By continuity, the conditional bias is nonzero on an open set of key configurations, of positive measure. ∎

Thus a rule that sets all cross-row correlations to zero at zero input cosines is **REFUTED**.

For unequal nested lengths one can prove a positive leading term. Define
\[
\kappa(c)=\frac{\sqrt{1-c^2}+(\pi-\arccos c)c}{2\pi},
\qquad
v_\kappa=\operatorname{Var}\kappa(C),
\]
where \(C\) is the cosine of two independent uniform directions in dimension \(m\). Then, at zero input cosines,
\[
\boxed{
D_{nN}=
\frac{H^2\sigma^4(n-1)(n-2)}{n^2N^2}v_\kappa
+O(\sigma^6).
}
\tag{19}
\]

For an explicit bound, let \(M=\sqrt m\sum_h|F_h|\), \(F_h\sim N(0,1)\), and set
\[
a=3\mathbb E M^2,\qquad b=\frac{150}{24}\mathbb E M^4.
\]
The error in (19) is at most \(2ab\sigma^6+b^2\sigma^8\).

**Proof.** The second-order softmax expansion, averaged over the symmetric weights, gives
\[
b_{n,i}
=-\frac{H\sigma^2}{n^2}(B_i-\bar B)+r_i,\qquad
B_i=\sum_{j\ne i}\kappa(C_{ij}).
\]
Here \(\sum_i|r_i|\le b\sigma^4\). To verify the remainder, differentiate \(p_i(t)=\mathrm{softmax}_i(tz)\) using \(p_i'=p_i(z_i-\sum_jp_jz_j)\). Successive \(l^1\) derivative bounds in units of \(\|z\|_\infty^k\) are \(2,6,26,150\). Odd orders vanish after averaging over the weights.

The centered kernel values on distinct unordered edges of the iid key collection are pairwise uncorrelated, including edges with one vertex in common, by rotational invariance. Consequently
\[
\mathbb E\sum_{i=1}^n(B_i-\bar B_n)(B'_i-\bar B'_N)
=(n-1)(n-2)v_\kappa.
\]
Multiplying the expansions proves (19) and the stated remainder. ∎

At \(m=8\), \(v_\kappa\simeq0.00796566\).

**OPEN.** I have not proved strict positivity for every unequal nested length and every positive \(\sigma\). Equation (19) proves that these expectations do not vanish identically. The numerical estimates were positive for all the unequal lengths \(3\le n<N\le63\) checked, with considerable relative sampling uncertainty for some of the smallest values.

## 3.5 Across the two sequences

With zero cross-sequence input Grams and Gaussian matrices,
\[
\boxed{\mathbb E[g_{ti}g'_{uj}]=0}
\tag{20}
\]
for every pair of entries across sequences.

Gaussian projections of orthogonal input subspaces are independent, even though the matrix is shared. The normalization of the projections preserves that independence. The result follows from the zero unconditional means.

For a different interpretation in which inputs in the two sequences are independently drawn random exchangeable collections, (20) also follows by conditioning on the shared matrices and using exchangeability within each sequence.

For fixed nonorthogonal inputs, the general marked-transform or Gaussian projection rule must be used.

---

# 4. Coupling to the scores — PROVED

## 4.1 Expected Jacobian

Exchangeability alone gives
\[
\boxed{
\mathbb E[\operatorname{diag}p-pp^T]
=\frac{1-Q(n)}{n-1}P_n.
}
\tag{21}
\]

**Proof.** The matrix has zero row sums, is permutation invariant in expectation, and has trace \(1-Q(n)\). These properties determine the matrix. ∎

No Gaussian assumption has entered (21).

## 4.2 Regression and residual

Let
\[
J=P_n I,\qquad V(n)=\mathbb E\|J\|^2,\qquad
C(n)=\mathbb E[\delta^TJ].
\]

Provided \(V(n)>0\), the least-squares regression on the centered scores is
\[
\boxed{
\delta=\beta_n J+\epsilon,\qquad
\beta_n=\frac{C(n)}{V(n)},\qquad
\mathbb E\|\epsilon\|^2=A(n)-\frac{C(n)^2}{V(n)}.
}
\tag{22}
\]

Every linear regression operator gives the same fitted values as this scalar operator, up to the null direction, if it minimizes squared error. Indeed, exchangeability gives
\[
\mathbb E[JJ^T]=\frac{V(n)}{n-1}P_n,\qquad
\mathbb E[\delta J^T]=\frac{C(n)}{n-1}P_n.
\]
The normal equations yield (22).

The mixed moment has an exact integral using the same conditional law as Part 1:
\[
\boxed{
C(n)=n\mathbb E_\theta\int_0^\infty
\mathbb E[ZXe^{-\lambda X}\mid\theta]\,
L_0(\lambda\mid\theta)^{n-1}\,d\lambda-\mathbb E Z.
}
\tag{23}
\]
This follows from \(\delta^TJ=\sum_i p_i I_i-\bar I\). Here \(\mathbb E Z=0\) for the centered Gaussian head weights.

For Gaussian weights there is also a valid conditional Stein calculation. Conditional on the matrix of ReLU features \(R\), let \(\Sigma=R\operatorname{Cov}(w)R^T\). Then
\[
C(n)=\mathbb E\operatorname{tr}
[\Sigma(\operatorname{diag}p-pp^T)].
\tag{24}
\]
The covariance matrix inside the expectation is random and dependent on the Jacobian.

### Equality of regression and Jacobian slopes — REFUTED

Already with \(n=2\), conditional on \(R\) the logit difference is \(D\sim N(0,v)\) with a random conditional variance \(v\).

Writing \(h(v)=\mathbb E[s'(\sqrt v\,F)]\), the Jacobian scalar and regression scalar are respectively
\[
2\mathbb E h(v),\qquad \frac{2\mathbb E[vh(v)]}{\mathbb E v}.
\]
The function \(h\) is strictly decreasing because
\(s'(x)=1/(4\cosh^2(x/2))\) strictly decreases in \(|x|\). A nonconstant \(v\) therefore gives strict inequality, with a smaller regression slope.

The feature differences in the question have nonconstant conditional variance, so this counterexample applies to the actual model.

## 4.3 Exact centered score variance

In the conditional-iid representation define
\[
v_\theta=\operatorname{Var}(Z\mid\theta),\quad
a_\theta=\mathbb E[(Z-\mathbb E[Z\mid\theta])^4\mid\theta].
\]
Then
\[
\boxed{V(n)=(n-1)\mathbb E v_\theta.}
\tag{25}
\]

For independent Gaussian head weights,
\[
\mathbb E v_\theta
=H\sigma^2\left(\frac12-\mathbb E\kappa(C_a^*)\right),
\tag{26}
\]
where \(C_a^*\) is the cosine between the **normalized projected keys** corresponding to two distinct positions.

To prove (26), first use
\[
\mathbb E v_\theta=\tfrac12\mathbb E(Z_1-Z_2)^2.
\]
Weight independence eliminates all cross-head products. For a given pair of keys, the spherical query average of the product of two ReLUs is \(\kappa(C_a^*)\). The latter identity follows by writing a standard Gaussian vector as an independent radius times a uniform direction. The product is homogeneous of degree two, and the expected squared Gaussian radius is \(m\). In the plane of the two keys, the remaining Gaussian integral is the polar-coordinate integral of \(\cos_+t\,\cos_+(t-\arccos c)\), giving the stated \(\kappa\).

For independent keys, \(\mathbb E\kappa(C_a^*)=(\mathbb ER)^2\).

For correlated Gaussian projections an explicit density is
\[
f_\rho(c)=f_0(c)(1-\rho^2)^{m/2}
\sum_{j=0}^\infty
\frac{(2\rho c)^j}{j!}
\left[\frac{\Gamma((m+j)/2)}{\Gamma(m/2)}\right]^2,
\tag{27}
\]
with
\[
f_0(c)=
\frac{\Gamma(m/2)}{\sqrt\pi\Gamma((m-1)/2)}
(1-c^2)^{(m-3)/2}.
\]

This follows by expressing the two correlated Gaussian vectors in polar coordinates, expanding the cross term in their joint Gaussian density, and integrating both radii by the gamma integral.

At \(m=8\) I obtain
\[
\begin{aligned}
\mathbb ER&=0.4115731731,\\
\mathbb E\kappa(C_0^*)&=0.1693924768,\\
\mathbb E\kappa(C_{0.2}^*)&=0.2188272916.
\end{aligned}
\]

For reproducible evaluation of (27), the successive same-parity series coefficients have ratio
\[
\frac{a_{j+2}}{a_j}=\frac{\rho^2(m+j)^2}{(j+1)(j+2)}.
\]
At \(\rho=0.2,m=8\), truncation after \(j=51\) contributes less than \(10^{-26}\) in absolute value to the kernel integral. One may integrate the remaining terms using the power series of \(\kappa\) and the recurrence
\[
\mathbb E_0 C^{2j+2}=\frac{2j+1}{2j+8}\mathbb E_0 C^{2j}.
\]
Specifically,
\[
\kappa(c)=\frac1{2\pi}+\frac c4+
\frac1{2\pi}\sum_{j\ge0}
\frac{\binom{2j}{j}c^{2j+2}}{4^j(2j+1)(2j+2)}.
\]
Truncating this last sum after 5,000 terms has integrated error below \(2\times10^{-12}\) at the two requested cosines, using positivity of its even coefficients and \(\mathbb E_0 C^{10000}<3.83\times10^{-13}\). The displayed constants are rounded.

The resulting \(V(n)/(n-1)\) values are

| \(\rho_a\) | 0.4 | \(1/\sqrt3\) | 0.8 |
|---:|---:|---:|---:|
| 0 | 0.10579441 | 0.22040502 | 0.42317763 |
| 0.2 | 0.08997527 | 0.18744847 | 0.35990107 |

These numbers apply throughout the specified interval by quadratic scaling in \(\sigma\).

## 4.4 Centered score kurtosis

There are two useful fourth-moment conventions. Both have exact answers.

Set
\[
v=\mathbb E v_\theta,\quad B_2=\mathbb E v_\theta^2,\quad
B_4=\mathbb E a_\theta,\qquad
l_2=\frac{n-1}{n},\quad
l_4=\frac{(n-1)^4+n-1}{n^4}.
\]
Then
\[
\boxed{
\operatorname{Kurt}(J_i)
=\frac{3l_2^2B_2+l_4(B_4-3B_2)}{l_2^2v^2}.
}
\tag{28}
\]
The squared-norm fourth moment is
\[
\boxed{
\mathbb E\|J\|^4=(n^2-1)B_2+
\frac{(n-1)^2}{n}(B_4-3B_2).
}
\tag{29}
\]

**Proof.** Conditional on \(\theta\), center the independent scores by their conditional mean. For a linear combination with coefficients \(c_j\), expansion of the fourth power leaves precisely
\[
3v_\theta^2\left(\sum c_j^2\right)^2+
(a_\theta-3v_\theta^2)\sum c_j^4.
\]
Use the coefficients of one row of \(P_n\) for (28). For (29), expand the square of the quadratic form \(Z^TP_nZ\), using \(\operatorname{tr}P_n=\operatorname{tr}P_n^2=n-1\) and \(\sum_i(P_n)_{ii}^2=(n-1)^2/n\). ∎

For independent keys, let \(\mu=\mathbb ER\), \(v_R=1/2-\mu^2\), and \(a_R=\mathbb E(R-\mu)^4\). Weight averaging yields
\[
\begin{aligned}
B_4/\sigma^4&=3[Ha_R+H(H-1)v_R^2],\\
B_2/\sigma^4&=H(H+2)v_R^2+2H(H-1)v_\kappa.
\end{aligned}
\]
The first identity uses independence of the head responses conditional on one key when averaging over queries. The second follows by squaring the Gaussian quadratic form in the conditional response covariance.

For \(m=8\),
\[
\mathbb ER^3=\frac{16}{9}\mu,\qquad
\mathbb ER^4=1.2.
\]
For \(H=2\) this gives
\[
B_4/\sigma^4\simeq3.16097164,\qquad B_2/\sigma^4\simeq0.90627331.
\]

| \(n\) | 2 | 3 | 8 | 31 | 63 |
|---:|---:|---:|---:|---:|---:|
| \(\operatorname{Kurt}(J_i)\), \(\rho=0\) | 6.72429 | 6.72429 | 6.99518 | 7.16579 | 7.19810 |

The Gaussian value 3 would substantially underestimate these fourth moments.

For correlated keys, the inner draw (10) gives \(a_\theta,v_\theta\) directly from its first four conditional score moments. Equations (28)–(29) still apply exactly.

## 4.5 Ceiling

For any deterministic score vector,
\[
\boxed{\|p-u_n\|^2\le\frac14\|P_n I\|^2.}
\tag{30}
\]

Every softmax Jacobian has operator norm at most \(1/2\). For example, the absolute row sum in row \(i\) is \(2p_i(1-p_i)\le1/2\), and the matrix is symmetric. Integrate the Jacobian along the segment from zero to \(P_nI\) and square.

Thus
\[
A(n)\le\frac14(n-1)v.
\]
This is an exact ceiling. Its looseness at large \(n\) is a reason to retain the actual target-mean energy separately.

---

# 5. Visible-count profile — PROVED

Let \(\mathcal T_+=\{t:n_t\ge1\}\). Define \(G(1)=A(1)=0\).

The requested aggregate is
\[
\boxed{
M_{\rm visible}=\frac{\sum_{t\in\mathcal T_+}G(n_t)}
{\sum_{t\in\mathcal T_+}n_t}.
}
\tag{31}
\]

There are two distinct per-row quantities commonly needed by an engine:
\[
\boxed{
\bar G_{\rm row}=\frac{\sum_t G(n_t)}{|\mathcal T_+|},\qquad
M_{\rm row}=\frac1{|\mathcal T_+|}\sum_{t\in\mathcal T_+}\frac{G(n_t)}{n_t}.
}
\tag{32}
\]

The first averages the row energies. The second averages each row's per-entry mean square. Neither generally equals (31).

For the loss as defined in the question:

* \(n=0\) has no cross-entropy row and is excluded.
* \(n=1\) is a valid loss row with zero loss and gradient. Include it if the loss reduction includes valid rows.
* Excluding \(n=1\) from a training-row average defines another normalization. It must agree with the actual loss implementation.

For the supplied masks the counts per sequence are

| Profile | Valid rows | Nonzero-gradient rows | Visible entries |
|---|---:|---:|---:|
| Encoder | 62 | 60 | 992 |
| Decoder | 63 | 62 | 2016 |

For two sequences these counts double. The averages remain unchanged.

In terms of the maximum visible length \(L=31\) or \(63\), the repeated encoder counts cancel, giving
\[
M_{\rm visible}=\frac{2}{L(L+1)}\sum_{n=2}^L G(n),\qquad
\bar G_{\rm row}=\frac1L\sum_{n=2}^LG(n).
\]

If the engine multiplies each cotangent by a deterministic loss factor \(a_t\), multiply its contribution to the energy by \(a_t^2\) and a cross-row covariance by \(a_ta_{t'}\).

---

# 6. Numerical evaluation and falsification checks

## 6.1 Status and error guarantees

**OPEN for a deterministic \(10^{-3}\) certificate.** The computations below use Monte Carlo, with a simultaneous concentration calculation. They do not supply a deterministic quadrature certificate for the original finite-dimensional input specification.

**PROVED statistical error guarantee under the projection interpretation**, subject to independent ideal random draws and exact arithmetic in the concentration argument. I used float64 for the actual calculations. I have not interval-certified the implementation's roundoff or the pseudorandom generator.

Use the following column order throughout.

| Column | \(\rho\) | \(\sigma\) |
|---|---:|---:|
| A | 0 | 0.4 |
| B | 0 | \(1/\sqrt3\) |
| C | 0 | 0.8 |
| D | 0.2 | 0.4 |
| E | 0.2 | \(1/\sqrt3\) |
| F | 0.2 | 0.8 |

The following are conservative rounded maxima of the simultaneous bounds, including numerical table rounding and the correlation interpolation described below.

| Column | Relative error \(Q\) | Relative error \(A\) | Absolute error \(\mathbb E[g_i g'_j]\) | Absolute error \(c_g\) | Absolute error \(c_\delta\) |
|---|---:|---:|---:|---:|---:|
| A | 0.000269 | 0.00453 | 0.000011 | 0.000178 | 0.0232 |
| B | 0.000449 | 0.00395 | 0.000012 | 0.000176 | 0.0111 |
| C | 0.000775 | 0.00345 | 0.000016 | 0.000174 | 0.0059 |
| D | 0.000287 | 0.00490 | 0.000048 | 0.000252 | 0.0331 |
| E | 0.000490 | 0.00427 | 0.000075 | 0.000281 | 0.0164 |
| F | 0.000897 | 0.00374 | 0.000109 | 0.000394 | 0.0092 |

These bounds have **at least 95% simultaneous coverage** under the stated sampling assumptions. They are substantially wider than typical one-standard-error uncertainties.

The covariance and full-gradient correlation targets are attained in this statistical sense. If the normalized target-mean correlation is also required to absolute \(10^{-3}\), the bounds miss by factors up to \(23.2,11.1,5.9,33.1,16.4,9.2\) respectively. Normalizing a small covariance by the small target-mean variances is responsible for this loss of accuracy.

## 6.2 Per-\(n\) numerical table

To include all 372 entries and their direct simulation checks compactly, each cell has the form **\(d/e/f\)**.

The principal reported estimates are
\[
\boxed{
\widehat Q=\frac{1+10^{-5}d}{n},\qquad
\widehat A=\frac{10^{-5}d}{n},\qquad
\widehat G/n=\frac{n-1+10^{-5}d}{n^2}.
}
\tag{33}
\]

The additional numbers \(e,f\) give the **separate pooled direct Monte Carlo** estimates, with explicitly sampled targets:
\[
\boxed{
Q_{\rm MC}=\frac{1+10^{-5}(d+e)}n,\quad
A_{\rm MC}=\frac{10^{-5}(d+e)}n,\quad
G_{\rm MC}/n=\frac{n-1+10^{-5}(d+f)}{n^2}.
}
\tag{34}
\]
Thus each reported direct sample value is rounded to within \(5\times10^{-6}/n\) for \(Q,A\), or \(5\times10^{-6}/n^2\) for \(G/n\), apart from the displayed simulation output precision.

For example, column B at \(n=8\) gives \(Q\simeq0.1497175\), \(A\simeq0.0247175\), \(G/n\simeq0.1124647\), with direct estimates \(0.14959375,\ 0.02459375,\ 0.11246906\) respectively.

```text
 n       A              B                C               D             E               F
 2   4399/-7/-6     7949/-9/-11     12671/-9/-18      3792/-6/50     6913/-7/74     11131/-4/106
 3   6321/-27/-35   11907/-48/-61   19801/-74/-93     5422/-7/77    10289/-15/91    17271/-28/96
 4   7452/-38/-49   14451/-71/-82   24770/-112/-118   6359/-1/56    12402/-3/71     21440/-6/86
 5   8214/-36/-76   16288/-65/-136  28596/-96/-199    6981/2/39     13895/6/59      24579/10/88
 6   8771/-47/-6    17709/-91/-30   31720/-141/-46    7429/3/-54    15030/3/-81     27094/-6/-115
 7   9193/-53/-36   18840/-105/-81  34325/-163/-133   7766/8/123    15922/11/174    29164/5/216
 8   9529/-46/47    19774/-99/28    36563/-169/-11    8031/7/4      16653/4/-2      30926/-11/-22
 9   9796/-53/-58   20547/-115/-137 38487/-200/-256   8241/9/-46    17252/4/-87     32431/-20/-155
10  10022/-54/4    21214/-113/-34  40191/-196/-88    8419/2/52     17772/-12/74    33770/-53/78
11  10211/-51/22   21787/-109/-16  41695/-191/-82    8566/3/66     18212/-9/87     34940/-48/95
12  10371/-43/-94  22283/-89/-160  43027/-151/-234   8691/0/35     18598/-9/24     35992/-38/-7
13  10511/-47/-51  22724/-102/-105 44241/-182/-198   8799/-3/-40   18935/-19/-92   36936/-61/-186
14  10630/-49/-5   23108/-111/-10  45324/-211/-36    8892/-4/26    19234/-20/34    37794/-61/30
15  10736/-50/-188 23456/-120/-322 46314/-233/-506   8975/-8/-35   19503/-33/-89   38575/-88/-187
16  10831/-45/75   23768/-106/68   47220/-205/29     9049/-6/-154  19746/-29/-240  39298/-89/-378
17  10914/-44/70   24047/-104/67   48049/-208/29     9114/-6/65    19966/-33/85    39966/-109/70
18  10988/-40/-150 24300/-92/-275  48813/-180/-458   9173/-3/-54   20168/-26/-95   40586/-90/-181
19  11057/-42/-87  24533/-94/-169  49519/-177/-290   9226/-3/-2    20350/-25/-16   41157/-90/-70
20  11119/-39/-23  24748/-90/-69   50179/-168/-150   9275/-2/-83   20521/-27/-132  41699/-97/-216
21  11177/-45/42   24948/-101/47   50801/-184/48     9320/-4/-52   20679/-31/-84   42204/-104/-149
22  11228/-47/-150 25128/-108/-277 51366/-200/-451   9361/-4/-30   20822/-30/-57   42670/-98/-120
23  11275/-45/94   25294/-106/93   51898/-198/71     9398/-3/161   20954/-27/241   43109/-100/313
24  11318/-48/21   25448/-116/30   52395/-225/44     9431/-3/-25   21076/-28/-70   43522/-104/-180
25  11358/-50/-170 25593/-121/-298 52866/-229/-470   9463/-4/89    21194/-30/89    43920/-105/36
26  11396/-49/41   25730/-119/20   53315/-219/-16    9492/-4/-19   21301/-31/-41   44292/-110/-110
27  11431/-53/-81  25855/-128/-162 53728/-238/-278   9519/-3/62    21402/-31/77    44639/-114/63
28  11463/-48/80   25973/-115/137  54123/-212/240    9544/-5/73    21496/-36/72    44975/-130/21
29  11493/-51/38   26084/-123/-15  54496/-224/-102   9567/-4/13    21585/-38/-4    45292/-138/-92
30  11520/-48/-196 26186/-118/-363 54846/-211/-589   9589/-3/19    21669/-35/26    45595/-136/-4
31  11546/-49/-81  26283/-123/-183 55181/-229/-331   9609/-4/-79   21746/-37/-156  45878/-145/-324
32  11570/-48/55   26373/-120/35   55495/-224/11     9628/-1/-61   21820/-32/-127  46153/-138/-269
33  11594/-52/-80  26462/-131/-181 55805/-243/-329   9646/0/21     21891/-28/1     46417/-131/-112
34  11615/-53/-156 26543/-137/-288 56088/-253/-464   9663/0/-22    21959/-27/-41   46671/-129/-118
35  11636/-53/5    26621/-138/-55  56365/-263/-154   9680/0/10     22025/-29/-3    46916/-136/-86
36  11655/-51/100  26695/-134/67   56626/-255/-14    9696/-1/16    22085/-31/-19   47145/-144/-140
37  11675/-51/-61  26768/-134/-155 56884/-264/-311   9711/0/32     22146/-28/6     47373/-134/-121
38  11693/-52/-45  26837/-136/-114 57131/-276/-230   9725/-1/-14   22203/-28/-44   47589/-131/-145
39  11709/-50/97   26901/-135/90   57362/-273/40     9738/-2/-19   22255/-33/-70   47795/-151/-227
40  11725/-52/-67  26962/-139/-175 57582/-282/-357   9751/-3/-113  22307/-35/-194  47995/-152/-366
41  11740/-49/88   27019/-131/77   57792/-266/19     9763/-5/-28   22356/-40/-89   48187/-162/-239
42  11755/-48/-187 27076/-129/-321 57998/-269/-526   9775/-6/1     22402/-41/-16   48369/-167/-119
43  11769/-49/-134 27132/-136/-276 58201/-296/-523   9786/-7/27    22449/-44/12    48556/-179/-108
44  11783/-49/-26  27184/-140/-111 58394/-316/-282   9797/-6/62    22494/-41/53    48733/-161/-31
45  11795/-46/-94  27230/-131/-202 58571/-303/-418   9807/-5/-19   22534/-37/-49   48900/-155/-168
46  11807/-43/-148 27278/-123/-272 58750/-289/-475   9817/-1/55    22575/-25/33    49064/-123/-56
47  11819/-44/-144 27325/-125/-290 58923/-285/-549   9826/-2/15    22615/-30/6     49224/-136/-92
48  11829/-41/-92  27368/-117/-195 59090/-270/-370   9835/0/70     22651/-24/85    49378/-127/35
49  11840/-41/-51  27411/-120/-126 59250/-284/-271   9844/0/81     22689/-24/108   49531/-132/82
50  11851/-41/-126 27450/-116/-253 59399/-270/-484   9852/0/9      22723/-25/-31   49672/-129/-187
51  11860/-39/19   27488/-110/15   59545/-254/-19    9860/0/23     22756/-24/18    49812/-126/-68
52  11870/-39/-188 27526/-110/-377 59690/-255/-695   9868/-2/50    22789/-29/42    49951/-140/-51
53  11880/-39/40   27565/-113/29   59835/-261/-35    9875/-1/-85   22821/-30/-175  50085/-149/-380
54  11888/-40/-49  27600/-118/-118 59969/-271/-257   9882/0/-45    22851/-31/-109  50211/-158/-272
55  11897/-42/-21  27636/-124/-90  60108/-293/-242   9889/0/130    22880/-32/140   50337/-166/56
56  11906/-42/49   27670/-125/2    60240/-299/-138   9896/-1/-35   22909/-35/-68   50461/-178/-180
57  11914/-41/143  27702/-121/139  60365/-292/72     9902/1/50     22937/-31/32    50583/-167/-97
58  11921/-40/3    27733/-121/-29  60487/-290/-106   9908/1/-78    22964/-31/-173  50701/-166/-409
59  11928/-40/41   27763/-123/18   60604/-300/-70    9914/3/-10    22989/-23/-35   50812/-150/-151
60  11936/-41/-161 27791/-124/-303 60715/-310/-582   9920/2/-94    23014/-23/-123  50922/-149/-208
61  11943/-41/-66  27819/-124/-163 60823/-312/-382   9925/1/51     23039/-29/47    51031/-163/-55
62  11949/-39/-140 27846/-119/-295 60929/-294/-578   9931/1/60     23063/-24/46    51133/-145/-87
63  11955/-38/-201 27869/-113/-411 61024/-280/-787   9936/2/-72    23084/-17/-145  51231/-126/-332
```

The same \(n\) uses the same distribution in both masks. The encoder uses the first 30 lines and repeats every length twice.

### Standard errors for the direct Monte Carlo table

The following small tables use the common knots
\[
\mathcal K=(2,3,4,5,6,8,12,16,24,31,48,63).
\]
Between knots, interpolate linearly in \(1/n\). Denote that operation by \(L_n\).

For the table below, use
\[
\operatorname{SE}(Q_{\rm MC})=\operatorname{SE}(A_{\rm MC})
\simeq10^{-6}L_n(q)/n,\qquad
\operatorname{SE}(G_{\rm MC}/n)\simeq10^{-6}L_n(g)/n^2.
\]
The interpolation error relative to the measured sample SE is below \(1.5\%\) over all entries.

```text
      2    3    4    5    6    8   12   16   24   31   48   63
A q 110  140  158  171  180  194  208  215  222  224  229  230
A g 552  662  720  759  784  818  856  874  890  905  918  928
B q 177  243  291  330  362  411  477  517  561  583  614  626
B g 749  922 1021 1092 1142 1217 1307 1357 1408 1445 1485 1511
C q 250  367  461  543  614  735  917 1043 1211 1305 1443 1510
C g 952 1204 1362 1482 1574 1723 1923 2053 2213 2319 2455 2536
D q 100  127  143  154  162  172  182  187  193  194  196  197
D g 512  615  667  700  723  752  784  799  817  826  832  840
E q 163  223  265  297  324  363  415  446  487  507  539  555
E g 698  858  947 1007 1053 1115 1189 1231 1284 1310 1338 1362
F q 232  340  423  493  554  654  803  909 1063 1158 1322 1418
F g 892 1126 1268 1371 1453 1578 1745 1856 2010 2101 2238 2333
```

## 6.3 All two-row correlation estimates

The following compact representation covers the entire triangle \(2\le n\le N\le63\) for each of the six parameter settings.

It is an **empirical interpolation**, with approximation error checked against the full simulated triangle. The integral (17) is the exact formula.

Use the same \(1/n\) interpolation \(L_n\) and knots as above. Let \(d_n=10^{-5}d\) from the main numerical table. In the following table, define
\[
\widehat c_\delta(n,N)=10^{-5}L_n(U)
\begin{cases}
n/N,&\rho=0,\\
L_N(B)/L_n(B),&\rho=0.2.
\end{cases}
\tag{35}
\]
Use exact zero for \(n=2,\rho=0\).

```text
      2    3    4    5    6    8   12   16   24   31   48   63
A U   0   69   80   75   73   58   43   35   24   20   14   12
B U   0  120  141  132  131  106   80   66   46   37   26   22
C U   0  183  217  205  204  170  130  108   73   59   42   35
D U 2840 2873 2892 2908 2900 2843 2870 2861 2858 2846 2847 2843
D B 2840 2434 2276 2193 2140 2073 2011 1980 1945 1931 1912 1904
E U 2825 2906 2940 2959 2949 2881 2891 2869 2848 2823 2804 2788
E B 2825 2407 2239 2149 2090 2012 1936 1898 1848 1825 1796 1782
F U 2791 2938 2998 3024 3017 2945 2935 2896 2844 2799 2737 2698
F B 2791 2365 2187 2089 2024 1933 1841 1792 1721 1686 1638 1612
```

The quantities to feed to the engine are then
\[
\boxed{\begin{aligned}
\widehat D_{nN}&=\widehat c_\delta(n,N)
                        \frac{\sqrt{d_nd_N}}{N},\\
\widehat{\mathbb E[g_i g'_i]}&=\frac{\widehat D_{nN}}n,\\
\widehat c_g(n,N)&=\widehat c_\delta(n,N)
\sqrt{\frac{d_nd_N}{(n-1+d_n)(N-1+d_N)}}.
\end{aligned}}
\tag{36}
\]
Use (15) for different keys.

For example, at \(n=N=8,\sigma=1/\sqrt3\):

| \(\rho\) | \(c_\delta\) | \(c_g\) | Same-key \(\mathbb E[g_i g'_i]\) |
|---:|---:|---:|---:|
| 0 | 0.00106 | 0.0000291 | \(3.28\times10^{-6}\) |
| 0.2 | 0.02881 | 0.000669 | \(7.50\times10^{-5}\) |

For the \(n=8\) different shared keys multiply the last two columns by \(-1/7\).

The maximum absolute difference between the interpolation and the pooled simulated correlation, over the full triangles, was

| Column | \(c_g\) | \(c_\delta\) |
|---|---:|---:|
| A | 0.00000055 | 0.000075 |
| B | 0.00000181 | 0.000123 |
| C | 0.00000486 | 0.000177 |
| D | 0.00000260 | 0.000212 |
| E | 0.00000789 | 0.000304 |
| F | 0.0000164 | 0.000473 |

These differences measure compression of the simulation results. The population error includes sampling uncertainty, as reported in §6.1.

### Standard errors of the two-row estimates

I estimated \(D\) with target averaging and conditional sign averaging of the two Gaussian weight vectors. For the unnormalized \(D\), the following table reproduces the measured SEs to within \(3\%\) relative error over the nonzero triangles.

```text
       2     3     4     5     6     8    12    16    24    31    48    63
A V    0   153   250   306   335   355   359   358   331   317   290   277
A W    0   348   424   449   453   435   403   387   349   327   294   277
B V    0   458   769   960  1084  1205  1280  1308  1241  1199  1109  1062
B W    0  1194  1481  1587  1630  1604  1517  1469  1334  1255  1131  1062
C V    0  1066  1829  2330  2692  3124  3489  3658  3593  3523  3309  3197
C W    0  3212  4027  4359  4541  4577  4442  4333  3977  3755  3399  3197
D V 2538  2674  2693  2668  2633  2552  2451  2375  2290  2238  2175  2140
D W 2929  3062  3038  2970  2877  2739  2603  2479  2347  2274  2186  2140
E V 4397  4822  5025  5115  5159  5158  5171  5120  5074  4998  4897  4836
E W 5688  6269  6431  6422  6238  6029  5942  5676  5393  5210  4967  4836
F V 6685  7618  8231  8644  8951  9324  9853 10084 10416 10472 10502 10498
F W10033 11710 12509 12827 12590 12437 12485 12131 11690 11440 10834 10498
```

Use exponents \(a=(0.95,0.65,0.50,0.65,0.45,0.25)\) for A–F, and
\[
t=\frac{n^{-a}-N^{-a}}{n^{-a}-63^{-a}},\qquad
\operatorname{SE}(\widehat D_{nN})\simeq
\frac{10^{-8}}N\{(1-t)L_n(V)+tL_n(W)\}.
\tag{37}
\]
Set \(t=0\) at \(n=N=63\).

Divide by \(n\) for the same-key covariance SE, and apply the scaling of (15) to the other entries. For the correlation SE with fixed estimated normalization, apply the scaling of (16). The simultaneous correlation bounds in §6.1 additionally account for uncertainty in the normalization.

Across sequences, and for the structural zeros in (15), the analytic expectation is exactly zero.

## 6.4 Aggregates and their errors

The two per-row conventions in (32) evaluate as follows.

| Column | Encoder \(\bar G_{\rm row}\) | Decoder \(\bar G_{\rm row}\) | Encoder \(M_{\rm row}\) | Decoder \(M_{\rm row}\) |
|---|---:|---:|---:|---:|
| A | 0.878442 | 0.930369 | 0.0791901 | 0.0498698 |
| B | 0.887483 | 0.936531 | 0.0804611 | 0.0505342 |
| C | 0.902793 | 0.947541 | 0.0824198 | 0.0515766 |
| D | 0.877134 | 0.929505 | 0.0789943 | 0.0497684 |
| E | 0.884734 | 0.934658 | 0.0800821 | 0.0503358 |
| F | 0.897717 | 0.943972 | 0.0817754 | 0.0512352 |

For the visible-entry aggregates at the beginning of the answer, the simultaneous absolute error bounds are

| Column | Encoder | Decoder |
|---|---:|---:|
| A | \(1.41\,10^{-6}\) | \(4.5\,10^{-7}\) |
| B | \(2.65\,10^{-6}\) | \(8.5\,10^{-7}\) |
| C | \(4.54\,10^{-6}\) | \(1.54\,10^{-6}\) |
| D | \(1.36\,10^{-6}\) | \(4.4\,10^{-7}\) |
| E | \(2.55\,10^{-6}\) | \(8.4\,10^{-7}\) |
| F | \(4.40\,10^{-6}\) | \(1.53\,10^{-6}\) |

The worst relative bound here is below \(8.1\times10^{-5}\).

## 6.5 Simulation design, reproducibility and concentration proof

I used three separate computations, all in memory.

1. **Direct paired-row simulation.** \(200{,}000\) draws for each of root seeds \(0,1,2\), pooled to \(600{,}000\) for each input cosine. Each root used ten NumPy `SeedSequence` children, with 40 batches of 500 draws per child. The two row projections and 63 full eight-dimensional key projections were sampled directly. Targets were sampled independently for each prefix. The same random projections were scaled at the three requested \(\sigma\)'s.
2. **Independent reduced-law pilot.** \(176\) streams of \(6\times1024\) draws using (10), with stratification of the two-dimensional Gaussian weight radius and averaging the two opposite weight vectors.
3. **Independent reduced-law final calculation.** Twelve streams with seeds \(101500,\ldots,101511\), each containing 270 repetitions of 1,024 weight-radius strata. This gives \(3{,}317{,}760\) independent stratified draws for the main energy estimates.

These are pairwise marginal simulations of the prescribed Gaussian projection model. They do not simulate an entire \(64\times64\) matrix for every draw or generate the impossible exact input Grams. All the requested one-row and two-row expectations depend only on these marginal distributions. Simulating the full matrices would change the covariance between estimators of different entries.

For the direct sampler the core calculation in NumPy notation is

```python
# B is batch size. All normal draws in this block are standard normals.
q = rng.standard_normal((B, 4, 8))
w = rng.standard_normal((B, 4))

q[:, 2:] = rho*q[:, :2] + np.sqrt(1-rho*rho)*q[:, 2:]
w[:, 2:] = rho*w[:, :2] + np.sqrt(1-rho*rho)*w[:, 2:]
q /= np.linalg.norm(q, axis=2, keepdims=True)

k = rng.standard_normal((B, 8, 63))
k += np.sqrt(rho/(1-rho))*rng.standard_normal((B, 8, 1))
k *= np.sqrt(8)/np.linalg.norm(k, axis=1, keepdims=True)

R = np.maximum(q @ k, 0)
z = sigma*(w[:, :2, None]*R[:, :2]).sum(axis=1)
zp = sigma*(w[:, 2:, None]*R[:, 2:]).sum(axis=1)

x = np.exp(z)
S = x.cumsum(axis=1)
Q = (x*x).cumsum(axis=1)/S**2
n = np.arange(1, 64)
target = (rng.random((B, 63))*n).astype(int)
G = Q + 1 - 2*np.take_along_axis(x, target, axis=1)/S
```

For exact stream reproduction at \(\rho=0\), omit the common-key normal draw. The implementation computed unnormalized key dot products before applying the key normalization factor. This is algebraically equivalent.

### Estimating all the paired lengths

For each draw set \(x_i=e^{z_i}, y_i=e^{z'_i}\) and define prefix sums \(S_n,T_n\). The unbiased target-averaged sample for \(D_{nN}\) is
\[
d_{nN}(x,y)=
\frac{\sum_{i\le n}x_i y_i/S_n-T_n/n}{T_N}.
\tag{38}
\]
Thus one vector of numerator prefix values and one vector of inverse denominators give the entire triangle by an outer product.

The conditional weighting of the four possible global weight sign flips is
\[
\pi_{ab}=\tfrac14(1+ab\,h),\qquad
h=\tanh\left(\frac{\rho_x w^Tw'}{\sigma^2(1-\rho_x^2)}\right),
\qquad a,b\in\{-1,1\}.
\]
These probabilities follow by evaluating the joint Gaussian density at the four sign choices and normalizing. I used
\[
\sum_{a,b}\pi_{ab}\,d_{nN}(x^a,y^b).
\]
This is an unbiased conditional average. Its use is particularly helpful at zero cosine. All empirical SEs for one scalar observable were calculated as its sample standard deviation divided by the square root of the sample count.

### Statistical certificate

Here is the concentration argument used for the numerical error bounds.

Suppose \(X_i\) has conditional mean \(\mu_i\), \(a_i\) is predictable from earlier simulations, and \(|X_i-a_i|\le1\). For a fixed \(0<\lambda<1\), write
\[
\psi(\lambda)=-\log(1-\lambda)-\lambda.
\]
The elementary inequality
\[
\exp\{\lambda x-\psi(\lambda)x^2\}\le1+\lambda x,\qquad -1\le x\le1,
\]
follows from the power series for \(\log(1+\lambda x)\), bounding its terms of order at least two below by \(-x^2\sum_{k\ge2}\lambda^k/k\).

Applying this inequality conditionally, and using \(1+u\le e^u\), proves that
\[
\exp\left\{
\lambda\sum_i(X_i-\mu_i)-\psi(\lambda)\sum_i(X_i-a_i)^2
\right\}
\]
has expectation at most one. The same holds with the opposite sign of the linear term. Markov's inequality and a union bound give
\[
\boxed{
\left|\frac1M\sum_i(X_i-\mu_i)\right|
\le
\frac{L/M+\psi(\lambda)M^{-1}\sum_i(X_i-a_i)^2}{\lambda}
}
\tag{39}
\]
except with probability at most \(2e^{-L}\).

For the energy calculation, \(X_i\) was the average of the two opposite-sign \(Q\)'s. The Gaussian weight radius was sampled as
\[
r_w=\sqrt{-2\log((j+U)/1024)},\quad
j=0,\ldots,1023,\quad U\sim\mathrm{Uniform}(0,1),
\]
with uniform independent angle. The balanced average of the stratum means equals \(Q\). I used \(a_i=1/n\) on the first repetition and the previous running mean of that stratum and stream thereafter.

The independent pilot supplied the choice
\[
\lambda=\left[
0.8+1.07s_{\rm pilot}
\sqrt{\frac{(176\cdot6\cdot1024)M}{2L}}
\right]^{-1},
\quad L=\log(744/0.04).
\]
Here \(s_{\rm pilot}\) is the estimated SE of the pilot mean. It is independent of the final calculation. Equation (39) and a union bound give failure probability at most \(0.04\) for all 372 energies.

For the correlation numerators, the sign-averaged (38) belongs to \([-1,1]\). I used \(a_i=0\), \(M=600000\), and the best bound from the fixed grid
\[
\lambda\in\{.01,.02,.04,.07,.10,.15,.22,.33,.46,.60,.76,.90\}.
\]
The union bound includes all twelve choices and all \(6\cdot62\cdot63/2=11718\) entries, with \(L=\log(2\cdot11718\cdot12/0.01)\). Thus that part has failure probability at most \(0.01\).

I propagated the energy intervals through the positive square-root denominators of (16) and added the measured discrepancies of the interpolation. This gives §6.1.

The proof does not require independence between different prefixes, parameter settings, or different entries of the simulated triangle.

## 6.6 Referee checks

The direct simulations at the three specifically requested lengths gave these results for \(Q\). Parentheses contain one measured SE.

| Column | \(n=2\) | \(n=8\) | \(n=63\) |
|---|---:|---:|---:|
| A | .5219609 (.0000549) | .1368532 (.0000242) | .01776466 (.00000365) |
| B | .5397005 (.0000884) | .1495942 (.0000514) | .02027878 (.00000993) |
| C | .5633087 (.0001248) | .1704924 (.0000919) | .02551486 (.00002398) |
| D | .5189323 (.0000498) | .1350476 (.0000215) | .01745055 (.00000312) |
| E | .5345310 (.0000813) | .1458215 (.0000454) | .01953442 (.00000880) |
| F | .5556340 (.0001162) | .1636443 (.0000817) | .02398493 (.00002251) |

Over all 372 lengths and parameter settings, the maximum discrepancy between (33) and the direct first-row simulation, in units of the direct simulation SE, was \(2.82\) for \(Q\) and \(A\), and \(3.11\) for sampled-target \(G/n\).

For the \(D_{nN}\) interpolation, the maximum difference from the sign-averaged paired simulation was \(1.98\) of its simulation SE. The raw, unsigned equal-length paired simulation also agreed within \(1.07\) SE. The interpolation itself uses the paired data, so the former comparison is a check on compression, not an independent population validation.

I additionally ran a plain \(200{,}000\)-draw small-row check of the fourth moments, slope, residual, absolute gradient and centered score moments at \(n=8,\sigma=1/\sqrt3\).

| Observable | \(\rho=0\) | \(\rho=0.2\) |
|---|---:|---:|
| Sample \(Q\) | .149778 | .145866 |
| Sample \(\mathbb E\|g\|^2\) | .899759 | .896196 |
| Sample \(\mathbb E\sum_i |g_i|\) | 1.74998 | 1.75033 |
| Exact \(\mathbb E\sum_i|g_i|\) | 1.75000 | 1.75000 |
| Sample \(\mathbb E\|J\|^2\) | 1.54578 | 1.31668 |
| Formula (25) | 1.54284 | 1.31214 |
| Sample \(C(n)\) | .182648 | .155539 |
| Sample regression \(\beta_n\) | .118159 | .118129 |
| Sample residual energy | .003197 | .002492 |
| Sample kurtosis of \(g_i\) | 5.98288 | 6.00515 |
| Kurtosis from sampled \(Q_2,Q_3,Q_4\) | 5.98234 | 6.00584 |
| Sample kurtosis of \(J_i\) | 6.98393 | 7.44015 |

For the centered score energies the measured SEs were \(0.00463,0.00425\). For \(C\) they were \(0.000540,0.000491\). The sample off-diagonal gradient products were \(-0.0160285\) and \(-0.0157925\) with SEs \(0.0001343,0.0001325\), consistent with (12).

These last checks are ordinary simulations with sampling uncertainty. In particular the reported regression and residual values are illustrative estimates, without the simultaneous precision guarantees used for the main energy table.

No four-standard-error discrepancy was found in these checks.

---

# 7. General rule — PROVED, with a moment-identification counterexample

## 7.1 What the engine actually needs

The following separation works for arbitrary \(H,m\), any visible-count profile, and every almost surely finite logit law.

| Reading | Required functional |
|---|---|
| Energy and mean square | \(Q_2\) |
| Target-mean energy | \(Q_2\) |
| Absolute value | First marginal moment of \(p\), or exchangeability |
| Entry kurtosis | \(Q_2,Q_3,Q_4\) under exchangeability |
| Expected Jacobian | \(Q_2\) under exchangeability |
| Regression | \(C=\mathbb E[\delta^TI]\), \(V=\mathbb E\|P_nI\|^2\) |
| Residual energy | \(A,C,V\) |
| Centered-logit kurtosis | Second and fourth centered joint score moments |
| Same-row covariance | \(G\) under exchangeability |
| Two-row covariance | The mixed normalized-exponential moments in (13) |
| Profile aggregation | Visible counts and the loss reduction |

The exact rules for \(Q_j,G,A,\beta\) and the norm ceiling do not require Gaussian logits.

For conditionally iid keys, the entire nonlinear one-row calculation is determined by the law of the random transforms
\[
\theta\longmapsto\{L_j(\lambda\mid\theta):\lambda>0,\ j=0,2,3,4\}
\]
and the transform containing \(ZX\) for regression.

For two rows, use the corresponding bivariate transforms with marked powers. Gaussianity of \(w\) is unnecessary if its required joint law is otherwise known.

For arbitrary dependence, replace the powers of transforms by the joint Laplace transform of all visible exponentials. For example,
\[
Q_j=\frac1{\Gamma(j)}
\int_0^\infty \lambda^{j-1}
\sum_i\mathbb E\left[X_i^j e^{-\lambda\sum_kX_k}\right]d\lambda.
\]
This identity survives arbitrary key dependence. In general its dimension cannot be bounded independently of the row length without more structure.

For nonexchangeable inputs the fully general covariance formulas are
\[
\begin{aligned}
\mathbb E gg^T&=\mathbb E[\delta\delta^T]+P_n/n,\\
\mathbb E[g g'^T]&=\mathbb E[\delta\delta'^T],\\
\mathbb E[\nabla p]&=\operatorname{diag}(\mathbb Ep)-\mathbb E[pp^T].
\end{aligned}
\]
If actual covariance rather than the uncentered second moment is required, subtract the appropriate products of unconditional means.

The general linear regression with an intercept uses
\[
\operatorname{Cov}(\delta,J)\operatorname{Cov}(J)^+
\]
and the usual covariance residual obtained by substituting the fitted value. The scalar formula (22) follows when the distribution is exchangeable.

A finite second moment suffices for these regression statements. A finite fourth moment is needed for centered-logit kurtosis. Softmax probabilities and cotangents themselves are bounded, so their power moments exist for every finite logit law.

## 7.2 Marginal moments do not determine the required answers — REFUTED

There are two separate obstructions.

### Even the entire single-response marginal law is insufficient

Take \(H=1,n=2,w=4\) deterministically, and let \(R\) be a fair Bernoulli variable.

In the first model set \(R_1=R_2=R\). Then \(Q=1/2\).

In the second take \(R_1,R_2\) independent, each with exactly the same marginal law. Then
\[
Q=\frac12+\frac14\tanh^2(2)\simeq0.732337.
\]
The single-response moments coincide to every order.

This counterexample also identifies why the conditional law in (1) is essential. Dependence created by shared weights, queries and keys cannot be recovered from a response histogram.

### No universal finite \(k\) even for iid scalar responses on an unbounded support

Here is an explicit construction for every prescribed \(k\ge1\).

Choose \(k+2\) nonnegative nodes
\[
x_0=0,\quad x_1=1,\quad x_2=L,\quad x_3=L^2,\ldots,
\quad x_{k+1}=L^k,\qquad L>1,
\]
and define the signed weights
\[
c_i=\left[\prod_{j\ne i}(x_i-x_j)\right]^{-1}.
\]
Lagrange interpolation, taking the coefficient of degree \(k+1\), proves
\[
\sum_i c_i x_i^j=0,\qquad 0\le j\le k.
\]
The positive and negative parts therefore have equal total mass and equal moments through order \(k\). Normalize the parts to obtain probability measures \(\nu_+,\nu_-\).

As \(L\rightarrow\infty\), the two measures converge, in one order or the other, to point masses at 0 and 1. Indeed the absolute weights at 0 and 1 are asymptotically equal, and every remaining absolute weight is negligible compared with them, directly from the product formula.

Now form
\[
\mu_\pm=\frac12\delta_0+\frac12\nu_\pm.
\]
These two measures again have identical moments through degree \(k\). Use independent draws from the respective measures for two keys and \(w=4\).

Since \(Q\) is a bounded continuous function of the two responses, its two limits are \(1/2\) and \(1/2+\tfrac14\tanh^2(2)\). For sufficiently large finite \(L\) the two \(Q\)'s differ by more than \(0.2\).

Consequently **no finite \(k\)** can guarantee the requested \(10^{-3}\) relative accuracy over the class of arbitrary nonnegative response laws in the question, even assuming iid responses.

An analogous construction works for weight laws specified only by finitely many moments, using a nonconstant bounded softmax functional of a scalar weight. Centered Gaussian weights are a special case in which mean and covariance determine the entire law.

## 7.3 A rigorous moment enclosure with bounded support — PROVED

A useful additional hypothesis is joint bounded support plus access to **joint mixed moments**.

Suppose the response vector of all marked rows has dimension \(D\), each coordinate in \([0,B]\), and is independent of the specified weight vector. Let \(f(r)\) be one of the desired observables after averaging over the weight law. Suppose \(f\) is \(L\)-Lipschitz in the sup norm.

For \(l\ge1\), define the tensor Bernstein polynomial
\[
\mathcal B_l f(r)=
\sum_{j_1,\ldots,j_D=0}^{l}
 f(Bj/l)
\prod_{i=1}^D
\binom l{j_i}(r_i/B)^{j_i}(1-r_i/B)^{l-j_i}.
\]

It uses at most degree \(l\) in any variable and total degree at most \(Dl\). Its expectation can be computed directly from the joint moments. One obtains the enclosure
\[
\boxed{
\mathbb E f\in
\left[\mathbb E\mathcal B_lf-\frac{LB\sqrt D}{2\sqrt l},
      \mathbb E\mathcal B_lf+\frac{LB\sqrt D}{2\sqrt l}\right].
}
\tag{40}
\]

**Proof.** For fixed \(r\), let \(J_i\) be independent binomial variables of parameters \(l,r_i/B\). The polynomial is the expectation of \(f(BJ/l)\). Thus
\[
\begin{aligned}
|\mathcal B_l f(r)-f(r)|
&\le L\,\mathbb E\|BJ/l-r\|_\infty\\
&\le L\left(\sum_i \mathbb E(BJ_i/l-r_i)^2\right)^{1/2}\\
&\le LB\sqrt{D/(4l)}.
\end{aligned}
\]
Average over \(r\). ∎

For arbitrary known joint moments without bounded support, polynomial majorants and minorants also give valid enclosures. Specifically, if \(P_-\le f\le P_+\) over the specified support and the polynomial degrees are at most \(k\), then
\[
\sum_\alpha P_{-,\alpha}m_\alpha
\le\mathbb Ef\le
\sum_\alpha P_{+,\alpha}m_\alpha.
\]
The preceding counterexamples explain why this can remain a wide interval for any finite \(k\).

### A numerical sufficient degree under the stronger hypotheses

For this particular bounded ReLU support, \(B=\sqrt8\) and \(D\le252\) for two rows.

The softmax map satisfies
\[
\|p(z)-p(z')\|_1\le 2\|z-z'\|_\infty,
\]
by integrating the Jacobian and bounding its action on a vector by twice the sup norm. Consequently \(Q\) and a cross-row product of two centered probabilities have Lipschitz constants bounded conservatively by \(6.4\) after Gaussian weight averaging for \(H=2,\sigma\le0.8\).

Equation (40) then gives an absolute error at most
\[
\frac{6.4\sqrt8\sqrt{252}}{2\sqrt l}
<\frac{144}{\sqrt l}.
\tag{41}
\]

Even \(l=10^{16}\) yields an absolute enclosure radius below \(1.44\times10^{-6}\), sufficient for the energy and gradient-covariance readings over the numerical range in Part 6.

For a completely a priori, more conservative guarantee including the normalized target means, one can bound their variances away from zero in the specified Gaussian ReLU model. Pointwise,
\[
\|p-u_n\|^2
=\frac1n\sum_{i<j}(p_i-p_j)^2
\ge \frac{e^{-2b}}{n^2}\|J\|^2,
\qquad b=\sqrt8\sum_h|w_h|.
\]
The inequality follows from the mean value theorem applied to the exponential and the bound on its denominator.

Restrict the weights to \(|w_h|\le0.35\). The Gaussian density throughout this interval exceeds \(0.45\) for \(\sigma\in[0.4,0.8]\). Symmetry eliminates the cross-head terms after integrating over the weight box. Using \(\tfrac12-\mathbb E\kappa(C_a^*)>0.28\) yields
\[
\frac{A(n)}n
\ge
\frac{n-1}{n^3}e^{-2\sqrt8(0.7)}
(0.7\cdot0.45)^2
\,2(0.35^2/3)(0.28)
>10^{-8}
\]
for \(2\le n\le63\).

Thus \(l=10^{28}\), with mixed moments through total degree \(252\cdot10^{28}\), gives an absolute enclosure radius below \(1.44\times10^{-12}\) for the numerator and energy observables. Even permitting the resulting denominator errors, this suffices for absolute \(10^{-3}\) normalized correlation accuracy under these extra hypotheses.

This is a sufficient bound, **not a practical degree recommendation or a claimed minimal \(k\)**. The tensor polynomial has prohibitive size. For the unbounded arbitrary-law problem originally posed, a universal \(k\) does not exist.

---

# Recommended engine rule

For this indexer I would implement the following.

1. **Keep a per-length table** of \(Q_2,Q_3,Q_4,C,V,B_2,B_4\) under the conditional score law. Compute \(G,A\) algebraically.
2. **Keep the Jacobian slope and regression slope separately.** Equation (21) is exact, and (22) gives the actual linear regression.
3. **Represent nested-mask covariance by one scalar per pair of lengths**, using (15)–(17). Include the target noise only on the same-row diagonal block.
4. **Aggregate by the actual visible-count profile and actual loss reduction.** Use (31) or the appropriate version of (32).
5. **Require a joint dependence model for the response law.** Marginal response moments alone cannot support the softmax or cross-row calculations at the requested precision.

For the stated nominal scale, the numerical projection-model values to use for the visible-entry mean square are approximately **0.055468 and 0.029267** for uncorrelated encoder and decoder inputs, and **0.055296 and 0.029208** for the equicorrelated \(0.2\) case.

The remaining limitations are the infeasible exact fixed-input Grams, the absence of a deterministic quadrature certificate, and the weaker simultaneous bounds for the normalized target-mean correlations. These prevent claiming every requested numerical target in the original formulation.