A positive Adam epsilon and a width-uniform Lipschitz constant for the output gradient do **not** suffice. There is a counterexample with \(\varepsilon_A=1\) and gradient Lipschitz constant **zero**. It uses an odd activation. Antipodal inputs then implement negative coefficients in a finite difference, even though every example has exactly the same output gradient.

I obtain a positive theorem using the **size of the tangential output gradient**. It has a finite-width version that can be checked at initialization, and a simpler asymptotic version. For example, for smooth activations, dense initial streams, fixed \(t\), and fixed positive Adam epsilon, the bound
\[
\sup_{h\in S_r}\|P_h\nabla(\ell\circ f)(h)\|=O(n^{-1/2})
\]
suffices for subpolynomial trained transport, uniformly over admissible depths. Here \(P_h=I-hh^\top/n\). The theorem allows coincident inputs.

I do **not** have a proof or a counterexample for separation alone, even with a well-conditioned input Gram matrix. For ReLU I also do not resolve the signed sum under the bare hypothesis in target 2. The finite-width positive theorem below gives tightness under its checkable premise. The simpler gradient-rate corollary gives a large-width probability estimate uniform in depth. I distinguish those quantifiers below.

## 1. A finite-width positive theorem

**Theorem 1 — initialization neighborhood certificate. Proved.** Use \(L\ge \max(64,L_*)\), \(\varepsilon_A>0\), and either activation class in the question. All vector parameter spaces in this theorem have Euclidean norm and both matrix parameter spaces have Frobenius norm. Write \(d=\ell\circ f\) and take any certified upper bound
\[
H\ \ge\ \sup_{h\in S_r}\|P_h\nabla d(h)\|.
\]
It is enough to take the supremum on the proposed final-stream neighborhoods intersected with \(S_r\).

Use the norm-preserving homogeneous extension of a block,
\[
\mathcal G^\theta_j(x)=\frac{\|x\|}{r}G^\theta_j(N_r x),\qquad x\ne0.
\]
Write \(h_{j,i}=h^0_j(x_i)\), \(A_{j,i}=D\mathcal G^0_j(h_{j,i})\), and
\[
K=\max(1,Z^{\rm data}_{\rm init}).
\]
An upper bound for \(K\) works throughout. The initial ReLU preactivations on this finite set are nonzero almost surely.

Choose \(0<R\le c\). At each layer use the parameter neighborhood
\[
\mathcal C_j=\{\|a-\mathbf1\|_2\le R,\quad
r\|W_a-W_a^0\|_F\le R,\quad r\|W_b-W_b^0\|_F\le R\}.
\]
Different or smaller radii can be used by the same proof. The following common-radius test gives specific constants.

* For each parameter group \(s\in\{a,W_a,W_b\}\), let \(p_{js}\) bound \(\|\partial_sG^\theta_j(N_rx)\|_{\rm op}\) on \(\mathcal C_j\) and the union of the balls \(\|x-h_{j,i}\|\le R\). Include allowable ReLU derivatives.
* Set
  \[
  d_{js}=\frac{2KNHt\eta_s}{\varepsilon_A}\,p_{js},
  \qquad P_j=\sum_s p_{js}d_{js}.
  \]
* Let \(e_j\) bound the maximum over \(i\), \(\|x-h_{j,i}\|\le R\), and \(\theta\in\mathcal C_j\) of
  \[
  \|D\mathcal G^\theta_j(x)-A_{j,i}\|.
  \]
  For this bound one may intersect \(\mathcal C_j\) with the group radii \(d_{js}\).

The three checks are
\[
\boxed{\quad
d_{ja}\le R,\quad r d_{jW_a},r d_{jW_b}\le R;\qquad
K\sum_j e_j\le\log 2;\qquad
2K\sum_j P_j\le R .
\quad}                                                        \tag{1}
\]
On passing (1),
\[
\sup_{u,i,j}\|h^u_j(x_i)-h_{j,i}\|\le R,\qquad
Z^{\rm data}_{n,L}\le K\prod_j(1+K e_j)\le 2K.              \tag{2}
\]
In particular the multiplier on the initial transport is two at widths \(100\), \(1000\), and \(10000\) alike.

For an explicit variance bound put \(z_j=\max_i\|W^0_{a,j}h_{j,i}\|_\infty\), \(U_j=\|W^0_{a,j}\|\), \(B_j=\|W^0_{b,j}\|\), and \(\Phi_1(b)=\sup_{|s|\le b}|\phi'(s)|\), with \(\Phi_1=1\) for ReLU. Use
\[
m_j=\frac{(B_j+R/r)(U_j+R/r)}{\rho}
       \Phi_1\big(z_j+(1+2U_j)R\big),\qquad
V_*=\frac1L\sum_j(1+m_j)^2.                                  \tag{3}
\]
Then \(V_L^{\rm data}\le V_*\). Bounds for \(S_L^{\rm data}\) are given in Lemma 3 below. These tests use the initial network, the data, the loss, and the optimizer settings. They require no trained transports. In particular, the radii must account for the *batch sum* in the question.

**Proof.** The homogeneous derivative takes the radial unit vector to the next radial unit vector. On the orthogonal complement it equals the spherical derivative and has image in the next orthogonal complement. Thus every initial ambient interval product has norm at most \(K\), including empty products.

For any sequence \(A_j+E_j\) with \(\|E_j\|\le e_j\), expand an interval product according to the subset of indices at which \(E_j\) is used. A term with \(k\) such indices has \(k+1\) initial interval products. Summing gives
\[
\left\|\prod_{j=m-1}^{\ell}(A_j+E_j)\right\|
\le K\prod_{\ell\le j<m}(1+K e_j).                           \tag{4}
\]
The indices in this formula are on one input's initial path.

Induct on optimizer steps. At previous iterates assume the stream bounds and the transport bound \(2K\). The output cotangent at each example can be projected onto the tangent space. Backpropagation and the chain rule bound the norm of the gradient of parameter group \(s\) by \(2KNHp_{js}\). Bias-corrected Adam's first moment is a convex combination of previous gradients. Coordinatewise division by its denominator has Euclidean operator norm at most \(1/\varepsilon_A\), also on vectorized matrices. Summation over at most \(t\) updates gives \(d_{js}\), including the interpolation. This argument also starts the induction at step one.

Fix any resulting interpolated parameters. At \(h_{j,i}\) the change of the block value has norm at most \(P_j\), by integration on the parameter segment. Within the stream ball, integration on the spatial segment expresses the propagated difference as \((A_{j,i}+E_j)(h_j^u-h_{j,i})\) with \(\|E_j\|\le e_j\). For ReLU the segment map is absolutely continuous and the bound holds for its almost-everywhere derivative. The pre-normalization norm stays positive since \(c\le1/8\), \(\|a-\mathbf1\|_\infty\le c\), and \(\|B\|\le r\). Variation of constants and (4) bound the stream difference by \(2K\sum_jP_j\). Induction on depth keeps every spatial segment in its declared ball. Applying (4) directly to the derivatives on the executed path proves (2) and closes the optimizer induction. Finally \(\|N_rx-h_{j,i}\|\le2R\) in the ball, so each preactivation differs from its initial value by at most \((1+2U_j)R\). This proves (3). \(\square\)

**Lemma 2 — initial probability bounds for the test. Proved.** The given initial moment bound applies to \(K\) for smooth activations, and also to ReLU using the derivative moment bounds with \(|\phi'|\le1\). For \(k>1\),
\[
\Pr\{\text{(1) passes and } Z^{\rm data}_{n,L}>2k\}
\le (n-1)NB_q k^{-2q}.                                       \tag{5}
\]
For fixed \(n\), \(V_*\) is tight uniformly in \(L\). For varying \(n\) and polynomially growing \(\phi'\), it is bounded in probability by a fixed power of \(1+\log(2nN)\), uniformly in \(L\). For ReLU it is \(O_P(1)\) uniformly in both.

**Proof.** For the extension to ReLU, convolve ReLU with smooth compactly supported probability mollifiers. Their derivatives have magnitude at most one, giving common constants in the supplied initial theorem. At fixed finite \(n,L,N\), each initial preactivation has a continuous conditional law given the earlier layers. Almost surely none is zero. Induction on depth then gives convergence of values and Jacobians as the smoothing scale goes to zero. Fatou's lemma gives the asserted bound. Equation (5) follows from (2) and the given theorem.

Conditionally on the past, \(\Pr(z_j>s)\le 2nN e^{-s^2/2}\). The Gaussian matrix norms \(U_j,B_j\) have moments bounded uniformly in \(n\). For example the elementary \(1/4\)-net bound gives \(\Pr(U_j>s)\le 2\,9^{2n}\exp(-ns^2/8)\): take a net of size \(9^n\) by volume packing, approximate the two optimizing vectors with total error at most \(U_j/2\), and use the scalar Gaussian tail. Integrating the minimum of these tail bounds with one, then applying Cauchy–Schwarz to the factors in (3), gives the stated bounds on \(\mathbb E V_*\). Markov's inequality finishes the proof. For background on the Gaussian net estimate see [Vershynin, *High-Dimensional Probability*, Chapter 4](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-2.pdf). \(\square\)

There is a useful issue concerning the signed sum. An **upper** stretch estimate by itself does not let one deduce an upper bound on \(S_L\) from an upper bound on \(Z\). A converse with a bad-block count does.

**Lemma 3 — recovering the signed sum. Proved.** Suppose the stretch lemma's hypotheses hold with \(D_a=D\). Write \(V=V_L^{\rm data}\) and \(\bar K=\max(1,Z^{\rm data}_{n,L})\). Then
\[
 S_L^{\rm data}\le
 (1+1024V)\log\bar K+80(1+D)^2V.                              \tag{6}
\]
One can replace \(1024V\) by the maximum number of blocks with \(c(1+M_j)>1/32\) on an executed interval. The elementary bound \(S_L^{\rm data}\le\sqrt{LV}\) is often smaller at moderate depths. Under (1) one may use \(D=1,\ V=V_*,\ \bar K=2K\) on the right of (6). For the lower side of a tightness estimate, a single initial one-block path gives \(S_L^{\rm data}\ge-\sqrt{V_*}\) under (1).

**Proof.** Put \(U=1+M\), \(A=\operatorname{diag}(a)\), \(d_0=A(b-q)\), \(p=A(J_B-I)v\), and \(q'=(q+cd_0)/\|q+cd_0\|\). Here \(q,b\) are the normalized vectors of the stretch lemma. We have \(\|d_0\|\le 5/2,\ \|p\|\le5U/4\). The block length is
\[
 \|J_Gv\|=\frac{\|P_{q'^\perp}(v+cp)\|}{\|q+cd_0\|}.
\]
If \(cU\le1/32\), then \(\|q'-q\|\le 5c\), and the cosine between \(q'\) and \(v+cp\) has magnitude at most \(7cU\). For unit \(v_0\) and \(\|y\|\le1/4\), Taylor's theorem for \(\log\|v_0+y\|\) gives error at most \(2\|y\|^2\) after its linear term. Also \(\tfrac12\log(1-x^2)\ge-x^2\) for \(|x|\le1/2\). The difference between \(\langle v,p\rangle-\langle q,d_0\rangle\) and \(\xi\) has magnitude at most \(Dc(U+2)\). Substitution yields
\[
 c\xi\le \log\|J_Gv\|+80(1+D)^2c^2U^2
\]
on each good block. On a bad block use \(c\xi\le cU\le32c^2U^2\). Good runs telescope, each contributing at most \(\log\bar K\). There are at most \(1+1024\sum c^2U^2\) such runs. This proves (6). The lower bound follows from \(\xi\ge-U\) and \(cU\le\sqrt{V_*}\) on any one block under the test. \(\square\)

In particular, **proved**, if (1) is imposed as an initialization-dependent premise, (2), (3), (5), and (6) give the fixed-width depth-tight and large-width subpolynomial conclusions, with failure probabilities for *passing and violating* the bounds. Conditioning on passing would require dividing a probability bound by the pass probability. For every finite initialization with nonzero initial ReLU gates, or for a smooth activation, there is a strictly positive loss-gradient threshold for passing. First choose \(R\) small enough for the middle check by continuity at the initial blocks, then choose \(H\) small enough for the other checks.

## 2. A simpler sufficient property of the loss and inputs

**Theorem 4 — small tangential output gradient. Proved.** Fix \(N,\rho>0\) with \(N\) an integer, and the activation. Assume
\[
 \max_i\|h_0(x_i)\|_\infty\le D_0 n^\sigma,\qquad
 0\le\sigma\le\tfrac12.
\]
The choice \(\sigma=1/2,D_0=1\) covers every input on the sphere. Suppose
\[
 \frac{Nt(\kappa_a+\kappa_W)H}{\varepsilon_A}
       \le C_0 n^{-\gamma}.                                    \tag{7}
\]
The following strict inequalities suffice:
\[
\begin{array}{c|c}
\text{activation}&\text{sufficient exponent}\\ \hline
 C^3 &\gamma>2\sigma\\
 \mathrm{ReLU}&\gamma>2\sigma+1 .
\end{array}                                                     \tag{8}
\]
Then for every \(\epsilon>0\),
\[
 \lim_{n\to\infty}\ \sup_{L\ge\max(64,L_*)}
 \Pr\big\{\max(Z^{\rm data}_{n,L},|S_L^{\rm data}|,V_L^{\rm data})
                 > n^\epsilon\big\}=0.                          \tag{9}
\]
The bounds apply to growing \(t\) as written. For example, dense inputs, \(H=O(n^{-1/2})\), fixed positive epsilon and bounded \(\kappa_a,\kappa_W\) allow \(t=O(n^{1/2-\delta})\) for any fixed \(0<\delta<1/2\) in the smooth case. No Gram or separation test is used. Equation (9) does not specify the behavior at one fixed small width on initializations that fail (1).

**Proof.** Choose \(b\) strictly between \(0\) and \(\gamma-2\sigma\) in the smooth case, and strictly between \(1\) and \(\gamma-2\sigma\) for ReLU. Use \(R=c n^{-b}\) in Theorem 1. I give the estimates showing that all three checks pass with probability tending to one uniformly in \(L\).

For this proof set
\[
 X_j=1+U_j+B_j+z_j+
      n^{-\sigma}\max_i\|h_{j,i}\|_\infty+
      \max_i\|B_j^0(h_{j,i})\|_\infty ,
\]
where in the last term \(B_j^0(\cdot)\) denotes the branch map. For every fixed polynomial \(P\) with nonnegative coefficients,
\[
 L^{-1}\sum_j P(X_j)=n^{o_P(1)},\qquad
 \max_j cP(X_j)=n^{o_P(1)}                                    \tag{10}
\]
uniformly in depth. Here an upper bound \(n^{o_P(1)}\) means exceeding \(n^\epsilon\) has probability tending to zero for every \(\epsilon>0\).

To verify (10), the matrix and preactivation bounds are those of Lemma 2. At initialization the marginal law of each stream is invariant under rotations fixing that input. This follows by applying the rotation to the output side of \(W_b\) and its inverse to the input side of \(W_a\) in each layer. Decompose the stream into its component parallel to the initial input and its orthogonal component. The former has coordinate maximum at most \(D_0n^\sigma\). Conditional on length, the latter is uniform in direction in dimension \(n-1\), with length at most \(r\). The branch output itself is uniform in direction conditional on nonzero length, with length at most \(r\), by left invariance of \(W_b\). For a uniform unit vector in dimension \(k\), the \(2p\)-moment of a coordinate is \((2p-1)!!/[k(k+2)\cdots(k+2p-2)]\), obtained by factoring a standard Gaussian into independent radius and direction. Applying this with \(p\ge\log(2nN)\) bounds every fixed moment of the coordinate maximum by the corresponding power of \(O(\sqrt{1+\log(2nN)})\) after multiplying by \(r\). The bounds also hold conditional on independent initial inputs. Markov gives the first assertion of (10), and \(\max_j cP(X_j)\le (L^{-1}\sum_j P(X_j)^2)^{1/2}\) gives the second.

In the estimates that follow, \(P\) can increase from one occurrence to the next. Each occurrence is a fixed polynomial depending only on the activation bounds and \(\rho,D_0\). Formulae (1)–(3) give the finite-width test without these polynomial majorizations. On the broad box \(\mathcal C_j\), the preactivation change is at most \((1+2U_j)R\). The branch change in Euclidean norm is at most \(RP(X_j)\): the change before branch normalization is bounded by
\[
 \|\delta W_b\|\,\|\phi(z)\|+
 B_j\|\phi(z)-\phi(z^0)\|,
\]
where \(\|\phi(z)\|\le r P(X_j)\), and branch normalization is \(1/\rho\)-Lipschitz. Consequently \(\|B-h\|_\infty\le n^\sigma P(X_j)\). The parameter derivatives satisfy
\[
 p_{ja}\le c n^\sigma P(X_j),\qquad p_{jW_a},p_{jW_b}\le c r P(X_j).
\]
Indeed the gain derivative contains \(\operatorname{diag}(B-h)\). For the two weight derivatives use respectively \(\|\delta W_a h\|\le r\|\delta W_a\|_F\) and \(\|\delta W_b\phi(z)\|\le rP(X_j)\|\delta W_b\|_F\). The outer spherical normalization has derivative norm at most two here.

Thus
\[
 d_{ja}\le Kc^2 n^{-\gamma+\sigma}P(X_j),\qquad
 r d_{jW_a},r d_{jW_b}\le Kc^2 n^{-\gamma}P(X_j),
\]
with \(C_0\) absorbed into \(P\). Also
\[
 2K\sum_jP_j\le c K^2 n^{-\gamma+2\sigma} L^{-1}\sum_jP(X_j).
\]
Since \(K=n^{o_P(1)}\) uniformly in \(L\), (10) proves the radius and forcing checks.

For clarity, the derivative check needs the residual factor \(c\) even for changes of tangent space. In the smooth case the bound is
\[
 e_j\le cR P(X_j).                                               \tag{11}
\]
To verify it write \(q=x/\|x\|\), \(d_0=A(B(rq)/r-q)\), \(A=\operatorname{diag}(a)\). The extension equals
\[
 x+c\int_0^1\|x\|\,DN_1(q+s c d_0)d_0\,ds .
\]
On differentiating its integrand in a unit direction \(v\), the three terms are
\[
\begin{split}
 &(q^\top v) DN_1(Y)d_0,\\
 &D^2N_1(Y)[(I+scA(J_B-I))P_{q^\perp}v,d_0],\\
 &DN_1(Y)A(J_B-I)P_{q^\perp}v,\qquad Y=q+scd_0.
\end{split}
\]
All derivatives of \(N_1\) up to order three are bounded on the relevant segments, which stay away from zero. The changes in \(q,A,d_0\) are at most \(RP(X_j)\). In \(J_B=D B_{\rm norm}(F) W_b D_\phi W_a\), the diagonal changes by at most \(RP(X_j)\) by the polynomial bound on \(\phi''\). The normalizer derivative is
\[
 D B_{\rm norm}(F)=\lambda(F)\left(I-\frac{FF^\top}{n\rho^2+\|F\|^2}\right).
\]
Its change is bounded by \(RP(X_j)\) from the preceding estimate on \(F\). Subtracting the displayed three terms at the two points proves (11).

For ReLU there is one additional term,
\[
 c P_0(U_j+B_j)\,
 \mathbf1\{\min_{i,k}|(W^0_{a,j}h_{j,i})_k|\le(1+2U_j)R\},     \tag{12}
\]
where \(P_0\) is a fixed polynomial. The difference of two allowable diagonals is at most one and vanishes off this event. Its coefficient only needs weight norms, since \(\|d_0\|\le 2(1+c)\) and \(\lambda\le1/\rho\).

The expected value of (12) is at most \(C c nN R\) with a depth- and width-independent \(C\). To see the linear dependence on \(R\), fix one example and row conditional on the past. Write \(z=w^\top h\sim N(0,1)\) and decompose \(W_a\) into its independent Gaussian remainder and \((z/r)e_k(h/r)^\top\). If the norm of the remainder is \(U'\), the event implies \(|z|\le 2R(1+2U')\), because \(R\le1/8\). On it \(U_j\le 2(1+U')\). Integrate the bounded density of \(z\) on that interval. The remainder has uniformly bounded norm moments by the Gaussian matrix bound and the removed rank-one term. The independent \(W_b\) also has uniformly bounded norm moments. Summing over the \(nN\) choices proves the estimate.

Now \(\sum cRP(X_j)=n^{-b+o_P(1)}\). The expectation of the sum of (12) is \(O(n^{1-b})\). In both cases \(K\sum_j e_j=o_P(1)\), by Markov and the strict slack in the choice of \(b\). This proves the remaining check. Lemmas 2 and 3 give (9). \(\square\)

The extra power of \(n\) in the ReLU sufficient condition comes from testing whether *any* gate changes. **Proved:** the argument above gives that cost. I do not have a necessity result for that power.

## 3. A linear-loss counterexample to target 2

**Theorem 5 — antipodal finite difference. Proved.** There are a fixed admissible depth, an odd bounded \(C^3\) activation with polynomially growing derivatives, a fixed positive floor, \(N=16\), one Adam step, \(\varepsilon_A=1\), and deterministic scalar linear readouts with \(\ell(s)=s\), such that, along even widths tending to infinity,
\[
 \Pr\{ S_L^{\rm data}\ge c d_* n,\quad
        V_L^{\rm data}\ge c^2 d_*^2 n^2,\quad
        Z^{\rm data}_{n,L}\ge c d_* n\}>10^{-8}                 \tag{13}
\]
for all sufficiently large \(n\). One can take \(L=64,\ c=1/8,\ d_*=c^4/(10^4\rho)\). The output-gradient Lipschitz constant is zero in the ambient Euclidean metric. The norm of that gradient grows with \(n\).

Here are the construction and proof details. In particular, the signs needed for this example do not require a rapidly varying scalar loss.

**Lemma 5a — implementing the stencil. Proved.** Let \(\theta\) be a smooth cutoff between zero and one, equal to one on \([-1/8,1/8]\) and zero outside \([-1/4,1/4]\). Set
\[
 k(s)=\theta(s)s_+^4,\qquad
 \phi(z)=\sin(z^3)+k(z-1)-k(-z-1).
\]
Then \(\phi\) is odd, \(|\phi|\le2\), and its pieces have polynomial derivative bounds through order five. Use
\[
 \rho=10^6(1+\sqrt{\mu_2}),\qquad
 \eta_a=c,\quad \eta_W=0.
\]
Let \(v\) have half its entries \(+1\) and half \(-1\), and put \(x(s)=\mathbf1\cos s+v\sin s\), \(e=1/(1024 n)\). For \(j=0,\ldots,4\), take \(\binom4j\) copies of \((-1)^j x(je)\). For every parameter setting for which the maps are defined, every block is odd. Hence, for any unit vector \(p\), the unscaled batch output \(p^\top\sum_i h_L(x_i)\) is exactly the fourth forward difference of \(p^\top h_L(x(s))\). The identity survives parameter differentiation. This proves the lemma. Repeated inputs are permitted in target 2. If distinct streams are desired, shift the angles of the copies by distinct amounts at most \(n^{-10}\), retaining the angle zero for the first input. The error estimate in the next lemma absorbs these shifts.

**Lemma 5b — one isolated row in the gain gradient. Proved.** There is a deterministic unit readout direction \(p=p_n\) such that with limiting lower probability greater than \(10^{-8}\) the unscaled batch gradient with respect to \(a_0\) is
\[
 T\big(\operatorname{diag}(q_0)w+E\big),\qquad
 |T|\ge C_\rho e^3/\sqrt n,\qquad
 \|E\|\le n^{-1/2}P(\log n),                                  \tag{14}
\]
where \(q_0=B_0(\mathbf1)-\mathbf1\), \(w\) is the transpose of a row of \(W_{a,1}\), \(C_\rho>0\) is independent of width, and \(P\) is a fixed polynomial. At that row \(w^\top h_1(0)=1+O(e)\). In this proof the argument \(0\) denotes input angle zero at initialization.

**Proof.** At each layer follow the input curve at zero and write \(z=w^\top h_j(0)\), \(z'=w^\top h'_j(0)\) for a new row. Conditional on the past these are independent centered normals, of standard deviations \(1\) and \(\|h'_j(0)\|/r\). Orthogonality follows by differentiating the constant stream norm.

With probability tending to one all the latter standard deviations lie in \([0.9,1.1]\). Here are explicit bounds establishing this. With probability tending to one all the weight norms are at most eight by the net estimate. For any unit tangent determined by preceding layers, \(\|D_\phi W_a v_0\|^2\) is the average of \(n\) independent copies of \(\phi'(G)^2 G_1^2\) with \(G,G_1\) independent normals. Its upper bound \(4(1+\mu_2)\) therefore holds with probability tending to one. Thus the branch tangent has norm at most \(16(1+\sqrt{\mu_2})/\rho\) and \(\|B\|/r\le16/\rho\). In the spherical derivative, the new radial direction differs from the old one by at most \(2c(16/\rho)/(1-c)\). The length multiplier on this predictable tangent is between \(0.999\) and \(1.001\), by the projected-length formula in Lemma 3. Induct over 64 layers, starting with \(\|x'(0)\|=r\). The same directional estimate applies to a single selected tangent propagated forward from layer two.

Call a row regular if its distance in \(z\) from \(\{-1,1\}\) exceeds \(e(4|z'|+0.01)\). The conditional failure probability is at most \(10e\) on the preceding range of standard deviations, by integration of the normal density. In layer one require one special row with
\[
 1-3.5e\le z\le1-3.4e,\qquad 0.9\le z'\le1.1,
\]
and all remaining rows regular. In every other layer require all rows regular. The special rectangle has probability at least \(0.0004e\) by the two normal densities. Row independence within each new layer and sequential conditioning give probability at least
\[
 0.0004\,ne(1-10e)^{64n}-o(1).
\]
The \(o(1)\) accounts for the preceding high-probability norm events, with finitely many layers. At the special row only the fourth node crosses \(+1\), and there its excess is at least \(0.09e\) for large \(n\), as follows also from the expansion below.

For precision about finite-difference errors, at the five nodes use cubic expansions in the angle, with coordinate remainders bounded by \(e^4P(\log n)\) for forward vectors. These estimates hold jointly with probability tending to one. They follow by the following finite induction.

1. The input has this expansion. Multiplication by a fresh Gaussian matrix preserves the class of expansions. Conditional on the preceding vectors, a coefficient vector of coordinate maximum \(D\) produces normal coordinates of standard deviation at most \(D\). This applies also to each of the five remainder vectors divided by \(e^4\). The Gaussian maximum bound costs at most a factor \(O(\sqrt{\log n})\) with probability tending to one.
2. Scalar application of \(\phi\) preserves the expansions by Taylor's theorem. Its third derivative is locally Lipschitz with a polynomial bound on the Lipschitz constant, including across the two joins. Normalized inner products of forward vectors preserve cubic expansions with the same remainder convention. Both scalar normalizers have denominators bounded away from zero, so scalar Taylor expansion and multiplication give the forward induction. In particular the linear prediction \(z+s z'\) has error \(O(e^2P(\log n))=o(e)\).
3. For each regular row, \(\phi'(z(s))\) has such a cubic expansion at the nodes because they stay on one piece. For the special row there is the additional term \(4(z(4e)-1)^3\) at node four. Near this join the cutoff equals one. The diagonal remainders have **operator norm** at most \(e^4P(\log n)\). The two normalization derivatives have cubic expansions in operator norm by their scalar and normalized outer-product formulas. Indeed every forward coefficient has norm divided by \(r\) bounded by a polynomial in \(\log n\).

Products of this fixed number of matrices preserve the operator remainder estimate, by expanding and collecting degrees. The fourth difference annihilates the cubic. In the additional special-row term one can freeze the other factors at angle zero, at a cost \(O(e^4P(\log n))\) in operator norm. The same reasoning applied to \(\operatorname{diag}(q_0(s))\) costs only a further polynomial in \(\log n\). For the distinct-copy variant, evaluating at the shifted nodes changes the smooth cubic terms by \(O(n^{-10}P(\log n))\) and changes the special term by \(O(e^2 n^{-10}P(\log n)+e^4P(\log n))\).

Explicitly, let \(H_j=DN_r\) at the initial pre-normalization vector, \(R_1'=D B_{\rm norm}(F_1)\), \(b_k=W_{b,1}e_k\) the selected column, and \(J_{\ge2}\) the downstream product starting at layer two. Backpropagation leaves
\[
 c^2\,4(z(4e)-1)^3
 \langle p,J_{\ge2}H_1R_1'b_k\rangle\,
 \operatorname{diag}(q_0)H_0^\top w
 \ +\ O_{\ell^2}(e^4P(\log n)).                               \tag{15}
\]
The vector paired with \(p\) has norm at least \(1/(8\rho)\) on the row event except on an event of probability \(o(1)\). To verify this, all columns \(b_k\) have norm \(1+o(1)\) and projection \(o(1)\) on the unit \(h_1(0)/r\), uniformly in \(k\), by Gaussian tails. The next radial direction differs by at most \(2c(16/\rho)/(1-c)\). Also \(R_1'/\lambda\) differs from the identity in norm by at most \((16/\rho)^2\), and \(\lambda\ge1/(2\rho)\). Apply the predictable-tangent lower estimate above to the resulting selected vector from layer two onward. Selection here uses just the layers up through layer one, before imposing the later regularity events.

For independent uniform \(p\), the absolute pairing exceeds the vector norm divided by \(2\sqrt n\) with probability at least \(3/16\). This is Paley–Zygmund applied to the squared coordinate, whose fourth moment before squaring is \(3/[n(n+2)]\) for a unit vector. Averaging fixes a deterministic \(p_n\) with at least the resulting joint probability. Its limiting lower bound exceeds \(10^{-8}\).

Finally \(H_0^\top w\) is a scalar between \(1/2\) and \(2\) times \(w\) projected off \(h_1(0)/r\). The removed component has norm \(O(1/r)\) since \(z=1+O(e)\). Absorb the scalar into \(T\). In (15) one may use \(C_\rho=c^2(0.09)^3/(8\rho)\) in (14). Division of the operator remainder by \(|T|\) costs at most \(O(\sqrt n/e^3)\), which proves (14). \(\square\)

**Lemma 5c — steering and stretch. Proved.** Use the readout \(n^6p_n^\top h\). On the events of Lemma 5b, after discarding a further event of probability \(o(1)\), the first interpolated stream reaches a point where a single layer-one preactivation has magnitude at least \(c^2r/8\) and \(|\cos(z^3)|=1\). All other layer-one preactivations at that point are \(o(r)\), uniformly over the rows.

**Proof.** Write \(f_\epsilon(y)=y/(|y|+\epsilon)\) coordinatewise. By (14) the first gain update divided by \(c\) is, up to an overall sign, \(f_{\epsilon'}(\operatorname{diag}(q_0)w+E)\), with \(\epsilon'=1/(n^6|T|)=O(n^{-5/2})\). Multiplying by \(q_0\) coordinatewise gives
\[
 |q_0|\odot\operatorname{sign}(w)+o_{\ell^2}(r).               \tag{16}
\]
Here is a verification accommodating the selected row. We have \(\|q_0\|_\infty\le P(\log n)\). With probability tending to one, uniformly in the \(n\) possible selected rows, only \(O(n^{1-1/16})\) coordinates have \(|w_i|<n^{-1/2-1/16}\), by the bounded Gaussian density and a binomial tail bound. Coordinates with \(|q_{0,i}|< n^{-1/16}\) already have negligible weighted norm. On the remaining coordinates the target magnitude is at least \(n^{-5/8}\). By (14) only \(O(n^{1/4}P(\log n)^2)\) coordinates can have \(|E_i|\ge n^{-5/8}/2\). Everywhere else the sign is correct and the soft-sign error is at most \(2n^{5/8}\epsilon'\). These estimates prove (16).

Uniformly in the selected row, \(\|w\|_1\ge0.7r\) and \(\|w\|\le1.1\) with probability tending to one, by Gaussian concentration, or the fourth central moment bound followed by a union bound. Thus
\[
 \sum_i |q_{0,i}w_i|\ge \|w\|_1-\|B_0(\mathbf1)\|\|w\|
 \ge (0.7-17.6/\rho)r.
\]
The pre-normalized stream follows a line with displacement at its endpoint given by \(\pm c^2\) times (16). Its norm stays between \(0.8r\) and \(1.1r\). The selected preactivation starts at \(1+O(e)\) and reaches absolute value greater than \(c^2r/4\). Continuity gives the stated cosine choice between \(c^2r/8\) and \(c^2r/4\) for large \(n\).

For each possible selected row, the line with its error in (16) removed depends only on layer zero, that row, and an overall sign. All the other rows have Gaussian inner products of size \(O(\sqrt{\log n})\) with its initial vector and displacement vector, simultaneously for all ordered pairs, since these vectors have norm \(O(r)\). Restoring an \(o(r)\) error affects each inner product by \(o(r)\). This proves the lemma. \(\square\)

**Completion of Theorem 5. Proved.** At the chosen point the selected activation derivative has absolute value \(3z^2\ge 3c^4 n/64\). Every other activation derivative is \(o(n)\). Therefore \(W_bD_\phi W_a\) equals the selected rank-one term \(\phi'(z)b_k w^\top\) plus an \(o(n)\) operator, since the Gaussian weight norms are bounded. Branch normalization has \(\lambda\ge1/(2\rho)\) and its remaining factor is within \((16/\rho)^2\) of the identity.

For the signed stretch, project the column and row of this rank-one term onto the current tangent space. The column \(b_k\) has inner products \(o(1)\) with the normalized current stream and with \(w\). Indeed all possible ideal line vectors in Lemma 5c and the rows \(w\) are independent of \(W_{b,1}\), and the restored stream error divided by \(r\) is \(o(1)\). The tangent projection of \(w\) has norm at least \(0.9\) for large \(n\), since \(|w^\top h_1|/r\le c^2/4\) and the row norms converge uniformly to one. For either sign of a rank-one term \(a b^\top\), the maximum of its signed quadratic form on the unit sphere is at least \((\|a\|\|b\|-|\langle a,b\rangle|)/2\) in dimension at least two. This follows by diagonalizing its symmetric part on the span of the two vectors. The branch-normalizer correction is smaller than \((16/\rho)^2\) times the rank-one norm. Subtracting the radial term, of magnitude at most one, still gives \(\xi\ge d_*n\) for large \(n\). Also \(M\ge d_* n\).

For the actual block derivative, the trained gain diagonal differs from identity by at most \(c\). The next unit radial direction differs from the current one by at most \(2(c^2+c(1+c)16/\rho)/(1-c)<0.04\), by comparing the pre-normalization vector to \((1-c)h\). Thus multiplying the dominant column by the gain diagonal and projecting off the next radial direction retains more than half its length, including the branch-normalizer correction. The bounded skip derivative and \(o(n)\) remainder give block norm at least \(c d_* n\). Taking this one-block interval proves all three bounds in (13). \(\square\)

**Independence of the proposed hypotheses. Proved.** A linear loss with coincident inputs and \(\varepsilon_A=1\) satisfies target 2's premises without separation. Antipodal inputs have distance \(2r\) and can be trained with \(\varepsilon_A=0\). Even at positive epsilon, separation puts no bound on the output Hessian, as \(d_n(h)=n h_1^2\) illustrates. In Theorem 5 the near-coincident nodes remain essential to the proof. It gives no separated-input counterexample. A width-uniform bound on the **norm** of the output gradient would also exclude that construction.

## 4. Removing the branch floor

**Theorem 6 — failure of floor-uniform variance tightness. Proved.** For ReLU, already at initialization and on one deterministic input, \(V_L^{\rm data}\) is not tight uniformly over \(0<\rho\le1\) and depth, even at fixed width \(n\ge4\).

**Proof.** In a fresh layer require row one to have preactivation \(0<z<\rho\) and all other preactivations to be negative. Also require the component of row one perpendicular to the input to have norm at least \(1/2\), and its output column \(b\) to have norm in \([1/2,3]\). Conditional on the past the probability is at least
\[
 p=2^{1-n}\frac{e^{-1/2}}{16\sqrt{2\pi}}\,\rho .
\]
Indeed \(z\) is standard normal and independent of the perpendicular component. The squared norm of that component has law \(\chi^2_{n-1}/n\), and Paley–Zygmund gives probability at least \(1/4\) of exceeding \(1/4\). For the column use \(\chi^2_n/n\), Paley–Zygmund for the lower endpoint, and Markov's bound \(1/9\) for exceeding \(9\), again leaving probability at least \(1/4\).

On this event \(F=bz\), \(\lambda(F)\ge1/(2\rho)\), and \(\|W_bD_\phi W_a\|=\|b\|\|w\|\ge1/4\). Hence \(M^2\ge1/(64\rho^2)\). The event indicators are independent over depth: their conditional probability is constant by rotation invariance and fresh layers. For \(L p\ge16\), the count exceeds or equals \(Lp/2\) with probability at least \(3/4\) by Chebyshev. Taking the full interval gives
\[
 \Pr\left\{V_L^{\rm data}\ge \frac{p}{128\rho^2}\right\}\ge\frac34.
\]
The threshold diverges as \(\rho\downarrow0\) at fixed \(n\). One may also take \(\rho=4^{-n}\) and sufficiently large depth to obtain divergence with growing width. The same example applies to the sphere variance supremum. \(\square\)

For an engine statement, **proved**, (1) is the finite-width premise with a factor-two transport guarantee. Equation (7) with (8) is a sufficient model-and-data scaling rule when a large-width guarantee uniform in depth is intended. Neither requires separation or a Lipschitz constant for the output gradient. Theorem 5 rules out substituting a Lipschitz constant for the gradient-size control in general. The optimal gradient scaling, the bare separated-input claim, and the bare ReLU signed-sum claim remain unresolved here.