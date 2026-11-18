**Proved.** The data certificate holds. The trained probabilistic assertion is false, even for a smooth activation in the specified \(C^3\) class, a scalar affine readout, a single smooth scalar loss shared by all examples, five deterministic training inputs, and one Adam step. At a fixed admissible depth, with probability bounded below independently of width, one executed block has stretch of order \(\sqrt n\). On the same event \(S_L^{\rm data}\) is at least of order \(\sqrt n\) and \(V_L^{\rm data}\) is at least of order \(n\).

The output-loss property used in the counterexample is the chain rule. The gradient is a sum of transposed output Jacobians applied to output cotangents. Five scalar output cotangents can form a fourth finite difference. This cancels the smooth part of a backpropagated gradient to sufficient accuracy to isolate one row of the next layer. The construction below uses a fixed loss: it is chosen before the Gaussian initialization is drawn. Its derivatives are not bounded uniformly over the ranges of outputs at all widths. The question imposes no such bound.

## 1. The deterministic certificate

**Proved — Lemma 1 (executed-path product).** Put \(K=8(1+D_a)^2\). Under the hypotheses of the supplied stretch lemma,
\[
 Z^{\rm data}_{n,L}\le \exp(S_L^{\rm data}+K V_L^{\rm data}).
\]
For smooth blocks the assertion uses the usual tangent derivative. For ReLU it holds for products of allowable block Jacobians, including a supremum over those products. If \(Z^{\rm data}\) literally uses a classical derivative, its definition needs differentiability at the points in question or a convention at kinks. The interpolation supremum cannot in general be justified by asserting almost-sure differentiability at each *fixed* interpolation time.

*Proof.* Fix the interpolation time, example, interval and unit starting tangent. If a partial product kills the vector, the final stretch is zero. Otherwise normalize after each multiplication. The logarithm of the final norm is exactly the sum of the one-step log norms. Apply the supplied inequality term by term, using \(\|J_B\|\le M_j\) when \(M_j\) is the specified upper bound. Take the suprema. This proof also gives the sharper certificate with a **single** supremum of \(c\sum\xi_j+Kc^2\sum(1+M_j)^2\). No chordal-to-geodesic factor occurs. ∎

## 2. Output-loss counterexample

**Proved — Theorem 2.** The following choices work:
\[
 \begin{gathered}
 L=64,\quad c=1/8,\quad s=c/(1-c)=1/7,\quad
 \rho=10^9,\quad t=1,\quad \epsilon_A=1,\\
 \kappa_a=1,\quad\eta_a=c,\quad\eta_W=0,\qquad
 \phi(x)=\sin(x^2)+(x_+)^4e^{-x^2}.
 \end{gathered}
\]
Either Adam decay parameter may be chosen arbitrarily in its stated range. There exist deterministic scalar affine readouts \(f_n\), one smooth \(\ell:\mathbb R\to\mathbb R\), and five deterministic inputs at each width such that, for all sufficiently large \(n\), with probability at least
\[
 p_* = 10^{-15}\,2^{-L}\,3^{-5}\,2^{-4L-40},
\]
all three inequalities hold:
\[
 Z^{\rm data}_{n,L}\ge \frac{c^3}{1000\rho}\sqrt n,\qquad
 S^{\rm data}_L\ge \frac{c^3}{1000\rho}\sqrt n,\qquad
 V^{\rm data}_L\ge \frac{c^4}{10^4 L\rho^2}n.
\]
In particular the counterexample concerns the signed term itself, including the normalization subtraction. The step satisfies the movement cap with \(D_a=1\) and the depth satisfies the certificate condition with equality.

Here and below \(P_h=I-hh^\top/n\) for \(h\in S_r\). The initial block, with gates equal to one, can be written \(N_r(h+sB(h))\). Write \(A=W_a,\ C=W_b\) inside an individual block, and \(R(F)=F/\sqrt{\rho^2+\|F\|^2/n}\). Two formulas used in the proof are
\[
 DN_r(y)=\frac r{\|y\|}P_{N_r(y)},\qquad
 DR(F)=\lambda\left(I-\frac{FF^\top}{n\rho^2+\|F\|^2}\right).
\]

### Isolating one row on the forward pass

**Proved — Lemma 3 (five inputs and a single change of formula).** Set \(d=2^{-4L-40}\), \(\delta=d/n\), and use inputs
\[
 H(k\delta)=\mathbf1\cos(k\delta)+v\sin(k\delta),\qquad 0\le k\le4,
\]
where \(v\perp\mathbf1,\ \|v\|=r,\ \|v\|_\infty\le2\). Alternating \(+1,-1\) pairs with a final zero if needed, rescaled to norm \(r\), give such a \(v\). Number the blocks starting at zero. With probability at least \(10^{-10}d\,2^{-L}\) for all sufficiently large \(n\), the following hold at initialization.

- Every preactivation has the same sign on the five samples as on sample zero, except one row \(w\) in block 1. That row is negative on samples 0 through 3 and has preactivation \(z\in[\delta/4,2\delta]\) on sample 4.
- All final pairwise distances are at least \(2^{-L-1}r\delta\).
- With \(e\) the coordinate of this exceptional row, define, on sample 4,
  \[
  k_1=s\,DN_r(h_1+sB_1)\,DR(F_1)\,C_1e,\qquad
  U=D(G_{L-1}\circ\cdots\circ G_2)(h_2).
  \]
  Then \(\|Uk_1\|\ge 2^{-L}s/(4\rho)\).

*Proof.* Here are the estimates controlling the event, including the effects of the later blocks. For a fresh Gaussian row and two sphere points \(h,h'\), the probability of opposite signs is their angle divided by \(\pi\), hence at most \(\|h-h'\|/(2r)\). For a fresh matrix \(A\),
\[
 \begin{split}
 \mathbb E\|\phi(Ah)-\phi(Ah')\|^2&\le 10^5\|h-h'\|^2,\\
 \mathbb E\|\operatorname{diag}(\phi'(Ah))Av_0\|^2&\le10^5\|v_0\|^2 .
 \end{split} \tag{1}
\]
Indeed \(|\phi|\le2,\ |\phi'(x)|\le20(1+|x|)\). Apply the mean value bound \(20(1+|Ah|+|Ah'|)\) rowwise and Cauchy–Schwarz with the Gaussian fourth moment \(3\sigma^4\). The second estimate uses the same fourth-moment bound and needs no independence between the two row projections.

With probability \(1-o(1)\) all weight matrices have norm at most 4. For example, use a \(1/4\)-net of size \(9^n\) on the input sphere and the chi-square exponential bound for \(\|Ax\|>3\) at one net point. Its exponent is \(-n(9-1-\log9)/2\). On this matrix event \(\|F\|\le8r,\ \|B\|\le8r/\rho\).

For the ten pairs of points, and one specified tangent if required, use (1) and Markov to bound each activation difference or differentiated activation by \(10^5\) times its input norm. Their joint failure probability is at most \(11\cdot10^{-5}\). On success the corresponding branch differences and derivatives are bounded by \(4\cdot10^5/\rho\) times the input norm. For input distances at most \(r/4\), block output distances are between \(1/2\) and 2 times input distances. The same factors apply to the specified tangent. For the lower distance bound, project the pre-normalization difference onto the perpendicular space of the first pre-normalization point. The component of \(h'-h\) along \(h/r\) has magnitude \(\|h'-h\|^2/(2r)\). The normalized pre-normalization direction differs from \(h/r\) by at most \(16s/\rho\). Subtract the branch-difference bound times \(s\), then multiply by \(r/\|h'+sB(h')\|\). This gives more than \(1/2\). For a tangent the initial radial component is zero. The upper bounds follow from the normalization formula, or for distances from \(\|N_r(y)-N_r(y')\|\le r\|y-y'\|/\min(\|y\|,\|y'\|)\).

In block 0 require no sign changes, these pair bounds, and the tangent bound for \(H'(0)\). This has probability at least \(1/2\) by the sign estimate and (1). Thus \(h_1'(0)\perp h_1(0)\) and \(r/2\le\|h_1'(0)\|\le2r\). At the five sample values we can use the smooth formula in which each scalar activation uses its sign at zero input *parameter* \(H(0)\), meaning its sign on sample zero. The values of \(h_1\) differ from their affine Taylor approximations at parameter zero by at most \(r\delta^2(\log n)^{O(1)}=o(\delta)\) with probability \(1-o(1)\). A derivative bound justifying this and the higher-order use of the same argument is proved in Lemma 4 below.

Conditional on this first block, a row of \(A_1\) has independent projections \(g=w h_1(0)\), \(g'=w h_1'(0)\), with standard deviations 1 and a number in \([1/2,2]\). Require
\[
 1\le g'\le2,\qquad |g+3.5\delta g'|\le\delta/8,\qquad \|w\|\le4.
\]
This has probability at least \(10^{-7}\delta\) for sufficiently large \(n\), by the two Gaussian densities and the independent perpendicular Gaussian component. The Taylor estimate gives the claimed signs and endpoint window. Every other row keeps its signs with probability at least \(1-40\delta\), by the distance bound after block 0. Independence and disjointness of the choices of exceptional row give probability at least \(10^{-8}d\).

Conditional on a designated row passing this test and all other rows keeping their signs, each ordinary row's contribution to the first estimate (1) increases in expectation by at most a factor two, by division by its conditioning probability. The exceptional row has activation differences at most \(500\delta\) on these samples by the projection test. Consequently the ten pair bounds with threshold \(10^5\) still succeed with probability greater than \(0.99\) for large \(n\). The independent column \(C_1e\) has norm at least \(0.9\) and projection on \(h_1(4\delta)/r\) of magnitude at most \(0.01\) with probability \(1-o(1)\). The two displayed derivative formulas, \(\|F_1\|\le8r\), and \(\|h_2-h_1\|\le16sr/\rho\) give \(\|k_1\|\ge s/(4\rho)\). Matrix norm failures can be discarded at total unconditional cost \(o(1)\), since \(d,L\) are fixed.

At each subsequent fresh layer require the pair and tangent bounds, using the current image of \(k_1\) as the tangent, and require no sign changes. The probability of any sign change is at most \(8n\,2^L\delta\), using the preceding upper distance bounds and comparing samples 1 through 4 to sample zero. The conditional success probability is at least \(1/2\). Multiplying the probabilities and allowing the indicated \(o(1)\) losses proves the lemma. ∎

**Proved — Lemma 4 (regularity of the frozen formulas).** In a fixed-depth initial network, replace each scalar activation by its smooth formula chosen on sample zero, that is, either \(\sin(x^2)\) or \(\sin(x^2)+x^4e^{-x^2}\). Along \(H(y)\), \(0\le y\le4\delta\), the following bounds hold with probability \(1-o(1)\). For each fixed derivative order, all stream derivatives in RMS norm, all preactivation derivatives in maximum norm, and the derivatives of all block input Jacobians in operator norm are bounded by powers of \(\log n\). The same bound in operator norm holds for derivatives of the Jacobian from \(a_0\) to the output stream. In particular each of these bounds, for any fixed finite list of orders, is at most \(n^\nu\) for **every specified** \(\nu>0\) and all sufficiently large \(n\), with probability tending to one.

*Proof.* Use ordinary derivatives with respect to \(y\). If an incoming curve \(b\) is independent of a fresh Gaussian row \(w\), and its derivatives of orders \(j,j+1\) have RMS norm bounded by \(D\), then, conditionally on the curve,
\[
 \left\|\sup_y |w b^{(j)}(y)|\right\|_{L^p}
 \le (1+4\delta)\sqrt{2p}\,D,\qquad p\ge2 .
\]
This follows by bounding the supremum by the starting value plus the integral of the absolute next derivative, and using the Gaussian moment bound and the integral triangle inequality. Take \(p=\lceil 8\log n\rceil\) and multiply the right side by \(e\) for a failure probability at most \(n^{-8}\) per row and order. Both smooth scalar formulas have polynomially bounded derivatives of every fixed order, so either choice preserves a power-of-log bound by the ordinary product and chain rules. The choice of sign may depend on the current row. The bound holds for both choices at once. Apply the fresh-row estimate again at \(C\). The two normalizations preserve RMS derivative bounds by differentiating their scalar denominators: the inner products divided by \(n\) are bounded by products of RMS norms, the branch denominator is at least \(\rho\), and \(\|h+sB\|/r\ge1-s\). Starting with two extra derivative orders per remaining layer pays for both fresh-row estimates. \(H\) has derivatives of RMS norm one at every order.

For the Jacobians use the displayed projection formulas and the factors \(C,\operatorname{diag}(\phi'),A\). A differentiated outer product divided by \(n\) has norm bounded by the product of the corresponding RMS norms. For the gate Jacobian there is also \(\operatorname{diag}(B_0-H)\), whose derivatives have maximum-norm bounds by the fresh-row estimate at \(C_0\) and \(\|H^{(j)}\|_\infty\le 3\). Products of finitely many such factors give the assertion. This argument applies to the frozen formulas throughout the interval, regardless of the signs between samples. ∎

### Producing the output cotangents

**Proved — Lemma 5 (a fixed smooth loss realizes the stencil).** At an additional probability cost of at most a factor \(10\,3^5\) in Lemma 3, one can prescribe output cotangents
\[
 n^{10} b_k p,\qquad (b_0,\ldots,b_4)=(1,-4,6,-4,1)
\]
on the five samples, with \(\|p\|\le2\) and
\[
 |\langle p,Uk_1\rangle|\ge 2^{-L}s/(400\rho\sqrt n).
\]
The readout and loss implementing this can be selected deterministically before initialization.

*Proof.* First draw \(p\sim N(0,I/n)\) independently. Conditional on the forward event, the last inequality fails with probability at most \(0.01\) by the one-dimensional Gaussian small-ball bound. With probability greater than \(0.95\), all ten scalar output gaps \(|p^\top(h_L^i-h_L^j)|\) exceed \(b=2^{-L-1}\delta/1000\) and \(\|p\|\le2\), using Lemma 3 and the same bound. Partition the scalar line into cells of length \(b\) with an independent uniform shift in \([0,b]\). With probability at least \(0.9\) all five outputs lie more than \(b/100\) from a boundary. Their cells are distinct. Give each cell an independent uniform label in \(\{1,-4,6\}\). With probability \(3^{-5}\) the five labels match the stencil. A smooth scalar function can have derivative equal to \(n^{10}\) times the label on each cell core: interpolate the derivative across the margins with a smooth step flat at its ends, then integrate.

Averaging over these independent choices gives deterministic choices at each width with the asserted joint probability, including any initialization events of probability \(1-o(1)\) used below. To obtain literally one scalar loss at all widths use \(f_n(h)=n^3+p_n^\top h\). Copy the prescribed derivative to the interval \(n^3+[-2\sqrt n,2\sqrt n]\), using a smooth cutoff equal to one there and supported on the interval enlarged by one at each end. These supports are disjoint for \(n\ge4\). Their locally finite sum is smooth and has a smooth primitive \(\ell\). This construction uses only \(\sum_i\ell(f_n(h_L^i))\). ∎

### Backpropagation and steering

**Proved — Lemma 6 (the surviving row).** Use sample 4 to define \(Q=B_0-H\) in block 0. On the preceding events, apart from initialization events of probability \(o(1)\), the gradient with respect to \(a_0\), divided by \(n^{10}\), has the form
\[
       A_*\,\bigl(Q\odot w+E\bigr),\qquad
 |A_*|\ge \frac{2^{-L}s^2\delta^3}{10^6\rho\sqrt n},
 \qquad \|E\|\le n^{-2/5}.
\]
Here a row and its transpose are identified as vectors.

*Proof.* Write \(g(y)\) for the frozen network's gate gradient with output cotangent \(p\). Its fourth forward difference has norm at most \(\delta^4\sup_y\|g^{(4)}(y)\|\), by integrating four times on \([0,\delta]\). Lemma 4 bounds this by \(\delta^4(\log n)^{O(1)}\). The actual gradients on samples 0 through 3 agree exactly with the frozen ones.

On sample 4 restore the single omitted scalar term \(D(z)=z^4e^{-z^2}\). The change of activation value is at most \(16\delta^4\). The change of the block-1 input Jacobian is
\[
              D'(z) k_1 w^\top+O_{\rm op}\bigl(\delta^4(\log n)^{O(1)}\bigr).
\]
Indeed, the differentiated activation supplies the displayed rank-one term with the **actual** two normalization derivatives. In the remaining terms only the normalization arguments change, by at most \(64\delta^4\) before normalization. The same order of error up to powers of \(\log n\) applies to the later stream values and Jacobians. To verify this last estimate, use the sample-zero smooth formulas at all later layers, which by Lemma 3 are also the actual formulas at sample 4. In a Euclidean unit ball around the frozen sample, every preactivation is bounded by its frozen maximum plus 4. The first two derivatives of each scalar formula there are bounded by powers of \(\log n\). The first two derivatives of the normalizations are bounded on the segment for these perturbations, by their denominator bounds. The mean value inequality, applied successively through the fixed number of layers, proves the error estimate. There is no assumption about signs along that segment.

The block-0 gate Jacobian is
\[
       \frac{sr}{\|H+sB_0\|}\,P_{h_1}\operatorname{diag}(Q).
\]
Backpropagating the rank-one term gives the asserted coefficient
\[
 A_*=D'(z)\langle p,Uk_1\rangle\,sr/\|H+sB_0\|.
\]
Use \(z\in[\delta/4,2\delta]\), \(D'(z)=e^{-z^2}(4z^3-2z^5)\), and Lemma 5 for its lower bound. Replacing \(P_{h_1}w\) by \(w\) has norm error \(|z|/r\) before multiplication by \(\operatorname{diag}(Q)\). The other errors after division by \(|A_*|\) are bounded by \(\sqrt n\,\delta(\log n)^{O(1)}\) times a width-independent constant. Both errors together are at most \(n^{-2/5}\) for sufficiently large \(n\). ∎

**Proved — Lemma 7 (Adam converts the row to a stream displacement).** On sample zero let \(Q^0=B_0(\mathbf1)-\mathbf1\). Absorb the minus sign of gradient descent in the definition of \(d_0=Q^0\odot\Delta a_0/c\). Then
\[
 \left\|d_0-\sigma Q^0\odot\operatorname{sgn}(Q)\odot
                    \operatorname{sgn}(w)\right\|=o(r)
 \quad\text{for some }\sigma\in\{-1,1\},\qquad
 |w^\top d_0|\ge r/2 .
\]
These estimates hold after discarding events of probability \(o(1)\).

*Proof.* Bias correction at step one gives the scalar update ratio \(g/(|g|+1)\). In Lemma 6 units its denominator floor is \(1/(n^{10}|A_*|)\le n^{-5}\) eventually. Every Gaussian row of \(A_1\) has at most \(n^{0.98}\) entries with absolute value below \(n^{-0.55}\), with probability \(1-o(1)\). Indeed the count is binomial with mean at most \(n^{0.95}\); the binomial exponential bound followed by a union bound proves the assertion. At most \(4n^{0.4}\) entries of \(E\) exceed \(n^{-0.6}/2\) in absolute value by its squared norm bound. Outside these two exceptional sets and where \(|Q_i|\ge n^{-0.05}\), the sign is correct and the Adam ratio differs from that sign by at most \(2n^{-4.4}\). The exceptional sets cost \(o(r)\) in weighted norm since \(\|Q^0\|_\infty\le(\log n)^{O(1)}\). Where \(Q_i\) is small, use \(\|Q-Q^0\|_\infty\le\delta(\log n)^{O(1)}\) from Lemma 4. This proves the first assertion.

Uniformly over the \(n\) rows, \(\|w\|_1\ge0.7r\) and \(\|w\|\le 4\) with probability \(1-o(1)\). The first bound follows by the exponential Markov inequality for the lower tail of a sum of independent \(|N(0,1)|\), whose mean exceeds \(0.79\). Now \(\|Q^0+\mathbf1\|\le8r/\rho\), and \(Q^0\operatorname{sgn}(Q)\) differs coordinatewise from \(|Q^0|\) by at most \(2|Q-Q^0|\). Taking the scalar product with \(w\) proves the second bound. ∎

**Proved — Lemma 8 (one-block lower bounds).** On the event of Lemma 7 there is an interpolation time on sample zero for which the exceptional row gives the three bounds of Theorem 2, up to discarding events of probability \(o(1)\).

*Proof.* The input to block 1 is exactly
\[
 h(u)=N_r(x_0+uc^2d_0),\qquad x_0=(1-c)\mathbf1+cB_0(\mathbf1).
\]
Here \(\|d_0\|\le\|Q^0\|\le(1+8/\rho)r\). At \(u=0\) the exceptional preactivation is \(O(\delta)\) by its defining test, and at \(u=1\) its magnitude exceeds \(c^2r/4\) by Lemma 7. By continuity choose a time with
\[
 c^2r/10\le |w^\top h(u)|\le c^2r/5,\qquad
                  |\cos((w^\top h(u))^2)|=1.
\]
Such values exist for all sufficiently large \(n\) by the spacing of integer multiples of \(\pi\) in the squared interval. In particular the exceptional activation derivative has magnitude at least \(c^2r/6\).

For clarity, the other rows cannot cancel this derivative. Conditional on block 0, for each candidate row \(w_j\) form the ideal displacement \(d_j=Q^0\odot\operatorname{sgn}(Q)\odot\operatorname{sgn}(w_j)\). It has norm at most \(2r\) and is independent of each other row \(w_i\). Gaussian tails and a union bound over \(n^2\) pairs give \(\max_{i\ne j}|w_i^\top d_j|\le 10\sqrt{\log n}\) with probability \(1-o(1)\). The same bound holds for the projections of \(x_0\) on all rows. Lemma 7, the matrix norm bound, and the lower bound \(\|x_0+uc^2d_0\|\ge r/2\) therefore make every other preactivation \(o(r)\), uniformly in \(u\). Their derivative diagonal has norm \(o(r)\). For \(b=C_1e\) the remaining exceptional term is thus
\[
                  C_1\operatorname{diag}(\phi') A_1
                    =\phi'(w^\top h)b w^\top+o_{\rm op}(r).
\]

Here are details of the projection and sign in the stretch estimate. With probability \(1-o(1)\), simultaneously for all candidate rows, the matching Gaussian column has norm in \([0.9,1.1]\), has inner product \(o(1)\) with the row, and has projection of norm \(o(1)\) onto \(\operatorname{span}(x_0,d_j)\). Conditional on block 0 and \(A_1\), these follow from Gaussian tails in at most two dimensions and a union bound. The actual direction \(h/r\) is within \(o(1)\) of this span. Also \(\|w\|\in[0.9,1.1]\) uniformly, and \(|w^\top h|/r\le c^2/5\) at the chosen time. Thus, putting \(b_T=P_h b,\ w_T=P_h w\), we have \(\|b_T\|\|w_T\|>0.79\) and \(|b_T^\top w_T|=o(1)\). The maximum tangent Rayleigh quotient of either sign of \(b w^\top\) is at least \(0.39\): the two eigenvalues of its tangent symmetric part are \((b_T^\top w_T\pm\|b_T\|\|w_T\|)/2\). Multiplying \(b\) by the matrix in parentheses in \(DR\) changes it by at most \(1.1\cdot64/\rho^2\). Since \(\lambda\ge1/(2\rho)\), subtracting \(\langle h/r,B/r\rangle\), of magnitude at most one, still gives
\[
             \sup_{v\perp h,\ \|v\|=1}\xi(h,v,J_B)
                       \ge c^2r/(100\rho)
\]
eventually. This proves the bounds for \(S_L^{\rm data}\) and \(V_L^{\rm data}\) by using the one-block interval and \(M\ge\|J_B\|\) (or directly the rank-one formula).

For actual transport, the differentiated pre-normalization map is \(I-c\operatorname{diag}(a)+c\operatorname{diag}(a)J_B\). Its final normalization projects perpendicular to the block output. The trained gate satisfies \(\|a-\mathbf1\|_\infty\le c\). The block's pre-normalization point differs from \((1-c)h\) by at most \((c^2+c(1+c)8/\rho)r\), so its unit direction is within \(0.04\) of \(h/r\). Consequently projection onto its perpendicular leaves norm greater than \(0.6\) of the exceptional column in absolute units, even after the \(DR/\lambda\) correction and multiplication by \(\operatorname{diag}(a)\): the latter changes the column by at most \(c\) times its norm. Apply the derivative to \(w_T/\|w_T\|\). The exceptional term has size at least \(c(c^2r/6)(0.6)(0.89)/(2\rho)\) before the last scalar normalization. All other branch terms are \(o(r)\), the residual term is bounded by two, and the last scalar factor exceeds \(1/2\). This proves the asserted lower bound on \(Z^{\rm data}\). ∎

**Proved — conclusion of Theorem 2.** The forward-event probability, the loss-realization probability, and the finitely many unconditional \(o(1)\) exclusions give the stated \(p_*\) by averaging as in Lemma 5. This is a failure in probability of any all-depth subpolynomial-width bound. It does not require a depth tending to infinity, a sphere supremum, an initialization-dependent readout, or a parameter term in the objective. The \(C^3\) assertion in the question includes this activation; the proof makes no claim that five-point cancellation works for every smoother activation.

## 3. Surviving bounds and the floor

**Proved — width bounds for the counterexample and the ReLU quadratic term.** For the activation of Theorem 2 at that fixed depth the orders \(\sqrt n\) and \(n\) for the signed and quadratic suprema are sharp as worst-case upper bounds in probability. Indeed \(\max|Ah|\le4r\) on the matrix event, \(|\phi'|\le20(1+4r)\), and hence \(M\le320(1+4r)/\rho\) everywhere. Summing the one-step bounds \(\xi\le M+1\) and \((1+M)^2\) proves the upper orders. Lemma 1 gives the loss-independent data certificate with the actual path sums; the example precludes replacing those sums by the proposed trained bounds in the stated class.

For ReLU and fixed positive floor there is a stronger universal replacement for the quadratic term alone: it is tight **jointly in width and depth** under the given movement cap. In fact, put \(D=\kappa_W\Gamma_t\), let \(X\) be the norm of a Gaussian weight matrix, and put
\[
 H_D= (4+D)^2+\int_4^\infty 2(x+D)
       \min\{1,9^4\exp[-2((3x/4)^2-1-\log((3x/4)^2))]\}\,dx .
\]
Then \(\mathbb P(V_L^{\rm data}>R)\le [2+2\rho^{-2}H_D^2]/R\), also for the sphere version. To see this, the same net and chi-square estimate as in Lemma 3 bounds \(\mathbb P(X>x)\) by the integrand's tail factor for \(x\ge4,\ n\ge4\), since the \(n\)-dependent bound decreases from \(n=4\) there. Tail integration gives \(\mathbb E(X+D)^2\le H_D\). Bound the path sum by the full-depth average with \(M_j\le(\|C_j^0\|+D)(\|A_j^0\|+D)/\rho\), use independence of the two initial matrices, and apply Markov. This estimate gives no signed cancellation.

**Proved — Lemma 9 (floor dependence is necessary).** Even on one executed initial ReLU stream, neither the quadratic average nor the proposed average with \(\Lambda\) is tight jointly in \(L\) and \(\rho\downarrow0\). Width \(n=4\) suffices.

*Proof.* Fix \(n=4\). Conditional on the incoming stream, require that the first preactivation be \(z\in(0,1)\), the other three be negative, the perpendicular component of the first row have norm at least \(1/2\), and the first column of \(C\) have norm in \([1/2,2]\). The probability measure of this event in \(dz\) is at least \(a\,dz\), where the explicit positive constant is
\[
 a=\frac{e^{-1/2}}{8\sqrt{2\pi}}\,
       \mathbb P(\chi_3\ge1)\,\mathbb P(1\le\chi_4\le4).
\]
This follows from Gaussian orthogonal decomposition and independence. On the event, \(\|CDA\|\ge1/4\), \(F=zC e_1\), and \({\rm RMS}(F)\le z\). Both \(\lambda(F)\) and \(\min(1/\rho,2/{\rm RMS}(F))\) are at least \(1/(\rho+z)\). Thus the mean of even the *first-power* lower bound is at least
\[
             \frac a4\log(1+1/\rho).
\]
The lower-bound variables \(\mathbf1_{\rm event}/[4(\rho+z)]\) are independent and identically distributed across depth: their conditional law given earlier layers is constant by rotational invariance. At each fixed \(\rho>0\) they are bounded, so their empirical average converges in probability to its mean, by the variance bound. Choosing first \(\rho\) and then \(L\) makes this average exceed any prescribed threshold with probability arbitrarily close to one. The quadratic average dominates the same lower bound since \((1+M)^2\ge M\). The interpolation supremum includes initialization. ∎

The floor obstruction concerns the proposed averages themselves. A bound for transport based on a different treatment of near-zero branches would require a separate argument.