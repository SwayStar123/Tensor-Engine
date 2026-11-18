The stated learning rates need an additional hypothesis. I can prove a replacement based on a check of the initialized data streams, the local block derivatives, and the training movement budgets. It gives depth-uniform bounds for smooth activations and ReLU, and it can be checked before training. I do not have a proof or a counterexample for **separation alone**, or for **a fixed positive \(\varepsilon_A\) and a width-uniform Lipschitz output gradient alone**. The replacement below is sufficient, and I make no claim of necessity.

There are two unconditional conclusions about the proposed premises. A positive \(\varepsilon_A\) that may tend to zero with width is insufficient, even with a single smooth scalar loss and a globally \(1\)-Lipschitz output gradient. Also, the ReLU variation bound fails to be tight as \(\rho\downarrow0\), even on a single initialized data stream when depth is unrestricted.

## Proved — what the two proposed premises imply

Write \(g_n=\ell\circ f\) for the composed loss on the final stream. If \(\nabla g_n\) is \(K\)-Lipschitz, then
\[
 \|\nabla g_n(x)-\nabla g_n(y)\|\le K\|x-y\|,
 \qquad
 \sup_{h\in S_r}\|\nabla g_n(h)\|\le \|\nabla g_n(0)\|+Kr .
\]
In particular, a uniform \(K\) allows an arbitrarily large affine part of \(g_n\). Initial separation gives the exact pairwise bound
\[
 \frac{\langle h_0(x_i),h_0(x_j)\rangle}{n}\le 1-\frac{\delta^2}{2},
 \qquad i\ne j.
\]
This follows by expanding the squared distance. Both conclusions concern their respective endpoints: the first concerns output cotangents and the second concerns inputs.

Neither premise implies the other. For separation with a nonuniform Lipschitz constant, take \(h_0(x_1)=re_1,\ h_0(x_2)=re_2\), \(f_n(h)=\sqrt n\,h_1\), and \(\ell(z)=z^2/2\). The composed gradient has Lipschitz constant \(n\). In the other direction, take \(g_n=0,\ \varepsilon_A=1\), and two distinct inputs at spherical angle \(n^{-2}\). Their distance divided by \(r\) tends to zero. The optimizer parameter \(\varepsilon_A\) can be chosen independently of separation in either example.

### Proved — counterexample when positivity of \(\varepsilon_A\) is pointwise in width

Use the supplied one-step, smooth, output-only counterexample at \(\varepsilon_A=0\), at its fixed admissible depth. Write its readout and loss at width \(n\) as \(p_n\cdot h+b_n\) and \(\ell_n\). There are \(a,p>0\) such that along the counterexample family, for all sufficiently large widths under consideration,
\[
 \Pr\{V^{\rm data}(0)\ge an\}\ge p .
\]
Here the argument \(0\) denotes the Adam denominator parameter, and \(V^{\rm data}(0)\) still includes the whole training interpolation.

The following construction allows one fixed scalar loss for the new family. Put \(k_n=1/\max(1,\|p_n\|)\), and choose real centers \(d_n\) so the intervals \([d_n-r-2,d_n+r+2]\) are disjoint and locally finite. Let \(\chi_n\) be a smooth cutoff supported in that interval and equal to \(1\) on \([d_n-r-1,d_n+r+1]\). Set
\[
 \psi_n(s)=\chi_n(s)\ell_n\bigl(b_n+(s-d_n)/k_n\bigr),
 \qquad
 a_n=(1+\|\psi_n''\|_\infty)^{-1}.
\]
Use the readout \(\widehat f_n(h)=d_n+k_np_n\cdot h\) and the loss \(\widehat\ell=\sum_n a_n\psi_n\). Local finiteness gives smoothness, and disjointness gives \(\|\widehat\ell''\|_\infty\le1\). The new readout has norm at most \(1\), so the composed output gradient is globally \(1\)-Lipschitz. On a neighborhood of \(S_r\), the new composed loss equals \(a_n g_n\). Thus at \(\varepsilon_A=0\) its first step agrees with the counterexample. Use the convention that a zero gradient coordinate has zero update.

For each fixed \(n\) and initialization, every one-step parameter update is continuous as \(\varepsilon_A\downarrow0\), since the first bias-corrected ratio is \(g/(|g|+\varepsilon_A)\). The convergence of the interpolated parameters is uniform in \(u\). At this fixed depth, the sphere normalization denominators are bounded away from zero by the movement cap and the admissible depth condition. Smoothness then gives uniform convergence of the streams and branch derivatives in \(u\), and hence convergence of \(V^{\rm data}(\varepsilon_A)\). Fatou’s lemma applied to indicators of the open event \(V^{\rm data}(\varepsilon_A)>an/2\) gives
\[
 \liminf_{\varepsilon_A\downarrow0}
 \Pr\{V^{\rm data}(\varepsilon_A)>an/2\}\ge p .
\]
Choose a deterministic \(0<\varepsilon_{A,n}\le1/n\) with this probability at least \(p/2\). Every choice is made before the corresponding initialization. This disproves the width-subpolynomial conclusion under pointwise positivity. The construction uses \(\varepsilon_{A,n}\to0\). The supplied close-input construction also uses its close stencil, so it gives no separated-input counterexample.

## Proved — a deterministic replacement for trained transport

Use an allowable ReLU diagonal with entries \(0\) at strictly negative preactivations, \(1\) at strictly positive preactivations, and in \([0,1]\) at zero. All bounds below hold for every sequence of such choices. For smooth \(\phi\) use its ordinary derivative. At a block evaluation, write
\[
 \begin{split}
 A&=\operatorname{diag}(a),\quad q=h/r,\quad b=B(h)/r,\quad
 y=q+cA(b-q),\quad s=\|y\|,\quad q'=y/s,\\
 P_q&=I-qq^\top,\qquad
 M=\lambda(F(h))\|W_b D W_a\|,\qquad K_B=1+M .
 \end{split}
\]
Assume \(\|a-\mathbf1\|_\infty\le Dc\) and \(c\le1/[4(1+D)]\). Then \(s\ge1/2\), since \(c\|A\|\le1/4\) and \(\|b-q\|\le2\). The branch Jacobian \(J_B\) has norm at most \(M\).

Define the ambient matrix
\[
 \mathcal A
 =s^{-1}P_{q'}[I+cA(J_B-I)]P_q+q'q^\top .
\]
It acts by the tangent derivative on \(q^\perp\) and sends \(q\) to \(q'\). Consequently the norm of any product of these matrices along a stream is the maximum of \(1\) and the norm of the tangent product. In what follows \(Z_0\) denotes the maximum of \(1\) and all initialized tangent product norms on the data, including every depth interval.

For the trained interpolation define
\[
 \begin{split}
 E&=\sup_{u,i,\,(D_j)}\sum_{j=0}^{L-1}
    \|\mathcal A_{j,i}^u-\mathcal A_{j,i}^0\|,\\
 \overline V&=\sup_{u,i,\,(D_j)} c^2\sum_{j=0}^{L-1}(1+M_{j,i}^u)^2,\qquad
 Z_* = Z_0 e^{Z_0E}.
 \end{split}
\]
These are upper envelopes, so \(V_L^{\rm data}\le\overline V\). Then
\[
 \boxed{
 \begin{split}
 Z^{\rm data}_{n,L}&\le Z_*,\\
 S_L^{\rm data}&\le (1+144\overline V)\log Z_*+(23+3D)\overline V .
 \end{split}}
 \tag{1}
\]
For a nonempty set of allowable paths, \(S_L^{\rm data}\ge-\sqrt{\overline V}\), by taking a one-block interval. One can also include the empty interval with value zero.

### Proved — product perturbation lemma

Let \(U_j\) be reference matrices whose products on all intervals, including empty intervals, have norm at most \(Z_0\ge1\). Put \(A_j=U_j+H_j\). Expanding by the last position at which \(H_j\) is used gives
\[
 A_{m-1}\cdots A_\ell
 =U_{m-1}\cdots U_\ell+
 \sum_{j=\ell}^{m-1}
 U_{m-1}\cdots U_{j+1}H_j A_{j-1}\cdots A_\ell.
\]
It follows by induction that the product norm is at most
\[
 Z_0\prod_{j=\ell}^{m-1}(1+Z_0\|H_j\|)
 \le Z_0\exp\Bigl(Z_0\sum_{j=\ell}^{m-1}\|H_j\|\Bigr).
\]
For the induction, write the product of scalar factors as \(1+\sum_j Z_0\|H_j\|\prod_{k<j}(1+Z_0\|H_k\|)\). Applying this to the ambient matrices proves the transport bound in (1). No inverse tangent maps are required.

### Proved — reverse signed stretch lemma

If \(v\in q^\perp\) has norm \(1\) and \(cK_B\le1/12\), then \(J_Gv\ne0\) and
\[
 \log\|J_Gv\|\ge c\xi-(23+3D)c^2K_B^2.
 \tag{2}
\]
To prove this, write \(d=A(b-q)\), \(w=A(J_B-I)v\). Then \(\|d\|\le5/2\), \(\|w\|\le5K_B/4\), and
\[
 J_Gv=s^{-1}P_{q'}(v+cw).
\]
The condition \(cK_B\le1/12\) gives \(s\ge19/24\) and
\[
 |\langle q',v+cw\rangle|
 \le (60/19+5/4)cK_B\le (9/2)cK_B .
\]
Set \(z=\|P_{q'}(v+cw)\|^2-1\). Expanding its square gives
\[
 z=2c\langle v,w\rangle+c^2\|w\|^2-\langle q',v+cw\rangle^2,\qquad
 |z|\le(17/4)cK_B<1/2 .
\]
The second bound follows from \(2\|w\|\le(5/2)K_B\) and \(cK_B\le1/12\). Since \(\log(1+z)\ge z-z^2\) for \(|z|\le1/2\), the numerator contributes at least
\[
 c(\langle v,J_Bv\rangle-1)-
 \bigl(D+81/8+289/32\bigr)c^2K_B^2.
\]
Here the \(D\) term bounds the contribution of \(A-I\) to \(w\). The denominator satisfies
\[
 \log s\le c\langle q,d\rangle+\tfrac12 c^2\|d\|^2
 \le c(\langle q,b\rangle-1)+(2D+25/8)c^2 .
\]
Subtracting proves (2), including nonvanishing.

On a tangent path, call a step good if \(cK_B\le1/12\). On a contiguous run of good steps, the logarithms of the stretches sum to the log norm of the product on its starting unit tangent, so (2) bounds the signed sum by \(\log Z_*\) plus its quadratic error. Each other step contributes at most \(cK_B\le12c^2K_B^2\), and there are at most \(144\overline V\) such steps. There are at most \(1+144\overline V\) good runs. Summing proves the second part of (1).

The direct product bound in (1) is useful here. A width-subpolynomial bound on \(S_L^{\rm data}\) and \(V_L^{\rm data}\) alone allows their sum to exceed \(\log n\), so exponentiating that bound need not give width-subpolynomial transport.

## Proved — a check before training

The following test replaces the trained-stream quantities in (1) by local bounds on neighborhoods of the **initialized** data streams. It permits positive learning rates.

For each layer \(j\) choose budgets \(b_{g,j},b_{a,j},b_{b,j}\) for total variation in interpolation time of the gates, the first matrix, and the second matrix, respectively. Use the \(\ell^\infty\) norm for the gates and the Frobenius norm for each matrix. Assume \(b_{g,j}\le Dc\) and \(c\le1/[4(1+D)]\). The quoted Adam cap supplies these budgets with
\[
 b_{g,j}=\kappa_a c\Gamma_t,\qquad b_{a,j}=b_{b,j}=\kappa_W c\Gamma_t.
 \tag{3}
\]
Indeed the per-step coordinate cap is \(C_s\) times its learning rate, so summing per-step norms gives total variation. The first matrix also has the entrywise displacement bound \(\kappa_W c\Gamma_t/n\).

Fix a radius \(R>0\) in Euclidean stream norm. For each \(j,i\), consider \(h\in S_r\) with \(\|h-h_{j,i}^0\|\le R\) and parameters within the chosen budgets of initialization. An entrywise displacement bound may also be imposed on this set. Take the following local upper bounds over it, with a maximum over the data when the index \(i\) is suppressed:
\[
 \begin{array}{ll}
 C_{j,i}(R) & \text{bounds }\|\mathcal A_j(h)-\mathcal A^0_{j,i}\|,\\
 M^+_{j,i}(R)&\text{bounds }M_j(h),\\
 p_j(R)&\text{bounds the norm of the activation derivative diagonal},\\
 \Phi_j(R)&\text{bounds }\|\phi(W_{a,j}h)\|.
 \end{array}
\]
Set \(U^+_{b,j}=\|W^0_{b,j}\|+b_{b,j}\) and
\[
 \begin{split}
 E_R &=\sum_j\max_i C_{j,i}(R),\qquad
 V_R=c^2\sum_j(1+\max_i M^+_{j,i}(R))^2,\qquad
 Z_R=Z_0e^{Z_0E_R},\\
 F_R &=c\sum_j\left[
     4r b_{g,j}+\frac{5}{2\rho}
       \left(\Phi_j(R)b_{b,j}+U^+_{b,j}p_j(R)r b_{a,j}\right)\right].
 \end{split}
 \tag{4}
\]
A sufficient test is
\[
 \boxed{Z_R F_R<R.} \tag{5}
\]
On this event, (1) holds with \(Z_R,V_R\) in place of \(Z_*,\overline V\). In particular, requiring \(Z_0 E_R\le\log 2\) and \(2 Z_0 F_R<R\) is sufficient and gives \(Z^{\rm data}_{n,L}\le2Z_0\).

**Proof.** With \(h\) held fixed, differentiate one block in interpolation time. The derivative of \(F\mapsto F/\sqrt{\rho^2+\|F\|^2/n}\) has norm at most \(1/\rho\). The derivative of sphere normalization at the block argument has norm at most \(2\). Also \(\|A\|\le5/4\) and \(\|B-h\|\le2r\). The direct parameter forcing \(f_j\) on \(h_{j+1}\) therefore satisfies
\[
 \|f_j\|\le c\left[
 4r\|\dot a_j\|_\infty+
 \frac5{2\rho}\left(\Phi_j(R)\|\dot W_{b,j}\|_{\rm F}
       +U^+_{b,j}p_j(R)r\|\dot W_{a,j}\|_{\rm F}\right)\right].
 \tag{6}
\]
For ReLU, the streams and preactivations are absolutely continuous on each segment of interpolation. At almost every time when a scalar preactivation is zero, its time derivative is zero. Thus the chain rule along the curve uses an allowable diagonal almost everywhere, including times spent on a zero set.

Up to a first exit from the radius-\(R\) neighborhoods, the stream derivative obeys \(\dot h_{j+1}=J_{G_j}\dot h_j+f_j\), with \(\dot h_0=0\). Expanding this recursion and applying the product perturbation lemma to each suffix gives \(\|\dot h_m\|\le Z_R\sum_{j<m}\|f_j\|\). Integration and the total variation budgets give \(\|h_{m,i}^u-h_{m,i}^0\|\le Z_R F_R\). A first exit would contradict (5), by continuity. The product and signed-stretch estimates now apply throughout the interpolation. ∎

### Proved — explicit local bounds for the test

Here are scalar bounds requiring initialized quantities, parameter budgets, and activation derivative bounds on real intervals. In these formulas fix \(j,i\), omit their indices, and put
\[
 U=\|W_a^0\|,\quad V=\|W_b^0\|,\quad U^+=U+b_a,\quad V^+=V+b_b,\quad
 z_0=W_a^0h^0,\quad \zeta_2=UR+rb_a .
\]
If \(b_{\rm ent}\) is an available entrywise displacement bound for \(W_a\), let
\[
 \zeta_\infty=UR+\min(rb_a,nb_{\rm ent}).
\]
Otherwise use \(\zeta_\infty=\zeta_2\). These bound the \(\ell^2\) and \(\ell^\infty\) preactivation changes, respectively, since \(\|h\|_1\le n\). Let \(p\) bound \(|\phi'|\) on \([-\|z_0\|_\infty-\zeta_\infty,\ \|z_0\|_\infty+\zeta_\infty]\). For ReLU use \(p=1\). Let \(\omega\) bound the diagonal change. In the smooth case use \(\omega=\zeta_\infty\sup|\phi''|\) on the same interval. For ReLU use
\[
 \omega=\mathbf 1_{\{\min_k|z_{0,k}|\le\zeta_\infty\}},
\]
where any initialized diagonal is allowed at zero. Then one may take
\[
 \begin{split}
 \Phi &= \|\phi(z_0)\|+p\zeta_2,\qquad K_F^0=\|W_b^0D_0W_a^0\|,\\
 B_F&=b_b\|\phi(z_0)\|+V^+p\zeta_2,\qquad
 B'_F=b_b p U^+ + V\omega U^+ + Vp b_a,\\
 M^+&=\frac{V^+pU^+}
   {\sqrt{\rho^2+\bigl((\|F_0\|-B_F)_+/r\bigr)^2}},\\
 \Delta&=R/r+B_F/(r\rho)+2b_g,\qquad
 H=B'_F/\rho+6B_F K_F^0/(r\rho^2),\\
 C(R)&=c\left[270(1+\|J_B^0\|)\Delta+\tfrac52 H\right].
 \end{split}
 \tag{7}
\]
The version using exact local suprema in (4) can be substantially smaller.

**Proof.** The triangle inequality and the mean value bound for \(\phi\) give \(\Phi,B_F\). Telescoping the three factors of \(W_bDW_a\) gives \(B'_F\). The reverse triangle inequality for \(\|F\|\) then gives \(M^+\). With \(Y=F/r\) and \(\lambda=(\rho^2+\|Y\|^2)^{-1/2}\), the branch normalization derivative is \(\lambda I-\lambda^3YY^\top\). In a direction \(k\) its derivative has norm at most
\[
 (3\lambda^3\|Y\|+3\lambda^5\|Y\|^3)\|k\|\le 6\rho^{-2}\|k\|.
\]
This follows by differentiating the scalar \(\lambda\) and the two factors of \(Y\), and using \(\lambda\|Y\|\le1\). Thus the normalized branch changes by at most \(B_F/(r\rho)\) in units of \(r\), and the branch derivative changes by at most \(H\).

For the ambient matrix estimate let \(d=A(b-q)\), \(\sigma=s^{-1}\), and \(e=q'-q\). A difference from the initialized evaluation is denoted by \(\delta\). We have \(\|\delta q\|,\|\delta d\|\le\Delta\). Subtracting the formulas \(s^2=1+2c\langle q,d\rangle+c^2\|d\|^2\) gives \(|\delta s|\le9c\Delta\). Since both denominators are at least \(1/2\), \(|\delta\sigma|\le36c\Delta\). Normalizing the two vectors \(q+cd\) gives \(\|\delta q'\|\le4(1+c)\Delta\le5\Delta\). The identity \(e=(\sigma-1)q+c\sigma d\), together with \(|\sigma^0-1|\le4c,\ \|d^0\|\le2\), gives \(\|\delta e\|\le60c\Delta\). Also \(\|e^0\|\le4c\).

Expand the ambient matrix as
\[
 \mathcal A=I+(\sigma-1)P_{q'}P_q+e q^\top-q'e^\top P_q
               +c\sigma P_{q'}A(J_B-I)P_q .
\]
Use \(\|P_x-P_y\|\le2\|x-y\|\). The difference of the second term is bounded by \((36+4\cdot12)c\Delta=84c\Delta\). The combined difference of the next two terms is bounded by \(2\cdot60c\Delta+4c(1+5+2)\Delta=152c\Delta\). For the last term, the change in \(J_B\) contributes at most \((5/2)cH\). With \(J_B^0-I\) held fixed, the remaining change is bounded by \((1+9+24)c\Delta(1+\|J_B^0\|)\). These three numbers respectively bound the change in \(A\), the change in \(\sigma\), and the changes in the two projections. Summing proves (7). ∎

For each fixed \(n,L\), the test has strictly positive feasible budgets almost surely. In the smooth case this follows by continuity at radius and budgets zero. For ReLU, the finitely many initialized data preactivations are all nonzero almost surely, by conditioning on the preceding layers. First choose \(R>0\) small enough to preserve these signs and make \(Z_0E_R<\log2\) at zero budgets. Then take sufficiently small positive budgets by (7). Formula (4) gives \(F_R\to0\) as the budgets tend to zero. This is a feasibility statement at each width and depth. The original rate caps with fixed coefficients do not guarantee (5).

### Proved — how the output loss can certify the budgets

Here the property of the loss used by the proof is a bound on the **size of its tangent cotangent**. Let
\[
 \gamma=\sup_{h\in S_r}\|P_{h/r}\nabla g_n(h)\|.
\]
Use any upper bound for \(\gamma\). With \(\varepsilon_A>0\), the budgets in (4) can be certified by requiring, at every layer,
\[
 \begin{split}
 b_{g,j}&\ge \frac{\sum_s\eta_{a,s}}{\varepsilon_A}\,
                  4cr\,N\gamma Z_R,\\
 b_{a,j}&\ge \frac{\sum_s\eta_{W,s}}{\varepsilon_A}\,
          \frac{5c}{2\rho}\,U^+_{b,j}p_j(R)r\,N\gamma Z_R,\\
 b_{b,j}&\ge \frac{\sum_s\eta_{W,s}}{\varepsilon_A}\,
          \frac{5c}{2\rho}\,\Phi_j(R)\,N\gamma Z_R .
 \end{split}
 \tag{8}
\]
For constant learning rates the sums are \(t\) times their respective rates. An entrywise constraint used in (7) can be enforced with the original Adam entrywise cap. In using (8), the rate caps and the depth condition still apply.

To prove (8), assume inductively the history up to the current iterate obeys the budgets. The truncated interpolation obeys (5), so every backward transport from the output to a block output has norm at most \(Z_R\). The output loss supplies a tangent cotangent of size at most \(\gamma\) for each input. Dualizing (6) yields the three gradient bounds in (8), without the factors \(\sum_s\eta_s/\varepsilon_A\). For the gate estimate, the gradient \(\ell^\infty\) norm is bounded by the same constant as its dual \(\ell^1\) norm. For the matrices use Frobenius duality and \(\|\dot W\|\le\|\dot W\|_{\rm F}\). The bias-corrected first moment is a convex combination of past gradients. Coordinatewise division by \(\sqrt{\hat v_s}+\varepsilon_A\) has norm at most \(1/\varepsilon_A\) in the budget norms. Thus the next step, plus all earlier steps, fits the budgets by (8). This closes the induction. The argument applies to any allowable ReLU choices in backpropagation.

Equations (4)–(8) give a check for the engine. It can use the optimizer-only budgets (3), or certify smaller budgets from the output cotangent and the Adam floor. The proof uses the input streams to evaluate their initialized transports, preactivations, and local block bounds. Its probabilistic part uses their independence of initialization. It uses no minimum pairwise distance or Gram condition. A model can bound \(\gamma\) from \(K\) and the affine offset \(\nabla g_n(0)\), or bound it directly on the output sphere.

## Proved — depth-uniform probability bounds for the replacement

For a family in \(n,L\), a width-subpolynomial bound here means that the probability of exceeding \(n^\epsilon\) tends to zero for every \(\epsilon>0\), uniformly over admissible \(L\). Depth-uniform tightness at fixed width means that the tail can be made arbitrarily small by a threshold independent of admissible \(L\).

Suppose \(|\phi'(x)|\le A(1+|x|)^d\) with an integer \(d\ge0\) and \(A\ge1\). Use \(A=1,d=0\) for ReLU. In the test suppose \(R\le R_*\), the matrix budgets are at most \(B_W\), the term \(\min(rb_{a,j},nb_{{\rm ent},j})\) is at most \(B_z\), and \(D\) is bounded. These upper bounds are fixed independently of width and depth. Use the \(M^+\) envelope in (7), or its coarser version with denominator \(\rho\). For clarity, define Gaussian moment constants for \(s\ge1\) by
\[
 m_s=\left(s\int_0^\infty x^{s-1}e^{-x^2/2}\,dx\right)^{1/s},
 \quad G_s(n)=2+\frac{m_s}{\sqrt n},\quad
 H_s(n,N)=\sqrt{2\log(2Nn)}+m_s .
\]
For every \(p\ge1\),
\[
 \boxed{\quad
 \|V_R\|_{L^p}\le
 \left[1+\frac A\rho (G_{6p}(n)+B_W)^2
       \bigl(1+H_{6pd}(n,N)+R_*G_{6pd}(n)+B_z\bigr)^d\right]^2 .
 \quad}
 \tag{9}
\]
For \(d=0\) the last factor is \(1\). The displayed bound times \(a\) is a tail threshold with failure probability at most \(a^{-p}\).

**Proof.** The sharp Gaussian matrix bound used here is
\(\Pr(\|W\|>2+x/\sqrt n)\le e^{-x^2/2}\) for \(x\ge0\), for a square Gaussian matrix with entry variance \(1/n\). An elementary substitute is \(G_s(n)=6+2m_s/\sqrt n\). To obtain the substitute, use \(1/4\)-nets for each unit sphere, with at most \(9^n\) points per net by disjoint-ball volume comparison. Approximating each side of a maximizing bilinear form gives \(\|W\|\le2\max|u^\top Wv|\) on the two nets. The union bound gives \(2\cdot81^n e^{-ny^2/8}\) for \(\Pr(\|W\|>y)\), which at \(y=6+2x/\sqrt n\) is at most \(e^{-x^2/2}\) for \(n\ge 7\). For \(4\le n<7\), using \(7\) instead of \(6\) gives the same conclusion. The sharper constant in (9) uses the Gaussian singular-value bound directly. [Davidson and Szarek, Theorem II.13](https://www.math.uwaterloo.ca/~krdavids/Preprints/DavSzHB.pdf)

Conditionally on the layers preceding \(j\), each initialized preactivation on each data stream is standard Gaussian. A union bound over \(Nn\) coordinates shows that their maximum absolute value \(H_j\) has \(L^s\) norm at most \(H_s(n,N)\). The preactivation anywhere in the local check is bounded in absolute value by \(H_j+R_*\|W_{a,j}^0\|+B_z\). Thus \(M^+\) is bounded by
\[
 \rho^{-1} A(\|W_{a,j}^0\|+B_W)(\|W_{b,j}^0\|+B_W)
 (1+H_j+R_*\|W_{a,j}^0\|+B_z)^d .
\]
Hölder with three exponents equal to \(3\) bounds its \(L^{2p}\) norm using the three \(L^{6p}\) norms. Minkowski for the depth average of \((1+M^+)^2\) proves (9). No independence across the factors in this product is needed. ∎

### Proved — initialized transport for ReLU and bounded activation derivative

For smooth activations one can use the supplied initialized transport theorem with its \(B_q,L_*\). The following additional bound handles ReLU and also yields width-uniform tightness when \(|\phi'|\le A\) for fixed \(A\). Assume \(L\ge16\) and let \(\overline V^0\) be the initialized branch envelope. Given \(0<\eta<1\), put \(d_L=\lceil\log_2 L\rceil\) and, for \(k=0,\ldots,d_L\), set
\[
 \begin{split}
 \delta_k&=2^{-k/4}/4,\\
 x_k&=(n-1)\log(1+2/\delta_k)+\log(N/\eta)+(2k+1)\log2,\\
 y_k&=2\sqrt{\frac{(1+2A^2/\rho^2)c^2\,2^{d_L-k}x_k}{n}}
                +\frac{2Ac x_k}{n\rho}.
 \end{split}
\]
With probability at least \(1-\eta\),
\[
 \log Z_0\le8\overline V^0+
             2\sum_{k=0}^{d_L}\bigl(y_k-\log(1-\delta_k)\bigr).
 \tag{10}
\]
In (9), set \(d=0,\ B_W=0\) to bound \(\overline V^0\). The deterministic sum in (10) is bounded uniformly in \(n\ge4,L\ge16\) at fixed \(A,\rho,N,\eta\).

**Proof.** Condition on the preceding layers and an adapted unit tangent \(v\) at the current stream. Also condition temporarily on \(W_a\). The pair \((F,W_bDW_av)\) is jointly rotationally invariant in output space. The branch derivative \(J_Bv\) is rotationally invariant and its length is at most \(\rho^{-1}\|W_bDW_av\|\) pointwise. For an isotropic direction \(U\) uniform on the unit sphere, \(z\mapsto\mathbb E\exp(z\langle v,U\rangle)\) is even and increasing for \(z\ge0\), by symmetry and monotonicity of \(\cosh\). Conditioning on length therefore bounds the conditional moment generating function of \(\langle v,J_Bv\rangle\) by that of a centered Gaussian of variance \(\|DW_av\|^2/(n\rho^2)\). Likewise \(\langle q,b\rangle\) has moment generating function bounded by that of a centered Gaussian of variance \(1/n\). For the latter claim use \(\|b\|\le1\) and write a standard Gaussian vector as \(RU\). Then \(\mathbb ER^{2m}\ge n^m\) by Jensen, so comparison of the even moments and the \(\cosh\) series gives the stated bound.

Cauchy–Schwarz to combine the two terms in \(\xi\) and \(\|DW_av\|\le A\|W_av\|\) give, after integrating \(W_a\),
\[
 \mathbb E[e^{\lambda\xi}\mid\text{preceding layers}]
 \le e^{\lambda^2/n}
       \left(1-\frac{2A^2\lambda^2}{n^2\rho^2}\right)^{-n/2}
 \le e^{(1+2A^2/\rho^2)\lambda^2/n}
\]
for \(|\lambda|\le n\rho/(2A)\). The first inequality uses that \(\|W_av\|^2\) is \(\chi_n^2/n\), and the second uses \(-\log(1-z)\le 2z\) on \([0,1/2]\). At initialization ReLU preactivations on the data are nonzero almost surely. An arbitrary measurable unit tangent can be used after a product kills the test vector, since that product already has norm zero on the vector.

For any padded dyadic depth interval of level \(k\), the scaled sum \(c\sum_j\xi_j\) along an adapted tangent has moment generating function at most \(e^{a\lambda^2}\) for \(0\le\lambda\le b\), where \(a=(1+2A^2/\rho^2)c^2 2^{d_L-k}/n\) and \(b=n\rho/(2Ac)\). Padding adds identity steps with zero signed sum. This bound follows by iterating conditional expectations. Choosing \(\lambda=\min(\sqrt{x/a},b)\) in Markov’s inequality bounds the probability of exceeding \(2\sqrt{ax}+x/b\) by \(e^{-x}\). At the start of each dyadic interval use a \(\delta_k\)-net in the unit tangent sphere of size at most \((1+2/\delta_k)^{n-1}\), rotated measurably from a fixed net. The union bound over the nets, the \(N\) data streams, and at most \(2^k\) intervals per level has total failure probability at most \(\sum_k\eta\,2^{-k-1}\le\eta\).

On the resulting event, the quoted upper signed stretch bound applies on these net directions. Passing from the net to the operator norm adds \(-\log(1-\delta_k)\). Any depth interval is a disjoint union of maximal dyadic subintervals with at most two from each level, since adjacent dyadic siblings would otherwise be merged. Multiply the interval norms. Their quadratic costs sum to at most \(8\overline V^0\), because the intervals are disjoint. This proves (10). Finally \(x_k/n\) is bounded by a constant times \(1+k+\log(N/\eta)/n\), \(c^2 2^{d_L-k}\le2^{1-k}\), and \(c(d_L+1)^2\) is bounded. The square-root terms and the net error terms are summable over levels, and these bounds also control the linear terms. ∎

### Proved — probabilistic conclusion for the engine premise

Suppose the pretraining test passes with \(Z_0E_R\le\log 2\) and \(2Z_0F_R<R\), using the uniform envelopes of (9). Then, on that event, for smooth polynomial-growth derivatives,
\[
 \begin{split}
 V_L^{\rm data}&=O_{\Pr,L}\bigl((1+\log(2Nn))^d\bigr),\\
 |S_L^{\rm data}|&=O_{\Pr,L}\bigl((1+\log(2Nn))^{d+1}\bigr),\\
 Z^{\rm data}_{n,L}&=n^{o_{\Pr,L}(1)} .
 \end{split}
 \tag{11}
\]
The notation for bounds on an event means a bound on the probability of **passing the test and exceeding the stated threshold**. For unconditional probability bounds add the failure probability of the test. These bounds are tight in depth at each fixed width. For ReLU, and for bounded smooth activation derivatives, all three quantities in (11) are tight uniformly in width and depth.

Indeed, (9) gives the variation bound. The supplied smooth initialization theorem gives
\(\Pr(Z_0>n^\epsilon)\le NB_q n^{1-2q\epsilon}\) for every dyadic \(q\) and \(L\ge L_*\). For a bound at an arbitrary threshold \(z>1\), the same quoted moment bound gives \(NB_q(n-1)z^{-2q}\). In particular \(\log(2Z_0)=O_{\Pr,L}(1+\log n)\). Apply (1) with \(Z_R\le2Z_0\) to prove (11). For bounded derivatives use (10) in place of the smooth moment bound, and \(d=0\) in (9). This gives the stronger joint tightness. Equations (1), (4), (7), (9), and (10) provide finite-width thresholds as well as the asymptotic statements.

## Proved — a fixed-depth result directly from loss and input bounds

There is also a conclusion requiring no pretraining test if \(L\) and \(t\) are fixed. Suppose the original caps and the depth condition hold, \(\varepsilon_A\ge\varepsilon_0>0\), and
\[
 \max_i\|h_0(x_i)\|_\infty=n^{o(1)},\qquad
 \gamma=n^{o(1)}.
 \tag{12}
\]
Here \(N\) is fixed and all activation and optimizer constants are fixed. Then for the given smooth activation class, \(S_L^{\rm data},V_L^{\rm data},Z^{\rm data}_{n,L}\) are width-subpolynomial. No separation is needed. For ReLU the supplied data certificate already gives width-tightness at fixed depth under the movement cap without (12).

**Proof.** At initialization the operator norms of the weights are width-tight and the preactivation sup norms on this finite set are \(O_{\Pr}(\sqrt{1+\log n})\). The initialized branch outputs also have sup norms \(O_{\Pr}(\sqrt{1+\log n})\). To see the latter, condition on the incoming stream and \(W_a\); the branch output is rotationally invariant with norm at most \(r\). The even-moment comparison used in (10) gives the Gaussian coordinate tail, so a union bound suffices. Since sphere normalization multiplies each block argument by at most \(2\), the fixed-depth initialized stream sup norms are width-subpolynomial by (12).

Induct on Adam steps. The induction estimates, uniform over interpolation already completed, are that the Euclidean stream differences from initialization, the branch derivative norms, and the sup norms of \(B-h\) are width-subpolynomial. They hold initially by the preceding bounds. For fixed \(L\) the backward transport is a finite product of width-subpolynomial norms. The gate gradient in \(\ell^2\) is bounded by \(2c\|B-h\|_\infty\) times the block-output cotangent norm, summed over the \(N\) inputs. Hence it is width-subpolynomial. The two matrix gradients in Frobenius norm are \(\sqrt n\) times width-subpolynomial quantities by (6), since the preactivation sup norms are width-subpolynomial and \(\|\phi(W_a h)\|\le\sqrt n\sup_k|\phi((W_a h)_k)|\). The polynomial-growth bounds preserve width-subpolynomiality. Division by the Adam denominator costs at most \(1/\varepsilon_0\), and bias correction makes the first moment a convex combination. The learning rates therefore give gate motion in \(\ell^2\) that is width-subpolynomial and matrix motion in Frobenius norm that is \(n^{-1/2}\) times width-subpolynomial, including on the new interpolation segment.

Now induct forwards in depth on that segment. If the incoming Euclidean difference is width-subpolynomial, the preactivation difference in Euclidean norm is at most \(\|W_a^0\|\|h-h^0\|+r\|W_a-W_a^0\|_{\rm F}\), also width-subpolynomial. The mean value bound on the resulting preactivation interval and the branch normalization Lipschitz constant \(1/\rho\) give a width-subpolynomial Euclidean branch difference. The gate contribution satisfies
\[
 \|(A-I)(B^0-h^0)\|\le\|a-\mathbf1\|_2\,\|B^0-h^0\|_\infty .
\]
Together with \(\|A\|\le5/4\), this bounds the difference of the two block arguments by a width-subpolynomial quantity. Normalization of two arguments with norm at least \(r/2\) costs at most \(4\) in Lipschitz ratio. This proves the next stream estimate, and the preactivation bound yields the next branch derivative estimate. The sup norm estimate for \(B-h\) follows by comparison with initialization. Both inductions use finitely many sums, products, and fixed polynomial powers. Finally \(|c\xi_j|\le c(1+M_j)\), and each transport is a product of at most \(L\) width-subpolynomial block norms. ∎

## Proved — growing numbers of Adam steps

The deterministic replacement has no fixed-\(t\) requirement. It uses total variation, so (11) continues to hold for \(t=t(n,L)\) if the budget and tube tests continue to pass with the same uniform bounds. One way to enforce a given total budget from the optimizer cap is to scale each per-step rate by \(1/\Gamma_t\) relative to that budget. With a positive denominator one can also use (8).

For explicit growth bounds, put \(b=\beta_1/\sqrt{\beta_2}\) with fixed \(\beta_1,\beta_2\). The quoted Adam formula gives
\[
 \Gamma_t\le\frac1{\sqrt{1-\beta_2}}
 \begin{cases}
 t/\sqrt{1-b^2},& b<1,\\
 t^{3/2},& b=1,\\
 b(b^t-1)/((b-1)\sqrt{b^2-1}),& b>1 .
 \end{cases}
\]
In fact \((1-\beta_1)/(1-\beta_1^s)\le1\), \(1-\beta_2^s\le1\), and the remaining term is \((\sum_{k<s}b^{2k})^{1/2}\). Bounding that geometric sum and then summing over \(s\) gives the display. In particular \(\Gamma_t=n^{o(1)}\) when \(t=o(\log n)\), or when \(t=n^{o(1)}\) and \(b\le1\). A subpolynomial \(\Gamma_t\) alone does not enforce the tube test or the admissible depth condition.

## Proved — the floor cannot be removed uniformly

**Whole sphere, fixed depth.** At initialization with ReLU, \(W_a\) is invertible and \(W_b e_1\ne0\) almost surely. For \(z>0\), normalize \(W_a^{-1}(z,-1,\ldots,-1)^\top\) to the sphere. The only active coordinate is the first, its preactivation tends to zero as \(z\downarrow0\), and
\[
 W_b D W_a=(W_b e_1)(e_1^\top W_a).
\]
Thus the supremum of \(M\) over these strictly differentiable points is at least \(\|W_b e_1\|\|e_1^\top W_a\|/\rho\). A one-block path gives a lower bound of \(c^2\|W_b e_1\|^2\|e_1^\top W_a\|^2/\rho^2\) for the whole-sphere \(V_L\). It diverges almost surely as \(\rho\downarrow0\) for any fixed admissible depth.

**One data stream, unrestricted depth.** Fix \(n\ge4\), one deterministic input, and \(0<\rho\le1/r\). At any initialized block, condition on the past and let \(q=h/r\). Write \(w=e_1^\top W_a\) and \(b_1=W_b e_1\). Consider the event
\[
 w h\in[r\rho/2,r\rho],\quad
 (W_a h)_k<0\ \ (k>1),\quad
 \|P_q w^\top\|\ge\tfrac12,\quad
 \tfrac12\le\|b_1\|\le2 .
\]
Its conditional probability is independent of \(h\) and is at least
\[
 \gamma_n\rho,\qquad \gamma_n=\frac{r\,\varphi(1)\,2^{-(n-1)}}{64},
\]
where \(\varphi\) is the standard Gaussian density. Indeed, the interval has probability at least \(r\rho\,\varphi(1)/2\); the other signs contribute \(2^{-(n-1)}\). The perpendicular row norm is independent of \(wh\), and its square has mean at least \(3/4\) and second moment at most \(1\), giving probability at least \(1/4\) of being at least \(1/4\). For \(\|b_1\|^2\), the mean is \(1\) and the second moment is at most \(3/2\), giving probability at least \(3/8\) of being at least \(1/4\). Markov bounds the probability of exceeding \(4\) by \(1/4\), leaving at least \(1/8\) in the required band. The lower bounds just used follow from \(\mathbb EX\le a+\sqrt{\mathbb EX^2\Pr(X\ge a)}\) for nonnegative \(X\).

On this event \(\mathrm{RMS}(F)\le2\rho\) and \(M\ge 1/(4\sqrt5\,\rho)\). The layer event indicators are independent Bernoulli variables because their conditional probability given the past is constant. If \(L\ge8/(\gamma_n\rho)\), Chebyshev’s inequality gives probability at least \(1/2\) of at least \(L\gamma_n\rho/2\) such events. The initialized data variation then satisfies
\[
 \Pr\left\{V_L^{\rm data}\ \ge\ \frac{\gamma_n}{160\rho}\right\}\ge \frac12 .
\]
This lower bound also has a version for the actual branch derivative. On the event, the branch is locally \(b_1(wh)/\sqrt{\rho^2+\|b_1\|^2(wh)^2/n}\). Its derivative in the normalized tangent direction of \(P_qw^\top\) has norm at least \(1/(4\cdot 5^{3/2}\rho)\), giving the same divergence with \(4000\) in place of \(160\).

A positive lower bound \(m\) on \(\mathrm{RMS}(F)\) on the paths under consideration does remove the floor dependence in the variation estimate: the defining \(M_j\) is at most \(m^{-1}\|W_{b,j}D_jW_{a,j}\|\). The ReLU examples show why a path condition of this kind has mathematical content.

The valid engine statement is therefore conditional on a **summable perturbation of the data tangent products**, with (4)–(8) giving a sufficient test before training. It provides trained transport at the critical exponent whenever that test passes. The implication from either of the two proposed simpler premises to a depth-uniform trained bound remains unresolved here.