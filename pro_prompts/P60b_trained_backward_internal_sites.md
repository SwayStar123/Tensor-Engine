**Scope.** The supplied earlier results do not already establish the trained residual theorem below: P48 supplies local certificates and counterexamples, P51 supplies ordered initialization and restricted-training results, and P55 asks about a different, normalized-stream transport problem. In particular, “the initialization cross moment is zero” is not an established blanket result for an arbitrary downstream loss cotangent. The following fixes a concrete output-loss problem and asks for the strongest correct theorem.

I need a trained cross-moment bound between the skip cotangent and the branch contribution in a pre-norm residual block. A scaling engine assumes **“attained part not cancelled”** when these contributions have the same width exponent; a theorem would replace that premise at certified residual sites, with the data law, optimizer, and admissible training horizon stated. The result is intended for formalization in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses, quantifiers, and constants; distinguish a refuted assertion from an assertion left unproved. If the target is false, give the counterexample and the strongest true replacement. You have **no repository access**: the provenance labels below identify earlier results whose usable statements are supplied here, not files you must obtain.

## Setting

**Network and data.** Initially fix batch size \(P\ge1\), depth \(L\ge1\), training horizon \(T\ge1\), and \(\alpha\in[1/2,1]\). Fix a rational aspect ratio \(r\) with \(0<r_-\le r\le r_+<\infty\); let width \(n\to\infty\) along the integer-width subsequence \(\{n\in\mathbb N:rn\in\mathbb N\}\), with hidden width \(m=rn\). For each coordinate \(j\), draw
\[
 (x_j^1,\ldots,x_j^P)\overset{\mathrm{iid}}\sim\mathcal D,
 \qquad |x_j^p|\le R,
 \qquad K_{pq}=\mathbb E_{\mathcal D}[X^pX^q],
 \qquad \lambda_0 I_P\preceq K\preceq\Lambda_0 I_P,
 \tag{1}
\]
where \(\lambda_0>0\). This is an **uncentered input Gram kernel**, not an assumed positive-definite trained feature kernel or tangent kernel. The data are independent of all initialization matrices. Labels \(y_p\) are deterministic, independent of initialization, and \(|y_p|\le Y\). A theorem needing nonzero labels may impose \(0<y_-\le |y_p|\), but must state where that restriction is used.

Use affine-free, regularized RMS normalization
\[
 N_\nu(s)=\frac{s}{\sqrt{\nu^2+\|s\|^2/n}},\qquad \nu>0,
 \qquad \gamma_L=L^{-\alpha}.
 \tag{2}
\]
The executed network is
\[
 s_{0,t}^p=x^p,\qquad
 z_{\ell,t}^p=U_{\ell,t}N_\nu(s_{\ell,t}^p),\qquad
 s_{\ell+1,t}^p=s_{\ell,t}^p+
       \gamma_L V_{\ell,t}\phi(z_{\ell,t}^p),
 \tag{3}
\]
\[
 U_{\ell,t}\in\mathbb R^{m\times n},\quad
 V_{\ell,t}\in\mathbb R^{n\times m},\quad
 f_t^p=\frac1n a_t^\top s_{L,t}^p,\qquad
 \mathcal L(\theta_t)=\frac1{2P}\sum_{p=1}^P(f_t^p-y_p)^2.
 \tag{4}
\]
All \(U_\ell,V_\ell\) are untied across matrices and layers, and all parameters in (4), including \(a\), are trained. Independently,
\[
 (U_{\ell,0})_{ij}\sim N(0,\sigma_{U,\ell}^2/n),\quad
 (V_{\ell,0})_{ij}\sim N(0,\sigma_{V,\ell}^2/m),\quad
 (a_0)_i\sim N(0,\sigma_a^2),
 \tag{5}
\]
with every \(\sigma\in[\sigma_-,\sigma_+]\), \(\sigma_->0\). There are no biases, affine normalization gains, parameter penalties, auxiliary losses, clipping, projections, or weight decay in the principal problem.

For a first quantitative theorem take \(\phi\in C^3(\mathbb R)\) with
\[
 \phi'\ge0,\qquad |\phi(0)|\le M_0,\qquad
 \|\phi^{(j)}\|_\infty\le M_j\quad(1\le j\le3).
 \tag{6}
\]
This includes nontrivial smooth monotone nonlinearities. Separately address ReLU and the wider class of differentiable pseudo-Lipschitz monotone activations. For ReLU, all backward quantities and updates use the declared algorithmic derivative \(1_{\{z>0\}}\), including at kinks; classical-gradient assertions require a separate differentiability justification. Below, \(\phi'\) denotes this executed derivative in the ReLU case. Here pseudo-Lipschitz means
\[
 |h(u)-h(v)|\le C\|u-v\|(1+\|u\|^q+\|v\|^q)
\]
for declared \(0\le C,q<\infty\). For differentiable \(\phi\), this implies the polynomial derivative bound \(|\phi'(u)|\le C(1+2|u|^q)\) by taking \(v\to u\); it does not generally give a **uniform** derivative bound or regularity bounds on \(\phi'\).

**Executed optimization and rates.** In the differentiable setting compute the true Euclidean gradients \(G_{w,t}=\partial_w\mathcal L(\theta_t)\); for ReLU use the declared algorithmic backward convention. Include the \(1/P\), \(1/n\), and residual factors in (3)–(4), then update all blocks simultaneously. To remove the ambiguity of “at the engine's \(\mu\)P exponents,” the rates in this problem are defined explicitly as follows. Fix a deterministic step profile and vary the budget:
\[
 \eta_t=\tau h_t,\qquad h_t\ge0,\qquad
 \sum_{t<T}h_t=1,\qquad \tau\ge0.
\]
Thus \(\sum_{t<T}\eta_t=\tau\). Fix block multipliers \(\chi_w\in[\chi_-,\chi_+]\), \(\chi_->0\). The profile, optimizer parameters, damping sequences, and filter coefficients are fixed independently of \(\tau\), unless a uniform family is explicitly declared.

| Optimizer | Learning rate for each effective matrix \(U_\ell,V_\ell\) | Learning rate for the raw readout vector \(a\) |
|---|---|---|
| SGD | \(\eta_t\chi_w L^{2\alpha-1}\) | \(\eta_t\chi_a n\) |
| Adam or sign-type | \(\eta_t\chi_w L^{\alpha-1}/n\) | \(\eta_t\chi_a\) |

These are definitions of the executed parameter convention, not a theorem about every convention called \(\mu\)P. If another convention is used, give the exact change of variables and rates.

For SGD, \(w_{t+1}=w_t-\operatorname{lr}_{w,t}G_{w,t}\). Adam has fixed \(0\le\beta_1<1\), \(0<\beta_2<1\), zero initial states, and entrywise
\[
 M_{w,t+1}=\beta_1M_{w,t}+(1-\beta_1)G_{w,t},\quad
 H_{w,t+1}=\beta_2H_{w,t}+(1-\beta_2)G_{w,t}^{\odot2},
\]
\[
 \widehat M_{w,t+1}=\frac{M_{w,t+1}}{1-\beta_1^{t+1}},\quad
 \widehat H_{w,t+1}=\frac{H_{w,t+1}}{1-\beta_2^{t+1}},\quad
 w_{t+1}=w_t-\operatorname{lr}_{w,t}
 \frac{\widehat M_{w,t+1}}{\sqrt{\widehat H_{w,t+1}}+\varepsilon_{w,t,n}}.
 \tag{7}
\]
Set \(\varepsilon_{w,t,n}=e_{w,t,n}\gamma_L/n\) for hidden matrices and \(\varepsilon_{a,t,n}=e_{a,t,n}/n\), where the deterministic normalized dampings are nonnegative and converge to specified finite limits. Distinguish **exact undamping** \(e_{w,t,n}\equiv0\), **strictly positive limiting normalized damping**, and **general vanishing sequences** \(e_{w,t,n}\to0\), including sequences with width-dependent zeros. State the regime for every block. A limiting damping value alone does not determine behavior at a vanishing gradient history. Quantitative subclasses must supply the actual damping sequences or effective convergence moduli, with any additional rate or boundary hypotheses stated. At an all-zero gradient history define the undamped Adam update to be zero.

For sign-type updates replace the quotient in (7) by
\[
 \operatorname{sign}\left(\sum_{u=0}^t b_{tu}G_{w,u}\right),\qquad
 b_{tu}\ge0,\quad\sum_{u=0}^t b_{tu}=1,
 \tag{8}
\]
with specified deterministic coefficients and \(\operatorname{sign}(0)=0\). Include ordinary sign descent \(b_{tu}=1_{\{u=t\}}\). A nonnegative filter does not assert nonnegative gradient-history pairings.

**Exact tagged cotangents.** Evaluate the loss gradient at each snapshot \(0\le t\le T\), with partial-derivative notation interpreted as the declared algorithmic backward pass for ReLU. For a fixed layer and position put
\[
 A_{\ell,t,n}^p=n\,\frac{\partial\mathcal L}{\partial s_{\ell+1,t}^p},\qquad
 D_{\ell,t}^p=\operatorname{diag}\phi'(z_{\ell,t}^p),
\]
\[
 B_{\ell,t,n}^p=
 \gamma_L\,DN_\nu(s_{\ell,t}^p)^\top
 U_{\ell,t}^\top D_{\ell,t}^p V_{\ell,t}^\top A_{\ell,t,n}^p.
 \tag{9}
\]
Thus, exactly at finite width,
\[
 n\,\frac{\partial\mathcal L}{\partial s_{\ell,t}^p}
       =A_{\ell,t,n}^p+B_{\ell,t,n}^p.
 \tag{10}
\]
The first term is the skip cotangent; the second is the **entire** branch-backward contribution, including normalization. Both depend on the trained network and the same loss signal. They are not declared independent.

Write \(\langle u,v\rangle_n=n^{-1}u^\top v\) and define the empirical row measure
\[
 \mu_{\ell,t,n}^p=\frac1n\sum_{i=1}^n
 \delta_{(A_{\ell,t,n,i}^p,B_{\ell,t,n,i}^p)}.
\]
The principal joint-limit question asks whether these measures converge **weakly in probability to deterministic laws** \(\mu_{\ell,t}^p\). For a row pair \((\mathsf A,\mathsf B)\) with such a law and finite second moments, define
\[
 q_A=\mathbb E\mathsf A^2,\qquad q_B=\mathbb E\mathsf B^2,
 \qquad C=\mathbb E[\mathsf A\mathsf B],\qquad
 c=\frac{C}{\sqrt{q_Aq_B}}\quad(q_Aq_B>0).
 \tag{11}
\]
Joint-limit existence here also requires convergence in probability of the three empirical second moments, jointly over the finite set of sites and snapshots:
\[
 \bigl(\|A_{\ell,t,n}^p\|_n^2,\|B_{\ell,t,n}^p\|_n^2,
       \langle A_{\ell,t,n}^p,B_{\ell,t,n}^p\rangle_n\bigr)
 \xrightarrow{\mathbb P}
 (q_{A,\ell,t}^p,q_{B,\ell,t}^p,C_{\ell,t}^p).
\]
Convergence of their expectations is a **separate obligation**. All moments are **uncentered**. Keep the indices \((\ell,t,p)\) when needed. Also study the pooled quantities obtained by averaging these three moments over \(p\) with weights \(1/P\); a pooled bound alone does not prove each position's bound. When a constituent has zero energy, use homogeneous inequalities rather than claiming a defined correlation or an attained nonzero scale. Expectations in finite-width statements are over data and initialization.

If a replacement instead uses a random limiting environment \(\mathcal E\), specify the joint convergence to its random row law \(\mu_{\mathcal E}\) and conditional moments
\[
 q_A(\mathcal E)=\mathbb E[\mathsf A^2\mid\mathcal E],\qquad
 q_B(\mathcal E)=\mathbb E[\mathsf B^2\mid\mathcal E],\qquad
 C(\mathcal E)=\mathbb E[\mathsf A\mathsf B\mid\mathcal E].
\]
Require the conditional correlation certificate almost surely in \(\mathcal E\), or on an explicitly specified environment event of stated probability. An unconditional mixture law does not establish deterministic empirical-moment convergence.

## Take as given (proved; quote, do not re-derive)

The following are the relevant safe results from the earlier answers and reconciliations. Their restrictions are part of the givens. In particular, P48's assembled certificate theorem was **not** verified as stated; its incorrect component weights and missing continuity obligations are not available as givens.

**G1. Exact obstruction and valid local certificates (P48 §§1.1–1.4, checked in its verification).** For square-integrable tagged contributions \(A_n,R_n\), assume
\[
(\mathbb E\|A_n\|_n^2,\mathbb E\|R_n\|_n^2,
\mathbb E\langle A_n,R_n\rangle_n)\to(a,b,c),\qquad a>0.
\]
Then \(\mathbb E\|A_n+R_n\|_n^2\to d=a+b+2c\). In a joint \(L^2\) row law,
\[
 d=0\quad\Longleftrightarrow\quad\mathsf R=-\mathsf A\ \text{almost surely}.
 \tag{12}
\]
If \(d>0\), moment convergence implies an eventual expectation lower bound, for example with coefficient \(d/(4a)\), but supplies no explicit width threshold or independently verifiable certificate. Weak convergence alone does not imply moment convergence.

For an orthogonal projection \(\Pi\) on the relevant \(L^2\) Hilbert space and \(0<\kappa\le1\),
\[
 \Pi R=0,\quad\|\Pi A\|_{L^2}^2\ge\kappa\|A\|_{L^2}^2
 \quad\Longrightarrow\quad
 \mathbb E\|A+R\|^2\ge\kappa\mathbb E\|A\|^2.
 \tag{13}
\]
For example, if \(R,B_0,H\) are \(\mathcal F\)-measurable, \(A=B_0+H\xi\), and \(\xi\sim N(0,I)\) is independent of \(\mathcal F\), the protected energy is \(\mathbb E\|H\xi\|^2\), using the specified normalized tensor norm. Freshness must hold against the **whole unrolled training graph**. Pointwise \(\langle A,R\rangle\ge0\) is another sufficient certificate. For a finite list of contributions with Gram matrix \(G_{ij}=\mathbb E\langle C_i,C_j\rangle\), coefficient vectors \(u,v\), and \(A=\sum u_iC_i\), \(A+R=\sum v_iC_i\), bounds \(u^\top Gu\le a_+\), \(a_+>0\), and \(v^\top Gv\ge d_->0\) give coefficient \(d_-/a_+\); full positive definiteness is unnecessary. An unknown Gram entry is an obligation, not a computed certificate.

**G2. Corrected rectangular Gaussian-source recursion and qualitative moment theorem (P39, reconciled).** The documented class consists of finite causal, constant-seeded programs on finitely many spaces with widths \(n_a=d_aN\), fixed integers \(d_a\ge1\), and \(N\to\infty\). A program uses independent standardized Gaussian sources \(\mathcal W_w/\sqrt{n_{I(w)}}\), in either orientation, and coordinatewise pseudo-Lipschitz maps; constant maps supply the initial vectors. Additional initial row sources are not covered by this given. Instructions are in the same class if they use the same source in the same orientation, and opposite if they use that source in opposite orientations. Define
\[
 q_k=\frac{n_{\mathrm{in}(k)}}{n_{I(w(k))}},\quad
 h_k=\frac{n_{\mathrm{in}(k)}}{n_{\mathrm{out}(k)}},\quad
 a_k=\sqrt{q_kh_k}.
\]
For the limiting inputs \(X_k\), take the ordered Cholesky factor in each class,
\[
 \Gamma_{ku}=\mathbb E[X_kX_u]=\sum_s F_{ks}F_{us},\quad
 r_k=X_k-\sum_{u<k,\,\mathrm{same}}F_{ku}d_u,\quad
 \lambda_k=\begin{cases}F_{kk}^{-1}&F_{kk}>0,\\0&F_{kk}=0,\end{cases}
 \quad d_k=\lambda_kr_k.
\]
Let \(\xi_k\) be independent standard Gaussian seeds in the respective output spaces, and \(c_{tk}=\mathbb E[\xi_t r_k]\). The corrected recursion is
\[
 g_s=\lambda_s\left(F_{ss}\xi_s+
         \sqrt{h_s}\sum_{t<s,\,\mathrm{opp}}c_{ts}d_t\right),
\]
\[
 Z_k=\sqrt{q_k}\left(\sum_{s<k,\,\mathrm{same}}F_{ks}g_s+F_{kk}\xi_k\right)
      +a_k\sum_{t<k,\,\mathrm{opp}}c_{tk}d_t.
 \tag{14}
\]
Zero pivots are allowed. The Gaussian/correction representation satisfies
\[
 \widehat Z_k=\sqrt{q_k}\sum_{s\le k,\,\mathrm{same}}F_{ks}\xi_s,
 \qquad
 \dot Z_k=Z_k-\widehat Z_k
       =a_k\sum_{t<k,\,\mathrm{opp}}\mathbb E[\xi_tX_k]d_t.
 \tag{15}
\]
The empirical pseudo-Lipschitz observables converge to expectations under this row law. On the same initial-source and width class, the finite causal NETSOR\({}^{\top+}\) extension allows earlier empirical-moment feedback with **joint** pseudo-Lipschitz regularity in row and scalar arguments, without a positive-pivot assumption. RMS division needs a positive limiting denominator; a fixed positive floor suffices. These are qualitative, fixed-program results. They do not automatically establish an extension to the iid data in (1), expectation convergence, finite-width rates, sign-boundary stability, or compilation of a dense entrywise adaptive-optimizer kernel.

**G3. Ordered lower bounds are not trained independence (P39, reconciled).** If, separately for every Gaussian source, all forward uses precede all transpose uses, a transpose with source aspect ratio \(\rho=n_O/n_I\) has
\[
 \mathbb EZ_k^2=\rho Q+\rho^2P_*,\qquad
 Q=\mathbb EX_k^2,\quad
 P_*=\sum_{t\,\mathrm{forward}}\mathbb E[\xi_tX_k]^2\in[0,Q],
 \quad \mathbb E[\widehat Z_k\dot Z_k]=0.
 \tag{16}
\]
Without that ordering, the sharp universal fixed-program bounds are only
\[
 q_k(1-\sqrt{h_k})_+^2\mathbb EX_k^2
 \le\mathbb EZ_k^2\le q_k(1+\sqrt{h_k})^2\mathbb EX_k^2;
 \tag{17}
\]
in the square case the lower coefficient is zero. Sharpness is over finite programs of unrestricted length. For a vector \(Y\) whose entire cotangent \(G\) arrives through a fixed finite set of such ordered linear consumers,
\[
 \frac{\mathbb E[GY]^2}{\mathbb EG^2\,\mathbb EY^2}
 \le1-\prod_{\text{distinct sources }w}(1+\rho_w)^{-1}
 \tag{18}
\]
when the denominator is positive. Repeated uses of one source are aggregated. The smaller bound \(\sum_w\rho_w/(1+\sum_w\rho_w)\) needs additional joint independence; a sufficient chronology is that **every** consumer forward precedes **every** consumer transpose. A residual skip term is not automatically one of these Gaussian consumers, and training generally loses the ordering.

**G4. Normalization derivatives and the initialization subspace certificate (P31, P51 §4; checked in P51's verification).** For \(q=\|s\|^2/n\),
\[
 DN_\nu(s)=\frac1{\sqrt{q+\nu^2}}
     \left(I-\frac{ss^\top}{n(q+\nu^2)}\right).
 \tag{19}
\]
For the separate affine-free LayerNorm problem use
\[
 C_n=I-\mathbf1\mathbf1^\top/n,\qquad
 N_\nu^{\rm LN}(s)=
 \frac{C_ns}{\sqrt{\nu^2+\|C_ns\|^2/n}}.
\]
Put \(z=C_ns\) and \(q=\|z\|^2/n\). Its derivative is
\[
 \frac1{\sqrt{q+\nu^2}}
       \left(C_n-\frac{zz^\top}{n(q+\nu^2)}\right).
 \tag{20}
\]
It annihilates \(\mathbf1\) even when \(\nu>0\). On \(\operatorname{span}\{\mathbf1,z\}^{\perp}\) it is \((q+\nu^2)^{-1/2}I\); for unregularized LayerNorm, defined when \(q>0\), the centered radial direction is also annihilated. A radial-share estimate alone is therefore insufficient for LayerNorm.

Here is the available finite-width geometric result, whose source-ordering restriction must be retained. The sources \(T_w\in\mathbb R^{m_w\times d_w}\) are mutually independent, each has iid \(N(0,1/d_w)\) entries, and \(\rho_w=m_w/d_w\). All initial data and additional randomness are almost surely finite and jointly independent of the entire source family. They are accessed only by counted causal matrix-vector queries; every forward precedes every transpose of its source. Let \(f_w,b_w\) bound the dimensions of all forward- and transpose-input spans. At site \(v\), the complete cotangent is \(g_v=\sum_{w\in\mathcal C_v}T_w^\top\delta_{v,w}\), with distinct sources and \(\delta_{v,w}\) in the corresponding transpose span. The target subspace \(E_v\), of dimension at most \(e_v\), is determined before the first transpose of every consumer source. Define
\[
 J_v=|\mathcal C_v|,\quad H_v=e_v+\sum_{w\in\mathcal C_v}(f_w+b_w),\quad
 \Delta_v=\prod_{w\in\mathcal C_v}(1+\rho_w)^{-1},
\]
\[
 u=\max\{1,\max_wf_w,\max_wb_w\}\log9
       +\log\frac{16(M+\sum_vJ_v+V+1)}\delta,
 \qquad \rho_* =\max_w\rho_w,
\]
where \(M,V\) count sources and sites. If every relevant input dimension is at least \(n_*\), \(0<\epsilon\le1\), \(0<\delta<1\), and
\[
 n_*\ge1024(1+\rho_*)u\epsilon^{-2},\qquad
 n_*\ge4096J_v^2(H_v+u)\epsilon^{-2}\quad\text{for all }J_v\ge1,
 \tag{21}
\]
then simultaneously, with probability at least \(1-\delta\),
\[
 \|P_{E_v}g_v\|^2\le[1-(1-\epsilon)\Delta_v]\|g_v\|^2.
 \tag{22}
\]
Taking \(E_v=\operatorname{span}\{s\}\) for RMSNorm, or \(\operatorname{span}\{\mathbf1,C_ns\}\) for LayerNorm, yields the derivative-energy bounds
\[
 \frac{(1-\epsilon)\Delta_v}{q+\nu^2}\|g_v\|^2
 \le\|DN(s)^\top g_v\|^2
 \le\frac1{q+\nu^2}\|g_v\|^2.
 \tag{23}
\]
The denominator must be positive. These estimates compare actual vectors, include zero cotangents homogeneously, and do not establish an absolute attained scale. In pre-norm blocks the skip bypasses the normalization output, so that output may be eligible at initialization; this does **not** certify non-cancellation of the skip with the branch at the earlier stream. Arbitrary full-dimensional training is not covered by (21)–(23).

**G5. Full Jacobian changes and depth forcing (P44, reconciled; P48 §4.5, verified).** At a fixed tested input \(x\), put \(J_t=V_tD_tU_t\), \(D_t=\operatorname{diag}\phi'(U_tx)\), and \(\Delta U=U_t-U_0\), \(\Delta V=V_t-V_0\). Exactly,
\[
 J_t-J_0=\Delta V D_tU_0+V_0D_t\Delta U
          +\Delta V D_t\Delta U+V_0(D_t-D_0)U_0.
 \tag{24}
\]
Consequently its operator norm is at most
\[
 M_1(\|\Delta V\|\|U_0\|+\|V_0\|\|\Delta U\|
                  +\|\Delta V\|\|\Delta U\|)
       +\|V_0\|\|U_0\|\|D_t-D_0\|,
\]
and \(\|D_t-D_0\|\le\min\{2M_1,M_2\|\Delta Ux\|_\infty\}\) in the Lipschitz-derivative class. All undecorated matrix norms here are Euclidean operator norms. This fixed-input formula does not account for moving streams, moving cotangents, or normalization-derivative changes.

Precisely, for square transports \(\mathcal T_\ell\) with \(\|\mathcal T_\ell-I\|\le K_*/L\), \(K_*\ge0\), write \(P_\ell=\mathcal T_{L-1}\cdots\mathcal T_{\ell+1}\). Then
\[
 \left\|\sum_{\ell=0}^{L-1}P_\ell h_\ell\right\|
       \le e^{K_*}\sum_{\ell=0}^{L-1}\|h_\ell\|.
\]
If, additionally, a common unit vector \(u\) satisfies \(\langle u,h_\ell\rangle\ge\zeta\|h_\ell\|\) for every forcing, with \(\zeta>e^{K_*}-1\), the lower bound is \((\zeta+1-e^{K_*})\sum_\ell\|h_\ell\|\). Near-identity upper control alone supplies no such forcing-cone premise.

**G6. Exact finite-horizon Adam step cap (P45, reconciled).** For any scalar gradient history and the bias corrections in (7),
\[
 \left|\frac{\widehat M_s}{\sqrt{\widehat H_s}+\varepsilon}\right|
 \le S_s,\qquad
 S_s^2=
 \frac{(1-\beta_1)^2}{(1-\beta_1^s)^2}
 \frac{1-\beta_2^s}{1-\beta_2}
 \sum_{k=0}^{s-1}(\beta_1^2/\beta_2)^k.
 \tag{25}
\]
This is the exact supremum for every \(\varepsilon\ge0\), with the all-zero convention. It is finite for every fixed \(s\); \(\sup_sS_s<\infty\) holds iff \(\beta_1^2<\beta_2\). Sign steps have absolute value at most one. Such caps give movement upper bounds, not a lower bound on a tested contribution or its correlation. They do not justify passing a sign or undamped-Adam map through a limiting zero gradient history.

**G7. Verified obstructions, with their actual scope (P48 §§6.1–6.4, 6.6, 6.11 and verification).**

- Train \(a,b\in\mathbb R^n\), initially zero, on \(\frac12\sum_j(a_j+b_j-1)^2\). One SGD step \(0<\eta<1\) gives \(a_1=b_1=\eta\mathbf1\) and strict descent. For \(Y=a-\lambda b\), tagged changes satisfy \(\|\Delta Y\|_n^2/\|\Delta a\|_n^2=(1-\lambda)^2\). Thus descent does not exclude exact cancellation, shrinking positive margins, or width-dependent approach to cancellation. This is not already a counterexample to (3)–(7).
- For frozen \(W_{ij}\sim N(0,1/n)\), train \(x_0=\mathbf1\) on \(\frac12\|W^\top x\|^2\) with SGD rate \(1/3\). Then \(x_1=(I-WW^\top/3)\mathbf1\), and
  \[
  \mathbb E\|x_1\|_n^2=5/9+1/(9n),\qquad
  \mathbb E\|W^\top x_1\|_n^2=2/9+4/(9n^2).
  \]
  Their ratio tends to \(2/5\), despite zero matrix drift. This refutes reusing the ordered square-matrix lower coefficient after arbitrary training reuse.
- For even \(L\), \(h_{\ell+1}=h_\ell+\theta(-1)^\ell v\), with \(\theta:0\to1\) trained through a separate squared-loss consumer, has identity tangent transports and nonzero individual forcing, but \(\Delta h_L=0\). The auxiliary consumer matters: this does not settle the output-loss-only problem (4).
- For a Rademacher \(X\), independent \(Z\in\{2,-1\}\) with equal probabilities, and \(G=XZ\), one has \(\mathbb E[XG]=1/2\), \(\mathbb EG^2=5/2\), but \(\mathbb E[X\operatorname{sign}G]=0\). A positive covariance is not a positive actual sign response.
- A shared independent Rademacher \(S\) in the first example, with \(Y=a+Sb\), gives positive expected change energy but cancellation with probability \(1/2\) at every width. Also, for iid Rademacher \(Z_j\), the bounded scalar \(S_n=\operatorname{sign}(n^{-1}\sum_jZ_j)\) remains equally likely \(\pm1\) for odd \(n\). Substituting the limiting empirical mean zero into a sign map can therefore give a false deterministic row law, even when all energy upper and lower bounds are positive.
- Qualitative source convergence supplies no general polynomial rate or computable uniform threshold: the deterministic identity-graph input \(x_n=\sqrt{1+1/\log(n+2)}\,\mathbf1\) has energy converging at rate \(1/\log(n+2)\). In the first example, choosing \(\lambda_n=1\) through an arbitrary width \(N\), and \(\lambda_n=1/2\) thereafter, gives limiting relative sum energy \(1/4\) but cancellation through \(N\). These examples concern qualitative source classes, not the specific iid bounded source law (1).

These counterexamples locate invalid shortcuts. They do not prove the new theorem false in the specifically restricted residual network. P48's positive Gaussian-complement and invariant-cone examples likewise do not prove it for ordinary full-dimensional training of (3).

## Proved since (take as given; refereed 2026-11-19)
- **Block 0 is settled.** At the first block, the part of the input matrix U_0 outside the span E of the data inputs is never read by training. This holds exactly, under SGD, Adam at any damping, sign steps and ReLU; resampling it leaves every trained quantity unchanged. So at block 0 the corrected independence holds for any P, L, input law and optimizer. Positivity there is replaced by a two-sided cap |C| ≤ ρ√(q_A q_B) with ρ < 1, and the energy coefficients are positive at every budget, including τ = 0. Its scope is s_0 untrained data, with n·dL/ds_0 feeding no parameter. With a trainable embedding the resampled run diverges at about 1e-2.
- **Not proved.** An all-layer gap ρ_T = 17/49 was claimed, but no theorem supports it. Treat internal blocks as open.
- **The engine's open statement.** A scaling engine states "trained random backward independence": the backward product W0ᵀg of a random init matrix is read at its CLT size over fan-out, with g the trained gradient. Training correlates g with W0, since each step's update is built from W0's own backward products. It is refuted in general: a frozen square source reused by a trained vector reaches 2/5 of the CLT size at zero matrix drift, and SGD on −|Te|²/2n lifts it to 1 + ρ(1 + η)^{2t} after t steps. It has no per-use certificate. Coefficients are read at the **internal** residual sites, so block 0 sets none of them.

## Target (replaces the one above)
1. **Internal blocks.** For an internal residual block ℓ ≥ 1 of the setting above, a trained W_ℓ0ᵀ g with g the trained gradient: give a per-use certificate that it stays at its CLT size, i.e. a two-sided bound with explicit constants after t steps of SGD / Adam / sign at the maximal-update rates. Or give the exact obstruction and the strongest true replacement. The block-0 trick fails because the stream input is trained; say what structural fact replaces it.
2. **Checkable form.** State the result as a premise the engine can check on a user's graph at init, for example a structural condition on how W_ℓ0's own backward products enter its updates. Say exactly which graphs satisfy it.
3. **Beyond.** Identify the largest graph class where trained backward independence holds per use. Sharpen the refutations above into an iff where you can.
