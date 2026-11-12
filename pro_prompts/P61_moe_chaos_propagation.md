**Scope correction.** The lead's proposed theorem is not valid as stated. “Entrywise” or “equivariant under signed permutations” does not control amplification of a small common gradient; sign updates already give a one-step obstruction. Conditioning on a trained, labelled router need not preserve expert exchangeability or independence. Also, pairwise covariance \(O(1/k)\) would not by itself justify an iid CLT or its variance constant. The diagnostic examples in Target 1 make these issues precise. This is not already settled by P29–P58: P43 establishes qualitative asymptotic independence for a specific smooth attention model, while P33 establishes fluctuation corrections and counterexamples; neither supplies the quantitative trained MoE theorem below. The task is the strongest correct replacement for the proposal, including an explicit boundary of applicability.

I need a finite-step propagation-of-chaos and fluctuation theorem for trained routed experts. The intended engine readings are “uncorrelated selected members” and “uncorrelated members’ own changes.” Assess growing-\(k\) and fixed-\(k\) cases separately; no model-coverage count is assumed here. The desired replacement is a derived coherent mean plus quantitatively controlled noise law, suitable for the engine's `SUM_OF_MEAN_PLUS_NOISE` rule. Initialization symmetry, balanced exposure and router boundary avoidance do not establish the required trained cross-expert law. The result will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement. You have **no repository access**; all earlier results you may quote are stated below. A theorem only about initialization, the first update, or a frozen-gradient oracle is not the end goal. Distinguish necessary hypotheses, alternative sufficient hypotheses, and restrictions of your proof.

## Setting

**Scales and randomness.** There are \(N\) experts of internal width \(d\), \(k=k(N)\) selected experts per token, \(B\) tokens per update, and an arbitrary prescribed fixed integer \(T\ge1\) of simultaneous training updates. Initially keep \(B,T\), the number of evaluation inputs and the number of tested output projections fixed. Let \(N,k,d\to\infty\), \(1\le k\le N\). Since \(k/N\le1\) automatically, “\(k/N\) bounded” is not an additional hypothesis: distinguish \(k/N\to\alpha\in(0,1]\) from \(k/N\to0\), and state any lower bound actually needed. Give a joint regime, not an unqualified interchange of the width and expert-count limits. Treat fixed \(k\) separately.

Let \(\mathcal E\) be an **exogenous** environment: data and labels for the entire fixed horizon, initial shared parameters, router marks and independent tie-breaking randomness. Conditional on \(\mathcal E\), expert initial parameter blocks \(\Theta_e^0\) are independent with a specified common law \(\nu_d\), invariant under \(\Theta\mapsto-\Theta\). State the moment hypotheses needed; symmetry alone does not supply second moments. Gaussian iid entries with all deterministic width normalizations specified are an important subclass. A parameter used twice within one expert is the same source; different experts have no shared private parameter or optimizer state. Sign symmetry of parameters need not make an expert's output centered.

**Executed layer and loss.** Shared parameters are \(R^t\). For token \(x\), write
\[
 v_e^t(x)=F_d(\Theta_e^t,R^t,x)\in\mathbb R^{q_d},\qquad
 s_e^t(x)=s_d(R^t,\rho_e,x),\qquad
 S_t(x)=\operatorname{top}_k(s_1^t(x),\ldots,s_N^t(x)),
\]
where \(\rho_e\) are declared router marks. Ties use a specified rule, equivariant under simultaneous relabelling when permutation symmetry is claimed. The main normalized case is
\[
 w_{e,t}(x)=\mathbf1_{\{e\in S_t(x)\}}
 \frac{e^{s_e^t(x)}}{\sum_{j\in S_t(x)}e^{s_j^t(x)}},\qquad
 Y_t(x)=\sum_e w_{e,t}(x)v_e^t(x),
\]
with a declared bound \(0\le w_{e,t}(x)\le C_w/k\), \(\sum_e w_{e,t}(x)=1\), holding on a specified event or throughout the relevant state domain. It must be verified where used; top-k softmax alone does not give a dimension-independent \(C_w\). Also permit routing weights fixed externally, to isolate interaction through the loss. Externally fixed normalized weights also have support size at most \(k\), unless a different effective support scale is declared. For unnormalized gates write \(w=a_{N,k,d}\widetilde w\) with deterministic declared \(a_{N,k,d}>0\), rather than silently applying normalized-gate conclusions.

Train on
\[
 \mathcal L_t(\Theta,R)=\frac1B\sum_{b=1}^B
 \ell_{t,b}\!\left(\sum_e w_{e,t}(x_{t,b};R)
 F_d(\Theta_e,R,x_{t,b})\right).
\]
Every loss, input law, regularizer and parameter constraint must be specified. At each gradient evaluation, first execute selection and then differentiate the smooth branch obtained by holding that selected set fixed, including at ties. No derivative through the discrete selection is inserted. Any theorem equating this executed derivative with the derivative of the routed objective must justify that equality. Experts communicate only through these routed aggregates and their shared forward/backward quantities. If a shared-state update needs additional aggregates, include their exact formulas. Cross-expert optimizer normalization is a further interaction and must be included explicitly, not hidden in “equivariant.”

**Optimizer and its actual scale.** Put \(g_{e,t}=\nabla_{\Theta_e}\mathcal L_t\), with coordinate gradients of the executed branch just defined, and \(G_{e,t}=k g_{e,t}\). Use \(G\) as the normalized optimizer input; declare any further width-dependent block scaling. This convention permits order-one expert changes despite weights of order \(1/k\): SGD in these coordinates is raw-gradient SGD with learning rate \(k\eta_t\). The model must include its actual shared-parameter update and learning rates too. With private states initially zero, consider:

- SGD or momentum: \(U_{e,t}=G_{e,t}\), or \(M_{e,t+1}=\beta M_{e,t}+(1-\beta)G_{e,t}\), \(U_{e,t}=M_{e,t+1}\).
- Bias-corrected Adam, entrywise: \(M^+=\beta_1M+(1-\beta_1)G\), \(V^+=\beta_2V+(1-\beta_2)G^{\odot2}\), \(U=\widehat M/(\sqrt{\widehat V}+\bar\varepsilon)\), with \(\beta_1\in[0,1)\), \(\beta_2\in(0,1)\). At update \(t=0,\ldots,T-1\), define \(\widehat M=M^+/(1-\beta_1^{t+1})\), \(\widehat V=V^+/(1-\beta_2^{t+1})\); use coordinatewise \(0/0=0\) in \(U\). Separate fixed effective \(\bar\varepsilon>0\) from \(\bar\varepsilon\downarrow0\) and zero. On raw gradients this is exactly epsilon \(\varepsilon=\bar\varepsilon/k\), after rescaling the moment states.
- Sign maps: \(U_{e,t}=\operatorname{sign}(\sum_{u\le t}a_{tu}G_{e,u})\), specified deterministic taps and \(\operatorname{sign}(0)=0\).
- A finite matrix iteration, applied **within each expert block**, such as \(X_0=H/(\|H\|_F+\delta_F)\), \(X_{j+1}=\tfrac32X_j-\tfrac12X_jX_j^\top X_j\), \(0\le j<J\), with fixed \(J\), specified filtered-gradient \(H\), damping \(\delta_F\ge0\), and declared final scaling. Distinguish this from the exact polar factor, which replaces positive singular values by 1 and zero ones by 0. When \(\delta_F=0\), define \(X_0=0\) at \(H=0\). This convention defines execution and does not assert continuity there.

The parameter update is \(\Theta_e^{t+1}=(1-\eta_t\lambda_t)\Theta_e^t-\eta_tU_{e,t}\), with all schedules declared. Equal formulas across experts are required for expert-permutation equivariance. Signed row/column equivariance of a private matrix transform is a separate property; neither property is a quantitative continuity assumption.

**Which observables and which conditioning?** Use \(\langle u,v\rangle_q=q_d^{-1}u^\top v\). Besides \(V_{e,t}=v_e^t(x)\), study the **own change**
\[
 D_{e,t}(x)=F_d(\Theta_e^{t+1},R^t,x)-F_d(\Theta_e^t,R^t,x).
\]
The same shared state and evaluation input are held fixed in this difference. Changes of the input, shared parameters, selection or gates belong to the total routed-output change and need their own terms. Obtain joint laws over times, inputs, and both observables: \(0\le t\le T\) for values and \(0\le t<T\) for own changes. For scalar or vector tests use the convention “pseudo-Lipschitz” when \(\|\varphi(z)-\varphi(z')\|\le L\|z-z'\|(1+\|z\|^p+\|z'\|^p)\) for some specified finite \(L,p\ge0\).

Let \(\mathcal H_t=\mathcal E\vee\sigma(R^0,\ldots,R^t,\text{executed aggregate/selection history through }t)\); this is generally **endogenous**. Specify whether a conclusion is conditional on \(\mathcal E\), conditional on some explicitly defined smaller field, stable relative to an environment, or averaged over all randomness. A labelled router path can distinguish experts. With external router marks, allow a type-dependent mean \(m_t(\rho_e,x)\) and independent but nonidentical comparison particles; a common \(m_t(x)\) and conditional exchangeability require an actual symmetry of the conditional law. Do not select a conditioning field merely to make the desired decomposition tautological.

## Take as given (proved; quote, do not re-derive)

The P-numbers and paths below are provenance labels. All usable statements, including their restrictions, are given here. None asserts the proposed trained MoE chaos bound.

- **Permutation symmetry and exposure (P35, consequence after Theorem 1 and Lemma 4; `results/pro_answers/p35.txt`).** If initialization, data law, training, tie resolution and balancing commute with expert permutations, the joint expert trajectories are exchangeable before conditioning on a symmetry-breaking labelled realization. Since exactly \(k\) experts are selected per token, \(\mathbb E\ell_e=k/N\) for every step's batch fraction \(\ell_e\). This does not imply realized population probabilities \(p_e=k/N\). If, conditional on pre-batch information \(\mathcal F\), token selection vectors \(I_b\in\{0,1\}^N\), \(\sum_eI_{b,e}=k\), are iid over \(b\le B\), then with \(p=\mathbb E[I_1\mid\mathcal F]\),
  \[
  \Pr(\|\ell-p\|_\infty>u\mid\mathcal F)\le2N e^{-2Bu^2}.
  \]
  This is a sampling statement about routing indicators, not a cross-expert training theorem. Conditional iid tokens are an additional hypothesis.

- **A genuine qualitative trained-particle result, in a different model (P43 §§2.1–2.3; `results/pro_answers/p43.txt`, reconciled in `results/pro_answers_compare/P43.md`).** Fix head dimension \(d_h\), positions \(S\), steps \(T\), and let \(H\to\infty\), \(n=Hd_h\). Frozen deterministic inputs \(x_p\in\mathbb R^n\) have \(n^{-1}x_p^\top x_q=C_{pq}\), \(C\succeq0\), \(C_{pp}=1\). Independently initialize all entries of \(W_Q^h,W_K^h,W_V^h\in\mathbb R^{d_h\times n}\), \(W_O\in\mathbb R^{n\times n}\), and \(v\in\mathbb R^n\) as standard Gaussians. Set \(Q_p^h=n^{-1/2}W_Q^hx_p\), likewise \(K,V\), causal attention \(P_{pq}^h=\operatorname{softmax}_{q\le p}(Q_p^{h\top}K_q^h/\sqrt{d_h})\), \(A_p^h=\sum_{q\le p}P_{pq}^hV_q^h\), \(Y_p=n^{-1/2}W_O\operatorname{concat}_h A_p^h\), \(f_p=n^{-1}v^\top Y_p\). Simultaneously train all five parameter families by SGD with learning rates \(n\eta_X\), fixed \(\eta_X\), on \(\sum_p\ell_p(f_p)\), with Lipschitz \(\ell_p'\) and \(|\ell_p'(0)|\le1\). The finite-dimensional effective head trajectory \(X_h\), containing \(Q,K,V,b_h\) over the fixed horizon, where \(b=(W_O/\sqrt n)^\top v\), satisfies
  \[
  H^{-1}\sum_h\varphi(X_h)\xrightarrow{P}\mathbb E\varphi(X)
  \]
  for pseudo-Lipschitz tests, including every fixed polynomial moment; any fixed number of distinct effective heads converge jointly to iid copies of \(X\). Full head blocks are exchangeable. Exact conditional independence given natural aggregate outputs is false. This is not independence of the full growing output-column blocks and supplies neither an \(O(H^{-1})\) covariance rate nor a CLT. Its checked Tensor Programs compilation is for this fixed smooth program, not automatically for a growing top-k program.

- **Iid seeds with endogenous globals (P33 Theorem 1; `results/pro_answers/p33.txt`).** Let \(Z_i\) be iid, \(\theta\in\mathbb R^p\) deterministic, \(H_n=\sqrt n(\Xi_n-\theta)\), and
  \[
  P_{n,i}(v)=\phi(Z_i;v)+n^{-1/2}\psi(Z_i;v)+n^{-1}R_{n,i}(v),\quad
  Y_n=n^{-1/2}\sum_iP_{n,i}(\Xi_n).
  \]
  Assume \(\mathbb E\phi(Z;\theta)=0\), finite second moment, and on a fixed neighborhood of \(\theta\),
  \[
  \|\phi(Z;v)-\phi(Z;\theta)-A(Z)(v-\theta)\|\le L(Z)\|v-\theta\|^2,
  \quad \mathbb E(\|A\|+L)<\infty.
  \]
  Assume \(\psi\) is Lipschitz there with integrable random Lipschitz constant and \(\mathbb E\|\psi(Z;\theta)\|<\infty\); also \(n^{-3/2}\sum_i\|R_{n,i}(\Xi_n)\|\to0\) in probability. If
  \[
  (n^{-1/2}\sum_i\phi(Z_i;\theta),H_n)\Rightarrow(Z,H),
  \]
  then \(Y_n\Rightarrow Z+b+JH\), \(b=\mathbb E\psi(Z;\theta)\), \(J=\mathbb EA(Z)\). If this joint limit is Gaussian, \(\mathbb EZ=0\), \(\mathbb EH=a\), with covariance blocks \(K,C,\Sigma\), its mean and covariance are \(b+Ja\) and \(K+CJ^\top+JC^\top+J\Sigma J^\top\). The globals may depend on all seeds; conditional independence given the globals is not assumed. Verification of the joint limit and remainder is an obligation, not supplied by this conditional theorem.

- **Small covariances can change the leading fluctuation (P33 Theorem 3 and Lemma 4; same answer).** For square-integrable vector rows \(P_i\),
  \[
  \operatorname{Cov}(n^{-1/2}\sum_iP_i)
  =n^{-1}\sum_i\operatorname{Cov}(P_i)
   +n^{-1}\sum_{i\ne j}\operatorname{Cov}(P_i,P_j).
  \]
  In the exchangeable case this is \(\operatorname{Cov}(P_1)+(n-1)\operatorname{Cov}(P_1,P_2)\). Specifically, if \(W_{ij}\) are iid \(N(0,1/n)\), \(u,v\) independent \(N(0,I_n)\), independent of \(W\), then
  \[
  (u^\top v/\sqrt n,(Wu)^\top(Wv)/\sqrt n)\Rightarrow(H,H+G),
  \quad H,G\text{ independent }N(0,1).
  \]
  For \(P_i=(Wu)_i(Wv)_i\), \(\mathbb EP_i^2=1+2/n\), \(\mathbb EP_iP_j=1/n\) for \(i\ne j\), and the sum's variance is exactly \(2+1/n\). Independent matrices in the two factors give the same limiting individual-coordinate law but limiting variance 1. Thus a first-order particle law does not determine the sum's variance or establish Gaussianity.

- **A nonlinear positive example, including sign (P33 Theorem 3.1).** With the same independent \(W,u,v\), let \(f_a,g_a\) be bounded odd functions, continuous almost everywhere, and \(Y_{n,a}=n^{-1/2}\sum_i f_a((Wu)_i)g_a((Wv)_i)\), for finitely many indices \(a\). For \(Z\sim N(0,1)\), put
  \[
  \kappa_a=\mathbb E[Zf_a(Z)]\mathbb E[Zg_a(Z)],\qquad
  K_{ab}=\mathbb E[f_a(Z)f_b(Z)]\mathbb E[g_a(Z)g_b(Z)].
  \]
  Then \((u^\top v/\sqrt n,Y_n)\Rightarrow(H,G+\kappa H)\), where \(H\sim N(0,1)\), \(G\sim N(0,K)\), independently. Thus the corrected covariance is \(K+\kappa\kappa^\top\); it equals the iid-row covariance exactly when \(\kappa=0\). In particular the sign/sign case has limiting variance \(1+4/\pi^2\), not 1. This is a proved special shared-matrix law, not a universal sign-optimizer training result.

- **Training and discontinuities can retain a common random field (P20 Lemma 6.4 and §8.2; `results/pro_answers/p20.txt`).** With independent standard Gaussian vectors \(u,x\), \(z=u^\top x/\sqrt n\), \(\gamma=\ell'\) continuous, simultaneous SGD \(u'=u-\eta_u\gamma(z)x/\sqrt n\), \(x'=x-\eta_x\gamma(z)u/\sqrt n\) gives
  \[
  z'=z-\gamma(z)(\eta_u\|x\|^2/n+\eta_x\|u\|^2/n)
       +(\eta_u\eta_x/n)\gamma(z)^2z
  \Rightarrow G-(\eta_u+\eta_x)\gamma(G),\quad G\sim N(0,1),
  \]
  generally non-Gaussian. Separately, \(z_n=n^{-1}\sum_iU_i\), \(U_i\) iid standard Gaussian, and \(y_i=\mathbf1_{\{z_n>0\}}\) satisfy \((z_n,n^{-1}\sum_i y_i)\Rightarrow(0,\mathrm{Bernoulli}(1/2))\). A vanishing common input can therefore have an order-one discontinuous response. Neither example is already a propagation-of-chaos theorem for the executed MoE layer.

- **An available Gaussian fluctuation certificate (P33 Theorem 4.2; results/pro_answers/p33.txt).** Represent all initial Gaussian entries by standardized independent seeds \(G_n\). For centered \(F_n=f_n(G_n)\in\mathbb R^r\), \(f_n\) continuously differentiable with sufficient integrability (smooth maps with polynomially growing derivatives suffice), let
  \[
  (\mathcal P_u h)(g)=\mathbb E_{\widetilde G}
  h(e^{-u}g+\sqrt{1-e^{-2u}}\widetilde G),\qquad
  \Gamma_{ab,n}=\int_0^\infty e^{-u}
  \langle\mathcal P_u\nabla f_{a,n}(G_n),\nabla f_{b,n}(G_n)\rangle\,du .
  \]
  Then \(\mathbb E\Gamma_n=\operatorname{Cov}(F_n)\). For any deterministic positive semidefinite \(\Omega\),
  \[
  |\mathbb E e^{iz^\top F_n}-e^{-z^\top\Omega z/2}|
  \le \tfrac12\|z\|^2\mathbb E\|\Gamma_n-\Omega\|_{\mathrm{op}}.
  \]
  In particular \(L^1\) concentration of \(\Gamma_n\) at \(\Omega\) proves \(F_n\Rightarrow N(0,\Omega)\). Gradients here are with respect to the standardized initial seeds. The first-order Tensor Programs theorem does not establish this concentration. Any conditional or stable use must justify its conditioning separately.

- **What Adam bounds actually establish (P33 Lemma 5; P45 Lemma 1 and §2.2; `results/pro_answers/p33.txt`, `results/pro_answers/p45.txt`, reconciled in `results/pro_answers_compare/P45.md`).** For finite scalar gradient history, \(m=\sum_j a_jg_j\), \(v=\sum_jb_jg_j^2\), \(b_j\ge0\), \(a_j=0\) when \(b_j=0\), put \(z_j=\sqrt{b_j}g_j\), \(l_j=a_j/\sqrt{b_j}\) when \(b_j>0\), \(l_j=0\) when \(b_j=0\) (the \(0/0=0\) convention), and \(A=\|l\|\). For \(\varepsilon>0\), \(F(z)=l^\top z/(\|z\|+\varepsilon)\) obeys
  \[
  |F|\le A,\quad \|DF\|\le A/\varepsilon,\quad
  \operatorname{Lip}(DF)\le6A/\varepsilon^2.
  \]
  For bias-corrected Adam at time \(t\ge1\), \(0\le\beta_1<1\), \(0<\beta_2<1\), its supremum over all scalar gradient histories and every fixed \(\varepsilon\ge0\) is \(S_t\), where
  \[
  S_t^2=\frac{(1-\beta_1)^2}{(1-\beta_1^t)^2}
  \frac{1-\beta_2^t}{1-\beta_2}
  \sum_{j=0}^{t-1}(\beta_1^2/\beta_2)^j.
  \]
  The supremum is attained at \(\varepsilon=0\) and approached by scaling at positive epsilon. Its all-time supremum is finite iff \(\beta_1^2<\beta_2\), then equal in square to \((1-\beta_1)^2\beta_2/[(1-\beta_2)(\beta_2-\beta_1^2)]\). Every fixed-time constant is finite even outside that range. These are regularity/magnitude statements, not cross-expert decorrelation statements. If \(g=sG\) and \(\varepsilon=s\bar\varepsilon\), rescaling the moment states cancels \(s>0\) exactly.

- **Routing certificates have limited scope (P34 Lemmas 5–9 and Proposition 21; `results/pro_answers/p34.txt`).** Fix a frozen finite selection-history prefix and two initial router rows \(U_e,U_f\) that are independent standard Gaussian vectors, independent of all other initial tensors. If neither row was selected before the readout, rows enter only through selected scores/gates, there is no sharing, score regularizer or cross-row optimizer operation involving them, and zero initial optimizer states plus zero gradients give zero states and updates, then the rows stay unchanged. The frozen trained stream \(h\) is measurable with respect to a field \(\mathcal B\) independent of these rows. For scores \(s_e=U_e^\top h/d\),
  \[
  \sqrt d(s_e-s_f)\mid\mathcal B\sim N(0,2\|h\|^2/d).
  \]
  If \(\|h\|^2/d\ge q_*>0\) almost surely on the frozen probability space where the bound is invoked, the small-ball bound is \(\Pr(|\sqrt d(s_e-s_f)|\le u)\le u/\sqrt{\pi q_*}\). Restricting to a realized history preserves intersection bounds and null events; a conditional probability bound divides by that history's probability, and its posterior is generally truncated, not Gaussian. These facts concern unused router rows, not trained expert blocks. Positivity and nonidentity need data/numerical invariants: the same graph and SGD exponents can give the fine contrast \((1-\eta c^2/2)(G_1-G_2)\), zero at \(c^2=2/\eta\) and nondegenerate otherwise. Graph syntax, exponents and optimizer metadata alone do not decide such invariants.

No answer to P52–P58 is supplied as an additional theorem here: in particular P56's requested general contraction CLT, P57's bounded-ratio exposure target and P58's trained router-input floor are not available as proved conclusions. The P47 optimizer diffusion results (`results/pro_answers_compare/P47.md`) take a specified joint noise oracle as an input; they do not derive an MoE cross-expert covariance law. Do not promote a prior prompt, an assumed joint oracle, a first-order master theorem, or an optimizer equivariance property to the missing theorem.

## Target

1. **Audit and repair the proposal, including concrete counterexamples.** Start with \(k=N\), constant router, weights \(1/N\), private scalar expert outputs \(v_e=\theta_e\), \(\theta_e^0\) iid \(N(0,1)\), \(Y=N^{-1}\sum_e\theta_e\), loss \(Y^2/2\). Calculate the complete one-step cross-expert law and routed-output second moment for normalized sign descent \(\theta_e^1=\theta_e^0-\eta\operatorname{sign}(Y)\), fixed \(\eta>0\). Also examine normalized SGD \(\theta_e^1=\theta_e^0-Y\). Embed these in arbitrary width with genuinely private iid symmetric initialization, so “width at least polynomial in k” cannot evade the issue. Determine which conclusions fail: conditional exchangeability, vanishing cross covariance, deterministic mean-field limit, Gaussian fluctuations, or an attained \(k^{-1/2}\) noise scale. Compare conditioning on the exogenous environment with conditioning on the aggregate and trained state. Give corresponding diagnoses for shrinking-epsilon Adam and singular matrix normalization. Merely conditioning away an order-one random common mode does not establish its negligibility. State the precise replacement hypotheses and whether the correct mean is common, type-dependent, or a random common field.

2. **A complete quantitative finite-step chaos theorem.** Prove a theorem for every prescribed fixed \(T\), jointly for \(V_{e,t}\) and \(D_{e,t}\), under a substantive, explicitly specified class of expert maps, losses, routing schedules and optimizers. Construct the comparison-particle recursion and the shared limiting state from the initial law and executed updates. Obtain both finite-subcollection approximation and the cross-moment estimates actually needed by the engine. In a valid common-mean regime the intended form is
   \[
   A_{e,t}=m_t^A+\xi_{e,t}^A,\qquad
   \mathbb E[\xi_{e,t}^A\mid\mathcal C]=0,\qquad
   |\mathbb E[\langle\xi_{e,t}^A,\xi_{f,u}^{A'}\rangle_q\mid\mathcal C]|
   \le K_T/k+r_T(N,k,d),\quad e\ne f,
   \]
   for \(A,A'\in\{V,D\}\), with the conditioning field \(\mathcal C\) specified and justified. Replace this by a typed or nonexchangeable estimate when necessary. Distinguish exact conditional means from means of comparison particles and bound their difference. Give an explicit metric and rate for comparison with independent particles; convergence of a fixed collection without a rate is insufficient to imply this displayed bound. For frozen heterogeneous routes, state how overlap across tokens and steps enters the constants. For trained shared state, prove the needed joint result rather than assuming its path independent of experts.

   Constants and remainders must be numerical formulas or explicit finite recurrences in \(T,B,C_w\), learning rates, retention factors, initial moments, derivative bounds and optimizer regularity parameters. State dimension dependence in the norms actually used. Derive a sufficient relation among \(N,k,d\), including the size of any exceptional event, and decide whether any polynomial width condition suffices. Verify the hypotheses in at least one specified wide-expert architecture. A positive result must permit nontrivial top-k with \(k<N\), overlapping training routes, order-one expert changes, and a genuinely trained shared variable. A frozen-router component theorem is useful but does not alone settle trained-router conditioning.

Define \(Z_t^V(x)=\sum_e w_{e,t}(x)V_{e,t}(x)\) and \(Z_t^D(x)=\sum_e w_{e,t}(x)D_{e,t}(x)\), using the gates before update \(t\). Values use \(0\le t\le T\); own changes use \(0\le t<T\). All conditional second-moment identities require square-integrable observables.

3. **Coherent mean, noise energy and the actual fluctuation law.** For any conditioning field making the weights measurable, put \(m_e=\mathbb E[A_e\mid\mathcal C]\), \(\xi_e=A_e-m_e\), \(\gamma_{ef}=\mathbb E[\langle\xi_e,\xi_f\rangle_q\mid\mathcal C]\). Derive and quantitatively evaluate the exact identity
   \[
   \mathbb E[\|\sum_e w_eA_e\|_q^2\mid\mathcal C]
    =\|\sum_e w_em_e\|_q^2+\sum_e w_e^2\gamma_{ee}
      +\sum_{e\ne f}w_ew_f\gamma_{ef}.
   \]
   In the common-mean case the first term is \((\sum_e w_e)^2\|m\|_q^2\). If weights are endogenous and the proved theorem conditions only on \(\mathcal E\), retain their joint dependence on the particles; do not pull them out of conditional expectations. Under normalized capped weights with support size at most \(k\), use \(1/k\le\sum_e w_e^2\le C_w/k\) to justify that the diagonal term has order \(1/k\) when the marginal variance has uniform positive upper and lower bounds, but an \(O(1/k)\) pair bound can contribute at that same order or cancel it. Use the declared effective support scale if the support condition is changed. Compute this contribution, rather than declaring it lower order.

   Prove a joint CLT, or identify the correct non-Gaussian/common-field limit, for \(\sqrt k\) times finitely many deterministic bounded linear projections of the centered routed values \(Z_t^V(x)\) and own-change sums \(Z_t^D(x)\). Specify the centering through the required fluctuation scale; account for finite-width bias, fluctuating shared parameters, router types, gates and backward signals. Give a computable covariance recursion in terms of the comparison law and its response, including the analogue of P33's global-feedback correction and correlations across times. Specify projection norms uniformly in \(d\). Prove convergence of the computed covariance recursion along the declared joint regime, or give an approximation to a dimension-dependent Gaussian law and identify its subsequential limits. Any discarded pair-error remainder must satisfy \(k r_T\to0\); exceptional events must have moment-weighted contributions negligible at the same fluctuation scale. Prove Gaussianity independently of second-moment bounds. Supply an explicit approximation bound in a stated probability metric or for characteristic functions. Derive expectation convergence using explicit moment control. Give verifiable sufficient conditions for a strictly positive limit of \(k\,\mathbb E[\|\sum_e w_e\xi_e\|_q^2\mid\mathcal C]\), with the mode of convergence specified, and an example attaining them for every fixed horizon in the stated parameter domain; also identify cancellation cases. Restrict any claim of strictly positive projected covariance to declared nonzero tested directions. A nonzero marginal variance or a positive random coefficient alone is not a deterministic uniform lower constant.

4. **Discontinuous and matrix optimizers, through the whole horizon.** Determine which conclusions in 2–3 survive for each optimizer in the Setting. For Adam track the *effective* epsilon, all moment states and the fixed-time constants; a bounded step is not a sensitivity bound. For sign maps and Adam near zero gradient, prove an explicit small-ball/anti-concentration and perturbation argument where it works, with the resulting rate and its accumulated dependence on \(T\); account for atoms, a gap, a vanishing common gradient and correlated histories. A density hypothesis on initialization alone is not a proved trained-gradient small-ball bound. For finite Newton–Schulz iterations propagate derivative and normalization bounds through the actual iteration. For the exact polar map state the singular-value/rank and tested-direction hypotheses needed, or exhibit failure. Signed-permutation equivariance is not a substitute for any of these bounds. If a family does not admit \(O(1/k)\) covariance or a Gaussian sum limit, give its strongest proved rate and limit for a meaningful subclass, and a counterexample to the stronger claim. Do not insert independent noise at each update merely to recover independence.

5. **Train the router and justify selection, without circular conditioning.** Extend the theorem to a declared shared router trained from the same loss, or prove the boundary of such an extension. Separate external routing independent of expert seeds, routing through a concentrating shared state, and routing that retains an order-one common random mode. Give an explicit routing stability condition or a fluctuation-resolved replacement, its failure probability uniformly over the \(N\) candidates and the fixed horizon, and its interaction with the chaos/CLT error. A fixed-\(N\) finite-history argument or a union over all histories is not a uniform growing-\(N\) bound until its constants and cardinality are controlled. Explain how a shrinking top-k cutoff gap, a selected-set change and a small gate mass affect the actual aggregate, rather than imposing an unjustified uniform positive gap. Prove the relevant conditional or stable convergence statement with its exact sigma-field. State when there is a common mean, only type-specific means, or only exchangeability before conditioning. If conditioning on the trained router creates a posterior that defeats the desired bound, give the strongest useful exogenous-environment or joint-law theorem instead.

6. **One assembled theorem and a sound engine certificate.** End with one usable theorem that, for a specified graph/law/optimizer certificate and fixed \(T\), returns the comparison dynamics, the conditioning scope, explicit cross-expert errors, the coherent and noise terms, the corrected fluctuation law, and the joint \((N,k,d)\) range. Identify finite structural checks (private source provenance, permitted couplings, equivariance, blockwise optimizer operations) separately from analytic/numerical law certificates (moments, derivative bounds, epsilon or spectral floors, routing stability, limiting variance). Give a terminating sound sufficient checker for a precisely restricted primitive library, allowed to report an unresolved obligation. Do not assert decidability of data-dependent constants from graph and optimizer metadata alone, or assume the desired covariance as a certificate premise. Report discharge per observable and per accepted reading of “uncorrelated selected members” and “uncorrelated members' own changes,” with the replacement `SUM_OF_MEAN_PLUS_NOISE` formula and any changed exponent. This does not automatically establish unrelated trained backward-independence readings. Explain exactly what survives for fixed \(k\), and how unnormalized gates change the mean and noise scales. Without further assumptions fixed \(k\) is not a large-population chaos limit, and an order-one multiplicative comparison or a positive noise lower bound must still be proved.

Then go further: generalise the strongest correct theorem, give sharpness examples for its rates and conditioning hypotheses, or identify the most valuable next result beyond the completed finite-step theorem. Particularly useful extensions would be growing horizons with explicit stability time, sparse \(k/N\to0\), or a fluctuation-resolved common-noise limit at a singular optimizer or routing boundary.
