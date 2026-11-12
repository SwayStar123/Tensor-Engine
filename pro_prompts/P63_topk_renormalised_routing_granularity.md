I need a complete joint width–granularity scaling theorem for top-k routing with sigmoid scores renormalized over the selected experts. The question is the actual second moment of the routed sum, its one-step training response for every parameter group, and the resulting maximal-update learning rates. The central quantity is the **combination factor**: the ratio of the routed sum's per-coordinate second moment to that of a single selected expert's unweighted term, for values at initialization and for the executed one-step change of each expert group \(A,B,C\), together with its square root, the RMS ratio. For the router group the analogous question concerns the weight changes \(\sum_e\Delta w_eE_e\) (Target 3). With normalized weights of typical size \(1/k\) there are two candidate readings: (i) incoherent combination, second-moment factor of order \(k^{-1}\) (RMS ratio \(k^{-1/2}\)); (ii) coherent (aligned) combination, factor of order \(k^0\), because the weights sum to one. If (i) holds for trained changes, reading (ii) over-estimates their RMS by \(\sqrt k\) (a proposed “\(\sqrt k\) over-estimate”). Decide, separately for initialization and for each group's change, whether (i), (ii), a crossover between them in the joint \((d,g)\) regime, or neither holds. Do not confuse a second moment with its square root, or independent expert values at initialization with experts' correlated changes under a shared loss.

Give full proofs of the complete theorem. All definitions and permitted givens are below. Label each mathematical statement **PROVED**, **OPEN**, or **REFUTED**, give explicit constants, and accompany a refutation with an explicit counterexample and the strongest useful theorem you can prove. The goal is suitable for subsequent formalization in Lean 4 + Mathlib. A frozen-gate variance identity alone is not the end goal.

## Setting

**Scales and executed sigmoid layer.** Let \(d,g\) be positive integers, \(N=8g\), \(k=2g\), and
\[
 m=\frac{11d}{8g}\in\mathbb N,\qquad
 U\in\mathbb R^{N\times d},\quad
 A_e,B_e\in\mathbb R^{m\times d},\quad C_e\in\mathbb R^{d\times m}\quad(1\le e\le N).
 \tag{1}
\]
Thus \(km=11d/4\) at every granularity. State the admissible joint regimes: fixed \(g\); \(g\to\infty\) with \(m\to\infty\), equivalently \(g=o(d)\); and, if covered, \(g\asymp d\) with bounded positive integer \(m\). Do not use a wide-expert limit in the last regime. Integer divisibility restrictions are part of (1).

For an input \(h\in\mathbb R^d\), put \(\sigma(z)=(1+e^{-z})^{-1}\), \(\phi(z)=z\sigma(z)\), and
\[
 a_e=A_eh,\quad b_e=B_eh,\quad z_e=\phi(a_e)\odot b_e,\quad
 E_e(h)=C_ez_e,\quad L_e=u_e^{\mathsf T}h,\quad s_e=\sigma(L_e),
\]
\[
 S(h)=\operatorname{top}_k(s_1,\ldots,s_N),\qquad
 M(h)=\sum_{f\in S(h)}s_f,\qquad
 w_e(h)=\mathbf1_{\{e\in S(h)\}}s_e/M(h),\qquad
 y(h)=\sum_{e=1}^N w_e(h)E_e(h)\in\mathbb R^d.
 \tag{2}
\]
Here \(u_e^{\mathsf T}\) is row \(e\) of \(U\); \(A\) is the expert gate/up matrix, \(B\) the other up matrix, and \(C\) the expert down-projection. There are no projection biases, shared expert, balancing bias, or extra route multiplier in (2). Select the largest scores first, then normalize their original scores. The dense evaluation and evaluation of only selected experts implement the same mathematical sum.

Ties use a fixed explicitly declared rule; independent continuous tie-breaking marks are an alternative when permutation symmetry is needed. At each gradient evaluation, hold the selected indices fixed and differentiate the resulting smooth branch, including at ties. There is no derivative through the discrete indices. After a finite parameter update, recompute selection. A branch derivative and a finite change with changed selected set are different quantities.

**A contrasting positive-score layer, with its exact differences.** Also consider
\[
 \widetilde s_e=\sqrt{\log(1+e^{L_e})},\quad
 \widetilde S=\operatorname{top}_k(\widetilde s_e+\zeta_e),\quad
 \widetilde w_e=\mathbf1_{\{e\in\widetilde S\}}
       \frac{3\widetilde s_e}{2\sum_{f\in\widetilde S}\widetilde s_f},\quad
 \widetilde y=\sum_e\widetilde w_eE_e(h)+E_{\rm sh}(h).
 \tag{3}
\]
This contrast uses \(m=(d/2)/g\) on widths divisible by \(2g\), \(N=N_0g\), \(k=k_0g\), with default \(k_0=2\); choose \(N_0=8\) for the same selection fraction as (1). The shared expert is
\[
 E_{\rm sh}(h)=C_{\rm sh}\bigl(\phi(A_{\rm sh}h)\odot B_{\rm sh}h\bigr),
 \quad A_{\rm sh},B_{\rm sh}\in\mathbb R^{(d/2)\times d},\quad
 C_{\rm sh}\in\mathbb R^{d\times(d/2)}.
\]
The selection-only bias \(\zeta\) is a non-gradient buffer initially zero, and is frozen unless a specified external balancing procedure is added; it changes the selected indices but is absent from the weights' numerator and denominator. The sum of routed weights in (3) is \(3/2\), not one. Scores in (3) are square roots of softplus, not sigmoid scores. Establish which conclusions transfer to the routed component of (3), with the route multiplier's constants explicit, and separately analyze the effect of adding the shared expert. Do not attribute the full layer's order-one variance to its routed component.

**Initialization.** In (2), the constructed expert entries are mutually independent Gaussians,
\[
 A_{e,ij},B_{e,ij}\sim N(0,1/d),\qquad C_{e,ij}\sim N(0,1/m).
 \tag{4}
\]
The constructed router is an ordinary bias-free linear map: its entries are independent uniform on \([-d^{-1/2},d^{-1/2}]\), variance \(1/(3d)\). The contrast (3) has the same routed expert laws (4), its own value of \(m\), and ordinary bias-free linear maps for router and shared expert. All parameter sources and external data are independent initially.

For a clean exactly specified Gaussian reference, instead initialize
\[
 U_{ei}\sim N(0,v_U/d),\quad
 A_{e,ij}\sim N(0,v_A/d),\quad B_{e,ij}\sim N(0,v_B/d),\quad
 C_{e,ij}\sim N(0,v_C/m),
 \tag{5}
\]
with fixed positive \(v_U,v_A,v_B,v_C\). Treat extension to the uniform router law explicitly. To audit other initialization rules allow, for each raw matrix block,
\[
 \operatorname{Var}(P_{ij}^0)=v_Pd^{-a_P}g^{-c_P},\qquad
 \eta_P=\bar\eta_Pd^{b_P}g^{q_P},
 \tag{6}
\]
with fixed positive prefactors. For this power-law reference family keep all entries independent centered Gaussian, with the displayed variances and independent of external data. Baseline (5) has \((a_U,c_U)=(a_A,c_A)=(a_B,c_B)=(1,0)\) and \((a_C,c_C)=(1,-1)\), absorbing \(8/11\) into \(v_C\) for (1). Raw matrices mean the entries appearing directly in (2), with no extra factors in their forward use. A learning rate on standardized Gaussian seeds is a different coordinate convention and must be converted. Report powers of variance and standard deviation separately. State both the response under baseline (5) and whether an alternative maximal-update initialization is needed for the simultaneous desiderata.

**Inputs, loss, and optimizer.** First let a fixed batch \(h_b\), \(1\le b\le B\), and finitely many evaluation inputs be deterministic, with \(d^{-1}h_b^{\mathsf T}h_c\) converging to a specified finite Gram matrix and positive diagonal. State required empirical coordinate moments, delocalization, and nondegeneracy. For exact constants start with a single \(h\) satisfying \(\|h\|_2^2/d=q_h>0\). Use the calibration
\[
 f_b=d^{-1}a^{\mathsf T}y(h_b),\qquad
 \mathcal L=\frac1B\sum_b\frac12(f_b-\ell_b)^2,
 \qquad a_i\stackrel{\mathrm{iid}}\sim N(0,1),
 \tag{7}
\]
with independent frozen \(a\), deterministic bounded labels, and at least one nonzero label. Train \(U,A,B,C\) simultaneously; do not differentiate the tie-breaking marks. Derive any non-cancellation needed for a positive lower bound. Also give formulas parameterized by the size and law of a general upstream signal \(p_b=\nabla_{y(h_b)}\mathcal L\), explaining how loss averaging, input reuse, training/evaluation overlap, and a loss multiplied by a width/granularity power alter the rates. A zero loss or a gradient orthogonal to an expert's features is not excluded by architecture alone.

With \(G_P=\nabla_P\mathcal L\), SGD updates \(P^+=P-\eta_PG_P\). Bias-corrected Adam starts at \(M_P=V_P=0\), has fixed \(0\le\rho_1<1\), \(0<\rho_2<1\), and at step \(j\) executes
\[
 M_P^+=\rho_1M_P+(1-\rho_1)G_P,\quad
 V_P^+=\rho_2V_P+(1-\rho_2)G_P^{\odot2},\quad
 P^+=P-\eta_P\frac{M_P^+/(1-\rho_1^{j+1})}
 {\sqrt{V_P^+/(1-\rho_2^{j+1})}+\varepsilon_P(d,g)}.
 \tag{8}
\]
The main target is the first executed step, for which the quotient is \(G_P/(|G_P|+\varepsilon_P)\). There is no weight decay, clipping, balancing loss, or additional gradient rescaling; at zero epsilon use \(0/0=0\). Separate fixed positive raw epsilon, epsilon proportional to a derived block's gradient scale, and zero/negligible epsilon. Adam need not cancel a routing-weight factor when it is below epsilon. Unselected experts have zero first-step gradients for a single token but may be selected by other batch tokens.

**Observables and finite differences.** Use \(|v|_d^2=d^{-1}\|v\|_2^2\) and \(\langle u,v\rangle_d=d^{-1}u^{\mathsf T}v\). Thus the main initialization observable \(\mathbb E|y|_d^2\) is a per-coordinate second moment; also report the unnormalized \(\mathbb E\|y\|_2^2=d\mathbb E|y|_d^2\) and the RMS \((\mathbb E|y|_d^2)^{1/2}\). For \(P\in\{U,A,B,C\}\), let
\[
 \Delta_Py=y(\theta\text{ with only }P\text{ replaced by }P^+)-y(\theta),\qquad
 \Delta y=y(\theta^+)-y(\theta).
 \tag{9}
\]
Within a group all experts' matrices are replaced together; also report an individual selected expert's own change and its weighted contribution. Distinguish (9) from \(D_Py[\Delta P]\), the derivative on the old selected branch. Report their squared RMS and mean/coherent versus centered contributions. A \(\Theta(1)\) update requires explicit deterministic positive lower and finite upper constants, independent of \(d,g\), on the stated nondegenerate class; state any conditioning. “Maximal” also requires stable intermediate coordinates and tight logit changes: the largest nonsingular rate power need not be identifiable from a bounded or saturating output alone.

**Built shares, defined as a response question.** Consider a use of an initialization matrix \(P^0\) on an input \(\chi\): the uses \(A_e^0h\), \(B_e^0h\) and \(U^0h\) on the token input, and \(C_e^0z_e\) on the expert hidden feature. The built part of \(\chi\)'s change is the part produced by gradients that passed backward through \(P^0\)'s own transpose; it is the part on which \(P^0\) can act coherently, rather than as on an independent vector. It is not the routing exposure \(k/N\), not a parameter-count fraction, and not automatically an orthogonal energy fraction. To make the source attribution unambiguous at the first step, compute the full backward pass once. Compute a counterfactual pass in which, **for every batch token**, the vector this use sends backward into its input (\(A_e^{0\mathsf T}(\cdot)\), \(B_e^{0\mathsf T}(\cdot)\), \(U^{0\mathsf T}(\cdot)\), or \(C_e^{0\mathsf T}(w_e(h_b)p_b)\) at \(z_e(h_b)\)) is replaced by zero, retaining the original forward values, upstream signals \(p\), selected sets, and every other backward source. Apply the same optimizer to each resulting gradient array. Let \(\chi^+\) and \(\chi^{+,[-P]}\) be the resulting inputs of the use at a specified training token, and define
\[
 \Delta\chi=\chi^+-\chi,\qquad
 B_P^{\rm ret}=\chi^+-\chi^{+,[-P]},\qquad
 b_P(d,g)=\frac{(\mathbb E\,|B_P^{\rm ret}|^2)^{1/2}}
 {(\mathbb E\,|\Delta\chi|^2)^{1/2}},
 \tag{10}
\]
with \(|\cdot|^2\) the squared norm divided by the input's dimension (\(d\) for \(h\), \(m\) for \(z_e\)). For an expert use, take \(e\) uniformly from the selected set at that token, or give the properly conditioned exchangeable version. Report zero denominators explicitly. The ratio (10) is a counterfactual response size and need not be at most one in a cancellation regime. For infinitesimal SGD also give the additive, tagged-backward-path version of (10). Adam's normalization is nonlinear in sums of backward sources; do not infer its response share by multiplying a total update by a gradient share.

With frozen \(h\), only the use \(C_e^0z_e\) has a moving input. Every gradient reaching \(A_e,B_e\) passes through \(C_e^{0\mathsf T}\), so there \(B_C^{\rm ret}=\Delta z_e\) and \(b_C=1\) whenever \(\Delta z_e\ne0\); the content of the frozen case is the returned action \(C_e^0\Delta z_e\). The uses reading \(h\) need a learned input: \(h=Vx\), with \(V\in\mathbb R^{d\times d}\), independent \(V_{ij}^0\sim N(0,v_V/d)\), fixed deterministic \(x\) of normalized nonzero squared norm, and specified raw rate \(\eta_V\). Now each use's source competes with the other experts' and the router's sources when updating \(V\). Treat \(\eta_V\) as an explicit parameter and include its maximal stable choice if proved. This extension makes any claimed universal built-share formula across upstream architectures testable.

Derive the joint \((d,g)\) orders of each \(b_P\), of the first-order return \(P^0D\chi[\Delta\theta]\) split into its built and remaining parts, and of the actual propagated finite change, before and after routing. State for which uses, and on which joint rays, the coherent action on the built part can exceed the action on the remainder (this depends on fan-in versus fan-out along the ray). Determine whether an independent remainder can actually be justified: removing a backward edge need not remove all dependence on \(P^0\) through the loss, router, or other experts. An operator-norm bound on a dependent part is not an attained response law. If (10) and a different useful coherent projection have different scales, state both definitions and results.

## Take as given (quote with their full scope)

> **Weighted second-moment identity.** For square-integrable vector values \(X_e\) and a sigma-field \(\mathcal C\) with measurable weights \(w_e\), put \(\mu_e=\mathbb E[X_e\mid\mathcal C]\) and \(\xi_e=X_e-\mu_e\). Then
> \[
> \mathbb E[|\sum_e w_eX_e|_d^2\mid\mathcal C]
> =|\sum_e w_e\mu_e|_d^2+
>   \sum_{e,f}w_ew_f\mathbb E[\langle\xi_e,\xi_f\rangle_d\mid\mathcal C].
> \]
> Conditional centering and pairwise zero cross moments remove the off-diagonal sum, giving the diagonal sum \(\sum_e w_e^2\mathbb E[|\xi_e|_d^2\mid\mathcal C]\). No independence of the selected scores is required by this identity, but every conditional cross-moment assertion must be justified. For exactly \(k\) positive normalized weights, \(1/k\le\sum_e w_e^2\le1\). Exchangeability alone does not remove cross moments, and training under a common loss can create a coherent mean and off-diagonal contributions.

> **Independent linear readout identity at initialization.** Conditional on \(z_e\), if \(C_e\) has independent centered entries of variance \(v_C/m\), then each coordinate of \(C_ez_e\) is centered with conditional second moment \((v_C/m)\|z_e\|_2^2\). Independently initialized experts with deterministic input and an independent router have independent output matrices. This statement does not claim that \(C_e\) is independent of its trained input change or its gradient, or that expert changes remain centered.

**Earlier proved results (quote, do not re-derive).** The following were proved and independently checked. They are general tools and obstructions, not answers for (2): applying them requires verifying every hypothesis for this model.

> **Quantitative chaos for a certified averaged-feedback program (bounded smooth form).** Condition on an exogenous environment \(\mathcal E\): all data and labels, shared initial parameters, router marks and tie-breaking randomness. Let expert private seeds \(Z_1,\ldots,Z_N\) be conditionally independent. Suppose the entire executed fixed-horizon training program, including every shared gradient and every tested routed observable, compiles into finitely many ordered summary nodes
> \[
> h_\ell=\sum_ep_{\ell e}f_{\ell e}(Z_e,h_{<\ell}),\qquad
> p_{\ell e}\ \mathcal E\text{-measurable},\quad p_{\ell e}\ge0,\quad \sum_ep_{\ell e}\le1,\quad p_{\ell e}\le C/k,
> \]
> where, on a convex domain containing the actual and comparison histories, each \(f_{\ell e}\) and each private observable \(A_e=\Phi_e(Z_e,h)\) is bounded, Lipschitz and \(C^{1,1}\) in the shared history, with dimension-free constants including Hilbert–Schmidt derivative bounds (uniform \(L^4\) seed envelopes may replace boundedness). The coefficients are compilation coefficients, not necessarily the executed gates: on a certified selected set \(S\) one may take \(p_{\ell e}=\mathbf 1_{\{e\in S\}}/k\) and put \(kw_e\) inside \(f_{\ell e}\). Let \(\bar h_\ell=\sum_ep_{\ell e}\mathbb Ef_{\ell e}(Z_e,\bar h_{<\ell})\) and \(\bar A_e=\Phi_e(Z_e,\bar h)\). Then, with constants given by explicit finite recurrences in the bounds: \(\|h_\ell-\bar h_\ell\|_{L^2},\|h_\ell-\bar h_\ell\|_{L^4}=O(k^{-1/2})\); any fixed subcollection of distinct experts' observables is within Wasserstein-2 distance \(O(k^{-1/2})\) of the independent comparison particles; exact and comparison means differ by \(O(1/k)\); distinct experts' centered observables (values and separately compiled own changes, in any combination) have absolute cross-covariance \(O(1/k)\); and \(\sqrt k(h-\bar h)\) has covariance \(\Omega=(I-\mathsf J)^{-1}K(I-\mathsf J)^{-*}\) up to \(O(k^{-1/2})\), with a Gaussian characteristic-function error \(O(k^{-1/2})\). Here \(\mathsf J_{\ell j}=\sum_ep_{\ell e}\mathbb ED_jf_{\ell e}(Z_e,\bar h_{<\ell})\) (strictly lower triangular) and \(K_{\ell u}=k\sum_ep_{\ell e}p_{ue}\mathbb E[\zeta_{\ell e}\otimes\zeta_{ue}]\), with \(\zeta_{\ell e}\) the centered node terms at \(\bar h\). The theorem gives no positive lower bound on any noise term. Transfers through exceptional events (for example selection instability) add terms not included in these rates.

> **Obstructions (same answer).** Take \(n=N=k\) scalar experts \(\theta_i^0\) iid \(N(0,1)\), routed value \(Y=n^{-1}\sum_i\theta_i\), loss \(Y^2/2\), and optimizer input \(n\nabla_{\theta_i}\). (a) Normalized sign descent with rate \(\eta\) gives every expert the same own change \(-\eta\operatorname{sign}(\sqrt nY_0)\): an order-one common field, so the routed change has the RMS of a single change, and the empirical expert law has a random limit. (b) Normalized SGD with unit first step makes \(Y_1=0\) exactly, while distinct experts acquire covariance \(-1/n\). The own changes are perfectly correlated although their absolute pair covariance is \(O(1/n)\), so the routed own-change variance is \(O(1/n)\), not the \(O(1/n^2)\) a diagonal-only calculation predicts. Absolute \(O(1/k)\) cross-covariance therefore certifies neither an iid variance constant nor uncorrelated changes. (c) With fixed batch, horizon and \(k\), the comparison errors do not vanish: there is generally no chaos limit for selected members, no expert-count CLT, and no automatic positive noise constant (a \(k=2\) example keeps covariance \(-1/2\) after one unit SGD step). A width limit at fixed \(k\) can give a finite interacting system, which must be proved as such.

> **Smooth/flip decomposition for top-k selection (fixed expert count).** For scores \(s\), a score change \(u\), \(A=\operatorname{top}_k(s)\), \(B=\operatorname{top}_k(s+u)\), and routed sums \(R_A(s,F)=\sum_ew_e^A(s)F_e\) of expert values \(F\), the change splits exactly as \(\Delta y=H+J\) with \(H=R_A(s+u,F')-R_A(s,F)\) (old selected set) and \(J=R_B(s+u,F')-R_A(s+u,F')\), and \(J=0\) when \(A=B\). Without cutoff ties, \(B\ne A\) exactly when some \(i\in A\), \(j\notin A\) have \(u_j-u_i>s_i-s_j\); hence a flip forces \(G(s)\le\operatorname{osc}(u)\le2\|u\|_\infty\), where \(G(s)=s_{(k)}-s_{(k+1)}\), and \(\Pr(\text{flip})\le\Pr(G(s)\le2r)+\Pr(\|u\|_\infty>r)\) for every \(r>0\). Also \(\mathbb E\|J\|_d^2=\Pr(\text{flip})\,\mathbb E[\|J\|_d^2\mid\text{flip}]\). For \(E\) iid \(N(0,\sigma^2)\) scores, \(c_Ex/\sigma\le\Pr(G(s)\le x)\le\min\{1,E(E-1)x/(2\sqrt\pi\sigma)\}\) for \(0<x\le\sigma\), with \(c_E\) decaying geometrically in \(E\). These constants degenerate as \(E\) grows; an \(N\)-uniform boundary-mass estimate is part of Target 3, not given.

Do not import any other trained independence assumption to decide the update question.

## Targets, in priority order

1. **Resolve the combination factor with exact finite-size constants and a growing-population limit.** Starting from (1)–(5), compute \(\mathbb E|E_e|_d^2\) and \(\mathbb E|y|_d^2\), including the exact SwiGLU Gaussian moment and the selected-score dependence. A one-dimensional Gaussian integral is an explicit constant when its parameters are specified. Let \(Q_k=\sum_{e\in S}s_e^2/(\sum_{e\in S}s_e)^2\). Give finite-\(N,k\) integral formulas or explicit two-sided constants for \(\mathbb E Q_k\), and the limit of \(k\mathbb E Q_k\) for \(N/k=4\) under the reference Gaussian logits. Express it through the upper-quarter score law and prove the expectation convergence, rather than replacing dependent selected order statistics by iid draws without justification. Decide between readings (i) and (ii) for initialization values, reporting the second-moment factor and the RMS ratio separately. Include nonzero conditional expert means and correlated expert outputs as explicit boundary cases. Evaluate (3)'s routed and full outputs separately. This initialization result is the foundation, not the final theorem.

2. **Complete one-step maximal-update theorem for every group.** Under (7)–(9), derive the gradient and actual output-change orders, their leading constants or explicit limiting expectations, and the \((d,g)\) learning-rate exponents for \(U,A,B,C\), under SGD and each Adam epsilon regime. Give the answer jointly in \((d,g)\), including \(m=11d/(8g)\), not a width-only rule with \(g\) treated as a constant. State which simultaneous choices keep all intermediate coordinates stable and give attained order-one layer changes for each isolated group, and whether the simultaneous update retains that order. If the desired choices are incompatible, prove the incompatibility and give the sharp feasible replacement. Derive the shared-loss coherent part of expert changes and its cross-expert covariance for this model, and from them each group's combination factor, deciding between readings (i) and (ii) or giving the crossover; initialization independence is not a license to apply \(Q_k\) to the updates. Use the quoted chaos certificate only after verifying its hypotheses here (SiLU and Gaussian inputs are unbounded, the selected set is not certified stable, and the raw-gradient optimizer input differs from the certificate's \(k\)-scaled input), or compute the laws directly; do not re-prove the general certificate. For fixed \(g\), \(k\) is fixed and the quoted fixed-\(k\) obstruction applies: give the finite interacting width limit instead. Compare one expert's unweighted own change, its weighted contribution, and the sum over selected experts. Account for nonlinear SwiGLU finite-step terms and products of simultaneously changed matrices. A Jacobian calculation must be accompanied by a proved remainder bound or the actual finite-update limiting law. Repeat the exponent conclusions for (3) with its constants and separate shared-expert response.

3. **Router sensitivity, selection changes, and score hypotheses.** Derive the fixed-selected-set derivative of the normalized sigmoid weights and the full router gradient, including subtraction of the weighted expert mean by the denominator. Separate a common score displacement, relative-score changes, sigmoid saturation, and small score spread; a denominator of order \(k\) alone does not establish a router response lower bound. Quantify the actual finite-step contribution of top-k turnover at the rates in Target 2, through the quoted smooth/flip decomposition. A uniform positive gap between the kth and (k+1)st scores must be proved or replaced by a distributional boundary-mass estimate that remains valid as \(N\) grows (the quoted fixed-\(E\) Gaussian gap constants do not); with \(N=8g\) and \(k=2g\) growing, the number of experts near the cutoff grows, so give the flip fraction and the flip term's RMS jointly in \((d,g)\). Analyze ties and finite-precision ties separately from continuous initialization. Sigmoid has positive values, but no uniform positive floor on all logits: give explicit assumptions or probability/moment estimates for selected mass, score ratios, and the needed derivatives. Decide which properties follow for Gaussian scores with fixed variance, which require width/granularity-dependent control, and what happens for vanishing spread, diverging variance, large negative shifts, selection-only biases, and \(k=1\). Supply explicit counterexamples when uniform factors or learning-rate rules fail.

4. **Joint built-share and propagated-response theorem.** Determine each use's built share (10) jointly in \((d,g)\) and the returned action of \(P^0\) on its input change: the use \(C_e^0z_e\) first for frozen input, then all four uses for the learned \(V\) input with an explicit rate range. Retain contributions from both expert up matrices, the shared input update, and the router backward path. Give the additive infinitesimal SGD decomposition and the exact one-step Adam counterfactual response; do not assume linearity of a normalized optimizer. Identify any changes of regime in the joint cone, with explicit bounds uniform on each accepted region. Decide whether a single monomial built share suffices, a maximum/minimum of powers is needed, or a universal rule is false. Compare an attained law with a worst-case spectral envelope and derive conditions that turn an envelope into a lower bound. Give explicit examples achieving the claimed regimes and counterexamples to extrapolating separate-axis scalings to simultaneous growth. A statement that the total input change has a certain size, without the returned component and its dependence on \(P^0\), does not settle this target.

5. **Assemble the full theorem and its boundary.** End with one theorem returning initialization energy, each group's first-step finite change, maximal stable raw learning rates, routing conditions, and each use's built share and returned response, on a substantive nondegenerate class with actual sigmoid top-k routing and a common trained loss. State all joint limits and finite-size two-sided constants, including dependence on batch size, Gram matrix, score distribution, initialization prefactors, rate prefactors, labels, and effective Adam epsilon. Prove at least one admissible nonempty class, rather than assuming all desired update covariances and non-cancellation as premises. If some targets are false or open, isolate them precisely and still assemble the strongest completed theorem. Fixed finite \(g\) is not a large-expert-population limit, and \(g\asymp d\) is not a wide-expert limit.

Go further if possible: generalize the selection fraction, score map, granularity law or input architecture, extend to finitely many recomputed steps with proved dependence control, or harden/refute a proposed uniform theorem with explicit counterexamples. Keep an unproved finite-step extension distinct from the requested completed one-step theorem.

## Required output format

- Start with a **PROVED / OPEN / REFUTED** table for the initialization combination factor, each parameter group's one-step rule, router turnover, joint built share, and the positive-score contrast.
- Give an explicit exponent table for \(U,A,B,C\): initialization variance and standard deviation, coordinate-gradient RMS, raw learning rate, old-branch derivative RMS, and actual finite-change RMS, with separate \(d\) and \(g\) powers and separate SGD/Adam epsilon regimes. Include individual selected expert and aggregate quantities. List any incompatible desiderata.
- Supply full proofs, explicit constants or finite recurrences/integrals defining them, exact conditioning fields, and architecture-compatible counterexamples for every refutation. State whether convergence is almost sure, in probability, in law, or in expectation, and prove the moment control needed for any second-moment conclusion.
- Finish with **What an engine may use**: state the justified second-moment and RMS combination rules, the coherent/noise split for trained changes, joint initialization and learning-rate rules, and the built-share/returned-action rules with their verified conditions. Mark upper bounds as upper bounds and list every unresolved obligation; do not export trained decorrelation, uniform sigmoid floors, selection stability, or separate-axis products as established facts.
