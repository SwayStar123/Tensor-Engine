I need a complete maximal-update scaling theorem for the fixed-rank decay gate in Kimi Delta Attention (KDA), contrasted with the scalar-per-head decay gate in Gated DeltaNet (GDN). The unresolved issue is whether a map from a growing width to a fixed bottleneck should have weight standard deviation proportional to the inverse square root of its fan-in, or the inverse fan-in output-layer initialization associated with textbook maximal-update parameterization (muP). A dimension count, an initialization calculation, or a statement about a gate logit alone is not the end goal: decide which parameterizations give order-one changes of the executed recurrent layer after training.

Give the complete result with full proofs. All definitions and permitted givens are below. Label each mathematical statement **PROVED**, **OPEN**, or **REFUTED**. A refutation must include an explicit counterexample and the strongest useful replacement you can prove. State every normalization and constant dependency. The intended result is suitable for subsequent formalization in Lean 4 + Mathlib.

## Setting

**Widths, inputs, and time.** Let the model width be \(d=Hp\), where the head dimension \(p=d_k=d_v\) is fixed and the number of heads \(H=d/p\) grows. The decay rank \(r\), convolution length \(K=4\), sequence length \(T\), batch size \(B\), depth, and number \(J\) of optimization steps are fixed. Position is indexed by \(\tau\in\{1,\ldots,T\}\), head by \(a\in\{1,\ldots,H\}\), and optimization step by \(j\). Do not confuse \(T\) with training time. The generalized KDA family has arbitrary fixed \(r\); two concrete instances below have \((p,r)=(16,8)\) and \(r=p\).

For the primary theorem use frozen deterministic input sequences \(x_{b,\tau}^{(d)}\in\mathbb R^d\), with their finite Gram matrices \(d^{-1}\langle x_{b,\tau},x_{c,\nu}\rangle\) converging to a specified matrix \(Q\). Require positive diagonal entries and state whatever additional Gram nondegeneracy and coordinate-moment bounds the proof needs. A substantively stronger theorem should allow these inputs to be outputs of finitely many trained wide layers; supply their equations and scaling if claiming that extension. Frozen inputs and a learned input stream are different scopes.

Write \(\sigma(z)=(1+e^{-z})^{-1}\), \(\phi(z)=z\sigma(z)\), and define the causal depthwise convolution of a head-channel sequence by
\[
 (\mathcal C_c z)_{\tau,a,i}=\sum_{\ell=0}^{K-1}c_{a,i,\ell}z_{\tau-\ell,a,i},
 \qquad z_{\nu,a,i}=0\quad(\nu\le0).
\]
For \(z\in\mathbb R^p\), let
\[
 \mathcal N_2(z)=z/\max\{\|z\|_2,\epsilon_q\},\qquad
 \mathcal R(z)=z/\sqrt{p^{-1}\|z\|_2^2+\epsilon_R}.
\]
Here \(\epsilon_q=10^{-12}\); \(\epsilon_R>0\) is the working dtype's machine epsilon (\(2^{-23}\) for float32). These are parameter-free normalizations, applied separately to each head. Analyze the exact-real formulas with these fixed constants; state separately what changes when either regularization is removed. There is no rotary transformation in this mixer.

**Common executed mixer.** The bias-free projections \(W_Q,W_K,W_V\in\mathbb R^{Hp\times d}\) are equivalently stacks of \(H\) matrices in \(\mathbb R^{p\times d}\). With independent convolution taps \(c^Q,c^K,c^V\), define
\[
 q_\tau=\mathcal N_2\bigl(\phi(\mathcal C_{c^Q}(W_Qx)_\tau)\bigr),\quad
 k_\tau=\mathcal N_2\bigl(\phi(\mathcal C_{c^K}(W_Kx)_\tau)\bigr),\quad
 v_\tau=\phi(\mathcal C_{c^V}(W_Vx)_\tau),\quad
 \beta_{\tau,a}=\sigma((W_\beta x_\tau)_a),
\]
where \(W_\beta\in\mathbb R^{H\times d}\). Normalization acts on the last, size-\(p\), axis. For a decay vector \(\alpha_{\tau,a}\in\mathbb R^p\), the zero-initialized state and its raw read are
\[
 S_{0,a}=0\in\mathbb R^{p\times p},\qquad
 S_{\tau,a}=(I_p-\beta_{\tau,a}k_{\tau,a}k_{\tau,a}^{\mathsf T})
                  \operatorname{Diag}(\alpha_{\tau,a})S_{\tau-1,a}
             +\beta_{\tau,a}k_{\tau,a}v_{\tau,a}^{\mathsf T},\qquad
 o_{\tau,a}=S_{\tau,a}^{\mathsf T}q_{\tau,a}.
 \tag{1}
\]
Thus decay is applied **before** erasure; these operations generally do not commute for channel-wise decay. The executed layer output is
\[
 Y_\tau=W_O\operatorname{concat}_{a=1}^H
       \left[\sigma((W_Gx_\tau)_a)\odot\mathcal R(o_{\tau,a})\right]\in\mathbb R^d,
 \qquad W_G\in\mathbb R^{Hp\times d},\quad W_O\in\mathbb R^{d\times Hp}.
 \tag{2}
\]
The output gate in (2) has \(p\) entries per head. The write strength \(\beta\) has one entry per head. A surrounding pre-normalized residual block, when considered, applies a learned RMS normalization to its input and returns input plus \(Y\); do not replace the head-wise normalization in (2) by that input normalization.

**Decay and its two KDA instances.** Put
\[
 D(z)=\exp(-5\sigma(z)),\qquad
 D'(z)=-5D(z)\sigma(z)(1-\sigma(z)),\qquad e^{-5}<D(z)<1.
 \tag{3}
\]
The finite-precision retention guard uses \(D_\delta(z)=\min\{D(z),1-\delta\}\), with \(\delta=2^{-24}\) in float32; in lower precision the cap is rounded downward to a representable value whose float32 conversion is at most \(1-\delta\). The main mathematical question concerns (3); also report the guarded version's additional flat region and derivative at the cap. Do not use a positive lower bound on \(|D'|\) on all of \(\mathbb R\).

Let \(W_\downarrow\in\mathbb R^{r\times d}\), \(W_\uparrow\in\mathbb R^{Hp\times r}\), and \(b_\tau=W_\downarrow x_\tau\). The first concrete KDA instance has \(p=16,r=8\), a channel bias \(c_{a,i}\), and a per-head multiplier \(A_a\):
\[
 z_{\tau,a,i}=A_a\bigl((W_\uparrow b_\tau)_{a,i}+c_{a,i}\bigr),\qquad
 \alpha_{\tau,a,i}=D(z_{\tau,a,i}),\qquad c_{a,i}\stackrel{\mathrm{iid}}\sim N(0,1),\quad A_a=1\text{ initially}.
 \tag{4}
\]
Equation (4) multiplies by \(A_a\) itself, not by \(e^{A_a}\). The second instance has fixed \(p\), \(r=p\), and
\[
 z_{\tau,a,i}=(W_\uparrow b_\tau)_{a,i}+c_{a,i},\qquad
 \alpha_{\tau,a,i}=D(z_{\tau,a,i}),\qquad c_{a,i}=-4\text{ initially}.
 \tag{5}
\]
There is no nonlinearity between \(W_\downarrow\) and \(W_\uparrow\). In the contrasting GDN instance replace (4) or (5) by
\[
 z_{\tau,a}=(W_\alpha x_\tau)_a+c_a,\qquad
 W_\alpha\in\mathbb R^{H\times d},\quad c_a=-4\text{ initially},\qquad
 \alpha_{\tau,a}=D(z_{\tau,a})\mathbf1_p.
 \tag{6}
\]
Everything in (1)–(2), including erasure, is otherwise the same.

**Initialization and the scale convention.** The first KDA instance initializes the entries of each \(W_Q,W_K,W_V\) as independent \(N(0,1/d)\), and the convolution taps as independent \(N(0,1/K)\). The second uses the same Gaussian convolution taps and ordinary bias-free linear layers for the projections. An ordinary linear map of fan-in \(n\) has entries independent uniform on \([-n^{-1/2},n^{-1/2}]\), hence variance \(1/(3n)\), at construction. This convention applies to the constructed bottleneck maps, scalar decay map, write/output gates, and output projection wherever an ordinary linear map was specified. These constructor laws are a reference, not an asserted muP solution.

For a clean Gaussian limit theorem, use independent Gaussian entries with variance \(c_P/\operatorname{fan\!in}(P)\) for the non-decay maps, where every \(c_P>0\) is fixed, and Gaussian taps of variance \(1/K\); state which conclusions extend to the uniform constructor laws. In the gate parameter families to be classified, write
\[
 \operatorname{Var}(W_{\downarrow,ij}^0)=v_\downarrow d^{-a_\downarrow},\quad
 \operatorname{Var}(W_{\uparrow,ij}^0)=v_\uparrow r^{-1}d^{-a_\uparrow},\quad
 \operatorname{Var}(W_{\alpha,ij}^0)=v_\alpha d^{-a_\alpha},\qquad
 \eta_P=\bar\eta_Pd^{-b_P},
 \tag{7}
\]
with fixed positive \(v_P,\bar\eta_P\). In this classification take gate entries independent centered Gaussian with the displayed variances, independent of other initial sources; extension to other laws must be stated separately. The variables in (7) are the matrices that multiply \(x\) in the displayed forward equations: there is no hidden learning-rate conversion from standardized seeds. Report **variance exponents**, **standard-deviation exponents**, and raw-matrix learning-rate exponents separately. Allow classification up to the gauge \((W_\downarrow,W_\uparrow)\mapsto(\lambda_dW_\downarrow,\lambda_d^{-1}W_\uparrow)\), but track its different consequences for SGD and Adam and for epsilon. State a representative normalization when claiming uniqueness.

**Loss and executed updates.** Architecture alone does not fix a nonzero update or an SGD exponent. The primary calibration uses an independent frozen \(a\in\mathbb R^d\) with iid \(N(0,1)\) entries,
\[
 f_{b,\tau}=d^{-1}a^{\mathsf T}Y_{b,\tau},\qquad
 \mathcal L=\frac1{BT}\sum_{b,\tau}\frac12(f_{b,\tau}-\ell_{b,\tau})^2,
 \tag{8}
\]
where labels are deterministic, uniformly bounded, and at least one is nonzero. This last requirement alone is not a non-cancellation theorem. First train only \(W_\downarrow,W_\uparrow\), or only \(W_\alpha\), freezing all other parameters, including \(c,A\). At every training step recompute the forward and backward passes from (1)–(8). Then treat the extension in which \(c,A\) and other mixer matrices also train with explicitly stated rates. Any different loss/readout normalization must be translated to (8); a free upstream-gradient power must appear as an explicit parameter of any general formula.

For each parameter block \(P\), let \(G_P^j=\nabla_P\mathcal L(\theta^j)\). SGD is \(P^{j+1}=P^j-\eta_PG_P^j\). Bias-corrected Adam, entrywise with zero initial moment states, is
\[
 M_P^{j+1}=\rho_1M_P^j+(1-\rho_1)G_P^j,\quad
 V_P^{j+1}=\rho_2V_P^j+(1-\rho_2)(G_P^j)^{\odot2},\quad
 P^{j+1}=P^j-\eta_P\frac{M_P^{j+1}/(1-\rho_1^{j+1})}
 {\sqrt{V_P^{j+1}/(1-\rho_2^{j+1})}+\varepsilon_P(d)}.
 \tag{9}
\]
Fix \(0\le\rho_1<1\), \(0<\rho_2<1\); there is no weight decay, clipping, or extra gradient averaging. Use \(0/0=0\) at zero epsilon. Treat fixed positive raw epsilon, epsilon proportional to the derived coordinate-gradient scale, and zero/negligible epsilon separately. In particular the first Adam step is \(-\eta_PG_P^0/(|G_P^0|+\varepsilon_P)\); cancellation of gradient magnitude is conditional on epsilon's scale.

**What “order-one, and no faster” means.** For a family of vector observables define
\[
 \|Z\|_{\rm rms}^2=\frac1{BT\,\dim(Z_{b,\tau})}
                  \sum_{b,\tau}\mathbb E\|Z_{b,\tau}\|_2^2,
 \tag{10}
\]
flattening heads and channels in raw reads \(o\), normalized reads \(\mathcal R(o)\), decay/logit arrays, and \(Y\). For block \(P\), the isolated actual increment at step \(j\) is
\[
 \Delta_P Z^j=Z(\theta^j\text{ with only }P\text{ replaced by }P^{j+1})-Z(\theta^j).
 \tag{11}
\]
Use (11) for the decay-mediated effect: q/k/v, write strength, and non-decay maps are held fixed. Also give simultaneous increments and \(Z(\theta^j)-Z(\theta^0)\), retaining interaction terms. An attained \(\Theta(1)\) statement means explicit deterministic \(0<c\le C<\infty\), independent of \(d\), bounding the squared RMS above and below on the specified nondegenerate class and step range. State whether such bounds are unconditional, conditional, or in probability; random positive coefficients alone do not give a uniform deterministic lower bound.

Bounded decay and fixed \(T\) can cap output changes even when logit increments diverge. Consequently “no faster” must also require tight preactivation increments and a nontrivial finite training limit, and identify the largest admissible learning-rate powers in that sense. Separate infinitesimal response, actual finite steps, saturation-limited order-one jumps, and maximal feature learning. Since \(S_0=0\), the first position's raw read has no decay dependence: lower bounds must concern specified later positions or their average, under \(T\ge2\) and a proved survival condition. Normalization can erase radial changes; nonzero logit sensitivity alone is insufficient for (2).

## Take as given (established standard results; quote, do not re-prove)

> **Tensor Programs master theorem, within its admissible scope.** For a fixed finite admissible tensor program with growing vector dimensions in fixed positive ratios, independent appropriately normalized Gaussian matrix sources, convergent input empirical laws with the required moments, and permitted coordinate functions, normalized empirical averages of admissible test functions converge to expectations under the recursively specified limiting coordinate law. Matrix reuse and transposed uses must be handled by the theorem's corresponding conditioning/correction rules, rather than by fresh independent matrices. With an admissible finite unrolling of forward, backward, and update operations, the theorem applies to that unrolling. Expectation convergence additionally requires the stated integrability or uniform-integrability hypotheses. This does not assert a CLT, a positive response lower bound, applicability to an arbitrary discontinuous optimizer, or applicability when a dimension stays fixed. A fixed-rank bottleneck and its retained random variables need a conditional or extended argument whose hypotheses must be checked.

> **Basic maximal-update conventions.** For independent centered matrix entries of variance \(s^2\) and an independent deterministic input \(x\), each coordinate of \(Wx\) has second moment \(s^2\|x\|_2^2\). Thus an order-one coordinate input with fan-in \(n\) ordinarily has order-one linear output under weight standard deviation \(n^{-1/2}\). For the usual fixed-depth fully connected muP family in its nondegenerate feature-learning regime, growing-to-growing hidden matrices use standard deviation of order \(n^{-1/2}\), whereas a conventional finite readout can use standard deviation of order \(n^{-1}\), with compatible parameter-dependent learning rates and loss normalization. These prescriptions depend on parameter coordinates and optimizer. They do not establish that every internal map with finitely many output coordinates is a terminal readout, or determine the scaling of a finite bottleneck subsequently broadcast to a growing number of channels.

> **A fixed bottleneck can leave the empirical law random (proved earlier).** Let \(Z\sim N(0,1)\) and, independently, \(W_i\) iid \(N(0,1)\), \(i\le N\), and \(y_i=W_iZ\). Then \(\mathbb E(N^{-1}\sum_iy_i^2-Z^2)^2=6/N\) on a coupling with the same \(Z\) for all \(N\), so \(N^{-1}\sum_iy_i^2\to Z^2\) in probability and not to a constant; the surviving empirical law of the \(y_i\) is the random measure \(N(0,Z^2)\). This is an obstruction to a deterministic law of large numbers through a fixed-dimensional cut, not a theorem about KDA.

No earlier problem's conclusion about KDA, or about the initialization or learning-rate scaling of finite bottlenecks, is supplied as a given.

## Targets, in priority order

1. **One complete classification and end-goal theorem.** Determine all admissible exponent tuples in (7), for SGD and each Adam epsilon regime, that give stable forward coordinates and attained \(\Theta(1)\) decay-mediated changes of the raw reads and the layer outputs, for the calibration (8). Give separate results for each block's isolated update, the simultaneous gate update, one step, and every prescribed fixed number \(j\le J\) of recomputed steps. State necessary nondegeneracy conditions and prove a substantive nonempty class satisfying them; do not assume “the update has the desired order” as a hypothesis. If an unconditional fixed-time lower bound fails at some step, exhibit the cancellation and give a correctly quantified replacement. Include GDN's \(W_\alpha\) in the same table. State which constructor laws already satisfy the claimed initialization and which require rescaling. A table of upper bounds, or a theorem for a linearized toy gate alone, is not completion.

2. **Decide the two readings by an actual infinite-width update law.** Reading (a) treats \(b=W_\downarrow x\) as a fixed-size cut retaining order-one random coordinates, initialized with \(\operatorname{sd}(W_\downarrow)\asymp d^{-1/2}\), whose trained change may be order one. Reading (b) applies the usual output-layer rule to this internal map, \(\operatorname{sd}(W_\downarrow)\asymp d^{-1}\). In (7) these correspond to \(a_\downarrow=1\) and \(2\), respectively, not to those same powers of the variance and standard deviation simultaneously. Compare both with \(\operatorname{sd}(W_\uparrow)\asymp r^{-1/2}\), and also with any necessary compensating up-map scaling. Derive a joint weak/empirical limit for the bottleneck, logits, recurrent states, reads, gradients, and one executed update. Retain shared finite-dimensional bottleneck randomness; heads need not be independent unconditionally. Explain exactly where a Tensor Programs compilation is valid, where a finite-dimensional conditioning argument is needed, and why the answer is not obtained by declaring the fixed cut an ordinary output layer. If both readings can work under different desiderata or gauges, give their precise limits and distinguish initialization degeneracy, lazy behavior, feature learning, and first-step activation of a vanishing branch. Continue the resulting recursion through fixed \(J\), with moment control sufficient for (10).

3. **Bounded decay, its derivative, and the full delta recurrence.** Quantify \(D'\)'s scale under every proposed initialization and update, including width-dependent negative/positive saturation, the bias \(-4\), the random bias and multiplier in (4), and the finite-precision cap. Give explicit moment or small-ball conditions yielding nonzero aggregate response without an impossible global derivative floor. Propagate the decay perturbation through (1) in its stated multiplication order, then through head RMS normalization, the output sigmoid gate, and \(W_O\). Decide whether erasure changes the width exponents, only constants, or can destroy the lower bound. Compare with the explicitly defined non-erasing recurrence \(S_\tau=\operatorname{Diag}(\alpha_\tau)S_{\tau-1}+\beta_\tau k_\tau v_\tau^{\mathsf T}\). Include counterexamples from annihilated memory, \(T=1\), saturation, normalization, and backward/forward cancellation where applicable. Prove, rather than presume, any decorrelation used after broadcasting a fixed-rank variable across heads.

4. **Sharpness, changes of scope, and a usable final certificate.** Prove sharpness against faster and slower rate powers under a clearly stated nonsaturation/stable-logit criterion. Explain which results survive other nondegenerate losses, a different upstream-gradient scale, training \(c,A\), simultaneous q/k/v/output updates, and a learned wide input stream. Give formulas for genuine mixed update terms; do not use an infinitesimal Taylor expansion as an equality for a maximal finite step. Where universality is impossible, give explicit architecture-compatible counterexamples and an exact sufficient replacement class. End with one assembled theorem, not a list of potential lemmas.

Go further if possible: generalize to growing rank, unequal fixed key/value dimensions, or longer horizons with explicit stability constants; harden the theorem's hypotheses or refute an overbroad conclusion with an explicit example.

## Required output format

- Begin with a **PROVED / OPEN / REFUTED** status table for the main classification, readings (a) and (b), GDN comparison, one-step limit, and fixed-step extension. Separate mathematical proofs from conjectures or numerical evidence.
- State the final theorem with all quantifiers, initialization distributions, parameter coordinates, optimizer/epsilon regimes, loss normalization, admissible widths and times, explicit exponents, and explicit constants or finite recurrences for them. Supply full proofs and explicit counterexamples for every claimed refutation.
- Include a table of \(\operatorname{Var}(P^0)\), \(\operatorname{sd}(P^0)\), \(\eta_P\), gradient RMS, bottleneck-change RMS, logit-change RMS, raw-read-change RMS, and layer-output-change RMS for each gate matrix. Distinguish small prefactors from width exponents and conditional bounds from averaged bounds. Audit the maximal-update desideratum that every trained layer's output changes by \(\Theta(1)\) per step, rather than only the final bounded gate.
- Finish with **What an engine may use**: list the initialization and learning-rate rules actually justified, their finite-cut and saturation conditions, what must be checked about input/backward laws and Adam epsilon, and which lower bounds or finite-step conclusions remain open. An upper envelope must not be exported as an attained scaling law.
