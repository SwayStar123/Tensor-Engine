# The Hidden Width of Deep ResNets: Tight Error Bounds and Phase Diagram
arXiv 2509.10167v2 · Lénaïc Chizat · source: references/papers/hidden_width/main.tex (`\input`s `shortcuts.tex` (macros only) and `tikz-phase-diagram-2LP.tex`, the phase-diagram figure)

Anchor convention: `[m:N]` = line N of `main.tex`; `[t:N]` = line N of `tikz-phase-diagram-2LP.tex`. Commented-out (`%`) text is not transcribed; figures are cited through their captions.

## 1. Scope and setting

- Model: ResNets of depth $L$, embedding (stream) dimension $D$, hidden width $M$ units per layer; training by gradient descent (GD) from random initialization, after a fixed number of steps $k$ [m:214-245]. Embedding and unembedding are fixed [m:214 footnote, m:492].
- Part 1: generic blocks, $D$-dependence hidden in constants [m:161]; part 2: two-layer-perceptron (2LP) blocks with explicit $D$ [m:175].
- Optimizer: GD only. The paper says the technique "would apply to any update rule that is a Lipschitz function of the sample gradients such as GD, SGD, clip SGD, Adam" (Adam: when batch-gradient variance is lower bounded), without doing it [m:249].
- In Transformers, $M$ is the MLP feedforward width or the number of attention heads [m:123, m:233]; $d_k$ is treated as constant [m:233].
- Proved: convergence theorems 1-3 (§5). Informal: the phase diagram [m:527].

## 2. Notation and definitions

- **Generic ResNet** [m:215-219], $\alpha>0$ a scaling factor, $\phi:\mathbb R^D\times\mathbb R^p\to\mathbb R^D$ one unit:
$$\hat h^0=x,\qquad\hat h^\ell=\hat h^{\ell-1}+\frac{\alpha}{LM}\sum_{i=1}^M\phi(\hat h^{\ell-1},z^{i,\ell}),\quad\ell\in[1{:}L].$$
  Here $\alpha$ is the paper's scale factor, not a depth exponent.
- **GD** [m:243-245]: $\hat Z^{j,\ell}_0\sim\mu_0$ iid, $\hat Z^{j,\ell}_{k+1}=\hat Z^{j,\ell}_k-\frac{LM\eta}{\alpha^2}\nabla_{z^{j,\ell}}\hat{\mathcal L}(\theta_k)$. The factor $ML/\alpha^2$ is called the appropriate LR scaling as long as $\alpha=\Omega(1)$ [m:248].
- **Neural Mean ODE** (the $L\to\infty$ limit) [m:279-291]: $\partial_sh_Z(s,x)=\alpha\,\mathbb E[\phi(h_Z(s,x),Z(s))]$, $s\in[0,1]$; $Z_0(s)=\xi\sim\mu_0$; $Z_{k+1}=Z_k-\frac{\eta}{\alpha^2}\nabla\mathcal L(Z_k)$. Backward ODE [m:298].
- **RMS norm** [m:478]: $\|x\|_{\rm RMS}=D^{-1/2}\|x\|_2$, $\langle x,y\rangle_{\rm RMS}=x^\top y/D$.
- **2LP ResNet** [m:485-490], $u^{j,\ell},v^{j,\ell}\in\mathbb R^D$:
$$\hat h^0=W_{\rm in}x,\quad\hat h^\ell=\hat h^{\ell-1}+\frac1{LM}\sum_{j=1}^Mv^{j,\ell}\rho\big(\langle u^{j,\ell},\hat h^{\ell-1}\rangle_{\rm RMS}\big),\quad\hat f=\frac1DW_{\rm out}^\top\hat h^L.$$
- **Init** [m:494, m:499-500]: entries iid, mean 0, variances $\sigma_u^2$, $\sigma_v^2$.
- **2LP LRs** [m:505-506]: $\hat U_{k+1}=\hat U_k-\eta_uLMD\,\nabla_u\hat{\mathcal L}$, $\hat V_{k+1}=\hat V_k-\eta_vLMD\,\nabla_v\hat{\mathcal L}$.
- **Residual scale**: "the product of the branch multiplier with the initialization scale of the block's output layer" [m:177], i.e. $\sigma_v/(ML)$ [t:55], [m:583].
- **Normalized backward pass** $\hat b^\ell=D\,(\partial\mathcal L_i/\partial h^\ell)$ [m:512], recursion [m:514].
- **Regimes**: MLU = "maximal local (feature) updates": the change of a preactivation due to its own weights' update, $\delta_t\hat P=\langle\partial_t\hat U,\hat h\rangle_{\rm RMS}$, is $\Theta(1)$ [m:549, m:569]. Lazy ODE: the limit is linearly parameterized [m:109, m:415].

## 3. Assumptions

- **Assumption A** (generic, `ass:regularity`) [m:327-334]: $\phi$ is $B$-Lipschitz with $B$-Lipschitz differential, $\|\phi(0,0)\|\le B$; losses have $B$-Lipschitz derivative with $\|\nabla{\rm loss}_i(0)\|\le B$; $\max_i\|x_i\|\le B$. 2LP blocks do not satisfy it [m:336, m:475].
- **Assumption B** (lazy, `ass:lazy-regularity`) [m:441-448]: A, plus $\phi$ twice differentiable with $B$-Lipschitz $D_{1,2}\phi$, and $\mathbb E\,\phi(x,Z_0)=\mathbb E\,D_1\phi(x,Z_0)=0$.
- Init $\mu_0$ subgaussian with variance proxy $\sigma_0^2\le B$ (theorems 1, 2) [m:354, m:460].
- **Assumption C** (2LP, `ass:high-dim`) [m:644-653]: $\rho$ smooth ($|\rho(0)|,\|\rho'\|_\infty,\|\rho''\|_\infty$ bounded); $\|W_{\rm in}x_i\|_{\rm RMS}\le B$; $g_i(x)=-W_{\rm out}\nabla{\rm loss}_i(D^{-1}W_{\rm out}^\top x)$ bounded at 0 and Lipschitz in RMS norm; **MLU regime** $\sigma_u,\sigma_v\le B\sqrt D$ and $\eta_u,\eta_v\le B$ (written with $\wedge$, see 9a); clipping functions ${\rm cl}_u,{\rm cl}_b$ $B$-Lipschitz, zero at 0, ${\rm cl}_u$ bounded.
- Clipping acts on $Q=\langle V,b\rangle_{\rm RMS}$; vanilla GD has ${\rm cl}={\rm id}$, which the theorem allows for ${\rm cl}_b$ but not ${\rm cl}_u$ [m:627, m:635, m:640].
- Constants depend on $B$ and: theorems 1, 2, on $D$ and $k\eta$ [m:356, m:461]; theorem 3, on $k$, not $D$ [m:669].

## 4. Rules / parameterization tables

### 4.1 Generic ResNet (fixed $D$)

| Quantity | Value | Anchor |
|---|---|---|
| Branch factor | $\alpha/(LM)$ on the sum of $M$ units | [m:217] |
| Unit init | $\mu_0$, iid, $L,M$-independent, subgaussian | [m:244, m:354] |
| LR (every block parameter) | $LM\eta/\alpha^2$ | [m:245] |
| MLU regime | $\alpha=\Theta(1)$ (residual scale $\Theta_D(1/(LM))$) | [m:107, m:354] |
| Lazy ODE regime | $1\ll\alpha\ll\sqrt{LM}$ (there the theorem 2 bound vanishes) | [m:170, m:469] |
| $\alpha=\Theta(\sqrt{LM})$ | linearization expected, limit differs: first forward pass is an SDE (not proved) | [m:469] |

### 4.2 2LP ResNet (branch factor $1/(LM)$, explicit $D$)

| Quantity | Value | Anchor |
|---|---|---|
| $\sigma_{\rm in}=\|W_{\rm in}x\|_{\rm RMS}$ | $\Theta(1)$ | [m:539] |
| $\sigma_u$ (std) | $\Theta(\sqrt D)$ | [m:539] |
| $\sigma_v$ (std) | $O(\sqrt{LM})$ (signal propagation); critical MLU $\Theta(\sqrt D)$ | [m:539, m:579, m:603] |
| $\|W_{\rm out}\nabla{\rm loss}\|_{\rm RMS}$ | $\Theta(1)$ | [m:540] |
| Largest stable LRs | $\eta_v=\Theta(1)$, $\eta_u=\Theta(\min\{1,D/\sigma_v^2\})$ (factors in $\eta LMD$) | [m:565] |

Attention blocks (same phase diagram) [m:605-609]: $W_K,W_Q,W_V$ (role of $U$) "entrywise variance $\Theta_{d_k}(1/\sqrt D)$"; $W_O$ (role of $V$) "entrywise variance $O_{d_k}(\sqrt D)$", with the explicit $1/(ML)$ branch scale (see 9a).

### 4.3 Phase diagram in the residual scale $\sigma_v/(ML)$ [t:36-55, m:567-572]

Stated for $D=O(LM)$ [m:579, m:599].

| Residual scale | Regime | Local updates | LRs |
|---|---|---|---|
| $o(\sqrt D/(LM))$ | subcritical MLU; same dynamics as $\sigma_v=0$ | $\Theta(1)$ | $\eta_u,\eta_v=\Theta(1)$ |
| $\Theta(\sqrt D/(LM))$ | critical MLU (MLU and maximal feature diversity) | $\Theta(1)$ | $\eta_u,\eta_v=\Theta(1)$ |
| between | lazy ODE ($\sigma_v\gg\sqrt D$) | vanish as $\sqrt D/\sigma_v$ | $\eta_u=\Theta(D/\sigma_v^2)$, $\eta_v=\Theta(1)$ |
| $\Theta(1/\sqrt{LM})$ | "lazy SDE" (single point) | | |
| above | explosion | | |

Anchors: bands and ticks [t:36-52], subcritical/critical [m:579, m:687-701], MLU/lazy [m:568-569].

### 4.4 Not specified

No rule for Adam (LR or $\epsilon$), weight decay, batch size, duration scaling beyond fixed $k$, embedding or unembedding training, biases, norms, or weight tying. The LR rules are for plain GD.

## 5. Theorems, lemmas, propositions

All are stated with proofs (generic: [m:734-956]; 2LP: [m:959-1445]; concentration tools [m:1456-1536]).

- **Theorem 1** (`thm:main`, MLU) [m:353-361]: Assumption A, $\alpha=1$, subgaussian $\mu_0$. With $\Delta^Z_k,\Delta^h_k,\Delta^b_k$ the max distances (parameters, forward, backward) to $M\times L$ coupled copies of the limit [m:344-348], for every $k$, with probability $\ge1-\delta$, if the right side is below $c_2$:
$$\max_{k'\le k}\{\Delta^Z_{k'},\Delta^h_{k'},\Delta^b_{k'}\}\le c_1\Big(\frac1L+\frac{\sigma_0(1+\sqrt{\log(kn/\delta)})}{\sqrt{LM}}\Big),$$
  $c_1,c_2$ depending only on $B,D,k\eta$. $\sigma_0=0$ gives the Neural ODE with no sampling error [m:367].
- **Theorem 2** (`thm:main-lazy`) [m:459-466]: Assumption B, $\alpha\ge1$. Distances to the *tangent* Mean ODE ($\zeta=\alpha(Z-Z_0)$, drift linear in $\zeta$ at frozen $Z_0$ [m:418-434]):
$$\max_{k'\le k}\{\Delta^\zeta_{k'},\Delta^{\underline h}_{k'},\Delta^{\underline b}_{k'}\}\le c_1\Big(\frac1\alpha+\frac1L+\frac{\alpha\sigma_0(1+\sqrt{\log(kn/\delta)})}{\sqrt{LM}}\Big).$$
  Parameter updates are $\Theta(1/\alpha)$, forward-pass changes $\Theta(1)$ [m:469].
- **Theorem 3** (`claim:D-dependence`, 2LP) [m:666-676]: Assumption C; $\mu_0^u,\mu_0^v$ subgaussian with variance proxies $\le B\sqrt D$ (see 9a); $\max\{D,\log L\}\le BM$; ${\rm cl}_b$ bounded. For $\delta>e^{-M}$, with probability $\ge1-\delta$:
$$\max_{k'\le k}\{\Delta^U_{k'},\Delta^V_{k'},\Delta^h_{k'},\Delta^b_{k'}\}\le c_1\Big(\frac1L+\frac{\sqrt D+\log(n/\delta)}{\sqrt{LM}}\Big),$$
  if the right side is below $c_2$,
  $\Delta^U,\Delta^V$ = max over layers of the mean-square-over-units RMS distance [m:660], $\Delta^h,\Delta^b$ in RMS norm. Without bounded ${\rm cl}_b$: needs $\max\{D,\log L\}\le B\sqrt M$, $\delta>e^{-\sqrt M}$ [m:675]. Replacing $D=O(M)$ by $D=O(LM)$ is left open [m:681]; outside the regime errors may compound exponentially in depth, and in-expectation bounds are believed impossible [m:682].
- `lem:scalar-vector-expectation` (decorrelation) [m:965-981]: if $\mathbb E[X_iX_j]=0$ for $i\ne j$ and $\mathbb EX_i^2\le\sigma^2$, then $\|\mathbb E[XY]\|_{\rm RMS}\le\sigma D^{-1/2}\mathbb E^{1/2}Y^2$.
- Mean ODE regularity and tails: `lem:propagation-regularity` [m:760-765], `lem:propagation-subgaussianity` [m:785-786], `thm:phase-diagram-D` (dimension-free stability for 2LP) [m:1006-1014], `lem:subgaussian-bis` [m:1069-1077], `lem:Lipschitz-bis` [m:1117-1122].
- Subcritical MLU ($\sigma_v=o(\sqrt D)$): the dynamics are within $c_1\sigma_v/\sqrt D$ of the $\sigma_v=0$ ones [m:686-699], so units sharing $U_0$ stay one feature [m:701].
- Parallel or sequential block types (MLP, attention) average in the Mean ODE, with weight $\frac12$ each for two [m:309-318].
- Euler/Monte-Carlo lemmas: `lem:SA` [m:801-828], `lem:SA-relaxed` [m:1168-1203].

## 6. Derivation logic / heuristics

- The forward and backward passes are an "Euler/Monte-Carlo" scheme for the Mean ODE with $ML$ samples; at init the units are independent, and propagation of chaos keeps this through training [m:376-382]. Only the product $LM$ enters the sampling error ("effective width") [m:366].
- Phase diagram (informal, one input, continuous time) [m:530-569]:
  - $\delta_t\hat P=-\eta_u\rho'\hat Q\|\hat h\|^2_{\rm RMS}$, and $\mathbb E^{1/2}|\hat Q_t|^2=\Theta(\sqrt{\sigma_v^2/D+t^2\eta_v^2})$, so the local update is $\Theta\big(\eta_u\sqrt{\sigma_v^2/D+t^2\eta_v^2}\big)$ [m:549-553].
  - Loss decay $\partial_t\mathcal L=\Theta(\eta_u(\sigma_v^2/D+t^2\eta_v^2)+\eta_v)$; requiring $O(1)$ gives $\eta_u=O(D/\sigma_v^2)$, $\eta_v=O(1)$, $\eta_u\eta_v^2=O(1)$ [m:557-564].
- Operator-norm heuristic (upper bounds, tightness assumed): $\|V_0\|_{\rm RMS\to RMS}=\Theta(\sigma_vML/\sqrt D)$ when $D=O(ML)$, so stability of the output derivative forces $\|\delta_t\hat A_0\|_{\rm RMS}=O(\sqrt D/\sigma_v)$ (local feature update) [m:583-603].
- Relation to depth/width scalings: the criteria of `yang2023tensor`, `bordelon2023depthwise` single out $\Theta_{M,D}(1/\sqrt L)$, which is lazy ODE; CompleteP is $\Theta(1/(L\sqrt D))$ under $M=\Theta(D)$; the mean-field Neural ODE literature has $\Theta_D(1/(ML))$; $O(\sqrt D/(LM))$ is stated to unify them for general shapes, "necessary and sufficient" for MLU when $D=O(LM)$ [m:199, m:177]. In width, $\mu$P corresponds here to a backward pass with entrywise scale $1/D$ [m:197].

## 7. Empirical claims

- Setting [m:395]: $n=10$ pairs with $\mathcal N(0,1)$ entries, $D=10$, square loss, $\rho=\tanh$; "all weights initialized with $\mathcal N(0,\sqrt D)$ entries and the LRs are $(\eta_u,\eta_v)=(D,D)$"; limit proxy $M=L=10^3$.
- Output error after $k=100$ GD steps against $a/L+b/\sqrt{ML}$ with $a=0.15$, $b=0.22$ fitted by hand, 10 repetitions (`fig:experiment1`) [m:151, m:392]. Parameter displacement is $\Theta(1)$ [m:392].
- $D$ sweep (`fig:experiment-D`, $k=10,20,30$) [m:706, m:726]: 2100 ResNets, $M,L\in\{1..200\}$, $D\in\{1..100\}$, against $a_k/L+b_k\sqrt{D/(LM)}$ with least-squares $a_k,b_k$; agreement when $D/(LM)=O(1)$.
- "All our predicted rates and phase diagrams are tight" in $L,M,D$ and the residual scale, "in basic settings" [m:185].

## 8. Reference code

https://github.com/lchizat/2025-hidden-width-deep-resnet/ [m:185 footnote] (not fetched).

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies

1. **VERIFIED, $\wedge$ and $\vee$ are swapped.** $\wedge$ is used where a maximum is meant [m:647, m:650, m:667, m:879-881, m:1036, m:1071-1104, m:1269-1297] and $\vee$ where a minimum is meant [m:691, m:901, m:927, m:955], while the clipping example $-1\vee(x\wedge1)$ uses the standard convention [m:640]. Read literally, Assumption C bounds only the smaller of $\sigma_u,\sigma_v$, of $\eta_u,\eta_v$ and of $|\rho(0)|,\|\rho'\|_\infty,\|\rho''\|_\infty$, admitting $\sigma_v\gg\sqrt D$ (lazy).
2. **VERIFIED, theorem 3's variance-proxy hypothesis excludes the critical scaling.** [m:667] asks $\bar\sigma^2\le B\sqrt D$; a variance proxy is at least the variance, so $\sigma^2\le B\sqrt D$, contradicting $\sigma_u=\Theta(\sqrt D)$ [m:539] and critical $\sigma_v=\Theta(\sqrt D)$. The proof lemmas use $\bar\sigma_0\le B\sqrt D$ on the $\psi_2$ *norm* [m:1069, m:1117]: $\bar\sigma\le B\sqrt D$ is meant.
3. **VERIFIED, attention init states a std as a variance** [m:607-608]. With no $1/D$ in the score, entrywise std $s$ for $W_Q$ gives $W_Qx$ entries of size $s\sqrt D$, so $\Theta(1)$ needs std $1/\sqrt D$ (variance $1/D$), not variance $1/\sqrt D$. Likewise $W_O$, in the role of $v$ (std $\le\sqrt D$), allows variance $O(D)$; the stated $O(\sqrt D)$ covers only subcritical scales.
4. **VERIFIED, signs.** (a) The limit GD [m:303], and the lazy one [m:433], subtract $\mathcal U=-D_2\phi^\top b$ (ascent); the finite one adds it [m:265], as does the proof [m:885]. (b) $b$ is $+D\,\partial\mathcal L/\partial h$ at [m:512] but $b^L=-W_{\rm out}\nabla{\rm loss}$ at [m:514, m:649], while the updates [m:520-521, m:627-628] subtract, which is descent only for the first convention. (c) The $t\eta_v\rho\|b\|^2$ term of $\hat Q_t$ [m:551] has the opposite sign to the dynamics [m:533]. Scalings unaffected.
5. **VERIFIED, the displayed implication [m:562-563] is false as written.** From $|\partial_t\mathcal L(\theta_0)|=O(1)$ the condition $\eta_u\eta_v^2=O(1)$ does not follow: at $t=0$ [m:558] is $\Theta(\eta_u\sigma_v^2/D+\eta_v)$, which $\sigma_v=0,\eta_v=1,\eta_u=D$ satisfies. The sentence's own premise, $O(1)$ decay over bounded $t>0$ [m:560], does give it.
6. **VERIFIED, typos.** The figure caption says "initialization scale $\sigma_u$" [m:579] for an axis in $\sigma_v$ [t:55]. The backward bound [m:1058] has $\Delta V_k,\sigma_v$ where [m:1056-1057] involve $U_k,U_0$, hence $\Delta U_k,\sigma_u$. The definition of $\hat b^\ell$ [m:512] writes $D(\partial\mathcal L_i/\partial h^\ell)^\top\nabla{\rm loss}_i$, applying the loss gradient twice (§2 gives the meant form). The per-weight updates drop the $1/n$ of the mean loss [m:520-521, m:627-628], kept in [m:1033].
7. **SUSPECTED, the experimental init and LR notation** [m:395]. "$\mathcal N(0,\sqrt D)$" must mean std $\sqrt D$ to match [m:539]. LRs $(D,D)$ equal the critical $\eta_u=\eta_v=1$ if the LR factor meant is $LM\eta$ [m:245], but are $D$ times too large for the $LMD\eta$ of [m:505-506]. Which was used, decisive for the $D$ sweep, is not stated [m:706].
8. **SUSPECTED, "necessary" is overstated.** "Necessary and sufficient ... when $D=O(LM)$" [m:199] rests on the informal section [m:527]; theorem 3 proves only convergence at those scales, under $D=O(M)$ and clipping [m:178, m:667], not that local updates are $\Theta(1)$ (or vanish above them).
9. **SUSPECTED, missing hypothesis.** `lem:SA-relaxed` [m:1198-1203] does not state $D\le ML$, which the concentration lemma it invokes assumes [m:1504, m:1232]; theorem 3's $D\le BM$ covers its use.

### 9b. Against our files

No file of ours cited this paper before this one. The translation below is our computation.

**Translation to engine variables.** Write the 2LP block as $h\mathrel{+}=a\,W_2\rho(W_1h)$ with $W_1=U/D$ (std $D^{-1/2}$, fan-in $D$) and $aW_2=V/(LM)$. The critical scale is $a\cdot{\rm std}(W_2)=\sqrt D/(LM)$. With $M\propto D$ and $W_2$ at fan-in std $M^{-1/2}$, a multiplier $a=L^{-\alpha_{\rm e}}$ means $\sigma_v\propto\sqrt D\,L^{1-\alpha_{\rm e}}$: $\alpha_{\rm e}=1$ is critical MLU, $\tfrac12<\alpha_{\rm e}<1$ lazy ODE, $\alpha_{\rm e}=\tfrac12$ the lazy SDE point. With $W_2$ instead at std $\sqrt D/M$ (same $a$; $D=O(LM)$ and $\sigma_v=\sqrt D L^{1-\alpha_{\rm e}}=O(\sqrt{LM})$), the paper's stable GD LRs [m:565] become ${\rm lr}_{W_1}\propto(M/D)L^{2\alpha_{\rm e}-1}$, ${\rm lr}_{W_2}\propto(D/M)L^{2\alpha_{\rm e}-1}$.

- **Depth exponent.** `CLAUDE.md:23` allows $\alpha\in[\frac12,1]$; at $M\propto D$ this paper calls every $\alpha_{\rm e}<1$ lazy in *local* updates [m:568], agreeing with CompleteP (`tests/references.py:78-81`, $\alpha=1$ multiplier $L^{-1}$). `docs/findings.md:649-650` (engine: $\alpha=1$ from non-laziness given coherent own updates, $\frac12$ if stated incoherent) agrees in its default branch; the incoherent $\frac12$ is lazy by this paper.
- **Depth-μP.** `docs/papers/tp6.md:84` (branch $a/\sqrt L$, SGD LR $\eta$) is the lazy-SDE point, with the same LR.
- **SGD LR in depth.** $L^{2\alpha_{\rm e}-1}$ is the rule of `docs/papers/depthwise.md:62`. The paper gives no Adam rule, so CompleteP's ${\rm lr}\propto L^{\alpha-1}$ and $\epsilon$ (`tests/references.py:65-69`) are neither confirmed nor contradicted.
- **Hidden width ≠ stream width.** For $D\le M$ the critical $W_2$ std at $a=L^{-1}$ is $\sqrt D/M$, not the fan-in $M^{-1/2}$. `tensor_engine/solve.py:6979-6980` states the largest stable init of such a crossed fan as $\min({\rm fan\_in}^{-1/2},{\rm fan\_out}^{1/2}/{\rm fan\_in})$, the same $\sqrt D/M$; for $D>M$ it caps the stored std at $M^{-1/2}$, below $\sqrt D/M$, so a width-free $a=L^{-1}$ is then subcritical by 4.3. `tensor_engine/model_zoo/models.py:44,52` has a separate `ffn` axis on which this can be derived; under SGD with a free branch scale the engine derives these branch and LR rules and, with $M\propto D$, the inits (`tests/references.py` `HIDDEN_WIDTH`, `tests/test_depth.py`). On a ray ($D\le M$ both growing) the engine derives the critical $\sigma_u=\sigma_v=\sqrt D$ itself (`tests/test_depth.py::test_hidden_width_critical_init_on_a_ray`); on two free axes a monomial cannot hold the joint min, so it keeps the per-axis product (stated, `per-axis product kept`, `solve._crossed_fans`): $\sigma_u,\sigma_v=\Theta(1)$, $\sqrt D$ below critical, and pinning the paper's init there is refused as unstable at fixed $M$.
- **CompleteP with $M$ alone growing.** $a=L^{-1}$ with $W_2$ at fan-in std is lazy by 4.3 (above critical by $\sqrt{M/D}$); they agree only for $M\propto D$, the case the paper attributes to CompleteP [m:177].
- **Not expressible / not provided by the engine.** Finite-size error rates $O(1/L+\sqrt{D/(LM)})$ and a regime phase diagram: the engine returns coefficients (`CLAUDE.md`, "The engine's job ends at coefficients"), so these are reference facts, not checkable rules.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`hidden_width/main.tex`:

```tex
\hat h^{\ell}_\theta(x) &= \hat h^{\ell-1}_\theta(x) +\frac{1}{LM} \sum_{j=1}^M v^{j,\ell} \rho\big(\ipD{u^{j,\ell}}{ \hat h^{\ell-1}_\theta(x)} \big),\quad \ell\in [1:L] \\ \hat f_\theta(x)&= \frac1D W_\tout^\top \hat h^L_\theta(x) % [m:488]
\hat U^{j,\ell}_{k+1} &= \hat U^{j,\ell}_k - \eta_{u} LMD\nabla_{u^{j,\ell}} \hat \Ll(\theta_k)\\ \hat V^{j,\ell}_{k+1} &= \hat V^{j,\ell}_k - \eta_{v} LMD \nabla_{v^{j,\ell}} \hat \Ll(\theta_k) % [m:505]
\item We require $ \sigma_\tin \coloneqq \Vert W_\tin x\Vert_\RMS = \Theta(1)$, $\sigma_u=\Theta(\sqrt{D})$ and $\sigma_v=O(\sqrt{LM})$. This ensures proper signal propagation at initialization $\E^{1/2} \Vert \hat h^{\ell}_0\Vert_\RMS^2=\Theta(1)$ for $\ell\in [0:L]$ and feature\footnote{Let us recall that for ResNets with 2LP blocks, the \emph{features} of input $x$ are the $L\times M$ scalars $\rho(\hat P^{j,\ell}(x))$, and not the vectors $\hat h^\ell(x)$ of length $D$, which are linear projections of the features.} diversity at initialization $\E^{1/2}\vert \hat P^{j,\ell}_0\vert^2 =\Theta(1)$ for $\ell\in [1:L]$, $j\in [1:M]$. % [m:539]
We call such LRs ``stable''. Clearly, the largest stable LRs with balanced contributions are given by $\eta_v=\Theta(1)$ and $\eta_u=\Theta(\min\{1, D/\sigma_v^2\})$. % [m:565]
\item (Maximal Local Update (MLU) regime) If instead $\sigma_v=O(\sqrt{D})$, then the maximal stable LRs are $\eta_u,\eta_v=\Theta(1)$ and we have loss decay and local feature updates in $\Theta(1)$. % [m:569]
This recovers informally the critical scaling $\sigma_v=\Theta(\sqrt{D})$ beyond which the local feature updates must asymptotically vanish to maintain stability. % [m:603]
```
