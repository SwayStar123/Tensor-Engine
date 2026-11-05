# Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization
arXiv 2503.12645v2 · Dmitry Kovalev · source: references/papers/scg_trust_region/main.tex (the only `\documentclass` file; it `\input`s `cmd.tex`, `alg.tex`, `alg_decay.tex`, `alg_hess.tex`, `alg_muon_osgdm.tex` and `proof_{tr,str,tr_decay,str_decay,hess_nonconvex,hess_convex,D}.tex`)

Anchor convention: `[main:N]` = `main.tex:N`; `[alg:N]`, `[alg_decay:N]`, `[alg_hess:N]`, `[alg_muon_osgdm:N]`, `[proof_str:N]`, ... = the `\input` file of that name; `[cmd:N]` = `cmd.tex:N`. Lines starting with `%` are not part of the paper. Numbers are not in the TeX; counters are global (`\newtheorem` without a shared parent, [cmd:4-10]), so in order of appearance Theorem 1..8 = `thm:tr_nonconvex, str_nonconvex, tr_decay, str_decay, hess_nonconvex, hess_convex, tr_D, str_D` (same for corollaries; Corollary 2 = `cor:str_nonconvex`, the one 2603.21191 cites). Assumptions are `aequation` blocks (A1..A6 in file order, [cmd:17-20]): `eq:variance` A1, `eq:L` A2, `eq:norm` A3, `eq:star_cvx` A4, `eq:H` A5, `eq:D` A6.

Derived vs stated:

| item | status |
|---|---|
| Theorems 1-8 and the lemmas behind them | proved in the appendix (statements in expectation where `\E` appears) |
| Corollaries 1-8 | "$\cO$" parameter choices, proofs omitted for 3-8 as "simple" [main:371, 452, 641] |
| Trust-region = orthogonalised gradient (spectral norm) | stated as verifiable ("one can verify") [main:256], not proved |
| Normalized SGD / signSGD / Muon as special cases | stated [main:287] |
| Muon vs Orthogonal-SGDM | heuristic argument from the proof, no theorem [main:615-628] |
| Lower bounds ("cannot be improved") | cited, not proved [main:279, 322, 405] |
| No batch size, no learning-rate-vs-K schedule, no width scaling | not in the paper; $\sigma$ is a per-sample bound |

## 1. Scope and setting

- Problem: $\min_{x\in\mathcal X}F(x)=f(x)+R(x)$, $\mathcal X$ finite-dimensional with inner product, $f$ bounded below and differentiable, $R$ proper closed convex (may be $+\infty$) [main:150-153]. $F\equiv f$ ($R\equiv0$) is the unconstrained case; matrices $\mathcal X=\mathbb R^{m\times n}$ for Muon [main:183-187].
- Norm $\|\cdot\|$ on $\mathcal X$ is arbitrary (not Euclidean), dual $\|\cdot\|_*$; the Euclidean norm $\|\cdot\|_2$ is used only for the noise [main:164-167].
- Stochastic oracle $g(x;\xi)$, $\xi\sim\mathcal D$, one sample per iteration; no mini-batch parameter anywhere (`grep batch` finds only the "batching effect" remark [main:624]).
- Results: non-convex stationarity (Thm 1-2, 5), star-convex function value with weight decay (Thm 3-4, 6) or bounded domain (Thm 7-8). No experiments.

## 2. Notation and definitions

- $\|x\|_*=\sup_{\|x'\|\le1}\langle x,x'\rangle$ [main:169]. $\Delta_0=F(x_0)-\inf_xF(x)$ [main:270]. $\hat\nabla R_k\in\partial R(x_k)$. $D$: diameter of $\operatorname{dom}R$ (A6) or, in the weight-decay corollaries, $\|x_0\|\le\|x^*\|=D$ [main:373, 381].
- Orthogonalisation: $\operatorname{orth}(G)=(GG^\top)^{\dagger/2}G$ ($\dagger$ = pseudoinverse); $=UV^\top$ for square full-rank $G=U\Sigma V^\top$ [main:195-197]. Spectral norm $\|X\|_{op}=\|\sigma(X)\|_\infty$, dual nuclear $\|X\|_{nuc}=\|\sigma(X)\|_1$ [main:256].
- Momentum $\alpha\in(0,1)$ is the weight on the **new** gradient: $m_{k+1}=(1-\alpha)m_k+\alpha g(x_k;\xi_k)$ [alg:12]. Weight decay $\beta\in(0,1)$ shifts the trust-region centre to $(1-\beta)x_k$ [alg_decay:44]. $\eta>0$ is the trust-region radius (= per-step displacement bound), not a learning rate times a gradient.
- Star-convexity w.r.t. a minimiser $x^*$ (A4) [main:332-338]; $\beta$ in it is not quantified (see 9a).

## 3. Assumptions

- A1 `eq:variance` [main:157-163]: $\mathbb E_\xi g(x;\xi)=\nabla f(x)$ and $\mathbb E_\xi\|g(x;\xi)-\nabla f(x)\|_2^2\le\sigma^2$, **Euclidean norm**, for all $x\in\mathcal X$. The paper says the Euclidean norm is needed to use unbiasedness [main:173].
- A2 `eq:L` [main:168-172]: $\|\nabla f(x)-\nabla f(x')\|_*\le L\|x-x'\|$ for all $x,x'\in\mathcal X$ (smoothness in the chosen norm, measured in its dual).
- A3 `eq:norm` [main:174-179]: $\|x\|_*\le\rho\|x\|_2$ for all $x$; "always exists" by norm equivalence. No value of $\rho$ for the spectral norm is given.
- A4 `eq:star_cvx` [main:332-338]: $f(\beta x^*+(1-\beta)x)\le\beta f(x^*)+(1-\beta)f(x)$ for all $x\in\mathcal X$, $x^*$ a solution of the problem.
- A5 `eq:H` [main:415-418]: $\|(\nabla^2f(x)-\nabla^2f(x'))(x-x')\|_*\le H\|x-x'\|^2$ for all $x,x'$ (second-order smoothness).
- A6 `eq:D` [main:635-638]: $\|x-x'\|\le D$ for all $x,x'\in\operatorname{dom}R$. For $R\equiv0$ it fails; the paper proposes $R=$ indicator of $\{\|x\|\le D\}$, $D\ge\|x^*\|$ (weight clipping, `eq:reg_clip`) [main:693-701].
- Initialisation: $x_0\in\operatorname{dom}R$ everywhere; $m_0=g(x_0,\xi_0)$ in every stochastic theorem [main:294, 366, 429, 442, 652], i.e. the first gradient sample is reused at $k=0$.
- Sample independence: $\xi_i$ "i.i.d." [proof_str:132]. No bound on $L,\sigma$ in terms of width, depth or batch.

## 4. Algorithms

All four share the step "$x_{k+1}=\arg\min_{x\in\mathcal X}[\langle m_{k+1},x\rangle+R(x)]$ s.t. a norm-ball constraint".

- Deterministic trust-region (TR), `eq:tr` [main:243-247]: $x_{k+1}=\arg\min_x\mathcal A(x;x_k)$ s.t. $\|x-x_k\|\le\eta$, $\mathcal A(x;z)=f(z)+\langle\nabla f(z),x-z\rangle+R(x)$ [main:240]. Euclidean, $R\equiv0$: normalised GD [main:250]. Spectral norm, $R\equiv0$: $X_{k+1}=X_k-\eta\operatorname{orth}(G_k)$, `eq:ogd` [main:188-192, 256]; the majorisation-minimisation reading of Bernstein-Newhouse instead gives $X_{k+1}=X_k-\theta\|G_k\|_{nuc}O_k$ [main:257-260].
- Algorithm 1 (momentum), `alg` [alg:1-22]: parameters $\eta>0,\alpha\in(0,1),K$; $m_{k+1}$ as above; $x_{k+1}=\arg\min_x[\langle m_{k+1},x\rangle+R(x)]$ s.t. $\|x-x_k\|\le\eta$ [alg:17]. Reductions: Euclidean = normalised SGD with momentum; $\|\cdot\|_\infty$ = signSGD with momentum; spectral, $R\equiv0$ = Muon [main:287, 324].
- TR with weight decay, `eq:tr_decay` [main:340-344] and Algorithm 2 (weight decay), `alg:decay` [alg_decay:28, 44]: parameters add $\beta\in(0,1)$; constraint $\|x-(1-\beta)x_k\|\le\eta$. Spectral norm, $R\equiv0$ = "Muon with momentum and weight decay" [main:347, 407]. With $R\equiv0$ and unit-ball lmo $d_{k+1}=\arg\min_{\|d\|\le1}\langle m_{k+1},d\rangle$: $x_{k+1}=(1-\beta)x_k+\eta\,d_{k+1}$ (recomputed from `alg_decay:44`, not stated in the paper).
- Algorithm 3 (extrapolation), `alg:hess` [alg_hess:53-77]: parameters add $\gamma>0$; $x_0=\bar x_0$; gradient taken at $\bar x_k$: $m_{k+1}=(1-\alpha)m_k+\alpha g(\bar x_k;\xi_k)$ [alg_hess:65]; $x_{k+1}$ as in Alg 2 [alg_hess:70]; $\bar x_{k+1}=x_k+\gamma(x_{k+1}-x_k)$ [alg_hess:74] (printed `x^k`, see 9a). Theorems use $\gamma=1/\alpha$ and, in the non-convex case, $\beta=0$.
- Weight clipping (Alg 1 with $R$ = `eq:reg_clip`) [main:693-704]: for $\|\cdot\|_\infty$ it is signSGD with momentum and weight clipping, easily implemented; for the spectral norm "not easily implementable", which "justifies" weight decay in Muon [main:702-704].
- Muon vs Orthogonal-SGDM, `alg:muon` [alg_muon_osgdm:86-102]: $G_k=\nabla F(X_k)$. Muon (`eq:muon`): $X_{k+1}=X_k-\eta O_{k+1}$, $M_{k+1}=(1-\alpha)M_k+\alpha G_k$, $O_{k+1}=\operatorname{orth}(M_{k+1})$. OSGDM (`eq:osgdm`): $X_{k+1}=X_k-\eta M_{k+1}$, $M_{k+1}=(1-\alpha)M_k+\alpha O_{k+1}$, $O_{k+1}=\operatorname{orth}(G_k)$. They differ in the order of momentum and orthogonalisation [main:621].
- Relation to conditional gradient: the paper states only that the trust-region and Pethick et al.'s stochastic-conditional-gradient analyses "are closely related" and leaves the connection "for future work" [main:539]. The equivalence "trust-region with momentum and weight decay = SCG" is asserted by 2603.21191, not here (see 9b).

## 5. Theorems and corollaries

"$\mathbb E$" = expectation over the sampled $\xi_k$; $\min_k$ is inside the expectation.

- **Lemma `lem:trust_reg_prox`** [proof_tr:4-18]: for $z_+=\arg\min_{\|x-z\|\le\eta}\Psi(x)+R(x)$, $z\in\operatorname{dom}R$: $R(z)+\langle\nabla\Psi(z_+),z-z_+\rangle\ge R(z_+)+\eta\|\nabla\Psi(z_+)+\hat\nabla R\|_*$.
- **Thm 1 `thm:tr_nonconvex`** [main:265-271] (A2, $x_0\in\operatorname{dom}R$; deterministic): $\min_{k=1..K}\|\nabla f(x_k)+\hat\nabla R_k\|_*\le\frac{\Delta_0}{\eta K}+\frac{3L\eta}2$. **Cor 1** [main:272-278]: $\eta=\cO(\epsilon/L)$, $K=\cO(L\Delta_0/\epsilon^2)$.
- **Thm 2 `thm:str_nonconvex`** [main:293-305] (A1-A3, $m_0=g(x_0,\xi_0)$; Alg 1; in expectation):
  $\mathbb E\min_{k=1..K}\|\nabla f(x_k)+\hat\nabla R_k\|_*\le\frac{\Delta_0}{\eta K}+\frac{2\rho\sigma}{\alpha K}+2\sqrt\alpha\rho\sigma+\frac{7L\eta}2+\frac{2L\eta}\alpha$.
  **Cor 2** [main:306-321]: precision $\epsilon$ (a dual-gradient-norm, $[\epsilon]=$ gradient units) is reached with
  $\eta=\cO\big(\min\{\frac\epsilon L,\frac{\epsilon^3}{\rho^2\sigma^2L}\}\big)$, $\alpha=\cO\big(\min\{1,\frac{\epsilon^2}{\rho^2\sigma^2}\}\big)$,
  $K=\cO\big(\max\{\frac{\rho\sigma}\epsilon,\frac{\rho^3\sigma^3}{\epsilon^3},\frac{L\Delta_0}{\epsilon^2},\frac{L\Delta_0\rho^2\sigma^2}{\epsilon^4}\}\big)$ (`eq:str_K_nonconvex`). "Proportional to $1/\epsilon^4$", matches SGD-type bounds [main:322].
  Supporting lemmas: `lem:descent` [proof_str:4-15] $F(x_{k+1})\le F(x_k)-\eta\|\nabla f(x_{k+1})+\hat\nabla R_{k+1}\|_*+2\eta\|\nabla f(x_{k+1})-m_{k+1}\|_*+\frac32L\eta^2$; `lem:momentum` [proof_str:18-23] $\mathbb E\|m_{k+1}-\nabla f(x_k)\|_*\le(1-\alpha)^{k+1}\rho\sigma+\sqrt\alpha\rho\sigma+L\eta/\alpha$.
- **Thm 3 `thm:tr_decay`** [main:354-364] (A2, A4, $\eta\ge\beta\max\{\|x_0\|,\|x^*\|\}$ (`eq:eta_beta`); deterministic TR with decay): $F(x_K)-F(x^*)\le(1-\beta)^K(F(x_0)-F(x^*))+\frac{4L\eta^2}\beta$. **Cor 3** [main:372-379] ($\|x_0\|\le\|x^*\|=D$): $\eta=\beta D$, $\beta=\cO(\min\{1,\frac{\epsilon}{LD}\})$, $K=\tilde\cO(\max\{1,LD^2/\epsilon\})$ (printed $\epsilon/(LD)$, see 9a).
- **Thm 4 `thm:str_decay`** [main:365-370] (A1-A4, `eq:eta_beta`, $m_0=g(x_0,\xi_0)$; Alg 2; in expectation):
  $\mathbb E[F(x_K)-F(x^*)]\le(1-\beta)^K(F(x_0)-F(x^*))+2\eta\rho\sigma\big(\frac1\alpha+\frac{\sqrt\alpha}\beta\big)+\frac{4L\eta^2}\beta\big(1+\frac1\alpha\big)$.
  **Cor 4** [main:380-403] ($\|x_0\|\le\|x^*\|=D$): $\eta=\beta D$; $\alpha=\cO(\min\{1,\frac{\epsilon^2}{D^2\rho^2\sigma^2}\})$; $\beta=\cO(\min\{1,\frac\epsilon{LD^2},\frac\epsilon{D\rho\sigma},\frac{\epsilon^3}{D^3\rho^3\sigma^3},\frac{\epsilon^3}{LD^3\rho^2\sigma^2}\})$; $K=\tilde\cO(\max\{1,\frac{LD^2}\epsilon,\frac{D\rho\sigma}\epsilon,\frac{D^3\rho^3\sigma^3}{\epsilon^3},\frac{LD^3\rho^2\sigma^2}{\epsilon^3}\})$ ("proportional to $1/\epsilon^3$", improves the $1/\epsilon^{3.5}$ of Cutkosky-Mehta and Sun et al. [main:405]; last terms have a $D$-power error, 9a). Lemmas: `lem:x` [proof_tr_decay:4-18] (iterates satisfy $\beta\|x_k\|\le\eta$, $\|x_{k+1}-x_k\|\le2\eta$), `lem:momentum_decay` [proof_str_decay:4-9] (momentum lemma with $2L\eta/\alpha$).
- **Thm 5 `thm:hess_nonconvex`** [main:428-440] (A1-A3, A5, $m_0=g(x_0,\xi_0)$, $\beta=0$, $\gamma=1/\alpha$; Alg 3; in expectation): $\mathbb E\min_k\|\nabla f(x_k)+\hat\nabla R_k\|_*\le\frac{\Delta_0}{\eta K}+\frac{7L\eta}2+\frac{H\eta^2}{\alpha^2}+\frac{2\rho\sigma}{\alpha K}+2\sqrt\alpha\rho\sigma$. **Cor 5** [main:453-474]: $\eta=\cO(\min\{\frac\epsilon L,\frac{\epsilon^{1/2}}{H^{1/2}},\frac{\epsilon^{5/2}}{\rho^2\sigma^2H^{1/2}}\})$, $\alpha=\cO(\min\{1,\frac{\epsilon^2}{\rho^2\sigma^2}\})$, $\beta=0$, $K=\tilde\cO(\max\{\frac{\rho\sigma}\epsilon,\frac{\rho^3\sigma^3}{\epsilon^3},\frac{L\Delta_0}{\epsilon^2},\frac{H^{1/2}\Delta_0}{\epsilon^{3/2}},\frac{H^{1/2}\Delta_0\rho^2\sigma^2}{\epsilon^{7/2}}\})$, i.e. $1/\epsilon^{3.5}$. Lemma `lem:momentum_hess` [proof_hess_nonconvex:4-10]: momentum bound with $\frac{H\eta^2}{2\alpha^2}$.
- **Thm 6 `thm:hess_convex`** [main:441-451] (A1-A5, `eq:eta_beta`, $\gamma=1/\alpha$; in expectation): $\mathbb E[F(x_K)-F(x^*)]\le(1-\beta)^K(F(x_0)-F(x^*))+2\eta\rho\sigma(\frac1\alpha+\frac{\sqrt\alpha}\beta)+\frac{4L\eta^2}\beta+\frac{4H\eta^3}{\alpha^2\beta}$. **Cor 6** [main:475-498]: $\eta=\beta D$, $\alpha=\cO(\min\{1,\frac{\epsilon^2}{D^2\rho^2\sigma^2}\})$, $\beta=\cO(\min\{1,\frac\epsilon{LD^2},\frac{\alpha\epsilon}{D\rho\sigma},\frac{\alpha\epsilon^{1/2}}{H^{1/2}D^{3/2}}\})$, $K=\tilde\cO(\max\{1,\frac{D\rho\sigma}\epsilon,\frac{D^3\rho^3\sigma^3}{\epsilon^3},\frac{LD^2}\epsilon,\frac{H^{1/2}D^{3/2}}{\epsilon^{1/2}},\frac{H^{1/2}D^{7/2}\rho^2\sigma^2}{\epsilon^{5/2}}\})$. No major improvement over Cor 4 (same $(\rho\sigma D/\epsilon)^3$ term); only the mixed term improves [main:500-502].
- **Thm 7 `thm:tr_D`** [main:642-650] (A2, A4, A6; deterministic TR without decay): $F(x_K)-F(x^*)\le(\frac D{\eta+D})^K(F(x_0)-F(x^*))+\frac{3LD\eta}2$. **Cor 7** [main:663-669]: $\eta=\cO(\frac\epsilon{LD})$, $K=\tilde\cO(\max\{1,LD^2/\epsilon\})$.
- **Thm 8 `thm:str_D`** [main:651-662] (A1-A4, A6, $m_0=g(x_0,\xi_0)$; Alg 1; in expectation): $\mathbb E[F(x_K)-F(x^*)]\le(\frac D{\eta+D})^K(F(x_0)-F(x^*))+2\sqrt\alpha D\rho\sigma+\frac{2\eta\rho\sigma}\alpha+\frac{3LD\eta}2+\frac{2LD\eta}\alpha$ (the $\frac{3}{2}$ should be $\frac72$, 9a). **Cor 8** [main:670-690]: $\eta=\cO(\min\{\frac\epsilon{LD},\frac\epsilon{\rho\sigma},\frac{\epsilon^3}{D^2\rho^3\sigma^3},\frac{\epsilon^3}{LD^3\rho^2\sigma^2}\})$, $\alpha=\cO(\min\{1,\frac{\epsilon^2}{D^2\rho^2\sigma^2}\})$, $K=\tilde\cO(\max\{1,\frac{LD^2}\epsilon,\frac{D\rho\sigma}\epsilon,\frac{D^3\rho^3\sigma^3}{\epsilon^3},\frac{LD^4\rho^2\sigma^2}{\epsilon^3}\})$. Same complexity as Cor 4 [main:692].
- **Lemma `lem:example_L`** [main:524-529]: for $F(X)=\frac1N\sum_i\mathcal L_i(Xa_i)$, $\mathcal L_i$ with $\lambda$-Lipschitz gradient in $\|\cdot\|_2$: A2 holds in the spectral norm with $L=\lambda\frac1N\sum_i\|a_i\|_2^2$. **`lem:example_H`** [main:530-535]: $\lambda$-Lipschitz Hessians give A5 in the spectral norm with $H=\lambda\frac1N\sum_i\|a_i\|_2^3$. Proofs [main:569-613] use $\|Xa_i\|_2\le\|X\|_{op}\|a_i\|_2$. Purpose: motivate A2/A5 in the spectral norm (Frobenius would be "much less tight") [main:522].

**Momentum and stepsize as functions of $K$ and $\sigma$.** The paper gives them only as functions of $\epsilon$ (Cor 2, 4, 6, 8); it never writes $\alpha(K)$ or $\eta(K)$. Recomputed from Thm 2 (ours, not in the paper): balancing $\frac{\Delta_0}{\eta K}=\sqrt\alpha\rho\sigma=\frac{L\eta}\alpha$ gives $\alpha=\frac{(L\Delta_0)^{1/2}}{\rho\sigma\sqrt K}$, $\eta=\frac{\Delta_0^{3/4}}{L^{1/4}(\rho\sigma)^{1/2}K^{3/4}}$ and $\mathbb E\min_k\|\cdot\|_*=\cO\big((L\Delta_0)^{1/4}(\rho\sigma)^{1/2}K^{-1/4}\big)$, valid when $\alpha\le1$, i.e. $K\ge L\Delta_0/(\rho\sigma)^2$. Scalings: $\alpha\propto K^{-1/2}$, $\eta\propto K^{-3/4}$, $1-\alpha$ the EMA decay, rate $K^{-1/4}$; substituting $K=L\Delta_0\rho^2\sigma^2/\epsilon^4$ returns Cor 2's $\alpha=\epsilon^2/(\rho^2\sigma^2)$. For Thm 4 with $\eta=\beta D$ (recomputed): $\alpha\asymp\epsilon^2/(D\rho\sigma)^2$, $\beta\asymp\min\{\epsilon\alpha/(D\rho\sigma),\epsilon\alpha/(LD^2)\}$, $K\asymp\beta^{-1}\log$.

## 6. Derivation logic / heuristics

- Trust-region instead of majorisation: drop the $\frac1{2\theta}\|x-z\|^2$ term of the MM surrogate `eq:major` and constrain the step to an $\eta$-ball [main:218-247]. Muon is exactly the TR step in the spectral norm; the MM reading (Bernstein-Newhouse) would carry an extra $\|G_k\|_{nuc}$ factor [main:256-260].
- Weight decay as a shifted trust-region centre: it makes the iterates bounded ($\beta\|x_k\|\le\eta$, `lem:x`) while the shifted and original balls still intersect, so the star-convex rate survives [main:339-345]; weight clipping (bounded $\operatorname{dom}R$) is the alternative [main:634, 702].
- Momentum noise: $m_{k+1}-\nabla f(x_k)$ is a weighted sum of noise terms $\alpha(1-\alpha)^{k-i}\zeta_i$ whose variance shrinks like $\alpha$ (the "batching effect") plus a drift $L\eta/\alpha$ [proof_str:99-138].
- Convergence in the dual norm needs the Euclidean variance moved into the dual norm by $\rho$ [main:173].

## 7. Muon vs Orthogonal-SGDM and motivation example

- Claim [main:617, 621]: update `eq:muon` is preferable to `eq:osgdm`. (i) Muon's momentum accumulates the zero-mean noise $\zeta_k=\nabla f(x_k)-g(x_k,\xi_k)$ with bounded variance, so "total variance of their weighted sum is reduced" [main:624]. (ii) The TR step is applied to the momentum, giving the "orthogonalized momentum" $O_{k+1}$ rather than the "momentum of orthogonals" $M_{k+1}$ [main:626]. For OSGDM "there is no reason to believe" the $O_{k+1}$ are unbiased or that their variance reduces [main:628]. Argument by analogy with `lem:momentum`/`lem:descent`; no theorem for OSGDM.
- Empirical context cited, not produced: Orthogonal-SGDM did not beat tuned SGD with momentum [main:199]; Muon beats it and AdamW [main:199, 208]; weight decay is crucial for large-scale Muon, less so for small [main:211, 407, 704].
- Example `eq:example` [main:516-535]: lemmas `lem:example_L`, `lem:example_H` above; $L,H$ depend on $\|a_i\|_2$ and use $\|Xa_i\|_2\le\|X\|_{op}\|a_i\|_2$.
- Comparison with Pethick et al. [main:537-544]: they require $R$ to be an indicator, get $1/\epsilon^4$ with and without decay, and no $1/\epsilon^{3.5}$ [main:541-543].
- Cross-metric caveat [main:546-555]: the $1/\epsilon^3$ star-convex result is a function-gap bound and the non-convex $1/\epsilon^{3.5}$ one a gradient-norm bound; the paper says a "slight modification" of Thm 8 gives $1/\epsilon^3$ for an $\epsilon$-stationary point under A4+A6 and $F(x_k)-F(x^*)\le D\|\nabla f(x_k)+\hat\nabla R_k\|_*$, "not valid" for $R\equiv0$ [main:551-555]; this modification is not carried out.

## 8. Reference code pointers

None in the paper (no code link, no experiments).

## 9. Notes (ours, not the paper's)

### 9a. Errors / typos / inconsistencies in the paper

1. VERIFIED (dimension error). Cor 4's last $\beta$ and $K$ terms [main:390, 400] have $D^3$: substituting $\eta=\beta D$ and $\alpha=\epsilon^2/(D\rho\sigma)^2$ into Thm 4's $\frac{4L\eta^2}{\alpha\beta}=\frac{4L\beta D^2}\alpha\le\epsilon$ gives $\beta\lesssim\frac{\epsilon^3}{LD^4\rho^2\sigma^2}$, $K\sim\frac{LD^4\rho^2\sigma^2}{\epsilon^3}$ (matching Cor 8's $D^4$ [main:687], and the text's "same complexity" [main:692]). With $[f]=F$, $[x]=X$: $LD^3\rho^2\sigma^2/\epsilon^3$ has units $X^{-1}$, not dimensionless.
2. VERIFIED (typo). Cor 3 [main:376] has $\beta=\cO(\min\{1,\frac\epsilon{LD}\})$; Thm 3 with $\eta=\beta D$ gives $4LD^2\beta\le\epsilon$, so $\epsilon/(LD^2)$, which is also what $K=\tilde\cO(LD^2/\epsilon)$ [main:377] and Cor 4 [main:387] use.
3. VERIFIED (arithmetic). Thm 8 / `proof_D` end: line 47 has $\frac{7L\eta^2}2$ per step but line 56 and the theorem [main:659, proof_D:56, 67] carry $\frac{3}{2}$, losing the $2L\eta^2$ from the triangle step. Correct final term is $\frac{7LD\eta}{2}$ (order and Cor 8 unaffected). Thm 2 and Thm 5 carry the right $\frac72$.
4. VERIFIED (wrong lemma cited). `proof_hess_convex:18` applies `lem:momentum_hess`, whose constant is $\frac{H\eta^2}{2\alpha^2}$; the stated $\frac{4H\eta^3}{\alpha^2}$ per step follows only from `lem:momentum_hess_decay`'s $\frac{2H\eta^2}{\alpha^2}$ [proof_hess_convex:8] ($2\eta\cdot\frac{2H\eta^2}{\alpha^2}$).
5. VERIFIED (typo). Alg 3 and its proof write $\bar x_{k+1}=x^k+\gamma(x_{k+1}-x_k)$ [alg_hess:74] and $\nabla f(\bar x^k)$ [proof_hess_nonconvex:42]; $x_k$ is meant. `proof_hess_nonconvex:87` has a spurious extra factor $\alpha$ in front of $\nabla^2f$ (the vector is zero for $\gamma=1/\alpha$, so harmless).
6. VERIFIED (wrong references). [main:452] cites `cor:tr_decay, cor:str_decay` for Alg 3's corollaries (should be `cor:hess_*`); [main:692] cites `eq:D` for the weight-decay iterations (should be `eq:tr_decay`); [proof_hess_nonconvex:3] cites `eq:momentum_decay` as a lemma. Definition A4 [main:332-338] does not quantify $\beta$ (it is used at the weight-decay value in `proof_tr_decay:36`, so "for all $\beta\in[0,1]$" is needed); $\beta$ is also reused for weight decay.
7. VERIFIED (imprecision). [main:624] and `proof_str:132` call the noise terms "independent"; they depend on earlier noise through $x_i$, so they are martingale differences. The proof's second-moment identity only needs that, so the bound stands. $m_0=g(x_0,\xi_0)$ reuses $\xi_0$ at $k=0$; the proof separates the term by the triangle inequality, so no issue.
8. SUSPECTED. Several corollaries use $\tilde\cO$ (log factors from $(1-\beta)^K$ or $(\frac D{\eta+D})^K$) while the theorems carry no logs; Cor 3-8 proofs are "omitted due to their simplicity" [main:371, 452, 641]. Cor 2, 5, 6 and the other terms of Cor 4, 8 were recomputed from the theorems and agree.
9. SUSPECTED (scope). "Algorithm 1 with spectral norm exactly matches Muon" [main:324] holds for exact $\operatorname{orth}$ (scale-invariant, so Jordan's heavy-ball buffer vs the dampened EMA agree up to a factor that orth removes) and without Nesterov; Newton-Schulz truncation and Nesterov are outside the analysis.

### 9b. Discrepancies with our files

- `references/papers/scg_batch/main_arxiv.tex:288` (footnote) calls Kovalev's method "equivalent" to its SCG Algorithm [main_arxiv:163-172]. Kovalev states only "closely related" [main:539]. From the two update rules (ours): Alg 2 with $R\equiv0$ gives $x_{k+1}=(1-\beta)x_k+\eta_{K}d_{k+1}$ [alg_decay:44], SCG gives $(1-\beta)x_k+\beta\eta_{S}d_{k+1}$ [main_arxiv:171], so they coincide with $\eta_K=\beta\eta_S$: Kovalev's $\eta$ is the per-step displacement, SCG's $\eta$ is the ball radius ($=D$ in Cor 4, where $\eta=\beta D$). Same $m_{k+1}$, same $\alpha$ [alg_decay:39 vs main_arxiv:169]. Reading "$\eta$" of Cor 4 as the SCG radius without this factor changes the stepsize by $\beta$.
- `references/papers/scg_batch/main_arxiv.tex:1646-1660` cites Cor 2 and writes $\varepsilon=\cO(\max\{\sqrt{L\Delta BS/T},(L\Delta)^{1/4}\sqrt{\rho\sigma_\star}/T^{1/4},\rho\sigma_\star\sqrt{BS}/T,\rho\sigma_\star/(T^{1/3}(BS)^{1/6})\})$. Substituting $K=T/(BS)$ and $\sigma=\sigma_\star/\sqrt{BS}$ into Cor 2's four terms of `eq:str_K_nonconvex` [main:315-318] (solved for $\epsilon$) reproduces all four. The substitution $\sigma^2\to\sigma_\star^2/(BS)$ (a per-sample variance divided by tokens per step) is the batch paper's own; Kovalev has no batch size.
- Memory-class reading (engine, `tensor_engine/sde.py:464-475` default clocks; `docs/cloud_leads/73.md`): Kovalev's momentum is a dampened EMA ($\alpha$ weight on the new gradient [alg:12]) whose rate-optimal choice is $\alpha\propto K^{-1/2}$ at fixed $\sigma$ (section 5), i.e. a slow-memory filter in $K$, not a fixed-memory one; no $B$ or $D$ dependence is stated, so it neither supports nor contradicts the engine's slow class $1-\beta\propto B/D$ (those come from the batch paper's own theorem).
- `docs/research/scion_lmo.md:51`: Muon "$G^k=g^k+\beta G^{k-1}$; $x$ += $\gamma\,\mathrm{lmo}(G^k)$". Kovalev's Alg 1 uses the dampened EMA [alg:12]; the lmo step is scale-invariant, so the same iterates arise with $\gamma$ identical. The engine's `Muon` (`tensor_engine/calculus.py:1288`: momentum, Nesterov by default, then fixed-$K$ Newton-Schulz) is outside Thm 2's setting (9a item 9).
- No file in `docs/research/`, `tests/references.py` or the engine cites this paper (`grep -ri kovalev` over docs, tensor_engine, tests finds nothing).
