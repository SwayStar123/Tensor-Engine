# Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks
arXiv 2305.17212v4 · Atli Kosson, Bettina Messmer, Martin Jaggi (EPFL) · source: references/papers/rotational_equilibrium/main.tex (the only `\documentclass` file; it `\input`s `math_commands.tex` [main:20] and figure files in `figures/`, which are TikZ/PDF images not relevant to the rules)

Anchor convention: `[main:N]` = `main.tex:N`, relative to `references/papers/rotational_equilibrium/`. There are no theorem/lemma/proposition environments; results are equations, Table `tab:equilibrium_summary`, Table `tab:equilibrium_diffusion` and Algorithm `alg:rotational_wrapper`. All figures are images (PDF); only captions and surrounding text are transcribed.

## 1. Scope and setting

- Objects: a single "neuron" weight vector $\bm\omega\in\mathbb R^C$ (a row/filter of a layer; or a whole layer for LayerNorm), plus other parameters $\bm p\in\mathbb R^C$ (biases, gains) [main:136-147].
- Optimizers analysed: SGD with momentum (SGDM), AdamW (PyTorch convention, decay $\eta\lambda\bm p$), Adam with $\ell_2$-regularization, Lion [main:233].
- Setting: the loss gradient is dominated by minibatch noise, "a random walk" ($\bm g_\mathbb B=\bm g_\mathbb X+\bm g_N\approx\bm g_N$); weights scale-invariant (or made so by normalization/Weight Standardization) [main:195-203]. "this is not meant to be a formal theoretical analysis that fully captures all the intricacies of neural network optimization" [main:196].
- Scaling axes: none (no width/depth/batch/duration scaling rules). The paper studies how $\eta$, $\lambda$ and momentum coefficients set the steady-state weight norm and angular update size, and the transient phase.
- Proved vs empirical: derivations are heuristic (random-walk assumptions, small-update approximations); validated by random-walk simulations and by measurements on ResNet-20/18/50, DeiT-tiny, a small Transformer, GPT2-124M, VGG-13.

## 2. Notation and definitions

Macros (`math_commands.tex`, main preamble): `\vX` $=\bm X$ (bold, e.g. `\vomega`$=\bm\omega$, `\vone`$=\bm 1$), `\E`$=\mathbb E$, `\R`$=\mathbb R$, `\Ls`$=\mathscr L$ (loss), `\epsilon`$=\varepsilon$ / `\eps`$=\epsilon$ [math_commands.tex:42-43, 184-187, 439-441]; `\semph`, `\term` emphasis; `\inlinevomegaeqnorm`$=\widehat{\|\bm\omega\|}$ (equilibrium norm); `\updownarrows` arrows in tables [main:10, 45-46, 72-73]; `talign` = `align` with inline-size math [main:65]; `\sign`$=\operatorname{sign}$ [math_commands.tex:464].

- Neuron [main:137]: $\varphi(\langle\bm\omega_t,\bm x_t\rangle+b_t)=\varphi(\|\bm\omega_t\|\|\bm x_t\|\cos(\angle(\bm\omega_t,\bm x_t))+b_t)$.
- RMS update size and expected angular update [main:142-145]:
  $$\eta_g:=\sqrt{\mathbb E[(b_{t+1}-b_t)^2]},\qquad\eta_r:=\mathbb E[\angle(\bm\omega_t,\bm\omega_{t+1})]=\mathbb E\Big[\arccos\Big(\frac{\langle\bm\omega_t,\bm\omega_{t+1}\rangle}{\|\bm\omega_t\|\|\bm\omega_{t+1}\|}\Big)\Big].$$
  For a vector $\bm p\in\mathbb R^C$ the tables use $\widehat{\eta_g}=\sqrt{\mathbb E[\|\Delta_g\bm p\|^2]}$ (the root of the mean squared *norm* of the update) [main:270, 322, 1689]. Weight decay is applied only to $\bm\omega$, not to $b$ or other parameters [main:147].
- Hats: $\widehat{\eta_g},\widehat{\eta_r},\widehat{\|\bm\omega\|}$ denote steady-state (equilibrium) predictions [main:194]. $\widehat{\eta_r}:=\widehat{\eta_g}/\widehat{\|\bm\omega\|}$, "which closely approximates the angular update $\eta_r$ in equilibrium" [main:271].
- Scale invariance, gradient orthogonality, inverse proportionality [main:175-178]: $\mathscr L(r\bm\omega,\cdot)=\mathscr L(\bm\omega,\cdot)$ for all $r>0$; $\nabla_{\bm\omega}\mathscr L\perp\bm\omega$ (Eq. `eq:grad_perp`); $\|\nabla_{\bm\omega}\mathscr L\|\propto\|\bm\omega\|^{-1}$ (Eq. `eq:grad_inv`). Unit-norm gradient $\tilde{\bm g}:=\|\bm\omega\|\bm g$ [main:225, 851].
- Update decomposition [main:242-245] (Eq. `eq:abstract_update`): $\bm\omega_{t+1}-\bm\omega_t=\Delta_g\bm\omega+\Delta_\lambda\bm\omega$ (gradient-derived and weight-decay-derived parts).
- Total Update Contribution (TUC) [main:256-258]: $\bm u$ = the sum of the contributions of $\nabla\mathscr L(\bm\omega_t,\cdot)$ to all subsequent updates $\bm\omega_t\to\bm\omega_{t+1},\bm\omega_{t+1}\to\bm\omega_{t+2},\dots$; $\bm d$ = the total change due to weight decay (or $\ell_2$) of the weights $\bm\omega_t$. Without momentum $\bm u=\Delta_g\bm\omega$, $\bm d=\Delta_\lambda\bm\omega$.
- Rotational equilibrium (informal definition) [main:151-156]: the expected weight norm is stable; gradient updates (increase the norm) and weight decay (decrease) cancel in expectation; "characterized by the average angular update having a specific, stable magnitude". Balanced rotation: equilibrium rotation identical across layers/neurons [main:157]. Transient phase [main:155].
- Optimizer definitions (exact):
  - AdamW [main:277-280] (Eq. `eq:adamw_update`): $\bm m_t=\beta_1\bm m_{t-1}+(1-\beta_1)\bm g_t$, $\bm v_t=\beta_2\bm v_{t-1}+(1-\beta_2)\bm g_t^2$, $\bm p_t=\bm p_{t-1}-\eta\big(\frac{\bm m_t/(1-\beta_1^t)}{\sqrt{\bm v_t/(1-\beta_2^t)}+\epsilon}+\lambda\bm p_{t-1}\big)$. $\eta\ge0$, $\lambda\ge0$ (zero except for weight vectors), $\beta_1,\beta_2\in(0,1)$.
  - SGDM [main:825-827] (Eq. `eq:sgdm_update`): $\bm m_t=\alpha\bm m_{t-1}+\bm g_t+\lambda\bm p_{t-1}$, $\bm p_t=\bm p_{t-1}-\eta\bm m_t$, $0<\alpha<1$.
  - Lion [main:876-878] (Eq. `eq:lion_update`): $\bm v_t=\operatorname{sign}(\beta_1\bm m_{t-1}+(1-\beta_1)\bm g_t)$, $\bm m_t=\beta_2\bm m_{t-1}+(1-\beta_2)\bm g_t$, $\bm p_t=\bm p_{t-1}-\eta(\bm v_t+\lambda\bm p_{t-1})$.
  - Adam+$\ell_2$ [main:953-955] (Eq. `eq:adam_update`): $\bm m_t=\beta_1\bm m_{t-1}+(1-\beta_1)(\bm g_t+\lambda\bm p_{t-1})$, $\bm v_t=\beta_2\bm v_{t-1}+(1-\beta_2)(\bm g_t+\lambda\bm p_{t-1})^2$, $\bm p_t=\bm p_{t-1}-\eta\frac{\bm m_t/(1-\beta_1^t)}{\sqrt{\bm v_t/(1-\beta_2^t)}+\epsilon}$.
- Dimension $C$: the dimension of the weight vector/parameter ($C$ in tables). "Original decoupled AdamW" of Loshchilov & Hutter replaces $\eta\lambda$ by $\lambda$ with both scaled by the schedule; PyTorch/this paper use $\eta\lambda$ [main:585].
- Rotational Variants (RVs): wrapper optimizers (Algorithm below) that keep $\|\bm\omega\|$ constant and set the average angular update to $\widehat{\eta_r}$ (Section 8/Algorithm).

## 3. Assumptions

Random-walk setting [main:195-203]: empirical-risk loss $\mathscr L(\bm\omega,\mathbb X)=\frac1{|\mathbb X|}\sum_{\bm x\in\mathbb X}\mathscr L(\bm\omega,\bm x)$; noise $\bm g_N=\bm g_\mathbb B-\bm g_\mathbb X$, $\mathbb E_\mathbb B[\bm g_N]=0$; noise dominates, $\bm g_\mathbb B\approx\bm g_N$.

AdamW derivation [main:284-293, 308]:
1. $\epsilon$ and bias correction ignored: $\epsilon,\beta_1^t,\beta_2^t\approx0$.
2. By symmetry each coordinate of $\bm u$ has a zero-mean distribution in the random walk; $\bm u$ independent of $\bm\omega$, so orthogonal in expectation, $\mathbb E[\langle\bm u,\bm\omega\rangle]=0$.
3. Constant per-coordinate variance when the gradient distribution is stationary: $\forall t,k:\ \mathbb E[\|\bm g_t/\sqrt{\bm v_k}\|^2]=C$, hence $\mathbb E[\|\bm u\|^2]=\eta^2C$.
4. For $\mathbb E[\|\Delta_g\bm p\|^2]$: successive gradients orthogonal in expectation, $\forall j\ne k:\mathbb E[\langle\bm g_j,\bm g_k\rangle]=0$; geometric sum approximated by its $t\to\infty$ limit.
5. Validity of the recurrence: "It may be a good approximation if $\|\bm\omega\|$ changes slowly compared to how fast $\bm u$ is applied and $\bm v$ is updated, i.e. when $\beta_1,\beta_2$ are low compared to $a$" ($a=1-2\eta\lambda+\eta^2\lambda^2$) [main:308].
6. $\widehat{\eta_r}\approx$ expected relative update: "good for small relative updates and a relatively small radial component in $\Delta_g\bm\omega$" [main:323-324].

SGDM [main:843-861]: scale-invariant $\bm\omega$ (so $\bm u\perp\bm\omega$ exactly); $\eta\lambda\ll2(1-\alpha)$; $\mathbb E\|\bm g_t\|^2$ constant; $\bm m_{t-1}\perp\bm g_t$ in expectation; $t$ large enough for the geometric series limit.

Lion [main:886-916]: constant $\mathbb E\|\bm g\|^2$, $\bm m_{t-1}\perp\bm g_t$; the sign function's orthogonal component cancels on average; for the parallel part, components of $\bm n_t=\beta_1\bm m_{t-1}+(1-\beta_1)\bm g_t$ are i.i.d. $\mathcal N(0,\sigma^2)$ (random-walk components normal with mean zero, i.i.d. assumed "for this step") so $\mathbb E\langle\bm n,\operatorname{sign}\bm n\rangle=\sqrt{2/\pi}\|\bm n\|\|\operatorname{sign}\bm n\|$; the factor lies in $[C^{-1/2},1]$ in general instead of $\sqrt{2/\pi}$ [main:916]; $\eta\lambda\ll2$.

Adam+$\ell_2$ [main:981-994]:
1. Rotational equilibrium exists as a steady state: hyperparameters fixed, $\sqrt{\mathbb E\|\bm\omega_t\|^2}=\widehat{\|\bm\omega\|}$ constant, $\mathbb E[\bm g_t^2]$ constant.
2. Scale-invariant weights; $\tilde{\bm g}=\|\bm\omega\|\bm g$.
3. $\epsilon$ and bias correction ignored.
4. $\bm v_t$ dominated by the gradient, $\bm g^2\gg\lambda^2\bm\omega^2$ (coordinate-wise), and $\mathbb E[\bm v]=\mathbb E[\bm g^2]$. Justified via small angle $\phi$: $\mathbb E\|\bm u\|=\widehat{\|\bm\omega\|}\tan\phi\approx\widehat{\|\bm\omega\|}\phi$, $\mathbb E\|\bm d\|=\widehat{\|\bm\omega\|}(1-\cos\phi)\approx\widehat{\|\bm\omega\|}\phi^2/2$, so $\mathbb E\|\bm u\|\gg\mathbb E\|\bm d\|$; "this fourth assumption is not strictly necessary but significantly simplifies" (otherwise a root of a third-degree polynomial).

Scale-sensitive weights [main:339-341]: a radial gradient component with $\mathbb E[\bm u_\parallel]\ne0$ acts as additional weight decay (see Section 4).

## 4. Rules / parameterization tables

### Table 1 (`tab:equilibrium_summary`) [main:219-238]

Caption: "Analytical predictions for the steady state neuronal update dynamics of different optimizers. The $\widehat{\eta_g}$ values apply to any parameter $\bm p\in\mathbb R^C$ with gradient $\bm g$. The $\widehat{\eta_r}$ and $\widehat{\|\bm\omega\|}$ values apply to scale-invariant weights $\bm\omega\in\mathbb R^C$ in equilibrium. Expressions with $\tilde{\bm g}:=\|\bm p\|\bm g$ use the inverse proportionality from Eq. `eq:grad_inv` and would therefore differ without scale-invariance."

| | SGDM (Eq. `eq:sgdm_update`) | AdamW (Eq. `eq:adamw_update`) | Adam+$\ell_2$ (Eq. `eq:adam_update`) | Lion (Eq. `eq:lion_update`) |
|---|---|---|---|---|
| RMS update size $\widehat{\eta_g}$ | $\eta\sqrt{\frac{\mathbb E[\|\bm g\|^2]}{1-\alpha^2}}$ | $\eta\sqrt{C\frac{1-\beta_1}{1+\beta_1}}$ | $\eta\sqrt{C\frac{1-\beta_1}{1+\beta_1}}$ | $\eta\sqrt C$ |
| Expected rotation $\widehat{\eta_r}$ | $\sqrt{\frac{2\eta\lambda}{1+\alpha}}$ | $\sqrt{2\eta\lambda\frac{1-\beta_1}{1+\beta_1}}$ | $\sqrt[3]{\frac{2\eta^2\lambda}{\langle\bm 1,\sqrt{\mathbb E[\tilde{\bm g}^2]}\rangle}}\sqrt{\frac{1-\beta_1}{1+\beta_1}C}$ | $\sqrt{\pi\eta\lambda}\Big((1-\beta_1)^2+\beta_1^2\frac{1-\beta_2}{1+\beta_2}\Big)^{1/2}$ |
| Equilibrium norm $\widehat{\|\bm\omega\|}$ | $\sqrt[4]{\frac{\eta\,\mathbb E[\|\tilde{\bm g}\|^2]}{2\lambda(1-\alpha)}}$ | $\sqrt{\frac{\eta C}{2\lambda}}$ | $\sqrt[3]{\frac{\eta}{2\lambda}\langle\bm 1,\sqrt{\mathbb E[\tilde{\bm g}^2]}\rangle}$ | $\sqrt{\frac{\eta C}{\pi\lambda}}\Big((1-\beta_1)^2+\beta_1^2\frac{1-\beta_2}{1+\beta_2}\Big)^{-1/2}$ |

Here $\alpha$ is the SGDM momentum coefficient (in SGDM the momentum buffer includes the $\lambda\bm p$ term); $\langle\bm 1,\sqrt{\mathbb E[\tilde{\bm g}^2]}\rangle=\sum_k\sqrt{\mathbb E[\tilde g_k^2]}$ (coordinate-wise); "when the elements of $\bm g$ have the same second moment ... $=\sqrt C\sqrt{\mathbb E\|\tilde{\bm g}\|^2}$" [main:1046].

Exact-before-approximation forms stated in the derivations:
- AdamW, $\lambda\eta\ll2$ not assumed [main:310-312] (Eq. `eq:adamw_equilibrium_norm`): $\widehat{\|\bm\omega\|}=\sqrt{\frac{\eta C}{2\lambda-\eta\lambda^2}}\approx\sqrt{\frac{\eta C}{2\lambda}}$ (for $\lambda\eta\ll2$).
- SGDM [main:857]: $\widehat{\|\bm\omega\|}=\sqrt[4]{\frac{\eta\mathbb E[\|\tilde{\bm g}\|^2]}{2\lambda(1-\alpha)-\eta\lambda^2}}\approx\sqrt[4]{\frac{\eta\mathbb E[\|\tilde{\bm g}\|^2]}{2\lambda(1-\alpha)}}$ (assuming $\eta\lambda\ll2(1-\alpha)$).
- Lion [main:937]: $\widehat{\|\bm\omega\|}=\sqrt{\frac{2\eta C}{\pi(2\lambda-\eta\lambda^2)}}\big((1-\beta_1)^2+\beta_1^2\frac{1-\beta_2}{1+\beta_2}\big)^{-1/2}\approx\sqrt{\frac{\eta C}{\pi\lambda}}(\cdots)^{-1/2}$.
- Adam+$\ell_2$ without scale-invariance [main:1048, 1070]: the cube root becomes a square root in the norm; in the rotation "the first cube root would be replaced by a square root and the gradient dependency on $C$ would cancel the $C$ in the second root".
- Adam+$\ell_2$ [main:1066-1069]: rotation depends on $\eta^2\lambda$, not $\eta\lambda$, and on the gradient magnitude, "there is an odd dependency on $C$ that is not present in the other optimizers".

### Convergence to equilibrium (AdamW) [main:295-305, 308]

$$\mathbb E[\omega_{i+1}^2]=\mathbb E[\omega_i^2](1-2\eta\lambda+\eta^2\lambda^2)+\eta^2C,\qquad\mathbb E[\omega_i^2]=\mathbb E[\omega_0^2]a^i+\frac{\eta^2C}{2\eta\lambda-\eta^2\lambda^2}(1-a^i),\quad a=1-2\eta\lambda+\eta^2\lambda^2\ (\text{Eq. `eq:adamw_norm_convergence`}).$$
The recurrence is "only an approximation of how the real system converges to equilibrium" [main:306-308]. Also: "the weight decay value affects the convergence rate towards equilibrium" [main:471].

### Table 2 (`tab:equilibrium_diffusion`): diffusion rates [main:1677-1698]

Caption: "An extension of Table 1 showing values for diffusion rates based on the expected Total Update Contribution (TUC) of the gradients from a single timestep, corresponding to the update sizes. The TUC attempts to capture the rate of longer-term changes rather than the instantaneous update sizes, accounting for the increased alignment from momentum."

| Measure | Definition | SGDM | AdamW |
|---|---|---|---|
| Equilibrium norm $\widehat{\|\bm\omega\|}$ | $\sqrt{\mathbb E[\|\bm\omega\|^2]}$ | $\sqrt[4]{\frac{\eta\mathbb E[\|\tilde{\bm g}\|^2]}{2\lambda(1-\alpha)}}$ | $\sqrt{\frac{\eta C}{2\lambda}}$ |
| RMS update size $\widehat{\eta_g}$ | $\sqrt{\mathbb E[\|\Delta_g\bm p\|^2]}$ | $\eta\sqrt{\frac{\mathbb E[\|\bm g\|^2]}{1-\alpha^2}}$ | $\eta\sqrt{C\frac{1-\beta_1}{1+\beta_1}}$ |
| RMS diffusion rate $\widehat{\tau_g}$ | $\sqrt{\mathbb E[\|\bm u\|^2]}$ | $\frac{\eta}{1-\alpha}\sqrt{\mathbb E[\|\bm g\|^2]}$ | $\eta\sqrt C$ |
| Expected rotation $\widehat{\eta_r}$ | $\sqrt{\mathbb E[\|\Delta_g\bm p\|^2]}/\widehat{\|\bm\omega\|}$ | $\sqrt{\frac{2\eta\lambda}{1+\alpha}}$ | $\sqrt{2\eta\lambda\frac{1-\beta_1}{1+\beta_1}}$ |
| Rotational diffusion rate $\widehat{\tau_r}$ | $\sqrt{\mathbb E[\|\bm u\|^2]}/\widehat{\|\bm\omega\|}$ | $\sqrt{\frac{2\eta\lambda}{1-\alpha}}$ | $\sqrt{2\eta\lambda}$ |

Text [main:1670-1675]: in the random walk, long-term change is likely proportional to $\|\bm u\|$ rather than $\|\Delta_g\bm p\|$; "diffusion rates" "are more consistent with the way learning rate is typically scaled with the momentum for SGDM, i.e. keeping $\eta/(1-\alpha)$ constant rather than $\eta/(1+\alpha)$".

### Total update contributions used in the derivations

- AdamW [main:289]: $\bm u=-\eta\sum_{k=t}^\infty\beta_1^{k-t}(1-\beta_1)\frac{\bm g_t}{\sqrt{\bm v_k}}$, $\bm d=-\eta\lambda\bm\omega$.
- SGDM [main:835, 840]: $\bm u=-\eta\sum_{k=t}^\infty\alpha^{k-t}\bm g_t=\frac{-\eta}{1-\alpha}\bm g_t$, $\bm d=\frac{-\eta\lambda}{1-\alpha}\bm p_{t-1}$.
- Adam+$\ell_2$ [main:1002, 1006]: $\bm u=-\eta\frac{\bm g_t}{\sqrt{\bm v}}$, $\bm d=-\eta\frac{\lambda\bm\omega_{t-1}}{\sqrt{\bm v}}$.
- Lion [main:924-926]: $\mathbb E\|\bm u\|^2=\frac{2\eta C}{\pi((1-\beta_1)^2+\beta_1^2\frac{1-\beta_2}{1+\beta_2})}$ (as printed; see 9a).

### Effective weight decay for scale-sensitive weights [main:341, 1239-1243]

$$\lambda_u=-\mathbb E[\bm u_\parallel]/(\eta\|\bm\omega\|)\ [\text{main:341}],\qquad\lambda_u=\mathbb E[\langle\bm\omega,\nabla_{\bm\omega}\mathscr L\rangle/\|\bm\omega\|^2]=\mathbb E[\cos(\angle(\bm\omega,\nabla_{\bm\omega}\mathscr L))\|\nabla_{\bm\omega}\mathscr L\|/\|\bm\omega\|]\ [\text{main:1240}],\qquad\lambda_e=\lambda+\lambda_u.$$
(For SGDM, written for the no-momentum case; "the momentum magnifies both this version of $\lambda_u$ and the standard weight decay term the same way".) Predictions are made by replacing $\lambda$ with $\lambda_e$ [main:1244].

Sensitivities to violated assumptions (AdamW, appendix) [main:1143-1158]: with $\lambda_{err}=\lambda_e/\lambda$: $\eta_r\approx\sqrt{2\eta\lambda\lambda_{err}\frac{1-\beta_1}{1+\beta_1}}=\widehat{\eta_r}\sqrt{\lambda_{err}}$, $\|\bm\omega\|\approx\sqrt{\frac{\eta C}{2\lambda\lambda_{err}}}=\widehat{\|\bm\omega\|}/\sqrt{\lambda_{err}}$; with scaled-gradient error $C_{err}$ defined by $\mathbb E\|\bm g_t/\sqrt{\bm v_k}\|=C\cdot C_{err}$: $\|\bm\omega\|\approx\sqrt{\eta CC_{err}/(2\lambda)}=\widehat{\|\bm\omega\|}\sqrt{C_{err}}$.

### Rotational Optimizer Wrapper (Algorithm `alg:rotational_wrapper`) [main:349-380]

"Rotational Wrapper for constrained dynamics." Require: inner optimizer F, decay factor $0\le\beta<1$, $\epsilon\ge0$, iteration count $T$, rotational set $\Omega$.
1. For each $\bm p\in\Omega$: $\nu_{\bm p}\gets0$ (update RMS tracker); $n_{\bm p}\gets\|\bm p\|$ (initial magnitude); $\bm p\gets n_{\bm p}\cdot\frac{\bm p-\bar{\bm p}}{\|\bm p-\bar{\bm p}\|}$ (remove the mean component).
2. For $t=1,\dots,T$: backprop for all gradients; for each parameter $\bm p$: $\Delta_g\bm p,\Delta_\lambda\bm p\gets\text{F.get\_update}(\bm p,\nabla_{\bm p}\mathscr L(\bm p,\dots))$. If $\bm p\in\Omega$:
   - $\Delta_g\bm p\gets\Delta_g\bm p/\eta$ (undo $\eta$ used in F);
   - remove projections so that $\Delta_g\bm p\perp\bm p$, $\Delta_g\bm p\perp\bm 1$: $\Delta_g\bm p\gets\Delta_g\bm p-\frac{\langle\Delta_g\bm p,\bm p\rangle}{\|\bm p\|^2}\bm p-\frac{\langle\Delta_g\bm p,\bm 1\rangle}{\|\bm 1\|^2}\bm 1$ (line `line:remove_projection`);
   - $\nu_{\bm p}\gets\beta\nu_{\bm p}+(1-\beta)\|\Delta_g\bm p\|^2$ (line `line:rms_update`);
   - rotate by $\widehat{\eta_r}$ from Table 1 on average: $\bm p\gets\bm p+\widehat{\eta_r}\cdot n_{\bm p}\cdot\frac{\Delta_g\bm p}{\sqrt{\nu_{\bm p}/(1-\beta^t)}+\epsilon}$ (line `line:rotational_update`);
   - normalise to the initial magnitude: $\bm p\gets n_{\bm p}\frac{\bm p}{\|\bm p\|}$.
   Else (not a neuronal weight vector): $\bm p\gets\bm p+\Delta_g\bm p+\Delta_\lambda\bm p$.

Wrapper details [main:1269-1320]: applied per neuron by default (could be per layer, as LARS); optional learnable gain for scale-sensitive weights; magnitude kept constant because the equilibrium norm "can become arbitrarily small" under LR schedules; $\Delta_g$ projected orthogonal to $\bm p$ so the rotation is controlled regardless of radial components; centring corresponds to Weight Standardization; default $\beta=0.9$ [main:1312] (text) / $\beta=0.99$ "for experiments trained with our RVs ... unless otherwise stated" [main:1520]; "$\beta$ should perhaps be roughly equal to $\sqrt a$" for matching AdamW dynamics [main:1310]; only two scalars $\nu_{\bm p}$, $n_{\bm p}$ per rotational parameter. $\lambda$ is kept as a hyperparameter even though nothing is decayed because it scales the rotation relative to the bias/gain update size [main:526-527].

### Other rules / statements

- Weight decay as scaling of the effective update size [main:526]: "Weight decay can therefore be seen as a scaling factor for the effective (equilibrium) update size of the weights ($\eta_r$) relative to other parameters such as biases ($\eta_g$)".
- Without weight decay, for scale-invariant weights, the angular updates decay "similar to multiplying the learning rate schedule for $\eta_r$ with an exponentially decaying function" [main:463].
- Original-AdamW parameterisation: $\widehat{\eta_r}$ depends only on $\lambda$ and $\widehat{\eta_g}$ only on $\eta$ [main:585-586].
- LARS/LAMB comparison: their relative update is proportional to the LR, whereas in equilibrium rotation $\propto\sqrt{\eta}$ (square-root dependence) [main:708-709].

## 5. Theorems, lemmas, propositions, corollaries

None in the source (no formal theorem environments). The derivations below are the paper's core analytic claims, each with its logic.

- **Norm balance (Pythagorean) relation** [main:263-268] (Eq. `eq:smd_pythagorean`): with orthogonal TUC components $\bm u_\perp$ and radial $\bm d-\bm u_\parallel$,
  $$(\widehat{\|\bm\omega\|}-\mathbb E[\|\bm d-\bm u_\parallel\|])^2+\mathbb E[\|\bm u_\perp\|]^2=\widehat{\|\bm\omega\|}^2.$$
  Solve for $\widehat{\|\bm\omega\|}$ accounting for the dependence of $\bm u$, $\bm d$ on the norm.
- **AdamW equilibrium** [main:286-324]: $\mathbb E[\omega_{i+1}^2]=\mathbb E[(\omega_i-d+u_\parallel)^2+u_\perp^2]$ with $d=\eta\lambda\omega_i$, expand, use independence and $\mathbb E[u_\parallel]=0$, $\mathbb E\|\bm u\|^2=\eta^2C$ to get the recurrence of Section 4; limit gives $\widehat{\|\bm\omega\|}$; the RMS update $\mathbb E\|\Delta_g\bm p\|^2=\eta^2(1-\beta_1)^2\sum_k\beta_1^{2k}\mathbb E\|\bm g/\sqrt{\bm v}\|^2\approx\eta^2\frac{1-\beta_1}{1+\beta_1}C$ [main:314-322]; then $\widehat{\eta_r}=\sqrt{\mathbb E\|\Delta_g\bm\omega\|^2}/\widehat{\|\bm\omega\|}$ [main:323].
- **SGDM equilibrium** [main:847-871]: $\widehat{\|\bm\omega\|}^2=(\widehat{\|\bm\omega\|}-\|\bm d\|)^2+\|\bm u\|^2$ with $\|\bm d\|=\frac{\eta\lambda}{1-\alpha}\widehat{\|\bm\omega\|}$ and $\|\bm u\|=\frac\eta{1-\alpha}\frac{\|\tilde{\bm g}\|}{\widehat{\|\bm\omega\|}}$ gives the fourth root; update size $\mathbb E\|\Delta_g\bm p\|^2=\eta^2\sum_k\alpha^{2(t-k)}\mathbb E\|\bm g_k\|^2\approx\eta^2\frac{\mathbb E\|\bm g\|^2}{1-\alpha^2}$ [main:864-867]. "consistent with the ones derived in the Spherical Motion Dynamics and Online Normalization (when $\alpha=0$)" [main:871].
- **Lion equilibrium** [main:882-944]: $\mathbb E\|\bm n_t\|^2\approx((1-\beta_1)^2+\beta_1^2\frac{1-\beta_2}{1+\beta_2})\mathbb E\|\bm g\|^2$ [main:889-894]; $\|\operatorname{sign}\bm n\|=\sqrt C$; the sign function is modelled as $\sqrt{2/\pi}\frac{\|\bm v_t\|}{\|\bm n_t\|}\bm n_t$ [main:920]; norm balance with $\|\bm d\|=\eta\lambda\|\bm\omega\|$ gives $\widehat{\|\bm\omega\|}$; $\widehat{\eta_g}=\eta\sqrt C$ (since $\|\bm v_t\|=\sqrt C$), $\widehat{\eta_r}=\sqrt{\pi\eta\lambda}\big((1-\beta_1)^2+\beta_1^2\frac{1-\beta_2}{1+\beta_2}\big)^{1/2}$ [main:940-944].
- **Adam+$\ell_2$ equilibrium** [main:1009-1064]: coordinate-wise, $\mathbb E[\omega_k^2]=(1-\frac{\eta\lambda}{\sqrt{v_k}})^2\mathbb E[\omega_k^2]+\eta^2\frac{\mathbb E[g_k^2]}{v_k}$ and $v_k=\mathbb E[g_k^2]+\lambda^2\mathbb E[\omega_k^2]$ give $\mathbb E[\omega_k^2]=\big(1-\tfrac{2\eta\lambda}{\sqrt{v_k}}\big)\mathbb E[\omega_k^2]+\eta^2$ (Eq. `eq:adaml2_cw_omega_triangle` [main:1016]), whose steady state with $v_k\approx\mathbb E[\tilde g_k^2]/\mathbb E\|\bm\omega\|^2$ is $\mathbb E[\omega_k^2]=\frac{\eta}{2\lambda}\sqrt{\mathbb E[\tilde g_k^2]/\mathbb E\|\bm\omega\|^2}$ [main:1033]; summing over $k$: $\widehat{\|\bm\omega\|}^3=\frac\eta{2\lambda}\langle\bm 1,\sqrt{\mathbb E[\tilde{\bm g}^2]}\rangle$ [main:1038-1044]; update size $\mathbb E\|\Delta_g\bm\omega\|^2\approx\eta^2\frac{1-\beta_1}{1+\beta_1}C$ [main:1055-1056]; $\widehat{\eta_r}$ as in Table 1.
- **Scale-sensitive weights** [main:339-341, 1208-1267]: a radial gradient component adds an effective decay $\lambda_u$; prediction with $\lambda_e=\lambda+\lambda_u$ matches the middle phase of VGG-13 training.

## 6. Derivation logic / heuristics

1. Decompose each update into a gradient part and a weight-decay part; gradient part has weight-independent magnitude or $\propto\|\bm\omega\|^{-1}$ (scale-invariant), weight-decay part $\propto\|\bm\omega\|$; these balance at a unique norm [main:246-248].
2. Handle momentum by comparing total contributions $\bm u$, $\bm d$ of one time step's gradient and weights instead of per-step updates, so $\bm u\perp\bm\omega$ in expectation on random walks [main:254-262].
3. Equilibrium norm from the Pythagorean relation; per-step update size from the geometric sum of momentum weights; equilibrium rotation $=$ per-step relative update [main:263-273, 323].
4. For AdamW, weight norm is independent of $\beta_1$ and of gradient scale because Adam normalises: $\|\bm u\|^2=\eta^2C$ per coordinate-normalised update; rotation depends only on $\eta\lambda$ and $\beta_1$ [Table 1]. For Adam+$\ell_2$ the decay strength scales with $1/\sqrt{v}$ so equilibrium depends on gradient magnitude (and varies per coordinate) [main:965-969].
5. Interpretation [main:333]: balanced vs imbalanced equilibrium rotation is "a key difference between AdamW and Adam+$\ell_2$"; Weight Standardization helps by balancing rotation across neurons; RVs and imbalanced-rotation ablations test the effect directly.
6. Transient phase: the angular update starts depending on the initial norm and the gradient norm and converges to the equilibrium; below-equilibrium norm gives faster rotation, above gives slower [main:538-541]; warmup is conjectured to stabilise this phase [main:561, 572].
7. Why balanced rotation might help (heuristic, no proof; [main:1702-1720]): very slow layers waste compute, very fast ones may destabilise others and limit the maximum stable LR; relative gradient magnitudes between components are arbitrary (rescaling symmetries) so normalising updates (Adam, signSGD, RVs) may beat using raw gradient magnitude; "we simply treat balanced rotation as an empirically useful heuristic".

## 7. Empirical claims

Setup [main:1513-1545, 1551]: CIFAR-10/100, ImageNet-1k, IWSLT2014 de-en, Wikitext, OpenWebText; TIMM, FairSeq, nanoGPT and LLM-Baselines libraries; SGDM momentum 0.9; AdamW $\beta_1=0.9$, $\beta_2=0.999$ (unless in table); Lion $\beta_1=0.9$, $\beta_2=0.999$; RVs $\beta=0.99$ unless stated; single A100-40GB mostly; DeiT/Transformer-S/GPT2 baselines use a learnable gain with Weight Standardization for the RV [main:1524]. Details D-1..D-6 [main:1529-1544].

- **Measurements match predictions** [main:448-457, Fig `fig:measurements_rn50_gpt2ws`]: for scale-invariant layers (ResNet-50/ImageNet SGDM; Weight-Standardized GPT2-124M/OpenWebText AdamW, 100k steps, constant LR, default nanoGPT lr $6\times10^{-4}$) average rotation converges to $\widehat{\eta_r}$; the final FC layer of RN-50 is not scale-invariant and deviates (radial gradient lowers effective decay). Without WS, GPT2 layers deviate but reasonably [main:453, 1362-1368]; including the $\eta\lambda^2$ term of Eq. `eq:adamw_equilibrium_norm` mattered for the WS model [main:1366].
- **Random-walk simulation** [main:1073-1119, Fig `fig:optimizer_prediction_overview`]: simple system $f(\mX)=\bm\gamma_\text{out}\odot N(\mW(\bm\gamma_\text{in}\odot\mX))$ with batch norm $N$, constant gammas, $\mW\in\mathbb R^{K\times C}$ default PyTorch init, $\mX\in\mathbb R^{C\times B}$ i.i.d. normal, output gradients i.i.d. normal with std $1/(KB)$; $B=32$, $C=K=128$, constant LR, 15k steps; predictions "accurately describe the steady state value in each case" for all four optimizers.
- **Real vs random walk** [main:1121-1190, Figs `appx:fig:smd_cifar10`, `smd_unnorm_cifar10`, `smd_llm`]: ResNet-20 (AdamW $\eta=0.01$, $\lambda=0.01$), unnormalized ResNet-20 ($\eta=0.002$, $\lambda=0.01$), GPT2-124M on Wikitext ($\eta=0.0005$, $\lambda=0.5$): gradient-weight orthogonality, momentum-gradient orthogonality and $\|\bm g/\sqrt{\bm v}\|$ assumptions largely hold; predictions match after the transient.
- **Table `tab:constraining_smd`** (main) [main:416-437]: test performance (mean$\pm$std over three seeds), AdamW baseline, AdamW with $\lambda=0$, RV-AdamW zero-shot (baseline hyperparameters) and few-shot (lightly tuned):

| Dataset | Model | Batch size | Metric | AdamW baseline | AdamW $\lambda=0$ | RV zero-shot | RV few-shot |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | ResNet-20 | 128 | Top-1 Acc. [%] | 92.2$\pm$0.2 | 91.1$\pm$0.3 | 92.4$\pm$0.3 | N/A |
| CIFAR-10 | ResNet-20 | 2048 | Top-1 Acc. [%] | 91.5$\pm$0.3 | 90.4$\pm$0.3 | 91.4$\pm$0.3 | 92.2$\pm$0.3 |
| Imagenet-1k | DeiT tiny | 1024 | Top-1 Acc. [%] | 72.1 | 69.3 | 71.3 | 72.5 |
| IWSLT2014 de-en | Transformer-S | 4096 | Bleu | 34.6$\pm$0.1 | 34.6$\pm$0.1 | 20.0$\pm$0.1 | 34.7$\pm$0.1 |
| Wikitext | GPT2-124M | 165$\times$512 | Perplexity ($\downarrow$) | 19.6$\pm$0.1 | *unstable* | 19.0$\pm$0.2 | N/A |
| OpenWebText | GPT2-124M | 480$\times$1024 | Loss ($\downarrow$) | 3.18$\pm$0.02 | 3.21$\pm$0.01 | 3.18$\pm$0.01 | N/A |
| OpenWebText (25k) | GPT2-124M | 480$\times$1024 | Loss ($\downarrow$) | 2.94$\pm$0.01 | *unstable* | 2.93$\pm$0.01 | N/A |

  Claim: parity of RV with baseline "suggests that the benefits of weight decay ... can be achieved by directly controlling angular updates"; in IWSLT the baseline weight decay is too low to reach equilibrium so zero-shot RV differs and few-shot (tuned wd) recovers [main:470-473].
- **Table `appx:tab:constraining_smd_sgdm_lion`** [main:1377-1392]: baseline / RV zero-shot / RV few-shot: CIFAR-10 ResNet-20 SGD bs128 92.7$\pm$0.1 / 92.4$\pm$0.2 / N/A; SGD bs2048 92.0$\pm$0.2 / 92.0$\pm$0.3 / N/A; Lion bs128 92.1$\pm$0.2 / 91.9$\pm$0.2 / N/A; Lion bs2048 91.8$\pm$0.3 / 91.5$\pm$0.3 / 91.8$\pm$0.2; ImageNet-1k ResNet-50 SGD bs256 77.4 / 77.3 / N/A.
- **Experimental setup table `appx:tab:constraining_smd`** [main:1554-1601] (zero-shot hyperparameters; few-shot where listed): CIFAR-10 ResNet-20: SGD bs128 wd 1e-4 lr 0.5; SGD bs2048 wd 1e-4 lr 4.8 (few-shot wd 2e-4, lr 4.8); AdamW bs128 wd 1e-2 lr 5e-2 (few-shot column prints "$\beta=0.9$"); AdamW bs2048 wd 1e-2 lr 1.6e-1 (few-shot wd 8e-2 lr 1.6e-1); Lion bs128 wd 1.0 lr 5e-4; Lion bs2048 wd 1.0 lr 1.6e-2 (few-shot wd 2.0 lr 1.6e-2); all cosine, warmup lr 1e-6 for 5 epochs, 200 epochs, 35 min, float32. ImageNet-1k ResNet-50 SGD bs256 wd 1e-4 lr 1e-1, 90 epochs, 30 h, float16, 5 epochs warmup. DeiT tiny AdamW bs1024 wd 5e-2 lr 5e-4 (few-shot wd 2e-1 lr 5e-4), 300 epochs, 70 h, float16. IWSLT2014 Transformer-S AdamW bs4096 wd 1e-4 (few-shot 4e-1) lr 5e-4 $\beta_2=0.98$, 4000 it warmup, 22021 it, 50 min, float16. Wikitext GPT2-124M AdamW bs 55$\times$3 wd 0.5 lr 5e-3 $\beta_2=0.95$, cosine div_f=1e2 final_div_f=1e4, warmup 2e-2 (%), 15000 it, 3 h, bfloat16. OpenWebText GPT2-124M AdamW bs 12$\times$40 wd 0.1 lr 4.8e-3 $\beta_2=0.95$, cosine min_lr 0, warmup 250 it, 5000 it, 4 h, bfloat16. D-6: sequence length 1024, no dropout, 5000 iterations "roughly 20 tokens per parameter", schedule to 0 [main:1543-1544].
- **LR vs weight decay** (Fig `fig:lr-wd-trade-off`, [main:521-528, 1603-1607]): ResNet-20/CIFAR-10 with $\eta\lambda=5\times10^{-4}$ held constant: performance varies with $\eta_g$ (leftmost $\eta_g\approx0$ roughly match frozen gains/biases 91.1%; rightmost degrade); the three plotted learning rates were $1\times10^{-4}$, $8.3\times10^{-3}$, $3\times10^{-1}$; configurations with higher LR (lower wd) converge to higher equilibrium norm; later in training weights fall out of equilibrium as LR decays. Wikitext GPT2 repeat at $\eta\lambda=2.5\times10^{-3}$: RV less sensitive [main:1394-1402].
- **Warmup** (Fig `fig:warmup`, [main:561-572, 1414-1428]): GPT2-124M/OWT 5% warmup: no-warmup run falls behind permanently with AdamW, minimal gap with RV-AdamW; ResNet-50/ImageNet (10 epochs, bs 8k via 32 accumulations of 256, LR $2^i\cdot0.1$, $i=0..9$): SGDM benefits significantly from warmup, RV-SGDM marginally; full-length: SGDM with warmup 76.6% vs 72.3% without; RV-SGDM 77.1% vs 76.9% (SGDM LRs 3.2 with, 0.2 without warmup; RV-SGDM LR 6.4 both) [main:1425].
- **Adam vs AdamW** (Fig `fig:adam_vs_adamw_rn18`, [main:580-593, 1430-1444, 1614-1619]): ResNet-18/CIFAR-10, 200 epochs, no warmup, 90/10 split: best Adam+$\ell_2$ $\eta=7.813\times10^{-4}$, $\lambda=1.250\times10^{-4}$ (val 93.919%); best AdamW $\eta=1.25\times10^{-2}$, $\lambda=8.0\times10^{-2}$ (val 94.319%); test over 5 seeds: Adam+$\ell_2$ 94.08$\pm$0.16%, AdamW 94.74$\pm$0.14% [main:1619] (94.71$\pm$0.16% at [main:1442]); RV-AdamW 94.61$\pm$0.10% and an RV with Adam+$\ell_2$ inner optimizer but AdamW's $\widehat{\eta_r}$ 94.53$\pm$0.11% at AdamW's optimal hyperparameters. Rotation of Adam+$\ell_2$ layers differs drastically; "The $\sim30\times$ range in observed rotation corresponds to a factor of $\sim1000\times$ in the learning rate" [main:590].
- **Weight Standardization / balanced rotation** (Fig `fig:layernorm_balanced`, [main:611-623, 1621-1626]): LayerNorm ResNet-18 on CIFAR-100: WS or RV significantly beats baseline; baseline has imbalanced per-neuron rotation, WS and RV balance it. Weight decay $5\times10^{-4}$, batch size 256 (base hyperparameters of the ResNet-20/CIFAR-10 setup), 90/10 split.
- **Imbalanced rotation** (Fig `fig:rotation_speed_control`, [main:625-629, 1446-1478, 1628-1631]): ResNet-18/CIFAR-10, $\eta=0.1$, batch size 256, weight decay tuned: rotating fraction $1-p$ of neurons $f\times$ slower/faster degrades performance even with tuning; $p=50\%$, $f=3$ gives about the same as half the width (93.7%).
- **Hyperparameter sensitivity** (Fig `fig:hyperparameter_sensitivity`, [main:1481-1511]): RV is stable across $\beta$, centering and neuron/layer granularity; ResNet-18/CIFAR-10 accuracy 94.5$\pm$0.4 (default), 94.3$\pm$0.2, 94.4$\pm$0.2; GPT2/Wikitext perplexity 18.5$\pm$0.42, 18.4$\pm$0.4, 18.4$\pm$0.15 (rows as in the TeX, with the labels `(y n)`, `(n c)`, `(y c)`, `(y t)`) [main:1497-1500]. Details in Table `appx:tab:hyperparameter_sensitivity` [main:1637-1654]: ResNet-18 SGD lr 1.0, 200 epochs, 5 epochs warmup, batch 256; GPT2 Wikitext wd 0.5 lr 4e-3 $\beta_2=0.95$, 15000 it, batch 55 with 3 accumulations.
- **Weight decay of zero** [main:466]: GPT training eventually diverges (at least in bfloat16) [Fig `appx:fig:adamw_vs_adam_dynamics`: ResNet-20 CIFAR-10 $\eta=0.05$, $\lambda=0$ vs $0.01$, cosine, angular updates approach zero].
- **Scale-sensitive VGG-13** (Fig `appx:fig:vgg_dynamics`, [main:1236-1264]): CIFAR-10, SGDM, $\lambda=5\times10^{-4}$: for one weight $\lambda_u$ small and standard dynamics; for another $\lambda_u$ large and predictions with $\lambda_e$ match the middle phase; $\lambda_u$ grows late in training (cross-entropy rewards large outputs) slowing rotation.

## 8. Reference code pointers

- Libraries named: TIMM [main:1515], FairSeq, NanoGPT, LLM-Baselines (`llm_baseline`) as the training code; no repository for the RVs is named in the TeX. Algorithm `alg:rotational_wrapper` (Section 4) is the only code-like description.

## 9. Notes (ours, not the paper's)

### 9a. Errors / inconsistencies in the paper

- VERIFIED: [main:301] "${\mathbb E[u]=\eta^2C}$" should be $\mathbb E[\|\bm u\|^2]=\eta^2C$ (as stated at [main:293]); the recurrence [main:299] only works with the squared norm.
- VERIFIED: [main:317-318] the momentum sum is indexed as $\sum_{k=0}^{t-1}\beta_1^{t-k}\bm g_{t-k}$ and squared as $\beta_1^{2t-2k}$; the sum $\sum_{k=0}^{t-1}\beta_1^{2t-2k}\to\beta_1^2/(1-\beta_1^2)$ as $t\to\infty$, which would not give the stated $\eta^2\frac{1-\beta_1}{1+\beta_1}C$ [main:319]. Precisely, the printed weights give $(1-\beta_1)^2\beta_1^2/(1-\beta_1^2)=\beta_1^2(1-\beta_1)/(1+\beta_1)$; the result needs weights $\beta_1^{k}$ on $\bm g_{t-k}$ (sum $\to1/(1-\beta_1^2)$, giving $(1-\beta_1)/(1+\beta_1)$). The Adam+$\ell_2$ version [main:1055] indexes it consistently ($\bm g_k$ with $\beta_1^{t-k}$) but writes $\|\bm g_k/\bm v\|^2$ for $\|\bm g_k/\sqrt{\bm v}\|^2$.
- VERIFIED: Lion derivation [main:924-926, 932] writes $\mathbb E\|\bm u\|^2=\frac{2\eta C}{\pi(\cdots)}$ with a single power of $\eta$, but $\bm u$ is $O(\eta)$ so the correct value is $\frac{2\eta^2C}{\pi(\cdots)}$ ($\bm u=-\eta\,\cdot$ stuff). As printed, [main:932] gives $\widehat{\|\bm\omega\|}^2(2\eta\lambda-\eta^2\lambda^2)=\frac{2\eta C}{\pi}(\cdots)^{-1}$, which is not [main:937] ($\sqrt{2\eta C/(\pi(2\lambda-\eta\lambda^2))}$); the final formula (and Table 1) corresponds to $\eta^2$: with $\eta^2$ the Pythagorean solve reproduces [main:937] exactly.
- VERIFIED (typo): SGDM [main:865] "$\eta^2\mathbb E[\|\alpha\bm m_{t-1}\|^2]+\mathbb E[\|\bm g_t\|^2]$" drops the $\eta^2$ on the second term (the bracket after Eq. `eq:sgd_deltag_0` should contain both).
- VERIFIED: [main:1156] defines $C_{err}$ by $\mathbb E[\|\bm g_t/\sqrt{\bm v_k}\|]=C\cdot C_{err}$ (non-squared norm) while the assumption is on the squared norm, $\mathbb E[\|\bm g_t/\sqrt{\bm v_k}\|^2]=C$ [main:293] (and $\sqrt C$ for the unsquared norm [main:1154]); the resulting $\|\bm\omega\|\approx\sqrt{\eta CC_{err}/(2\lambda)}$ [main:1158] needs the squared version.
- VERIFIED: default RV decay: "We use a default of $\beta=0.9$" [main:1312] vs "for experiments trained with our RVs we used $\beta=0.99$, unless otherwise stated" [main:1520]. (audit rotational_equilibrium-9a-6, arXiv 2305.17212v4)
- VERIFIED: the AdamW-baseline test accuracy for the 5-seed ResNet-18/CIFAR-10 setting is 94.71$\pm$0.16% at [main:1442] but 94.74$\pm$0.14% at [main:1619]; the Adam+$\ell_2$ value 94.08$\pm$0.16% agrees.
- VERIFIED (terminology): $\widehat{\eta_g}$ is called an "RMS update size" but, for a vector parameter, is defined as $\sqrt{\mathbb E\|\Delta_g\bm p\|^2}$ [main:270, 1689], i.e. $\sqrt C$ times the per-coordinate RMS; for the scalar bias ($C=1$) the two coincide [main:143].
- AMBIGUITY (approximation): validity condition [main:308] ("when $\beta_1,\beta_2$ are low compared to $a$"): $a=1-2\eta\lambda+\eta^2\lambda^2$ is very close to 1 in the paper's own settings (e.g. ResNet-20 AdamW lr $5\times10^{-2}$, wd $10^{-2}$ gives $\eta\lambda=5\times10^{-4}$, $a\approx0.999$), while $\beta_2=0.999$ is used throughout [main:1520]; the stated condition is then not met.
- AMBIGUITY: [main:590] "The $\sim30\times$ range in observed rotation corresponds to a factor of $\sim1000\times$ in the learning rate": for Adam+$\ell_2$ Table 1 gives rotation $\propto\eta^{2/3}$ at fixed $\lambda$ (30$\times$ in rotation $\Rightarrow\approx164\times$ in $\eta$); $\sim1000\times$ ($30^2=900$) matches the AdamW scaling $\propto\sqrt\eta$, so the sentence presumably refers to the equivalent AdamW learning rate. Not stated.
- SUSPECTED: [main:1611] "sweep the learning $\lambda$ in the range $2^i\cdot0.1$" (should be learning rate $\eta$); [main:1634] weight decay tuned with "$2^i\cdot\lambda$, $i\in[-64,32]$", an implausible range (likely $[-6,4]$ or similar).
- AMBIGUITY (undocumented setup): Table `tab:constraining_smd` has an "OpenWebText (25k)" row [main:433] but the setup table and D-6 only describe a 5000-iteration OpenWebText run [main:1596, 1543]; the 25k-iteration setup is not documented. Also the AdamW CIFAR-10 bs128 row lists "$\beta=0.9$" in the few-shot column [main:1569] while the few-shot result is N/A [main:427].
- Notation slip: Fig `fig:hyperparameter_sensitivity` caption says the default is "weight centering (y) and per neuron (n) scale-invariance" while the text calls the options layer (l) / neuron (c) [main:1483] and the table uses (n), (c), (t) [main:1497-1500].

### 9b. Discrepancies with our files

No note in `docs/research/` is about this paper; `tests/references.py` has no entry for it (grep found none). Related files:

- `tensor_engine/claims/schedules.py:218-303` (`WEIGHT_DECAY_EQUILIBRIUM`): part (a) (`:227-229`) states, under "updates orthogonal to the weight with constant norm $U$", $\|W_t\|^2-r_*^2=(1-\eta\lambda)^{2t}(\|W_0\|^2-r_*^2)$ with $r_*^2=\eta^2U^2/(1-(1-\eta\lambda)^2)$; this is the same algebra as the paper's recurrence/limit [main:299-304, 312] with $U^2=C$ (AdamW, TUC norm). The claim assumes $W_{t+1}=(1-\eta\lambda)W_t-\eta u_t$ with $u_t\perp W_t$ and $\|u_t\|=U$ the per-step change (`calculus.Optimizer.weight_decay`, `calculus.py:154-157`; `claims/schedules.py:226, 263`). With momentum the per-step update is not orthogonal to $W_t$, which is the paper's reason for using the TUC [main:254-262]. The premise holds for the TUC direction ($\mathbb E\|\bm u\|^2=\eta^2C$, independent of $\beta_1$, [main:293]), not for the per-step update ($\mathbb E\|\Delta_g\bm p\|^2=\eta^2C\frac{1-\beta_1}{1+\beta_1}$ for AdamW, [main:319]). If $U$ is read as the per-step norm, $r_*^2$ is too small by $k=(1-\beta_1)/(1+\beta_1)$ (reviewer simulation, $C=256$, $\eta=0.05$, $\lambda=0.02$: $\mathbb E\|W\|^2\approx319$ at $\beta_1=0$ and $307$ at $\beta_1=0.9$, paper's formula 320, claim with per-step $U$ at $\beta_1=0.9$ gives 16.8). The claim's "ratio = step/radius" equals the paper's $\widehat{\eta_r}$ (Table 1) only for $\beta_1=0$; with the claim's own $r_*$ it equals the rotational diffusion rate $\sqrt{2\eta\lambda}$ ($\widehat{\tau_r}$, Table 2) rather than $\widehat{\eta_r}=\sqrt{2\eta\lambda\frac{1-\beta_1}{1+\beta_1}}$. Split: (i) exponents at fixed $\beta_1$: no discrepancy; (ii) constants: off by $\sqrt k$ in $r_*$ and $k$ in $r_*^2$; (iii) where $1-\beta$ is scaled with the batch/duration axes (`sde.py`, $1-\beta\propto B/D$), a per-step reading would add a spurious $(1-\beta)^{1/2}$ to $r_*$, an exponent-level issue; the claim's batch/duration clause ("step = per-step injected noise $\sqrt\tau$") is ambiguous here.
- `tensor_engine/claims/schedules.py:233-235` part (c) (on a fixed-radius sphere coupled decay is a pure LR rescaling, "its radius replaces it") vs this paper's RVs, which also keep the norm fixed and need no decay but keep $\lambda$ as a hyperparameter because it scales the rotation $\eta_r$ relative to the bias/gain update $\eta_g$ [main:526-527]. The two statements are compatible if the RV's rotation $\widehat{\eta_r}(\eta,\lambda)$ is read as the sphere's per-step angle; the paper does not discuss a separate LR for the sphere weights.
- `docs/research/frontier_deepseek_v4.md:291-293` applies "RMS(W)_eq ≈ γ·sqrt(η/(2λ))" with time constant $1/(\eta\lambda)$ to Muon with RMS-matched updates (it already hedges with "if update directions across steps are uncorrelated"). The formula is the paper's AdamW result $\widehat{\|\bm\omega\|}=\sqrt{\eta C/(2\lambda)}$ divided by $\sqrt C$ [Table 1]; the paper does not analyse Muon. The paper gives the convergence as $a^i$ with $a=1-2\eta\lambda+\eta^2\lambda^2$ for $\mathbb E[\omega_i^2]$ [main:303-304] (a $1/(2\eta\lambda)$-step time constant for the squared norm, $1/(\eta\lambda)$ for the norm, our reading; the paper does not state a time constant).
- `CLAUDE.md` derivation recipe step 6 ("Weight decay keeps decay the same size as the update") and `tensor_engine/sde.py:444` (decay per unit SDE time fixed) are consistent with the paper's finding that equilibrium rotation depends on $\eta\lambda$ (AdamW/SGDM/Lion) and, for Adam+$\ell_2$, on $\eta^2\lambda$ and the gradient scale [main:1067]. The paper's equilibrium requires scale-invariance and noise-dominated (random-walk) updates; neither is a stated assumption of the engine's claim (which assumes orthogonality of the update to the weight only).
- `docs/research/frontier_deepseek_v4.md:291-293` reads the equilibrium per-entry RMS as gradient-scale independent; in the paper that holds for AdamW and Lion, while SGDM and Adam+$\ell_2$ equilibria depend on the gradient scale [Table 1, main:1047].
