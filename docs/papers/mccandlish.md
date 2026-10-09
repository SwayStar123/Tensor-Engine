# An Empirical Model of Large-Batch Training
arXiv 1812.06162v1 · Sam McCandlish, Jared Kaplan, Dario Amodei, OpenAI Dota Team · source: `references/papers/mccandlish/main.tex`

Anchor convention: `[tex:N]` = `references/papers/mccandlish/main.tex:N`.

## Scope

- The paper relates minibatch gradient noise to the useful batch-size limit for SGD-like training and tests the resulting model on supervised, generative and reinforcement-learning tasks [tex:71-96,259-275].
- Its local calculation is a second-order Taylor approximation, not an exact model of a general loss [tex:141-150,222]. Training examples are assumed independent, or sampled with replacement; without-replacement finite-dataset sampling has a different variance factor [tex:128-138].

## Local quadratic calculation

- With true gradient $G$, Hessian $H$, per-example gradient covariance $\Sigma$, and batch size $B$, the estimated gradient has mean $G$ and covariance $\Sigma/B$ [tex:128-138].
- Expanding $L(\theta-\epsilon V)$ to second order and setting $V=G_{\rm est}$ gives
  $$\mathbb E[L(\theta-\epsilon G_{\rm est})]=L(\theta)-\epsilon|G|^2+\frac{\epsilon^2}{2}\left(G^THG+\frac{\operatorname{tr}(H\Sigma)}B\right).$$
  [tex:141-152]
- Minimising that quadratic gives
  $$\epsilon_{\rm opt}(B)=\frac{\epsilon_{\rm max}}{1+\mathcal B_{\rm noise}/B},\qquad
  \mathcal B_{\rm noise}=\frac{\operatorname{tr}(H\Sigma)}{G^THG},$$
  with $\epsilon_{\rm max}=|G|^2/(G^THG)$ and predicted optimal loss improvement $\Delta L_{\rm opt}(B)=\Delta L_{\rm max}/(1+\mathcal B_{\rm noise}/B)$ [tex:148-165]. The paper writes improvement as a positive magnitude, whereas the engine's loss-change claim uses a negative sign.
- Thus progress is approximately linear in $B$ when $B\ll\mathcal B_{\rm noise}$ and saturates when $B\gg\mathcal B_{\rm noise}$; the transition is near $B=\mathcal B_{\rm noise}$ [tex:179-183].
- Under the explicitly described unrealistic perfectly-conditioned approximation $H\propto I$, the simplified scale is $\mathcal B_{\rm simple}=\operatorname{tr}(\Sigma)/|G|^2$ [tex:185-194].

## Full-run trade-off

- After averaging the local model over training, the paper states
  $$\frac S{S_{\min}}-1=\left(\frac E{E_{\min}}-1\right)^{-1},$$
  where $S$ is optimization steps and $E$ is processed examples at a fixed batch size; it defines $\mathcal B_{\rm crit}=E_{\min}/S_{\min}$ and predicts agreement with an appropriately averaged noise scale [tex:197-209].
- At $B=\mathcal B_{\rm crit}$, both normalized overheads equal one: twice the minimum examples and twice the minimum steps [tex:211].
- This full-run relation is presented as the result of averaging the varying local relation, not by assuming a constant noise scale or constant progress throughout a run [tex:199-209]. The paper explicitly notes that the noise scale varies substantially during training [tex:209,246].

## Caveats relevant to the engine

- The derivation is local, assumes the learning rate maximizes expected one-step improvement, and uses a quadratic approximation; it does not address generalization [tex:214-223].
- The paper reports the model as a useful guide for momentum, Adam and RMSProp, but the displayed derivation is for a minibatch gradient step and does not derive the engine's optimizer-specific SDE rules [tex:168,269-275].
- The engine's exact-quadratic formal claim strengthens the paper's approximate Taylor premise so that its equality is exact. Its constant-noise-scale derivation of the full-run hyperbola is an independent sufficient condition, not the paper's stated averaging argument.

## Attribution audit

- `tensor_engine/claims/schedules.py` correctly reproduces the one-step expected loss, optimal step and Hessian-weighted noise scale, after accounting for its signed loss-change convention [tex:146-165].
- Its full-run trade-off has the same algebraic form as the paper [tex:201-208], but the claim's constant-$\mathcal B_{\rm noise}$ and constant-progress premise is the engine's stronger construction rather than a premise stated by McCandlish et al.
- `tensor_engine/probes.py` implements the paper's two-batch estimator for the simplified noise scale; the source derives the estimator by eliminating the true gradient and covariance from measurements at two batch sizes [tex:415-428].
