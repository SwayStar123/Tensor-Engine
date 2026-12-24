# Learning Rate Transfer and Feature Learning Across Depth for Constrained Spectral Optimizers: Complete Scion
arXiv 2611.15291v1 · Eline Pot, Laurent Lefebvre, Mathieu Segond, Antonio Silveti-Falls (TMLR 2026) · source: references/papers/complete_scion/main.tex (`00README.json` `toplevel`; `\input`s `sec-intro`, `sec-related`, `sec-analysis`, `sec-conclusion`, `sec-appendix`, plus `TMLR/` preambles)

Anchor convention: `[X:N]` = line N of a file under `references/papers/complete_scion/`: `m` = `main.tex`, `s1` = `sec-intro.tex`, `s2` = `sec-related.tex`, `a` = `sec-analysis.tex`, `c` = `sec-conclusion.tex`, `P` = `sec-appendix.tex`. Dead text: the `\iffalse` duplicate of the ResNet figure [a:187-194]. Figures are PDFs; no number is read off them.

## 1. Scope and setting

- Optimizers: Scion (stochastic conditional gradient, constrained) and uScion (unconstrained), with per-layer linear minimization oracles (LMOs) [a:38-94]; a projected variant pScion (spectral clipping) [a:793-829].
- Claimed: CompleteP's desiderata hold for Scion and uScion with residual multiplier $L^{-\alpha}$, $\alpha\in[\tfrac12,1]$, and hidden LR $\gamma\propto L^{\alpha-1}$ [a:247-251]; width transfer for Scion and uScion [a:771-776]; an upper bound only for pScion [a:839-850]. The contributions list says $\alpha\in\{\tfrac12,1\}$ [s1:58].
- Scaling axes: depth $L$ (residual net, any widths in the statements) and width (MLP at fixed $L=\Theta(1)$) separately [a:702-712]; joint width-depth transfer is empirical only [a:908-909]. Batch size 1 in the analysis [a:279]; momentum set to 0 [a:393]. No batch or duration rule. The conclusion remarks that the results can also apply to Muon if its Adam-updated parts are scaled to match [c:12].
- What the theorems show is the size of one step's feature change, not optimality of a learning rate (§5). "Complete feature learning" singles out $\alpha=1$ by CompleteP's criterion and experiments; no proof [a:559-583].

## 2. Notation and definitions

- Parameters $\theta^{(\ell)}$, $\ell=0..L+1$; constraint set $\mathcal D=\prod_\ell\{\lVert\theta^{(\ell,k)}\rVert\le\rho^{(\ell,k)}\}$ [a:10-24]. $\mathrm{lmo}(s)\in\arg\min_{\nu\in\mathcal D}\langle s,\nu\rangle$, scale invariant [a:84-89].
- SCG: $M_t=(1-\beta_t)\nabla\mathcal L+\beta_tM_{t-1}$, $\Theta_{t+1}=(1-\gamma_t)\Theta_t+\gamma_t\,\mathrm{lmo}(M_t)$; uSCG: $\Theta_{t+1}=\Theta_t+\gamma_t\,\mathrm{lmo}(M_t)$ [a:47-80]. Weight decay is read as an instance of the constrained variant [a:42].
- Residual net [a:165-171]: $h^{(0)}=W^{(0)}x$, $h^{(\ell)}=Z^{(\ell)}h^{(\ell-1)}+L^{-\alpha}\mathcal F_\ell(h^{(\ell-1)})$, $f=W^{(L+1)}\phi(h^{(L)})$; $Z^{(\ell)}\in\mathbb R^{d_\ell\times d_{\ell-1}}$ is a **learned** matrix on the residual stream (identity shortcut generalised) [a:174, a:270-271]. Analysis takes $\mathcal F_\ell=W^{(\ell)}\phi$ [a:265-269]. Biases omitted; "scaled in the same way as the weight matrices" [a:274]. The main transfer experiments set $Z=I$; $Z$ is learned in appendix sweeps and alignment experiments [a:618-619, P:1486-1522, P:1631-1632].

## 3. Assumptions

- **Init** semi-orthogonal or Gaussian (no variance given), from which $\lVert W^{(\ell)}\rVert_{S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$ and $\lVert\Delta W^{(\ell)}\rVert_{S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$; same for $Z$ [a:282-294]. The analysis takes the spectral LMO at every layer, ends included; sign ends are only called "also viable" [a:283-284]. $\lVert x\rVert_2=\Theta(\sqrt{d_{in}})$ [a:297].
- $\lVert\phi(h)\rVert_2=\Theta(\lVert h\rVert_2)$ [a:299-305]; alignment $\lVert Wv\rVert=\Theta(\lVert W\rVert_{S_\infty}\lVert v\rVert)$ for $v\in\{h,\phi(h)\}$, any step, $W$ and $Z$ [a:307-322].
- **Depth non-cancellation** [a:324-372]: the two terms of $h^{(\ell)}$, of $\Delta h^{(\ell)}$, of $W_{t+1}=W_t+\Delta W$ (squared spectral norms), and of the SCG step (current weight vs LMO) add without cancelling.
- **Width non-cancellation** [a:735-765]: same for $-\gamma W+\gamma\,\mathrm{lmo}$ and for the three terms of $\Delta h^{(\ell)}$.
- Appendix CompleteP-style analysis: hidden states correlated across steps, normalised gradients aligned across layers and uncorrelated across steps [P:1393-1409].

## 4. Rules / parameterization tables

Table `tab:scion_rules` [a:128-158], norms Sign → Spectral → Sign; $M^{(\ell)}=U\Sigma V^\top$:

| | Embedding $\ell=0$ | Hidden $\ell\in[1,L]$ | Un-embedding $\ell=L+1$ |
|---|---|---|---|
| Norm [a:140] | Sign | $S_\infty$ | Sign |
| LMO [a:142] | $-\rho_e\frac1{d_{in}}\mathrm{sign}(M)$ | $-\rho_h\sqrt{d_\ell/d_{\ell-1}}\,UV^\top$ | $-\rho_u\frac1{d_L}\mathrm{sign}(M)$ |
| LR $\gamma_\ell$ [a:144] | $\gamma_\text{base}$ | $L^{\alpha-1}\gamma_\text{base}$ | $\gamma_\text{base}$ |
| uScion step [a:147] | $\gamma_\ell\,\mathrm{lmo}$ | $\gamma_\ell\,\mathrm{lmo}$ | $\gamma_\ell\,\mathrm{lmo}$ |
| Scion step [a:149-155] | $\gamma_\ell(\mathrm{lmo}-W)$ | $\gamma_\ell(\mathrm{lmo}-W)$ | $\gamma_\ell(\mathrm{lmo}-W)$ |

- Learned stream matrices: $\gamma_Z={\gamma_Z}_\text{base}L^{-1}$, independent of $\alpha$ [a:247-250, a:533-540]. Embedding and un-embedding LRs have no depth factor [a:252-257].
- Branch multiplier $L^{-\alpha}$, $\alpha\in[\tfrac12,1]$ [a:167, a:247].
- **Decay** is only the SCG contraction: per step $\gamma_\ell$, so $\propto L^{\alpha-1}$ for hidden $W$, $L^{-1}$ for $Z$, none for uScion [a:378-391]. No separate weight-decay rule.
- Norm choices: Spectral → Spectral → Sign for images, ColNorm → Spectral → Sign for one-hot inputs, cited from Scion's Recommendation 3.1 [a:133]; Sign → Spectral → Sign with tied embedding/un-embedding [P:49].
- **Radii** $\rho$: no scaling rule. Protocol: tune $\gamma$ and a ratio $a$ (radii $(a,1,a)$) on a small model and reuse at larger width and depth; "preliminary empirical" [a:857-874].
- **Not specified**: column-norm LMO factors; rules for attention scores, norm gains, tied weights' depth behaviour; batch or duration.

## 5. Theorems, lemmas, propositions

- **Desideratum 1** [a:219-227]: $\frac1{d_\ell}\lVert h^{(\ell)}\rVert^2=\Theta(1)$ and $\lVert f\rVert^2=\mathcal O(1)$ as $d_\ell,L\to\infty$.
- **Desideratum 2** [a:231-243]: $\frac1{\sqrt{d_\ell}}\lVert\Delta_{\theta^{(\ell)}}h^{(\ell)}\rVert=\Theta(1/L)$ per block; $\frac1{\sqrt{d_0}}\lVert\Delta W^{(0)}x\rVert$ and $\frac1{\sqrt{d_{out}}}\lVert\Delta W^{(L+1)}h^{(L)}\rVert$ both $\Theta(1)$. A footnote says CompleteP instead states $\frac1{d_\ell}\lVert\Delta h^{(\ell)}\rVert^2=\Theta(1/L)$ [a:232].
- **Prop. 1** (`prop:des1`): D1 for Scion and uScion [a:401-437]; full proof with a martingale control of the constants [P:343-452].
- **Prop. 2** (`prop:des2`): D2 under §4's LRs, step 1 [a:445-537, P:463-784]; an induction claims every step $t$ [P:786-878].
- **Desideratum 3** (width) [a:716-725]: $\lVert h^{(\ell)}\rVert^2,\lVert\Delta h^{(\ell)}\rVert^2=\Theta(d_\ell)$.
- **Prop. 3** (`prop:width_scion`): D3 for Scion and uScion at width-independent $\gamma$ [a:773-776]; proof by recursion over layers [P:894-1213].
- **Lemma** (norm control): $\lVert\mathrm{clip}_{[a,b]}(A)v\rVert^2=\Theta(\lVert v\rVert^2)$ [P:1220-1247].
- **Prop. 4** (`prop:width_projected_scion`): pScion $\lVert\Delta h^{(\ell)}\rVert^2=\mathcal O(d_\ell)$; for $d_\ell,d_{\ell-1}$ of the same order [P:1334]; no lower bound, and the non-cancellation it would need fails for small $\gamma$ [a:839-850, P:1343-1370].
- **Prop.** (CompleteP-style, uScion): $\frac1{d_L}\lVert\Delta h^{(L)}_t\rVert^2=\Theta(1)$ at every $t$ [P:1412-1451].

## 6. Derivation logic

- A batch-1 gradient is rank one, so the spectral LMO is $-\rho\sqrt{d_\ell/d_{\ell-1}}\,\hat g\,\hat\phi^\top$ [P:283-304]; a block's own change is then $-L^{-\alpha}\gamma\rho\sqrt{d_\ell/d_{\ell-1}}\,\lVert\phi\rVert\,\hat g$, of RMS $\Theta(\gamma L^{-\alpha})$. Setting it to $1/L$ gives $\gamma\propto L^{\alpha-1}$; $Z$ has no $L^{-\alpha}$, hence $\gamma_Z\propto L^{-1}$ [a:527-536].
- The SCG decay term $\gamma W\phi$ has the same size as the LMO term, so the exponents are those of uScion [a:479-500, P:671-704].
- Width: the LMO factor $\sqrt{d_\ell/d_{\ell-1}}$ already gives the spectral condition, so $\gamma$ is width-free [a:728-733].

## 7. Empirical claims

- nanoGPT (modded, tied embedding) on FineWeb: width 768, batch 512, 5100 steps, radii 3000/50/3000, depths 2-32 [P:49, P:80-104]. LR optima align for $\alpha=1$ and $\alpha=\tfrac12$ (3 seeds); quoted validation-loss gaps at the deepest model are 0.024% and 0.037% [a:631-649]. $\alpha=1$ alone lowers loss with depth (1 seed) [a:585-591].
- MLP-Mixer/CIFAR-10 (radii 25/25/500, 3 seeds): optima less aligned, up to 6.3% gap at $\alpha=\tfrac12$ [a:660-679, P:159-179]. DeiT/ImageNet Scion $\alpha=1$, 2 seeds, 82.3% at depth 12 [a:684-690].
- Without any depth LR factor (on $\gamma$ or $\gamma_Z$) at $\alpha=\tfrac12$ ($Z$ learned, 1 seed) the optimal LR shifts with depth [P:1503-1523]; with it and $\alpha=1$, learned-$Z$ curves align [P:1486-1500].
- Width transfer on a depth-3 nanoGPT (Shakespeare-char), Scion, uScion, pScion, radii 1/3/10 [a:780-791, P:130-156]. In the transformers, $Q,K,V$ and MLP matrices are orthogonalised separately [a:627]. Radius-ratio and joint width-depth transfer: preliminary [a:878-923].
- Linearisation distance (MNIST, one step, 50 seeds): $\alpha=\tfrac12$ approaches its linearisation at rate $1/\sqrt L$; only $\alpha=1$ is "complete and stable" [a:606-614, P:182-198].

## 8. Reference code

github.com/elinepot/CompleteSCION [m:53]; nanoGPT and DeiT code adapted from Pethick et al. [a:622, P:77].

## 9. Notes (ours)

### 9a. Errors and inconsistencies in the paper

1. **VERIFIED, $\Theta$ constants compound over depth.** The product of per-layer $\Theta(\lVert Z\rVert^2)$, $\Theta$-alignment factors is replaced by $d_\ell/d_0$ [a:412-424, P:399-412]; the remark answers the compounding concern by assuming constants uniform in $\ell,L$ [P:357]. Uniformity is not enough: at equal widths $Z=2Q$ ($Q$ orthogonal), or Gaussian $Z$ with entry variance $4/d$, has uniform $\Theta(1)$ constants and $\lVert h^{(L)}\rVert^2$ grows like $4^L$. The control that follows [P:359-395] writes $r_\ell=1+2L^{-\alpha}c_\ell+L^{-2\alpha}s_\ell$, which holds only for $Z=I$, not the learned $Z$ of the statement [a:167]. The argument needs $\lVert Z^{(\ell)}h\rVert=\sqrt{d_\ell/d_{\ell-1}}\,\lVert h\rVert$ without a constant (e.g. $Z=I$).
2. **VERIFIED, $\lVert\Delta W\rVert$ drops $\gamma$.** [a:288-292] assumes $\lVert\Delta W\rVert_{S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$, but $\Delta W=\gamma\,\mathrm{lmo}$ [a:383], of norm $\gamma\rho\sqrt{d_\ell/d_{\ell-1}}$ with $\gamma\propto L^{\alpha-1}$. The any-step induction uses the assumed form [P:826-843]: the constant in $\lVert Z_t\rVert^2,\lVert W_t\rVert^2$ may double at each step, and the product over layers then drops it [P:855-873], so no $L$-uniform bound follows (as in item 1).
3. **VERIFIED, init norm.** "Semi-orthogonal or Gaussian" is said to give $\lVert W\rVert_{S_\infty}=\Theta(\sqrt{d_\ell/d_{\ell-1}})$ [a:283-289]. A semi-orthogonal matrix has norm 1; with $d_\ell=d_{out}$ fixed and $d_{\ell-1}=n$ the claim needs $n^{-1/2}$. A rescaling (and a Gaussian variance) is missing.
4. **VERIFIED, norm-control lemma** [P:1220-1247]. The lower bound $a^2\lVert v\rVert^2$ is vacuous at $a=0$ (the alignment experiment's interval is $[0,1]$ [P:238]) and false for wide $A$: with more columns than rows, $v$ in the null space gives $\mathrm{clip}(A)v=0$ for any $a$. Prop. 4 uses only the upper bound.
5. **VERIFIED, width proof base case.** The layer recursion starts from $\lVert\Delta x\rVert=0$ at $\ell=1$ [P:1114-1125], but layer 1's input is $\phi(h^{(0)})$, $h^{(0)}=W^{(0)}x$, which the step changes [a:706-707]. By D2 that change is $\mathcal O(\gamma^2d_0)$, so the bound's order survives with another constant.
6. **SUSPECTED, embedding sign LMO on token inputs.** $\rho_e\frac1{d_{in}}\mathrm{sign}$ [a:142] gives $\Theta(1)$ feature change for dense $x$ with $\lVert x\rVert_1\sim d_{in}$; for one-hot $x$, $\lVert\Delta W^{(0)}x\rVert/\sqrt{d_0}\sim\rho_e/d_{in}$ (vocabulary-dependent). One-hot violates $\lVert x\rVert=\Theta(\sqrt{d_{in}})$ [a:297], yet the language experiments use Sign embeddings [P:49]. Scion's $1\to\infty$ one-hot LMO is unscaled (`scion.md` §4.4).
7. **VERIFIED, proofs do not cover the table's end layers.** Table §4 uses Sign for embedding and un-embedding [a:140-144], but the D1/D2 proofs use spectral LMOs $\sqrt{d_0/d_{in}}$, $\sqrt{d_{out}/d_L}$ there [P:307-324, P:593-611, P:720-779]. The sign variant is asserted, not proved [a:283-284].

### 9b. Against our files

`docs/papers/scion.md:13` records that Scion itself derives no depth rule; this paper adds one.

1. **Hidden depth LR AGREES**: Muon LR $L^{\alpha-1}$ at $\alpha=1$ and at imposed $\frac12$, end layers depth-free (`tests/test_depth.py::test_muon_depth_lr_and_decay_against_complete_scion`).
2. **Learned stream matrix AGREES**: $Z=I+D$ (zero-init $D$, multiplier 1) takes Muon LR $L^{-1}$ at both $\alpha$, matching $\gamma_Z\propto L^{-1}$ (`::test_a_learned_stream_matrix_takes_lr_one_over_L`). Its decay is not compared: SCG contracts $Z$, identity included.
3. **Weight decay at $\alpha=\frac12$ differs**: SCG contracts by $\gamma_\ell$ per step; the engine keeps lr·wd depth-free. This is the CompleteP decay disagreement. At $\alpha=1$ and at the end layers they agree (the test of item 1).
4. **Width AGREES** (vocabulary fixed): sign descent (`LION`) at the end layers and Muon inside give the LMO factors $n^0$, $n^0$, $n^{-1}$ (`::test_sign_ends_and_muon_hidden_match_complete_scion_across_width`). The one-hot vocabulary factor is not recorded (9a.6).
5. **Optimizer.** No conditional-gradient transform; SCG equals an orthogonal or sign step with decoupled decay, and `SpectralBall` (`tensor_engine/calculus.py:3803`) clips at the init spectral norm.

Engine comparison (adjudicated 2026-12-24): AGREES on depth LRs including $Z$ and on width; decay at $\alpha=\frac12$ is the known CompleteP disagreement. Recorded as `COMPLETE_SCION_ALPHA_HALF` / `_ALPHA_ONE`, `_WIDTH` and `DEPTH_COHERENCE_CLAIMS["COMPLETE_SCION", "multiplier"]` in `tests/references.py`.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`complete_scion/sec-analysis.tex`:

```tex
\textbf{Scaled LR} $\gamma_\ell$ & $\gamma_{\text{base}}$ & & $\textcolor{cyan}{L^{\alpha-1}}\gamma_{\text{base}}$ & & $\gamma_{\text{base}}$ \\ % [a:144]
\textbf{LMO} $\lmo (M^{(\ell)})$ & $-\rho_{e} \textcolor{Green}{\frac{1}{d_{\text{in}}}} \text{sign}(M^{(0)})$ & & $-\rho_{h} \textcolor{Green}{\sqrt{\frac{d_\ell}{d_{\ell -1}}}}U^{(\ell)}{V^{(\ell)}}^\top$ & & $-\rho_{u} \textcolor{Green}{\frac{1}{d_L}} \text{sign}(M^{(L+1)})$ \\ % [a:142]
\makecell[l]{\textbf{\bScion Update} \\ $\Delta W^{(\ell)} = \gamma_\ell ( \lmo(M^{(\ell)})-W^{(\ell)})$} % [a:149]
h^{(\ell)} &= Z^{(\ell)} h^{(\ell - 1)} + L^{-\alpha} \mathcal{F}_\ell (h^{(\ell - 1)} ; \theta_{\mathcal{F}}^{(\ell)}) % [a:169]
\gamma = \gamma_{\text{base}} L^{\alpha-1} \quad \text{ and } \quad \gamma_Z = {\gamma_Z}_{\text{base}} L^{-1}. % [a:249]
This criterion is not necessary for hyperparameter transfer, but it distinguishes $\alpha=1$ from the other values in $[\nicefrac{1}{2}, 1]$ as the only value for which the dynamics stay non-linear in its parameter, for every scale. % [a:561]
```
