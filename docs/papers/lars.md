# Large Batch Training of Convolutional Networks (LARS)
arXiv 1708.03888v3 · Yang You, Igor Gitman, Boris Ginsburg · source: `references/papers/lars/main.tex` (the only content file; `main.bbl` is the bibliography)

Anchor convention (relative to `references/papers/lars/`): `[L:N]` = `main.tex:N`. Lines starting with `%` and `\iffalse ... \fi` blocks (the template author block [L:34-55] and the tables and text at [L:425-560]) are not transcribed.

## 1. Scope and setting

- Optimizer paper: Layer-wise Adaptive Rate Scaling (LARS) for data-parallel synchronous SGD with large batches [L:83-84, L:98].
- Models: AlexNet, AlexNet-BN (Local Response Normalization replaced by Batch Normalization) and ResNet-50 v1, on ImageNet, batch 512 to 32K [L:96, L:135, L:295, L:355].
- Scaling axes: batch size at fixed number of epochs (100 epochs AlexNet, 90 ResNet-50) [L:296, L:378]; longer training at B=32K [L:389-408]. No width, depth, or parameterization content.
- No theorem or proof in the paper. Everything is empirical or heuristic.

## 2. Notation and definitions

- $B$ mini-batch size, $x_i$ samples, $w$ weights, $L(x_i,w)$ loss, $N$ compute units each with $B/N$ samples [L:102, L:107]. Plain SGD: $w_{t+1}=w_t-\lambda\frac1B\sum_{i=1}^B\nabla L(x_i,w_t)$ with $\lambda$ the LR [L:104]. The symbol $\lambda$ is later reused as the layer's local LR [L:230-236].
- Layer $l$: $w^l$ weights of layer $l$; the norm table treats biases and weights separately ("*.w" weights, "*.b" biases) [L:199, L:208].
- $\gamma$ global LR, $\lambda^l$ local LR of layer $l$, $\eta<1$ "trust" coefficient, $\beta$ weight decay, $m$ momentum, $v$ momentum buffer, $\gamma_0$ base LR, $T$ number of steps [L:232-236, L:244, L:252-253]. Norms are $L_2$ ($\|\cdot\|$ of weights and gradients) [L:199].

## 3. Assumptions

- Linear-scaling heuristic: "assuming that $\nabla L(x_j,w_{t+1})\approx L(x_j,w_t)$" (gradient unchanged between consecutive steps) [L:119].
- "when batch is very large, the stochastic gradients become very close to true gradients, so increasing the batch does not give much additional gradient information comparing to smaller batches" [L:390].
- Informal: the ratio $\|w\|/\|\nabla L(w)\|$ too high implies instability, too low implies slow weight change [L:98]. No formal assumptions.

## 4. Rules / parameterization

### 4.1 Large-batch recipes the paper starts from
- Linear LR scaling (Krizhevsky): "when you increase the batch $B$ by $k$, you should also increase LR by $k$ while keeping other hyper-parameters (momentum, weight decay, etc) unchanged" [L:109]; justification with two steps of batch $B$ versus one of $2B$ and $\lambda_2=2\lambda$ [L:110-119].
- Square-root scaling is mentioned as "less aggressive" (Hoffer et al., with Ghost Batch Normalization, AlexNet B=8K, 53.93% vs baseline 58%) [L:124].
- Warm-up (Goyal et al.): "training starts with small LR, and then LR is gradually increased to the target. After the warm-up period (usually a few epochs), you switch to the regular LR policy ("multi-steps", polynomial decay etc)" [L:125, L:93]. Paper's warm-up: AlexNet LR starts at 0.001 and is increased linearly to the target over 2.5 epochs [L:133 footnote]; later tables use 2 or 5 epochs [L:320, L:332, L:378].
- Linear scaling reported to diverge for AlexNet above 2K [L:96, L:121].

### 4.2 LARS
- Per-layer step: $\triangle w^l_t=\gamma\lambda^l\nabla L(w^l_t)$ [L:232]. Local LR via a trust coefficient: $\lambda^l=\eta\times\frac{\|w^l\|}{\|\nabla L(w^l)\|}$ [L:236], "$\eta$ defines how much we trust the layer to change its weights during one update", $\eta<1$ [L:234, L:239]. Consequence stated: "the magnitude of the update for each layer doesn't depend on the magnitude of the gradient anymore" [L:243].
- With weight decay: $\lambda^l=\eta\times\frac{\|w^l\|}{\|\nabla L(w^l)\|+\beta\|w^l\|}$ [L:246].
- Algorithm `algo:lars` (SGD with LARS, "Example with weight decay, momentum and polynomial LR decay") [L:250-264]: parameters base LR $\gamma_0$, momentum $m$, weight decay $\beta$, LARS coefficient $\eta$, steps $T$ [L:252]; init $t=0,v=0$ [L:253]; for each layer $l$: $g_t^l\leftarrow\nabla L(w_t^l)$ [L:255]; $\gamma_t\leftarrow\gamma_0(1-\frac tT)^2$ [L:256]; $\lambda^l\leftarrow\frac{\|w_t^l\|}{\|g_t^l\|+\beta\|w_t^l\|}$ [L:257]; $v_{t+1}^l\leftarrow mv_t^l+\gamma_{t+1}\lambda^l(g_t^l+\beta w_t^l)$ [L:258]; $w_{t+1}^l\leftarrow w_t^l-v_{t+1}^l$ [L:259].
- Differences to Adam / RMSProp stated: "LARS uses a separate learning rate for each layer and not for each weight, which leads to better stability. And second, the magnitude of the update is controlled with respect to the weight norm for better control of training speed" [L:98].
- No $\epsilon$, no Adam betas. LARS "as a private case of block-diagonal re-scaling" of `lafond2017diagonal` [L:241].

### 4.3 Hyperparameters used
| Quantity | Value | Anchor |
|---|---|---|
| Trust coefficient $\eta$ | 0.001 (all LARS runs) | [L:296] |
| Momentum | 0.9 | [L:296, L:378] |
| Weight decay | 0.0005 (AlexNet, AlexNet-BN); 0.0001 (ResNet-50) | [L:296, L:378] |
| LR decay | polynomial, power 2 | [L:132, L:296, L:378] |
| Epochs | 100 (AlexNet, AlexNet-BN LARS runs); baselines AlexNet-BN 128; ResNet-50 90 | [L:132, L:138, L:296, L:378] |
| Baselines | AlexNet B=512, momentum 0.9, LR 0.01, poly(2), 100 epochs; AlexNet-BN B=512 base LR 0.02, wd 0.0005, 128 epochs; ResNet-50 B=256, $\gamma=0.2$ | [L:132, L:138, L:369] |
| Warm-up | AlexNet LARS: 2 epochs; AlexNet-BN LARS: 5 epochs; ResNet-50 LARS: 5 epochs | [L:320, L:332, L:371-373, L:378] |

### 4.4 Learning rate versus batch size (empirical, no rule stated)
- Plain SGD AlexNet (warm-up 2.5 epochs) [L:147-165]: B=512, LR 0.02, 58.8%; B=4096: LR 0.04 / 0.05 / 0.06 / 0.07 gives 53.0 / 53.1 / 51.6 / 0.1; B=8192: LR 0.02 / 0.03 / 0.04 / 0.05 gives 29.8 / 44.8 / 43.1 / 0.1.
- Plain SGD AlexNet-BN (no warm-up) [L:169-185]: B=512 LR 0.02, 60.2%; B=4096 best LR 0.18 (58.9%); B=8192 best LR 0.30 (58.0%).
- LARS AlexNet [L:322-326]: B=512 LR 2 (58.7%); 4K LR 10 (58.5); 8K LR 10 (58.2); 16K LR 14 (55.0); 32K TBD. LARS AlexNet-BN [L:334-338]: 512 LR 2 (60.2); 4K 10 (60.4); 8K 14 (60.1); 16K 23 (59.3); 32K 22 (57.8). LARS ResNet-50 (LR policy LARS+poly(2), $\gamma$) [L:369-373]: B=256 $\gamma=0.2$ no LARS (73.0); 8K 0.6 (72.7); 16K 2.5 (73.0); 32K 2.9 (72.3). Here $\gamma$ is the global LR $\gamma_0$ of Algorithm `algo:lars`.
- Wide LR window: "for Alexnet-BN with B=16K LRs from [13;22] give the accuracy $\approx59.3$, for B=32k, LRs from [17,28] give $\approx57.5$" [L:343].

## 5. Theorems, lemmas, propositions

None.

## 6. Derivation logic / heuristics

- Observation: the weight-to-gradient norm ratio varies a lot between layers and between weights and biases (AlexNet-BN after one iteration: conv1.w 5.76, fc6.w 1345) [L:199, L:208-223]; it "is high during the initial phase, and it is rapidly decrease after few epochs" [L:228]; with standard SGD, when $\lambda$ is large "the update $\|\lambda\nabla L(w_t)\|$ can become larger than $\|w\|$, and this can cause the divergence" [L:199]. "If LR is large comparing to the ratio for some layer, then training may becomes unstable. The LR warm-up attempts to overcome this difficulty by starting from small LR, which can be safely used for all layers" [L:228].
- LARS fixes the update's size relative to the weight norm per layer ($\gamma\eta\|w^l\|$ without decay or momentum, from [L:232, L:236]) instead of warming up.
- BN allows large LRs even without warm-up and widens the range of LRs with good accuracy [L:139].
- Remaining 2.2% gap for AlexNet-BN at B=8K is not a generalization gap: train-test loss gaps at B=256 and B=8K do not differ; "caused by the low training" [L:187].
- At very large batch, accuracy is recovered by training longer [L:390].

## 7. Empirical claims

- AlexNet: B=4K best accuracy 53.1% (LR 0.05), B=8K 44.8% (LR 0.03) with linear scaling plus warm-up; baseline B=512 58% [L:96, L:132-133]. AlexNet-BN: B=4K 58.9% (LR 0.18), B=8K 58% (LR 0.3) [L:139]; BN reduces the B=8K accuracy gap from 14% to 2.2% [L:96].
- With LARS: B=8K matches the B=512 baseline for both networks; AlexNet-BN loses 0.9% at B=16K and "~2.6%" at B=32K [L:299]. Tables [L:322-338] above.
- ResNet-50 (baseline 73%, minimal augmentation, single-crop test; paper notes published SOTA 75%) [L:355-357]: B=32K gives 72.3%, "almost the same (-0.7%) accuracy as baseline" [L:387].
- Epochs vs accuracy, AlexNet-BN B=32K [L:399-404]: 100 epochs 57.8; 125 59.2; 150 59.5; 175 59.5; 200 59.9. Claim: "accuracy can be recovered completely by just training longer" [L:390].
- Abstract: "scaled Alexnet up to a batch size of 8K, and Resnet-50 to a batch size of 32K without loss in accuracy" [L:84]; intro: "trained Alexnet-BN and Resnet-50 with B=32K without accuracy loss" [L:98]; conclusion: "extended scaling of Alexnet and Resnet-50 to B=32K" [L:416].

## 8. Reference code pointers

- `https://github.com/borisgin/nvcaffe-0.16` (LARS implementation details) [L:265]; AlexNet-BN model definition `https://github.com/borisgin/nvcaffe-0.16/tree/caffe-0.16/models/alexnet_bn` [L:136]; BVLC AlexNet [L:132]; training logs `https://people.eecs.berkeley.edu/~youyang/publications/batch` [L:357]. Large batches (16K, 32K) emulated with `iter_size` accumulation on NVIDIA DGX1 [L:296-297].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED omission [L:252 vs L:257].** Algorithm `algo:lars` lists the LARS coefficient $\eta$ as a parameter [L:252] but the local-LR step $\lambda^l\leftarrow\frac{\|w_t^l\|}{\|g_t^l\|+\beta\|w_t^l\|}$ [L:257] contains no $\eta$, unlike [L:236, L:246]. Where $\eta=0.001$ [L:296] enters the box is not stated.
2. **VERIFIED inconsistency [L:256 vs L:258].** The global LR is computed as $\gamma_t$ [L:256] but the momentum update uses $\gamma_{t+1}$ [L:258].
3. **Observation [L:243-246 vs L:257].** The trust-ratio denominator is the norm sum $\|\nabla L\|+\beta\|w\|$ [L:246], and the algorithm applies $\lambda^l$ to $g+\beta w$ [L:258]; since $\|g+\beta w\|\le\|g\|+\beta\|w\|$ the update length is at most, not exactly, $\gamma\eta\|w\|$ when $\beta>0$. Not an error (audit lars-9a-3).
4. **VERIFIED inconsistency [L:98 vs L:299, L:387].** Intro: LARS trained "Alexnet-BN and Resnet-50 with B=32K without accuracy loss" [L:98]; the abstract says the same for ResNet-50 [L:84]. The paper's own results: AlexNet-BN at B=32K loses "~2.6%" [L:299], ResNet-50 loses 0.7% [L:387] (audit lars-9a-4, arXiv 1708.03888v3).
5. **VERIFIED inconsistency [L:299 vs L:334, L:338].** "~2.6%" loss at B=32K versus 60.2 minus 57.8 = 2.4 in the table (the commented-out `\iffalse` table had 57.6 [L:553]).
6. **DIFFERENT SETTINGS [L:96, L:132, L:151, L:322].** Not a clean inconsistency (different batches, LRs, averaging over the last 5 epochs [L:132]). The AlexNet baseline is "57.6% (for B=256)" [L:96], "58%" at B=512 [L:132], 58.8 [L:151], and 58.7 for LARS at B=512 [L:322].
7. **VERIFIED inconsistency [L:390 vs L:404].** "the accuracy can be recovered completely by just training longer"; the table's longest run (200 epochs) gives 59.9 against the 60.2 baseline [L:404, L:334], with B=32K still ~0.3 lower. (audit lars-9a-7, arXiv 1708.03888v3)
8. **VERIFIED notation overload [L:104, L:230-236, L:244].** $\lambda$ is the global LR in Section 2 [L:104], the local LR in Section 4 [L:230], and weight decay is $\beta$ here (but $\lambda$ in the LAMB paper); $\eta$ is the trust coefficient here and the LR in the LAMB paper.
### 9b. Discrepancies with our files

- `docs/research/scion_lmo.md:62` ("LARS: uSCG with norm $\max_l\|W_l\|_F$") and `:182` ("LARS/LAMB: layerwise Frobenius"), against `:15` ("its length is fixed at gamma*rho"). In the LARS paper the per-layer step length is $\gamma\eta\|w^l\|$ [L:232, L:236], proportional to that layer's current weight norm, not a fixed radius.
- `docs/papers/tp5.md:132` records "update $g\leftarrow\frac{\|w\|_F}{\|g\|_F}g$": matches [L:236] (without $\eta$ and $\gamma$ and weight decay).
- `docs/papers/spectral.md:91` ($\|\Delta W_\ell\|_F\propto\|W_\ell\|_F$ in LARS-type optimizers) matches [L:232, L:236].
- `docs/papers/rotational_equilibrium.md:132` ("LARS/LAMB: relative update proportional to the LR") matches [L:232, L:236]: $\|\triangle w^l\|/\|w^l\|=\gamma\eta$ before momentum and weight decay.
- Our optimizer brief ("scale-invariant per tensor"): with $\beta=0$, LARS's local LR cancels the gradient scale [L:243]; with $\beta>0$ it does not [L:246, L:257].
- Engine: `relative.LARS` (1904.00962's restatement, ratio after momentum); `tests/references.py` `LARS_BATCH` records the fixed momentum.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`lars/main.tex`:

```tex
To analyze the training stability with large LRs we measured the ratio between the norm of the layer weights and norm of gradients update. We observed that if this ratio is too high, the training may become unstable. On other hand, if the ratio is too small, then weights don’t change fast enough. This ratio varies a lot between different layers, which makes it necessary to use a separate LR for each layer. Thus we propose a novel Layer-wise Adaptive Rate Scaling (LARS) algorithm. There are two notable differences between LARS and other adaptive algorithms such as ADAM (\cite{kingma2014adam}) or RMSProp (\cite{tieleman2012lecture}): first, LARS uses a separate learning rate for each layer and not for each weight, which leads to better stability. And second, the magnitude of the update is controlled with respect to the weight norm for better control of training speed. With LARS we trained Alexnet-BN and Resnet-50 with B=32K without accuracy loss. % [L:98]
w_{t+1} = w_t - \lambda \frac{1}{B} {\sum}_{i=1}^{B} \nabla L(x_i, w_t) % [L:104]
\cite{krizhevsky2014one} suggested the following rules for training with large batches: when you increase the batch $B$ by $k$, you should also increase LR by $k$ while keeping other hyper-parameters (momentum, weight decay, etc) unchanged. The logic behind {\bf linear LR scaling} is straight-forward: if you increase $B$ by $k$ while keeping the number of epochs unchanged, you will do $k$ fewer steps. So it seems natural to increase the step size by $k$. % [L:109]
will be similar if you take $\lambda_2 = 2* \lambda$, assuming that $\nabla L(x_j, w_{t+1}) \approx L(x_j, w_t $) . % [L:119]
The main obstacle for scaling up batch is the instability of training with high LR. \cite{hoffer2017train} tried to use less aggressive "square root scaling" of LR with special form of Batch Normalization ("Ghost Batch Normalization") to train Alexnet with B=8K, but still the accuracy (53.93\%) was much worse than baseline 58\%. % [L:124]
To overcome the instability during initial phase, \cite{goyal2017accurate} proposed to use {\bf LR warm-up}: training starts with small LR, and then LR is gradually increased to the target. After the warm-up period (usually a few epochs), you switch to the regular LR policy ("multi-steps", polynomial decay etc). Using LR warm-up and linear scaling \cite{goyal2017accurate} trained Resnet-50 with batch B=8K without loss in accuracy. These recipes constitute the current state-of-the-art for large batch training, and we used them as the starting point of our experiments % [L:125]
We used BVLC\footnote{https://github.com/BVLC/caffe/tree/master/models/bvlc\_alexnet} Alexnet with batch B=512 as baseline. Model was trained using SGD with momentum 0.9 with initial LR=0.01 and the polynomial (power=2) decay LR policy for 100 epochs. The baseline accuracy is 58\% (averaged over last 5 epochs). % [L:132]
Next we tried to train Alexnet with B=4K by using larger LR. In our experiments we changed the base LR from 0.01 to 0.08, but training diverged with LR > 0.06 even with warm-up \footnote{LR starts from 0.001 and is linearly increased it to the target LR during 2.5 epochs}. The best accuracy for B=4K is 53.1\%, achieved for LR=0.05. For B=8K we couldn't scale-up LR either, and the best accuracy is 44.8\% , achieved for LR=0.03 (see Table \ref{tab:alexnet}(a) ). % [L:133]
Alexnet-BN baseline was trained using SGD with momentum=0.9, weight decay=0.0005 for 128 epochs. We used polynomial (power 2) decay LR policy with base LR=0.02. } % [L:138]
The standard SGD uses the same LR $\lambda$ for all layers: $w_{t+1} = w_t - \lambda \nabla L(w_t)$. When $\lambda$ is large, the update $||\lambda * \nabla L(w_t)||$ can become larger than $||w||$, and this can cause the divergence. This makes the initial phase of training highly sensitive to the weight initialization and to initial LR. We found that the ratio the L2-norm of weights and gradients $||w|| /|| \nabla L(w_t)||$ varies significantly between weights and biases, and between different layers. For example, let's take AlexNet-BN after one iteration (Table \ref{tab:weight_gradient}, "*.w" means layer weights, and "*.b" - biases). The ratio $||w|| / ||\nabla L(w)||$ for the 1st convolutional layer ("conv1.w") is 5.76, and for the last fully connected layer ("fc6.w") - 1345. % [L:199]
The ratio is high during the initial phase, and it is rapidly decrease after few epochs (see Figure 2). If LR is large comparing to the ratio for some layer, then training may becomes unstable. The LR "warm-up" attempts to overcome this difficulty by starting from small LR, which can be safely used for all layers, and then slowly increasing it until weights will grow up enough to use larger LRs. % [L:228]
We would like to use different approach. We use local LR $\lambda^l$ for each layer $l$: % [L:230]
\begin{equation} % [L:231]
\triangle w^l_t = \gamma* \lambda^l * \nabla L(w^l_t) % [L:232]
\end{equation} % [L:233]
where $\gamma$ is a global LR. Local LR $\lambda^l$ is defined for each layer through "trust" coefficient $\eta < 1$: % [L:234]
\begin{equation} % [L:235]
\lambda^l = \eta \times \frac{||w^l||}{||\nabla L(w^l)||} % [L:236]
Note that now the magnitude of the update for each layer doesn't depend on the magnitude of the gradient anymore, so it helps to partially eliminate vanishing and exploding gradient problems. This definition can be easily extended for SGD to balance the local learning % [L:243]
rate and the weight decay term $\beta$: % [L:244]
\begin{equation} % [L:245]
\lambda^l = \eta \times \frac{||w^l||} {||\nabla L(w^l)|| + \beta *||w^l|| } % [L:246]
\label{eq:lars_wd} % [L:247]
\end{equation} % [L:248]
\STATE {\bf Parameters:} base LR $\gamma_0$, momentum $m$, weight decay $\beta$, LARS coefficient $\eta$, number of steps $T$ % [L:252]
\STATE {\bf Init:} $t = 0, v = 0$. Init weight $w_0^l$ for each layer $l$ % [L:253]
\WHILE {$t < T$ for each layer $l$} % [L:254]
\STATE $g_t^l \gets \nabla L(w_t^l)$ (obtain a stochastic gradient for the current mini-batch) % [L:255]
\STATE $\gamma_t \gets \gamma_0 * \left(1 - \frac{t}{T}\right)^2$ (compute the global learning rate) % [L:256]
\STATE $\lambda^l \gets \frac{||w_t^l||}{||g_t^l|| + \beta ||w_t^l||}$ (compute the local LR $\lambda^l$) % [L:257]
\STATE $v_{t+1}^l \gets mv_t^l + \gamma_{t+1} * \lambda^l * (g_t^l + \beta w_t^l)$ (update the momentum) % [L:258]
\STATE $w_{t+1}^l \gets w_t^l - v_{t+1}^l$ (update the % [L:259]
\footnote{ Models have been trained for 100 epochs using SGD with momentum=0.9, weight decay=0.0005, polynomial (p=2) decay LR policy, and LARS coefficient $\eta=0.001$. Training have been done on NVIDIA DGX1. % [L:296]
\multicolumn{3}{c}{(a) Alexnet (warm-up for 2 epochs)} \\[5px] % [L:320]
\multicolumn{3}{c}{(b) Alexnet-BN (warm-up for 5 epochs)} \\[5px] % [L:332]
\hline 256 & poly(2) & 0.2 & N/A & 73.0 \\ % [L:369]
\hline % [L:370]
\hline 8K & LARS+poly(2) & 0.6 & 5 & 72.7 \\ % [L:371]
\hline 16K & LARS+poly(2) & 2.5 & 5 & 73.0 \\ % [L:372]
\hline 32K & LARS+poly(2) & 2.9 & 5 & 72.3 \\ % [L:373]
All networks have been trained using SGD with momentum 0.9 and weight decay=0.0001 for 90 epochs. We used LARS and warm-up for 5 epochs with polynomial decay (power=2) LR policy. % [L:378]
As one can see from Alexnet-BN exmaple for B=32K, even training with LARS and using large LR does not reach baseline accuracy. But the accuracy can be recovered completely by just training longer. We argue that when batch very large, the stochastic gradients become very close to true gradients, so increasing the batch does not give much additional gradient information comparing to smaller batches. % [L:390]
```

