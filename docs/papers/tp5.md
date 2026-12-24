# Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (μTransfer)

arXiv 2203.03466v2 · Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, Jianfeng Gao · source: `references/papers/tp5/TP5.tex`

Anchors are `[tex: TP5.tex:<line>]` (single file). `\label`s are given in backticks.
Table numbers were obtained by counting `table` environments in source order (they match the user's "Tables 3, 8, 9" for the three μP tables):
T1 `tab:whichtransfer`, T2 `tab:transferables`, **T3 `tab:MUP`**, T4 `tab: iwslt14_transfer`, T5 `tab: wmt14_transfer`, T6 `tab: large_scale_LM`, T7 `tab:gpt3-main-evals`,
**T8 `tab:MUPalt`**, **T9 `tab:MUPorig`**, T10 `tab:gpt3-evals`, T11 `tab:gpt3-evals-13b-comparison`, T12 `tab: fast_cifar_transfer`, T13 `tab: imagenet_transfer`, T14 `tab:mat`.
Appendix section letters: A=992 (Parametrization Terminologies), B=1030, C=1268, D=1288, E=1377, F=1480, G=2083, H=2215, I=2253, J=2295 (`\section` line numbers; verified).
There is no `docs/research` note for TP5.

## 1. Scope and setting

- **Architectures:** MLP (CIFAR-10), Transformers (pre-LN and post-LN; wikitext-2, IWSLT14 De-En, WMT14 En-De, BERT, GPT-3 6.7B), ResNet (DavidNet on CIFAR-10, WRN-50-2 on ImageNet). Generic "linear layer with finite/infinite input and output dimension" rule for any architecture (TP5.tex:438).
- **Optimizers:** SGD and Adam (the paper derives μP for Adam, "While [TP4] only covered SGD, here we derive μP for Adam as well", TP5.tex:283); variants (SGD with momentum, Adagrad, RMSProp, AdamW, RAdam, Frobenius-normalised optimizers) handled by remark (Section B/`sec:otheroptimizers`).
- **Scaling axes:** width is the one with a theoretical justification (via TP4 and the CLT/LLN heuristics in App. J). Depth, batch size, sequence length and training time are "empirically validated only on Transformers" (T1 caption, TP5.tex:249-251). Also width ratios between layers, number of heads, and head dimension are discussed (App. E).
- **Proved vs empirical:** nothing is proved in this paper. All μP derivations are intuition-level (App. J: "useful intuitions and rules of thumb ... The intuitions we shall describe regarding SGD can be made rigorous as in TP3, TP4; those regarding Adam are new, and their formalization will be done in an upcoming paper", TP5.tex:2298-2299). The uniqueness claim ("μP should also be the unique parametrization that allows HP transfer across width") is an argument, not a theorem (TP5.tex:367, 2540-2573).
- **Metric:** HP transfer is always w.r.t. **training loss** (TP5.tex:233, 1022).

## 2. Notation and definitions

### Macros [tex: TP5.tex:79-112]
`\fanin`$=\mathrm{fan\_in}$; `\fanout`$=\mathrm{fan\_out}$; `\Gaus`$=\mathcal N$ (second argument is the **variance**: SP init $W^{\{2,3\}}\sim\mathcal N(0,\nicefrac1n)$, TP5.tex:398-399); `\EV`$=\mathbb E$; `\defeq` "$\stackrel{\rm def}{=}$"; `\trsp`$=\top$; `\R`$=\mathbb R$; `\onev`$=\mathbf 1$.

### Dimensions [tex: TP5.tex:292, 420, 1093]
$d_{model}$, $d_{head}=d_k,d_v$, $n_{head}$, $d_{ffn}$; "infinite" dimension = scales with width, "finite" = does not (e.g. vocab size, context size). In the experiments $d_k=d_q=d_v=d_{model}/n_{head}$ and $d_{ffn}=4d_{model}$ (TP5.tex:420).
**Base shape tilde notation** (TP5.tex:486, 1128-1129): base width $n_0$ (resp. $d_{model,0},d_{ffn,0},\ldots$), $\tilde n\defeq n/n_0$ (resp. $\tilde d_{model}\defeq d_{model}/d_{model,0}$, $\tilde d_{ffn}=d_{ffn}/d_{ffn,0}$, ...). "One can always take $d_{model,0}=d_{ffn,0}=\cdots=1$ for a 'pure' μP" (TP5.tex:1130).
Weight-shape convention: in the MLP example $W^1\in\mathbb R^{d_{in}\times n}$, $W^2\in\mathbb R^{n\times n}$, $W^3\in\mathbb R^{n\times d_{out}}$, $f=W^{3\top}\phi(\ldots)$ (TP5.tex:396, 411); in App. B shapes are $\mathbb R^{\fanout\times\fanin}$ (TP5.tex:1161, 1179). Fan-out of a bias vector is its dimension, fan-in is 1 (TP5.tex:434, 1042).

### Definition (Multiplier, Parameter Multiplier) [tex: TP5.tex:997-1005]
A multiplier is a non-learnable scalar hyperparameter $c$ inserted as "multiply by $c$"; for a parameter tensor $W$, replacing $W$ by $cW$ ($c$ non-learnable) is a *parameter multiplier*. "Parameter multipliers cannot be absorbed into the initialization in general, since they affect backpropagation. Nevertheless, after training is done, parameter multipliers can always be absorbed into the weight." (TP5.tex:1009-1010).

### Definition (Parametrization, abc-parametrization) [tex: TP5.tex:1012-1017]
"A parametrization is a rule for how to *change* hyperparameters when the widths of a neural network *change*, ... does not necessarily prescribe how to set the hyperparameters for any specific width. In particular, ... an *abc-parametrization* is a rule for how to scale a) the parameter multiplier, b) the initialization, and c) the learning rate individually for each parameter tensor as the widths of the network change, as well as any other multiplier in the network; all other hyperparameters are kept fixed with width." SP and μP are both abc-parametrizations.

### Definition (Zero-Shot Hyperparameter Transfer) [tex: TP5.tex:1019-1025]
A parametrization admits zero-shot transfer of a set of HPs $\mathcal H$ w.r.t. metric $\mathcal L$ if the optimal combination of values of $\mathcal H$ w.r.t. $\mathcal L$ converges as width $\to\infty$, i.e. stays approximately optimal under this parametrization as width increases. $\mathcal L$ = training loss throughout; $\mathcal H$ is as in T1 (left column). "By our arguments ... and our empirical results, μP is the unique abc-parametrization admitting zero-shot transfer for such $\mathcal H$ and $\mathcal L$." The $K$-shot variant (TP5.tex:1027-1028) is defined but unused.

### Definition `defn:ThetaSize` (coordinate size) [tex: TP5.tex:2357-2363]
A vector $v\in\mathbb R^n$ has $\Theta(n^a)$-sized coordinates if $\|v\|^2/n=\Theta(n^{2a})$ as $n\to\infty$ (also $O$, $\Omega$). For vectors with $\Theta(1)$-sized coordinates there is a random variable $Z^v$ independent of $n$ with $\lim_{n\to\infty}v^\top u/n=\mathbb EZ^uZ^v$ whenever $u$ correlated with $v$.

### Terminology [tex: TP5.tex:290-292]
*target model* = large model; *proxy model* = small model used for tuning.

### Definition 4.1: Transformer μP (`defn:trsfmrMUP`) [tex: TP5.tex:519-523]
"The Maximal Update Parametrization (μP) for a Transformer is given by Table 3 and $1/d$ attention instead of $1/\sqrt d$, i.e. the attention logit is calculated as $q^\top k/d$ instead of $q^\top k/\sqrt d$ where query $q$ and key $k$ have dimension $d$." (Footnote: "during training, $q$ and $k$ will be correlated so $q^\top k$ actually scales like $d$ due to Law of Large Numbers, in contrast to the original motivation that $q,k$ are uncorrelated at initialization so Central Limit applies".)

### Algorithm 1 (μTransfer) `alg:hptransfer` [tex: TP5.tex:237-245]
1. Parametrize target model in μP. 2. Tune a smaller version (in width and/or depth) of target model. 3. Copy tuned hyperparameters to target model.

## 3. Assumptions

(All are informal; the paper does not state numbered assumptions.)

- **Adam $\epsilon$ negligible** [TP5.tex:1255]: "All of our derivations here assume $\epsilon$ is negligible in Adam."
- **Width $\gg$ training time / iid coordinates** [TP5.tex:2355 footnote]: "Our intuition here is derived from the assumption that width is much larger than training time"; each (pre)activation and its gradient has approximately iid coordinates at any training time (from TP4).
- **Correlation between update and inputs** [TP5.tex:2336, 2380]: tensor-product/vector $A$ interacts with correlated $v$ by LLN ($n$-scaling); Gaussian $A$ by CLT ($\sqrt n$-scaling). "In some corner cases when $x$ is uncorrelated with $v$ ... this case does not come up much in the context of training neural networks."
- **Desiderata** `des` (TP5.tex:2441-2449, "Desiderata J.1" by my count): at any time during training (1) every (pre)activation vector has $\Theta(1)$-sized coordinates; (2) network output is $O(1)$; (3) all parameters are updated as much as possible (in width scaling) without divergence. The paper says "These desiderata will essentially uniquely single out μP" and, formally, μP is the unique parametrization that admits feature learning in all parameters (TP5.tex:2458-2459). Justification for (1): floating-point range; nonlinearity well-behaved only for inputs in a fixed range ("not a problem for homogeneous nonlinearities like relu"); for tanh, $o(1)$ preactivations make it linear and $\omega(1)$ make its gradient vanish (TP5.tex:2451). For (2): numerical fidelity of the loss; with (3) the output should be $\Theta(1)$ after training "(but it can go to zero at initialization)" (TP5.tex:2454). For (3): maximal feature learning and "every parameter contribute[s] meaningfully in the infinite-width limit".
- **Tied widths** [TP5.tex:2462]: "Below, we first assume for simplicity that the width of every layer is $n$, and we focus only on dense weights"; varying width ratios and convolutions are treated afterwards (TP5.tex:2527-2538).
- **Gaussian initialization** [TP5.tex:1361-1364]: non-Gaussian (e.g. uniform) init slows convergence to the limit; initialization mean must be 0 for matrix-like parameters (TP5.tex:1105-1106).
- **Regularization not the bottleneck** [TP5.tex:233-235, 1022, 1390]: results are for training loss; they translate to test loss only "in settings where regularization is not the bottleneck".
- **Minimum scale for transfer** [TP5.tex:626]: HPs transfer if "some minimum width (e.g. 256), depth (e.g. 4), batch size (e.g. 32), sequence length (e.g. 128), and training steps (e.g. 5000) are met, and the target scale is within the 'reasonable range'".
- **Width ratio** [TP5.tex:1444-1447]: with Adam "as long as the width of every layer still tends to infinity, we still obtain approximately the same limit"; footnote: "This also applies for SGD, but we need more involved scaling to keep the limit approximately the same."

## 4. Rules / parameterization tables

### Table 3 (`tab:MUP`): "μP [TP4] and SP for General Neural Networks" [tex: TP5.tex:427-458]
Caption conditions: emphasises scaling with width ($\fanin$ or $\fanout$); in practice tunable multipliers may be inserted in front of $\fanin$ and $\fanout$ as in `eqn:MUPMLP_basewidth`. The $\fanout$ of a bias vector is its dimension ($\fanin$ is 1). **Purple** marks differences from SP; **gray** (shown in parentheses below) recalls SP. SGD (resp. Adam) can be replaced by variants such as SGD with momentum (resp. Adagrad, etc.), see `sec:otheroptimizers`. The three columns can be interpreted as linear layers with {finite, infinite, infinite} input dimension and {infinite, finite, infinite} output dimension; "this description generalizes more readily to other parameters such as those of layernorm". "Transformer μP requires one more modification ($1/d$ attention instead of $1/\sqrt d$); see `defn:trsfmrMUP`." This version "gets rid of parameter multipliers"; for the version similar to TP4 see T9; for an easier-to-implement version compatible with input/output weight sharing see T8. Derivation in App. J.

| | Input weights & all biases | Output weights | Hidden weights |
|---|---|---|---|
| Init. Var. | $\nicefrac1{\fanin}$ (same as SP) | **$\nicefrac1{\fanin^2}$** (SP: $\nicefrac1{\fanin}$) | $\nicefrac1{\fanin}$ (same as SP) |
| SGD LR | **$\fanout$** (SP: $1$) | **$\nicefrac1{\fanin}$** (SP: $1$) | $1$ (same as SP) |
| Adam LR | $1$ (same as SP) | **$\nicefrac1{\fanin}$** (SP: $1$) | **$\nicefrac1{\fanin}$** (SP: $1$) |

(In the TeX, cells identical to SP are `\multicolumn{2}` spans with no gray entry: input Init. Var. and Adam LR, hidden Init. Var. and SGD LR. There is **no $\epsilon$, weight-decay, momentum, or multiplier row** in Table 3.)

### Equations (MLP, basic form and base-width form) [tex: TP5.tex:394-403, 468-502]
SP MLP `eqn:SPMLP`: $f(\xi)=W^{3\top}\phi(W^{2\top}\phi(W^{1\top}\xi+b^1)+b^2)$, init $W^1\sim\mathcal N(0,\nicefrac1{d_{in}})$, $W^{\{2,3\}}\sim\mathcal N(0,\nicefrac1n)$, $b^{\{1,2\}}=0$.
μP basic form `eqn:MUPMLP`:
$$W^1\sim\mathcal N(0,\tfrac1{d_{in}}),\ W^2\sim\mathcal N(0,\tfrac1n),\ W^3\sim\mathcal N(0,\tfrac1{n^2}),\ b^{\{1,2\}}=0;\qquad\eta_{W^1}=\eta_{b^1}=\eta_{b^2}=\eta n,\ \eta_{W^2}=\eta,\ \eta_{W^3}=\eta n^{-1}\quad(\text{SGD}).$$
"Here, $\eta$ specifies the 'master' learning rate". With base width $n_0$, $\tilde n\defeq n/n_0$, `eqn:MUPMLP_basewidth`:
$$W^1\sim\mathcal N(0,\tfrac1{d_{in}}),\ W^2\sim\mathcal N(0,\tfrac1n),\ W^3\sim\mathcal N(0,\tfrac1{n\cdot\tilde n}),\ b^{\{1,2\}}=0;\qquad\eta_{W^1}=\eta_{b^1}=\eta_{b^2}=\eta\tilde n,\ \eta_{W^2}=\eta,\ \eta_{W^3}=\eta\tilde n^{-1}.$$
"Then at width $n=n_0$, all purple factors above are 1, and the parametrization is identical to SP." Footnote (TP5.tex:465): "this parametrization is equivalent to the μP defined in TP4". The MLP experiments use $n_0=128$ (TP5.tex:509).

### Table 8 (`tab:MUPalt`): "Alternative (Equivalent) μP Formulation for Easier Implementation" [tex: TP5.tex:1033-1061]
Caption: same format as Table 3. "Here all 'vector-like' parameters (i.e. those that have only one dimension tending to infinity), including input and output weights and biases, have the same width scaling for initialization variance and SGD/Adam LR (note the $1/\fanin$ for input weight/bias init. var. is $\Theta(1)$ in width). ... 1) implementation is unified and simplified for all 'vector-like' parameters; 2) input and output weights can now be tied". For biases $\fanin$ is 1 (cf. PyTorch `nn.Linear` default where $\fanin$ is the layer's). "Derived from Table 3 via `lem:scalingEquivalences`." The `mup` package implements this table (TP5.tex:2248).

| | Input weights & all biases | Output weights | Hidden weights |
|---|---|---|---|
| Init. Var. | $\nicefrac1{\fanin}$ | **$1$** (SP: $\nicefrac1{\fanin}$) | $\nicefrac1{\fanin}$ |
| Multiplier | $1$ | **$\nicefrac1{\fanin}$** (SP: $1$) | $1$ |
| SGD LR | **$\fanout$** (SP: $1$) | **$\fanin$** (SP: $1$) | $1$ |
| Adam LR | $1$ | $1$ (spanning both sub-columns; no gray SP entry shown) | **$\nicefrac1{\fanin}$** (SP: $1$) |

### Table 9 (`tab:MUPorig`): "μP Formulation in the Style of [TP4]" [tex: TP5.tex:1063-1085]
Caption: "derived from Table 3 via `lem:scalingEquivalences`."

| | Input weights & all biases | Output weights | Hidden weights |
|---|---|---|---|
| Init. Var. | **$\nicefrac1{\fanout}$** (SP: $\nicefrac1{\fanin}$) | $\nicefrac1{\fanin}$ (both sub-columns) | $\nicefrac1{\fanin}$ |
| Multiplier | **$\sqrt{\fanout}$** (SP: $1$) | **$\nicefrac1{\sqrt{\fanin}}$** (SP: $1$) | $1$ |
| SGD LR | $1$ (both sub-columns) | $1$ (both sub-columns) | $1$ |
| Adam LR | **$\nicefrac1{\sqrt{\fanout}}$** (SP: $1$) | **$\nicefrac1{\sqrt{\fanin}}$** (SP: $1$) | **$\nicefrac1{\fanin}$** (SP: $1$) |

### Lemma `lem:scalingEquivalences` (App. J.2.1; the gauge between the three tables) [tex: TP5.tex:2470-2488]
Consider a parameter tensor $W$ with learning rate $C$, initialized $W\sim\mathcal N(0,B^2)$ ($B$ = standard deviation, from the notation), with multiplier $A$. For any $\theta>0$, $f_t(\xi)$ stays fixed for all $t,\xi$ if
- SGD: $A\leftarrow A\theta,\ B\leftarrow B/\theta,\ C\leftarrow C/\theta^2$;
- Adam: $A\leftarrow A\theta,\ B\leftarrow B/\theta,\ C\leftarrow C/\theta$.
Worked examples in the paper: output weights, Table 3 has $A=1$, $B=1/\fanin$, $C=\eta/\fanin$ (SGD and Adam). $\theta=1/\fanin$ gives Table 8: $A=1/\fanin$, $B=1$, $C=\eta\cdot\fanin$ (SGD), $C=\eta$ (Adam). $\theta=1/\sqrt{\fanin}$ gives Table 9: "$A=1/\sqrt{\fanin}$, $B=1/\fanin$, $C=\eta$ for SGD and $\eta/\sqrt{\fanin}$ for Adam" (as printed; see 9a-2 for $B$). "Similar calculations hold for the input weights ... after taking into consideration that $\fanin$ is considered a constant in terms of width for the input layer."

### Per-parameter-type prescriptions (App. B) [tex: TP5.tex:1091-1266]
- **Matrix-like / vector-like / scalar-like** (TP5.tex:1091-1102): a dimension is "infinite" if it scales with width. Two infinite dimensions: matrix-like (hidden weights); one: vector-like (input weights & all biases; output weights); none: scalar-like. Scalar-like parameters: init, LR (SGD and Adam) and multiplier "hold them constant with width". The multiplier rule of Table 8 is generally "a multiplier of order $1/\fanin$ should accompany any weight that maps an infinite dimension to a finite one", covering output logits and attention logits ($1/d$ attention).
- **Initialization mean** (TP5.tex:1104-1106): not specified in the tables; usually 0; can be nonzero for vector-like parameters (e.g. layernorm weights) and scalar-like parameters but "must be 0 for matrix-like parameters".
- **Zero initialization variance** (TP5.tex:1108-1110): all init scaling rules "can all be trivially satisfied if the initialization variance is set to 0"; useful (App. D.2) but detrimental for hidden weights.
- **What counts as input/output weights** (TP5.tex:1112-1122): input weights = weights mapping an infinite dimension to a finite one **as seen from the whole model** (finite$\to$finite layers such as a PCA layer are not input weights; the next layer into an infinite dimension is). A "model" is a function from a finite dimension to a finite dimension (e.g. CIFAR-10: 3072$\to$10; autoregressive Transformer: vocab$\to$vocab); an MLP inside a Transformer is not.
- **Transformer walkthrough** (TP5.tex:1124-1204), with SP recovered at base widths; $\sigma_\bullet,\eta_\bullet$ per tensor, $\alpha_\bullet$ multipliers:
  - Input word embedding $W^{wordemb}\in\mathbb R^{d_{model}\times vocabsize}$ (fan-in = vocabsize, fan-out = $d_{model}$): follows "input weights & all biases" column: $W^{wordemb}\sim\mathcal N(0,\sigma^2_{wordemb})$, Adam LR $\eta_{wordemb}$. Because fan-in is independent of width, "$1/\fanin$" = "1"; variance 1 is more natural for one-hot (TP5.tex:1141-1142).
  - Positional embedding: $W^{posemb}\sim\mathcal N(0,\sigma^2_{posemb})$, Adam LR $\eta_{posemb}$.
  - Layernorm weights/biases: input weights to scalar input 1; $w^{LN}\leftarrow1$ with Adam LR $\eta_{LNw}$, $b^{LN}\leftarrow0$ with Adam LR $\eta_{LNb}$ (init variance 0).
  - Self-attention: $W^q,W^k\in\mathbb R^{(d_kn_{head})\times d_{model}}$, $W^v\in\mathbb R^{(d_vn_{head})\times d_{model}}$, $W^o\in\mathbb R^{d_{model}\times(d_vn_{head})}$ (shapes $\mathbb R^{\fanout\times\fanin}$), all "hidden weights":
    $W^q\sim\mathcal N(0,\sigma_q^2/d_{model})$ with Adam LR $\eta_q/\tilde d_{model}$; $W^k\sim\mathcal N(0,\sigma_k^2/d_{model})$, $\eta_k/\tilde d_{model}$; $W^v\sim\mathcal N(0,\sigma_v^2/d_{model})$, $\eta_v/\tilde d_{model}$; $W^o\sim\mathcal N(0,\sigma_o^2/(d_vn_{head}))$, Adam LR $\eta_o/(\tilde d_v\tilde n_{head})$.
  - Attention logit: $\mathrm{AttnLogit}=\alpha_{attn}\dfrac{\sqrt{d_{head,0}}}{d_{head}}\,q^\top k$ ($\alpha_{attn}$ tunable) so that it equals $\alpha_{attn}q^\top k/\sqrt{d_{head,0}}$ at base.
  - MLP: $W^1\in\mathbb R^{d_{ffn}\times d_{model}}$, $W^2\in\mathbb R^{d_{model}\times d_{ffn}}$, both hidden. Paper: "For example, for Table 3, Table 8" (`tab:MUP,tab:MUPalt`): $W^1\sim\mathcal N(0,\sigma_q^2/d_{model})$ with Adam LR $\eta_q/\tilde d_{model}$; $W^2\sim\mathcal N(0,\sigma_k^2/d_{ffn})$ with Adam LR $\eta_k/\tilde d_{ffn}$ (symbols as printed; see 9a-4).
  - Unembedding: output weights; tied with embeddings allowed under Tables 8, 9. For Table 3: $W^{unemb}\sim\mathcal N\big(0,\sigma^2_{unemb}/(d_{model}\tilde d_{model})\big)$, Adam LR $\eta_{unemb}/\tilde d_{model}$. For Table 8: $W^{unemb}\sim\mathcal N(0,\sigma^2_{unemb}/d_{model,0})$ ($d_{model,0}$ constant), Adam LR $\eta_{unemb}$, $\mathrm{logits}=\dfrac{\alpha_{output}}{\tilde d_{model}}W^{unemb}z$, $z$ the final-layer embedding.
  - Learnable scalar multipliers (e.g. softmax inverse temperature): init 1, constant LR for both SGD and Adam (TP5.tex:1209-1211). Positional bias (context$\times$context, scalar-like): init 0, constant LR for SGD and Adam (TP5.tex:1213-1217). Spatial MLPs (finite input/output = context size): parametrize input/hidden/output weights by the corresponding columns (TP5.tex:1219-1221).
  - Convolutions (TP5.tex:2536-2538): $W\in\mathbb R^{\fanout\times\fanin\times s_1\times s_2}$ is an $s_1s_2=\Theta(1)$-sized collection of $\fanout\times\fanin$ dense weights.
  - Varying width ratios (TP5.tex:2527-2534): "we need to choose whether to replace each $n$ with fan-in or fan-out"; replace $n$ with fan-in for output layers, with fan-out for input layers, and with fan-in for hidden weights "so that the forward pass is preserved" (for Adam; for SGD "this doesn't quite work in general because the varying width ratios change the gradient sizes of different layers differently").
- **Attention head dimension / head count** (TP5.tex:2521-2525): with $d_k\to\infty$ and $n_{head}$ fixed, $q^\top k=\Theta(d_k)$ by LLN, hence $1/d_k$; with $n_{head}\to\infty$ and $d_k$ fixed, attention is a coordinatewise nonlinearity in the $n_{head}$ dimension and the rules "already work"; both may grow.
- **Optimizer variants** (TP5.tex:1223-1266):
  - AdamW: "Exactly the same as Adam in all of our tables, with the added benefit that weight decay is automatically scaled correctly in AdamW (but is incompatible with μP Adam)"; recommend AdamW when weight decay desired.
  - Frobenius-normalising optimizers (LARS, Adafactor, Lamb, Layca, Fromage, Nero): update $g\leftarrow\frac{\|w\|_F}{\|g\|_F}g$; "can be made compatible with μP in Table 8 by scaling their learning rate for hidden weights like $1/\sqrt{\fanin}$ (for Table 3, the output weight learning rate should be likewise scaled)". Reasoning: init var $1/\fanin$ gives $n\times n$ Frobenius norm $\sqrt n$, so entries of $g$ are $\Theta(1/\sqrt n)$ instead of $\Theta(1/n)$ (too large by $\Theta(\sqrt n)$); Adam's entries are $\Theta(1)$, further away. Offered as a partial explanation of T5 (Adafactor) training 220M-11B with fixed HPs vs GPT-3 (Adam) needing decreasing LR.
  - RAdam: scale LR of its initial SGD stage and final Adam stage individually per the tables.
  - Adagrad, RMSProp: "Exactly the same as Adam in all of our tables."
  - **$\epsilon$ in Adam and variants:** "All of our derivations here assume $\epsilon$ is negligible in Adam. If it is set to a non-negligible number, then it needs to be scaled, for all parameters, like $1/\fanin^2$ if it is added before the square root, or like $1/\fanin$ if it is added after the square root." (TP5.tex:1254-1256).
  - Gradient clipping ($\ell_2$-norm): compatible with Tables 3/8/9 for SGD or Adam "if the clip value is held constant with respect to width".
  - Weight decay: "should be scaled independently of width in SGD and AdamW, for all of our tables. However, note it's not compatible with μP Adam."
  - Momentum: "scaled independently of width for all of our tables."
- **Practical variants:** attention-logit multiplier $\alpha_{attn}$, output multiplier $\alpha_{output}$ (and $\alpha_{LNgain}$, $\alpha_{bias}$, embedding LR $\eta_{emb}$ in BERT, embedding and relative-position multipliers in GPT-3) are tuned multipliers.

### Section 4 instructive example (SP vs μP) [tex: TP5.tex:558-581]
1-hidden-layer linear $f(x)=V^\top Ux$, $V,U\in\mathbb R^{n\times1}$, scalar input/output. SP: $V_\alpha\sim\mathcal N(0,1/n)$, $U_\alpha\sim\mathcal N(0,1)$, LR 1 gives $f(x)=\Theta(|x|)$ at init; after 1 SGD step $V'\leftarrow V+\theta U$, $U'\leftarrow U+\theta V$ ($\theta=\Theta(1)$), so
$$f(x)=V'^\top U'x=(V^\top U+\theta U^\top U+\theta V^\top V+\theta^2U^\top V)x\qquad(\texttt{eqn:lin1lp1step})$$
blows up since $U^\top U=\Theta(n)$. μP (Table 3): $V_\alpha\sim\mathcal N(0,1/n^2)$, $U_\alpha\sim\mathcal N(0,1)$, $\eta_V=1/n$, $\eta_U=n$:
$f(x)=(V^\top U+\theta n^{-1}U^\top U+\theta nV^\top V+\theta^2U^\top V)x$, $\Theta(1)$. Footnote (TP5.tex:578-581): "Glorot initialization (variance $1/(\fanin+\fanout)$) would scale asymptotically the same as μP and thus is similarly well-behaved. However, if one adds layernorm or batchnorm, then Glorot will cause logit blowup like SP, but μP still will not."

### Attention / output / query zero initialization (App. D.2, `sec:outputzeroinit`) [tex: TP5.tex:1301-1319]
- Initialize **output layers at 0** (i.e. $\sigma=0$ in variance $\sigma^2/\fanin$): the μP network is approximately a GP at initialization with variance $\Theta(\sigma^2/\text{width})$ (SP: $\Theta(\sigma^2)$); this vanishes at large width but not in the small proxy, causing HP mismatch; zeroing removes the mismatch. "Empirically we do not find this modification to be detrimental to performance."
- Initialize the **query projection $W^q$ at 0**: at init $q^\top k/d_{head}$ looks like a Gaussian with variance $\Theta(1/d_{head})$ ($q,k$ almost independent, zero-mean) and becomes exactly 0 as $d_{head}\to\infty$; with $W^q=0$ the logit is 0 at any width (becoming nonzero after a gradient step).
- General rule: "any layer or computation that goes from an 'infinite' dimension (i.e. width) to a 'finite' dimension (e.g. output dimension or sequence length) can exhibit this kind of discrepancy due to the initial GP."
- Section 8 relies on it: "wider is better throughout training ... assuming the output layer is zero-initialized (which has no impact on performance as discussed in `sec:outputzeroinit`)" (TP5.tex:845).

### Which hyperparameters transfer (the HP lists) [tex: TP5.tex:247-276, 601-617, 1377-1424]
- **T1 (`tab:whichtransfer`)**, caption: "Hyperparameters That Can Be μTransferred, Not μTransferred, or μTransferred Across, with a few caveats discussed in `sec:scienceexperiments`. * means *empirically validated only* on Transformers, while all others additionally have theoretical justification."

| μTransferable | Not μTransferable | μTransferred *Across* |
|---|---|---|
| optimization related, init, parameter multipliers, etc | regularization (dropout, weight decay, etc) | width, depth\*, batch size\*, training time\*, seq length\* |

- **T2 (`tab:transferables`)** "Examples of μTransferable Hyperparameters. All of the below can also be specialized to per-layer hyperparameters."

| Optimizer Related | Initialization | Parameter Multipliers |
|---|---|---|
| learning rate (LR), momentum, Adam beta, LR schedule, etc | per-layer init. variance | multiplicative constants after weight/biases, etc |

- Text (TP5.tex:605-609): three kinds of HPs: (1) those that transfer (learning rate, T2); (2) "those that primarily control regularization and don't work well with our technique"; (3) "those that define training *scale*, such as width ... as well as others like depth and batch size, across which we transfer other HPs".
- Regularization (TP5.tex:1394-1403): "those whose primary function is to regularize training to mitigate 'overfitting' tend not to transfer well" because regularization "needs to be applied more heavily in larger models and when data is scarce, but μP does not know the data size"; dropout probability and weight decay are "among those whose primary function is to regularize", whereas "batch size and learning rate might regularize training in some cases but affect the dynamics more so in other ways"; "no strict separation".
- Scale HPs (TP5.tex:1405-1424): includes width, depth, sequence length (cost of a pass) and batch size, number of training steps (number of passes). When transferring across batch size, the **number of steps is fixed, not the number of epochs** (TP5.tex:1411-1413). Transfer of LR across batch size "recapitulates" McCandlish et al.
- Empirically checked HPs: learning rate, output weight multiplier $\alpha_{output}$, init standard deviation, LR schedule (six schedules, fig `fig:wikitext2_mega`); on post-LN also Adam $\beta_2$ (TP5.tex:2200); IWSLT/WMT: $\eta$, $\alpha_{output}$, $\alpha_{attn}$; BERT: $\eta$, $\eta_{emb}$, $\alpha_{output}$, $\alpha_{attn}$, $\alpha_{LNgain}$, $\alpha_{bias}$; GPT-3: LR, init scale, attention temperature, output temperature, embedding multiplier, relative-position embedding multiplier; ResNet/ImageNet: $\eta$, $\alpha_{output}$, weight decay $\gamma$, SGD momentum $\beta$.
- Caveats (TP5.tex:626-634): the best init std "does not seem to transfer well across depth" despite a stabler optimum across width; depth transfer "only works for pre-layernorm Transformer" (post-LN transfer across width, batch size, sequence length, training time works); "in practice ... fixing initialization standard deviation while tuning other HPs works well when transferring across depth". Venues of improvement (TP5.tex:937-943): init does not transfer well across depth; depth transfer does not work for post-LN; optimum still shifts slightly for smaller models; finite-width corrections to μP perhaps.
- Practical per-layer advice (TP5.tex:1372-1375): "just tuning the global learning rate and initialization, along with input, output, and attention multipliers, yield good results."

## 5. Theorems, lemmas, propositions, corollaries

None are proved. Statements with formal content:
- **Lemma `lem:scalingEquivalences`**: statement in Section 4. *Proof idea (mine):* a parameter multiplier $A$ rescales the gradient w.r.t. $w$ by $A$; SGD's effective change of $W=Aw$ is $A^2C\nabla_W$ so $A\to A\theta$ needs $C\to C/\theta^2$; Adam's update is gradient-scale invariant so $\Delta W=AC\,\mathrm{sign}$-like, needing $C\to C/\theta$. Paper: "easily derived via some simple calculations" (TP5.tex:2468).
- **Table 14 (`tab:mat`), entry sizes of $Av$** [TP5.tex:2338-2350]: for $A$ and $v$ correlated, both with $\Theta(1)$ entries: standard Gaussian $A\in\mathbb R^{n\times n}$: $\Theta(\sqrt n)$; (nonlinear) tensor product $A\in\mathbb R^{n\times n}$: $\Theta(n)$; vector $A\in\mathbb R^{1\times n}$: $\Theta(n)$. Derivations (heuristic, TP5.tex:2364-2436):
  - Linear tensor product $A=u\otimes v/n$: $Ax=u\frac{v^\top x}n\approx cu$, $c=\mathbb EZ^vZ^x$; $Z^{Ax}=Z^u\mathbb EZ^vZ^x$; sums of outer products add; entries of $A$ must be $\Theta(1/n)$ for $Ax=\Theta(1)$.
  - Nonlinear tensor product (Adam) `eq:nonlineartensor`: $A_{\alpha\beta}=\psi(u^1_\alpha,..,u^k_\alpha,v^1_\beta,..,v^k_\beta)$; Adam: `eq:Adamform` $(\mu/\sigma)_{\alpha\beta}=\psi(\cdot)\defeq\sum_i\gamma_iu^i_\alpha v^i_\beta\big/\sqrt{\sum_i\omega_i(u^i_\alpha v^i_\beta)^2}$ ($\gamma_i,\omega_i$ moving-average weights; bias correction omitted). With $\psi=n^{-1}\bar\psi$ ($\bar\psi$ independent of $n$, i.e. LR $1/n$): $(Ax)_\alpha\approx\mathbb E\bar\psi(u_\alpha,Z^v)Z^x\defeq\Psi(u_\alpha)$, $Z^{Ax}=\Psi(Z^{u^1},..,Z^{u^k})$; entries $\Theta(1/n)$ is the unique scaling.
  - Gaussian $A_{\alpha\beta}\sim\mathcal N(0,1/n)$: independent $x$: $\Theta(1/\sqrt n)$ entries; correlated $x$ reduces to $x=\phi(A^\top y,..)$; example $x=A^\top\mathbf 1$: $(AA^\top\mathbf1)_\alpha=\sum_\beta A_{\alpha\beta}^2+\sum_\beta\sum_{\gamma\ne\alpha}A_{\alpha\beta}A_{\gamma\beta}\approx1+\mathcal N(0,1)$, so same $\Theta(1/\sqrt n)$ scaling. Quick intuition: $A$ has $\Theta(1)$ operator norm w.h.p. (TP5.tex:2421-2423).
- **Derivation of Table 3 from the desiderata** [TP5.tex:2495-2538]:
  - Output weights $W\in\mathbb R^{1\times n}$: input $\Theta(1)$ so $W$ must be $\Theta(1/n)$; initialize with $\Theta(1/n)$-coordinates, $\Delta W$ also $\Theta(1/n)$: init $\mathcal N(0,\Theta(1/n^2))$, LR $\Theta(1/n)$ for both SGD and Adam.
  - Hidden weights: init $\Theta(1/\sqrt n)$-coordinates; $\Delta W$ $\Theta(1/n)$-coordinates. Adam: per-layer LR $\Theta(1/n)$. SGD: "with the scaling of output layers above ... the gradient of $W$ has $\Theta(1/n)$-coordinates, so the $\Theta(1)$ SGD LR derived above suffices".
  - Input weights $W\in\mathbb R^{n\times d}$: want $W\xi$ $\Theta(1)$, so $W$ and $\Delta W$ $\Theta(1)$: init variance $\Theta(1)$ (or $\Theta(1/\fanin)$), Adam LR $\Theta(n)$ (as printed; see 9a-7) and SGD LR $\Theta(n)$ since "the gradient of $W$ has $\Theta(1/n)$-coordinates". Biases: same as input weights with input 1.
  - Attention: see Section 4.
- **Why SP/NTP/other parametrizations cannot transfer** [TP5.tex:2544-2573]: SP with Adam LR $\Theta(1)$: $\Delta W$ is $\Theta(1)$-coordinates, preactivations blow up like $\Theta(n)$; LR $\Theta(1/n)$ avoids blow-up but gives a non-maximal feature-learning limit. SGD: gradient of an $\mathbb R^{n\times n}$ weight has $\Theta(1/\sqrt n)$-coordinates so LR $\Theta(1)$ makes preactivations scale like $\Theta(\sqrt n)$; LR $\Theta(1/\text{width})$ is a kernel-regime limit that "does not allow HP transfer". NTP: Word2Vec of TP4 has trivial performance, wider not better. Any kernel limit fails likewise; other *feature-learning* parametrizations "differ from μP essentially only in that some parameters are not updated maximally" and by TP4 Sec 6.4 those are "fixed at initialization" in the limit "so ... the learning rate of such parameters becomes useless", so "the HP landscape of the limit [cannot] reflect the HP landscape of finite-width neural networks". Stated as an argument (not a theorem).
- **Primer (multi-HP)** [TP5.tex:330-347, 1268-1286]: $F_n(c)\defeq\mathbb E_{x_1..x_n}f(c(x_1+\cdots+x_n))$ (`eqn:FnExample`) with $x_i$ iid zero-mean unit-variance, $f$ bounded continuous; $c=\alpha/\sqrt n$ gives $G_n(\alpha)\defeq F_n(c)\to\mathbb Ef(\mathcal N(0,\alpha^2))$; $G_N$ approximately minimized by $\alpha^*_n$, $F_N$ by $c^*_n\sqrt{n/N}$. Multi-HP: $F_n(c^1..c^k)\defeq\mathbb E f((c^1+\cdots+c^k)(x_1+\cdots+x_n))$; correct parametrization $\alpha^i=c^i\sqrt n$; reparametrizing only $\alpha^1$ gives optimum "$(\alpha^1)^*=\alpha^*-(c^1+\ldots+c^k)\sqrt n$" as printed (see 9a-1).

## 6. Derivation logic / heuristics

1. **CLT motivation for correct parametrization** (TP5.tex:317-374): scale $c_n=1/\sqrt n$ is the one for which $c_n\sum x_i$ is nontrivial; with $c=\alpha/\sqrt n$ the optimum $\alpha^*_n$ is approximately width independent. μP is the analogue of $\alpha$, SP of $c$; "a μP network has a well-defined infinite-width limit ... while a SP network does not (the limit will blow up)"; footnote: SP with LR $\Theta(1/\text{width})$ does have a limit but it is a kernel regime and does not allow HP transfer (TP5.tex:363-366).
2. **Reparametrize *all* HPs** (TP5.tex:370-374, 1283-1286): partially reparametrizing forces other HPs to compensate with width, distorting their optima; this is why SP wide models underperform μP even with tuned LR (they mis-scale parameter multipliers and input/output layer LRs, TP5.tex:371-372).
3. **Defects of SP** (Section 5): after 1 step logits and attention logits blow up with width in SP, but word embeddings do not (`fig:blowupafter1step`, std of $x_t-x_0$ over 4 Adam steps); scaling down the global LR to fix logits makes word embeddings effectively not learn (they update by a width-independent amount per step); "in SP, the optimal learning rate needs to mollify the blow-up ... but this implies others like word embeddings do not learn appreciably".
4. **Desiderata $\to$ rules** via Table 14 (CLT vs LLN) and the sizes of $A$ (see Section 5): output $\Theta(1/n)$; hidden init $\Theta(1/\sqrt n)$ with $\Delta W$ $\Theta(1/n)$; input $\Theta(1)$; biases like input; attention $1/d$ because $q^\top k=\Theta(d)$ (LLN) not $\Theta(\sqrt d)$.
5. **Zero-init of output and query layers** (App. D.2): remove the initial GP/variance mismatch between small and large width.
6. **Squashing activations** (App. D.3, TP5.tex:1321-1337): narrow nets saturate softmax/tanh more than wide ones, "a systematic bias toward small gradients and therefore distorting the hyperparameter landscape" (`fig: MLP_tanh`: with tanh, μP converges slower than relu "yet it still outperforms SP when width is increased"); "we recommend replacing non-essential squashing activation functions with ReLU, whose derivative depends only on the sign of the pre-activation". Superlinear activations have heavy tails and slow convergence.
7. **Enlarge $d_k$** (App. D.4): small $d_{head}=d_k$ gives a noisy HP landscape (`fig:Widen_QK`, IWSLT, $d_{model}=512$ at multiplier 1, $n_{head}=4$, minimum $d_q=d_k=128$ in the right panel); decouple $d_k$ from $d_{model}$, "pegging $d_k=32$ is generally effective"; justified by width-ratio theory and requires $1/d$ attention.
8. **Larger sequence length** (App. D.6): helps transfer of init std from narrow to wide, "It is not clear why".
9. **Useful HP transfer is a puzzle** (Section 9, TP5.tex:851-859): small model must be large enough for HP optimum to converge but small enough that function/loss does not converge; "HP optimum is a macroscopic or coarse variable which converges quickly with width, while the neural network function (and its loss) is ... microscopic"; explanation left to future work.
10. **Sample quality of proxy vs target** (TP5.tex:705-709): with few samples tuning the target directly is slightly better; gap vanishes with more samples; "narrower proxy model is a 'noisy estimator' of the wide target model [TP4]".
11. **Reverse-μTransfer** (App. I, TP5.tex:2253-2293): transfer instability-inducing HPs from a large model back to a small proxy to replicate/debug instability (two case studies: width-8192 wikitext-2 attention-logit blow-up replicated at width 256; a 6B SP model replicated at 100M).
12. **Coordinate checking** (App. D.1, TP5.tex:1293-1299): compute average coordinate size of every (pre)activation over a few training steps as width varies; incorrect implementations show blow-up or decay with width.

## 7. Empirical claims

- **Fig. 1 (`fig: figure1`)** [TP5.tex:171-180]: Transformers of varying $d_{model}$, Adam, post-LN (footnote TP5.tex:633), training loss vs LR; SP: optimal LR shifts with width and wider can underperform; μP: stable optimal LR; wide μP beats wide SP even with tuned LR (width-8192 case).
- **MLP on CIFAR-10 (`fig: MLP_relu_xent`)** [TP5.tex:404-422, 509-512]: ReLU, cross-entropy, SGD, 20 epochs, widths 256-8192; SP optimal LR shifts by "roughly an order of magnitude"; μP with $n_0=128$ stable and performance weakly improves with width.
- **Transformers wikitext-2 (`fig:wikitext2_mega`)** [TP5.tex:527-537, 619-634]: pre-LN, 2 blocks, 4 heads, widths/depths swept, 5 seeds, 10k steps, default width 256, depth 2, batch 20, seq 256, constant schedule; HPs swept: LR, $\alpha_{output}$, init std, LR schedule among (a) linear decay, (b) StepLR@[5k,8k] decay 0.1, (c) StepLR@[4k,7k] decay 0.3, (d) cosine, (e) constant, (f) inverse-sqrt. Claim: HPs generally stable across width/depth/batch/seq/steps beyond minimum scales; init std does not transfer well across depth. `fig:wikitext2_postln`, `fig: wikitext2_SP_MUP`, `fig:wikitext2_bsz_seqlen_step` (stable roughly when transferring from batch 32, seq 128, 5000 steps), `fig: iwslt14_SP`, `fig: wikitext2_nhead`, `fig: iwslt_ffn` (LR stable under $d_{ffn}$ varying by a factor 32), `fig:Widen_QK`.
- **Wider is better throughout training (`fig:wikitext2_wider_better`, `fig:oai_width_result`)** [TP5.tex:819-849]: μP: wider always better at any time; SP: not, depending on LR. GPT-3-style Transformer, 4 layers, widths 256 to 32,768, fixed HPs, 1 seed: "Modulo a brief period around 1e8 training tokens, wider is better throughout training".
- **IWSLT14 De-En (T4)** [TP5.tex:646-709, 1483-1495]: fairseq post-LN Transformer, 40M params (1x), proxy 0.25x width (4M); tuned $\eta$, $\alpha_{output}$, $\alpha_{attn}$ by random search; trial repeated 25 times, 5 seeds per selected HP, selection on validation loss; grids: $\eta=5\times10^{-4}\times2^z$, $z\in\{-1.5,-1.25,\ldots,1.25\}$; $\alpha_{output}=2^z$, $z\in\{-8,\ldots,7\}$; $\alpha_{attn}=2^z$, $z\in\{-3,\ldots,8\}$; Adam, 100 epochs.

| Setup | Total compute | #Samples | 25th | 50th | 75th | 100th |
|---|---|---|---|---|---|---|
| fairseq default | - | - | - | - | - | 35.40 |
| Tuning on 1x | 1x | 5 | 33.62 | 35.00 | 35.35 | 35.45 |
| Naive transfer from 0.25x | 1x | 64 | training diverged | | | |
| μTransfer from 0.25x | 1x | 64 | **35.27** | **35.33** | **35.45** | **35.53** |
  Pareto fig `fig:iwslt14_pareto`: median BLEU over 25 trials vs compute and vs samples; at equal samples μTransfer slightly underperforms, gap vanishes with more samples; dominates in compute.
- **WMT14 En-De (T5)** [TP5.tex:711-735, 1497-1510]: Transformer large (Vaswani) 211M params, proxy 15M ($d_{model}$ 1024$\to$256, $d_{ffn}$ 4096$\to$256, $n_{head}$ 16$\to$4); grids $\eta=6\times10^{-4}\times2^z$ ($z\in\{-1.5..1.25\}$), $\alpha_{output}$, $\alpha_{attn}$ as IWSLT; 3 trials.

| Setup | Total compute | #Samples | Worst | Median | Best |
|---|---|---|---|---|---|
| fairseq default | - | - | - | - | 26.40 |
| Tuning on 1x | 1x | 3 | training diverged (Worst, Median) | | 25.69 |
| Naive transfer from 0.25x | 1x | 64 | training diverged | | |
| μTransfer from 0.25x | 1x | 64 | **25.94** | **26.34** | **26.42** |
- **BERT (T6)** [TP5.tex:737-772, 1512-1542]: Megatron pre-LN BERT; proxy "BERT-prototype": 10 layers, $d_{model}=d_{ffn}=256$, 8 heads, $d_{head}=32$, 13M params; batch size 256; 256 random HP combinations, each $10^5$ steps (total tuning FLOPs $\approx$ one BERT-large pretraining for $10^6$ steps). Grids: $\eta=10^{-4}\times2^z$, $z\in\{1.5,2,2.5,3,3.5\}$; $\eta_{emb}=10^{-4}\times2^z$, $z\in\{-1,-0.5,0,0.5,1\}$; $\alpha_{output}=2^z$, $z\in\{2,4,6\}$; $\alpha_{attn}=2^z$, $z\in\{3,3.5,..,7\}$; $\alpha_{LNgain}=2^z$ and $\alpha_{bias}=2^z$, $z\in\{8.5,9,9.5,10,10.5\}$ (ranges chosen to include SP BERT-large's implicit values). Fine-tuning HPs hand-picked after training the full model (Adam LR $5\times10^{-5}$, batch 64, $\le5$ epochs, linear decay with 0.1 warmup, 128 tokens, MNLI and QQP); regularization HPs not transferred.

| Model | Method | Model speedup | Total speedup | Test loss | MNLI (m/mm) | QQP |
|---|---|---|---|---|---|---|
| BERT-base | Megatron default | 1x | 1x | 1.995 | 84.2/84.2 | 90.6 |
| BERT-base | Naive transfer | 4x | 40x | training diverged | | |
| BERT-base | μTransfer | 4x | 40x | **1.970** | **84.3/84.8** | **90.8** |
| BERT-large | Megatron default | 1x | 1x | 1.731 | 86.3/86.2 | 90.9 |
| BERT-large | Naive transfer | 22x | 220x | training diverged | | |
| BERT-large | μTransfer | 22x | 220x | **1.683** | **87.0/86.5** | **91.4** |
- **GPT-3 6.7B (T7, T10, T11)** [TP5.tex:774-817, 1544-2081]: target 32 blocks, width 4096, relative attention; proxy width 256 ($\approx$40M params, 168$\times$ smaller). Search space: LR $10^{\mathrm{U}(-4,-1)}$; initialization scale (all parameters multiplied) $10^{\mathrm{U}(-1,1)}$; attention temperature $4^{\mathrm U(-1,1)}$; output temperature $4^{\mathrm U(-1,1)}$; embedding multiplier $10^{\mathrm U(-1,1)}$; relative-position embedding multiplier $10^{\mathrm U(-1,1)}$. 467 proxy runs: 350 on 4B tokens (286 completed without diverging), 117 on 16B tokens (80 completed); target trained on 300B tokens. Chosen: **LR 0.006, initialization scale 2.5, embedding multiplier 10**, all others 1 (TP5.tex:1596-1597). Linear LR decay (found better than cosine on the proxy) to zero. Tuning cost $\frac{s(t_1N_1+t_2N_2)}{ST}\approx0.07$ with $s=40$M, $S=6.7$B, $t_1=4$B, $N_1=350$, $t_2=16$B, $N_2=117$ (printed "$N_1=117$"), $T=300$B. μTransfer model trained in FP32 after FP16 underflow in the backward pass caused divergences; baseline re-run (original HPs, full LR decay) used FP16 and **absolute** attention by mistake while the μTransfer model used relative attention. Selected results (T7), columns 6.7B+μP / 6.7B re-run / 6.7B [Brown] / 13B [Brown]: val loss 1.98 / 2.03 / - / -; PTB ppl 11.39 / 13.00; WikiText-103 ppl 8.56 / 9.13; One Billion Words ppl 20.51 / 21.70; LAMBADA zero/one/few-shot acc 73.4912 / 70.81 / 70.3 / 72.5, 69.8816 / 64.76 / 65.4 / 69.0, 74.71 / 77.12 / **79.1** / **81.3**; HellaSwag zero/one/few 72.0 / 66.7 / 67.4 / 70.9, 71.1 / 65.9 / 66.5 / 70.0, 72.4 / 66.4 / 67.3 / 71.3. Full per-task tables T10, T11 are at TP5.tex:1641-2081 and are **not transcribed** here. Claim: μTransferred 6.7B outperforms the published 6.7B and is comparable to the 13B.
- **ResNet CIFAR-10 (T12)** [TP5.tex:2088-2127]: DavidNet, SGD, 10 epochs, 15 seeds; tune on 0.5x model, test on 8x; "best HPs are different as the models are parametrized to be identical at 1x width".

| Transfer setup | Best $\eta$ | Best $\alpha_{output}$ | Valid. Acc. (0.5x) | Valid. Acc. (8x) |
|---|---|---|---|---|
| SP | 0.707 | 4 | 92.82% | 94.86% |
| μP | 0.5 | 4 | 92.78% | **95.29%** |
  μP outperforms SP by "$0.43\%\pm.001\%$".
- **Wide-ResNet ImageNet (T13)** [TP5.tex:2129-2161]: WRN-50-2-bottleneck, SGD, 50 epochs; proxy width multiplier 0.125, target 1; 64 random samples; grids $\eta=1\times2.048\times2^z$ ($z\in\{-5..4\}$), $\alpha_{output}=10\times2^z$ ($z\in\{-5..4\}$), weight decay $\gamma=3.05\times10^{-5}\times2^z$ and momentum $\beta=0.875\times2^z$ ($z\in\{-2,-1.5,..,1.5\}$).

| Transfer setup | Best $\eta$ | Best $\alpha_{output}$ | Best $\gamma$ | Best $\beta$ | Valid. Acc. (0.125x) | Valid. Acc. (1x) |
|---|---|---|---|---|---|---|
| SP | 32.768 | .625 | .000015 | .4375 | 58.12% | 76.75% |
| μP | 32.768 | .625 | .000015 | .4375 | 58.12% | **77.16%** |
  μP outperforms SP by 0.41% top-1.

## 8. Reference code pointers

- `github.com/microsoft/mup`, `pip install mup` (abstract, TP5.tex:168); implements Table 8 (TP5.tex:2248). Usage example is an image (`figures/mup_package_example.png`, TP5.tex:2243), not in the TeX. Described API: `set_base_shape(model, base_model)` attaches `p.infshape` (for each dimension, its base dimension and whether it is "infinite"); the Adam LR of hidden weights `p` is $\eta/$`p.infshape.width_mult()`, with `width_mult()` essentially $\mathrm{fan\_in}/\mathrm{base\_fan\_in}$ (TP5.tex:2249-2251). Two goals: minimise code changes; keep behaviour identical at the base model shape ("parametrization backward compatibility", TP5.tex:2220-2229). Two ways to set the base shape (target shape, so the target itself is in SP; or the exploratory small model); depth needs the base shape recreated at new depths (TP5.tex:2231-2237). Also includes a coordinate-checking method (TP5.tex:1299).
- fairseq (`github.com/pytorch/fairseq/.../translation/README.md`, TP5.tex:651): IWSLT/WMT baselines. "We found that fairseq by default actually implements both the fan-out initialization and the $\sqrt{\fanout}$ multiplier" (for the input layer, TP5.tex:916).
- Megatron BERT [`\cite{megatron}`], DavidNet [`\cite{davidnet}`], NVIDIA ResNet50 defaults (`\cite{nvidia_resnet50}`).
- No pseudocode beyond Algorithm 1.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED algebra error [TP5.tex:1284].** For $F_n(c^1..c^k)=\mathbb Ef((c^1+\cdots+c^k)\sum x_i)$ the optimum satisfies $c^1+\cdots+c^k=\alpha^*/\sqrt n$. With only $\alpha^1=c^1\sqrt n$ being optimized and $c^2..c^k$ fixed this gives $(\alpha^1)^*=\alpha^*-(c^2+\cdots+c^k)\sqrt n$. The paper prints $(c^1+\cdots+c^k)$, which would include the very variable being optimized. The qualitative conclusion ($(\alpha^1)^*$ blows up like $\sqrt n$) is unchanged. (typo; audit tp5-9a-1)
2. **VERIFIED std/variance conflation [TP5.tex:2487 vs 2472, 2485].** The lemma defines $W\sim\mathcal N(0,B^2)$ ($B$ a standard deviation) and uses $B=1/\fanin$ for Table 3 output weights (variance $1/\fanin^2$, correct). Applying $\theta=1/\sqrt{\fanin}$ gives $B/\theta=1/\sqrt{\fanin}$ (std; variance $1/\fanin$, as Table 9 states), but the text says "$B=1/\fanin$". (A and C values printed are right: $A=1/\sqrt{\fanin}$; $C=\eta$ for SGD, $\eta/\sqrt{\fanin}$ for Adam.)
3. **VERIFIED typo [TP5.tex:1623].** Tuning-cost list: "$t_2=16$ Billion ... $N_1=117$"; should be $N_2=117$. Numerical check: $40\text{M}\,(4\text{B}\cdot350+16\text{B}\cdot117)/(6.7\text{B}\cdot300\text{B})=0.065\approx0.07$ OK.
4. **VERIFIED symbol reuse [TP5.tex:1183-1184].** The MLP block of the Transformer walkthrough prints $W^1\sim\mathcal N(0,\sigma_q^2/d_{model})$ with $\eta_q$ and $W^2\sim\mathcal N(0,\sigma_k^2/d_{ffn})$ with $\eta_k$, reusing the attention-query/key symbols.
5. **VERIFIED (input weights and biases; audit tp5-9a-5, arXiv 2203.03466v2): $\epsilon$ rule inconsistent with the paper's own gradient sizes [TP5.tex:1256 vs 2513, 2497; 1141].** The paper says that, for non-negligible $\epsilon$, "for all parameters" $\epsilon\propto1/\fanin$ (added after the square root) or $1/\fanin^2$ (before). Under Table 3 (loss derivative $\Theta(1)$): output-weight gradient $=\chi x$ has $\Theta(1)$ entries; hidden, input and bias gradients are $dh\otimes x$ with $dh=\Theta(1/n)$ (TP5.tex:2507, 2513: "the gradient of $W$ has $\Theta(1/n)$-coordinates" for input weights). If $\epsilon$ must track the size of the gradient it is added to, then $\epsilon$ should be $\Theta(1/n)$ for hidden, input, bias, and $\Theta(1)$ for output weights. The paper's rule gives: input weights/biases $\fanin=\Theta(1)$ (TP5.tex:1141: independent of width) $\Rightarrow\epsilon=\Theta(1)$ (too large by $n$, in every table), hidden OK. Output weights get $1/n$ against a $\Theta(1)$ gradient under Table 3, which is only negligible-$\epsilon$ regime, harmless (not a fault). (`tests/references.py:30-33` records exactly the Complete(d)P version: input/hidden/bias $1/n$, output $\Theta(1)$.) The paper scopes this paragraph to negligible $\epsilon$ ("All of our derivations here assume $\epsilon$ is negligible", TP5.tex:1255), so this refines an explicitly heuristic rule. **Gauge nuance:** output-gradient size depends on the table. Under Table 3 (no multiplier) the output gradient is $\Theta(1)$, so the argument above holds. Under Table 8 the output weights carry multiplier $1/\fanin$, so their gradient is $\Theta(1/n)$ and the paper's $\epsilon\propto1/\fanin$ is right for output weights there. The input-weight and bias mismatch (constant $\epsilon$ vs needed $1/n$) persists in every table.
6. **SUSPECTED, an aside [TP5.tex:1233]; the parenthetical may intend Table 3's separate output LR.** For Frobenius-normalising optimizers the paper says LR for hidden weights should scale like $1/\sqrt{\fanin}$ "(for Table 3, the output weight learning rate should be likewise scaled)". Applying the paper's own argument (TP5.tex:1236-1240; update has Frobenius norm $\|w\|_F$, so rms entry $=\|w\|_F/\sqrt{\#\text{entries}}$): hidden $n\times n$, init var $1/n$: $\|w\|_F=\sqrt n$, rms entry $n^{-1/2}$, needed $1/n$, so factor $1/\sqrt n$ (agrees with the paper). Output $1\times n$ under Table 3 (init var $1/n^2$, needed entry size $1/n$): $\|w\|_F=n^{-1/2}$, rms entry $n^{-1/2}/\sqrt n=1/n$: already right, no extra scaling. Output under Table 8 (init var 1, needed entry size $\Theta(1)$): $\|w\|_F=\sqrt n$, rms entry $\sqrt n/\sqrt n=\Theta(1)$: also already right. So by the paper's own heuristic only the hidden weights need rescaling; the parenthetical is not supported as written (audit tp5-9a-6, arguable).
7. **VERIFIED internal inconsistency [TP5.tex:2512 vs 453, 2505-2507].** The derivation of input-weight rules says "initialization variance of $\Theta(1)$ ... and Adam learning rate $\Theta(n)$". Table 3 (TP5.tex:453) gives Adam LR $1$ for input weights and biases, and the paper's own Adam reasoning (Adam's update has $\Theta(1)$ entries per unit LR; for hidden weights "the per-layer LR is $\Theta(1/n)$" makes $\Delta W=\Theta(1/n)$) implies Adam LR $\Theta(1)$ for $\Delta W=\Theta(1)$. $\Theta(n)$ is the SGD LR (the next sentence). (audit tp5-9a-7, arXiv 2203.03466v2)
8. **CONVENTION (not an error) [TP5.tex:396, 411 vs 1161, 1179].** Main-text MLP uses $W\in\mathbb R^{\fanin\times\fanout}$ with $W^\top$ in the forward pass; App. B uses $\mathbb R^{\fanout\times\fanin}$ ("where the shapes are $\mathbb R^{\fanout\times\fanin}$").
9. **AMBIGUITY [TP5.tex:249-257 vs 2137-2161].** T1 lists "regularization (dropout, weight decay, etc)" as *not* μTransferable; the ImageNet experiment tunes weight decay $\gamma$ (and momentum $\beta$) on the proxy and transfers it, getting a gain over SP (T13, TP5.tex:2141-2159). App. B (TP5.tex:1262) says weight decay "should be scaled independently of width in SGD and AdamW". Not contradictory, but the caveat "weight decay doesn't transfer" is not tested by T13 (the SP and μP rows have the same transferred values).
10. **AMBIGUITY [TP5.tex:1227, 1263].** "weight decay is automatically scaled correctly in AdamW (but is incompatible with μP Adam)": "μP Adam" here means Adam with $L_2$ regularization (coupled). Not defined in the paper.
11. (Removed: our misreading; audit tp5-9a-11.)
12. **Observation [TP5.tex:2139, 2158].** In T13 the best $\eta=32.768=2.048\times2^4$ sits at the upper edge of its grid ($z\in\{-5..4\}$), so the transferred optimum may be grid-limited; best $\alpha_{output}=.625=10\times2^{-4}$ is interior.

### 9b. Discrepancies between this paper and our files

`docs/research/` has no TP5 note. Compared with `tests/references.py` `TP5_TABLE3` (lines 14-23) and with mentions of TP5 in `docs/research/mup_tp4.md` and `docs/research/complete_d_p.md`.

1. **`TP5_TABLE3` vs Table 3 (cell by cell): all twelve cells agree.** references.py:20-25: input init_std $\texttt{ONE}$ (paper: var $1/\fanin$, $\fanin$ finite $\Rightarrow\Theta(1)$ ✓), hidden init_std $n^{-1/2}$ (var $1/\fanin$ ✓), output init_std $n^{-1}$ (var $1/\fanin^2$ ✓), bias init_std $\texttt{ONE}$ ✓ (paper's init value for biases in practice is 0; rule is the input column). sgd_lr: input $n^1$ ✓, bias $n^1$ ✓, hidden ONE ✓, output $n^{-1}$ ✓. adam_lr: input ONE ✓, bias ONE ✓, hidden $n^{-1}$ ✓, output $n^{-1}$ ✓. The comment (references.py:17-18) "Table 3: muP with all multipliers 1" matches the paper's own "gets rid of parameter multipliers". The paper has no multiplier or $\epsilon$ row so nothing else to compare. (My Table numbering (T3 = `tab:MUP`) matches that comment.)
2. **$\epsilon$ rule vs `COMPLETE_D_P_EPS` (references.py:27-33).** TP5 states $\epsilon\propto1/\fanin$ (after sqrt) / $1/\fanin^2$ (before) "for all parameters" (TP5.tex:1256). references.py (Complete(d)P, input/hidden/bias $1/n$, output $\Theta(1)$) disagrees for input weights/biases ($\fanin$ constant $\Rightarrow$ TP5: constant) and for output weights (TP5: $1/n$; references: constant). See 9a-5 for why the TP5 rule is internally doubtful. This is not recorded in `KNOWN_DISAGREEMENTS` and TP5's $\epsilon$ rule is not recorded in references.py.
3. **Attention $1/d$.** `docs/research/mup_tp4.md:90, 145` say the attention $1/d_{head}$ logit scaling is from TP V: ✓ (Def 4.1, TP5.tex:519-523; App. B `AttnLogit` TP5.tex:1175). Note the paper additionally multiplies by $\sqrt{d_{head,0}}$ and $\alpha_{attn}$ (so that base width recovers $1/\sqrt{d_{head,0}}$).
4. **`complete_d_p.md:25`** calls the μP column "TP V 'Table 3' variant, no output multiplier": consistent with TP5 Table 3 (no multipliers). Table 8 (the `mup` package version) has output multiplier $1/\fanin$.
5. **`mup_tp4.md:72-81` (μP multiplier-free form)** vs TP5 Table 3: input (var $\Theta(1)$, SGD LR $\Theta(n)$), hidden (var $1/n$, LR $\Theta(1)$), output (var $1/n^2$, SGD LR $1/n$): all consistent. The note does not list Adam LRs; TP5 Table 3 gives Adam LR $1$/$1/\fanin$/$1/\fanin$ for input/hidden/output.
6. **"Zero-init of readout" [mup_tp4.md:55-56]** attributes zero-initialization to TP4's Cor 3.10; zero initialization of output/query layers is a TP5 recommendation (App. D.2), with a different motivation (removing the initial-GP mismatch between proxy and target).
7. **Weight decay.** CLAUDE.md step 6 says only that weight decay stays the same size as the update (on a fixed-radius sphere it is a pure LR rescaling); the $\sqrt{B/D}$ WD scaling is step 7. TP5 says weight decay is scaled independently of width in SGD and AdamW (TP5.tex:1262) and lists it as *not* μTransferable (T1). No fact conflicts, but our derived WD rules have no TP5 counterpart to validate against.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`tp5/TP5.tex`:

```tex
\hl{Purple text} highlights key differences from standard parametrization (SP); % [tex:435]
\ll{Gray text} recalls the corresponding SP. % [tex:436]
& \multicolumn{2}{c}{Input weights \& all biases} & & \multicolumn{2}{c}{Output weights} & & \multicolumn{2}{c}{Hidden weights} % [tex:446]
\\ % [tex:447]
Init.\ Var. & \multicolumn{2}{c}{$\nicefrac{1}{\fanin}$} & & \hl{$\nicefrac{1}{\fanin^2}$} & \ll{($\nicefrac{1}{\fanin}$)} & & \multicolumn{2}{c}{$\nicefrac{1}{\fanin}$} % [tex:449]
\\ % [tex:450]
SGD LR & \hl{$\fanout$} & \ll{($1$)} & & \hl{$\nicefrac 1 \fanin$} & \ll{($1$)} & & \multicolumn{2}{c}{$1$} % [tex:451]
\\ % [tex:452]
Adam LR & \multicolumn{2}{c}{$1$} & & \hl{$\nicefrac 1 \fanin$} & \ll{($1$)} & & \hl{$\nicefrac 1 \fanin$} & \ll{($1$)} % [tex:453]
\\ % [tex:454]
The \emph{Maximal Update Parametrization ($\mu$P) for a Transformer} is given by \cref{tab:MUP} and $1/d$ attention instead of $1/\sqrt{d}$, i.e. the attention logit is calculated as $q^\trsp k/d$ instead of $q^\trsp k / \sqrt d$ where query $q$ and key $k$ have dimension $d$. % [tex:520]
```

`tp5/TP5.tex`:

```tex
The $\fanout$ of a bias vector is its dimension (whereas $\fanin$ is 1). % [tex:434]
In general, the three columns here can be interpreted as linear layers that have \{finite, infinite, infinite\} input dimension and \{infinite, finite, infinite\} output dimension in an infinite-width network; this description generalizes more readily to other parameters such as those of layernorm. % [tex:438]
Suppose the key dimension $d_{k}$ is tending to infinity with width with number of heads $n_{head}$ fixed. Then the key-query contraction $q^{\trsp}k\in\R$ scales like $\Theta(d_{k})$ by Law of Large Numbers (instead of Central Limit Theorem because $q$ and $k$ are generally correlated) and desideratum \ref{enu:act1}, hence the $1/d_{k}$ we propose rather than $1/\sqrt{d_{k}}$. % [tex:2521]
Now suppose instead that $n_{head}$ tends to infinity with width with $d_{k}$ fixed. Let $K,Q\in\R^{N\times d_{k}\times n_{head}},V\in\R^{N\times d_{v}\times n_{head}}$ be keys, queries, and values across all heads and tokens. Thinking of $N\times d_{k}$ as constants, we may view attention as a nonlinearity coordinatewise in the $n_{head}$ dimension. Then it's clear that our parametrization described above already works. % [tex:2523]
If it is set to a non-negligible number, then it needs to be scaled, for all parameters, like $1/\fanin^2$ if it is added before the square root, or like $1/\fanin$ if it is added after the square root. % [tex:1256]
Weight decay should be scaled independently of width in SGD and AdamW, for all of our tables. % [tex:1262]
```
