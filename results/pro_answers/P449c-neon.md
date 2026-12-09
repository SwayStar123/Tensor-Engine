# P449c — Complete Resolution of Targets T4 and T5 (G9)

---

## Summary of Verdicts

| Target | Verdict | Headline Result |
|---|---|---|
| **T4** | **PROVED** | $\beta(\mathcal{P}, \psi) \ge \beta_{\mathrm{graph}}(\mathcal{P}, \psi)$ holds **unconditionally** for every live VarDim NETSOR$\top^+$ PL program — **neither (MDT) nor (LND) is needed**. More generally, for any **anisotropic pseudo-Lipschitz** ($\mathrm{APL}$) program, $\beta(\mathcal{P}, \psi) \ge \beta_{\mathrm{aniso}}(\mathcal{P}, \psi)$ unconditionally (Theorem 4.1). The key mechanism is a two-piece weighted remainder decomposition $|R^t_\alpha| \le A^t_\alpha + B^t_\alpha$ tracking $\|A^t\|_{\ell_2(w^{1-d_g(t)})} \le C_t^A\sqrt{Y}$ and $\|B^t\|_1 \le C_t^B Y^{\frac{1}{2}d_g(t)}$, which kills the cross-term degree inflation in $\frac{1}{\sqrt{n}}\langle G_s, \Delta h^{t-1}\rangle$ identically. |
| **T5** | **PROVED** (topological attainment & schedule iff; map-level necessary conditions + Fixed-Map Instanton Theorem; exact iff for arbitrary oscillating/non-homogeneous fixed maps remains **OPEN**) | **No topology-forced cancellation exists:** for **every** non-empty live program topology $\mathcal{T}$ (arbitrary matrix reuse across critical-chain stages, support trees, and readout path $\Gamma$), $\beta_{\mathrm{graph}}(\mathcal{T})$ is attained with arbitrarily small exponent constant $c_0 > 0$ (Theorem 5.2). Hence $\inf_{\Phi \text{ realizing } \mathcal{T}} \beta(\mathcal{T}, \Phi) = \beta_{\mathrm{graph}}(\mathcal{T})$ identically, yielding a per-topology a.s. schedule iff criterion (Corollary 5.3). At the fixed-map level $(\mathcal{T}, \Phi)$, we isolate all four map-cancellation mechanisms (with explicit counterexamples) and prove a Fixed-Map Instanton Attainment Theorem (Theorem 5.4) covering generic polynomial/ReLU-power maps, true-backprop MLPs with non-degenerate activations at every layer, and plain ResNets. |

Throughout, we work in the VarDim NETSOR$\top^+$ setting of §1 (matching [Profile.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/VardimReal/Profile.lean#L11-L71) and [RealRecursion.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/VardimReal/RealRecursion.lean#L18-L91)): finite non-empty class set $C$, width profiles $n \in \mathcal{B}_R = \{n \in \mathbb{N}_{\ge 1}^C : n_c \le R\nu\;\forall c\}$ with $\nu := \min_{c \in C} n_c$ and $\rho = n/\nu \in K_R$, independent matrices $A_1, \dots, A_M$ ($A_m \in \mathbb{R}^{n_{\mathrm{target}(m)} \times n_{\mathrm{source}(m)}}$ with i.i.d. $\mathcal{N}(0, \sigma_m^2 / n_m)$ entries in both orientations, $\sigma_m > 0$, $n_m := n_{\mathrm{source}(m)}$, $\sigma_{\min} := \min_m \sigma_m$, $\sigma_{\max} := \max_m \sigma_m$), constant initial vectors $a\mathbf{1}_c$, and causally ordered MatMuls $g^t = M_t h^{t-1}$ ($t = 1, \dots, D$) and scalar moments $\mu_j = n_{c_j}^{-1}\sum_{\alpha=1}^{n_{c_j}} f_j((g^s_\alpha)_{s \in \mathrm{in}(f_j)}; \mu_{<j})$ ($j = 1, \dots, J$). We cite the refereed Lemmas 1, 2, 3, 6a, 6b and Theorem T2 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md) (§2 givens).

---

# Target T4: Unconditional $\beta_{\mathrm{graph}}$ Without (MDT) or (LND), and Sharp Anisotropic Degrees

## 1. Anisotropic Pseudo-Lipschitz ($\mathrm{APL}$) Class and Sharp Degrees

### Definition 4.1 (Multi-Exponent Anisotropic Pseudo-Lipschitz Maps)
Let $m, J \in \mathbb{N}_0$, let $\mathcal{A}^{\mathrm{grow}} \subset \mathbb{N}_0^m$ be a finite non-empty set of multi-exponents, and for each $i \in \{1, \dots, m\}$ let $\mathcal{A}_i \subset \mathbb{N}_0^m$ be a finite set of multi-exponents (possibly empty if coordinate $i$ is not read). A Borel map $\phi : \mathbb{R}^m \times \mathbb{R}^J \to \mathbb{R}$ belongs to $\mathrm{APL}(\mathcal{A}^{\mathrm{grow}}, (\mathcal{A}_i)_{i=1}^m)$ if for every $K > 0$ there exist $C_K, L_K, L_K^\mu \ge 0$ and $P_\mu \in \mathbb{N}_0$ such that for all $x, y \in \mathbb{R}^m$ and all $\mu, \mu' \in \mathbb{R}^J$ with $\|\mu\|_2, \|\mu'\|_2 \le K$:
- **(A1) Anisotropic growth:**
  $$|\phi(x; \mu)| \le C_K \sum_{\alpha \in \mathcal{A}^{\mathrm{grow}}} \prod_{j=1}^m (1 + |x_j|)^{\alpha_j}.$$
- **(A2) Anisotropic $x$-increment bound:**
  $$|\phi(x; \mu) - \phi(y; \mu)| \le L_K \sum_{i=1}^m |x_i - y_i| \sum_{\gamma \in \mathcal{A}_i} \prod_{j=1}^m (1 + |x_j| + |y_j|)^{\gamma_j}.$$
- **(A3) Local $\mu$-Lipschitzness with polynomial $x$-weight:**
  $$|\phi(x; \mu) - \phi(x; \mu')| \le L_K^\mu \|\mu - \mu'\|_2 (1 + \|x\|_2)^{P_\mu}.$$

*(Convention for $m = 0$: $\mathcal{A}^{\mathrm{grow}} = \{()\}$, (A1) means $\sup_{\|\mu\|_2 \le K} |\phi(\mu)| \le C_K$, (A2) is vacuous, and (A3) means local Lipschitzness in $\mu$. Empty sums are $0$ and empty products are $1$.)*

**Special cases.**
1. *Isotropic $\mathrm{PL}(p)$ ($p \in \mathbb{N}_0$):* Every jointly $\mathrm{PL}(p)$ map satisfies $\mathrm{APL}(\mathcal{A}^{\mathrm{grow}}, (\mathcal{A}_i))$ with $\mathcal{A}^{\mathrm{grow}} = \{0\} \cup \{(p+1)e_j : 1 \le j \le m\}$ and $\mathcal{A}_i = \{0\} \cup \{p e_j : 1 \le j \le m\}$ (and $P_\mu = p$).
2. *Smooth bounded-derivative backprop gate $\phi(x_1, x_2) = \phi'(x_1) x_2$ ($|\phi'| \le M$, $\phi'$ Lipschitz):* $\mathcal{A}^{\mathrm{grow}} = \{(0, 1)\}$, $\mathcal{A}_1 = \{(0, 1)\}$, $\mathcal{A}_2 = \{(0, 0)\}$.
3. *Polynomial-growth backprop gate $\phi(x_1, x_2) = \phi'(x_1) x_2$ ($\phi' \in \mathrm{PL}(p-1)$, $p \ge 1$):* $\mathcal{A}^{\mathrm{grow}} = \{(0, 1), (p, 1)\}$, $\mathcal{A}_1 = \{(0, 1), (p-1, 1)\}$, $\mathcal{A}_2 = \{(0, 0), (p, 0)\}$.
4. *Gradient-norm test $\psi(x_1, x_2) = \phi'(x_1)^2 x_2^2$ ($\phi' \in \mathrm{PL}(p-1)$, $p \ge 1$):* $\mathcal{A}^{\mathrm{grow}} = \{(0, 2), (2p, 2)\}$, $\mathcal{A}_1 = \{(0, 2), (2p-1, 2)\}$, $\mathcal{A}_2 = \{(0, 1), (2p, 1)\}$.
5. *SwiGLU backprop gate $\phi(x_1, x_2, x_3) = \mathrm{SiLU}'(x_1) x_2 x_3$:* $\mathcal{A}^{\mathrm{grow}} = \{(0, 1, 1)\}$, $\mathcal{A}_1 = \{(0, 1, 1)\}$, $\mathcal{A}_2 = \{(0, 0, 1)\}$, $\mathcal{A}_3 = \{(0, 1, 0)\}$.

### Definition 4.2 (Live Reduction, Active Reverse Set, and Anisotropic Spike Degrees)
Replace $(\mathcal{P}, \psi)$ by its live sub-program $\mathcal{L}(\mathcal{P}, \psi)$ (smallest subset of MatMuls and moments closed backward from $\psi$ under input and moment reads; deleting dead instructions leaves $\mathrm{Ave}_c(n; \psi)$ and $\ell_c(\rho; \psi)$ identically unchanged). Assume $D \ge 1$ (if $D = 0$, $\mathrm{dev}(n) \equiv 0$).

1. **Row-wise hat support and active reverse set** (inductively for $t = 1, \dots, D$):
   $$\mathrm{supp}_h(t-1) := \bigcup_{s \in \mathrm{in}(t-1)} \mathrm{supp}_g(s), \qquad \widetilde{S}_t^\perp := \{r \in S_t^\perp : r \in \mathrm{supp}_h(t-1)\},$$
   $$\mathrm{supp}_g(t) := \{t\} \cup \bigcup_{r \in \widetilde{S}_t^\perp} \mathrm{supp}_h(r-1).$$
2. **Anisotropic degrees.** Suppose each $\phi_{t-1} \in \mathrm{APL}(\mathcal{A}^{\mathrm{grow}}_{t-1}, (\mathcal{A}_{t-1, i}))$, each moment $f_j \in \mathrm{APL}(\mathcal{A}^{\mathrm{grow}}_{f_j}, (\mathcal{A}_{f_j, i}))$, and $\psi \in \mathrm{APL}(\mathcal{A}^{\mathrm{grow}}_\psi, (\mathcal{A}_{\psi, i}))$. Given any map $F$ with ordered input G-vars $\mathrm{in}(F) = (s_1, \dots, s_m)$ having degrees $\mathbf{d} = (d_1, \dots, d_m) \in \mathbb{N}_{\ge 1}^m$, let $I_{\mathrm{rem}}(F) := \{i \in \{1, \dots, m\} : S_{s_i}^\perp \neq \emptyset\}$ be the subset of inputs that come from a MatMul with an earlier opposite-orientation use, and define:
   $$d_{\mathrm{grow}}(F; \mathbf{d}) := \max_{\alpha \in \mathcal{A}^{\mathrm{grow}}_F} \sum_{j=1}^m \alpha_j d_j, \qquad d_{\mathrm{rem}}(F; \mathbf{d}) := \max_{i \in I_{\mathrm{rem}}(F)} \max_{\gamma \in \mathcal{A}_{F, i}} \left(d_i + \sum_{j=1}^m \gamma_j d_j\right)$$
   (with $\max \emptyset := 0$). Define inductively for $t = 1, \dots, D$:
   $$d_h^{\mathrm{aniso}}(t-1) := \max\!\Big(d_{\mathrm{grow}}(\phi_{t-1}; \mathbf{d}),\; d_{\mathrm{rem}}(\phi_{t-1}; \mathbf{d})\Big) \in \mathbb{N}_0, \qquad d_g^{\mathrm{aniso}}(t) := \max\!\left(1,\; \max_{r \in \widetilde{S}_t^\perp} d_h^{\mathrm{aniso}}(r-1)\right) \in \mathbb{N}_{\ge 1}.$$
   For each live moment $f_j$ ($1 \le j \le J$) and for $\psi$, set $d_{\mathrm{obs}}(F) := \max(d_{\mathrm{grow}}(F; \mathbf{d}), d_{\mathrm{rem}}(F; \mathbf{d})) \in \mathbb{N}_0$. Define
   $$\beta_{\mathrm{aniso}}(\mathcal{P}, \psi) := \min\!\left(1,\;\; \min_{\substack{1 \le t \le D \\ d_h^{\mathrm{aniso}}(t-1) > 0}} \frac{1}{d_h^{\mathrm{aniso}}(t-1)},\;\; \min_{\substack{1 \le j \le J \\ d_{\mathrm{obs}}(f_j) > 0}} \frac{2}{d_{\mathrm{obs}}(f_j)},\;\; \frac{2}{d_{\mathrm{obs}}(\psi)}\right) \in (0, 1],$$
   with $2/0 := +\infty$.

**Immediate properties.**
- *(Monotonicity across G-vars):* For every $s \in \{1, \dots, D\}$, $\beta_{\mathrm{aniso}}(\mathcal{P}, \psi) \le 1 / d_g^{\mathrm{aniso}}(s)$ (if $d_g^{\mathrm{aniso}}(s) = 1$, $\beta_{\mathrm{aniso}} \le 1$; if $d_g^{\mathrm{aniso}}(s) > 1$, then $d_g^{\mathrm{aniso}}(s) = d_h^{\mathrm{aniso}}(r-1)$ for some $r \in \widetilde{S}_s^\perp$, so $\beta_{\mathrm{aniso}} \le 1/d_h^{\mathrm{aniso}}(r-1)$).
- *(Isotropic recovery):* When every $\phi_{t-1} \in \mathrm{PL}(p_{t-1})$, $f_j \in \mathrm{PL}(q_j)$, $\psi \in \mathrm{PL}(p_\psi)$ uses its isotropic $\mathrm{APL}$ specification above, $d_h^{\mathrm{aniso}}(t-1) = d_h(t-1)$, $d_g^{\mathrm{aniso}}(t) = d_g(t)$, $d_{\mathrm{obs}}(f_j) = (q_j+1)d_g(\mathrm{in}(f_j))$, $d_{\mathrm{obs}}(\psi) = (p_\psi+1)d_g(\mathrm{in}(\psi))$, and $\beta_{\mathrm{aniso}}(\mathcal{P}, \psi) = \beta_{\mathrm{graph}}(\mathcal{P}, \psi)$ identically.
- *(Complexity):* Computing $(d_g^{\mathrm{aniso}}, d_h^{\mathrm{aniso}}, \beta_{\mathrm{aniso}})$ is purely syntactic and takes $O(D^2 + \sum |\mathcal{A}|)$ arithmetic operations.

---

## 2. Main Theorem for T4

### Theorem 4.1 (Unconditional Anisotropic Per-Program Concentration — No (MDT), No (LND))
*Let $(\mathcal{P}, \psi)$ be any live VarDim NETSOR$\top^+$ program with constant initial vectors, arbitrary matrix reuse in both orientations, arbitrary singular empirical and limit Gram matrices, arbitrary moment feedback, and $\mathrm{APL}$ maps $\phi_{t-1}, f_j, \psi$ (Definition 4.1). Then for every $R \ge 1$ and every $\varepsilon \in (0, 1]$, there exist constants $C, c > 0$ and $N_0 \in \mathbb{N}$ (depending only on $\mathcal{P}, \psi, R, \varepsilon$) such that for all $n \in \mathcal{B}_R$ with $\nu = \min_{c \in C} n_c \ge N_0$,*
$$\mathbb{P}\big(|\mathrm{Ave}_c(n; \psi) - \ell_c(n/\nu; \psi)| \ge \varepsilon\big) \le C \exp\!\big(-c\,\nu^{\beta_{\mathrm{aniso}}(\mathcal{P}, \psi)}\big).$$
*In particular, $\beta(\mathcal{P}, \psi) \ge \beta_{\mathrm{aniso}}(\mathcal{P}, \psi)$ unconditionally.*

### Corollary 4.2 (Resolution of T4 — Unconditional $\beta_{\mathrm{graph}}$ Without (MDT) or (LND))
*For every live VarDim NETSOR$\top^+$ program $(\mathcal{P}, \psi)$ with heterogeneous jointly $\mathrm{PL}$ degrees $p_{t-1}, q_j, p_\psi \in \mathbb{N}_0$ (arbitrary degree drops at transpose steps, arbitrary singular Grams, arbitrary moment feedback), every $R \ge 1$, and every $\varepsilon \in (0, 1]$,*
$$\mathbb{P}\big(|\mathrm{dev}(n)| \ge \varepsilon\big) \le C \exp\!\big(-c\,\nu^{\beta_{\mathrm{graph}}(\mathcal{P}, \psi)}\big) \qquad (\forall n \in \mathcal{B}_R,\; \nu \ge N_0),$$
*so $\beta(\mathcal{P}, \psi) \ge \beta_{\mathrm{graph}}(\mathcal{P}, \psi)$ holds unconditionally.*

### Corollary 4.3 (Immediate Anisotropic Applications: MLPs, Gradient Norms, Plain ResNets, SwiGLU)
All below hold unconditionally on $\mathcal{B}_R$ for every depth $L \ge 2$ (moment-free, or with globally $\mathrm{APL}$ moment feedback):
1. **$L$-layer MLP forward + true backprop (recovering and sharpening Theorem 5 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md)):** Every forward MatMul $g^\ell = W_\ell h^{\ell-1}$ has $S_{g^\ell}^\perp = \emptyset$, so $d_g^{\mathrm{aniso}}(g^\ell) = 1$ and $g^\ell \notin I_{\mathrm{rem}}(u^\ell)$. Every backward MatMul $b^{\ell-1} = W_\ell^\top u^\ell$ has $\widetilde{S}_{b^{\ell-1}}^\perp \subseteq \{g^\ell\}$ and $d_g^{\mathrm{aniso}}(b^{\ell-1}) = d_h^{\mathrm{aniso}}(h^{\ell-1})$.
   - If $p = 0, p_{\mathrm{loss}} = 0$ and $\phi'_\ell$ is bounded Lipschitz: for $u^\ell = \phi'_\ell(g^\ell) b^\ell$, $I_{\mathrm{rem}}(u^\ell) = \{b^\ell\}$, so $d_{\mathrm{grow}} = 0\cdot 1 + 1\cdot 1 = 1$ and $d_{\mathrm{rem}} = 1 + 0 = 1$, giving $d_h^{\mathrm{aniso}}(u^\ell) = 1$ and $\beta_{\mathrm{aniso}} = \min(1, 2/d_{\mathrm{obs}}(\psi))$ at every depth $L \ge 2$.
   - If $p \ge 1$, $\phi_\ell \in \mathrm{PL}(p)$, $\phi'_\ell \in \mathrm{PL}(p-1)$: $d_g^{\mathrm{aniso}}(b^{\ell-1}) = p+1$, $d_h^{\mathrm{aniso}}(u^\ell) = p\cdot 1 + (p+1) = 2p+1$, giving $\beta_{\mathrm{aniso}} \ge \min(\frac{1}{p_{\mathrm{loss}}+1}, \frac{1}{2p+1}, \frac{2}{d_{\mathrm{obs}}(\psi)})$. Moreover, for the layer-1 gradient-norm test $\psi(g^1, b^1) = \phi'_1(g^1)^2 (b^1)^2$ at $L = 2$ (flagged as loose in [P445b-referee.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-referee.md#L241)), $d_{\mathrm{obs}}(\psi) = 2p\cdot 1 + 2(p+1) = 4p+2$, giving the sharp $\beta_{\mathrm{aniso}} = \frac{2}{4p+2} = \frac{1}{2p+1}$ instead of $(p+1)^{-2}$.
2. **Plain $L$-block ResNets (proving the previously unproved Corollary 5.1(1) for plain ResNets):**
   - *Post-activation residual* $x^\ell = x^{\ell-1} + W_\ell \phi_\ell(x^{\ell-1})$ ($\ell = 1, \dots, L$), backward $v^{\ell-1} = W_\ell^\top b^\ell$, $b^{\ell-1} = b^\ell + \phi'_\ell(x^{\ell-1}) \odot v^{\ell-1}$: forward uses are fresh ($S^\perp = \emptyset$, $d_g^{\mathrm{aniso}} = 1$, $d_h^{\mathrm{aniso}} = p+1$); expanding $b^\ell = u^L + \sum_{j=\ell+1}^L \phi'_j(x^{j-1}) \odot v^{j-1}$ expresses every backward input $b^\ell$ as an $\mathrm{APL}$ sum of terms $\phi'_j(x^{j-1}) v^{j-1}$ with $x^{j-1} \notin I_{\mathrm{rem}}$ and $d_g^{\mathrm{aniso}}(v^{j-1}) = p+1$. Hence $d_h^{\mathrm{aniso}}(b^\ell) = 1$ (for $p = 0, p_{\mathrm{loss}} = 0$) and $\max(p_{\mathrm{loss}}+1, 2p+1)$ (for $p \ge 1$), giving the exact same depth-independent exponents as the MLP.
   - *Pre-activation residual* $g^\ell = W_\ell x^{\ell-1}$, $x^\ell = x^{\ell-1} + \phi_\ell(g^\ell)$, backward $v^{\ell-1} = W_\ell^\top (\phi'_\ell(g^\ell) \odot b^\ell)$, $b^{\ell-1} = b^\ell + v^{\ell-1}$: every $x^{\ell-1} = x^0 + \sum_{j<\ell} \phi_j(g^j)$ has $d_h^{\mathrm{aniso}} = p+1$, so $d_g^{\mathrm{aniso}}(v^{\ell-1}) = p+1$, and $u^\ell = \phi'_\ell(g^\ell)(u^L + \sum_{j \ge \ell} v^j)$ again has $d_h^{\mathrm{aniso}}(u^\ell) = 1$ ($p = 0$) or $\max(p + p_{\mathrm{loss}} + 1, 2p+1)$ ($p \ge 1$). *(Note: $\varepsilon$-free pre-norm ResNets with RMSNorm/LayerNorm are locally $\mathrm{APL}$, not globally $\mathrm{APL}$; see §4.)*
3. **SwiGLU block forward + backward:** For $g^1 = W_1 x$, $g^2 = W_2 x$, $h = \mathrm{SiLU}(g^1) \odot g^2$, $g^3 = W_3 h$ (all forward $W_i$ fresh, $d_g^{\mathrm{aniso}} = 1$, $d_h^{\mathrm{aniso}}(h) = 2$), backward $b = W_3^\top u^3$ has $d_g^{\mathrm{aniso}}(b) = 2$, and the backward gate $u^1 = \mathrm{SiLU}'(g^1) \odot g^2 \odot b$ has $I_{\mathrm{rem}}(u^1) = \{b\}$, $d_h^{\mathrm{aniso}}(u^1) = 0\cdot 1 + 1\cdot 1 + 1\cdot 2 = 3$, giving exponent $1/3$ instead of the isotropic $\mathrm{PL}(2)$ bound $1/(3\cdot 2) = 1/6$.

### Remark 4.4 (Semantic / Parity-Filtered Active Set and Bounded-Oscillation Factors)
1. **Semantic active set:** If a subset $\widehat{S}_t^\perp \subseteq \widetilde{S}_t^\perp$ satisfies that for every $\Theta \in B_{K_{\mathrm{full}}}$, Lemma 3's equation (2.3) admits a solution $(\gamma_{t, r})_{r \in \widehat{S}_t^\perp}$ bounded by $C_t^{\mathrm{Stein}}(K_{\mathrm{full}}, R)$ with $\gamma_{t, r} = 0$ for $r \notin \widehat{S}_t^\perp$ (for example, whenever $\mathbb{E}_G[G_s \Phi^h_{t-1}(G; \Theta)] \equiv 0$ by parity, as in BP-like / even-nonlinearity programs), then the entire proof of Theorem 4.1 goes through verbatim with $\widehat{S}_t^\perp$ replacing $\widetilde{S}_t^\perp$, yielding an even sharper exponent $\beta_{\mathrm{aniso, eff}}(\mathcal{P}, \psi) \ge \beta_{\mathrm{aniso}}(\mathcal{P}, \psi)$.
2. **Bounded-oscillation factors on $I_{\mathrm{rem}}$:** For a map such as $\phi(x_1, x_2) = \sin(x_1) x_2$ when $x_1 \in I_{\mathrm{rem}}$, (A2) yields $d_{\mathrm{rem}} = d_1 + d_2 > d_2 = d_{\mathrm{grow}}$ because $|\sin(x_1) - \sin(y_1)| \le |x_1 - y_1|$ discards the uniform bound $|\sin(x_1) - \sin(y_1)| \le 2$. Whenever $d_{\mathrm{rem}} = d_{\mathrm{grow}}$ (which holds for all polynomials, ReLU powers, backprop gates with $g^\ell \notin I_{\mathrm{rem}}$, SwiGLU, etc.), $d_h^{\mathrm{aniso}}$ is sharp (attained by monomial witnesses $\prod_j \mathrm{ReLU}(x_j - T)^{e_j}$).

---

## 3. Complete Proof of Theorem 4.1

We first isolate the single elementary algebraic inequality that drives the superlinear remainder control.

### Lemma 4.5 (Normalized $\ell_2$-Product Inequality)
*Let $N, k \in \mathbb{N}_{\ge 1}$, let $v_0, v_1, \dots, v_k \in \mathbb{R}^N$, let $r \ge 1$, and let $\gamma_1, \dots, \gamma_k > 0$ satisfy $\Gamma := \sum_{j=1}^k \gamma_j \ge 1$. Then*
$$\left(\sum_{\alpha=1}^N |v_{0,\alpha}|^r \prod_{j=1}^k |v_{j,\alpha}|^{r\gamma_j}\right)^{\!1/r} \le \|v_0\|_2 \prod_{j=1}^k \|v_j\|_2^{\gamma_j}. \tag{4.1}$$

**Proof.** If any $\|v_j\|_2 = 0$ ($0 \le j \le k$), both sides vanish. Otherwise set $\hat{v}_j := |v_j|/\|v_j\|_2 \in [0, 1]^N$ ($\|\hat{v}_j\|_2 = 1$, $0 \le \hat{v}_{j,\alpha} \le 1$) and $\theta_j := \gamma_j / \Gamma \in (0, 1]$ ($\sum_{j=1}^k \theta_j = 1$). Since $r \ge 1$ and $\Gamma \ge 1$, we have $r \ge 1$ and $r\gamma_j \ge \gamma_j = \Gamma\theta_j \ge \theta_j$, hence $\hat{v}_{0,\alpha}^r \le \hat{v}_{0,\alpha}$ and $\hat{v}_{j,\alpha}^{r\gamma_j} \le \hat{v}_{j,\alpha}^{\theta_j}$ pointwise. By Cauchy–Schwarz and weighted AM–GM ($\prod_{j=1}^k \hat{v}_{j,\alpha}^{2\theta_j} \le \sum_{j=1}^k \theta_j \hat{v}_{j,\alpha}^2$),
$$\sum_{\alpha=1}^N \hat{v}_{0,\alpha}^r \prod_{j=1}^k \hat{v}_{j,\alpha}^{r\gamma_j} \le \sum_{\alpha=1}^N \hat{v}_{0,\alpha} \prod_{j=1}^k \hat{v}_{j,\alpha}^{\theta_j} \le \|\hat{v}_0\|_2 \left(\sum_{\alpha=1}^N \prod_{j=1}^k \hat{v}_{j,\alpha}^{2\theta_j}\right)^{\!1/2} \le \|\hat{v}_0\|_2 \left(\sum_{j=1}^k \theta_j \|\hat{v}_j\|_2^2\right)^{\!1/2} = 1.$$
Taking $1/r$-th powers (noting $1^{1/r} = 1$) and multiplying by $\|v_0\|_2 \prod_{j=1}^k \|v_j\|_2^{\gamma_j}$ yields (4.1). $\square$

---

### Proof of Theorem 4.1

Set $\beta := \beta_{\mathrm{aniso}}(\mathcal{P}, \psi) \in (0, 1]$ and $Y := c_0 \nu^\beta$ (with $c_0 \in (0, 1]$ to be chosen at the end as a function of $\delta$, and $\nu \ge N_0(\delta, c_0)$ so that $Y \ge 1$). Write $d_g(t) := d_g^{\mathrm{aniso}}(t)$ and $d_h(t-1) := d_h^{\mathrm{aniso}}(t-1)$ for brevity.

#### Step 1: Parameterized maps $\Phi^g_t, \Phi^h_{t-1}$, restricted Onsager sums, and deterministic radii
Apply Lemma 2 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L76-L87) to construct the independent Gaussians $G_1, \dots, G_D$ and the exact pseudoinverse-free identity (2.1). Define the parameter tuples $\Theta^{(t)}, \Theta^{\mathrm{full}}$ exactly as in §2.3 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L147-L152), **restricting** the Onsager sum in $\Phi^g_t$ to the active reverse set $\widetilde{S}_t^\perp$:
$$\Phi^g_t(z; \Theta^{(t)}) := \sum_{r \in S_t^=} \alpha_{t, r} z_r + \lambda_t z_t + \sum_{r \in \widetilde{S}_t^\perp} \gamma_{t, r}\,\Phi^h_{r-1}(z; \Theta^{(r-1)}).$$

For every fixed $\Theta \in B_K$, each $\phi_{t-1}(\cdot; \mu^{(t-1)})$ is globally $\mathrm{PL}(P_{t-1})$ in $x$ by (A2) (with $P_{t-1} := \max_i \max_{\gamma \in \mathcal{A}_{t-1, i}} \sum_j \gamma_j$), so Lemma 3 (mollified Stein identity) applies verbatim. By induction on $k \le D$, the symbolic unwinding $U^g_k(u; \Theta)$ depends only on $(u_j)_{j \in \mathrm{supp}_g(k)}$ and $U^h_{k-1}(u; \Theta)$ depends only on $(u_j)_{j \in \mathrm{supp}_h(k-1)}$. Gaussian mollification in $x$ preserves variable dependencies, so $\partial U^h_{t-1,\epsilon}/\partial u_r \equiv 0$ identically for all $r \in S_t^\perp \setminus \widetilde{S}_t^\perp$. Hence $\gamma_{t, r} = 0$ identically for $r \notin \widetilde{S}_t^\perp$, and Lemma 3 yields scalars $\gamma_{t, r} \in [-C_t^{\mathrm{Stein}}(K, R), C_t^{\mathrm{Stein}}(K, R)]$ ($r \in \widetilde{S}_t^\perp$) such that
$$\frac{n_{\mathrm{in}}(t)}{n_{m(t)}}\,\mathbb{E}_G\big[G_s\,\Phi^h_{t-1}(G; \Theta)\big] = \sum_{r \in \widetilde{S}_t^\perp} (A_{\mathrm{coeff}})_{r, s}\,\gamma_{t, r} \qquad (\forall s \in S_t^\perp). \tag{4.2}$$

By induction on $t = 1, \dots, D$ using (A1)–(A3), for every $K > 0$ there exist $C_t(K), L_t(K) > 0$ and a finite polynomial $\Theta$-Lipschitz degree $D_{\mathrm{Lip}} \in \mathbb{N}_0$ such that for all $\Theta, \Theta' \in B_K$ and all $z$:
$$|\Phi^g_t(z; \Theta)| \le C_t(K)(1 + \|z\|_2)^{d_g(t)}, \qquad |\Phi^h_{t-1}(z; \Theta)| \le C_t(K)(1 + \|z\|_2)^{d_h(t-1)}, \tag{4.3}$$
$$|\Phi^g_t(z; \Theta) - \Phi^g_t(z; \Theta')| + |\Phi^h_{t-1}(z; \Theta) - \Phi^h_{t-1}(z; \Theta')| \le L_t(K)\|\Theta - \Theta'\|_2 (1 + \|z\|_2)^{D_{\mathrm{Lip}}}. \tag{4.4}$$
*(Crucial point: in (4.3) the growth exponents are the exact anisotropic degrees $d_g(t), d_h(t-1)$; in (4.4) $D_{\mathrm{Lip}}$ may be strictly larger than $d_h(t-1)$, e.g. for $\phi'(x_1)x_2$ with bounded Lipschitz $\phi'$ or $\mu$-weight $P_\mu$, and will be absorbed harmlessly by polynomial-size nets on truncated rows in Step 2.)*

Construct deterministic radii $0 < K_1 \le \dots \le K_D \le K_{\mathrm{full}}$ strictly in forward causal order before invoking Step 2, exactly as in Lemma 5 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L223-L225), using only $\mathcal{P}, \psi, R$, and $C_t^{\mathrm{Stein}}$.

#### Step 2: Uniform empirical bounds at exponent $\beta = \beta_{\mathrm{aniso}}$ (with truncated-row nets)
Instantiate at $K = K_{\mathrm{full}}$. We construct a constant $M_0 \ge 1$ (independent of $c_0, \delta, n$) such that for every $\delta, c_0 \in (0, 1]$, there exist $C, c > 0$ and $N_0(\delta, c_0) \in \mathbb{N}$ for which, for all $n \in \mathcal{B}_R$ with $\nu \ge N_0(\delta, c_0)$, the event $\mathcal{E}_{\mathrm{good}}(\delta, c_0)$ defined by (1)–(5) below has $\mathbb{P}(\mathcal{E}_{\mathrm{good}}(\delta, c_0)) \ge 1 - C\exp(-c\nu^\beta)$:
1. *(Coordinate maxima $\mathcal{E}_{\max}$):* $\max_{\alpha \le n_c} \|\mathbf{G}_{c,\alpha}\|_2 \le M_0\sqrt{Y}$ for every $c \in C$. Write $w_{c,\alpha} := 1 + \|\mathbf{G}_{c,\alpha}\|_2 \ge 1$, so $\max_\alpha w_{c,\alpha} \le C_w \sqrt{Y}$ on $\mathcal{E}_{\max}$ with $C_w := 1 + M_0$ (as $Y \ge 1$).
2. *(Anisotropic moment envelopes):* For every class $c \in C$ and every exponent $r$ in the finite set
   $$\mathcal{R}_c := \{2\} \cup \{2 d_h(t-1) : c_{\mathrm{in}}(t) = c,\, d_h(t-1) > 0\} \cup \{d_{\mathrm{obs}}(f_j) : c_j = c,\, d_{\mathrm{obs}}(f_j) > 0\} \cup \{d_{\mathrm{obs}}(\psi) : c_\psi = c,\, d_{\mathrm{obs}}(\psi) > 0\},$$
   $$\frac{1}{n_c} \sum_{\alpha=1}^{n_c} w_{c,\alpha}^r \le M_0.$$
3. *(Uniform empirical averages):* For every $F(z; \Theta)$ among Gram products $\Phi^h_{r-1}\Phi^h_{t-1}$ ($r \in S_t^= \cup \{t\}$), live moments $f_j(\Phi^g; \mu_{<j})$, and test $\psi(\Phi^g; \mu^{\mathrm{all}})$,
   $$\sup_{\Theta \in B_K} \left|\frac{1}{n_c}\sum_{\alpha=1}^{n_c} F(\mathbf{G}_{c,\alpha}; \Theta) - \mathbb{E}_G[F(G; \Theta)]\right| \le \delta.$$
4. *(Uniform root-$n$ Stein fluctuations):* For every $t \le D$ and $s \in S_t^\perp$,
   $$\sup_{\Theta \in B_K} |F_{t, s}(\Theta)| \le M_0\sqrt{Y}, \qquad F_{t, s}(\Theta) := \frac{1}{\sqrt{n_{m(t)}}}\sum_{\alpha=1}^{n_{\mathrm{in}}(t)} \big(G_{s,\alpha}\Phi^h_{t-1}(\mathbf{G}_{c_{\mathrm{in}}(t),\alpha}; \Theta) - \mathbb{E}_G[G_s\Phi^h_{t-1}(G; \Theta)]\big).$$
5. *(Independent projections):* $|\langle \hat{u}_r, G_s\rangle|, |\langle \hat{u}_s, G_{r'}\rangle|, |\langle \hat{u}_s, G_t\rangle| \le M_0\sqrt{Y}$ for all $t, s \in S_t^\perp, r \in S_s^\perp, r' \in S_t^=$ ($r' > s$).

*Verification of $\mathbb{P}(\mathcal{E}_{\mathrm{good}}(\delta, c_0)^c) \le C e^{-c\nu^\beta}$:*
- (1) and (5) hold identically as in Lemma 4 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L193-L203) (with $M_0$ chosen large enough that $\mathbb{P}(\mathcal{E}_{\max}^c) \le 2|C| e^{-2Y}$ for $\nu \ge N_0(c_0)$).
- (2): Every $r \in \mathcal{R}_c$ has $\min(1, 2/r) \ge \beta$ by definition of $\beta_{\mathrm{aniso}}$, so Corollary 1a of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L66-L68) applies.
- (3) and (4) via truncated i.i.d. rows (decoupling $D_{\mathrm{Lip}}$ from $\beta$): Define the i.i.d. truncated rows $\overline{\mathbf{G}}_{c,\alpha} := \mathbf{G}_{c,\alpha}\mathbf{1}_{\{\|\mathbf{G}_{c,\alpha}\|_2 \le M_0\sqrt{Y}\}}$. For every $F$ in (3) with growth degree $r_F$ ($r_F \le \max \mathcal{R}_c$, hence $\min(1, 2/r_F) \ge \beta$):
  $$|F(\overline{\mathbf{G}}_{c,1}; \Theta) - \mathbb{E}[F(\overline{\mathbf{G}}_{c,1}; \Theta)]| \le C(K)\big((1 + \|\mathbf{G}_{c,1}\|_2)^{r_F} + \mathbb{E}[(1 + \|\mathbf{G}_{c,1}\|_2)^{r_F}]\big),$$
  which is dominated by a single $(n, Y, c_0, \Theta)$-independent sub-Weibull variable of exponent $\min(1, 2/r_F) \ge \beta$. Hence Corollary 1a gives $\mathbb{P}\big(\big|n_c^{-1}\sum_\alpha (F(\overline{\mathbf{G}}_\alpha; \Theta) - \mathbb{E}[F(\overline{\mathbf{G}}_1; \Theta)])\big| \ge \delta/3\big) \le C' e^{-c'\nu^\beta}$ at each fixed $\Theta \in B_K$.
  Similarly, for each $F_{t, s}$ in (4):
  - If $d_h(t-1) = 0$: $|\Phi^h_{t-1}(z; \Theta)| \le C(K)$, so $W_\alpha(\Theta) := \overline{G}_{s,\alpha}\Phi^h_{t-1}(\overline{\mathbf{G}}_\alpha; \Theta) - \mathbb{E}[\overline{G}_s\Phi^h_{t-1}(\overline{\mathbf{G}}_1; \Theta)]$ is dominated by $C'(K)(1 + \|\mathbf{G}_{c,1}\|_2)$, which is sub-Gaussian (hence sub-Weibull with $\alpha = 1$). Applying Lemma 1 of [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L55-L58) with $\alpha = 1$ and $t := C_0\sqrt{Y n_{\mathrm{in}}(t)}$ ($C_0 := \max(\sqrt{8B}, 4/c)$): since $\beta \le 1$, $Y = c_0\nu^\beta \le n_{\mathrm{in}}(t)$ implies $c(t/4) = \frac{c C_0}{4}\sqrt{Y n_{\mathrm{in}}(t)} \ge Y$ and $t^2/(8B n_{\mathrm{in}}(t)) \ge Y$, giving $\mathbb{P}(|\overline{F}_{t, s}(\Theta)| \ge \frac{1}{2}M_0\sqrt{Y}) \le C_2 e^{-Y/2}$ at each fixed $\Theta \in B_K$ (taking $M_0 \ge 2\sqrt{R}\,C_0$).
  - If $d_h(t-1) \ge 1$: $W_\alpha(\Theta)$ has growth degree $r := 1 + d_h(t-1) \ge 2$, and $Y = c_0\nu^\beta \le \nu^{1/d_h(t-1)} \le n_{\mathrm{in}}(t)^{1/(r-1)}$, so Corollary 1b gives $\mathbb{P}(|\overline{F}_{t, s}(\Theta)| \ge \frac{1}{2}M_0\sqrt{Y}) \le C_2 e^{-Y/2}$ at each fixed $\Theta \in B_K$.

  Because $\|\overline{\mathbf{G}}_{c,\alpha}\|_2 \le M_0\sqrt{Y} \le M_0\sqrt{\nu}$ deterministically, (4.4) implies that both the empirical average error in (3) and $\overline{F}_{t, s}(\Theta)$ in (4) are deterministically $L'_*(K)\nu^{D_*}$-Lipschitz on $B_K$ (with $D_* := \frac{1}{2}(D_{\mathrm{Lip}}' + 1)$ fixed independently of $n, c_0$). Covering $B_K \subset \mathbb{R}^{K_{\mathrm{full}}}$ by a net of mesh $\delta/(6 L'_*(K)\nu^{D_*})$ (for (3)) or $(4 L'_*(K)\nu^{D_*})^{-1}$ (for (4)) has cardinality $\le (C''(\delta, K)\nu^{D_*})^{K_{\mathrm{full}}}$, so the union bound costs $O(\log\nu) \ll c' Y$, yielding uniform bounds on $\overline{\mathbf{G}}_{c,\alpha}$ with failure probability $\le C e^{-c\nu^\beta}$ for $\nu \ge N_0(\delta, c_0)$.
  Finally, the truncation bias satisfies, by Cauchy–Schwarz,
  $$\big|\mathbb{E}[F(\overline{\mathbf{G}}_{c,1}; \Theta)] - \mathbb{E}[F(\mathbf{G}_{c,1}; \Theta)]\big| \le C(K)\big(\mathbb{E}[(1 + \|\mathbf{G}_{c,1}\|_2)^{2 r_F}]\big)^{1/2}\mathbb{P}(\|\mathbf{G}_{c,1}\|_2 > M_0\sqrt{Y})^{1/2} \le C'''(K)e^{-c_1 M_0^2 Y / 2},$$
  which even after multiplying by $\sqrt{R\nu}$ is $\le \min(\delta/3, 1)$ for $\nu \ge N_0(\delta, c_0)$. On $\mathcal{E}_{\max}$, $\overline{\mathbf{G}}_{c,\alpha} = \mathbf{G}_{c,\alpha}$ for all $\alpha$, transferring (3)–(4) identically to the untruncated sums.

#### Step 3: The Two-Piece Weighted Remainder Induction (Eliminating (MDT) and (LND))
Work deterministically on $\mathcal{E}_{\mathrm{good}}(\delta, c_0)$. For any class $c \in C$, integer $d \ge 1$, and vector $v \in \mathbb{R}^{n_c}$, define the weighted $\ell_2$ norm
$$\|v\|_{\ell_2(w^{1-d})} := \left(\sum_{\alpha=1}^{n_c} \frac{|v_\alpha|^2}{w_{c,\alpha}^{2(d-1)}}\right)^{\!1/2}.$$
Note that $\|v\|_{\ell_2(w^0)} = \|v\|_2$, $\|v\|_{\ell_2(w^{1-d_2})} \le \|v\|_{\ell_2(w^{1-d_1})}$ whenever $1 \le d_1 \le d_2$ (as $w_{c,\alpha} \ge 1$), and on $\mathcal{E}_{\max}$,
$$\|v\|_2 \le \left(\max_\alpha w_{c,\alpha}^{d-1}\right)\|v\|_{\ell_2(w^{1-d})} \le C_w^{d-1} Y^{\frac{d-1}{2}}\|v\|_{\ell_2(w^{1-d})}. \tag{4.5}$$

We prove by induction on $t = 1, \dots, D$ that there exist constants $C_t^A, C_t^B > 0$ depending only on $\mathcal{P}, \psi, R, K_{\mathrm{full}}, M_0$ (**strictly independent of $c_0, \delta, n$**) such that:
- $\Theta^{(t)} \in B_{K_t}$;
- $g^t = \widetilde{g}^t + R^t$, where $\widetilde{g}^t_\alpha := \Phi^g_t(\mathbf{G}_{c_{\mathrm{out}}(t), \alpha}; \Theta^{(t)})$ and $R^t = 0$ if $S_t^\perp = \emptyset$;
- there exist nonnegative vectors $A^t, B^t \in \mathbb{R}_{\ge 0}^{n_{\mathrm{out}}(t)}$ such that $|R^t_\alpha| \le A^t_\alpha + B^t_\alpha$ ($\forall \alpha$) and
  $$\|A^t\|_{\ell_2(w^{1-d_g(t)})} \le C_t^A \sqrt{Y}, \qquad \|B^t\|_1 \le C_t^B Y^{\frac{1}{2} d_g(t)}. \tag{$\mathrm{IH}_t$}$$

Notice immediately that $(\mathrm{IH}_t)$ together with (4.5) and $\|B^t\|_2 \le \|B^t\|_1$ implies
$$\|R^t\|_2 \le \|A^t\|_2 + \|B^t\|_2 \le \big(C_w^{d_g(t)-1} C_t^A + C_t^B\big) Y^{\frac{1}{2} d_g(t)} =: C_t^R Y^{\frac{1}{2} d_g(t)}. \tag{4.6}$$

**Base case ($t = 1$):** $S_1^\perp = \emptyset$, $\Delta h^0 = 0$, $R^1 = 0$, $A^1 = B^1 = 0$, $\Theta^{(1)} \in B_{K_1}$.

**Inductive step ($< t \Rightarrow t$, $t \ge 2$):** Assume $(\mathrm{IH}_s)$ holds for all $s < t$.

*Substep 3A (Propagation through $\phi_{t-1}$ to $\Delta h^{t-1} := h^{t-1} - \widetilde{h}^{t-1}$).*
Because the realized moments $\mu^{(t-1)}$ sit identically in $h^{t-1}$ and $\widetilde{h}^{t-1}$, $\Delta\mu^{(t-1)} = 0$.
- If $d_h(t-1) = 0$: then $d_{\mathrm{rem}}(\phi_{t-1}; \mathbf{d}) = 0$. Since every $d_g(s_i) \ge 1$, this forces either $I_{\mathrm{rem}}(t-1) = \emptyset$ (so $R^{s_i} = 0$ for every $s_i \in \mathrm{in}(t-1)$) or $\mathcal{A}_{t-1, i} = \emptyset$ for every $i \in I_{\mathrm{rem}}(t-1)$. By (A2), $\Delta h^{t-1} = 0$ identically; set $A^{h, t-1} := 0$, $B^{h, t-1} := 0$.
- If $d_h := d_h(t-1) \ge 1$: write $\mathrm{in}(t-1) = (s_1, \dots, s_m)$ with $d_j := d_g(s_j)$. For every $s_j \notin I_{\mathrm{rem}}(t-1)$, $R^{s_j} = 0$; by (4.3), $1 + 2|\widetilde{g}^{s_j}_\alpha| + |R^{s_j}_\alpha| \le C'(K) w_\alpha^{d_j} + |R^{s_j}_\alpha|$. Expanding each product in (A2) via $(a + b)^{\gamma_j} \le 2^{\gamma_j}(a^{\gamma_j} + b^{\gamma_j})$ gives
  $$|\Delta h^{t-1}_\alpha| \le C_1(K) \sum_{i \in I_{\mathrm{rem}}(t-1)} \sum_{\gamma \in \mathcal{A}_{t-1, i}} \sum_{T \subseteq \{j : \gamma_j \ge 1\}} |R^{s_i}_\alpha| \left(\prod_{j \notin T} w_\alpha^{\gamma_j d_j}\right)\!\left(\prod_{j \in T} |R^{s_j}_\alpha|^{\gamma_j}\right),$$
  where the empty-product terms with $\gamma_j = 0$ are simply $1$. Define $A^{h, t-1}, B^{h, t-1} \in \mathbb{R}_{\ge 0}^{n_{\mathrm{in}}(t)}$ by putting the $T = \emptyset$ part with $A^{s_i}$ into $A^{h, t-1}$ and the remaining terms ($T = \emptyset$ with $B^{s_i}$, plus all $T \neq \emptyset$) into $B^{h, t-1}$:
  $$A^{h, t-1}_\alpha := C_1(K) \sum_{i \in I_{\mathrm{rem}}} \sum_{\gamma \in \mathcal{A}_{t-1, i}} A^{s_i}_\alpha w_\alpha^{\sum_j \gamma_j d_j},$$
  $$B^{h, t-1}_\alpha := C_1(K) \sum_{i \in I_{\mathrm{rem}}} \sum_{\gamma \in \mathcal{A}_{t-1, i}} \!\left[ B^{s_i}_\alpha w_\alpha^{\sum_j \gamma_j d_j} + \sum_{\substack{T \subseteq \{j : \gamma_j \ge 1\} \\ T \neq \emptyset}} |R^{s_i}_\alpha| \left(\prod_{j \notin T} w_\alpha^{\gamma_j d_j}\right)\!\left(\prod_{j \in T} |R^{s_j}_\alpha|^{\gamma_j}\right) \right].$$
  Check both norms:
  1. *(Weighted $\ell_2$ norm of $A^{h, t-1}$):* For every $i \in I_{\mathrm{rem}}$ and $\gamma \in \mathcal{A}_{t-1, i}$, $d_i + \sum_j \gamma_j d_j \le d_{\mathrm{rem}} \le d_h$, and $w_\alpha \ge 1$, so
     $$\frac{A^{s_i}_\alpha w_\alpha^{\sum_j \gamma_j d_j}}{w_\alpha^{d_h - 1}} = \frac{A^{s_i}_\alpha}{w_\alpha^{d_i - 1}} \cdot w_\alpha^{d_i + \sum_j \gamma_j d_j - d_h} \le \frac{A^{s_i}_\alpha}{w_\alpha^{d_i - 1}}.$$
     Taking the $\ell_2$ norm over $\alpha$ and applying $(\mathrm{IH}_{s_i})$ yields $\|A^{h, t-1}\|_{\ell_2(w^{1-d_h})} \le C_{t-1}^{A, h}\sqrt{Y}$.
  2. *($\ell_1$ norm of $B^{h, t-1}$):* For the $B^{s_i}$ terms, $\max_\alpha w_\alpha^{\sum_j \gamma_j d_j} \le C_w^{\sum_j \gamma_j d_j} Y^{\frac{1}{2}\sum_j \gamma_j d_j}$ and $\|B^{s_i}\|_1 \le C_{s_i}^B Y^{\frac{1}{2} d_i}$ give $\le C Y^{\frac{1}{2}(d_i + \sum_j \gamma_j d_j)} \le C Y^{\frac{1}{2} d_h}$ (since $Y \ge 1$). For every non-empty $T \subseteq \{j : \gamma_j \ge 1\}$, we have $\gamma_j \ge 1$ for all $j \in T$, so $\Gamma_T := \sum_{j \in T} \gamma_j \ge 1$. Applying Lemma 4.5 at $r = 1$ and (4.6) gives
     $$\sum_\alpha \left(\prod_{j \notin T} w_\alpha^{\gamma_j d_j}\right) |R^{s_i}_\alpha| \prod_{j \in T} |R^{s_j}_\alpha|^{\gamma_j} \le \left(\max_\alpha w_\alpha^{\sum_{j \notin T} \gamma_j d_j}\right) \|R^{s_i}\|_2 \prod_{j \in T} \|R^{s_j}\|_2^{\gamma_j} \le C' Y^{\frac{1}{2}(d_i + \sum_{j=1}^m \gamma_j d_j)} \le C' Y^{\frac{1}{2} d_h}.$$
     Hence $\|B^{h, t-1}\|_1 \le C_{t-1}^{B, h} Y^{\frac{1}{2} d_h}$ (with $C_{t-1}^{A, h}, C_{t-1}^{B, h}$ independent of $c_0, \delta, n$).

In both cases ($d_h = 0$ or $d_h \ge 1$), by (4.5) and $\|B^{h, t-1}\|_2 \le \|B^{h, t-1}\|_1$, $\|\Delta h^{t-1}\|_2 \le C''_{t-1} Y^{\frac{1}{2} d_h}$. Since $\beta \le 1/d_h$ when $d_h \ge 1$, $Y^{d_h} = c_0^{d_h} \nu^{\beta d_h} \le c_0 \nu$, whence
$$\|\Delta h^{t-1}\|_{L_2(n_{\mathrm{in}}(t))} \le C''_{t-1}\nu^{-1/2} Y^{\frac{1}{2} d_h} \le C''_{t-1} c_0^{1/2} \le \delta$$
once $c_0 \le (\delta / C''_{t-1})^2$. Combining with Step 2(2)–(3) controls all Gram inner products $n_{m(t)}^{-1}\langle h^{r-1}, h^{t-1}\rangle$ ($r \in S_t^= \cup \{t\}$) within $C'_D \delta$, keeping $\sum_{r \in S_t^=} \alpha_{t, r}^2 + \lambda_t^2 \le R(M_{t-1} + 2)$.

*Substep 3B (Control of intermediate moments $f_j$ before MatMul $t$, and Step 3D for terminal moments & test $\psi$).*
We treat any observable $F \in \{f_1, \dots, f_J, \psi\}$ on class $c$ with inputs $\mathrm{in}(F) = (s_1, \dots, s_m)$ (all $s_j$ already having $(\mathrm{IH}_{s_j})$) uniformly here. Set $d_{\mathrm{obs}} := d_{\mathrm{obs}}(F)$. If $d_{\mathrm{obs}} = 0$, then $F(g_\alpha; \mu) = F(\widetilde{g}_\alpha; \mu)$ identically (same reason as $d_h = 0$). If $d_{\mathrm{obs}} \ge 1$, expand $|F(g_\alpha; \mu) - F(\widetilde{g}_\alpha; \mu)|$ by (A2) into terms indexed by $i \in I_{\mathrm{rem}}(F)$, $\gamma \in \mathcal{A}_{F, i}$, and $T \subseteq \{j : \gamma_j \ge 1\}$:
- **Case $T = \emptyset$:** Let $D_\gamma := \sum_{j=1}^m \gamma_j d_j$, so $d_i + D_\gamma \le d_{\mathrm{obs}}$.
  - If $D_\gamma = 0$: $n_c^{-1}\sum_\alpha |R^{s_i}_\alpha| \le \|R^{s_i}\|_{L_2(n_c)} \le C_{s_i}^R \nu^{-1/2} Y^{\frac{1}{2} d_i} \le C_{s_i}^R c_0^{1/2}$ (since $\beta \le 1/d_i$).
  - If $D_\gamma > 0$: apply Hölder's inequality with conjugate exponents $r' := \frac{d_i + D_\gamma}{D_\gamma} > 1$ and $r := \frac{d_i + D_\gamma}{d_i} > 1$:
    $$\frac{1}{n_c}\sum_{\alpha=1}^{n_c} |R^{s_i}_\alpha| w_\alpha^{D_\gamma} \le \|R^{s_i}\|_{L_r(n_c)} \left(\frac{1}{n_c}\sum_{\alpha=1}^{n_c} w_\alpha^{d_i + D_\gamma}\right)^{\!1/r'} \le M_0^{1/r'} \|R^{s_i}\|_{L_r(n_c)},$$
    where the envelope is controlled by Step 2(2) since $d_i + D_\gamma \le d_{\mathrm{obs}} \in \mathcal{R}_c$.
    - If $r \ge 2$: $\|R^{s_i}\|_{L_r(n_c)} = n_c^{-1/r}\|R^{s_i}\|_r \le \nu^{-1/r}\|R^{s_i}\|_2 \le C_{s_i}^R \nu^{-\frac{d_i}{d_i + D_\gamma}} Y^{\frac{1}{2} d_i} \le C_{s_i}^R c_0^{1/2}$, because $\beta \le \frac{2}{d_{\mathrm{obs}}} \le \frac{2}{d_i + D_\gamma} \implies \frac{1}{2}\beta d_i \le \frac{d_i}{d_i + D_\gamma}$.
    - If $1 < r < 2$: $\|R^{s_i}\|_{L_r(n_c)} \le \|R^{s_i}\|_{L_2(n_c)} \le C_{s_i}^R \nu^{-1/2} Y^{\frac{1}{2} d_i} \le C_{s_i}^R c_0^{1/2}$, because $\beta \le 1/d_i$.
- **Case $T \neq \emptyset$:** Let $D_{\mathrm{out}} := \sum_{j \notin T} \gamma_j d_j \ge 0$ and $D_{\mathrm{in}} := d_i + \sum_{j \in T} \gamma_j d_j \ge 2$, with $D_{\mathrm{out}} + D_{\mathrm{in}} = d_i + \sum_j \gamma_j d_j \le d_{\mathrm{obs}}$ and $\Gamma_T = \sum_{j \in T} \gamma_j \ge 1$.
  - If $D_{\mathrm{out}} = 0$: by Lemma 4.5 at $r = 1$ and (4.6),
    $$\frac{1}{n_c}\sum_\alpha |R^{s_i}_\alpha|\prod_{j \in T}|R^{s_j}_\alpha|^{\gamma_j} \le \nu^{-1}\|R^{s_i}\|_2\prod_{j \in T}\|R^{s_j}\|_2^{\gamma_j} \le C \nu^{-1} Y^{\frac{1}{2} D_{\mathrm{in}}} \le C c_0$$
    (since $\beta \le 2/d_{\mathrm{obs}} \le 2/D_{\mathrm{in}}$).
  - If $D_{\mathrm{out}} > 0$: apply Hölder with $r' := \frac{D_{\mathrm{out}} + D_{\mathrm{in}}}{D_{\mathrm{out}}} > 1$ and $r := \frac{D_{\mathrm{out}} + D_{\mathrm{in}}}{D_{\mathrm{in}}} > 1$, then Lemma 4.5 at this $r > 1$:
    $$\frac{1}{n_c}\sum_\alpha w_\alpha^{D_{\mathrm{out}}}|R^{s_i}_\alpha|\prod_{j \in T}|R^{s_j}_\alpha|^{\gamma_j} \le \left(\frac{1}{n_c}\sum_\alpha w_\alpha^{D_{\mathrm{out}}+D_{\mathrm{in}}}\right)^{\!1/r'} n_c^{-1/r}\left(\sum_\alpha |R^{s_i}_\alpha|^r\prod_{j \in T}|R^{s_j}_\alpha|^{r\gamma_j}\right)^{\!1/r}$$
    $$\le M_0^{1/r'} \nu^{-\frac{D_{\mathrm{in}}}{D_{\mathrm{out}}+D_{\mathrm{in}}}} \|R^{s_i}\|_2\prod_{j \in T}\|R^{s_j}\|_2^{\gamma_j} \le C' \nu^{-\frac{D_{\mathrm{in}}}{D_{\mathrm{out}}+D_{\mathrm{in}}}} Y^{\frac{1}{2} D_{\mathrm{in}}} \le C' c_0,$$
    since $\beta \le \frac{2}{d_{\mathrm{obs}}} \le \frac{2}{D_{\mathrm{out}} + D_{\mathrm{in}}}$.

Choosing $c_0(\delta)$ small enough makes every remainder error $n_c^{-1}\sum_\alpha |F(g_\alpha; \mu) - F(\widetilde{g}_\alpha; \mu)| \le \delta$, which combined with Step 2(3) proves approximate fixed-point equations for all intermediate moments before MatMul $t$ (keeping $|\mu_j| \le M^\mu_{t-1} + 2$).

*Substep 3C (MatMul $t$ — closing $(\mathrm{IH}_t)$ without degree inflation).*
If $S_t^\perp = \emptyset$, Lemma 2 gives $g^t = \widetilde{g}^t$ and $R^t = 0$, so $(\mathrm{IH}_t)$ holds with $A^t = B^t = 0$. Suppose $S_t^\perp \neq \emptyset$. By Lemma 2(2) and (4.2), since $h^{r-1} \in V_t = \mathrm{span}\{\hat{u}_s : s \in S_t^\perp\}$ for $r \in \widetilde{S}_t^\perp$, we have $\Theta^{(t)} \in B_{K_t}$ and $g^t = \widetilde{g}^t + R^t$ with
$$R^t = \sum_{r \in \widetilde{S}_t^\perp} \gamma_{t, r}\,\Delta h^{r-1} + \sum_{s \in S_t^\perp} c_{t, s}\,\hat{u}_s, \tag{4.7}$$
$$c_{t, s} := F_{t, s}(\Theta^{(t-1)}) + \frac{1}{\sqrt{n_{m(t)}}}\langle G_s, \Delta h^{t-1}\rangle - \sum_{r \in S_s^\perp}\alpha_{t, r}\langle \hat{u}_r, G_s\rangle - \sum_{\substack{r \in S_t^= \\ r > s}}\alpha_{t, r}\langle \hat{u}_s, G_r\rangle - \lambda_t\langle \hat{u}_s, G_t\rangle.$$

**The crucial cross-term bound (killing the (MDT)/(LND) obstruction):** Fix any $s \in S_t^\perp$ (note $c_{\mathrm{out}}(s) = c_{\mathrm{in}}(t)$, so $G_{s,\alpha}$ is a coordinate of $\mathbf{G}_{c_{\mathrm{in}}(t),\alpha}$, hence $|G_{s,\alpha}| \le w_{c_{\mathrm{in}}(t),\alpha}$). If $d_h(t-1) = 0$, then $\Delta h^{t-1} = 0$. If $d_h := d_h(t-1) \ge 1$, substitute $|\Delta h^{t-1}_\alpha| \le A^{h, t-1}_\alpha + B^{h, t-1}_\alpha$ from Substep 3A:
1. *(Weighted Cauchy–Schwarz on $A^{h, t-1}$):*
   $$\frac{1}{\sqrt{n_{m(t)}}}\sum_{\alpha=1}^{n_{\mathrm{in}}(t)} |G_{s,\alpha}|\,A^{h, t-1}_\alpha = \frac{1}{\sqrt{n_{m(t)}}}\sum_{\alpha=1}^{n_{\mathrm{in}}(t)} \big(|G_{s,\alpha}|\,w_{c_{\mathrm{in}}(t),\alpha}^{d_h - 1}\big)\cdot\frac{A^{h, t-1}_\alpha}{w_{c_{\mathrm{in}}(t),\alpha}^{d_h - 1}}$$
   $$\le \sqrt{\frac{n_{\mathrm{in}}(t)}{n_{m(t)}}} \left(\frac{1}{n_{\mathrm{in}}(t)}\sum_{\alpha=1}^{n_{\mathrm{in}}(t)} w_{c_{\mathrm{in}}(t),\alpha}^{2 d_h}\right)^{\!1/2} \|A^{h, t-1}\|_{\ell_2(w^{1-d_h})} \le \sqrt{R M_0}\,C_{t-1}^{A, h}\sqrt{Y},$$
   because $2 d_h \in \mathcal{R}_{c_{\mathrm{in}}(t)}$ is controlled by Step 2(2)!
2. *($\ell_\infty$–$\ell_1$ Hölder on $B^{h, t-1}$):*
   $$\frac{1}{\sqrt{n_{m(t)}}}\sum_{\alpha=1}^{n_{\mathrm{in}}(t)} |G_{s,\alpha}|\,B^{h, t-1}_\alpha \le \frac{\|G_s\|_\infty}{\sqrt{\nu}}\|B^{h, t-1}\|_1 \le \frac{M_0\sqrt{Y}}{\sqrt{\nu}}\cdot C_{t-1}^{B, h} Y^{\frac{1}{2} d_h} = M_0 C_{t-1}^{B, h}\sqrt{Y}\left(\frac{Y^{d_h}}{\nu}\right)^{\!1/2} \le M_0 C_{t-1}^{B, h}\sqrt{Y},$$
   because $Y^{d_h} \le c_0\nu \le \nu$ (as $\beta \le 1/d_h$ and $c_0 \le 1$)!

Combining with Step 2(4)–(5) yields $|c_{t, s}| \le C_t^{\mathrm{proj}}\sqrt{Y}$ for every $s \in S_t^\perp$, with $C_t^{\mathrm{proj}}$ independent of $c_0, \delta, n$ — **with NO factor of $Y^{\frac{1}{2}d_g(k)}$ regardless of any degree drop $d_g(k) > d_g(t)$**.

Now define $A^t, B^t \in \mathbb{R}_{\ge 0}^{n_{\mathrm{out}}(t)}$ from (4.7) (noting $c_{\mathrm{in}}(r) = c_{\mathrm{out}}(t)$ for every $r \in \widetilde{S}_t^\perp$, and $\Delta h^{r-1} = 0$ if $d_h(r-1) = 0$):
$$A^t_\alpha := \sum_{\substack{r \in \widetilde{S}_t^\perp \\ d_h(r-1) \ge 1}} |\gamma_{t, r}|\,A^{h, r-1}_\alpha + \left|\sum_{s \in S_t^\perp} c_{t, s}\,\hat{u}_{s,\alpha}\right|, \qquad B^t_\alpha := \sum_{\substack{r \in \widetilde{S}_t^\perp \\ d_h(r-1) \ge 1}} |\gamma_{t, r}|\,B^{h, r-1}_\alpha.$$
Since $1 \le d_h(r-1) \le d_g(t)$ for every $r \in \widetilde{S}_t^\perp$ with $d_h(r-1) \ge 1$, $w_{c_{\mathrm{out}}(t),\alpha} \ge 1$, $Y \ge 1$, and $\|\hat{u}_s\|_2 \le 1$:
$$\|A^t\|_{\ell_2(w^{1-d_g(t)})} \le \sum_{\substack{r \in \widetilde{S}_t^\perp \\ d_h(r-1) \ge 1}} C_t^{\mathrm{Stein}} \|A^{h, r-1}\|_{\ell_2(w^{1-d_h(r-1)})} + \sum_{s \in S_t^\perp} |c_{t, s}|\,\|\hat{u}_s\|_2 \le C_t^A\sqrt{Y},$$
$$\|B^t\|_1 \le \sum_{\substack{r \in \widetilde{S}_t^\perp \\ d_h(r-1) \ge 1}} C_t^{\mathrm{Stein}} \|B^{h, r-1}\|_1 \le \sum_r C_t^{\mathrm{Stein}} C_{r-1}^{B, h} Y^{\frac{1}{2} d_h(r-1)} \le C_t^B Y^{\frac{1}{2} d_g(t)}.$$
This closes $(\mathrm{IH}_t)$ for $t = 1, \dots, D$.

#### Step 4: Terminal moments, test $\psi$, and deterministic compactness anchoring
Running Substep 3B on each terminal moment $f_j$ in causal order and then on $\psi$ proves $|\mu_j - \mathbb{E}_G[f_j(\Phi^g(G; \Theta^{(D)}); \mu_{<j})]| \le C'_D\delta$ and $|\mathrm{Ave}_c(n; \psi) - \mathbb{E}_G[\psi(\Phi^g(G; \Theta^{(D)}); \mu^{\mathrm{all}})]| \le C'_D\delta$ on $\mathcal{E}_{\mathrm{good}}(\delta, c_0(\delta))$. Applying Lemma 6b (deterministic compactness anchoring, using Lemma 6a(2) which needs no non-degeneracy) with $\delta := \min(\delta_{\mathrm{6b}}(\varepsilon, R, \mathcal{P}, \psi), \frac{\varepsilon}{2 C'_D})$ yields $|\mathrm{Ave}_c(n; \psi) - \ell_c(n/\nu; \psi)| \le \varepsilon$ on $\mathcal{E}_{\mathrm{good}}(\delta, c_0(\delta))$. Hence $\mathbb{P}(|\mathrm{dev}(n)| \ge \varepsilon) \le \mathbb{P}(\mathcal{E}_{\mathrm{good}}(\delta, c_0(\delta))^c) \le C\exp(-c\nu^{\beta_{\mathrm{aniso}}(\mathcal{P}, \psi)})$. $\square$

---

## 4. Necessity of Each Hypothesis of Theorem 4.1 (Explicit Counterexamples)

1. **Balanced box $n \in \mathcal{B}_R$ ($n_c \le R\nu$) cannot be dropped:**
   Let $C = \{c_1, c_2\}$, $n_{c_1} = N$, $n_{c_2} = N^2$, $A : c_1 \to c_2$ ($N^2 \times N$ with i.i.d. $\mathcal{N}(0, 1/N)$ entries), $g^1 = A^\top \mathbf{1}_{c_2} \in \mathbb{R}^N$, $\mu_1 = N^{-1}\sum_{j=1}^N g^1_j$, $\psi = \tanh(\mu_1)$ (bounded, $1$-Lipschitz, $\beta_{\mathrm{aniso}} = 1$, $\ell(\rho; \psi) = 0\;\forall\rho$). Directly,
   $$\mu_1 = \frac{1}{N}\sum_{j=1}^N \sum_{i=1}^{N^2} A_{ij} \sim \mathcal{N}\!\left(0,\; \frac{N \cdot N^2}{N^2 \cdot N}\right) = \mathcal{N}(0, 1),$$
   so $\mathbb{P}(|\mathrm{dev}(N, N^2)| \ge \tanh(1)) = \mathbb{P}(|Z| \ge 1) > 0.31$ for every $N \ge 1$: even convergence in probability fails.
2. **Anisotropic growth / increment degrees (A1)–(A2) cannot be relaxed:**
   - Increasing any monomial exponent strictly reduces $\beta$: on $g^1 = A_0\mathbf{1}$, $h^1 = \mathrm{ReLU}(g^1)^{p_1+1}$, $g^2 = A h^1$, $g^3 = A^\top g^2$ ($d_g(1)=1, d_g(3)=p_1+1$), taking $h^3 = \mathrm{ReLU}(g^1)^{e_1}\mathrm{ReLU}(g^3)^{e_2}$ ($d_h^{\mathrm{aniso}} = e_1 + e_2(p_1+1)$) and fresh readout $g^4 = B h^3$, $\psi(g^4) = \min(|g^4|, 1)$ yields (by Theorem 5.4 below) $\mathbb{P}(|\mathrm{dev}| \ge \varepsilon_0) \ge c_1 \exp(-C \nu^{1/(e_1 + e_2(p_1+1))})$, so no larger exponent holds.
   - Dropping polynomial growth altogether to $\phi(x) = e^{|x|}$ on $g^1 = A_0\mathbf{1}$, $\psi(g^1) = e^{|g^1|}$ yields $\mathbb{P}(n^{-1}\sum_i e^{|g^1_i|} \ge \mathbb{E}[e^{|Z|}] + 1) \ge \mathbb{P}(|g^1_1| \ge \log(3n)) \ge c e^{-\frac{1}{2}(\log(3n))^2}$, which beats $\exp(-c n^\beta)$ for every $\beta > 0$.
3. **Local $\mu$-Lipschitzness (A3) / continuity at $\mu^*$ cannot be dropped:**
   Take $g^1 = A_0\mathbf{1}$, $\mu_1 = n^{-1}\sum_i g^1_i \sim \mathcal{N}(0, 1/n)$ ($\mu_1^* = 0$), and $\psi(g^1; \mu_1) = \mathbf{1}_{\{\mu_1 > 0\}}$ (satisfies (A1)–(A2) with $d_{\mathrm{obs}} = 0$, fails (A3)): $\mathrm{Ave}(n; \psi) \sim \mathrm{Bernoulli}(1/2)$ for every $n$, failing convergence in probability.
4. **Gaussian matrix entries cannot be relaxed to finite-moment heavy-tailed entries:**
   Take $D = 1$, $g^1 = A\mathbf{1}$ where $A_{ij} = \xi_{ij}/\sqrt{n}$ with i.i.d. symmetric Pareto($\alpha$) entries ($\mathbb{P}(|\xi_{ij}| \ge t) = (1 + t)^{-\alpha}$, $\alpha > 2$, normalized to unit variance), $\psi(x) = x^2$ ($\beta_{\mathrm{aniso}} = 1$). On the event $\{|\xi_{1, 1}| \ge 2n\}$ (probability $\ge c n^{-\alpha}$) and $\{|\sum_{j=2}^n \xi_{1, j}| \le n\}$ (independent, probability $\ge 1/2$), $(g^1_1)^2 \ge n$, so $\mathrm{Ave}((g^1)^2) \ge 1 + \dots$ — specifically, with $|\xi_{1, 1}| \ge 3 n$ we get $(g^1_1)^2/n \ge 4$, giving $\mathbb{P}(|\mathrm{dev}(n)| \ge 1) \ge c' n^{-\alpha}$, never stretched-exponential.
5. **Constant (or sub-Gaussian) initial vectors cannot be dropped:**
   Replacing $h^0 = \mathbf{1}$ by an independent heavy-tailed initial vector $h^0$ with i.i.d. symmetric Pareto($\alpha$) entries ($\alpha > 2$) on $g^1 = A h^0$, $\psi(g^1) = \min(|g^1|, 1)$ yields $\mathbb{P}(n^{-1}\|h^0\|_2^2 \ge 400) \ge \mathbb{P}(|h^0_1| \ge 20\sqrt{n}) \ge c n^{-\alpha/2}$, on which $g^1 \mid h^0 \sim \mathcal{N}(0, \tau^2 I_n)$ with $\tau \ge 20$ gives $\mathbb{P}(|\mathrm{dev}(n)| \ge 0.2) \ge c' n^{-\alpha/2}$.

---

# Target T5: Attainment With Matrix Reuse on Critical Paths, and Map-Level Characterization

## 1. Key Structural Lemma: Dyck Words With Arbitrary Matrix Reuse

Every linear operator produced by unfolding a support derivation tree $\Pi$ (even when a single matrix is reused arbitrarily many times in both orientations) belongs to the class of **Dyck words** over the paired alphabet $\{(A_m, A_m^\top), (A_m^\top, A_m)\}_{m=1}^M$: the smallest class $\mathcal{D}$ of class-endomorphism matrix products $P \in \mathbb{R}^{n_c \times n_c}$ ($c \in C$) containing:
- $I_{n_c}$ (length $0$),
- $M^\top Q M \in \mathbb{R}^{n_c \times n_c}$ whenever $M \in \{A_m, A_m^\top\} : c \to d$ and $Q \in \mathcal{D}$ on class $d$ (length $2L_Q + 2$),
- $Q_2 Q_1 \in \mathbb{R}^{n_c \times n_c}$ whenever $Q_1, Q_2 \in \mathcal{D}$ on class $c$ (length $2L_{Q_1} + 2L_{Q_2}$).

Define the **canonical non-crossing weight** $c_{\mathrm{can}}(P; n)$ recursively by:
$$c_{\mathrm{can}}(I_{n_c}; n) := 1, \qquad c_{\mathrm{can}}(M^\top Q M; n) := \sigma_m^2 \frac{n_d}{n_m}\,c_{\mathrm{can}}(Q; n), \qquad c_{\mathrm{can}}(Q_2 Q_1; n) := c_{\mathrm{can}}(Q_2; n)\,c_{\mathrm{can}}(Q_1; n),$$
where $M \in \{A_m, A_m^\top\} : c \to d$ and $n_m = n_{\mathrm{source}(m)}$. On $\mathcal{B}_R$, if $P$ has length $2L$ then $c_{\mathrm{can}}(P; n) \ge c_{\mathrm{can}}(P) := (\sigma_{\min}^2 / R)^L > 0$.

### Lemma 5.1 (Positivity, Concentration, and Off-Diagonal $L^4$ Delocalization for Arbitrary Dyck Words)
*Fix $R \ge 1$ and any Dyck word $P \in \mathcal{D}$ of length $2L$ on class $c \in C$ (arbitrary matrix reuse allowed). There exist deterministic constants $C_1, C_2, C_{\mathrm{op}} > 0$ (depending only on $P, R, \sigma_{\min}, \sigma_{\max}$) such that for all $n \in \mathcal{B}_R$:*
1. *(Exact Wick positivity):* $\mathbb{E}[P_{1, 1}] \ge c_{\mathrm{can}}(P; n) \ge (\sigma_{\min}^2 / R)^L > 0$.
2. *(Gaussian Poincaré variance):* $\mathrm{Var}(P_{1, 1}) \le C_1 \nu^{-1}$. In particular, $\mathbb{P}(P_{1, 1} \ge \frac{1}{2} c_{\mathrm{can}}(P)) \ge 1 - \frac{4 C_1}{c_{\mathrm{can}}(P)^2 \nu}$.
3. *(Off-diagonal $L^4$ delocalization):* Whenever $n_c \ge 2$, $\mathbb{E}\big[\sum_{j=2}^{n_c} P_{j, 1}^4\big] \le C_2 n_c^{-1}$.
4. *(Non-degeneracy of arbitrary linear readout products):* For any matrix word $W = M_r \cdots M_1 : c_0 \to c$ of length $r \ge 1$ (arbitrary reuse allowed), its limiting random variable $V(\rho) = \lim W\mathbf{1}$ (from Theorem T2 at $p = 0$) satisfies
   $$c_*(W) := \inf_{\rho \in K_R} \mathbb{E}\big[\min(|V(\rho)|, 1)\big] > 0.$$

**Proof.**
1. Write $P = M_1 \cdots M_{2L}$, so $P_{1, 1} = \sum_{\alpha_1, \dots, \alpha_{2L-1}} (M_1)_{1, \alpha_1} (M_2)_{\alpha_1, \alpha_2} \cdots (M_{2L})_{\alpha_{2L-1}, 1}$. By Wick's (Isserlis') theorem for centered independent Gaussian entries, $\mathbb{E}[(M_1)_{1, \alpha_1} \cdots (M_{2L})_{\alpha_{2L-1}, 1}]$ is a sum over all pairings $\pi$ of $\{1, \dots, 2L\}$ of products of entry covariances $\mathbb{E}[(M_a)_{u, v}(M_b)_{u', v'}] \in \{0, \sigma_m^2 / n_m\} \subset \mathbb{R}_{\ge 0}$. Hence every pairing contributes $\ge 0$ to $\mathbb{E}[P_{i, j}]$ for every $(i, j)$. By structural induction on $P \in \mathcal{D}$, the canonical Dyck pairing $\pi_{\mathrm{can}}(P)$ (pairing the outer $M^\top, M$ in $M^\top Q M$ and concatenating pairings in $Q_2 Q_1$) evaluates to $c_{\mathrm{can}}(P; n)\,\delta_{i, j}$:
   - Base $I_{n_c}$: $\delta_{i, j}$.
   - Congruence $M^\top Q M$: pairing $(M^\top)_{i, a} = M_{a, i}$ with $M_{b, j}$ forces $a = b$ and $i = j$, yielding $\delta_{i, j} \frac{\sigma_m^2}{n_m}\sum_{a=1}^{n_d} c_{\mathrm{can}}(Q; n)\delta_{a, a} = \delta_{i, j} \sigma_m^2 \frac{n_d}{n_m} c_{\mathrm{can}}(Q; n)$.
   - Product $Q_2 Q_1$: $\sum_k (c_{\mathrm{can}}(Q_2; n)\delta_{i, k})(c_{\mathrm{can}}(Q_1; n)\delta_{k, j}) = c_{\mathrm{can}}(Q_2 Q_1; n)\delta_{i, j}$.
   Setting $i = j = 1$ gives $\mathbb{E}[P_{1, 1}] \ge c_{\mathrm{can}}(P; n) \ge (\sigma_{\min}^2 / R)^L$.
2. Writing $A_m = (\sigma_m/\sqrt{n_m}) W_m$ with $W_m$ i.i.d. $\mathcal{N}(0, 1)$, the Gaussian Poincaré inequality gives $\mathrm{Var}(P_{1, 1}) \le \sum_{m=1}^M \frac{\sigma_m^2}{n_m}\mathbb{E}[\|\nabla_{A_m} P_{1, 1}\|_F^2]$. For each $(i, j)$,
   $$\frac{\partial P_{1, 1}}{\partial (A_m)_{i, j}} = \sum_{\substack{k=1 \\ m(k)=m}}^{2L} \big((M_1\cdots M_{k-1})_{1, i}(M_{k+1}\cdots M_{2L})_{j, 1}\mathbf{1}_{\{\sigma_k=+\}} + (M_1\cdots M_{k-1})_{1, j}(M_{k+1}\cdots M_{2L})_{i, 1}\mathbf{1}_{\{\sigma_k=-\}}\big).$$
   By Cauchy–Schwarz over the $\le 2L$ summands,
   $$\sum_{i, j}\left(\frac{\partial P_{1, 1}}{\partial (A_m)_{i, j}}\right)^{\!2} \le 2L\sum_{\substack{k=1 \\ m(k)=m}}^{2L} \|(M_1\cdots M_{k-1})^\top e_1\|_2^2\,\|(M_{k+1}\cdots M_{2L}) e_1\|_2^2 \le 2L\sum_{\substack{k=1 \\ m(k)=m}}^{2L} \prod_{r \neq k} \|M_r\|_{\mathrm{op}}^2.$$
   On $\mathcal{B}_R$, standard $\varepsilon$-net Gaussian operator-norm tails yield $\mathbb{E}[\|A_m\|_{\mathrm{op}}^{4L}] \le C'_{L, R}$ uniformly, so Hölder's inequality gives $\mathrm{Var}(P_{1, 1}) \le \frac{4L^2 \sigma_{\max}^2}{\nu} C''_{L, R} = C_1\nu^{-1}$. Chebyshev gives the probability bound.
3. Any permutation $\pi$ of $\{2, \dots, n_c\}$ fixing $1$ (and acting as the identity on all other classes $c' \neq c$) preserves the joint law of $(A_1, \dots, A_M)$ and maps $P_{j, 1} \mapsto P_{\pi^{-1}(j), 1}$. Thus $(P_{j, 1})_{j=2}^{n_c}$ are identically distributed, so for $n_c \ge 2$,
   $$\mathbb{E}[P_{2, 1}^2] = \frac{1}{n_c - 1}\mathbb{E}\!\left[\sum_{j=2}^{n_c} P_{j, 1}^2\right] \le \frac{2}{n_c}\mathbb{E}\big[\|P e_1\|_2^2\big] \le \frac{2}{n_c}\mathbb{E}\big[\|P\|_{\mathrm{op}}^2\big] \le \frac{C_0}{n_c}.$$
   Since $P_{2, 1}$ is a degree-$2L$ polynomial in the independent standard Gaussian entries $(W_m)$, Gaussian hypercontractivity (Nelson / Bonami: $\|f\|_{L_4} \le 3^{d/2}\|f\|_{L_2}$ for degree-$d$ Gaussian polynomials) yields $\mathbb{E}[P_{2, 1}^4] \le 3^{4L}(\mathbb{E}[P_{2, 1}^2])^2 \le 3^{4L} C_0^2 n_c^{-2}$. Summing over $j = 2, \dots, n_c$ gives $\mathbb{E}[\sum_{j=2}^{n_c} P_{j, 1}^4] \le 3^{4L} C_0^2 n_c^{-1}$.
4. $Q := W^\top W \in \mathcal{D}$ is a palindromic Dyck word of length $2r$. By Wick nonnegativity of every entry $(i, j)$ and Part 1,
   $$\frac{1}{n_c}\mathbb{E}\big[\|W\mathbf{1}\|_2^2\big] = \frac{1}{n_c}\sum_{i, j = 1}^{n_{c_0}} \mathbb{E}[Q_{i, j}] \ge \frac{1}{n_c}\sum_{i=1}^{n_{c_0}} \mathbb{E}[Q_{i, i}] \ge \frac{n_{c_0}}{n_c} c_{\mathrm{can}}(Q) \ge \frac{1}{R}\left(\frac{\sigma_{\min}^2}{R}\right)^{\!r} > 0.$$
   For any $\rho \in K_R$, pick profiles $n(k) \in \mathcal{B}_R$ with $n(k)/\nu(k) \to \rho$. By Theorem T2 ($p = 0$, test $x^2$), $n_c(k)^{-1}\|W\mathbf{1}\|_2^2 \to \mathbb{E}[V(\rho)^2]$ in probability, while $\mathbb{E}[(n_c^{-1}\|W\mathbf{1}\|_2^2)^2] \le R^2\mathbb{E}[\|W\|_{\mathrm{op}}^4] \le C_r$ provides uniform integrability, hence $\mathbb{E}[V(\rho)^2] \ge \frac{1}{R}(\sigma_{\min}^2/R)^r > 0$. Therefore $\mathbb{E}[\min(|V(\rho)|, 1)] > 0$ for every $\rho \in K_R$; continuity of $\rho \mapsto \mathbb{E}[\min(|V(\rho)|, 1)]$ on the compact set $K_R$ yields $c_*(W) > 0$. $\square$

---

## 2. Main Topological Theorem for T5 (Zero Topology-Forced Cancellations)

Fix a non-empty live program topology $\mathcal{T}$ (classes $C$, MatMul sequence $(m(t), \sigma_t, c_{\mathrm{in}}(t), c_{\mathrm{out}}(t))_{t=1}^D$ with $D \ge 1$, input/moment dependency sets $\mathrm{in}(\cdot)$, and degree labels $p_{t-1}, q_j, p_\psi \in \mathbb{N}_0$). A realization $\Phi$ of $\mathcal{T}$ assigns jointly $\mathrm{PL}(p_{t-1})$ maps $\phi_{t-1}$ (or constant $a_{t-1} \in \mathbb{R}$ when $\mathrm{in}(t-1) = \emptyset$), jointly $\mathrm{PL}(q_j)$ maps $f_j$, and a jointly $\mathrm{PL}(p_\psi)$ test $\psi$.

### Theorem 5.2 (Unconditional Topological Sharpness for Every Live Topology — Arbitrary Matrix Reuse)
*Let $\mathcal{T}$ be **any** non-empty live program topology (arbitrary classes, arbitrary matrix reuse across all critical-chain stages, support trees, and readout paths, arbitrary moment feedback, arbitrary degree labels $p_{t-1}, q_j, p_\psi \in \mathbb{N}_0$). Then for every $R \ge 1$ and every $c_0 > 0$, there exist PL maps $\Phi$ realizing $\mathcal{T}$, constants $\varepsilon_0 \in (0, 1]$, $c_1 > 0$, and $N_1 \in \mathbb{N}$ such that for all $n \in \mathcal{B}_R$ with $\nu \ge N_1$,*
$$\mathbb{P}\big(|\mathrm{dev}(n)| \ge \varepsilon_0\big) \ge c_1 \exp\!\big(-c_0\,\nu^{\beta_{\mathrm{graph}}(\mathcal{T})}\big). \tag{5.1}$$
*Consequently, combining with Corollary 4.2,*
$$\inf_{\Phi \text{ realizing } \mathcal{T}} \beta(\mathcal{T}, \Phi) \;=\; \beta_{\mathrm{graph}}(\mathcal{T}),$$
*and the infimum is attained with arbitrarily small exponent constant $c_0 > 0$.*

### Corollary 5.3 (Per-Topology Almost-Sure Schedule Dichotomy)
*Let $\mathcal{T}$ be any non-empty live program topology and $(n(m))_{m \ge 1}$ any ratio schedule $n_c(m)/w_m \to \rho_c > 0$ ($c \in C$). Then every PL realization $(\mathcal{T}, \Phi)$ satisfies $\mathrm{dev}(n(m)) \to 0$ a.s. under every coupling (equivalently, under the product coupling) if and only if*
$$\sum_{m=1}^\infty \exp\!\big(-c\,w_m^{\beta_{\mathrm{graph}}(\mathcal{T})}\big) < \infty \qquad (\forall c > 0).$$
*(Proof: identical to Theorem T3 in [P445b-neon.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/P445b-neon.md#L363-L367), replacing Theorem T2(1)–(2) by Corollary 4.2 and Theorem 5.2.)*

---

### Complete Proof of Theorem 5.2

Let $\beta := \beta_{\mathrm{graph}}(\mathcal{T}) \in (0, 1]$.

#### Case 0: $\beta = 1$
Set every Nonlin $\phi_{t-1} \equiv 1$ (so $h^{t-1} = \mathbf{1}$ and $g^t = M_t\mathbf{1} \sim \mathcal{N}(0, \tau_t^2 I)$ with $\tau_t^2 := \sigma_{m(t)}^2 n_{\mathrm{in}}(t)/n_{m(t)} \in [\sigma_{\min}^2/R, \sigma_{\max}^2 R]$). Pick $s^*$ read by $\psi$ (or by a live moment $f_{j_0}$ connected by a pure-moment chain $j_0 \to \dots \to j_m \to \psi$), and set $\psi(g^{s^*}) := \tanh(g^{s^*})$ (resp. $f_{j_0}(g^{s^*}) := \tanh(g^{s^*})$, $f_{j_a}(\mu) := \mu_{j_{a-1}}$, $\psi(\mu) := \mu_{j_m}$), which is $\rho$-independent and has $\ell(\rho; \psi) = 0$ for all $\rho \in K_R$. Applying Witness A's Gaussian tilt $Q_\eta = \mathcal{N}(\eta\tau_{s^*}\mathbf{1}, \tau_{s^*}^2 I)$ yields uniform mean shift $\varepsilon_\eta := \frac{1}{2}\inf_{\tau \in [\sigma_{\min}/\sqrt{R}, \sigma_{\max}\sqrt{R}]} \mathbb{E}[\tanh(\tau(Z + \eta))] > 0$ and $\mathbb{P}(|\mathrm{dev}(n)| \ge \varepsilon_\eta) \ge \frac{1}{2}\exp(-\eta^2 R\nu)$; pick $\eta^2 R < c_0$.

---

#### Case 1: $\beta < 1$ — Setup of Compressed Argmax Chain and Rank-One Matrix Decoupling

Since $\beta < 1$, $\beta$ is attained by Term 2 ($\frac{1}{d_h(t^*-1)}$ at some $t^*$ reading $s^* \in \mathrm{in}(t^*-1)$), Term 3 ($\frac{2}{(q_{j^*}+1)d_g(s^*)}$ at some live moment $f_{j^*}$ reading $s^* \in \mathrm{in}(f_{j^*})$), or Term 4 ($\frac{2}{(p_\psi+1)d_g(s^*)}$ at $\psi$ reading $s^* \in \mathrm{in}(\psi)$).

**Step 1 (Compressed argmax chain $s'_0 < r'_1 < s'_1 < \dots < r'_m < s'_m = s^*$):**
- If $d_g(s^*) = 1$: set $m := 0$, $s'_0 := s^*$, $h^{s'_0 - 1} := \mathbf{1}$ (if $\mathrm{in}(s'_0-1) \neq \emptyset$, choose constant $\phi_{s'_0-1} \equiv 1$; if $\mathrm{in}(s'_0-1) = \emptyset$, choose constant $a_{s'_0-1} = 1$).
- If $d_g(s^*) > 1$: unfold (4.3) backward from $s^*$ to obtain an argmax chain $s_0 < r_1 < s_1 < \dots < r_k < s_k = s^*$ with $d_g(s_0) = 1$, $s_{i-1} \in \mathrm{in}(r_i-1)$, $d_h(r_i-1) = (p_{r_i-1}+1)d_g(s_{i-1})$, $r_i \in \widetilde{S}_{s_i}^\perp$, $d_g(s_i) = d_h(r_i-1)$, and support derivation trees $\Pi_i$ on $[r_i, s_i - 1]$ witnessing $r_i \in \mathrm{supp}_h(s_i - 1)$. Let $1 \le i_1 < \dots < i_m \le k$ ($m \ge 1$) be the indices with $p_{r_i - 1} \ge 1$, so $q'_a := p_{r_{i_a}-1} + 1 \ge 2$ and $\prod_{a=1}^m q'_a = d_g(s^*)$. Set $s'_0 := s_{i_1-1}$, $r'_a := r_{i_a}$, $s'_a := s_{i_{a+1}-1}$ (with $i_{m+1} := k+1$, so $s'_m = s^*$).
  Because the index sets $\{s'_0 - 1\}$, $\{r_i - 1\}$, and $[r_i, s_i - 1]$ ($i = i_1, \dots, k$) are pairwise disjoint subsets of $\{0, \dots, s^* - 1\}$ (and within each $\Pi_i$, the subtrees on $[r, c-1]$ and $[c, s'-1]$ and $\{s-1\}$ are pairwise disjoint by induction), we assign without conflict:
  - $h^{s'_0 - 1} := \mathbf{1}$ (so $g^{s'_0} = M_{s'_0}\mathbf{1}$);
  - for each $a \in \{1, \dots, m\}$: $h^{r'_a - 1} := \mathrm{ReLU}(g^{s'_{a-1}})^{q'_a}$ ($q'_a \ge 2$);
  - for each $i \in \{i_1, \dots, k\} \setminus \{i_1, \dots, i_m\}$: $h^{r_i - 1} := g^{s_{i-1}}$ (identity $\phi(x) = x$, $p = 0$);
  - on every Nonlin of every $\Pi_i$ ($i_1 \le i \le k$): the coordinate projection $\phi(g) = g^{\text{branch}}$;
  - on every other Nonlin with index $< s^*$: $\phi \equiv 0$.
  By induction on each tree $\Pi_i$, $g^{s_i} = M_{r_i}^\top P_i(\mathbf{A}) M_{r_i} h^{r_i - 1} =: Q^{(i)}(\mathbf{A}) h^{r_i - 1}$ with $Q^{(i)}(\mathbf{A}) \in \mathcal{D}$ on class $c_0 := c_{\mathrm{out}}(s'_0)$ (every $g^{s_i}$ lies in the same class $c_0$). Composing across merged $p = 0$ stages gives
  $$g^{s'_a} = Q_a(\mathbf{A})\,h^{r'_a - 1}, \qquad Q_a(\mathbf{A}) := Q^{(i_{a+1}-1)}(\mathbf{A})\cdots Q^{(i_a)}(\mathbf{A}) \in \mathcal{D} \qquad (a = 1, \dots, m).$$
  Note that every $Q_a$ is a Dyck word on class $c_0$ (say of length $2L_a$), and all maps up to step $s^*$ are fixed independently of $T$ and $\rho$.

**Step 2 (Strict positivity of the right tail of $\bar{Z}^{s^*}(\rho)$ on $K_R$):**
If $m = 0$, then $\bar{Z}^{s^*}(\rho) = \hat{Z}^{s'_0}(\rho) \sim \mathcal{N}(0, \tau_{s'_0}(\rho)^2)$ with $\tau_{s'_0}(\rho)^2 \ge \sigma_{\min}^2 / R > 0$.
If $m \ge 1$, every Nonlin $\phi_{t-1}$ ($t \le s^*$) is one of $0, 1, x, \mathrm{ReLU}(x)^q$ ($q \ge 2$), all of which are $C^1(\mathbb{R})$ with $\phi'_{t-1} \ge 0$ everywhere. By Lemma 6a(3) (expected-partial identity (2.17), exact without mollification) and induction on $t \le s^*$, every partial derivative $\partial U^h_{t-1}/\partial u_j \ge 0$ pointwise and every Onsager coefficient satisfies $\gamma^*_{t, r}(\rho) \ge 0$. Moreover, structural induction on each linear tree $\Pi_i$ shows $\partial U^h_{s_i-1}/\partial u_{r_i} \ge c_{\mathrm{can}}(P_i(\rho))$, whence $\gamma^*_{s_i, r_i}(\rho) \ge c_{\mathrm{can}}(Q^{(i)}; \rho)$, and composing across merged linear stages yields for every $a = 1, \dots, m$:
$$\bar{Z}^{s'_a}(\rho) \ge c_{\mathrm{can}}(Q_a)\,\mathrm{ReLU}\big(\bar{Z}^{s'_{a-1}}(\rho)\big)^{q'_a} + \sum_{j=1}^{s'_a} \alpha_{s'_a, j}(\rho)\,\hat{Z}^j(\rho)$$
for deterministic constants $\alpha_{s'_a, j}(\rho) \ge 0$. Decompose the jointly centered Gaussian vector $(\hat{Z}^1, \dots, \hat{Z}^{s^*})$ orthogonally with respect to $\hat{Z}^{s'_0}$ (which has $\mathrm{Var}(\hat{Z}^{s'_0}) \ge \sigma_{\min}^2/R > 0$) as $\hat{Z}^j = \lambda_j \hat{Z}^{s'_0} + W_j$ with $W \perp\!\!\!\perp \hat{Z}^{s'_0}$. On the positive-probability event $\{\hat{Z}^{s'_0} \ge L,\; \|W\|_2 \le 1\}$, the linear Gaussian sum is $O(L)$, whereas induction on $a = 1, \dots, m$ (using $D_a := \prod_{b=1}^a q'_b \ge 2 D_{a-1} \ge 2$) yields $\bar{Z}^{s'_a}(\rho) \ge c'_a L^{D_a}$ for $L$ large. Thus $\mathbb{P}(\bar{Z}^{s^*}(\rho) > T) > 0$ for every $\rho \in K_R$ and every $T \ge 1$.

**Step 3 (Exact rank-one matrix decoupling $\mathbf{A} = \widetilde{\mathbf{A}} + \Delta$):**
Let $a_1^\top$ be row $1$ of $M_{s'_0}$, so $g^{s'_0}_1 = \langle a_1, \mathbf{1}\rangle = \tau_{s'_0} Z_0$ where $Z_0 \sim \mathcal{N}(0, 1)$ and $\tau_{s'_0} := \sigma_{m(s'_0)}\sqrt{n_{\mathrm{in}}(s'_0)/n_{m(s'_0)}} \in [\sigma_{\min}/\sqrt{R}, \sigma_{\max}\sqrt{R}]$. Let $\widetilde{Z}_0 \sim \mathcal{N}(0, 1)$ be independent of $\mathbf{A}$, and define $\widetilde{\mathbf{A}}$ to agree with $\mathbf{A}$ on every matrix $A_m$ ($m \neq m(s'_0)$) and every row $i \ge 2$ of $M_{s'_0}$, while replacing row $1$ of $M_{s'_0}$ by
$$\widetilde{a}_1 := P_{\mathbf{1}^\perp} a_1 + \frac{\tau_{s'_0}\widetilde{Z}_0}{n_{\mathrm{in}}(s'_0)}\mathbf{1}_{n_{\mathrm{in}}(s'_0)}.$$
Then:
1. $\widetilde{\mathbf{A}} \overset{d}{=} \mathbf{A}$ (exact unconditional law) and **$\widetilde{\mathbf{A}} \perp\!\!\!\perp Z_0$**;
2. $M_{s'_0} - \widetilde{M}_{s'_0} = \Delta := \frac{\tau_{s'_0}(Z_0 - \widetilde{Z}_0)}{n_{\mathrm{in}}(s'_0)} e_1 \mathbf{1}^\top$, with $\|\Delta\|_{\mathrm{op}} = \frac{\tau_{s'_0}|Z_0 - \widetilde{Z}_0|}{\sqrt{n_{\mathrm{in}}(s'_0)}} \le \frac{\tau_{s'_0}|Z_0 - \widetilde{Z}_0|}{\sqrt{\nu}}$, and $A_m = \widetilde{A}_m$ for $m \neq m(s'_0)$.

Write $\widetilde{g}^t := g^t(\widetilde{\mathbf{A}})$, $\widetilde{h}^{t-1} := h^{t-1}(\widetilde{\mathbf{A}})$, $\delta g^t := g^t(\mathbf{A}) - \widetilde{g}^t$, $\delta h^{t-1} := h^{t-1}(\mathbf{A}) - \widetilde{h}^{t-1}$.

**Step 4 (Deterministic spike propagation along the compressed chain on $\{M \le Z_0 \le M + 1\} \cap \mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})$):**
Fix $C_{\mathrm{op}} > 0$ so that $\mathbb{P}(\max_m \|\widetilde{A}_m\|_{\mathrm{op}} > C_{\mathrm{op}}) \le 0.01$ on $\mathcal{B}_R$. Applying Theorem 4.1's Lemmas 4–5 to the fixed ($T$-independent!) prefix $1, \dots, s^*$ on $\widetilde{\mathbf{A}}$ at $Y_{\mathrm{typ}} := (\log\nu)^2$ gives a constant $C_{\mathrm{bulk}} > 0$ (independent of $T, n$) such that for $\nu \ge N_{\mathrm{pref}}$, with probability $\ge 0.99$,
$$\max_{a \le m} \|\widetilde{h}^{r'_a - 1}\|_2 \le C_{\mathrm{bulk}}\sqrt{\nu}, \qquad \max_{a \le m}\max_j |\widetilde{g}^{s'_a}_j| \le C_{\mathrm{bulk}}(\log\nu)^{d_g(s^*)}.$$
Define the $\widetilde{\mathbf{A}}$-measurable typical event $\mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})$ by the conjunction of:
- $|\widetilde{Z}_0| \le 10$ (prob $\ge 0.999$);
- $\max_m \|\widetilde{A}_m\|_{\mathrm{op}} \le C_{\mathrm{op}}$ (prob $\ge 0.99$);
- the bulk and coordinate-max bounds above (prob $\ge 0.99$);
- for each $a \in \{1, \dots, m\}$, $(Q_a(\widetilde{\mathbf{A}}))_{1, 1} \ge \frac{1}{2} c_{\mathrm{can}}(Q_a)$ and $\sum_{j=2}^{n_{c_0}} (Q_a(\widetilde{\mathbf{A}}))_{j, 1}^4 \le \frac{100 m C_2(Q_a)}{n_{c_0}}$ (each fails with prob $\le \frac{1}{100m} + O(\nu^{-1})$ by Lemma 5.1(2)–(3) and Markov's inequality; note this implies $\max_{j \ge 2}|(Q_a(\widetilde{\mathbf{A}}))_{j, 1}| \le C'_a \nu^{-1/4}$).

Thus $\mathbb{P}(\mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})) \ge 0.90$ for all $\nu \ge N_{\mathrm{pref}}$.

**Claim (Inductive spike amplification):** *Let $M = M(\nu)$ satisfy $a_1 \nu^{\beta/2} \le M \le a_2 \nu^{\beta/2}$ for fixed $a_2 \ge a_1 > 0$ (with $\beta < 1$, so $M \to \infty$ as a power of $\nu$ while $M/\sqrt{\nu} = O(\nu^{-(1-\beta)/2}) \to 0$). Set $\eta := \min(1/4, \frac{1-\beta}{2}, \frac{\beta}{4}) > 0$. Then there exist constants $0 < c_a \le C_a$ (independent of $M, \nu$, depending only on $\mathcal{T}, R$) and $N_*(a_1, a_2)$ such that on $\{M \le Z_0 \le M + 1\} \cap \mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})$ for all $\nu \ge N_*$, every $a \in \{0, 1, \dots, m\}$ satisfies:*
$$(1)\; g^{s'_a}_1 \in [c_a M^{D_a},\; C_a M^{D_a}], \qquad (2)\; \|\delta g^{s'_a}\|_2 \le C_a M^{D_a}, \qquad (3)\; \max_{j \ge 2} |\delta g^{s'_a}_j| \le C_a \nu^{-\eta} M^{D_a}.$$
*Moreover, for $m \ge 1$, writing $v_j := (Q_m(\widetilde{\mathbf{A}}))_{j, 1}$ ($j \ge 2$), $\delta g^{s^*}_{-1} = \delta h^{r'_m - 1}_1 v_{-1} + e_{-1}$ with $\|e_{-1}\|_2 \le C_m \nu^{-\eta} M^{d_g(s^*)}$.*

*Proof of Claim:* At $a = 0$: $\delta g^{s'_0} = \Delta \mathbf{1} = \tau_{s'_0}(Z_0 - \widetilde{Z}_0) e_1$, so $\delta g^{s'_0}_j = 0$ for all $j \ge 2$ and $g^{s'_0}_1 = \tau_{s'_0} Z_0 \in [\frac{\sigma_{\min}}{\sqrt{R}} M, 2\sigma_{\max}\sqrt{R}\,M]$ for $M \ge 1$.
For $a - 1 \Rightarrow a$ ($a \ge 1$, $q'_a \ge 2$, $D_a = q'_a D_{a-1} \ge 2$):
- At coordinate $1$, $|\widetilde{g}^{s'_{a-1}}_1| \le C_{\mathrm{bulk}}(\log\nu)^{d_g(s^*)} \ll M^{D_{a-1}}$, so $\delta h^{r'_a - 1}_1 = \mathrm{ReLU}(g^{s'_{a-1}}_1)^{q'_a} - \mathrm{ReLU}(\widetilde{g}^{s'_{a-1}}_1)^{q'_a} \in [\frac{1}{2} c_{a-1}^{q'_a} M^{D_a},\; 2 C_{a-1}^{q'_a} M^{D_a}]$.
- On $j \ge 2$, $|\delta h^{r'_a - 1}_j| \le C|\delta g^{s'_{a-1}}_j|(|\widetilde{g}^{s'_{a-1}}_j|^{q'_a-1} + |\delta g^{s'_{a-1}}_j|^{q'_a-1})$, hence
  $$\|\delta h^{r'_a - 1}_{-1}\|_2 \le C\|\delta g^{s'_{a-1}}_{-1}\|_2\big(\|\widetilde{g}^{s'_{a-1}}\|_\infty^{q'_a-1} + \|\delta g^{s'_{a-1}}_{-1}\|_\infty^{q'_a-1}\big) \le C'\big((\log\nu)^{C''} M^{D_{a-1}} + \nu^{-\eta(q'_a-1)} M^{D_a}\big) \le C''' \nu^{-\eta} M^{D_a},$$
  because $D_a - D_{a-1} \ge D_{a-1} \ge 1$ implies $M^{D_{a-1}}/M^{D_a} \le M^{-1} \le a_1^{-1}\nu^{-\beta/2} \ll \nu^{-\eta}(\log\nu)^{-C''}$ and $q'_a - 1 \ge 1$.
- Applying $Q_a(\mathbf{A})$ to $h^{r'_a - 1} = \widetilde{h}^{r'_a - 1} + \delta h^{r'_a - 1}_1 e_1 + \delta h^{r'_a - 1}_{-1}$ gives
  $$\delta g^{s'_a} = \underbrace{\delta h^{r'_a - 1}_1 Q_a(\widetilde{\mathbf{A}}) e_1}_{\mathrm{(T1)}} + \underbrace{Q_a(\mathbf{A})\delta h^{r'_a - 1}_{-1}}_{\mathrm{(T2)}} + \underbrace{\delta h^{r'_a - 1}_1\big(Q_a(\mathbf{A}) - Q_a(\widetilde{\mathbf{A}})\big) e_1}_{\mathrm{(T3)}} + \underbrace{\big(Q_a(\mathbf{A}) - Q_a(\widetilde{\mathbf{A}})\big)\widetilde{h}^{r'_a - 1}}_{\mathrm{(T4)}}.$$
  Using $\|Q_a(\mathbf{A}) - Q_a(\widetilde{\mathbf{A}})\|_{\mathrm{op}} \le C_Q \|\Delta\|_{\mathrm{op}} \le C'_Q M / \sqrt{\nu} \le C''_Q \nu^{-(1-\beta)/2}$:
  - $\|\mathrm{(T2)}\|_2 \le C\nu^{-\eta} M^{D_a}$;
  - $\|\mathrm{(T3)}\|_2 \le C\nu^{-(1-\beta)/2} M^{D_a} \le C\nu^{-\eta} M^{D_a}$;
  - $\|\mathrm{(T4)}\|_2 \le C\frac{M}{\sqrt{\nu}}\cdot C_{\mathrm{bulk}}\sqrt{\nu} = C' M \le C'' \nu^{-\beta/2} M^{D_a} \le C''\nu^{-\eta} M^{D_a}$ (as $D_a \ge 2 \implies M \le M^{D_a}/M$);
  - $\mathrm{(T1)}_1 \in [\frac{1}{4} c_{\mathrm{can}}(Q_a) c_{a-1}^{q'_a} M^{D_a},\; 2 C_{\mathrm{op}}^{2L_a} C_{a-1}^{q'_a} M^{D_a}]$, $\|\mathrm{(T1)}\|_2 \le C M^{D_a}$, and $\max_{j \ge 2} |\mathrm{(T1)}_j| \le C\nu^{-1/4} M^{D_a} \le C\nu^{-\eta} M^{D_a}$.
  Setting $e_{-1} := (\mathrm{(T2)} + \mathrm{(T3)} + \mathrm{(T4)})_{-1}$ at $a = m$ closes the induction and proves the Claim. $\square$

---

#### Step 5: Termination in All Three Regimes (Uniformly on $\mathcal{B}_R$, Arbitrarily Small $c_0 > 0$)

Let $\Gamma$ (in Terms 2 and 3) be a shortest live directed path from $g^{t^*}$ (resp. $\mu_{j^*}$) to $\psi$. Every MatMul and moment on $\Gamma$ has timestamp strictly $> t^*$ (resp. $> s^*$) and is visited at most once, so there are zero Nonlin conflicts with the chain up to $s^*$ (and all unused Nonlins outside the chain and $\Gamma$ are set to $0$).

##### Subcase 5a: Term 4 ($\beta = \frac{2}{(p_\psi+1)d_g(s^*)} < 1$, attained by $\psi$ reading $g^{s^*}$)
For $T \ge 1$, define the $\rho$-independent normalization (finite and $\to +\infty$ as $T \to \infty$ by Step 2 and compactness of $K_R$):
$$\kappa(T) := \left(\max_{\rho \in K_R}\mathbb{E}\big[\mathrm{ReLU}(\bar{Z}^{s^*}(\rho) - T)^{p_\psi + 1}\big]\right)^{-1} \xrightarrow[T \to \infty]{} +\infty, \qquad \psi(g^{s^*}) := \kappa(T)\,\mathrm{ReLU}(g^{s^*} - T)^{p_\psi + 1} \ge 0.$$
Then $\sup_{\rho \in K_R} \ell_c(\rho; \psi) \le 1$. Set $M := \frac{2}{c_m}\big(\frac{2R\nu}{\kappa(T)}\big)^{\frac{1}{(p_\psi+1)d_g(s^*)}}$. On $\{M \le Z_0 \le M + 1\} \cap \mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})$ (for $\nu \ge N_1(T)$ so $c_m M^{d_g(s^*)} \ge 2T$), Step 4 gives $g^{s^*}_1 - T \ge \frac{1}{2} c_m M^{d_g(s^*)}$, hence
$$\mathrm{Ave}_c(n; \psi) \ge \frac{1}{n_c}\psi(g^{s^*}_1) \ge \frac{1}{R\nu}\kappa(T)\left(\frac{c_m}{2} M^{d_g(s^*)}\right)^{\!p_\psi+1} = 2 \ge \ell_c(n/\nu; \psi) + 1.$$
By exact independence of $Z_0$ and $\widetilde{\mathbf{A}}$,
$$\mathbb{P}\big(|\mathrm{dev}(n)| \ge 1\big) \ge \mathbb{P}(M \le Z_0 \le M + 1)\,\mathbb{P}(\mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})) \ge \frac{0.9}{\sqrt{2\pi}} e^{-M^2} = c_1 \exp\!\big(-C(T)\nu^\beta\big),$$
where $C(T) = \frac{4}{c_m^2}(2R/\kappa(T))^{\beta} \to 0$ as $T \to \infty$. Pick $T$ so $C(T) < c_0$.

##### Subcase 5b: Term 3 ($\beta = \frac{2}{(q_{j^*}+1)d_g(s^*)} < 1$, attained by a live moment $f_{j^*}$ reading $g^{s^*}$)
Define $f_{j^*}(g^{s^*}) := \kappa(T)\mathrm{ReLU}(g^{s^*} - T)^{q_{j^*}+1} \ge 0$ with $\kappa(T) := (\max_{\rho \in K_R}\mathbb{E}[\mathrm{ReLU}(\bar{Z}^{s^*}(\rho) - T)^{q_{j^*}+1}])^{-1} \to +\infty$, so $\sup_{\rho \in K_R}\bar{\mu}_{j^*}(\rho) \le 1$, while on $\{M \le Z_0 \le M + 1\} \cap \mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})$ at $M := \frac{2}{c_m}(2R\nu/\kappa(T))^{\frac{1}{(q_{j^*}+1)d_g(s^*)}}$ we have $\mu_{j^*} \ge 2$.
Propagate along $\Gamma$ from $\mu_{j^*}$ to $\psi$ segment by segment:
- *Pure-moment edges* $\mu_a \to \mu_b$: pass via $f_b(\mu_a) := \min(\mathrm{ReLU}((\mu_a - \alpha_a)/(\gamma_a - \alpha_a)), 1)$ (maps $\bar{\mu}_a \le \alpha_a$ to $0$, and spike $\mu_a \ge \gamma_a$ to $1$).
- *Moment-to-Nonlin edge* $\mu_a \to h^{b-1}$ followed by a linear MatMul segment $g^{b_1} \to \dots \to g^{b_r}$ (with $b_1 = b$, intermediate Nonlins set to $\phi(x) = x$, ending at a moment or $\psi$): set $h^{b-1} := \min(\mathrm{ReLU}((\mu_a - \alpha_a)/(\gamma_a - \alpha_a)), 1)\mathbf{1}$ (equals $\mathbf{0}$ identically at the limit $\bar{\mu}_a \le \alpha_a$, and $\mathbf{1}$ identically on the spike event $\mu_a \ge \gamma_a$) and read $g^{b_r}$ via $\min(|g^{b_r}|, 1)$. Let $W := M_{b_r}\cdots M_{b_1}$ and $c_*(W) > 0$ from Lemma 5.1(4). At the limit, $h^{b-1} \equiv 0 \implies \bar{Z}^{b_r} \equiv 0 \implies \text{limit} = 0$. On the spike event, $g^{b_r}(\mathbf{A}) = W(\widetilde{\mathbf{A}})\mathbf{1} + (W(\mathbf{A}) - W(\widetilde{\mathbf{A}}))\mathbf{1}$. Adjoin to $\mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}})$ the event $\mathcal{E}_{\mathrm{seg}}(\widetilde{\mathbf{A}}) := \{\mathrm{Ave}(\min(|W(\widetilde{\mathbf{A}})\mathbf{1}|, 1)) \ge \frac{3}{4} c_*(W)\}$ for each segment $W$ on $\Gamma$ (each holds with prob $1 - C e^{-c\nu}$ by Theorem T2 at $p = 0, p_\psi = 0$). Since $\min(|\cdot|, 1)$ is $1$-Lipschitz and $\|W(\mathbf{A}) - W(\widetilde{\mathbf{A}})\|_{\mathrm{op}} = O(M/\sqrt{\nu}) \to 0$,
  $$\mathrm{Ave}\big(\min(|g^{b_r}(\mathbf{A})|, 1)\big) \ge \frac{3}{4} c_*(W) - O(M/\sqrt{\nu}) \ge \frac{1}{2} c_*(W) > 0$$
  for $\nu \ge N_1(T)$, while the limit is $0$. Taking $T$ so $C(T) < c_0$ gives (5.1) with $\varepsilon_0 = \frac{1}{2}\min(1, \min_W c_*(W))$.

##### Subcase 5c: Term 2 ($\beta = \frac{1}{d_h(t^*-1)} < 1$, attained at $h^{t^*-1}$ reading $g^{s^*}$, with $q^* := p_{t^*-1} + 1 \ge 1$ and $d_h(t^*-1) = q^* d_g(s^*) \ge 2$)
Set $\sigma_{\mathrm{hi}}^2 := \sigma_{\max}^2 R$, and for $T \ge 1$ define the $\rho$-independent normalization
$$\kappa(T) := \left(\max_{\rho \in K_R}\mathbb{E}\big[\mathrm{ReLU}(\bar{Z}^{s^*}(\rho) - T)^{2 q^*}\big]\right)^{-1/2} \xrightarrow[T \to \infty]{} +\infty, \qquad h^{t^*-1} := \kappa(T)\,\mathrm{ReLU}(g^{s^*} - T)^{q^*},$$
so $\sup_{\rho \in K_R}\mathbb{E}[(\bar{H}^{t^*-1}(\rho; T))^2] \le 1$.

*Uniform vanishing of $\dot{Z}^{t^*}(\rho; T)$ without non-degeneracy:* By Lemma 6a(1) (scaled isometry $\mathcal{I}_{t^*} : \mathcal{H}_{t^*} \to \mathcal{K}_{t^*}$), for every $\rho \in K_R$, choosing an $L^2$-orthonormal basis $e_1(\rho), \dots, e_d(\rho)$ ($d \le D$) of the centered Gaussian subspace $\mathcal{H}_{t^*}(\rho)$ (so each $e_j(\rho) \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e_j^4] = 3$),
$$\mathbb{E}\big[(\dot{Z}^{t^*}(\rho; T))^2\big] = \sigma_{m(t^*)}^2\frac{\rho_{\mathrm{in}}(t^*)^2}{\rho_{m(t^*)}\rho_{\mathrm{out}}(t^*)}\big\|\Pi_{\mathcal{H}_{t^*}}\bar{H}^{t^*-1}\big\|_{L^2}^2 \le \sigma_{\max}^2 R^2 \sum_{j=1}^d \mathbb{E}\big[e_j(\rho)^2 \mathbf{1}_{\{\bar{Z}^{s^*}(\rho) > T\}}\big]\cdot\underbrace{\mathbb{E}[(\bar{H}^{t^*-1})^2]}_{\le 1}$$
$$\le \sqrt{3}\,D\,\sigma_{\max}^2 R^2 \sup_{\rho \in K_R}\mathbb{P}\big(\bar{Z}^{s^*}(\rho) > T\big)^{1/2} \xrightarrow[T \to \infty]{} 0.$$
Hence for $T \ge T_1$, $\sup_{\rho \in K_R}\mathbb{E}[(\dot{Z}^{t^*}(\rho; T))^2] \le \sigma_{\mathrm{hi}}^2$, and therefore $\sup_{\rho \in K_R}\mathbb{E}[(\bar{Z}^{t^*}(\rho; T))^2] \le 2(\sigma_{\mathrm{hi}}^2 + \sigma_{\mathrm{hi}}^2) = 4\sigma_{\mathrm{hi}}^2$.

*Non-circular ordering of parameters $L_0 \to \varepsilon_1 \to K_0 \to T \to N_1$:*
1. Let $c_{\min} := \min(1,\; \min_{W \text{ on } \Gamma} c_*(W)) > 0$ (where the inner min runs over all linear MatMul segments $W$ along $\Gamma$ after $g^{t^*}$). By Lemma 6a(1), for any MatMul $b$ along a linear segment on $\Gamma$, $\mathbb{E}[(\bar{Z}^b)^2] \le 2(\mathbb{E}[(\hat{Z}^b)^2] + \mathbb{E}[(\dot{Z}^b)^2]) \le C_{\mathrm{step}}\mathbb{E}[(\bar{H}^{b-1})^2]$ with $C_{\mathrm{step}} := 2\sigma_{\max}^2(R + R^2)$ (using $\|\Pi_{\mathcal{H}_b}\bar{H}^{b-1}\|_{L^2} \le \|\bar{H}^{b-1}\|_{L^2}$). Choose $L_0 \ge 1$ so large that
   $$\frac{4\sigma_{\mathrm{hi}}^2}{L_0^2}\cdot C_{\mathrm{step}}^D \le \left(\frac{c_{\min}}{10}\right)^{\!2},$$
   and fix the $1$-Lipschitz bounded gate $\phi_{\mathrm{gate}}(x) := \min(\mathrm{ReLU}(|x| - L_0), 1) \in [0, 1]$. For every $T \ge T_1$ and $\rho \in K_R$, $\mathbb{E}[\phi_{\mathrm{gate}}(\bar{Z}^{t^*})^2] \le \mathbb{P}(|\bar{Z}^{t^*}| > L_0) \le \frac{4\sigma_{\mathrm{hi}}^2}{L_0^2}$, so if $\Gamma$ starts with $h^{b_1 - 1} = \phi_{\mathrm{gate}}(g^{t^*})$ followed by a linear MatMul segment $W = M_{b_r}\cdots M_{b_1}$, its limit $V_{\mathrm{lim}}$ satisfies $\mathbb{E}[\min(|V_{\mathrm{lim}}|, 1)] \le \mathbb{E}[V_{\mathrm{lim}}^2]^{1/2} \le \frac{c_{\min}}{10}$ uniformly in $\rho \in K_R$ and $T \ge T_1$! (And if $\psi$ reads $g^{t^*}$ directly or through a moment first, $\psi := \phi_{\mathrm{gate}}$ or $f_{j_0} := \phi_{\mathrm{gate}}$ gives limit $\le \frac{4\sigma_{\mathrm{hi}}^2}{L_0^2} \le 0.01$.)
2. Choose $\varepsilon_1 \in (0, 0.05]$ small enough that $C_{\mathrm{op}}^D \sqrt{2\varepsilon_1 R} \le \frac{1}{4} c_{\min}$. Fix $c(\varepsilon_1) > 0$ so that $\mathbb{P}(|Z| \ge c(\varepsilon_1)) \ge 1 - \varepsilon_1/2$ for $Z \sim \mathcal{N}(0, 1)$.
3. Choose $K_0 \ge 1$ large enough that
   $$\frac{K_0\, c(\varepsilon_1)\,\sigma_{\min}}{2\sqrt{R}} \ge 2(L_0 + 1) + \frac{8 C_{\mathrm{op}}\sqrt{R}}{\sqrt{\varepsilon_1}}.$$
4. Choose $T \ge T_1$ large enough that:
   - $C(T) := \frac{4}{c_m^2}\big(\frac{2 K_0\sqrt{R}}{\kappa(T)}\big)^{2/d_h(t^*-1)} < c_0$;
   - in the case $q^* = 1$ ($m \ge 1$), writing $p(T) := \sup_{\rho \in K_R}\mathbb{P}(\bar{Z}^{s^*}(\rho) > T/4) \to 0$ and $C_1 := \frac{2 C_{m-1}^{q'_m}\sqrt{R}}{c_m}$ (independent of $T, K_0$),
     $$C_{\mathrm{op}}\!\left(C_1\big(2 R C_2(Q_m) p(T)\big)^{1/4} + \frac{4 C_1^2\sqrt{C_2(Q_m)}\,K_0}{T\kappa(T)}\right) \le \frac{c(\varepsilon_1)\sigma_{\min}\sqrt{\varepsilon_1}}{32 R}.$$
5. Set $M := \frac{2}{c_m}\big(\frac{2 K_0\sqrt{R\nu}}{\kappa(T)}\big)^{1/d_h(t^*-1)}$. Define the $\widetilde{\mathbf{A}}$-measurable event $\mathcal{E}_{\mathrm{T2}}(\widetilde{\mathbf{A}}) := \mathcal{E}_{\mathrm{chain}}(\widetilde{\mathbf{A}}) \cap \mathcal{E}_{\mathrm{bulk}, T} \cap \mathcal{E}_{\mathrm{col}} \cap \mathcal{E}_{\mathrm{seg}} \cap \mathcal{E}_{S_2}$, where:
   - $\mathcal{E}_{\mathrm{bulk}, T} := \{\|\widetilde{h}^{t^*-1}\|_2 \le 2\sqrt{R\nu}\}$ (prob $\ge 0.99$ for $\nu \ge N_1(T)$ by Theorem 4.1 at fixed $T$, since $\sup_{K_R}\mathbb{E}[(\bar{H}^{t^*-1})^2] \le 1$);
   - $\mathcal{E}_{\mathrm{col}} := \{\#\{i \le n_{\mathrm{out}}(t^*) : |(\widetilde{M}_{t^*} e_1)_i| \ge \frac{c(\varepsilon_1)\sigma_{\min}}{\sqrt{R\nu}}\} \ge (1 - \varepsilon_1)n_{\mathrm{out}}(t^*)\}$ (prob $\ge 1 - e^{-c'\nu} \ge 0.99$ by Hoeffding on the i.i.d. entries of $\widetilde{M}_{t^*} e_1 \sim \mathcal{N}(0, \frac{\sigma_{m(t^*)}^2}{n_{m(t^*)}} I)$);
   - $\mathcal{E}_{\mathrm{seg}}$ controls every downstream linear segment $W(\widetilde{\mathbf{A}})\mathbf{1}$ on $\Gamma$ as in Subcase 5b (prob $\ge 0.99$);
   - $\mathcal{E}_{S_2}$ (needed only if $q^* = 1$): $\#\{j \ge 2 : \widetilde{g}^{s^*}_j > T/2\} \le 2 p(T) n_{c_0}$ (prob $\ge 0.99$ for $\nu \ge N_1(T)$ by Theorem 4.1 applied to the bounded Lipschitz majorant $\chi_T(x) := \min(\mathrm{ReLU}(\frac{x-T/4}{T/4}), 1) \in [\mathbf{1}_{x > T/2}, \mathbf{1}_{x > T/4}]$).
   Then $\mathbb{P}(\mathcal{E}_{\mathrm{T2}}(\widetilde{\mathbf{A}})) \ge 0.80$ for $\nu \ge N_1(T)$, independently of $Z_0$.

*Verification on $\{M \le Z_0 \le M + 1\} \cap \mathcal{E}_{\mathrm{T2}}(\widetilde{\mathbf{A}})$:*
By Step 4, $\delta h^{t^*-1}_1 \ge \frac{1}{2} K_0 \sqrt{R\nu}$ for $\nu \ge N_1(T)$. We bound $\|\delta h^{t^*-1}_{-1}\|_2$:
- If $m = 0$: $\delta g^{s^*}_{-1} = 0$ identically, so $\delta h^{t^*-1}_{-1} = 0$.
- If $m \ge 1$ and $q^* \ge 2$: as in Step 4, $\|\delta h^{t^*-1}_{-1}\|_2 \le C\kappa(T)((\log\nu)^{C'} M^{d_g(s^*)} + \nu^{-\eta(q^*-1)} M^{d_h(t^*-1)}) = o(\sqrt{\nu})$.
- If $m \ge 1$ and $q^* = 1$: use $\delta g^{s^*}_{-1} = \delta h^{r'_m - 1}_1 v_{-1} + e_{-1}$ from Step 4, with $\delta h^{r'_m - 1}_1 \le C_1 \frac{K_0\sqrt{\nu}}{\kappa(T)}$, $\sum_{j \ge 2} v_j^4 \le \frac{100 m C_2(Q_m)}{\nu}$, and $\kappa(T)\|e_{-1}\|_2 \le C\nu^{-\eta} K_0\sqrt{\nu} = o(\sqrt{\nu})$. Since $\mathrm{ReLU}(\cdot - T)$ vanishes on $(-\infty, T]$ and is $1$-Lipschitz, $\delta h^{t^*-1}_j = 0$ unless $j \in S_2 := \{\widetilde{g}^{s^*}_j > T/2\}$ or $j \in S_3 := \{|\delta g^{s^*}_j| > T/2\}$.
  - On $S_2$: Cauchy–Schwarz gives $\big(\sum_{j \in S_2} (C_1 K_0\sqrt{\nu} v_j)^2\big)^{1/2} \le C_1 K_0\sqrt{\nu}\,|S_2|^{1/4}(\sum_{j \ge 2} v_j^4)^{1/4} \le C_1 (2 R\cdot 100 m C_2(Q_m) p(T))^{1/4} K_0\sqrt{\nu}$.
  - On $S_3' := \{j \ge 2 : \delta h^{r'_m-1}_1 |v_j| > T/4\}$: $|v_j| > \frac{T\kappa(T)}{4 C_1 K_0\sqrt{\nu}}$, so
    $$\left(\sum_{j \in S_3'} (C_1 K_0\sqrt{\nu} v_j)^2\right)^{\!1/2} \le C_1 K_0\sqrt{\nu}\cdot \frac{4 C_1 K_0\sqrt{\nu}}{T\kappa(T)}\left(\sum_{j \ge 2} v_j^4\right)^{\!1/2} \le \frac{4 C_1^2\sqrt{100 m C_2(Q_m)}\,K_0^2}{T\kappa(T)}\sqrt{\nu}.$$
  *(Absorb the factor $\sqrt{100m}$ into Step 4's threshold on $T$.)* By our choice of $T$ in Step 4 and $\nu \ge N_1(T)$, in **all** cases ($m = 0$, $q^* \ge 2$, and $q^* = 1$):
  $$\|M_{t^*}\delta h^{t^*-1}_{-1}\|_2 \le \frac{K_0 c(\varepsilon_1)\sigma_{\min}\sqrt{\varepsilon_1}}{16 R}\sqrt{\nu}.$$

Now expand $g^{t^*} = M_{t^*} h^{t^*-1}$:
$$g^{t^*} = \delta h^{t^*-1}_1 (\widetilde{M}_{t^*} e_1) + M_{t^*} \delta h^{t^*-1}_{-1} + \delta h^{t^*-1}_1 (M_{t^*} - \widetilde{M}_{t^*}) e_1 + M_{t^*} \widetilde{h}^{t^*-1}.$$
Check the three error terms:
- $\|M_{t^*} \widetilde{h}^{t^*-1}\|_2 \le 2 C_{\mathrm{op}}\sqrt{R\nu}$, so by Markov's inequality at most $\frac{\varepsilon_1}{4} n_{\mathrm{out}}(t^*)$ coordinates exceed $\frac{4 C_{\mathrm{op}}\sqrt{R}}{\sqrt{\varepsilon_1}}$.
- $\|M_{t^*} \delta h^{t^*-1}_{-1}\|_2 \le \frac{K_0 c(\varepsilon_1)\sigma_{\min}\sqrt{\varepsilon_1}}{16 R}\sqrt{\nu}$, so by Markov at most $\frac{\varepsilon_1}{4} n_{\mathrm{out}}(t^*)$ coordinates exceed $\frac{K_0 c(\varepsilon_1)\sigma_{\min}}{8\sqrt{R}}$.
- $\|(M_{t^*} - \widetilde{M}_{t^*}) e_1\|_2 \le \|\Delta\|_{\mathrm{op}} = O(M/\sqrt{\nu})$, so $\|\delta h^{t^*-1}_1 (M_{t^*} - \widetilde{M}_{t^*}) e_1\|_2 = O(K_0 M) = o(\sqrt{\nu})$, hence at most $\frac{\varepsilon_1}{4} n_{\mathrm{out}}(t^*)$ coordinates exceed $1$ for $\nu \ge N_1(T)$.

By $\mathcal{E}_{\mathrm{col}}$ and the choice of $K_0$, on at least $(1 - \frac{7}{4}\varepsilon_1) n_{\mathrm{out}}(t^*) \ge (1 - 2\varepsilon_1) n_{\mathrm{out}}(t^*)$ coordinates $i$:
$$|g^{t^*}_i| \ge \frac{K_0 c(\varepsilon_1)\sigma_{\min}}{2\sqrt{R}} - \frac{K_0 c(\varepsilon_1)\sigma_{\min}}{8\sqrt{R}} - \frac{4 C_{\mathrm{op}}\sqrt{R}}{\sqrt{\varepsilon_1}} - 1 \ge L_0 + 1 \implies \phi_{\mathrm{gate}}(g^{t^*}_i) = 1.$$
Therefore:
- If $\psi$ reads $g^{t^*}$ directly: set $\psi := \phi_{\mathrm{gate}}$, giving $\mathrm{Ave}(\psi) \ge 1 - 2\varepsilon_1 \ge 0.90$ vs $\sup_{K_R}\ell \le 0.01$.
- If $\Gamma$ starts with $g^{t^*} \to h^{b_1-1} = \phi_{\mathrm{gate}}(g^{t^*})$ followed by a linear MatMul segment $W = M_{b_r}\cdots M_{b_1}$: $h^{b_1-1} = \mathbf{1} - e_{\mathrm{gate}}$ with $\|e_{\mathrm{gate}}\|_2 \le \sqrt{2\varepsilon_1 n_{\mathrm{out}}(t^*)} \le \sqrt{2\varepsilon_1 R\nu}$, so
  $$\mathrm{Ave}\big(\min(|g^{b_r}(\mathbf{A})|, 1)\big) \ge \mathrm{Ave}\big(\min(|W(\widetilde{\mathbf{A}})\mathbf{1}|, 1)\big) - \frac{1}{\sqrt{\nu}}\|W(\mathbf{A}) e_{\mathrm{gate}}\|_2 - O(M/\sqrt{\nu}) \ge \frac{3}{4} c_*(W) - \frac{1}{4} c_{\min} - o(1) \ge \frac{2}{5} c_*(W),$$
  against limit $\le \frac{1}{10} c_{\min} \le \frac{1}{10} c_*(W)$! Any further moment/MatMul segments along $\Gamma$ propagate identically to Subcase 5b using the threshold gate $\min(\mathrm{ReLU}(\frac{\mu - 0.15 c_*(W)}{0.20 c_*(W)}), 1)$.

In every case, $|\mathrm{dev}(n)| \ge \varepsilon_0 > 0$ on $\{M \le Z_0 \le M + 1\} \cap \mathcal{E}_{\mathrm{T2}}(\widetilde{\mathbf{A}})$, giving $\mathbb{P}(|\mathrm{dev}(n)| \ge \varepsilon_0) \ge \frac{0.8}{\sqrt{2\pi}} e^{-M^2} = c_1 \exp(-C(T)\nu^\beta)$ with $C(T) < c_0$. $\square$

---

## 3. Characterization of Attaining $(\mathcal{T}, \Phi)$ Pairs: Necessary Conditions, Four Failure Mechanisms, and Fixed-Map Instanton Attainment

Fix a live program $(\mathcal{P}, \psi) = (\mathcal{T}, \Phi)$ with $\beta_{\mathrm{graph}}(\mathcal{T}) < 1$. When does the **fixed** pair $(\mathcal{T}, \Phi)$ attain $\beta(\mathcal{P}, \psi) = \beta_{\mathrm{graph}}(\mathcal{T})$ (or its own $\beta_{\mathrm{aniso}}(\mathcal{P}, \psi)$)?

### 3.1 Necessary Conditions and the Four Map-Cancellation Mechanisms

By Theorem 4.1 and Remark 4.4, a **necessary** condition for $\beta(\mathcal{P}, \psi) = \beta_{\mathrm{graph}}(\mathcal{T})$ is $\beta_{\mathrm{aniso, eff}}(\mathcal{P}, \psi) = \beta_{\mathrm{graph}}(\mathcal{T})$. Beyond this, four distinct map-level mechanisms strictly raise $\beta(\mathcal{P}, \psi)$ above $\beta_{\mathrm{graph}}(\mathcal{T})$:

1. **(M1) Anisotropic degree drop ($\beta_{\mathrm{aniso}} > \beta_{\mathrm{graph}}$):**
   *Example (from prompt):* $L$-layer MLP ($L \ge 3$, $p \ge 1$) with true backprop $u^\ell = \phi'_\ell(g^\ell) b^\ell$. Isotropic $\mathrm{PL}(p)$ gives $\beta_{\mathrm{graph}} = (p+1)^{-2}$, while Corollary 4.3(1) proves $\beta(\mathcal{P}, \psi) \ge \beta_{\mathrm{aniso}} = \frac{1}{2p+1} > (p+1)^{-2}$.
2. **(M2) Parity / Onsager cancellation ($\gamma_{t, r}(\Theta) \equiv 0$ despite $r \in \widetilde{S}_t^\perp$):**
   *Explicit counterexample:* $g^1 = A_0\mathbf{1}$, $h^1 = (g^1)^2$ ($p_1 = 1$, $d_h(1) = 2$), $g^2 = A h^1$, $h^2 = |g^2|$ ($p_2 = 0$, even!), $g^3 = A^\top h^2$, $\psi(g^3) = (g^3)^4$ ($p_\psi = 3$).
   - *Syntactic graph:* $2 \in \widetilde{S}_3^\perp$, $d_g(3) = 2$, so $\beta_{\mathrm{graph}} = \min(\frac{1}{2}, \frac{2}{4\cdot 2}) = \frac{1}{4}$.
   - *Exact calculation:* Since $g^2 = \lambda_2 G_2$ with $G_2 \sim \mathcal{N}(0, I_n)$ and $x \mapsto |x|$ is even, $\mathbb{E}_{G_2}[G_2\,|\lambda_2 G_2|] = 0$ identically for **every** $\lambda_2 \in \mathbb{R}$. Hence $\gamma_{3, 2} = 0$ identically in (4.2), so Remark 4.4 applies with $\widehat{S}_3^\perp = \emptyset$, giving $d_g^{\mathrm{eff}}(3) = 1$ and $\beta(\mathcal{P}, \psi) \ge \min(\frac{1}{2}, \frac{2}{4\cdot 1}) = \frac{1}{2} > \frac{1}{4}$ (attained at $\frac{1}{2}$ by $g^3$'s fresh Gaussian hat $G_3$ in $\psi(g^3) = (g^3)^4$).
3. **(M3) Sign / one-sided tail mismatch (positive refocusing blocked by negative sign):**
   *Explicit counterexample:* $g^1 = A_0\mathbf{1}$, $h^1 = -\mathrm{ReLU}(g^1)^2 \le 0$ ($p_1 = 1$), $g^2 = A h^1$, $h^2 = g^2$, $g^3 = A^\top g^2 = A^\top A h^1$, $\psi(g^3) = \mathrm{ReLU}(g^3)^4$ ($p_\psi = 3$).
   - *Syntactic and anisotropic graph:* $\gamma^*_{3, 2} = 1 \neq 0$, $d_g^{\mathrm{aniso}}(3) = 2$, so $\beta_{\mathrm{aniso}} = \beta_{\mathrm{graph}} = \frac{1}{4}$.
   - *Exact calculation:* Since $A^\top A \succeq 0$ and $h^1 \le 0$ coordinatewise, on the exact Bolthausen identity $g^3 = \lambda_3 G_3 + (\|G_2\|_2^2/n) h^1 - \lambda_3\langle \hat{u}_2, G_3\rangle \hat{u}_2$ we have $(\|G_2\|_2^2/n) h^1 \le 0$ pointwise! Therefore, for every $\alpha \in \{1, \dots, n\}$,
     $$\mathrm{ReLU}(g^3_\alpha) \le \mathrm{ReLU}\big(\lambda_3 G_{3, \alpha} - \lambda_3\langle\hat{u}_2, G_3\rangle \hat{u}_{2, \alpha}\big) \le |\lambda_3 G_{3, \alpha}| + |\lambda_3\langle\hat{u}_2, G_3\rangle|\,|\hat{u}_{2, \alpha}|.$$
     On $\mathcal{E}_{\mathrm{good}}$ at exponent $\beta = \frac{1}{2}$ ($Y = c_0 n^{1/2}$): $|\lambda_3\langle\hat{u}_2, G_3\rangle| \le C\sqrt{Y}$ and $\|\hat{u}_2\|_4 \le \|\hat{u}_2\|_2 = 1$, so the $\hat{u}_2$ contribution to $n^{-1}\sum_\alpha \mathrm{ReLU}(g^3_\alpha)^4$ is at most $C n^{-1} Y^2 = C c_0^2 \le \delta$, while $|\lambda_3 G_{3,\alpha}|^4$ has degree $4$ and concentrates at exponent $2/4 = \frac{1}{2}$! More precisely, modifying Substep 3B by the one-sided pointwise upper bound $\mathrm{ReLU}(g^3_\alpha) \le |\lambda_3 G_{3,\alpha}| + |R^3_\alpha|$ (with $\|R^3_{\mathrm{pos}}\|_2 \le C\sqrt{Y}$ since the only positive part of $g^3 - \lambda_3 G_3$ comes from $-\lambda_3\langle\hat{u}_2, G_3\rangle\hat{u}_2$, while the negative part $(\|G_2\|_2^2/n)h^1 \le 0$ can only decrease $\mathrm{ReLU}(g^3_\alpha)$!) gives $\mathbb{P}(|\mathrm{Ave}(\psi) - \ell| \ge \varepsilon) \le C\exp(-c n^{1/2})$. Hence $\beta(\mathcal{P}, \psi) = \frac{1}{2} > \frac{1}{4}$.
4. **(M4) Insensitive readout (constant Gaussian-convolved limit):**
   *Explicit counterexample:* $g^1 = A_0\mathbf{1}$, $h^1 = \mathrm{ReLU}(g^1)^{p+1}$ ($p \ge 1$), $g^2 = B h^1$ ($B \perp\!\!\!\perp A_0$), $\psi(g^2) = \tanh(g^2)$ ($p_\psi = 0$).
   - *Syntactic and anisotropic graph:* $\beta_{\mathrm{aniso}} = \beta_{\mathrm{graph}} = \frac{1}{p+1} < 1$.
   - *Exact calculation:* Conditioned on $h^1$, $g^2_1, \dots, g^2_n \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)$ with $\tau = \|h^1\|_2/\sqrt{n}$. Because $\tanh$ is odd and bounded in $[-1, 1]$, $\mathbb{E}[\tanh(g^2_i) \mid h^1] = 0$ for **every** $h^1 \in \mathbb{R}^n$, so conditional Hoeffding yields $\mathbb{P}(|\mathrm{dev}(n)| \ge \varepsilon \mid h^1) \le 2\exp(-n\varepsilon^2/2)$ for every $h^1$. Taking expectations gives $\beta(\mathcal{P}, \psi) = 1 > \frac{1}{p+1}$.

### 3.2 Fixed-Map Instanton Attainment Theorem (Sufficient Characterization)

The same rank-one decoupling $\mathbf{A} = \widetilde{\mathbf{A}} + \Delta$ gives a general **fixed-map** attainment theorem (no $T$-tuning, no setting unused Nonlins to $0$) whenever a fixed program $(\mathcal{P}, \psi)$ has a non-cancelling asymptotically homogeneous spike ray and a sensitive readout.

### Theorem 5.4 (Fixed-Map Instanton Attainment)
*Let $(\mathcal{P}, \psi)$ be a fixed live $\mathrm{APL}$ program on $\mathcal{B}_R$ with $\beta_0 := \beta_{\mathrm{aniso}}(\mathcal{P}, \psi) < 1$. Suppose there exist $\rho^* \in K_R$, a sign $\varepsilon_0 \in \{+1, -1\}$, and a first-use MatMul $s_0$ ($S_{s_0}^= = S_{s_0}^\perp = \emptyset$) with $\mathbb{E}[(\bar{H}^{s_0 - 1}(\rho^*))^2] > 0$ (on class $c_0 := c_{\mathrm{out}}(s_0)$) such that:*
1. *(Asymptotically homogeneous multi-stage spike ray up to a bottleneck $b^*$):* *Every MatMul $t \in \{s_0 + 1, \dots, b^*\}$ either does not depend on $g^{s_0}$ or belongs to a sub-DAG on class $c_0$ whose intermediate Nonlins inside support trees are linear (producing Dyck operators $Q(\mathbf{A}) \in \mathcal{D}$) and whose nonlinear vertices $h^{r-1} = \phi_{r-1}((g^s)_{s \in \mathrm{in}(r-1)}; \mu^{(r-1)})$ satisfy the leading-ray asymptotic: along the induced signed coordinate-1 ray $(\kappa_s M^{d_s})_{s \in \mathrm{in}(r-1)}$ (started with $\kappa_{s_0} := \varepsilon_0\tau_{s_0}(\rho^*)$, $d_{s_0} = 1$, and propagated through each Dyck operator $Q$ via $\kappa_{s} := \lim_{n/\nu \to \rho^*}\mathbb{E}[Q_{1, 1}]\,\kappa_{\mathrm{in}}$),*
   $$\phi_{r-1}\big((\kappa_s M^{d_s} + o(M^{d_s}))_{s \in \mathrm{in}(r-1)};\; \mu^*(\rho^*) + o(1)\big) = \big(\kappa^h_{r-1} + o(1)\big) M^{d_h^{\mathrm{aniso}}(r-1)} \qquad (M \to \infty)$$
   *with $\kappa^h_{r-1} \neq 0$ and strictly superlinear degree jump $d_h^{\mathrm{aniso}}(r-1) > \max_{s \in \mathrm{in}(r-1)} d_s$ (with all non-chain inputs $s'$ having $\delta g^{s'} = O(M/\sqrt{\nu})$ or lower degree, and no intermediate moment before $b^*$ perturbed by more than $o(1)$ at scale $M = K\nu^{\beta_0/2}$).*
2. *(Non-degenerate readout at a minimizing bottleneck $b^*$):* *One of the following holds:*
   - *(Observable bottleneck, $\beta_0 = \frac{2}{d_{\mathrm{obs}}(\psi)}$, $b^* = \max\mathrm{in}(\psi)$):* *along the induced ray, $\psi((\kappa_s M^{d_s} + o(M^{d_s})); \mu^*(\rho^*) + o(1)) = (\kappa_\psi + o(1)) M^{d_{\mathrm{obs}}(\psi)}$ with $\kappa_\psi \neq 0$, and either $d_{\mathrm{obs}}(\psi) > 2\max_{s \in \mathrm{in}(\psi)} d_g^{\mathrm{aniso}}(s)$ or $\psi \ge 0$ (or $\psi \le 0$).*
   - *(MatMul bottleneck, $\beta_0 = \frac{1}{d_h^{\mathrm{aniso}}(t^*-1)}$, $b^* = t^*$, direct test $\psi(g^{t^*})$ with $p_\psi = 0$):* *at $h^{t^*-1}$, $\kappa^h_{t^*-1} \neq 0$ with $d_h^{\mathrm{aniso}}(t^*-1) > \max_{s \in \mathrm{in}(t^*-1)} d_g^{\mathrm{aniso}}(s)$ (so $\|\delta h^{t^*-1}_{-1}\|_2 = o(\sqrt{\nu})$), and the Gaussian-convolved limit function*
     $$\tau \;\longmapsto\; \mathbb{E}\big[\psi\big(\bar{Z}^{t^*}(\rho^*) + \tau Z_{\mathrm{fresh}}\big)\big] \qquad (Z_{\mathrm{fresh}} \sim \mathcal{N}(0, 1) \perp\!\!\!\perp \bar{Z}^{t^*}(\rho^*)) \tag{5.2}$$
     *is non-constant on $\tau \in [0, \infty)$.*

*Then $\beta(\mathcal{P}, \psi) = \beta_{\mathrm{aniso}}(\mathcal{P}, \psi) = \beta_0$ exactly.*

**Proof.** Choose profiles $n(k) \in \mathcal{B}_R$ with $n(k)/\nu(k) \to \rho^*$ and $\nu(k) \to \infty$. Since $s_0$ is the first use of $M_{s_0}$ ($S_{s_0}^= = S_{s_0}^\perp = \emptyset$), conditioned on $\mathcal{G}_{s_0 - 1}$ the vector $h^{s_0 - 1}$ is deterministic and independent of $M_{s_0}$. On the $\mathcal{G}_{s_0 - 1}$-measurable event $\{\|h^{s_0-1}\|_2^2 / n_{\mathrm{in}}(s_0) \in [\frac{1}{2} v_0, 2 v_0]\}$ (where $v_0 := \mathbb{E}[(\bar{H}^{s_0-1}(\rho^*))^2] > 0$, prob $\to 1$), decouple row $1$ of $M_{s_0}$ orthogonally to $h^{s_0 - 1}$:
$$M_{s_0} = \widetilde{M}_{s_0} + \frac{\tau_{s_0}(Z_0 - \widetilde{Z}_0)}{\|h^{s_0-1}\|_2^2}\,e_1 (h^{s_0-1})^\top, \qquad \tau_{s_0} := \sigma_{m(s_0)}\frac{\|h^{s_0-1}\|_2}{\sqrt{n_{m(s_0)}}},$$
with $Z_0 \sim \mathcal{N}(0, 1) \perp\!\!\!\perp (\mathcal{G}_{s_0-1}, \widetilde{\mathbf{A}})$ and $\widetilde{\mathbf{A}} \overset{d}{=} \mathbf{A}$. Here $\|\Delta\|_{\mathrm{op}} = \frac{\tau_{s_0}|Z_0 - \widetilde{Z}_0|}{\|h^{s_0-1}\|_2} = O(M/\sqrt{\nu}) \to 0$, nothing before $s_0$ changes, and $\delta g^{s_0} = \tau_{s_0}(Z_0 - \widetilde{Z}_0) e_1$.

Set $M := K \nu^{\beta_0/2}$ and condition on $\{M \le \varepsilon_0 Z_0 \le M(1 + \delta_1)\} \cap \mathcal{E}(\widetilde{\mathbf{A}})$ (with $\delta_1 \in (0, 1]$ small; note $\mathbb{P}(M \le \varepsilon_0 Z_0 \le M(1 + \delta_1)) \ge c(\delta_1) e^{-C K^2 \nu^{\beta_0}}$). By the exact induction of Theorem 5.2 Step 4 (using Lemma 5.1(2)–(3) for each Dyck operator $Q$ and the strict superlinearity hypothesis in (1) so $\|\delta h^{r-1}_{-1}\|_2 = o(M^{d_h(r-1)})$), at every node up to $b^*$ we obtain $g^s_1 = (\kappa_s + o(1)) M^{d_s}$ (with $\pm \delta_1$-relative precision), $\|\delta g^s\|_2 \le C M^{d_s}$, and $\max_{j \ge 2}|\delta g^s_j| \le C\nu^{-\eta} M^{d_s}$.

- **Observable bottleneck:** At $M = K\nu^{1/d_{\mathrm{obs}}(\psi)}$, coordinate $1$ contributes $n_c^{-1}\psi(g_{\text{row } 1}; \mu) = (\kappa_\psi/\rho^*_c + o(1)) K^{d_{\mathrm{obs}}(\psi)}$!
  - If $\psi \ge 0$ (or $\psi \le 0$): taking $K$ large enough makes $|\mathrm{Ave}(\psi)| \ge |\ell| + 1$.
  - If $d_{\mathrm{obs}}(\psi) > 2\max_{s \in \mathrm{in}(\psi)} d_g^{\mathrm{aniso}}(s)$: on $j \ge 2$, the linear-in-$\delta g$ part of $n_c^{-1}\sum_{j \ge 2} |\psi(g_j) - \psi(\widetilde{g}_j)|$ is $O(n_c^{-1/2}\max_s \|\delta g^s_{-1}\|_2) = O(K^{d_{\max}} \nu^{d_{\max}/d_{\mathrm{obs}} - 1/2}) \to 0$, and every superlinear term ($T \neq \emptyset$) is bounded by $n_c^{-1}\prod (\|\delta g^{s_j}_{-1}\|_\infty) \|\delta g_{-1}\|_2^2 \le O(\nu^{-\eta} K^{d_{\mathrm{obs}}}) \to 0$ (as $d_{\mathrm{obs}} > 2 d_{\max}$ ensures total degree $\ge 3$ or an extra $\nu^{-\eta}$ factor). Hence $\mathrm{Ave}(\psi) - \mathrm{Ave}(\widetilde{\psi}) = (\kappa_\psi/\rho^*_c + o(1)) K^{d_{\mathrm{obs}}(\psi)}$, so picking $K$ large gives $|\mathrm{dev}(n)| \ge 1$.
- **MatMul bottleneck:** Pick $\tau_0 > 0$ so that $\Delta_0 := |\mathbb{E}[\psi(\bar{Z}^{t^*}(\rho^*) + \tau_0 Z_{\mathrm{fresh}})] - \mathbb{E}[\psi(\bar{Z}^{t^*}(\rho^*))]| > 0$, and choose $K > 0$ so that $|\kappa^h_{t^*-1}| K^{d_h(t^*-1)} \sigma_{m(t^*)} / \sqrt{\rho^*_{m(t^*)}} = \tau_0$. Define $\widehat{\mathbf{A}}$ from $\widetilde{\mathbf{A}}$ by replacing only column $1$ of $\widetilde{M}_{t^*}$ ($\widetilde{v} := \widetilde{M}_{t^*} e_1$) with an independent copy $\widehat{v} \sim \mathcal{N}(0, \frac{\sigma_{m(t^*)}^2}{n_{m(t^*)}} I)$. Then $\widehat{\mathbf{A}} \overset{d}{=} \mathbf{A}$ and $\widetilde{v} \perp\!\!\!\perp \widehat{\mathbf{A}}$. By induction on $t = 1, \dots, t^*$, using $\widetilde{M}_t - \widehat{M}_t \in \{0, (\widetilde{v} - \widehat{v}) e_1^\top, e_1(\widetilde{v} - \widehat{v})^\top\}$, coordinate maxima $O((\log\nu)^C)$ on both $\widetilde{\mathbf{A}}$ and $\widehat{\mathbf{A}}$, and noting $\langle \widehat{v}, \widehat{h}^{t-1}\rangle = \widehat{g}^t_1 = O((\log\nu)^C)$ while $\langle \widetilde{v}, \widehat{h}^{t-1}\rangle = O(1)$ (by $\widetilde{v} \perp\!\!\!\perp \widehat{\mathbf{A}}$), we obtain
  $$\|\widetilde{g}^t - \widehat{g}^t\|_2 = O\big((\log\nu)^{C_t}\big) \qquad (\forall t \le t^*),$$
  hence $\|\widetilde{g}^{t^*} - \widehat{g}^{t^*}\|_{L_2} \to 0$. Since $\|\delta h^{t^*-1}_{-1}\|_2 = o(\sqrt{\nu})$ and $\delta h^{t^*-1}_1 (\widetilde{M}_{t^*} - M_{t^*}) e_1 = O(M) = o(\sqrt{\nu})$, we obtain
  $$g^{t^*}(\mathbf{A}) = g^{t^*}(\widehat{\mathbf{A}}) + \delta h^{t^*-1}_1 \widetilde{v} + o_{L_2}(1), \qquad \widetilde{v} \perp\!\!\!\perp \widehat{\mathbf{A}}.$$
  Because $\psi$ is globally Lipschitz ($p_\psi = 0$) and $\widetilde{v} \perp\!\!\!\perp \widehat{\mathbf{A}}$, conditional Chebyshev/Hoeffding given $\widehat{\mathbf{A}}$ plus the Master Theorem on $\widehat{\mathbf{A}}$ shows that on an $\widetilde{\mathbf{A}}$-event of probability $1 - o(1)$, $\mathrm{Ave}(\psi(g^{t^*})) = \mathbb{E}[\psi(\bar{Z}^{t^*}(\rho^*) + \tau Z_{\mathrm{fresh}})] + o(1)$ with $\tau \in [\tau_0, \tau_0(1 + \delta_1)^{d_h(t^*-1)}]$. Choosing $\delta_1 > 0$ small enough by continuity of (5.2) gives $|\mathrm{dev}(n)| \ge \Delta_0 / 2$ with probability $\ge c_1 \exp(-C K^2 \nu^{\beta_0})$.

In both cases, $\mathbb{P}(|\mathrm{dev}(n(k))| \ge \varepsilon_0) \ge c_1 \exp(-C'\nu(k)^{\beta_0})$ for all large $k$, which proves $\beta(\mathcal{P}, \psi) \le \beta_0$; Theorem 4.1 gives $\beta(\mathcal{P}, \psi) \ge \beta_0$. $\square$

### Corollary 5.5 (Non-Degenerate True-Backprop MLP Sharpness)
*For every $L \ge 3$, $p \in \mathbb{N}_{\ge 1}$, and $R \ge 1$, the true-backprop $L$-layer MLP with $\phi_\ell(x) = \mathrm{ReLU}(x)^{p+1}$ at **every** layer $\ell = 1, \dots, L-1$ (non-degenerate, not $\phi_\ell \equiv 1$), MSE loss $u^L = g^L$, and **any** Lipschitz test $\psi(b^{L-2})$ whose Gaussian convolution $\tau \mapsto \mathbb{E}[\psi(\bar{B}^{L-2}(\rho^*) + \tau Z_{\mathrm{fresh}})]$ is non-constant on $[0, \infty)$ (e.g. $\min(|x|, 1)$, $\mathrm{ReLU}(x)$, $\tanh(x+1)$) satisfies $\beta(\mathcal{P}, \psi) = \frac{1}{2p+1}$ exactly.*
*(Proof: Apply Theorem 5.4 with $s_0 = g^{L-1}$ — first use of $W_{L-1}$, $\mathbb{E}[(\bar{H}^{L-2})^2] > 0$ — Dyck operator $Q = W_L^\top W_L$ at $b^{L-1}$, and anisotropic gate $u^{L-1} = (p+1)\mathrm{ReLU}(g^{L-1})^p b^{L-1}$ with $d_h^{\mathrm{aniso}}(u^{L-1}) = 2p+1 > p+1 = d_g^{\mathrm{aniso}}(b^{L-1})$ and $b^* = b^{L-2} = W_{L-1}^\top u^{L-1}$.)*

### Necessity of Each Hypothesis of Theorems 5.2 and 5.4
- **Liveness & non-emptiness ($D \ge 1$) in Theorem 5.2:** An empty live topology ($D = 0$) is deterministic ($\mathrm{dev} \equiv 0$, $\beta = +\infty$); a dead high-degree branch reduces $\beta_{\mathrm{graph}}$ without changing $\mathrm{Ave}(n; \psi)$.
- **Freedom to choose $\Phi$ in Theorem 5.2 vs. (1)–(2) in Theorem 5.4:** Mechanisms (M1)–(M4) above explicitly refute dropping each condition of Theorem 5.4: (M1) drops isotropic degree matching; (M2) drops non-vanishing Onsager slope; (M3) drops non-zero signed ray coefficient $\kappa \neq 0$; (M4) drops non-constancy of (5.2).
- **Exact status of the general map-level iff (OPEN):** For **arbitrary** fixed $(\mathcal{T}, \Phi)$ without leading-ray asymptotics (e.g. oscillating PL maps like $\phi(x) = x^{p+1}\sin(\log(1+|x|))$, or programs where all single-coordinate instantons cancel yet a multi-coordinate or cooperative-bulk instanton might still fire), an exact if-and-only-if characterization of $\beta(\mathcal{T}, \Phi)$ remains **OPEN**; the precise obstruction is classifying whether multi-coordinate spikes can beat single-coordinate spikes when signed single-coordinate rays cancel across multiple parallel paths.

---

# Lean 4 + Mathlib Formalizability Assessment

Evaluating against the existing formal tree ([Profile.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/VardimReal/Profile.lean#L11-L71), [RealRecursion.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/VardimReal/RealRecursion.lean#L18-L91), [Defs.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/Programs/General/Defs.lean#L24-L95), and [formalization.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/docs/formalization.md)):

### Cleanly Formalizable Immediately (Low-to-Medium Friction, Direct Mathlib + Existing Objects)
1. **Lemma 4.5 (Normalized $\ell_2$-Product Inequality):** Pure finite-sum algebra (`Finset.sum`, Cauchy–Schwarz, `Real.geom_mean_le_arith_mean_weighted`). ~30 lines of Lean 4, zero new library infrastructure.
2. **Anisotropic degree recursion $(d_g^{\mathrm{aniso}}, d_h^{\mathrm{aniso}}, \beta_{\mathrm{aniso}})$ and isotropic reduction $\beta_{\mathrm{aniso}} = \beta_{\mathrm{graph}}$:** Purely computable/decidable recursion over `VardimReal.Spec` (using `Spec.reverse`, `Spec.sameClass`, `Spec.inputClass`, `Spec.outputClass` in [RealRecursion.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/VardimReal/RealRecursion.lean#L18-L31)), plus the arithmetic lemma $\beta_{\mathrm{aniso}} \le 1/d_g^{\mathrm{aniso}}(s)$ and Corollary 4.3's MLP/ResNet/SwiGLU degree calculations. Directly connects to the verified-core design (`formal/TensorEngine/Core/`).
3. **Theorem 4.1's Step 3 (Two-Piece Weighted Remainder Induction) as a deterministic lemma:** Given the good-event predicates (1)–(5) of Step 2 and the exact Bolthausen identity (2.1) (already analogous to `Programs.Fprog` / `Programs.gam` in [Defs.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/Programs/General/Defs.lean#L52-L64), needing only the rectangular `VardimReal.Spec` adaptation without Cholesky inverses), the entire two-piece weighted induction ($A^t, B^t$ and Substeps 3A–3C) is pure deterministic finite-dimensional algebra + Hölder/Cauchy–Schwarz + Lemma 4.5. **Crucially, because Theorem 4.1 eliminates (LND), formalizers completely avoid formalizing T4b's $n$-dependent truncated parameter family $\Psi(z; \Theta; n, Y)$, prefix compactness, and inverse-Gram bounds.**
4. **Lemma 5.1(1)–(2) (Dyck-Word Wick Positivity + Gaussian Poincaré Variance):**
   - Part 1 (Wick nonnegativity + canonical pairing $c_{\mathrm{can}}(P; n)$) needs only Isserlis' theorem for centered independent Gaussians (already partially present in `StepConstants/Wishart.lean` for degree 4; generalizing to arbitrary even degree $2L$ by 1D Gaussian integration by parts is ~100 lines) plus structural induction on an inductive `DyckWord` type.
   - Part 2 uses the Gaussian Poincaré inequality (already formalized in the repo — cited at [formalization.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/docs/formalization.md#L1165) under G8!) plus the existing Gaussian operator-norm tail (`gaussian_matrix_operator_norm` / `transpose_reuse_spectral`).
5. **Counterexamples (M1)–(M4) and Hypothesis-Necessity Counterexamples:**
   - Balanced-box failure ($N, N^2$): ~20 lines using `VardimReal.Spec.execute` and `gaussianReal`.
   - (M2) ($h^2 = |g^2|$), (M3) ($h^1 = -\mathrm{ReLU}(g^1)^2$), (M4) (odd $\tanh$ + conditional Hoeffding): completely elementary, directly against `VardimReal.Spec.execute` and `Spec.realLimit`.

### Higher-Effort Components (Needs Library Building Blocks)
6. **Full Theorem 4.1 (end-to-end against `VardimReal.Spec.execute` and `Spec.realLimit`):** Requires formalizing (a) Lemma 1 + Corollaries 1a–1b (including the $r = 1$ sub-Gaussian case), (b) Lemma 2 Step 1 (rectangular adaptive conditioning $(\star_t)$ matching `Programs.Umat` in [Defs.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/Programs/General/Defs.lean#L93-L94)), (c) Lemma 3 + Lemma 6a(1)–(3) against `Stage.coefVec` and `Stage.step` in [RealRecursion.lean](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/VardimReal/RealRecursion.lean#L68-L78), and (d) the truncated-row $\varepsilon$-net union bound of Step 2. All four are cleanly specified with zero mathematical gaps.
7. **Lemma 5.1(3) (Off-diagonal $L^4$ delocalization) and Full Theorem 5.2:** The only Mathlib gap in Lemma 5.1(3) is Gaussian hypercontractivity ($\|f\|_{L_4} \le 3^{d/2}\|f\|_{L_2}$ for degree-$d$ Gaussian polynomials). *Formalization shortcut:* one does **not** need full Nelson hypercontractivity to formalize Lemma 5.1(3) — for a fixed Dyck word $P$ of length $2L$, $\mathbb{E}[P_{2, 1}^4] = O(n_c^{-2})$ can alternatively be proved directly from Isserlis/Wick pairing counting on the 4 copies of $P_{2, 1}$ (every pairing of $8L$ entries with 4 endpoints fixed at $(2, 1)$ has at least 2 independent index-identification deficits relative to $n_c^{4L}$), staying purely elementary! Once Lemma 5.1(1)–(4) is in place, Theorem 5.2's rank-one coupling $\mathbf{A} = \widetilde{\mathbf{A}} + \Delta$ and deterministic Step 4–5 estimates formalize cleanly.

---

# Most Valuable Next Result Toward Complete Transformer-Shaped Master Theorems

With T4 and T5 now closed, global $\mathrm{APL}$ VarDim NETSOR$\top^+$ programs (arbitrary transposes, reuse, singular Grams, moment feedback, MLPs, plain ResNets, SwiGLU) have a **complete, unconditional, sharp concentration theory**. Looking at real transformer blocks (Pre-Norm RMSNorm/LayerNorm + multi-head causal softmax attention + SwiGLU + AdamW/Muon + backprop) and the gaps in §2 and [formalization.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/docs/formalization.md):

1. **Immediate next theorem (closing the §2 normalization-exponent gap):**
   **Sharp Concentration Exponents for Locally-$\mathrm{APL}$ VarDim NETSOR$\top^+$ Programs.**
   Currently (§2), $\varepsilon$-free RMSNorm/LayerNorm feedback is proved only *in probability*, with *no concentration exponent*. Because Theorem 4.1 now works **unconditionally without (LND) or (MDT)** for arbitrary $\mathrm{APL}$ maps, clamping every singular denominator $\mu_j$ outside a compact neighborhood $U \ni \mu^*(\rho)$ ($\rho \in K_R$) produces a globally $\mathrm{APL}$ surrogate program $\mathcal{P}_{\mathrm{clamp}}$ whose execution coincides **identically** with $\mathcal{P}$ on $\mathcal{E}_{\mathrm{good}}(\delta, c_0)$! Proving this local-to-global clamping transfer cleanly (including $\mathrm{rmsnormVjp}$, $\mathrm{layernormVjp}$, and causal softmax attention at fixed $S, H, L$, with sharp anisotropic degrees for every transformer VJP) immediately upgrades $\varepsilon$-free pre-norm transformers from "in probability, no rate" to exact stretched-exponential concentration $\exp(-c\nu^{\beta_{\mathrm{aniso}}})$ and complete / every-coupling a.s. convergence on ratio schedules.
2. **Highest-leverage deep theorem (the true remaining frontier for transformer-shaped Master Theorems):**
   **Sharp Exponential Concentration for Piecewise-$\mathrm{APL}$ Programs With Kinks + Joint Width–Depth Control at $\alpha = 1/2$.**
   Two structural barriers still separate the current Master Theorems from full transformer training:
   - *Kinks at exponential rates (bridging G5 and G9):* ReLU backprop ($\mathbf{1}_{\{g > 0\}} b$) and $\varepsilon = 0$ Adam ($\mathrm{sign}(g)$) are discontinuous (piecewise-$\mathrm{APL}$), so G9's global/local $\mathrm{APL}$ theory does not yet yield stretched-exponential rates for them (G5 gives $O(n^{-s})$ under (H-cont), without sharp $\exp(-c\nu^\beta)$ exponents). Combining Theorem 4.1's two-piece weighted induction with quantitative no-atom / kink-straddling bounds would yield sharp exponential concentration for ReLU and sign-update transformers.
   - *Joint $(n, L) \to \infty$ (and growing head/context $H, S$) concentration:* Theorem 4.1's constants $C, c, N_0$ depend on total MatMul depth $D$ (growing exponentially in $L$ for general DAGs), whereas pre-norm residual transformers at branch scale $L^{-\alpha}$ ($\alpha \in [1/2, 1]$) require depth-uniform (or $\log L = o(n^{\beta})$) concentration — specifically discharging the `PrefixSlack` / incoherence condition for nonlinear gradient-based histories at $\alpha = 1/2$ ([formalization.md](file:///C:/Users/ASUS/.ccpool/worktrees/fa3c2092/docs/formalization.md#L2131-L2133)).
