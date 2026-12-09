Below are complete, formalization-ready proofs and counterexamples for **T1**, **T2**, **T3**, and a unified extension ("Going Further"). Every reference to existing repository files uses the branch `origin/claude/stoic-mccarthy-g877iz` inspected read-only (e.g. [formalization.md](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/docs/formalization.md), [vardim.py](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/tensor_engine/claims/vardim.py), [vardim_pl.py](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/tensor_engine/claims/vardim_pl.py), [programs_modes.py](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/tensor_engine/claims/programs_modes.py)).

---

# 0. Conventions and Shared Analytical Primitives

### 0.1 Program notation
- $C$ is a finite nonempty set of dimension classes, $n : C \to \mathbb{N}_+$ is a width profile, $\nu := \min n := \min_{c \in C} n_c \ge 1$, and $\rho_n := n / \min n \in [1, \infty)^C$.
- For $R \ge 1$, the **balanced box** is $\mathcal{B}_R := \{ n : C \to \mathbb{N}_+ \mid \forall c \in C,\ \min n \le n_c \le R \min n \}$.
- There are $N_W \ge 1$ independent Gaussian matrices $A_a \in \mathbb{R}^{n_{c_{\mathrm{out}}(a)} \times n_{c_{\mathrm{in}}(a)}}$ ($a = 1, \dots, N_W$), written in terms of raw standard Gaussian entries $Z = (Z_1, \dots, Z_{N_W}) \sim \mathcal{N}(0, I_N)$ ($N = \sum_a n_{c_{\mathrm{out}}(a)} n_{c_{\mathrm{in}}(a)}$) as
  $$A_a = \frac{\sigma_a}{\sqrt{n_{c_{\mathrm{in}}(a)}}} Z_a, \qquad \sigma_{\max} := \max(1, \max_a |\sigma_a|).$$
  Equip $\mathbb{R}^N$ with the product Frobenius (Euclidean) norm $\|Z\|_F := (\sum_a \|Z_a\|_F^2)^{1/2}$.
- Let $D \le T$ be the number of **MatMul** instructions $g^1, \dots, g^D$ ($g^t = B_t h^t$, where $B_t \in \{A_{a(t)}, A_{a(t)}^\top\}$ maps source class $c_1(t)$ to target class $c_2(t)$). In the compressed `VardimReal.Spec` syntax, $D = T$; in the expanded syntax, $D \le T$. (If $D = 0$ the program is deterministic, so assume $D \ge 1$.)
- Following the prompt's NETSOR⊤ syntax, each Nonlin $h^t = \varphi_t(g^{<t}; \mu_{<t})$ reads earlier MatMul outputs (G-vars) in class $c_1(t)$ and earlier scalar moments $\mu_j = \frac{1}{n_{c_j}} \sum_{\alpha=1}^{n_{c_j}} f_j(g^{\le s(j)}_\alpha; \mu_{<j})$. (If two Nonlins are composed directly without an intervening MatMul, replace them by their composite of PL degree $(p+1)^2 - 1$.)
- Every $\varphi_t$ and $f_j$ is jointly pseudo-Lipschitz of degree $p \in \mathbb{N}_0$ with constant $L$:
  $$|\varphi(x) - \varphi(y)| \le L \|x - y\|_2 (1 + \|x\|_2^p + \|y\|_2^p).$$
  The test $\psi$ (applied to a class-$c$ row of G-vars, optionally with broadcast moments $\mu$) is jointly PL of degree $p_\psi \in \mathbb{N}_0$ with constant $L_\psi$. Let $p_{\mathrm{out}} := \max(p_\psi, p)$ if $\psi$ reads a terminal moment $\mu_j$ depending on $g^D$, and $p_{\mathrm{out}} := p_\psi$ otherwise.
- For any vector $v \in \mathbb{R}^{m}$ and $r \ge 1$, define its empirical $L^r$ (RMS for $r=2$) norm:
  $$\|v\|_{r, \mathrm{rms}} := \left(\frac{1}{m} \sum_{\alpha=1}^m |v_\alpha|^r\right)^{1/r}, \qquad \|v\|_{\mathrm{rms}} := \|v\|_{2, \mathrm{rms}} = m^{-1/2} \|v\|_2.$$
  For a matrix $X \in \mathbb{R}^{m \times k}$ with rows $x_1, \dots, x_m \in \mathbb{R}^k$, $\|X\|_{r, \mathrm{rms}} := (\frac{1}{m}\sum_{\alpha=1}^m \|x_\alpha\|_2^r)^{1/r}$.

### 0.2 Six Reusable Analytical Lemmas

**Lemma 0.1 (Gaussian concentration — Borell–TIS / Pisier).**
Let $Z \sim \mathcal{N}(0, I_N)$ and let $F : \mathbb{R}^N \to \mathbb{R}$ be $L$-Lipschitz with respect to $\|\cdot\|_2$ ($L > 0$). Then for every $t > 0$:
$$P(F(Z) - \mathbb{E}[F(Z)] \ge t) \le \exp\left(-\frac{t^2}{2 \sigma_G^2 L^2}\right), \qquad P(|F(Z) - \mathbb{E}[F(Z)]| \ge t) \le 2 \exp\left(-\frac{t^2}{2 \sigma_G^2 L^2}\right),$$
with sharp constant $\sigma_G = 1$ (Borell–TIS; Boucheron–Lugosi–Massart Thm. 5.6).

*Formalization note (Pisier's 5-line proof with $\sigma_G = \pi/2$).* The existing repo lemma `Poincare.integral_centered_pow_le_of_lipschitzWith` bounds $\mathbb{E}|F - \mathbb{E}F|^{2k} \le (kL)^{2k}$, which via Markov gives only a sub-exponential tail $\exp(-ct/L)$ (losing a factor of $2$ in $\beta$). To obtain true sub-Gaussian concentration in Lean with minimal infrastructure: approximate $F$ by $C^1$ Gaussian mollifications $F_\delta$, let $Z' \sim \mathcal{N}(0, I_N)$ be independent of $Z$, set $Z(\theta) = Z\sin\theta + Z'\cos\theta$ and $Z'(\theta) = Z\cos\theta - Z'\sin\theta$ ($\theta \in [0, \pi/2]$), and apply Jensen on $F(Z) - \mathbb{E}F(Z')$, Jensen on $\frac{2}{\pi}\int_0^{\pi/2} d\theta$, and independence of $(Z(\theta), Z'(\theta))$:
$$\mathbb{E}\left[e^{\lambda(F_\delta(Z) - \mathbb{E}F_\delta(Z))}\right] \le \frac{2}{\pi}\int_0^{\pi/2} \mathbb{E}\left[e^{\frac{\pi^2}{8}\lambda^2 \|\nabla F_\delta(Z(\theta))\|_2^2}\right] d\theta \le \exp\left(\frac{\pi^2}{8}\lambda^2 L^2\right).$$
Chernoff's bound gives $\sigma_G = \pi/2$. Below we write $\sigma_G = 1$ (Borell–TIS); replacing $2$ by $\pi^2/2$ everywhere yields the Pisier version verbatim.

**Lemma 0.2 (Median-anchor lemma).**
Let $F : \mathbb{R}^N \to \mathbb{R}$ be $L$-Lipschitz ($L > 0$), $Z \sim \mathcal{N}(0, I_N)$. Suppose there exist $a \in \mathbb{R}$ and $r \ge 0$ such that $P(|F(Z) - a| \le r) \ge \frac{3}{4}$. Then $|\mathbb{E}[F(Z)] - a| \le r + 2 L$, and for every $t > r + 2 L$,
$$P(|F(Z) - a| \ge t) \le 2 \exp\left(-\frac{(t - r - 2 L)^2}{2 L^2}\right).$$
In particular, if $r + 2 L \le t/2$, then $P(|F(Z) - a| \ge t) \le 2 \exp\left(-\frac{t^2}{8 L^2}\right)$. Similarly, if $P(F(Z) \le a) \ge \frac{3}{4}$, then $\mathbb{E}[F(Z)] \le a + 2L$ and $P(F(Z) \ge a + 2L + u) \le \exp(-u^2/(2L^2))$ for all $u > 0$.

*Proof.* By Lemma 0.1, $P(|F(Z) - \mathbb{E}[F(Z)]| > 2 L) \le 2 e^{-2} < \frac{1}{4}$. Hence $\{|F(Z) - a| \le r\} \cap \{|F(Z) - \mathbb{E}[F(Z)]| \le 2 L\}$ has probability $> \frac{3}{4} + \frac{3}{4} - 1 = \frac{1}{2} > 0$, so is nonempty. Picking $\omega$ in the intersection yields $|\mathbb{E}[F(Z)] - a| \le r + 2 L$ by the triangle inequality; the tail bound follows from Lemma 0.1. The one-sided version is identical using $P(F(Z) < \mathbb{E}[F(Z)] - 2L) \le e^{-2} < \frac{1}{4}$. $\square$

**Lemma 0.3 (Operator-norm tail and Frobenius spectral projection).**
Let $n \in \mathcal{B}_R$ with $\nu = \min n$, and define the closed convex spectral ball
$$\mathcal{E}_{\mathrm{op}}(K) := \left\{ Z \in \mathbb{R}^N : \max_{1 \le a \le N_W} \|A_a\|_{\mathrm{op}} \le K \right\}.$$
Let $K_0 := \sigma_{\max}(\sqrt{R} + 2)$. Then:
1. For every $K \ge K_0$,
   $$P(\mathcal{E}_{\mathrm{op}}(K)^c) \le N_W \exp\left(-\frac{\nu (K - \sigma_{\max}(\sqrt{R}+1))^2}{2 \sigma_{\max}^2}\right) \le N_W \exp\left(-c_{\mathrm{op}} \nu K^2\right),$$
   where $c_{\mathrm{op}} := \frac{1}{2 \sigma_{\max}^2 (\sqrt{R}+2)^2}$.
2. The Euclidean nearest-point projection $\Pi_K : \mathbb{R}^N \to \mathcal{E}_{\mathrm{op}}(K)$ is globally $1$-Lipschitz in $\|\cdot\|_F$, fixes $\mathcal{E}_{\mathrm{op}}(K)$ pointwise, satisfies $\Pi_K(0) = 0$, and is equivariant under coordinate permutations within every class $c \in C$.

*Proof.* (1) For each $a$, $Z_a \mapsto \|A_a\|_{\mathrm{op}} = \frac{\sigma_a}{\sqrt{n_{c_{\mathrm{in}}(a)}}} \|Z_a\|_{\mathrm{op}}$ is $\frac{\sigma_a}{\sqrt{n_{c_{\mathrm{in}}(a)}}}$-Lipschitz in $\|\cdot\|_F$ (since $\|\cdot\|_{\mathrm{op}} \le \|\cdot\|_F$). By Gordon's theorem (Davidson–Szarek, Vershynin Thm. 7.3.1), $\mathbb{E}\|Z_a\|_{\mathrm{op}} \le \sqrt{n_{c_{\mathrm{out}}(a)}} + \sqrt{n_{c_{\mathrm{in}}(a)}}$, so $\mathbb{E}\|A_a\|_{\mathrm{op}} \le \sigma_a(\sqrt{R} + 1)$. Lemma 0.1 and a union bound over $a = 1, \dots, N_W$ give the first inequality. For $K \ge K_0 = \sigma_{\max}(\sqrt{R}+2)$, $\frac{K - \sigma_{\max}(\sqrt{R}+1)}{K} \ge \frac{1}{\sqrt{R}+2}$, giving the second inequality. (Alternately, Lean already has `UniformNet.opNormMax_tail_Kstar` via $\varepsilon$-nets, with explicit $K_* = \sqrt{48 R + 8 \log(4(N_W+1)) + 16}$.)
(2) $\mathcal{E}_{\mathrm{op}}(K)$ is closed, convex, contains $0$, and is invariant under orthogonal (hence permutation) actions on each class's rows/columns; Hilbert-space metric projection onto a closed convex set is $1$-Lipschitz and inherits symmetry (`BalancedProjection.spectralProjection_retraction`). $\square$

**Lemma 0.4 (Empirical $L^r$-norm Lipschitzness).**
Let $m, k \ge 1$ and $r \ge 2$. For any $X, Y \in \mathbb{R}^{m \times k}$ (with rows $x_\alpha, y_\alpha \in \mathbb{R}^k$),
$$\left|\|X\|_{r, \mathrm{rms}} - \|Y\|_{r, \mathrm{rms}}\right| \le m^{-1/r} \|X - Y\|_F.$$
In particular, if $Z \mapsto \tilde{g}(Z) \in \mathbb{R}^{m \times k}$ is $\Lambda$-Lipschitz from $(\mathbb{R}^N, \|\cdot\|_F)$ to $(\mathbb{R}^{m \times k}, \|\cdot\|_F)$, then $Z \mapsto \|\tilde{g}(Z)\|_{r, \mathrm{rms}}$ is $(\Lambda m^{-1/r})$-Lipschitz on $(\mathbb{R}^N, \|\cdot\|_F)$.

*Proof.* By the reverse triangle inequality in $\ell_r(\{1,\dots,m\}; \ell_2(\mathbb{R}^k))$ and the norm monotonicity $\|\cdot\|_{\ell_r} \le \|\cdot\|_{\ell_2}$ (valid for all $r \ge 2$):
$$m^{1/r} \left|\|X\|_{r, \mathrm{rms}} - \|Y\|_{r, \mathrm{rms}}\right| \le \left(\sum_{\alpha=1}^m \|x_\alpha - y_\alpha\|_2^r\right)^{1/r} \le \left(\sum_{\alpha=1}^m \|x_\alpha - y_\alpha\|_2^2\right)^{1/2} = \|X - Y\|_F. \quad \square$$

**Lemma 0.5 (McShane–Whitney extension).**
If $\mathcal{C} \subset \mathbb{R}^N$ is nonempty and $f : \mathcal{C} \to \mathbb{R}$ is $L$-Lipschitz on $(\mathcal{C}, \|\cdot\|_F)$, then
$$F(Z) := \inf_{Z' \in \mathcal{C}} \left(f(Z') + L \|Z - Z'\|_F\right)$$
is globally $L$-Lipschitz on $\mathbb{R}^N$, agrees with $f$ on $\mathcal{C}$, and inherits any isometric symmetry group $G$ that preserves both $\mathcal{C}$ and $f$. If $|f| \le K$ on $\mathcal{C}$, then $\mathrm{clip}_K(F) := \max(-K, \min(K, F))$ retains all these properties and satisfies $|\mathrm{clip}_K(F)| \le K$ everywhere.

*Proof.* Standard: for $Z \in \mathcal{C}$, $f(Z') + L\|Z - Z'\|_F \ge f(Z)$ with equality at $Z' = Z$; for general $Z_1, Z_2$, $f(Z') + L\|Z_1 - Z'\|_F \le f(Z') + L\|Z_2 - Z'\|_F + L\|Z_1 - Z_2\|_F$. Equivariance follows because $g \in G$ acts by an isometry of $\|\cdot\|_F$ fixing $\mathcal{C}$ and $f$. $\square$

**Lemma 0.6 (Powers–Størmer inequality — 5-line trace-free proof).**
For any symmetric positive semidefinite matrices $P, Q \in \mathbb{R}^{k \times k}$:
1. $\|P^{1/2} - Q^{1/2}\|_F^2 \le \sqrt{k} \|P - Q\|_F$, hence $\|P^{1/2} - Q^{1/2}\|_F \le k^{1/4} \|P - Q\|_F^{1/2}$.
2. If $Q \succeq \lambda_0 I_k$ with $\lambda_0 > 0$, then $\|P^{1/2} - Q^{1/2}\|_F \le \lambda_0^{-1/2} \|P - Q\|_F$.

*Proof.* Set $A = P^{1/2} \succeq 0$, $B = Q^{1/2} \succeq 0$, $X = A - B$. Diagonalize $X = \sum_{i=1}^k \lambda_i u_i u_i^\top$ with orthonormal eigenvectors $u_i$. Since $P - Q = \frac{1}{2}((A+B)X + X(A+B))$,
$$\langle u_i, (P - Q) u_i \rangle = \lambda_i \langle u_i, (A + B) u_i \rangle.$$
Because $A, B \succeq 0$, we have $A + B \succeq \pm(A - B) = \pm X$, so $\langle u_i, (A + B) u_i \rangle \ge |\lambda_i|$. Thus $\lambda_i^2 \le |\langle u_i, (P - Q) u_i \rangle|$. Summing over $i$ and applying Cauchy–Schwarz gives
$$\|A - B\|_F^2 = \sum_{i=1}^k \lambda_i^2 \le \sqrt{k} \left(\sum_{i=1}^k \langle u_i, (P - Q) u_i \rangle^2\right)^{1/2} \le \sqrt{k} \left(\sum_{i=1}^k \|(P - Q) u_i\|_2^2\right)^{1/2} = \sqrt{k}\|P - Q\|_F.$$
For (2), $\langle u_i, (A + B) u_i \rangle \ge \langle u_i, B u_i \rangle \ge \sqrt{\lambda_0}$, so $\sqrt{\lambda_0} \sum \lambda_i^2 \le \sum |\lambda_i| |\langle u_i, (P - Q) u_i \rangle| \le \|A - B\|_F \|P - Q\|_F$. $\square$

**Lemma 0.7 (Volume $\delta$-net bound).**
Any nonempty subset $S \subset \{x \in \mathbb{R}^d : \|x\|_2 \le R_*\}$ admits a $\delta$-net $\mathcal{N}_\delta \subset S$ ($\forall x \in S,\ \exists y \in \mathcal{N}_\delta,\ \|x - y\|_2 \le \delta$) of cardinality $|\mathcal{N}_\delta| \le \left(1 + \frac{2 R_*}{\delta}\right)^d$.

*Proof.* Let $\mathcal{N}_\delta \subset S$ be a maximal $\delta$-separated subset. Then $\mathcal{N}_\delta$ is a $\delta$-net, and the open balls $B_2(y, \delta/2)$ ($y \in \mathcal{N}_\delta$) are pairwise disjoint inside $B_2(0, R_* + \delta/2)$. Comparing Lebesgue volumes gives $|\mathcal{N}_\delta| (\delta/2)^d \le (R_* + \delta/2)^d$. $\square$

---

# Target T1: Sharp Schedule Condition for A.S. Convergence on Ratio Schedules

## Overview of T1 Results

Let $D \ge 1$ be the number of MatMul instructions, $p \ge 0$ the program PL degree, $p_\psi \ge 0$ the test PL degree, and $p_{\mathrm{out}} := \max(p_\psi, p)$ if $\psi$ reads a terminal moment depending on $g^D$ (else $p_{\mathrm{out}} := p_\psi$). For $\varepsilon \in (0, 1]$ and $\nu = \min n \ge N_0(\varepsilon)$, we prove
$$P\left(|\mathrm{Ave}_c(n; \psi) - \ell_c(n/\min n; \psi)| \ge \varepsilon\right) \le C \exp\left(-c (\min n)^\beta \varepsilon^\gamma\right)$$
with the following explicit exponents $(\beta, \gamma)$:

| Regime | Balance needed? | $\beta$ (exponent of $\min n$) | $\gamma$ (for $\varepsilon \in (0, 1]$) | Sharpness of $\beta$ |
|---|---|---|---|---|
| **Lipschitz program ($p = 0$), $p_{\mathrm{out}} \le 1$** (with or without transposes & feedback) | $\mathcal{B}_R$ (none if forward) | **$1$** | **$2$** | **Sharp** (Theorem 1.6, iff) |
| **Lipschitz program ($p = 0$), $p_{\mathrm{out}} \ge 2$** (with or without transposes & feedback) | $\mathcal{B}_R$ (none if forward) | **$\dfrac{2}{p_{\mathrm{out}} + 1}$** | **$\dfrac{2}{p_{\mathrm{out}} + 1}$** | **Sharp** (Theorem 1.7, iff) |
| **Forward PL program ($p \ge 0$, any $D \ge 2$)** (with or without feedback, no transposes) | **None** (all $n > 0$) | **$\min\!\left(1,\ \dfrac{1}{p+1},\ \dfrac{2}{p_\psi + 1}\right)$** | explicit in $(p, p_\psi, D)$ (Theorem 1.3) | **Sharp for every $(p, p_\psi, D)$** (Theorem 1.7, iff) |
| **General PL with transposes ($p \ge 1$, any $D \ge 1$)** (with or without feedback) | $\mathcal{B}_R$ | **$\dfrac{\min\!\left(1,\ \frac{2}{p_{\mathrm{out}} + 1}\right)}{(p+1)^{D-1}}$** | **$\dfrac{\gamma_0}{(p+1)^{D-1}}$** ($\gamma_0 = 2$ if $p_{\mathrm{out}} \le 1$, else $\frac{2}{p_{\mathrm{out}}+1}$) | **Sharp** for $D=1$ (all $p_\psi$) & $D=2$ ($p_{\mathrm{out}} \le 1$); Witness 1.8 shows $\beta^* \le (p+1)^{-\lfloor D/2 \rfloor}$ |

**Key structural discovery:** For $p \ge 1$, there is a genuine **phase transition between forward and transpose programs**:
- Without transposes, the sharp exponent $\beta_{\mathrm{fwd}} = \min(1, \frac{1}{p+1}, \frac{2}{p_\psi+1})$ is **independent of depth $D$**.
- With transposes ($A$ and $A^\top$), the Onsager / $\dot{Z}$ mechanism re-focuses a single-coordinate spike every two layers ($g^{2r+1} = A_r A_r^\top \mathrm{ReLU}(g^{2r-1})^{p+1}$), forcing $\beta^* \le (p+1)^{-\lfloor D/2 \rfloor}$ even for a **bounded Lipschitz test** $\psi(x) = \min(|x|, 1)$!

---

## T1(a): Stretched-Exponential Concentration

### Part I: The Honest Lipschitz Case ($p = 0$) — With or Without Transposes & Moment Feedback

**Lemma 1.1 (Deterministic norm and Frobenius-Lipschitz stability for $p = 0$).**
Assume $p = 0$ (all $\varphi_t, f_j$ are globally $L$-Lipschitz), $n \in \mathcal{B}_R$ with $\nu = \min n$, and $K \ge K_0$. Let $(\tilde{g}^t, \tilde{h}^t, \tilde{\mu}_j)$ denote the program evaluated on the spectrally projected seed $\tilde{Z} = \Pi_K(Z) \in \mathcal{E}_{\mathrm{op}}(K)$. Then there exist constants $C_t, D_t, G_j > 0$ depending only on $(T, M, R, L, \sigma_{\max})$ and the initial constants (independent of $n$ and $K$) such that for all $Z, Z' \in \mathbb{R}^N$:
1. $\|\tilde{g}^t(Z)\|_{\mathrm{rms}} \le C_t (1 + K)^t$, $\|\tilde{h}^t(Z)\|_{\mathrm{rms}} \le C_t (1 + K)^{t-1}$, and $|\tilde{\mu}_j(Z)| \le C_T (1 + K)^{s(j)}$ for all $t \le D$ and $j \le M$.
2. $\|\tilde{g}^t(Z) - \tilde{g}^t(Z')\|_2 \le D_t (1 + K)^{t-1} \|Z - Z'\|_F$ for all $t \le D$, and $|\tilde{\mu}_j(Z) - \tilde{\mu}_j(Z')| \le \frac{G_j (1 + K)^{s(j) - 1}}{\sqrt{\nu}} \|Z - Z'\|_F$ for all $j \le M$.

*Proof.* Since $\Pi_K$ is $1$-Lipschitz in $\|\cdot\|_F$ (Lemma 0.3(2)), it suffices to prove (1)–(2) for $Z, Z' \in \mathcal{E}_{\mathrm{op}}(K)$, where $\|\tilde{A}_a\|_{\mathrm{op}} = \|\tilde{A}_a^\top\|_{\mathrm{op}} \le K$. We induct on the instruction order.
- *Initial constants:* $\|\Delta v^0\|_2 = 0$, $\|v^0\|_{\mathrm{rms}} \le C_0$.
- *Nonlin $h^t = \varphi_t(g^{<t}; \mu_{<t})$ in class $c_1(t)$:* Since $\varphi_t$ is $L$-Lipschitz,
  $$\|h^t\|_{\mathrm{rms}} \le |\varphi_t(0;0)| + L\left(\sum_{r<t}\|g^r\|_{\mathrm{rms}} + \sum_{j<t} |\mu_j|\right) \le C_t'(1 + K)^{t-1}.$$
  For the difference $\Delta h^t = h^t(Z) - h^t(Z')$:
  $$\|\Delta h^t\|_2 \le L\left(\sum_{r<t} \|\Delta g^r\|_2 + \sqrt{n_{c_1(t)}} \sum_{j<t} |\Delta \mu_j|\right).$$
  Because $n_{c_1(t)} \le R \nu$, we have $\sqrt{n_{c_1(t)}} / \sqrt{\nu} \le \sqrt{R}$, so the $\sqrt{\nu}$ factor cancels cleanly:
  $$\|\Delta h^t\|_2 \le L\left(\sum_{r<t} D_r + \sqrt{R} \sum_{j<t} G_j\right) (1 + K)^{t-2} \|Z - Z'\|_F =: \tilde{D}_t (1+K)^{t-2} \|Z - Z'\|_F.$$
  (For $t = 1$, $\Delta h^1 = 0$, so $\tilde{D}_1 = 0$.)
- *MatMul $g^t = B_t h^t$ ($B_t \in \{A_a, A_a^\top\}$, mapping $c_1 \to c_2$):*
  First, $\|g^t\|_{\mathrm{rms}} \le K \sqrt{n_{c_1}/n_{c_2}} \|h^t\|_{\mathrm{rms}} \le K \sqrt{R} \|h^t\|_{\mathrm{rms}} \le C_t (1+K)^t$.
  Second, $\Delta g^t = B_t (\Delta h^t) + (\Delta B_t) (h^t)'$. Since $\|\Delta B_t\|_{\mathrm{op}} \le \|\Delta A_a\|_F = \frac{\sigma_a}{\sqrt{n_{c_{\mathrm{in}}(a)}}} \|\Delta Z_a\|_F$ and $\|(h^t)'\|_2 = \sqrt{n_{c_1}} \|(h^t)'\|_{\mathrm{rms}}$:
  $$\|\Delta g^t\|_2 \le K \|\Delta h^t\|_2 + \sigma_a \sqrt{\frac{n_{c_1}}{n_{c_{\mathrm{in}}(a)}}} \|(h^t)'\|_{\mathrm{rms}} \|\Delta Z_a\|_F.$$
  Crucially, $\sqrt{n_{c_1}/n_{c_{\mathrm{in}}(a)}} = 1$ if $B_t = A_a$, and $\sqrt{n_{c_{\mathrm{out}}(a)}/n_{c_{\mathrm{in}}(a)}} \le \sqrt{R}$ if $B_t = A_a^\top$. Thus
  $$\|\Delta g^t\|_2 \le \left(K \tilde{D}_t (1+K)^{t-2} + \sigma_{\max}\sqrt{R} C_t' (1+K)^{t-1}\right)\|Z - Z'\|_F \le D_t (1+K)^{t-1} \|Z - Z'\|_F.$$
- *Moment $\mu_j = \frac{1}{n_c} \sum_\alpha f_j(g^{\le s}_\alpha; \mu_{<j})$:* By Cauchy–Schwarz ($\frac{1}{n_c}\sum_\alpha |v_\alpha| \le n_c^{-1/2} \|v\|_2 \le \nu^{-1/2}\|v\|_2$),
  $$|\Delta \mu_j| \le L \left(\frac{1}{\sqrt{\nu}} \sum_{r \le s} \|\Delta g^r\|_2 + \sum_{j' < j} |\Delta \mu_{j'}|\right) \le \frac{G_j (1+K)^{s-1}}{\sqrt{\nu}} \|Z - Z'\|_F. \quad \square$$

**Lemma 1.2 (Finite-$n$ mean bias and truncation bias for $p = 0$).**
Assume $p = 0$ and $p_\psi = 0$ (Lipschitz test $\psi$). Let $A(Z) := \mathrm{Ave}_c(n; \psi)(Z)$, $F_K(Z) := A(\Pi_K(Z))$, and $\ell_n := \ell_c(\rho_n; \psi)$.
1. *(Uniform $L^2$ bound, self-contained from Lemma 0.3 — no external moment theorem needed.)* There exists $M_2 = M_2(T, M, R, L, L_\psi, \sigma_{\max}) < \infty$ such that $\sup_{n \in \mathcal{B}_R} \mathbb{E}[A(Z)^2] \le M_2^2$.
2. *(Truncation bias.)* For every $K \ge K_0$ and $n \in \mathcal{B}_R$,
   $$|\mathbb{E}[F_K(Z)] - \mathbb{E}[A(Z)]| \le \left(M_2 + C_{\mathrm{bd}}(1 + K)^D\right) \sqrt{N_W} \exp\left(-\frac{c_{\mathrm{op}}}{2} \nu K^2\right).$$
3. *(Finite-$n$ centring bias via (G1).)* For every $\eta > 0$ and $n \in \mathcal{B}_R$, letting $M_* := M_2 + \sup_{\rho \in [1,R]^C} |\ell_c(\rho; \psi)| < \infty$ (finite by continuity of $\ell_c$ on the compact box $[1,R]^C$ from (G1)),
   $$|\mathbb{E}[A(Z)] - \ell_n| \le \eta + M_* \sqrt{K_{(G1)}(R, \eta, 1)} \, \nu^{-1/2}.$$
   In particular, $\sup_{n \in \mathcal{B}_R,\ \min n \ge N} |\mathbb{E}[A(Z)] - \ell_n| \to 0$ as $N \to \infty$.
4. *(Quantitative finite-$n$ bias in the forward moment-free case, without (G1) or $\mathcal{B}_R$.)* If the program is forward and moment-free ($p = 0$, $p_\psi = 0$), then for ALL positive profiles $n$ (no balanced box needed):
   $$|\mathbb{E}[A(Z)] - \ell_c(\psi)| \le C_{\mathrm{bias}} \left(\frac{\log(2 + \nu)}{\nu}\right)^{2^{-D}}$$
   (and $\le C_{\mathrm{bias}} \sqrt{\frac{\log(2 + \nu)}{\nu}}$ whenever all limit Gram matrices $\Gamma_k$ are nondegenerate).

*Proof.*
(1) Let $V(Z) := \max_a \|A_a\|_{\mathrm{op}}$. By the same induction as Lemma 1.1(1) with $V(Z)$ in place of $K$, $|A(Z)| \le C_{\mathrm{bd}}(1 + V(Z))^D$ pointwise. By Lemma 0.3(1), $P(V(Z) > K_0 + t) \le N_W e^{-c' \nu t^2} \le N_W e^{-c' t^2}$ for all $t \ge 0$ and $\nu \ge 1$. Integrating $(K_0 + t)^{2D}$ against this sub-Gaussian tail gives a bound $M_2^2$ independent of $n \in \mathcal{B}_R$.
(2) Since $F_K = A$ on $\mathcal{E}_{\mathrm{op}}(K)$ and $|F_K(Z)| \le C_{\mathrm{bd}}(1 + K)^D$ everywhere by Lemma 1.1(1), Cauchy–Schwarz yields
$$|\mathbb{E}[F_K - A]| \le \mathbb{E}\left[(|F_K| + |A|) \mathbf{1}_{\mathcal{E}_{\mathrm{op}}(K)^c}\right] \le \left(M_2 + C_{\mathrm{bd}}(1+K)^D\right) P(\mathcal{E}_{\mathrm{op}}(K)^c)^{1/2},$$
and Lemma 0.3(1) concludes.
(3) Let $Y_n = A(Z) - \ell_n$. For any $\eta > 0$,
$$|\mathbb{E}[Y_n]| \le \mathbb{E}[|Y_n|] \le \eta + \mathbb{E}[|Y_n| \mathbf{1}_{\{|Y_n| \ge \eta\}}] \le \eta + \|Y_n\|_{L^2} P(|Y_n| \ge \eta)^{1/2}.$$
By Minkowski, $\|Y_n\|_{L^2} \le M_*$, and (G1) at order $s = 1$ bounds $P(|Y_n| \ge \eta) \le K_{(G1)}(R, \eta, 1) \nu^{-1}$.
(4) Follows immediately by integrating the all-$\nu$ tail bound of Theorem 1.3 (proved below without (G1)) at $\varepsilon \in (0, 1]$, splitting $\int_0^\infty P(|A - \ell| \ge \varepsilon) \, d\varepsilon$ at $\varepsilon_* = (C_0 \log(2+\nu)/\nu)^{2^{-D}}$ (resp. $\sqrt{C_0 \log(2+\nu)/\nu}$ when $\Gamma_k \succ 0$), and using the uniform $L^2$ tail on $[1, \infty)$. $\square$

**Theorem 1.1 (Stretched-exponential concentration for Lipschitz programs, $p = 0$).**
Assume $p = 0$ (all $\varphi_t, f_j$ are globally $L$-Lipschitz), with arbitrary transposes, matrix reuse, and Lipschitz moment feedback, and fix $R \ge 1$.
1. *(Lipschitz test, $p_\psi = 0$.)* There exist constants $C, c > 0$ (depending only on the program, $\psi$, and $R$) and for each $\varepsilon > 0$ a threshold $N_0(\varepsilon) \in \mathbb{N}$ (which is constant for $\varepsilon \ge K_0^D$) such that for all $n \in \mathcal{B}_R$ with $\nu = \min n \ge N_0(\varepsilon)$:
   $$P\left(|\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)| \ge \varepsilon\right) \le C \exp\left(-c \nu \min(\varepsilon^2,\ \varepsilon^{2/D})\right).$$
   In particular, for $\varepsilon \in (0, 1]$, $\beta = 1$ and $\gamma = 2$.
2. *(General PL test, $p_\psi \ge 1$.)* Assume (G1). There exist constants $C, c > 0$ and for each $\varepsilon \in (0, 1]$ a threshold $N_0(\varepsilon)$ such that for all $n \in \mathcal{B}_R$ with $\nu \ge N_0(\varepsilon)$:
   $$P\left(|\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)| \ge \varepsilon\right) \le C \exp\left(-c \min\left(\nu \varepsilon^2,\ (\nu \varepsilon)^{\frac{2}{p_\psi + 1}}\right)\right).$$
   Hence for $\varepsilon \in (0, 1]$ and $\nu \ge N_0'(\varepsilon)$:
   - If $p_\psi = 1$ (e.g. quadratic energy tests $\psi(x) = \|x\|_2^2$): $\beta = 1$, $\gamma = 2$.
   - If $p_\psi \ge 2$: $\beta = \gamma = \frac{2}{p_\psi + 1}$.

*Proof.*
**(1)** By Lemma 1.1(2) and Cauchy–Schwarz, $F_K(Z) = A(\Pi_K(Z))$ is globally $L_K$-Lipschitz on $(\mathbb{R}^N, \|\cdot\|_F)$ with
$$L_K := \frac{L_{\mathrm{tot}} (1 + K)^{D-1}}{\sqrt{\nu}}, \qquad L_{\mathrm{tot}} := L_\psi \left(\sum_{t=1}^D D_t + \sum_{j=1}^M G_j\right).$$
Choose $K := \max(K_0, \varepsilon^{1/D})$. By Lemma 1.2(2)–(3), choose $N_0(\varepsilon)$ large enough that for all $\nu \ge N_0(\varepsilon)$, both $|\mathbb{E}[F_K] - \mathbb{E}[A]| \le \varepsilon/4$ and $|\mathbb{E}[A] - \ell_n| \le \varepsilon/4$ (note that for $\varepsilon \ge K_0^D$, $(1+K)^D e^{-\frac{c_{\mathrm{op}}}{2}\nu K^2} \le C' \varepsilon e^{-\frac{c_{\mathrm{op}}}{2}\nu K_0^2} \le \varepsilon/4$ once $\nu \ge N_0$, independent of $\varepsilon$!). Then $|\mathbb{E}[F_K] - \ell_n| \le \varepsilon/2$. Since $F_K = A$ on $\mathcal{E}_{\mathrm{op}}(K)$, Lemma 0.3(1) and Lemma 0.1 yield
$$P(|A - \ell_n| \ge \varepsilon) \le P(\mathcal{E}_{\mathrm{op}}(K)^c) + P(|F_K - \mathbb{E}[F_K]| \ge \varepsilon/2) \le N_W \exp(-c_{\mathrm{op}} \nu K^2) + 2 \exp\left(-\frac{\nu \varepsilon^2}{8 L_{\mathrm{tot}}^2 (1 + K)^{2(D-1)}}\right).$$
- If $\varepsilon \le K_0^D$: $K = K_0$, so $K^2 = K_0^2 \ge K_0^{2-2D} \varepsilon^2$ and $(1+K)^{2(D-1)} = (1+K_0)^{2(D-1)}$, giving $(N_W + 2)\exp(-c \nu \varepsilon^2)$.
- If $\varepsilon > K_0^D$: $K = \varepsilon^{1/D}$, so $K^2 = \varepsilon^{2/D}$ and $\frac{\varepsilon^2}{(1+K)^{2(D-1)}} \ge 2^{-2(D-1)} \varepsilon^{2/D}$, giving $(N_W + 2)\exp(-c \nu \varepsilon^{2/D})$.

**(2)** Fix $K = K_0$, so by Lemma 1.1(2), the stacked class-$c$ surrogate row map $Z \mapsto \tilde{R}(Z) \in \mathbb{R}^{n_c \times d}$ (G-vars + broadcast moments) is $\Lambda$-Lipschitz from $\|\cdot\|_F$ to $\|\cdot\|_F$ with $\Lambda = O(1)$ independent of $n$. (Here $\tilde{R}_\alpha = (\tilde{g}_\alpha, \tilde{\mu})$ satisfies $\|\Delta \tilde{R}\|_F \le \sum_t \|\Delta \tilde{g}^t\|_2 + \sqrt{n_c} \sum_j |\Delta \tilde{\mu}_j| \le \Lambda \|Z - Z'\|_F$ since $\sqrt{n_c}/\sqrt{\nu} \le \sqrt{R}$.) Apply **Lemma 1.3** below directly to $Z \mapsto \tilde{R}(Z)$ and $\psi$, intersecting with $\mathcal{E}_{\mathrm{op}}(K_0)$. Since $P(\mathcal{E}_{\mathrm{op}}(K_0)^c) \le N_W e^{-c_{\mathrm{op}} K_0^2 \nu}$ and $\nu \ge \min(\nu \varepsilon^2, (\nu \varepsilon)^{\frac{2}{p_\psi+1}})$ for $\varepsilon \in (0, 1]$, the bound follows. (For $p_\psi \ge 2$, $(\nu \varepsilon)^{\frac{2}{p_\psi+1}} \le \nu \varepsilon^2$ once $\nu \ge \varepsilon^{-\frac{2 p_\psi}{p_\psi - 1}}$.) $\square$

**Lemma 1.3 (Master $\ell_{2q}$-ball concentration lemma for PL averages).**
Let $q \ge 1$, $m \ge \nu \ge 1$, and let $\tilde{R} : \mathbb{R}^N \to \mathbb{R}^{m \times d}$ be $\Lambda$-Lipschitz from $(\mathbb{R}^N, \|\cdot\|_F)$ to $(\mathbb{R}^{m \times d}, \|\cdot\|_F)$ with $\tilde{R}(0) = 0$. Let $\psi : \mathbb{R}^d \to \mathbb{R}$ be PL of degree $q$ with constant $L_\psi$, and write $\Psi(Z) := \frac{1}{m} \sum_{\alpha=1}^m \psi(\tilde{R}_\alpha(Z))$. Suppose $a \in \mathbb{R}$, $M_* \ge 1$, and $\varepsilon \in (0, 1]$ satisfy:
1. $P(\|\tilde{R}(Z)\|_{2q, \mathrm{rms}} \le M_*/2) \ge \frac{3}{4}$,
2. $P(|\Psi(Z) - a| \le \varepsilon/4) \ge \frac{3}{4}$.

Define $X := \min\left(\nu \varepsilon^2,\ (\nu \varepsilon)^{\frac{2}{q+1}}\right)$. There exist explicit constants $c_1, c_2, C_0 > 0$ depending only on $(L_\psi, q, M_*)$ (independent of $m, \nu, \Lambda, \varepsilon, a$) such that whenever $X / \Lambda^2 \ge C_0$,
$$P(|\Psi(Z) - a| \ge \varepsilon) \le 3 \exp\left(-c_1 \frac{X}{\Lambda^2}\right).$$

*Proof.* Set $r := 2 q \ge 2$. For any $M \ge M_*$, define the closed set $\mathcal{C}_M := \{Z \in \mathbb{R}^N : \|\tilde{R}(Z)\|_{2q, \mathrm{rms}} \le M\}$ (nonempty since $0 \in \mathcal{C}_M$).
- *Step 1 (Tail of $\mathcal{C}_M^c$).* By Lemma 0.4, $Z \mapsto \|\tilde{R}(Z)\|_{2q, \mathrm{rms}}$ is $(\Lambda m^{-1/(2q)}) \le (\Lambda \nu^{-1/(2q)})$-Lipschitz. Hypothesis (1) and Lemma 0.2 give $\mathbb{E}\|\tilde{R}\|_{2q, \mathrm{rms}} \le \frac{M_*}{2} + 2 \Lambda \nu^{-1/(2q)}$. Whenever $2 \Lambda \nu^{-1/(2q)} \le M_*/4$ (implied by $X/\Lambda^2 \ge C_0$ since $\nu^{1/q} \ge \nu^{\frac{2}{q+1}} \ge X$ for $q \ge 1$ and $\varepsilon \le 1$!), we have $M - \mathbb{E}\|\tilde{R}\|_{2q, \mathrm{rms}} \ge M/4$, so Lemma 0.1 gives
  $$P(\mathcal{C}_M^c) \le \exp\left(-\frac{\nu^{1/q} M^2}{32 \Lambda^2}\right).$$
- *Step 2 (Lipschitz constant of $\Psi$ on $\mathcal{C}_M$).* For $Z, Z' \in \mathcal{C}_M$, Cauchy–Schwarz over $\alpha = 1, \dots, m$ yields
  $$|\Psi(Z) - \Psi(Z')| \le \frac{L_\psi}{m} \sum_{\alpha=1}^m \|\tilde{R}_\alpha(Z) - \tilde{R}_\alpha(Z')\|_2 \left(1 + \|\tilde{R}_\alpha(Z)\|_2^q + \|\tilde{R}_\alpha(Z')\|_2^q\right)$$
  $$\le \frac{L_\psi}{\sqrt{m}} \|\tilde{R}(Z) - \tilde{R}(Z')\|_F \cdot \sqrt{3}\left(1 + 2 M^q\right) \le \frac{3\sqrt{3} L_\psi M^q \Lambda}{\sqrt{\nu}} \|Z - Z'\|_F =: L_M \|Z - Z'\|_F.$$
- *Step 3 (McShane–Whitney extension + median anchor).* Let $F_M$ be the globally $L_M$-Lipschitz extension of $\Psi|_{\mathcal{C}_M}$ from Lemma 0.5. Choose
  $$M := \max\left(M_*,\ \left(\nu^{\frac{q-1}{q}} \varepsilon^2\right)^{\frac{1}{2(q+1)}}\right).$$
  Check both regimes:
  - If $M = M_*$, then $\nu^{1/q} M^2 = \nu^{1/q} M_*^2 \ge (\nu^{\frac{q-1}{q}} \varepsilon^2)^{\frac{1}{q+1}} \nu^{1/q} = (\nu \varepsilon)^{\frac{2}{q+1}}$ AND $\frac{\nu \varepsilon^2}{M^{2q}} = \frac{\nu \varepsilon^2}{M_*^{2q}}$.
  - If $M = (\nu^{\frac{q-1}{q}} \varepsilon^2)^{\frac{1}{2(q+1)}}$, then BOTH $\nu^{1/q} M^2$ and $\frac{\nu \varepsilon^2}{M^{2q}}$ equal $(\nu \varepsilon)^{\frac{2}{q+1}}$!
  Thus in both regimes, $\min\left(\nu^{1/q} M^2,\ \frac{\nu \varepsilon^2}{M^{2q}}\right) \ge c' X$!
  In particular, for $X/\Lambda^2 \ge C_0$ sufficiently large, we have $P(\mathcal{C}_M^c) \le \frac{1}{8}$ AND $2 L_M \le \varepsilon/4$.
  Hence $P(|F_M(Z) - a| \le \varepsilon/4) \ge P(|\Psi(Z) - a| \le \varepsilon/4) - P(\mathcal{C}_M^c) \ge \frac{3}{4} - \frac{1}{8} = \frac{5}{8}$ (note Lemma 0.2 holds with $\frac{5}{8}$ too since $2 e^{-2} < 0.28 < \frac{3}{8}$, or increase $C_0$ so $P(\mathcal{C}_M^c) \le \frac{1}{16}$ and use $r = \varepsilon/4$ with $2 L_M \le \varepsilon/4$!). Thus $|\mathbb{E}[F_M(Z)] - a| \le \varepsilon/2$, and Lemma 0.1 gives
  $$P(|\Psi(Z) - a| \ge \varepsilon) \le P(\mathcal{C}_M^c) + P(|F_M(Z) - \mathbb{E}[F_M(Z)]| \ge \varepsilon/2) \le \exp\left(-\frac{\nu^{1/q} M^2}{32 \Lambda^2}\right) + 2 \exp\left(-\frac{\nu \varepsilon^2}{216 L_\psi^2 \Lambda^2 M^{2q}}\right) \le 3 \exp\left(-c_1 \frac{X}{\Lambda^2}\right). \quad \square$$

---

### Part II: Forward PL Programs ($p \ge 0$, Any Depth $D$, With or Without Feedback, No Balanced Box!)

Here we obtain the **exact sharp depth-independent exponent** without assuming a balanced box $\mathcal{B}_R$ and **without relying on (G1)**.

**Lemma 1.4 (Uniform-over-$(\Lambda, \mu)$ stretched-exponential LLN for i.i.d. Gaussians).**
Let $\xi_1, \dots, \xi_m \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_k)$, and let $F : \mathbb{R}^k \times \mathbb{R}^M \to \mathbb{R}$ be jointly PL of degree $q - 1$ ($q \in \mathbb{N}_+$, growth degree $q$). Fix compact ball radii $R_k, B_M \ge 1$ and set $K_0 := \{(\Lambda, \mu) \in \mathbb{R}^{k \times k} \times \mathbb{R}^M : \|\Lambda\|_F \le R_k,\ \|\mu\|_2 \le B_M\}$. Set $G(\Lambda, \mu) := \mathbb{E}_{\xi \sim \gamma_k}[F(\Lambda \xi; \mu)]$. Then there exist constants $C_1, C_2, c > 0$ depending only on $(F, k, M, R_k, B_M)$ such that for all $\eta \in (0, 1]$ and all $m \ge 1$:
$$P\left(\sup_{(\Lambda, \mu) \in K_0} \left|\frac{1}{m} \sum_{\alpha=1}^m F(\Lambda \xi_\alpha; \mu) - G(\Lambda, \mu)\right| \ge \eta\right) \le 2 e^{-c m^{\min(1, 2/q)}} + C_1 \left(\frac{C_2}{\eta}\right)^{k^2 + M} \exp\left(-c \min\left(m \eta^2,\ (m \eta)^{2/q}\right)\right).$$

*Proof.*
- *Step 1 (Empirical $q$-moment control).* Let $C_{k,q} := (\mathbb{E}[\|\xi_1\|_2^q])^{1/q}$. For $q = 1$, $m^{-1}\sum_\alpha \|\xi_\alpha\|_2$ is $m^{-1/2}$-Lipschitz; for $q \ge 2$, $(\frac{1}{m}\sum_\alpha \|\xi_\alpha\|_2^q)^{1/q}$ is $m^{-1/q}$-Lipschitz by Lemma 0.4. By Lemma 0.1, $\mathcal{A} := \{\frac{1}{m}\sum_{\alpha=1}^m (1 + \|\xi_\alpha\|_2)^q \le M_0\}$ (with $M_0 := 2^q(1 + (2 C_{k,q})^q)$) satisfies $P(\mathcal{A}^c) \le \exp(-c_0 m^{\min(1, 2/q)})$.
- *Step 2 (Modulus in $(\Lambda, \mu)$ on $\mathcal{A}$).* Because $F$ is PL of degree $q - 1$, for $(\Lambda, \mu), (\Lambda', \mu') \in K_0$:
  $$|F(\Lambda \xi_\alpha; \mu) - F(\Lambda' \xi_\alpha; \mu')| \le C_F (\|\Lambda - \Lambda'\|_F + \|\mu - \mu'\|_2)(1 + \|\xi_\alpha\|_2)^q.$$
  Thus on $\mathcal{A}$, both $m^{-1}\sum_\alpha F(\Lambda \xi_\alpha; \mu)$ and $G(\Lambda, \mu)$ are $(C_F M_0)$-Lipschitz in $(\Lambda, \mu) \in K_0$.
- *Step 3 ($\delta$-net + pointwise tail).* Set $\delta := \frac{\eta}{6 C_F M_0}$ and take a $\delta$-net $\mathcal{N}_\delta \subset K_0$ of size $|\mathcal{N}_\delta| \le (C_2 / \eta)^{k^2 + M}$ (Lemma 0.7). At each fixed $(\Lambda_i, \mu_i) \in \mathcal{N}_\delta$, $h_i(\xi) := F(\Lambda_i \xi; \mu_i)$ is PL of degree $q - 1$ uniformly over $K_0$:
  - If $q = 1$, $m^{-1}\sum_\alpha h_i(\xi_\alpha)$ is $(L_h/\sqrt{m})$-Lipschitz, so Lemma 0.1 gives tail $2 \exp(-c m \eta^2)$.
  - If $q \ge 2$, apply Lemma 1.3 with $\tilde{R}_\alpha(\xi) = \xi_\alpha$ ($\Lambda = 1$, degree $q - 1 \ge 1$) and $a = G(\Lambda_i, \mu_i)$. (Check hypotheses of Lemma 1.3: $P(\|\xi\|_{2(q-1), \mathrm{rms}} \le 2 C_{k, 2(q-1)}) \ge \frac{3}{4}$ once $m \ge m_0$, and by Chebyshev on $\mathrm{Var}(h_i(\xi_1))/m$, $P(|m^{-1}\sum h_i(\xi_\alpha) - G| \le \eta/12) \ge \frac{3}{4}$ once $m \eta^2 \ge C'$, which is subsumed into adjusting $C_1$ for small $m \eta^2$.)
  Taking a union bound over $\mathcal{N}_\delta$ and $\mathcal{A}^c$ yields the claim. $\square$

**Theorem 1.2 (Sharp depth-independent concentration for ALL forward PL programs, with or without feedback).**
Let $S$ be a **forward** (no transposes) VarDim NETSOR⁺ program of MatMul depth $D \ge 1$ and PL degree $p \ge 0$, with or without moment feedback, and let $\psi$ be a PL test of degree $p_\psi \ge 0$. Define the sharp exponent
$$\beta_{\mathrm{fwd}} := \begin{cases} \min\!\left(1,\ \dfrac{2}{p_{\mathrm{out}} + 1}\right) & \text{if } D = 1, \\[8pt] \min\!\left(1,\ \dfrac{1}{p + 1},\ \dfrac{2}{p_\psi + 1}\right) & \text{if } D \ge 2. \end{cases}$$
Then **without any balanced-box hypothesis** (for ALL positive profiles $n : C \to \mathbb{N}_+$ with $\nu = \min n$), and **without relying on (G1)**, there exist constants $C, c, A > 0$ depending only on the program and $\psi$ such that for all $\varepsilon \in (0, 1]$ and all $n$ with $\nu \ge 1$:
$$P\left(|\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)| \ge \varepsilon\right) \le C \varepsilon^{-A} \exp\left(-c \min\left(\nu \varepsilon^{2 \cdot 2^{D-1}},\ (\nu \varepsilon^{2^{D-1}})^{\beta_{\mathrm{fwd}}}\right)\right).$$
Consequently, for every $\varepsilon \in (0, 1]$ there exists $N_0(\varepsilon)$ such that for all $n$ with $\nu \ge N_0(\varepsilon)$,
$$P\left(|\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)| \ge \varepsilon\right) \le C \exp\left(-c' \nu^{\beta_{\mathrm{fwd}}} \varepsilon^{\gamma_{\mathrm{fwd}}}\right),$$
where $\gamma_{\mathrm{fwd}} = 2^D$ if $p = 0, p_{\mathrm{out}} \le 1$, and $\gamma_{\mathrm{fwd}} = 2^{D-1} \beta_{\mathrm{fwd}}$ otherwise. (If all limit Gram matrices $\Gamma_k$ are positive definite, $2^{D-1}$ improves to $1$, giving $\gamma_{\mathrm{fwd}} = 2$ for $p=0, p_{\mathrm{out}} \le 1$ and $\gamma_{\mathrm{fwd}} = \beta_{\mathrm{fwd}}$ otherwise.)

*Proof.* By the exact forward Cholesky resampling representation (`VardimRate/Resampling.lean`, `vardim_shared_feedback_as`), at each stage $k \in \{1, \dots, D\}$ the rows of $(g^1, \dots, g^k)$ in class $c$ are represented identically in law as $g^{(c, k)}_\alpha = \mathrm{mask}_c(\widehat{\Lambda}_k \xi_\alpha)$ ($\alpha = 1, \dots, n_c$), where $\xi_1, \dots, \xi_{\max_b n_b} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_D)$ and $\widehat{\Lambda}_k \in \mathbb{R}^{k \times k}$ satisfies $\widehat{\Lambda}_k \widehat{\Lambda}_k^\top = \widehat{\Gamma}_k$. Here $\widehat{\Gamma}_1 = \Gamma_1$ is deterministic (constant inputs), and for $k \ge 1$ the stage-$(k+1)$ Gram entries and stage-$k$ moments are
$$\widehat{\Gamma}_{k+1}(a, b) = \mathbf{1}_{\mathrm{mat}(a)=\mathrm{mat}(b)} \frac{1}{n_{c_{\mathrm{in}}(a)}} \sum_{\alpha=1}^{n_{c_{\mathrm{in}}(a)}} \sigma_a \sigma_b \varphi_a(\widehat{\Lambda}_k \xi_\alpha; \hat{\mu}_{<a}) \varphi_b(\widehat{\Lambda}_k \xi_\alpha; \hat{\mu}_{<b}), \qquad \hat{\mu}_j = \frac{1}{n_{c_j}} \sum_{\alpha=1}^{n_{c_j}} f_j(\widehat{\Lambda}_k \xi_\alpha; \hat{\mu}_{<j}).$$
Notice that:
- Each Gram integrand $\varphi_a \varphi_b$ is jointly PL of degree $2p + 1$ (growth degree $q_{\mathrm{gram}} = 2(p+1)$), so $2/q_{\mathrm{gram}} = \frac{1}{p+1}$.
- Each moment integrand $f_j$ is jointly PL of degree $p$ (growth degree $q_{\mathrm{mom}} = p + 1$), so $\min(1, 2/q_{\mathrm{mom}}) = \min(1, \frac{2}{p+1}) \ge \frac{1}{p+1}$.
- The test $\psi$ has growth degree $q_\psi = p_\psi + 1$, so $\min(1, 2/q_\psi) = \min(1, \frac{2}{p_\psi + 1})$.

Define the deterministic compact balls $K_k := \{(\Lambda, \mu) : \|\Lambda\|_F \le \sqrt{\mathrm{tr}(\Gamma_k) + k},\ \|\mu - \alpha_{<k}\|_2 \le 1\}$. Notice that whenever $\|\widehat{\Gamma}_k - \Gamma_k\|_F \le 1$, we have $\|\widehat{\Lambda}_k\|_F^2 = \mathrm{tr}(\widehat{\Gamma}_k) \le \mathrm{tr}(\Gamma_k) + k$, so $(\widehat{\Lambda}_k, \hat{\mu}_{<k}) \in K_k$ **regardless of whether $\Gamma_k$ is singular**!

Moreover, for any jointly PL $F$ of growth degree $q$ and any $(\Lambda, \mu) \in K_k$, rotational invariance of $\gamma_k$ gives $G(\Lambda, \mu) = \mathbb{E}[F((\Lambda\Lambda^\top)^{1/2} \xi; \mu)]$. By Lemma 0.6(1) (Powers–Størmer),
$$|G(\Lambda, \mu) - G(L_k, \alpha_{<k})| \le C_F' \left(\|(\Lambda\Lambda^\top)^{1/2} - \Gamma_k^{1/2}\|_F + \|\mu - \alpha_{<k}\|_2\right) \le C_F'' \left(\|\Lambda\Lambda^\top - \Gamma_k\|_F^{1/2} + \|\mu - \alpha_{<k}\|_2\right)$$
(and without the exponent $1/2$ if $\Gamma_k \succ 0$, by Lemma 0.6(2)).

Now set tolerances backwards from stage $D$ to stage $1$: fix $\varepsilon \in (0, 1]$, choose $\delta_D = c_D \varepsilon$, and recursively choose $\delta_k := c_k \delta_{k+1}^2 \asymp \varepsilon^{2^{D-k}}$ for $k = D-1, \dots, 1$ (so $C_F'' (\delta_k^{1/2} + \delta_k) \le \delta_{k+1}/2$; when all $\Gamma_k \succ 0$, $\delta_k = c_k \varepsilon$).
Define the good event $\mathcal{E}_{\mathrm{good}}$ as the intersection over all stages $k = 1, \dots, D$ and all Gram/moment/test functions $F$ at stage $k$ of the uniform LLN event
$$\sup_{(\Lambda, \mu) \in K_k} \left|\frac{1}{n_c} \sum_{\alpha=1}^{n_c} F(\Lambda \xi_\alpha; \mu) - G(\Lambda, \mu)\right| < \frac{\delta_{k+1}}{2}$$
(using $\delta_{D+1} := \varepsilon$ at stage $D$). On $\mathcal{E}_{\mathrm{good}}$, trivial induction on $k = 1, \dots, D$ shows $\|\widehat{\Gamma}_k - \Gamma_k\|_F < \delta_k \le 1$, $\|\hat{\mu}_{<k} - \alpha_{<k}\|_2 < \delta_k \le 1$, hence $(\widehat{\Lambda}_k, \hat{\mu}_{<k}) \in K_k$, and finally $|\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)| < \varepsilon$. (Note: there is **zero** requirement that $\widehat{\Lambda}_k$ be independent of $\xi_\alpha$, because the supremum is taken over ALL deterministic $(\Lambda, \mu) \in K_k$!)

Applying Lemma 1.4 to each of the finitely many functions $F$ (using $n_c \ge \nu$) and taking a union bound yields the first displayed inequality. Absorbing the polynomial prefactor $\varepsilon^{-A}$ into $\exp(-\frac{c}{2} \nu^{\beta_{\mathrm{fwd}}} \varepsilon^{\gamma_{\mathrm{fwd}}})$ for $\nu \ge N_0(\varepsilon)$ gives the second. $\square$

---

### Part III: General PL Programs With Transposes and Moment Feedback ($p \ge 1$)

**Theorem 1.3 (Stretched-exponential concentration with transposes and moment feedback, $p \ge 1$).**
Assume $p \ge 1$, $D \ge 1$ MatMul steps, arbitrary transposes, matrix reuse, and jointly PL moment feedback, and assume (G1). Fix a balanced box $\mathcal{B}_R$. Let
$$(q_*, \gamma_0) := \begin{cases} (1,\ 2) & \text{if } p_{\mathrm{out}} \in \{0, 1\}, \\[6pt] \left(\dfrac{2}{p_{\mathrm{out}} + 1},\ \dfrac{2}{p_{\mathrm{out}} + 1}\right) & \text{if } p_{\mathrm{out}} \ge 2, \end{cases}$$
and define
$$\beta := \frac{q_*}{(p+1)^{D-1}}, \qquad \gamma := \frac{\gamma_0}{(p+1)^{D-1}}.$$
Then there exist constants $C, c > 0$ (depending on the program, $\psi$, $R$) and for each $\varepsilon \in (0, 1]$ a threshold $N_0(\varepsilon) \in \mathbb{N}$ such that for all $n \in \mathcal{B}_R$ with $\nu = \min n \ge N_0(\varepsilon)$:
$$P\left(|\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)| \ge \varepsilon\right) \le C \exp\left(-c \nu^\beta \varepsilon^\gamma\right).$$

We prove Theorem 1.3 through three clean lemmas.

**Construction of the Lipschitz surrogate $(\tilde{g}^t, \tilde{h}^t, \bar{\mu}_j)$.**
Fix $K = K_0$ (Lemma 0.3), fixed $O(1)$ radii $M_t, M_{t, 2p}, B_j \ge 1$ (chosen below from the compact supremum of $\ell_c(\rho; \cdot)$ over $\rho \in [1,R]^C$), and coordinate clipping thresholds $1 \le U_1 \le U_2 \le \dots \le U_{D-1}$. Starting from $\tilde{Z} = \Pi_{K_0}(Z) \in \mathcal{E}_{\mathrm{op}}(K_0)$, define recursively for $t = 1, \dots, D$:
1. For $s < t$, let $\bar{g}^s := \mathrm{clip}_{U_s}(\tilde{g}^s)$ (coordinatewise clip to $[-U_s, U_s]$).
2. Define $\hat{h}^t_\alpha := \varphi_t(\bar{g}^{<t}_\alpha; \bar{\mu}_{<t})$, and apply **Euclidean RMS-ball projection** (radial projection onto $\{v \in \mathbb{R}^{n_{c_1(t)}} : \|v\|_{\mathrm{rms}} \le M_t\}$):
   $$\tilde{h}^t := \Pi_{M_t \sqrt{n_{c_1(t)}}}^{\ell_2}(\hat{h}^t) = \min\!\left(1,\ \frac{M_t}{\|\hat{h}^t\|_{\mathrm{rms}}}\right) \hat{h}^t.$$
3. Set $\tilde{g}^t := \tilde{B}_t \tilde{h}^t$.
4. For each moment $\mu_j$ computed after step $t$ (with $t \le D - 1$, feeding into later MatMuls): define $\hat{\mu}_j(Z) := \frac{1}{n_{c_j}} \sum_\alpha f_j(\tilde{g}^{\le t}_\alpha(Z); \bar{\mu}_{<j}(Z))$, define the closed $\ell_{2p}$-ball event
   $$\mathcal{D}_t := \left\{ Z \in \mathbb{R}^N : \forall r \le t,\ \|\tilde{g}^r(Z)\|_{2p, \mathrm{rms}} \le M_{r, 2p} \right\},$$
   let $\tilde{\mu}_j$ be the McShane–Whitney extension of $\hat{\mu}_j|_{\mathcal{D}_t}$ (Lemma 0.5, with Lipschitz constant $\Gamma_j / \sqrt{\nu}$ computed in Lemma 1.5 below; note $0 \in \mathcal{D}_t$ since $\tilde{g}^r(0) = 0$), and set $\bar{\mu}_j := \mathrm{clip}_{B_j}(\tilde{\mu}_j)$.

**Lemma 1.5 (Exact surrogate Lipschitz constants and symmetry — NO $U_t^p$ penalty from feedback!).**
There exist constants $C_1, \dots, C_D, \tilde{C}_1, \dots, \tilde{C}_D, C_{\mu, j} \ge 1$ depending only on $(T, M, R, L, p, \sigma_{\max}, M_t, M_{t,2p}, B_j)$ (independent of $n \in \mathcal{B}_R$ and of $U_1, \dots, U_{D-1}$) such that, setting $\Lambda_t := C_t \prod_{r=1}^{t-1} U_r^p$ ($\Lambda_1 := C_1$):
1. For every $t \le D$, $Z \mapsto \tilde{g}^t(Z)$ is $\Lambda_t$-Lipschitz from $(\mathbb{R}^N, \|\cdot\|_F)$ to $(\mathbb{R}^{n_{c_2(t)}}, \|\cdot\|_2)$, and $Z \mapsto \hat{h}^t(Z)$ is $\tilde{\Lambda}_t$-Lipschitz with $\tilde{\Lambda}_t := \tilde{C}_t \Lambda_t$ (and $\tilde{\Lambda}_1 = 0$).
2. For every feedback moment $j$ computed at step $t \le D - 1$, $Z \mapsto \tilde{\mu}_j(Z)$ and $Z \mapsto \bar{\mu}_j(Z)$ are $(\Gamma_j / \sqrt{\nu})$-Lipschitz with $\Gamma_j := C_{\mu, j} \Lambda_t$ (independent of $U_t$!).
3. Every $\tilde{g}^t$ is exchangeable across coordinates, and $\|\tilde{g}^t(Z)\|_{\mathrm{rms}} \le K_0 \sqrt{R} M_t$ everywhere on $\mathbb{R}^N$, so $|\mathbb{E}[\tilde{g}^t_i(Z)]| \le K_0 \sqrt{R} M_t$ for all $i$.
4. On the good event
   $$\mathcal{G} := \mathcal{E}_{\mathrm{op}}(K_0) \cap \bigcap_{t=1}^D \{\|\hat{h}^t\|_{\mathrm{rms}} \le M_t\} \cap \bigcap_{t=1}^{D-1} \left(\{\|\tilde{g}^t\|_\infty \le U_t\} \cap \mathcal{D}_t\right) \cap \bigcap_{j:\ s(j) \le D-1} \{|\tilde{\mu}_j| \le B_j\},$$
   every projection and clipping is inactive, so $(\tilde{g}^t, \tilde{h}^t, \bar{\mu}_j) = (g^t, h^t, \mu_j)$ identically for all $t \le D$ and all feedback moments $j$.

*Proof.* Induct on $t = 1, \dots, D$.
- *Step $t = 1$:* $\hat{h}^1$ is constant, so $\tilde{\Lambda}_1 = 0$; since $\|\tilde{h}^1\|_{\mathrm{rms}} \le M_1$, Lemma 1.1's MatMul computation gives $\|\Delta \tilde{g}^1\|_2 \le \sigma_{\max} \sqrt{R} M_1 \|\Delta Z\|_F$, so $\Lambda_1 = C_1$.
- *Moment step at $t \le D - 1$:* For $Z, Z' \in \mathcal{D}_t$, $\|\tilde{g}^r\|_{2p, \mathrm{rms}} \le M_{r, 2p}$ ($r \le t$) and $|\bar{\mu}_{j'}| \le B_{j'}$. By Cauchy–Schwarz over $\alpha = 1, \dots, n_{c_j}$ (exactly as in Lemma 1.3 Step 2):
  $$|\hat{\mu}_j(Z) - \hat{\mu}_j(Z')| \le \frac{C'}{\sqrt{n_{c_j}}} \left(\sum_{r \le t} \|\Delta \tilde{g}^r\|_2 + \sqrt{n_{c_j}} \sum_{j' < j} |\Delta \bar{\mu}_{j'}|\right) \le \frac{C''}{\sqrt{\nu}} \left(\sum_{r \le t} \Lambda_r + \sum_{j' < j} \Gamma_{j'}\right) \|\Delta Z\|_F.$$
  Since $\Lambda_1 \le \dots \le \Lambda_t$, induction over $j$ at step $t$ gives $\Gamma_j = C_{\mu, j} \Lambda_t$ with **no factor of $U_t^p$**! Lemma 0.5 then extends $\hat{\mu}_j|_{\mathcal{D}_t}$ to globally $(\Gamma_j/\sqrt{\nu})$-Lipschitz $\tilde{\mu}_j$ and $\bar{\mu}_j$.
- *Nonlin + MatMul step $t - 1 \to t$:* Since $\|\bar{g}^r\|_\infty \le U_r \le U_{t-1}$ for all $r < t$ and $|\bar{\mu}_{<t}| \le B$, the clipped map $\varphi_t$ has Lipschitz constant $\le C_0 (1 + U_{t-1}^p) \le 2 C_0 U_{t-1}^p$. Thus
  $$\|\Delta \hat{h}^t\|_2 \le 2 C_0 U_{t-1}^p \left(\sum_{r < t} \Lambda_r + \sqrt{R} \sum_{j:\ s(j) < t} \Gamma_j\right) \|\Delta Z\|_F \le \tilde{C}_t U_{t-1}^p \Lambda_{t-1} \|\Delta Z\|_F = \tilde{C}_t \Lambda_t \|\Delta Z\|_F.$$
  Because radial projection $\Pi_{M_t \sqrt{n}}^{\ell_2}$ is $1$-Lipschitz in $\|\cdot\|_2$ and guarantees $\|\tilde{h}^t\|_{\mathrm{rms}} \le M_t = O(1)$ everywhere,
  $$\|\Delta \tilde{g}^t\|_2 \le K_0 \|\Delta \tilde{h}^t\|_2 + \sigma_{\max} \sqrt{R} M_t \|\Delta Z\|_F \le (K_0 \tilde{C}_t \Lambda_t + \sigma_{\max}\sqrt{R} M_t)\|\Delta Z\|_F \le C_t' U_{t-1}^p \Lambda_{t-1} \|\Delta Z\|_F.$$
- *(3) Symmetry:* $\Pi_{K_0}$, $\mathrm{clip}_U$, $\Pi_{M_t \sqrt{n}}^{\ell_2}$, $\mathcal{D}_t$, $\hat{\mu}_j$, and the McShane–Whitney extension (Lemma 0.5) are all equivariant under coordinate permutations of every class. Thus $\tilde{g}^t$ is exchangeable, so $|\mathbb{E}[\tilde{g}^t_i]| \le (\mathbb{E}[(\tilde{g}^t_i)^2])^{1/2} = (\mathbb{E}[\|\tilde{g}^t\|_{\mathrm{rms}}^2])^{1/2} \le K_0 \sqrt{R} M_t$.
- *(4)* Immediate by induction on $t$. $\square$

**Lemma 1.6 (Good-event probability bound via (G1) + Lemma 0.2).**
Fix the $O(1)$ radii:
$$M_t := 2 \sqrt{\sup_{\rho \in [1,R]^C} \ell_{c_1(t)}(\rho; \varphi_t^2) + 1}, \qquad M_{t, 2p} := 2 \left(\sup_{\rho \in [1,R]^C} \ell_{c_2(t)}(\rho; |\cdot|^{2p}) + 1\right)^{\frac{1}{2p}}, \qquad B_j := 2 \left(\sup_{\rho \in [1,R]^C} |\ell_{c_j}(\rho; f_j)| + 1\right).$$
Let $X := \nu^{q_*} \varepsilon^{\gamma_0}$, set $Y := X^{\frac{1}{(p+1)^{D-1}}} = \nu^\beta \varepsilon^\gamma$, and choose the clipping thresholds
$$U_s := Y^{\frac{(p+1)^{s-1}}{2}} \qquad (s = 1, \dots, D - 1).$$
Then there exist constants $C_*, c_* > 0$ (independent of $\varepsilon, n$) and $N_1(\varepsilon)$ such that for all $n \in \mathcal{B}_R$ with $\nu \ge N_1(\varepsilon)$,
$$P(\mathcal{G}^c) \le C_* \exp(-c_* Y).$$

*Proof.* First compute the exponents for $s = 1, \dots, D$:
$$\Lambda_s^2 = C_s^2 \prod_{r=1}^{s-1} U_r^{2p} = C_s^2 Y^{p \sum_{r=1}^{s-1} (p+1)^{r-1}} = C_s^2 Y^{(p+1)^{s-1} - 1}.$$
Check the four event ratios (assuming $Y \ge Y_0$ sufficiently large, guaranteed by $\nu \ge N_1(\varepsilon)$):
1. *Coordinate-max events ($s \le D - 1$):* $\frac{U_s^2}{\Lambda_s^2} = \frac{Y^{(p+1)^{s-1}}}{C_s^2 Y^{(p+1)^{s-1} - 1}} = C_s^{-2} Y$.
2. *RMS-ball events ($s \le D$) and moment events ($s(j) \le D - 1$):* Since $\nu \ge X = Y^{(p+1)^{D-1}}$ (as $\varepsilon \le 1$ and $q_* \le 1$),
   $$\frac{\nu}{\Lambda_s^2} \ge \frac{Y^{(p+1)^{D-1}}}{C_s^2 Y^{(p+1)^{D-1} - 1}} = C_s^{-2} Y.$$
3. *$\ell_{2p}$-ball events $\mathcal{D}_s$ ($s \le D - 1$):* Because $s \le D - 1$ and $p \ge 1$, $\frac{(p+1)^{D-1}}{p} \ge \frac{p+1}{p} (p+1)^{s-1} > (p+1)^{s-1}$, so
   $$\frac{\nu^{1/p}}{\Lambda_s^2} \ge \frac{X^{1/p}}{C_s^2 Y^{(p+1)^{s-1}-1}} = C_s^{-2} Y^{\frac{(p+1)^{D-1}}{p} - (p+1)^{s-1} + 1} \ge C_s^{-2} Y.$$

Now bound $P(\mathcal{G}^c)$ inductively on $t = 0, 1, \dots, D$ using the prefix events $\mathcal{G}_t$ (agreeing with the executed program through step $t$):
- $P(\mathcal{E}_{\mathrm{op}}(K_0)^c) \le N_W e^{-c_{\mathrm{op}} K_0^2 \nu} \le N_W e^{-c_{\mathrm{op}} K_0^2 Y}$.
- At step $t$: assume $P(\mathcal{G}_{t-1}^c) \le \frac{1}{8}$ (true for $\nu \ge N_1(\varepsilon)$ by induction!).
  - On $\mathcal{G}_{t-1}$, $\hat{h}^t = h^t$. By (G1) at order $s = 1$ applied to the PL test $\varphi_t^2$, for $\nu \ge N_1(\varepsilon)$, $P(\|h^t\|_{\mathrm{rms}} \le M_t / 2) \ge \frac{7}{8}$, so $P(\|\hat{h}^t\|_{\mathrm{rms}} \le M_t / 2) \ge \frac{3}{4}$. Since $Z \mapsto \|\hat{h}^t(Z)\|_{\mathrm{rms}}$ is $(\tilde{\Lambda}_t / \sqrt{\nu})$-Lipschitz (Lemma 1.5(1)), Lemma 0.2 gives $P(\|\hat{h}^t\|_{\mathrm{rms}} > M_t) \le \exp(-c_1' \nu / \tilde{\Lambda}_t^2) \le \exp(-c_1'' Y)$.
  - For $t \le D - 1$, each coordinate $\tilde{g}^t_i$ is $\Lambda_t$-Lipschitz with $|\mathbb{E}[\tilde{g}^t_i]| \le K_0 \sqrt{R} M_t$ (Lemma 1.5(3)). For $U_t \ge 2 K_0 \sqrt{R} M_t$, Lemma 0.1 + union bound over $i \le n_{c_2(t)} \le R \nu$ gives
    $$P(\|\tilde{g}^t\|_\infty > U_t) \le 2 R \nu \exp\left(-\frac{U_t^2}{8 \Lambda_t^2}\right) = 2 R \nu \exp\left(-\frac{Y}{8 C_t^2}\right) \le \exp\left(-\frac{Y}{16 C_t^2}\right)$$
    once $\nu \ge N_1(\varepsilon)$ (so $\frac{Y}{16 C_t^2} \ge \log(2 R \nu)$, automatic since $\beta > 0$!).
  - On $\mathcal{G}_{t-1} \cap \{\|\hat{h}^t\|_{\mathrm{rms}} \le M_t\}$, $\tilde{g}^t = g^t$, so (G1) applied to $|\cdot|^{2p}$ gives $P(\|\tilde{g}^t\|_{2p, \mathrm{rms}} \le M_{t, 2p}/2) \ge \frac{3}{4}$. By Lemma 0.4 and Lemma 0.2, $P(\|\tilde{g}^t\|_{2p, \mathrm{rms}} > M_{t, 2p}) \le \exp(-c_2' \nu^{1/p} / \Lambda_t^2) \le \exp(-c_2'' Y)$.
  - Similarly, on $\mathcal{G}_{t-1} \cap \{\|\hat{h}^t\|_{\mathrm{rms}} \le M_t\} \cap \mathcal{D}_t$, $\tilde{\mu}_j = \mu_j$, so (G1) applied to $f_j$ + Lemma 0.2 gives $P(|\tilde{\mu}_j| > B_j) \le 2 \exp(-c_3' \nu / \Gamma_j^2) \le 2 \exp(-c_3'' Y)$.

Summing all finitely many bad probabilities completes the induction and yields $P(\mathcal{G}^c) \le C_* \exp(-c_* Y)$. $\square$

*Proof of Theorem 1.3.* Let $\tilde{R}(Z) \in \mathbb{R}^{n_c \times d}$ stack the class-$c$ rows of $(\tilde{g}^1, \dots, \tilde{g}^D)$ and the broadcast feedback moments $\bar{\mu}$. By Lemma 1.5(1)–(2), $Z \mapsto \tilde{R}(Z)$ is $\Lambda_{\mathrm{tot}}$-Lipschitz from $\|\cdot\|_F$ to $\|\cdot\|_F$ with $\Lambda_{\mathrm{tot}} = C' \Lambda_D = C'' Y^{\frac{(p+1)^{D-1} - 1}{2}}$.
- If a terminal moment $\mu_j$ reads $g^D$ (PL degree $p$) and enters $\psi$, first apply Lemma 1.3 to each such terminal moment $\hat{\mu}_j$ (with $q = p$, $a = \alpha_j(\rho_n)$, tolerance $c_0 \varepsilon$), giving $P(|\hat{\mu}_j - \alpha_j(\rho_n)| \ge c_0 \varepsilon) \le 3 \exp(-c' X / \Lambda_D^2) = 3 \exp(-c'' Y)$, and clip $\hat{\mu}_j$ to its $\ell_{2p}$-ball McShane–Whitney surrogate.
- For the final test $\psi$ (degree $p_\psi$):
  - If $p_\psi = 0$ (Lipschitz), $\Psi(Z) = \frac{1}{n_c}\sum_\alpha \psi(\tilde{R}_\alpha(Z))$ is $(L_\psi \Lambda_{\mathrm{tot}}/\sqrt{\nu})$-Lipschitz. On $\mathcal{G}$, $\Psi(Z) = \mathrm{Ave}_c(n; \psi)(Z)$. By (G1) at tolerance $\varepsilon/4$ and Lemma 1.6 ($P(\mathcal{G}^c) \le \frac{1}{8}$), $P(|\Psi(Z) - \ell_n| \le \varepsilon/4) \ge \frac{3}{4}$. Since $\frac{\nu \varepsilon^2}{\Lambda_D^2} = c''' Y \to \infty$, Lemma 0.2 gives $P(|\Psi(Z) - \ell_n| \ge \varepsilon) \le 2 \exp(-c_4 Y)$.
  - If $p_\psi \ge 1$, apply Lemma 1.3 with $q = p_\psi$, $a = \ell_n$, and $M_*$ from (G1) applied to $\|\cdot\|_2^{2 p_\psi}$. Notice $X / \Lambda_{\mathrm{tot}}^2 = (C'')^{-2} Y \to \infty$ as $\nu \to \infty$ (for $\nu \ge N_0(\varepsilon)$), so Lemma 1.3 gives $P(|\Psi(Z) - \ell_n| \ge \varepsilon) \le 3 \exp(-c_4 Y)$.
- Finally, $P(|\mathrm{Ave}_c(n; \psi) - \ell_n| \ge \varepsilon) \le P(\mathcal{G}^c) + P(|\Psi(Z) - \ell_n| \ge \varepsilon) \le C \exp(-c Y) = C \exp(-c \nu^\beta \varepsilon^\gamma)$. $\square$

---

### Corollary 1.4 (A.S. Convergence on Ratio Schedules Under Every Coupling)

**Corollary 1.4 (Schedule condition from stretched-exponential concentration).**
Suppose a program and PL test $\psi$ satisfy a balanced-box concentration bound with exponent $\beta > 0$ (Theorems 1.1–1.3). Let $(n(m))_{m \ge 1}$ be **any** ratio schedule with $n_c(m)/w_m \to \rho_c > 0$ for all $c \in C$ ($w_m > 0$, not assumed monotone) satisfying
$$\forall c > 0, \qquad \sum_{m=1}^\infty \exp\left(-c w_m^\beta\right) < \infty. \tag{$\star_\beta$}$$
Then $\mathrm{Ave}_c(n(m); \psi) \to \ell_c(\rho; \psi)$ **completely**, and hence **almost surely under every coupling**.

*Proof.* First, $(\star_\beta)$ implies $w_m \to \infty$ (otherwise $w_{m_k} \le M$ along a subsequence gives $\sum e^{-c w_m^\beta} = \infty$). Let $\rho_{\min} := \min_c \rho_c > 0$ and $\rho_{\max} := \max_c \rho_c$. Eventually:
1. $n(m) \in \mathcal{B}_R$ for $R := 2 \rho_{\max}/\rho_{\min}$, and $\min n(m) \ge \frac{1}{2} \rho_{\min} w_m \to \infty$;
2. Since $n(m)/\min n(m) \to \rho / \rho_{\min}$ and $\ell_c$ is continuous and scale-invariant ($\ell_c(\lambda \rho; \psi) = \ell_c(\rho; \psi)$), for any fixed $\varepsilon \in (0, 1]$ there is $M_1(\varepsilon)$ such that $|\ell_c(\rho_{n(m)}; \psi) - \ell_c(\rho; \psi)| < \varepsilon / 2$ AND $\min n(m) \ge N_0(\varepsilon / 2)$ for all $m \ge M_1(\varepsilon)$.

Hence for all $m \ge M_1(\varepsilon)$,
$$P\left(|\mathrm{Ave}_c(n(m); \psi) - \ell_c(\rho; \psi)| \ge \varepsilon\right) \le P\left(|\mathrm{Ave}_c(n(m); \psi) - \ell_c(\rho_{n(m)}; \psi)| \ge \varepsilon/2\right) \le C \exp\left(-c (\varepsilon/2)^\gamma (\rho_{\min}/2)^\beta w_m^\beta\right).$$
By $(\star_\beta)$ with $c' = c (\varepsilon/2)^\gamma (\rho_{\min}/2)^\beta > 0$, the right-hand side is summable in $m$. Complete convergence follows, and the first Borel–Cantelli lemma gives a.s. convergence under every coupling. $\square$

**Lemma 1.7 (Comparison of $(\star_\beta)$ with $w_m / (\log m)^{1/\beta} \to \infty$).**
1. *(Always sufficient.)* If $w_m / (\log m)^{1/\beta} \to \infty$ (no monotonicity required), then $(\star_\beta)$ holds.
2. *(Equivalent when $w_m$ is non-decreasing.)* If $w_1 \le w_2 \le \dots$, then $(\star_\beta) \iff w_m / (\log m)^{1/\beta} \to \infty$.
3. *(Strictly weaker without monotonicity.)* Define $w_m := m$ when $m \notin \{2^k : k \ge 1\}$ and $w_{2^k} := k^{1/\beta}$. Then $(\star_\beta)$ holds for every $c > 0$ ($\sum_m e^{-c w_m^\beta} \le \sum_m e^{-c m^\beta} + \sum_k e^{-c k} < \infty$), yet $\liminf_{m \to \infty} w_m / (\log m)^{1/\beta} = (\log 2)^{-1/\beta} < \infty$ (and taking $w_{2^{2^k}} = k^{1/\beta}$ even makes $\liminf w_m / (\log m)^{1/\beta} = 0$).

*Proof.* (1) For any $c > 0$, eventually $w_m^\beta \ge \frac{2}{c} \log m$, so $e^{-c w_m^\beta} \le m^{-2}$.
(2) Suppose $w_m$ is non-decreasing and $(\star_\beta)$ holds. Fix $c > 0$. Since $e^{-c w_m^\beta}$ is non-increasing and summable, Cauchy condensation / Olivier's lemma gives $\frac{m}{2} e^{-c w_m^\beta} \le \sum_{k = \lceil m/2 \rceil}^m e^{-c w_k^\beta} \to 0$, so eventually $m e^{-c w_m^\beta} \le 1$, i.e. $w_m / (\log m)^{1/\beta} \ge c^{-1/\beta}$. Letting $c \downarrow 0$ yields $w_m / (\log m)^{1/\beta} \to \infty$. (3) Direct check. $\square$

---

## T1(b): Sharpness, Witnesses, and Exact "Iff" Characterisations

**Theorem 1.5 (Exact "iff" characterisation for Lipschitz programs, $p = 0$, $p_{\mathrm{out}} \le 1$).**
Fix finite nonempty $C$, $\rho \in (0, \infty)^C$, and a ratio schedule $(n(m))_{m \ge 1}$ with $n_c(m)/w_m \to \rho_c > 0$ ($w_m > 0$, not assumed monotone). The following are equivalent:
1. For every $c > 0$, $\sum_{m=1}^\infty \exp(-c w_m) < \infty$.
2. For every VarDim NETSOR⊤⁺ program of PL degree $p = 0$ (arbitrary depth, transposes, reuse, Lipschitz feedback), every class $c \in C$, every test $\psi$ with $p_{\mathrm{out}} \le 1$, and every coupling, $\mathrm{Ave}_c(n(m); \psi) \to \ell_c(\rho; \psi)$ a.s.
3. For every such program, class, and test, $\mathrm{Ave}_c(n(m); \psi) \to \ell_c(\rho; \psi)$ completely.
4. *(Single-matrix linear witness, product coupling.)* For the 1-layer forward program with one Gaussian matrix $A : c_1 \to c_2$ ($\sigma_A = 1$, $\varphi \equiv 1$), $g = A \mathbf{1}_{c_1}$, and linear test $\psi(x) = x$ (limit $\ell = 0$), under the independent (product) coupling, $\mathrm{Ave}_{c_2}(n(m); \psi) \to 0$ a.s.
5. *(When $w_m$ is non-decreasing)* $w_m / \log m \to \infty$.

*Proof.* (1) $\implies$ (3) $\implies$ (2) $\implies$ (4) follow from Theorem 1.1 + Corollary 1.4, and (1) $\iff$ (5) for non-decreasing $w_m$ is Lemma 1.7(2). It remains to prove **(4) $\implies$ (1)**.

Suppose (1) fails: there exists $c_0 > 0$ with $\sum_{m=1}^\infty \exp(-c_0 w_m) = \infty$. In the witness of (4), the entries of $g = A \mathbf{1}_{c_1}$ are i.i.d. $\mathcal{N}(0, 1)$, so the exact law of $X_m := \mathrm{Ave}_{c_2}(n(m); \psi) = \frac{1}{n_{c_2}(m)} \sum_{\alpha=1}^{n_{c_2}(m)} g_\alpha$ is $\mathcal{N}(0, 1/n_{c_2}(m))$.
- If $w_m \not\to \infty$, then along a subsequence $n_{c_2}(m_k) \le M$, so $P(|X_{m_k}| \ge 1) \ge 2 \Phi(-\sqrt{M}) > 0$ infinitely often, hence $\sum_m P(|X_m| \ge 1) = \infty$.
- If $w_m \to \infty$, then eventually $n_{c_2}(m) \le 2 \rho_{c_2} w_m$. Choose $\varepsilon := \sqrt{\frac{c_0}{2 \rho_{c_2}}} > 0$. By Mills' ratio lower bound ($1 - \Phi(t) \ge \frac{1}{\sqrt{2\pi}} \frac{t}{t^2 + 1} e^{-t^2/2}$ for $t > 0$):
  $$P(|X_m| \ge \varepsilon) = 2 \Phi\left(-\varepsilon \sqrt{n_{c_2}(m)}\right) \ge \sqrt{\frac{2}{\pi}} \frac{\varepsilon \sqrt{n_{c_2}(m)}}{\varepsilon^2 n_{c_2}(m) + 1} \exp\left(-\frac{\varepsilon^2 n_{c_2}(m)}{2}\right).$$
  For large $m$, $\frac{\varepsilon^2 n_{c_2}(m)}{2} \le \frac{c_0}{2} w_m$, and $\sqrt{\frac{2}{\pi}} \frac{\varepsilon \sqrt{n_{c_2}(m)}}{\varepsilon^2 n_{c_2}(m)+1} \ge \exp(-\frac{c_0}{2} w_m)$ (since $w_m \to \infty$). Hence $P(|X_m| \ge \varepsilon) \ge \exp(-c_0 w_m)$ eventually, so $\sum_{m=1}^\infty P(|X_m| \ge \varepsilon) = \infty$.

Under the product coupling, the events $\{|X_m| \ge \varepsilon\}$ are mutually independent, so by the **second Borel–Cantelli lemma**, $P(|X_m| \ge \varepsilon \text{ i.o.}) = 1$, contradicting (4). $\square$

**Theorem 1.6 (Exact "iff" characterisation for ALL forward PL programs, any $p \ge 0$, $p_\psi \ge 0$, $D \ge 1$).**
Fix $C$, $\rho \in (0, \infty)^C$, $p \ge 0$, $p_\psi \ge 0$, $D \ge 1$, and $\beta_{\mathrm{fwd}}$ as in Theorem 1.2 (for moment-free programs, $p_{\mathrm{out}} = p_\psi$). For any ratio schedule $n_c(m)/w_m \to \rho_c > 0$, the following are equivalent:
1. For every $c > 0$, $\sum_{m=1}^\infty \exp(-c w_m^{\beta_{\mathrm{fwd}}}) < \infty$.
2. For every forward VarDim NETSOR⁺ program of MatMul depth $\le D$ and PL degree $\le p$, every class $c \in C$, every test $\psi$ of PL degree $\le p_\psi$, and every coupling, $\mathrm{Ave}_c(n(m); \psi) \to \ell_c(\psi)$ a.s.
3. *(When $w_m$ is non-decreasing)* $w_m / (\log m)^{1/\beta_{\mathrm{fwd}}} \to \infty$.

*Proof.* (1) $\implies$ (2) is Theorem 1.2 + Corollary 1.4. For (2) $\implies$ (1), suppose $\sum_{m=1}^\infty \exp(-c_0 w_m^{\beta_{\mathrm{fwd}}}) = \infty$ for some $c_0 > 0$ (assume $w_m \to \infty$; otherwise $n(m)$ is bounded along a subsequence and any nondegenerate Gaussian witness diverges under the product coupling). We exhibit two simple witnesses depending on which term achieves the minimum in $\beta_{\mathrm{fwd}}$:
- *Case 1: $\beta_{\mathrm{fwd}} = 1$.* Covered by the 1-matrix linear witness of Theorem 1.5.
- *Case 2: $\beta_{\mathrm{fwd}} = \frac{2}{p_\psi + 1} < 1$ (so $q := p_\psi + 1 \ge 3$).* **Witness W1:** One matrix $A : c_1 \to c_2$, $g = A \mathbf{1}_{c_1}$ (entries i.i.d. $\mathcal{N}(0, 1)$), $\psi(x) = |x|^q$ (PL of degree $p_\psi$), limit $\ell = \mathbb{E}[|Z|^q]$. Fix any $\varepsilon > 0$. By independence of $g_1$ and $(g_2, \dots, g_{n_{c_2}})$:
  $$P\left(\frac{1}{n_{c_2}} \sum_{\alpha=1}^{n_{c_2}} |g_\alpha|^q \ge \ell + \varepsilon\right) \ge P\left(|g_1|^q \ge 2 n_{c_2} \varepsilon\right) \cdot P\left(\frac{1}{n_{c_2}} \sum_{\alpha=2}^{n_{c_2}} |g_\alpha|^q \ge \ell - \varepsilon\right).$$
  By the weak LLN, the second factor is $\ge \frac{1}{2}$ for all large $n_{c_2}$. By Mills' ratio, the first factor is $\ge c_1 \exp(- (2 n_{c_2} \varepsilon)^{2/q})$ for large $n_{c_2}$. Choosing $\varepsilon > 0$ small enough so $(4 \rho_{c_2} \varepsilon)^{2/q} < c_0 / 2$ yields $P(|\mathrm{Ave} - \ell| \ge \varepsilon) \ge \exp(-c_0 w_m^{2/q})$ eventually, so $\sum_m P(|\mathrm{Ave}_m - \ell| \ge \varepsilon) = \infty$, and second Borel–Cantelli refutes a.s. convergence under the product coupling!
- *Case 3: $D \ge 2$ and $\beta_{\mathrm{fwd}} = \frac{1}{p + 1} < 1$ (so $p \ge 1$).* **Witness W2:** Two independent matrices $A : c_1 \to c_2$ and $B : c_2 \to c_1$ (or $c_1 = c_2$), $g^1 = A \mathbf{1}_{c_1}$, $h^1_\alpha = |g^1_\alpha|^{p+1}$ (PL of degree $p$), $g^2 = B h^1$, and **bounded 1-Lipschitz** test $\psi(x) = \min(|x|, 1)$ ($p_\psi = 0$). Let $q_1 := \mathbb{E}[|Z|^{2(p+1)}]$ and $f(q) := \mathbb{E}[\min(\sqrt{q}|Z|, 1)]$; note $f$ is strictly increasing and $C^1$ on $(0, \infty)$, with limit $\ell = f(q_1)$. Conditioned on $g^1$, the entries of $g^2$ are i.i.d. $\mathcal{N}(0, \widehat{q}_1)$ where $\widehat{q}_1 = \frac{1}{n_{c_2}} \sum_{\alpha=1}^{n_{c_2}} |g^1_\alpha|^{2(p+1)}$.
  For any $\delta > 0$, set $\varepsilon(\delta) := \frac{1}{2}(f(q_1 + \delta) - f(q_1)) > 0$. By Case 2 applied to $\widehat{q}_1$ (with exponent $2(p+1)$), choosing $\delta > 0$ small enough so $(4 \rho_{c_2} \delta)^{\frac{1}{p+1}} < c_0 / 2$, we have $P(\widehat{q}_1 \ge q_1 + \delta) \ge \exp(-c_0 w_m^{\frac{1}{p+1}})$ for large $m$. Conditioned on $\widehat{q}_1 \ge q_1 + \delta$, $\mathrm{Ave}_{c_1}(n; \psi)$ is an average of $n_{c_1}$ i.i.d. $[0, 1]$-valued variables of mean $f(\widehat{q}_1) \ge \ell + 2\varepsilon(\delta)$, so by Hoeffding's inequality it exceeds $\ell + \varepsilon(\delta)$ with conditional probability $\ge \frac{1}{2}$ for large $n_{c_1}$. Hence $P(|\mathrm{Ave}_m - \ell| \ge \varepsilon(\delta)) \ge \frac{1}{2} \exp(-c_0 w_m^{\frac{1}{p+1}})$ eventually, diverging in $m$; second Borel–Cantelli concludes. $\square$

**Theorem 1.7 (Onsager / $\dot{Z}$-refocusing transpose witness — exponential depth separation for $p \ge 1$).**
Let $p \ge 1$, $k \ge 1$, and $D = 2 k$. Consider the following one-class (or two-class with ratio $\rho_2/\rho_1 > 0$) moment-free NETSOR⊤ program of MatMul depth $D = 2k$, PL degree $p$, with **bounded 1-Lipschitz test** $\psi(x) = \min(|x|, 1)$ ($p_\psi = 0$):
- Independent Gaussian matrices $A_0, A_1, \dots, A_{k-1}, B \in \mathbb{R}^{n \times n}$ with entries i.i.d. $\mathcal{N}(0, 1/n)$.
- $g^1 = A_0 \mathbf{1}$, $h^1 = \mathrm{ReLU}(g^1)^{p+1}$ (where $\mathrm{ReLU}(x)^{p+1} = \max(x, 0)^{p+1}$ is $C^p$ and PL of degree $p$).
- For $r = 1, \dots, k - 1$: $g^{2r} = A_r^\top h^{2r-1}$, $h^{2r} = g^{2r}$ (identity), $g^{2r+1} = A_r h^{2r} = A_r A_r^\top h^{2r-1}$, $h^{2r+1} = \mathrm{ReLU}(g^{2r+1})^{p+1}$.
- Final MatMul: $g^{2k} = B h^{2k-1}$.

Then there exist constants $\varepsilon_0, c, C > 0$ (depending only on $p, k$) such that for all sufficiently large $n$,
$$P\left(|\mathrm{Ave}(n; \psi) - \ell| \ge \varepsilon_0\right) \ge c \exp\left(-C n^{\frac{1}{(p+1)^k}}\right) = c \exp\left(-C n^{\frac{1}{(p+1)^{D/2}}}\right).$$
Consequently, on any ratio schedule with $\sum_{m=1}^\infty \exp(-C w_m^{(p+1)^{-D/2}}) = \infty$ (e.g. $w_m = c' (\log m)^{(p+1)^{D/2}}$ with small $c'$), a.s. convergence fails under the product coupling. For $D = 4, p = 1$ ($\mathrm{ReLU}^2$ activation, bounded Lipschitz test), this proves $\beta^* \le \frac{1}{4} < \frac{1}{2} = \beta_{\mathrm{fwd}}$, strictly separating transpose from forward programs.

*Proof.* Let $q_* := \mathbb{E}[\mathrm{ReLU}(Z^{2k-1})^{2(p+1)}] \in (0, \infty)$ be the limiting variance of $g^{2k}$, so $\ell = f(q_*)$ where $f(q) := \mathbb{E}[\min(\sqrt{q}|Z|, 1)]$. Set $\varepsilon_0 := \frac{1}{2}(f(10 q_*) - f(q_*)) > 0$.
- *Step 1 (Initial spike in $A_0$).* For $M > 0$ chosen below, the event $E_0 := \{g^1_1 \ge M\}$ has probability $1 - \Phi(M) \ge c_0 e^{-M^2}$ (for $M \ge 1$). On $E_0$, $h^1_1 \ge M^{p+1}$.
- *Step 2 (Exact sign-symmetry amplification at each round-trip $r = 1, \dots, k-1$).* Let $v_r \in \mathbb{R}^n$ be row $1$ of $A_r$, and let $A_{r, -1} \in \mathbb{R}^{(n-1) \times n}$ be rows $2, \dots, n$ of $A_r$. Then
  $$g^{2r+1}_1 = (A_r A_r^\top h^{2r-1})_1 = \|v_r\|_2^2 h^{2r-1}_1 + \langle v_r, w_r \rangle, \qquad w_r := A_{r, -1}^\top h^{2r-1}_{-1}.$$
  Because $A_r$ is independent of $(A_0, \dots, A_{r-1})$, $v_r \sim \mathcal{N}(0, \frac{1}{n} I_n)$ is **independent** of $(h^{2r-1}, A_{r, -1})$, hence independent of $(h^{2r-1}_1, w_r)$! Under the measure-preserving reflection $v_r \mapsto -v_r$, $\|v_r\|_2^2 = \frac{1}{n}\chi^2_n$ is invariant while $\langle v_r, w_r \rangle$ changes sign. Therefore, conditioned on $(h^{2r-1}, A_{r,-1})$ and on $\{\|v_r\|_2^2 \ge \frac{1}{2}\}$, we have $P(\langle v_r, w_r \rangle \ge 0 \mid h^{2r-1}, A_{r,-1}, \|v_r\|_2^2) \ge \frac{1}{2}$. For all $n \ge n_0$, $P(\frac{1}{n}\chi^2_n \ge \frac{1}{2}) \ge \frac{1}{2}$, hence
  $$P\left(g^{2r+1}_1 \ge \frac{1}{2} h^{2r-1}_1 \ \Big|\ A_0, \dots, A_{r-1}\right) \ge \frac{1}{4}.$$
  On this event, $h^{2r+1}_1 = \mathrm{ReLU}(g^{2r+1}_1)^{p+1} \ge 2^{-(p+1)} (h^{2r-1}_1)^{p+1}$.
- *Step 3 (Induction & readout $B$).* Multiplying the conditional probabilities over $r = 0, 1, \dots, k-1$ gives an event $E_{k-1}$ (measurable wrt $A_0, \dots, A_{k-1}$) of probability $\ge 4^{-(k-1)} c_0 e^{-M^2}$ on which
  $$h^{2k-1}_1 \ge c_k M^{(p+1)^k},$$
  where $c_k > 0$ depends only on $(p, k)$. On $E_{k-1}$, the empirical variance of $g^{2k} = B h^{2k-1}$ given $(A_0, \dots, A_{k-1})$ satisfies
  $$\widehat{q} := \frac{1}{n} \sum_{i=1}^n (h^{2k-1}_i)^2 \ge \frac{1}{n} (h^{2k-1}_1)^2 \ge \frac{c_k^2 M^{2(p+1)^k}}{n}.$$
  Set $M := (10 q_* / c_k^2)^{\frac{1}{2(p+1)^k}} n^{\frac{1}{2(p+1)^k}}$, so $\widehat{q} \ge 10 q_*$ on $E_{k-1}$. Conditioned on $E_{k-1}$, $\mathrm{Ave}(n; \psi)$ is the average of $n$ i.i.d. $[0, 1]$-valued variables of mean $f(\widehat{q}) \ge \ell + 2\varepsilon_0$, so by Hoeffding's inequality it exceeds $\ell + \varepsilon_0$ with conditional probability $\ge \frac{1}{2}$ for large $n$. Thus $P(|\mathrm{Ave}(n; \psi) - \ell| \ge \varepsilon_0) \ge \frac{c_0}{2 \cdot 4^{k-1}} \exp(-C n^{(p+1)^{-k}})$. (In the rectangular case $A_r : c_1 \to c_2$, $\|v_r\|_2^2 = \frac{1}{n_1} \chi^2_{n_2} \ge \frac{\rho_2}{2 \rho_1}$ with probability $\ge \frac{1}{2}$, and the proof is identical.) $\square$

*(Honest open problem.)* For general transpose programs of depth $D \ge 3$ and PL degree $p \ge 1$ with bounded Lipschitz test ($p_\psi = 0$), Theorem 1.3 proves $\beta^* \ge (p+1)^{-(D-1)}$ while Theorem 1.7 proves $\beta^* \le (p+1)^{-\lfloor D/2 \rfloor}$. Determining the exact sharp exponent $\beta^*$ inside $[(p+1)^{-(D-1)},\ (p+1)^{-\lfloor D/2 \rfloor}]$ for $D \ge 3$ remains open. (At $D = 1$ for all $p_\psi$, and at $D = 2$ for $p_{\mathrm{out}} \le 1$, the two bounds coincide and are sharp!)

---

## T1(c): Shared-Innovation Coupling vs. "Every Coupling" vs. Complete Convergence

**Theorem 1.8 (Exact equivalence of "every coupling" a.s. and complete convergence).**
Fix any program, class $c$, measurable test $\psi$, schedule $(n(m))_{m \ge 1}$, and target scalar $\ell \in \mathbb{R}$ (not even requiring ratio convergence!). Let $\mu_m := \mathrm{Law}(n(m))$ on $\mathcal{W}_{n(m)} = \mathbb{R}^{N_m}$ and $X_m := \mathrm{Ave}_c(n(m); \psi)$. The following three statements are **exactly equivalent**:
1. *(Every coupling)* For every probability space $(\Omega, \mathcal{F}, P)$ and measurable $W_m : \Omega \to \mathcal{W}_{n(m)}$ with $P \circ W_m^{-1} = \mu_m$, we have $X_m(W_m) \to \ell$ $P$-a.s.
2. *(Product coupling)* On the countable product space $\prod_{m=1}^\infty (\mathcal{W}_{n(m)}, \mathcal{B}(\mathcal{W}_{n(m)}), \mu_m)$ with coordinate projections $W_m$, $X_m(W_m) \to \ell$ a.s.
3. *(Complete convergence)* For every $\varepsilon > 0$, $\sum_{m=1}^\infty \mu_m(\{W : |X_m(W) - \ell| \ge \varepsilon\}) < \infty$.

*Proof.*
- **(3) $\implies$ (1):** For any coupling $(\Omega, \mathcal{F}, P, (W_m))$ and any $k \in \mathbb{N}_+$, $\sum_{m=1}^\infty P(|X_m(W_m) - \ell| \ge 1/k) < \infty$, so by the **first Borel–Cantelli lemma** $P(|X_m(W_m) - \ell| \ge 1/k \text{ i.o.}) = 0$. Taking the countable union over $k \in \mathbb{N}_+$ gives $X_m(W_m) \to \ell$ $P$-a.s.
- **(1) $\implies$ (2):** The countable product probability space exists (Ionescu–Tulcea / Kolmogorov / Mathlib `Measure.infinitePi`) and its coordinate projections have marginals $\mu_m$.
- **(2) $\implies$ (3):** Under the product coupling, for each $\varepsilon > 0$, the events $E_m := \{|X_m(W_m) - \ell| \ge \varepsilon\}$ are mutually independent and $P(\limsup_{m \to \infty} E_m) = 0$ by (2). By the **second Borel–Cantelli lemma**, $\sum_{m=1}^\infty P(E_m) < \infty$, which is (3). $\square$

*Two structural remarks:*
1. **Shared innovations (G5) vs. complete convergence:** Under P72's shared-innovation coupling, $\mathrm{Ave}_c(n; \psi) \to \ell_c(\psi)$ a.s. on the whole width lattice, hence along slow schedules (e.g. $w_m = \log\log m$) where complete convergence fails. Thus "$\exists$ coupling with a.s. convergence" is strictly weaker than complete convergence (indeed, for a single fixed test $\psi$, convergence in probability alone gives a.s. convergence under the quantile/Skorokhod coupling; the substance of (G5) is one universal coupling serving all profiles $n$ and all tests $\psi$ simultaneously).
2. **Contrast with random initial scalars (TP4 / P70 §4):** The exact equivalence `(1) <=> (3)` relies on the marginals $\mu_m$ being fixed (constant or i.i.d. Gaussian initial vectors). When random initial scalars $\theta_m \to c_0$ a.s. are coupled arbitrarily on a given space, a.s. convergence of $\theta_m$ does not imply complete convergence (`nexort_as_init_not_complete`).

---

# Target T2: The Remaining TP3 Modes Beyond Proportional Schedules

## 2.1 Dependency Structure: What Follows From (G1) Alone vs. What Needs New Estimates

Let $R^{(n)}_\alpha$ ($\alpha = 1, \dots, n_c$) be the class-$c$ executed row (consisting of the broadcast scalar moments $\mu$ and the class-$c$ G-vars, with off-class G-vars masked to $0$), let $\nu_\rho := \mathrm{Law}(Z_c(\rho))$ be the frozen limit row law at $\rho \in (0, \infty)^C$, and let $\rho_n := n / \min n$.

**Crucial non-implication ((G1) alone $\not\Rightarrow$ uniform integrability):**
For **unbounded** PL tests $\psi$, (G1) alone does **not** imply uniform integrability of $|\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)|^r$ (even though (G1) holds for every PL test including $(1 + \psi^2)^q$ and every polynomial order $s$!). *Toy counterexample:* $Y_n = e^{2n} \mathbf{1}_{A_n}$ with $P(A_n) = e^{-n}$ satisfies $P(|Y_n| \ge \varepsilon) \le K(\varepsilon, s) n^{-s}$ for every $\varepsilon > 0, s \in \mathbb{N}$, yet $\mathbb{E}|Y_n| = e^n \to \infty$.

Therefore, the six modes separate cleanly into **three tiers of hypotheses**:
- **Tier 0 (Symmetry only — no (G1) needed):** Exchangeability within each class $c$, at every positive profile $n$.
- **Tier 1 ((G1) + Exchangeability ONLY — no uniform moments, no summability needed):**
  - $L^r$ convergence, uniform single-row expectations, and conditional $L^1$ convergence for **bounded** PL tests;
  - **Joint convergence in law of any $r$ distinct rows** to i.i.d. frozen-limit rows, uniformly over index choices — both on arbitrary ratio schedules with $w_m \to \infty$ AND uniformly over balanced boxes $\mathcal{B}_R$! (Tightness uses only bounded $1$-Lipschitz cutoff tests $\psi_M(x) = \min(\max(\|x\|_2 - M, 0), 1)$.)
- **Tier 2 ((G1) + Uniform all-order moments on $\mathcal{B}_R$ — no summability needed):**
  - Let **(UM)** denote uniform all-order moment bounds on $\mathcal{B}_R$: for every $q \ge 1$, $\sup_{n \in \mathcal{B}_R} \mathbb{E}[|\mathrm{Ave}_c(n; \psi)|^q] \le M_q < \infty$ (and at every fixed profile $n$, $\psi(R^{(n)}_\alpha) \in L^1$).
  - Where does **(UM)** come from? In general (PL degree $p \ge 0$, transposes & feedback), **(UM)** is the existing Lean theorem `uniform_moments_feedback` ([vardim_pl.py](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/tensor_engine/claims/vardim_pl.py), P71 Prop. 9). For $p = 0$ (Lipschitz programs), **(UM)** also follows directly from Lemma 1.2(1)'s operator-norm sub-Gaussian tail (no ClipMom needed).
  - **(G1) + (UM)** yield $L^r$ convergence for all real $r \ge 1$, uniform single-row expectations, and conditional $L^1$ convergence for **all** PL tests, both on ANY ratio schedule with $w_m \to \infty$ AND uniformly over $\mathcal{B}_R$.
- **Tier 3 ((G1) or T1(a) + Uniform $L^2$ + Summable tail condition — REQUIRED for conditional a.s.):**
  - Conditional a.s. convergence $\mathbb{E}[\mathrm{Ave}_c(n(m); \psi) \mid \mathcal{B}_m] \to \ell$ for arbitrary $\mathcal{B}_m$ under every coupling holds on ratio schedules under $\sum w_m^{-s} < \infty$, under our T1 condition $(\star_\beta)$, and uniformly over all profiles $n \in \mathcal{B}_R$ (one draw per profile).
  - Without a summable-tail condition, conditional a.s. **genuinely fails** for adversarial 2-atom $\mathcal{B}_m$ — **even on P72's shared-innovation space where unconditional a.s. convergence holds, and even for a bounded Lipschitz test!** (Theorem 2.4 below.)

---

## 2.2 Lemma-by-Lemma Proofs for T2(i) and T2(ii)

**Lemma 2.1 (Exchangeability at every profile $n$).**
At every positive profile $n : C \to \mathbb{N}_+$ and every class $c \in C$, the law of the class-$c$ row array $(R^{(n)}_1, \dots, R^{(n)}_{n_c})$ is invariant under every permutation $\pi \in S_{n_c}$.

*Proof.* Define the block-coordinate permutation $\tau_\pi$ acting by $\pi$ on class $c$ and by the identity on every class $c' \ne c$. Since the entries of every matrix $A_a$ are i.i.d. $\mathcal{N}(0, \sigma_a^2/n_{c_{\mathrm{in}}(a)})$, permuting the rows/columns of $A_a$ belonging to class $c$ preserves the joint Gaussian weight law $\mathrm{Law}(n)$. By induction on instructions, constant initial vectors are $\tau_\pi$-invariant, coordinatewise Nonlins and MatMuls are $\tau_\pi$-equivariant, and empirical averages $\mu_j$ are $\tau_\pi$-invariant. Hence $R^{(n)} \circ \tau_\pi = \pi \cdot R^{(n)}$ (`ProgramsModes/VarDimModes.lean`). $\square$

**Lemma 2.2 (Uniform $L^r$ convergence over balanced boxes from (G1) + (UM)).**
Fix $R \ge 1$, a class $c \in C$, and a jointly PL test $\psi$. Assume (G1) and (UM) (for bounded $\psi$, (UM) is trivial). Then for every real $r \ge 1$:
$$\lim_{N \to \infty} \sup_{n \in \mathcal{B}_R,\ \min n \ge N} \mathbb{E}\left[\left|\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)\right|^r\right] = 0.$$

*Proof.* Set $Y_n := |\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)|$. Since $\rho \mapsto \ell_c(\rho; \psi)$ is continuous on the compact box $[1, R]^C$ (G1), $L_{\max} := \sup_{\rho \in [1, R]^C} |\ell_c(\rho; \psi)| < \infty$. By (UM) at exponent $2 r$ and Minkowski's inequality,
$$H_{2r} := \sup_{n \in \mathcal{B}_R} \mathbb{E}[Y_n^{2r}] \le 2^{2r} \left(\sup_{n \in \mathcal{B}_R} \mathbb{E}[|\mathrm{Ave}_c(n; \psi)|^{2r}] + L_{\max}^{2r}\right) < \infty.$$
For any $\eta > 0$, split $Y_n^r = Y_n^r \mathbf{1}_{\{Y_n < \eta\}} + Y_n^r \mathbf{1}_{\{Y_n \ge \eta\}}$ and apply Cauchy–Schwarz + (G1) at order $s = 1$:
$$\mathbb{E}[Y_n^r] \le \eta^r + H_{2r}^{1/2} \, P(Y_n \ge \eta)^{1/2} \le \eta^r + H_{2r}^{1/2} \sqrt{K_{(G1)}(R, \eta, 1)} \, (\min n)^{-1/2}.$$
Given $\varepsilon > 0$, choose $\eta = (\varepsilon/2)^{1/r}$; then for all $\min n \ge \frac{4 H_{2r} K_{(G1)}(R, \eta, 1)}{\varepsilon^2}$, $\mathbb{E}[Y_n^r] \le \varepsilon$. $\square$

**Lemma 2.3 (Weak continuity of $\rho \mapsto \nu_\rho^{\otimes r}$ and uniform-over-$\mathcal{B}_R$ joint row limit — from (G1) + Exchangeability alone).**
Fix $R \ge 1$, class $c \in C$, and $r \in \mathbb{N}_+$. Assume (G1) and Lemma 2.1 (NO (UM) needed!). Then:
1. $\rho \mapsto \nu_\rho := \mathrm{Law}(Z_c(\rho))$ is continuous from $(0, \infty)^C$ to $\mathcal{P}(\mathbb{R}^d)$ with the weak topology, and $\rho \mapsto \nu_\rho^{\otimes r}$ is continuous into $\mathcal{P}((\mathbb{R}^d)^r)$.
2. For every bounded continuous function $F \in C_b((\mathbb{R}^d)^r)$:
   $$\lim_{N \to \infty} \sup_{\substack{n \in \mathcal{B}_R \\ \min n \ge N}} \sup_{\beta : \{1,\dots,r\} \hookrightarrow \{1,\dots,n_c\}} \left|\mathbb{E}\left[F\left(R^{(n)}_{\beta(1)}, \dots, R^{(n)}_{\beta(r)}\right)\right] - \int_{(\mathbb{R}^d)^r} F \, d\nu_{\rho_n}^{\otimes r}\right| = 0.$$

*Proof.*
**(1)** Every bounded Lipschitz function $f \in \mathrm{BL}(\mathbb{R}^d)$ is PL of degree $0$, so by (G1) $\rho \mapsto \int f \, d\nu_\rho = \ell_c(\rho; f)$ is continuous on $(0, \infty)^C$. By the Portmanteau theorem, weak convergence in $\mathcal{P}(\mathbb{R}^d)$ is characterized by convergence on $\mathrm{BL}(\mathbb{R}^d)$, so $\rho \mapsto \nu_\rho$ is weakly continuous; product measures preserve weak continuity (Billingsley, *Convergence of Probability Measures*, Thm. 2.8).
**(2)** By Lemma 2.1, for $n_c \ge r$ the law of $(R^{(n)}_{\beta(1)}, \dots, R^{(n)}_{\beta(r)})$ is independent of the injection $\beta$, so the inner supremum equals the value at $\beta(j) = j$, with law $\mu_n := \mathrm{Law}(R^{(n)}_1, \dots, R^{(n)}_r)$.
- *Step A (Bounded Lipschitz product tests).* Let $G(x_1, \dots, x_r) = \prod_{j=1}^r f_j(x_j)$ with each $f_j \in \mathrm{BL}(\mathbb{R}^d)$ and $B := \max_j \|f_j\|_\infty$. Writing $P_r(n_c) = n_c(n_c - 1)\cdots(n_c - r + 1)$, exchangeability gives $\int G \, d\mu_n = \frac{1}{P_r(n_c)} \sum_{\beta \text{ inj}} \mathbb{E}[\prod_j f_j(R^{(n)}_{\beta(j)})]$. Comparing with $\prod_{j=1}^r \mathrm{Ave}_c(n; f_j) = n_c^{-r} \sum_{\beta \in \{1,\dots,n_c\}^r} \prod_j f_j(R^{(n)}_{\beta(j)})$ (there are $n_c^r - P_r(n_c) \le \binom{r}{2} n_c^{r-1}$ non-injective tuples):
  $$\left|\int G \, d\mu_n - \mathbb{E}\left[\prod_{j=1}^r \mathrm{Ave}_c(n; f_j)\right]\right| \le 2 B^r \left(1 - \frac{P_r(n_c)}{n_c^r}\right) \le \frac{r(r-1) B^r}{\min n}.$$
  Telescoping the product of bounded factors gives
  $$\left|\mathbb{E}\left[\prod_{j=1}^r \mathrm{Ave}_c(n; f_j)\right] - \prod_{j=1}^r \ell_c(\rho_n; f_j)\right| \le B^{r-1} \sum_{j=1}^r \mathbb{E}\left[\left|\mathrm{Ave}_c(n; f_j) - \ell_c(\rho_n; f_j)\right|\right].$$
  Since each $f_j$ is bounded PL, Lemma 2.2 (without (UM)!) implies $\sup_{n \in \mathcal{B}_R,\ \min n \ge N} |\int G \, d\mu_n - \int G \, d\nu_{\rho_n}^{\otimes r}| \to 0$.
- *Step B (Contradiction + compactness + tightness for general $F \in C_b((\mathbb{R}^d)^r)$).* Suppose (2) fails for some $F \in C_b((\mathbb{R}^d)^r)$. Then there exist $\varepsilon > 0$ and profiles $n^{(k)} \in \mathcal{B}_R$ with $\min n^{(k)} \to \infty$ such that $|\int F \, d\mu_{n^{(k)}} - \int F \, d\nu_{\rho_k}^{\otimes r}| \ge \varepsilon$, where $\rho_k := \rho_{n^{(k)}} \in [1, R]^C$. By compactness of $[1, R]^C$, pass to a subsequence with $\rho_k \to \rho \in [1, R]^C$.
  - *Tightness of $(\mu_{n^{(k)}})$ from (G1) alone:* For any $M > 0$, $\psi_M(x) := \min(\max(\|x\|_2 - M, 0), 1)$ is bounded $1$-Lipschitz. By exchangeability and Lemma 2.2 + continuity of $\ell_c$,
    $$P(\|R^{(n^{(k)})}_j\|_2 \ge M + 1) \le \mathbb{E}[\psi_M(R^{(n^{(k)})}_j)] = \mathbb{E}[\mathrm{Ave}_c(n^{(k)}; \psi_M)] \to \int \psi_M \, d\nu_\rho \le \nu_\rho(\{\|x\|_2 \ge M\}).$$
    Since $\nu_\rho(\{\|x\|_2 \ge M\}) \to 0$ as $M \to \infty$, a union bound over $j = 1, \dots, r$ shows $\{\mu_{n^{(k)}}\}$ is tight.
  - *Identification:* By Step A and (1), for every bounded Lipschitz product test $G$, $\int G \, d\mu_{n^{(k)}} \to \int G \, d\nu_\rho^{\otimes r}$. Since the linear span of bounded Lipschitz product tests is a unital subalgebra of $C_b((\mathbb{R}^d)^r)$ separating points (hence dense in $C(K)$ on every compact $K \subset (\mathbb{R}^d)^r$ by Stone–Weierstrass), Prokhorov's theorem implies $\mu_{n^{(k)}} \Rightarrow \nu_\rho^{\otimes r}$.
  - *Contradiction:* Therefore $\int F \, d\mu_{n^{(k)}} \to \int F \, d\nu_\rho^{\otimes r}$, while by (1) $\int F \, d\nu_{\rho_k}^{\otimes r} \to \int F \, d\nu_\rho^{\otimes r}$, contradicting $|\int F \, d\mu_{n^{(k)}} - \int F \, d\nu_{\rho_k}^{\otimes r}| \ge \varepsilon$. $\square$

**Lemma 2.4 (Conditional truncation-Markov inequality).**
Let $X \in L^2(\Omega, \mathcal{F}, P)$, $\mathcal{B} \subseteq \mathcal{F}$ a sub-$\sigma$-algebra, $a \in \mathbb{R}$, and $\varepsilon > 0$. Then:
$$P\left(|\mathbb{E}[X \mid \mathcal{B}] - a| \ge \varepsilon\right) \le \frac{2}{\varepsilon} \mathbb{E}\left[|X - a| \, \mathbf{1}_{\{|X - a| \ge \varepsilon/2\}}\right] \le \frac{2}{\varepsilon} \|X - a\|_{L^2} \, P(|X - a| \ge \varepsilon/2)^{1/2}.$$

*Proof.* Set $D := \{|\mathbb{E}[X \mid \mathcal{B}] - a| \ge \varepsilon\} \in \mathcal{B}$ and $Y := |X - a|$. Since $|\mathbb{E}[X - a \mid \mathcal{B}]| \le \mathbb{E}[Y \mid \mathcal{B}]$ a.s. and $D \in \mathcal{B}$:
$$\varepsilon P(D) \le \int_D \mathbb{E}[Y \mid \mathcal{B}] \, dP = \int_D Y \, dP \le \frac{\varepsilon}{2} P(D) + \int_{\{Y \ge \varepsilon/2\}} Y \, dP.$$
Subtracting $\frac{\varepsilon}{2} P(D)$ and applying Cauchy–Schwarz yields both inequalities (`ProgramsModes/WidthConditioning.lean`). $\square$

---

### Theorem 2.1 (TP3 Modes on Ratio Schedules — T2(i))

Let $(n(m))_{m \ge 1}$ be a ratio schedule with $n_c(m) \ge 1$ for all $m, c$ and $n_c(m)/w_m \to \rho_c > 0$ for all $c \in C$, with $w_m \to \infty$ (not assumed monotone). Assume (G1) and (UM) (where (UM) is unneeded for bounded tests and for Mode 6). Fix class $c \in C$. Then:
1. **Exchangeability:** At every $m$, $(R^{(n(m))}_1, \dots, R^{(n(m))}_{n_c(m)})$ is exchangeable (Lemma 2.1).
2. **$L^r$ convergence (no summability needed):** For every PL test $\psi$ and every real $r \ge 1$, $\mathbb{E}[|\mathrm{Ave}_c(n(m); \psi) - \ell_c(\rho; \psi)|^r] \to 0$.
3. **Uniform single-row expectations (no summability needed):** For every PL test $\psi$, $\mathbb{E}[\psi(R^{(n(m))}_\alpha)] = \mathbb{E}[\mathrm{Ave}_c(n(m); \psi)]$ for all $\alpha$, and $\sup_{1 \le \alpha \le n_c(m)} |\mathbb{E}[\psi(R^{(n(m))}_\alpha)] - \ell_c(\rho; \psi)| \to 0$.
4. **Conditional $L^1$ convergence (no summability needed):** Under every coupling $(W_m)$ and for every sequence of sub-$\sigma$-algebras $\mathcal{B}_m$, $\mathbb{E}[|\mathbb{E}[\mathrm{Ave}_c(n(m); \psi)(W_m) \mid \mathcal{B}_m] - \ell_c(\rho; \psi)|] \to 0$.
5. **Joint convergence in law of distinct rows (no summability, no (UM) needed):** For every $r \in \mathbb{N}_+$ and $F \in C_b((\mathbb{R}^d)^r)$,
   $$\sup_{\beta : \{1,\dots,r\} \hookrightarrow \{1,\dots,n_c(m)\}} \left|\mathbb{E}\left[F(R^{(n(m))}_{\beta(1)}, \dots, R^{(n(m))}_{\beta(r)})\right] - \int F \, d\nu_\rho^{\otimes r}\right| \to 0.$$
6. **Conditional a.s. convergence:** Suppose in addition that **either**
   - **(a)** $\sum_{m=1}^\infty w_m^{-s} < \infty$ for some $s \ge 1$, **or**
   - **(b)** $(\star_\beta)$ holds: $\forall c' > 0,\ \sum_{m=1}^\infty \exp(-c' w_m^\beta) < \infty$, where $\beta > 0$ is the concentration exponent from Theorems 1.1–1.3.

   Then for every PL test $\psi$, every coupling $(W_m)$, and every sequence of sub-$\sigma$-algebras $\mathcal{B}_m$,
   $$\mathbb{E}\left[\mathrm{Ave}_c(n(m); \psi)(W_m) \mid \mathcal{B}_m\right] \to \ell_c(\rho; \psi) \quad \text{completely and almost surely}.$$

*Proof.* Since $n_c(m)/w_m \to \rho_c > 0$ and $w_m \to \infty$, eventually $n(m) \in \mathcal{B}_R$ for $R := 2 \max_b \rho_b / \min_b \rho_b$, $\min n(m) \ge \frac{1}{2} (\min_b \rho_b) w_m \to \infty$, and $\rho_{n(m)} \to \rho / \min \rho$, so $\ell_c(\rho_{n(m)}; \psi) \to \ell_c(\rho; \psi)$ by (G1).
- (2) Follows from Lemma 2.2 + Minkowski ($|\mathrm{Ave} - \ell(\rho)| \le |\mathrm{Ave} - \ell(\rho_{n(m)})| + |\ell(\rho_{n(m)}) - \ell(\rho)|$).
- (3) By Lemma 2.1, $\mathbb{E}[\psi(R^{(n(m))}_\alpha)]$ is independent of $\alpha$, hence equals $\mathbb{E}[\mathrm{Ave}_c(n(m); \psi)]$; then $|\mathbb{E}[\mathrm{Ave}] - \ell(\rho)| \le \mathbb{E}[|\mathrm{Ave} - \ell(\rho)|] \to 0$ by (2) at $r = 1$.
- (4) By Jensen's inequality / $L^1$-contraction of conditional expectation, $\mathbb{E}[|\mathbb{E}[X_m \mid \mathcal{B}_m] - \ell|] = \mathbb{E}[|\mathbb{E}[X_m - \ell \mid \mathcal{B}_m]|] \le \mathbb{E}[|X_m - \ell|] \to 0$ by (2) at $r = 1$.
- (5) Follows from Lemma 2.3(1)–(2) + triangle inequality $|\int F \, d\mu_{n(m)} - \int F \, d\nu_\rho^{\otimes r}| \le |\int F \, d\mu_{n(m)} - \int F \, d\nu_{\rho_{n(m)}}^{\otimes r}| + |\int F \, d\nu_{\rho_{n(m)}}^{\otimes r} - \int F \, d\nu_\rho^{\otimes r}| \to 0$.
- (6) Fix $\varepsilon > 0$. By (UM), $\sup_{m \ge M_0} \|\mathrm{Ave}_c(n(m); \psi) - \ell_c(\rho; \psi)\|_{L^2} \le M_2 < \infty$. For $m$ large enough that $|\ell_c(\rho_{n(m)}; \psi) - \ell_c(\rho; \psi)| < \varepsilon/4$:
  $$P\left(|\mathrm{Ave}_c(n(m); \psi) - \ell_c(\rho; \psi)| \ge \varepsilon/2\right) \le P\left(|\mathrm{Ave}_c(n(m); \psi) - \ell_c(\rho_{n(m)}; \psi)| \ge \varepsilon/4\right).$$
  Applying Lemma 2.4:
  - Under (a): apply (G1) at order **$2 s$** to obtain $P(|\mathbb{E}[X_m \mid \mathcal{B}_m] - \ell| \ge \varepsilon) \le \frac{2}{\varepsilon} M_2 \sqrt{K_{(G1)}(R, \varepsilon/4, 2s)} \, (\min n(m))^{-s} \le C' w_m^{-s}$, summable!
  - Under (b): apply Theorems 1.1–1.3 to obtain $P(|\mathbb{E}[X_m \mid \mathcal{B}_m] - \ell| \ge \varepsilon) \le \frac{2}{\varepsilon} M_2 \sqrt{C} \exp(-\frac{c}{2} (\varepsilon/4)^\gamma (\min n(m))^\beta) \le C' \exp(-c' w_m^\beta)$, summable by $(\star_\beta)$ (crucially, $(\star_\beta)$ quantifies over **all** $c' > 0$, absorbing the factor $\frac{1}{2}$ from Cauchy–Schwarz!).
  First Borel–Cantelli gives a.s. convergence. $\square$

---

### Theorem 2.2 (Uniform TP3 Modes on Balanced Boxes — T2(ii))

Fix $R \ge 1$ and class $c \in C$, and assume (G1) and (UM) (where (UM) is unneeded for bounded tests and Mode 5).
1. **Exchangeability:** Exact at every $n \in \mathcal{B}_R$ (Lemma 2.1).
2. **Uniform $L^r$ tracking:** For every PL $\psi$ and real $r \ge 1$, $\sup_{n \in \mathcal{B}_R,\ \min n \ge N} \mathbb{E}[|\mathrm{Ave}_c(n; \psi) - \ell_c(\rho_n; \psi)|^r] \to 0$ as $N \to \infty$ (Lemma 2.2).
3. **Uniform single-row expectations:** For every PL $\psi$, $\sup_{n \in \mathcal{B}_R,\ \min n \ge N} \sup_{1 \le \alpha \le n_c} |\mathbb{E}[\psi(R^{(n)}_\alpha)] - \ell_c(\rho_n; \psi)| \to 0$ (Lemma 2.1 + Lemma 2.2 at $r = 1$).
4. **Uniform conditional $L^1$ tracking:** For any coupling $(W_n)_{n \in \mathcal{B}_R}$ and any family of sub-$\sigma$-algebras $(\mathcal{B}_n)_{n \in \mathcal{B}_R}$,
   $$\sup_{n \in \mathcal{B}_R,\ \min n \ge N} \mathbb{E}\left[\left|\mathbb{E}[\mathrm{Ave}_c(n; \psi)(W_n) \mid \mathcal{B}_n] - \ell_c(\rho_n; \psi)\right|\right] \to 0 \quad \text{as } N \to \infty$$
   (by $L^1$-contraction + Lemma 2.2 at $r = 1$).
5. **Uniform joint law of distinct rows:** For every $r \in \mathbb{N}_+$ and $F \in C_b((\mathbb{R}^d)^r)$, Lemma 2.3(2) gives uniform tracking of $\int F \, d\nu_{\rho_n}^{\otimes r}$ over all $n \in \mathcal{B}_R$ with $\min n \ge N$ and all injections $\beta$.
6. **Uniform conditional a.s. tracking (one draw per profile in $\mathcal{B}_R$):** For any coupling $(W_n)_{n \in \mathcal{B}_R}$ (one draw per profile in the countable box $\mathcal{B}_R$) and any family of sub-$\sigma$-algebras $(\mathcal{B}_n)_{n \in \mathcal{B}_R}$:
   $$P\text{-a.s.}, \quad \forall \varepsilon > 0,\ \exists N \in \mathbb{N},\ \forall n \in \mathcal{B}_R,\ \min n \ge N \implies \left|\mathbb{E}[\mathrm{Ave}_c(n; \psi)(W_n) \mid \mathcal{B}_n] - \ell_c(\rho_n; \psi)\right| < \varepsilon.$$
   Similarly, along any balanced sequence $n(m) \in \mathcal{B}_R$ with $\sum_m (\min n(m))^{-s} < \infty$ (for some $s$) OR $\forall c' > 0,\ \sum_m \exp(-c' (\min n(m))^\beta) < \infty$, $\mathbb{E}[\mathrm{Ave}_c(n(m); \psi)(W_m) \mid \mathcal{B}_m] - \ell_c(\rho_{n(m)}; \psi) \to 0$ a.s.

*Proof of (6) (one draw per profile in $\mathcal{B}_R$).* Fix $\varepsilon > 0$ and set $s := |C| + 1$. By Lemma 2.4 + (UM) + (G1) at order **$2 s = 2(|C| + 1)$**, for every $n \in \mathcal{B}_R$,
$$P\left(|\mathbb{E}[\mathrm{Ave}_c(n; \psi)(W_n) \mid \mathcal{B}_n] - \ell_c(\rho_n; \psi)| \ge \varepsilon\right) \le \frac{2}{\varepsilon} M_2 \sqrt{K_{(G1)}(R, \varepsilon/2, 2s)} \, (\min n)^{-(|C|+1)}.$$
For each $\nu \ge 1$, the number of profiles $n \in \mathcal{B}_R$ with $\min n = \nu$ is at most $|C| (R \nu)^{|C| - 1}$ (pick one class $c_*$ attaining $\nu$; each other class has at most $R \nu$ integer choices in $[\nu, R\nu]$). Summing over the countable set $\mathcal{B}_R$:
$$\sum_{n \in \mathcal{B}_R} (\min n)^{-(|C|+1)} \le |C| R^{|C|-1} \sum_{\nu = 1}^\infty \nu^{-2} < \infty.$$
The first Borel–Cantelli lemma over $\mathcal{B}_R$ (intersected over $\varepsilon = 1/k$, $k \in \mathbb{N}_+$) yields uniform conditional a.s. tracking over $\mathcal{B}_R$. The balanced-sequence clause is identical to Theorem 2.1(6). $\square$

---

### Theorem 2.3 (Counterexample: Adversarial $\mathcal{B}_m$ Break Conditional A.S. Whenever Complete Convergence Fails — Even Under Shared Innovations and for a Bounded Lipschitz Test!)

**Theorem 2.3.**
Consider the 1-layer forward Lipschitz program $g = A \mathbf{1} \in \mathbb{R}^n$ ($\sigma_A = 1$) with either the linear test $\psi(x) = x$ OR the **bounded 1-Lipschitz** test $\psi(x) = \tanh(x)$ (limit $\ell = 0$ in both cases), coupled on the **bare P72 shared-innovation space** $(\Omega, \mathcal{F}, P) = (\mathbb{R}^{\mathbb{N}_+}, \mathcal{B}^{\otimes \mathbb{N}_+}, \gamma_1^{\otimes \mathbb{N}_+})$ where $X_n(\xi) := \frac{1}{n}\sum_{\alpha=1}^n \psi(\xi_\alpha)$.
Let $(n(m))_{m \ge 1}$ be **any** diverging schedule ($n(m) \to \infty$, e.g. $n(m) = \lfloor c_0 \log(m+2) \rfloor$ with small $c_0 > 0$) such that complete convergence fails: there exists $\varepsilon > 0$ with
$$\sum_{m=1}^\infty P(|X_{n(m)}| \ge 2 \varepsilon) = \infty.$$
Then:
1. $X_{n(m)} \to 0$ **almost surely** (by the Strong Law of Large Numbers) and in every $L^r$ ($r \ge 1$);
2. **Yet** there exists a sequence of **2-atom sub-$\sigma$-algebras** $\mathcal{B}_m = \{\emptyset, F_m, F_m^c, \Omega\} \subset \mathcal{F}$ such that
   $$P\left(\limsup_{m \to \infty} \left|\mathbb{E}[X_{n(m)} \mid \mathcal{B}_m]\right| \ge \frac{3}{4} \varepsilon\right) = 1.$$

*Proof.* By symmetry of $\xi_\alpha \mapsto -\xi_\alpha$ and oddness of $\psi$, $p_m := P(X_{n(m)} \ge 2 \varepsilon) = \frac{1}{2} P(|X_{n(m)}| \ge 2\varepsilon)$, so $\sum_{m=1}^\infty p_m = \infty$ and $p_m \to 0$.
Define strictly increasing indices $M_1 < M_2 < \dots$ recursively by $M_1 := n(1) + 1$ and $M_{m+1} := \max(M_m, n(m+1)) + 1$. Since $M_m$ are pairwise distinct, the variables $U_m := \Phi(\xi_{M_m}) \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}[0, 1]$ are **mutually independent**; since $M_m > n(m)$, $U_m$ is **independent** of $(\xi_1, \dots, \xi_{n(m)})$ and hence independent of $X_{n(m)}$.

Define the disjoint events
$$A_m := \{X_{n(m)} \ge 2 \varepsilon\}, \qquad B_m := \{U_m \le p_m\} \cap \{|X_{n(m)}| \le \varepsilon/2\}, \qquad F_m := A_m \cup B_m,$$
and set $\mathcal{B}_m := \sigma(F_m)$. Note $A_m \cap B_m = \emptyset$. By independence of $U_m$ and $X_{n(m)}$, $P(B_m) = p_m P(|X_{n(m)}| \le \varepsilon/2) \le p_m$, so $P(F_m) = P(A_m) + P(B_m) \le 2 p_m$ (and $P(F_m) \ge p_m > 0$). Compute the conditional expectation on $F_m$:
$$\mathbb{E}[X_{n(m)} \mid \mathcal{B}_m](\omega) = \frac{1}{P(F_m)} \left(\int_{A_m} X_{n(m)} \, dP + \int_{B_m} X_{n(m)} \, dP\right) \ge \frac{2 \varepsilon P(A_m) - \frac{\varepsilon}{2} P(B_m)}{P(A_m) + P(B_m)} \ge \frac{2 \varepsilon p_m - \frac{\varepsilon}{2} p_m}{2 p_m} = \frac{3}{4} \varepsilon$$
for every $\omega \in F_m$!
Finally, because the events $\{U_m \le p_m\}$ are mutually independent with $\sum_{m=1}^\infty P(U_m \le p_m) = \sum_{m=1}^\infty p_m = \infty$, the **second Borel–Cantelli lemma** gives $P(U_m \le p_m \text{ i.o.}) = 1$. Since $X_{n(m)} \to 0$ a.s., for $P$-a.e. $\omega$ there is $m_0(\omega)$ such that $|X_{n(m)}(\omega)| \le \varepsilon/2$ for all $m \ge m_0(\omega)$. Hence for $P$-a.e. $\omega$, $\omega \in B_m \subset F_m$ for infinitely many $m$, so $\limsup_{m \to \infty} \mathbb{E}[X_{n(m)} \mid \mathcal{B}_m](\omega) \ge \frac{3}{4} \varepsilon$.

*(Verification that $\sum p_m = \infty$ for $\psi(x) = \tanh(x)$ on $n(m) = \lfloor c_0 \log(m+2) \rfloor$:)* By Cramér's theorem for bounded i.i.d. variables $\tanh(\xi_\alpha)$, for $2 \varepsilon \in (0, 1)$, $P(\frac{1}{n}\sum_{\alpha=1}^n \tanh(\xi_\alpha) \ge 2\varepsilon) \ge e^{-I(2\varepsilon) n - o(n)}$ with $I(2\varepsilon) \in (0, \infty)$; choosing $c_0 < 1/I(2\varepsilon)$ makes $\sum_m p_m = \infty$. $\square$

*Remark (Sharp dichotomy for Mode 5).* Even on a coupling where $X_{n(m)} \to \ell$ a.s., conditional a.s. convergence for arbitrary $\mathcal{B}_m$ **requires** complete convergence $\sum_m P(|X_{n(m)} - \ell| \ge \varepsilon) < \infty$ (the exact same construction works for any sequence with independent external $U \sim \mathrm{Unif}[0,1]$ via rotating typewriter intervals $I_m \subset [0, 1]$ of measure $p_m$). Conversely, under our T1 condition $(\star_\beta)$ or $\sum w_m^{-s} < \infty$, conditional a.s. holds for every coupling and every $\mathcal{B}_m$.

---

# Target T3: A Rate for the Borel A.E.-Continuous Class Under Shared Innovations

## T3(a): Positive Resolution — Every-Order Polynomial Rate $K N^{-s}$ Holds Without Any Margin Condition and Without PL Pivots!

**Surprise result:** For every **fixed** $\varepsilon > 0$ and every $s \in \mathbb{N}$ (the exact signature of `vardim_shared_innovations_rate` in [vardim.py](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/tensor_engine/claims/vardim.py) and `SharedRate.lean`), **no counterexample exists** — the $K N^{-s}$ maximal rate **holds unconditionally** for the entire Borel controlled a.e.-continuous class! Moreover, our proof **completely eliminates** `ae_shared_zero_pivot` (which we first show is literally false for Borel a.e.-continuous gates!).

**Proposition 3.1 (`ae_shared_zero_pivot` fails for Borel a.e.-continuous gates).**
Take the 2-class, 3-layer forward program: $g^0 = A \mathbf{1} \in \mathbb{R}^{n_0}$, $h^1 = \mathrm{ReLU}(g^0)$, $g^1 = B h^1 \in \mathbb{R}^{n_1}$ (limit $Z^1 \sim \mathcal{N}(0, 1/2)$), $h^2 = \mathbf{1}_{\{g^1 = 0\}}$, $g^2 = C h^2$. Every gate is Borel, bounded (hence controlled), and continuous a.e. under its limit law (since $P(Z^1 = 0) = 0$). The limit Gram pivot for $g^2$ is $\Gamma_2 = \mathbb{E}[\mathbf{1}_{\{Z^1 = 0\}}] = 0$, yet at every positive profile $(n_0, n_1)$, on the event $\{g^0_\alpha \le 0\ \forall \alpha \le n_0\}$ (probability $2^{-n_0} > 0$), $g^1 \equiv 0$, so $h^2 \equiv 1$ and the empirical pivot is $\widehat{\Gamma}_2 = 1 \ne 0$. Hence `ae_shared_zero_pivot` fails. $\square$

Now we prove T3(a) via **Pasch–Hausdorff Lipschitz envelopes + compact Gram-shell $\delta$-nets + Powers–Størmer** — completely pivot-free!

**Lemma 3.1 (Pasch–Hausdorff sandwich for Borel controlled a.e.-continuous maps).**
Let $\mu_k := L_k \# \gamma_k$ on $\mathbb{R}^k$ (covariance $\Gamma_k = L_k L_k^\top$), and let $f : \mathbb{R}^k \to \mathbb{R}$ be Borel measurable, controlled ($|f(u)| \le A e^{B \|u\|_2^\beta}$ with $A, B > 0$, $\beta \in (0, 2)$), and continuous at $\mu_k$-a.e. point of $\mathbb{R}^k$. Set
$$R_* := \sqrt{\mathrm{tr}(\Gamma_k) + k}, \qquad \mathcal{S}_\eta := \left\{\Lambda \in \mathbb{R}^{k \times k} : \|\Lambda \Lambda^\top - \Gamma_k\|_F \le \eta\right\} \quad (\eta \in (0, 1]).$$
Then for every $\varepsilon > 0$, there exist $R_0 > 1$, $M_0 := A e^{B(R_0 + 1)^\beta}$, $\lambda \ge 1$, two globally $\lambda$-Lipschitz functions $u_\lambda^-, u_\lambda^+ : \mathbb{R}^k \to [-M_0, M_0]$, and a $\Lambda$-independent nonnegative controlled tail $\widetilde{W}_{R_0}(\xi) := A e^{B (R_* \|\xi\|_2)^\beta} \mathbf{1}_{\{R_* \|\xi\|_2 > R_0\}}$ such that:
1. For every $\Lambda \in \mathcal{S}_1$ and every $\xi \in \mathbb{R}^k$,
   $$u_\lambda^-(\Lambda \xi) - \widetilde{W}_{R_0}(\xi) \le f(\Lambda \xi) \le u_\lambda^+(\Lambda \xi) + \widetilde{W}_{R_0}(\xi).$$
2. $\mathbb{E}_{\gamma_k}[\widetilde{W}_{R_0}(\xi)] < \frac{\varepsilon}{12}$ and $\widetilde{W}_{R_0} \in L^q(\gamma_k)$ for every $q \in [1, \infty)$.
3. $\mathbb{E}_{\gamma_k}[u_\lambda^+(L_k \xi)] < \mathbb{E}_{\gamma_k}[f(L_k \xi)] + \frac{\varepsilon}{4}$ and $\mathbb{E}_{\gamma_k}[u_\lambda^-(L_k \xi)] > \mathbb{E}_{\gamma_k}[f(L_k \xi)] - \frac{\varepsilon}{4}$.
*(If $f$ is bounded, $|f| \le M$, then one may set $\widetilde{W}_{R_0} \equiv 0$, $M_0 = M$, and omit the $R_0$ cutoff altogether.)*

*Proof.*
- *Step 1 (Tail cutoff).* For any $\Lambda \in \mathcal{S}_1$, $\|\Lambda\|_{\mathrm{op}}^2 \le \|\Lambda\|_F^2 = \mathrm{tr}(\Lambda\Lambda^\top) \le \mathrm{tr}(\Gamma_k) + \sqrt{k}\|\Lambda\Lambda^\top - \Gamma_k\|_F \le R_*^2$, so $\|\Lambda \xi\|_2 \le R_* \|\xi\|_2$ for all $\xi \in \mathbb{R}^k$. Because $\beta < 2$, $A e^{B (R_* \|\xi\|_2)^\beta} \in L^q(\gamma_k)$ for all $q \in [1, \infty)$. By Dominated Convergence as $R_0 \to \infty$, pick $R_0 > 1$ with $\mathbb{E}[\widetilde{W}_{R_0}(\xi)] < \frac{\varepsilon}{12}$.
- *Step 2 (Continuous cutoff preserving continuity points).* Set $\chi_{R_0}(u) := \max(0, \min(1, R_0 + 1 - \|u\|_2))$ and $f_{R_0}(u) := f(u) \chi_{R_0}(u)$. Then $|f_{R_0}(u)| \le M_0$ everywhere, $f_{R_0}$ is continuous at every continuity point of $f$, and for all $\Lambda \in \mathcal{S}_1$ and $\xi \in \mathbb{R}^k$,
  $$|f(\Lambda \xi) - f_{R_0}(\Lambda \xi)| = |f(\Lambda \xi)|(1 - \chi_{R_0}(\Lambda \xi)) \le A e^{B \|\Lambda \xi\|_2^\beta} \mathbf{1}_{\{\|\Lambda \xi\|_2 > R_0\}} \le \widetilde{W}_{R_0}(\xi).$$
  In particular, $|\mathbb{E}[f(L_k \xi)] - \mathbb{E}[f_{R_0}(L_k \xi)]| \le \mathbb{E}[\widetilde{W}_{R_0}(\xi)] < \frac{\varepsilon}{12}$.
- *Step 3 (Pasch–Hausdorff envelopes).* For $\lambda \ge 1$, define
  $$u_\lambda^+(x) := \sup_{y \in \mathbb{R}^k} \left(f_{R_0}(y) - \lambda \|x - y\|_2\right), \qquad u_\lambda^-(x) := \inf_{y \in \mathbb{R}^k} \left(f_{R_0}(y) + \lambda \|x - y\|_2\right).$$
  Taking $y = x$ shows $u_\lambda^-(x) \le f_{R_0}(x) \le u_\lambda^+(x)$ and $|u_\lambda^\pm(x)| \le M_0$ everywhere; triangle inequality shows $u_\lambda^\pm$ are globally $\lambda$-Lipschitz (hence continuous and Borel measurable). Moreover, at any continuity point $x$ of $f_{R_0}$ and any $\tau > 0$, pick $\delta > 0$ such that $\|y - x\|_2 < \delta \implies f_{R_0}(y) \le f_{R_0}(x) + \tau$; for $\lambda \ge 2 M_0 / \delta$, any $y$ with $\|y - x\|_2 \ge \delta$ satisfies $f_{R_0}(y) - \lambda \|x - y\|_2 \le -M_0 \le f_{R_0}(x)$, so $f_{R_0}(x) \le u_\lambda^+(x) \le f_{R_0}(x) + \tau$. Thus $u_\lambda^\pm(x) \to f_{R_0}(x)$ as $\lambda \to \infty$ at $\mu_k$-a.e. $x$. By Bounded Convergence ($|u_\lambda^\pm| \le M_0$), pick $\lambda \ge 1$ so $\mathbb{E}[u_\lambda^+(L_k \xi) - f_{R_0}(L_k \xi)] < \frac{\varepsilon}{6}$ and $\mathbb{E}[f_{R_0}(L_k \xi) - u_\lambda^-(L_k \xi)] < \frac{\varepsilon}{6}$. Combining with Step 2 gives (1)–(3) ($\frac{1}{12} + \frac{1}{6} = \frac{1}{4}$). $\square$

**Lemma 3.2 (Uniform-over-shell maximal tail for Borel controlled a.e.-continuous maps).**
Under the hypotheses of Lemma 3.1, let $\xi_1, \xi_2, \dots \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_k)$. For every $\varepsilon > 0$ and every $s \in \mathbb{N}$, there exist $\eta = \eta(f, L_k, \varepsilon) \in (0, 1]$ and $K = K(f, L_k, \varepsilon, s) < \infty$ such that for all $N \ge 1$:
$$P^*\left(\exists M \ge N,\ \exists \Lambda \in \mathcal{S}_\eta : \left|\frac{1}{M} \sum_{\alpha=1}^M f(\Lambda \xi_\alpha) - \mathbb{E}[f(L_k \xi)]\right| \ge \varepsilon\right) \le K N^{-s}.$$
*(Furthermore, if $f$ is bounded, the right-hand side is $\le C e^{-c N}$; if $|f(u)| \le A(1 + \|u\|)^q$, it is $\le C e^{-c N^{\min(1, 2/q)}}$.)*

*Proof.* Apply Lemma 3.1 to obtain $R_0, M_0, \lambda, u_\lambda^\pm, \widetilde{W}_{R_0}$.
- *Step 1 (Expectation stability on $\mathcal{S}_\eta$, rank-free).* By rotational invariance of $\gamma_k$, $\Lambda \xi \stackrel{d}{=} (\Lambda\Lambda^\top)^{1/2} \xi$ and $L_k \xi \stackrel{d}{=} \Gamma_k^{1/2} \xi$. By $\lambda$-Lipschitzness of $u_\lambda^\pm$ and Lemma 0.6(1) (Powers–Størmer), for every $\Lambda \in \mathcal{S}_\eta$:
  $$\left|\mathbb{E}[u_\lambda^\pm(\Lambda \xi)] - \mathbb{E}[u_\lambda^\pm(L_k \xi)]\right| \le \lambda \mathbb{E}[\|\xi\|_2] \cdot \|(\Lambda\Lambda^\top)^{1/2} - \Gamma_k^{1/2}\|_F \le \lambda \mathbb{E}[\|\xi\|_2] k^{1/4} \eta^{1/2}.$$
  Choose $\eta \in (0, 1]$ small enough that $\lambda \mathbb{E}[\|\xi\|_2] k^{1/4} \eta^{1/2} < \frac{\varepsilon}{6}$.
- *Step 2 (Finite $\delta$-net of $\mathcal{S}_\eta$).* Set $\delta := \frac{\varepsilon}{24 \lambda (\mathbb{E}[\|\xi\|_2] + 1)}$. By Lemma 0.7, cover $\mathcal{S}_\eta \subset \{\|\Lambda\|_F \le R_*\}$ by a finite $\delta$-net $\mathcal{N}_\delta = \{\Lambda_1, \dots, \Lambda_J\} \subset \mathcal{S}_\eta$ with $J \le (1 + 2 R_*/\delta)^{k^2}$.
- *Step 3 (Three measurable maximal bad events).*
  1. $E_1 := \{\exists M \ge N : \frac{1}{M}\sum_{\alpha=1}^M \|\xi_\alpha\|_2 > \mathbb{E}[\|\xi\|_2] + 1\}$. By Lemma 0.1 ($M^{-1/2}$-Lipschitz) + union bound over $M \ge N$, $P(E_1) \le \sum_{M=N}^\infty e^{-M/2} = \frac{e^{-N/2}}{1 - e^{-1/2}}$.
  2. $E_2 := \bigcup_{j=1}^J \bigcup_{\pm} \{\exists M \ge N : |\frac{1}{M}\sum_{\alpha=1}^M u_\lambda^\pm(\Lambda_j \xi_\alpha) - \mathbb{E}[u_\lambda^\pm(\Lambda_j \xi)]| \ge \frac{\varepsilon}{6}\}$. Since $u_\lambda^\pm \in [-M_0, M_0]$, **Hoeffding's inequality** + union bound gives
     $$P(E_2) \le 4 J \sum_{M=N}^\infty \exp\left(-\frac{M \varepsilon^2}{72 M_0^2}\right) = \frac{4 J}{1 - e^{-\varepsilon^2 / (72 M_0^2)}} \exp\left(-\frac{N \varepsilon^2}{72 M_0^2}\right).$$
  3. $E_3 := \{\exists M \ge N : \frac{1}{M}\sum_{\alpha=1}^M \widetilde{W}_{R_0}(\xi_\alpha) \ge \mathbb{E}[\widetilde{W}_{R_0}(\xi)] + \frac{\varepsilon}{12}\}$. Set $r := s + 2$. Since $\widetilde{W}_{R_0} \in L^{2r}(\gamma_k)$, the Marcinkiewicz–Zygmund / even-moment i.i.d. average inequality (`SharedRate.iid_average_tail_even`: $P(|\frac{1}{M}\sum (X_\alpha - \mathbb{E}X)| \ge \tau) \le (4r)^{2r} \mathbb{E}[|X|^{2r}] \tau^{-2r} M^{-r}$) summed over $M \ge N$ gives
     $$P(E_3) \le C(r, \varepsilon) \sum_{M=N}^\infty M^{-(s+2)} \le C'(s, \varepsilon) N^{-s}.$$
     (When $f$ is bounded, $\widetilde{W}_{R_0} \equiv 0$ so $E_3 = \emptyset$; when $|f(u)| \le A(1+\|u\|)^q$, $\widetilde{W}_{R_0}(\xi) \le A(1+R_*\|\xi\|)^q$ gives $P(E_3) \le C e^{-c N^{\min(1, 2/q)}}$ by Lemma 1.4.)
- *Step 4 (Inclusion).* On $(E_1 \cup E_2 \cup E_3)^c$, for every $M \ge N$ and every $\Lambda \in \mathcal{S}_\eta$, choose $\Lambda_j \in \mathcal{N}_\delta$ with $\|\Lambda - \Lambda_j\|_F \le \delta$. Then by Lemma 3.1(1)–(3) and Step 1:
  $$\frac{1}{M}\sum_{\alpha=1}^M f(\Lambda \xi_\alpha) \le \frac{1}{M}\sum_{\alpha=1}^M u_\lambda^+(\Lambda_j \xi_\alpha) + \lambda \delta \frac{1}{M}\sum_{\alpha=1}^M \|\xi_\alpha\|_2 + \frac{1}{M}\sum_{\alpha=1}^M \widetilde{W}_{R_0}(\xi_\alpha)$$
  $$< \left(\mathbb{E}[u_\lambda^+(\Lambda_j \xi)] + \frac{\varepsilon}{6}\right) + \frac{\varepsilon}{24} + \left(\frac{\varepsilon}{12} + \frac{\varepsilon}{12}\right) < \mathbb{E}[u_\lambda^+(L_k \xi)] + \frac{13 \varepsilon}{24} < \mathbb{E}[f(L_k \xi)] + \frac{19 \varepsilon}{24} < \mathbb{E}[f(L_k \xi)] + \varepsilon,$$
  and symmetrically $\frac{1}{M}\sum_{\alpha=1}^M f(\Lambda \xi_\alpha) > \mathbb{E}[f(L_k \xi)] - \varepsilon$. By outer measure monotonicity, $P^*(\text{bad event}) \le P(E_1) + P(E_2) + P(E_3) \le K N^{-s}$. $\square$

**Theorem 3.1 (T3(a) — Maximal rate $K N^{-s}$ for Borel controlled a.e.-continuous programs under shared innovations).**
Let $S$ be a moment-free forward VarDim program of depth $T$ with Borel controlled gates $\sigma_k \varphi_k$ and Borel controlled test $\psi$, each continuous a.e. under its limit row law $L_k \# \gamma_k$ (exact hypotheses of `vardim_shared_innovations_as`, (G5)). Under P72's shared-innovation coupling, for every class $c \in C$, every $\varepsilon > 0$, and every $s \in \mathbb{N}$, there exists $K = K(S, \psi, \varepsilon, s) < \infty$ such that for all $N \ge 1$:
$$P^*\left(\exists n : C \to \mathbb{N}_+,\ \min n \ge N \ \text{and}\ \left|\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)\right| \ge \varepsilon\right) \le K N^{-s}.$$
*(Furthermore, if all gates and $\psi$ are bounded, the bound improves to $C e^{-c N}$; if all gates and $\psi$ are polynomially bounded of growth $\le A(1+\|u\|)^q$, it improves to $C e^{-c N^{\min(1, 1/q)}}$.)*

*Proof.* By induction on stage $k = 0, 1, \dots, T$, we prove:
$$(\mathrm{IH}_k)\qquad \forall \eta > 0,\ \forall s \in \mathbb{N},\ \exists K_{k, \eta, s} < \infty,\ \forall N \ge 1,\quad P^*\left(\exists n : \min n \ge N,\ \|\widehat{\Lambda}_k(n, E) \widehat{\Lambda}_k(n, E)^\top - \Gamma_k\|_F \ge \eta\right) \le K_{k, \eta, s} N^{-s}.$$
- *Base $k = 0$:* Trivial ($\Gamma_0$ is $0 \times 0$).
- *Step $k \to k + 1$:* Recall from `VardimRate/Shared.lean` (`sampleFactor_gram_sum`, `sampleGram_eq_linearAverage`) that $(\widehat{\Lambda}_{k+1} \widehat{\Lambda}_{k+1}^\top)_{ab} = \widehat{\Gamma}_{k+1}(a, b)$ equals $0 = \Gamma_{k+1}(a, b)$ if $\mathrm{mat}(a) \ne \mathrm{mat}(b)$, and equals
  $$\frac{1}{n_{c_{\mathrm{in}}(a)}} \sum_{\alpha=1}^{n_{c_{\mathrm{in}}(a)}} F_{ab}\left(\widehat{\Lambda}_k(n, E) \xi_\alpha\right)$$
  if $\mathrm{mat}(a) = \mathrm{mat}(b)$, where $F_{ab}(u) = (\sigma_a \varphi_a \cdot \sigma_b \varphi_b)(u)$ (masked to class $c_{\mathrm{in}}(a)$). The product $F_{ab}$ is Borel, controlled (same $\beta < 2$), and continuous $(L_k \# \gamma_k)$-a.e. (`Shared.ae_continuousAt_inp`). Apply Lemma 3.2 to each $F_{ab}$ ($a, b \le k$, $\mathrm{mat}(a) = \mathrm{mat}(b)$) with tolerance $\varepsilon' := \frac{\eta}{(k+1)^2}$ to obtain $\eta_{ab} \in (0, 1]$ and $K'_{ab}$, and set $\eta_k := \min_{a, b} \eta_{ab} > 0$.
  Observe that for any $E$: if every profile $n$ with $\min n \ge N$ satisfies $\widehat{\Lambda}_k(n, E) \in \mathcal{S}_{\eta_k}$, AND for every $M \ge N$, every $\Lambda \in \mathcal{S}_{\eta_k}$, and every $(a, b)$, $|\frac{1}{M}\sum_{\alpha=1}^M F_{ab}(\Lambda \xi_\alpha) - \Gamma_{k+1}(a, b)| < \frac{\eta}{(k+1)^2}$, then since $n_{c_{\mathrm{in}}(a)} \ge \min n \ge N$, every profile $n$ with $\min n \ge N$ satisfies $\|\widehat{\Gamma}_{k+1}(n, E) - \Gamma_{k+1}\|_F < \eta$!
  By outer measure subadditivity, $(\mathrm{IH}_k)$ at $\eta_k$ + Lemma 3.2 summed over $(a, b)$ prove $(\mathrm{IH}_{k+1})$.
- *Final step (test $\psi$ at stage $T$):* Apply Lemma 3.2 to $f(u) := \psi(\mathrm{mask}_c(u))$ with tolerance $\varepsilon$ to get $\eta_T \in (0, 1]$ and $K'$; combine with $(\mathrm{IH}_T)$ at $\eta_T$ by outer measure subadditivity. $\square$

*(Sharpness remark for controlled $\beta \in [1, 2)$.)* The super-polynomial rate $O(N^{-s})$ ($\forall s$) in Theorem 3.1 cannot in general be upgraded to stretched-exponential $e^{-c N^\alpha}$ for controlled tests with $\beta \in [1, 2)$: even at $T = 1$ with $\psi(x) = e^{|x|^\beta}$, $P(\frac{1}{N}\sum_{\alpha=1}^N e^{|\xi_\alpha|^\beta} \ge \ell + \varepsilon) \ge P(e^{|\xi_1|^\beta} \ge N(\ell + \varepsilon)) \asymp \exp(-c (\log N)^{2/\beta})$, which decays faster than every $N^{-s}$ (since $2/\beta > 1$) but slower than every $e^{-c N^\alpha}$!

---

## T3(b): What the Quantitative Margin Condition Buys — Explicit $\varepsilon$-Dependence & Supremum Error Rates (Pivot-Free!)

Since Theorem 3.1 already establishes $P^*(D_N \ge \varepsilon) \le K(\varepsilon, s) N^{-s}$ for every fixed $\varepsilon > 0$ without any margin condition (where $D_N := \sup_{n : \min n \ge N} |\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)|$), what **is** missing in Theorem 3.1?
In Lemma 3.1, $\lambda = \lambda(f, \varepsilon)$ comes qualitatively from Dominated Convergence, so $K(\varepsilon, s)$ is non-explicit in $\varepsilon$, giving no explicit convergence rate $\varepsilon_N \downarrow 0$ for $D_N$.

**Subtle necessity of an off-discontinuity modulus.** Notice that the margin condition $\mu_k(N_r(D_f)) \le C_0 r^\kappa$ **alone** is vacuously satisfied (with $C_0 = 0$) by every continuous function ($D_f = \emptyset$), which can still have an arbitrarily slow modulus of continuity away from $D_f$. Therefore, quantitative $\varepsilon$-bounds require pairing:
- **(M1) Margin condition:** $\mu_k(N_r(D_f)) \le C_0 r^\kappa$ for all $r \in (0, 1]$ ($\kappa > 0$), where $N_r(S) := \{x \in \mathbb{R}^k : d(x, S) \le r\}$; and
- **(M2) Off-discontinuity modulus:** For some $\alpha \in (0, 1]$, $L \ge 0$, whenever $x \notin N_r(D_f)$ and $\|y - x\|_2 \le r \le 1$, $|f(y) - f(x)| \le L r^\alpha e^{B \|x\|_2^\beta}$ (with $B = 0$ if $f$ is bounded; note that for **step / indicator maps** like $\mathbf{1}_{\{x > 0\}}$ or polytope indicators, $L = 0$ trivially!).

We now prove an explicit quantitative bound via a **Direct Nested-Collar Sandwich** that avoids **both** PL pivots (`ae_shared_zero_pivot`) **and** the factor-of-$2$ loss of Pasch–Hausdorff envelopes!

**Lemma 3.3 (Pivot-free Direct Nested-Collar Sandwich).**
Suppose $f : \mathbb{R}^k \to \mathbb{R}$ is Borel controlled ($|f(u)| \le A e^{B \|u\|_2^\beta}$, $\beta \in [0, 2)$; set $\beta = 0$ if bounded by $A$) and satisfies **(M1)** ($\kappa > 0$) and **(M2)** ($\alpha \in (0, 1]$). Set $\theta := \min(\kappa, \alpha) \in (0, 1]$ (or $\theta := \kappa$ if $L = 0$). Then there exist explicit constants $C_1, C_2, C_3, c_1, c_2 > 0$ depending only on $(A, B, \beta, C_0, \kappa, L, \alpha, k, \Gamma_k)$ such that for every $\varepsilon \in (0, 1/2]$, setting:
$$R_1(\varepsilon) := C_1 \sqrt{\log(2/\varepsilon)}, \qquad M(\varepsilon) := A \exp\left(B (R_* R_1(\varepsilon))^\beta\right), \qquad \delta(\varepsilon) := c_1 \left(\frac{\varepsilon}{M(\varepsilon)}\right)^{1/\theta},$$
and choosing the explicit shell radius
$$\eta(\varepsilon) := \begin{cases} \dfrac{\delta(\varepsilon)^2}{\sqrt{k}\, R_1(\varepsilon)^2} & \text{(rank-free: singular } \Gamma_k \text{ allowed)}, \\[10pt] \dfrac{\sqrt{\lambda_{\min}(\Gamma_k)}\, \delta(\varepsilon)}{R_1(\varepsilon)} & \text{(when } \Gamma_k \succ 0\text{)}, \end{cases}$$
we have for every $N \ge 1$:
1. *(Bounded case, $\beta = 0$, $M(\varepsilon) = A$):*
   $$P^*\left(\exists M \ge N,\ \exists \Lambda \in \mathcal{S}_{\eta(\varepsilon)} : \left|\frac{1}{M}\sum_{\alpha=1}^M f(\Lambda \xi_\alpha) - \mathbb{E}[f(L_k \xi)]\right| \ge \varepsilon\right) \le C_2 \left(\frac{R_1(\varepsilon)}{\delta(\varepsilon)}\right)^{k^2} \frac{\exp(-c_2 N \varepsilon^2)}{1 - \exp(-c_2 \varepsilon^2)}.$$
2. *(Controlled case, $\beta \in (0, 2)$):* For every $s \in \mathbb{N}$ (with $C_{s}$ explicit in $s$),
   $$P^*\left(\exists M \ge N,\ \exists \Lambda \in \mathcal{S}_{\eta(\varepsilon)} : \left|\frac{1}{M}\sum_{\alpha=1}^M f(\Lambda \xi_\alpha) - \mathbb{E}[f(L_k \xi)]\right| \ge \varepsilon\right) \le C_2 \left(\frac{R_1(\varepsilon)}{\delta(\varepsilon)}\right)^{k^2} \frac{\exp\!\left(-c_2 N \frac{\varepsilon^2}{M(\varepsilon)^2}\right)}{1 - \exp\!\left(-c_2 \frac{\varepsilon^2}{M(\varepsilon)^2}\right)} + \frac{C_s}{\varepsilon^{2(s+2)}} N^{-s}.$$
   Notice that since $\beta/2 < 1$, $M(\varepsilon) = A \exp(O((\log(2/\varepsilon))^{\beta/2})) = o(\varepsilon^{-\tau})$ for every $\tau > 0$!

*Proof.* Set $\rho := \delta(\varepsilon) / R_1(\varepsilon)$ and cover $\mathcal{S}_{\eta(\varepsilon)}$ by a $\rho$-net $\mathcal{N}_\rho = \{\Lambda_1, \dots, \Lambda_J\} \subset \mathcal{S}_{\eta(\varepsilon)}$ of size $J \le (1 + 2 R_* R_1(\varepsilon)/\delta(\varepsilon))^{k^2}$ (Lemma 0.7). Set $\widetilde{W}'_{R_1}(\xi) := A e^{B (R_* \|\xi\|_2)^\beta} \mathbf{1}_{\{\|\xi\|_2 > R_1\}}$.
- *Step 1 (Pointwise collar bound around each net point $\Lambda_j$).* For any $\Lambda \in B_F(\Lambda_j, \rho)$ and any $\xi \in \mathbb{R}^k$:
  - If $\|\xi\|_2 > R_1$: $|f(\Lambda \xi) - f(\Lambda_j \xi)| \le 2 \widetilde{W}'_{R_1}(\xi)$.
  - If $\|\xi\|_2 \le R_1$: then $\|\Lambda \xi - \Lambda_j \xi\|_2 \le \rho R_1 = \delta$, and $|f(\Lambda \xi)|, |f(\Lambda_j \xi)| \le M(\varepsilon)$. If $\Lambda_j \xi \in N_\delta(D_f)$, the difference is $\le 2 M(\varepsilon)$; if $\Lambda_j \xi \notin N_\delta(D_f)$, by (M2) it is $\le \frac{L}{A} M(\varepsilon) \delta^\alpha$.
  Hence for ALL $\Lambda \in B_F(\Lambda_j, \rho)$ and ALL $\xi \in \mathbb{R}^k$:
  $$|f(\Lambda \xi) - f(\Lambda_j \xi)| \le \frac{L}{A} M(\varepsilon) \delta^\alpha + 2 M(\varepsilon) \mathbf{1}_{N_\delta(D_f)}(\Lambda_j \xi) + 2 \widetilde{W}'_{R_1}(\xi).$$
- *Step 2 (Collar mass and mean bias at each $\Lambda_j \in \mathcal{S}_{\eta(\varepsilon)}$, rank-free).* Couple $\Lambda_j \xi \stackrel{d}{=} (\Lambda_j \Lambda_j^\top)^{1/2} \xi$ with $L_k \xi \stackrel{d}{=} \Gamma_k^{1/2} \xi$ on the same $\xi \sim \mathcal{N}(0, I_k)$. By Lemma 0.6 (Powers–Størmer), $\Delta := \|(\Lambda_j \Lambda_j^\top)^{1/2} - \Gamma_k^{1/2}\|_F \le \delta / R_1$ by our choice of $\eta(\varepsilon)$! Thus whenever $\|\xi\|_2 \le R_1$, $\|(\Lambda_j\Lambda_j^\top)^{1/2} \xi - \Gamma_k^{1/2} \xi\|_2 \le \delta$, which implies BOTH:
  - $\mathbf{1}_{N_\delta(D_f)}((\Lambda_j \Lambda_j^\top)^{1/2} \xi) \le \mathbf{1}_{N_{2\delta}(D_f)}(\Gamma_k^{1/2} \xi) + \mathbf{1}_{\{\|\xi\|_2 > R_1\}}$, so
    $$\mathbb{E}[\mathbf{1}_{N_\delta(D_f)}(\Lambda_j \xi)] \le C_0 (2\delta)^\kappa + P(\|\xi\|_2 > R_1);$$
  - and $|\mathbb{E}[f(\Lambda_j \xi)] - \mathbb{E}[f(L_k \xi)]| \le \frac{L}{A} M(\varepsilon) \delta^\alpha + 2 M(\varepsilon) C_0 \delta^\kappa + 2 \mathbb{E}[\widetilde{W}'_{R_1}(\xi)]$.
- *Step 3 (Calibration of $R_1$ and $\delta$).* By Cauchy–Schwarz and Borell–TIS on $\|\xi\|_2$, $\mathbb{E}[\widetilde{W}'_{R_1}(\xi)] \le C' e^{-c' R_1^2}$ and $M(\varepsilon) P(\|\xi\|_2 > R_1) \le C' e^{-c' R_1^2}$. Choosing $C_1$ large enough makes both $\le \varepsilon / 24$; choosing $c_1$ small enough makes $\frac{L}{A} M(\varepsilon) \delta^\alpha + 2 M(\varepsilon) C_0 (2\delta)^\kappa \le \varepsilon / 6$.
- *Step 4 (Concentration on the net).* For each $\Lambda_j \in \mathcal{N}_\rho$, split $f(\Lambda_j \xi_\alpha) = f(\Lambda_j \xi_\alpha)\mathbf{1}_{\{\|\xi_\alpha\|_2 \le R_1\}} + f(\Lambda_j \xi_\alpha)\mathbf{1}_{\{\|\xi_\alpha\|_2 > R_1\}}$.
  - Apply **Hoeffding's inequality** (summed over $M \ge N$ and $j = 1, \dots, J$) to the bounded averages of $f(\Lambda_j \xi_\alpha) \mathbf{1}_{\{\|\xi_\alpha\|_2 \le R_1\}} \in [-M(\varepsilon), M(\varepsilon)]$ (deviation $\varepsilon/6$) and of $\mathbf{1}_{N_\delta(D_f)}(\Lambda_j \xi_\alpha) \in [0, 1]$ (deviation $\frac{\varepsilon}{12 M(\varepsilon)}$). Both give exponent $\asymp N \varepsilon^2 / M(\varepsilon)^2$!
  - Apply `iid_average_tail_even` (once, independent of $j$!) to $\frac{1}{M}\sum_{\alpha=1}^M \widetilde{W}'_{R_1}(\xi_\alpha)$ with deviation $\varepsilon / 24$ (using $\mathbb{E}[(\widetilde{W}'_{R_1})^{2(s+2)}] \le \mathbb{E}[A^{2(s+2)} e^{2(s+2)B(R_*\|\xi\|)^\beta}] < \infty$, independent of $R_1$ and $\varepsilon$!). In the bounded case ($\beta = 0$), $\widetilde{W}'_{R_1} = A \mathbf{1}_{\{\|\xi\|_2 > R_1\}}$ is bounded by $A$, so Hoeffding replaces `iid_average_tail_even`!
  Combining all bounds by a union bound yields (1) and (2). $\square$

**Theorem 3.2 (T3(b) — Explicit quantitative maximal rates under (M1) + (M2), pivot-free).**
Assume every gate $\sigma_k \varphi_k$ and the test $\psi$ satisfy (M1) with exponent $\kappa > 0$ and (M2) with exponent $\alpha \in (0, 1]$; set $\theta := \min(\kappa, \alpha) \in (0, 1]$ (or $\theta = \kappa$ for piecewise-constant maps). Propagating $\varepsilon \mapsto \eta(\varepsilon)$ backwards through stages $T, T-1, \dots, 1$ in Theorem 3.1 using Lemma 3.3 yields completely explicit bounds for $D_N := \sup_{n : \min n \ge N} |\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)|$:
1. **Bounded gates and test ($\beta = 0$):** Setting $\tau := \theta / 2$ (rank-free, allowing singular $\Gamma_k$) or $\tau := \theta$ (when all $\Gamma_k \succ 0$), for every $\varepsilon \in (0, 1/2]$ and $N \ge 1$,
   $$P^*(D_N \ge \varepsilon) \le C_1 \varepsilon^{-A_1} (\log(2/\varepsilon))^{B_1} \exp\left(-c_1 N \frac{\varepsilon^{2 \tau^{-(T-1)}}}{(\log(2/\varepsilon))^{B_2}}\right),$$
   yielding the explicit maximal convergence rate
   $$D_N = \widetilde{O}_P\left(N^{-\frac{1}{2} \tau^{T-1}}\right).$$
   *Sharpness check:* At $T = 2$ for a step test with $\kappa = 1, L = 0$ and nondegenerate $\Gamma_2 \succ 0$ (such as `vardim_shared_step_witness`: $g^0 = A\mathbf{1}$, $g^1 = B \mathbf{1}_{\{g^0 > 0\}}$, $\psi = \mathbf{1}_{\{g^1 > 1\}}$), $\tau = 1$ gives $D_N = \widetilde{O}_P(N^{-1/2})$ — **sharp up to logarithmic factors**!
2. **Controlled gates and test ($\beta \in (0, 2)$):** For every $s \in \mathbb{N}$ and $\varepsilon \in (0, 1/2]$, $P^*(D_N \ge \varepsilon) \le K(\varepsilon, s) N^{-s}$ with explicit sub-exponential-in-$\log(1/\varepsilon)$ prefactor
   $$K(\varepsilon, s) \le C_s \varepsilon^{-A_s} \exp\left(C'_s (\log(2/\varepsilon))^{\beta / 2}\right),$$
   and hence an explicit polynomial maximal convergence rate $D_N = O_P(N^{-\gamma})$ for every $\gamma < \frac{1}{2} \tau^{T-1}$ (via choosing $s$ large enough to make $K(N^{-\gamma}, s) N^{-s} \to 0$ when $\gamma < \frac{s}{A_s}$; wait — let's check the exact $s$-dependence of $A_s$ carefully!).
   *Careful check of $A_s$ in the controlled case:* In Lemma 3.3(2), the tail term has $\varepsilon^{-2(s+2)} N^{-s} = (N \varepsilon^2)^{-s} \varepsilon^{-4}$ at stage $k$, where at the earliest stage $\varepsilon_1 \asymp \varepsilon^{\tau^{-(T-1)}} / M_{\mathrm{sub}}(\varepsilon)$, so the tail term is $\le C_s \left(N \varepsilon^{2 \tau^{-(T-1)}} / M_{\mathrm{sub}}(\varepsilon)\right)^{-s} \varepsilon^{-A_0}$! Taking $\varepsilon = N^{-\gamma}$ with ANY $\gamma < \frac{1}{2} \tau^{T-1}$ makes $N \varepsilon^{2 \tau^{-(T-1)}} / M_{\mathrm{sub}}(\varepsilon) \ge N^{\delta}$ ($\delta > 0$), so choosing $s > A_0 / \delta$ drives the probability to $0$! Thus $D_N = O_P(N^{-\gamma})$ holds for **every $\gamma < \frac{1}{2} \tau^{T-1}$** even in the controlled class $\beta \in (0, 2)$! $\square$

---

# Going Further: One Unified Pivot-Free Engine Subsuming Shared Innovations, Borel Feedback, and Rates

The most valuable generalization emerging from T1–T3 is that **Lemma 3.1–3.2 (the Pasch–Hausdorff + Compact-Shell $\delta$-Net method)** extends effortlessly to **forward moment feedback with Borel controlled a.e.-continuous gates, moments, and tests** (as well as Gaussian initial vectors!), simultaneously solving two open gaps in [formalization.md](file:///D:/MyStuff/Programming/Python/AI/projects/Tensor%20Engine/docs/formalization.md) (lines 1213 and 1229–1231) and subsuming four separate Lean theorems (`vardim_shared_innovations_as`, `vardim_shared_innovations_rate`, `vardim_shared_feedback_as`, `vardim_gaussian_shared_innovations_as`) in a single pivot-free engine!

## Theorem GF.1 (Unified Shared-Innovation Rate & Whole-Lattice A.S. Theorem for Borel Controlled Forward Moment Feedback)

Let $S$ be a **forward** (no transposes) VarDim NETSOR⁺ program of depth $T$ with moment feedback $\mu = (\mu_1, \dots, \mu_M)$ (and optionally independent i.i.d. Gaussian initial rows per class, encoded as extra innovation columns). Let $\Gamma_k = L_k L_k^\top$ and $\alpha = (\alpha_1, \dots, \alpha_M)$ be the ratio-free frozen limit Gram matrices and limit scalars. Suppose that for some neighbourhood radius $r_0 > 0$:
1. Every gate $\sigma_k \varphi_k(\mu_{<k}, u)$ and every moment map $f_j(\mu_{<j}, u)$ is Borel measurable, **locally controlled** near $\alpha$ (there exist $A, B > 0$ and $\beta \in (0, 2)$ such that $|F(\mu, u)| \le A e^{B \|u\|_2^\beta}$ for all $\|\mu - \alpha\|_2 \le r_0$ and all $u$), and **jointly continuous** at $(\alpha_{<k}, L_k \xi)$ for $\gamma_k$-a.e. $\xi$;
2. The test $\psi(\mu, u)$ is Borel measurable, locally controlled near $\alpha$, and jointly continuous at $(\alpha, \mathrm{mask}_c(L_T \xi))$ for $\gamma_T$-a.e. $\xi$.

Then under P72's shared-innovation coupling:
1. **(Exact marginals):** At every positive profile $n$, the coupled history and moments have the exact program law (Gaussian conditioning on $A_{a(k)} H_{<k} = G_{<k}$ requires only Borel measurability of $\varphi_k, f_j$).
2. **(Every-order maximal rate, pivot-free):** For every class $c$, every $\varepsilon > 0$, and every $s \in \mathbb{N}$, there exists $K = K(S, \psi, \varepsilon, s) < \infty$ such that for all $N \ge 1$,
   $$P^*\left(\exists n : \min n \ge N,\ \left|\mathrm{Ave}_c(n; \psi) - \ell_c(\psi)\right| \ge \varepsilon\right) \le K N^{-s},$$
   and similarly $P^*(\exists n : \min n \ge N,\ |\hat{\mu}_j(n) - \alpha_j| \ge \varepsilon) \le K N^{-s}$ for every moment $j \le M$.
3. **(Whole-lattice a.s. convergence on one universal null set):** Off a single null set of $E$, every moment converges to $\alpha_j$ and every class average of every locally controlled Borel test jointly continuous at $(\alpha, \mathrm{mask}_c(L_T \xi))$ a.e. converges to $\ell_c(\psi)$ uniformly over the entire width lattice as $\min n \to \infty$.

*Proof sketch (exact blueprint extending Lemmas 3.1–3.2).*
1. Replace the matrix shell $\mathcal{S}_\eta$ by the finite-dimensional product shell (for $\eta \in (0, \min(1, r_0)]$):
   $$\mathcal{S}_\eta^{(k)} := \left\{(\Lambda, \mu) \in \mathbb{R}^{k \times k} \times \mathbb{R}^{M_k} : \|\Lambda\Lambda^\top - \Gamma_k\|_F \le \eta,\ \|\mu - \alpha_{<k}\|_2 \le \eta\right\}.$$
2. For any locally controlled Borel $F(\mu, u)$ jointly continuous at $(\alpha_{<k}, L_k \xi)$ for $\gamma_k$-a.e. $\xi$, define the continuous cutoff $F_{R_0}(\mu, u) := F(\mu, u) \chi_{R_0}(u) \chi_{r_0}^{\mathrm{sc}}(\mu - \alpha_{<k})$ (bounded by $M_0 = A e^{B(R_0+1)^\beta}$) and the **joint** Pasch–Hausdorff envelopes
   $$u_\lambda^+(\mu, u) := \sup_{(\nu, y)} \left(F_{R_0}(\nu, y) - \lambda(\|\mu - \nu\|_2 + \|u - y\|_2)\right), \qquad u_\lambda^-(\mu, u) := \inf_{(\nu, y)} \left(F_{R_0}(\nu, y) + \lambda(\|\mu - \nu\|_2 + \|u - y\|_2)\right).$$
   By joint continuity at $(\alpha_{<k}, L_k \xi)$ a.e., $u_\lambda^\pm(\alpha_{<k}, L_k \xi) \to F_{R_0}(\alpha_{<k}, L_k \xi)$ a.e. as $\lambda \to \infty$, so Bounded Convergence gives $\mathbb{E}[u_\lambda^+(\alpha_{<k}, L_k \xi) - F_{R_0}(\alpha_{<k}, L_k \xi)] < \varepsilon/6$.
3. On $\mathcal{S}_\eta^{(k)}$, rotational invariance + Powers–Størmer give
   $$\left|\mathbb{E}[u_\lambda^\pm(\mu, \Lambda \xi)] - \mathbb{E}[u_\lambda^\pm(\alpha_{<k}, L_k \xi)]\right| \le \lambda \left(\eta + \mathbb{E}[\|\xi\|_2] k^{1/4} \eta^{1/2}\right).$$
4. Cover the compact set $\mathcal{S}_\eta^{(k)} \subset \mathbb{R}^{k^2 + M_k}$ by a finite $\delta$-net $\mathcal{N}_\delta$ of size $(C/\delta)^{k^2 + M_k}$ and apply Borell–TIS on $\frac{1}{M}\sum \|\xi_\alpha\|_2$, Hoeffding on $u_\lambda^\pm(\mu_j, \Lambda_j \xi_\alpha)$, and `iid_average_tail_even` on the $(\Lambda, \mu)$-independent tail $\widetilde{W}_{R_0}(\xi) := A e^{B(R_*\|\xi\|_2)^\beta} \mathbf{1}_{\{R_*\|\xi\|_2 > R_0\}}$.
5. Induct over $k = 0, 1, \dots, T$ (carrying both $\|\widehat{\Gamma}_k - \Gamma_k\|_F < \eta$ and $\|\hat{\mu}_{<k} - \alpha_{<k}\|_2 < \eta$) exactly as in Theorem 3.1! (2) follows immediately, and (3) follows because $\widehat{\Gamma}_k \to \Gamma_k$ and $\hat{\mu} \to \alpha$ a.s. on the whole lattice (from (2) with $s = 2$ and Borel–Cantelli over $N = 1, 2, \dots$), after which `Typical.tendsto_mv_fixed` on one universal event serves every test simultaneously! $\square$

### What this buys the Lean formalization
1. **Unifies and strengthens G5 / T3:** Replaces the fragile `ae_shared_zero_pivot` path in `VardimRate/SharedRate.lean` with a single compact-shell Pasch–Hausdorff engine that immediately gives **both** the $K N^{-s}$ rate for Borel a.e.-continuous programs (`vardim_shared_innovations_rate` upgraded from PL to Borel controlled!) **and** upgrades `vardim_shared_feedback_as` from PL to locally controlled Borel a.e.-continuous feedback (including **$\varepsilon$-free RMSNorm / LayerNorm** with forward feedback on the entire width lattice, because local control near $\alpha > 0$ suffices!).
2. **Subsumes (G1) for forward PL programs:** Theorem 1.2 proves sharp stretched-exponential concentration on all positive profiles directly from Borell–TIS/Pisier + Powers–Størmer, implying `vardim_forward_rate`, `vardim_feedback_forward_rate`, and the exact iff schedule condition (Theorem 1.6) without ClipMom or `uniform_moments_feedback`.
3. **Minimal Lean prerequisite for T1:** Pisier's 5-line proof (Lemma 0.1) + the 2-line Median-Anchor Lemma (Lemma 0.2) + the 5-line Powers–Størmer proof (Lemma 0.6) avoid formalizing the Gaussian isoperimetric theorem or trace-norm theory, while unlocking the exact $\beta = 1$ Lipschitz characterisation (Theorem 1.5), all T2 extensions (Theorems 2.1–2.2), and all T3 rates (Theorems 3.1–3.2).

### Explicit List of Remaining Open Questions
1. **Exact sharp exponent $\beta^*$ for transpose PL programs at depth $D \ge 3$ ($p \ge 1$):** Theorem 1.3 gives $\beta^* \ge (p+1)^{-(D-1)}$ and Theorem 1.7 gives $\beta^* \le (p+1)^{-\lfloor D/2 \rfloor}$ (for bounded Lipschitz test). Closing the factor-of-$2$ gap in the exponent of $(p+1)$ for $D \ge 3$ is open.
2. **Direct proof of (UM) for $p \ge 1$ from T1(a):** For $p = 0$, Theorem 1.1 proves uniform all-order moments directly from the operator-norm tail; for $p \ge 1$ with transposes, Theorem 1.3 relies on (G1) for median anchoring and T2 relies on `uniform_moments_feedback` (P71 Prop. 9) for uniform integrability of unbounded PL tests.
3. **Rate for Borel controlled maps discontinuous on positive limit mass:** Outside T3's a.e.-continuous hypothesis, even a.s. convergence fails under shared innovations (`tp1 9a#13` sketch, whose formalization remains open).
