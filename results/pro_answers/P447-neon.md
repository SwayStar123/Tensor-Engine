# P447: Corrected Parameter-Controlled NETSOR⊤⁺ Master Theorem (G5b), Complete Proofs, Counterexamples, and Lean 4 Plan

Every mathematical statement below is labelled **[Proved]** or **[Heuristic]** (no numerical claims are used), with explicit hypotheses and explicit constants. Throughout, $\mathbb{R}^d = (\mathrm{Fin}\,d \to \mathbb{R})$ carries the $\ell_\infty$ norm $\|x\| = \|x\|_\infty := \max_{i < d} |x_i|$ (with $\|x\|_\infty = 0$ for $d = 0$), matching Mathlib's `Pi.norm_def` used in [`Reg.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Reg.lean) and [`MDefs.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/General/X/MDefs.lean). We write $\gamma_k := \mathrm{stdPi}\,k = \mathcal{N}(0, I_k)$ and $\mathbb{P}_n$ for `matsLaw M n` (or `Limits.weightLaw n k` on the resampled space, as indicated).

---

## Executive Summary of Results

| Target | Verdict | Headline Result |
|---|---|---|
| **T1** | **True — strengthened** **[Proved]** | Main theorem proved in probability under `RankStableG` for the **local-in-$m$, polynomial-in-$u$ semantic class $\mathcal{A}_{\mathrm{loc}}$** (weakening global growth to local growth near $m^*$, capturing $x/m$, $x\,m^{-1/2}$, and all TP III parameter-controlled maps). Sharpness of joint a.e. continuity for `LocReg` proved. External $\Theta_n$ in tests works with **any** dependence for all $\mathcal{A}_{\mathrm{loc}}$ tests (generalising P70 Lemma 1); in internal inputs, works iff $\Theta_n \perp W_n$ (or encoded as moments), and **fails** for anticipative $\Theta_n$ even at full rank with no transposes (Kronecker counterexample). |
| **T2** | **True — unified** **[Proved]** | Proved an **unconditional eventwise $O(n^{-2})$ decomposition off the rank-failure event $B_n$** (`InvSqRate` off $B_n$), with explicit constant $1944\, C^4 2^{4p}(1 + K(4p-1)!!)\varepsilon^{-4} n^{-2}$ in `lln_param_reg_rate`. This simultaneously yields: (i) `ProbRate` under `RankStableG`, (ii) **complete convergence** (a.s. under every coupling) under `RankStableI SummableRate`, (iii) $O(n^{-2})$ tails under `RankStableI InvSqRate`, and (iv) **a.s. convergence on any given coupled space under Yang's eventual a.s. rank condition and a.s. external $\Theta_n$ alone, without summability** (whereas complete convergence fails without summability by P70 §4). |
| **T3(a)** | **True — strengthened** **[Proved]** | For $\mathcal{A}_{\mathrm{loc}}$, `DegMomentFree` implies not only `RankStableG` but **`RankStableI InvSqRate`** (hence complete convergence and a.s. under every coupling). |
| **T3(b)** | **False in general** **[Proved]** | **Explicit 3-use (and 4-use bounded-test) counterexample** with all maps everywhere continuous (all $C^\infty$ except $\varphi_2(u)=\operatorname{sgn}(u)|u|^{1/4}$), TP III parameter-controlled at $m^*$, and one moment-reading zero-limit-pivot use: $\frac{1}{n}\sum_i (g^2_i)^4 \xrightarrow{\mathbb{P}} +\infty \ne 0$ and $\frac{1}{n}\sum_i e^{-(g^3_i)^2} \xrightarrow{\mathbb{P}} 0 \ne 1$. **Strongest true rank-free replacements** proved: (R1) iff `MomBdd(G)`; (R2) unconditional for `OneOrientation` (NETSOR⁺, any polynomial degree); (R3) unconditional with arbitrary transposes for linear-growth inputs ($p_a \le 1$) and quadratic-growth tests ($p \le 2$) — sharp at exponent $2$. |
| **T4** | **Complete** **[Proved]** | Exact delta vs. Lean's existing theorems, hypothesis mapping from TP III, and 7 minimal necessity counterexamples (one per hypothesis). |
| **T5** | **True** **[Proved]** | Forward-only (`OneOrientation`) TP I controlled-growth class $\mathcal{A}_{\mathrm{ctrl}}$ ($|φ| \le A e^{B\|u\|^\beta}$, $\beta < 2$): `LocRegCtrl`, explicit Young-inequality $L^4$ constant $1944 A^4 2^{K/2} \exp(K C_*(4B,\beta)) \varepsilon^{-4} n^{-2}$, rate/a.s. theorem off $B_n$, and **unconditional rank-free** convergence in probability via P76 Theorem B. |
| **T6** | **Complete** | Dependency-ordered 8-module Lean 4 formalisation plan matching the exact types in `Programs/NonSmooth`, `Programs/Rate`, and `ProgramsAS`. |

---

## Target T1: Semantic Class $\mathcal{A}$ / $\mathcal{A}_{\mathrm{loc}}$, `LocReg.comp_cont`, and Main Theorem

### 1.1 Definitions: Global Class $\mathcal{A}$ and Local-in-$m$ Class $\mathcal{A}_{\mathrm{loc}}$

Fix a `GenX` program $(M, \mathrm{mat}, \mathrm{tr}, \sigma, \varphi, \psi)$ of horizon $K$, with `thetaStarG` $\theta^*_k := \mathrm{thetaStarG}(\mathrm{mat}, \mathrm{tr}, \sigma, \varphi, \psi, K, k)$, stored limit moments $m^*_b := \mathrm{pg}\,\theta^*_K\,4\,b\,b$ ($b < K$) and $m^*_K := \int \psi_K(m^*_{<K}; Z^{<K}(\xi))\,d\gamma_K(\xi)$, and stage-$a$ limit row map $Z^{<a}(\xi) := \mathrm{zG}_a(\theta^*_a, \xi)$ for $\xi \in \mathbb{R}^a$. For any $f : \mathbb{R}^a \times \mathbb{R}^a \to \mathbb{R}$, identify it with its stacked map $\tilde f : \mathbb{R}^{2a} \to \mathbb{R}$, $\tilde f(m \,\Vert\, u) := f(m; u)$, where $m \,\Vert\, u = \mathrm{Fin.append}\,m\,u$.

- **Polynomial growth (`PolyBdd`):** $g : \mathbb{R}^r \to \mathbb{R}$ is polynomially bounded with constants $(C_g, p_g)$ ($C_g \ge 0$, $p_g \in \mathbb{N}$) if $|g(x)| \le C_g (1 + \|x\|_\infty)^{p_g}$ for all $x \in \mathbb{R}^r$.
- **Class $\mathcal{A}$ (global polynomial growth):** At stage $a$, $f : \mathbb{R}^a \times \mathbb{R}^a \to \mathbb{R}$ belongs to $\mathcal{A}_a$ if:
  1. $\tilde f$ is Borel measurable on $\mathbb{R}^{2a}$;
  2. $\tilde f$ is `PolyBdd` on $\mathbb{R}^{2a}$: $\exists C \ge 0, p \in \mathbb{N}$ such that $|f(m; u)| \le C(1 + \|(m, u)\|_\infty)^p$ for all $(m, u)$;
  3. $\tilde f$ is jointly continuous at $(m^*_{<a}; Z^{<a}(\xi))$ for $\gamma_a$-a.e. $\xi \in \mathbb{R}^a$.
  A `GenX` program $(\varphi, \psi)$ is in $\mathcal{A}$ (at horizon $K$) if $\varphi_a \in \mathcal{A}_a$ for all $a < K$ and $\psi_b \in \mathcal{A}_b$ for all $b \le K$.
- **Class $\mathcal{A}_{\mathrm{loc}}$ (local-in-$m$, polynomial-in-$u$ growth — the weaker, sharper class):** Replace (2) by:
  2$'$. $\exists \delta > 0, C \ge 0, p \in \mathbb{N}$ such that
  $$|f(m; u)| \le C(1 + \|u\|_\infty)^p \qquad \forall m \in \mathbb{R}^a \text{ with } \|m - m^*_{<a}\|_\infty \le \delta,\quad \forall u \in \mathbb{R}^a.$$
  (Same definition for a moment-reading test $f : \mathbb{R}^{K+1} \times \mathbb{R}^K \to \mathbb{R}$ at $(m^*_{\le K}; Z^{<K}(\xi))$, or a row-only test $f : \mathbb{R}^K \to \mathbb{R}$ at $Z^{<K}(\xi)$, where $\delta$ is vacuous.)

Note that $\mathcal{A} \subsetneq \mathcal{A}_{\mathrm{loc}}$: on $\|m - m^*_{<a}\|_\infty \le 1$, $(1 + \|(m, u)\|_\infty)^p \le (1 + \|m^*_{<a}\|_\infty + 1)^p (1 + \|u\|_\infty)^p$, while $u/m$ and $u\,m^{-1/2}$ (at $m^* > 0$) lie in $\mathcal{A}_{\mathrm{loc}} \setminus \mathcal{A}$.

---

### 1.2 Part T1(a): Open-Ball Oscillation and `LocReg.comp_cont`

For any $g : \mathbb{R}^r \to \mathbb{R}$ and $(x, \rho) \in \mathbb{R}^r \times \mathbb{R}$, define in $\mathbb{R}$ (with Mathlib's convention $\mathrm{sSup}\,\emptyset = 0$):
$$S_g(x, \rho) := \sup\big(g(B_\infty(x, \rho))\big), \qquad \omega_g(x, \rho) := S_g(x, \rho) + S_{-g}(x, \rho),$$
where $B_\infty(x, \rho) := \{y \in \mathbb{R}^r : \|y - x\|_\infty < \rho\}$.

**Lemma 1.1 (`osc_properties`, joint Borel measurability, bound, and convergence at continuity points) [Proved].**
*Let $g : \mathbb{R}^r \to \mathbb{R}$ satisfy $|g(y)| \le C_g (1 + \|y\|_\infty)^{p_g}$ for all $y \in \mathbb{R}^r$ (no measurability of $g$ needed for (i)–(iv)). Then:*
1. *(Joint Borel measurability)* For every $t \in \mathbb{R}$, the set $U_t := \{(x, \rho) \in \mathbb{R}^r \times \mathbb{R} : \rho > 0 \text{ and } S_g(x, \rho) > t\}$ is open in $\mathbb{R}^r \times \mathbb{R}$. Consequently, $S_g$ and $\omega_g : \mathbb{R}^r \times \mathbb{R} \to \mathbb{R}$ are jointly Borel measurable.
2. *(Nonnegativity and domination)* For all $(x, \rho) \in \mathbb{R}^r \times \mathbb{R}$, $\omega_g(x, \rho) \ge 0$. Whenever $\rho > 0$ and $\|y - x\|_\infty < \rho$,
   $$|g(y) - g(x)| \le \omega_g(x, \rho).$$
3. *(Polynomial bound)* Whenever $\rho > 0$,
   $$0 \le \omega_g(x, \rho) \le 2 C_g (1 + \|x\|_\infty + \rho)^{p_g}.$$
4. *(Vanishing at continuity points)* If $g$ is continuous at $x \in \mathbb{R}^r$ and $\rho_j > 0$ with $\rho_j \to 0$, then $\omega_g(x, \rho_j) \to 0$ as $j \to \infty$.

*Proof.*
- *(1)* Fix $(x_0, \rho_0) \in U_t$. Since $\rho_0 > 0$, $x_0 \in B_\infty(x_0, \rho_0) \ne \emptyset$. For every $y \in B_\infty(x_0, \rho_0)$, $\|y\|_\infty \le \|x_0\|_\infty + \rho_0$, so $|g(y)| \le C_g(1 + \|x_0\|_\infty + \rho_0)^{p_g}$; hence $g(B_\infty(x_0, \rho_0))$ is bounded above and nonempty. Since $S_g(x_0, \rho_0) > t$, there exists $y_0 \in B_\infty(x_0, \rho_0)$ with $g(y_0) > t$. Let $\eta := \frac{1}{2}(\rho_0 - \|y_0 - x_0\|_\infty) > 0$. For any $(x, \rho) \in B_\infty(x_0, \eta) \times (\rho_0 - \eta, \rho_0 + \eta)$:
  - $\rho > \rho_0 - \eta = \frac{1}{2}(\rho_0 + \|y_0 - x_0\|_\infty) > 0$, and
  - $\|y_0 - x\|_\infty \le \|y_0 - x_0\|_\infty + \|x_0 - x\|_\infty < \|y_0 - x_0\|_\infty + \eta = \rho_0 - \eta < \rho$, so $y_0 \in B_\infty(x, \rho)$.
  Because $g(B_\infty(x, \rho))$ is bounded above, $S_g(x, \rho) \ge g(y_0) > t$, so $(x, \rho) \in U_t$. Thus $U_t$ is open in $\mathbb{R}^r \times \mathbb{R}$.
  For $\rho \le 0$, $B_\infty(x, \rho) = \emptyset$, so $S_g(x, \rho) = \mathrm{sSup}\,\emptyset = 0$. Hence for every $t \in \mathbb{R}$,
  $$\{(x, \rho) \in \mathbb{R}^r \times \mathbb{R} : S_g(x, \rho) > t\} = U_t \cup \big((\mathbb{R}^r \times (-\infty, 0]) \cap \{(x, \rho) : t < 0\}\big),$$
  a union of an open set and either a closed set or $\emptyset$, hence Borel. Since open rays $(t, \infty)$ generate $\mathcal{B}(\mathbb{R})$, $S_g$ is jointly Borel measurable. Replacing $g$ by $-g$ (which satisfies the same bound) shows $S_{-g}$ is jointly Borel, hence $\omega_g = S_g + S_{-g}$ is jointly Borel.
- *(2)* If $\rho \le 0$, $\omega_g(x, \rho) = 0 + 0 = 0$. If $\rho > 0$, $x \in B_\infty(x, \rho)$ gives $g(x) \le S_g(x, \rho)$ and $-g(x) \le S_{-g}(x, \rho)$, so $\omega_g(x, \rho) \ge 0$. If $\|y - x\|_\infty < \rho$, then both $y, x \in B_\infty(x, \rho)$, so $g(y) - g(x) \le S_g(x, \rho) + S_{-g}(x, \rho) = \omega_g(x, \rho)$ and $g(x) - g(y) \le S_g(x, \rho) + S_{-g}(x, \rho) = \omega_g(x, \rho)$, proving $|g(y) - g(x)| \le \omega_g(x, \rho)$.
- *(3)* For $\rho > 0$ and $y \in B_\infty(x, \rho)$, $g(y) \le C_g(1 + \|x\|_\infty + \rho)^{p_g}$ and $-g(y) \le C_g(1 + \|x\|_\infty + \rho)^{p_g}$. Taking suprema over the nonempty set $B_\infty(x, \rho)$ and adding yields $\omega_g(x, \rho) \le 2 C_g (1 + \|x\|_\infty + \rho)^{p_g}$.
- *(4)* Given $\varepsilon > 0$, continuity of $g$ at $x$ gives $\eta > 0$ such that $\|y - x\|_\infty < \eta \implies |g(y) - g(x)| < \varepsilon/2$. For all $j$ large enough that $0 < \rho_j \le \eta$, every $y \in B_\infty(x, \rho_j)$ satisfies $g(y) \le g(x) + \varepsilon/2$ and $-g(y) \le -g(x) + \varepsilon/2$. Taking suprema over the nonempty set $B_\infty(x, \rho_j)$ and adding gives $0 \le \omega_g(x, \rho_j) \le \varepsilon$. $\square$

**Lemma 1.2 (`LocReg.comp_cont`) [Proved].**
*Let $\Theta$ be a seminormed additive commutative group, $\theta_0 \in \Theta$, $K, r \in \mathbb{N}$. Suppose:*
- *for each $i \in \mathrm{Fin}\,r$, $F_i : \Theta \to \mathbb{R}^K \to \mathbb{R}$ satisfies `LocReg F_i θ₀` with witnesses $(C_i, p_i, D_i)$;*
- *$g : \mathbb{R}^r \to \mathbb{R}$ is Borel measurable, satisfies $|g(x)| \le C_g (1 + \|x\|_\infty)^{p_g}$ for all $x \in \mathbb{R}^r$ ($C_g \ge 0$, $p_g \in \mathbb{N}$), and is continuous at $F(\theta_0, e) := (F_i(\theta_0, e))_{i < r}$ for $\gamma_K$-a.e. $e \in \mathbb{R}^K$.*

*Then $G(\theta, e) := g(F(\theta, e))$ satisfies `LocReg G θ₀`, with explicit witnesses:*
$$C_a := \sum_{i < r} C_i, \qquad P := \sum_{i < r} p_i, \qquad C' := 2^{p_g + 1} C_g (1 + C_a)^{p_g}, \qquad p' := P p_g,$$
$$\rho_j(e) := \sum_{i < r} |D_{i,j}(e)| + \frac{1}{j+1}, \qquad D'_j(e) := \omega_g\big(F(\theta_0, e),\, \rho_j(e)\big).$$

*Proof.* We check every clause of `LocReg` in [`Reg.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Reg.lean#L24-L30). Note $C_a \ge 0$, $C' \ge 0$, and for every $i < r$, $p_i \le P$ and $1 + \|e\| \ge 1$, so $(1 + \|e\|)^{p_i} \le (1 + \|e\|)^P$.
1. *Measurability of $G(\theta_0, \cdot)$:* $e \mapsto F(\theta_0, e)$ is Borel measurable by `measurable_pi_iff`, and $g$ is Borel, so $G(\theta_0, \cdot) = g \circ F(\theta_0, \cdot)$ is Borel.
2. *Growth for $\|\theta - \theta_0\| \le 1$:* For each $i < r$, $|F_i(\theta, e)| \le C_i (1 + \|e\|)^{p_i} \le C_a (1 + \|e\|)^P$, hence $\|F(\theta, e)\|_\infty \le C_a (1 + \|e\|)^P$. Since $1 \le (1 + \|e\|)^P$, $1 + \|F(\theta, e)\|_\infty \le (1 + C_a)(1 + \|e\|)^P$, giving
   $$|G(\theta, e)| \le C_g (1 + C_a)^{p_g} (1 + \|e\|)^{P p_g} \le C' (1 + \|e\|)^{p'}.$$
3. *Measurability of $D'_j$:* Each $D_{i,j}$ is Borel, so $\rho_j$ is Borel, hence $e \mapsto (F(\theta_0, e), \rho_j(e))$ is Borel into $\mathbb{R}^r \times \mathbb{R}$. Composing with the jointly Borel map $\omega_g$ (Lemma 1.1(1)) shows $D'_j$ is Borel.
4. *Polynomial bound on $D'_j$:* For all $j, e$, $\rho_j(e) \ge \frac{1}{j+1} > 0$, and
   $$\rho_j(e) = \sum_{i < r} |D_{i,j}(e)| + \frac{1}{j+1} \le \sum_{i < r} C_i (1 + \|e\|)^{p_i} + 1 \le (C_a + 1)(1 + \|e\|)^P.$$
   Together with $\|F(\theta_0, e)\|_\infty \le C_a (1 + \|e\|)^P$, we get $1 + \|F(\theta_0, e)\|_\infty + \rho_j(e) \le 2(1 + C_a)(1 + \|e\|)^P$. By Lemma 1.1(2)–(3),
   $$|D'_j(e)| = D'_j(e) \le 2 C_g \big(2(1 + C_a)(1 + \|e\|)^P\big)^{p_g} = C' (1 + \|e\|)^{p'}.$$
5. *Envelope domination for $\|\theta - \theta_0\| \le \frac{1}{j+1}$:* For every $i < r$,
   $$|F_i(\theta, e) - F_i(\theta_0, e)| \le D_{i,j}(e) \le |D_{i,j}(e)| \le \sum_{k < r} |D_{k,j}(e)| < \rho_j(e).$$
   Taking the maximum over $i < r$ (and noting $0 < \frac{1}{j+1} = \rho_j(e)$ when $r = 0$) gives the strict inequality $\|F(\theta, e) - F(\theta_0, e)\|_\infty < \rho_j(e)$. By Lemma 1.1(2), $|G(\theta, e) - G(\theta_0, e)| \le \omega_g(F(\theta_0, e), \rho_j(e)) = D'_j(e)$.
6. *a.e. convergence $D'_j(e) \to 0$:* Intersect the $\gamma_K$-a.e. continuity event of $g$ at $F(\theta_0, e)$ with the finite intersection $\bigcap_{i < r} \{e : D_{i,j}(e) \to 0\}$ (`ae_all_iff`). On this $\gamma_K$-full-measure set, $\rho_j(e) > 0$ and $\rho_j(e) \to 0$, so Lemma 1.1(4) gives $D'_j(e) \to 0$. $\square$

---

### 1.3 Sharpness of Class $\mathcal{A}$ for the `LocReg` Engine

**Proposition 1.3 (Sharpness of joint a.e. continuity for `LocReg`) [Proved].**
*Suppose $\varphi_0, \dots, \varphi_{a-1}$ are in $\mathcal{A}$, so every coordinate of $\mathrm{stG}_a$ is `LocReg` at $\theta^*_a$. Let $\varphi_a : \mathbb{R}^a \times \mathbb{R}^a \to \mathbb{R}$ be arbitrary. Then for $\gamma_a$-a.e. $e \in \mathbb{R}^a$, the map $\theta \mapsto \varphi_a(m(\theta); \mathrm{zG}_a(\theta, e))$ on `ParG a` is continuous at $\theta^*_a$ **if and only if** $\tilde\varphi_a$ is jointly continuous at $(m^*_{<a}; Z^{<a}(e))$.*

*Proof.* ($\Leftarrow$) Immediate since $\theta \mapsto (m(\theta), \mathrm{zG}_a(\theta, e))$ is continuous at $\theta^*_a$ for $\gamma_a$-a.e. $e$ (as each coordinate is `LocReg`, hence has envelopes $D_j(e) \to 0$ a.e.).
($\Rightarrow$) Let $e \in \mathbb{R}^a$ satisfy $e_c \ne 0$ for all $c < a$ and $\theta \mapsto \mathrm{stG}_a(\theta, e)$ continuous at $\theta^*_a$ (a $\gamma_a$-full-measure set). Let $(m^{(k)}, u^{(k)}) \to (m^*_{<a}, Z^{<a}(e))$ in $\mathbb{R}^a \times \mathbb{R}^a$. Construct $\theta^{(k)} \in \mathrm{ParG}\,a$ by keeping slots $1$ ($h = 0$), $2$ ($c$), $3$ ($\lambda$), and off-diagonal entries of slot $0$ ($L_{cs}, s < c$) fixed at $\theta^*_a$, setting slot $4$ diagonal entries to $m^{(k)}_b$, and defining the diagonal entries $L^{(k)}_{cc}$ recursively for $c = 0, \dots, a-1$: since $h^{(k)} = 0$, $\mathrm{aRow}_c(\theta^{(k)}, e) = e_c \ne 0$, and in `newG` ([`MDefs.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/General/X/MDefs.lean#L69-L72)) we have
$$\mathrm{zG}_a(\theta^{(k)}, e)_c = B_c(\theta^{(k)}_{<c}, e) + L^{(k)}_{cc}\, e_c,$$
where $B_c$ depends only on stages $< c$. Setting $L^{(k)}_{cc} := (u^{(k)}_c - B_c(\theta^{(k)}_{<c}, e))/e_c$ yields $\mathrm{zG}_a(\theta^{(k)}, e)_c = u^{(k)}_c$ exactly; inductively $\theta^{(k)}_{<c} \to \theta^*_c$, hence $B_c(\theta^{(k)}_{<c}, e) \to B_c(\theta^*_c, e) = Z^c(e) - L^*_{cc} e_c$, so $L^{(k)}_{cc} \to L^*_{cc}$. Thus $\theta^{(k)} \to \theta^*_a$ in `ParG a`, $m(\theta^{(k)}) = m^{(k)}$, and $\mathrm{zG}_a(\theta^{(k)}, e) = u^{(k)}$. Continuity of $\theta \mapsto \varphi_a(m(\theta); \mathrm{zG}_a(\theta, e))$ at $\theta^*_a$ therefore forces $\varphi_a(m^{(k)}; u^{(k)}) \to \varphi_a(m^*_{<a}; Z^{<a}(e))$. $\square$

*Why the proof cannot go further without extra structural hypotheses:* Any `LocReg` function $F(\theta, e)$ satisfies $\sup_{\|\theta-\theta_0\| \le 1/(j+1)} |F(\theta, e) - F(\theta_0, e)| \le D_j(e) \to 0$ a.e., which forces $\theta \mapsto F(\theta, e)$ to be continuous at $\theta_0$ a.e.; by Proposition 1.3 this is equivalent to joint a.e. continuity on $\mathbb{R}^{2a}$. Growth in $u$ cannot go past polynomial in NETSOR⊤⁺ because $\dot Z$ terms feed $\varphi_a$ back into $Z^{>a}$ (see T4 §4.4), whereas growth in $m$ **can** be weakened to local near $m^*$ ($\mathcal{A}_{\mathrm{loc}}$, §1.6 below).

---

### 1.4 Part T1(b): Main Theorem for Class $\mathcal{A}$ (In Probability)

**Theorem 1.4 (`netsorA_master`, `netsorA_moments`) [Proved].**
*Let $(\varphi, \psi)$ be a `GenX` program in class $\mathcal{A}$ at horizon $K$, and assume `RankStableG mat tr σ φ ψ K`. Then:*
1. *Every empirical parameter up to stage $K$ converges in probability to `thetaStarG`, and every moment converges in probability: for all $b \le K$,*
   $$m_b = \mathrm{momF}\,\psi\,(\mathrm{gvarsT}\,n\,K\,W)\,b \;\xrightarrow{\mathbb{P}}\; m^*_b = \int \psi_b(m^*_{<b}; Z^{<b}(\xi))\,d\gamma_b(\xi).$$
2. *For every test $f : \mathbb{R}^K \to \mathbb{R}$ that is Borel, `PolyBdd`, and continuous at $Z^{<K}(\xi)$ for $\gamma_K$-a.e. $\xi$ (and more generally every moment-reading test $f : \mathbb{R}^{K+1} \times \mathbb{R}^K \to \mathbb{R}$ in $\mathcal{A}$ at $(m^*_{\le K}; Z^{<K}(\xi))$),*
   $$\frac{1}{n}\sum_{i=1}^n f(m_{\le K}; g_i) \;\xrightarrow{\mathbb{P}}\; \int f(m^*_{\le K}; Z^{<K}(\xi))\,d\gamma_K(\xi).$$

*Proof (exact diff from [`NonSmooth/RowReg.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean), [`Master.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Master.lean), [`Thm.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Thm.lean)).*
Every step of the `NonSmooth` proof is reused **verbatim** except the following four surgical substitutions:
1. **Measurability (`meas_xM_A`, `measurable_momF_A`, `measurable_inp_zG`):** Use the joint Borel measurability clause of $\mathcal{A}$ directly instead of `PExpr.measurable_eval`. Exact resampling (`resampleGen_law`) and the row-map identity (`rowInv_all`) need only `Meas (xM σ φ ψ)` and are completely unchanged.
2. **Stage lifting of continuity (`contAt_lift` replacing `kink_lift` / `kinkAt_restP`):** For $a \le k \le K$, `ptAt θ*_k a = limPtA a ∘ Fin.init^{k-a}` and `(stdPi k).map (Fin.init^{k-a}) = stdPi a` (iterating `Programs.stdPi_map_init`). By `ae_of_ae_map`, `ContinuousAt (stacked (φ a)) (limPtA a ξ)` for $\gamma_a$-a.e. $\xi$ transfers directly to `ContinuousAt (stacked (φ a)) (ptAt θ*_k a ξ)` for $\gamma_k$-a.e. $\xi$ (no measurability of the continuity set is even required by `ae_of_ae_map`, though it is $G_\delta$ hence Borel).
3. **Regularity of inputs and row map (`locReg_inpM_A`, `locReg_stGA`, `locReg_mom_zGA`):** In [`RowReg.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean#L120-L229), replace `LocReg.eval` by `LocReg.comp_cont` (Lemma 1.2) applied to $g = \tilde\varphi_a$ (resp. $\tilde\psi_b$, $\tilde f$) and the $2a$ `LocReg` arguments `(pg θ 4 b b)_{b < a}` and `(stG θ e c 0)_{c < a}`. All algebraic row-map lemmas (`locReg_eg`, `locReg_sg`, `locReg_aRow`, `locReg_gamRow`, `locReg_newGM`, `locReg_pgM`, `LocReg.comp_map`) are untouched.
4. **Stage induction (`thetaHatA_cvp`) and readout (`netsorA_master`, `netsorA_moments`):** Identical line-for-line to `thetaHatPW_cvp` and `netsorPW_master_stage`/`netsorPW_moments`, applying `lln_param_reg` to the `LocReg` functions from step 3. (In fact, T2 proves the strictly stronger `RateIdeal I 2` and off-$B_n$ $O(n^{-2})$ versions by the same induction, of which Theorem 1.4 is the `I = ProbRate` instance.) $\square$

---

### 1.5 Part T1(c): Corollaries (TP III Parameter Control, `PExpr`, `JointPL`)

**Corollary 1.5 (Parameter control + a.e. frozen continuity $\implies \mathcal{A}_{\mathrm{loc}}$; P70 (18)–(19)) [Proved].**
*Let $\varphi : \mathbb{R}^a \times \mathbb{R}^a \to \mathbb{R}$ be jointly Borel, parameter-controlled at $m^* \in \mathbb{R}^a$ in TP III's sense ($|\varphi(m^*; u)| \le C_0(1 + \|u\|)^{p_0}$, $|\varphi(m; u) - \varphi(m^*; u)| \le f(m)\bar\varphi(u)$ with $|\bar\varphi(u)| \le \bar C(1 + \|u\|)^{\bar p}$, $f : \mathbb{R}^a \to [0, \infty]$ continuous at $m^*$ with $f(m^*) = 0$), and assume $u \mapsto \varphi(m^*; u)$ is continuous at $Z^{<a}(\xi)$ for $\gamma_a$-a.e. $\xi$. Then $\varphi \in \mathcal{A}_{\mathrm{loc}}$ at $(m^*; Z^{<a})$.*

*Proof.*
- *(Local-in-$m$ polynomial-in-$u$ bound):* By continuity of $f$ at $m^*$ with $f(m^*) = 0$, there exists $\delta > 0$ such that $\|m - m^*\|_\infty \le \delta \implies f(m) \le 1$. Then for all $\|m - m^*\|_\infty \le \delta$ and all $u \in \mathbb{R}^a$,
  $$|\varphi(m; u)| \le |\varphi(m^*; u)| + f(m)\bar\varphi(u) \le (C_0 + \bar C)(1 + \|u\|_\infty)^{\max(p_0, \bar p)}.$$
- *(Joint continuity at $(m^*; u_0)$ whenever $u \mapsto \varphi(m^*; u)$ is continuous at $u_0$):* Given $\varepsilon > 0$, pick $\eta_1 \in (0, 1]$ such that $\|u - u_0\|_\infty < \eta_1 \implies |\varphi(m^*; u) - \varphi(m^*; u_0)| < \varepsilon/2$. On $B_\infty(u_0, \eta_1)$, $\bar\varphi(u) \le \bar C(2 + \|u_0\|_\infty)^{\bar p} =: M$. Pick $\eta_2 > 0$ such that $\|m - m^*\|_\infty < \eta_2 \implies f(m) < \frac{\varepsilon}{2(M + 1)}$. Then for $\|(m, u) - (m^*, u_0)\|_\infty < \min(\eta_1, \eta_2)$,
  $$|\varphi(m; u) - \varphi(m^*; u_0)| \le f(m)\bar\varphi(u) + |\varphi(m^*; u) - \varphi(m^*; u_0)| < \frac{\varepsilon}{2} + \frac{\varepsilon}{2} = \varepsilon.$$
Applying Theorem 1.7 below recovers P70 (18) with internal moments in full generality (without assuming $f$ is globally bounded or polynomially bounded in $m$). $\square$

**Corollary 1.6 (`PExpr` with `WF` + `NoKinkAtom` $\subset \mathcal{A}$, and `JointPL` $\subset \mathcal{A}$) [Proved].**
1. *For any $e : \mathrm{PExpr}\,d$ with $e.\mathrm{WF}$, $e.\mathrm{eval}$ is Borel (`PExpr.measurable_eval`), `PolyBdd` (`PB.eval` with `PB.coord`), and if $e.\mathrm{NoKinkAtom}\,\mu\,u$ holds then $e.\mathrm{eval}$ is continuous at $u(\omega)$ for $\mu$-a.e. $\omega$.*
   *Proof.* Define by recursion `kinkZero : PExpr d → Set (Fin d → ℝ)`: `kinkZero (.var _) = ∅`, `kinkZero (.comp _ args) = ⋃ i, kinkZero (args i)`, `kinkZero (.step κ) = kinkZero κ ∪ {x | κ.eval x = 0}`. By structural induction on $e$: (a) $x \notin \mathrm{kinkZero}\,e \implies \mathrm{ContinuousAt}\,e.\mathrm{eval}\,x$ (for `.comp g args`, $g$ is pseudo-Lipschitz hence continuous; for `.step κ`, `heav` is locally constant hence continuous at every nonzero real $\kappa.\mathrm{eval}\,x \ne 0$); (b) $e.\mathrm{NoKinkAtom}\,\mu\,u \implies \mu(u^{-1}(\mathrm{kinkZero}\,e)) = 0$ (finite union of null sets). Thus `netsor_piecewise_master_theorem` is a direct corollary of Theorem 1.4.
2. *Every `JointPL` map is everywhere continuous (hence Borel and jointly continuous everywhere) and satisfies $|f(m; u)| \le (|f(0; 0)| + |L|)(1 + \|(m, u)\|_\infty)^{p+1}$, hence belongs to $\mathcal{A}$.* $\square$

---

### 1.6 Part T1(d): Singular Moment Normalisations ($x/m$, $x\,m^{-1/2}$) via Clamp Reduction

We use the **clamp reduction** (Option B), which leaves `LocReg` (radius $1$) and `LocReg.comp_cont` completely untouched, works for **every** `RateIdeal I 2` simultaneously (T1 and T2), and avoids circularity by a stagewise induction on `PivotsOKI`. *(Option A—generalising `LocReg`'s radius to $\delta > 0$—is less clean because `LocReg.comp_cont` would have to separate $e$-independent moment coordinates from $e$-dependent row coordinates.)*

For $m_0 \in \mathbb{R}^a$ and $\delta > 0$, define the 1-Lipschitz coordinatewise clamp onto $\overline{B}_\infty(m_0, \delta)$:
$$\mathrm{clamp}_{m_0, \delta}(m)_b := \max\big(m_{0, b} - \delta,\; \min(m_{0, b} + \delta,\, m_b)\big).$$
Given a `GenX` program $(\varphi, \psi)$ in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$ with local radii $\delta_a > 0$ ($a < K$) and $\delta'_b > 0$ ($b \le K$), set
$$\delta_{\min} := \min\big(\{\delta_a : a < K\} \cup \{\delta'_b : b \le K\}\big) > 0,$$
and define the clamped program $(\tilde\varphi, \tilde\psi)$ by
$$\tilde\varphi_a(m; u) := \varphi_a\big(\mathrm{clamp}_{m^*_{<a}, \delta_{\min}}(m);\, u\big), \qquad \tilde\psi_b(m; u) := \psi_b\big(\mathrm{clamp}_{m^*_{<b}, \delta_{\min}}(m);\, u\big).$$

**Theorem 1.7 (Clamp reduction for $\mathcal{A}_{\mathrm{loc}}$ in any `RateIdeal I 2`) [Proved].**
*Let $I$ satisfy `RateIdeal I 2` (in particular `ProbRate`, `SummableRate`, `InvSqRate`). Let $(\varphi, \psi)$ be in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$ and assume `RankStableI I mat tr σ φ ψ K`. Then:*
1. *$(\tilde\varphi, \tilde\psi)$ belongs to the global class $\mathcal{A}$ at horizon $K$, has the exact same limit parameters `thetaStarG` and limit row map `zG` at every stage $k \le K$, and satisfies `RankStableI I mat tr σ φ̃ ψ̃ K`.*
2. *The event $E_K^{\mathrm{bad}} := \{W : \exists b < K,\; |\tilde m_b(W) - m^*_b| \ge \delta_{\min}\}$ satisfies $I(\lambda n \Rightarrow \mathbb{P}_n(E_K^{\mathrm{bad}}))$. Off $E_K^{\mathrm{bad}}$, the executed arrays and moments of $(\varphi, \psi)$ and $(\tilde\varphi, \tilde\psi)$ agree pathwise: $g^{<K}(W) = \tilde g^{<K}(W)$ and $m_b(W) = \tilde m_b(W)$ for all $b \le K$.*
3. *Consequently, every moment $m_b$ ($b \le K$) and every test $f \in \mathcal{A}_{\mathrm{loc}}$ (with radius $\delta_f > 0$ at $m^*_{\le K}$) converges to its limit with rate `CvI I`.*

*Proof.*
- *Membership in $\mathcal{A}$ and identical limits:* $\mathrm{clamp}$ is continuous, so $\tilde\varphi_a, \tilde\psi_b$ are jointly Borel. Since $\|\mathrm{clamp}_{m^*_{<a}, \delta_{\min}}(m) - m^*_{<a}\|_\infty \le \delta_{\min} \le \delta_a$ for all $m$, $|\tilde\varphi_a(m; u)| \le C_a(1 + \|u\|_\infty)^{p_a} \le C_a(1 + \|(m, u)\|_\infty)^{p_a}$ globally (and likewise for $\tilde\psi_b$). Because $\mathrm{clamp}_{m^*_{<a}, \delta_{\min}}(m^*_{<a}) = m^*_{<a}$, induction on $k \le K$ gives $\tilde\theta^*_k = \theta^*_k$ and $\tilde{\mathrm{zG}}_k(\theta^*_k, \xi) = \mathrm{zG}_k(\theta^*_k, \xi)$. Because $\mathrm{clamp}_{m^*_{<a}, \delta_{\min}}(m) = m$ on the open box $B_\infty(m^*_{<a}, \delta_{\min})$, $\tilde\varphi_a$ agrees with $\varphi_a$ on the open neighbourhood $B_\infty(m^*_{<a}, \delta_{\min}) \times \mathbb{R}^a$ of $(m^*_{<a}; Z^{<a}(\xi))$, preserving joint continuity at $(m^*_{<a}; Z^{<a}(\xi))$ a.e.
- *Pathwise agreement off $E_u^{\mathrm{bad}}$:* Let $E_u^{\mathrm{bad}} := \{W : \exists b < u,\; |\tilde m_b(W) - m^*_b| \ge \delta_{\min}\}$. If $W \notin E_u^{\mathrm{bad}}$, induction on $a \le u$ gives: for $a = 0$, $m_{<0} = \tilde m_{<0}$ (empty), so $\tilde x^0 = x^0$, $\tilde g^0 = g^0$, $\tilde m_0 = m_0$; assuming agreement below $a$, for every $b < a \le u$ we have $|\tilde m_b - m^*_b| < \delta_{\min}$, so $\mathrm{clamp}(\tilde m_{<a}) = \tilde m_{<a} = m_{<a}$, hence $\tilde x^a = x^a$ (and for $a < u$, $\tilde g^a = g^a$ and $\tilde m_a = m_a$; at $a = u = K$, $\tilde m_K = m_K$). In particular, off $E_u^{\mathrm{bad}}$, $\widetilde{\mathrm{empPivot}}_u(W) = \mathrm{empPivot}_u(W)$ (since `empPivot` at stage $u$ depends only on $x^0, \dots, x^u$ and $g^0, \dots, g^{u-1}$).
- *Non-circular transfer of `PivotsOKI I`:* We prove `PivotsOKI I mat tr σ φ̃ ψ̃ K u` by induction on $u = 0, \dots, K$. Base $u = 0$ is vacuous. Assuming `PivotsOKI I` up to $u < K$, apply the global class-$\mathcal{A}$ theorem in rate ideal $I$ (Theorem 2.2 below, which at stage $u$ needs only `PivotsOKI I` up to $u$) to $(\tilde\varphi, \tilde\psi)$: every stored clamped moment $\tilde m_b$ ($b < u$) satisfies `CvI I` to $m^*_b$. Hence $E_u^{\mathrm{bad}} \subseteq \bigcup_{b < u} \{|\tilde m_b - m^*_b| \ge \delta_{\min}\}$ has probability sequence in $I$. For any $u$ with $L^*_{uu} = 0$ used later before $K$,
  $$\{\widetilde{\mathrm{empPivot}}_u \ne 0\} \subseteq E_u^{\mathrm{bad}} \cup \{\mathrm{empPivot}_u \ne 0\},$$
  both in $I$ (the second by `RankStableI I` of $(\varphi, \psi)$), advancing `PivotsOKI I` to $u + 1$.
- *Conclusion:* At $u = K$, we have `PivotsOKI I` up to $K$ (equivalently `RankStableI I` for $(\tilde\varphi, \tilde\psi)$), $E_K^{\mathrm{bad}} \in I$, and $\tilde m_b \to m^*_b$ with rate $I$ for all $b \le K$. For any test $f \in \mathcal{A}_{\mathrm{loc}}$ with radius $\delta_f > 0$, clamp $f$ to $\tilde f(m; u) := f(\mathrm{clamp}_{m^*_{\le K}, \delta_f}(m); u) \in \mathcal{A}$; then $\{|\frac{1}{n}\sum f(m_{\le K}; g_i) - \mathbb{E} f| \ge \varepsilon\}$ is covered by $E_K^{\mathrm{bad}} \cup \{|\tilde m_K - m^*_K| \ge \delta_f\} \cup \{|\frac{1}{n}\sum \tilde f(\tilde m_{\le K}; \tilde g_i) - \mathbb{E} f| \ge \varepsilon\}$, all three in $I$. $\square$

*Application to normalisations:* For $u / m$ or $u \cdot m^{-1/2}$ (with Lean's $0^{-1} = 0$ and `Real.sqrt`, both jointly Borel on $\mathbb{R}^2$) when $m^* > 0$, take $\delta := m^*/2 > 0$: on $|m - m^*| \le \delta$ we have $m \ge m^*/2 > 0$, so $|u/m| \le \frac{2}{m^*}(1 + |u|)$ and $|u\,m^{-1/2}| \le \sqrt{2/m^*}(1 + |u|)$, and both are continuous on $(0, \infty) \times \mathbb{R}$, hence in $\mathcal{A}_{\mathrm{loc}}$.

---

### 1.7 Part T1(e): External Parameters $\Theta_n \to \mathring\Theta$

We establish two sharp positive results and a new full-rank counterexample showing the exact boundary.

**Proposition 1.8 (External $\Theta_n$ in the final test — arbitrary dependence on $W_n$) [Proved].**
*Suppose the internal program $(\varphi, \psi) \in \mathcal{A}_{\mathrm{loc}}$ satisfies convergence (in probability, in `RateIdeal I 2`, or a.s. on a given space $(\Omega, \mathbb{P})$) for all $\mathcal{A}_{\mathrm{loc}}$ row-only tests. Let $\Theta_n \to \mathring\Theta \in \mathbb{R}^l$ in the same mode (arbitrary dependence of $\Theta_n$ on $W_n$). Then $\frac{1}{n}\sum_{i=1}^n f(g_i; \Theta_n) \to \mathbb{E} f(Z; \mathring\Theta)$ in the same mode whenever either:*
1. *(P70 Lemma 1 route)* $f(u; \Theta)$ is parameter-controlled at $\mathring\Theta$ (with $|\bar f(u)| \le \bar C(1+\|u\|)^{\bar p}$) and $u \mapsto f(u; \mathring\Theta) \in \mathcal{A}$; **or**
2. *(General $\mathcal{A}_{\mathrm{loc}}$ test route, strictly weaker)* $f : \mathbb{R}^K \times \mathbb{R}^l \to \mathbb{R}$ is jointly Borel, $|f(u; \Theta)| \le C(1 + \|u\|_\infty)^p$ for $\|\Theta - \mathring\Theta\|_\infty \le \delta$, and jointly continuous at $(Z(\xi); \mathring\Theta)$ for $\gamma_K$-a.e. $\xi$.

*Proof.*
- *(1)* By P70 Lemma 1, $|\frac{1}{n}\sum_i f(g_i; \Theta_n) - \frac{1}{n}\sum_i f(g_i; \mathring\Theta)| \le f_{\mathrm{ctrl}}(\Theta_n) \cdot \frac{1}{n}\sum_i \bar C(1 + \|g_i\|_\infty)^{\bar p}$. The continuous test $\bar C(1 + \|u\|_\infty)^{\bar p}$ and the frozen test $f(\cdot; \mathring\Theta)$ both lie in $\mathcal{A}$, so both averages converge in the given mode while $f_{\mathrm{ctrl}}(\Theta_n) \to 0$.
- *(2)* For $0 < r \le \delta/3$, define the cube-averaged oscillation envelope
  $$U_r(u) := \frac{1}{(2r)^K} \int_{[-r, r]^K} \omega_f\big((u + w, \mathring\Theta),\, 2r\big)\,dw \qquad (\text{with } U_r := \omega_f((\cdot, \mathring\Theta), 2r) \text{ if } K = 0),$$
  where $\omega_f$ is the open-$\ell_\infty$-ball oscillation on $\mathbb{R}^K \times \mathbb{R}^l$ (Lemma 1.1). Then:
  - *Domination:* For every $w \in (-r, r)^K$ and every $\Theta$ with $\|\Theta - \mathring\Theta\|_\infty < r$, both $(u, \Theta)$ and $(u, \mathring\Theta)$ lie in $B_\infty((u + w, \mathring\Theta), 2r)$, so $|f(u; \Theta) - f(u; \mathring\Theta)| \le \omega_f((u + w, \mathring\Theta), 2r)$. Averaging over $w \in [-r, r]^K$ yields $|f(u; \Theta) - f(u; \mathring\Theta)| \le U_r(u)$.
  - *Upper bound and continuity:* For $w \in [-r, r]^K$, $B_\infty((u+w, \mathring\Theta), 2r) \subseteq B_\infty((u, \mathring\Theta), 3r)$, so $0 \le U_r(u) \le \omega_f((u, \mathring\Theta), 3r) \le 2C(1 + \delta + \|u\|_\infty)^p$. Changing variables $z = u + w$, the symmetric difference of $u + [-r, r]^K$ and $u_0 + [-r, r]^K$ has Lebesgue measure $\le 2K(2r)^{K-1}\|u - u_0\|_\infty$ for $\|u - u_0\|_\infty \le r$, while $\omega_f \le M_0$ on $u_0 + [-2r, 2r]^K$; hence $|U_r(u) - U_r(u_0)| \le \frac{K M_0}{r} \|u - u_0\|_\infty$. Thus $U_r$ is **locally Lipschitz** (everywhere continuous, hence in $\mathcal{A}$!).
  - *Vanishing:* At every joint continuity point $(u, \mathring\Theta)$, $\omega_f((u, \mathring\Theta), 3r) \to 0$ as $r \downarrow 0$, so by dominated convergence $\mathbb{E}[U_r(Z)] \to 0$.
  - *Transfer:* On $\{\|\Theta_n - \mathring\Theta\|_\infty < r\}$, $|\frac{1}{n}\sum_i f(g_i; \Theta_n) - \frac{1}{n}\sum_i f(g_i; \mathring\Theta)| \le \frac{1}{n}\sum_i U_r(g_i)$. Choosing $r \in (0, \delta/3]$ with $\mathbb{E}[U_r(Z)] < \varepsilon/4$ yields
    $$\left\{\left|\frac{1}{n}\sum_i f(g_i; \Theta_n) - \mathbb{E} f(Z; \mathring\Theta)\right| \ge \varepsilon\right\} \subseteq \{\|\Theta_n - \mathring\Theta\|_\infty \ge r\} \cup \left\{\left|\frac{1}{n}\sum_i U_r(g_i) - \mathbb{E} U_r(Z)\right| \ge \frac{\varepsilon}{4}\right\} \cup \left\{\left|\frac{1}{n}\sum_i f(g_i; \mathring\Theta) - \mathbb{E} f(Z; \mathring\Theta)\right| \ge \frac{\varepsilon}{2}\right\},$$
    giving `CvP` / `CvI I`. For a.s. convergence on $(\Omega, \mathbb{P})$, take $r_j = \delta/(3(j+1))$ ($j \in \mathbb{N}$), intersect the countable family of a.s. events for $U_{r_j}$, $f(\cdot; \mathring\Theta)$, and $\Theta_n \to \mathring\Theta$, and let $j \to \infty$. $\square$

**Proposition 1.9 (External $\Theta_n$ read by internal inputs: exact sufficient conditions) [Proved].**
*Let $\varphi_a(m_{<a}, \Theta; u)$ and $\psi_b(m_{<b}, \Theta; u)$ belong to $\mathcal{A}_{\mathrm{loc}}$ at $(m^*, \mathring\Theta; Z)$ (uniformly polynomial in $u$ on $\|m - m^*\|_\infty \le \delta$, $\|\Theta - \mathring\Theta\|_\infty \le \delta$). Then the master theorem holds (in prob, in `RateIdeal I 2`, and a.s. on the given space as in Theorem 2.3) in each of the following cases:*
1. *(Independence at each width)* $\Theta_n \perp W_n$ for every $n$, $\Theta_n \to \mathring\Theta$ in the corresponding mode, and rank stability holds for the $\Theta_n$-driven program.
   *Proof:* By independence, conditioning on $\Theta_n = \vartheta$ preserves the Gaussian law `matsLaw M n` of $W_n$, so Tonelli + `resampleGen_law` gives $\mathrm{Law}(G_n(W_n, \Theta_n), \Theta_n) = \mathrm{Law}(\mathrm{resGen}_{\Theta_n}(E_n), \Theta_n)$ with $E_n \perp \Theta_n$. Enlarging the parameter space to $\mathrm{ParG}\,k \times \mathbb{R}^l$ (clamping both $m$ and $\Theta$ onto $\overline{B}_\infty((m^*, \mathring\Theta), \delta_{\min})$), `lln_param_reg_I` and Theorem 2.3's $\vartheta$-uniform $O(n^{-2})$ off-$B_n$ bound apply verbatim.
2. *(Encoding as internal moments)* $\Theta_n = H(m_{<a})$ for a Borel map $H$ continuous at $m^*_{<a}$ (then $\varphi_a(m_{<a}, H(m_{<a}); u) \in \mathcal{A}_{\mathrm{loc}}$ directly).
3. *(Linear-input / quadratic-test regime — arbitrary anticipative $\Theta_n$)* If every $\varphi_a$ has at most linear growth in $u$ ($p_a \le 1$) and every $\psi_b, f$ has at most quadratic growth in $u$ ($p \le 2$), then **arbitrary dependence** of $\Theta_n(W_n) \to \mathring\Theta$ works even **without** `RankStableG` (proved in Theorem 3.3(R3) below, since the frozen-comparison proof never uses exact resampling on the executed program). $\square$

**Counterexample 1.10 (Failure of anticipative external $\Theta_n$ in internal inputs — full rank, no transposes, class $\mathcal{A}$, TP III parameter-controlled, polynomial test) [Proved].**
*Without independence $\Theta_n \perp W_n$, internal external parameters fail even for a full-rank, forward-only (`OneOrientation`), single-matrix, linear-growth, TP III parameter-controlled class-$\mathcal{A}$ program with a polynomial test $u^4$ (and bounded $C^\infty$ 1-Lipschitz test $e^{-u^2}$ after one quadratic layer) and deterministic rate $\|\Theta_n\|_\infty \le n^{-1/8}$.*

*Construction and verification:* Take one matrix $W \in \mathbb{R}^{n \times n}$ with iid $\mathcal{N}(0, 1)$ entries, $A = W/\sqrt{n}$, and $\Theta = (\Theta_1, \Theta_2) \in \mathbb{R}^2$ with $\mathring\Theta = (0, 0)$.
- **Use 0** ($A$, $\sigma_0 = 1$): $\varphi_0 \equiv 1$, so $g^0 = A\mathbf{1} \sim \mathcal{N}(0, I_n)$.
- **Use 1** ($A$, $\sigma_1 = 1$, same orientation, **full rank**):
  $$\varphi_1(\Theta_1, \Theta_2; u) := u + \mathbf{1}\{\Theta_2 \ne 0\}\,\Theta_1 \cos(u / \Theta_2).$$
  *Hypotheses check:* $\varphi_1$ is jointly Borel; $|\varphi_1(\Theta; u)| \le |u| + |\Theta_1|$ (linear growth); $|\varphi_1(\Theta; u) - \varphi_1(0; u)| \le |\Theta_1| \cdot 1$ for all $(\Theta, u)$ (TP III parameter-controlled at $(0, 0)$ with $f(\Theta) = |\Theta_1|$ and $\bar\varphi \equiv 1$, hence uniformly jointly continuous at $(0, 0; u)$ for **every** $u \in \mathbb{R}$). At $\mathring\Theta = (0, 0)$, $\varphi_1(0; u) = u$, so the limit Gram matrix of $(X^0, X^1) = (1, Z^0)$ is $I_2$: $L^*_{00} = L^*_{11} = 1$ (**`NonDegenerateG`**), $Z^0, Z^1 \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1)$, and $\mathbb{E}[(Z^1)^4] = 3$.
- **Choice of $\Theta_n(W)$:** Set $\Theta_{1, n} := n^{-1/8}$ (deterministic). Since $g^0 \sim \mathcal{N}(0, I_n)$ has a density on $\mathbb{R}^n$, the event $G_{\text{indep}} := \{g^0_1, \dots, g^0_n \text{ are } \mathbb{Q}\text{-linearly independent}\}$ has $\mathbb{P}(G_{\text{indep}}) = 1$ (complement is a countable union of rational hyperplanes). On $G_{\text{indep}}$, set $\alpha := (g^0_1/(2\pi), \dots, g^0_n/(2\pi))$. For every $k \in \mathbb{Z}^n \setminus \{0\}$, $k \cdot \alpha \ne 0$, so by Weyl's criterion $\frac{1}{T - n}\int_n^T e^{2\pi i t (k \cdot \alpha)}\,dt = \frac{e^{2\pi i T (k\cdot\alpha)} - e^{2\pi i n(k\cdot\alpha)}}{2\pi i(T-n)(k\cdot\alpha)} \to 0$ as $T \to \infty$. Thus $\{t\alpha \bmod 1 : t > n\}$ is dense in $\mathbb{T}^n$, so by continuity of $t \mapsto \cos(t g^0_j)$ there exists a rational $q \in (0, 1/n) \cap \mathbb{Q}$ with $\cos(g^0_j / q)\operatorname{sgn}(W_{1j}) \ge 1/2$ for all $j = 1, \dots, n$. Fix an enumeration of $(0, 1/n) \cap \mathbb{Q}$ and let $\Theta_{2, n}(W)$ be the first such $q$ (and $0$ off $G_{\text{indep}}$). Then $\Theta_{2, n}$ is explicitly Borel measurable, and $\|\Theta_n(W)\|_\infty \le n^{-1/8} \to 0$ deterministically (complete and a.s.).
- **Failure of the master theorem:** Look at coordinate $1$ of $g^1 = A x^1$:
  $$g^1_1 = (A g^0)_1 + \frac{n^{-1/8}}{\sqrt{n}}\sum_{j=1}^n W_{1j} \cos(g^0_j / \Theta_{2,n}) \ge (A g^0)_1 + \frac{n^{-1/8}}{2\sqrt{n}}\sum_{j=1}^n |W_{1j}|.$$
  Direct calculation gives $\mathbb{E}[((A g^0)_1)^2] = \frac{1}{n^2}\mathbb{E}[(W_{11}^2 + W_{11}\sum_{k\ge 2} W_{1k} + \sum_{j \ge 2} W_{1j}\sum_k W_{jk})^2] \le 3(\frac{3}{n^2} + \frac{1}{n} + 1) \le 15$, so $|(A g^0)_1| = O_{\mathbb{P}}(1)$. Meanwhile $\frac{1}{n}\sum_{j=1}^n |W_{1j}| \to \sqrt{2/\pi} > 0.79$ a.s., so with probability $\to 1$ we have $g^1_1 \ge \frac{1}{3} n^{3/8}$, whence
  $$\frac{1}{n}\sum_{i=1}^n (g^1_i)^4 \ge \frac{1}{n}(g^1_1)^4 \ge \frac{1}{81} n^{1/2} \xrightarrow{\mathbb{P}} +\infty \ne 3 = \mathbb{E}[(Z^1)^4].$$
  Adding Use 2 ($g^2 = B(g^1)^2$ with independent $B = W_2/\sqrt{n}$) makes $g^2 \mid W \sim \mathcal{N}(0, \sigma_n^2 I_n)$ with $\sigma_n^2 = \frac{1}{n}\sum_i (g^1_i)^4 \xrightarrow{\mathbb{P}} +\infty$, so even the bounded $C^\infty$ 1-Lipschitz test $e^{-u^2}$ fails: $\frac{1}{n}\sum_i e^{-(g^2_i)^2} \xrightarrow{\mathbb{P}} 0 \ne (1 + 6)^{-1/2} = \mathbb{E}[e^{-(Z^2)^2}]$. *(Compare P70 §11, where the test $\mathbf{1}_B$ was discontinuous; here every input and test is in $\mathcal{A}$ and TP III parameter-controlled.)* $\square$

---

## Target T2: Rates, Complete Convergence, Yang's Bridge, and A.S. Without Summability

### 2.1 Explicit Fourth-Moment Rate for `lln_param_reg`

**Lemma 2.1 (`lln_param_reg_rate` and `lln_param_reg_I`) [Proved].**
*Let $F : \Theta \to \mathbb{R}^K \to \mathbb{R}$ satisfy `LocReg F θ₀` with witnesses $(C, p, D)$, let $\hat\theta_n : \mathbb{R}^{n \times K} \to \Theta$ be arbitrary (any dependence on the rows $E_1, \dots, E_n \stackrel{\text{iid}}{\sim} \gamma_K$), and let $R_n \subseteq \mathbb{R}^{n \times K}$ be any measurable event. Fix $\varepsilon > 0$. Since $\mathbb{E}|D_j(\xi)| \to 0$ by dominated convergence, there exists $j \in \mathbb{N}$ such that $\mathbb{E}|D_j(\xi)| \le \varepsilon/3$. For any such $j$ and every $n \ge 1$:*
$$\mathbb{P}\!\left(\left\{\left|\frac{1}{n}\sum_{i=1}^n F(\hat\theta_n, E_i) - \mathbb{E} F(\theta_0, \xi)\right| \ge \varepsilon\right\} \setminus R_n\right)$$
$$\le \mathbb{P}\!\left(\left\{\|\hat\theta_n - \theta_0\| \ge \frac{1}{j+1}\right\} \setminus R_n\right) + \frac{1539\,\mathbb{E}[F(\theta_0, \xi)^4] + 405\,\mathbb{E}[D_j(\xi)^4]}{\varepsilon^4 n^2}$$
$$\le \mathbb{P}\!\left(\left\{\|\hat\theta_n - \theta_0\| \ge \frac{1}{j+1}\right\} \setminus R_n\right) + \frac{1944\, C^4\, 2^{4p}\big(1 + \mathbb{E}[\|\xi\|_\infty^{4p}]\big)}{\varepsilon^4 n^2},$$
*where $\mathbb{E}[\|\xi\|_\infty^{4p}] \le K \cdot (4p - 1)!!$ for $p \ge 1$ (and $0$ for $p = 0$).*

*In particular, for **any** rate ideal $I$ satisfying `RateIdeal I 2` (in [`Rate/Defs.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Rate/Defs.lean#L26-L30): `ProbRate`, `SummableRate`, `InvSqRate`), if $\forall \delta > 0,\; I(\lambda n \Rightarrow \mathbb{P}(\|\hat\theta_n - \theta_0\| \ge \delta))$, then*
$$\mathrm{CvI}\;I\;(\mathrm{weightLaw}\,\cdot\,K)\;\left(\frac{1}{n}\sum_{i=1}^n F(\hat\theta_n, E_i)\right)\;\big(\mathbb{E} F(\theta_0, \xi)\big).$$

*Proof.* Off $R_n$, if $\|\hat\theta_n - \theta_0\| < \frac{1}{j+1}$, $\left|\frac{1}{n}\sum_i |D_j(E_i)| - \mathbb{E}|D_j|\right| < \frac{\varepsilon}{3}$, and $\left|\frac{1}{n}\sum_i F(\theta_0, E_i) - \mathbb{E} F(\theta_0, \xi)\right| < \frac{\varepsilon}{3}$, then by the triangle inequality and $|F(\hat\theta_n, E_i) - F(\theta_0, E_i)| \le D_j(E_i) \le |D_j(E_i)|$,
$$\left|\frac{1}{n}\sum_{i=1}^n F(\hat\theta_n, E_i) - \mathbb{E} F(\theta_0, \xi)\right| \le \frac{1}{n}\sum_{i=1}^n |D_j(E_i)| + \left|\frac{1}{n}\sum_{i=1}^n F(\theta_0, E_i) - \mathbb{E} F(\theta_0, \xi)\right| < \left(\frac{\varepsilon}{3} + \frac{\varepsilon}{3}\right) + \frac{\varepsilon}{3} = \varepsilon.$$
Thus the LHS event is contained in $(\{\|\hat\theta_n - \theta_0\| \ge \frac{1}{j+1}\} \setminus R_n) \cup E_2 \cup E_3$. By [`Rate.lln_pi_fourth`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Rate/Fourth.lean#L92-L96) with $\delta = \varepsilon/3$ ($\delta^{-4} = 81 \varepsilon^{-4}$), for any $\psi \in L^4(\gamma_K)$ with $\mu = \mathbb{E}\psi$:
- $\mathbb{E}[(\psi - \mu)^2] = \mathbb{E}[\psi^2] - \mu^2 \le \mathbb{E}[\psi^2]$, so $3(\mathbb{E}[(\psi - \mu)^2])^2 \le 3(\mathbb{E}[\psi^2])^2 \le 3\mathbb{E}[\psi^4]$ by Cauchy–Schwarz.
- For general real $\psi$ ($\psi = F(\theta_0, \cdot)$): $(a - b)^4 \le 8(a^4 + b^4)$ (convexity of $t \mapsto t^4$) and $|\mu|^4 \le \mathbb{E}[\psi^4]$ give $\mathbb{E}[(\psi - \mu)^4] \le 16\mathbb{E}[\psi^4]$, hence numerator $\le 19\mathbb{E}[\psi^4]$ and $81 \times 19 = 1539$.
- For nonnegative $\psi$ ($\psi = |D_j|$): $a, b \ge 0 \implies (a - b)^4 \le \max(a, b)^4 \le a^4 + b^4$, so $\mathbb{E}[(\psi - \mu)^4] \le 2\mathbb{E}[\psi^4]$, hence numerator $\le 5\mathbb{E}[\psi^4]$ and $81 \times 5 = 405$.
- Summing: $1539 + 405 = 1944$. By `LocReg`, $|F(\theta_0, \xi)|^4, |D_j(\xi)|^4 \le C^4(1 + \|\xi\|_\infty)^{4p} \le C^4 2^{4p}(1 + \|\xi\|_\infty^{4p})$, and for $p \ge 1$, $\mathbb{E}[\|\xi\|_\infty^{4p}] \le \sum_{c < K} \mathbb{E}[|\xi_c|^{4p}] = K(4p - 1)!!$.
The `CvI I` conclusion follows immediately from `hI.add` and `hI.ofReal_inv_sq` (taking $R_n = \emptyset$), since $j$ depends only on $(F, \varepsilon)$ and not on $n$. $\square$

---

### 2.2 Rate-Ideal Stage Induction and Unconditional Off-$B_n$ $O(n^{-2})$ Decomposition

Let $B_{n, k} := \{W \in \mathrm{Idx}\,M\,n \to \mathbb{R} : \exists u < k,\; (\exists j,\; u < j < K \land \mathrm{mat}\,u = \mathrm{mat}\,j) \land L^*_{uu} = 0 \land \mathrm{empPivot}_u(W) \ne 0\}$ be the rank-failure event up to stage $k$, and $B_n := B_{n, K}$.

**Theorem 2.2 (Rate-ideal master theorem for $\mathcal{A}_{\mathrm{loc}}$) [Proved].**
*Let $I$ satisfy `RateIdeal I 2`, let $(\varphi, \psi)$ be in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$, and assume `RankStableI I mat tr σ φ ψ K`. Then every empirical parameter up to stage $K$, every moment $m_b$ ($b \le K$), and every test average $\frac{1}{n}\sum_i f(m_{\le K}; g_i)$ for $f \in \mathcal{A}_{\mathrm{loc}}$ converges to its limit with rate `CvI I`.*
- *$I = \mathrm{ProbRate}$:* Theorem 1.4/1.7 (in probability under `RankStableG`).
- *$I = \mathrm{SummableRate}$:* **complete convergence** ($\sum_n \mathbb{P}_n(|\cdot - \mathrm{lim}| \ge \varepsilon) < \infty$), hence **a.s. convergence under every coupling of widths** by first Borel–Cantelli (`ae_tendsto_of_summable`).
- *$I = \mathrm{InvSqRate}$:* explicit **$O(n^{-2})$ tail rate** (for fixed $\varepsilon$) under `RankStableI InvSqRate` (e.g. `NonDegenerateG` or `DegMomentFree` by Theorem 3.1).

*Proof.* By Theorem 1.7, reduce to the global class $\mathcal{A}$. In [`Rate/Master.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Rate/Master.lean#L54-L200), `thetaHatGM_cvI_deg` already proves the entire stage induction in any `RateIdeal I 2` using `cholRec_cvI_deg`, `inv_pivot_cvI_deg`, `cvI_norm_parGM`, `CvI.add/sub/mul/finset_sum/transport`, and `lln_param_I`. Replace `LocPL` by `LocReg` (from `locReg_stGA`), `lln_param_I` by `lln_param_reg_I` (Lemma 2.1), and `integral_init_mul_last` by `integral_init_mul_last_meas`. Every Cholesky, inverse-pivot, $\dot Z$, and moment step goes through verbatim with zero change. $\square$

**Theorem 2.3 (Unconditional off-$B_n$ $O(n^{-2})$ decomposition, with optional independent $\Theta_n$) [Proved].**
*Let $(\varphi, \psi)$ be in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$, possibly reading external parameters $\Theta \in \mathbb{R}^l$ around $\mathring\Theta$ (with no rank hypothesis on $B_n$ whatsoever). Then for every $f \in \mathcal{A}_{\mathrm{loc}}$ (and every moment $m_b$, $b \le K$) and every $\varepsilon > 0$, there exist $\delta = \delta(f, \varepsilon) > 0$ and $C = C(f, \varepsilon) < \infty$ (independent of $n$ and of $\vartheta$) such that for **every** deterministic $\vartheta \in \mathbb{R}^l$ with $\|\vartheta - \mathring\Theta\|_\infty < \delta$ and **every** $n \ge 1$:*
$$\mathbb{P}_{W_n}\!\left(\left\{\left|\frac{1}{n}\sum_{i=1}^n f(m_{\le K}, \vartheta; g_i) - \mathbb{E} f(m^*_{\le K}, \mathring\Theta; Z)\right| \ge \varepsilon\right\} \setminus B_n(\vartheta)\right) \le \frac{C}{n^2}.$$
*Consequently, if $\Theta_n \perp W_n$ at each $n$:*
$$\mathbb{P}\!\left(\left\{\left|\frac{1}{n}\sum_{i=1}^n f(m_{\le K}, \Theta_n; g_i) - \mathbb{E} f(m^*_{\le K}, \mathring\Theta; Z)\right| \ge \varepsilon\right\} \setminus \big(B_n(\Theta_n) \cup \{\|\Theta_n - \mathring\Theta\|_\infty \ge \delta\}\big)\right) \le \frac{C}{n^2}.$$

*Proof.*
First assume global polynomial growth ($\mathcal{A}$). Fix deterministic $\vartheta$ and transport $B_{n, k}(\vartheta)$ along `resampleGen_law` + `rowInv_all` to the resampled rank-failure event $\tilde B_{n, k}(\vartheta) := \{E \in \mathbb{R}^{n \times k} : \exists u < k,\; \mathrm{usedLater}\,u \land L^*_{uu} = 0 \land \hat L_{uu}(E, \vartheta) \ne 0\}$. Because the empirical Gram matrix up to $u < k$ depends only on the first $u$ columns of `resGen`, $\mathrm{initCol}^{-1}(\tilde B_{n, k}(\vartheta)) \subseteq \tilde B_{n, k+1}(\vartheta)$. We prove by induction on $k = 0, \dots, K$ that for every $\varepsilon > 0$, $\exists \delta_k(\varepsilon) > 0, C_k(\varepsilon) < \infty$ (independent of $\vartheta, n$) such that for all $\|\vartheta - \mathring\Theta\|_\infty < \delta_k(\varepsilon)$ and $n \ge 1$:
$$\mathbb{P}\big(\{\|\hat\theta_n^{(k)}(E, \vartheta) - \theta^{*(k)}\|_\infty \ge \varepsilon\} \setminus \tilde B_{n, k}(\vartheta)\big) \le \frac{C_k(\varepsilon)}{n^2}.$$
- *Base $k = 0$:* trivial.
- *Step $k \to k + 1$:*
  1. *(Averages off $\tilde B_{n, k}(\vartheta)$):* For any `LocReg` function $F((\theta, \vartheta), e)$ at $(\theta^{*(k)}, \mathring\Theta)$, pick $j$ with $\mathbb{E}|D_j| \le \varepsilon/3$ and set $\eta := \frac{1}{j+1}$. For $\|\vartheta - \mathring\Theta\|_\infty < \eta$, $\|(\hat\theta_n^{(k)}, \vartheta) - (\theta^{*(k)}, \mathring\Theta)\|_\infty \ge \eta \iff \|\hat\theta_n^{(k)} - \theta^{*(k)}\|_\infty \ge \eta$. Applying Lemma 2.1 with $R_n = \tilde B_{n, k}(\vartheta)$ and using IH at $\eta$ gives an $O(n^{-2})$ bound uniform over $\|\vartheta - \mathring\Theta\|_\infty < \min(\eta, \delta_k(\eta))$.
  2. *(Cholesky and inverse pivots off $\tilde B_{n, k+1}(\vartheta)$):* Since $\mathrm{initCol}^{-1}(\tilde B_{n, k}(\vartheta)) \subseteq \tilde B_{n, k+1}(\vartheta)$, every Gram entry $\hat\Gamma^{(k)}_{ab}$ has an $O(n^{-2})$ deviation off $\tilde B_{n, k+1}(\vartheta)$ uniformly in $\vartheta$. For any $u \le k$ of the same matrix used later: if $L^*_{uu} \ne 0$, division/inversion is continuous at $L^*_{uu}$ with modulus depending only on $L^*_{uu}$ (not on $\vartheta$ or $n$), preserving uniform $O(n^{-2})$ off $\tilde B_{n, k+1}(\vartheta)$; if $L^*_{uu} = 0$, then on $\tilde B_{n, k+1}(\vartheta)^c$ we have $\hat L_{uu}(E, \vartheta) = 0$ identically, so the deviation set minus $\tilde B_{n, k+1}(\vartheta)$ is **empty** (probability $0$)!
  3. *($\hat h, \hat c, \hat m_k$):* follow from (1) and (2) by finite union bounds, completing the induction.
- *Clamp extension to $\mathcal{A}_{\mathrm{loc}}$:* Clamp both $m$ and $\vartheta$ onto $\overline{B}_\infty((m^*, \mathring\Theta), \delta_{\min})$. For $\|\vartheta - \mathring\Theta\|_\infty < \delta_{\min}$, the $\vartheta$-clamp is the identity. Let $\tilde B_{n, u}^{\mathrm{cl}}(\vartheta)$ be the rank-failure event of the clamped program up to $u$, and $E_{n, u}^{\mathrm{bad}}(\vartheta) := \{\exists b < u : |\tilde m_b(W_n, \vartheta) - m^*_b| \ge \delta_{\min}\}$. Induct on $u \le K$ that $\mathbb{P}(\tilde B_{n, u}^{\mathrm{cl}}(\vartheta) \setminus B_{n, u}(\vartheta)) \le C'_u / n^2$ uniformly for $\|\vartheta - \mathring\Theta\|_\infty < \delta'_u$:
  - By the global theorem applied to the clamped program, $\mathbb{P}(E_{n, u}^{\mathrm{bad}}(\vartheta) \setminus \tilde B_{n, u}^{\mathrm{cl}}(\vartheta)) \le C''_u / n^2$, hence by IH $\mathbb{P}(E_{n, u}^{\mathrm{bad}}(\vartheta) \setminus B_{n, u}(\vartheta)) \le (C''_u + C'_u)/n^2$.
  - Off $E_{n, u}^{\mathrm{bad}}(\vartheta)$ (for $\|\vartheta - \mathring\Theta\|_\infty < \delta_{\min}$), the clamped and original programs coincide up to stage $u$, so $\widetilde{\mathrm{empPivot}}_u = \mathrm{empPivot}_u$; thus $\{\widetilde{\mathrm{empPivot}}_u \ne 0\} \setminus B_{n, u+1}(\vartheta) \subseteq E_{n, u}^{\mathrm{bad}}(\vartheta) \setminus B_{n, u}(\vartheta)$, advancing the induction!
  At $u = K$, $E_{n, K}^{\mathrm{bad}}(\vartheta) \setminus B_n(\vartheta)$ and $\tilde B_{n, K}^{\mathrm{cl}}(\vartheta) \setminus B_n(\vartheta)$ both have uniform probability $O(n^{-2})$, transferring the bound from $(\tilde\varphi, \tilde\psi)$ back to $(\varphi, \psi)$.
- *Random $\Theta_n \perp W_n$:* Integrate the uniform deterministic bound over $\vartheta \sim \mathrm{Law}(\Theta_n)$ on $\{\|\vartheta - \mathring\Theta\|_\infty < \delta\}$ via Tonelli's theorem. $\square$

---

### 2.3 Yang's Bridge and A.S. Convergence on a Given Space Without Summability

**Corollary 2.4 (Yang's bridge for $\mathcal{A}_{\mathrm{loc}}$ under the product coupling) [Proved].**
*Let $(\varphi, \psi)$ be in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$.*
1. *A zero limit pivot gives an a.e. linear relation between the limit inputs (`limit_span_A`, needing only `PB` at $\theta^*$, which holds in $\mathcal{A}_{\mathrm{loc}}$), hence `limit_rank_eq` and `pivot_zero_of_ranks` hold exactly as in [`ProgramsAS/Yang.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/ProgramsAS/Yang.lean#L80-L150) (replacing `JointPL` by `PB` at $\theta^*$, and `meas_xM` by joint Borel measurability).*
2. *Therefore, Yang's `assm:asRankStab` (`YangRankStable`) implies `RankStableG` under **any** coupling of widths, and implies `RankStableI SummableRate` under the **independent product coupling** (`Measure.infinitePi (matsLaw M)`) via second Borel–Cantelli (`summable_iff_ae_product`). By Theorem 2.2 (`I = SummableRate`), Yang's `assm:asRankStab` under the product coupling implies **complete convergence and a.s. convergence** of every moment and every $\mathcal{A}_{\mathrm{loc}}$ test (and the same holds for TP1/TP2's conditional `YangRankStableCond` via stage induction).* $\square$

**Theorem 2.5 (Answer to T2's final question: a.s. on the given coupled space HOLDS without summability; complete convergence FAILS) [Proved].**
*Let $(\Omega, \mathcal{F}, \mathbb{P})$ carry an arbitrarily coupled sequence $(W_n)_{n \ge 1}$ with marginals `matsLaw M n`, and external parameters $\Theta_n : \Omega \to \mathbb{R}^l$ with $\Theta_n \to \mathring\Theta$ a.s. Assume $(\varphi, \psi) \in \mathcal{A}_{\mathrm{loc}}$ satisfies **Yang's eventual a.s. rank condition** on $(\Omega, \mathbb{P})$ (so $\mathbb{P}(\limsup_n B_n) = 0$; no summability assumed).*
1. *(Positive — a.s. on the given space holds without summability):*
   - *No external parameters in internal inputs, arbitrary dependent $\Theta_n \xrightarrow{\text{a.s.}} \mathring\Theta$ in the final test $f \in \mathcal{A}_{\mathrm{loc}}$:* every moment $m_b$ ($b \le K$) and every test average $\frac{1}{n}\sum_i f(m_{\le K}, \Theta_n; g_i)$ converges **a.s. on $(\Omega, \mathbb{P})$**.
   - *External $\Theta_n \xrightarrow{\text{a.s.}} \mathring\Theta$ read by internal inputs with $\Theta_n \perp W_n$ at each $n$ (no independence across different $n$ required):* every moment $m_b$ and every test average converges **a.s. on $(\Omega, \mathbb{P})$**.
2. *(Negative — complete convergence fails without summability):* Neither Yang's eventual a.s. rank condition alone nor a.s. $\Theta_n \to \mathring\Theta$ alone implies complete convergence (even for smooth bounded maps).

*Proof.*
- *(1)* Fix $\varepsilon > 0$ and let $A_n(\varepsilon) := \{|\frac{1}{n}\sum_i f - \mathbb{E} f| \ge \varepsilon\}$. In the internal-$\Theta_n$ ($\Theta_n \perp W_n$) case (which includes no external $\Theta_n$ as $l = 0$), Theorem 2.3 gives $\delta(\varepsilon) > 0$ and $C(\varepsilon) < \infty$ such that
  $$A_n(\varepsilon) \subseteq B_n \;\cup\; \{\|\Theta_n - \mathring\Theta\|_\infty \ge \delta(\varepsilon)\} \;\cup\; D_n(\varepsilon), \qquad \mathbb{P}(D_n(\varepsilon)) \le \frac{C(\varepsilon)}{n^2}.$$
  On $(\Omega, \mathbb{P})$: $\mathbb{P}(\limsup_n B_n) = 0$ by Yang's eventual a.s. rank condition; $\mathbb{P}(\limsup_n \{\|\Theta_n - \mathring\Theta\|_\infty \ge \delta(\varepsilon)\}) = 0$ since $\Theta_n \to \mathring\Theta$ a.s.; and $\sum_{n=1}^\infty \mathbb{P}(D_n(\varepsilon)) < \infty \implies \mathbb{P}(\limsup_n D_n(\varepsilon)) = 0$ by first Borel–Cantelli. Hence $\mathbb{P}(\limsup_n A_n(\varepsilon)) = 0$ for every $\varepsilon = 1/m$ ($m \ge 1$), giving a.s. convergence on $(\Omega, \mathbb{P})$. For dependent $\Theta_n \xrightarrow{\text{a.s.}} \mathring\Theta$ in the final test only, apply the $l = 0$ case to the frozen test and to the countable family of continuous envelopes $U_{r_j} \in \mathcal{A}$ ($r_j = \delta/(3(j+1))$) and conclude by Proposition 1.8(2).
- *(2)* For external $\Theta_n$, P70 §4 gives $\Theta_n = \mathbf{1}\{U \le 1/n\} \to 0$ a.s. (independent of $(W_n)$) with test $f(g; \Theta) = \Theta$: $\sum_n \mathbb{P}(|f| \ge 1/2) = \sum_n 1/n = \infty$. For non-summable rank failures without external $\Theta_n$, take any program whose rank-failure event $B_n$ has $p_n = \mathbb{P}(B_n) \to 0$ with $\sum_n p_n = \infty$ (e.g., modify Counterexample 3.2's threshold to $t(m) = \sqrt{4\log(e + 1/m^2)}$ or couple a program whose empirical pivot fails with probability $p_n \asymp 1/n$ and moves a test by $\ge 1$ on $B_n$): coupling $(W_n)$ via a single $U \sim \mathrm{Unif}[0, 1]$ so that $B_n = \{U \le p_n\}$ yields $\mathbb{P}(\limsup_n B_n) = 0$ (eventual a.s. rank stability, hence a.s. convergence on $(\Omega, \mathbb{P})$ by (1)), while $\sum_n \mathbb{P}(A_n(1)) \ge \sum_n p_n = \infty$ (complete convergence fails). $\square$

---

## Target T3: The Rank Hypothesis

### 3.1 Part T3(a): Semantic `netsor_piecewise_rank_stable` — Upgraded to `InvSqRate`

**Theorem 3.1 (`rankStableI_invSq_of_degMomentFree_A`) [Proved].**
*Let $(\varphi, \psi)$ be in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$ and assume `DegMomentFree mat tr σ φ ψ K` (every use $u < K$ with zero limit pivot, and every earlier use of its class, has `MomentFreeAt φ`). Then `RankStableI InvSqRate mat tr σ φ ψ K` holds — and hence `RankStableG`, `RankStableI SummableRate`, $O(n^{-2})$ tails, complete convergence, and a.s. convergence under every coupling of widths all hold without any rank assumption.*

*Proof.*
First reduce to the global class $\mathcal{A}$: clamping $(\varphi, \psi)$ to $(\tilde\varphi, \tilde\psi)$ leaves every moment-free input unchanged ($\tilde\varphi_a(m; u) = \varphi_a(m; u)$ whenever `MomentFreeAt φ a`) and preserves all limit Gram matrices and limit pivots, so `DegMomentFree` holds for $(\tilde\varphi, \tilde\psi)$. Once `RankStableI InvSqRate` is proved for $(\tilde\varphi, \tilde\psi)$, Theorem 2.2 (`I = InvSqRate`) gives `InvSqRate` for $E_K^{\mathrm{bad}} = \{\exists b < K : |\tilde m_b - m^*_b| \ge \delta_{\min}\}$; off $E_K^{\mathrm{bad}}$, $\mathrm{empPivot}_u = \widetilde{\mathrm{empPivot}}_u$, giving `RankStableI InvSqRate` for $(\varphi, \psi)$.

For global $(\varphi, \psi) \in \mathcal{A}$ and any `RateIdeal I 2` (in particular $I = \mathrm{InvSqRate}$), define
$$\mathrm{ExactInI}\;I\;u\;\beta \;:\!\iff\; I\!\left(\lambda n \Rightarrow \mathbb{P}_n\Big(\neg\,\forall j,\; x^u_j = \sum_{s < u,\,\mathrm{cls}\,s = \mathrm{cls}\,u} \beta_s x^s_j\Big)\right).$$
We mirror [`NonSmooth/RankPW.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RankPW.lean) and [`RankPWThm.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RankPWThm.lean) by strong induction on $u < K$, proving that $L^*_{uu} = 0 \implies \exists \beta,\; \mathrm{ExactInI}\;I\;u\;\beta$:
1. *`PB` at $\theta^*$:* By `PB.comp_pb` (Lemma 1.2's polynomial bound at $\theta^*$), every coordinate of `stG` and `inpM` at $\theta^*_u$ is `PB`. Hence `limit_span_A` (Gram–Schmidt in $L^2(\gamma_u)$ on `pbSub u`) yields $\beta$ with $X^u(\xi) = \sum_{s < u, \text{same}} \beta_s X^s(\xi)$ for $\gamma_u$-a.e. $\xi$.
2. *Earlier pivots in $I$:* By IH, every earlier zero-limit-pivot use $u' < u$ satisfies `ExactInI I u' β`, hence `PivotsOKI I mat tr σ φ ψ K u`.
3. *Limit G-var relations (`limit_grel_A`):* For each earlier zero-pivot $k < u$, the quadratic test $f(z) = (z_k - \sum_{s < k, \text{same}} \beta_{k,s} z_s)^2$ is smooth/PL (hence in $\mathcal{A}$), so Theorem 2.2 at stage $u$ (`PivotsOKI I` up to $u$) + `ExactInI I k` (which implies `ExactInProb` by `hI.null`) gives $Z^k(\xi) = \sum_{s < k, \text{same}} \beta_{k,s} Z^s(\xi)$ for $\gamma_u$-a.e. $\xi$.
4. *Bad event in $I$ (`badA_in_I`):* Define `preF`, `goodA`, `nullA`, `badA` verbatim from [`ExactPW.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ExactPW.lean) (which uses only Borel measurability of $\varphi, \psi$ and no `PExpr`). Induct on $k \le u$ to show `I (fun n => weightLaw n k (badA β k))`:
   - `A1` ($\mathrm{initCol}^{-1}(\mathrm{badA}\,\beta\,k)$): in $I$ by IH + `weightLaw_map_initCol`.
   - `A2` ($\{\exists i,\; \mathrm{initCol}\,E \notin \mathrm{goodA}\,i\,k\}$): empty if `lsl k = 0`; if `lsl k ≠ 0`, covered by $\{|\hat L_{kk} - L^*_{kk}| \ge |L^*_{kk}|\}$ (in $I$ by `thetaHatA_cvI` at stage $k + 1 \le u$!) $\cup$ $\mathrm{initCol}^{-1}(\{\exists i,\; \mathrm{oppMass}\,i = 1\})$. For $n \ge \lceil I_Q + 1 \rceil$, $\{\exists i,\; \mathrm{oppMass}\,i = 1\} \subseteq \{|\frac{1}{n}\sum_j Q(\hat\theta_k, E_j) - I_Q| \ge 1\}$ where $Q(\theta, e) = (\sum_{t < k, \text{opp}} \mathrm{dir}_t(\theta, e)^2)^2$ is a polynomial in `stG` (hence `LocReg` at $\theta^*_k$!). By `lln_param_reg_I` + `hI.mono_eventually`, `A2` is in $I$.
   - `A3` (failure of exact G-var relation at $k$): via `resampleGen_law`, bounded by failure of `ExactInI I k (B k)`, in $I$ by IH.
   - `A4` (Gaussian row hits `nullA`): measure **identically $0$** by `colRow_null`, in $I$ by `hI.zero`.
   By `hI.add`, `badA β u` has probability sequence in $I$.
5. *Conclusion at $u$:* By `zG_preRow`, off `badA β u`, every resampled row $i$ equals `zG_u(θ*_u, ξ_i)` for a Gaussian row $\xi_i$ avoiding the null set $N_f$ of step 1 (outside a measure-$0$ event by `colRow_null`). By `DegMomentFree`, $\varphi_u$ and $\varphi_s$ ($s < u$, same class) do not read the moments, so the limit relation holds pathwise at every row $j$. Transporting back via `resampleGen_law` gives `ExactInI I u β`, hence `I (fun n => matsLaw M n {empPivot u ≠ 0})`. $\square$

---

### 3.2 Part T3(b): `RankStableG` IS Necessary for Class $\mathcal{A}$ With Transposes — Counterexample and Strongest True Replacements

**Counterexample 3.2 (`RankStableG` cannot be dropped for class $\mathcal{A}$ with transposes) [Proved].**
*There exists a 3-use (single-matrix) `GenX` program in class $\mathcal{A}$ — with every nonlinearity everywhere continuous on its entire domain (in fact $C^\infty$ except $\varphi_2(u) = \operatorname{sgn}(u)|u|^{1/4}$), globally bounded/sublinear, and TP III parameter-controlled at $m^*$ — having one moment-reading zero-limit-pivot use, such that:*
$$\frac{1}{n}\sum_{i=1}^n (g^2_i)^4 \;\xrightarrow{\mathbb{P}}\; +\infty \;\neq\; 0 = \mathbb{E}[(Z^2)^4].$$
*Adding one polynomial Use 3 ($g^3 = B(g^2)^2$ with an independent matrix $B$) makes even the bounded $C^\infty$ 1-Lipschitz test $e^{-u^2}$ (and bounded moment $m_3 = \frac{1}{n}\sum_i e^{-(g^3_i)^2}$) fail:*
$$\frac{1}{n}\sum_{i=1}^n e^{-(g^3_i)^2} \;\xrightarrow{\mathbb{P}}\; 0 \;\neq\; 1 = \mathbb{E}[e^{-(Z^3)^2}].$$

*Complete construction and verification.*
Let $W_0, W_1 \in \mathbb{R}^{n \times n}$ be independent iid $\mathcal{N}(0, 1)$, $A = W_0/\sqrt{n}$, $B = W_1/\sqrt{n}$. Fix any $C^\infty$ nondecreasing ramp $\rho : \mathbb{R} \to [0, 1]$ with $\rho(s) = 0$ for $s \le 0$ and $\rho(s) = 1$ for $s \ge 1$ (e.g. $\rho(s) = \frac{\eta(s)}{\eta(s)+\eta(1-s)}$ with $\eta(s) = e^{-1/s}\mathbf{1}_{s>0}$). Define $t(m) := \sqrt{\log(e + 1/m^2)} \ge 1$ for $m \ne 0$.
- **Use 0** ($A$, $\sigma_0 = 1$): $\varphi_0 \equiv 1$, $x^0 = \mathbf{1}$, $g^0 = A\mathbf{1} \sim \mathcal{N}(0, I_n)$.
  Moment $m_0 := \frac{1}{n}\sum_{i=1}^n g^0_i \sim \mathcal{N}(0, 1/n)$ ($\psi_0(u) = u$), limit $m^*_0 = 0$.
- **Use 1** ($A$, $\sigma_1 = 1$, same class as Use 0, zero limit pivot):
  $$\varphi_1(m_0; u_0) := \begin{cases} \rho\big(u_0 - t(m_0)\big) & \text{if } m_0 \ne 0, \\ 0 & \text{if } m_0 = 0. \end{cases}$$
  *Check class $\mathcal{A}$ & TP III parameter control:*
  - $\varphi_1 \in C^\infty(\mathbb{R}^2)$: clearly $C^\infty$ on $\{m_0 \ne 0\} \times \mathbb{R}$. At any $(0, u_0)$, pick $\delta > 0$ with $t(\delta) > u_0 + 1$; then on the open neighbourhood $(-\delta, \delta) \times (u_0 - 1, u_0 + 1)$, either $m_0 = 0$ or $u < u_0 + 1 < t(\delta) < t(m_0)$, so $\varphi_1 \equiv 0$ identically there!
  - Globally bounded: $0 \le \varphi_1(m_0; u_0) \le 1$ everywhere.
  - TP III parameter-controlled at $m^*_0 = 0$: set $f_{\mathrm{ctrl}}(m) := 1/t(m)$ for $m \ne 0$, $f_{\mathrm{ctrl}}(0) := 0$ (continuous at $0$), and $\bar\varphi(u) := 1 + |u|$. Whenever $m \ne 0$ and $u > t(m) \ge 1$, $|\varphi_1(m; u) - 0| \le 1 < u/t(m) \le f_{\mathrm{ctrl}}(m)(1 + |u|)$; otherwise the LHS is $0$.
  - Limit: $\varphi_1(0; Z^0) = 0$, so $L^*_{10} = L^*_{11} = 0$ and $Z^1 \equiv 0$.
- **Use 2** ($A^\top$, $\sigma_2 = 1$):
  $$\varphi_2(m_{<2}; u_0, u_1) := \operatorname{sgn}(u_1)\,|u_1|^{1/4}.$$
  Moment-free (hence trivially TP III parameter-controlled), everywhere continuous on $\mathbb{R}$, sublinear ($|\varphi_2(u_1)| \le 1 + |u_1|$). Limit: $X^2 = \varphi_2(Z^1) = 0$, so $Z^2 \equiv 0$, $\mathbb{E}[(Z^2)^4] = 0$.
- **Use 3** ($B$, $\sigma_3 = 1$, optional for bounded test): $\varphi_3(m_{<3}; u_{<3}) := u_2^2$ (moment-free polynomial). Limit: $Z^3 \equiv 0$, $\mathbb{E}[e^{-(Z^3)^2}] = 1$.

*Step 1 (High-probability sandwich on $g^0$ and $x^1$):*
Let $E_m := \{\frac{1}{\sqrt{n}\log n} \le |m_0| \le \frac{\log n}{\sqrt{n}}\}$. Since $\sqrt{n}\,m_0 \sim \mathcal{N}(0, 1)$, $\mathbb{P}(E_m^c) \le \frac{2}{\sqrt{2\pi}\log n} + e^{-(\log n)^2/2} \to 0$. For $n \ge 100$ on $E_m$, we have $e \le 1/m_0^2$, so $t(m_0)$ lies between the **deterministic** thresholds
$$t_- := \sqrt{\log n - 2\log\log n} \;\le\; t(m_0) \;\le\; \sqrt{\log n + 2\log\log n + \log 2} =: t_+.$$
Because $\rho(u - t)$ is decreasing in $t$, for every $i = 1, \dots, n$ on $E_m$:
$$\mathbf{1}\{g^0_i \ge t_+ + 1\} \;\le\; x^1_i = \varphi_1(m_0; g^0_i) \;\le\; \mathbf{1}\{g^0_i > t_-\}.$$
Let $S_+ := \{i : g^0_i \ge t_+ + 1\}$, $N_- := |S_+| \sim \mathrm{Bin}(n, p_-)$, and $N_+ := \#\{i : g^0_i > t_-\} \sim \mathrm{Bin}(n, p_+)$. By the elementary Mills' ratio bounds $\frac{x}{\sqrt{2\pi}(x^2+1)} e^{-x^2/2} \le \mathbb{P}(Z > x) \le \frac{1}{\sqrt{2\pi}\,x} e^{-x^2/2}$ ($x > 0$):
- For $x = t_+ + 1$ (large $n$, $t_+ \le \sqrt{2\log n}$): $(t_+ + 1)^2/2 = \frac{1}{2}(\log n + 2\log\log n + \log 2) + t_+ + \frac{1}{2}$, so
  $$n p_- \ge \frac{n^{1/2}}{2\sqrt{4\pi e}\,(t_+ + 1)\log n}\,e^{-t_+} \ge n^{1/2} e^{-2\sqrt{2\log n}} \quad (\text{all sufficiently large } n).$$
- For $x = t_- \ge 1$: $n p_+ \le \frac{n}{\sqrt{2\pi}\,t_-}\,n^{-1/2}\log n \le n^{1/2}\log n$.
By Chebyshev's inequality, $\mathbb{P}(N_- < \frac{1}{2} n p_-) \le \frac{4}{n p_-} \to 0$ and $\mathbb{P}(N_+ > 2 n p_+) \le \frac{1}{n p_+} \to 0$. Thus the $\sigma(g^0)$-measurable event $E_{\mathrm{good}} := E_m \cap \{N_- \ge \frac{1}{2} n p_-\} \cap \{N_+ \le 2 n p_+\}$ satisfies $\mathbb{P}(E_{\mathrm{good}}) \to 1$.

*Step 2 (Spiky Gram–Schmidt direction $q_1$):*
On $E_{\mathrm{good}}$ (for large $n$), since $0 \le x^1_i \le 1$, we have $\hat L_{10} = \frac{1}{n}\sum_i x^1_i \le \frac{N_+}{n} \le 2 n^{-1/2}\log n$ and $\frac{N_-}{n} \le \frac{1}{n}\|x^1\|_2^2 \le \frac{N_+}{n}$. Since $\hat L_{10}^2 \le 4 n^{-1}(\log n)^2 \le \frac{1}{2}\frac{N_-}{n}$, the squared empirical pivot $\hat L_{11}^2 = \frac{1}{n}\|x^1\|_2^2 - \hat L_{10}^2$ satisfies
$$\frac{1}{4} n^{-1/2} e^{-2\sqrt{2\log n}} \;\le\; \hat L_{11}^2 \;\le\; 2 n^{-1/2}\log n, \qquad \frac{1}{2} n^{-1/4} e^{-\sqrt{2\log n}} \;\le\; \hat L_{11} \;\le\; \sqrt{2\log n}\,n^{-1/4}.$$
In particular $\hat L_{11} > 0$ (`RankStableG` fails!) and $\eta := \hat L_{10}/\hat L_{11} \le 4 n^{-1/4}(\log n) e^{\sqrt{2\log n}} \to 0$. The normalized residual $q_1 := (x^1 - \hat L_{10}\mathbf{1})/\hat L_{11}$ (satisfying $q_1 \perp \mathbf{1}$ and $\frac{1}{n}\|q_1\|_2^2 = 1$) obeys, for every $i \in S_+$ (where $x^1_i = 1$ and $\hat L_{10} \le 1/2$):
$$q_{1, i} = \frac{1 - \hat L_{10}}{\hat L_{11}} \;\ge\; \frac{n^{1/4}}{2\sqrt{2\log n}}.$$

*Step 3 (Exact conditioning for $g^1$ and $g^2$):*
Conditional on $g^0$ (on $E_{\mathrm{good}}$), $g^1 = A x^1 = \hat L_{10} g^0 + \hat L_{11} a_1$, where $a_1 := A q_1 \sim \mathcal{N}(0, I_n)$ is independent of $g^0$. Thus $x^2_i = \varphi_2(g^1_i) = \hat L_{11}^{1/4} \varphi_2(a_{1,i} + \eta g^0_i)$. Using the elementary $1/4$-Hölder bound $|\varphi_2(u) - \varphi_2(v)| \le 2 |u - v|^{1/4}$ (for opposite signs $u > 0 > v$, $|u|^{1/4} + |v|^{1/4} \le 2^{3/4}(|u|+|v|)^{1/4} \le 2|u-v|^{1/4}$ by concavity),
$$\left|\frac{1}{n}\sum_{i=1}^n a_{1,i}\varphi_2(a_{1,i} + \eta g^0_i) - \frac{1}{n}\sum_{i=1}^n |a_{1,i}|^{5/4}\right| \le 2\eta^{1/4} \left(\frac{1}{n}\sum_{i=1}^n a_{1,i}^2\right)^{1/2} \left(\frac{1}{n}\sum_{i=1}^n |g^0_i|^{1/2}\right)^{1/2} \xrightarrow{\mathbb{P}} 0.$$
Since $\frac{1}{n}\sum_i |a_{1,i}|^{5/4} \xrightarrow{\mathbb{P}} c_{1/4} := \mathbb{E}[|Z|^{5/4}] \ge (2/\pi)^{5/8} > 0.75$, we get $\langle a_1, x^2 \rangle_n \ge \frac{1}{2} c_{1/4} \hat L_{11}^{1/4}$ with probability $\to 1$. Also $\|x^2\|_{2,n}^2 = \frac{1}{n}\sum_i |g^1_i|^{1/2} = O_{\mathbb{P}}(\hat L_{11}^{1/2})$, so $\|x^2\|_{2,n} = O_{\mathbb{P}}(\hat L_{11}^{1/4})$.

Conditional on $(g^0, a_1)$ (on $E_{\mathrm{good}}$, where $x^2$ is $\sigma(g^0, a_1)$-measurable), Gaussian conditioning on $A q_0 = g^0$ ($q_0 = \mathbf{1}$) and $A q_1 = a_1$ yields
$$g^2 = A^\top x^2 = \langle g^0, x^2 \rangle_n \mathbf{1} + \big(\langle a_1, x^2 \rangle_n - \langle q_1, z \rangle_n\big) q_1 + z - \langle \mathbf{1}, z \rangle_n \mathbf{1},$$
where $z := \tilde A^\top x^2 \mid (g^0, a_1) \sim \mathcal{N}(0, \|x^2\|_{2,n}^2 I_n)$. Conditional on $(g^0, a_1)$, $\langle q_1, z \rangle_n \sim \mathcal{N}(0, \|x^2\|_{2,n}^2 / n)$, so $|\langle q_1, z \rangle_n| = O_{\mathbb{P}}(\hat L_{11}^{1/4} / \sqrt{n}) \ll \hat L_{11}^{1/4}$; hence $\langle a_1, x^2 \rangle_n - \langle q_1, z \rangle_n \ge \frac{1}{4} c_{1/4} \hat L_{11}^{1/4}$ with probability $\to 1$. Writing $\|v\|_{4,n} := (\frac{1}{n}\sum_i v_i^4)^{1/4}$:
- *Bomb term:*
  $$\big\|(\langle a_1, x^2 \rangle_n - \langle q_1, z \rangle_n) q_1\big\|_{4,n}^4 \ge \frac{N_-}{n} \left(\frac{1}{4} c_{1/4} \hat L_{11}^{1/4} \cdot \frac{n^{1/4}}{2\sqrt{2\log n}}\right)^4$$
  $$\ge \frac{1}{2} n^{-1/2} e^{-2\sqrt{2\log n}} \cdot \frac{c_{1/4}^4}{2^{14}(\log n)^2} \cdot \left(\frac{1}{2} n^{-1/4} e^{-\sqrt{2\log n}}\right) \cdot n = \frac{c_{1/4}^4}{2^{16}(\log n)^2}\, n^{1/4}\, e^{-3\sqrt{2\log n}} \to +\infty.$$
- *Remaining three terms:* $\|\langle g^0, x^2 \rangle_n \mathbf{1}\|_{4,n} \le \|g^0\|_{2,n} \|x^2\|_{2,n} = O_{\mathbb{P}}(\hat L_{11}^{1/4}) \to 0$, $\|z\|_{4,n} = O_{\mathbb{P}}(\hat L_{11}^{1/4}) \to 0$, and $|\langle \mathbf{1}, z \rangle_n| = O_{\mathbb{P}}(\hat L_{11}^{1/4}/\sqrt{n}) \to 0$.
By the triangle inequality in $\|\cdot\|_{4,n}$, with probability $\to 1$:
$$\frac{1}{n}\sum_{i=1}^n (g^2_i)^4 = \|g^2\|_{4,n}^4 \ge \frac{c_{1/4}^4}{2^{17}(\log n)^2}\, n^{1/4}\, e^{-3\sqrt{2\log n}} \xrightarrow{\mathbb{P}} +\infty \ne 0.$$
*(Note: for any $p > 2$, choosing $\varphi_2(u) = \operatorname{sgn}(u)|u|^\gamma$ with $0 < \gamma < \frac{p-2}{2p}$ likewise makes $\frac{1}{n}\sum_i |g^2_i|^p \xrightarrow{\mathbb{P}} +\infty$.)*

*Step 4 (Use 3 — bounded $C^\infty$ 1-Lipschitz test):* Conditional on $W_0$, $g^3 = B(g^2)^2 \sim \mathcal{N}(0, \sigma_n^2 I_n)$ with $\sigma_n^2 = \frac{1}{n}\sum_i (g^2_i)^4 \xrightarrow{\mathbb{P}} +\infty$. Hence $\mathbb{E}[\frac{1}{n}\sum_i e^{-(g^3_i)^2} \mid W_0] = (1 + 2\sigma_n^2)^{-1/2} \xrightarrow{\mathbb{P}} 0$, and by conditional Markov + bounded convergence, $\frac{1}{n}\sum_i e^{-(g^3_i)^2} \xrightarrow{\mathbb{P}} 0 \ne 1$. $\square$

---

**Theorem 3.3 (Strongest true rank-free replacements for class $\mathcal{A}_{\mathrm{loc}}$) [Proved].**
*Let $(\varphi, \psi)$ be in $\mathcal{A}_{\mathrm{loc}}$ at horizon $K$ (NO `RankStableG` assumed), and let $\bar G = (\bar g^0, \dots, \bar g^{K-1})$ be the frozen moment-free program $\bar\varphi_a(u) := \varphi_a(m^*_{<a}; u)$, which obeys G5a (`netsor_measurable_master_rate`) for every Borel `PolyBdd` test with $O(n^{-s})$ tails. Then:*
- **(R1: Exact characterisation via `MomBdd`)** *All moments $m_b$ ($b \le K$) and all $\mathcal{A}_{\mathrm{loc}}$ test averages converge in probability to their limits (with $\frac{1}{n}\|g^a - \bar g^a\|_2^2 \xrightarrow{\mathbb{P}} 0$ for all $a < K$) **if and only if** `MomBdd(G)` holds (i.e. $\forall q \in \mathbb{N},\; \frac{1}{n}\sum_{i=1}^n \|g_i\|_\infty^q = O_{\mathbb{P}}(1)$).*
- **(R2: Unconditional rank-free NETSOR⁺ — `OneOrientation`)** *If no matrix is used in both orientations (`OneOrientation mat tr`), then `MomBdd(G)` holds automatically, so the full $\mathcal{A}_{\mathrm{loc}}$ master theorem holds in probability with **no rank hypothesis** (at any polynomial degree).*
- **(R3: Unconditional rank-free NETSOR⊤⁺ — linear inputs, quadratic tests, arbitrary transposes & anticipative $\Theta_n$)** *If every input $\varphi_a$ has at most linear growth in $u$ ($p_a \le 1$ on $\|m - m^*_{<a}\|_\infty \le \delta_a$) and every moment $\psi_b$ and test $f$ has at most quadratic growth in $u$ ($p \le 2$), then all moments and test averages converge in probability with **no rank hypothesis**, even with arbitrary transposes and arbitrary anticipative external parameters $\Theta_n(W_n) \xrightarrow{\mathbb{P}} \mathring\Theta$. The exponent threshold $p \le 2$ is sharp by Counterexample 3.2.*

*Proof.*
- *(Core Good/Bad split lemma):* Suppose at stage $a$ we have $m_{<a} \xrightarrow{\mathbb{P}} m^*_{<a}$ and $\frac{1}{n}\sum_{i=1}^n \|g^{<a}_i - \bar g^{<a}_i\|_\infty^2 \xrightarrow{\mathbb{P}} 0$. Let $h \in \mathcal{A}_{\mathrm{loc}}$ at stage $a$ with $|h(m; u)| \le C(1 + \|u\|_\infty)^p$ on $\|m - m^*_{<a}\|_\infty \le \delta$, and let $q \in \{1, 2\}$. For any $r \in (0, \delta]$, split indices into $G_r := \{i : \|g^{<a}_i - \bar g^{<a}_i\|_\infty < r\}$ and $B_r := G_r^c$. On $\{\|m_{<a} - m^*_{<a}\|_\infty < r\}$ (probability $\to 1$):
  1. *Good rows:* $\frac{1}{n}\sum_{i \in G_r} |h(m_{<a}; g^{<a}_i) - h(m^*_{<a}; \bar g^{<a}_i)|^q \le \frac{1}{n}\sum_{i=1}^n \omega_h((m^*_{<a}, \bar g^{<a}_i), r)^q$. Since $u \mapsto \omega_h((m^*_{<a}, u), r)^q$ is Borel and `PolyBdd` (Lemma 1.1), G5a on the frozen program $\bar G$ shows this converges in probability to $\mathbb{E}[\omega_h((m^*_{<a}, Z^{<a}), r)^q]$, which $\to 0$ as $r \downarrow 0$ by dominated convergence.
  2. *Bad rows:* By empirical Markov, $\frac{|B_r|}{n} \le r^{-2} \cdot \frac{1}{n}\sum_{i=1}^n \|g^{<a}_i - \bar g^{<a}_i\|_\infty^2 \xrightarrow{\mathbb{P}} 0$ for each fixed $r > 0$.
     - Under `MomBdd(G)`: Cauchy–Schwarz yields
       $$\frac{1}{n}\sum_{i \in B_r} |h(m_{<a}; g^{<a}_i) - h(m^*_{<a}; \bar g^{<a}_i)|^q \le (4C)^q \left(\frac{|B_r|}{n}\right)^{1/2} \left(\frac{2}{n}\sum_{i=1}^n \big((1 + \|g^{<a}_i\|_\infty)^{2pq} + (1 + \|\bar g^{<a}_i\|_\infty)^{2pq}\big)\right)^{1/2} \xrightarrow{\mathbb{P}} 0,$$
       since the second factor is tight (`MomBdd(G)` + G5a for $\bar G$).
     - Without `MomBdd(G)`, when $pq \le 2$ (i.e. $p \le 1, q = 2$ for inputs or $p \le 2, q = 1$ for moments/tests): $(1 + \|g^{<a}_i\|_\infty)^{pq} \le 4(1 + \|\bar g^{<a}_i\|_\infty^2 + \|g^{<a}_i - \bar g^{<a}_i\|_\infty^2)$. Summing over $i \in B_r$: $\frac{1}{n}\sum_{i \in B_r} \|g^{<a}_i - \bar g^{<a}_i\|_\infty^2 \le \frac{1}{n}\sum_{i=1}^n \|g^{<a}_i - \bar g^{<a}_i\|_\infty^2 \xrightarrow{\mathbb{P}} 0$, and $\frac{1}{n}\sum_{i \in B_r} (1 + \|\bar g^{<a}_i\|_\infty^2) \le (|B_r|/n)^{1/2} (\frac{1}{n}\sum_i (1 + \|\bar g^{<a}_i\|_\infty^2)^2)^{1/2} \xrightarrow{\mathbb{P}} 0$ by G5a!
  Combining (1) and (2) (choosing $r$ small, then $n$ large) proves $\frac{1}{n}\sum_{i=1}^n |h(m_{<a}; g^{<a}_i) - h(m^*_{<a}; \bar g^{<a}_i)|^q \xrightarrow{\mathbb{P}} 0$.
- *(R1) & (R3):* Induct on $a = 0, \dots, K$. Applying the split lemma to $h = \psi_a, q = 1$ gives $m_a \xrightarrow{\mathbb{P}} m^*_a$ (using G5a on $\bar m_a$); applying it to $h = \varphi_a, q = 2$ gives $\frac{1}{n}\|x^a - \bar x^a\|_2^2 \xrightarrow{\mathbb{P}} 0$, and multiplying by $\|W_{\mathrm{mat}(a)}/\sqrt{n}\|_{\mathrm{op}}^2 = O_{\mathbb{P}}(1)$ gives $\frac{1}{n}\|g^a - \bar g^a\|_2^2 \xrightarrow{\mathbb{P}} 0$. For (R1) ($\Rightarrow$), $u \mapsto \|u\|_\infty^q \in \mathcal{A}$ gives `MomBdd(G)`. For (R3), note exact resampling was never invoked on $G$, so anticipative $\Theta_n(W_n) \xrightarrow{\mathbb{P}} \mathring\Theta$ works identically by including $\|\Theta_n - \mathring\Theta\|_\infty < r$ in the Good event.
- *(R2 — `OneOrientation`):* Induct jointly on `MomBdd(G_{<a})`, $\frac{1}{n}\|g^{<a} - \bar g^{<a}\|_2^2 \xrightarrow{\mathbb{P}} 0$, and $m_{<a} \xrightarrow{\mathbb{P}} m^*_{<a}$. At step $a$, the split lemma gives $m_a \xrightarrow{\mathbb{P}} m^*_a$, $\frac{1}{n}\|g^a - \bar g^a\|_2^2 \xrightarrow{\mathbb{P}} 0$, and $\frac{1}{n}\|x^a\|_2^2 \xrightarrow{\mathbb{P}} \mathbb{E}[(\bar X^a)^2] = O_{\mathbb{P}}(1)$. Under `OneOrientation`, there is no opposite class, so exact resampling gives $g^a = \sum_{s \le a, \text{same}} \hat L_{as} E_s$ with $E_s \stackrel{\text{iid}}{\sim} \mathcal{N}(0, I_n)$ and the pivot-free Pythagorean identity $\sum_{s \le a} \hat L_{as}^2 = \frac{1}{n}\|x^a\|_2^2$. By Cauchy–Schwarz, $|g^a_i|^{2q} \le (\frac{1}{n}\|x^a\|_2^2)^q (\sum_{s \le a} E_{s, i}^2)^q$, whose average over $i$ is $O_{\mathbb{P}}(1)$ for every $q \in \mathbb{N}$ by iid LLN on $E$. This advances `MomBdd` to $a + 1$. $\square$

---

## Target T4: Relation to Existing Lean Theorems and Necessity of Hypotheses

### 4.1 What T1–T3 Add Beyond Existing Lean Results

1. **Newly covered programs and tests:**
   - *Singular moment normalisations* not globally polynomially bounded in $m$: $u/m$, $u\,m^{-1/2}$ (exact $\varepsilon = 0$ RMSNorm / LayerNorm without clamping inside the program), $m^{-\alpha}\varphi(u)$, $\log(m)\varphi(u)$ when $m^* > 0$, as well as moment-normalised discontinuous maps such as $\mathbf{1}\{u/\sqrt{m} > \tau\}$ and quantized scalings $Q_b(u/\sqrt{m})$. *(Precision note: $u/\max(m, \delta)$ with fixed $\delta > 0$ is already `JointPL`, and $\mathbf{1}\{m g > 0\}$ with $m^* \ne 0$ is already in `PExpr` for in-probability convergence; what T1–T3 newly add for them are complete/$O(n^{-2})$/a.s. convergence and rank-free theorems, while $u/m$, $u\,m^{-1/2}$, and $\mathbf{1}\{u/\sqrt{m} > \tau\}$ are genuinely outside both `JointPL` and `PExpr`.)*
   - *General a.e.-continuous non-PL maps* not built from finitely many PL nodes and steps: indicators $\mathbf{1}\{g \in C\}$ (or $\mathbf{1}\{g/\sqrt{m} \in C\}$) for arbitrary Borel sets $C$ with $\mathbb{P}(Z \in \partial C) = 0$ (Euclidean balls, convex bodies, infinite unions of intervals, fractal boundaries of Gaussian measure $0$, top-$k$/argmax regions); non-PL Hölder continuous maps $|g|^\gamma$ ($0 < \gamma < 1$), $g\sin(1/g)$; infinitely many discontinuities such as $\lfloor g \rfloor$ and rounding/quantization maps $Q_b(g/m)$.
   - *All TP III parameter-controlled maps* whose frozen map is continuous $Z$-a.e. (P70 (18)), including those with $f(m) = \infty$ away from $m^*$.
2. **Newly covered convergence modes:**
   - **Complete convergence** and **a.s. convergence under every coupling** for `PExpr` and $\mathcal{A}_{\mathrm{loc}}$ (upgrading `NonSmooth` from `ProbRate` only).
   - **Eventwise $O(n^{-2})$ tails off $B_n$** (upgrading `DegMomentFree` from `RankStableG` to `RankStableI InvSqRate`, i.e. $O(n^{-2})$ complete convergence!).
   - **A.s. convergence on any given coupled space** under Yang's eventual a.s. rank condition and a.s. external $\Theta_n$ **without summability**.
   - **Rank-free convergence** for all `OneOrientation` $\mathcal{A}_{\mathrm{loc}}$ programs (any polynomial degree) and all linear-input / quadratic-test $\mathcal{A}_{\mathrm{loc}}$ programs (arbitrary transposes, even with anticipative $\Theta_n$).
3. **Hypothesis mapping from TP III (`thm:PCNetsorT+MasterTheorem`):**
   - TP III's *parameter-controlled at $\mathring\Theta^u$* $\longrightarrow$ **$\mathcal{A}_{\mathrm{loc}}$**: joint Borel + local-in-$m$ polynomial-in-$u$ bound (implied by parameter control) + **joint continuity at $(m^*_{<a}; Z^{<a}(\xi))$ a.e.** (the missing analytic hypothesis; implied by parameter control + a.e. continuity of the frozen map).
   - TP III's *`assm:asRankStab` for all $\mathcal{H}$* $\longrightarrow$ **`RankStableG` / `RankStableI I`** (only for zero-limit-pivot uses of matrices reused before $K$), or **removed** under `DegMomentFree`, `OneOrientation`, or linear-input/quadratic-test.
   - TP III's *arbitrary random $\Theta_n \xrightarrow{\text{a.s.}} \mathring\Theta$* $\longrightarrow$ arbitrary dependence allowed in **final tests**, but **$\Theta_n \perp W_n$** (or moment-encoding, or linear/quadratic regime) required in **internal inputs**.

### 4.2 Necessity of Every Hypothesis (Minimal Counterexamples) **[Proved]**

| Dropped hypothesis | Shortest counterexample (all other hypotheses hold) | Reference / verification |
|---|---|---|
| 1. Joint Borel measurability | Vitali indicator $\mathbf{1}_V(g^0)$ | Empirical average non-measurable. |
| 2. Joint a.e. continuity of **final test** | **In $u$:** $g^1 = A\mathbf{1}$, $m = \bar g^1$, $g^2 = (1+m)g^1$, test $\mathbf{1}\{x \ne y\}$ (avg $= 1 \ne 0$). **In $m$:** $g^0 = A\mathbf{1}$, $m_0 = \bar g^0$, test $\mathbf{1}\{m_0 \ne 0\}$ (avg $= 1 \ne 0$, full rank). | P70 §1; trivial 1-use check. |
| 3. Joint a.e. continuity of **internal inputs** (even with Lipschitz test) | **In $u$:** add $h^3 = 1 + \mathbf{1}\{g^1 \ne g^2\}$, $g^3 = A h^3 = 2g^1$, test $|x|$ (avg $\to 2\sqrt{2/\pi} \ne \sqrt{2/\pi}$). **In $m$:** $x^1 = (1 + \mathbf{1}\{m_0 \ne 0\})g^0$, $g^1 = B x^1$, test $(g^1)^2$ ($\to 4 \ne 1$, full rank). | P70 §2; trivial 2-use check. |
| 4. Local-in-$m$ polynomial-in-$u$ growth | **(a) Unbounded in $m$ near $m^*$:** $g^0 = A\mathbf{1}$, $m_0 = \bar g^0$, test $f(m; u) = m^{-2}\rho(u - \sqrt{\log(e+1/m^2)})$ ($0$ at $m=0$): $C^\infty(\mathbb{R}^2)$, bounded in $u$ for each fixed $m$, full rank, yet $\frac{1}{n}\sum f(m_0; g^0_i) \ge \frac{n^{1/2}e^{-2\sqrt{2\log n}}}{2(\log n)^2} \to +\infty \ne 0$. **(b) Super-polynomial in $u$ with transposes:** $x^0=\mathbf{1}$, $x^1=e^{g^0}$ ($A$), $x^2=g^1$ ($A^\top$), test $e^{|g^2|}$: $Z^2$ contains $e^{Z^0} - e^{1/2}$, so $\mathbb{E}[e^{|Z^2|}] = +\infty$. **(c) Test:** $e^{(g^0)^2}$. | Verified in Step 1 of Counterexample 3.2 (for (a)) and Gaussian conditioning of $A^\top A e^{g^0}$ (for (b)). |
| 5. `RankStableG` (with transposes, degree $> 2$ test or $> 1$ input) | **Counterexample 3.2:** 3 uses ($A, A, A^\top$), $\varphi_1 \in C^\infty(\mathbb{R}^2)$ bounded, $\varphi_2(u) = \operatorname{sgn}(u)|u|^{1/4}$, test $(g^2)^4 \to +\infty \ne 0$ (and Use 3 $g^3 = B(g^2)^2$ breaks $e^{-u^2}$). | Verified in §3.2. |
| 6. Summability for **complete** convergence | $\Theta_n = \mathbf{1}\{U \le 1/n\} \to 0$ a.s. (independent of $W_n$), test $\Theta_n$: a.s. holds, complete fails ($\sum 1/n = \infty$). Same for non-summable rank failures coupled via $\{U \le p_n\}$. | P70 §4; Theorem 2.5(2). |
| 7. Independence $\Theta_n \perp W_n$ for external $\Theta_n$ in **internal inputs** | **Counterexample 1.10:** 1 matrix, no transposes, full rank, TP III parameter-controlled, linear growth, $\|\Theta_n\|_\infty \le n^{-1/8}$, yet $\frac{1}{n}\sum (g^1_i)^4 \to +\infty \ne 3$ (and P70 §11 for discontinuous tests). | Verified in §1.7. |

---

## Target T5: Forward-Only TP I Controlled-Growth Version ($\mathcal{A}_{\mathrm{ctrl}}$)

Assume `OneOrientation mat tr` (no matrix used in both $W$ and $W^\top$). Call $g : \mathbb{R}^r \to \mathbb{R}$ **controlled** (`Programs.Measurable.Controlled`) if $\exists A, B \ge 0,\; \beta \in (0, 2)$ such that $|g(x)| \le A \exp(B \|x\|_\infty^\beta)$ for all $x \in \mathbb{R}^r$. Define **$\mathcal{A}_{\mathrm{ctrl}}$** by replacing the polynomial-in-$u$ bound in $\mathcal{A}_{\mathrm{loc}}$ with a local-in-$m$ controlled-in-$u$ bound: $\exists \delta > 0, A, B \ge 0, \beta \in (0, 2)$ such that $|f(m; u)| \le A \exp(B\|u\|_\infty^\beta)$ whenever $\|m - m^*_{<a}\|_\infty \le \delta$.

**What changes in `LocReg`, `comp_cont`, and the LLN [Proved]:**
1. **Linearity of `zG` under `OneOrientation`:** Since `oppClass` never occurs, `aRow_s = e_s`, `gamRow_s = λ_s L_ss e_s`, and `newG_k` has no `dir_s` terms. Thus $\mathrm{zG}_k(\theta, e)$ is **linear in $e$** and polynomial (degree $\le 3$) in $\theta$: on $\|\theta - \theta_0\|_\infty \le 1$, each coordinate of $\mathrm{zG}_k(\theta, e)$ satisfies `LocReg` with $p = 1$ (linear envelopes $D_{i,j}(e) \le C_i(1 + \|e\|_\infty)$).
2. **`LocRegCtrl F θ₀`:** Identical to `LocReg` except $C(1 + \|e\|)^p$ is replaced by $A \exp(B \|e\|_\infty^\beta)$ with $0 < \beta < 2$. Closed under sums and products (passing to $\max(\beta_1, \beta_2) < 2$ as in [`Controlled.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Measurable/Controlled.lean#L54-L75)).
3. **`LocRegCtrl.comp_cont_lin`:** Composing a Borel controlled $g$ ($|g(x)| \le A_g e^{B_g \|x\|_\infty^\beta}$, continuous at $F(\theta_0, e)$ a.e.) with linearly-bounded `LocReg` arguments ($p_i \le 1$, $C_a = \sum C_i$, $M := 2(1 + C_a)$) gives $\rho_j(e) = \sum_i |D_{i,j}(e)| + \frac{1}{j+1} \le (C_a + 1)(1 + \|e\|_\infty)$ and
   $$0 \le D'_j(e) = \omega_g(F(\theta_0, e), \rho_j(e)) \le 2 A_g \exp\big(B_g M^\beta (1 + \|e\|_\infty)^\beta\big) \le A' \exp(B' \|e\|_\infty^\beta),$$
   with $B' := B_g (2M)^\beta$ and $A' := 2 A_g e^{B'}$ (using $(1 + \|e\|_\infty)^\beta \le 2^\beta(1 + \|e\|_\infty^\beta)$). The exponent $\beta < 2$ is **preserved**.
4. **Explicit $L^4$ moment bound via Young's inequality:** For any $q \ge 1$, $B \ge 0$, $\beta \in (0, 2)$, Young's inequality with $p_1 = 2/\beta$ and $p_2 = 2/(2 - \beta)$ applied to $q B |z|^\beta = (z^2/(2\beta))^{\beta/2} \cdot ((2\beta)^{\beta/2} q B)$ gives
   $$q B |z|^\beta \le \frac{1}{4} z^2 + C_*(q B, \beta), \qquad C_*(q B, \beta) := \frac{2 - \beta}{2}\big((2\beta)^{\beta/2} q B\big)^{\frac{2}{2 - \beta}}.$$
   Since $\|\xi\|_\infty^\beta \le \sum_{c < K} |\xi_c|^\beta$ and $\mathbb{E}_{Z \sim \mathcal{N}(0, 1)}[e^{Z^2/4}] = \sqrt{2}$, we obtain $\mathbb{E}[e^{q B \|\xi\|_\infty^\beta}] \le 2^{K/2} \exp(K\, C_*(q B, \beta)) < \infty$. Setting $q = 1$ gives dominated convergence ($\mathbb{E}|D_j| \to 0$); setting $q = 4$ in Lemma 2.1 gives the explicit rate:
   $$\mathbb{P}\!\left(\left\{\left|\frac{1}{n}\sum_{i=1}^n F(\hat\theta_n, E_i) - \mathbb{E} F(\theta_0, \xi)\right| \ge \varepsilon\right\} \setminus R_n\right) \le \mathbb{P}\!\left(\left\{\|\hat\theta_n - \theta_0\| \ge \frac{1}{j+1}\right\} \setminus R_n\right) + \frac{1944\, A^4\, 2^{K/2} \exp\big(K\, C_*(4 B, \beta)\big)}{\varepsilon^4 n^2}.$$
5. **Theorem 5.1 (Controlled NETSOR⁺ master theorem — with rate off $B_n$, and rank-free in probability) [Proved].**
   *Under `OneOrientation mat tr`, for every $\mathcal{A}_{\mathrm{ctrl}}$ program:*
   - *(a) Rate / a.s.:* Theorems 1.7, 2.2, 2.3, and 2.5 hold verbatim (with `LocRegCtrl` in place of `LocReg`): eventwise $O(n^{-2})$ tails off $B_n$, complete convergence under `RankStableI SummableRate`, and a.s. on any coupled space under eventual a.s. rank stability.
   - *(b) Unconditional rank-free in probability:* Replacing `MomBdd` by `ExpMomBdd` ($\forall B > 0, \beta \in (0, 2),\; \frac{1}{n}\sum_i e^{B\|g_i\|_\infty^\beta} = O_{\mathbb{P}}(1)$) and G5a by P76 Theorem B (`netsor_controlled_master_rate` in [`Measurable/Master.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Measurable/Master.lean#L64-L69)) in Theorem 3.3(R2) — using $\exp(B\|g^{<a+1}_i\|_\infty^\beta) \le \exp(B\|g^{<a}_i\|_\infty^\beta) + \exp(B(M(a+1))^{\beta/2}\|E_{<a+1,i}\|_\infty^\beta)$ on $\{\frac{1}{n}\|x^a\|_2^2 \le M\}$ — proves convergence in probability of all moments and $\mathcal{A}_{\mathrm{ctrl}}$ tests with **no rank hypothesis at all**. $\square$

---

## Target T6: Lean 4 + Mathlib Formalisation Plan

New directory `formal/TensorEngine/Proofs/Programs/ParamCtrl/` (one concept per module, small lemmas, reusing `Programs/NonSmooth/Reg.lean`, `Programs/Rate/{Defs,Ideal,Fourth,CvI,Param}.lean`, and `Programs/General/X/*`).

### Dependency Order of Modules and Exact Statements

#### Module 1: `ParamCtrl/Osc.lean` (~90 lines) — Open-ball oscillation
```lean
def PolyBdd {r : ℕ} (g : (Fin r → ℝ) → ℝ) : Prop :=
  ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ x, |g x| ≤ C * (1 + ‖x‖) ^ p

def ballSup {r : ℕ} (g : (Fin r → ℝ) → ℝ) (p : (Fin r → ℝ) × ℝ) : ℝ :=
  sSup (g '' Metric.ball p.1 p.2)

def osc {r : ℕ} (g : (Fin r → ℝ) → ℝ) (p : (Fin r → ℝ) × ℝ) : ℝ :=
  ballSup g p + ballSup (-g) p
```
Small lemmas in order:
1. `bddAbove_image_ball`: `(|g y| ≤ C * (1 + ‖y‖) ^ p) → 0 < ρ → BddAbove (g '' Metric.ball x ρ)`
2. `ballSup_le_poly`: `(|g y| ≤ C * (1 + ‖y‖) ^ p) → 0 < ρ → ballSup g (x, ρ) ≤ C * (1 + ‖x‖ + ρ) ^ p`
3. `isOpen_ballSup_gt_pos`: `PolyBdd g → ∀ t, IsOpen {p | 0 < p.2 ∧ t < ballSup g p}`
4. `measurable_ballSup`: `PolyBdd g → Measurable (ballSup g)` (via `measurable_of_Ioi`)
5. `measurable_osc`: `PolyBdd g → Measurable (osc g)`
6. `osc_nonneg`: `PolyBdd g → ∀ p, 0 ≤ osc g p`
7. `abs_sub_le_osc`: `PolyBdd g → ‖y - x‖ < ρ → |g y - g x| ≤ osc g (x, ρ)`
8. `osc_le_poly`: `(|g y| ≤ C * (1 + ‖y‖) ^ p) → 0 < ρ → osc g (x, ρ) ≤ 2 * C * (1 + ‖x‖ + ρ) ^ p`
9. `tendsto_osc_zero`: `PolyBdd g → ContinuousAt g x → (∀ j, 0 < ρ j) → Tendsto ρ atTop (𝓝 0) → Tendsto (fun j => osc g (x, ρ j)) atTop (𝓝 0)`

#### Module 2: `ParamCtrl/CompCont.lean` (~90 lines) — `LocReg.comp_cont` and corollaries
1. `LocReg.comp_cont`:
```lean
theorem LocReg.comp_cont {Θ : Type*} [SeminormedAddCommGroup Θ] {K r : ℕ} {θ₀ : Θ}
    {g : (Fin r → ℝ) → ℝ} (hg_m : Measurable g) (hg_b : PolyBdd g)
    {F : Fin r → Θ → (Fin K → ℝ) → ℝ} (hF : ∀ i, LocReg (F i) θ₀)
    (hg_c : ∀ᵐ e ∂(stdPi K), ContinuousAt g (fun i => F i θ₀ e)) :
    LocReg (fun θ e => g (fun i => F i θ e)) θ₀
```
2. `PB.comp_pb`: `Measurable g → PolyBdd g → (∀ i, PB (f i)) → PB (fun ξ => g (fun i => f i ξ))`
3. `PExpr.ae_continuousAt_of_noKinkAtom`: `ex.WF → ex.NoKinkAtom μ u → ∀ᵐ ω ∂μ, ContinuousAt ex.eval (u ω)` (recovers `LocReg.eval`)
4. `paramCtrl_imp_classALoc`: TP III parameter control at $m^*$ + a.e. frozen continuity $\implies$ local-in-$m$ polynomial-in-$u$ bound + joint a.e. continuity (Corollary 1.5).

#### Module 3: `ParamCtrl/RegRate.lean` (~110 lines) — Fourth-moment rate & `RateIdeal` LLN
1. `memLp_four_of_bound`: `Measurable f → (∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) → MemLp f 4 (stdPi K)`
2. `fourth_center_le` & `fourth_center_le_nonneg`: explicit constants $19\,\mathbb{E}[\psi^4]$ and $5\,\mathbb{E}[\psi^4]$
3. `lln_param_reg_rate`: explicit fourth-moment bound off any measurable $R_n$ (Lemma 2.1, constant $1944\, C^4 2^{4p}(1 + \mathbb{E}\|\xi\|_\infty^{4p}) / (\varepsilon^4 n^2)$)
4. `lln_param_reg_I`:
```lean
theorem lln_param_reg_I {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I 2)
    {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocReg F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n K)
      (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K))
```
5. `lln_param_reg_off`: `InvSqRate` version off a bad event sequence `R : ∀ n, Set (Fin n → Fin K → ℝ)`.

#### Module 4: `ParamCtrl/Defs.lean` (~70 lines) — Semantic classes $\mathcal{A}$ and $\mathcal{A}_{\mathrm{loc}}$
```lean
def stacked {a : ℕ} (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) (v : Fin (a + a) → ℝ) : ℝ :=
  f (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))

def limPtA {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K a : ℕ) (ξ : Fin a → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b)
    (zG mat tr σ φ a (thetaStarG mat tr σ φ ψ K a) ξ)

def ClassA_at {a : ℕ} (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ)
    (u : (Fin a → ℝ) → Fin (a + a) → ℝ) : Prop :=
  Measurable (stacked f) ∧ PolyBdd (stacked f) ∧
    ∀ᵐ ξ ∂(stdPi a), ContinuousAt (stacked f) (u ξ)

def ClassA {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  (∀ a < K, ClassA_at (φ a) (limPtA mat tr σ φ ψ K a)) ∧
    ∀ b ≤ K, ClassA_at (ψ b) (limPtA mat tr σ φ ψ K b)

def ClassALoc_at {a : ℕ} (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ)
    (m₀ : Fin a → ℝ) (u : (Fin a → ℝ) → Fin (a + a) → ℝ) : Prop :=
  Measurable (stacked f) ∧
    (∃ (δ : ℝ) (C : ℝ) (p : ℕ), 0 < δ ∧ 0 ≤ C ∧
      ∀ m v, ‖m - m₀‖ ≤ δ → |f m v| ≤ C * (1 + ‖v‖) ^ p) ∧
    ∀ᵐ ξ ∂(stdPi a), ContinuousAt (stacked f) (u ξ)

def ClassALoc {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  (∀ a < K, ClassALoc_at (φ a)
      (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b)
      (limPtA mat tr σ φ ψ K a)) ∧
    ∀ b ≤ K, ClassALoc_at (ψ b)
      (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
      (limPtA mat tr σ φ ψ K b)
```

#### Module 5: `ParamCtrl/RowRegA.lean` (~120 lines) — `locReg_stGA`
1. `meas_xM_A`, `measurable_momF_A`, `measurable_inp_zGA` (using only `Measurable (stacked _)`).
2. `contAt_lift`: invariance of `∀ᵐ ξ ∂stdPi k, ContinuousAt (stacked f) (ptAt ...)` for $a \le k \le K$ via `stdPi_map_init`.
3. `locReg_inpM_A`, `locReg_newDM_A`, `locReg_stGA`, `locReg_inp_zGA`, `locReg_mom_zGA` (copying `NonSmooth/RowReg.lean` with `LocReg.comp_cont` in place of `LocReg.eval`).

#### Module 6: `ParamCtrl/MasterI.lean` (~180 lines) — Main theorem for $\mathcal{A}$ in any `RateIdeal I 2` & off-$B_n$
1. `gramA_stage`, `rowPivot_measure_A`, `rowPivot_measure_init_A`.
2. `thetaHatA_cvI`: stage induction in any `RateIdeal I 2` under `PivotsOKI I mat tr σ φ ψ K k0` and `ClassA`.
3. **Exact main theorem replacing `PExpr` by class $\mathcal{A}$ (`netsorA_master_I` and `netsorA_moments_I`):**
```lean
theorem netsorA_master_I {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I 2)
    {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (K : ℕ)
    (hA : ClassA mat tr σ φ ψ K)
    (hRS : RankStableI I mat tr σ φ ψ K)
    (f : (Fin K → ℝ) → ℝ) (hfm : Measurable f) (hfb : PolyBdd f)
    (hfc : ∀ᵐ ξ ∂(stdPi K), ContinuousAt f
      (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ)) :
    CvI I (fun n => matsLaw M n)
      (fun n Ws => (∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n)
      (∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K))

theorem netsorA_moments_I {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I 2)
    {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (K : ℕ)
    (hA : ClassA mat tr σ φ ψ K)
    (hRS : RankStableI I mat tr σ φ ψ K) {b : ℕ} (hb : b ≤ K) :
    CvI I (fun n => matsLaw M n)
      (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
      (∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
        (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b))
```
4. `netsorA_master_off_rank`: eventwise `InvSqRate` off $B_n$ (`badRankExec`).
5. `netsorA_master_as_given`: a.s. convergence on any coupled $(\Omega, P, W)$ under eventual a.s. rank stability alone (Theorem 2.5).

#### Module 7: `ParamCtrl/Clamp.lean` (~160 lines) — $\mathcal{A}_{\mathrm{loc}}$ and external parameters
1. `clampBox`, `phiClamp`, `psiClamp`, `classA_clamp`, `thetaStarG_clamp`.
2. `exec_eq_clamp_of_not_bad`: pathwise identity of `gvarsT`, `momF`, `empPivot` up to stage $u$ off $E_u^{\mathrm{bad}}$.
3. `pivotsOKI_clamp`: stage induction proving `RankStableI I` transfers from $(\varphi, \psi)$ to $(\tilde\varphi, \tilde\psi)$.
4. `netsorALoc_master_I`, `netsorALoc_moments_I`, `netsorALoc_master_off_rank`, `netsorALoc_master_as_given` (same signatures as Module 6 with `ClassALoc` and local-in-$m$ tests!).
5. `cubeOsc`, `continuous_cubeOsc`, `test_ext_transfer_A` (Proposition 1.8) and `netsorALoc_ext_indep` (Proposition 1.9(1) & Theorem 2.3 with $\vartheta$-uniformity).

#### Module 8: `ParamCtrl/RankA.lean`, `ParamCtrl/YangA.lean`, `ParamCtrl/NoRankA.lean` (~220 lines total)
- `RankA.lean`: `pb_stGA`, `limit_span_A`, `limit_grel_A`, `badA_in_I`, `exactInI_A`, `rankStableI_invSq_of_degMomentFree_A` (Theorem 3.1).
- `YangA.lean`: generalise `limit_rank_eq`, `rankStableG_of_yang`, `rankStableI_summable_of_yang`, `rankStableI_summable_of_yangCond` from `JointPL` to `ClassALoc` (Corollary 2.4).
- `NoRankA.lean`: `goodBad_split_A`, `netsorALoc_master_of_momBdd` (R1), `netsorALoc_master_oneOrientation` (R2), `netsorALoc_master_linQuad` (R3), using `Programs.Measurable.netsor_measurable_master_rate`.
- *(Optional Module 9: `ParamCtrl/CtrlTP1.lean` for T5: `LocRegCtrl`, `exp_moment_young`, `lln_param_regCtrl_I`, `netsorACtrl_master_I`, `netsorACtrl_oneOrientation_noRank`.)*

*(Cleanup opportunity once verified: `NonSmooth/RowReg.lean`, `NonSmooth/Master.lean`, `NonSmooth/Thm.lean`, and `NonSmooth/RankPWThm.lean` all become short corollaries of `ParamCtrl` via `PExpr.ae_continuousAt_of_noKinkAtom`.)*

---

## Generalisations, Hardening, and Most Valuable Next Result

### G1. Arbitrary Polynomial Tail Rates $O(n^{-s})$ off $B_n$ (`FastRate` off rank failures) **[Proved]**
Every measurable polynomially bounded function belongs to $L^{2s}(\gamma_K)$ for **every** $s \in \mathbb{N}$ (not only $s = 2$). Extending `Rate/Fourth.lean`'s binomial-expansion induction to $2s$-th moments of sums of iid centered $L^{2s}$ variables yields $\mathbb{E}[(\sum_{i=1}^n X_i)^{2s}] \le C_s\, n^s\, \mathbb{E}[X_1^{2s}]$ (Rosenthal/Marcinkiewicz–Zygmund), hence $\mathbb{P}(|\frac{1}{n}\sum_i \psi(E_i) - \mathbb{E}\psi| \ge \delta) \le C(s, \psi, \delta)/n^s$ for every $s \ge 1$. Plugging this into Lemma 2.1 and Theorem 2.3 upgrades the off-$B_n$ bound from $O(n^{-2})$ to **`FastRate` ($O(n^{-s})$ for every $s \in \mathbb{N}$)**, and upgrades Theorem 3.1 (`DegMomentFree`) to **`RankStableI FastRate`**.

### G2. Variable-Width / Rectangular / Block NETSOR⊤⁺ Programs **[Proved — structural transfer]**
Because `LocReg.comp_cont` (Lemma 1.2), `lln_param_reg_rate` (Lemma 2.1), and the clamp reduction (Theorem 1.7) depend only on iid Gaussian rows $E_i \sim \mathcal{N}(0, I_K)$ and a seminormed parameter space $\Theta$, they transfer directly to multi-width / rectangular block programs (as in `Blocks/` and `VardimPL/`), where each dimension class $d$ of width $n_d \asymp n$ has its own iid row array and `LocReg` predicate, with `n_d^{-2}` replaced by `(\min_d n_d)^{-2}`.

### G3. Stratum-Restricted Continuity Under Exact Algebraic Relations **[Proved]**
In Proposition 1.3, joint continuity on all of $\mathbb{R}^{2a}$ is sharp on unconstrained `ParG a`, and P70 §1 shows it is needed even on the rank stratum when a zero-pivot use reads a moment (because $\hat L_{21} = 1 + m$ fluctuates off the diagonal). However, if a closed submanifold/subspace $\mathcal{M}_a \subset \mathbb{R}^{2a}$ is preserved **pathwise** off $B_n$ (for example, $g^2 = g^1$ from a moment-free repeated input), restricting the oscillation $\omega_g$ to $B_\infty(x, \rho) \cap \mathcal{M}_a$ retains joint Borel measurability on $\mathcal{M}_a \times \mathbb{R}$ and relaxes joint continuity to continuity **relative to $\mathcal{M}_a$** at $(m^*_{<a}; Z^{<a}(\xi))$ a.e.

### G4. The Most Valuable Next Result **[Heuristic / Open Target]**
**Rank-free NETSOR⊤⁺ at all polynomial degrees for piecewise-Lipschitz (`PExpr` with `KinksOK`) and locally-Lipschitz-a.e. programs.**

Look closely at *why* Counterexample 3.2 broke rank-free NETSOR⊤⁺: it required **both** a spiky vanishing empirical residual ($q_1 \approx n^{1/4}$ on $n^{1/2}$ coordinates, coming from a non-JointPL moment-reading zero-pivot $\varphi_1$) **and** a sub-Lipschitz singularity ($\varphi_2(u) = \operatorname{sgn}(u)|u|^{1/4}$ with Hölder exponent $\gamma = 1/4 < 1/2$, making $|\langle a_1, x^2 - \bar x^2\rangle_n| \asymp \hat L_{11}^\gamma \gg \hat L_{11}$ so that the $1/\hat L_{11}$ normalization in $q_1 = r_1/\hat L_{11}$ is over-amplified by $\hat L_{11}^{\gamma - 1} \to \infty$).

By contrast, for **piecewise pseudo-Lipschitz nonlinearities (`PExpr` satisfying `KinksOK`)** — the exact class of ReLU / sign / Adam ($\varepsilon = 0$) / Muon training programs in [`Programs/NonSmooth/TrainThm.lean`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/TrainThm.lean) and [`Programs/Adam/`](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Adam/Eps0.lean) — when a coordinate shifts by $\hat L_{11} a_1$, each step discontinuity $\mathbf{1}\{\kappa > 0\}$ with no atom at $0$ (bounded density of $\kappa(Z)$ near $0$) flips only a fraction $O(\hat L_{11})$ of rows, so its correlation with $a_1$ still scales as $O(\hat L_{11})$ (matching Stein's lemma, $\gamma = 1$ rather than $\gamma < 1$), which cancels the $1/\hat L_{11}$ factor in $q_1$!

Therefore, the single most valuable next theorem is to prove (or refute) that **`ZdotMom` (hence `MomBdd` and rank-free convergence at every polynomial degree via Theorem 3.3(R1)) holds unconditionally for `PExpr` programs with `KinksOK` (and bounded kink density)**, closing the exact gap between `Programs/NoRank` (`JointPL`, rank-free) and `Programs/NonSmooth` (`PExpr`, currently requiring `RankStableG` whenever a zero-limit-pivot use reads a moment) and directly removing rank-stability side conditions from formalised non-smooth training laws.
