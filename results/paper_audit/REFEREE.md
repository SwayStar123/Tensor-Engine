# Adversarial referee report: five "paper error" claims

Method: each claim was re-derived from the arXiv TeX under `references/arxiv/`, with the aim of refuting it. Latest
versions were checked on arxiv.org on 2026-11-24: 2512.22382 has only v1; 2505.01618 v4 (19 Jan 2026); 2308.01814 v2;
2310.17813 v2; 2009.10685 v3. The local copies are the latest in every case. Journal or conference versions and
author errata outside arXiv were **not** checked; every footnote should name the arXiv version.

| # | Row | Verdict |
|---|-----|---------|
| 1 | `cdp-ref-ln_f_eps` | CONFIRMED-WITH-CAVEAT (internal inconsistency; rests on reading one table label) |
| 2 | `completep-cdp-emb_eps` | CONFIRMED (v2 and v3 only; v1 had no such row; fixed and acknowledged in v4) |
| 3 | `tp4b-9a-1` | CONFIRMED for the lemma; the "gap in the theorem" half is our interpretation, soften it |
| 4 | `spectral-9a-1` | CONFIRMED (appendix-only slip; v1 and v2 identical) |
| 5 | `tp3-9a-9` | CONFIRMED |

None is refuted. Numeric spot checks (numpy, throwaway script, not in the repo) agree with all five.

## 1. Complete(d)P (2512.22382v1): final-norm Adam ε. CONFIRMED-WITH-CAVEAT

Decisive lines:
- `completedp_table.tex:47`: `Hidden weights/biases/norms ... $ \times \mNmone$ & $ \times \mNmone \times \mLmalpha$`.
- `completedp_table.tex:49`: `Input Emb. & & $ \times \mNmone$ & $ \times \mNmone$ \completepprevious{$\times 1$}`.
- `completedp_table.tex:50`: `Output weights/biases/norms & &                  &  & \\` (both cells empty, i.e. no width factor).
- `completedp_table.tex:37,44`: unembedding init variance `\times \mNmtwo`, LR `\times \mNmone`, no output multiplier
  (`:28` "Unaugmented"), so unembedding entries are Θ(1/N).
- `completedp_table.tex:36,43`: the init and LR blocks list `Unemb. LN` as its own row, separate from hidden norms.
- `sections/appendix.tex:152`: "the backpropagated gradients with respect to hidden (pre-)activations are expected to
  have entries of size $\Theta(1/N)$".
- `sections/appendix.tex:169`: "The scale of the AdamW $\epsilon$ should match the scale of the gradient".
- `sections/appendix.tex:177-179`: the embedding argument: output-side gradients Θ(1/N), inputs constant, hence ε ∝ 1/N.

Re-derivation: the gradient at the final norm's output is W_unembᵀ ∂L/∂logits, Θ(1/N) per entry for a fixed
vocabulary. The gain's gradient is that times the Θ(1) normalised input, coordinate by coordinate, with no sum over
width (the gain is not width-shared, unlike the QK norms of appendix.tex:155-170). So it is Θ(1/N), and the paper's
rule gives ε ∝ 1/N. This is word for word the paper's own embedding argument. Numeric check: RMS gain gradient × N
is 0.91, 1.03, 0.99, 1.01 at N = 256, 1024, 4096, 16384.

Refutation attempts that failed: (a) width-shared parameter (no: one gain per coordinate); (b) Θ(1) unembedding
entries (no: variance ×m_N⁻², LR ×m_N⁻¹); (c) a later version (none exists); (d) the appendix arguing otherwise (it
argues only for the unembedding weights, appendix.tex:181-186).

Caveats to state:
1. The claim depends on reading "norms" in the row "Output weights/biases/norms" as the final LayerNorm ("Unemb. LN"
   in the other blocks). No other reading is evident, but the paper never spells it out, and its code was not checked.
2. It is an inconsistency with the paper's own stated rule, not a refuted theorem or experiment; the paper reports no
   result that we show to be wrong. The "μP (Table 3)" column has the same empty cell.
3. The output weights and output biases in the same row are correct (their gradients are Θ(1)).

Row sentence: accurate, slightly too assertive. Suggested:

> In Complete(d)P's Table 1 (arXiv v1) the row "Output weights/biases/norms" has no width factor on Adam ε. For the
> weights and biases that matches the paper's rule that ε tracks the gradient scale. For the final LayerNorm gain, as
> we read that row, the same rule gives ε ∝ 1/N, as the table assigns to hidden norms and to the input embedding: its
> gradient is a hidden-activation gradient (Θ(1/N) by the paper's appendix) times a Θ(1) normalised input.

## 2. CompleteP (2505.01618): embedding / unembedding Adam ε. CONFIRMED

Version history (arxiv.org): v1 2 May 2025, v2 14 May 2025, v3 22 Oct 2025, v4 19 Jan 2026.

- v1 `main.tex:227-229`: only `AdamW $\epsilon$ (residual blocks)`; no Emb./Unemb. ε row.
- v2 `main.tex:231-233` and v3 `main.tex:237-239`: `AdamW $\epsilon$ (Emb. \& Unemb.)` is `\epsilon_{\text{base}}` in
  all three columns (SP, μP, α).
- v4 `main.tex:237-239`: SP `\epsilon_{\text{base}}`; μP and α columns `\epsilon_{\text{base}} \cdot m_N^{-1}`.
- v4 `main.tex:166` (footnote): "Thanks to \citep{mlodozeniec2025...} for finding typos in our
  \cref{tab:parameterization-summary} AdamW $\epsilon$ emb. \& unemb. prescriptions and mistakes in our official code!
  We have updated ... to reflect the $\epsilon_{\text{base}} \cdot m_N^{-1}$ prescriptions from Equation
  \cref{eqn:adam_eps}".
- Appendix, every version: `\epsilon^\ell = \epsilon_0 N^{-1} \ , \ \ell \in \{ 0, L \}` (v1 and v2
  `appendix.tex:212`, v3 `:221`, v4 `:222`).
- Complete(d)P `sections/completedp.tex:42`: "mistakenly derived the wrong scaling for the AdamW $\epsilon$ scaling for
  the input embedding"; `sections/appendix.tex:183-186` covers the unembedding in the multiplier gauge.

Re-derivation: with CompleteP's 1/N unembedding multiplier and Θ(1) unembedding weights, both the embedding and the
unembedding gradients are Θ(1/N), so ε ∝ 1/N; the SP column is rightly unchanged.

Notes: the audit row's quote "v3 appendix.tex:212" has the wrong line (v3 is `:221`; `:212` is v1 and v2). The row's
"Paper" cell says "v1-v4", but only v2 and v3 are affected. Complete(d)P's "mistakenly derived" overstates it: the
appendix derivation was right in every version and only the table was wrong, which the authors call "typos".

Row sentence: accurate and neutral. Minor tightening:

> Versions 2 and 3 of CompleteP's Table 1 gave the embedding and unembedding Adam ε no width factor, although the
> paper's own appendix has ε ∝ 1/N for those layers. Complete(d)P pointed this out, and CompleteP v4 (January 2026)
> corrected the table and credits them.

## 3. TP4b (2308.01814v2): `lem:preserve_positivity`. CONFIRMED-WITH-CAVEAT

- `TP4b.tex:1391-1393`: "preserves positivity if $F(x)>0$ whenever $x>0$".
- `TP4b.tex:3281-3291`: "If $F,G:\R\to\R$ preserve positivity and are nonnegative, then $\EV F(X)G(Y)>0$ for any
  nonzero random variables $X,Y$ with $\EV XY\ge0$."
- `TP4b.tex:3296-3298` (proof): "Obviously, $\EV XY\ge0$ implies there is nonzero probability that both $X$ and $Y$,
  and thus $F(X)$ and $G(Y)$ are positive."
- Used at `TP4b.tex:3242` and `:3251`, inside the proof of `thm:r=0impliesFL`.

Re-derivation: F = G = relu is nonnegative and preserves positivity. X = Y = −1 is nonzero with E XY = 1, and
E F(X)G(Y) = 0. A centred counterexample: (X,Y) = (−1,−1) w.p. ½, (2,0) w.p. ¼, (0,2) w.p. ¼ gives E X = E Y = 0,
E XY = ½, E relu(X)relu(Y) = 0 (checked numerically). No reading of "nonzero" rescues the statement. It does hold for
centred jointly Gaussian nonzero pairs: P(X>0, Y>0) = ¼ + arcsin(ρ)/2π ≥ ¼.

Caveats:
1. The numbers "Lemma 3.1.5" and "Thm 3.1.3" were inferred from the TeX counters (`report` class, `thm` numbered per
   section, shared counter), not read from the PDF. They are consistent with the source (chapter 3, section 1, fifth
   environment), but confirm against the PDF before printing, or cite the "positivity" helper lemma by description.
2. "The proof of Thm 3.1.3 applies it to non-Gaussian pairs, leaving a gap" is our reading of which (X, Y) the two
   call sites use; the paper does not say. At the call sites X is Gaussian and Y = h̃₁ᴸ is a nonlinear image, so the
   Gaussian repair does not apply literally, but the needed positivity may follow from other structure (for example
   independence of X and Y with P(Y>0) > 0). Nothing here shows the theorem false. Do not say or imply it is.

Suggested sentence:

> The positivity helper lemma (Lemma 3.1.5 in arXiv v2) is false as stated: X = Y = −1 with F = G = relu satisfies its
> hypotheses and gives E F(X)G(Y) = 0, since E XY ≥ 0 does not force X and Y to be positive together. It holds for
> centred jointly Gaussian pairs. The proof of the theorem that uses it would need a separate argument where the pair
> is not jointly Gaussian; we do not claim the theorem itself fails.

## 4. Spectral Condition (2310.17813v2): natural spectral norm factor. CONFIRMED

Convention check (the main route to a refutation):
- `sections/preliminaries.tex:24-28`: "The spectral norm of a matrix $\mA \in \R^{m \times n}$ is given by ...
  $\max_{\vv \in \R^{n} \backslash \{\mathbf{0}\}} \frac{\norm{\mA \vv}_2}{\norm{\vv}_2}$". So ℝ^{m×n} acts on ℝⁿ:
  input dimension n, output dimension m. The paper uses this convention throughout (`intro.tex:38`:
  `\mW_\ell\in\R^{\width_\ell \times \width_{\ell-1}}`).
- `apps/nondimensionalization.tex:111-113`: dense $\vv \in \R^m$: `\nnorm{\vv}_{\tilde{2}} \defeq \frac{1}{\sqrt{m}} \norm{\vv}_2`.
- `:125`: the natural spectral norm "is defined as the induced spectral norm".
- `:128-130`: "if both the input and output spaces are dense, then the natural spectral norm of $\mA \in \R^{m \times n}$
  is `\nnorm{\mA}_{\tilde{*}} \defeq \frac{\sqrt{m}}{\sqrt{n}} \norm{\mA}_*`".
- `:152-161` asks `\nnorm{\mW_\ell}_{\tilde{*}} = \Theta(1)`; `intro.tex:41` asks
  `\norm{\mW_\ell}_* = \Theta(\sqrt{\width_\ell/\width_{\ell-1}})`.

Re-derivation: sup_v (‖Av‖₂/√m)/(‖v‖₂/√n) = √(n/m)·‖A‖_*. With m = n_ℓ, n = n_{ℓ−1} and the main-text condition
this is Θ(1), as the appendix intends; the printed factor gives n_ℓ/n_{ℓ−1}. Numeric check with m = 30, n = 300: induced
norm 70.39 = √(n/m)‖A‖_*, printed formula 7.04. The only reading that saves the printed factor is ℝ^{m×n} with input
dimension m, which contradicts the paper's own definition of the spectral norm. arXiv v1 has the identical line; a
commented-out earlier draft in the source has it too. The formula follows "defined as the induced norm", so it is a
stated consequence that is wrong, not a free definition.

Caveats: an isolated slip in an appendix; the main-text condition, parametrisation and all results are unaffected. The
row's "Condition 1′" and "App. E" are our labels: the source numbers the natural-norm condition with the ordinary
condition counter, and the appendix letter was inferred from `\input` order. The TMLR version was not checked.

Suggested sentence:

> In the appendix on natural norms (arXiv v1 and v2), the natural spectral norm of A ∈ ℝ^{m×n} between dense spaces is
> printed as (√m/√n)‖A‖_*. With the paper's convention that such a matrix maps ℝⁿ to ℝᵐ, the norm induced by the RMS
> norms is √(n/m)‖A‖_*, and only that factor makes the appendix's Θ(1) condition agree with the main-text spectral
> condition. The main results are unaffected.

## 5. TP3 (2009.10685v3): Jacobian singular values. CONFIRMED

- `NNjacobian.tex:32`: `J=W^{L}D^{L-1}W^{L-1}D^{L-2}\cdots W^{2}D^{1}`, with `D^{l}=\Diag(\phi'(h^{l}))` (`:34`).
- `:52`, `:56`: the derivation carries `\Spec{(D^{1})^{2}}`.
- `:58`: "$\lim_{n\to\infty}\Spec{(D^{l})^{2}}$ is ... distributed like $\phi'(Z^{h^{l}})$" (the square is dropped here).
- `:79`: `\Spec{J^{\trsp}J}\asto\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots\boxtimes\mu_{\phi'(Z^{h^{L-1}})}\boxtimes\mump^{\boxtimes(L-1)}`.
- `:81`: "$\mu_{\phi'(Z^{h^{l}})}$ is the distribution of the random variable $\phi'(Z^{h^{l}})$".
- `:74-76`: the hypothesis is only a bounded weak derivative; `:84` names tanh as covered.

Re-derivation: JᵀJ contains each D^l twice, so the limit is the free convolution of the laws of φ′(Z^{h^l})², as the
paper's own lines 52 and 56 have it. For φ(z) = 2z, J = 2^{L−1}W^L⋯W², so the spectrum of JᵀJ is 4^{L−1} times the
Marchenko-Pastur product, while the theorem as printed gives 2^{L−1} times. Numeric check (tanh, L = 3, n = 2000): the
mean eigenvalue of JᵀJ is 0.3256; ∏E φ′(Z)² = 0.3260; ∏E φ′(Z) = 0.4982. The two laws coincide when φ′ ∈ {0,1}
(ReLU) and for the identity, which is why the paper's two sanity remarks (`:75`, `:85`) still hold. No other
definition of μ in the paper rescues the statement, and no appendix restates the theorem with the square.

Side note, not for the blog: `:56` also omits D², …, D^{L−1} from the "repeating this logic" display.

Caveat: the theorem number was not read from the PDF; cite it as the MLP Jacobian singular value theorem (Section
"Jacobian Singular Values of a Randomly Initialized Neural Network"). The slip is in the statement; the free
independence result behind it is not affected.

Row sentence: accurate and neutral. Suggested, slightly more explicit:

> The MLP Jacobian singular value theorem (arXiv v3) states the limit spectrum of JᵀJ with the law of φ′(Z) for each
> layer. Since JᵀJ contains each diagonal factor twice, as in the paper's own derivation, the law of φ′(Z)² is needed.
> The two agree for ReLU but not for tanh or φ(z) = 2z. The underlying free independence result is unaffected.

## General advice for the blog

- "Errors" fits 2 (acknowledged by the authors), 3 (lemma only), 4 and 5 (statement-level slips). Claim 1 is better
  called an inconsistency between a table entry and the paper's own rule.
- Claims 4 and 5 leave the papers' main results intact, and claim 3 does not show any theorem false. Say so, as in the
  sentences above.
- Name the arXiv version in every footnote. Check theorem and lemma numbers against the PDFs (they were inferred from
  TeX counters here).
