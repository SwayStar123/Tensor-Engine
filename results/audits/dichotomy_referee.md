# Referee: generic-constants dichotomy (`results/research/generic_dichotomy/`)

Read RESULT, FRAMEWORK, PLAN, W1, W2, W5 §E2, W7 §1-3, W9, W10 and the premise texts on origin/master. Nothing run.
Lemma D and the Cor A tail re-derived by hand; M2 / M3a / M4a / M5a re-typed coordinate by coordinate.

## Verdicts

| Item | Verdict | One line |
|---|---|---|
| Lemma A (Thm A*, Cor A, Cor A′) + E2 | CONFIRMED (2 minor) | Radius condition correct ("necessary" label loose); Cor A statement constant off; E2 makes linear growth a true boundary |
| Typing T1–T14 | sound: CONFIRMED; as checker rules: GAP (serious for §7(i)) | T10 as written cannot derive M1(e) or M3a (G1); "decidable" needs per-component branch data (G2) |
| Top vs non-top kernel matrix (O1) | CONFIRMED, made precise | Non-top rows: one fresh W_{i+1}ᵀ coordinate per (l,u). Top row: only v₀ |
| M2, M4a, M5a | CONFIRMED | M2 verbatim from M1 given P450's NS reduction + H-Mu; M4a by Lemma SS; M5a: no φ reads a trained init vector |
| M3a (Adam/sign/Lion, non-top) | CONFIRMED with gaps | Relative-ε scale removal, NA for kernel reads; open cell "readout under Adam" missing from RESULT |
| §7 engine premises | GAP, overclaim | Only one premise is generic; width axis only; nothing discharged in the shipped engine |
| D4 via Cluckers–Miller | PLAUSIBLE, unverified | Repair (c1)–(c4) sound given CM11 as summarised; five verbatim checks in §5 |

## 1. Lemma A

- **Lemma D (W1 §3.1).** Checked |det(I+G)| ≥ (1−γ)^K, u = a − r with |r| ≤ γ′|a|, Re uᵀu ≥ (1−ν)|w−Re η|² − (1+ν)|Im η|²;
  17/98 > 1/6, 32/49 < 1. The factor s_j/det D_j(c) avoids any det^{−1/2} branch and equals the real density on the whole
  real slice: the radius condition keeps det D_j ≠ 0 on the complex polydisc, so its sign is constant on the real slice.
- **Radius condition (W10 #1): correct.** sup_{Δ(c₀,R₁)}‖D_j − D_j(c₀)‖ ≤ 1/(8‖D_j(c₀)^{-1}‖) gives γ ≤ 1/8; the radius
  min(R₁, R₁√(τ/Λ)) follows from (Sch). The D = c example shows only that *some* invertibility condition on the whole
  polydisc is necessary; the 1/8 bound is sufficient. Reword accordingly. Lean `lemmaA` (§8) must carry it and R₁ ≤ R.
- **Cor A constants (minor).** The statement's s = 1/(8A²), ε₁ = (8A²Λ′)^{−1/2} give s + Λ′ε₁² = 1/(4A²), where bound (T)
  is (1−4rA²)^{−K/2} = ∞. The proof (§3.4) uses 16 in both places and is correct; the Lean statement must use 16.
- **Uniform integrability.** Envelope c_{q,s}ρ̃·exp((s+Λ′ε²)(1+|x|)²): c-independent, integrable by (T). CONFIRMED.
- **Why linear growth.** (E) needs E_ρ̃ exp(τΣM_j²) < ∞: a Gaussian tail for linear M, divergent for degree > 1. E2
  (W5 §3.6, re-checked) has c-free bounded H and D ≡ 1 and fails only on degree-2 growth. Off-diagonal terms are
  holomorphic on |κ−κ₀| < κ₀/4 (singularities at distance ≥ κ₀/2); diagonal Taylor coefficients ½f_{2j}Σ4^{−n}e^{−s_n²/2}s_n^{2j}
  grow like (2j/e⁴)^j with one sign: the failure is real. Degrees in (1,2) are not shown to fail.

## 2. The carrier typing T1–T14

**Soundness: CONFIRMED.** T1/T4/T6 are Lemma A instances. T7/T8 keep c out of non-polynomial arguments. T9 (SS) puts c
into φ holomorphically on a strip. T11 is Cor A′ with q₁ = 0 on a ρ-independent polydisc. T5/T10 give carriers with (C1),
(C2): m_j is (analytic scalar) × (Tier-1 vector) plus bounded outer functions, so holomorphic with a uniform linear bound.
- **G1 (serious for a verified checker): the rules do not derive the flagship members.** T10/PC requires V = β_V X_j + μ_V
  with β_V a c-free *number*. M1(e) has A_{k′}(x) = x̃·X_U − Σθ(ξ_u·x+ρ)φ′(A_l(ξ_u))X_{lu}: the coefficient is a c-free
  *Borel function of earlier carriers*, and many carriers occur in one argument; M3a's rows φ′(X^f)·Y_{lu} likewise. W2
  ("no PC grouping is involved") and W10 D3 see this, yet RESULT §2 calls T10 "the workhorse". Fix: add a rule declaring
  any vector with a fresh latest coordinate N_j a carrier X_j := its whole scaled value, regardless of reader; allow β_V a
  c-free Borel function of X_{<j} (W1 Remark 2.1, FRAMEWORK §3). Re-check M1(e) and M3a against the rules as written.
- **G2 (overclaim in §7(i)).** Only the syntactic part is decidable. Branch data (pivot / χ / energy ≢ 0 per component)
  and c-freeness identities (is χ^{(1)}/χ^{(0)} constant?) are semantic. An executable checker must accept a ratio as
  c-free only when syntactically constant (sound, incomplete) and carry an evaluation witness for each "≢ 0". Only the
  component of c₀ needs one; no checker can enumerate countably many components.
- **G3 (minor).** "ρ̄_k analytic on Ω ∩ {energies > 0}" (W2 §3.0) fails at zeros of the numerator (ρ̄ = √(num²)/… has a
  |·| kink). Analytic: ρ̄², or ρ̄ off Z(num²). The dichotomy is unaffected: Z(ρ̄) = Z(num²).
- **G4.** Property Γ (regression form of Ż; P450) is external for Borel φ′ and sign kernels: every claim must list it.
- **Moving direction, precise form.** A kernel-trained W_i reads G_l = Σ_u ρ_{lu}(r)s_u^{(l)}(s), ρ_{lu} = χ_u^{(l)}(c)δ_i^{(l)}(u).
  For i < L, δ_i^{(l)}(u) = φ′(X^f)·g_i^{(l)}(u), and g_i^{(l)}(u) = W_{i+1}^{(l)ᵀ}δ_{i+1}^{(l)}(u) has a fresh coordinate
  N^b_{i+1,l,u} (if the W_{i+1}ᵀ backward pivot is ≢ 0). So Y_{lu} := χ_u^{(l)}g_i^{(l)}(u) absorbs each χ in its own scale,
  and any history Q_t(G_0..G_t) is a c-free Borel map of carriers. For i = L, δ_L = v^{(l)}φ′(h_L): the only Gaussian factor
  is the init coordinate v₀, shared by all (l,u) with ratios χ_u^{(l)}/χ_{u′}^{(l′)}. PC fails unless every ratio is c-free:
  k ≤ 1 (χ^{(0)} = ℓ′(0,y), needing the μP readout f^{(0)} ≡ 0), or c-free ℓ′ with v frozen. The real criterion is "every
  scaled row has a dedicated fresh coordinate"; "non-top" instantiates it for MLPs and needs W_{i+1}ᵀ backward-pivot ND.

## 3. Members checked by the manager only

- **M2: CONFIRMED.** (XXᵀ)X = A·QG_BQᵀG_AQ·Bᵀ/n and ‖X‖_F² = tr(QᵀG_AQG_B)/(scale), so the update is −ηAQ′Bᵀ/n with Q′
  polynomial in An scalars over powers of ‖X‖_F: the SGD shape, so M1 (b), (d), (e) go through verbatim. Rests on P450's
  exact reduction and H-Mu; remove the momentum Frobenius zero sets for every step and matrix.
- **M3a: CONFIRMED with gaps; no second use of any coordinate found.** F^i(c,ρ(r)) and F^{iᵀ}(c,a_{i−1}(s)) are
  prefix-chain integrals with c-free bounded Q, absorbed in m.
  (a) The relative-ε "gradient scale" S(c) is √(moment): its zero set is missing from R_M1, and |√(Σbg²)+ε̃S| ≥ Re(ε̃S)
  needs S(c₀) > 0.
  (b) NA for kernel reads: G_l is affine in Y_{l,u} with coefficient φ′(X^f)s_u, so {G = 0} is null unless the coefficient
  vector vanishes (an exact structural zero). That one line closes it for Q₀, sign, Lion; add it, or keep the "analytic
  recursion only" scope.
  (c) Missing O1 cell: M3a needs U, b, **v** under SGD or frozen. **Adam on the readout v** (or any vector parameter)
  reads (Σ_u χ_u^{(l)}a_L^{(l)}(u))_l, with a_L = φ(X^f) non-affine in its carrier and c-dependent χ ratios: untyped for
  k ≥ 2, or B ≥ 2 with c-dependent χ. RESULT §0/§6 list only the input layer and top matrix.
  (d) L ≥ 2 as soon as any matrix is kernel-trained. **Consequence: AdamW on every parameter has no member at k ≥ 2.**
- **M4a: CONFIRMED (k = 1).** A_1 = x̃·X_U − ηΣ_j x̃_jQ(G_j), G_j = Σ_u χ_u^{(0)}φ′(A_0(ξ_u))X_{0u}ξ̃_{u,j}: χ^{(0)} c-free and
  B_1 bounded, so Lemma SS applies. Strip bounds on closed substrips: tanh |Im| < π/2; sigmoid, SiLU, softplus |Im| < π;
  GELU any strip (zφ(z) bounded there). a_0^{(1)} is CH but only a W_1 *input*, absorbed by the fresh forward pivot. Needs
  step-0 backward-pivot ND for L ≥ 1. Relu at B = 1 is T1c Thm 3.3 under GNA, not proved here.
- **M5a: CONFIRMED.** The only non-polynomial arguments are h^{(t),(k)}(x) = W_1^{(t),(k)}Nrm(x_{t−1}^{(k)}(x)). Nrm is a
  moment times a vector; stream, embeddings and readout enter only as family inputs, moments or polynomial factors, so wd
  and independent lrs on U are harmless. The pivot removals subsume η = 0 and χ = 0. State: frozen gains, α_t > 0, σ > 0
  (zero-init W_2^{(t)}, common in practice, lies outside U), no attention or gates.

## 4. Engine premises (texts on origin/master)

Common to every row: the width limit at **fixed** k, B (same batch every step), P, V, depth L; a μP-type limit; P450 T1a
Thm C for finite n (Tier 1 + NA, NA unproved for kernel reads); class membership (no engine checker, so no model is
certified today); a D2 witness connected to c₀ in Ω. Conclusion "nonzero for a.e. c on that component", never "at c₀".
Batch, depth, duration and head axes are untouched; RESULT §7 states fixed k only.

| Premise | Asserts | What the theorem gives | Verdict |
|---|---|---|---|
| `READOUT_COHERENCE_GENERIC` | (1/n)Σ_j Z_W,j dx_j bounded away from 0, generic base constants | its fixed-k limit (Ż-type scalar, or E[Ż²]) is ≡ 0 or a.e. ≠ 0 per component | **Reduced, not discharged.** Phrasing matches (generic); still needs class membership, a D2 witness, fixed B, P, L. "Stays" (all steps, k(n)) not covered |
| `MOMENTUM_NONCANCELLATION` | leading coefficients of different steps do not cancel (**not** stated as generic) | a.e. nonvanishing of the summed coefficient's L² norm (polynomial in moments) when the last gradient is in an admissible program; β not in c | **Not discharged.** Cannot certify at c₀ (only a C2 enclosure at c₀ can). For Adam, reachable only on M3a matrices; Adam on everything at k ≥ 2 is outside |
| `SUMMED_BACKWARD_NONCANCELLATION` | Ż and CLT sums over batch / positions / uses neither cancel nor add coherently **past a constant** | nonvanishing at fixed B, P, use count, a.e. | **Partial.** "Non-cancellation half discharged at fixed k" overclaims: uniformity in B, P, uses is part of that half |
| `PRODUCT_CHANGE_MOMENTS` | each term's mean square within constant factors, incl. the batch-mean reading; aimed at gates | at fixed everything a finite limit ratio (upper bound automatic), a.e. ≠ 0 (lower bound) | **Partial, fixed B only.** Gates are O2 (open), so the main use is uncovered |
| `NONCANCELLING_CHANGE_TERMS` | pairwise nonnegative correlation, so each term attained (`noncancel_sum`) | a sign: not given | **Not discharged.** The replacement "sum's leading coefficient ≢ 0" is not "now proved": it needs D2, and holds only at a fixed number of terms. `noncancel_sum` serves residual stacks (K = depth) and sums over copies (batch), where it fails |
| `TRAINED_ALIGNMENT` | attainment step may grow with n | nothing (k fixed) | **Not discharged** (agrees with RESULT) |

**Fix §7:** replace "discharged" with "reduced to a per-component nonvanishing certificate, at fixed (k, B, P, L, V), in
the proved class"; say the shipped engine discharges nothing until an admissibility checker and D2 witnesses exist. For
premises stated at the user's constants, either rewrite them as generic (a change of content the engine must adopt) or
certify by a C2 enclosure at c₀ itself, which needs no dichotomy.

## 5. D4 via Cluckers–Miller: PLAUSIBLE; verify verbatim (arXiv 0911.4373)

Correct given CM11 as summarised: expand strong units in t = σ^{1/q}, group (ρ,s) classes, kill ρ < 0 and (ρ = 0, s ≥ 1)
by the real bound on R, identity theorem from the real slice, then dominated convergence and Morera; Step 4's Σ is closed
by definition, null via the Σ_K. Check verbatim before any Lean claim: (1) **Thm 1.3** exactly (I_X(f) := 0 off the
integrability locus) and Def 1.2 (𝒞(X) generated by globally subanalytic f and log f, f > 0). (2) **Thm 3.11:**
cylindrical in all variables, so open cells project to an open-cell decomposition of the parameter box (Step 2's "open
base cells B")? Centres for every coordinate, parameters included? α_j(i) rational, only the log-tuple distinct? One
centre θ for all T_i on a cell? (3) **Def 3.4(1)**, load-bearing for (c1): φ a *bounded* map of rational monomials |x̃|^β,
U analytic on an open neighbourhood of cl(im φ), and cells with |x̃_j| > 1 (σ ↦ σ^{−1}). (4) **Def 3.1–3.2:** θ_i analytic
on Π_{i−1}(A), graph disjoint from Π_i(A), x̃_i off {−1,0,1}. (5) **H2 membership** (Q₀, indicators of {P(c,x) > 0} with
analytic coefficients on a compact K, the stereographic integrand) in ℝ_an: standard, cite a reference. Lion–Rolin and
Comte–Lion–Rolin are from memory and unused. Cor D4.1 stays conditional on GNA′ and T1c Thm 3.3.

## 6. Statement the engine may rely on

**Theorem (engine form).** *Setting:* fix k, B (one batch every step), read set, depth, P, V. c ranges over an open
connected U of base constants: lr multipliers, init stds σ > 0, residual multipliers α > 0, decoupled wd, relative ε̃ with
Re ε̃ > 0. β's, data, targets and schedule shape are fixed; the parametrization is μP-type (deterministic TP scalars,
f^{(0)} → 0). *Program,* one of: **(M1)** deep MLP, L ≥ 1, SGD ± hb ± wd on hidden matrices and v, no wd on U, b,
η_b/η_U fixed (or no input bias); **(M2)** M1 with Muon on hidden matrices, under H-Mu; **(M3a)** M1 with Adam / sign /
Lion / relative-ε Adam on hidden matrices other than W_L, U, b, v SGD as in M1 or frozen; **(M4a)** one kernel step on U, b
with strip-holomorphic φ; **(M5a)** pre-norm residual net, RMS/LayerNorm, frozen gains, SGD ± hb ± wd on all parameters.
M1 is refereed (W9, W10, here); M2, M3a, M4a, M5a only here. *Activation:* c-free φ, |φ(t)| ≤ C(1+|t|), φ′ bounded Borel;
for the width-limit reading φ′ also continuous or piecewise constant with finitely many pieces. *Hypotheses:* **(Γ)**
P450's regression form of Ż. **(ND)** on the component of each stage's good set containing c₀, every listed pivot
(forward, backward, incl. the W_{i+1}ᵀ pivots under M3a) is ≢ 0, or ≡ 0 with c-free relation coefficients. **(R)** c₀ is
not a zero of any removal function: pivots, χ_u^{(l)} (M1, M3a), momentum Frobenius limits (M2), normaliser energies
(ε_n = 0), the relative-ε gradient scale, sign-read scalars.

*Conclusion:* every limit scalar N (moments, Ż coefficients, χ, energies, ρ̄² and its numerator) is real-analytic on the
component C of Ω containing c₀, and either N ≡ 0 on C or {c ∈ C : N(c) = 0} is relatively closed and Lebesgue-null.
*Engine reading:* a certified c* ∈ C with N(c*) ≠ 0, joined to c₀ by a certified box chain in Ω, yields "N ≠ 0 for a.e.
c ∈ C". "Finite-width coefficient bounded away from 0 with probability → 1" also needs P450 T1a Thm C (Tier 1, moment
kernels of growth ≤ 2) and NA (proved for M1/M5a; for M3a/M4a kernel reads, the Fubini line above). Nothing is claimed
at c₀ itself, across a wall, along batch / depth / duration, for SwiGLU, or for AdamW on every parameter at k ≥ 2.

## 7. Must-fix list

1. §7: rewrite "discharged" per §4; add fixed B, P, L, V and "the shipped engine has no checker"; drop "now proved".
2. §2: carrier-declaration rule and β_V as a c-free Borel slope (G1); scope "decidable" (G2).
3. §0/§6: Adam on the readout / vector parameters at k ≥ 2 is an O1 cell; AdamW-on-everything has no member at k ≥ 2.
4. M3a: gradient-scale removal, W_{i+1}ᵀ backward-pivot ND, the NA Fubini line. 5. Cor A: 16; Thm A: "a condition of
this kind is necessary"; ρ̄ → ρ̄² (G3). 6. D4: "conditional on CM11 as summarised" until the five checks of §5 pass.
