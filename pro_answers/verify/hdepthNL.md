# Referee: `results/pro_answers/hdepthNL-fable.txt` (HDEPTH for x + cWφ(x) after T SGD steps)

Scripts and raw output: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_hdepthNL/`.
- `limit_nl.py`: the (NL) width limit by particles over the symbol vector, built independently from the TP rules. Ż
  coefficients come from Stein's normal equations (the `netsor_zdot_identification` form). Frozen-coefficient reruns
  with one symbol shifted give the formal tangents D_E by central differences.
- `finite_nl.py`: finite-width cross-check.
- `relu_influence.py`: §5.1.
- Output files: `out_*.txt`.

## Verdicts

| Claim | Verdict |
|---|---|
| §2.1 Wick formula with derivatives | **Correct.** It holds even without "F free of the Y_{a_i}". That condition only simplifies W_p. |
| Lemma W_p | **Proved.** The independence hypotheses are the right ones: pairwise-uncorrelated distinguished coordinates, correlated only with N(k), and weights free of every Y_{a_k}. They hold at stage t by (S2). The count is right: pairs give A², unmatched indices give B, and the number of matchings is ≤ p!. |
| Lemma W′ | **Proved.** The two-coordinate Hoeffding cancellation and the L⁴ Pisier step check out. Unclaimed consequence: T = 2 needs only φ ∈ C³_b on this route. |
| Theorem N | **Proved for the limit object.** Details below. |
| Corollary Q (a)–(d), (f) | **Proved.** The numerics confirm the exponent L^(½−α) (below). |
| Corollary Q (e) | **Arithmetic correct.** |
| "constant 1 + O(q)" (§0.6, §6) | **Asserted, not proved.** (e) only gives (32/9)(1 + O(q)). It is provable with one more Stein step: ⟨c(𝔷^l_t−𝔷^l_0), cθ^{l′}g^s_{l′+1}⟩ = O(c⁴), so the cross terms are O(q²) against a diagonal of size qD². The engine does not read the constant. |
| Floor at T = 1 | **Proved.** The tanh condition a_E > a is sufficient, not necessary: my runs have a_E = a and D_min ≈ 0.20–0.26. |
| ReLU: strong hierarchy fails, Θ(c^½) | **Proved, and the numbers match exactly** (below). The parenthetical "in L^p it is c^{1/p}" is **wrong**: L⁴ is also Θ(c^½). About Lc·h gates flip, with a non-concentrating local time. |
| ReLU T = 1 complete | **Correct in (NL).** Only 𝔤-tangents are needed, and ⟨x^1_l, 𝔷^l_1⟩ = 0 holds exactly. No Lean master theorem covers it, because relu′ is not pseudo-Lipschitz (the answer says so). |
| ReLU T ≥ 2 (§5.3) | **Heuristic,** as labelled. |
| "Discharges the HDEPTH half of DEPTH_COHERENCE" | **Overstated** (below). |
| Bridge declarations | **Real** (below). |

## Theorem N: the induction

- **Well-founded.** The induction runs over stages F_0, B_0, F_1, …, assuming 𝒮(s) for all (j, p) at s < t.
  - B_t at (j, p) uses W_p with weights D_E δ_k. Those need forward-t orders ≤ j + p in L^p.
  - By (P3), those need ⟦x^t⟧ at (j+p, (j+p)p), hence ⟦g^s⟧, s < t, at the same order.
  - Orders 0 and 1 of g^t come from the coupled Gronwall (the covariances σ_k and ϑ, γ), with no higher-order
    self-reference.
  - So for fixed T it is a finite tower, and the constants are towers in T, as stated.
- **Order counts are right.** At B_1, the first-order bound has weights D_𝔢δ = φ″(x)D_𝔢x.
  - W_2 needs two more symbol derivatives: order 3. W′ needs one: order 2.
  - The T = 2 chain to φ ∈ C⁴_b is right: δ¹ at order 3, and g⁰ at order 3 through φ⁽⁴⁾(x⁰)c³.
  - Its exponents are conservative: L⁶ suffices where L^{12} is stated.
- **Hypotheses suffice.** "φ′, φ″, … bounded, φ unbounded" is enough. The energy step uses only ‖φ(x)‖₂² ≤ C(1+v²),
  and (P3) handles the rest.
- **Loss.** ℓ ∈ C¹ is enough for (NL), because χ^t is a deterministic scalar. The bridge needs ℓ′ pseudo-Lipschitz.
- I checked (1)–(3), the backward G/N Gronwall, the Lemma W_2 instantiation (A + B with κ from 𝒮(s<t)) and the
  all-order step line by line. I found no gap.

## Numerics (tanh, T = 2, width limit)

**Width cross-check.** At n = 2048, L = 8 (4 seeds), max_m‖Σ_{l<m}Q_l‖ at t = 2 is:
- α = 1: 0.1494 ± .003, against 0.1499 in the limit;
- α = ½: 0.556 ± .02, against 0.549.

**Setup.** Linear loss (χ ≡ −1, so every step moves), a = a_E = a_v = 0.3, M = 10⁵ particles (5·10⁴ at L = 256).

**Prefix sums.** The table gives max_m‖Σ_{l<m}Q_l‖₂ at t = 2, times L^(α−½):

| α | L = 8 | 32 | 128 | 256 | slope of ‖ΣQ‖ from L = 64 to 256 (prediction ½ − α) |
|---|---|---|---|---|---|
| ½ | .549 | .559 | .566 | .566 | +0.01 (0) |
| ¾ | .465 | .442 | .426 | .418 | −0.275 (−¼; the correction term decays like L^(½−α)) |
| 1 | .424 | .411 | .407 | .404 | −0.504 (−½) |

**Squared loss** (a = 0.1, χ = −1, −.65, −.42), same product at t = 2:
- α = ½: .222 → .239;
- α = ¾: .170 → .147;
- α = 1: .150 → .140.

**Other quantities.**
- κ_Q: 1.18–1.24 at α = ½; 1.04 → 0.997 at α = 1.
- The full channel P behaves like Q.
- Energies are flat in L: max‖x‖₂ ≈ 1.88, max‖g‖₂ ≈ 1.24.

**Tangents.** ‖D_E X‖_p / c^|E| for L = 8 → 256 is flat at both α = ½ and α = 1. Examples at α = ½:
- ‖D_{𝔷^{L/4}_0}x²‖₂/c: .337 → .362;
- ‖D_{𝔤^{L/2}_1}g¹‖₄/c: .721 → .722;
- ‖D_{𝔷_0}D_{𝔷_1}g¹‖₄/c²: .596 → .660;
- ‖D_{𝔷_0}D_{𝔤_0}x²‖₂/c²: .212 → .212;
- θ^{L/2}_{2,0}/c, read directly as E[φ′D_𝔤x]: .106 → .104.

The Stein-estimated θ/c is noise-dominated for small c, at a noise level of about 1/√M. Use the direct read.

**ReLU stage 0** (q = 1, h = 1, quadrature plus Monte Carlo):
- ‖Δg_1^0‖₂/c^½ = .644, .671, .678, .680, .680 for L = 16 … 4096, while /c grows from 1.29 to 5.44.
- The answer's lower bound holds (.0697 ≤ .0850 at L = 4096).
- ‖Δg‖₄/c^½ = 1.16 → 1.25, flat, while /c^¼ falls from .82 to .44. So the influence is c^½ in L⁴ too.

## Engine tie

- **What `rules.depth_coherence` reads.** `depth_coherence(PROP, tied=False)` is INDEPENDENT, a √L depth gain.
  - It is used by `primitives/base.stream_depth_sums` on each stream's trained branch change `d.delta`.
  - Corollary Q (d) is exactly that reading as an exponent-level upper bound, for the init-map channel, at every
    α ∈ [½, 1] and fixed T. That matches the HDEPTH text of `assumptions.DEPTH_COHERENCE` ("a depth-uniform
    init-map prefix bound").
  - The same function's second use (base.py:1377, the init-scale backward depth sum) is not what Corollary Q proves.
    Theorem N's Lemma W_p bound is consistent with it.
- **"Discharges the HDEPTH half": only a special case, and only after the bridge.**
  - DEPTH_COHERENCE is a policy over every graph and optimizer. The note proves it for norm-free single-matrix
    smooth blocks, SGD, one input, width first and fixed T.
  - It covers no shipped depth graph. All 9 derivation goldens that state 'depth coherence policy' are pre-norm
    attention transformers with two-matrix MLPs, under 5 optimizers each.
  - Correct wording: a future `special_cases` entry, once the §7 bridge exists as a Lean claim. §6's own later
    sentence says this.
  - It does not touch `PNHalf0.hdepth`: finite width, event-truncated, pre-norm ReLU, Adam (the answer says so).
- **Bridge names are real.**
  - Claims: `netsor_moment_master_joint_pl`, `netsor_zdot_identification` and `netsor_initial_vectors`, as
    `*_identity` in `Generated/NoRank.lean`, `Generated/Programs.lean` and `Proofs/ProgramsAS/Initial.lean`.
  - Theorems: `zdotGM_stein` and `zHat_stein` (`Proofs/Programs/General/X/`), `stein_multivariateGaussian`
    (bounded Φ), `gronwall_sum`, `gronwall_discrete`, `efron_stein`, `poincare_smooth` and `gaussian_poincare_one`.
  - Namespace: `Programs.GenX`.
- **Two corrections to the plan.**
  - The Lean plan's new `stein_multivariateGaussian_poly` is largely redundant. `stein_stdPi_pl`
    (`Proofs/Programs/Stein.lean`, pseudo-Lipschitz F) and `zHat_stein` (singular covariances) already exist.
  - Bridge step 2 is closer than stated. `netsor_zdot_identification` accepts any solution of the normal equations,
    and `zHat_stein` shows that the formal-partial vector E[∂] is one.

## Formalise the T = 2 instance now? No.

- **It touches no engine coefficient.** It covers 0 coefficients now and 0 after its bridge, because no shipped graph
  is in its class. It would back the Stated under the depth exponents of the 9 depth goldens only after the pre-norm
  two-matrix extension (§7.5 (i), [H]) and Adam (B′, unwritten). That is roughly 9 × 5 × ~10 block parameters × the
  lr / wd / ε depth columns, of the order of several hundred table entries. This is my estimate; I did not run a
  dependency count.
- **It is costly.** It needs a Wick formula with derivatives, p-fold Hölder, a tangent seminorm with Faà di Bruno to
  order 3, and Gaussian integrals for every L.
- **It depends on LIN.** It reuses the stage skeleton of LIN, and LIN has not landed yet (hdepthT.md steps 1–4).

**Rank.** Below LIN plus its bridge, and below anything that feeds `PNHalf0.hdepth` for the shipped pre-norm blocks.
The most valuable next step is paper, not Lean: write out the pre-norm two-matrix NL proof and Adam B′. Then
formalise NL at T = 2 together with the bridge as one unit, reusing LIN.
