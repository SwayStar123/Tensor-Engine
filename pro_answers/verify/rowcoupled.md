# Referee: `rowcoupled-fable.txt` (rule R for row-slice shares, PR #334)

Read: the answer; `git diff origin/master...origin/cl-v41-mhc-sinkhorn`; master and PR `calculus.py`, `torch_optim.py`,
`newton_schulz.py`, `update_norms.Balanced`, `dual.py`, `max_norm.py`, `param_geometry._LAYOUTS`, `solve.eps_readings`.
Numerics: my own numpy ports of the executed ops (`polar`, `Kronecker.execute` + `inverse_root`, `Rotated.execute`,
`orthogonalise`, `Balanced.balance`, the sphere's `_onto` / `_retract`). Scripts are in
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_rowcoupled/`
(`ops.py`, `t1_polar.py`, `t2_shampoo.py`, `t_soap.py`, `t_soap2.py`, `t3_ema.py`, `t_misc.py`). Nothing in the repo was run.

## 1. Proved claims

| claim | verdict | notes |
|---|---|---|
| T1a: full row rank gives ‖Q_i‖² = m_i exactly | **correct** | QQᵀ = I. Executed `polar` in fp64 gives 4.0000 at every gap. But the working dtype is **fp32** (`Formed.FLOAT32`), and its cut τ = max(m,n)·u·s_max drops the slice at gap n·u: between 1e-4 and 1e-5 for n = 512, and between 1e-3 and 1e-4 for n = 4096. mHC's gap L⁻¹ at n = 4096 gives L ≲ 2000, the same order as `ROW_BLOCK_SATURATION`'s L ~ 700. The "far wider range" holds only in fp64. |
| T1b: innovation-rank limit ρ_i | **correct** | The echelon / flag argument is complete. Measured (6, 2, 0) at gap 1e-3. |
| T1c: per-slice descent | correct | |
| Rule 3 as an equation, s_i² = Σ π_ij (d_i/d_j)^{2c} | **wrong** | For the polar the share counts dimensions (ρ_i / rank G_i), not energy. One weak fresh row measured s² = 0.333 against π_22 = 5.7e-5. If the innovation's energy fraction scales, the exponents are wrong too. It is valid only as "own iff the slice has an innovation stratum". |
| Rule 1: the row side never mixes scales | **false in general** | A rank-one G gives L^-p G = λ^-p G, so the slice moves at the ratio^{2p}. The rule needs the row Gram's Schur complement on slice i to be Θ(d_i²), a row-side completion premise. It holds on mHC: fixed rows, high rank. T3 and SOAP (b) inherit this premise. |
| T2: G(GᵀG)^-p, p < 1, leading order | **correct as proved-LO** | The tool is the Daleckii–Krein divided difference: off-diagonal ε² d_i^{-2p}, remainder over the A-term ε^{2-2p}. Davis–Kahan alone does not bound f. Executed Kronecker, eps at the smallest slice: innovation slope 0.000; covered slope 0.499 (p = 1/4) and 0.999 (p = 1/2), as predicted. |
| T4: separable DUAL LMO gives share 1 | **correct but inapplicable** | On mHC's `fn.weight`, `_LAYOUTS` gives one `("out","in")` use, a single spectral norm. The step is then `sqrt(fo/fi)·orthogonaliser(G)`: Muon's reading (T1 / band), not T4. |
| T5: HyperP Frobenius-sphere sandwich | **correct** | It matches the executed `_onto(u, r, ‖u‖)` then `_retract`. Slack ≥ 3e-5 over 4000 random checks. The per-row sphere claim (s_i = 1) needs `side="in"` and nonzero inner rows: Balanced τ > 0 and the polar cut give exact zeros, and `_onto` keeps those at zero. |
| SOAP (a): stateless step = exact polar | **correct in exact arithmetic only** | Only for distinct singular values and eps → 0. With the executed eps: (i) at fp32, eps must sit above the leak of the null and weak eigenvectors (~u·λ_max/λ_weak) and below the weak singular values. That window is tiny: fp32 at eps 1e-6·s_w measured 44 to 448 against 8. (ii) See eps, below. |
| Balanced, rows last: unit-RMS rows | **correct** | 1.000000 to gap 1e-6 at τ = 0. At τ = 1e-3 the slice is zeroed at gap 1e-4. |

**Missed, and the main finding: eps placement.** `solve.WHOLE_MATRIX_EPS` (master solve.py:2965, used at :3050) sizes
the eps of every non-OWN share at the fused gradient. That is right for Muon, whose eps is added to the scalar ‖M‖_F.
It is wrong for Kronecker and Rotated, where eps is added per eigenvalue or per rotated coordinate (calculus.py:2477,
:2495 `clamp_min(eps)`, :2713, :2755). Weak strata then sit below eps and are damped. With eps = 1e-8·λ_fused, executed
Shampoo's innovation slices fall from share 1.00 to 0.14 by gap 1e-5. SOAP's first step with eps = 1e-2·s_fused falls
from 6.9 to 0.001 against 8. So at the engine's sizing, Shampoo and SOAP land at the ratio^{2p} end whatever the rank.
Every own-end result in T2, T3 and SOAP (b) holds only if eps is sized at the smallest slice, which `parts`
(PR parts.py:157, :168) does for OWN alone. Nothing wrong ships today, because SPANNED stays bracketed.

## 2. Numerical claims (independent)

- A2 (6/6, 6/2, 6/0) and T1a: reproduced.
- T2 slopes: reproduced, as above.
- T3, EMA Shampoo, eps at the smallest slice, T = 201:
  - 64+64 rows: 0.4995. 6+6 rows at n = 64: 0.4995. At T = 4: −0.002. All as claimed.
  - Stateless square case: 0.63 at n = 64, against the answer's 0.444 at n = 300. It lies between the ends and drifts
    with n.
- SOAP with memory, eps at the smallest slice: slopes 0.012 and 0.000, as claimed.
- Newton–Schulz weak rows (24×512): 0.74 and 0.92 down to gap 1e-2, then linear at 3e-3. Qualitatively as claimed.

## 3. One rule, or a relabelling?

It reproduces #334's cases, but c and the statistic are assigned per optimizer family, so as an engine rule it is the
`RowBlocks` enum with a Fraction attached:
- `THRESHOLD` is a regime premise, not formula 3.
- Balanced gets c = 0 from "rows last", although its column normalisation is pooled.
- Sign→Newton–Schulz and SOAP put their entry map before or between the pooled maps, outside the form P_row·G·P_col.

"Computed from the grade expression" is **not feasible** in the current `calculus.py`:
- Adam `entry`, `rows` and `columns` all record `State("v", Grade(second=2))` (master calculus.py:1084-1087, :1320), so
  row-own and pooled are indistinguishable.
- The exact polar's record is M/‖M‖_F (`newton_schulz._polar_record`, :202-204; calculus.py:2142, :2151). Tagging would
  read it as a scalar pool with c = 1, the ratio, which is wrong by T1a.
- Kronecker's L and R (:2409) and Rotated's basis (:2624) carry no side or pooling tag. L's tag would itself be
  regime-dependent (Rule 1).
- `statistic_rank` "memory-lifted via LAG_LIFT" does not exist for Shampoo or SOAP: `lag_response` is defined only at
  calculus.py:701 (the None default) and :2264, plus Dual and update_norms.

Real content beyond #334:
- the exact polar at the rule under full row rank;
- Shampoo's c = 2p;
- the EMA-lifted completion point;
- the HyperP and DUAL readings.

## 4. "Not derivable"

- **Equal row and rank exponents: right in the engine's exponent-only frame.** The aspect constant decides the end:
  wide gives own, tall gives ratio, and only the critical square case reads θ. This matches `unit_rows`' refusal.
  "Genuinely not derivable" overstates it: the base sizes would decide it off the critical ratio.
- **SOAP's spread: right that it is not derived.** But "the spread the engine already takes" is false at mHC's rank:
  `Rotated` is `_flat` there, and `__post_init__` refuses a nonzero spread at any rank but one. The eps finding above
  makes the question moot until eps is resolved.

## 5. What to build

In order:
1. **Exact polar at the rule** when `unit_rows`, under a stated rank-cut premise (d_i/d_1 above max(m,n)·u of the
   working dtype). Read the premise from `OrthogonaliserRules`, as `ROW_BLOCK_SATURATION` is for the quintic: one
   "unit rows under the orthogonaliser's premise" path, no name test.
2. **DUAL:** `row_blocks` and `unit_rows` from the resolved kind (spectral → its `_orthogonal`, rows → OWN,
   columns → POOLED, sign → EQUAL). Add an mHC test.
3. **HyperP:** a whole-matrix normalised sphere over an inner at the rule (OWN) is derived by T5, with its two premises
   stated. A per-row sphere with `side="in"` puts every nonzero row at the rule. This replaces `can_derive = manifold
   is None` (PR parts.py:385).
4. **Resolve eps for eigen-damped spectral steps** (Kronecker, Rotated): size at the smallest slice, or derive the
   damped ratio^{2p} end. This comes before any Shampoo or SOAP share work.

Not yet:
- the `row_share` / column_degree "computed" refactor (infeasible as specified);
- EMA-Shampoo lifted rank (no lag reading; heuristic);
- SOAP shares;
- the θ edge refinement;
- a conformance test without the engine's own eps and fp32 working dtype. The proposed test is otherwise sound: give
  its square negative control "strictly between, with margin", not a value.
