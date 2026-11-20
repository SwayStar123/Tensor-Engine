# Referee: `results/pro_answers/crossgram-fable.txt` (expected cross-Gram bias for `PNHalf0.hdepth`)

Scripts and raw output: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_crossgram/`.
- `kap.py`: my batched-over-seeds stack.
- `xcheck.py`: agrees with the earlier gradient-checked `ref_prenorm/pn.py` to 1e-16, and with finite differences.
- `grid.txt`, `grid2.txt`, `grid3.txt`, `pc.txt`, `tails2.txt`: the runs.
- `tails.py`: the tail diagnostics.
- `skor.py`: an MC check of the Skorokhod identity below.

## Verdicts

| Claim | Verdict |
|---|---|
| 0. Target not proved | **Agreed.** Everything below is conditional on (LOO) or (HS2), and both are open. |
| 1. Prop. 1: `stream_half` needs only HDEPTH⁺ | **Correct, with one fix.** `Hh.hdepth` is destructured once (`ThmHalf.lean:81`) and used only as `step2` in `hdb2` (l. 241, 254). With HDEPTH⁺, `hrec` gets A0 + 8k²R and `gronwall_sum` is unchanged. **Fix:** `nA0` (l. 100) is used ∀N, in `mul_le_mul_of_nonneg_left` (l. 267) and in `ub_prod … nA0` (l. 318), so R needs `0 ≤ R N`. Either state it or use `max (R N) 0`. (The j = 0 instance gives R N ≥ 0 only for N ≥ 1.) |
| Ratio form needs the floor; additive does not | **Correct.** Every discharge route (Prop. 2, Thm C, Thm D) ends in "Σp + absolute", and turning that into the ratio form needs Σp ≳ b²j². |
| 2. Prop. 2: first-order sufficiency | **Correct.** Re-derived: 2b√w ≤ w/J + b²J, (1 + 1/J)^J ≤ e, w_j ≤ e(Σ_{l<j}p_l + b²j²) with J = j. k²R = e·q·b²L. |
| 3. Lemma X: exchange identity | **Correct.** W_j′ and v_j′ do not read W0_{B,j}, and E⁺ is sign-invariant, so the cross term is odd. It is literally `BSymAt` applied to the hybrid net M″ (block j's init matrix W0_{B,j}, all histories from the LOO run), so `E_ms_Sw`-style reuse is real. The decomposition and Cauchy–Schwarz check. |
| Theorem C given (LOO) | **Bookkeeping correct.** E1⁺ ms W_j′ = w_j by the W0_{B,j} ↔ B′_j swap, since E⁺ is swap-invariant when B′ has the same K. The √j term is g_B√(Kι²j)√π̄. The recursion with 2K₁ι√w ≤ w/J + K₁²ι²J gives the stated w_J. A transfer from E⁺ to E is needed: E1⁺X = P(B′ ok)·E1X because the net is independent of B′. Caveat: (LOO-a) is HDEPTH for the coupled difference at the same first-order budget (the coherent bound gives c²j², i.e. ι²L ≍ L). So C *relocates* the problem without shrinking it, as §3's remark admits. |
| 4. Two-block Stein identity (Prop. 4) | **Correct.** IBP in W_l then W_l′; the four product-rule terms are T1–T4 as written. Untruncated, C². |
| Theorem D given (HS2) | **Correct as stated, but (HS2) is stronger than needed** (finding below). The T1/T2/T3 bounds check, including the m/n, 1/n and √(m/n) factors and k²R = K_D(q + a)². |
| History-Gram floor unused | **Correct** for §1–§4: nothing inverts a Gram. ReLU still needs (R) for Thm D, as stated. |
| 5. Numerics | **Reproduced at a = 0.3.** "Doesn't grow with L/n" fails for the Lean object at a ≳ 1 and small n: it grows, then saturates at O(a²·f(n)), up to ≈ 1.4 at n = 2 (below). One slip: "25 at n = 4, L = 1024 with unit constant" should be 256 = L/n; 25 is a²L/n. |
| What blocks (LOO)/(HS2) | **Fair as a description.** The level-p ⇒ level-(p+1) hierarchy is real: the anticipating dependence of v_l on W0_{B,l} through the backward pass. No impossibility is claimed, rightly. |
| 13a Lean edit | **Sound, not quite as advertised** (below). |

## Finding: first-order influences suffice (I₂ not needed)

Take output coordinate i and the Gaussians (W_{l,ia}) of variance 1/m. Then (Σ_l P_l)_i = δ(u^i) + d_i, with:
- u^i_{(l,ia)} = v_{l,a};
- d_i = (1/m)Σ_{l,a} ∂_{l,ia}v_{l,a} = (1/m)Σ_l (div_l v_l)_i;
- the Skorokhod isometry E‖δ‖² = (n/m)Σ_l E‖v_l‖² + (1/m²)Σ_{l,l′} E Σ_{i,a,b} ∂_{l′,ib}v_{l,a} ∂_{l,ia}v_{l′,b}.

Checked by MC in `skor.py`: 2.026 against 2.030.

Then use (x + y)² ≤ (1+ε)x² + (1+1/ε)y², and the same per-block isometry to lower-bound Σ_l E‖P_l‖². This gives HDEPTH⁺ (untruncated) with κ = (1+ε)² and k²R ≤ C_ε I₁²(q + a)²(1 + m/n), from **first-order** influences only. Those are Thm D's I₁ including l = l′; I₂ is not needed.

So (HS2) can be replaced by (HS1) = sup_{l,l′} I₁(v_l; l′) ≤ I. That is a D^{1,2} bound, uniform in L, on the trained pipeline as a functional of the init Gaussians. κ = 1 + o(1) is never needed; HDEPTH asks only for bounded κ. This does not remove the blocker: proving I₁ still meets the hierarchy. It does lower the target by one level, and it is the natural statement to formalise instead of (HS2).

## Numerics (my code, α = ½, T = 2, a = 0.3, c0 = 1, ε_N = 0.1, ε̄ = 0.1, ratio of expectations, bootstrap se)

Controls:
- **Null:** null = an independent copy of W0_B; its cross terms are exactly zero in expectation. It is within 2.5 se of 0 everywhere.
- **Planted:** Q plus a shared direction at per-pair correlation 1e-3 gives excess +.004 / +.06 / +.81 at L = 4 / 64 / 1024, as predicted (≈ 1e-3·L). So the statistic resolves a per-pair bias of 1e-3.
- My first planted control (a shared component in B only) did not fire, because dh_l is incoherent over l. It is discarded (`rho` rows in `grid.txt`).

| setting (n = 4 unless stated) | L | κ_Q − 1 | κ_Lean − 1 (= `db l 2`) |
|---|---|---|---|
| tanh SGD a = .3, 8000 seeds | 4 / 64 / 1024 / 4096 | .11 / .12 / .13 / .11 (.015) | .01 / −.02 / −.02 / −.04 |
| ReLU SGD a = .3 | 4 / 64 / 1024 / 4096 | .07 / .11 / .10 / .10 | .01 / .01 / .00 / .00 |
| ReLU Adam a = .3 | 4 / 64 / 1024 / 4096 | .05 / .09 / .07 / .07 | .02 / .04 / .03 / .02 |
| tanh SGD a = 1 | 4 / 64 / 1024 / 4096 / 16384 | .09 / .11 / .14 / .10 / .11 | **.01 / .28 / .48 / .44 / .45** |
| ReLU SGD a = 1, T = 3 | 4 / 64 / 1024 / 4096 / 16384 | .04 / .08 / .07 / .07 / .08 | **.26 / .52 / .71 / .82 / .82** |
| tanh SGD a = 2 | 4 / 64 / 1024 | .06 / .09 / .06 | **.13 / 1.31 / 2.22** |
| tanh SGD a = 1, **n = 2** | 32 / 512 / 2048 / 8192 / 32768 | ≈ .05 | **.46 / 1.25 / 1.45 / 1.61 / 1.35** |
| tanh SGD a = 1, n = 16 / 64 | 16 → 2048 / 64 → 1024 | .22 → .26 / .28 → .29 | .07 → .10 / .10 → .12 |
| tanh Adam a = 1, T = 3 | 4 → 1024 | ≈ .05 | ≈ −.07 |

**Is it a real hint? Yes, but weaker than stated, and the answer's table misses the regime that matters.**
- **Q.** κ_Q − 1 is flat in L at every n, a and optimizer tested (0.04–0.3).
- **A per-pair a²/n bias is excluded.** One of C·a²/n per pair would give κ − 1 ≈ C a² L/n. With the planted resolution of 1e-3 per pair, C ≲ 4·10⁻³ at n = 4, a = .3.
- **The Lean object is not flat at a ≳ 1 and small n**, and HDEPTH is about the Lean object. κ_Lean − 1 rises with depth, then saturates. The plateau grows with a and as n shrinks: ≈ .1 at n ≥ 16, .45 at n = 4, ≈ 1.4 at n = 2 (a = 1). Saturation sets in only around L ~ 10³–10⁴. This is the coherent dh₃ drift of the prenorm referee report: bounded at α = ½, but O(a²·f(n)) rather than "0.1".
- **Heavy right tail at n = 2.** The top 1% of seeds carry 50–60% of the excess, and the median per-seed ratio is < 1 (`tails.py`). Bootstrap se's understate the error there. The 1%-trimmed κ − 1 also saturates (.70 / .81 / .76 / .56).
- **Net:** consistent with HDEPTH (bounded κ) on bounded-width rays, with a width-dependent constant. That fits theory: at fixed n, L → ∞ is a time discretisation of a forward–backward (anticipating) SDE system, so κ should have a finite-n limit. But "κ − 1 stays at 0.1" holds only at a = .3. The answer's κ_Lean column (a = .3 only) cannot see the drift.

Other limits:
- one loss;
- T ≤ 3;
- truncation ignored. At bounded width P(PNEvent) → 0 as L → ∞, astronomically slowly (≈ 2L·7·10⁻²¹ at n = 4). The every-ray reading of the truncated statement therefore degrades asymptotically, and an untruncated (HS1)/Thm D form is the meaningful one.

## 13a (change `PNHalf0.hdepth` / `PNHalfG0.hdepth` to HDEPTH⁺)

**Strengthened** (they take the hypothesis):
- `stream_half` and `prenorm_trained_half`;
- `prenorm_trained_half_natural`;
- `prenorm_stream_uniform_half` (+`_natural`);
- `prenorm_half_of_gs_hdepth`;
- `prenorm_trained_half_muon` (+`_natural`);
- `prenorm_trained_half_gain` (+`_natural`);
- `prenorm_trained_half_muon_gain` (+`_natural`).

**Weakened but harmless** (they produce it; `E_ms_Sw` keeps the exact equality):
- `pnHalf_of_sym`, `PNHalfSG.toG0`, `PNHalfG0.toHalf`;
- `netH_half0`, `histNetH_half0`, `muonNetH_half0`, `muonNetH_halfG0`, `histNetH_halfG0`;
- the `witness_half_*_hdepth` theorems and `prenorm_hdepth_trained_nonvacuous`.

**Unchanged:** the `_sym` composites.

**Proofs that need edits:**
- the two structures;
- `stream_half` (A0 + 8k²R, plus the R ≥ 0 fix);
- `pnHalf_of_sym` (`ThmHalfSym.lean:92`, R = 0);
- `netH_half0` / `wnet_hdepth` (`Witness3`/`Witness4`), which states the ratio form explicitly: keep it and add ratio ⇒ additive.

**Also needed:**
- the HDEPTH prose in `tensor_engine/claims/trained_deep.py` (≈ 7 statements) and `trained_stack.py` (`_HDEPTH_DEF`);
- regenerating `Generated/`;
- a TrainedDeep + TrainedStack rebuild and the statement review.

**Recommendation:** do it, but bundle it with the first task that produces an R ≠ 0, i.e. Prop. 2 / Lemma X, or better a formal (HS1) ⇒ HDEPTH⁺. On its own it moves no coefficient and no credit, and it is a rebuild-sized change, not a one-liner. HDEPTH⁺ is the right final form: Prop. 2, Thm C, Thm D and the (HS1) route all imply it.
