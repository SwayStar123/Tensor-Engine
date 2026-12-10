# COLD: cold referee of RESULT.md (trained CLT, release models)

Read/think only; nothing executed. Code from origin/master (`git show`), refereed inputs from origin/pro-answers
(`P452_referee_T4.md`, `p450_followups_v2.md`). Not re-read: T4a/T4b themselves (taken as the referee quotes them).
Re-derived by hand and found right: CE-A (2/3, mean 1/3, var 1/18), CE-T1 (7/28 = 1/4, rel. sd sqrt 3), CE-B (1/(4 sqrt pi)),
Toy-gamma rows (h(0.1 eps) <= 0.1, h(100 eps) >= 0.718), CE-N (pi^{-1/4} = 0.751), n* (1.4e9 fp32, 2.2e4 bf16), the Adam
interpolation formula against ADV A4/A8, the DCT adjudication in 3.11 (see S4), CE-A1 (3 vs 2). Code facts of §2
(fixed-fan-out readout + RMSNorm in V4.1 and K3, `Linear(d, E)` routers, `balance` buffers, Llama head layout, no kinks in
Llama) are confirmed; two line cites are off (S2).

## MUST-FIX

**M1. Proposed names are written as if they were engine premises.** `git grep` on origin/master finds no `TRAINED_CLT`,
no `trainedCltClass`, no `IN_LAW_ALIGNMENT`, no `RANDOM_LIMIT_ENVIRONMENT`. They exist only in the spec
(`p450_followups_v2.md` §0 D0) and the referee's §4. Yet 3.2, 3.7, 3.10, §5, §6 say "Supports: `TRAINED_CLT`" and "(C4) is
relaxed". `RSDecide`, CERT, `selectionClass` are likewise proposals (only RSDecide is marked "not implemented").
Add under the Labels paragraph (line 7):
"Engine names. In master: `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`, `RANDOM_BACKWARD_INDEPENDENCE`, `BOUNDARY_AVOIDANCE`,
`ROUTE_MARGIN`, `TWO_SCALE_SELECTION`, `EPS_DAMPED_ONSET`, `EPS_BELOW_TRAINED_GRADIENT`, `HEAD_AVERAGED_SCORES`,
`PRODUCT_SCALE_COEFFICIENT`, `Assumptions.held_selection`. Proposed, not in master (spec v2 D0 / referee T4 §4 / this round):
`TRAINED_CLT`, `trainedCltClass`, `RSDecide`/CERT, `selectionClass`, `RANDOM_LIMIT_ENVIRONMENT`. 'Supports: X' for a proposed X
means 'would support X once X exists'."

**M2. K3 optimizer facts are wrong or unchecked (§5 K3 column, "Muon on the router", RE-5).** ADV marked this UNCHECKED and
the synthesis then asserted it. `geometry.MOONLIGHT` (`geometry.py:48`) = AdamW on vectors, UnitRMS-Muon only where *both
fans grow*, AdamW on every other matrix. The router (E x d) and `wkv_a` (16 x d) have a fixed fan, so they are AdamW there:
§3.3's e1 analysis (with eps) applies and "Muon is 0-homogeneous: automatic" is wrong for them. (Under `DEEPSEEK_V41`
every matrix is Muon/Balanced; that is the published V4.1 recipe, not the release V4.1 arm, which is Adam.) Also K3's hidden
matrices under Muon are covered by neither 3.8 (its H1 is an entrywise/row 0-homogeneous map; Muon's polar factor is a
matrix map) nor D0 without the referee's (H-Mu). No K3 release arm exists (G fact 12, PROTOCOL "not priced").
Replace the K3 cells: "Damped sources: router and `wkv_a` are AdamW in `MOONLIGHT`; same e1 reading as V4.1 (per-group eps
not committed). Hidden matrices: Muon, needs (H-Mu); 3.8 does not apply. Regime-(b) row: not analysed for Muon." Replace
"plus Muon on the router (RE-5)" by "plus Muon on hidden matrices: the vector rate is not analysed". RE-5 stays an open item
only for an arm that puts the router under Muon/sign.

**M3. The list of random-limit / e1 = 0 sources is incomplete; headline 2 and the §5 "Damped sources" row understate it.**
G §6 and spec v2 ("Release models": "routers (V4.1, K3), mHC scalars (V4.1), AttnRes logits (K3), all in regime (b)") list
more candidates, and the code has more fixed-fan-out readouts than §2 names:
- V4.1 `HyperConnection` (`deepseek.py:57-75`): `fn` Linear(4d, 24), `alpha_*`, `base_*` (zeros), Collapse, `sink` (zeros).
  Gate gradients are width averages of backward x forward (H_sym type): zero-limit sources.
- V4.1 `Indexer.weights` = Linear(d, 4) (`:167,188`) feeds `mix(w, relu(scores))` then top-k with *no norm*: top-k is scale
  invariant, so the random direction (signs) of the 4 CLT-scale weights decides the ranking. Also `wkv_global` -> `kv_global_norm`
  (`:373-385`).
- K3 `q_mixer`, `q_out` (zeros, AttnRes logits), KDA `f_down` Linear(d, 8) (fixed fan-out, enters through `f_up`).
G marks these "candidate; needs the engine's `in_law_sources` pass (not implemented)". Add to §2 (after the Routers bullet):
"Further candidate sources (G §6, unclassified, no engine pass exists): V4.1 mHC `fn`/`alpha`/`base`, Collapse, `sink`,
`Indexer.weights`, `wkv_global`; K3 `q_mixer`, `q_out`, KDA `f_down`. Each is a fixed-fan-out readout or a zero-init gate whose
gradient is CLT-scale; whether it acts at O(1) (3.11 [H0]) or at n^{-1/2} (3.2) is decided per derivation." Headline 2 third
bullet: "a router (and candidate mHC / AttnRes gate) eps at its CLT-scale gradient (e1 = 0)".

**M4. Scope of "REFUTED" in the headline and §5 is wider than what is shown.** The counterexamples (CE-A, CE-T1, RE-toy)
refute a deterministic centre for *pattern- or xi-dependent reads*. ADV A1 correction (ii) and O5b Lemma E say
permutation-symmetric one-token reads stay deterministic, and 3.11 itself says exponents survive quenched. Yet headline 2
says the deterministic-centred CLT is refuted "for DeepSeek-V4.1-Flash and Kimi K3", and §5 row 1 says "Deterministic TP
limit exists: **No**". Also the third reason (e1 = 0) rests on the toy `moe` golden: per-group eps of the release models are
not committed (§2 says so, the headline does not).
Replace headline 2's first sentence by: "The trained CLT centred at a deterministic TP limit is REFUTED for every V4.1 / K3
read that depends on the environment xi (a normalised fixed-fan-out readout's direction, a router/indexer pattern, a router
step at e1 = 0); xi-invariant reads (e.g. expert-symmetric one-token sums) keep a deterministic limit. The e1 = 0 reason
rests on the toy golden; the release per-group eps are not committed." §5 row 1 cells: "**No** for xi-dependent reads;
xi-invariant reads: yes".
Also add to the headline-2 readout bullet: "(init pre-norm scale: valid for n << n* = n0/(3 eps_norm); see S6)".

**M5. Headline 3 overclaims "settled, two independent provers".** ADV A4: "the two files agree because they share T4b's
Cor 3 / Prop 3.2; the agreement is not independent evidence". RESULT's own 3.8 says the Adam lower bound is proved only at
a = 1 and sharpness needs (L). Replace headline 3's first sentence by: "O7's one-level rate law is proved upper bound for
all a and sharp under (L) (two provers sharing T4b Prop 3.2; a referee re-derived the formula); the Adam interpolation's
lower bound is proved only at a = 1."

**M6. §3.1 block-row reduction: the (RS) transfer is mis-justified and the evidence is not independent.** The text says
"each block Gram has the original limit Gram (exchangeability)". The (RS) Gram for block W^{(ab)} is the Gram of the *block*
vectors x^{(b)}; the original Gram is the average over blocks. They coincide only when the channels/blocks are exchangeable.
Llama: true (RoPE acts on q, k, which are not MatMul inputs; v channels, residual stream and SwiGLU hidden are exchangeable).
V4.1: not true: the rope channels of `y` get an inverse position rotation before `wo_a` (`deepseek.py` `rotary(y_rope,
inverse=True)`), so rope and nope channel Grams differ. "One referee" is ADV, who wrote the reduction (A6), so "a referee
re-derived it" does not apply. Replace the status line by "(ADV A6; PROVED by construction for exchangeable blocks; written
and checked by one author)", and [H2] by "[H2] per-head/per-channel structure is indexed by the vector label, and each block's
limit Gram is nonsingular (equal to the original Gram when the blocks are exchangeable, as for every Llama MatMul input)". In
*Supports* replace "and to the V4.1/K3 hidden matrices, which discharges O6's H-rect flag" by "and to Llama; for V4.1/K3
hidden matrices the per-block (RS) must be certified (rotary channels), so O6's H-rect flag is discharged for Llama only".

**M7. 3.2's status contradicts §1 and §8.** §1 row O4(a): rate "PROVED under rescaled (RS)". 3.2 caveat: "for all three
release models it is CONDITIONAL on (WS)". §8.2: (WS) "makes 3.2/3.3 unconditional". By ADV A5 and O4a D1 the rate in
3.2(ii) comes from O4a's route (T4b Thm B applied to the rewrite, pseudo-Lipschitz kernels, no (WS)); (WS) enters only O4b's
class-K route and the 3.3 general case. What stays conditional for the release models is H2 itself, since the rescaled (RS)
is certified only by the unimplemented `RSDecide`. Replace the 3.2 caveat by: "*Caveat:* 3.2(ii) does not need (WS) (O4a route).
For the release models it is CONDITIONAL on H2, certified only by the unimplemented RSDecide; O4b's class-K version excludes
SwiGLU and attention and rests on (WS) there (ADV must-fix 4)." Replace §8.2's last clause by "It makes O4b's route and 3.3
unconditional for the release models."

**M8. Several theorems carry no status label in §3** (the Labels paragraph demands one). Add after each title:
3.4 "REFUTED (necessity of (RS)), by CE-A1 and CE-B"; 3.5 "CONDITIONAL on T4a Thm A (refereed) and, for the polynomial rate,
on [H-E]"; 3.6 "[H1],[H2] PROVED; [H3] CONDITIONAL on T4a Thm A + Cor 3.4 (init, k = 0 only)"; 3.10 "PROVED in the smooth
class under [F1-F7], [H-g], [H-g0]; the T4a/T4b inputs are refereed"; 3.1 as in M6. 3.8: state once that s_n in
tau = eps_n/s_n is the trained-scale gradient entry (so e1 = 1/2 - gamma and gamma = 1/2 is the CLT scale); ADV A8 defines
s_n as the Adam-input rms at the step read, and the three uses (3.3, 3.8, 6.4's gamma_eff = log(rms g/eps)/log n) must agree.

**M9. §7 does not say which engine computation each Lean statement verifies, and ignores existing Lean.** CLAUDE.md:
"each proof says what engine computation it verifies". L2, L3, L4, L5, L7, L9, L14, L15 name none. L1/L5 verify the
rule e(a, gamma), L13/L14/L15 verify RSDecide, L12 `RANDOM_LIMIT_ENVIRONMENT`: none exists, so they verify proposals. Existing
Lean overlaps: `Proofs/RouteFlips/TwoScale.lean` already states the lexicographic reading of `tp/select.py:topk_mask`
(L6 as worded, "verifies topk_mask", duplicates it; L6 is only the non-tie case); `Generated/RouteFlips.lean:158` says "NOT
proved: the exponent b for Gaussian scores (the gap lemmas are open)": **L8 would close that existing gap and should say
so**; `Calculus.adam_damping` may already cover L3. Add a column "Engine computation: existing (name) / proposed, unimplemented
/ none" and drop or merge duplicates. Prefix: "Statements marked 'proposed' verify a computation that is not yet in the engine;
by CLAUDE.md they count as a separate model until it is."

## SHOULD-FIX

S1. §5 row 2 cites "(§5 CERT)"; CERT is §6.2.
S2. Line cites: indexer `rms_norm` calls are `deepseek.py:181,186` (not `:184-185`); add `:167,188` (`weights`),
`:373-385` (`wkv_global`); `HyperConnection` is `:57-75`. Others (`:214,234`, `:217-220`, `kimi.py:90,98`, `:118`/`:159`, `llama.py:22-50`) check.
S3. Theorem RE / Lemma E1 omit hypotheses that RE_a states: (E1) fixed count J of answers and fixed fan-out m (J = T x K x
readouts, so n >> J), (E2) every O(1)-acting scalar is a readout answer or an H_sym-Gaussian gradient (Gaussian-linear in one
init tensor with its coefficient computed without it; RE_a Ob1), (E3) kernels PC^{1,1} near the limit for xi off the walls,
(E6) gauge. [H0] "a map of the answers" hides (E2): the router cotangent is not an answer of a readout query. Also Lemma E1
is stated for the untrained iid matrix: after step 1 a trained readout reduces to queries of R_0 plus Moments (RE_a "Trained
R"; this holds because the summed index is the fixed token index), and the referee notes the Lean `resampleGen_law` covers
answer-driven inputs only. Add one line for each. RE_b's H-E (coupling event uniform on compacts) is dropped silently: it
is not needed for the DCT route, say so.
S4. 3.11 adjudication: right. Per-xi convergence plus bounded f, g and dominated convergence needs no uniformity, because
Lemma E1 gives xi independent of (R', fresh vectors) and so an explicit version of the conditional law for every x
(no a.e.-in-n null sets). Add that sentence; it is the reason H-U can be dropped. One caveat to state: "O_P unconditional"
and "in law" hold, but a wall within n^{-1/2} of xi (probability ~ n^{-1/2}) gives O(1) flips, i.e. a CLT-size bias in
*means* (3.5, ADV A3(c)); no moment statement follows. Also RE_a (c): for O(1)-acting cells (g = 0) the shift is absorbed in
the centring Theta(c_n(xi)); mu(xi) = d_c Theta . A is the g = 1/2 (tilt) term. Say which cells mu refers to.
S5. O5a verdict 3e ("data-law atomlessness at later steps REFUTED as stated for discrete token batches; replaced by a
per-batch check") is not carried. Add to [H-W]: "non-constancy of each wall function is a per-batch check (discrete token
data have atoms)".
S6. n* = n0/(3 eps_norm) is the init pre-norm scale (module-default init x readout rule). After a Theta(1) update the
pre-norm is dominated by the update and eps_norm is not the crossover; open problem 9 ("for n >> n* the readouts are zero-limit")
is true before the first step only. State "at init".
S7. Headline 1's premise list omits fixed K ([P4] in §5), which O6/D0 (C5) need; add "fixed K and B".
S8. §6.1 (C2) licenses e1 >= 1/2 and refuses e1 <= 0 but is silent on 0 < e1 < 1/2 (Gaussian at n^{-e1}, CONDITIONAL on (ST)).
Add "0 < e1 < 1/2: withhold the n^{-1/2} read; state n^{-e1}, CONDITIONAL".
S9. Disagreement not carried: O4b's Thm 1(ii) is CONDITIONAL on (TL)/(PB), O4a's on Lemma N; 3.2/§8 mention only Lemma N and (WS).
S10. Name the existing check: `EPS_DAMPED_ONSET` text says eps is sized at the *smallest* reading so that it "damps no
step"; the claim "default = e1 = 0" is the engine's init reading of a CLT-scale gradient (moe golden). Cite
`tests/golden/derivation/moe.txt:303` once, in §2's eps bullet, so the reader can find the evidence.

## Length / bloat
RESULT.md is 322 lines (< 350). Redundancy to cut (about 25 lines): §4 repeats numbers already in 3.3, 3.4, 3.8, 3.9
(CE-A1, CE-B', Toy-gamma, CX4, CE-N); keep rows whose numbers appear nowhere else (CE-A, CE-T1, CE-B, CX1-CX3, B1-live,
E1/E2, RE-toy) and point the rest to their theorem. §1's table repeats §0 and §3 almost clause for clause; keep one line
per target with the label and the section. §5's last row repeats §6. M1-M9 add roughly 25 lines, so the cuts are needed to
stay under 350.

## Verdict
The substantive verdicts are trustworthy: dense Llama is inside the class modulo stated premises (checked against `llama.py`);
V4.1 and K3 have an O(1) random environment for xi-dependent reads (exact Lemma E1, hand-checked toys); (RS) is not necessary
(CE-A1 re-derived); the one-level rate law and the Adam interpolation re-derive. What is not trustworthy as written: the
status wording (M5, M6, M7, M8), engine links presented as existing when they are proposals (M1), the K3 optimizer column
(M2, wrong against `MOONLIGHT`), the source list for V4.1/K3 (M3, incomplete), and the width of "refuted" (M4). Fixing M1-M9
changes no theorem; it narrows labels and cells to what the worker files and the code support.
