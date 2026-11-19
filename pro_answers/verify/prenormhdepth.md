# Referee: `results/pro_answers/prenormhdepth-fable.txt` (HDEPTH for pre-norm two-matrix blocks, SGD / Adam, fixed T)

Scripts and raw output: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_prenorm/`.
- `pn.py`: my own finite-width stack, gradient-checked (`gradcheck.py`, error 1e-11).
- `out_n192_T3.txt`: the grid.
- `drift.py` / `out_drift_alpha1.txt`: the α = 1 probe below.
- `gauss.py` / `out_gauss.txt`: the (S1) test.

## Verdicts

| Claim | Verdict |
|---|---|
| Lemma S (stream linear in Gaussian symbols; closed 2(T+1)-dim hidden system) | **Proved.** Re-derived: both gates sit behind a fresh init matrix, and every hidden-to-stream return (Ż through B⁰ or A⁰ᵀ, rank-one updates, the norm scalars) is a deterministic scalar times a stream vector. The test fires correctly (n = 1024, L = 16, a = 1, null sd .15). Excess kurtosis of the trained stream change is −.06 / −.09 / −.06 (ReLU SGD) and −.06 / .00 / .04 (tanh SGD). Adam, the positive control, gives −0.9 to −1.6. |
| Theorem P (SGD, fixed gain, any fixed T, α ∈ [½, 1]) | **Proved for the limit object.** I checked (L0), (L-norm), (L1), (L2), (L4), (1)–(3) and the backward N/G recursion line by line. ϑ^A needs only E[φ″(a^t)𝔤_t] = E[(φ″(a^t) − φ″(𝔞_t))γ], which is right because a^t uses 𝔤_{<t} only. The rates match the goldens: SGD lr 1 at α = ½ and L at α = 1, which is η = a L^(2α−1). Adam lr L^(α−1)/n and ε L^-α/n. The answer checked only Adam's rates. |
| Corollary Q′ (a)–(e) | **Proved.** (d) is absolute. |
| Q′ (f) and the tie to the engine's PROP | **(f) is correct, but it contradicts §0.2 / §9 at α > ½** (finding below). |
| Learned gains [P-diff] | **Plausible; the flagged risk does not materialise.** g^t_{l+1} enters block l only through scalars (Γ, ϑ^B, π) and Gaussian variances. So D_e g_l = D_e g_{l+1} + (terms built from earlier-stage or forward quantities), each O(c/L) in L^p. The cubic term's L^p norm is linear in ‖d^t‖₂. No unknown is multiplied by a random tangent. Still to be written end to end. |
| Adam, matched ε̄ > 0 [P-diff] | **Plausible; the flagged risk checks.** \|∂_r H̃^A_t\| ≤ (C/ε̄)‖d^r‖‖d^t‖ and ‖d^t‖ ≤ Φ1(‖𝔤_t‖ + \|ϑ^B\|‖h‖ + ω tA_t‖g^t‖₁). All of these are linear in (G_{l+1}, cN_{l+1}). The bound on ∂H is deterministic and uniform in its argument, so the sup-norm tangent induction closes. Needs writing out. |
| ε → 0 (E0)–(E3) | (E0), (E1) correct. (E2) plausible, not checked in detail. (E3) heuristic, as labelled. |
| ReLU T = 1 complete; T ≥ 2 under (V) | **T = 1 correct:** stage 0 has ϑ_{0,0} = π^0 = 0 by downward induction, and θ^B_{1,0} = κP(a¹>0, a⁰>0). Lemma G's constant: 8/√(2π) + 2(1 + √(2/π)) = 6.79 ≤ 7. Theorem R is conditional on (R) and (V), as stated. I did not re-run the §6 quadrature. |
| Numerics (n = 192, T = 3) | **Reproduced** with an independent code at 3 seeds. Prefix·L^(α−½) for tanh SGD at α = ½ is .401 / .349 / .364, against the answer's .408 / .356 / .371. All eight rows agree similarly. κ_Q is 1.07–1.30. κ_P at α = 1 is 3.7 / 12.7 / 48.2. |
| `PNHalf0.hdepth` analysis | **Half right** (below). |
| Blocker = depth-uniform expected cross-Gram bias | **A fair identification** for α = ½. [H] |
| Engine tie of ≈ 120 entries | **Overcounted** (below). |

## Finding: the engine's PROP is not Q at T ≥ 2, and at α = 1 it is not L^(-1/2)

- **Why the engine's PROP is not Q.** `rules.acting_routes` sends a PROP_GROWN input acted on by a decorrelating init map to PROP. This matches Lean's `linChg` channel 2 = k W0 (dx₂ + dx₃). So the quantity `depth_coherence(PROP)` reads on `d.delta[branch]` is the answer's Lean object Q + c B⁰ dh₃, not Q.
- **The coherent drift.** In dh₃ = φ(a⁰ + G_a Δν) − φ(a⁰), the grown map G_a carries d^s = φ′ ⊙ B⁰ᵀ g^s. B⁰ is therefore *not* independent of its input, and that premise of the "decorrelates" route fails. B⁰ dh₃ has a Ż part along g of size cω = a/L per block, and it is coherent over l. (f)'s own bound says exactly this.
- **Measured** (n = 192 and 384 agree):
  - ‖Σ_l c B⁰ dh₃‖ is flat in depth: 0.011 for L = 32 → 512 at a = 0.3, and 0.068 at a = 1.
  - Over the same range, ‖ΣQ‖·√L is flat.
  - The Lean object's κ grows with L: 2.0 → 5.0 → 17 at a = 1.
- **Consequence for α = 1.** At α = 1 and T ≥ 2, the engine's reported init-map (`Sprop`) change L^(-1/2) under gradient histories is wrong; the true size is O(a²), depth-free. So §0.2 / §9's "Q′(d) is this reading, α ∈ [½, 1]" holds only for Q.
- **Where it binds nothing:**
  - At α = 1, no coefficient moves (lr n^-1 either way; `delta stream` is 1 from SHARED).
  - At α = ½ the drift is O(1) = L^(½−α), which is harmless.
  - At T = 1, Lean's G = Σ_{s<1} = 0, so dh₃ = 0 and the Lean object equals Q.
- **Action.** Add a findings entry. Then either restate the PROP_GROWN → PROP route's premise (a grown map built from this init map's own transpose-gradients does not decorrelate), or prove the drift is attained-but-bounded. Resolve it in theory first.

## `PNHalf0.hdepth` (Lean read, `Proofs/TrainedDeep/{ThmHalf,Net,Hyp,HypCore}.lean`)

- **(O1) Correct.** `AdamStep` takes an existential, arbitrary gradient sequence per layer.
- **(O2) Correct.** `M.db N ω l 2` = k W0_b (dh₂ + dh₃) on the channel model at the base point. The stream change `ss` is the model's change, not the executed one. dh₂ and dh₃ are as in (f), with ν^t replaced by N(x⁰ + ss).
- **(O3) Half right.**
  - Right: the quantifier is ∃κ ∀N ≥ 1 ∀j ≤ Lb N along any ray with rates r ≥ 0 (`SizeTheta`, `hr`). A ray with bounded width (r_width = 0) and growing depth is admitted, and no width-first theorem reaches it.
  - Wrong: `alpha_half_certificate_depth` is not an obstruction to hdepth. It bounds the Gram certificate (∀y: ms(Σ y_l u_l) ≤ (K/L) Σ y²) by rank, L ≤ KTn/β. hdepth is the prefix-sum, in-expectation case. It holds at every width for independent centred writes, and `prenorm_hdepth_from_symmetry` proves it with κ = 1 at every N.
  - So the obstruction is to the proof method (width-first limits), not to the statement. Besides "a new special case with a ray restriction" or "a width-first consumer", a third route stays open: a finite-n bound on rays with n ≳ L, which is §8 step 6 itself.
- **(O4) Correct.** The ratio needs a floor.
- **Step 5 is sound in shape.** In `stream_half`, `key` uses hdepth at one N at a time (ThmHalf.lean:241). But `UB S 0` needs κ uniform over the ray, so the width-first restatement is a new theorem, as the answer says.

## Engine tie count

- **What is correct.**
  - 55 sections carry 'depth coherence policy' (11 graph variants × 5 optimizers).
  - The reading binds coefficients only in the α = ½ goldens (`evaluate_half_aligned_eq = none`).
  - 15 printed lr / eps / wd entries per table × 8 tables = 120. The count is arithmetically right.
- **Why it overstates what the class backs:**
  1. The 48 wd entries are outside the theorem: there is no weight decay (AdamW is [H] in §11).
  2. The 24 SGD lr entries are L-free. They rest on the reading only in the sense that the α = ½ solve exists.
  3. The class is an MLP-only, single-token stack. Every depth golden interleaves an attention sublayer in the same stream, so even after the bridge the MLP rows are backed only conditionally on the attention branches.
- **Honest count.** 0 entries now. After steps 1–5, at most 72 (lr and eps of 3 parameters × 8 tables), and those conditional on attention.

## Formalise T = 1 SGD for this block now?

- **For: it is the right first unit.**
  - B₀ is explicit and F₁ is one Gronwall.
  - dh₃ = 0, so the Lean object equals Q and the α = 1 finding above does not arise.
  - It is the first theorem about the shipped block shape under a gradient history.
- **Against: not yet.**
  - Its value lies entirely in the bridge (§8 steps 1, 2, 4, 5). That bridge does not discharge `PNHalf0.hdepth` (O3), and even after it lands it backs no coefficient unconditionally (the attention sublayer is open).
  - On its own it is a separate model and fails the "formal work verifies the engine" bar.
- **Rank.**
  1. O6 credits: shipped claims, direct credit.
  2. Nondegeneracy: 10 named coefficients.
  3. T-step stability. Theorem P's Gronwall stage is the same machinery, so build it there and reuse it.
  4. This unit.
  5. Sinkhorn Theorem C. I found no shipped coefficient for it in `docs/todo.md`, where Sinkhorn appears only as refusals. If it lifts a refusal, swap 4 and 5.
- **First, cheap and on paper:** write the answer's §4 and §5 out end to end, and settle the PROP_GROWN → PROP route above. That route decides what the α ∈ (½, 1] tie can claim at all.
