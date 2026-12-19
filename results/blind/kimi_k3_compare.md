# Blind differential: release Kimi K3 / Adam

**Finding: no engine exponent bug established.** With the hand calculation's alignment-safe bottlenecks (S) and coherent 1/L branch budget (C), the width powers agree for all 60 parameter templates on the wide-first branch. Eight terminal matrices absorb the depth factor instead of using an external multiply. The four internal queries use the earliest *live* gradient to size ε, not the bulk gradient. The output query has a second ε branch. These distinctions matter; the rule table is conditional, not a claim that every base build or arbitrarily large scale is valid.

## Protocol

* Tensor-Engine c75872cfbf3b8e52011a9d0abf264aab9b899aae, /home/user/venv. The pre-run file kimi_k3_hand.md was frozen before calling the solver (SHA256 821cf8659328a33881ff4dd249beac8352a2a3a19af2279141922c918807aa3d). No goldens used.
* experiments/release/replica_gate.py:measure → tests/coverage_replica.py:14–40 → experiments/models/frontier.py:REDUCED["kimi_k3"]. This is **ADAM**, default MultiplierFree, not the alternative MOONLIGHT assignment in experiments/frontier_rules.py or published K3 Per-Head Muon. Kept Block AttnRes, one KDA and one MLA per block, two LatentMoEs, experts=4, granularity=1. The release width gate subsequently declares effective counts for finite-width measurements at depth 2; this comparison is the theoretical derive_for + parameterize stage, not a conformance sweep or fit.
* The four-axis attempt timed out at 210 s on the shared machine, after trace. I froze the two unwanted expert axes and used width (32,64), depth (1,2), internal trace checks on. The 1×8 example completed (kimi_k3_mini.log, 86.6 s from before trace through rendering). The trace has **one representative block**, not separate rules for block indices. As in the gate there is no explicit objective: the '+' assumption is a unit per-entry loss derivative, consistent with the fixed-vocabulary hand seed.

* Repeated with the release 2×64 token shape, same two axes (kimi_k3_compare.log, 50.9 s). The 60 "rule" lines, "assumes" name lists, "qualified" lists, "grad" readings and "issues" matched exactly across runs. Finite-count applicability differs. To reproduce from /home/user/Tensor-Engine: `PYTHONPATH=. /home/user/venv/bin/python -B /home/user/blind/kimi_k3_run.py mini release_tokens` (omit release_tokens for 1×8). One process, single-thread math, no training.

## Comparison

Powers are written as monomials in **(std, forward multiplier, LR, Adam ε, AdamW λ)** order. Thus 1 is exponents (0,0), 0 is exact zero, u = n^(-1/2), v = n^(-1), d = L^(-1). A unit gain in the std column means a constant one with no scaling, not random variance. m = max(u√d, v). Hand column uses **S+C before absorbing the branch factor**; the blind W and D alternatives and their disagreements are accounted for below. All rows use actual parameter multipliers; C's separate branch factor is not a multiplier on the stored parameter in this column.

K/M = blocks.0.layers.0/1.mixer; both = both layers; shared means both shared experts in both MoEs. Omit .weight for modules. Counts sum to 60.

|Group (count)|Hand|Engine|Verdict and reason|
|---|---|---|---|
|embed (1)|1,1,1,v,1|1,1,1,v,1|Match: fixed lookup, direct stack path.|
|final norm (1)|1,1,1,v,1|1,1,1,v,1|Match: gain sees normalized input; inverse read RMS is upstream of the gain gradient.|
|head (1)|v,1,v,1,n|v,1,v,1,n|Match: aligned readout, unit seed.|
|both norm1, norm2, moe.norm; M.q_norm (7)|1,1,1,dv,1|1,1,1,dv,1|Match: one gain per growing feature, not shared across a growing count.|
|K.wq,wk,wv,b_proj,g_proj (5)|u,1,v,dv,n|u,1,v,dv,n|Match: wide input and growing bank, even for one scalar per head.|
|K.q_conv,k_conv,v_conv,f_bias,A (5)|1,1,1,dv,1|1,1,1,dv,1|Match: fixed local kernels and broadcasts. A starts at one.|
|K.f_down (1)|v,1,v,du,n|v,1,v,du,n|S match; W misses transpose-built alignment (1).|
|K.f_up (1)|1,1,1,duv,1|1,1,1,duv,1|S match; W misses small initial input (1).|
|M.wq_a,wq_b,gate (3)|u,1,v,dv,n|u,1,v,dv,n|Match: query latent grows; no growing within-head dot.|
|M.wkv_a (1)|v,1,v,d,n|v,1,v,d,n|S match; W misses RMS derivative boost (1).|
|M.kv_norm (1)|1,1,1,du,1|1,1,1,du,1|Match: independent head-bank contraction at init, no inverse RMS in gain gradient.|
|M.wk_b,wv_b (2)|1,1,1,dv,1|1,1,1,dv,1|Match: fixed normalized KV input, distinct head parameters.|
|both moe.w_down,w_gate,w_in,w_out; shared w1,w3 (16)|u,1,v,dv,n|u,1,v,dv,n|Match: all ordinary wide maps. Expert w_out is **inside** latent path before RMS and w_up.|
|both moe.router (2)|v,1,v,du,n|v,1,v,du,n|S match; W chooses hot selection logits (1).|
|K.o_proj; M.wo; both moe.w_up; shared w2 (8)|u,1,v,dv,n|du,1,dv,v,Ln|Exactly C with 1/L absorbed, including ε and decay (2).|
|both q_mixer,q_moe (4)|0,1,v,u d^(3/2),n|0,1,v,u d²,n|Different gradient being matched: bulk vs earliest live (3).|
|q_out (1)|0,1,v,u√d,n|0,1,v,m,n|Wide-first match; omitted mean term outside that regime (3).|

## Adjudication

### 1. Fixed bottlenecks: not all width-to-fixed maps are head banks

The hot W calculation was local, not robust to an upstream sign step built through the transpose. For f_down and router it predicts init u rather than v, and for wkv_a init u and ε=du rather than v and d. For f_up it predicts ε=dv rather than duv. All other width entries in W match the wide-first branch. In contrast the hand's S variant predicted these changes before the run. I favor S here: the replica has trainable inputs to these maps. With O(u) initial rows and an O(du) fixed-coordinate cotangent, their contribution per wide input coordinate is O(dv), the same size as the wide path. A sign step on the preceding norm gain can then have finite correlation with the row times the input, giving O(nu) raw feature movement. W requires ruling that out. Shrinking to v is stable even for full alignment; the trained fixed-dimensional gradients may reach d, not just du. For normalized KV this enforces **raw** stability, stronger than bounded post-norm output. The small raw latent boosts its first backward derivative by 1/u; the other fixed latent instead suppresses its up-weight gradient by u. KDA's f_bias and the sigmoid router's constant term prevent a dead downstream path.

This is consistent with the engine's split of input changes through the transpose versus unbuilt noise (assumptions.py:Assumptions.propagation, "propagation split's draw law", "unbuilt change independence"), "bounded radial share", "coefficient-gradient independence", "selected-mean centering", "two-scale selection" and "router's own maximality". Its router target is own-logit movement, not stability of the current ranking. My fixed-support derivative ignores switches; the engine's "route margin" models them. Even a complete replacement among fixed-count, unit-size experts changes the mixture by at most order one; it does not relax the router's own budget or force smaller steps here.

Do not substitute d.params[name].grad for ε. For example, the trained readings are d for f_down, routers and kv_norm and dv for f_up. Those agree with the hand's aligned-training alternative, but ε is sized against the **smallest** readings including init/onset (solve.py:eps_readings; "eps-damped onset", "eps below the trained gradient"). A larger trained-scale ε could drown the first step. The theory does not guarantee a constant damping fraction throughout.

### 2. Depth and gauge

Unscaled D assumes that a stack sum of RMS √L is acceptable because it will be normalized. It predicts ordinary internal LR and ε factors √d, no depth decay change. It predicts internal query LR, ε, decay depth factors (1,√d,1), and output query (1/√d,1,√d). The engine instead keeps the **sum itself** within its start scale, not just the normalized read (primitives/depth_stack.py, depth_push.py), with "uncorrelated depth sources", "trained depth coherence" and "grown-map near identity". A coherent trained sum requires writes changing by 1/L. D and its critical early transport are not the engine's convention. Init CLT alone only requires writes ≤1/√L; choosing 1/L is a stronger budget enabling order-one branch-internal feature learning without relying on cancellations. It realizes the hand's C alternative.

The replica has no external branch multiplier (d.factors = {}). For each terminal map absorb d into the stored W' = dW. Then σ'=dσ, η'=dη, g'=g/d so ε'=ε/d, and λ'=λ/d to preserve ηλ. This gives exactly the eight rows above, with identical AdamW dynamics under correspondingly rescaled moments. Inner gradients retain d through the terminal transpose. No extra depth multiplier should be applied. For all templates λ=1/η in powers: parameterization.py:parameterize uses DecayRadius.UPDATE by default, with "decay equilibrium" and "decay step stationarity" (assumptions.py:1583–1615), not an assertion that the first weight entry's shrinkage equals an Adam entry step. This matches the hand's C scaling even though the decay motivations differ. In D the constant-timescale alternative, not local-effect matching, would agree with that policy.

### 3. AttnRes ε is not one bulk monomial

At a uniform read followed by a scale-free norm, let k₀ be the embedding key and kᵢ the other unit-RMS keys, bᵢ the unscaled writes. For S = E + d Σ bᵢ and projected downstream cotangent t perpendicular to S, the query gradient is exactly proportional to

    d Σᵢ (kᵢ − k₀) (t · bᵢ) / RMS(S).

The radial cancellation is essential. For an internal query t has coordinate size dv. With j live writes, the random CLT term is d² u √j. Thus j~L gives my d^(3/2)u; **j=O(1) positive gives d²u**. The rule must serve all copies. Under "earliest-layer reading" (solve.py:8743–53), the engine uses the smaller for ε. Bulk ε would be √L too large there. The engine is right for a shared schedule; my bulk estimate is right for a bulk-only target. That source file sets the earliest-reading separation threshold at 8 blocks; the trace pair 1,2 establishes structure, not numerical evidence at such depths.

The first q_mixer of the very first block has no live write: depth_read([E],q)=E and its gradient is identically zero at **every** q. The next block already has a live write; all partial reads include one. This is not a contrary nonzero exponent prediction for the dead copy: the rule represents a family. See primitives/depth_read.py:positions_law, flat_at and STATE_SHARE (explicitly notes block 1), and "attained step magnitude": without attainment the change is only bounded above. A user seeking an LR for that instance alone has none identifiable; the zero-initialized copy stays zero.

For q_out the downstream t has coordinate size v, j=L. The fluctuation is u√d. The key is built from its own value: for an independent isotropic direction, E[kᵢ bᵢᵀ] is an order-one multiple of I. The sum of those conditional means contributes dL t, order v. Hence max(u√d,v) as printed. The blind C calculation neglected the latter term, harmless for L≪n but incomplete as a joint estimate. At fixed L the width slope is -1/2; at fixed n the formal depth slope changes from -1/2 to 0 around L of order n, not a sharp threshold at equal scale ratios. "depth read direction", "near-orthogonal depth keys" and "query update as a readout" in primitives/depth_read.py make the projection, split and key-geometry limitations explicit. This envelope does not by itself certify the rest of the transfer for L≫n.

## Scope of the result

* The per-rule premise lists include "conditionally Gaussian update coherence", "declared P_eff" (one in this symbolic run), "attained step magnitude", "unit loss gradient per entry" and "eps-damped onset". Fixed token count does not prove these assumptions. For KDA, "independent scan inputs", "effective memory", "attained scan gradient", "attained gate gradient" and "write/erasure path noncancellation" are substantive, not consequences of fixed head size. Likewise spread attention and an unsuppressed perpendicular gradient are not structural identities. The check is of exponents under premises, not of attained constants or trained behavior.
* Both runs have **five degeneracy diagnostics**: norm1/2 of both layers and final norm see raw AttnRes reads of scale 1/L. This follows from uniform averaging with an order-one sum, not a failed solve. All rules are marked +^, not refused. The rendered floor warnings limit extrapolation: depth-read keys and pre/final RMS inputs can reach normalization floors as depth grows, and the MLA KV latent shrinks as n^(-1/2). Beyond those crossings the rules are undetermined; the solver does not locate all crossings.
* Both routers and six grouped expert weights have an extra ε condition ("limiting member tail", "balanced exposure", "routed member selected every step"). For P tokens, c=P·2/4 must be at least 8 ln(4T/0.01) for the stated guarantee over T steps. At 1×8, c=4 fails even for T=1. At 2×64, c=64 meets it for T=1 through 7, not arbitrary runs. The entries are the formal conditional powers, not an unconditional recommendation.

**Bottom line:** no reproducible engine coefficient bug in the reduced release replica on these two axes. The smallest apparent counterexample, softmax over a singleton for the first q_mixer, is an acknowledged inactive copy, not a bug in the repeated-block exponent.
