# Converting tuned base constants between token mixers: when matched roles satisfy the separation theorem, and whether a scalar decay gate embeds in a channel-wise one

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer across width, depth, batch size and training length. It never fits constants. The O(1) base constants are tuned once on a small model and transferred.

To transfer tuned base constants **between architectures**, the engine uses a separation theorem (below). The release demo transfers from a gated-delta-rule (GDN) hybrid to a Kimi-delta-attention (KDA) hybrid. The two share every role except the decay gate. A second pair goes from a dense attention model to those hybrids. I need to know exactly which roles the theorem converts, and whether the GDN → KDA decay gate can be converted at all. The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory, as far as it goes. Be ambitious: prove general theorems, give the conversion formulas with their premises, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The separation theory (quote freely)

**Model (Q).**
- Per parameter group, in output-space rate units ρ (output step per optimizer step), the risk is r(ρ) = aρ^{−α} + bρ/B_g, with a = MΓ(α+1)(2T)^{−α}.
- Here μ([0,x]) ~ Mx^α is the group's residual-weighted spectral mass near zero curvature, B_g the group's data exposure, b the per-sample noise level and T the horizon.
- The total risk is additive across groups (no interactions).
- The base constant c enters through ρ = κc. κ is the output step per unit constant, κ = J√B_g for Adam's weak-force rate, with J the group's Jacobian scale; a degree-d transform has κ = J^{1+d}√B_g.

**Theorem S.**
- Suppose A → B acts on a matched role h = π(g) only through:
  - a Jacobian factor s_h = J_h/J_g;
  - an exposure change e_h = B_h/B_g;
  - a residual-share change ρ_h = M_h/M_g;

  with α, b and T unchanged.
- Then c*_{B,h} = c*_{A,g}·(κ_g/κ_h)·e_h^{1/(α+1)}·ρ_h^{1/(α+1)}, where κ is the curvature-to-gain ratio of the held-out loss along the first step, computed by the engine in the width limit.
- The architecture part is s_h and e_h. The data part is α (one number per role, from a two-horizon sweep on A) and ρ_h (a ratio of spectral masses, a data statistic).

**Theorem I (impossibility).**
- If B has blocks u₁, u₂ orthogonal to A's output-space Jacobian span, then two data laws that swap their spectral masses leave A's entire risk surface unchanged, yet give B distinct optima.
- So no constant chosen from A's tuning can be within |log(M₁/M₂)|/(2(α+1)) of both. A component outside A's function class needs information from B or from the data.

**Classification currently in use** (this is what I want checked and refined):
- Jacobian rescale: exact.
- Exposure: exact with α.
- Additive mode sharing: architecture only.
- **Multiplicative gate on a multi-coordinate output**: the gate reaches only the branch output's radial direction; its share is a data statistic; not first-order additive.
- **Spectral-shape change** (a role reading a different tensor): no finite-statistic conversion.
- Regime crossing: the exponents change.

## The two mixers (per head; heads ∝ width, head dimension fixed at 8)

**Common to both.**
- q_t, k_t, v_t are linear projections of the normalised stream x_t, passed through a short causal convolution and silu. q and k are then L2-normalised.
- β_t = sigmoid(W_β x_t).
- Scan: S_t = S_{t−1}·D_t·(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ (decay on the key channels), with o_t = S_t q_t.
- Then a per-head RMS, an output gate g_t = sigmoid(W_g x_t), and W_o.

**GDN decay.** D_t = α_t·I with α_t = exp(−A·softplus(a_proj·x_t + b)), one scalar per head; A is a learned positive scalar per head.

**KDA decay.** D_t = diag(α_{t,1}, …, α_{t,d_k}) with α_{t,j} = exp(−A_j·softplus((f_up f_down x_t)_j + b_j)). This is a channel-wise decay through a low-rank map: f_down is n→r and f_up is r→d_k per head.

**Attention** (for the dense ↔ hybrid pair). Softmax of ⟨q_t, k_u⟩/d_h over u ≤ t, then o_t = Σ_u p_tu v_u, then W_o.

## Targets

1. **Role matching across mixers.** For GDN → KDA (and attention → GDN), give conditions under which each matched role (W_q, W_k, W_v, W_β, the conv, W_g, W_o, and the MLP and embedding roles around them) changes only by Jacobian, exposure and residual share, so that Theorem S applies.
   - Changing the scan (a scalar vs a channel-wise decay) changes what q, k and v's gradients see. Say exactly when that is a pure Jacobian change, and when it is a spectral-shape change that breaks Theorem S.
   - Give a computable criterion the engine can check from the graph and the init law, or a stated premise with its failure mode.
2. **Does the scalar decay gate embed in the channel-wise one?** GDN's D_t = α_t I is the special case of KDA's diag(α_{t,j}) with all channels equal.
   - At init and along the first step, decompose KDA's decay into a channel-mean part, which is GDN-like, and a channel deviation.
   - Prove or refute that the channel-mean part converts exactly by Theorem S (with its Jacobian factor, given f_up f_down's rank-r parameterisation versus GDN's direct a_proj), and that only the deviation is a new component in Theorem I's sense.
   - Give the conversion for a_proj → (f_down, f_up), and for A → A_j and b → b_j, and say which of these constants Theorem I leaves undetermined.
   - If the decay gate is a genuinely new component, characterise the smallest extra information about B (a statistic computable from B at init, or a one-dimensional sweep) that determines its constant.
3. **The multiplicative-gate classification.** The current classification says a multiplicative gate on a multi-coordinate output has no first-order conversion. Re-derive this for the decay gate, which multiplies the recurrent state, not a branch output, and for the output gate g_t.
   - Is either case actually a Jacobian rescale plus a data-statistic share, so that it converts with one extra statistic? Give the exact form.
4. **Attention ↔ GDN projections.** Can W_q, W_k, W_v and W_o of an attention block be treated as matched roles for the corresponding projections of a GDN block (same position in the residual stream, same input and output spaces)? Or is the mixer change a spectral-shape change for them?
   - Give the criterion, and the conversion where it holds.
5. **What the engine should report.** For each role in GDN → KDA and dense → hybrid, state one of three outcomes:
   - converted exactly, with its formula and premises;
   - converted given one stated statistic of B, and which one;
   - undetermined by Theorem I.

   Also give a pre-registered test, on runs that tune each architecture separately, that distinguishes a correct conversion from a failed premise.
