# F200-T14: non-laziness where the gradient path is cut

Base: master bbf02df. Check: `python fleet/T14/check_nonlazy_cuts.py` (numpy only, seed 14): 23 of 23 pass, 15 claim
checks (C) and 8 negative controls (N). Paper derivation plus a numpy check; no Lean, no engine edit.

## L0, the derivable case

y = f(W) differentiable, one loss with gradient g on y, G = Jᵀg (attained), dW = -η P(G) with ⟨G, P(G)⟩ ≥ c‖G‖‖P(G)‖
(descent alignment). To first order ⟨g, dy⟩ = ⟨G, dW⟩ < 0, so **‖dy‖ ≥ |⟨G, dW⟩| / ‖g‖**. The premise
`non-lazy tensor at y` is derived when this bound's exponent equals the change rule's upper bound. It uses three
things: the adjoint identity ⟨g_y, J dW⟩ = ⟨Jᵀg_y, dW⟩, one loss, and a one-signed pairing. Each cut breaks one.
C0 checks the identity; N0: a random step of equal size certifies 0.15 % of the descent bound.

## Verdicts

| case | what breaks | replacement | what must stay stated (witness) |
|---|---|---|---|
| route, selected side | nothing, at a fixed selection | each selected member's own pairing, on the positions selecting it; the routed output's pairing is their sum plus the router's | none beyond `boundary avoidance`, weakened below |
| route, unselected entries | g = 0 exactly | none: the desideratum should read the selected support | full-norm non-laziness of member values / scores (twin N1) |
| route, k = 1 normalised | w = s/s = 1, G_router = 0 | decided lazy, never stated | - |
| key mask, fixed support | nothing: M is a projection, self-adjoint | pairing bounds ‖M dx‖ | full-norm change of the unmasked scores (twin N2) |
| key mask top-k selector | no gradient through the selection | the selector's own objective's pairing (L0 with that loss) | without an objective: decided lazy |
| detach y = stop(x) | no adjoint: g_y never reaches x | dy ≡ dx: the verdict is x's, copied; own parts behind it keep L0 under their own loss | the total behind it: `attained change uncancelled` (three-model N3) |
| propagated part of a mixed tensor u | one-signedness | if u post-dominates the upstream parameters: ⟨g_u, prop⟩ = ⟨G_up, dW_up⟩ ≤ 0, summed with the own pairing | otherwise noncancellation (N4) |
| exact transport | no parameter of its own | RMS isometry with exact adjoint: the source's verdict is the image's; the member is redundant | a selecting transport is the mask case (N5) |

## Claim statements

- **R1 (selected member's own pairing).** At a fixed selection m, g_{v_e} = c w_e g m_e, so
  ⟨g, d out⟩ = Σ_{e selected} ⟨G_{W_e}, dW_e⟩ + ⟨G_R, dR⟩ and ‖m_e dv_e‖ ≥ |⟨G_{W_e}, dW_e⟩| / ‖g_{v_e}‖;
  the same for the scores on the selected support. Checked: identity to 2e-6 relative, min ratio 1.24 (values),
  1.44 (scores).
- **R2 (re-selection needs no noncancellation).** Positions are separate coordinates: on positions that keep their
  selection the change is the fixed-selection change exactly, so ‖d out‖² ≥ ‖d out_smooth‖² restricted to them.
  Non-laziness of the routed output needs only that the smooth change is not concentrated on the flipping
  positions, weaker than `boundary avoidance` (no flips). Checked at a step flipping 12 of 64 positions.
- **R3 (off-support is unprovable).** Twin model: unselected (position, member) entries read frozen init copies.
  Loss, every gradient and every selected change are bitwise equal; the unselected change is 1.4e-3 against 0.
  No argument from attainment and descent separates them. Same twin for hidden keys (N2): the unmasked scores'
  full RMS falls to √(visible share) of the visible RMS (0.284 = √0.081).
- **R4 (k = 1 normalised router).** G_R = 0 exactly: lazy is decided (`selection_constant`), not a premise.
- **D1 (detach).** Auxiliary gradients g_u, G_V are identical in three models whose trunk loss differs; |du| / bound
  is 1.21, 1.18 and 1.6e-3 (trunk loss solved to give V dh = -dV h). The own part V-update's pairing holds in all
  three (ratio 1.18). So: own part derived, total stated.
- **M1 (post-dominance).** h = W z, u = V h, every path from h to the loss through u: ⟨g_u, V dh⟩ = -η‖G_W‖², both
  parts negative, |du| / bound = 1.21. A second consumer of h with the same g_u and G_V makes
  ⟨g_u, prop⟩ = -⟨g_u, own⟩ and |du| / |own| = 1.1e-3. Post-dominance is a graph fact, so the split is decidable.
- **T1 (transports).** reshape / permute / expand: rms(T dx) = rms(dx), ⟨g_y, T dx⟩ = ⟨Tᵀg_y, dx⟩ to 1e-12.

## Code locations

- The premise: `assumptions.non_lazy_tensor` (assumptions.py:2897); members opened in solve.py:1770-1777
  (`unattained_non_lazy` + `exempt_non_lazy`, solve.py:791-803); rows built at solve.py:2239-2270; exemption at
  solve.py:2160-2163 and 2259.
- Noncancellation: `attained_change_uncancelled` (assumptions.py:523), `_state_uncancelled` (solve.py:1716),
  `Derivation.uncancelled_non_lazy` (solve.py:805). M1 would decide it where the tensor post-dominates.
- Route: primitives/route.py (`selection_constant` :85, `refresh_routed_support` :465, flip term in the header);
  `ROUTER_OWN_DESCENT` (assumptions.py:1932), `ROUTER_MAXIMALITY` (:1964), `BOUNDARY_AVOIDANCE` (:1969).
- Masks: primitives/keymask.py; `base.visible_counts` (base.py:3278), `base.read_pairs` (:3510);
  `claims.KEYMASK_RESTRICTION` (claims/compression.py:192); `AUXILIARY_SELECTOR_OBJECTIVE` (assumptions.py:1141).
- Detach: primitives/stop_gradient.py (`carried` returns its input); `GRADIENT_CUT_PARAMETER` (assumptions.py:1352),
  `onset.gradient_free` (onset.py:393).
- Transports: `structural.TRANSPORT` (structural.py:388), defn/transport.py.

## Engine probe (this VM, verified core not built, so the conservative path)

`derive` on `stop_gradient.conformance_graph()`: `non-lazy tensor` stated at W_hidden, W_out, W_probe, W_probe_out
(all exempt), and `uncancelled_non_lazy() == ['probe_h']`. That matches D1: the engine already states noncancellation
at the first mixed tensor behind the detach. A three-linear chain states W_mid and W_out, which M1 says are derivable
(each post-dominates everything upstream). Not probed: keymask's conformance graph refuses without the core
("the keys of scores_near are needed"), and `route.moe_block` failed to build ("mul does not determine whether its
input 1 keeps route routed's selection"), so the route and mask rows above are not confirmed against engine output.

## Limits

- First-order, one SGD step, Gaussian init, small sizes (n ≤ 64); exponents are not measured, only the identities
  and the witnesses. Adam / sign / Muon enter only through L0's alignment constant c, not checked here.
- L0 gives non-laziness only where its bound's exponent meets the rule's upper bound; that per-tensor exponent
  comparison is not done here.
- R2's "not concentrated on flipping positions" is a new, weaker premise, not a proof of `boundary avoidance`.
- The witnesses are two-model arguments on paper plus numerics, not Lean theorems.
