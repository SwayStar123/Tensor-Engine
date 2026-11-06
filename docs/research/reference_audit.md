# Reference-audit follow-ups: open work (todo P0.11)

P0.11's open items span five notes (`gain_cotangent_nondegeneracy.md`, `adam_feature_learning.md`, `adam_sde_theorem.md`, `adam_clock_rule.md`, `muon_susceptibility.md`); this holds the open list and points to them. Done items are in `docs/done.md` P0.11.x (task 13, task 47).

## P0.11 Reference-audit follow-ups

Open: 11.1 paper references, 11.3 gain lr, the post-filter transfer validation, 11.6 Adam feature learning, the Power
Lines decay conflict, the SDE limit for transforms that normalise after the momentum filter.

## P0.11.1 Paper references

Every `PAPER_CLAIM_RECORDS` field has TeX evidence (findings 2026-10-25). Open:
- `primitives/sinkhorn.py:1` calls its last step a column step without saying its matrix is mHC's H_res transposed.
- Papers that README and findings cite only as components (Adam/AdamW, LoRA, RoPE, ALiBi, GQA, MLA, Kimi Linear, ViT,
  ResNet, LayerNorm, GELU, HDiT, SambaY) have no notes; no rule is attributed to any of them.

## P0.11.3 Gain learning rate

The constant gain lr rests on the gain step's attained magnitude, now stated (`attained step magnitude`, every damped
update its transform's own assumptions do not entail), not on cotangent alignment
(`docs/research/gain_cotangent_nondegeneracy.md`). Proved: alignment and step-1 attainment at init for any readout
scale (incl. $R_{ij}=\Theta(n^{-1/2})$); the reference-cotangent premise fails for trained weights. Batch (fixed B):
alignment under the input-span spread $\psi_V$, step-1 attainment iff the aggregated cotangent is $\Theta(1)$ on a fixed
energy share. Open:
- trained nonvanishing $P(Z^{g_T}\ne0)>0$ (M1; M2 reduces to the newest readout update, missing lemma in the note);
- growing B;
- the gain-only sweep at a longer horizon and at width 64 (CPU, 200 steps: optimum +0.55 octave 128→256, +0.01
  256→512; findings 2026-10-29).

The per-basis conditions are written out (note §5); Muon's is entailed by its certified input capture (only where the
executed step keeps the Newton-Schulz row space; `uncertified input capture` entails nothing).

## Post-filter SDE transfer validation

Open: calibrate each batch/duration residual with a condition-matched, defensibly exchangeable known null, then settle
fixed-beta transfer. The three-block batch and duration-through-16x measurements are descriptive, and the duration
residual remains unexplained (findings 2026-10-22). A held-out fixed-β batch check exceeded the regression tolerance:
noise or a real failure of the rule; settle which.

## P0.11.6 Adam feature learning (formalization)

Done for batch 1, any `d`, one repeated input (`docs/done.md` "P0.11.6 Adam feature learning; gain lr attainment").
Open:
- `B > 1`: no iff in θ alone; the six-input batch counterexample's population cancellation as an exact every-step
  width-limit invariant (the finite-width regression reports only fitted slopes);
- `SlowTail` activations without an exponential tail (`φ'(R+a)/φ'(R) → 1`; none shipped): no cumulative statement, and
  the scaled limit can vanish (β₁ = 0, θ = (1, −1));
- relu6 / hardsigmoid: the exact per-step condition (a near-kink cone condition is sufficient) and the executed-run
  corollary (HLimit's no-atom lemma at levels other than 0); sin (near-root limit, not formalised);
- `β₂ = 0 < β₁`, linear tails: the SiLU/GELU near-root limit (paper proof, not formalised) and the cumulative iff / ReLU
  no-atom bound at `β₂ = 0` (Lean keeps `β₂ > 0`);
- L4 stays an open neighbourhood (positivity only; a probability constant would be exponentially small);
- any uniform-in-t floor needs a coercivity or persistent-innovation condition; TP IVb's false Lemma 3.1.5 cannot
  supply it (`docs/papers/tp4b.md` 9a).

## Power Lines decay conflict

(Left open by the 2026-10-06 session; its done parts are in done.md.) The external power-law quadratic argument remains
unverified: its asserted reduced risk and global-optimum exclusions need a complete derivation; the exact-recursion
numerics are exploratory, with no conclusion (findings 2026-10-22). Only a complete result can justify a model-scoped
final-loss qualification; generic schedules report trajectory matching only. Then run GPU arm D and merge GPU arm N with
the P2.16 wd-transfer sweep; both require a JUPITER Slurm bundle.

## SDE limit for transforms that normalise after the momentum filter

Done (task 47, `docs/done.md` "Adam's batch / duration rule under Gaussian innovations"): Adam's frozen-parameter
horizon increment (Lean, every memory class), the executed tie, and Muon's M1 with the counterexample. Open:
- (a) the moving-parameter SDE limit (the proofs freeze the parameter), and the β-clock exponents (the frozen model is
  indifferent to the clocks): diffusion for κ<1, integrated-OU endpoint at κ=1, homogenisation corrector;
- (b) in Lean, D3 and C5-C6 (`docs/formalization.md`);
- (c) fixed-memory Muon stays underived: its susceptibility is positive only under a spectral condition
  (near-isotropic, paper-only) and fails at condition number ≈ 1e4 in a 2x2 family;
- (d) validated response declarations are not yet consumed by the joint lr / beta rule with an executed-path regression
  (the default Gaussian `TrainingScale.innovations` derive Adam's).
