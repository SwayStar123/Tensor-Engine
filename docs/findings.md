# Findings

Results the engine or its validation produced that go beyond reproducing published
rules. Newest first. Each entry says what is established and what is not.

## 2026-09-30 — Block updates add up far less coherently over depth than assumed

**Claim tested.** CompleteP's depth derivation (and the engine's `depth_alignment="aligned"`)
assumes the parameter-driven changes of the L residual blocks add coherently (a factor L),
because backward signals are shared across layers. With alpha = 1 this predicts a
depth-independent residual-stream change.

**Measured** (pre-norm transformer with QK-norm, engine CompleteP rules, Adam, 5 steps,
`experiments/coord_check.py --axis depth`, `/tmp` alignment probes):
- Plain muP (no depth scaling): stream change grows as ~L^0.60 — the known instability.
- Engine rules (alpha = 1): the growth is gone, but the stream change *decays* ~L^-0.44.
- Mean cosine between different blocks' contributions: 0.085 / 0.031 / 0.014 at 4 / 16 / 64
  blocks (~1/L); |sum| is 1.1-1.3x the incoherent value, vs 2-8x if coherent.
- Not a finite-width effect: identical at d_model 64, 256, 1024.
- Not a data effect: same for random targets and a learnable token map.
- Depends on positions per batch: with 8 positions (vs 256) a coherent component appears
  and grows with depth (|sum| 2.1x incoherent at 64 blocks).

**Interpretation (hypothesis).** The component shared across layers is diluted by roughly
1/sqrt(#positions) relative to per-layer fluctuations, so coherence only dominates beyond a
depth that grows with batch x sequence. CompleteP's rule is then the right *asymptotic* rule
but practical depths sit between the coherent and incoherent regimes, which may be why
Complete(d)P also sees alpha = 1/2 transfer. The depth rule therefore couples to the batch
axis. To do: make this part of the theory (track shared vs per-layer components with the
batch/position axis) rather than an assumption.

## 2026-09-30 — alpha = 1/2 vs alpha = 1 is a choice between two desiderata

With a free residual multiplier, maximality derives alpha = 1 (CompleteP). Imposing
alpha = 1/2 with depth-independent init reproduces Complete(d)P's alpha = 1/2 rules and the
engine flags every block tensor as lazy (own change ~L^-1/2), which is CompleteP's D3. So:
- alpha = 1/2: branches' summed contribution is Theta(1) at init (non-trivial signal
  propagation), but blocks learn lazily;
- alpha = 1: every block learns maximally, but branches vanish at init.
Both cannot hold at once. Without the depth-independent-init convention, the engine keeps
alpha = 1/2 blocks non-lazy by shrinking only each branch's last weight: the branch
multiplier and that weight's scale are gauge-equivalent, so "alpha" alone is not meaningful.

## 2026-09-30 — Final-norm Adam epsilon should scale as 1/n (Complete(d)P table)

Complete(d)P's Table 1 gives "output weights/biases/norms" a width-independent epsilon.
The final (pre-unembedding) norm gain's gradient is the hidden-state gradient
(W_out^T dlogits ~ 1/n) times the normalised input, so Theta(1/n). Measured at init:
grad x width = 0.044 constant over widths 128-8192. CompleteP's reference code (after its
epsilon fix) uses eps/m_N for ln_f, agreeing with the engine. Likely a table error.
