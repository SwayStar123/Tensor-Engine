# Findings

Results the engine or its validation produced that go beyond reproducing published
rules. Newest first. Each entry says what is established and what is not.

## 2026-09-30 — What is shared across layers: direct updates yes, rotated changes mostly not

**Decomposition** (`experiments/depth_decomposition.py`, 32 blocks, d_model 256): each
block's MLP-output change splits into A = dW_down @ act (the last weight's own update) and
B = W_down @ d(act) (earlier changes pushed through that block's random W_down).
- A is largely coherent across layers: 3.3 of a possible 5.7 (iid tokens), 4.3-4.5 with
  repeated tokens. Its direction is set by the shared backward signal.
- B is incoherent (1.04 ~ random sum) for iid tokens, partly coherent (1.4-1.6) for
  repeated tokens, and ~4x larger than A. It dominates at practical depths, which explains
  the weak overall coherence below.

**Effective positions, not raw count** (`experiments/depth_alignment.py`, fixed 256
positions): fewer distinct tokens -> more depth coherence (64 blocks: 1.30 / 1.53 / 2.03 /
3.14 for 256 / 16 / 4 / 1 distinct tokens; 4 distinct ~ the 8-position run). So the
relevant quantity is the number of *independent* positions. Zipf/Heaps (distinct tokens
~ T^(1/s)) would then make it a power of sequence length: a natural exponent knob.

**Refuted mechanism** (`experiments/update_dilution.py`): a sign/Adam update's direct
action on features barely shrinks with batch (P^-0.07 from 1 to 1024 positions), so
"dilution by 1/sqrt(P_eff)" of the update's size is wrong; the effect is on direction.
SGD's action scales exactly as 1/P_eff (1/P iid, 1/#distinct when repeated) — the linear
batch-scaling rule falls out of the effective-position count.

**Engine change.** Parameter-driven change is now split into a "shared" channel (set
directly by an update: coherent over depth) and a "local" channel (rotated by a random init
matrix: incoherent for independent positions). `local_depth_alignment` defaults to
"aligned" (conservative: any fixed coherent fraction wins as L -> infinity at fixed batch),
which keeps CompleteP/Complete(d)P's rules. With "independent", alpha = 1/2 needs the
L^-1/2 LR correction only on stream-writing weights (W_o, W_down, their biases), and no
block is lazy.

**Test of that prediction** (`experiments/alpha_half_interior.py`, L = 2-32, 10 steps):
inconclusive. Both rule sets are stable; the engine's variant grows slightly faster
(stream slope +0.06 vs +0.02 iid; +0.07 vs -0.05 with repeated tokens, where B is more
coherent), and the interior-feature measure cannot separate the two because the stream's
own change drives block interiors either way. Needs larger L and loss/LR-transfer tests.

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
