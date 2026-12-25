# F200-D14: dynamic hunt on residual topologies

Master bbf02df, verified core built (`tools/build_core.py`), torch frontend (`trace(..., axes={"width": (8, 16),
"depth": (1, 2)}, objective=MSE)`), Adam (SGD for four). 32 torch topologies (`zoo.py`, `zoo2.py`); runs in `logs/`.

**Verdict: no wrong depth coefficient found.** Every topology that derives gives alpha = 1 with consistent lr / eps
depth factors, and the 3-depth x 3-seed measurement agrees on the total step. The findings are refusals (coverage),
two of them with a misleading message, and one finite-size observation. Six findings; the budget ended before 10.

## What derives, and the measurement

`derive_all.py adam|sgd <names>`; `measure.py <names>`: width 64, depths 2/4/8, seeds 0/1/2, rules applied
(`init_`, `param_groups`, `EngineOptimizer`), one Adam step per parameter class; slope = d log / d log L (derived: 0).

| topology | branch writer (Adam) | other depth factors | init stream slope | step (ALL) slope |
|---|---|---|---|---|
| PreNorm | init L^-1, lr L^-1, eps 1 | in-branch eps L^-1 | -0.03 | -0.03 |
| PostNorm `ln(h + f(h))` | same | block norm gain/bias lr L^-1, eps 1 | 0.00 | +0.01 |
| NoNorm, TwoBranchSeq, Parallel, ParallelSum (3 branches) | same, every branch | same | -0.02 (Parallel) | -0.04 |
| ZeroWriter (zero-init last linear) | init 0, lr L^-1 | same | -0.02 | 0.00 |
| LayerScale (vector gamma) | gamma init L^-1, lr L^-1; writer depth-free | writer eps L^-1 | -0.02 | +0.01 |
| ReZeroEps (scalar gate 1e-2) | alpha init L^-1, lr L^-1, eps n^-1/2 | same | -0.02 | +0.02 |
| DepthAttrZero (`h + 0.5 f`) | init L^-1, lr L^-1 | same | not run | not run |

Per-class slopes of block linears and the embedding: within +-0.09. Width 512 (PreNorm only): ALL -0.03.
Not measured: eps exponents (the measurement runs at eps -> 0), SGD rules, anything beyond the first step.

## Findings

1. **ReZero (zero-init gate) is refused.** `h + alpha * f(ln(h))`, `alpha = nn.Parameter(torch.zeros(()))` (also shape
   `(1,)`). Got: `FrontendError mul: learned gain 'blocks.0.alpha' has an entry exactly zero at init`
   (`tensor_engine/frontend.py:5495`). Expected: rules, as for the zero-init writer (ZeroWriter derives) and for the
   same gate at 1e-2 (ReZeroEps derives). General fix: give the gain rule the zero-init reading `linear` has
   (`zero_init`: the forward read at the first step's size, not the init's), not a ReZero case.

2. **A residual multiplier that is a constant of the total depth is refused, with a misleading message.**
   `repro_depth_attr.py`: `b.scale = (2 * depth) ** -0.5` (float attribute, `h + self.scale * f`). Got: `stack
   'blocks': added blocks do not execute the same operations as the base block ('1' pairs with none of ['0']): the
   base build lacks one repeated block` (`frontend.py:4529`). The same model with `scale = 0.5` in every build traces
   and derives. Expected (README, "Numeric op constants ... a constant of the total depth is the same in every block
   of one build"): the constant's depth law read as the imposed branch scale, so imposed alpha = 1/2 (and a refusal or
   instability report for alpha outside [1/2, 1]) is reachable from torch; today it is reachable only from the hand IR
   (`residual(scale=...)`). Cause not traced: `_across_builds` (`frontend.py:4792`) is documented to drop constant
   values, yet the pairing fails exactly when the value differs between builds. General fix: pair blocks on the
   value-free signature at every site of `repeated_blocks`, then read each constant's law over the builds. Consequence
   for this task: the alpha in [1/2, 1] check could not be run on torch models.

3. **A residual add written in the parent's loop is refused as a "U-Net skip".** `for b in self.blocks: h = h +
   b.f(b.ln(h))` (DepthFwd*; the same function as PreNorm). Got: `block '1' reads add (computed outside the blocks
   from an earlier block's output) where block '0' reads embed: a tensor per block from outside the stack (a U-Net
   skip) has no depth rule` (`frontend.py:4616`). Expected: the same rules as PreNorm, or a message naming the cause
   (the add is outside the block module). General fix: take the block boundary from the repeated dataflow (the ops
   between two successive stream values), not from the module boundary.

4. **U-Net long skips, DenseNet concatenation and reversible blocks have no depth rule.** README "What is ready"
   lists U-Nets. Got: UNet (skip added) / UNetCat: `add of block '0' is read by add_4 outside the next block: only
   the last block's output leaves a stack`; DenseFixedIn (each block also reads the embedding): the `frontend.py:4616`
   refusal; Dense (growing concatenation) and Unequal (one- and two-branch blocks alternating): the `frontend.py:4529`
   message of finding 2, which misdescribes them; Reversible (chunk / cat halves): `no residual add found in stacks`
   (`frontend.py:5353`); RevTwoStream: `one value, the stream, is carried` (`frontend.py:4620`). All explicit, none
   silent. General fix: a stack rule over a tuple of carried values (reversible, dense) and a per-block outside read
   (skips), each as one primitive rule; until then the README should say depth-scaled U-Nets are refused.

5. **One long skip around a stack derives nothing.** UNetOne (`ln_f(h_L + embed(x))`). Got: every block rule and
   `embed.weight` marked `not derived, not to be applied` (`upstream of add_1's non-lazy row: copies of the change of
   parameter embed.weight meet there and may cancel`, `tensor_engine/solve.py:1756`). Honest, but the two copies are
   the stream and its own start, `h_L = e + sum of branches`, so `h_L + e = 2 e + branches`: they cannot cancel.
   Expected: PreNorm's rules. General fix: decide non-cancellation from the stream's affine lineage (same-sign
   copies of one tensor) before stating the premise.

6. **Observation, not a bug: vector and scalar gate classes read incoherent at depths 2 to 8.** Per-class step
   slopes: pre-norm gain -0.43 (width 64) and -0.42 (width 512), pre-norm bias -0.30 / -0.39, LayerScale gamma -0.29,
   ReZeroEps alpha -0.47, against the derived 0; PostNorm's gain and bias (lr L^-1) read 0.00 / +0.01. The derived
   exponent rests on the stated assumption that the L blocks' updates add coherently. My reading, unverified: a sign
   step on a parameter behind a block's own random matrices has a per-block noise part of the same order as its
   coherent part at every width, so the sum crosses from sqrt(L) to L only at larger L. These classes move the
   stream 20 to 2000 times less than the linears, so the total is unaffected. If it persisted at large L, their lr
   would be conservative by up to L^1/2 (lazy gates, not instability). A depth sweep to 64+ would settle it.

## Files

`zoo.py`, `zoo2.py` (topologies), `derive_all.py`, `measure.py`, `repro_depth_attr.py`, `logs/` (a*: first 17
topologies, b*/c1: respellings, s1: SGD, m1-m3: width 64 measurement, m4: width 512).
Setup: `pip install -e '.[torch,dev]'`, `apt-get install libgmp-dev libuv1-dev`, elan, `python tools/build_core.py`.
