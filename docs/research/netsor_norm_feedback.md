# Norms as scalar feedback slots in `Core/Netsor`

**Why.** All 726 uses of random backward independence need a nonzero trained backward limit, and 134 of those rows
sit behind norm ops. `Core/Netsor.compile` refuses them: `norm` is outside the op catalogue (`forward`, "kind …
outside the program catalogue"). An RMS norm `y = g · x / √(mean x² + ε)` is a row times a map of one moment, which is
exactly a scalar feedback slot: `θ = E x²` is a moment slot (`ψ(u) = u_x²`) and `Φ(θ) = (θ + ε)^{-1/2}` is a map
slot.

**What already fits.** Netsor denotes into `GenX.ParamControlled` (`Proofs/Core/NetsorDenote.lean`). There a stage's
row `φ a` and a moment's summand `ψ b` already read the earlier moments, and the tape master theorem
(`NetsorDenote`, "under the pivot premise, `NoKink` and continuity of ℓ'") covers them. So the limit side needs no
new theorem. Only the compiler and its soundness proof change.

**Compiler changes (one rule each, no per-architecture code).**
1. `Expr` gets `.m (b : Nat)` (an earlier moment) and `.map (f : ScalarMap) (e : Expr)`. `ScalarMap` is a catalogue
   like `Kernel` (`rsqrt ε`, and its derivative for the VJP).
2. `forwardNorm`: emit the moment `b := mean (x²)` (a moment row after the instruction that produces `x`, in program
   order), then the row `g · x · rsqrt_ε(.m b)`. The gain is a base constant, or `.v` if it is drawn.
3. `backwardNorm`: the VJP needs a second moment `b' := mean (x · dy)`. The row is
   `g·(dy · rsqrt_ε(m) − x · m' · rsqrt_ε(m)³ / n_scale)`, written with `.m b'`. Both moments are ordinary slots of
   the backward pass.
4. `NetsorSound`: `rowMap` must evaluate `.m`/`.map` against `Prog.moments`. Each compiled norm row then solves `Ops`'
   norm equation at every width. That is a per-op lemma beside the existing `act`/`bias` ones.

**Premises the limit theorem needs, and how each is met.**
- `NoKink`/continuity at the limit moments: `rsqrt_ε` with `ε > 0` is smooth on `θ ≥ 0`. With `ε = 0` it needs
  `θ* > 0`, which is a positive-pivot fact about `x`'s row, so the compiler refuses `ε = 0` unless that pivot is
  certified.
- Pivot premise: unchanged (the norm adds no G-var).

**Where Theorem 3′ comes in.** The tape master theorem gives limits. `dyck_rate_uniform`/`dyck_rate_subpoly` give
every-order rates under reuse and Borel gates, with the RMS scale as the slot (`rms_usage_witness`, L = 1). To use
them, the engine needs a translation `Prog → Usage C M L` with these obligations:
- matrices to orientations, and rows to gates with their `reads`;
- moments to `MomentSlot`, and maps to `.map Φ` with `PolyLip Φ` (true for `rsqrt_ε` clamped as in `rmsScale`);
- `PolyJet` gates in θ (a catalogue map times `Φ(θ)` is a jet on every box);
- `htime` (scalars are computed in program order);
- `InactiveRadius`, from `dich_of_zero_iff` when a norm's zero set does not depend on θ, as for RMS.

Until that translation is proved, the rates stay a separate result and the compiler should cite only the GenX limit.

**Open.** LayerNorm (a mean moment as well, two slots); the trained (not init) backward limit, which also needs the
training-step semantics in `NetsorTrain`; whether a gain drawn per coordinate keeps `NoKink`.
