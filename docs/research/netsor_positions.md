# Multi-position programs in `Core/NetsorTermCompile`

**Why.** Every attention, transformer and MoE width solve refuses in `widthOnly` on a position sum
(`sumFault`: "a sum over position label … without a proved singleton or fixed input band"), so none has a mark.
The compiler runs each body op at one example and one position; `compile_slices` / `compile_positions` prove that
reading is exact only for position-local ops.

**Baseline** (`cl-netsor2-positions` 9f57e5c5f6 with `cl-netsor2-rotary` merged; Adam; marks f/b/g per pass):

| model | first refusal | marks | certified |
|---|---|---|---|
| mlp | (compiles) | 2/0/4 | 9/9 |
| transformer, gpt | `scores0`: reverse broadcast over the query position into `k` | 0 | 40/40, 0/57 |
| attention_block (solve 1) | `scores`: the same | 0 | 11/17 |
| llama-dense | `rotary`: reverse broadcast over positions into the input-free frequency table | 0 | 0/78 |

**Representation.** The position extent is unknown in the zoo certificates (`seq = ONE`: any fixed T) and 32 in
llama-dense, so the program stays a *template*: rows are read at a position, the T-position program is its
denotation, every decision reads the template and every soundness statement holds at each fixed T. The context is a
pair (current position, bound position); three combinators carry every mixing attention needs: `flip e` (read `e` with
the two swapped), `psum e` (sum `e` over the bound position) and `mask` (the causal indicator). A pair moment is a
moment of `a · flip b`; attend is `psum (A · flip v)`; its key VJP is `psum (flip A · flip dy)`.

**Steps** (each a compiler rule with its soundness proof; one calculus, no per-op procedure):

1. **Input-free operands send nothing.** An operand that reads no op input (literals, coordinate tables, maps of
   them, parameter leaves) receives no cotangent an input VJP reads, so its reverse broadcasts are not sums
   (`inputReads`, `scatterAxes`; `Tracked` and `SingletonScatter` become "reads an input"). Generalises the leaf
   exemption. Unlocks rotary's and the causal mask's constant tables.
2. **Rows read at a position.** The per-position tie of the whole program: at every position of any fixed extents,
   each body op's term on its producers' rows read there is its own row there, under one network's per-position
   inputs (`compile_positions` composed through the passes). The semantics steps 3–5 extend; the stated premise reads
   per position at any fixed T. Its compiler half, position-dependent constants (rotary's `pred coord`, read at the
   current position), needs `Env` coordinates offset by the position and lands with step 3.
3. **Pair moments.** `flip`/`psum` in `Expr`, the T-position denotation (`Prog.val` at a position, the lowering to
   the T-position tape: one stage per instruction and position, one matrix per template instruction), position
   constants; a width contraction of rows at two slots (scores) compiles to a moment of `a · flip b`, with its VJPs
   `psum (dS · flip k)` and `psum (flip dS · flip q)`.
4. **Key-family maps and attend.** Masked softmax over the bound position (exp, `mask`, the `psum` normaliser, the
   reciprocal of a positive key sum, the max shift proved to cancel in value and VJP) and attend `psum (A · flip v)`
   with its VJPs. Attention models compile (marks still refused: `positionFree` guard).
5. **Marks over positions.** A template matrix used once per pass is one block of T uses: pivots from the input Gram
   (`slices_law`, the Cholesky mix), support of `psum` rows (non-negative weights summing to one over a.s. distinct
   token rows), kink-freeness per position; `Resampling.master` on the T-position tape. Guard lifted; attention
   models get marks.

Marks on the attention models move only at step 5; steps 1–4 move the first refusal.

**Measured** (same models and solves as the baseline):

- After step 1: llama-dense's first refusal moves from `rotary` to `scaled_dot_product_attention_scores` (the scores'
  sum over keys, as in every other attention model); no mark or certified count moves.
- After step 2 (`Stream.forwardT_row`, proof only; the core is unchanged): same marks and certified counts.
  Composed for closed-slice forward rows only; the VJP composition, gradient rows and the readout on T positions
  remain step 3's (the `Gaussian init draws` premise says so). Rotary's per-position
  constants are still read at position 0 by the compiler (step 3).
- After step 3's first part (`Stream.backwardT_row`, proof only; the core is unchanged): same marks and certified
  counts. One backward step per position: a gradient row at a position is its readers' VJPs on T positions read there,
  the loss seeding readout-role readers (`seedT_eval`), each other reader's cotangent there a hypothesis
  (`vjpT_eval`). Not composed end to end: discharging it needs each tracked output's root width label (so its
  cotangent ignores the position coordinate), which `passes_sound` does not export.
- **Blocked** (stopped here): rotary's per-position constants, the pair moment and steps 4–5.
  - In every measured attention model but `transformer`, heads grow and `head_dim` is a fixed digit packed into the
    width (role `unit`): scores contract over that digit, not the width, so the pair moment (a width moment of
    `a · flip b`) does not apply. They need a law for sums over a packed fixed digit (each row as d rows of width n/d,
    block matrices); per-head norms (`q_norm`) and rotary (a roll along the digit, digit- and position-dependent
    `pred coord` tables) need the same law. Rotary does not compile at all today (`pred`, `move` are no body nodes).
  - `transformer` (head_dim grows) is the one model the pair moment fits. With the position-sum check disabled in a
    throwaway core its scores next refuse on their replay shape (`unknown or inconsistent over shape`), and past all
    size checks on a non-unit factor base (`representedFactor`), as every other attention model's scores do.
