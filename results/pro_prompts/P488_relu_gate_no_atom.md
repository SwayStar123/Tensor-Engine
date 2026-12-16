# P488: no atom at relu's kink after one SGD step (gate open, no kink, zero-init biases)

Goal: find a class of programs, decidable from their syntax, for which two premises of the T = 2 training theorem hold
for relu. Both premises say the same thing: the limit law of every step-1 pre-activation that a relu VJP reads has no
atom at 0 and puts mass on (0, ∞). Prove them for that class. Give complete proofs, organised so they formalise in
Lean/Mathlib. Where a natural class fails, give a counterexample and the corrected statement. Nothing here may be
settled by simulation. The numbers below are sanity targets, not evidence.

## Setting (as formalised)

**Programs.** A compiled program has Gaussian initial vectors v_i (entries N(0,1), base constant κ_i ≠ 0). It has
square matrices W (entries N(0,1)). Each is used once forward, g = κ_W W x / √n, where x is the instruction's input
row, and at most once transposed. The forward use comes first. The readout rows U_r (r < d) are initial vectors, and
y_r = (1/n) Σ U_r x_L. The loss is cross-entropy (d ≥ 2) or a traced value, so χ = ℓ′(κ_o y) ≠ 0 at every y (for
cross-entropy every χ_r ≠ 0). Rows are expressions over G-vars, vectors and constants, built with relu, tanh or silu,
their VJPs, + and ×. vjp(relu, dy, x) = dy if x > 0, else 0. So relu′(0) = 0, and "the derivative at x" means
vjp(f, 1, x). The backward pass is seeded by κ_o S, with S = Σ_r χ_r U_r. There is no add op and no multi-input op,
so the graph has no merges. A sum of leaves arises only from biases on top of a root, x = root + Σ_b κ_b v_b. The root
is an input-layer column κ_u v_u or a G-var. A bias passes its gradient through unchanged. A tensor read by several
ops gets the sum of their VJPs.
- **gaussFwd:** every forward input is F(Σ distinct leaves), with F ∈ {id, relu, tanh, silu}. Each leaf is an earlier
  forward G-var or a column κ_i v_i.
- **kinkFree:** every relu VJP, in any row or instruction, reads such a distinct-leaf sum. The readout reads no VJP.
- **bwdOk:** every transposed input is a base, or vjp(f, base, distinct-leaf sum). A base is κ_o·seed or an earlier
  bwdOk G-var.
- **fwdFresh:** for a forward input of a trained matrix, take its pre-activation's leaves. Either every G-var leaf's
  matrix has a transposed use, or (columns only) all columns share one gradient row of the form vjp(F, G, x), with G a
  bwdOk G-var.

**New: zero-init trained biases (law "zero").** Today a zero-law bias compiles as the identity and is not trained.
The new design makes it a column κ_b v_b whose initial row is v_b ≡ 0, trained like any vector. The class must
include these columns, and every premise must be rechecked with them. A zero-law column contributes 0 at step 0 and
−η_b κ_b² grad_b,0 at step 1. Its step-1 value is therefore a function of backward rows only. On the target graph the
readout's bias is also zero-law and trained. It adds a deterministic vector −η κ² χ₀ to the step-1 logits, so χ₁ stays
a nonzero deterministic vector.

**Limit row map.** The tape is a list of stages: vectors, G-vars (forward or transposed uses at each step) and
moments. Moments are deterministic limit constants, for example ⟨x₀, x₁⟩ := E[x₀ x₁], y_r and χ_t. Take
ξ = (ξ_1, …, ξ_K) ~ N(0, I_K), the standard Gaussian on R^K (`stdPi`). Each vector stage's limit coordinate is its own
ξ_a (`trained_vec`). Each G-var stage a has limit coordinate π_a ξ_a + f_a(ξ_{<a}). Here π_a is its Cholesky pivot
from Gaussian conditioning on all earlier uses of the same matrix, in both orientations. f_a is measurable, of
polynomial growth, and reads only earlier coordinates. When π_a ≠ 0 the coordinate is affine in ξ_a with slope π_a
(`zG_lead`). When π_a = 0 it does not read ξ_a. A moment stage reads no new coordinate.

**Trained tape, T = 2.** This is plain SGD with one example, full batch and μP. At step 1:
- a vector becomes v_i − η_i κ_i grad_i,0. Here grad_i,0 is the step-0 gradient row of the tensor its op writes, which
  is the same row for an input layer and every bias stacked on it, absent fan-out;
- a forward G-var becomes Z(W x₁) − η_W κ_W² ⟨x₀, x₁⟩ dg₀. Z(W x₁) is the stage applying the original W to the step-1
  input, and dg₀ is the input of W's transposed use at step 0;
- a transposed G-var becomes Z(Wᵀ d₁) − η_W κ_W² ⟨d₀, d₁⟩ x₀;
- the seed becomes S₁ = Σ_r χ₁,r U_r − η_o κ_o (χ₁·χ₀) x_{L,0}.

The learning rates η_q are real (the theorem today assumes η_q > 0, which is descent) and the κ_q are nonzero.

**Kinked.** A term is kinked at ξ when some relu VJP in it, at any depth, has an argument that evaluates to exactly 0
at ξ. A loss term is kinked when some output coordinate's term is.

**Premise 1 (`GateOpen`).** For every transposed instruction j whose input is vjp(f, dy, x):
  P_ξ( f′(x₁(ξ)) ≠ 0 ) > 0.
Here x₁ is x's step-1 expression evaluated at the limit row of the stage of j's step-1 G-var. For relu this is
P(x₁ > 0) > 0. It is needed because the step-1 backward G-var must have a positive second moment.

**Premise 2 (`TrainNoKink`, T = 2).** Two parts:
- every term of every stage of the trained tape is a.s. not kinked under the law of that stage's limit row. This
  covers each G-var input and each moment integrand, at steps 0 and 1;
- every compiled row, at step 0 and at step 1, is a.s. not kinked under the final limit row.

The step-0 relu arguments x₀ are covered by the init result. Step-1 terms also contain step-0 VJPs (inside grad_i,0
and dg₀), and those are evaluated at x₀. What is new is P(x₁ = 0) = 0 for every relu argument x read at step 1.

**Ordering trap.** The T = 2 pivot theorem takes Premise 2 as a hypothesis. A proof of Premise 2 that uses a positive
step-1 pivot must therefore induct over stages. Better: it can avoid pivot positivity altogether, through the dichotomy
"π > 0 gives a lead; π = 0 gives the exact identity below".

## Target graph (mlp2_relu)

The graph is a one-hot input, then W_in, then zero-law b_in, relu, square W, zero-law b_h1, relu, readout W_out,
zero-law b_out, and cross-entropy (d ≥ 2).

Step 0:
- h₀ = κ_u u and x₀ = relu(h₀);
- h₁ = g = κ_W W x₀/√n;
- dg₀ = 1{h₁>0} κ_o S₀;
- B₀ = κ_W Wᵀ dg₀/√n and d₀ = 1{h₀>0} B₀.

Step 1:
- h₀′ = κ_u u − (η_u κ_u² + η_bin κ_bin²) d₀;
- h₁′ = Z(W relu(h₀′)) − (η_W κ_W² ⟨x₀, relu(h₀′)⟩ + η_bh1 κ_bh1²) dg₀.

The relu VJPs at step 1 read h₀′ (u's and b_in's step-1 gradient rows) and h₁′ (the backward input
vjp(relu, κ_o S₁, h₁′)). So the needs are P(h₁′ > 0) > 0 and P(h₀′ = 0) = P(h₁′ = 0) = 0. With all η > 0, both
coefficients are positive.

## Proved so far

- **Init.** Forward pivots are positive. A relu argument x₀ is a nondegenerate Gaussian, because it is a sum of
  distinct leaves with κ ≠ 0, so init kinks are null. Under bwdOk, every init transposed G-var has
  B_{a,0} = κ_a b_a ξ_{B_a} + f(earlier) with b_a > 0, a fresh backward coordinate.
- **P487 Theorem 1** (`train_pivots`). Assume
  - every η > 0, or the weaker RateNondeg: for each vector-only pre-activation of a matrix with a transposed use,
    Σ_leaves η_i κ_i² ≠ 0;
  - bwdOk and fwdFresh everywhere;
  - the tape part of Premise 2.

  Then every step-1 forward pivot of a matrix used again is positive, and the step-1 G-var Z₁ has a lead
  κ_W p₁ ξ₁ in its own coordinate.
- **P487 Lemma 2 (fan-out).** Σ_i w_i grad_i,0 = Σ_j (Σ_{i∈I_a∩I_j} w_i) F′_j(H_{j,0}) B_{j,0} + L·S₀. Here j ranges
  over the live first matrix readers of the leaves, and L is a function of the step-0 forward rows. Because there are
  no merges, fan-out happens only in vector-only bias chains.
- **Mixed signs can kill a pivot** (P487 counterexample: input layer + Gaussian bias with η_u κ_u² = −η_b κ_b²). Then
  x₁ = x₀ exactly. In general, if a class has one earlier use s with π_s ≠ 0 and π_k = 0, then x̃_k = c x̃_s a.e.,
  with c = Γ_ks/Γ_ss, and Z_k = c Z_s exactly: no opposite-orientation term survives.
- **GateOpen** is proved only for kernels whose derivative never vanishes (tanh, `gateOpen_of`). Nothing yet covers
  relu, silu, or zero-law columns.
- **Lean helper.** `Lead t f` means: f has polynomial growth, and for every ξ there are α ≠ 0 and β with
  f(ξ with ξ_t := s) = α s + β for all s. Here α and β may depend on the other coordinates.

## Numeric targets

These come from numpy, explicit matrices and one SGD step of the finite network above, using the tape's step rules.
The label is 0, d = 3, every κ = 1, and widths are 1000 / 4000 with seeds 0, 1, 2. The table gives the fraction of
entries with x > 0. In every run, no step-1 entry is exactly 0, the density near 0 (entries with |x| < 0.05, divided
by 0.1) stays in 0.08–0.62, and n·min|x| stays in 0.05–4.8, which is consistent with a bounded density.

| case | P(h₀ > 0) | P(h₀′ > 0) | P(h₁′ > 0) |
|---|---|---|---|
| zero biases, all η = 1 | 0.47–0.50 | 0.333, 0.359, 0.346 / 0.347, 0.359, 0.359 | 0.444, 0.400, 0.432 / 0.427, 0.427, 0.413 |
| Gaussian biases, all η = 1 | 0.49–0.51 | 0.387, 0.401, 0.395 / 0.375, 0.404, 0.385 | 0.418, 0.435, 0.399 / 0.417, 0.401, 0.407 |
| zero biases, all η = 3 | 0.47–0.50 | 0.269, 0.293, 0.287 / 0.281, 0.293, 0.286 | 0.449, 0.425, 0.436 / 0.438, 0.432, 0.423 |
| zero biases, mixed signs (see below) | 0.47–0.50 | equals P(h₀ > 0) exactly | equals P(h₁ > 0) |

The mixed-sign case uses η_bin = −η_u, and η_bh1 = −η_W ⟨x₀, x₀′⟩_n, chosen to cancel the dg₀ coefficient.

In the mixed-sign case h₀′ = h₀ and h₁′ = g₀ exactly. The density at 0 is 0.53–0.62 there, against 1/√π ≈ 0.564 for
N(0, ½). Both premises still hold. Cancellation moves the law back to the init law; it does not create an atom.

## Counterexamples to keep in view

(a) A relu whose argument is a zero-law column alone, or only zero-law columns, is identically 0 at step 0. It is
kinked with probability 1. So "distinct leaves" must require a Gaussian-law leaf: the root.

(b) P487-type exact cancellations, as above. They kill pivots, but in these examples not the no-atom property.

(c) A step-1 argument that is a.s. constant on a positive-measure cell. Look for this when π₁ = 0, every
fresh-coordinate coefficient cancels and c = 0.

## Questions

(M1) **Cell-lead lemma.** State and prove a measure-theoretic lemma in this form:
- Let f: R^K → R be measurable.
- Let C_1, …, C_m be a measurable partition, each cell defined by sign events of step-0 pre-activations.
- On each cell, either:
  - f has a lead in a coordinate t_k that the cell's indicator does not read; or
  - f equals a Gaussian linear form L_k that is not identically 0.

Conclude P(f = 0) = 0. Also prove P(f > 0) > 0 when some positive-measure cell has a lead, or has an L_k that is
positive with positive probability on it.
- Say exactly what independence of t_k from the cell, and from α and β, is required.
- Give the Fubini step over the product measure, and name the Mathlib facts used. Examples: the product of standard
  Gaussians as `Measure.pi`, Tonelli/Fubini, a nondegenerate `gaussianReal` having no atoms and full support.
- Say which facts you believe are missing from Mathlib, with a short proof of each. Prefer leads over analyticity. If
  you use "the zero set of a nonzero real-analytic function on a connected open set is null", say whether Mathlib has
  it in several variables.

(M2) **Sign condition.** Assume every η_q > 0 and κ_q ≠ 0. Prove Premises 1 and 2 at T = 2 for every relu argument x
in the class: gaussFwd, kinkFree, bwdOk and fwdFresh, with zero-law columns admitted as leaves and a Gaussian root
required. Cover three cases:
- a vector root with fan-out (use Lemma 2 and cells of the step-0 gates; choose the latest fresh coordinate with a
  nonzero coefficient as the lead);
- a G-var root;
- zero-law columns in either.

Respect the ordering trap. Either give the stage induction, or prove Premise 2 without positive step-1 pivots.

(M3) **All learning rates.** Do Premises 1 and 2 hold for all real η, without the sign condition? Handle the
degenerate case π₁ = 0 of a G-var root, where x₁ = c g₀ + Σ κ_b v_b + K·dg₀ (+ fan-out terms):
- prove c ≠ 0 (and c > 0 when the root's input is a relu output), by induction over layers;
- on the cell {x₀ > 0}, show that either K ≠ 0 gives a lead, or x₁ is a nondegenerate Gaussian form there;
- on {x₀ ≤ 0}, x₁ = c g₀ + Σ κ_b v_b. Check whether this can vanish when there is no Gaussian bias.

Either prove the all-η statement, or give a program in the class with an atom or a closed gate, and the exact
condition on η that excludes it. If it holds, say so plainly: the sign premise would then be needed only for pivots.

(M4) **Zero-law columns elsewhere.** Confirm or refute each of these:
- P487 Theorem 1 holds with zero-law columns admitted. The sums in RateNondeg include them, but the step-0 Gaussian
  uses only Gaussian-law leaves.
- fwdFresh's common-gradient test stays valid.
- Init NoKink still holds once "distinct leaves" requires a Gaussian root.
- The trained readout bias changes nothing beyond χ₁.

(M5) **The decidable class and the statement.** Write the class as a Boolean check on program syntax, in the style of
the checks above: leaf lists, keys and law flags. Say which existing checks it needs and which it replaces. Then state
the two theorems:
- GateOpen from (class, κ ≠ 0, the η condition you proved);
- TrainNoKink(2) from the same.

Also say whether your argument gives the stronger result, that the law of each step-1 argument is absolutely
continuous. That would give GateOpen for silu too, whose derivative vanishes at one point. Say what changes for T > 2,
where the seed reads U through both χ_t and x_{L,t−1}.

Confirm or give a counterexample for each item. State the dependence of every constant.
